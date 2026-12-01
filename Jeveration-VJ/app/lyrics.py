"""The words sung in the music, English only: the voice is split off the music, Whisper large-v3-turbo reads it.

Every SEP_STEP seconds the newest part of the sound of this PC goes through Mel-Band RoFormer (Kim's vocal model; it
gets CONTEXT seconds of music before the new part), so the voice track is always fresh. Whisper reads the last WINDOW
seconds of that track with word times as soon as a sung line has ended (LINE_QUIET seconds without voice after singing)
and at least every STEP seconds while the singing goes on: the last word of a line, often the thing it is about, comes
right away instead of after up to two seconds. Whisper reads only when someone sings in the window (the voice is at
least WINDOW_VOICE of the sound: pure instrumentals stay unread, there it invents 'Thank you.' and the like). A word
counts when
- Whisper gives it a word probability of at least MIN_P, low on purpose: rather an unsure word than none. The
  cross-check of every word against the voice track (its share of the sound) and the stricter thresholds are gone:
  in three live tests they had dropped real words such as 'skate' (p 0.97 at 7 % voice), 'life', 'head' and
  'people' (p about 0.07), and kept only words that came anyway,
- it is not one more round of a loop ('sirs, sirs, sirs ...') and was not counted already: the windows overlap, each
  sung word counts once, by its time in the song. A word cut off by the end of the window waits for the next
  reading, unless the reading before heard it too.
Measured on 20 English songs of JamendoLyrics, whole lines: turbo on the voice heard 82 % of the things that can be
drawn (large-v3 84 % at twice the time; Qwen3-ASR 0.6B, tried on one song, not better and three times as slow); live
next to Jeveration 92 % of
them were counted, a reading takes 0.6 to 0.8 s.
"""
from __future__ import annotations

import collections
import difflib
import re
import threading
import time
from pathlib import Path

import numpy as np

RATE, SEP_RATE, ASR_RATE = 48000, 44100, 16000
STEP = 2.0          # at most this long between two readings
SEP_STEP = 1.0      # the voice is split off every SEP_STEP seconds, so the voice track is always fresh (0.5 s
                    # loaded the card so much that a reading took 0.85 instead of 0.7 s and nothing was faster)
MIN_GAP = 0.6       # ... and a line that just ended is read at once, if the last reading is this long ago
LINE_QUIET = 0.3    # a line has ended: no voice for this long after at least LINE_SUNG seconds of singing
LINE_SUNG = 1.0
CONTEXT = 1.0       # music before the new part, for the separation
WINDOW = 6.0        # seconds of voice Whisper reads
TAIL = 0.2          # a word ending in the last 0.2 s of the window (cut off) waits for the next reading
# generous on purpose: rather a wrong word now and then than none (the user's choice for a VJ)
MIN_VOICE = 0.1     # a line has ended: the voice below this share of the sound (pauses: 0 to 0.05, singing: 0.2 to 1)
WINDOW_VOICE = 0.05  # Whisper reads a window only when the voice is at least this share of its sound
MIN_P = 0.05        # Whisper's word probability (right sung words came with 0.05 to 0.25: 'coconut', 'life')
SAME_AT = 0.6       # seconds: the same word at the same place in the song
# what Whisper writes when nobody sings (YouTube endings, subtitle credits)
INVENTED = re.compile(r"^(thank you|thanks|thank you (very much|so much|for watching)|thanks for watching|bye|you|"
                      r"subtitles? by.*|.*amara\.org.*|please subscribe.*|like and subscribe.*)[.!]*$")
SEP_CONFIG = dict(dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1,
                  dim_head=64, heads=8, stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
                  mask_estimator_depth=2)


def resample(x: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """mono float32 to another rate (libswresample through PyAV)"""
    import av
    r = av.AudioResampler(format="fltp", layout="mono", rate=rate_out)
    fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(x, dtype=np.float32)[None], format="fltp", layout="mono")
    fr.sample_rate = rate_in
    parts = [f.to_ndarray()[0] for f in r.resample(fr)] + [f.to_ndarray()[0] for f in r.resample(None)]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def _norm(word: str) -> str:
    return re.sub(r"[^a-z']", "", word.lower())


def _same(a: str, b: str) -> bool:
    """the same word, also spelled a little differently ('coco'/'cocoa')"""
    return a == b or (len(a) > 3 and len(b) > 3 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)


class SongEar:
    """reads the sung words from a ring of the sound of this PC (mono, 48 kHz): step() every few tenths of a second"""

    def __init__(self, separator: Path, whisper, device: str = "cuda"):
        self.separator_path, self.whisper, self.device = Path(separator), whisper, device
        self._net = None
        self._lock = threading.Lock()
        self.voice = np.zeros(0, np.float32)      # the voice, 16 kHz, the last WINDOW + STEP seconds
        self.mix = np.zeros(0, np.float32)        # the sound at the same times, 16 kHz
        self.last_pos = None                      # ring position of the last step
        self.read_at = -1e9                       # the song's clock at the last reading
        self.ms_split = 0                         # separation time since the last reading
        self.reading = False                      # separating or reading: Jeveration waits with its next picture
        self.prev = []                            # (time, word) of the reading before
        self.counted = collections.deque(maxlen=300)   # (time, word) already counted
        self.log = collections.deque(maxlen=80)   # the last readings, for GET /lyrics
        self.text = ""                            # what the last reading heard

    # ---- the separation network
    def load(self) -> None:
        with self._lock:
            if self._net is None:
                import torch
                from vendor.melroformer_kim.mel_band_roformer import MelBandRoformer
                net = MelBandRoformer(**SEP_CONFIG)
                sd = torch.load(str(self.separator_path), map_location="cpu", weights_only=True)
                net.load_state_dict(sd.get("state_dict", sd), strict=True)
                net = net.eval().to(self.device)
                if self.device == "cuda":
                    # the transformers in fp16 (they run in fp16 anyway): 0.5 instead of 0.9 GB, peak 0.8 instead of
                    # 1.5 GB, the voice 72 dB from the fp32 result; the STFT stays fp32
                    for part in (net.band_split, net.layers, net.mask_estimators):
                        part.half()
                self._net = net
                self._split(np.zeros(SEP_RATE, np.float32))   # the kernels once, before the first song

    def drop(self) -> None:
        with self._lock:
            self._net = None

    def _split(self, x44: np.ndarray) -> np.ndarray:
        """the voice of mono 44.1 kHz audio (the network is stereo: both channels the same)"""
        import torch
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(np.stack([x44, x44])))[None].to(self.device)
            amp = torch.float16 if self.device == "cuda" else None
            y = self._net(t, amp_dtype=amp)
        return y[0, 0].float().mean(0).cpu().numpy()

    # ---- one step
    def step(self, ring) -> list[dict] | None:
        """the words counted since the last step: [{'at', 'word', 'p', 'again'}], or None when nothing was read"""
        pos = ring.pos
        if self.last_pos is None or pos < self.last_pos:
            self.last_pos = pos
            return None
        new = pos - self.last_pos
        if new < SEP_STEP * RATE:
            return None
        new = min(new, int((SEP_STEP + 1.0) * RATE))       # late (the card was busy): at most one second more
        self.last_pos = pos
        x, _ = ring.since(pos - new - int(CONTEXT * RATE))
        end = pos / RATE                               # the song's clock: seconds of sound so far
        n16 = int(new / RATE * ASR_RATE)
        if float(np.abs(x).max()) < 0.004 or self._net is None:
            self._append(np.zeros(n16, np.float32), np.zeros(n16, np.float32))
            self.prev, self.text = [], ""
            return None
        t0 = time.perf_counter()
        x44 = resample(x, RATE, SEP_RATE)
        with self._lock:
            if self._net is None:
                return None
            # Jeveration waits with its next picture meanwhile, as while Whisper reads: with Jeveration at 8 pictures/s
            # (CUDA graphs) the separation took 0.45 to 0.85 s per reading and a reading 0.98 instead of 0.58 s in
            # all; a CUDA stream of the highest priority for the separation changed nothing
            self.reading = True
            try:
                v44 = self._split(x44)
            finally:
                self.reading = False
        v16, m16 = resample(v44, SEP_RATE, ASR_RATE), resample(x, RATE, ASR_RATE)
        self.ms_split += round((time.perf_counter() - t0) * 1000)
        self._append(v16[-n16:], m16[-n16:])
        since = end - self.read_at
        if not (since >= STEP or (since >= MIN_GAP and self._line_end())):
            return None
        self.read_at = end
        entry = {"at": round(time.time(), 1), "text": "", "words": [], "dropped": [], "ms_split": self.ms_split,
                 "ms_read": 0}
        self.ms_split = 0
        self.log.append(entry)
        w, m = self.voice[-int(WINDOW * ASR_RATE):], self.mix[-int(WINDOW * ASR_RATE):]
        if len(w) < ASR_RATE or _rms(w) < WINDOW_VOICE * _rms(m):
            self.prev, self.text = [], ""              # nobody sings in the window
            return []
        return self._read(w, m, end, entry)

    def _line_end(self) -> bool:
        """someone sang for a while and has just stopped: the line is complete, read it now"""
        q, s = int(LINE_QUIET * ASR_RATE), int(LINE_SUNG * ASR_RATE)
        if len(self.voice) < q + s:
            return False
        vq, mq = self.voice[-q:], self.mix[-q:]
        vs, ms = self.voice[-q - s:-q], self.mix[-q - s:-q]
        return _rms(vq) < MIN_VOICE * max(_rms(mq), 1e-6) and _rms(vs) >= 0.3 * max(_rms(ms), 1e-6)

    def _read(self, w, m, end, entry) -> list[dict]:
        model = self.whisper()
        t1 = time.perf_counter()
        self.reading = True
        try:
            segs, _ = model.transcribe((w * min(0.5 / (float(np.abs(w).max()) or 1.0), 30.0)).astype(np.float32),
                                       task="transcribe", language="en", beam_size=1, vad_filter=False,
                                       condition_on_previous_text=False, word_timestamps=True,
                                       # no second try at a higher temperature: a loop took 1.4 to 2.4 s instead of
                                       # 0.2; loops are dropped below anyway
                                       temperature=0.0, max_new_tokens=96)
            segs = list(segs)
        finally:
            self.reading = False
        entry["ms_read"] = round((time.perf_counter() - t1) * 1000)
        start = end - len(w) / ASR_RATE
        heard, counted = [], []
        self.text = " ".join(s.text.strip() for s in segs)[:200]
        entry["text"] = self.text
        for s in segs:
            if INVENTED.match(s.text.strip().lower()):
                entry["dropped"].append([s.text.strip()[:60], "invented"])
                continue
            last = ""
            for wd in s.words or []:
                word = _norm(wd.word)
                if not word:
                    continue
                at = start + wd.start
                i0 = max(0, int(wd.start * ASR_RATE))
                i1 = max(i0 + ASR_RATE // 50, int(wd.end * ASR_RATE))
                share = _rms(w[i0:i1]) / max(_rms(m[i0:i1]), 1e-6)     # the voice at the word: for the log only
                again = any(_same(word, pw) and abs(at - pt) < SAME_AT for pt, pw in self.prev)
                heard.append((at, word))
                loop = word == last
                last = word
                why = ("loop" if loop else "unsure" if wd.probability < MIN_P
                       else "wait" if start + wd.end > end - TAIL and not again
                       else "counted" if any(_same(word, cw) and abs(at - ct) < SAME_AT for ct, cw in self.counted)
                       else "")
                if why:
                    if why not in ("counted", "wait"):
                        entry["dropped"].append([word, why, round(wd.probability, 2), round(share, 2)])
                    continue
                self.counted.append((at, word))
                counted.append({"at": round(at, 2), "word": word, "p": round(wd.probability, 2), "again": again})
        self.prev = heard
        entry["words"] = [c["word"] for c in counted]
        return counted

    def _append(self, v: np.ndarray, m: np.ndarray) -> None:
        keep = int((WINDOW + STEP) * ASR_RATE)
        self.voice = np.concatenate([self.voice, v.astype(np.float32)])[-keep:]
        self.mix = np.concatenate([self.mix, m.astype(np.float32)])[-keep:]
