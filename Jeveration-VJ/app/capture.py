"""The sound of this PC for Jeveration-VJ: what plays (a YouTube video, a music player, the page's own demo beat),
recorded from an output device through WASAPI loopback (soundcard, BSD-3-Clause): no dialog, no virtual cable.

The page analyses its own sources (demo beat, microphone) in the browser; for this one the server does the same
analysis (bass, mids, treble, energy, beats, BPM) with the browser's numbers (Blackman window, 2048 points, smoothing
0.35, 60 steps per second) and sends it to the page as server-sent events (GET /live); the page merges both. The
samples also go to the music ear (music style).
"""
from __future__ import annotations

import threading
import time
import traceback
import warnings
from collections import deque

import numpy as np

try:
    # imported in the main thread: soundcard sets up COM (multithreaded) for the whole process when it is imported,
    # and the recording threads use that
    import soundcard as sc
    SC_ERROR = None
except Exception as e:  # no soundcard, or no audio service
    sc = None
    SC_ERROR = str(e)

RATE = 48000
warnings.filterwarnings("ignore", message="data discontinuity in recording")   # soundcard: a short gap, not an error
STEP = 800          # 60 analysis steps per second, like the page's render loop
N_FFT = 2048


def output_devices() -> list[dict]:
    """the output devices that can be recorded, the default one first"""
    if sc is None:
        raise RuntimeError(SC_ERROR)
    default = sc.default_speaker().name
    names = [default] + [s.name for s in sc.all_speakers() if s.name != default]
    return [{"name": n, "default": n == default} for n in names]


class Analyzer:
    """the page's analysis (index.html, analyse) in numpy, one step per STEP samples"""

    def __init__(self):
        n = np.arange(N_FFT)
        self.win = (0.42 - 0.5 * np.cos(2 * np.pi * n / N_FFT) + 0.08 * np.cos(4 * np.pi * n / N_FFT)).astype(np.float32)
        self.buf = np.zeros(N_FFT, np.float32)
        self.smooth = np.zeros(N_FFT // 2 + 1, np.float32)
        self.prev = np.zeros(N_FFT // 2 + 1, np.float32)
        bin_hz = RATE / N_FFT
        self.b_hi, self.m_hi, self.t_hi = round(150 / bin_hz), round(2000 / bin_hz), round(14000 / bin_hz)
        self.low = int(np.ceil(400 / bin_hz))      # the bins below 400 Hz carry the beat
        self.peak = {"bass": 1e-5, "mid": 1e-5, "treble": 1e-5, "all": 1e-5}
        self.lv = {"bass": 0.0, "mid": 0.0, "treble": 0.0, "energy": 0.0}
        self.flux = deque(maxlen=50)
        self.ibis = deque(maxlen=12)
        self.last_beat = 0.0
        self.beats = 0
        self.bpm = 0

    def feed(self, x: np.ndarray, now: float, sens: float = 1.0) -> bool:
        """the next samples; True on a beat"""
        n = len(x)
        self.buf = x[-N_FFT:].astype(np.float32) if n >= N_FFT else np.concatenate([self.buf[n:], x]).astype(np.float32)
        mag = np.abs(np.fft.rfft(self.buf * self.win)).astype(np.float32) / N_FFT
        self.smooth = 0.35 * self.smooth + 0.65 * mag
        m = self.smooth
        flux = float(np.maximum(0.0, m[:self.low] - self.prev[:self.low]).sum())
        self.prev = m.copy()
        b = float(m[1:self.b_hi + 1].mean())
        mi = float(m[self.b_hi + 1:self.m_hi + 1].mean())
        tr = float(m[self.m_hi + 1:self.t_hi + 1].mean())
        al = (b + mi + tr) / 3
        # automatic gain: each band against its own slowly falling peak
        for k, v in (("bass", b), ("mid", mi), ("treble", tr), ("all", al)):
            self.peak[k] = max(v, self.peak[k] * 0.9993, 1e-5)

        def level(v, p):
            return min(1.0, (v / p) ** 0.8 * sens)

        lv = self.lv
        lv["bass"] = lv["bass"] * 0.6 + level(b, self.peak["bass"]) * 0.4
        lv["mid"] = lv["mid"] * 0.7 + level(mi, self.peak["mid"]) * 0.3
        lv["treble"] = lv["treble"] * 0.7 + level(tr, self.peak["treble"]) * 0.3
        loud = min(1.0, al * 400 * sens)               # absolute level: silence stays calm
        lv["energy"] = lv["energy"] * 0.95 + min(1.0, level(al, self.peak["all"]) * 0.6 + loud * 0.4) * 0.05
        self.flux.append(flux)
        mean = sum(self.flux) / len(self.flux)
        sd = (sum((f - mean) ** 2 for f in self.flux) / len(self.flux)) ** 0.5
        if flux > mean + 1.4 * sd and flux > 0.002 / sens and now - self.last_beat > 0.28 and loud > 0.02:
            if self.last_beat:
                ibi = now - self.last_beat
                if 0.3 < ibi < 1.1:
                    self.ibis.append(ibi)
                if len(self.ibis) >= 4:
                    self.bpm = round(60 / sorted(self.ibis)[len(self.ibis) // 2])
            self.last_beat = now
            self.beats += 1
            return True
        return False


class SystemAudio:
    def __init__(self, ears):
        self.ears = ears
        self.cond = threading.Condition()
        self.live = {"active": False, "device": "", "bass": 0.0, "mid": 0.0, "treble": 0.0, "energy": 0.0,
                     "bpm": 0, "beats": 0, "level": 0.0, "error": None}
        self.seq = 0                 # counts the updates, for the page's event stream
        self.sens = 1.0
        self._want = None
        self._run = 0
        self._retry_at = 0.0
        self._check_at = 0.0

    def set(self, device: str | None) -> None:
        """record this output device (an empty name: the default one, also after Windows switched it, say to
        headphones that just connected), or stop with None; called often, cheap"""
        if device == "" and self._want == "" and self.live["active"] and time.time() >= self._check_at:
            self._check_at = time.time() + 2.0
            try:
                default = sc.default_speaker().name
            except Exception:
                default = None
            if default and default != self.live["device"]:
                with self.cond:
                    self._want = None          # the default moved: record the new one (below)
        with self.cond:
            failed = self.live["error"] is not None
            if device == self._want and not (failed and device is not None and time.time() >= self._retry_at):
                return
            self._want = device
            self._run += 1
            run = self._run
            if device is None:
                self.live.update(active=False, error=None)
                self._bump()
                return
        threading.Thread(target=self._loop, args=(run, device), daemon=True, name="system-audio").start()

    def wait_next(self, seq: int, timeout: float = 1.0) -> tuple[int, dict]:
        """the next update after seq (or the current state after the timeout)"""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq, timeout)
            return self.seq, dict(self.live)

    def _bump(self) -> None:
        self.seq += 1
        self.cond.notify_all()

    def _loop(self, run: int, device: str) -> None:
        try:
            if sc is None:
                raise RuntimeError(SC_ERROR)
            name = device or sc.default_speaker().name
            mic = sc.get_microphone(id=name, include_loopback=True)
            an = Analyzer()
            pcm, pcm_n = [], 0
            # 100 ms of buffer, read in steps of 800 samples: a busy moment (the singing is read in the same
            # process) no longer leaves gaps ('data discontinuity in recording' with 17 ms of buffer)
            with mic.recorder(samplerate=RATE, channels=2, blocksize=RATE // 10) as rec:
                with self.cond:
                    if self._run == run:
                        self.live.update(active=True, device=name, error=None, beats=0, bpm=0)
                        self._bump()
                while self._run == run:
                    data = rec.record(numframes=STEP)
                    x = (data.mean(axis=1) if data.ndim == 2 else data).astype(np.float32)
                    if not len(x):
                        continue
                    an.feed(x, time.time(), self.sens)
                    pcm.append(x)
                    pcm_n += len(x)
                    if pcm_n >= RATE // 4:
                        if self.ears:
                            self.ears.push_float(np.concatenate(pcm), RATE, "music")
                        pcm, pcm_n = [], 0
                    lv = an.lv
                    with self.cond:
                        if self._run != run:
                            break
                        self.live.update(bass=round(lv["bass"], 3), mid=round(lv["mid"], 3),
                                         treble=round(lv["treble"], 3), energy=round(lv["energy"], 3), bpm=an.bpm,
                                         beats=an.beats, level=round(float(np.sqrt(np.mean(x * x))), 4))
                        self._bump()
        except Exception as e:
            traceback.print_exc()
            with self.cond:
                if self._run == run:
                    self.live.update(active=False, error=str(e)[:200])
                    self._retry_at = time.time() + 5.0
                    self._bump()
            return
        with self.cond:
            if self._run == run:
                self.live["active"] = False
                self._bump()
