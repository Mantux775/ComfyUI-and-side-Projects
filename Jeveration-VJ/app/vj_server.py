"""Jeveration-VJ: live visuals for music, words and sounds, drawn by Jeveration (one pass per 512 x 512 picture).

The GPU thread draws pictures in a loop and morphs between them: Jeveration starts every picture from a random state
(128 tokens, 60 % masked, the rest codebook entries, a little noise). Mixing the states of two seeds linearly gives
pictures in between that change step by step, so a seed walk turns into a smooth animation (measured: about 0.2 s per
picture on an RTX 5060 Ti). The browser shows each new picture with a crossfade and adds warp, spin, zoom, flash and
kaleidoscope at 60 fps (index.html). Spoken words and sounds become the subject (listen.py), in between the user's
own subjects or those of the music style come at random.

Endpoints: GET / (the page), GET /frame?after=N (long poll: the next picture as raw RGB, 512 x 512), GET /status,
POST /settings (JSON), POST /features (beats and levels, merged by the page), POST /audio (16-bit PCM, headers X-Rate
and X-Kind: voice from the microphone, music from the demo beat). The sound of this PC is recorded here (capture.py):
GET /devices lists the output devices, GET /live sends its levels and beats as server-sent events.

Start with --open: the browser opens by itself once everything is loaded and a first picture is drawn.

Environment (all optional): VJ_PORT (8136), VJ_MODELS (folder with jeveration/, qwen3.5-4b/, tatitok/, clip/),
VJ_JEVERATION_CODE (folder with the jeveration package), VJ_TORCH_SITE (site-packages with torch, for a development
setup that borrows PyTorch from another environment).
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
PORT = int(os.environ.get("VJ_PORT", "8136"))
MODELS = Path(os.environ.get("VJ_MODELS", ROOT / "models" / "jeveration"))
CODE = Path(os.environ.get("VJ_JEVERATION_CODE", ROOT / "code"))
if os.environ.get("VJ_TORCH_SITE"):
    sys.path.append(os.environ["VJ_TORCH_SITE"])
sys.path.insert(0, str(CODE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402

from capture import SystemAudio, output_devices  # noqa: E402
from listen import COLORS, MATERIALS, THEMES, Ears  # noqa: E402

SIZE = 512
VIEWER_TIMEOUT = 4.0  # s without a request for a picture: stop drawing
BOOT = time.time()    # the page reloads itself when this changes (a restarted server may bring a new page)


def _system_is_german() -> bool:
    try:
        import ctypes
        return (ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF) == 0x07
    except Exception:
        import locale
        return (locale.getlocale()[0] or "").lower().startswith(("de", "german"))


DE = _system_is_german()


def t(de: str, en: str) -> str:
    """the console and error texts in the language of the system (German or English)"""
    return de if DE else en

# ---------------------------------------------------------------- what to draw

STYLES = {
    "space": "floating in deep space among soft glowing particles and faint nebula haze, pure black background",
    "diffuse": "surrounded by soft diffuse glowing shapes and dreamy haze, pure black background",
    "neon": "made of bright neon light lines with glowing edges, pure black background",
    "liquid": "made of flowing liquid light and iridescent ink, pure black background",
    "fire": "made of swirling flames and glowing embers, pure black background",
    "holo": "made of holographic iridescent glass with rainbow reflections, pure black background",
    "crystal": "made of shimmering crystal facets that sparkle, pure black background",
    "cosmic": "filled with swirling galaxies and stars, cosmic energy, pure black background",
    "cyber": "cyberpunk style with glowing circuits in magenta and cyan, pure black background",
    "chrome": "polished liquid chrome with colorful reflections, pure black background",
    "gold": "ornate gold and jewels with dramatic rim light, pure black background",
    "ink": "vivid ink and watercolor splashes, pure black background",
    "photo": "highly detailed photograph with dramatic studio rim light, pure black background",
    "smoke": "made of colorful smoke and mist, pure black background",
    "electric": "crackling with electric lightning and plasma, pure black background",
    "none": "",
}
# Music mode without a style detector yet: subjects by the energy of the music
SUBJECTS = {
    "calm": ["a glowing translucent jellyfish", "a luminous flower of light", "a floating crystal", "a glowing feather",
             "a swirl of stardust", "a glowing whale", "a soft glowing moon"],
    "drive": ["a pulsing neon ring", "a glowing wireframe sphere", "a tunnel of light", "a spinning neon cube",
              "a glowing eye", "a mechanical heart of light", "a neon tiger head"],
    "high": ["an explosion of colorful light", "a burst of fireworks", "a lightning storm", "a glowing phoenix",
             "a shattering glass star", "a dragon of fire"],
}
DEFAULTS = {
    "order": "all",           # what becomes the subject: all = speech, then sounds, then my subjects at random;
                              # speech = speech, then my subjects; none = only my subjects (no listening)
    "subjects": [],           # my subjects (one per line in the page): between words and sounds they come at random
    "style": "auto",          # the look; auto follows the music style
    "speed": 0.2,             # morph progress per picture (1 = a new seed every picture)
    "fps": 5.0,               # pictures per second to aim for (the GPU limits it to about 5)
    "cuts": "random",         # jump to a new picture on a beat: off, random (about every third beat) or every
    "change_beats": 8,        # a new subject after about so many beats (at random between half and one and a half)
    "paused": False,
    "lang": "auto",           # spoken language for Whisper: auto (preferring the page's language) or de, en ...
    "ui": "en",               # the page's language, de or en
    "system": False,          # also record what plays on this PC (capture.py)
    "system_device": "",      # the output device to record; empty = the default one
    "sens": 1.0,              # sensitivity of the level analysis of the system audio
}
FALLBACK_SUBJECT = "a glowing translucent jellyfish"
MIN_HOLD_S = 1.0      # a recognized word or sound stays at least this long
BLOCK_S = 6.0         # a noise (not an animal) does not push away a word or an animal younger than this
STALE_S = 3.0         # an event that had to wait longer than this is dropped
WORD_HOLD_S = 15.0    # without anything new the music takes over again after this long
SOUND_HOLD_S = 8.0


def vary(subject: str, material: bool = True) -> str:
    """'a burning guitar' -> 'a crimson burning guitar made of liquid metal', now and then (no material when the look
    brings its own)"""
    first, _, rest = subject.partition(" ")
    if first in ("a", "an") and rest and random.random() < 0.6:
        color = random.choice(COLORS)
        subject = f"{'an' if color[0] in 'aeiou' else 'a'} {color} {rest}"
    if material and random.random() < 0.5:
        subject = f"{subject} {random.choice(MATERIALS)}"
    return subject


def clean(raw: dict, base: dict) -> dict:
    s = dict(base)
    try:
        if raw.get("order") in ("all", "speech", "none"):
            s["order"] = raw["order"]
        if isinstance(raw.get("subjects"), list):
            s["subjects"] = [str(x).strip()[:200] for x in raw["subjects"] if str(x).strip()][:60]
        if isinstance(raw.get("lang"), str) and (raw["lang"] == "auto" or 2 <= len(raw["lang"]) <= 3):
            s["lang"] = raw["lang"]
        if raw.get("ui") in ("de", "en"):
            s["ui"] = raw["ui"]
        if raw.get("style") in STYLES or raw.get("style") == "auto":
            s["style"] = raw["style"]
        if "speed" in raw:
            s["speed"] = max(0.01, min(float(raw["speed"]), 1.0))
        if "fps" in raw:
            s["fps"] = max(0.5, min(float(raw["fps"]), 12.0))
        if raw.get("cuts") in ("off", "random", "every"):
            s["cuts"] = raw["cuts"]
        if "change_beats" in raw:
            s["change_beats"] = max(2, min(int(raw["change_beats"]), 128))
        if "paused" in raw:
            s["paused"] = bool(raw["paused"])
        if "system" in raw:
            s["system"] = bool(raw["system"])
        if isinstance(raw.get("system_device"), str):
            s["system_device"] = raw["system_device"][:200]
        if "sens" in raw:
            s["sens"] = max(0.2, min(float(raw["sens"]), 4.0))
    except (TypeError, ValueError):
        pass
    return s


def free_gib() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        used, total = (float(x) for x in out.splitlines()[0].split(","))
        return (total - used) / 1024
    except Exception:
        return 99.0


# ---------------------------------------------------------------- loading Jeveration with less graphics memory
# The same loading as NVAI-open 1.2.0 (server/workers/jeveration_worker.py): the image head and the decoder compute
# under autocast(bfloat16) anyway, so their linear layers go to the card in bfloat16; Qwen's word table stays in system
# RAM and goes onto the card as a copy only when there is room. The pixels are the same as with the project's pipeline.

def _load(torch):
    import warnings

    from jeveration import pipeline as jp

    class CpuEmbedding(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.table = weight.detach().to("cpu")
            self.on_gpu = None

        @property
        def weight(self):
            return self.table

        def forward(self, ids):
            if self.on_gpu is not None and self.on_gpu.device == ids.device:
                return torch.nn.functional.embedding(ids, self.on_gpu)
            return torch.nn.functional.embedding(ids.to("cpu"), self.table).to(ids.device)

    def linear_bf16(module):
        for m in module.modules():
            if isinstance(m, torch.nn.Linear) and m.weight.dtype == torch.float32:
                m.to(torch.bfloat16)

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    lm, visual = jp.load_backbone(str(MODELS / "qwen3.5-4b"), torch.bfloat16)
    lm.embed_tokens = CpuEmbedding(lm.embed_tokens.weight)
    model = jp.Jeveration(lm, visual).eval()
    linear_bf16(model.head)
    vis, model.visual = model.visual, None
    try:
        model.to(dev)
    finally:
        model.visual = vis
    left = jp.fix_kernel_configs()
    if left:
        warnings.warn(f"{len(left)} linear-attention kernel(s) keep their autotuning")
    lat_mean, lat_std = model.load_weights(str(MODELS / "jeveration" / "jeveration.pt"))
    tok = jp.load_text_tokenizer(str(MODELS / "qwen3.5-4b"))
    codec = jp.ImageCodec(str(MODELS / "tatitok"), str(MODELS / "clip"))
    codec.load_decoder(str(MODELS / "jeveration" / "decoder512.pt"))
    linear_bf16(codec.decoder)
    codec.to(dev)
    model.set_codebook(codec.codebook, lat_mean, lat_std)
    pipe = jp.JeverationPipeline.__new__(jp.JeverationPipeline)
    pipe.device, pipe.model, pipe.codec = dev, model, codec
    pipe.ptok, pipe.sptok = jp.PromptTokenizer(tok), jp.SourcePromptTokenizer(tok)
    # the CLIP text of the decoder only changes with the prompt: compute it once per prompt
    original, cache = codec.text_guidance, {}

    def text_guidance(texts):
        key = tuple(texts)
        if key not in cache:
            cache.clear()
            cache[key] = original(texts)
        return cache[key]

    codec.text_guidance = text_guidance
    torch.cuda.empty_cache()
    emb = lm.embed_tokens
    if free_gib() >= emb.table.numel() * emb.table.element_size() / 2**30 + 0.6:
        emb.on_gpu = emb.table.to(dev)
    return pipe


# ---------------------------------------------------------------- the engine

class Engine:
    """Everything that touches torch for Jeveration runs in this one thread (PyTorch on Windows keeps memory of
    finished threads)."""

    def __init__(self):
        self.lock = threading.Condition()
        self.settings = dict(DEFAULTS)
        self.features = {"energy": 0.0, "bass": 0.0, "mid": 0.0, "treble": 0.0, "bpm": 0.0, "beats": 0}
        self.frame = None           # bytes, raw RGB
        self.frame_id = 0
        self.info = {"state": "starting", "error": None, "ms": None, "gen_fps": None, "prompt": "", "shown": "",
                     "source": "", "table_on_gpu": None, "load_s": None}
        self._subject = None
        self._subject_since = 0
        self._beats_at_subject = 0
        self._subject_beats = 8     # how many beats the current subject stays (drawn at random)
        self._base = None           # the subject as listed, before colour and material were added
        self._recent = []           # the last subjects: not again right away
        self._var_key = None        # the subject the current variation belongs to
        self._var_subject = ""      # ... with its colour and material
        self._var_look = None       # ... and its look
        self._revary = False        # a cut: the same subject in another variation
        self._used = collections.deque(maxlen=200)   # the last variations: none of them again
        self._event = None          # the word or sound on screen: (when, rank, kind, subject, shown since)
        self.last_viewer = 0.0      # when a page last asked for a picture: without a viewer the GPU stays idle
        self.last_beat_at = 0.0     # the last beat the page reported
        self.last_page = 0.0        # when a page last asked for the status (open, maybe still on the start screen)
        self.on_ready = None        # called once everything is loaded and a first picture is drawn
        threading.Thread(target=self._run, daemon=True, name="jeveration").start()

    # ---- called from HTTP threads
    def update_settings(self, raw):
        with self.lock:
            self.settings = clean(raw, self.settings)
            s = dict(self.settings)
        if SYSAUDIO:
            SYSAUDIO.sens = s["sens"]
        return s

    def update_features(self, raw):
        with self.lock:
            for k in ("energy", "bass", "mid", "treble", "bpm"):
                try:
                    self.features[k] = max(0.0, min(float(raw.get(k, self.features[k])), 400.0))
                except (TypeError, ValueError):
                    pass
            try:
                n = max(0, min(int(raw.get("beats", 0)), 16))
                self.features["beats"] += n
                if n:
                    self.last_beat_at = time.time()
            except (TypeError, ValueError):
                pass

    def wait_frame(self, after, timeout=2.0):
        with self.lock:
            self.last_viewer = time.time()
            self.lock.notify_all()
            self.lock.wait_for(lambda: self.frame_id > after and self.frame is not None, timeout)
            return self.frame_id, self.frame, dict(self.info)

    # ---- the director: which picture to draw
    def _random_subject(self, s, f, ears):
        """between words and sounds: my subjects at random, else those of the music style, else by energy; a new one
        every change_beats beats (or after 20 s without beats)"""
        if s["subjects"]:
            pool = s["subjects"]
        elif s["order"] == "none":
            pool = [FALLBACK_SUBJECT]
        else:
            theme = THEMES.get(ears.get("music") or "")
            pool = theme[0] if theme else SUBJECTS["calm" if f["energy"] < 0.25 else ("drive" if f["energy"] < 0.6 else "high")]
        beats = f["beats"]
        stale = (self._subject is None or beats - self._beats_at_subject >= self._subject_beats
                 or (time.time() - self._subject_since > 12 and beats == self._beats_at_subject))
        if stale or self._base not in pool:
            fresh = [x for x in pool if x not in self._recent] or [x for x in pool if x != self._base] or pool
            self._base = random.choice(fresh)
            self._recent = (self._recent + [self._base])[-min(8, max(1, len(pool) - 2)):]
            self._subject = self._base
            self._subject_since, self._beats_at_subject = time.time(), beats
            n = s["change_beats"]
            self._subject_beats = random.randint(max(1, n // 2), max(2, n * 3 // 2))
        return self._subject

    def _pick_event(self, ears, now, sounds=True):
        """the word or sound to show: the newest one, but each stays at least MIN_HOLD_S. Speech ranks first: the own
        word (4) before words sung in the music (3), then animals (2), then other noises (1). A lower rank does not push
        away a higher one younger than BLOCK_S, and one that had to wait too long is dropped."""
        events = []
        if ears.get("word"):
            events.append((ears["word_at"], 4, "speech", ears["word"]))
        if ears.get("lyric"):
            # sung in the music: below the user's own word, above the noises
            events.append((ears["lyric_at"], 3, "lyric", ears["lyric"]))
        if sounds and ears.get("sound"):
            events.append((ears["sound_at"], ears.get("sound_rank", 1), "sound", ears["sound"]))
        cur = self._event
        for ev in sorted(events):
            if cur is not None:
                if ev[0] <= cur[0] or now - cur[4] < MIN_HOLD_S or now - ev[0] > STALE_S:
                    continue
                if ev[1] < cur[1] and now - cur[0] < BLOCK_S:
                    continue
            cur = (*ev, now)
        self._event = cur
        if cur is None or now - cur[0] >= (WORD_HOLD_S if cur[2] in ("speech", "lyric") else SOUND_HOLD_S):
            return None
        return cur

    def _pick_look(self, s, ears):
        """the look: the one chosen, or on auto one that fits the music style, another one each time"""
        if s["style"] != "auto":
            return s["style"]
        theme = THEMES.get(ears.get("music") or "")
        looks = theme[1] if theme else [k for k in STYLES if k not in ("none", "photo")]
        return random.choice([x for x in looks if x != self._var_look] or looks)

    def _prompt(self, s, f):
        ears = EARS.snapshot() if EARS else {}
        ev = None if s["order"] == "none" else self._pick_event(ears, time.time(), sounds=s["order"] == "all")
        if ev:
            kind, shown = ev[2], ev[3]
            base = ((f"a glowing {shown}" if " " not in shown else f"glowing {shown}")
                    if kind in ("speech", "lyric") else shown)
        else:
            kind = "mine" if s["subjects"] else "music"
            base = shown = self._random_subject(s, f, ears)
        # Jeveration draws nearly the same picture for the same words (a new seed mostly turns it: the same skull came
        # again and again), so every time a subject comes, and on every cut, it gets another colour, material and look.
        # The user's own subjects stay as written, only their look changes.
        if (kind, base) != self._var_key or self._revary:
            self._var_key, self._revary = (kind, base), False
            for _ in range(8):
                look = self._pick_look(s, ears)
                subject = base if kind == "mine" else vary(base, material=not STYLES[look].startswith("made of"))
                if (subject, look) not in self._used:
                    break
            self._var_subject, self._var_look = subject, look
            self._used.append((subject, look))
        style = STYLES[self._var_look]
        self.info.update(source=kind, shown=shown)
        return self._var_subject, (f"{self._var_subject}, {style}" if style else self._var_subject)

    # ---- the loop
    def _run(self):
        try:
            import torch
            from jeveration.images import to_uint8
            from jeveration.random_state import sample_random_state

            t0 = time.perf_counter()
            if EARS:
                # Whisper and CLAP first: their graphics memory has to be in place before Jeveration decides where
                # its word table goes
                self.info["state"] = "loading listeners"
                try:
                    EARS.preload()
                except Exception:
                    traceback.print_exc()   # the pictures do not need the ears
            self.info["state"] = "loading"
            need = 11.7
            free = free_gib()
            if free < need:
                raise RuntimeError(t(
                    f"Nur {free:.1f} GB Grafikspeicher sind frei, Jeveration braucht etwa {need} GB. Spiele oder "
                    f"andere KI-Programme schließen und Jeveration-VJ neu starten.".replace(".", ",", 2),
                    f"Only {free:.1f} GB of graphics memory are free, Jeveration needs about {need} GB. Close games "
                    f"or other AI apps and restart Jeveration-VJ."))
            pipe = _load(torch)
            m, dev = pipe.model, pipe.device
            self.info.update(state="warming up", table_on_gpu=pipe.model.lm.embed_tokens.on_gpu is not None)

            def new_state():
                g = torch.Generator(device=dev).manual_seed(random.randrange(2**31))
                return sample_random_state(m.mask_emb, m.codebook_std, 1, g)

            def render(ids, mask, st, tt, text, code_seed):
                logits = m.code_logits(ids, mask, st, tt, None, True)
                probs = torch.softmax(logits.float(), -1)
                g = torch.Generator(device=dev).manual_seed(code_seed)
                codes = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=g).view(1, m.n_tok)
                return to_uint8(pipe.codec.decode(codes, [text]))[0]

            prompt_key, ids, mask, code_seed = None, None, None, 0
            sa, ta = new_state()
            sb, tb = new_state()
            alpha = 0.0
            last_beats, times = 0, []
            # one picture before anyone watches: Triton translates its kernels on the first call (about 3 s)
            with torch.inference_mode():
                warm = "a glowing crystal, " + STYLES["space"]
                wi, wm = pipe.ptok([warm])
                render(wi.to(dev), wm.to(dev), sa, ta, warm, 1)
            with self.lock:
                self.info.update(state="ready", load_s=round(time.perf_counter() - t0, 1))
            if self.on_ready:
                threading.Thread(target=self.on_ready, daemon=True).start()
            with torch.inference_mode():
                while True:
                    with self.lock:
                        s, f = dict(self.settings), dict(self.features)
                    no_viewer = time.time() - self.last_viewer > VIEWER_TIMEOUT
                    idle = s["paused"] or no_viewer
                    if EARS:
                        EARS.lang = None if s["lang"] == "auto" else s["lang"]
                        EARS.prefer = s["ui"]
                        EARS.beat_at = self.last_beat_at
                        EARS.want(voice=not idle and s["order"] != "none", sounds=s["order"] == "all",
                                  music=not idle and (s["order"] != "none" or s["style"] == "auto"),
                                  lyrics=not idle and s["order"] != "none" and s["system"])
                    if SYSAUDIO:
                        SYSAUDIO.set(s["system_device"] if s["system"] and not no_viewer else None)
                    if idle:
                        # paused, or no page open: draw nothing (other programs keep the GPU to themselves)
                        with self.lock:
                            self.info["state"] = "paused" if s["paused"] else "waiting for a viewer"
                            self.lock.wait(0.5)
                        continue
                    start = time.perf_counter()
                    new_beats = f["beats"] - last_beats
                    last_beats = f["beats"]
                    cut = new_beats > 0 and (s["cuts"] == "every" or (s["cuts"] == "random" and random.random() < 0.33))
                    if cut:
                        self._revary = True
                    subject, text = self._prompt(s, f)
                    if text != prompt_key:
                        prompt_key = text
                        ids, mask = pipe.ptok([text])
                        ids, mask = ids.to(dev), mask.to(dev)
                        code_seed = random.randrange(2**31)
                    if cut:
                        # a cut: straight to a new picture of the same subject (a new morph target alone did not
                        # show, the picture only started to drift); a new code seed makes it look different again
                        sa, ta = new_state()
                        sb, tb = new_state()
                        alpha = 0.0
                        code_seed = random.randrange(2**31)
                    # louder music morphs faster
                    alpha += s["speed"] * (0.6 + 1.2 * min(f["energy"], 1.0))
                    while alpha >= 1.0:
                        sa, ta = sb, tb
                        sb, tb = new_state()
                        alpha -= 1.0
                    st, tt = (1 - alpha) * sa + alpha * sb, (1 - alpha) * ta + alpha * tb
                    img = render(ids, mask, st, tt, text, code_seed)
                    ms = (time.perf_counter() - start) * 1000
                    with self.lock:
                        self.frame = np.ascontiguousarray(img).tobytes()
                        self.frame_id += 1
                        times.append(time.perf_counter())
                        times[:] = times[-20:]
                        gen_fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 else None
                        self.info.update(state="running", ms=round(ms), prompt=text,
                                         gen_fps=round(gen_fps, 2) if gen_fps else None)
                        self.lock.notify_all()
                    rest = 1.0 / s["fps"] - (time.perf_counter() - start)
                    if rest > 0:
                        time.sleep(rest)
        except Exception as e:
            traceback.print_exc()
            with self.lock:
                self.info.update(state="error", error=str(e))
                self.lock.notify_all()


ENGINE: Engine | None = None
EARS: Ears | None = None
SYSAUDIO: SystemAudio | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode("utf-8"))

    def _live(self):
        """the system audio's levels and beats as server-sent events, about 60 per second while it plays"""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = -1
        try:
            while True:
                seq, d = SYSAUDIO.wait_next(seq, 1.0)
                self.wfile.write(b"data: " + json.dumps(d).encode("utf-8") + b"\n\n")
                self.wfile.flush()
        except OSError:   # the page went away
            return

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, (APP / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/status":
            if "page=1" in u.query:   # the page itself (other callers do not count as an open page)
                ENGINE.last_page = time.time()
            with ENGINE.lock:
                return self._json({"boot": BOOT, "settings": ENGINE.settings, "features": ENGINE.features, **ENGINE.info,
                                   "frame": ENGINE.frame_id, "styles": list(STYLES),
                                   "ears": EARS.snapshot() if EARS else None})
        if u.path == "/live" and SYSAUDIO:
            return self._live()
        if u.path == "/devices":
            try:
                return self._json({"outputs": output_devices()})
            except Exception as e:
                return self._json({"outputs": [], "error": str(e)[:200]})
        if u.path == "/frame":
            after = int((urllib.parse.parse_qs(u.query).get("after") or ["0"])[0] or 0)
            fid, frame, info = ENGINE.wait_frame(after)
            if frame is None or fid <= after:
                return self._send(204, b"")
            return self._send(200, frame, "application/octet-stream", {
                "X-Frame": str(fid), "X-Size": str(SIZE), "X-Ms": str(info.get("ms") or ""),
                "X-Prompt": urllib.parse.quote(info.get("prompt") or ""), "X-Source": info.get("source") or "",
                "X-Shown": urllib.parse.quote(info.get("shown") or "")})
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(n, 4_000_000)) if n else b""
        if self.path == "/audio":
            kind = self.headers.get("X-Kind") or "voice"
            kind = kind if kind in ("voice", "music", "both") else "voice"
            # with the system audio on, the music comes from there (it holds the demo beat as well)
            if SYSAUDIO and SYSAUDIO.live.get("active") and kind != "voice":
                kind = "voice" if kind == "both" else None
            if EARS and kind:
                try:
                    EARS.push(body, int(self.headers.get("X-Rate") or 48000), kind)
                except ValueError:
                    pass
            return self._json({"ok": True})
        try:
            data = json.loads(body or b"{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        if self.path == "/settings":
            return self._json(ENGINE.update_settings(data))
        if self.path == "/features":
            ENGINE.update_features(data)
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


def main():
    global ENGINE, EARS, SYSAUDIO
    import webbrowser

    url = f"http://127.0.0.1:{PORT}/"
    try:
        srv = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        print(t(f"Port {PORT} ist belegt: Läuft Jeveration-VJ schon? Das andere Fenster schließen.",
                f"Port {PORT} is in use: is Jeveration-VJ running already? Close the other window."), flush=True)
        sys.exit(1)
    import torch
    EARS = Ears(ROOT / "models", "cuda" if torch.cuda.is_available() else "cpu")
    SYSAUDIO = SystemAudio(EARS)
    ENGINE = Engine()
    if "--open" in sys.argv:
        def ready():
            print(t(f"Bereit: {url}", f"Ready: {url}"), flush=True)
            if time.time() - ENGINE.last_page > 3:   # not when a page is open already
                webbrowser.open(url)
        ENGINE.on_ready = ready
    print(t(f"Jeveration-VJ lädt Whisper, CLAP und Jeveration (beim ersten Start 30 bis 60 s). Die Seite öffnet sich "
            f"von selbst, sobald alles bereit ist: {url}",
            f"Jeveration-VJ is loading Whisper, CLAP and Jeveration (30 to 60 s at the first start). The page opens by "
            f"itself once everything is ready: {url}"), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
