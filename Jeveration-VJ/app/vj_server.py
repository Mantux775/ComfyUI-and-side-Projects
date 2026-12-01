"""Jeveration-VJ: live visuals for music, words and sounds, drawn by Jeveration (one pass per 512 x 512 picture).

The GPU thread draws pictures in a loop and morphs between them: Jeveration starts every picture from a random state
(128 tokens, 60 % masked, the rest codebook entries, a little noise). Mixing the states of two seeds linearly gives
pictures in between that change step by step, so a seed walk turns into a smooth animation (measured on an RTX 5060 Ti:
85 ms per picture with CUDA graphs, see GraphRenderer and PERFORMANCE.md; 128 ms the plain way). The browser shows each new picture with a crossfade and adds warp, spin, zoom, flash and
kaleidoscope at 60 fps (index.html). Spoken words and sounds become the subject (listen.py), in between the user's
own subjects or those of the music style come at random.

Endpoints: GET / (the page), GET /frame?after=N (long poll: the next picture as raw RGB, 512 x 512), GET /status,
POST /settings (JSON), POST /features (beats and levels, merged by the page), POST /audio (16-bit PCM, headers X-Rate
and X-Kind: voice from the microphone, music from the room without system audio). The sound of this PC is recorded here (capture.py):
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
sys.path.insert(0, str(APP))   # started with python -I (the start file does that), the app folder is not on the path
PORT = int(os.environ.get("VJ_PORT", "8136"))
MODEL_ROOT = Path(os.environ.get("VJ_MODEL_ROOT", ROOT / "models"))   # own downloads; VJ_MODELS: a Jeveration folder
PARK_AFTER_S = float(os.environ.get("VJ_PARK_AFTER_S", "300"))      # no page that long: free the graphics memory
GRAPHS = os.environ.get("VJ_GRAPHS", "1") != "0"   # 0: every picture the plain way, without CUDA graphs (GraphRenderer)

import models as modelfiles  # noqa: E402


def _code_dir() -> Path:
    """Jeveration's inference code: VJ_JEVERATION_CODE, the copy the setup puts next to the app, or NVAI-open's"""
    if os.environ.get("VJ_JEVERATION_CODE"):
        return Path(os.environ["VJ_JEVERATION_CODE"])
    for c in [ROOT / "code"] + [d / "jeveration" / "code" for d in modelfiles._nvai_data()]:
        if (c / "jeveration" / "pipeline.py").is_file():
            return c
    return ROOT / "code"


CODE = _code_dir()
if os.environ.get("VJ_TORCH_SITE"):
    sys.path.append(os.environ["VJ_TORCH_SITE"])
sys.path.insert(0, str(CODE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402

from capture import SystemAudio, output_devices  # noqa: E402
from listen import COLORS, MATERIALS, Ears  # noqa: E402
from themes import CREATURES, THEMES, depict, plural, similar_thing, subject_for, swap_thing  # noqa: E402
from words import CARRIERS, CREATURE_WORDS, VARIANTS  # noqa: E402
from listen import unknown_thing  # noqa: E402

VERSION = "1.5.4"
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
DEFAULTS = {
    "order": "speech",        # what becomes the subject: speech = speech, then my subjects at random (the default:
                              # sounds misfired in music); all = speech, then sounds, then my subjects; none = no
                              # words at all, Whisper off the card: the music's subjects (or my own)
    "subjects": [],           # my subjects (one per line in the page): between words and sounds they come at random
    "style": "auto",          # the look; auto follows the music style
    "speed": 0.2,             # morph progress per 0.2 s (1 = a new seed every 0.2 s), the same at any picture rate
    "fps": 8.0,               # pictures per second to aim for, up to 30 for faster cards (an RTX 5060 Ti draws up to
                              # about 11.5 with CUDA graphs; 8 leaves the card room for the ears)
    "cuts": "random",         # jump to a new picture on a beat: off, random (about every third beat) or every
    "change_beats": 6,        # a new subject after about so many beats (at random between half and one and a half)
    "paused": False,
    "ui": "en",               # the page's language, de or en
    "system": False,          # also record what plays on this PC (capture.py)
    "system_device": "",      # the output device to record; empty = the default one
    "sens": 1.0,              # sensitivity of the level analysis of the system audio
}
MIN_HOLD_S = 3.0      # a subject stays at least this long, a recognized word or sound as well as the music's (1 s felt
                      # too fast); a word of a higher rank (the user's own before a sung one) still comes at once
BLOCK_S = 6.0         # a noise (not an animal) does not push away a word or an animal younger than this
STALE_S = 4.0         # an event that had to wait longer than this is dropped (it may wait MIN_HOLD_S)
CUT_GAP_S = 2.0       # random cuts at least this far apart (two on neighbouring beats were hectic); "every" stays as is
MORPH_SHARE = 0.35    # this share of the music's new subjects is a similar one that morphs out of the last (it looks
                      # great, but not too often)
READ_WAIT_S = 0.4     # the longest the next picture waits for a reading of the ears
# without anything new the music takes over again after this long; the microphone is a companion, its word comes
# briefly, the music's subjects are what the show is about
HOLD_S = {"speech": 5.0, "lyric": 8.0, "sound": 8.0}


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
        if raw.get("ui") in ("de", "en"):
            s["ui"] = raw["ui"]
        if raw.get("style") in STYLES or raw.get("style") == "auto":
            s["style"] = raw["style"]
        if "speed" in raw:
            s["speed"] = max(0.01, min(float(raw["speed"]), 1.0))
        if "fps" in raw:
            s["fps"] = max(0.5, min(float(raw["fps"]), 30.0))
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


# graphics memory the ears take only while they work (the voice separation and Whisper fetch their working memory
# when they compute): kept free before Jeveration's word table goes onto the card. With 0.6 GB only, the card ran
# over 16 GB, Windows moved memory to the RAM, and everything slowed down to 0.8 pictures/s.
EAR_RESERVE_GIB = 1.0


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

def merge_lora(torch, model) -> int:
    """Jeveration's LoRA adapters (rank 256 on every linear layer of the backbone, kept in fp32: 1.82 GB on the card,
    and two extra fp32 matrix products per layer for every picture) folded into the backbone's bf16 weights once:
    W' = W + scale * B A. The same network, rounded once to bf16. Returns how many layers."""
    from jeveration.backbone import LoRALinear
    n = 0
    with torch.no_grad():
        for parent in list(model.lm.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    w = child.base.weight
                    delta = (child.lora_B.float() @ child.lora_A.float()) * child.scale
                    w.copy_((w.float() + delta.to(w.device)).to(w.dtype))
                    setattr(parent, name, child.base)
                    n += 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n


def _load(torch, dirs: dict, merge: bool = True):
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

    def rest_bf16(module):
        """all other fp32 weights too (convolutions, attention projections, embeddings), except the norms, which
        autocast keeps in fp32: autocast computes them in bf16 anyway. 0.36 GB less with the CLIP text tower, the
        pictures 50 to 56 dB PSNR from before (invisible in 8 bit)"""
        norms = (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.BatchNorm2d)
        for m in module.modules():
            if not isinstance(m, norms):
                for p in m.parameters(recurse=False):
                    if p.dtype == torch.float32:
                        p.data = p.data.to(torch.bfloat16)

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    lm, visual = jp.load_backbone(str(dirs["qwen"]), torch.bfloat16)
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
    lat_mean, lat_std = model.load_weights(str(dirs["jeveration"] / "jeveration.pt"))
    if merge:
        merge_lora(torch, model)
    tok = jp.load_text_tokenizer(str(dirs["qwen"]))
    codec = jp.ImageCodec(str(dirs["tatitok"]), str(dirs["clip"]))
    codec.load_decoder(str(dirs["jeveration"] / "decoder512.pt"))
    rest_bf16(codec.decoder)
    codec.clip.to(torch.bfloat16)      # the CLIP text tower: once per prompt (cached), its output goes on in fp32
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
    pipe.tg_cache = cache
    torch.cuda.empty_cache()
    if not GRAPHS:
        table_to_gpu(torch, pipe)
    return pipe


def table_to_gpu(torch, pipe) -> None:
    """Qwen's word table (1.27 GB) as a copy on the card, when there is room: the plain way looks the prompt's words up
    for every picture. The graphs look them up once per prompt, the table stays in RAM and the card keeps the room."""
    emb = pipe.model.lm.embed_tokens
    if emb.on_gpu is None and free_gib() >= emb.table.numel() * emb.table.element_size() / 2**30 + 0.6 + (
            EAR_RESERVE_GIB if EARS else 0):
        emb.on_gpu = emb.table.to(pipe.device)


def cutout_alpha(torch, img, rounds=None):
    """The subject's alpha for the cut-out: the soft key on brightness (the prompts ask for a pure black background), but
    only where that black is connected to the border of the picture: dark parts inside the subject (eye sockets, a
    black cat, shadows) stay opaque; with the key alone they turned transparent. A flood fill from the border over the
    dark blocks of a 128 x 128 grid (a block is dark only when all of it is, so thin bright lines hold), on the GPU.
    rounds None: grow until nothing changes (checked every 16 rounds, at most 256); a number: exactly that many rounds
    without a check, for a recorded CUDA graph. 256 gives the same alpha (once grown out, it stays; 43 to 74 rounds
    were needed on 16 test pictures)."""
    F = torch.nn.functional
    lum = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    key = ((lum - 0.035) / (0.2 - 0.035)).clamp(0, 1)
    key = key * key * (3 - 2 * key)
    dark = (F.max_pool2d(lum, 4) < 0.2).float()
    bg = torch.zeros_like(dark)
    bg[..., 0, :] = 1
    bg[..., -1, :] = 1
    bg[..., :, 0] = 1
    bg[..., :, -1] = 1
    bg *= dark
    if rounds is None:
        for i in range(256):
            grown = F.max_pool2d(bg, 3, 1, 1) * dark
            if i % 16 == 15 and torch.equal(grown, bg):
                break
            bg = grown
    else:
        for _ in range(rounds):
            bg = F.max_pool2d(bg, 3, 1, 1) * dark
    bg = F.interpolate(bg, size=lum.shape[-2:], mode="bilinear", align_corners=False)
    return key + (1 - key) * (1 - bg)


class GraphRenderer:
    """A picture as two recorded CUDA graphs instead of about 3600 single kernel launches from Python.

    Handing the backbone's 2300 small kernels to the GPU one by one took Python about as long as the GPU needed to
    compute them, so the card kept waiting (RTX 5060 Ti: the backbone 85 ms the plain way, 50 ms as a
    graph). The graphs run the very same kernels in the same order: the pictures are the same bit for bit.
    - the backbone pass with the image head, the code heads and the softmax: one graph per prompt length (the masks and
      rotary positions depend on nothing else; the prompt's word embeddings are looked up once per prompt and copied in)
    - in between, the codes are drawn as before (a generator with the picture's code seed)
    - the decoder with the cut-out: one graph (the flood fill with 256 fixed rounds, see cutout_alpha)
    A new prompt length is computed once the plain way (that run gives the picture), then recorded. The graphs hold the
    addresses of the weights: before the weights move (parking), reset() drops them all. A failed recording draws the
    picture the plain way; after three failures only the plain way is used."""

    MAX_PLANS = 48   # recorded prompt lengths kept (VJ prompts have 30 to 47 tokens, the user's own subjects more)
    # recorded ahead while nobody watches (a new length costs about 0.4 s once): the lengths of 3000 prompts as
    # Engine._prompt builds them, most frequent first; these 14 cover 99.6 % of them
    PRERECORD = (35, 36, 34, 37, 38, 33, 39, 32, 40, 31, 41, 42, 43, 44)

    def __init__(self, torch, pipe):
        self.torch, self.pipe, self.m, self.dev = torch, pipe, pipe.model, pipe.device
        self.failures, self.off = 0, False
        self.reset()

    def reset(self) -> None:
        self.plans = collections.OrderedDict()   # prompt length -> its recorded backbone pass
        self.dec = None                          # the recorded decoder pass
        self.stream = self.pool = None
        self.state = self.t = None               # the morph state and the masked share: one input for every graph
        self.text = self.emb = self.tg = None

    def failed(self, err: Exception) -> None:
        self.failures += 1
        self.off = self.failures >= 3
        traceback.print_exc()
        try:
            self.torch.cuda.synchronize()
        except Exception:
            pass
        self.reset()
        print(t(f"CUDA-Graph ging nicht ({type(err).__name__}); dieses Bild auf dem üblichen Weg"
                + ("; ab jetzt immer." if self.off else "."),
                f"CUDA graph failed ({type(err).__name__}); this picture the plain way" + ("; from now on always." if self.off else ".")),
              flush=True)

    def set_prompt(self, text: str, ids) -> None:
        """once per prompt: its word embeddings and the decoder's CLIP text"""
        torch = self.torch
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.emb = self.m.lm.embed_tokens(ids)
        self.tg = self.pipe.codec.text_guidance([text]).float()
        self.text = text

    def _record(self, body, arg):
        """body(arg) once the plain way (Triton compiles and tunes its kernels for a new shape; this run gives the
        picture), then recorded -> (graph, its static result, the result of the plain run)"""
        torch = self.torch
        if self.stream is None:
            self.stream, self.pool = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            first = body(arg)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        # thread_local: the ears keep using the card from their own threads while this thread records
        with torch.cuda.graph(graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"):
            out = body(arg)
        torch.cuda.synchronize()
        return graph, out, first

    def prerecord(self) -> bool:
        """the next prompt length of PRERECORD recorded ahead; False when there is nothing to do (all recorded, or no
        picture drawn yet since the last reset)"""
        torch = self.torch
        lp = next((n for n in self.PRERECORD if n not in self.plans), None)
        if self.off or lp is None or self.state is None or self.emb is None:
            return False
        keep = self.emb, self.text
        self.emb, self.text = torch.zeros(1, lp, keep[0].shape[2], dtype=keep[0].dtype, device=self.dev), None
        try:
            P = self._plan(lp)
            P["graph"], P["probs"], _ = self._record(self._decide, P)
        except Exception as e:
            self.failed(e)       # resets: the next picture looks its prompt up again
            return False
        self.emb, self.text = keep
        self.plans[lp] = P       # its "text" is None: the first prompt of this length copies its words in
        self.plans.move_to_end(lp, last=False)
        return True

    def _plan(self, lp: int) -> dict:
        """what backbone_forward computes before the layers, for a prompt of lp tokens (one prompt: no padding)"""
        from transformers.masking_utils import create_causal_mask
        torch, m, lm, dev = self.torch, self.m, self.m.lm, self.dev
        n = lp + m.n_tok
        x = torch.zeros(1, n, lm.config.hidden_size, dtype=self.emb.dtype, device=dev)   # only its shape and type count
        pos = torch.arange(n, device=dev).view(1, 1, -1).expand(4, 1, -1)
        block = torch.full((1, n), -1, dtype=torch.long, device=dev)
        block[:, n - m.n_tok:] = 0
        ones = torch.ones(1, n, dtype=torch.long, device=dev)
        full = create_causal_mask(config=lm.config, inputs_embeds=x, attention_mask=ones, past_key_values=None,
                                  position_ids=pos[0], block_sequence_ids=block)
        if isinstance(full, torch.Tensor) and full.dtype == torch.bool:
            full = full | torch.eye(n, dtype=torch.bool, device=dev)
        return {"emb": self.emb.clone(), "text": self.text, "pos": pos, "full": full,
                "linear": lm._update_linear_attn_mask(ones, None), "pe": lm.rotary_emb(x, pos[1:])}

    def _decide(self, P: dict):
        """decide(), code_logits() and the softmax of the plain render, the masks precomputed in P"""
        torch, m, lm = self.torch, self.m, self.m.lm
        types = lm.config.layer_types
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            state, tt = self.state.float(), self.t
            tc = (m.t_mlp(tt) + m.h_mlp(torch.zeros_like(tt)))[:, None]
            c = m.cond(tt)
            tail = (m.z_in(state) + m.z_pos + tc).to(P["emb"].dtype)
            h = torch.cat([P["emb"], tail], 1)
            for i, layer in enumerate(lm.layers[:lm.config.num_hidden_layers]):
                h = layer(h, position_embeddings=P["pe"], position_ids=P["pos"][0], past_key_values=None, use_cache=False,
                          attention_mask=P["linear"] if types[i] == "linear_attention" else P["full"])
            h = lm.norm(h)
            proj, u = m.head(h[:, -m.n_tok:].float(), state, c)
            logits = m.code_head(proj.float()) + m.code_wide(u.float())
        return torch.softmax(logits.float(), -1)

    def _decode(self, D: dict):
        """codec.decode() of the plain render, the clamp, the cut-out and the bytes for the page"""
        torch, codec = self.torch, self.pipe.codec
        z = codec.codebook[D["codes"]].float().permute(0, 2, 1).unsqueeze(2)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            img = codec.decoder(z, D["tg"]).float()
        img = img.clamp(0, 1)
        rgba = torch.cat([img, cutout_alpha(torch, img, rounds=256)], 1)
        return (rgba * 255).round().to(torch.uint8).permute(0, 2, 3, 1)[0].contiguous()

    def render(self, st, tt, code_seed: int):
        """the picture for the morph state st, tt and the code seed -> RGBA [512, 512, 4] uint8 (numpy)"""
        torch, m = self.torch, self.m
        if self.state is None:
            self.state, self.t = torch.empty_like(st), torch.empty_like(tt)
        self.state.copy_(st)
        self.t.copy_(tt)
        lp = self.emb.shape[1]
        P = self.plans.get(lp)
        if P is None:
            P = self._plan(lp)
            P["graph"], P["probs"], probs = self._record(self._decide, P)
            self.plans[lp] = P
            while len(self.plans) > self.MAX_PLANS:
                self.plans.popitem(last=False)
        else:
            self.plans.move_to_end(lp)
            if P["text"] != self.text:
                P["emb"].copy_(self.emb)
                P["text"] = self.text
            P["graph"].replay()
            probs = P["probs"]
        g = torch.Generator(device=self.dev).manual_seed(code_seed)
        codes = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=g).view(1, m.n_tok)
        D = self.dec
        if D is None:
            D = {"codes": codes.clone(), "tg": self.tg.clone(), "text": self.text}
            D["graph"], D["out"], out = self._record(self._decode, D)
            self.dec = D
        else:
            D["codes"].copy_(codes)
            if D["text"] != self.text:
                D["tg"].copy_(self.tg)
                D["text"] = self.text
            D["graph"].replay()
            out = D["out"]
        return out.cpu().numpy()


class Downloads:
    """the model download as a child process (models.py), with its progress for the page"""

    def __init__(self):
        self.lock = threading.Lock()
        self.info = {"running": False, "fraction": 0.0, "done_gb": 0.0, "total_gb": 0.0, "label": "", "error": None}

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.info)

    def start(self, groups: list[str]) -> None:
        with self.lock:
            if self.info["running"] or not groups:
                return
            self.info.update(running=True, error=None, fraction=0.0, done_gb=0.0, total_gb=0.0, label="")
        threading.Thread(target=self._run, args=(groups,), daemon=True, name="download").start()

    def _run(self, groups: list[str]) -> None:
        cmd = [sys.executable, "-I", "-X", "utf8", str(APP / "models.py"), "--models", str(MODEL_ROOT), "--progress"]
        for g in groups:
            cmd += ["--group", g]
        if os.environ.get("VJ_DOWNLOAD_ONLY_SMALL"):
            cmd += ["--only", "small"]   # tests: only the small files
        log = []
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for line in p.stdout:
                line = line.rstrip()
                if line.startswith("##P "):
                    parts = line.split(" ", 4)
                    with self.lock:
                        self.info.update(fraction=float(parts[1]), done_gb=round(int(parts[2]) / 1e9, 2),
                                         total_gb=round(int(parts[3]) / 1e9, 2), label=parts[4] if len(parts) > 4 else "")
                elif line.strip():
                    print("[download]", line, flush=True)
                    log = (log + [line])[-8:]
            code = p.wait()
            err = None if code == 0 else (log[-1] if log else f"exit {code}")
        except Exception as e:
            err = str(e)
        with self.lock:
            self.info.update(running=False, error=err)
        if ENGINE:
            with ENGINE.lock:
                ENGINE.lock.notify_all()


DOWNLOADS = Downloads()


# ---------------------------------------------------------------- the engine

class Engine:
    """Everything that touches torch for Jeveration runs in this one thread (PyTorch on Windows keeps memory of
    finished threads)."""

    def __init__(self):
        self.lock = threading.Condition()
        self.settings = dict(DEFAULTS)
        self.features = {"energy": 0.0, "bass": 0.0, "mid": 0.0, "treble": 0.0, "bpm": 0.0, "beats": 0, "drops": 0}
        self.frame = None           # bytes, raw RGBA (the alpha cuts the subject out)
        self.frame_id = 0
        self.info = {"state": "starting", "error": None, "ms": None, "gen_fps": None, "prompt": "", "shown": "",
                     "source": "", "table_on_gpu": None, "load_s": None}
        self._subject = None
        self._subject_since = 0
        self._beats_at_subject = 0
        self._subject_beats = 8     # how many beats the current subject stays (drawn at random)
        self._base = None           # the subject as listed, before colour and material were added
        self._recent = collections.deque(maxlen=60)   # the things of the last subjects: not again right away
        self._seen = collections.deque(maxlen=2000)   # the music's subjects shown: none of them exactly again
        self._seen_set = set()
        self._mode = None
        self._force_new = False     # a drop: a new subject right away
        self._var_key = None        # the subject the current variation belongs to
        self._var_subject = ""      # ... with its colour and material
        self._var_look = None       # ... and its look
        self._looks = collections.deque(maxlen=2)   # the last looks: not again right away
        self._revary = False        # a cut: the same subject in another variation
        self._morph = None          # the next subject is a similar one: ("thing", old, new) or ("look",)
        self._morphing = False      # this picture morphs into a similar subject: no cut, the same code seed
        self._fresh = False         # a new recognition became the event (also of the same word as before)
        self._recut = False         # ... of the same thing as shown: another version from new random states
        self._variants = {}         # per picture with alternatives (words.VARIANTS): the last ones drawn
        self._used = collections.deque(maxlen=200)   # the last variations: none of them again
        self._event = None          # the word or sound on screen: (when, rank, kind, subject, shown since)
        self.last_viewer = 0.0      # when a page last asked for a picture: without a viewer the GPU stays idle
        self.ready_at = 0.0         # when loading was done: parking counts from then too (before, a fresh start parked
                                    # at once, the first Start waited for the wake-up and nothing was recorded ahead)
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
                # a drop the page heard (the energy jumped after a quieter stretch): a new subject and a cut
                self.features["drops"] += max(0, min(int(raw.get("drops", 0)), 4))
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
        own = s["subjects"]
        mode = "mine" if own else "music"
        beats = f["beats"]
        now = time.time()
        stale = (self._subject is None
                 or (beats - self._beats_at_subject >= self._subject_beats and now - self._subject_since >= MIN_HOLD_S)
                 or (now - self._subject_since > 12 and beats == self._beats_at_subject))
        if stale or self._force_new or mode != self._mode or (own and self._base not in own):
            morph = (mode == "music" and self._mode == "music" and not self._force_new and self._recent
                     and random.random() < MORPH_SHARE)
            self._mode, self._force_new = mode, False
            key = None
            if mode == "mine":
                last = list(self._recent)[-min(60, max(1, len(own) * 2 // 3)):]
                self._base = key = random.choice([x for x in own if x not in last] or own)
            elif morph:
                # a similar subject that morphs out of the last one: another thing of the same kind in the same look,
                # or the same thing in another look (only when the look is free to change)
                old = self._recent[-1]
                new = similar_thing(old, set(self._recent))
                base = swap_thing(self._base, old, new) if new else ""
                if base and (s["style"] != "auto" or random.random() < 0.5):
                    self._base, key, self._morph = base, new, ("thing", old, new)
                elif s["style"] == "auto":
                    key, self._morph = old, ("look",)
            if key is None:
                # the music's subjects: the style's own list, its templates on any creature or thing, or anything of
                # the library (themes.py: thousands per style), the things of the last 60 not again
                self._base, key = subject_for(ears.get("music"), set(self._recent), self._seen_set)
            self._recent.append(key)
            if mode == "music":
                if len(self._seen) == self._seen.maxlen:
                    self._seen_set.discard(self._seen[0])
                self._seen.append(self._base)
                self._seen_set.add(self._base)
            self._subject = self._base
            self._subject_since, self._beats_at_subject = now, beats
            n = s["change_beats"]
            self._subject_beats = random.randint(max(1, n // 2), max(2, n * 3 // 2))
        return self._subject

    def _variant(self, thing: str, kind: str = "", family: str | None = None) -> str:
        """one of the pictures of a thing that has several (words.VARIANTS), not one of the last half again; the popup
        then shows the word sung and this picture ('feelings → northern lights'). A sung word the lists do not know
        comes carried by a thing at random ('a comet of destiny'): as it was, Jeveration wrote half of them as letters.
        Any other word or thing recognized comes in another way each time ('a neon dog', 'a glowing dog sleeping',
        themes.depict): the same words gave nearly the same picture, also from new random states."""
        options = VARIANTS.get(thing)
        if not options:
            if kind == "lyric" and unknown_thing(thing):
                used = self._variants.setdefault("carriers", collections.deque(maxlen=6))
                carrier = random.choice([c for c in CARRIERS if c not in used])
                used.append(carrier)
                return f"{carrier} of {thing}"
            if kind in ("lyric", "speech"):
                head = thing.split()[-1]
                creature = head in CREATURE_WORDS or head.rstrip("s") in CREATURE_WORDS or head in CREATURES
                used = self._variants.setdefault(("depict", thing), collections.deque(maxlen=4))
                for _ in range(8):        # not one of the last four ways again
                    pick = depict(thing, family, creature) or thing
                    if pick not in used:
                        break
                used.append(pick)
                return pick
            return thing
        # a picture comes again only after half of the others (at least two others when there are enough)
        n = len(options)
        used = self._variants.setdefault(thing, collections.deque(maxlen=max(min(2, n - 1), n // 2)))
        pick = random.choice([o for o in options if o not in used] or options)
        used.append(pick)
        return pick

    def _pick_event(self, ears, now, sounds=True):
        """the word or sound to show: the newest one, but each stays at least MIN_HOLD_S unless one of a higher rank
        comes. Speech ranks first: the own word (4) before words sung in the music (3), then animals (2), then other
        noises (1). A lower rank does not push away a higher one younger than BLOCK_S, and one that had to wait too long
        is dropped."""
        # (when, rank, kind, the thing, the word said or sung for it); once shown, when it was shown is added
        events = []
        if ears.get("word"):
            events.append((ears["word_at"], 4, "speech", ears["word"], ears.get("word_said") or ears["word"]))
        if ears.get("lyric"):
            # sung in the music: below the user's own word, above the noises ("" sung: only the song's theme)
            events.append((ears["lyric_at"], 3, "lyric", ears["lyric"], ears.get("lyric_word", "")))
        if sounds and ears.get("sound"):
            events.append((ears["sound_at"], ears.get("sound_rank", 1), "sound", ears["sound"], ears["sound"]))
        cur = self._event
        for ev in sorted(events):
            if cur is not None:
                if ev[0] <= cur[0] or now - ev[0] > STALE_S:
                    continue
                if now - cur[5] < MIN_HOLD_S and ev[1] <= cur[1]:
                    continue
                if ev[1] < cur[1] and now - cur[0] < BLOCK_S:
                    continue
            cur = (ev[0], ev[1], ev[2], self._variant(ev[3], ev[2], ears.get("music")), ev[4], now)
            self._fresh = True
        self._event = cur
        if cur is None or now - cur[0] >= HOLD_S.get(cur[2], 8.0):
            return None
        return cur

    def _pick_look(self, s, ears):
        """the look: the one chosen, or on auto one that fits the music style, another one each time"""
        if s["style"] != "auto":
            return s["style"]
        theme = THEMES.get(ears.get("music") or "")
        looks = theme[1] if theme else [k for k in STYLES if k not in ("none", "photo")]
        return random.choice([x for x in looks if x not in self._looks] or [x for x in looks if x != self._var_look]
                             or looks)

    def _prompt(self, s, f):
        ears = EARS.snapshot() if EARS else {}
        ev = None if s["order"] == "none" else self._pick_event(ears, time.time(), sounds=s["order"] == "all")
        if ev:
            kind, shown, said = ev[2], ev[3], ev[4]
            # a word as it came ('a glowing dog'), or already shown another way with its article ('a neon dog')
            base = ((shown if shown.startswith(("a ", "an ")) else
                     f"a glowing {shown}" if " " not in shown and not plural(shown) else f"glowing {shown}")
                    if kind in ("speech", "lyric") else shown)
        else:
            kind = "mine" if s["subjects"] else "music"
            base = shown = said = self._random_subject(s, f, ears)
        morph, self._morph = (self._morph if kind == "music" else None), None
        # Jeveration draws nearly the same picture for the same words (a new seed mostly turns it: the same skull came
        # again and again), so every time a subject comes, and on every cut, it gets another colour, material and look.
        # The user's own subjects stay as written, only their look changes. A word recognized again gets another
        # version too, and new random states (_recut): before, it kept its prompt and the picture hardly changed.
        fresh, self._fresh = self._fresh, False
        self._recut = fresh and (kind, base) == self._var_key
        if (kind, base) != self._var_key or self._revary or morph or fresh:
            last = self._var_key[0] if self._var_key else None
            self._var_key, self._revary = (kind, base), False
            subject = look = None
            if morph and last == "music" and self._var_subject:
                # a similar subject: only the thing changes (colour, material and look stay), or only the look. The
                # same random state and code seed then let the picture morph from one into the other.
                if morph[0] == "thing":
                    subject, look = swap_thing(self._var_subject, morph[1], morph[2]), self._var_look
                else:
                    fit = [x for x in (self._pick_look(s, ears) for _ in range(8))
                           if not ("made of" in self._var_subject and STYLES[x].startswith("made of"))]
                    subject, look = self._var_subject, (fit[0] if fit and fit[0] != self._var_look else None)
                self._morphing = bool(subject and look)
            if not (subject and look):
                for i in range(8):
                    look = self._pick_look(s, ears)
                    if i < 7 and "made of" in base and STYLES[look].startswith("made of"):
                        continue     # 'a hamster made of black iron, made of colorful smoke': two materials at once
                    subject = base if kind == "mine" else vary(
                        base, material=not STYLES[look].startswith("made of") and "made of" not in base)
                    if (subject, look) not in self._used:
                        break
            self._var_subject, self._var_look = subject, look
            self._looks.append(look)
            self._used.append((subject, look))
        style = STYLES[self._var_look]
        self.info.update(source=kind, shown=shown, said=said)
        return self._var_subject, (f"{self._var_subject}, {style}" if style else self._var_subject)

    # ---- the loop
    def _run(self):
        try:
            import torch
            from jeveration.images import to_uint8
            from jeveration.random_state import sample_random_state

            # the models: until they are there, the page offers the download
            self.on_missing_done = False
            while True:
                st = modelfiles.state(MODEL_ROOT)
                with self.lock:
                    self.info["models"] = st
                if st["jeveration"]["ok"] and st["ears"]["ok"]:
                    break
                with self.lock:
                    self.info["state"] = "models missing"
                if self.on_ready and not self.on_missing_done:
                    self.on_missing_done = True
                    threading.Thread(target=self.on_ready, daemon=True).start()
                with self.lock:
                    self.lock.wait(3.0)
            dirs = modelfiles.jeveration_dirs(MODEL_ROOT)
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
            # Jeveration takes about 8.7 GB on the card (Qwen's word table stays in RAM), plus room for the graphs and the
            # working memory of a picture; 11.7 GB were asked while the word table went onto the card as well
            need = 9.8
            free = free_gib()
            if free < need:
                raise RuntimeError(t(
                    f"Nur {free:.1f} GB Grafikspeicher sind frei, Jeveration braucht etwa {need} GB. Spiele oder "
                    f"andere KI-Programme schließen und Jeveration-VJ neu starten.".replace(".", ",", 2),
                    f"Only {free:.1f} GB of graphics memory are free, Jeveration needs about {need} GB. Close games "
                    f"or other AI apps and restart Jeveration-VJ."))
            pipe = _load(torch, dirs)
            m, dev = pipe.model, pipe.device
            graphs = GraphRenderer(torch, pipe) if GRAPHS else None

            def park():
                """nobody watches for a while: Jeveration into RAM, the ears let go, the graphics memory is free"""
                if graphs:
                    graphs.reset()      # the graphs hold the addresses of the weights that move now
                m.lm.embed_tokens.on_gpu = None
                vis, m.visual = m.visual, None
                try:
                    m.to("cpu")
                finally:
                    m.visual = vis
                pipe.codec.to("cpu")
                pipe.tg_cache.clear()
                if EARS:
                    EARS.park()
                import gc
                gc.collect()
                torch.cuda.empty_cache()

            def unpark():
                """a page is back: the ears first (their memory before the word table decides), then Jeveration"""
                if free_gib() < 9.8 + 2.2:      # Jeveration as when loading, and the ears (about 2 GB) come back first
                    raise MemoryError(t(f"Nur {free_gib():.1f} GB Grafikspeicher frei; ein anderes Programm braucht "
                                        f"ihn gerade.".replace(".", ",", 1),
                                        f"Only {free_gib():.1f} GB of graphics memory free; another program uses it."))
                if EARS:
                    try:
                        EARS.preload()
                    except Exception:
                        traceback.print_exc()
                vis, m.visual = m.visual, None
                try:
                    m.to(dev)
                finally:
                    m.visual = vis
                pipe.codec.to(dev)
                if not graphs or graphs.off:
                    table_to_gpu(torch, pipe)
            self.info.update(state="warming up", table_on_gpu=pipe.model.lm.embed_tokens.on_gpu is not None)

            def new_state():
                g = torch.Generator(device=dev).manual_seed(random.randrange(2**31))
                return sample_random_state(m.mask_emb, m.codebook_std, 1, g)

            def render(ids, mask, st, tt, text, code_seed):
                if graphs and not graphs.off:
                    try:
                        if graphs.text != text:
                            graphs.set_prompt(text, ids)
                        return graphs.render(st, tt, code_seed)
                    except Exception as e:
                        graphs.failed(e)
                        if graphs.off:
                            table_to_gpu(torch, pipe)
                # the plain way (the same picture, every kernel launched from Python)
                logits = m.code_logits(ids, mask, st, tt, None, True)
                probs = torch.softmax(logits.float(), -1)
                g = torch.Generator(device=dev).manual_seed(code_seed)
                codes = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=g).view(1, m.n_tok)
                img = pipe.codec.decode(codes, [text]).clamp(0, 1)
                rgba = torch.cat([img, cutout_alpha(torch, img)], 1)
                return (rgba * 255).round().to(torch.uint8).permute(0, 2, 3, 1)[0].cpu().numpy()

            prompt_key, ids, mask, code_seed = None, None, None, 0
            sa, ta = new_state()
            sb, tb = new_state()
            alpha = 0.0
            last_beats, last_drops, times = 0, 0, []
            parked = False
            # one picture before anyone watches: Triton translates its kernels on the first call (about 3 s)
            with torch.inference_mode():
                warm = "a glowing crystal, " + STYLES["space"]
                wi, wm = pipe.ptok([warm])
                render(wi.to(dev), wm.to(dev), sa, ta, warm, 1)
            with self.lock:
                self.info.update(state="ready", load_s=round(time.perf_counter() - t0, 1),
                                 graphs=bool(graphs and not graphs.off),
                                 table_on_gpu=m.lm.embed_tokens.on_gpu is not None)
                self.ready_at = time.time()
            last_pic = last_cut = 0.0
            changes, change = 0, ""
            if self.on_ready:
                threading.Thread(target=self.on_ready, daemon=True).start()
            with torch.inference_mode():
                while True:
                    with self.lock:
                        s, f = dict(self.settings), dict(self.features)
                    no_viewer = time.time() - self.last_viewer > VIEWER_TIMEOUT
                    idle = s["paused"] or no_viewer
                    if EARS:
                        EARS.beat_at = self.last_beat_at
                        EARS.want(voice=not idle and s["order"] != "none", sounds=s["order"] == "all",
                                  music=not idle and (s["order"] != "none" or s["style"] == "auto"),
                                  lyrics=not idle and s["order"] != "none" and s["system"])
                        if s["order"] == "none":
                            EARS.drop_whisper()     # no words at all: Whisper off the card
                    if SYSAUDIO:
                        SYSAUDIO.set(s["system_device"] if s["system"] and not no_viewer else None)
                    if idle:
                        # paused, or no page open: draw nothing (other programs keep the GPU to themselves); after a
                        # while without a page the graphics memory is freed as well
                        if no_viewer and not parked and time.time() - max(self.last_viewer, self.ready_at) > PARK_AFTER_S:
                            park()
                            parked = True
                            print(t("Grafikspeicher freigegeben (niemand schaut zu).",
                                    "Graphics memory freed (nobody is watching)."), flush=True)
                        elif not parked and graphs and graphs.prerecord():
                            with self.lock:
                                self.info.update(graph_lengths=len(graphs.plans))
                            continue    # one more prompt length recorded ahead (about 0.4 s); the next right away
                        with self.lock:
                            self.info["state"] = "parked" if parked else ("paused" if s["paused"] else "waiting for a viewer")
                            self.lock.wait(0.5)
                        continue
                    if parked:
                        with self.lock:
                            self.info.update(state="waking up", error=None)
                        try:
                            t_wake = time.perf_counter()
                            unpark()
                            parked = False
                            prompt_key = None
                            sa, ta = new_state()
                            sb, tb = new_state()
                            print(t(f"Wieder geladen in {time.perf_counter() - t_wake:.1f} s.",
                                    f"Loaded again in {time.perf_counter() - t_wake:.1f} s."), flush=True)
                        except MemoryError as e:
                            with self.lock:
                                self.info.update(state="parked", error=str(e))
                                self.lock.wait(3.0)
                            continue
                    start = time.perf_counter()
                    new_beats = f["beats"] - last_beats
                    last_beats = f["beats"]
                    cut = new_beats > 0 and (s["cuts"] == "every" or (
                        s["cuts"] == "random" and random.random() < 0.33 and start - last_cut >= CUT_GAP_S))
                    drop = f["drops"] != last_drops
                    if drop:
                        # a drop: a new subject and a cut to it at once
                        last_drops, cut, self._force_new = f["drops"], True, True
                    if cut:
                        self._revary = True
                    subject, text = self._prompt(s, f)
                    morphing, self._morphing = self._morphing, False
                    if self._recut:
                        # the same thing recognized again: from new random states, so it looks different, not the same
                        self._recut, cut = False, True
                    if morphing and not drop:
                        # a similar subject morphs out of the last one: no jump to new states, the same code seed, and
                        # no random cut right after it, so the morph can be seen
                        cut, last_cut = False, start
                    if text != prompt_key:
                        prompt_key = text
                        ids, mask = pipe.ptok([text])
                        ids, mask = ids.to(dev), mask.to(dev)
                        if not morphing:
                            code_seed = random.randrange(2**31)
                        # for the page's transitions (particles on a new subject, none on a morph): what changed
                        changes += 1
                        change = f"{changes}:{'morph' if morphing else 'cut' if cut else 'subject'}"
                    if cut:
                        last_cut = start
                        # a cut: straight to a new picture of the same subject (a new morph target alone did not
                        # show, the picture only started to drift); a new code seed makes it look different again
                        sa, ta = new_state()
                        sb, tb = new_state()
                        alpha = 0.0
                        code_seed = random.randrange(2**31)
                    # louder music morphs faster; the step counts per 0.2 s (the old 5 pictures/s), so the morph keeps
                    # its pace at any picture rate and only gets smoother with more pictures
                    dt = min(start - last_pic, 0.5) if last_pic else 0.2
                    last_pic = start
                    alpha += s["speed"] * (0.6 + 1.2 * min(f["energy"], 1.0)) * dt / 0.2
                    while alpha >= 1.0:
                        sa, ta = sb, tb
                        sb, tb = new_state()
                        alpha -= 1.0
                    st, tt = (1 - alpha) * sa + alpha * sb, (1 - alpha) * ta + alpha * tb
                    if EARS and EARS.reading:
                        # Whisper reads the song or a call: it gets the card for a moment, so the words come sooner
                        # (next to Jeveration a reading took 0.8 s, alone 0.25 s); the page keeps morphing meanwhile
                        t_wait = time.perf_counter()
                        while EARS.reading and time.perf_counter() - t_wait < READ_WAIT_S:
                            time.sleep(0.005)
                    img = render(ids, mask, st, tt, text, code_seed)
                    ms = (time.perf_counter() - start) * 1000
                    with self.lock:
                        self.frame = np.ascontiguousarray(img).tobytes()
                        self.frame_id += 1
                        times.append(time.perf_counter())
                        times[:] = times[-20:]
                        gen_fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 else None
                        self.info.update(state="running", ms=round(ms), prompt=text,
                                         gen_fps=round(gen_fps, 2) if gen_fps else None,
                                         graphs=bool(graphs and not graphs.off),
                                         graph_lengths=len(graphs.plans) if graphs else 0,
                                         table_on_gpu=m.lm.embed_tokens.on_gpu is not None, change=change)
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
                return self._json({"boot": BOOT, "version": VERSION, "download": DOWNLOADS.snapshot(),
                                   "settings": ENGINE.settings,
                                   "features": ENGINE.features, **ENGINE.info,
                                   "frame": ENGINE.frame_id, "styles": list(STYLES),
                                   "ears": EARS.snapshot() if EARS else None})
        if u.path == "/live" and SYSAUDIO:
            return self._live()
        if u.path == "/lyrics":
            # the last readings of the song: what Whisper wrote and dropped, and the subject taken
            return self._json(list(EARS.song_log) if EARS else [])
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
                "X-Channels": "4",
                "X-Shown": urllib.parse.quote(info.get("shown") or ""),
                "X-Said": urllib.parse.quote(info.get("said") or ""), "X-Change": info.get("change") or ""})
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(n, 4_000_000)) if n else b""
        if self.path == "/audio":
            kind = self.headers.get("X-Kind") or "voice"
            kind = kind if kind in ("voice", "music", "both") else "voice"
            # with the system audio on, the music comes from there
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
        if self.path == "/models/download":
            st = modelfiles.state(MODEL_ROOT)
            DOWNLOADS.start([g for g in ("jeveration", "ears") if not st[g]["ok"]])
            return self._json(DOWNLOADS.snapshot())
        if self.path == "/features":
            ENGINE.update_features(data)
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def handle_error(self, request, client_address):
        # a page that closes while it waits for a picture: no traceback in the console for that
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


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
    EARS = Ears(MODEL_ROOT, "cuda" if torch.cuda.is_available() else "cpu")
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
