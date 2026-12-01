r"""Jeveration-Test: instant drafts with Jeveration, the picked one finished by Qwen-Image-2512 with the Wuli Turbo LoRA.

Jeveration (https://github.com/Carol-lyh/Jeveration, Apache-2.0) writes a whole 512 x 512 image in one forward pass of
a frozen Qwen3.5-4B. This app makes drafts with random seeds; a picked draft goes as image-to-image to Qwen-Image-2512
with the Wuli Turbo LoRA (4 steps), which runs in the app's own ComfyUI (a hidden background process, started on the
first final image). The models are downloaded in the app's Models tab, where the model settings are too.

Only one of the two models fits into 16 GB of graphics memory: for a final image Jeveration moves to system RAM, and
before the next drafts ComfyUI frees the GPU and Jeveration moves back. Measured on an RTX 5060 Ti 16 GB: with both
decoders of Jeveration loaded (15.1 GB) Windows moved part of it to shared memory and an image took 3.6 s instead of
0.2 s, so this app loads only the text-to-image decoder.

Since 1.1.0 Jeveration is loaded as in NVAI-open and Jeveration-VJ (load_pipeline: the LoRA folded in, bfloat16, the
word table in RAM; 9.4 instead of 13.7 GB) and draws its drafts as recorded CUDA graphs (DraftGraphs: 85 instead of
143 ms per draft, the same pixels). With 13.7 GB next to a desktop using 1.3 GB, Windows had moved 0.4 GB of the
old way into shared memory, and a draft took 375 to 415 ms.

Start: Jeveration-Test.cmd in the install folder, or
    <install>\venv\Scripts\python.exe -I -X utf8 <install>\app\jeveration_test.py [--port 8134] [--output DIR] [--no-browser]
"""
import base64
import collections
import gc
import json
import os
import queue
import random
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP, VERSION = "Jeveration-Test", "1.1.0"
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("JEVTEST_ROOT") or HERE.parent)
MODELS = ROOT / "models"
os.environ.setdefault("HF_HOME", str(MODELS / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the app itself never goes online; downloads run in download_models.py
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
sys.path.insert(0, str(HERE))  # python -I leaves the script's folder out of sys.path
sys.path.insert(0, str(Path(os.environ.get("JEVERATION_CODE") or ROOT / "upstream")))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import download_models as dm  # noqa: E402
from jeveration import JeverationPipeline  # noqa: E402

PORT, COMFY_PORT = 8134, 8189
COMFY_DIR = ROOT / "comfyui"
COMFY_PY = ROOT / "comfy-venv" / "Scripts" / "python.exe"
COMFY_DATA = ROOT / "comfy-data"
SETTINGS_FILE = ROOT / "settings.json"
NEED_LOAD_GIB = 11.2  # loading (load_pipeline): 9.4 GB after loading, PyTorch reserves at most 10.5 GB (measured)
NEED_GIB = 11.0       # moving back from RAM: the same 9.4 GB plus the graphs and working memory
LOW_GIB = 0.25        # less free: warn, the driver soon starts to move memory to the slow shared memory
KEEP_QWEN_RAM_GIB = 48  # "auto": with less system RAM ComfyUI stops after each final image instead of keeping Qwen
WARM_PROMPT = "A stone cottage with a thatched roof and a flower garden in the countryside."
SAFE = re.compile(r"^[A-Za-z0-9_\-.]+$")  # folder and file names that /files serves
STAGES = {"1": "loading Qwen-Image-2512", "2": "loading the text encoder", "3": "loading the VAE",
          "4": "loading the Wuli Turbo LoRA", "6": "reading the prompt", "8": "reading the draft",
          "10": "encoding the draft", "12": "drawing", "13": "decoding", "14": "saving"}
DEFAULTS = {"drafts": 10, "denoise": 0.55, "size": 1024, "variants": 1, "qwen": "auto", "steps": 4,
            "lora_strength": 1.0, "keep_qwen": "auto", "output": ""}
NO_MODELS = "Download the models first: open Models & settings and start the Jeveration download (17.9 GB, once)."


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def pictures_dir():
    """the user's Pictures folder (also when it was moved, e.g. to OneDrive)"""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class GUID(ctypes.Structure):
                _fields_ = [("d1", wintypes.DWORD), ("d2", wintypes.WORD), ("d3", wintypes.WORD), ("d4", ctypes.c_ubyte * 8)]

            g = uuid.UUID("33E28130-4E1E-4676-835A-98395C3BC3BB")  # FOLDERID_Pictures
            guid = GUID(g.fields[0], g.fields[1], g.fields[2], (ctypes.c_ubyte * 8).from_buffer_copy(g.bytes[8:]))
            p = ctypes.c_wchar_p()
            if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(p)) == 0:
                path = p.value
                ctypes.windll.ole32.CoTaskMemFree(p)
                return Path(path)
        except Exception:
            pass
    return Path.home() / "Pictures"


def total_ram_gib():
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("total", "avail", "pagetotal", "pageavail", "virttotal",
                                                         "virtavail", "extavail")]

        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.total / 2 ** 30
    except Exception:
        return 64.0


class ChildJob:
    """A Windows job object that kills its processes when this app ends, for whatever reason: the hidden ComfyUI and a
    running download never outlive the app (closing the console window would leave them running otherwise)."""

    def __init__(self):
        self.handle = None
        try:
            import ctypes
            from ctypes import wintypes
            self.k32 = k32 = ctypes.windll.kernel32

            class BASIC(ctypes.Structure):
                _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                            ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                            ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

            class EXTENDED(ctypes.Structure):
                _fields_ = [("basic", BASIC), ("io", ctypes.c_uint64 * 6), ("p1", ctypes.c_size_t),
                            ("p2", ctypes.c_size_t), ("p3", ctypes.c_size_t), ("p4", ctypes.c_size_t)]

            k32.CreateJobObjectW.restype = wintypes.HANDLE
            job = k32.CreateJobObjectW(None, None)
            info = EXTENDED()
            info.basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)):
                self.handle, self.wintypes = job, wintypes
        except Exception as e:
            log(f"no job object ({e}): child processes stop with Quit only")

    def add(self, proc):
        if self.handle:
            self.k32.AssignProcessToJobObject(self.wintypes.HANDLE(self.handle), self.wintypes.HANDLE(int(proc._handle)))


class GpuWorker:
    """Runs every torch call (loading, drafts, moving between GPU and RAM) in one long-lived thread. Measured: when the
    HTTP threads moved Jeveration to RAM and back, each round trip left 12.6 GB of RAM behind (PyTorch's allocator on
    Windows does not give back what a finished thread allocated); in one thread the RAM copy is freed again."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._loop, daemon=True, name="gpu").start()

    def _loop(self):
        while True:
            fn, args, box, done = self.q.get()
            try:
                box["result"] = fn(*args)
            except BaseException as e:  # handed to the caller
                box["error"] = e
            done.set()

    def run(self, fn, *args):
        box, done = {}, threading.Event()
        self.q.put((fn, args, box, done))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box.get("result")


WORKER, CHILDREN = GpuWorker(), ChildJob()


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv[:-1] else default


# ---------------------------------------------------------------- settings

def clean_settings(raw):
    """a settings dict from user input -> checked values (anything off falls back to the default)"""
    s = dict(DEFAULTS)
    try:
        s["drafts"] = max(1, min(int(raw.get("drafts", s["drafts"])), 40))
        s["denoise"] = round(max(0.35, min(float(raw.get("denoise", s["denoise"])), 0.95)), 2)
        s["size"] = 1328 if int(raw.get("size", s["size"])) == 1328 else 1024
        s["variants"] = int(raw.get("variants", s["variants"])) if int(raw.get("variants", 1)) in (1, 2, 4) else 1
        s["qwen"] = raw.get("qwen") if raw.get("qwen") in ("auto", "nvfp4", "int8") else "auto"
        s["steps"] = max(2, min(int(raw.get("steps", s["steps"])), 8))
        s["lora_strength"] = round(max(0.0, min(float(raw.get("lora_strength", s["lora_strength"])), 1.5)), 2)
        s["keep_qwen"] = raw.get("keep_qwen") if raw.get("keep_qwen") in ("auto", "yes", "no") else "auto"
    except (TypeError, ValueError):
        pass
    out = str(raw.get("output") or "").strip()
    s["output"] = out if out and Path(out).is_absolute() else ""
    return s


def load_settings():
    try:
        return clean_settings(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return dict(DEFAULTS)


def out_root():
    return Path(arg("--output") or os.environ.get("JEVERATION_TEST_OUTPUT") or S.settings["output"]
                or pictures_dir() / APP)


class State:
    def __init__(self):
        self.pipe = None
        self.graphs = None             # DraftGraphs: the drafts as recorded CUDA graphs
        self.where = "not loaded"      # loading | on the GPU | in system RAM | not loaded
        self.note = ""                 # last message about the GPU or the models
        self.gpu = threading.Lock()    # everything that takes the GPU, one at a time
        self.sessions = {}
        self.job = None                # the running or last final image
        self.gpu_name, self.gpu_total, self.gpu_cc = None, None, None
        self.vram_free = None          # GiB, from the background thread every 2 s
        self.comfy, self.comfy_port = None, None
        self.ram_gib = total_ram_gib()
        self.settings = load_settings()
        self.dl = {"proc": None, "groups": [], "done": 0, "total": 0, "label": "", "error": "", "samples": [],
                   "state": "idle"}  # idle | running | done | error | cancelled


S = State()


# ---------------------------------------------------------------- storage

def slug(text):
    words = re.sub(r"[^A-Za-z0-9]+", " ", text).split()[:6]
    return "-".join(words).lower()[:48] or "prompt"


def write_info(s):
    d = out_root() / s["id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "info.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")


def load_sessions():
    S.sessions = {}
    if not out_root().is_dir():
        return
    for f in sorted(out_root().glob("*/info.json")):
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
            if SAFE.match(s.get("id", "")) and isinstance(s.get("drafts"), list):
                S.sessions[s["id"]] = s
        except Exception as e:
            log(f"skipped {f.parent.name}: {e}")


# ---------------------------------------------------------------- GPU

def nvidia_smi(query):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True,
                         text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    return [x.strip() for x in out.splitlines()[0].split(",")]


def free_gib():
    """free memory of the whole card from nvidia-smi. Under Windows (WDDM) torch.cuda.mem_get_info does not see the
    memory of other processes reliably: it reported 14.4 GB free while Qwen in ComfyUI took 15.2 GB (measured)."""
    try:
        used, total = (float(x) for x in nvidia_smi("memory.used,memory.total"))
        return (total - used) / 1024
    except Exception:
        return torch.cuda.mem_get_info()[0] / 2 ** 30


# ---------------------------------------------------------------- models: state, download, delete

def group_ready(group):
    return not dm.group_state(MODELS, group)[2]


def jev_ready():
    return group_ready("jeveration")


def recommended_qwen():
    return "nvfp4" if (S.gpu_cc or 0) >= 10 else "int8"  # FP4 in hardware from compute capability 10 (RTX 50)


def dl_running():
    return S.dl["proc"] is not None and S.dl["proc"].poll() is None


def dl_start(groups):
    if dl_running():
        raise PermissionError("A download is already running.")
    for g in groups:
        if g not in dm.GROUPS:
            raise ValueError("unknown model group")
    cmd = [sys.executable, "-I", "-X", "utf8", str(HERE / "download_models.py"), "--models", str(MODELS), "--progress"]
    for g in groups:
        cmd += ["--group", g]
    missing = sum(e[3] for g in groups for e in dm.group_state(MODELS, g)[2])
    S.dl.update(groups=groups, done=0, total=missing, label="starting", error="", samples=[], state="running")
    S.dl["proc"] = proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                           encoding="utf-8", errors="replace", bufsize=1,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    CHILDREN.add(proc)
    log(f"download started: {', '.join(groups)} ({missing / 1e9:.1f} GB)")
    threading.Thread(target=dl_follow, args=(proc, groups), daemon=True).start()


def dl_follow(proc, groups):
    tail = []
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith("##P "):
            parts = line[4:].split(" ", 3)
            try:
                S.dl["done"], S.dl["total"] = int(parts[1]), int(parts[2])
                S.dl["label"] = parts[3] if len(parts) > 3 else ""
                S.dl["samples"] = (S.dl["samples"] + [(time.time(), S.dl["done"])])[-15:]
            except (ValueError, IndexError):
                pass
        elif line:
            tail = (tail + [line])[-12:]
    rc = proc.wait()
    if S.dl["state"] == "cancelled":
        log("download cancelled; finished files stay, the next download resumes")
        return
    if rc == 0:
        S.dl["state"], S.dl["done"] = "done", S.dl["total"]
        log(f"download done: {', '.join(groups)}")
        if "jeveration" in groups and S.pipe is None:
            S.note = ""
            threading.Thread(target=startup, daemon=True).start()
    else:
        S.dl["state"] = "error"
        S.dl["error"] = next((t for t in reversed(tail) if t.strip() and not t.startswith("  ")), "") or "\n".join(tail[-3:])
        log(f"download failed (exit {rc}): " + " | ".join(tail[-4:]))


def dl_cancel():
    if dl_running():
        S.dl["state"] = "cancelled"
        S.dl["proc"].terminate()


def dl_speed():
    smp = S.dl["samples"]
    if len(smp) < 2 or smp[-1][0] - smp[0][0] < 2:
        return 0.0
    return (smp[-1][1] - smp[0][1]) / (smp[-1][0] - smp[0][0])


def unload_jev():
    """in the GPU thread: drop Jeveration from memory (before its files are deleted)"""
    S.graphs = S.pipe = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    S.where = "not loaded"


def delete_models(group):
    if dl_running():
        raise PermissionError("Wait until the download is done, or cancel it.")
    if job_running():
        raise PermissionError("Wait until the final image is done.")
    with S.gpu:
        if group == "jeveration":
            WORKER.run(unload_jev)
        else:
            comfy_stop()  # ComfyUI keeps the files open
        freed = dm.delete_group(MODELS, group)
    if group == "jeveration":
        S.note = NO_MODELS
    log(f"deleted {group}: {freed / 1e9:.1f} GB freed")
    return freed


def models_status():
    rec = recommended_qwen()
    groups = []
    for g, info in dm.GROUPS.items():
        have, total, missing = dm.group_state(MODELS, g)
        state = "ready" if not missing else ("partly" if have else "missing")
        if dl_running() and g in S.dl["groups"]:
            state = "downloading"
        groups.append({"id": g, "title": info["title"], "use": info["use"], "about": info["about"], "have": have,
                       "total": total, "state": state, "recommended": info.get("kind") == rec})
    d = S.dl
    speed = dl_speed()
    left = max(0, d["total"] - d["done"])
    download = {"state": d["state"], "groups": d["groups"], "done": d["done"], "total": d["total"], "label": d["label"],
                "error": d["error"], "speed": round(speed), "eta_s": round(left / speed) if speed > 0 else None}
    try:
        free = round(dm.shutil.disk_usage(MODELS if MODELS.exists() else ROOT).free / 1e9, 1)
    except OSError:
        free = None
    return {"groups": groups, "download": download, "folder": str(MODELS), "disk_free_gb": free,
            "recommended_qwen": rec, "gpu": S.gpu_name, "ram_gb": round(S.ram_gib), "settings": S.settings,
            "output": str(out_root())}


# ---------------------------------------------------------------- Qwen-Image-2512 in the app's own ComfyUI

def qwen_kind():
    """the Qwen version to use: the setting, or on "auto" the one that suits the GPU (else the other one); None when no
    version is downloaded"""
    pref = S.settings["qwen"]
    if pref in ("nvfp4", "int8"):
        return pref if group_ready(f"qwen-{pref}") else None
    rec = recommended_qwen()
    for k in (rec, "int8" if rec == "nvfp4" else "nvfp4"):
        if group_ready(f"qwen-{k}"):
            return k
    return None


def qwen_state():
    """can a final image be made, and if not, why"""
    if not COMFY_PY.is_file() or not (COMFY_DIR / "main.py").is_file():
        return False, "The Qwen part is not installed. Run the setup of Jeveration-Test again."
    if not qwen_kind():
        pref = S.settings["qwen"]
        which = pref.upper() if pref != "auto" else recommended_qwen().upper()
        return False, (f"Download Qwen-Image-2512 ({which}) first: open Models & settings "
                       f"({dm.group_bytes('qwen-' + which.lower()) / 1e9:.1f} GB, once).")
    return True, ""


def keep_qwen():
    k = S.settings["keep_qwen"]
    return k == "yes" or (k == "auto" and S.ram_gib >= KEEP_QWEN_RAM_GIB)


def comfy_alive():
    return S.comfy is not None and S.comfy.poll() is None


def comfy_call(method, path, body=None, timeout=60, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{S.comfy_port}{path}", method=method, data=data,
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = r.read()
    except urllib.error.HTTPError as e:  # ComfyUI explains a refused job in the body (node_errors)
        raise RuntimeError(f"ComfyUI {path}: HTTP {e.code} {e.read().decode('utf-8', 'replace')[:800]}") from None
    return out if raw else (json.loads(out) if out else None)


def comfy_log_tail(n=15):
    try:
        return "\n".join((ROOT / "comfyui.log").read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def free_port(start):
    for port in range(start, start + 10):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port between {start} and {start + 9} for ComfyUI.")


def comfy_start(job):
    if comfy_alive():
        return
    job["stage"] = "starting ComfyUI (the first time takes longer)"
    S.comfy_port = free_port(COMFY_PORT)
    COMFY_DATA.mkdir(parents=True, exist_ok=True)
    args = [str(COMFY_PY), "-s", "-E", "main.py", "--listen", "127.0.0.1", "--port", str(S.comfy_port),
            "--disable-auto-launch", "--base-directory", str(COMFY_DATA), "--models-directory", str(MODELS / "comfy"),
            "--disable-all-custom-nodes", "--offline",
            "--feature-flag", "local_web_sso=false", "--feature-flag", "partner_node_token=false"]
    out = (ROOT / "comfyui.log").open("a", encoding="utf-8", errors="replace")
    out.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(args[3:])}\n")
    out.flush()
    t = time.perf_counter()
    S.comfy = subprocess.Popen(args, cwd=str(COMFY_DIR), stdout=out, stderr=subprocess.STDOUT,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    CHILDREN.add(S.comfy)
    for _ in range(240):
        if S.comfy.poll() is not None:
            raise RuntimeError("ComfyUI stopped while starting. Last lines of comfyui.log:\n" + comfy_log_tail())
        try:
            comfy_call("GET", "/system_stats", timeout=2)
            log(f"ComfyUI ready on port {S.comfy_port} in {time.perf_counter() - t:.0f} s")
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("ComfyUI did not answer within 120 s. Last lines of comfyui.log:\n" + comfy_log_tail())


def comfy_stop():
    if S.comfy is None:
        return
    if S.comfy.poll() is None:
        S.comfy.terminate()
        try:
            S.comfy.wait(15)
        except subprocess.TimeoutExpired:
            S.comfy.kill()
    S.comfy = None
    log("ComfyUI stopped")


def comfy_free(need):
    """ComfyUI drops Qwen from the GPU (it keeps it in RAM); then wait up to 30 s for the space"""
    if not comfy_alive():
        return
    try:
        comfy_call("POST", "/free", {"unload_models": True, "free_memory": True}, timeout=30)
    except Exception as e:
        log(f"ComfyUI could not free the GPU: {e}")
        return
    for _ in range(60):
        if free_gib() >= need:
            break
        time.sleep(0.5)


def comfy_upload(path):
    boundary = uuid.uuid4().hex
    parts = [(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="jeveration-draft.png"\r\n'
              "Content-Type: image/png\r\n\r\n").encode() + path.read_bytes() + b"\r\n",
             f'--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'.encode(),
             f"--{boundary}--\r\n".encode()]
    req = urllib.request.Request(f"http://127.0.0.1:{S.comfy_port}/upload/image", data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def qwen_graph(image, prompt, size, seed, variants, denoise, model_file, steps, lora_strength):
    """img2img with Qwen-Image-2512 and the Wuli Turbo LoRA: cfg 1, euler/simple, shift 3.1 (ComfyUI's template for
    Qwen-Image-2512, the settings NVAI-open uses); 4 steps by default, the steps the LoRA was made for"""
    te, vae, lora = (Path(e[2]).name for e in dm.QWEN_COMMON)
    latent = ["10", 0]
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": model_file, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": te, "type": "qwen_image"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": lora,
                                                              "strength_model": lora_strength}},
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["4", 0], "shift": 3.1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},  # unused at cfg 1
        "8": {"class_type": "LoadImage", "inputs": {"image": image}},
        "9": {"class_type": "ImageScale", "inputs": {"image": ["8", 0], "upscale_method": "lanczos", "width": size,
                                                     "height": size, "crop": "center"}},
        "10": {"class_type": "VAEEncode", "inputs": {"pixels": ["9", 0], "vae": ["3", 0]}},
    }
    if variants > 1:
        g["11"] = {"class_type": "RepeatLatentBatch", "inputs": {"samples": latent, "amount": variants}}
        latent = ["11", 0]
    g["12"] = {"class_type": "KSampler", "inputs": {
        "model": ["5", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": latent, "seed": seed,
        "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": denoise}}
    g["13"] = {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["3", 0]}}
    g["14"] = {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": "jeveration-test"}}
    return g


def ws_watch(client_id, job, stop):
    """ComfyUI's websocket: which node runs and the sampler steps, for the progress bar (stdlib only, text frames)"""
    s = None
    try:
        s = socket.create_connection(("127.0.0.1", S.comfy_port), timeout=5)
        key = base64.b64encode(os.urandom(16)).decode()
        s.sendall((f"GET /ws?clientId={client_id} HTTP/1.1\r\nHost: 127.0.0.1:{S.comfy_port}\r\nUpgrade: websocket\r\n"
                   f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                return
            buf += chunk
        head, buf = buf.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            return
        s.settimeout(1.0)

        def need(n):
            nonlocal buf
            while len(buf) < n:
                if stop.is_set():
                    raise EOFError
                try:
                    chunk = s.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    raise EOFError
                buf += chunk

        while not stop.is_set():
            need(2)
            op, n, off = buf[0] & 0x0F, buf[1] & 0x7F, 2
            if n == 126:
                need(4)
                n, off = struct.unpack(">H", buf[2:4])[0], 4
            elif n == 127:
                need(10)
                n, off = struct.unpack(">Q", buf[2:10])[0], 10
            need(off + n)
            payload, buf = buf[off:off + n], buf[off + n:]
            if op == 8:
                return
            if op != 1:
                continue
            msg = json.loads(payload)
            data = msg.get("data") or {}
            if msg.get("type") == "executing" and data.get("node") in STAGES:
                job["stage"] = "Qwen: " + STAGES[data["node"]]
            elif msg.get("type") == "progress" and data.get("max"):
                job["progress"] = data["value"] / data["max"]
                job["stage"] = f"Qwen: step {data['value']} of {data['max']}"
    except (OSError, EOFError, ValueError):
        pass
    finally:
        if s is not None:
            s.close()


def qwen_run(job, draft_path):
    """one final image job in ComfyUI -> list of PNG bytes"""
    comfy_start(job)
    job["stage"] = "sending the draft to ComfyUI"
    image = comfy_upload(draft_path)["name"]
    kind = qwen_kind()
    job["model"] = kind
    graph = qwen_graph(image, job["prompt"], job["size"], job["final_seed"], job["variants"], job["denoise"],
                       Path(dm.QWEN_MODEL[kind][2]).name, job["steps"], job["lora_strength"])
    cid, stop = uuid.uuid4().hex, threading.Event()
    threading.Thread(target=ws_watch, args=(cid, job, stop), daemon=True).start()
    time.sleep(0.2)
    try:
        r = comfy_call("POST", "/prompt", {"prompt": graph, "client_id": cid})
        if r.get("error") or r.get("node_errors"):
            raise RuntimeError(f"ComfyUI refused the job: {json.dumps(r.get('error') or r.get('node_errors'))[:600]}")
        pid = r["prompt_id"]
        job["stage"] = "Qwen: waiting"
        t = time.time()
        while True:
            h = comfy_call("GET", f"/history/{pid}", timeout=30)
            if pid in h:
                st = h[pid].get("status") or {}
                if st.get("status_str") == "error":
                    msg = next((m[1].get("exception_message") for m in st.get("messages", [])
                                if m and m[0] == "execution_error"), "unknown error")
                    raise RuntimeError(f"Qwen failed: {msg}")
                if st.get("completed", True):
                    images = h[pid]["outputs"]["14"]["images"]
                    break
            if not comfy_alive():
                raise RuntimeError("ComfyUI stopped. Last lines of comfyui.log:\n" + comfy_log_tail())
            if time.time() - t > 1800:
                raise RuntimeError("Qwen took longer than 30 minutes.")
            time.sleep(0.5)
        job["qwen_s"] = round(time.time() - t, 1)
    finally:
        stop.set()
    out = []
    for im in images:
        q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""),
                                    "type": im.get("type", "output")})
        out.append(comfy_call("GET", f"/view?{q}", timeout=120, raw=True))
        try:  # the copy in the session folder is the one that counts
            (COMFY_DATA / "output" / im.get("subfolder", "") / im["filename"]).unlink()
        except OSError:
            pass
    return out


# ---------------------------------------------------------------- Jeveration on the GPU

def weight(name):
    folder = os.environ.get("JEVERATION_WEIGHTS")  # a folder with jeveration.pt and decoder512.pt, for runs from source
    if folder:
        return str(Path(folder) / name)
    return str(dm.cache_path(MODELS, *dm.JEV, name))


GRAPHS = os.environ.get("JEVTEST_GRAPHS", "1") != "0"  # 0: every draft the plain way, without CUDA graphs


def merge_lora(model):
    """Jeveration's LoRA adapters (rank 256 on every linear layer of the backbone, kept in fp32: 1.82 GB on the card,
    and two extra fp32 matrix products per layer for every image) folded into the backbone's bf16 weights once:
    W' = W + scale * B A. The same network, rounded once to bf16 (as in NVAI-open 1.2.1 and Jeveration-VJ)."""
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
    torch.cuda.empty_cache()
    return n


class CpuEmbedding(torch.nn.Module):
    """Qwen's word table (1.27 GB) stays in system RAM; a prompt's words are looked up there (once per prompt with the
    graphs) and go to the card as embeddings"""

    def __init__(self, weight):
        super().__init__()
        self.table = weight.detach().to("cpu")

    @property
    def weight(self):
        return self.table

    def forward(self, ids):
        return torch.nn.functional.embedding(ids.to("cpu"), self.table).to(ids.device)


def load_pipeline():
    """Jeveration loaded as in NVAI-open and Jeveration-VJ: the LoRA folded into the backbone, the image head, the
    decoder and the CLIP text tower in bfloat16 (head and decoder compute under autocast(bfloat16) anyway, the norms stay
    in fp32), Qwen's word table and the vision tower (only image-to-image needs it) in system RAM. Not the same pixels
    as the project's pipeline, but equivalent (the LoRA is rounded once to bf16): faster and 3.7 GB less on the card."""
    import warnings

    from jeveration import pipeline as jp
    norms = (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.BatchNorm2d)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True  # TF32 on, as when the checkpoint was evaluated
    torch.backends.cudnn.allow_tf32 = True
    lm, visual = jp.load_backbone(None, torch.bfloat16)
    lm.embed_tokens = CpuEmbedding(lm.embed_tokens.weight)
    model = jp.Jeveration(lm, visual).eval()
    for m in model.head.modules():
        if isinstance(m, torch.nn.Linear) and m.weight.dtype == torch.float32:
            m.to(torch.bfloat16)
    vis, model.visual = model.visual, None
    try:
        model.to(dev)
    finally:
        model.visual = vis
    left = jp.fix_kernel_configs()  # one kernel configuration, so that a seed gives the same draft in every process
    if left:
        warnings.warn(f"{len(left)} linear-attention kernel(s) keep their autotuning")
    lat_mean, lat_std = model.load_weights(weight("jeveration.pt"))
    merge_lora(model)
    tok = jp.load_text_tokenizer(None)
    codec = jp.ImageCodec(None, None)
    codec.load_decoder(weight("decoder512.pt"))
    for m in codec.decoder.modules():
        if not isinstance(m, norms):
            for p in m.parameters(recurse=False):
                if p.dtype == torch.float32:
                    p.data = p.data.to(torch.bfloat16)
    codec.clip.to(torch.bfloat16)  # the CLIP text tower runs once per prompt (cached), its output goes on in fp32
    codec.to(dev)
    model.set_codebook(codec.codebook, lat_mean, lat_std)
    pipe = JeverationPipeline.__new__(JeverationPipeline)
    pipe.device, pipe.model, pipe.codec = dev, model, codec
    pipe.ptok, pipe.sptok = jp.PromptTokenizer(tok), jp.SourcePromptTokenizer(tok)
    original, cache = codec.text_guidance, {}

    def text_guidance(texts):  # the decoder's CLIP text only changes with the prompt
        key = tuple(texts)
        if key not in cache:
            cache.clear()
            cache[key] = original(texts)
        return cache[key]

    codec.text_guidance = text_guidance
    pipe.tg_cache = cache
    torch.cuda.empty_cache()
    return pipe


class DraftGraphs:
    """A draft as two recorded CUDA graphs instead of about 3600 single kernel launches from Python (as in
    Jeveration-VJ 1.5): Python handed the backbone's 2300 small kernels to the GPU one by one and took about as long as
    the GPU needed to compute them, so the card kept waiting. The graphs run the very same kernels in the same order,
    and the random draws stay outside them, in the same order as in text_to_image: a seed gives the same draft bit for
    bit as the plain way.
    - the backbone pass with the image head, the code heads and the softmax: one graph per prompt length (the masks and
      rotary positions depend on nothing else; the prompt's word embeddings are looked up once per prompt)
    - the codes are drawn in between with the draft's generator, as in text_to_image
    - the decoder up to the 8-bit pixels: one graph
    A new prompt length is computed once the plain way (that run gives the draft), then recorded. The graphs hold the
    addresses of the weights: before Jeveration moves to RAM, reset() drops them. A failed recording draws the draft the
    plain way; after three failures only the plain way is used."""

    MAX_PLANS = 12  # recorded prompt lengths kept

    def __init__(self, pipe):
        self.pipe, self.m, self.dev = pipe, pipe.model, pipe.device
        self.failures, self.off = 0, False
        self.reset()

    def reset(self):
        self.plans = collections.OrderedDict()  # prompt length -> its recorded backbone pass
        self.dec = None                         # the recorded decoder pass
        self.stream = self.pool = None
        self.state = self.t = None              # the random state and its masked share: one input for every graph
        self.text = self.emb = self.tg = None

    def failed(self, err):
        self.failures += 1
        self.off = self.failures >= 3
        traceback.print_exc()
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        self.reset()
        log(f"CUDA graph failed ({type(err).__name__}); this draft the plain way"
            + ("; from now on always." if self.off else "."))

    def set_prompt(self, prompt):
        """once per prompt: its word embeddings and the decoder's CLIP text"""
        ids, mask = self.pipe.ptok([prompt])
        if not bool(mask.all()):
            raise ValueError("one prompt has no padding")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.emb = self.m.lm.embed_tokens(ids.to(self.dev))
        self.tg = self.pipe.codec.text_guidance([prompt]).float()
        self.text = prompt

    def _record(self, body, arg):
        """body(arg) once the plain way (Triton compiles and tunes its kernels for a new shape; this run gives the
        draft), then recorded -> (graph, its static result, the result of the plain run)"""
        if self.stream is None:
            self.stream, self.pool = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            first = body(arg)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"):
            out = body(arg)
        torch.cuda.synchronize()
        return graph, out, first

    def _plan(self, lp):
        """what backbone_forward computes before the layers, for a prompt of lp tokens (one prompt: no padding)"""
        from transformers.masking_utils import create_causal_mask
        m, lm, dev = self.m, self.m.lm, self.dev
        n = lp + m.n_tok
        x = torch.zeros(1, n, lm.config.hidden_size, dtype=self.emb.dtype, device=dev)  # only its shape and type count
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

    def _decide(self, P):
        """decide(), code_logits() and the softmax of text_to_image, the masks precomputed in P"""
        m, lm = self.m, self.m.lm
        types = lm.config.layer_types
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            state, tt = self.state.float(), self.t
            tc = (m.t_mlp(tt) + m.h_mlp(torch.zeros_like(tt)))[:, None]
            c = m.cond(tt)
            tail = (m.z_in(state) + m.z_pos + tc).to(P["emb"].dtype)
            h = torch.cat([P["emb"], tail], 1)
            for i, layer in enumerate(lm.layers[:lm.config.num_hidden_layers]):
                h = layer(h, position_embeddings=P["pe"], position_ids=P["pos"][0], past_key_values=None,
                          use_cache=False, attention_mask=P["linear"] if types[i] == "linear_attention" else P["full"])
            h = lm.norm(h)
            proj, u = m.head(h[:, -m.n_tok:].float(), state, c)
            logits = m.code_head(proj.float()) + m.code_wide(u.float())
        return torch.softmax(logits.float(), -1)

    def _decode(self, D):
        """codec.decode() and to_uint8() of text_to_image"""
        codec = self.pipe.codec
        z = codec.codebook[D["codes"]].float().permute(0, 2, 1).unsqueeze(2)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            img = codec.decoder(z, D["tg"]).float()
        return (img.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1)[0].contiguous()

    def draft(self, prompt, seed):
        """the draft for prompt and seed -> uint8 [512, 512, 3] (numpy), the same as text_to_image([prompt], seed)"""
        from jeveration.random_state import sample_random_state
        m = self.m
        if self.text != prompt or self.emb is None:
            self.set_prompt(prompt)
        gen = self.pipe.generator(seed)
        st, tt = sample_random_state(m.mask_emb, m.codebook_std, 1, gen)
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
        codes = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=gen).view(1, m.n_tok)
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


def jev_to_gpu():
    """in the GPU thread: Jeveration onto the GPU (load it, or move it back from RAM); make room first"""
    if S.where == "on the GPU":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch sees no NVIDIA GPU with CUDA. Jeveration-Test needs one with 16 GB of VRAM.")
    if S.pipe is None and not os.environ.get("JEVERATION_WEIGHTS") and not jev_ready():
        raise PermissionError(NO_MODELS)
    need = NEED_LOAD_GIB if S.pipe is None else NEED_GIB
    comfy_free(need)  # ComfyUI keeps Qwen on the GPU otherwise
    free = free_gib()
    if free < need:
        raise RuntimeError(f"Only {free:.1f} GB of VRAM are free, Jeveration needs about {need:.1f} GB. "
                           "Close games or other AI apps, then make drafts again.")
    t = time.perf_counter()
    S.where = "loading"
    try:
        if S.pipe is None:
            S.pipe = load_pipeline()
            S.graphs = DraftGraphs(S.pipe) if GRAPHS else None
            with torch.inference_mode():  # the first call compiles Triton's kernels
                S.pipe.text_to_image([WARM_PROMPT], S.pipe.generator(0))
            log(f"Jeveration loaded and warmed up in {time.perf_counter() - t:.0f} s")
        else:
            vis, S.pipe.model.visual = S.pipe.model.visual, None  # the vision tower stays in RAM
            try:
                S.pipe.model.to("cuda")
                S.pipe.codec.to("cuda")
            finally:
                S.pipe.model.visual = vis
            torch.cuda.synchronize()
            log(f"Jeveration back on the GPU in {time.perf_counter() - t:.1f} s")
        S.where, S.note = "on the GPU", ""
    except Exception:
        S.where = "in system RAM" if S.pipe is not None else "not loaded"
        raise


def jev_to_cpu():
    if S.pipe is None or S.where != "on the GPU":
        return
    t = time.perf_counter()
    if S.graphs is not None:
        S.graphs.reset()  # the graphs hold the addresses of the weights on the card
    S.pipe.tg_cache.clear()
    S.pipe.model.to("cpu")
    S.pipe.codec.to("cpu")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    S.where = "in system RAM"
    log(f"Jeveration moved to system RAM in {time.perf_counter() - t:.1f} s")


# ---------------------------------------------------------------- drafts and final images

def job_running():
    return bool(S.job and S.job["status"] == "running")


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2


def draw_drafts(prompt, n):
    """in the GPU thread: Jeveration onto the GPU, then n drafts with random seeds -> (session id, drafts, seconds)"""
    jev_to_gpu()
    sid = time.strftime("%Y-%m-%d_%H%M%S") + "_" + slug(prompt)
    d = out_root() / sid
    d.mkdir(parents=True, exist_ok=True)
    rng, seeds = random.SystemRandom(), []
    while len(seeds) < n:
        s = rng.randrange(1, 2 ** 31)
        if s not in seeds:
            seeds.append(s)
    drafts, t0 = [], time.perf_counter()
    with torch.inference_mode():
        for seed in seeds:
            t = time.perf_counter()
            img = None  # both ways return on the CPU: timed to the pixels
            if S.graphs is not None and not S.graphs.off:
                try:
                    img = S.graphs.draft(prompt, seed)
                except Exception as e:
                    S.graphs.failed(e)
            if img is None:
                img = S.pipe.text_to_image([prompt], S.pipe.generator(seed))[0]
            ms = (time.perf_counter() - t) * 1000
            name = f"draft_s{seed}.png"
            Image.fromarray(img).save(d / name)
            drafts.append({"seed": seed, "file": name, "ms": round(ms)})
    return sid, drafts, time.perf_counter() - t0


def make_drafts(prompt, n):
    if job_running():
        raise PermissionError("Wait until the final image is done: Qwen is using the GPU.")
    if not os.environ.get("JEVERATION_WEIGHTS") and not jev_ready():
        raise PermissionError(NO_MODELS)
    if not S.gpu.acquire(timeout=300):
        raise PermissionError("The GPU is still busy.")
    try:
        sid, drafts, total = WORKER.run(draw_drafts, prompt, n)
    finally:
        S.gpu.release()
    s = {"id": sid, "prompt": prompt, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "drafts_s": round(total, 2),
         "ms_per_image": round(median([x["ms"] for x in drafts])), "gpu": S.gpu_name, "drafts": drafts, "finals": []}
    S.sessions[sid] = s
    write_info(s)
    log(f"{n} drafts in {total:.1f} s, {s['ms_per_image']} ms per image (median): {sid}")
    return s


def start_finalize(sid, seed, prompt, denoise, size, variants, final_seed):
    if job_running():
        raise PermissionError("A final image is already being made.")
    s = S.sessions.get(sid)
    if not s or not any(d["seed"] == seed for d in s["drafts"]):
        raise ValueError("This draft does not exist.")
    ok, why = qwen_state()
    if not ok:
        raise PermissionError(why)
    job = {"id": uuid.uuid4().hex[:8], "status": "running", "stage": "starting", "progress": 0.0, "session": sid,
           "draft_seed": seed, "prompt": prompt, "denoise": denoise, "size": size, "variants": variants,
           "final_seed": final_seed, "steps": S.settings["steps"], "lora_strength": S.settings["lora_strength"],
           "files": [], "error": None, "t0": time.time()}
    S.job = job
    threading.Thread(target=run_finalize, args=(job,), daemon=True).start()
    return job


def run_finalize(job):
    s = S.sessions[job["session"]]
    try:
        with S.gpu:
            job["stage"] = "Jeveration makes room"
            WORKER.run(jev_to_cpu)
            pngs = qwen_run(job, out_root() / s["id"] / f"draft_s{job['draft_seed']}.png")
            for i, png in enumerate(pngs):
                name = (f"final_s{job['draft_seed']}_f{job['final_seed']}_d{round(job['denoise'] * 100)}"
                        f"_{job['size']}_{i + 1}.png")
                (out_root() / s["id"] / name).write_bytes(png)
                job["files"].append(name)
            if not keep_qwen():
                comfy_stop()  # little RAM (or the setting): do not keep Qwen in RAM next to Jeveration
        job["status"] = "done"
    except Exception as e:
        job["status"], job["error"] = "error", str(e)
        log(f"final image failed: {e}")
    finally:
        job["total_s"] = round(time.time() - job["t0"], 1)
        job["progress"] = 1.0 if job["status"] == "done" else job["progress"]
        if job["files"]:
            s["finals"].append({k: job[k] for k in ("draft_seed", "final_seed", "denoise", "size", "variants", "prompt",
                                                    "files", "total_s", "qwen_s", "model", "steps", "lora_strength")
                                if k in job}
                               | {"s_per_image": round(job.get("qwen_s", job["total_s"]) / max(1, len(job["files"])), 1)})
            write_info(s)
        log(f"final image {job['status']} in {job['total_s']} s: {', '.join(job['files']) or job['error']}")


def free_all():
    if job_running():
        raise PermissionError("Wait until the final image is done.")
    with S.gpu:
        WORKER.run(jev_to_cpu)
        comfy_stop()  # frees all of its graphics memory; the next final image starts it again


def save_settings(raw):
    new = clean_settings({**S.settings, **raw})
    if new["output"]:
        Path(new["output"]).mkdir(parents=True, exist_ok=True)
    old_out = out_root()
    S.settings = new
    SETTINGS_FILE.write_text(json.dumps(new, indent=1), encoding="utf-8")
    if out_root() != old_out:
        out_root().mkdir(parents=True, exist_ok=True)
        load_sessions()
    log(f"settings saved: {new}")
    return new


def poller():
    """VRAM every 2 s: the status then answers at once"""
    while True:
        try:
            S.vram_free = free_gib()
        except Exception:
            pass
        time.sleep(2)


def status():
    free = None if S.vram_free is None else round(S.vram_free, 1)
    note = S.note
    if not note and S.where == "on the GPU" and S.vram_free is not None and S.vram_free < LOW_GIB:
        note = (f"VRAM almost full ({S.vram_free:.2f} GB free): close other programs that use the GPU, or the drafts "
                "get slow.")
    ok, why = qwen_state()
    job = None
    if S.job:
        job = {k: v for k, v in S.job.items() if k != "t0"} | {"elapsed_s": round(time.time() - S.job["t0"], 1)}
    d = S.dl
    return {"app": APP, "version": VERSION, "jeveration": S.where, "note": note, "gpu": S.gpu_name,
            "vram_total_gb": S.gpu_total, "vram_free_gb": free, "output": str(out_root()),
            "models_ready": bool(os.environ.get("JEVERATION_WEIGHTS")) or jev_ready(),
            "download": {"state": d["state"], "groups": d["groups"], "done": d["done"], "total": d["total"]},
            "qwen": {"ready": ok, "why": why, "kind": qwen_kind(), "running": comfy_alive()},
            "settings": S.settings, "job": job}


# ---------------------------------------------------------------- HTTP

class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows SO_REUSEADDR would let a second copy bind the same port

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], ConnectionError):  # the browser closed the connection
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", cache="no-store"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/favicon.ico":
            return self._send(200, (HERE / "icon.ico").read_bytes(), "image/x-icon", "max-age=86400")
        if path == "/api/status":
            return self._json(200, status())
        if path == "/api/models":
            return self._json(200, models_status())
        if path == "/api/sessions":
            return self._json(200, sorted(S.sessions.values(), key=lambda s: s["id"], reverse=True))
        if path.startswith("/files/"):
            parts = [urllib.parse.unquote(p) for p in path[len("/files/"):].split("/")]
            if len(parts) == 2 and all(SAFE.match(p) and p not in (".", "..") for p in parts):
                f = out_root() / parts[0] / parts[1]
                if f.suffix == ".png" and f.is_file():
                    return self._send(200, f.read_bytes(), "image/png", "max-age=86400")
        self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if path == "/api/drafts":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    raise ValueError("Please enter a prompt.")
                n = max(1, min(int(body.get("n", S.settings["drafts"])), 40))
                return self._json(200, make_drafts(prompt[:2000], n))
            if path == "/api/finalize":
                sid, fs = str(body["session"]), body.get("final_seed")
                if sid not in S.sessions:
                    raise ValueError("unknown session")
                job = start_finalize(sid, int(body["seed"]),
                                     str(body.get("prompt") or "").strip()[:2000] or S.sessions[sid]["prompt"],
                                     max(0.2, min(float(body.get("denoise", S.settings["denoise"])), 1.0)),
                                     1328 if int(body.get("size", S.settings["size"])) == 1328 else 1024,
                                     max(1, min(int(body.get("variants", S.settings["variants"])), 4)),
                                     int(fs) if fs not in (None, "") else random.randrange(1, 2 ** 31))
                return self._json(200, {"job": job["id"]})
            if path == "/api/models/download":
                groups = body.get("groups") or [body.get("group")]
                dl_start([str(g) for g in groups])
                return self._json(200, models_status())
            if path == "/api/models/cancel":
                dl_cancel()
                return self._json(200, models_status())
            if path == "/api/models/delete":
                group = str(body.get("group", ""))
                if group not in dm.GROUPS:
                    raise ValueError("unknown model group")
                freed = delete_models(group)
                return self._json(200, models_status() | {"freed": freed})
            if path == "/api/settings":
                save_settings(body)
                return self._json(200, models_status())
            if path == "/api/open-folder":
                sid = str(body.get("session") or "")
                if sid and (not SAFE.match(sid) or sid not in S.sessions):
                    raise ValueError("unknown session")
                d = out_root() / sid if sid else out_root()
                d.mkdir(parents=True, exist_ok=True)
                os.startfile(d)  # noqa: S606 - our own output folder in Explorer
                return self._json(200, {"ok": True})
            if path == "/api/free":
                free_all()
                return self._json(200, status())
            if path == "/api/quit":
                self._json(200, {"ok": True})
                threading.Thread(target=quit_app, daemon=True).start()
                return None
            self._json(404, {"error": "not found"})
        except PermissionError as e:
            self._json(409, {"error": str(e)})
        except (ValueError, KeyError) as e:
            self._json(400, {"error": str(e)})
        except Exception as e:
            log(f"error at {path}: {e}")
            self._json(500, {"error": str(e)})


def quit_app():
    time.sleep(0.3)
    try:
        dl_cancel()
        comfy_stop()
    finally:
        log("stopped")
        os._exit(0)


def startup():
    if not os.environ.get("JEVERATION_WEIGHTS") and not jev_ready():
        S.note = NO_MODELS
        log("Jeveration's models are not downloaded yet: Models & settings in the app")
        return
    with S.gpu:
        try:
            WORKER.run(jev_to_gpu)
        except Exception as e:
            S.note = str(e)
            log(f"Jeveration is not loaded yet: {e}")


def main():
    start = int(arg("--port", PORT))
    out_root().mkdir(parents=True, exist_ok=True)
    load_sessions()
    try:
        name, total, cc = nvidia_smi("name,memory.total,compute_cap")
        S.gpu_name, S.gpu_total, S.gpu_cc = name, round(float(total) / 1024, 1), float(cc)
    except Exception:
        S.gpu_name = None
    server, url = None, None
    for port in range(start, start + 10):
        url = f"http://127.0.0.1:{port}/"
        try:
            server = Server(("127.0.0.1", port), Handler)
            break
        except OSError:
            try:  # already running? then just show it
                with urllib.request.urlopen(url + "api/status", timeout=2) as r:
                    if json.loads(r.read()).get("app") == APP:
                        log(f"{APP} is already running: opening {url}")
                        if "--no-browser" not in sys.argv:
                            webbrowser.open(url)
                        return
            except Exception:
                pass
    if server is None:
        raise SystemExit(f"No free port between {start} and {start + 9}.")
    ok, why = qwen_state()
    log(f"{APP} {VERSION} runs on {url} - close this window or press Ctrl+C to stop it")
    log(f"GPU: {S.gpu_name or 'no NVIDIA GPU found'}; images go to {out_root()}")
    log(f"Final images: Qwen-Image-2512 {qwen_kind()} + Wuli Turbo" if ok else f"Final images: {why}")
    threading.Thread(target=startup, daemon=True).start()
    threading.Thread(target=poller, daemon=True).start()
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("stopped")
        dl_cancel()
        comfy_stop()


if __name__ == "__main__":
    main()
