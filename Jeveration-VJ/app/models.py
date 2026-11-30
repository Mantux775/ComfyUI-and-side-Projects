r"""The models of Jeveration-VJ: what is needed, where it is, and the download from Hugging Face.

- jeveration: the Jeveration checkpoint and its 512 px decoder, the frozen Qwen3.5-4B, the TA-TiTok codebook and the
  CLIP text tower (17.9 GB), the same pinned revisions as Jeveration-Test. When NVAI-open or Jeveration-Test has them
  already, the app takes those files and downloads nothing.
- ears: Whisper large-v3-turbo for words (1.6 GB), Mel-Band RoFormer to split the singing off the music (0.9 GB) and
  CLAP for sounds and the music style (0.8 GB). NVAI-open's audio models already have the RoFormer: then it is used.

The server runs the download as a child process:

    python -I -X utf8 models.py --models DIR --group jeveration|ears [--group ...] [--progress] [--only small]

Every file comes from a pinned revision into the Hugging Face cache under <models>\hf; finished files are skipped and
broken downloads resume. With --progress a line '##P <fraction> <done> <total> <label>' comes every second.
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from pathlib import Path

JEV = ("linlinlinlinsdada/Jeveration", "48c66dceebe76fbfa588072547d5360f8029ee29")
QWEN35 = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
TATITOK = ("turkeyju/tokenizer_tatitok_bl128_vq", "7650d466a955c754265d20e57513518a4e049f00")
CLIP = ("timm/vit_large_patch14_clip_336.openai", "81e38efc4637de5023b10e75a7f9bd1c6fa6b010")
WHISPER = ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf")   # MIT
SEPARATOR = ("KimberleyJSN/melbandroformer", "ac9b0614ab3cd7f77219e18ba494dfd93956c348")   # MIT from this revision
CLAP = ("laion/larger_clap_general", "ada0c23a36c4e8582805bb38fec3905903f18b41")

GROUPS = {
    "jeveration": {"title": "Jeveration", "files": [
        (*JEV, "config.json", 934),
        (*JEV, "jeveration.pt", 4007527327),
        (*JEV, "decoder512.pt", 1220959746),
        (*QWEN35, "LICENSE", 11544),
        (*QWEN35, "config.json", 3161),
        (*QWEN35, "chat_template.jinja", 7756),
        (*QWEN35, "merges.txt", 3353259),
        (*QWEN35, "vocab.json", 6722759),
        (*QWEN35, "tokenizer.json", 12807982),
        (*QWEN35, "tokenizer_config.json", 16710),
        (*QWEN35, "preprocessor_config.json", 390),
        (*QWEN35, "video_preprocessor_config.json", 385),
        (*QWEN35, "model.safetensors.index.json", 76196),
        (*QWEN35, "model.safetensors-00001-of-00002.safetensors", 5329398688),
        (*QWEN35, "model.safetensors-00002-of-00002.safetensors", 3990429408),
        (*TATITOK, "config.json", 745),
        (*TATITOK, "model.safetensors", 1564268440),
        (*CLIP, "open_clip_model.safetensors", 1711828444),
    ]},
    "ears": {"title": "Whisper + RoFormer + CLAP", "files": [
        (*WHISPER, "config.json", 2263),
        (*WHISPER, "model.bin", 1617884929),
        (*WHISPER, "preprocessor_config.json", 340),
        (*WHISPER, "tokenizer.json", 2710337),
        (*WHISPER, "vocabulary.json", 1068114),
        (*SEPARATOR, "MelBandRoformer.ckpt", 913106900),
        (*CLAP, "config.json", 643),
        (*CLAP, "merges.txt", 456318),
        (*CLAP, "preprocessor_config.json", 541),
        (*CLAP, "pytorch_model.bin", 776444665),
        (*CLAP, "special_tokens_map.json", 280),
        (*CLAP, "tokenizer.json", 2108774),
        (*CLAP, "tokenizer_config.json", 1362),
        (*CLAP, "vocab.json", 798293),
    ]},
}


def group_bytes(group: str) -> int:
    return sum(f[3] for f in GROUPS[group]["files"])


def snapshot(models: Path, repo: str, revision: str) -> Path:
    return Path(models) / "hf" / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def cache_path(models: Path, repo: str, revision: str, file: str) -> Path:
    return snapshot(models, repo, revision) / file


def missing(models: Path, group: str) -> list:
    files = [e for e in GROUPS[group]["files"] if not cache_path(models, e[0], e[1], e[2]).is_file()]
    if group == "ears":      # a model that is there already in another place is not missing
        found = _ear_found(models)
        files = [e for e in files if not found.get(EAR_ROLE.get(e[0]))]
    return files


# ---------------------------------------------------------------- where the models are

def _nvai_data() -> list[Path]:
    """NVAI-open's data folder (it keeps Jeveration in <data>\\jeveration, flat)"""
    found = []
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\NV-AI") as k:
            found.append(Path(winreg.QueryValueEx(k, "DataDir")[0]))
    except OSError:
        pass
    found.append(Path(os.environ.get("LOCALAPPDATA", "")) / "NV-AI")
    return found


def _flat_ok(d: Path) -> bool:
    return all((d / p).is_file() for p in ("jeveration/jeveration.pt", "jeveration/decoder512.pt",
                                           "qwen3.5-4b/config.json", "tatitok/model.safetensors",
                                           "clip/open_clip_model.safetensors"))


def jeveration_dirs(models: Path) -> dict | None:
    """the folders Jeveration loads from ({'jeveration', 'qwen', 'tatitok', 'clip'}), or None: a folder named in
    VJ_MODELS (flat), NVAI-open's, Jeveration-Test's or our own download"""
    own_only = bool(os.environ.get("VJ_ONLY_OWN_MODELS"))   # tests: as on a PC without NVAI-open and Jeveration-Test
    flat = []
    if os.environ.get("VJ_MODELS"):
        flat.append(Path(os.environ["VJ_MODELS"]))
    if not own_only:
        flat += [d / "jeveration" for d in _nvai_data()]
    for d in flat:
        if _flat_ok(d):
            return {"jeveration": d / "jeveration", "qwen": d / "qwen3.5-4b", "tatitok": d / "tatitok",
                    "clip": d / "clip", "from": str(d)}
    caches = [Path(models)] + ([] if own_only else [Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Jeveration-Test" / "models"])
    for m in caches:
        if not missing(m, "jeveration"):
            return {"jeveration": snapshot(m, *JEV), "qwen": snapshot(m, *QWEN35), "tatitok": snapshot(m, *TATITOK),
                    "clip": snapshot(m, *CLIP), "from": str(m)}
    return None


EAR_ROLE = {WHISPER[0]: "whisper", SEPARATOR[0]: "separator", CLAP[0]: "clap"}


def _complete(models: Path, model: tuple) -> bool:
    return all(cache_path(models, *e[:3]).is_file() for e in GROUPS["ears"]["files"] if e[0] == model[0])


def _ear_found(models: Path) -> dict:
    """each listening model where it is already: a folder of its own (models\\whisper-large-v3-turbo,
    models\\melroformer_kim, models\\clap), NVAI-open's audio models (the RoFormer), else the download; None if not"""
    models = Path(models)
    found = {"whisper": None, "separator": None, "clap": None}
    if (models / "whisper-large-v3-turbo" / "model.bin").is_file():
        found["whisper"] = models / "whisper-large-v3-turbo"
    elif _complete(models, WHISPER):
        found["whisper"] = snapshot(models, *WHISPER)
    nvai = [] if os.environ.get("VJ_ONLY_OWN_MODELS") else [p / "Audio-Modelle" / "melroformer_kim" for p in _nvai_data()]
    for d in [models / "melroformer_kim"] + nvai:
        if (d / "MelBandRoformer.ckpt").is_file():
            found["separator"] = d / "MelBandRoformer.ckpt"
            break
    else:
        if _complete(models, SEPARATOR):
            found["separator"] = cache_path(models, *SEPARATOR, "MelBandRoformer.ckpt")
    if (models / "clap" / "config.json").is_file():
        found["clap"] = models / "clap"
    elif _complete(models, CLAP):
        found["clap"] = snapshot(models, *CLAP)
    return found


def ear_dirs(models: Path) -> dict | None:
    """Whisper (a folder), the RoFormer (its checkpoint) and CLAP (a folder), or None while one is missing"""
    found = _ear_found(models)
    return found if all(found.values()) else None


def state(models: Path) -> dict:
    """what is there and what is still missing, for the page"""
    jev = jeveration_dirs(models)
    out = {"jeveration": {"ok": jev is not None, "from": jev["from"] if jev else None,
                          "missing_gb": 0 if jev else round(sum(e[3] for e in missing(models, "jeveration")) / 1e9, 1)}}
    out["ears"] = {"ok": ear_dirs(models) is not None,
                   "missing_gb": round(sum(e[3] for e in missing(models, "ears")) / 1e9, 1)}
    if out["ears"]["ok"]:
        out["ears"]["missing_gb"] = 0
    return out


# ---------------------------------------------------------------- the download (child process)

class Progress:
    """a line '##P <fraction> <done bytes> <total bytes> <label>' every second: finished files plus the growing
    .incomplete file in the cache folder of the repository"""

    def __init__(self, models: Path, total: int, on: bool):
        self.models, self.total, self.on = Path(models), total, on
        self.done, self.repo, self.label = 0, None, ""
        self.stop = threading.Event()
        if on:
            threading.Thread(target=self._loop, daemon=True).start()

    def partial(self) -> int:
        if not self.repo:
            return 0
        blobs = self.models / "hf" / "hub" / ("models--" + self.repo.replace("/", "--")) / "blobs"
        return sum(f.stat().st_size for f in blobs.glob("*.incomplete")) if blobs.is_dir() else 0

    def emit(self) -> None:
        if self.on:
            done = min(self.total, self.done + self.partial())
            print(f"##P {done / self.total if self.total else 1:.4f} {done} {self.total} {self.label}", flush=True)

    def _loop(self) -> None:
        while not self.stop.wait(1.0):
            try:
                self.emit()
            except OSError:
                pass


def fetch(repo: str, revision: str, name: str, size: int, models: Path, progress: Progress) -> str:
    from huggingface_hub import hf_hub_download
    if size > shutil.disk_usage(models).free - 1e9:
        raise SystemExit(f"Not enough disk space for {name} ({size / 1e9:.1f} GB) in {models}.")
    print(f"  download  {repo}/{name} ({size / 1e9:.2f} GB)", flush=True)
    progress.repo, progress.label = repo, Path(name).name
    for attempt in range(1, 6):
        try:
            path = hf_hub_download(repo, name, revision=revision)
            progress.done += size
            progress.emit()
            return path
        except Exception as e:
            if attempt == 5:
                raise
            print(f"  retry {attempt}/4 in 10 s: {e}", flush=True)
            time.sleep(10)


def main() -> None:
    argv = sys.argv
    models = Path(argv[argv.index("--models") + 1]) if "--models" in argv else Path(__file__).resolve().parent.parent / "models"
    groups = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--group"] or list(GROUPS)
    for g in groups:
        if g not in GROUPS:
            raise SystemExit(f"unknown group {g}; known: {', '.join(GROUPS)}")
    os.environ["HF_HOME"] = str(models / "hf")
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS downloads, resumable
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    import warnings
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
    only_small = "--only" in argv and argv[argv.index("--only") + 1] == "small"  # for tests: files under 50 MB

    (models / "hf").mkdir(parents=True, exist_ok=True)
    print(f"Models folder: {models} ({shutil.disk_usage(models).free / 1e9:.0f} GB free)", flush=True)
    todo = [e for g in groups for e in missing(models, g) if not (only_small and e[3] > 50e6)]
    total = sum(e[3] for e in todo)
    print(f"To download: {len(todo)} files, {total / 1e9:.1f} GB", flush=True)
    progress = Progress(models, total, "--progress" in argv)
    progress.emit()
    try:
        for repo, rev, name, size in todo:
            fetch(repo, rev, name, size, models, progress)
    finally:
        progress.stop.set()
    print("All models are there.", flush=True)


if __name__ == "__main__":
    main()
