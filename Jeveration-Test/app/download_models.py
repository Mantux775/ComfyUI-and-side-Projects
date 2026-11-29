r"""The models of Jeveration-Test: what each part needs, whether it is there, and the download from Hugging Face.

The app runs this as a child process from its Models tab:

    <install>\venv\Scripts\python.exe -I -X utf8 download_models.py --models DIR --group jeveration|qwen-nvfp4|qwen-int8
                                                                    [--group ...] [--progress] [--only small]

Every file comes from a pinned revision into the Hugging Face cache under <models>\hf; finished files are skipped and
broken downloads resume. The files of the Qwen part are also linked (hard links, no extra space) into
<models>\comfy\<folder>\, where the app's own ComfyUI finds them. The revisions of Qwen3.5-4B, TA-TiTok and CLIP are the
ones Jeveration pins in jeveration/config.py. With --progress a line '##P <fraction> <done> <total> <label>' comes
every second.
"""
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
COMFY = ("Comfy-Org/Qwen-Image", "1f12b17be14c89b026c51a91d67c32f84bb047bc")
WULI = ("Wuli-art/Qwen-Image-2512-Turbo-LoRA", "5f56f05d8c57093e1f2d27826bc9a6c8b16869f7")
NVFP4 = ("Hippotes/Qwen-Image-2512-quants", "ae663314bac3d6a1e5142b284fe200815a98d2b1")
INT8 = ("LAXMAYDAY/Qwen-Image-2512-int8-tensorwise", "26e54e4418a2bde66862cc396e2c9ba5fe8471da")

# file entries: (repository, revision, file, bytes, ComfyUI folder or None). Only what text-to-image needs: the
# image-to-image decoder of Jeveration is left out.
_JEV_FILES = [
    (*JEV, "config.json", 934, None),
    (*JEV, "jeveration.pt", 4007527327, None),
    (*JEV, "decoder512.pt", 1220959746, None),
    (*QWEN35, "LICENSE", 11544, None),
    (*QWEN35, "config.json", 3161, None),
    (*QWEN35, "chat_template.jinja", 7756, None),
    (*QWEN35, "merges.txt", 3353259, None),
    (*QWEN35, "vocab.json", 6722759, None),
    (*QWEN35, "tokenizer.json", 12807982, None),
    (*QWEN35, "tokenizer_config.json", 16710, None),
    (*QWEN35, "preprocessor_config.json", 390, None),
    (*QWEN35, "video_preprocessor_config.json", 385, None),
    (*QWEN35, "model.safetensors.index.json", 76196, None),
    (*QWEN35, "model.safetensors-00001-of-00002.safetensors", 5329398688, None),
    (*QWEN35, "model.safetensors-00002-of-00002.safetensors", 3990429408, None),
    (*TATITOK, "config.json", 745, None),
    (*TATITOK, "model.safetensors", 1564268440, None),
    (*CLIP, "open_clip_model.safetensors", 1711828444, None),
]
_QWEN_COMMON = [
    (*COMFY, "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", 9384670680, "text_encoders"),
    (*COMFY, "split_files/vae/qwen_image_vae.safetensors", 253806246, "vae"),
    (*WULI, "Wuli-Qwen-Image-2512-Turbo-LoRA-4steps-V3.0-bf16.safetensors", 1179883224, "loras"),
]
QWEN_MODEL = {  # the diffusion model: NVFP4 for RTX 50 (FP4 in hardware, needs CUDA 13), INT8 for RTX 20/30/40
    "nvfp4": (*NVFP4, "qwen-image-2512-nvfp4-v2.safetensors", 14896156794, "diffusion_models"),
    "int8": (*INT8, "qwen-image-2512-int8-tensorwise.safetensors", 20555635384, "diffusion_models"),
}
GROUPS = {
    "jeveration": {"title": "Jeveration", "use": "drafts", "files": _JEV_FILES,
                   "about": "The Jeveration checkpoint and its 512 px decoder, the frozen Qwen3.5-4B, the TA-TiTok "
                            "codebook and CLIP's text tower. Needed for the drafts."},
    "qwen-nvfp4": {"title": "Qwen-Image-2512 NVFP4 + Wuli Turbo", "use": "final images", "kind": "nvfp4",
                   "files": [QWEN_MODEL["nvfp4"]] + _QWEN_COMMON,
                   "about": "For RTX 50 cards, which compute FP4 in hardware. With the Qwen2.5-VL-7B text encoder "
                            "(FP8), the VAE and the Wuli Turbo LoRA (4 steps)."},
    "qwen-int8": {"title": "Qwen-Image-2512 INT8 + Wuli Turbo", "use": "final images", "kind": "int8",
                  "files": [QWEN_MODEL["int8"]] + _QWEN_COMMON,
                  "about": "For RTX 20, 30 and 40 cards. With 16 GB, ComfyUI keeps part of the 20.6 GB model in RAM. "
                           "Same text encoder, VAE and LoRA as the NVFP4 version."},
}
QWEN_COMMON = _QWEN_COMMON


def group_bytes(group):
    return sum(f[3] for f in GROUPS[group]["files"])


def cache_path(models, repo, revision, file):
    return Path(models) / "hf" / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / file


def comfy_path(models, folder, file):
    return Path(models) / "comfy" / folder / Path(file).name


def link(src, dst):
    """a hard link (no extra space), or a copy on a drive without hard links"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == Path(src).stat().st_size:
        return
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def group_state(models, group):
    """-> (bytes there, bytes in all, missing entries); also restores missing ComfyUI links of finished files"""
    have, missing = 0, []
    for entry in GROUPS[group]["files"]:
        repo, rev, file, size, folder = entry
        p = cache_path(models, repo, rev, file)
        if p.is_file():
            have += size
            if folder and not comfy_path(models, folder, file).is_file():
                try:
                    link(p, comfy_path(models, folder, file))
                except OSError:
                    pass
        else:
            missing.append(entry)
    return have, group_bytes(group), missing


def delete_group(models, group):
    """removes the files of a group that no other complete group needs -> bytes freed"""
    keep = set()
    for g in GROUPS:
        if g != group and not group_state(models, g)[2]:
            keep |= {(e[0], e[2]) for e in GROUPS[g]["files"]}
    freed = 0
    for repo, rev, file, size, folder in GROUPS[group]["files"]:
        if (repo, file) in keep:
            continue
        cached = cache_path(models, repo, rev, file)
        if cached.is_file():
            cached.unlink()
            freed += size
        if folder:  # a hard link to the same data: no extra bytes
            comfy_path(models, folder, file).unlink(missing_ok=True)
    return freed


class Progress:
    """a line '##P <fraction> <done bytes> <total bytes> <label>' every second: finished files plus the growing
    .incomplete file in the cache folder of the repository"""

    def __init__(self, models, total, on):
        self.models, self.total, self.on = Path(models), total, on
        self.done, self.repo, self.label = 0, None, ""
        self.stop = threading.Event()
        if on:
            threading.Thread(target=self._loop, daemon=True).start()

    def partial(self):
        if not self.repo:
            return 0
        blobs = self.models / "hf" / "hub" / ("models--" + self.repo.replace("/", "--")) / "blobs"
        return sum(f.stat().st_size for f in blobs.glob("*.incomplete")) if blobs.is_dir() else 0

    def emit(self):
        if self.on:
            done = min(self.total, self.done + self.partial())
            print(f"##P {done / self.total if self.total else 1:.4f} {done} {self.total} {self.label}", flush=True)

    def _loop(self):
        while not self.stop.wait(1.0):
            try:
                self.emit()
            except OSError:
                pass


def fetch(repo, revision, name, size, models, progress):
    """one missing file into the cache -> its path"""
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


def main():
    argv = sys.argv
    models = Path(argv[argv.index("--models") + 1]) if "--models" in argv else Path(__file__).resolve().parent.parent / "models"
    groups = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--group"] or ["jeveration"]
    for g in groups:
        if g not in GROUPS:
            raise SystemExit(f"unknown group {g}; known: {', '.join(GROUPS)}")
    os.environ["HF_HOME"] = str(models / "hf")
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS downloads, resumable
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"  # our own progress lines instead
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"  # without symlinks the cache keeps plain files: fine here
    import warnings
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
    only_small = "--only" in argv and argv[argv.index("--only") + 1] == "small"  # for tests: files under 50 MB

    (models / "hf").mkdir(parents=True, exist_ok=True)
    print(f"Models folder: {models} ({shutil.disk_usage(models).free / 1e9:.0f} GB free)", flush=True)
    todo, seen = [], set()
    for g in groups:
        for entry in group_state(models, g)[2]:
            if (entry[0], entry[2]) not in seen and not (only_small and entry[3] > 50e6):
                seen.add((entry[0], entry[2]))
                todo.append(entry)
    total = sum(e[3] for e in todo)
    print(f"To download: {len(todo)} files, {total / 1e9:.1f} GB", flush=True)
    progress = Progress(models, total, "--progress" in argv)
    progress.emit()
    try:
        for repo, rev, name, size, folder in todo:
            path = fetch(repo, rev, name, size, models, progress)
            if folder:
                link(path, comfy_path(models, folder, name))
    finally:
        progress.stop.set()
    for g in groups:
        group_state(models, g)  # links of files that were there already
    print("All models are there.", flush=True)


if __name__ == "__main__":
    main()
