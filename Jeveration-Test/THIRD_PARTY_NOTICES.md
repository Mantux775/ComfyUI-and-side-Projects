# Third-party notices

Jeveration-Test itself (the folders `app` and `setup` of this repository) is MIT, see `LICENSE`. It builds on the
following work, each under its own license.

## In the installer

- **Jeveration** inference code, commit `cf74be36efe522bdf49adc3326fe233190731812` of
  [Carol-lyh/Jeveration](https://github.com/Carol-lyh/Jeveration), unmodified, in the folder `upstream`. Apache License
  2.0, Copyright 2026 The Jeveration Authors; it includes code of TA-TiTok
  ([bytedance/1d-tokenizer](https://github.com/bytedance/1d-tokenizer), Apache License 2.0). `LICENSE`, `NOTICE` and
  `THIRD_PARTY_NOTICES.md` of the project come along in that folder.
- **ComfyUI** 0.46.0 ([comfyanonymous/ComfyUI](https://github.com/comfyanonymous/ComfyUI)), unmodified, in the folder
  `comfyui`, only with the Qwen part. GNU General Public License v3.0; the license text is in that folder, the source
  code is the folder itself and the tag `v0.46.0` on GitHub. Jeveration-Test runs it as a separate program and talks to
  it over its local HTTP interface.
- **uv** ([astral-sh/uv](https://github.com/astral-sh/uv)), `tools\uv.exe`: MIT or Apache License 2.0, both texts next
  to it.

## Downloaded during the setup

- **Python 3.12.13**, a standalone build of [python-build-standalone](https://github.com/astral-sh/python-build-standalone):
  Python Software Foundation License and the licenses of the libraries it contains.
- **Python packages**: the exact lists are `setup/jeveration.lock` and `setup/comfyui.lock`. Among them PyTorch
  (BSD-3-Clause), Transformers, tokenizers, safetensors, timm and huggingface_hub (Apache License 2.0), triton-windows,
  flash-linear-attention and open_clip (MIT), comfy-kitchen (Apache License 2.0). Each keeps its own license.
- **Models from Hugging Face**, all Apache License 2.0 according to their model cards:

| Model | Repository | Part |
|---|---|---|
| Jeveration checkpoint and 512 px decoder | [linlinlinlinsdada/Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration) | drafts |
| Qwen3.5-4B, the frozen backbone | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | drafts |
| TA-TiTok tokenizer (codebook) | [turkeyju/tokenizer_tatitok_bl128_vq](https://huggingface.co/turkeyju/tokenizer_tatitok_bl128_vq) | drafts |
| CLIP ViT-L/14-336 text tower (OpenAI weights) | [timm/vit_large_patch14_clip_336.openai](https://huggingface.co/timm/vit_large_patch14_clip_336.openai) | drafts |
| Qwen-Image-2512 NVFP4 | [Hippotes/Qwen-Image-2512-quants](https://huggingface.co/Hippotes/Qwen-Image-2512-quants) | final images, RTX 50 |
| Qwen-Image-2512 INT8 | [LAXMAYDAY/Qwen-Image-2512-int8-tensorwise](https://huggingface.co/LAXMAYDAY/Qwen-Image-2512-int8-tensorwise) | final images, RTX 20/30/40 |
| Qwen2.5-VL-7B text encoder (FP8) and the Qwen-Image VAE | [Comfy-Org/Qwen-Image](https://huggingface.co/Comfy-Org/Qwen-Image) | final images |
| Wuli Turbo LoRA, 4 steps | [Wuli-art/Qwen-Image-2512-Turbo-LoRA](https://huggingface.co/Wuli-art/Qwen-Image-2512-Turbo-LoRA) | final images |

The revisions are pinned in `app/download_models.py`.
