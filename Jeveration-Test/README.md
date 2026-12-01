# Jeveration-Test

Ten image drafts in about one and a half seconds, and the one you like finished at 1024 × 1024. A small Windows app to try
[Jeveration](https://github.com/Carol-lyh/Jeveration), an image model that writes the whole picture in one forward pass
of a language model. The final image comes from Qwen-Image-2512 with the Wuli Turbo LoRA. Everything runs on your own
NVIDIA card, and nothing else has to be installed.

## Download

| System | Setup |
|---|---|
| Windows 10/11, NVIDIA RTX 30, 40 or 50 with 16 GB | [**Jeveration-Test-Setup-1.1.0.exe**](https://github.com/Mantux775/ComfyUI-and-side-Projects/releases/download/jeveration-test-v1.1.0/Jeveration-Test-Setup-1.1.0.exe) (25 MB) |

Run it, then start Jeveration-Test and download the models under "Models & settings". The setup is not signed, so
Windows SmartScreen may warn: "More info", then "Run anyway". [Hardware](#hardware) · [How to use it](#how-to-use-it) ·
[All releases](https://github.com/Mantux775/ComfyUI-and-side-Projects/releases)

![Jeveration-Test: ten drafts of an autumn village with their time per image, a picked draft and its final image](images/app-drafts.jpg)

## What Jeveration is

Image models like Qwen-Image, FLUX, Krea 2 or SDXL are diffusion models: they start from random noise, and their network
runs once per step and takes away part of the noise, 4 to 50 times per image. Jeveration takes another way. It is a
frozen vision-language model, Qwen3.5-4B with small adapters, that reads the prompt together with 128 empty image tokens.
The seed fills those tokens at random. In a single forward pass the model decides all 128 tokens at once: each one
becomes a code from a codebook of 8192 entries. A decoder (from TA-TiTok) then turns the 128 codes into 512 × 512
pixels. The authors call it a "System One" model: the picture is one quick decision instead of a slow refinement.

![Diffusion: noise, many runs of the network, the VAE decoder, the image. Jeveration: prompt and 128 empty tokens, one run of Qwen3.5-4B, 128 image codes, the decoder, the image](images/jeveration-vs-diffusion.jpg)

Paper: [Jeveration: System One Models Now Generate](https://arxiv.org/abs/2611.24738) (Liu, Li, Zhang, Wang, 2026). The
same checkpoint also turns edge and depth maps into pictures, restyles photos and estimates depth and segments; this app
uses only text to image.

In practice that means: very fast drafts with good composition and light, but no readable lettering, fewer construction
details and only 512 × 512. That is why the app has a second step. Qwen-Image-2512 redraws the picked draft as
image-to-image at 1024 × 1024 in 4 steps, keeps its layout and fixes what Jeveration cannot do.

## Hardware

| | Needed | Tested on |
|---|---|---|
| Graphics card | NVIDIA RTX 30, 40 or 50 series with 16 GB of VRAM | RTX 5060 Ti 16 GB |
| Driver | 570 or newer, 580 or newer for the final images (CUDA 13) | 621.40 |
| System RAM | 32 GB | 64 GB DDR4-3200 |
| Disk | about 60 GB free on an SSD | NVMe SSD, PCIe 4.0 |
| System | Windows 10 or 11, 64-bit | Windows 11 |

- **It does not have to be an RTX 50.** Jeveration runs from the RTX 30 series (Ampere) on, because it computes in
  bfloat16 and its kernels need CUDA and Triton. It takes 9.4 GB of VRAM, at most about 11 GB, and the final image
  needs the whole card, so it needs 16 GB:
  RTX 3090 and 3090 Ti, RTX 4060 Ti 16 GB, 4070 Ti Super, 4080, 4090, RTX 5060 Ti 16 GB, 5070 Ti, 5080, 5090, and
  laptops with 16 GB such as the RTX 4090 or 5080 Laptop GPU.
- **The RTX 50 series is faster for the final image.** Its Qwen-Image-2512 version is NVFP4, which those cards compute
  in hardware. RTX 30 and 40 cards get the INT8 version; with 16 GB, ComfyUI keeps part of its 20.6 GB in RAM. The app
  picks the right one, and the Models tab marks it as recommended.
- **Not supported:** cards with 12 GB or less (RTX 3060, 4070, 5070: untested, Jeveration alone takes up to about
  11 GB), RTX 20 and older (no bfloat16 in hardware, and no GeForce with 16 GB), AMD, Intel and Apple graphics.
- I tested only on the RTX 5060 Ti. The other cards should work by the numbers above, but I could not try them.

## How to use it

1. **Install.** The setup copies the app and then downloads Python 3.12 and the packages, PyTorch with CUDA among them:
   about 6 GB, with its progress in percent.
2. **Download the models.** The app opens in your browser as a local page (`http://127.0.0.1:8134`). On the first start
   it shows "First download the models" and opens **Models & settings**. Download Jeveration (17.9 GB) for the drafts and
   the recommended Qwen-Image-2512 version (25.7 GB NVFP4 or 31.4 GB INT8) for the final images. You can cancel and
   resume a download; finished files are kept. When Jeveration is there, it loads by itself (20 to 35 s).

   ![First start: the hint to download the models first, and the three model packages with their sizes and Download buttons](images/app-first-start.jpg)
3. **Make drafts.** Write the prompt in English, in whole sentences: medium and style, subject, light, background. "10
   drafts" (or Ctrl+Enter) makes ten 512 × 512 images, each with its own random seed. The time per image shows at the
   top and on every draft.
4. **Finish one.** Click a draft (or press 1 to 0) and press "Finish". The slider "Freedom for Qwen" sets how much Qwen
   may change: 0.55 keeps subject, shape and angle and draws lettering and details new; 0.70 keeps the layout, but parts
   can go (a lid went missing); 0.85 may change the angle. Size 1024² or 1328², 1, 2 or 4 variants.
5. **Stop.** "Free the GPU" moves Jeveration to system RAM and stops the Qwen part, for example before a game; the next
   drafts bring it back. "Quit" or closing the console window ends everything, the hidden ComfyUI included.

![Models & settings: Jeveration and Qwen-Image-2512 NVFP4 ready, the INT8 version downloading at 32 MB/s, below the model settings](images/app-models.jpg)

**Model settings:** which Qwen-Image-2512 version to use (automatic, NVFP4, INT8), the steps of the final image (the
LoRA is made for 4) and the strength of the LoRA, whether Qwen stays in RAM between final images (automatic: with 48 GB of
RAM or more; then the next one starts faster), the defaults for denoise, size, variants and drafts per round, and the
output folder.

**Where things go:** images into `Pictures\Jeveration-Test\<date>_<prompt>\` (`draft_s<seed>.png`,
`final_s<draft seed>_f<seed>_d<denoise>_<size>_<n>.png` and `info.json` with prompt, seeds and times); the app, its
Python and the models into the install folder (`%LOCALAPPDATA%\Programs\Jeveration-Test`). After the downloads the app
works offline: no telemetry, ComfyUI runs with `--offline`.

**Uninstall** in the Start menu removes the app, Python, the packages and the models; your images stay.

## Test results

Measured on the PC in the table above: the drafts with 1.1.0, the final images with the installed app 1.0.0 (the Qwen
part has not changed since).

| Step | Time |
|---|---|
| Start: load Jeveration and warm up (Triton compiles its kernels) | 20 to 35 s |
| 10 drafts | 1.1 to 1.9 s, **84 to 90 ms per image** (a new prompt length: the first draft 0.4 to 0.6 s) |
| Final image, 1024², right after drafts (Qwen comes back onto the GPU) | about 25 s, 20 s of it Qwen |
| Final image with 2 variants | 27 to 29 s |
| First final image after the start (ComfyUI starts, Qwen loads from the disk) | 45 to 60 s |
| 10 drafts after "Free the GPU" (Jeveration back from RAM) | 3.8 s: 1.8 s back, 2.0 s for the drafts |

Only one model fits into 16 GB at a time, so for a final image Jeveration moves to RAM (3 s) and comes back afterwards
(2 s). Why the drafts got faster: [Speed](#speed).

![Three drafts and their final images: twice a crate whose letter salad became "SUPPLIES", once an autumn village whose houses became wooden and got smoke from their chimneys](images/draft-to-final.jpg)

Qwen keeps what the draft got right and fixes the rest: the crates kept shape, angle and light, and their letter salad
became "SUPPLIES" in all four runs; the village kept its bridge and the row of houses and got the wooden houses with
chimney smoke that the prompt asked for.

How Jeveration's drafts compare with diffusion models, four prompts and nothing picked (from my
[Jeveration test](https://github.com/Mantux775/NVAI-open/blob/main/docs/JEVERATION.md)):

![Four prompts from Jeveration at 512 × 512, Krea 2 Turbo at 512 × 512 and 1024 × 1024, and Qwen-Image-2512 with the Wuli Turbo LoRA at 1024 × 1024](images/jeveration-compare.jpg)

- **Composition and light work:** the harbor at sunrise with a red boat in front and a row of separate sailing boats
  behind it came out with all four seeds, the blacksmith stood in the frame from head to boots four times out of four.
- **No lettering:** instead of "SUPPLIES" the crate got letter salad with every seed; Krea 2 Turbo and Qwen wrote it
  correctly.
- **Fewer details:** the rope handles through drilled holes were missing, and at 512 × 512 faces and hands stay rough.
- **About 30 times faster** than Krea 2 Turbo at the same size: 0.12 s against 3.8 s per image in a batch of 4.

<details><summary>Memory and software</summary>

- VRAM: Jeveration takes 9.4 GB, PyTorch reserves at most 10.5 GB (1.0.0: 13.9 GB, at most 14.2 GB); with both of its
  decoders (15.1 GB in 1.0.0) Windows moved part of it into shared memory and an image took 3.6 s instead of 0.2 s, so
  the app loads only the text-to-image decoder and keeps the vision tower in RAM. While Qwen draws, 15.1 of 16.3 GB
  are in use.
- RAM: the app takes up to 17.2 GB while Jeveration waits in RAM (10.4 GB while it is on the GPU, Qwen's word table
  included), ComfyUI about 6 GB while drawing. Over four round trips GPU → RAM → GPU the app stayed at the same size.
- Software: Python 3.12.13; Jeveration with PyTorch 2.7.1 (CUDA 12.8), triton-windows 3.3.1, flash-linear-attention
  0.5.2 and Transformers 5.12.1 (code at commit `cf74be3`); the final images with ComfyUI 0.46.0, PyTorch 2.14.1 (CUDA
  13.0) and comfy-kitchen 0.2.41. Qwen-Image-2512 NVFP4 with the Wuli Turbo LoRA V3.0: 4 steps, CFG 1, euler/simple,
  shift 3.1.
- Hardware: NVIDIA GeForce RTX 5060 Ti 16 GB (driver 621.40), AMD Ryzen 7 5700X, 64 GB DDR4-3200, NVMe SSD (PCIe 4.0),
  Windows 11.

</details>

## Speed

Since 1.1.0 the app loads Jeveration as [NVAI-open](https://github.com/Mantux775/NVAI-open) and
[Jeveration-VJ](../Jeveration-VJ/) do and draws its drafts as recorded CUDA graphs:

- **9.4 instead of 13.7 GB on the card:** Jeveration's LoRA adapters (rank 256 on every layer of the backbone, kept in
  fp32 and computed again for every image) are folded into the backbone once; the image head, the decoder and the CLIP
  text tower are kept in bfloat16, as they compute under autocast anyway; Qwen's word table stays in RAM. With 13.7 GB
  next to a Windows desktop using 1.3 GB, Windows had moved 0.4 GB of 1.0.0's Jeveration into shared memory, and a
  draft took 375 to 415 ms instead of about 200.
- **85 instead of 143 ms per draft:** Python handed the backbone's 2300 small kernels to the GPU one by one, and the
  card mostly waited. The app records them once per prompt length as CUDA graphs and replays them; the random draws
  stay outside, in the same order, so a seed gives the same draft bit for bit as without the graphs (16 of 16).
- **The same drafts in look, not in pixels:** the LoRA is rounded once to bfloat16. With the same seeds 97 % of the
  image codes stayed the same, and layout, subject and light with them:

![The same eight seeds with 1.0.0 (top) and 1.1.0 (bottom): four stone cottages and four harbors, nearly the same in every detail](images/old-new.jpg)

## Build the setup yourself

`setup\build-setup.ps1` builds `Jeveration-Test-Setup-<version>.exe` with [Inno Setup 6](https://jrsoftware.org/isinfo.php)
and [uv](https://docs.astral.sh/uv/). It fetches Jeveration's code at commit `cf74be3` and ComfyUI v0.46.0 from GitHub.
The exact package versions with hashes are in `setup\jeveration.lock` and `setup\comfyui.lock`, the pinned model
revisions in `app\download_models.py`.

## Credits and licenses

- [Jeveration](https://github.com/Carol-lyh/Jeveration) by Yuhe Liu, Qi Li, Shihua Zhang and Xinchao Wang: code and
  weights Apache-2.0; it builds on [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0),
  [TA-TiTok](https://github.com/bytedance/1d-tokenizer) by ByteDance (Apache-2.0) and the CLIP ViT-L/14-336 text tower.
- [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) (Apache-2.0) as
  [NVFP4](https://huggingface.co/Hippotes/Qwen-Image-2512-quants) and
  [INT8](https://huggingface.co/LAXMAYDAY/Qwen-Image-2512-int8-tensorwise), text encoder and VAE from
  [Comfy-Org](https://huggingface.co/Comfy-Org/Qwen-Image), and the
  [Wuli Turbo LoRA](https://huggingface.co/Wuli-art/Qwen-Image-2512-Turbo-LoRA) (Apache-2.0).
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (GPL-3.0) runs the final images as a separate program;
  [uv](https://github.com/astral-sh/uv) sets up Python. The settings for Qwen with the Wuli Turbo LoRA are the ones of
  [NVAI-open](https://github.com/Mantux775/NVAI-open).
- The app itself: MIT. All licenses: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
