# Face fix for HyperFlow in ComfyUI

A fix for small, distant faces in MiniMax H3 videos made with squired's workflow
[HyperFlow in ComfyUI: 2X faster MiniMax H3 alternative + 6 GB VRAM](https://civitai.com/articles/40033/hyperflow-in-comfyui-2x-faster-minimax-h3-alternative-6gb-vram)
(video: [youtu.be/Q9y4km0DKyw](https://youtu.be/Q9y4km0DKyw)). It re-renders only the face at 512 px with the clip's own
soundtrack anchored and pastes it back: clear eyes and lips that follow the words. Hair, background and head motion stay
as they are.

![Pier, face 24 to 35 px, fixed with the HyperFlow models of the workflow](images/pier_before_after_workflow_hyperflow.jpg)

## Why

MiniMax H3's video VAE packs 16 × 16 pixels into one latent cell, so a 30 px face is about 2 × 2 cells and an 80 px face
about 5 × 5. Eyes turn to mush and the mouth only opens and closes like a puppet. With 2 steps and SelfLift's
half-resolution start it gets worse: same prompt and seed, the 2-step run shows a dark patch instead of a mouth.

![Same prompt and seed: official pi-H3 DWD workflow against the HyperFlow workflow with 2 and 4 steps](images/comparison_official_vs_hyperflow_workflow.jpg)

## How it works

1. **H3 Face Track Crop** follows one face (OpenCV YuNet), cuts a steady square around it and scales it to 512 px.
2. **H3 Video Into AV Latent** puts the crop into an H3 latent; ComfyUI's `MiniMaxH3AddGuide` anchors the clip's audio.
3. One pi-H3 step from sigma 0.70 re-renders eyes and mouth; the anchored audio drives the lips.
4. **H3 Face Paste** puts back only the face (brows to chin), with the new detail smoothed over 5 frames.

Settings:
- `ManualSigmas` `0.69565, 0` = medium (default, keeps the person); `0.89930, 0.69565, 0` = strong (more detail, can
  change the face).
- `crop_factor` 2.2 for faces of 60 to 110 px, 3.0 under 40 px. Faces over about 110 px are fine and are left alone.
- In the face prompt, write the exact spoken line in `<d>[English] ...</d>` and name nothing that moves past the face.
- Keep `align` off in H3 Face Paste: aligning per frame makes the face swim inside the head.

| Medium | Strong |
|---|---|
| ![medium](images/pier_before_after_medium.jpg) | ![strong](images/pier_before_after_strong.jpg) |

## Measurements

Hardware: NVIDIA RTX 5060 Ti 16 GB with PyTorch capped to 6 GB and `--reserve-vram 9.9` (behaves like a 6 GB card),
AMD Ryzen 7 5700X, 64 GB DDR4-3200, NVMe SSD (PCIe 4.0), Windows 11, ComfyUI 0.46.0, PyTorch 2.14.1 + CUDA 13.0.
Times end to end, including model loading from RAM; peak VRAM of the ComfyUI process about 6.0 to 6.3 GB.

| Run (1120 × 640, 124 frames = 5.2 s, 24 fps) | Time | Face size |
|---|---|---|
| Official pi-H3 DWD workflow, 4 steps | 151 s | 80 to 85 px |
| HyperFlow workflow, 2 steps, with SelfLift | 66 to 78 s | 64 to 123 px |
| HyperFlow workflow, 2 steps, without SelfLift | 46 to 48 s | 100 to 166 px |
| HyperFlow workflow, 4 steps, with SelfLift | 120 s | 65 to 70 px |
| Face fix alone, first version (512 px, detector on every frame) | 77 s cold, 35 s with models loaded | 24 to 35 px |
| **Face fix alone, faster version (448 px, detector on every 3rd frame)** | **37 s with models loaded** | 24 to 35 px |
| **HyperFlow 2 steps + face fix in one run** | **78 to 84 s** | 24 to 44 px |
| **HyperFlow 4 steps + face fix in one run** | **92 to 97 s** | 20 to 43 px |
| Audio first (full H3, 30 steps, 320 × 192), extra | + 38 to 52 s | |

Extra motion in the head against the original clip (grey levels 0 to 255, lower is calmer) / change of the background:
face only and smoothed (default) 2.0 to 2.5 / 1.7 to 1.9; aligned per frame 2.9 to 3.1 / 1.7 to 1.9; a large ellipse with
hair and background 5.6 to 5.8 / 3.4 to 5.5. A video restorer alone (SeedVR2 7B) keeps the broken shapes.

## Install

1. Copy `ComfyUI-H3-FacePass` into `ComfyUI/custom_nodes/` (needs `opencv-python-headless`). Tested with ComfyUI 0.46.0.
2. Same node packs and models as the HyperFlow workflow: ComfyUI-piFlow, comfyui_hyperflow_int8_nodes with
   ComfyUI-HyperFlow-Flash, ComfyUI-GGUF; HyperFlow H3 Flash INT8, pi-H3 4-step LoRA (rank 64), Qwen3-VL GGUF text
   encoder, H3 video and audio VAE.
3. Load [`workflows/H3 face pass (HyperFlow, low VRAM).json`](workflows/), pick the clip, write the face prompt, run.
   One face per pass; `face_index` 1, 2 ... for further faces.

## Credits and licenses

- Workflow and article: squired, [civitai.com/articles/40033](https://civitai.com/articles/40033/hyperflow-in-comfyui-2x-faster-minimax-h3-alternative-6gb-vram)
- pi-H3: [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3), [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow);
  HyperFlow: [Video Rebirth](https://github.com/Video-Rebirth/ComfyUI-HyperFlow-Flash),
  [BennyDaBall](https://huggingface.co/BennyDaBall/HyperFlow-H3-Flash-INT8-ComfyUI);
  LoRA: [Kijai](https://huggingface.co/Kijai/MiniMax-H3_comfy); GGUF: [FenomAI](https://huggingface.co/FenomAI/MiniMax-H3_GGUFs),
  [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF); face detector: YuNet (MIT, OpenCV Zoo)
- MiniMax H3, HyperFlow and pi-H3 weights: MiniMax H3 Community License, which excludes the EU, the UK, South Korea and
  the USA without written permission from MiniMax. The nodes and the workflow here: MIT.
