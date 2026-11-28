# HyperFlow in ComfyUI: face pass for small faces

A low-VRAM add-on for MiniMax H3 videos made with pi-H3 or HyperFlow. It re-renders only the face of a clip at 512 px, with
the clip's own soundtrack anchored, and pastes the face back. Small, distant faces get clear eyes and lips that move with
the spoken words. Hair, background and head motion stay exactly as in the clip.

It builds on **squired's** workflow and article
[HyperFlow in ComfyUI: 2X faster MiniMax H3 alternative + 6 GB VRAM](https://civitai.com/articles/40033/hyperflow-in-comfyui-2x-faster-minimax-h3-alternative-6gb-vram)
(video: [youtu.be/Q9y4km0DKyw](https://youtu.be/Q9y4km0DKyw)). On Reddit someone pointed out that distant faces in it need a
face recompute; this folder is our attempt at that.

![Pier, face 24 to 35 px, face pass with the HyperFlow models of the workflow](images/pier_before_after_workflow_hyperflow.jpg)

## The problem

- MiniMax H3's video VAE packs 16 × 16 pixels into one latent cell. A face of 30 px is about 2 × 2 cells, a face of 80 px
  about 5 × 5. Eyes and mouth shapes cannot be drawn at that size.
- Result: mushy or distorted eyes, and a mouth that only opens and closes like a hand puppet instead of forming the words.
  It shows below roughly 150 px face size and gets worse with fewer steps.
- squired's 2-step setup (HyperFlow + pi-H3 LoRA + SelfLift, which starts at half resolution) is fast, but at 0.7 MP its
  faces come out smeared: a dark patch instead of a mouth, eyes out of shape. 4 steps are clearly better but soft.

![Same prompt and seed: official pi-H3 DWD workflow against the HyperFlow workflow with 2 and 4 steps](images/comparison_official_vs_hyperflow_workflow.jpg)

## The face pass

1. **H3 Face Track Crop** finds and follows one face over the clip (OpenCV YuNet), cuts a steady square around it and scales
   it up to 512 px. Shot cuts and frames where the face is covered are skipped.
2. The crops are encoded with the H3 video VAE and placed into an H3 latent (**H3 Video Into AV Latent**). ComfyUI's own
   `MiniMaxH3AddGuide` anchors the clip's soundtrack, so the audio is never denoised and drives the lips.
3. pi-H3 runs only the last step of its 4-step schedule (from sigma 0.70). At 512 px the face is big enough for eyes and
   mouth shapes, while pose and head motion come from the noised crop.
4. **H3 Face Paste** adds the new detail to the original face, averaged over 5 frames, and pastes only the face (brows to
   chin) with matched colour.

## Findings

- **Paste only the face.** With a larger ellipse that includes hair and background, the re-rendered background moved in a
  circle behind the head (a bush "boiled" behind him).
- **Do not align the new face per frame.** We tried moving it onto the original landmarks every frame; landmark noise made
  the face swim inside the head. The medium pass keeps the motion on its own (offset 0.07 to 0.13 eye distances).
- **Smooth the new detail over time.** A fresh render shimmers from frame to frame; averaging the added detail over 5
  frames halves the extra motion (see measurements).
- **Restoration alone does not help.** SeedVR2 7B (a video restorer) keeps the broken shapes; it sharpens the mush.
- **Lip-sync models are no fit for 6 GB:** LatentSync 1.6 needs about 18 GB VRAM according to ByteDance; MuseTalk works at
  256 px. Anchoring the real audio in H3 itself avoids both.
- **Medium or strong:** medium (sigma 0.70, 1 step) keeps the person. Strong (0.90, 2 steps) adds more detail but can turn
  the face into a slightly different one.
- **Face prompt:** name nothing that moves past the face (birds, people). H3 adds it into the crop.
- **Size limits:** faces over about 110 px were already fine and only got harsher; under about 16 px there is nothing left
  to recover. The node skips both by default.
- **squired's tip, not measured yet:** generate the audio first (smallest resolution, many steps), then the video with that
  audio anchored. It fits this approach: the same `MiniMaxH3AddGuide` can carry one finished soundtrack through the
  generation and the face pass.

| Pier (face 24 to 35 px), medium | Pier, strong |
|---|---|
| ![medium](images/pier_before_after_medium.jpg) | ![strong](images/pier_before_after_strong.jpg) |

![Square, face 105 to 111 px, medium: at this size the face was already fine](images/square_before_after_medium.jpg)

## Measurements

**Hardware:** NVIDIA RTX 5060 Ti 16 GB with PyTorch capped to 6 GB (`torch.cuda.set_per_process_memory_fraction`) and
ComfyUI started with `--reserve-vram 9.9`, so it behaves like a 6 GB card. AMD Ryzen 7 5700X, 64 GB DDR4-3200, NVMe SSD
(PCIe 4.0), Windows 11. ComfyUI 0.46.0, PyTorch 2.14.1 + CUDA 13.0. Times are end to end, including model loading from RAM.

| Run (1120 × 640, 124 frames = 5.2 s, 24 fps) | Time | Face size |
|---|---|---|
| Official pi-H3 DWD workflow, 4 steps, dense attention | 151 s | 80 to 85 px |
| HyperFlow workflow (squired), 2 steps | 76 to 78 s | 64 to 70 px |
| HyperFlow workflow (squired), 4 steps | 120 s | 65 to 70 px |
| Face pass, HyperFlow models, 512 px crop, 1 step | 77 s (20 to 56 s with models loaded) | 24 to 35 px |

Peak VRAM of the ComfyUI process stayed at about 6.0 to 6.3 GB above idle, including the CUDA context.

Extra motion in the head region compared with the original clip (mean absolute difference of frame-to-frame changes, grey
levels 0 to 255, lower is calmer; mouth movement counts too) and change of the background around the head:

| Paste variant | Square: extra motion / background | Pier: extra motion / background |
|---|---|---|
| Large ellipse (face, hair, background) | 5.62 / 3.38 | 5.78 / 5.52 |
| Face only, aligned per frame | 2.85 / 1.65 | 3.10 / 1.88 |
| Whole head without background, no smoothing | 4.11 / 1.68 | 4.64 / 2.01 |
| **Face only, smoothed over 5 frames (default)** | **2.04 / 1.65** | **2.31 / 1.88** |

With the HyperFlow models instead of the official DWD adapter the default variant measured 2.49 / 1.88 on the pier.

## Install and use

1. Copy `ComfyUI-H3-FacePass` into `ComfyUI/custom_nodes/`. It needs OpenCV (`pip install opencv-python-headless` if your
   ComfyUI does not have it). Tested with ComfyUI 0.46.0, which has the MiniMax H3 nodes built in.
2. The workflow uses the same node packs and models as squired's workflow: ComfyUI-piFlow (Load LakonLab Adapter),
   comfyui_hyperflow_int8_nodes with ComfyUI-HyperFlow-Flash, ComfyUI-GGUF; HyperFlow H3 Flash INT8, the pi-H3 4-step LoRA
   (rank 64), the Qwen3-VL GGUF text encoder and the H3 video and audio VAE.
3. Load [`workflows/H3 face pass (HyperFlow, low VRAM).json`](workflows/), pick your clip in Load Video and describe the
   person as a close-up in the face prompt, with the exact spoken line in `<d>[English] ...</d>`.
4. One face per pass. `face_index` 0 is the face seen longest; chain a second pass for a second face.

## Credits and licenses

- Workflow and article: squired, [civitai.com/articles/40033](https://civitai.com/articles/40033/hyperflow-in-comfyui-2x-faster-minimax-h3-alternative-6gb-vram)
- pi-H3: Hansheng Chen et al., [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3), nodes [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow)
- HyperFlow H3 Flash: [Video Rebirth](https://github.com/Video-Rebirth/ComfyUI-HyperFlow-Flash); INT8 checkpoint and nodes:
  [BennyDaBall](https://huggingface.co/BennyDaBall/HyperFlow-H3-Flash-INT8-ComfyUI)
- pi-H3 LoRA for ComfyUI: [Kijai/MiniMax-H3_comfy](https://huggingface.co/Kijai/MiniMax-H3_comfy); GGUF text encoder:
  [FenomAI/MiniMax-H3_GGUFs](https://huggingface.co/FenomAI/MiniMax-H3_GGUFs); [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)
- Face detector: YuNet (MIT, Shiqi Yu), from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo), see `LICENSE-YuNet`
- MiniMax H3, HyperFlow and pi-H3 weights fall under the MiniMax H3 Community License. It excludes the EU, the UK, South
  Korea and the USA unless MiniMax gives written permission; check it before you use them.
- The face pass nodes and the workflow in this folder: MIT.
