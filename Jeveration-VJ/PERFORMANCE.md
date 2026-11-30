# Faster pictures with CUDA graphs

Jeveration-VJ draws a 512 × 512 picture in **85 instead of 128 ms** on an RTX 5060 Ti 16 GB, the same picture bit for
bit, with **1.27 GB less graphics memory**. The default is now 8 pictures per second (it was 5); up to about 11.5 are
possible. This page explains where the time went, how it was found and what changed.

## Where the time went

One picture, each step measured with the GPU synchronized before and after (Jeveration alone, the word table on the
card, PyTorch 2.7.1 + CUDA 12.8, Windows 11):

| Step | Time |
|---|---|
| Backbone (Qwen3.5-4B over about 37 prompt and 128 picture tokens) | 82 ms |
| Image head (8 transformer layers) | 7 ms |
| Code heads, softmax, drawing the codes | 1 ms |
| Decoder (TA-TiTok, 512 px) | 33 ms |
| Cut-out (flood fill from the border) | 4 ms |
| Copy to RAM | 0.3 ms |
| **One picture as the VJ draws it** | **128 ms** |

82 ms for a 4B model over 165 tokens is a lot. In a live session the card was only about 60 % busy.

## Why the card waited

The backbone has 24 linear-attention layers, which run on the Triton kernels of
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention), and 8 full-attention layers. One pass
starts about 2300 small kernels from Python, and handing them to the GPU one by one took Python about as long as the
GPU needed to compute them.

The PyTorch profiler could not read the GPU counters here (CUPTI_ERROR_INVALID_DEVICE), so two other tests showed it:

- **Queue the work behind a sleeping GPU.** `torch.cuda._sleep()` keeps the GPU busy while Python queues a step; CUDA
  events then time the step without gaps. The decoder computes for real (32 ms on the GPU, while Python queues it in
  15 ms). The image head waited (4.4 ms of work, 7 ms as usual).
- **Record the backbone as a CUDA graph and replay it:** 50 instead of 85 ms, with the same output bit for bit.

## What the VJ does now

- **One graph per prompt length** for the backbone, the image head, the code heads and the softmax. The masks and
  rotary positions depend only on the length; the prompt's word embeddings are looked up once per prompt and copied
  in. VJ prompts have 30 to 47 tokens. The 14 most frequent lengths (99.6 % of 3000 prompts built the way the VJ builds
  them) are recorded while the start page waits (about 5 s); any other length is recorded once, the first time it
  comes (about 0.4 s).
- **The codes are drawn between the two graphs as before**, with a generator seeded with the picture's code seed.
- **One graph for the decoder and the cut-out.** The flood fill runs 256 fixed rounds instead of stopping once nothing
  grows (16 test pictures needed 43 to 74 rounds, and once grown out it stays), so the alpha is the same.
- **The word table stays in RAM.** The plain way looked the prompt's words up for every picture, so the table (1.27 GB)
  sat on the card; the graphs need it once per prompt.
- **Parking drops all graphs**, since they hold the addresses of the weights, which move to RAM. The graphs are
  recorded again after waking up.
- **If recording fails**, that picture is drawn the plain way; after three failures only the plain way is used.
  `VJ_GRAPHS=0` switches the graphs off.

## The same pictures

Graphs replay the very same kernels in the same order. Checked against the plain way: 32 of 32 reference pictures
(8 prompts, 4 steps of the morph each) were identical bit for bit, also after the graphs were dropped and recorded
again.

## Measured with the whole app

The ears loaded (Whisper, the voice separation, CLAP), a stand-in viewer that fetches pictures like the page and sends
beats at 124 BPM, no singing:

| Pictures per second set | Reached | Per picture | GPU busy | Power |
|---|---|---|---|---|
| 8 (default) | 7.98 | 86 ms | 61 % | 98 W |
| 12 | 11.4 | 87 ms | 99 % | 132 W |

Graphics memory with the Windows desktop: 12.4 of 16 GB (13.9 GB before). 8 is the default because it leaves the
card room for reading the singing; at 12 Jeveration takes all of it.

## The ears come first

With more pictures per second the card had less room for the ears. Live with singing, splitting the voice off the
music took 0.45 to 0.85 s per reading instead of about 0.25, and a reading (split and Whisper together) took 0.98
instead of 0.58 s: the words came later. A CUDA stream of the highest priority for the separation changed nothing.
What helped: Jeveration waits with its next picture while the voice is split off, as it already did while Whisper
reads. Now a reading takes 0.52 s, quicker than before the graphs, at about 8 pictures per second.

## So that more pictures do not change the look

- **The morph counts time, not pictures** (its step is per 0.2 s, the old 5 pictures per second): more pictures make
  it smoother, not faster.
- **The crossfade ends when the next picture is due.** A 260 ms fade with a new picture every 125 ms was cut off and
  jumped; the slider is now the longest a fade may take.

## Not done, because the pictures would change

- **Reusing the prompt's part of the backbone** (its attention keys and the linear-attention states) for every picture:
  the linear-attention kernels would split the tokens into other chunks, so the numbers round differently. The prompt
  is only about 22 % of the tokens.
- **Other Triton settings for the linear-attention kernels**: Jeveration fixes one per kernel, so a seed gives the same
  picture in every process.
- **Lower precision** for the backbone (INT8 or FP8).
