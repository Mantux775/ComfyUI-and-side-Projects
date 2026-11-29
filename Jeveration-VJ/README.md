# Jeveration-VJ

**Work in progress, experimental.** Live visuals for music, words and sounds, drawn by
[Jeveration](https://github.com/Carol-lyh/Jeveration): a language model that writes a whole 512 × 512 picture in one
forward pass, about 0.2 s per picture on an RTX 5060 Ti. A standalone Windows app like
[Jeveration-Test](../Jeveration-Test), no NVAI-open needed.

## Start

1. Download this repository (Code, Download ZIP) and unpack it, or clone it.
2. Double-click `Jeveration-VJ\Start-Jeveration-VJ.cmd`. The first time it sets up Python and the packages in this
   folder: about 4 GB are downloaded once, 5 to 15 minutes. Nothing is installed elsewhere, no admin rights.
3. The page opens by itself once the app is ready. When models are missing it offers the download (Jeveration 17.9 GB,
   Whisper and CLAP 1.3 GB, once; an interrupted download resumes). If NVAI-open or Jeveration-Test is installed, their
   Jeveration files are used and only Whisper and CLAP come.
4. Click Start and allow the microphone. Move the mouse to the left edge for the settings; F or a double click toggles
   full screen. Close the black window to quit.

Needs Windows 10/11 and an NVIDIA RTX 30, 40 or 50 card with 16 GB (see [Hardware](#hardware)), about 30 GB free disk
space and 32 GB of RAM.

## The idea

A full-screen visual that listens and reacts, VJ style:

- **Music:** the picture follows the music: beats trigger cuts, flashes, zooms and shakes, louder music morphs faster,
  and the music style (electronic, rock, jazz, ambient, game music …) chooses subjects and looks.
- **Speech and singing:** spoken words become the subject ("rocket", "a red dragon", "woof woof" is a dog), and so do
  things sung in the music ("ninja", "fire", "moon"; "love" is a heart). Only things that can be drawn: Jeveration
  draws text as strange letters.
- **Sounds:** a dog barks, and a dog floats in the middle of the picture.
- **Own subjects:** a list, one per line, that comes at random in between.
- **Settings at the left edge:** move the mouse there and the panel slides in; everything else is just the picture.

Microphone, the sound of this PC (YouTube, a music player) and a demo beat all run at the same time. Speech comes
first (the own words before singing), then sounds (animals before other noises), then the subjects at random; each
recognized subject stays at least one second.

## How it gets smooth and varied

Jeveration starts every picture from a random state (128 tokens). Mixing the states of two seeds step by step gives
pictures in between that change gradually, so the subject morphs instead of jumping (tested: a jellyfish turns in nine
steps from tilted to upright, every step a clean picture). The app draws such a morph at about 5 pictures per second
and the browser shows it at 60 fps with crossfades and shader effects.

For the same words Jeveration draws nearly the same picture (a new seed mostly turns it), so the variety comes from the
words: about 20 subjects per music style, a colour, a material and one of 15 looks (holographic, crystal, chrome,
cyberpunk, smoke …), drawn anew every time a subject comes and on every cut, without repeating the last 200
combinations. Animation sets as in common VJ shows (pulse, tunnel, float, strobe, glitch, liquid) switch every 16 to 32
beats; a dice button mixes a new one.

## Status

- [x] Morph between seeds, cuts on the beat (off, random or every beat) to a new picture
- [x] Microphone, system audio (WASAPI loopback) and demo beat at the same time; a beat two inputs hear counts once
- [x] Words from the microphone and from singing in the system audio (Whisper only when the voice detector hears
  speech; English first, then German); German single words such as "Rakete" are understood
- [x] Sounds, off by default since they misfire in music (also "woof woof" or "meow" heard in singing); switched on,
  animals come before other noises, and other noises only while no one talks and no music plays
- [x] Subject lists per music style with random colour, material and look; own subjects
- [x] Six animation sets, switching by themselves, dice; effects (spin, sway, drift, warp, pulse, zoom, shake, flash,
  invert, RGB split, glitch, pixelate, colour cycle, trails, tunnel, kaleidoscope, mirror)
- [x] Start screen once everything is loaded, German or English as the system, settings kept, reset to defaults
- [x] Cut-out: only the black that touches the border is keyed out, dark parts inside the subject (eye sockets, a black
  cat) stay; a flood fill on the GPU, about 5 % of the time per picture
- [x] Graphics memory freed after 5 minutes without a page (Jeveration waits in RAM and is back in about 4 s); a hidden
  browser tab counts as no page
- [x] Start file for beginners: sets up Python and the packages in the app folder, the models come in the app
- [ ] Cut-outs on any background with BiRefNet: it brings its own model code, which this app does not run

## Measured

On an RTX 5060 Ti 16 GB with 64 GB DDR4-3600, Windows 11; PyTorch 2.7.1 + CUDA 12.8, transformers 5.12.1,
faster-whisper 1.2.1 (CTranslate2 4.9.1), soundcard 0.4.6, Chrome:

| What | Measured |
|---|---|
| New pictures per second (morph) | about 5 (185 to 200 ms each), shown at 60 fps |
| Start until ready (Whisper, CLAP, Jeveration, one picture) | 42 s |
| Graphics memory together with the Windows desktop | 15.3 of 16 GB (Jeveration 12.4 GB with its word table on the card) |
| Whisper small (fp16) for one utterance | about 0.15 s on the card (about 4 s on the CPU, too slow) |
| CLAP (sounds, music style) per check | about 60 ms on the card |
| Beat analysis of a 124 BPM test beat | 40 of 41 beats, 124 BPM, also 30 dB quieter |
| With the cut-out | about 4.8 pictures per second (216 ms each) |
| Freed after 5 minutes without a page | graphics memory back to the desktop's 2.2 GB, back on the card in 3.6 s |
| RAM of the app | 15 GB in use while it draws, 21 GB while Jeveration waits in RAM |
| Setup (Start-Jeveration-VJ.cmd) | 6.1 GB of packages in the app folder |

## Hardware

An NVIDIA card with 16 GB, RTX 30 or newer (Jeveration needs bfloat16 and Triton), Windows 10/11.

## Licenses

Jeveration, Qwen3.5-4B and TA-TiTok are Apache-2.0, the CLIP text tower MIT. faster-whisper and the Whisper small
model are MIT, the Silero voice detector MIT, CLAP (laion/larger_clap_general) Apache-2.0, soundcard BSD-3-Clause.
The setup downloads uv (Apache-2.0 or MIT) and a standalone Python 3.12 (PSF license).
The app is MIT like the rest of this repository.
