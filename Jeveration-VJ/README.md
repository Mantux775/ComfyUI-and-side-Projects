# Jeveration-VJ

Live visuals for music, words and sounds on your own NVIDIA card. [Jeveration](https://github.com/Carol-lyh/Jeveration)
draws about five 512 × 512 pictures per second and morphs between them; what you say or what is sung becomes the
picture, the music drives the motion. Experimental.

<a href="https://youtu.be/m6s1qV17oMg"><img src="https://img.youtube.com/vi/m6s1qV17oMg/maxresdefault.jpg" width="49%" alt="Video: Jeveration-VJ with a skull in rainbow smoke over a green nebula"></a> <a href="https://youtu.be/ymVXcdXDNq0"><img src="https://img.youtube.com/vi/ymVXcdXDNq0/maxresdefault.jpg" width="49%" alt="Video: Jeveration-VJ with a turquoise glitter shoe and ink splashes"></a>

▶ Click a picture to watch the video on YouTube.

## Start

1. Download [**Jeveration-VJ-1.2.0.zip**](https://github.com/Mantux775/ComfyUI-and-side-Projects/releases/download/jeveration-vj-v1.2.0/Jeveration-VJ-1.2.0.zip),
   unpack it and double-click `Start-Jeveration-VJ.cmd`. Windows may warn because the file comes from the internet:
   Run (or More info, Run anyway). To update, unpack it over the old folder: Python, the packages and the models stay.
2. The first start sets up Python and the packages in that folder: about 4 GB, 5 to 15 minutes, no admin rights.
3. The page opens by itself. Missing models are offered for download (Jeveration 17.9 GB, Whisper and CLAP 1.3 GB);
   if NVAI-open or Jeveration-Test is installed, their Jeveration files are used.
4. Click Start and allow the microphone. The settings slide in at the left edge; F or a double click toggles full screen.

![The start page with the settings panel on the left](images/start-screen.jpg)

## What it does

- **Three inputs at once:** the microphone (your words), the sound of this PC (YouTube, a music player, its singing
  too) and a demo beat.
- **The music's subjects:** your own subjects at random, or thousands per music style: its own list and its look on
  about 500 creatures and things (a neon fox for electro, a fox wearing a gold chain for hip-hop, a pixel art fox for
  game music), each with another colour, material and look. The same thing comes back only after 60 others.
- **Words on top:** sung and spoken words become the subject for a few seconds, only things that can be drawn
  ("love" is a heart). In a song the thing just sung wins, between verses the song's theme; from the microphone the
  first thing you name, when it is louder than the music around it. Sounds such as a barking dog only when switched
  on.
- **VJ effects:** six animation sets (pulse, tunnel, float, strobe, glitch, liquid) that switch with the beat, the
  subject cut out over a nebula, glow or aurora background. Now and then it comes several times, as a collage of the
  last pictures or as a kaleidoscope.
- **Frees the graphics memory** after 5 minutes without an open page.

## Measured

RTX 5060 Ti 16 GB, 64 GB DDR4-3600, Windows 11, PyTorch 2.7.1 + CUDA 12.8:

| What | Measured |
|---|---|
| Pictures per second | about 5 (4.8 with the cut-out), shown at 60 fps |
| Start until ready | 26 to 42 s |
| Graphics memory with the Windows desktop | 15.3 of 16 GB |
| Whisper small for one utterance | 0.15 to 0.23 s |
| Back on the card after the memory was freed | 3.6 s |

## Hardware

An NVIDIA RTX 30, 40 or 50 card with 16 GB (Jeveration needs bfloat16 and Triton), Windows 10 or 11, about 30 GB of
free disk space, 32 GB of RAM.

## Licenses

Jeveration, Qwen3.5-4B and TA-TiTok are Apache-2.0, the CLIP text tower MIT; Whisper small, faster-whisper and the
Silero voice detector MIT; CLAP (laion/larger_clap_general) Apache-2.0; soundcard BSD-3-Clause. The setup downloads uv
(Apache-2.0 or MIT) and Python 3.12 (PSF license). The app itself is MIT, see [LICENSE](LICENSE).
