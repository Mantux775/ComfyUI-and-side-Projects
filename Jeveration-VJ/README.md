# Jeveration-VJ

Live visuals for music, words and sounds on your own NVIDIA card. [Jeveration](https://github.com/Carol-lyh/Jeveration)
draws about eight 512 × 512 pictures per second and morphs between them; what you say or what is sung becomes the
picture, the music drives the motion. Experimental.

<a href="https://youtu.be/m6s1qV17oMg"><img src="https://img.youtube.com/vi/m6s1qV17oMg/maxresdefault.jpg" width="49%" alt="Video: Jeveration-VJ with a skull in rainbow smoke over a green nebula"></a> <a href="https://youtu.be/ymVXcdXDNq0"><img src="https://img.youtube.com/vi/ymVXcdXDNq0/maxresdefault.jpg" width="49%" alt="Video: Jeveration-VJ with a turquoise glitter shoe and ink splashes"></a>

▶ Click a picture to watch the video on YouTube.

## Start

1. Download [**Jeveration-VJ-1.5.0.zip**](https://github.com/Mantux775/ComfyUI-and-side-Projects/releases/download/jeveration-vj-v1.5.0/Jeveration-VJ-1.5.0.zip),
   unpack it and double-click `Start-Jeveration-VJ.cmd`. Windows may warn because the file comes from the internet:
   Run (or More info, Run anyway). To update, unpack it over the old folder: Python, the packages and the models stay.
2. The first start sets up Python and the packages in that folder: about 4 GB, 5 to 15 minutes, no admin rights.
3. The page opens by itself. Missing models are offered for download (Jeveration 17.9 GB, Whisper, the voice
   separation and CLAP 3.3 GB); if NVAI-open or Jeveration-Test is installed, their files are used.
4. Click Start and allow the microphone. The settings slide in at the left edge; F or a double click toggles full screen.

![The start page with the settings panel on the left](images/start-screen.jpg)

## What it does

- **Two inputs at once:** the microphone (your words) and the sound of this PC (YouTube, a music player, its singing
  too).
- **The music's subjects:** your own subjects at random, or thousands per music style: its own list and its look on
  about 500 creatures and things (a neon fox for electro, a fox wearing a gold chain for hip-hop, a pixel art fox for
  game music), each with another colour, material and look. The same thing comes back only after 60 others. Now and
  then a similar one follows and the picture morphs into it: another thing in the same look, or the same thing in
  another look.
- **Words on top:** sung and spoken words (English) become the subject ("love" is a heart). The singing is split off
  the music first (Mel-Band RoFormer) and read by Whisper large-v3-turbo as soon as a sung line ends; a word counts
  only where the voice really sings and Whisper is sure enough. The things of a line come onto the screen in random
  order, each for at least 3 seconds, about 1.8 s after they were sung; a newer line replaces what an older one left
  waiting, and between verses the song's theme stays. The most sung abstract words have several pictures each, one at
  random every time ("feelings": butterflies, northern lights, fireflies, a lotus …). A word the lists do not know,
  sung after "the", "my" or "a", comes carried by a thing at random ("destiny": a comet of destiny): on its own
  Jeveration wrote half of such words as glowing letters. The status shows the word sung and the picture it became
  ("tonight → starry night sky"). From the microphone the first thing you name, right after you said it, when it is
  louder than the music around it. Sounds such as a barking dog only when switched on.
- **VJ effects:** six animation sets (pulse, tunnel, float, strobe, glitch, liquid) that switch with the beat, the
  subject cut out over a nebula, glow or aurora background. Now and then it comes several times, as a collage of the
  last pictures (its squares come in on the beat) or as a kaleidoscope, or only its outline glows in neon. A drop
  (the music comes back with force) brings a new subject, a zoom and either all squares of the collage at once or the
  subject bursting into particles that come back together as the new one. A new subject may arrive as a datamosh
  (blocks of the last picture smear on until the new one comes through), and in some sets the rows of the picture
  show it a moment ago (slit-scan). As a test, the picture can be set in the letters of the word just sung (ASCII).
- **Frees the graphics memory** after 5 minutes without an open page.

![Datamosh on a new subject, the subject bursting into particles on a drop, slit-scan rings and the subject set in the letters of the word just sung](images/new-effects.jpg)

## Measured

RTX 5060 Ti 16 GB, 64 GB DDR4-3600, Windows 11, PyTorch 2.7.1 + CUDA 12.8:

| What | Measured |
|---|---|
| Pictures per second | 8 of the 8 set without singing (85 ms per picture), up to 11.4 at 12; shown at 60 fps |
| Start until ready | 27 to 29 s |
| Graphics memory with the Windows desktop | 12.4 of 16 GB |
| Singing: things that can be drawn, heard / shown (4 songs, 6 min) | 68 of 72 / 46, about 1.8 s after they were sung |
| Splitting off and reading the singing next to Jeveration | about 0.5 s (Jeveration waits a moment for both) |
| A word called into the microphone (music 12 dB below the voice) | 12 of 14, at once after the word |
| Jeveration's adapters folded in when loading | 196 → 140 ms per picture, 1.8 GB less |
| CUDA graphs instead of single kernel launches | 128 → 85 ms per picture, the same pictures bit for bit |

## Hardware

An NVIDIA RTX 30, 40 or 50 card with 16 GB (Jeveration needs bfloat16 and Triton), Windows 10 or 11, about 30 GB of
free disk space, 32 GB of RAM.

## Licenses

Jeveration, Qwen3.5-4B and TA-TiTok are Apache-2.0, the CLIP text tower MIT; Whisper large-v3-turbo, faster-whisper
and the Silero voice detector MIT; Mel-Band RoFormer MIT (weights KimberleyJSN/melbandroformer, code after
ZFTurbo/Music-Source-Separation-Training and lucidrains/BS-RoFormer, licenses in app/vendor); CLAP
(laion/larger_clap_general) Apache-2.0; soundcard BSD-3-Clause. The setup downloads uv
(Apache-2.0 or MIT) and Python 3.12 (PSF license). The app itself is MIT, see [LICENSE](LICENSE).

## Speed

Most of a picture's time is Jeveration's backbone, and there the card mostly waited: Python handed it about 2300 small
kernels one by one, which took as long as computing them. The VJ records them once as CUDA graphs and replays them,
one per prompt length, and a second graph for the decoder and the cut-out. A picture now takes 85 instead of 128 ms on
an RTX 5060 Ti, the pictures are the same bit for bit (checked on 32), and Qwen's word table stays in RAM (1.27 GB less
graphics memory). The morph counts time instead of pictures and the crossfade fits the gap between pictures, so more
pictures per second make the show smoother, not faster. How it was measured and what was left out on purpose:
[PERFORMANCE.md](PERFORMANCE.md).
