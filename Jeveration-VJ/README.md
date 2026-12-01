# Jeveration-VJ

Live visuals for music, words and sounds on your own NVIDIA card. [Jeveration](https://github.com/Carol-lyh/Jeveration)
draws about eight 512 × 512 pictures per second and morphs between them; what you say or what is sung becomes the
picture, the music drives the motion, and practically no picture ever comes twice ([why](#every-picture-is-new)).
Experimental.

<a href="https://youtu.be/m6s1qV17oMg"><img src="https://img.youtube.com/vi/m6s1qV17oMg/maxresdefault.jpg" width="49%" alt="Video: Jeveration-VJ with a skull in rainbow smoke over a green nebula"></a> <a href="https://youtu.be/ymVXcdXDNq0"><img src="https://img.youtube.com/vi/ymVXcdXDNq0/maxresdefault.jpg" width="49%" alt="Video: Jeveration-VJ with a turquoise glitter shoe and ink splashes"></a>

▶ Click a picture to watch the video on YouTube.

## Start

1. Download [**Jeveration-VJ-1.5.4.zip**](https://github.com/Mantux775/ComfyUI-and-side-Projects/releases/download/jeveration-vj-v1.5.4/Jeveration-VJ-1.5.4.zip),
   unpack it and double-click `Start-Jeveration-VJ.cmd` (if Windows warns: More info, Run anyway). To update, unpack
   it over the old folder.
2. The first start sets up Python and the packages in that folder: about 4 GB, 5 to 15 minutes, no admin rights.
3. The page opens by itself and offers the models (Jeveration 17.9 GB, the listening models 3.3 GB); an installed
   NVAI-open or Jeveration-Test lends its files.
4. Start your music, choose the output it plays on under "System audio", click Start and allow the microphone. The
   settings are at the left edge, F toggles full screen.

![The start page with the settings panel on the left](images/start-screen.jpg)

## What it does

- **Listens** to the microphone (your words) and to the sound of this PC (the music and its singing) at once.
- **Words become the picture:** sung and spoken words (English). Whisper large-v3-turbo reads the voice split off the
  music at the end of each sung line and at least every 2 seconds; a thing sung is on the screen about 1.8 s later,
  for at least 3 seconds. Every word Whisper hears counts, unsure ones too (no cross-check against the voice track,
  only a low threshold), and the whole line gives the context ("the gloom", "of strangers"). Abstract words have
  several pictures each ("feelings": butterflies, northern lights, fireflies …; "human": a human silhouette, a
  humanoid robot …), words the lists do not know come carried by a thing ("horizon": a lantern of horizon). "I love
  you" brings a heart; common things such as "head" or "eyes" come whenever nothing more particular is sung,
  someone addressed ("baby", "girl") never. The status shows the word and its picture.
- **Between words, the music's subjects:** thousands per music style (a neon fox for electro, a fox wearing a gold
  chain for hip-hop), or your own. Now and then a similar subject follows and the picture morphs into it.
- **VJ animation on the beat:** seven sets that switch by themselves, now and then with multiples, collage,
  kaleidoscope or neon outline (tick which may come); on a drop the subject bursts into particles. As a test, the
  picture can be set in the letters of the word just sung (ASCII). Every control explains itself on mouse-over.
- **Frees the graphics memory** after 5 minutes without an open page.

![The subject bursting into particles on a drop, and the subject set in the letters of the word just sung](images/new-effects.jpg)

## Every picture is new

Jeveration draws nearly the same picture for the same words, so the words change every time: each subject gets a
colour, a material, a look and often something it does or something that happened to it ("a chipmunk leaping", "a
broken burning guitar"), more than 25 million descriptions per music style, and none of the music's subjects comes
twice in a session. A word sung again comes another way each time: abstract words have several pictures ("voices": a
face singing, an open mouth, a choir, a microphone …), and a picture or a way of showing a thing comes back only
after several others. On top, every picture starts from its own random state, so practically no picture is ever
drawn twice.

What can still repeat: the things of a chorus (sung again, they come again, each time another way), the looks of a
music style (four or five each, never one of the last two again) and a word Whisper misheard.

## Measured

RTX 5060 Ti 16 GB, Windows 11:

| What | Measured |
|---|---|
| Pictures per second | about 8 (85 ms per picture), up to 11.5; the slider goes to 30 for faster cards |
| Graphics memory with the Windows desktop | 12.4 of 16 GB |
| Start until ready | about 30 s |
| Things sung that can be drawn, heard / shown (4 songs) | 68 of 72 / 46 |
| A word called into the microphone (music 12 dB below the voice) | 12 of 14 |
| Sung readings that bring a picture (481 readings of 3 songs, replayed) | 44 % (1.5.3: 39 %) |
| Spoken test lines end to end ("We are human after all", "I love you" …) | 7 of 7 with a thing came as a picture |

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

Jeveration's backbone handed the card about 2300 small kernels one by one, and the card mostly waited. The VJ records
them once as CUDA graphs and replays them: 85 instead of 128 ms per picture on an RTX 5060 Ti, the same pictures bit
for bit, and 1.27 GB less graphics memory. How it was found and measured: [PERFORMANCE.md](PERFORMANCE.md).
