# Product Text Restore

Puts the real print back onto products in AI videos. Video models (MiniMax H3 product replacement, LTX, Wan ...) keep a
product's shape and colour but melt its small print. This ComfyUI node does not generate letters: it finds the printed
surface in every shot, follows it, and lays the print from a sharp reference image onto it, with the clip's own light
and softness. A hand in front of the print stays in front. CPU only, no models.

![A clip from r/comfyui made with MiniMax H3, three of its shots: the melted print on the bottle, and the same frames with the real print](images/bottle_h3_three_shots.jpg)

*Clip and reference frame from the [r/comfyui post](https://www.reddit.com/r/comfyui/comments/1ya3usy/) by u/DasonLe
(MiniMax H3 product replacement). The reference is a sharp frame of the real product from the same video.*

## Install

1. Download **`ComfyUI-ProductTextRestore-1.2.0.zip`** from the
   [latest release](https://github.com/Mantux775/ComfyUI-and-side-Projects/releases/tag/product-text-restore-v1.2.0).
2. Unzip it into `ComfyUI/custom_nodes/`, so that you get `ComfyUI/custom_nodes/ComfyUI-ProductTextRestore/`. Updating
   from 1.1.0: replace the folder.
3. It needs OpenCV, which most ComfyUI installs already have. If not: `python -m pip install opencv-python-headless`
   with ComfyUI's own Python (portable: `python_embeded\python.exe -m pip install opencv-python-headless`).
4. Restart ComfyUI. The workflow is in the template browser under *ComfyUI-ProductTextRestore*, and in
   [`workflows/`](workflows/).

Tested with ComfyUI 0.46.0 on Windows 11, in the classic view and in Nodes 2.0.

**Hardware:** the graphics card is not used, so it works next to a running generation and on any card. What counts is
the processor and some memory: a clip needs about its width × height × 3 bytes per frame (1440 × 2560, 243 frames:
2.8 GB) and some room to work. ComfyUI as a whole peaked at 7.8 GB with that clip.

## Use in ComfyUI

![The workflow in ComfyUI after a run: Load Video, Load Image with the label masked, Product Text Restore with one picture per shot, the saved video, the check sheet and the report](images/comfyui_workflow.png)

1. **Load Video**: your generated clip.
2. **Load Image**: a sharp, straight-on picture of the same product side. A packshot on a plain background works as it
   is. For a photo, right-click the node, *Open in MaskEditor*, and paint over the label. Leave reflections and the
   edge of a liquid out of the mask: the reference decides what gets printed.
3. Run. The restored clip is saved with its original sound. **Check** shows every shot before | after around the label,
   **Report** says in words what happened in it.

### A shot says "not found"

After a run the node itself shows one picture per shot, framed and labelled with what happened to it: restored, already
right and kept, or not found. Drag a rough box around the product in that picture and run again. Only that shot is
searched anew, so it takes seconds. The × on a box removes it.

- The box may be rough: at most about six times the size of the label.
- The print sits in the wrong place? A box in that picture corrects it the same way.
- A small product next to a face is the hard case. It is found most reliably when the same product is seen large in
  another shot of the clip, because the search then looks for it the way the clip draws it. In a clip without such a
  shot, with a label only about 120 pixels tall and melted letters, draw the box right away.
- Do you already mask the product with SAM 3.1? Connect the masks to `product_masks`: the search then only looks there. It
  takes about a third less time, and nothing else in the picture can be mistaken for the label.

### Settings

| Setting | Default | What it does |
|---|---|---|
| `soften` | 1 | The print as soft as the clip itself draws it; 0 = as sharp as the reference |
| `strength` | 1 | Lower blends the print with the clip |
| `print_size` | 0.05 | The thickest stroke that still counts as print, as a fraction of the label's size. Raise it for big bold lettering |
| `margin` | 0 = auto | Enlarges or shrinks the printed area |
| `min_fit` | 0.35 | How well the layout must fit before the print is put back; right places are usually above 0.7 |
| `crf` | 12 | Quality of the new H.264 file: lower = better and larger |
| `search_boxes` | empty | Filled in by the boxes you draw. By hand: `frame: x0,y0,x1,y1` in pixels of the clip, one per shot, separated by `;` |

Frames instead of a video file: put *Create Video* in front. Do this step before upscaling.

Workflows made with 1.0 or 1.1 still run: their two nodes are now called *Product Text Restore: Track (frames)* and
*Apply (frames)* and use the new search. They keep all frames in memory several times; the new node needs about a fifth
of that.

## How it works

1. **Find.** Cuts are found on their own. In shots where the print is still readable, its details (SIFT) give the
   place. All other shots are searched for the product as the clip itself draws it: the average of the shots already
   found, over sizes, angles and widths. A find has to hold print structure in the label's colours, so a cheek, a wall
   or a white bathrobe is not taken for the label.
2. **Follow.** Every frame of a shot is aligned directly onto the shot's best frame, which has the clip's own softness
   and melted letters. Nothing is chained, so nothing drifts, and nothing is smoothed: when the video jerks, the print
   jerks along.
3. **Seat.** The frames of a shot already fit each other, so one correction moves them all: the print goes exactly
   where the clip has its own, at its size, width and angle.
4. **Print.** Once per shot, on the median of its straightened frames, the melted print is removed and filled in from
   the surface around it, so the fill cannot shimmer; it follows each frame's light. The real print goes on top in the
   reference's ink colours, as soft as the clip draws the part of it that it got right (a line, a logo); where it got
   nothing right, as soft as the edges beside it. Edges, frame lines and printed pictures of the packaging stay the
   clip's own. Shots whose print the clip already draws right (a sharp close-up) are left as they are.

## Measurements

One clip made with MiniMax H3 (product replacement): 1440 × 2560, 243 frames, 10 s, ten shots, the label between 120 and
700 pixels tall. No box drawn, no masks. Time from Run to the saved file, memory of the whole ComfyUI process at its
peak, nothing else running.

| | 1.1.0 | 1.2.0 |
|---|---|---|
| Shots with the print in the right place | 5 of 10 (2 about 9 % of the label's size off, 3 somewhere else) | **10 of 10** |
| Time | 17:08 min | **1:45 min** |
| Memory | 39.6 GB | **7.8 GB** |

- With product masks connected the search takes 53 instead of 83 s.
- A clip of a single shot (17 to 26 frames, label from 190 pixels tall): the search takes 7 to 9 s.
- How still the print lies on the label: 0.2 to 0.5 pixels of movement from frame to frame (mean per shot).
- How sharp the print is: the blue line on the bottle is the one part the clip draws right in every shot. Its edge is 2.7
  to 3.7 pixels wide in the clip and 2.8 to 3.8 pixels wide after the run.
- How close the filled surface comes to the clip's own (second clip, a printed carton, measured beside the letters, grey
  levels out of 255, 90 % of the pixels are closer than this): 3.9, with 1.1.0 it was 7.5; in the glossy part 2.8 instead of 11.9.

*AMD Ryzen 7 5700X (8 cores), 64 GB RAM, Windows 11, ComfyUI 0.46.0, OpenCV 4.14, Python 3.12. The graphics card is not used.*

## Limits

- The reference has to show the same product side. A label that turns around a bottle by more than about 30 degrees
  needs a reference of that side.
- The reference wins: if the model moved or changed the design, the reference's layout is put back.
- A shot where the print is not found clearly stays as it is, until you draw a box.
- The print is only as sharp as the clip around it (that is what makes it look natural); `soften` 0 keeps it sharp.

## License

MIT. The node works on any clip; it loads no model.
