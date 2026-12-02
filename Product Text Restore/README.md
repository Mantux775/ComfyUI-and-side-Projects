# Product Text Restore

Puts the real print back onto products in AI videos. Video models (MiniMax H3 product replacement, LTX, Wan ...) keep a
product's shape and colour but melt its small print. These two ComfyUI nodes do not generate letters: they follow the
printed surface through the clip and lay the print from a sharp reference image onto it, on the clip's own surface,
with its light and softness. A hand in front of the print stays in front.

![A clip from r/comfyui made with MiniMax H3: the melted print on the bottle, and the same frames with the real print](images/ampoule_h3_before_after.jpg)

*Clip and reference frame from the [r/comfyui post](https://www.reddit.com/r/comfyui/comments/1ya3usy/) by u/DasonLe
(MiniMax H3 product replacement). The reference is a sharp frame of the real product from the same video.*

## Why

MiniMax H3's video VAE packs 16 × 16 pixels (and several frames) into one latent cell, so letters a few pixels tall
cannot survive; more resolution helps, but small print still melts. Rendering the label again at a higher resolution,
as the [face pass](../HyperFlow%20in%20ComfyUI/) does for eyes, gives sharper but invented letters. The right letters
are known: they are on the reference.

## How it works

1. **Product Text Restore: Track** finds the print in every shot (cuts are found automatically): SIFT against the
   reference, else a coarse search over sizes and angles (a small product, like a bottle next to a face, on a larger
   copy of the frame), else product masks (e.g. SAM) or four corners you give. Shots still missing get a second look
   with the product as the clip itself draws it in the shots where it was found. The print is then followed frame by
   frame, every pose checked by how well the layout fits. On soft, melted frames the poses found against the
   reference swim by a few pixels, worst in depth (the print tilts while the hand is still); there the print follows
   the clip's own motion, measured from frame to frame on the whole label, and the reference only corrects its drift.
   Frames that a screen recording repeats keep the pose of the frame they repeat.
2. **Product Text Restore: Apply** keeps the clip's surface and swaps only the print: the clip's melted letters (also
   where the model drew them wider than the real print) give way to its surface, and the reference's ink is laid on,
   as soft as the clip around it. The reference's own background (glass with a hand behind it, light) stays behind. A
   hand in front stays in front. Frame lines and edges along the border of the area stay as the clip drew them.

![Tea box made with MiniMax H3 (fictional brand): the whole box, and two lines of small print enlarged](images/tea_box_h3_before_after.jpg)

*Our own test: packshot with Qwen-Image-2512, start image with FLUX.3 Klein, clip with MiniMax H3 (5 s, 1344 × 768).
H3 kept this large print fairly well; the small print shows the difference ("·" instead of "-", even letters).*

## Use

1. Copy `ComfyUI-ProductTextRestore` into `ComfyUI/custom_nodes/` (needs `opencv-python-headless`, which most installs
   already have). No GPU and no models needed. Tested with ComfyUI 0.46.0.
2. Load [`workflows/Product text restore.json`](workflows/): your clip and a sharp, straight-on picture of the same
   product side.
3. A packshot on a plain background works as it is. For a photo, paint the label in the mask editor (right-click on
   Load Image > Open in MaskEditor).
4. Run and check the tracking preview (green outline = found, orange = unsure).

| Setting | Default | What it does |
|---|---|---|
| `soften` | 1 | The print as soft as the clip around it; 0 = sharp |
| `replace` | print only | Only where the reference has print; `whole area` also wipes melted letters elsewhere in the area |
| `margin` | 0 = auto | A packshot's product mask shrinks by 7 % (edges and frame lines stay the clip's), a painted mask grows by 3 % |
| `print_size` | 0.05 | Raise it for big, bold lettering |
| `min_fit` | 0.35 | How well the layout must fit; correctly placed is about 0.6 to 0.9 |
| `product_masks`, `start_corners` | empty | For shots the search does not find |

## Measurements

CPU only (AMD Ryzen 7 5700X, 64 GB RAM), Windows 11, OpenCV 4.14.

| Clip | Frames | Track | Apply |
|---|---|---|---|
| Tea box (MiniMax H3, one shot, 1344 × 768) | 124 | 41 s (0.33 s a frame) | 39 s |
| Clip from the post from 3 s (5 shots incl. very soft close-ups, a screen recording with 86 repeated frames, half the recording's size: 1076 × 1032) | 227 | 230 s (1.0 s a frame) | 99 s |

In ComfyUI the tea box workflow took about 90 s end to end (load, track, apply, save). On a synthetic clip with known
poses and a finger over the print, the print sat within 0.8 px on average (1.1 px at most) in every frame, and 97 % of
the finger stayed in front.

## Limits

- The reference has to show the same product side. A label that turns around a bottle by more than about 30 degrees
  needs a reference of that side.
- The reference wins: if the model moved or changed the design, the reference's layout is put back.
- Very soft or tiny prints may not be found on their own; then connect product masks or give start corners. A shot
  where the print is not found clearly stays as it is (a small product in a busy frame needs a layout fit of 0.6:
  hair, a wall or a neck reach 0.5).
- The print is only as sharp as the clip around it (that is what makes it look natural); `soften` 0 keeps it sharp.

## License

The nodes and the workflow: MIT. The tea box clip was made with MiniMax H3. The nodes work on any clip; they load no
model.
