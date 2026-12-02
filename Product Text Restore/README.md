# Product Text Restore

Puts the real print back onto products in AI videos. Video models (MiniMax H3 product replacement, LTX, Wan ...) keep a
product's shape and colour but melt its small print. These two ComfyUI nodes do not generate letters: they follow the
printed surface through the clip and lay the print from a sharp reference image onto it, on the clip's own surface,
with its light and softness. A hand in front of the print stays in front.

![A clip from r/comfyui made with MiniMax H3: the melted print on the bottle, and the same frames with the real print](images/ampoule_h3_before_after.jpg)

*Clip and reference frame from the [r/comfyui post](https://www.reddit.com/r/comfyui/comments/1ya3usy/) by u/DasonLe
(MiniMax H3 product replacement, product: KYUNGLAB HA Plus Hydra Ampoule). The reference is a sharp frame of the real
product from the same video.*

## Why

MiniMax H3's video VAE packs 16 × 16 pixels (and several frames) into one latent cell, so letters a few pixels tall
cannot survive; more resolution helps, but small print still melts. Rendering the label again at a higher resolution,
as the [face pass](../HyperFlow%20in%20ComfyUI/) does for eyes, gives sharper but invented letters. The right letters
are known: they are on the reference.

## How it works

1. **Product Text Restore: Track** finds the print in every shot (cuts are found automatically): SIFT against the
   reference, for soft and melted shots a coarse search over sizes and angles, or product masks (e.g. SAM) or four
   corners you give. It then follows the print frame by frame (optical flow, then ECC on the blurred layout). Every pose
   is checked by how well the layout fits (text blocks, lines), and the corners are smoothed over time.
2. **Product Text Restore: Apply** keeps the clip's surface and swaps only the print. Where the reference has print,
   the clip's letters are filled in from the surface around them, and the reference print is laid on in its own
   colours, as soft as the clip around it (measured on the strongest edges next to it, per frame). On glass the
   reference's own background (a hand behind the bottle) is swapped for the clip's. A hand in front stays (by colour,
   starting from the free surface). Frame lines and edges along the border of the area stay as the clip drew them.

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
| Tea box (MiniMax H3, one shot, 1344 × 768) | 124 | 27 s (0.22 s a frame) | 25 s |
| Clip from the post (9 shots incl. very soft close-ups, half the recording's size: 1076 × 1032) | 314 | 259 s (0.83 s a frame) | 192 s |

In ComfyUI the tea box workflow took about 85 s end to end (load, track, apply, save). On a synthetic clip with known
poses and a finger over the print, the print sat within 1.2 px on average (3.1 px at most) in every frame.

## Limits

- The reference has to show the same product side. A label that turns around a bottle by more than about 30 degrees
  needs a reference of that side.
- The reference wins: if the model moved or changed the design, the reference's layout is put back.
- Very soft or tiny prints may not be found on their own; then connect product masks or give start corners.
- The print is only as sharp as the clip around it (that is what makes it look natural); `soften` 0 keeps it sharp.

## License

The nodes and the workflow: MIT. The tea box clip was made with MiniMax H3. The nodes work on any clip; they load no
model.
