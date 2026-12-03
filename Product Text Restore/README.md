# Product Text Restore

Puts the real print back onto products in AI videos. Video models (MiniMax H3 product replacement, LTX, Wan ...) keep a
product's shape and colour but melt its small print. These two ComfyUI nodes do not generate letters: they follow the
printed surface through the clip and lay the print from a sharp reference image onto it, with the clip's own light and
softness. A hand in front of the print stays in front. CPU only, no models.

## Install

1. Download **`ComfyUI-ProductTextRestore-1.1.0.zip`** from the
   [latest release](https://github.com/Mantux775/ComfyUI-and-side-Projects/releases/tag/product-text-restore-v1.1.0).
2. Unzip it into `ComfyUI/custom_nodes/`, so that you get `ComfyUI/custom_nodes/ComfyUI-ProductTextRestore/`.
3. It needs OpenCV, which most ComfyUI installs already have. If not: `python -m pip install opencv-python-headless`
   with ComfyUI's own Python (portable: `python_embeded\python.exe -m pip install opencv-python-headless`).
4. Restart ComfyUI. The workflow is in the template browser under *ComfyUI-ProductTextRestore*, and in
   [`workflows/`](workflows/).

Tested with ComfyUI 0.46.0 on Windows 11.

![A clip from r/comfyui made with MiniMax H3, three of its shots: the melted print on the bottle, and the same frames with the real print](images/bottle_h3_three_shots.jpg)

*Clip and reference frame from the [r/comfyui post](https://www.reddit.com/r/comfyui/comments/1ya3usy/) by u/DasonLe
(MiniMax H3 product replacement). The reference is a sharp frame of the real product from the same video.*

## Use in ComfyUI

![The workflow in ComfyUI: Load Video, Load Image with the label masked, Track, Apply, and the two videos it saves](images/comfyui_workflow.png)

1. **Load Video**: your generated clip.
2. **Load Image**: a sharp, straight-on picture of the same product side. A packshot on a plain background works as it
   is. For a photo, right-click the node, *Open in MaskEditor*, and paint over the label.
3. Run. Two videos are saved: the restored clip and a **tracking preview** (green outline = found, orange = unsure, no
   outline = left as it is).

### When a shot is missed or the print lands somewhere else

Small products are the hard case: a bottle of 60 pixels next to a face, where a cheek or a wall can look more like the
label than the label itself. Give the search a rough box around the product, one per shot, in `search_boxes` on the
Track node:

```
30: 400,880,600,1110
200: 300,1000,480,1300
```

`frame: x0,y0,x1,y1` means: in frame 30 the product lies between the pixels (400, 880) and (600, 1110) of the clip. Any
frame of the shot will do. The box may be rough, but at most about three times the size of the label: the label found in
it has to be 0.3 to 2.5 times the size of the box, so a box around half the person finds nothing. Read the corners on a
full-size frame of the clip in any image viewer (Paint shows them at the bottom left); the tracking preview is scaled
down to 720 pixels wide, so its pixels are not the clip's. The preview draws the boxes in cyan, so you can check them.

![The search box in the Track node and the tracking preview with the box in cyan and the print found in green](images/search_box.jpg)

### Settings

| Setting | Default | What it does |
|---|---|---|
| `search_boxes` | empty | A rough box around the product per shot, at most about three times the label (see above) |
| `replace` | label | The whole print area; `print only` is the older way with patches around the print |
| `soften` | 1 | The print as soft as the clip around it; 0 = sharp |
| `margin` | 0 = auto | A packshot's product mask shrinks by 7 %, a painted mask grows by 3 % |
| `min_fit` | 0.35 | How well the layout must fit; correctly placed is about 0.6 to 0.9 |
| `product_masks`, `start_corners` | empty | Other ways in for shots the search does not find |

## How it works

1. **Track** finds the print in every shot (cuts are found on their own): SIFT, else a search over sizes and angles,
   else your search box. Shots still missing get a second look with the product as the clip itself draws it, checked
   for print structure and colour, so a cheek or a wall is not taken for the label. Then every frame of a shot is
   aligned directly onto the shot's best frame, which has the clip's own softness and melted letters. Nothing is
   chained, so nothing drifts, and nothing is smoothed: when the video jerks, the print jerks along.
2. **Apply** works once per shot on the median of its straightened frames: the melted print is removed and filled in
   from the glass around it (deep inside a big label as the smoothest surface through it, so nothing streaks), so the
   fill is the same in every frame and cannot shimmer. The fill keeps the shot's tone, so there is no light patch or
   outline around the new letters. The real print goes on top in the reference's ink colour, as soft as the clip
   around it. Shots whose print the clip already draws right (a sharp close-up) are left as they are.

## Measurements

On three 3 to 4 second clips of an H3 product montage (1440 × 2560, close-ups and a small bottle next to a face), each
frame straightened with the found pose and compared with the next one:

| | Before 1.1.0 | Now |
|---|---|---|
| Print jumping against the product (median of small patches, mean per shot) | 0.2-5.2 px, up to 20 px in single frames of close-ups | 0.1-0.2 px |
| Brightness step at the edge of the replaced area | up to 18 grey levels | 1-6 |
| Frame-to-frame change in the print area (shimmer) | the clip itself: 1.6-2.8 | 0.7-0.9 |

CPU only (AMD Ryzen 7 5700X, 64 GB RAM), Windows 11, OpenCV 4.14. A shot of 57 frames at 1440 × 2560 with a search box:
69 s in ComfyUI from loading to saving; a clip of 124 frames at 1344 × 768: about 2 min.

## Limits

- The reference has to show the same product side. A label that turns around a bottle by more than about 30 degrees
  needs a reference of that side.
- The reference wins: if the model moved or changed the design, the reference's layout is put back.
- Very small or very soft prints may not be found on their own; give a search box. A shot where the print is not found
  clearly stays as it is.
- The print is only as sharp as the clip around it (that is what makes it look natural); `soften` 0 keeps it sharp.

## License

MIT. The nodes work on any clip; they load no model.
