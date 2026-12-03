"""ComfyUI-ProductTextRestore: the real print back onto products in AI videos.

Video models (MiniMax H3, LTX, Wan ...) keep the shape and colour of a product but melt its small print: the VAE packs
16 x 16 pixels into one latent cell, so letters of a few pixels cannot survive. This pack does not generate new
letters. It follows the printed surface through the clip and puts the print from a sharp reference image back onto it:

1. "Product Text Restore: Track" finds the print in every shot (SIFT, else a coarse search over sizes and angles,
   else a search box or product mask you give) and then aligns every frame of a shot directly onto the shot's best
   frame, which has the clip's own softness and melted letters. Nothing is chained, so nothing drifts, and nothing is
   smoothed: when the video jerks, the print jerks along. Frames a screen recording repeats keep exactly the pose of
   the frame they repeat.
2. "Product Text Restore: Apply" keeps the clip's own surface (colour, light, glass, softness) and only swaps the
   letters: per shot, on the median of its straightened frames, the melted print is removed once and filled in from
   the glass around it, so the fill cannot shimmer; the reference print is laid on top. Shots whose print the clip
   already draws right (a sharp close-up) are left as they are. A hand in front stays in front.

Works for flat prints and gently curved labels (bottles, cans seen from the front). MIT License.
"""
import logging

import numpy as np
import torch

from . import ptr_core as core

try:
    import comfy.utils
    import comfy.model_management as mm
except ImportError:  # pragma: no cover - outside ComfyUI
    comfy = None
    mm = None

LOG = logging.getLogger("ProductTextRestore")
CATEGORY = "image/video"


def _np(t):
    return t.detach().cpu().float().numpy()


def _mask(m, shape):
    if m is None:
        return None
    return core.usable_mask(_np(m), shape)


def _masks(m, n):
    if m is None:
        return None
    a = _np(m)
    if a.ndim == 2:
        a = a[None]
    return a if a.max() > 0.5 else None


def _progress(total):
    bar = comfy.utils.ProgressBar(total) if comfy else None

    def cb(done, tot):
        if mm is not None:
            mm.throw_exception_if_processing_interrupted()
        if bar is not None:
            bar.update_absolute(done, tot)
    return cb


def _boxes(text):
    """'12: 400,880,600,1110; 230: 300,1000,480,1300' -> {12: (400.0, 880.0, 600.0, 1110.0), ...}: a rough box around
    the product, in pixels of the clip, in any frame of the shot it is for (one per shot)."""
    out = {}
    for part in (text or "").replace("\n", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"search_boxes: '{part}' needs 'frame: x0,y0,x1,y1'")
        f, box = part.split(":", 1)
        v = [float(x) for x in box.replace(" ", ",").split(",") if x.strip()]
        if len(v) != 4:
            raise ValueError(f"search_boxes: '{part}' needs four numbers x0,y0,x1,y1")
        out[int(f)] = (min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3]))
    return out


def _small(frames, width=720):
    """Previews at most `width` wide, so a long clip does not need a second full-size copy."""
    import cv2
    h, w = frames.shape[1:3]
    if w <= width:
        return frames
    size = (width, max(2, round(h * width / w / 2) * 2))      # even sides: H.264 needs them
    return np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames])


class ProductTextRestoreTrack:
    CATEGORY = CATEGORY
    FUNCTION = "track"
    RETURN_TYPES = ("PTR_TRACK", "IMAGE")
    RETURN_NAMES = ("track", "preview")
    OUTPUT_TOOLTIPS = ("Where the print is in every frame (for Product Text Restore: Apply).",
                       "The clip with the followed outline: green = sure, orange = unsure, none = not found.")
    DESCRIPTION = ("Finds the print of the reference in every shot of the clip and follows it. Works best with a sharp, "
                   "straight-on reference of the same product side; paint its label in the mask editor if the "
                   "reference is not a packshot on a plain background.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The generated clip (frames from Load Video / Get Video Components)."}),
                "reference": ("IMAGE", {"tooltip": "A sharp picture of the product side with the print: a packshot "
                                                   "on a plain background, or a photo with the label painted as mask."}),
            },
            "optional": {
                "reference_mask": ("MASK", {"tooltip": "Where the print is in the reference (white). Empty = the whole "
                                                       "product, found against a plain background. Paint it in "
                                                       "Load Image's mask editor for photos."}),
                "product_masks": ("MASK", {"tooltip": "Optional masks of the product in every frame (e.g. SAM 2/3). "
                                                      "Narrow down the search and help when the print is melted "
                                                      "beyond recognition."}),
                "start_corners": ("STRING", {"default": "", "tooltip": "Optional, when the print is not found: "
                                             "'x,y x,y x,y x,y' = top-left, top-right, bottom-right, bottom-left of "
                                             "the reference print's outline in frame start_frame. Easier: "
                                             "search_boxes."}),
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 100000,
                                        "tooltip": "The frame start_corners refers to."}),
                "split_shots": ("BOOLEAN", {"default": True, "tooltip": "Find cuts and search every shot anew (for "
                                                                         "montages). Off for one continuous shot."}),
                "smooth": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 6.0, "step": 0.1,
                                     "tooltip": "Smoothing of the first rough poses only. The final poses come from "
                                                "aligning every frame onto the shot's best frame and are not "
                                                "smoothed: when the video jerks, the print has to jerk along."}),
                "min_fit": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.95, "step": 0.01,
                                      "tooltip": "How well the layout must fit (0..1) before the print is put back. "
                                                 "Correctly placed: about 0.6 to 0.9."}),
                "search_boxes": ("STRING", {"default": "", "multiline": True,
                                            "tooltip": "Optional, for small products the search misses or mistakes "
                                                       "(a bottle next to a face): one rough box around the product "
                                                       "per shot, at most about three times the size of the label, "
                                                       "'frame: x0,y0,x1,y1' in pixels of the clip, e.g. "
                                                       "'30: 400,880,600,1110'. Several shots: one line each or "
                                                       "separated by ';'. The preview shows the boxes in cyan."}),
            },
        }

    def track(self, images, reference, reference_mask=None, product_masks=None, start_corners="", start_frame=0,
              split_shots=True, smooth=1.0, min_fit=0.35, search_boxes=""):
        import cv2
        frames = _np(images)
        ref = _np(reference)[0]
        boxes = _boxes(search_boxes)
        trk = core.track(frames, ref, track_mask=_mask(reference_mask, ref.shape[:2]),
                         product_masks=_masks(product_masks, len(frames)), start_corners=start_corners,
                         start_frame=start_frame, smooth=smooth, min_confidence=min_fit, split_shots=split_shots,
                         progress=_progress(len(frames)), log=LOG.info, regions=boxes or None)
        small = _small(frames)
        k = small.shape[2] / frames.shape[2]
        scaled = dict(trk)
        if k != 1.0:
            S = np.diag([k, k, 1.0])
            scaled["H"] = [None if H is None else S @ H for H in trk["H"]]
        prev = np.stack([core.draw_track_frame(small[t], scaled, t) for t in range(len(small))])
        for s0, s1 in trk.get("shots", [(0, len(frames))]):     # the search boxes, in the shot they are for
            box = next((boxes[f] for f in sorted(boxes) if s0 <= f < s1), None)
            if box is None:
                continue
            p0 = (int(round(box[0] * k)), int(round(box[1] * k)))
            p1 = (int(round(box[2] * k)), int(round(box[3] * k)))
            for t in range(s0, s1):
                img = np.ascontiguousarray(prev[t])
                cv2.rectangle(img, p0, p1, (0.0, 0.85, 1.0), 2)
                prev[t] = img
        return (trk, torch.from_numpy(prev))


class ProductTextRestoreApply:
    CATEGORY = CATEGORY
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("images", "mask", "preview")
    OUTPUT_TOOLTIPS = ("The clip with the real print.", "Where the print was put (for further compositing).",
                       "Green = print put back, red = left alone as something in front of it.")
    DESCRIPTION = ("Keeps the clip's own surface (colour, light, glass, softness) and swaps only the letters: the "
                   "melted ones are filtered out, the reference print is laid on top.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The same clip that went into Track."}),
                "reference": ("IMAGE", {"tooltip": "The same reference that went into Track."}),
                "track": ("PTR_TRACK",),
            },
            "optional": {
                "reference_mask": ("MASK", {"tooltip": "Where to put print (white); empty = the area Track used."}),
                "occluder_masks": ("MASK", {"tooltip": "Optional masks of things in front of the print in every frame "
                                                       "(e.g. hands from SAM). Found by colour anyway."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "1 = the reference print fully, lower blends with the clip."}),
                "transfer": (["light", "add"], {"default": "light",
                             "tooltip": "light: the print's contrast follows the clip's brightness (labels, print on "
                                        "glass). add: the reference contrast as it is, for very dark surfaces."}),
                "fit": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                  "tooltip": "Follow small changes the video model made to the layout (a line a bit "
                                             "lower) with a smooth correction; letters stay rigid. Can bend thin "
                                             "frame lines, so 0 (off) by default."}),
                "replace": (["label", "print only", "whole area"], {"default": "label",
                            "tooltip": "label: the whole print area; the melted print is removed once per shot on "
                                       "the median of its frames (no shimmer) and filled in from the glass around "
                                       "it, so the area has no edge of its own; shots the clip already prints right "
                                       "stay as they are. print only: the older way, patches around the print. "
                                       "whole area: also wipes melted letters the reference does not have there."}),
                "print_size": ("FLOAT", {"default": 0.05, "min": 0.01, "max": 0.3, "step": 0.005,
                                         "tooltip": "Thickest stroke that still counts as print, as a fraction of the "
                                                    "print's size. Raise it for big bold lettering."}),
                "margin": ("FLOAT", {"default": 0.0, "min": -0.3, "max": 0.3, "step": 0.01,
                                     "tooltip": "+ enlarges, - shrinks the area (fraction of the print's size). 0 = "
                                                "automatic: a packshot's product mask shrinks by 0.07 (the clip keeps "
                                                "its own edges, frame lines and corners; it is the small print that "
                                                "melts), a painted mask grows by 0.03 (cleans melted letters next "
                                                "to it)."}),
                "soften": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05,
                                     "tooltip": "Make the print as soft as the clip around it (measured on the "
                                                "strongest edges next to it, per frame). 1 = exactly as soft, "
                                                "0 = leave the reference sharp."}),
                "edge": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 40.0, "step": 0.5,
                                   "tooltip": "Pixels to stay inside the area's edge."}),
                "feather": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 40.0, "step": 0.5,
                                      "tooltip": "Soft edge in pixels."}),
                "occlusion": (["auto", "off"], {"default": "auto",
                              "tooltip": "auto: leave hands and fingers in front of the print alone (by colour)."}),
                "occlusion_threshold": ("FLOAT", {"default": 20.0, "min": 5.0, "max": 80.0, "step": 1.0,
                                                  "tooltip": "Colour difference (Lab) above which something counts "
                                                             "as in front. Lower = more careful."}),
            },
        }

    def apply(self, images, reference, track, reference_mask=None, occluder_masks=None, strength=1.0,
              transfer="light", fit=0.0, replace="label", print_size=0.05, margin=0.0, soften=1.0, edge=2.0,
              feather=2.0, occlusion="auto", occlusion_threshold=20.0):
        frames = _np(images)
        ref = _np(reference)[0]
        res, alphas, occ = core.render(frames, ref, track, restore_mask=_mask(reference_mask, ref.shape[:2]),
                                       occluders=_masks(occluder_masks, len(frames)), strength=strength,
                                       lighting=transfer, print_size=print_size, margin=margin, soften=soften,
                                       fine_fit=fit, area=replace, edge_margin=edge,
                                       feather=feather, occlusion=occlusion, occlusion_threshold=occlusion_threshold,
                                       progress=_progress(2 * len(frames)), log=LOG.info)
        small, sa, so = _small(res), _small(alphas), _small(occ.astype(np.float32))
        prev = np.stack([core.draw_restore_frame(small[t], sa[t], so[t]) for t in range(len(small))])
        return (torch.from_numpy(res), torch.from_numpy(alphas), torch.from_numpy(prev.astype(np.float32)))


NODE_CLASS_MAPPINGS = {
    "ProductTextRestoreTrack": ProductTextRestoreTrack,
    "ProductTextRestoreApply": ProductTextRestoreApply,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ProductTextRestoreTrack": "Product Text Restore: Track",
    "ProductTextRestoreApply": "Product Text Restore: Apply",
}
