"""ComfyUI-ProductTextRestore: the real print back onto products in AI videos.

Video models (MiniMax H3, LTX, Wan ...) keep the shape and colour of a product but melt its small print: the VAE packs
16 x 16 pixels into one latent cell, so letters of a few pixels cannot survive. This pack does not generate new
letters. It follows the printed surface through the clip and puts the print from a sharp reference image back onto it.

"Product Text Restore" does it in one step, video in, video out:
1. It finds the print in every shot: by its details (SIFT) where the clip draws it clearly; the other shots with the
   product as this clip draws it, checked by its print and its colours; or in a rough box drawn in the shot's picture
   (after a run the node shows one picture per shot).
2. It aligns every frame of a shot directly onto the shot's best frame, which has the clip's own softness and melted
   letters. Nothing is chained, so nothing drifts, and nothing is smoothed: when the video jerks, the print jerks along.
3. It keeps the clip's own surface (colour, light, glass, softness) and only swaps the letters: the melted print is
   removed once per shot, the reference print laid on top in its own inks. Shots whose print the clip already draws
   right stay as they are. A hand in front stays in front.

"Track (frames)" and "Apply (frames)" do the same on a batch of frames with every setting.

Works for flat prints and gently curved labels (bottles, cans seen from the front). No GPU needed. MIT License.
"""
import hashlib
import logging
import os
import time
import uuid

import numpy as np
import torch

from . import ptr_core as core
from . import ptr_video

try:
    import comfy.model_management as mm
    import comfy.utils
    import folder_paths
except ImportError:  # pragma: no cover - outside ComfyUI
    comfy = mm = folder_paths = None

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


def _interrupted():
    if mm is not None:
        mm.throw_exception_if_processing_interrupted()


def _progress(total):
    bar = comfy.utils.ProgressBar(total) if comfy else None

    def cb(done, tot):
        _interrupted()
        if bar is not None:
            bar.update_absolute(done, tot)
    return cb


class _Bar:
    """One progress bar over several steps: step(0.05, 0.6) is a callback that fills it from 5 to 60 %."""

    def __init__(self):
        self.bar = comfy.utils.ProgressBar(1000) if comfy else None

    def step(self, a, b):
        def cb(done, total):
            _interrupted()
            if self.bar is not None:
                self.bar.update_absolute(int(1000 * (a + (b - a) * min(1.0, done / max(total, 1)))), 1000)
        return cb


def _boxes(text):
    """'12: 400,880,600,1110; 230: 300,1000,480,1300' -> {12: (400.0, 880.0, 600.0, 1110.0), ...}: a rough box around
    the product, in pixels of the clip, in any frame of the shot it is for (one per shot). The node's pictures put
    the clip's mark in front ('[3f2a9c1b] 12: ...'), so that old boxes do not count for another clip. Returns
    (mark or None, boxes)."""
    text, mark, out = (text or "").strip(), None, {}
    if text.startswith("["):
        mark, _, text = text[1:].partition("]")
    for part in text.replace("\n", ";").split(";"):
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
    return mark, out


def _small(frames, width=720):
    """Previews at most `width` wide, so a long clip does not need a second full-size copy."""
    import cv2
    h, w = frames.shape[1:3]
    if w <= width:
        return frames
    size = (width, max(2, round(h * width / w / 2) * 2))      # even sides: H.264 needs them
    return np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames])


def _write(img, text, x, y, size=0.5, colour=(235, 235, 235)):
    import cv2
    cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def _fit(img, w, h):
    import cv2
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if w <= img.shape[1] else cv2.INTER_CUBIC)


def _shot_sheet(small, parts, states, size, rate):
    """One picture per shot on one sheet, framed in the colour of what happened to the shot. small: per shot (frame
    number, picture). Returns (sheet, cells in pixels of the sheet with the words the node writes over them)."""
    w, h = size
    n, gap = len(parts), 10
    # as large as a sheet of 1920 x 1440 allows
    width_of = lambda c: min((1920 - gap * (c + 1)) / c, ((1440 - gap) / -(-n // c) - gap) * w / h, w)  # noqa: E731
    cols = max(range(1, n + 1), key=width_of)
    cw = max(8, int(width_of(cols)))
    ch, rows = max(8, round(cw * h / w)), -(-n // cols)
    out = np.full((rows * (ch + gap) + gap, cols * (cw + gap) + gap, 3), 24, np.uint8)
    cells = []
    for i, ((a, b), (t, pic), (word, colour)) in enumerate(zip(parts, small, states)):
        x, y = gap + (i % cols) * (cw + gap), gap + (i // cols) * (ch + gap)
        out[y - 4:y + ch + 4, x - 4:x + cw + 4] = colour
        out[y:y + ch, x:x + cw] = _fit(pic, cw, ch)
        cells.append({"x": x, "y": y, "w": cw, "h": ch, "frame": t, "first": a, "end": b, "text": word,
                      "time": f"{a / rate:.1f}-{b / rate:.1f} s", "colour": "#%02x%02x%02x" % colour})
    return out, cells


def _around(trk, t, shape):
    """A square around the label in frame t, about twice its size, inside the picture."""
    h, w = shape
    q = core._project(trk["H"][t], trk["quad"])
    c, r = q.mean(0), max(24.0, 0.62 * float(max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))))
    x0, y0 = int(max(0, min(c[0] - r, w - 2 * r))), int(max(0, min(c[1] - r, h - 2 * r)))
    return x0, y0, int(min(w, x0 + 2 * r)), int(min(h, y0 + 2 * r))


def _state(rep, kept):
    """(what happened to the shot, its colour)."""
    if not rep["found"]:
        return "not found: draw a box", (255, 110, 90)
    if (rep["a"], rep["b"]) in kept:
        return "already right, kept", (150, 210, 255)
    weak = (rep["fit"] or 0) < 0.5
    return f"restored, fit {rep['fit'] or 0:.2f}" + (" (check it)" if weak else ""), \
        ((255, 200, 90) if weak else (150, 235, 150))


def _check_sheet(looks, states):
    """Before | after around the label for every shot, with what happened to it."""
    tile, bar, gap, tiles = 380, 30, 10, []
    for i, ((word, colour), (t, before, after)) in enumerate(zip(states, looks)):
        pics = [_fit(p, max(1, round(p.shape[1] * tile / p.shape[0])), tile) for p in (before, after) if p is not None]
        img = np.full((tile + bar, max(330, sum(p.shape[1] for p in pics) + 4 * (len(pics) - 1)), 3), 30, np.uint8)
        x = 0
        for p in pics:
            img[bar:, x:x + p.shape[1]] = p
            x += p.shape[1] + 4
        _write(img, f"{i + 1}  {word}", 6, 21, 0.6, colour)
        tiles.append(img)
    cols = min(len(tiles), 3 if max(t.shape[1] for t in tiles) > 500 else 5)
    if len(tiles) == 4:
        cols = 2
    W = max(sum(t.shape[1] + gap for t in tiles[i:i + cols]) for i in range(0, len(tiles), cols)) + gap
    out = np.full((-(-len(tiles) // cols) * (tile + bar + gap) + gap, W, 3), 16, np.uint8)
    for i in range(0, len(tiles), cols):
        x, y = gap, gap + i // cols * (tile + bar + gap)
        for t in tiles[i:i + cols]:
            out[y:y + t.shape[0], x:x + t.shape[1]] = t
            x += t.shape[1] + gap
    return out


_LAST = {}                                         # the last clip's result: one more box only searches its shot


class ProductTextRestore:
    CATEGORY = CATEGORY
    FUNCTION = "restore"
    RETURN_TYPES = ("VIDEO", "IMAGE", "STRING")
    RETURN_NAMES = ("video", "check", "report")
    HAS_INTERMEDIATE_OUTPUT = True                 # a cached run sends the shot pictures again (page reloaded)
    OUTPUT_TOOLTIPS = ("The clip with the real print, H.264 with the original sound. Save Video (format auto) stores "
                       "it without encoding it again.",
                       "Every shot before | after, enlarged around the label.",
                       "What happened in every shot, in words.")
    DESCRIPTION = ("Puts the real print from a sharp reference picture back onto the product in a generated video. "
                   "Runs on the CPU. Works best with a sharp, straight-on picture of the same product side; paint its "
                   "label in the mask editor if it is not a packshot on a plain background.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO", {"tooltip": "The generated clip. From frames: Create Video in front of this."}),
                "reference": ("IMAGE", {"tooltip": "A sharp picture of the product side with the print: a packshot "
                                                   "on a plain background, or a photo with the label painted as mask."}),
            },
            "optional": {
                "reference_mask": ("MASK", {"tooltip": "Where the print is in the reference (white). Empty = the whole "
                                                       "product, found against a plain background. Paint it in "
                                                       "Load Image's mask editor for photos."}),
                "product_masks": ("MASK", {"tooltip": "Instead of boxes: masks of the product in every frame, e.g. "
                                                      "from SAM 3.1. They narrow down the search."}),
                "soften": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05,
                                     "tooltip": "1 = the print exactly as soft as the clip itself draws it (natural), 0 = "
                                                "as sharp as the reference."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "1 = the reference print fully, lower blends with the clip."}),
                "print_size": ("FLOAT", {"default": 0.05, "min": 0.01, "max": 0.3, "step": 0.005,
                                         "tooltip": "Thickest stroke that still counts as print, as a fraction of the "
                                                    "label's size. Raise it for big bold lettering."}),
                "margin": ("FLOAT", {"default": 0.0, "min": -0.3, "max": 0.3, "step": 0.01,
                                     "tooltip": "+ enlarges, - shrinks the area (fraction of the label's size). "
                                                "0 = automatic."}),
                "min_fit": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.95, "step": 0.01,
                                      "tooltip": "How well the layout must fit (0..1) before the print is put back."}),
                "crf": ("INT", {"default": 12, "min": 0, "max": 30,
                                "tooltip": "Quality of the new H.264 file: lower = better and larger."}),
                "search_boxes": ("STRING", {"default": "", "tooltip": "Only for shots where the print was not found: "
                                            "drag a rough box around the product in the pictures below (they appear "
                                            "after the first run), this field fills itself. By hand: "
                                            "'frame: x0,y0,x1,y1' in pixels of the clip, one box per shot, separated "
                                            "by ';'."}),
            },
        }

    def restore(self, video, reference, reference_mask=None, product_masks=None, soften=1.0, strength=1.0,
                print_size=0.05, margin=0.0, min_fit=0.35, crf=12, search_boxes=""):
        t0, bar = time.time(), _Bar()
        clip = ptr_video.read(video, bar.step(0.0, 0.04))
        frames = clip.frames
        n, h, w = frames.shape[:3]
        ref = _np(reference)[0][..., :3]
        mask = _mask(reference_mask, ref.shape[:2])
        mark, boxes = _boxes(search_boxes)
        me = hashlib.sha1(np.ascontiguousarray(frames[:, ::16, ::16]).tobytes()).hexdigest()[:8]
        old = mark is not None and mark != me       # drawn for another clip
        if old:
            boxes = {}
        masks = _masks(product_masks, n)
        key = hashlib.sha1()
        for x in (frames[:, ::16, ::16], ref, mask, None if masks is None else masks[:, ::16, ::16], min_fit):
            key.update(np.ascontiguousarray(x).tobytes() if isinstance(x, np.ndarray) else repr(x).encode())
        key = key.hexdigest()
        try:
            trk = core.track(frames, ref, track_mask=mask, product_masks=masks, min_confidence=min_fit,
                             progress=bar.step(0.04, 0.72), log=LOG.info, regions=boxes, before=_LAST.get(key))
            _LAST.clear()
            _LAST[key] = trk
        except core.NotFound:                       # the shots' pictures all the same: a box in one of them is enough
            parts = core.shots(frames)[0]
            trk = {"shots": parts, "H": [None] * n,
                   "report": [{"a": a, "b": b, "found": 0, "fit": None, "box": None} for a, b in parts]}
        nothing = not any(x["found"] for x in trk["report"])
        looks, small = [], []                       # one frame per shot, as it was
        for a, b in trk["shots"]:
            small.append(((a + b) // 2, _fit(frames[(a + b) // 2], min(w, 960), round(h * min(w, 960) / w))))
            ts = [t for t in range(a, b) if trk["H"][t] is not None]
            t = min(ts, key=lambda t: abs(t - (a + b) // 2)) if ts else (a + b) // 2
            x0, y0, x1, y1 = _around(trk, t, (h, w)) if ts else (0, 0, w, h)
            looks.append([t, frames[t, y0:y1, x0:x1].copy(), (x0, y0, x1, y1) if ts else None])
        t1, stats = time.time(), {}
        if not nothing:
            core.render(frames, ref, trk, restore_mask=mask, strength=strength, print_size=print_size, margin=margin,
                        soften=soften, progress=bar.step(0.72, 0.86), log=LOG.info, inplace=True, keep_alphas=False,
                        stats=stats)
        for look in looks:
            t, _, box = look
            look[2] = None if box is None else frames[t, box[1]:box[3], box[0]:box[2]].copy()
        t2, kept = time.time(), {tuple(k) for k in stats.get("kept", [])}
        folder = folder_paths.get_temp_directory() if folder_paths else "."
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"product_text_restore_{uuid.uuid4().hex[:12]}.mp4")
        if not nothing:
            ptr_video.write(path, clip, crf, bar.step(0.86, 1.0))
        lines = []
        for i, r in enumerate(trk["report"]):
            span = f"Shot {i + 1} ({clip.seconds(r['a']):.1f}-{clip.seconds(r['b'] - 1) + 1 / float(clip.rate):.1f} s)"
            if not r["found"]:
                lines.append(f"{span}: NOT FOUND, unchanged. If the product is there: drag a box around it in picture "
                             f"{i + 1} of the node and run again.")
            elif (r["a"], r["b"]) in kept:
                lines.append(f"{span}: the clip already draws the print right, unchanged.")
            else:
                part = "" if r["found"] == r["b"] - r["a"] else f" in {r['found']} of {r['b'] - r['a']} frames"
                lines.append(f"{span}: restored{part}, fit {r['fit'] or 0:.2f}" +
                             (" (low: check it)" if (r["fit"] or 0) < 0.5 else "") + (", with your box" if r["box"] else ""))
        found = sum(1 for r in trk["report"] if r["found"])
        if old:
            lines.append("The boxes in search_boxes were drawn for another clip and were left out.")
        if nothing:
            lines.append("No video this time. A rough box around the product in one of the pictures is often enough for "
                         "all shots. Otherwise check that the reference shows the same product side and, if it is a "
                         "photo, that its label is painted as mask.")
        head = (f"{found} of {len(trk['report'])} shots found, {len(kept)} already right, print restored in "
                f"{stats.get('restored', 0)} of {n} frames. Search {t1 - t0:.0f} s, print {t2 - t1:.0f} s, video "
                f"{time.time() - t2:.0f} s.")
        report = "\n".join([head] + lines)
        LOG.info("Product Text Restore: %s", report)
        states = [_state(x, kept) for x in trk["report"]]
        check = _check_sheet(looks, states)
        shots, cells = _shot_sheet(small, trk["shots"], states, (w, h), float(clip.rate))
        name = f"product_text_restore_{uuid.uuid4().hex[:12]}.jpg"
        import cv2
        cv2.imencode(".jpg", shots[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(folder, name))
        for cell, x in zip(cells, trk["report"]):
            cell["found"] = bool(x["found"])
        ui = {"clip": me, "boxes": "" if old else search_boxes, "width": w, "height": h,
              "sheet": [shots.shape[1], shots.shape[0]], "cells": cells,
              "image": {"filename": name, "subfolder": "", "type": "temp"}}
        from comfy_api.latest import InputImpl
        from comfy_execution.graph_utils import ExecutionBlocker
        out = InputImpl.VideoFromFile(path) if not nothing else ExecutionBlocker(
            "The print was not found in any shot: drag a rough box around the product in a picture of 'Product Text "
            "Restore' and run again.")
        return {"ui": {"product_text_restore": [ui]},
                "result": (out, torch.from_numpy(check.astype(np.float32) / 255.0)[None], report)}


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
        boxes = _boxes(search_boxes)[1]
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
                                     "tooltip": "Make the print as soft as the clip draws it (measured on the part of "
                                                "the print the clip got right, otherwise on the strongest edges "
                                                "next to it). 1 = exactly as soft, "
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
                                       progress=_progress(len(frames)), log=LOG.info)
        small, sa, so = _small(res), _small(alphas), _small(occ.astype(np.float32))
        prev = np.stack([core.draw_restore_frame(small[t], sa[t], so[t]) for t in range(len(small))])
        return (torch.from_numpy(res), torch.from_numpy(alphas), torch.from_numpy(prev.astype(np.float32)))


NODE_CLASS_MAPPINGS = {
    "ProductTextRestore": ProductTextRestore,
    "ProductTextRestoreTrack": ProductTextRestoreTrack,
    "ProductTextRestoreApply": ProductTextRestoreApply,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ProductTextRestore": "Product Text Restore",
    "ProductTextRestoreTrack": "Product Text Restore: Track (frames)",
    "ProductTextRestoreApply": "Product Text Restore: Apply (frames)",
}
WEB_DIRECTORY = "./web"
