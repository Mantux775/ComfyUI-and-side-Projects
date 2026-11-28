"""ComfyUI-H3-FacePass: clear eyes and real lip movement for small faces in MiniMax H3 videos.

MiniMax H3 compresses 16 x 16 pixels into one latent cell. A face of 30 to 100 px is only a few cells wide, so eyes
turn to mush and the mouth only opens and closes like a puppet. This pack re-renders just the face:

1. "H3 Face Track Crop": find and follow one face over the clip (OpenCV YuNet), cut a steady square around it and
   scale it up (448 px by default).
2. Encode the crops with the H3 video VAE and put them into an H3 AV latent with "H3 Video Into AV Latent", anchor the
   clip's own soundtrack with ComfyUI's MiniMaxH3AddGuide, and run the last step(s) of the pi-H3 schedule. At 512 px the
   face is large enough for eyes and visemes, and the anchored audio drives the lips.
3. "H3 Face Paste": add the new detail to the original face, smoothed over 5 frames, and paste only the face (brows to
   chin). Hair, background and head motion stay exactly as in the original clip.

MIT License. Face detector: YuNet (face_detection_yunet_2023mar.onnx, MIT, Shiqi Yu), see LICENSE-YuNet.
"""
import gc
import logging
from pathlib import Path

import numpy as np
import torch

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

import comfy.model_management as mm

LOG = logging.getLogger("H3-FacePass")
YUNET = Path(__file__).with_name("face_detection_yunet_2023mar.onnx")


def _need_cv2():
    if cv2 is None:
        raise RuntimeError("H3 Face Pass needs OpenCV: pip install opencv-python-headless")


def _frames(images):
    return [(img.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8) for img in images]


def _image(frames):
    return torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0)


# ----------------------------------------------------------------------------- detection and tracking

def _detect_all(frames, every=1):
    """YuNet on every `every`-th frame (the track is interpolated and smoothed in between)."""
    h, w = frames[0].shape[:2]
    up = 2 if max(w, h) <= 1400 else 1          # small faces: detect on a 2x frame
    det = cv2.FaceDetectorYN.create(str(YUNET), "", (w * up, h * up), 0.6, 0.3, 30)
    out = []
    for i, fr in enumerate(frames):
        if i % every and i != len(frames) - 1:
            out.append([])
            continue
        img = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), (w * up, h * up), interpolation=cv2.INTER_CUBIC)
        _, faces = det.detect(img)
        res = []
        for f in faces if faces is not None else []:
            x, y, fw, fh = (f[:4] / up).tolist()
            res.append({"cx": x + fw / 2, "cy": y + fh / 2, "size": max(fw, fh), "lm": (f[4:14] / up).tolist()})
        out.append(res)
    return out


def _segments(frames):
    """Shot cuts: mean frame difference far above the median. Returns the shot number of every frame."""
    small = [cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames]
    diffs = [float(np.abs(small[i] - small[i - 1]).mean()) for i in range(1, len(small))]
    med = float(np.median(diffs)) if diffs else 0.0
    seg, s = [0], 0
    for d in diffs:
        s += d > max(25.0, 4 * med)
        seg.append(s)
    return seg


def _link(dets, n, seg, every=1):
    tracks = []
    for i, res in enumerate(dets):
        used = set()
        for tr in tracks:
            last_i = max(tr)
            if i - last_i > 12 * every or seg[i] != seg[last_i]:
                continue
            last = tr[last_i]
            best, bd = None, None
            for k, d in enumerate(res):
                if k in used:
                    continue
                dist = np.hypot(d["cx"] - last["cx"], d["cy"] - last["cy"]) / max(last["size"], 1)
                if dist < 0.9 and (bd is None or dist < bd):
                    best, bd = k, dist
            if best is not None:
                tr[i] = res[best]
                used.add(best)
        for k, d in enumerate(res):
            if k not in used:
                tracks.append({i: d})
    return [t for t in tracks if len(t) >= 0.35 * n / every]


def _ma(a, r):
    pad = np.pad(a, r, mode="edge")
    return np.convolve(pad, np.ones(2 * r + 1) / (2 * r + 1), mode="valid")


def _smooth(tr, n, factor, seg, every=1):
    idx = sorted(tr)
    cx, cy = (_ma(np.interp(range(n), idx, [tr[i][k] for i in idx]), 3) for k in ("cx", "cy"))
    size = _ma(np.interp(range(n), idx, [tr[i]["size"] for i in idx]), 7)
    boxes = []
    for i in range(n):
        s = int(round(size[i] * factor))
        boxes.append([int(round(cx[i] - s / 2)), int(round(cy[i] - s / 2 - 0.05 * s)), s])
    active = np.zeros(n, bool)                   # paste only next to a real detection (cuts, occlusion)
    for j in idx:
        for k in range(max(0, j - every), min(n, j + every + 1)):
            if seg[k] == seg[j]:
                active[k] = True
    lms = np.stack([_ma(np.interp(range(n), idx, [tr[i]["lm"][k] for i in idx]), 2) for k in range(10)], axis=1)
    return {"boxes": boxes, "active": active.tolist(), "landmarks": lms.round(2).tolist(),
            "size_px": [float(size[active].min()), float(size[active].max())]}


def _crop(frame, box, side):
    x, y, s = box
    big = cv2.copyMakeBorder(frame, s, s, s, s, cv2.BORDER_REPLICATE)
    return cv2.resize(big[y + s:y + 2 * s, x + s:x + 2 * s], (side, side), interpolation=cv2.INTER_LANCZOS4)


# ----------------------------------------------------------------------------- alignment and pasting

def _face_mask(s, lm):
    """Soft mask over the face only (brows to chin, cheek to cheek), rotated with the head."""
    p = np.array(lm, np.float32).reshape(5, 2)
    eye_mid, mouth_mid = (p[0] + p[1]) / 2, (p[3] + p[4]) / 2
    de, dm = float(np.linalg.norm(p[1] - p[0])), float(np.linalg.norm(mouth_mid - eye_mid))
    if de < 2 or dm < 2:
        return None
    angle = float(np.degrees(np.arctan2(p[1][1] - p[0][1], p[1][0] - p[0][0])))
    c = eye_mid + 0.55 * (mouth_mid - eye_mid)
    m = np.zeros((s, s), np.float32)
    cv2.ellipse(m, (int(round(c[0])), int(round(c[1]))), (max(1, int(1.05 * de)), max(1, int(1.25 * dm))),
                angle, 0, 360, 1.0, -1)
    k = max(3, int(0.5 * de) | 1)
    return cv2.GaussianBlur(m, (k, k), 0.15 * de)[..., None]




def _align(imgs, track, side):
    """Per frame similarity transform from the new face's landmarks onto the old ones, smoothed over time."""
    n = len(imgs)
    det = cv2.FaceDetectorYN.create(str(YUNET), "", (side, side), 0.5, 0.3, 5)
    params, offsets = [None] * n, []
    for i in range(n):
        if not track["active"][i]:
            continue
        x, y, s = track["boxes"][i]
        lo = (np.array(track["landmarks"][i], np.float32).reshape(5, 2) - [x, y]) * (side / s)
        _, faces = det.detect(cv2.cvtColor(imgs[i], cv2.COLOR_RGB2BGR))
        if faces is None or not len(faces):
            continue
        f = min(faces, key=lambda f: np.linalg.norm(f[4:14].reshape(5, 2).mean(0) - lo.mean(0)))
        lr = f[4:14].reshape(5, 2).astype(np.float32)
        offsets.append(float(np.linalg.norm(lr - lo, axis=1).mean()) / max(1.0, float(np.linalg.norm(lo[1] - lo[0]))))
        m, _ = cv2.estimateAffinePartial2D(lr, lo, method=cv2.LMEDS)
        if m is not None:
            params[i] = (float(np.hypot(m[0, 0], m[1, 0])), float(np.arctan2(m[1, 0], m[0, 0])),
                         float(m[0, 2]), float(m[1, 2]))
    idx = [i for i in range(n) if params[i] is not None]
    if not idx:
        return imgs, None
    arr = np.array([[np.interp(i, idx, [params[j][k] for j in idx]) for k in range(4)] for i in range(n)])
    arr = np.stack([_ma(arr[:, k], 2) for k in range(4)], axis=1)
    out = []
    for i in range(n):
        sc, an, tx, ty = arr[i]
        m = np.array([[sc * np.cos(an), -sc * np.sin(an), tx], [sc * np.sin(an), sc * np.cos(an), ty]], np.float32)
        out.append(cv2.warpAffine(imgs[i], m, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return out, float(np.mean(offsets)) if offsets else None


def _color_params(new, orig, track):
    """One Lab correction for the whole track (no per-frame flicker): brightness by mean only, colour by mean and
    spread, measured inside the face over every 4th active frame."""
    acc = []
    for i in range(0, len(new), 4):
        if not track["active"][i]:
            continue
        x, y, s = track["boxes"][i]
        side = new[i].shape[0]
        m = _face_mask(side, [(v - (x if k % 2 == 0 else y)) * side / s for k, v in enumerate(track["landmarks"][i])])
        if m is None:
            continue
        sel = m[..., 0] > 0.5
        if sel.sum() < 50:
            continue
        p = cv2.cvtColor(new[i], cv2.COLOR_RGB2LAB).astype(np.float32)[sel]
        r = cv2.cvtColor(orig[i].astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[sel]
        acc.append((p.mean(0), p.std(0) + 1e-3, r.mean(0), r.std(0) + 1e-3))
    if not acc:
        return None
    pm, ps, rm, rs = (np.median([a[k] for a in acc], axis=0) for k in range(4))
    gain = np.minimum(1.5, rs / ps)
    gain[0] = 1.0
    return pm, gain, rm


def _apply_color(img, params):
    pm, gain, rm = params
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    return cv2.cvtColor(np.clip((lab - pm) * gain + rm, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)




def _smooth_details(imgs, orig, track, radius):
    """Original crop + the new detail (new minus original) averaged over +-radius frames (running sum): motion comes
    from the original clip, eyes and lips from H3, without the frame-to-frame shimmer of a fresh render."""
    n = len(imgs)
    act = np.array(track["active"], np.float32)
    diff = np.stack([(imgs[i].astype(np.float32) - orig[i]) * act[i] for i in range(n)])
    csum = np.concatenate([np.zeros_like(diff[:1]), np.cumsum(diff, axis=0)])
    cnt = np.concatenate([[0.0], np.cumsum(act)])
    out = []
    for i in range(n):
        a, b = max(0, i - radius), min(n, i + radius + 1)
        c = cnt[b] - cnt[a]
        d = (csum[b] - csum[a]) / c if c > 0 else imgs[i].astype(np.float32) - orig[i]
        out.append(np.clip(orig[i] + d, 0, 255).astype(np.uint8))
    return out


def _paste(frame, patch_rgb, box, lm):
    x, y, s = box
    h, w = frame.shape[:2]
    patch = cv2.resize(patch_rgb, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
    mask = _face_mask(s, [v - (x if k % 2 == 0 else y) for k, v in enumerate(lm)])
    if mask is None:
        return frame
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + s), min(h, y + s)
    if x1 <= x0 or y1 <= y0:
        return frame
    px0, py0 = x0 - x, y0 - y
    region = frame[y0:y1, x0:x1].astype(np.float32)
    pm = mask[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)]
    pp = patch[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)]
    out = frame.copy()
    out[y0:y1, x0:x1] = np.clip(region * (1 - pm) + pp * pm, 0, 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------- nodes

class H3FaceTrackCrop:
    """Find and follow one face, cut a steady square around it, scale it up for the H3 face pass."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "crop_size": ("INT", {"default": 448, "min": 256, "max": 1024, "step": 32,
                                  "tooltip": "Side of the face crop for H3 (multiple of 32). 448 keeps the quality of 512 "
                                             "at about 70 % of the time; 384 loses detail."}),
            "crop_factor": ("FLOAT", {"default": 2.2, "min": 1.5, "max": 4.0, "step": 0.1,
                                      "tooltip": "Crop side / face size. 2.2 = head; 3.0 = head and shoulders for "
                                                 "very small faces."}),
            "face_index": ("INT", {"default": 0, "min": 0, "max": 9,
                                   "tooltip": "0 = the face seen longest; 1, 2 ... the next ones."}),
            "min_face": ("INT", {"default": 16, "min": 8, "max": 512,
                                 "tooltip": "Faces smaller than this (median px) are ignored."}),
            "max_face": ("INT", {"default": 110, "min": 16, "max": 2048,
                                 "tooltip": "Faces larger than this are usually fine and are left alone."}),
            "detect_every": ("INT", {"default": 3, "min": 1, "max": 8,
                                     "tooltip": "Run the face detector on every N-th frame; the track is interpolated "
                                                "and smoothed in between. 1 = every frame (slowest)."}),
        }}

    RETURN_TYPES = ("IMAGE", "H3_FACE_TRACK", "INT")
    RETURN_NAMES = ("crops", "face_track", "frames")
    FUNCTION = "run"
    CATEGORY = "H3 Face Pass"

    def run(self, images, crop_size, crop_factor, face_index, min_face, max_face, detect_every=3):
        _need_cv2()
        frames = _frames(images)
        n, (h, w) = len(frames), frames[0].shape[:2]
        seg = _segments(frames)
        tracks = [t for t in _link(_detect_all(frames, detect_every), n, seg, detect_every)
                  if min_face <= float(np.median([d["size"] for d in t.values()])) <= max_face]
        tracks.sort(key=lambda t: (len(t), np.median([d["size"] for d in t.values()])), reverse=True)
        if face_index >= len(tracks):
            LOG.warning("H3 Face Pass: no face %d found (found %d in %d-%d px); nothing will be pasted",
                        face_index, len(tracks), min_face, max_face)
            side = min(h, w)
            box = [(w - side) // 2, (h - side) // 2, side]
            track = {"boxes": [box] * n, "active": [False] * n, "landmarks": [[0.0] * 10] * n, "n": n,
                     "crop_size": crop_size}
        else:
            track = _smooth(tracks[face_index], n, crop_factor, seg, detect_every)
            track.update({"n": n, "crop_size": crop_size})
            LOG.info("H3 Face Pass: face %d in %d of %d frames, %.0f-%.0f px", face_index, len(tracks[face_index]), n,
                     *track["size_px"])
        crops = [_crop(frames[i], track["boxes"][i], crop_size) for i in range(n)]
        return (_image(crops), track, n)


class H3VideoIntoAVLatent:
    """Put a video encoded with the H3 video VAE into the video part of an empty H3 AV latent (same size and length),
    so H3 continues from a partly noised video (video to video) instead of from pure noise."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"av_latent": ("LATENT",), "video_latent": ("LATENT",)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"
    CATEGORY = "H3 Face Pass"

    def run(self, av_latent, video_latent):
        import comfy.nested_tensor
        video, audio = av_latent["samples"].unbind()
        v = video_latent["samples"]
        if tuple(v.shape) != tuple(video.shape):
            raise ValueError(f"video latent {tuple(v.shape)} does not match the AV latent {tuple(video.shape)}: "
                             "use the same width, height and length")
        out = {k: val for k, val in av_latent.items() if k != "samples"}
        out["samples"] = comfy.nested_tensor.NestedTensor((v.to(video.device, video.dtype), audio))
        return (out,)


class H3FacePaste:
    """Paste only the re-rendered face back into the clip, with its new detail smoothed over time."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "restored": ("IMAGE",),
            "face_track": ("H3_FACE_TRACK",),
            "temporal_smoothing": ("INT", {"default": 2, "min": 0, "max": 4,
                                           "tooltip": "Average the new detail over +-N frames (2 = 5 frames). "
                                                      "0 shows the raw render, which shimmers."}),
            "color_match": ("BOOLEAN", {"default": True}),
            "align": ("BOOLEAN", {"default": False,
                                  "tooltip": "Move the new face onto the old landmarks per frame. Off by default: it "
                                             "makes the face swim inside the head. Only for strong passes."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "H3 Face Pass"

    def run(self, images, restored, face_track, temporal_smoothing, color_match, align):
        _need_cv2()
        frames = _frames(images)
        n = len(frames)
        side = int(restored.shape[1])
        imgs = _frames(restored[:n])
        if len(imgs) < n:
            raise ValueError(f"restored has {len(imgs)} frames, the clip {n}")
        if align:
            imgs, off = _align(imgs, face_track, side)
            if off is not None:
                LOG.info("H3 Face Pass: aligned the new face (mean offset %.2f eye distances)", off)
        orig = [_crop(frames[i], face_track["boxes"][i], side).astype(np.float32) for i in range(n)]
        if color_match:
            params = _color_params(imgs, orig, face_track)
            if params is not None:
                imgs = [_apply_color(im, params) if face_track["active"][i] else im for i, im in enumerate(imgs)]
        if temporal_smoothing > 0:
            imgs = _smooth_details(imgs, orig, face_track, temporal_smoothing)
        for i in range(n):
            if face_track["active"][i]:
                frames[i] = _paste(frames[i], imgs[i], face_track["boxes"][i], face_track["landmarks"][i])
        mm.soft_empty_cache()
        gc.collect()
        return (_image(frames),)


NODE_CLASS_MAPPINGS = {
    "H3FaceTrackCrop": H3FaceTrackCrop,
    "H3VideoIntoAVLatent": H3VideoIntoAVLatent,
    "H3FacePaste": H3FacePaste,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3FaceTrackCrop": "H3 Face Track Crop",
    "H3VideoIntoAVLatent": "H3 Video Into AV Latent",
    "H3FacePaste": "H3 Face Paste",
}
