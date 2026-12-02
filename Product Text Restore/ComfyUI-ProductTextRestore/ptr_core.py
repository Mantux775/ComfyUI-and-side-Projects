"""Product Text Restore, core: follow a printed product surface through a clip and put the real print from a reference
image back onto it, with the clip's own lighting. numpy + OpenCV only (no ComfyUI imports), so it can be tested alone.

Coordinates: a homography H maps reference pixels (x, y, 1) to frame pixels. Images are float32 RGB in 0..1.
"""
import math

import cv2
import numpy as np


# ------------------------------------------------------------------------------------------------ small helpers
def _u8(img):
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _gray(img):
    return cv2.cvtColor(np.ascontiguousarray(img, dtype=np.float32), cv2.COLOR_RGB2GRAY)


def _blur(img, sigma):
    """Gaussian blur; large radii are computed on a smaller copy (same result for smooth light, much faster)."""
    if sigma <= 0.3:
        return img
    if sigma < 6:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    f = sigma / 3.0
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 3.0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _masked_blur(img, mask, sigma):
    """Blur that only averages pixels inside the mask, so the background does not bleed into the edge."""
    m = mask.astype(np.float32)
    if img.ndim == 3:
        return _blur(img * m[..., None], sigma) / np.maximum(_blur(m, sigma), 1e-4)[..., None]
    return _blur(img * m, sigma) / np.maximum(_blur(m, sigma), 1e-4)


def _project(H, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def _norm(H):
    return H / H[2, 2]


# ------------------------------------------------------------------------------------------------ the reference
def product_mask(ref, tol=0.09):
    """Where the product is in a packshot on a plain background: everything that differs from the border colour (the
    largest connected part, holes filled). The whole image when there is no plain border (a flat label scan)."""
    h, w = ref.shape[:2]
    lab = cv2.cvtColor(np.ascontiguousarray(ref, np.float32), cv2.COLOR_RGB2Lab)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.median(border, axis=0)
    wgt = np.float32([0.35, 1.0, 1.0])       # brightness counts less: a grey shadow on the table is not the product
    if np.median(np.linalg.norm((border - bg) * wgt, axis=1)) > 4.0:
        return np.ones((h, w), np.float32)
    m = (np.linalg.norm((lab - bg) * wgt, axis=2) > tol * 100.0).astype(np.uint8)
    k = max(3, round(0.006 * max(h, w))) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.ones((h, w), np.float32)
    m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    ff = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(ff, None, (0, 0), 2)
    m[ff[1:-1, 1:-1] == 0] = 1          # holes inside the product
    if m.mean() > 0.97:
        return np.ones((h, w), np.float32)
    return m.astype(np.float32)


def usable_mask(mask, shape):
    """A MASK input that really marks something (LoadImage gives 64 x 64 zeros for an image without alpha)."""
    if mask is None:
        return None
    m = np.asarray(mask, np.float32)
    if m.ndim == 3:
        m = m[0]
    if m.max() <= 0.01:
        return None
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return (m > 0.5).astype(np.float32)


def _bbox_quad(mask):
    ys, xs = np.nonzero(mask > 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


class Reference:
    """The reference print at several sizes (for alignment) with SIFT features (for finding it)."""

    def __init__(self, ref, track_mask):
        self.img = np.ascontiguousarray(ref, np.float32)
        self.mask = track_mask
        self.h, self.w = ref.shape[:2]
        self.quad = _bbox_quad(track_mask)
        self.area = float(track_mask.sum())
        self.gray = _gray(self.img)
        self._levels = {}
        # SIFT features at three sizes: the fine ones find a clean print, the coarse ones (box, picture, colour blocks)
        # still find it when the letters have melted
        self.sift = []
        for side in (1400, 600, 300):
            s = min(1.0, side / max(self.h, self.w))
            if any(abs(s - o[0]) < 1e-6 for o in self.sift):
                continue
            g = cv2.resize(_u8(self.gray), (round(self.w * s), round(self.h * s)), interpolation=cv2.INTER_AREA)
            m = cv2.resize(_u8(track_mask), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
            kp, desc = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02).detectAndCompute(g, m)
            if desc is not None and len(kp) >= 8:
                self.sift.append((s, kp, desc))

    def level(self, scale):
        """Grey and colour print and inner mask at `scale` (quantized, cached) for ECC."""
        q = float(min(1.0, max(0.03, 2 ** (round(math.log2(scale) * 4) / 4))))
        if q not in self._levels:
            size = (max(8, round(self.w * q)), max(8, round(self.h * q)))
            g = cv2.resize(self.gray, size, interpolation=cv2.INTER_AREA)
            c = cv2.resize(self.img, size, interpolation=cv2.INTER_AREA)
            m = cv2.resize(self.mask, size, interpolation=cv2.INTER_AREA)
            k = max(1, round(0.02 * math.sqrt(self.area) * q))    # stay off the edge: the background differs there
            m = cv2.erode((m > 0.5).astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
            self._levels[q] = (q, g, c, m)
        return self._levels[q]


# ------------------------------------------------------------------------------------------------ finding and following
def plausible(H, ref, frame_shape):
    if H is None or not np.all(np.isfinite(H)):
        return False
    q = _project(H, ref.quad).astype(np.float32)
    if not np.all(np.isfinite(q)) or np.abs(q).max() > 1e5:
        return False
    fh, fw = frame_shape[:2]
    area = cv2.contourArea(q, oriented=True)
    if area <= 0.0005 * fw * fh or area > 6.0 * fw * fh:      # tiny, huge or mirrored
        return False
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
    return min(sides) >= 4 and max(sides) / min(sides) < 15


def detect(ref, frame_gray_u8, search_mask=None, ratio=0.8, enough=40):
    """Find the reference in a frame with SIFT + RANSAC, from fine to coarse (full, half and a third of the frame size
    against the reference at three sizes). Returns the plausible candidates [(inliers, H)], best first."""
    found = []
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.02)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    fh, fw = frame_gray_u8.shape[:2]
    for f in (1.0, 0.5, 0.33):
        fg = frame_gray_u8 if f == 1.0 else cv2.resize(frame_gray_u8, (round(fw * f), round(fh * f)),
                                                         interpolation=cv2.INTER_AREA)
        sm = None if search_mask is None else cv2.resize(search_mask, (fg.shape[1], fg.shape[0]),
                                                          interpolation=cv2.INTER_NEAREST)
        kp, desc = sift.detectAndCompute(fg, sm)
        if desc is None or len(kp) < 8:
            continue
        for s, rkp, rdesc in ref.sift:
            pairs = matcher.knnMatch(rdesc, desc, k=2)
            good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
            if len(good) < 8:
                continue
            src = np.float32([rkp[g.queryIdx].pt for g in good]) / s
            dst = np.float32([kp[g.trainIdx].pt for g in good]) / f
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0, maxIters=5000, confidence=0.999)
            if H is not None and plausible(_norm(H), ref, (fh, fw)):
                found.append((int(inl.sum()), _norm(H)))
        if found and max(c[0] for c in found) >= enough:
            break
    found.sort(key=lambda c: -c[0])
    return found


def _scale_of(H, ref):
    q = _project(H, ref.quad).astype(np.float32)
    return math.sqrt(max(cv2.contourArea(q), 1.0) / max(cv2.contourArea(ref.quad), 1.0))


def _in_front(tpl_rgb, rect_rgb, msk, sigma, threshold=28.0):
    """Mask without what is in front of the print (a hand, a finger): judged by colour at a coarse blur, where melted
    and sharp letters average out to the same thing. Text and edges stay in, they are what the alignment needs."""
    inside = msk > 0
    if inside.sum() < 64:
        return msk
    a = cv2.cvtColor(cv2.GaussianBlur(tpl_rgb, (0, 0), sigma), cv2.COLOR_RGB2Lab)
    b = cv2.cvtColor(cv2.GaussianBlur(rect_rgb, (0, 0), sigma), cv2.COLOR_RGB2Lab)
    d = b - a
    d -= np.median(d[inside], axis=0)              # the clip's light and colour cast is not "in front"
    de = np.sqrt((0.4 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    front = cv2.dilate((de > threshold).astype(np.uint8), np.ones((5, 5), np.uint8))
    m = (inside & (front == 0)).astype(np.uint8)
    return m if m.sum() >= 0.3 * inside.sum() else msk


def _band_energy(img, msk):
    b = cv2.GaussianBlur(img, (0, 0), 0.7) - cv2.GaussianBlur(img, (0, 0), 2.5)
    return float((b[msk > 0] ** 2).mean()) if msk.any() else 0.0


def _ecc(t_b, r_b, m, motion, W, crit):
    try:
        cc, W = cv2.findTransformECC(t_b, r_b, W, motion, crit, m, 3)
        return float(cc), (W if W.shape[0] == 3 else np.vstack([W, [0, 0, 1]]).astype(np.float32))
    except cv2.error:
        return None, None


def quad_ok(H, ref, H_start=None, max_dev=None):
    """Shape check: corner angles 50-130 degrees; with H_start, the corners moved at most max_dev x size."""
    q = _project(H, ref.quad)
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if abs(cos) > 0.643:                       # 50-130 degrees
            return False
    if H_start is not None and max_dev:
        q0 = _project(H_start, ref.quad)
        size = math.sqrt(max(cv2.contourArea(q0.astype(np.float32)), 1.0))
        if np.abs(q - q0).max() > max_dev * size:
            return False
    return True


def verify(ref, frame_rgb, H, max_px=60000):
    """How well the print's layout (text blocks, lines) sits at H: correlation of band-passed pictures inside the
    print, the reference blurred as much as the clip is soft. Independent of ECC's own score (which stays high on
    very blurred pictures even when the fit is wrong). About 0.3 and more = found."""
    s = min(1.0, _scale_of(H, ref), math.sqrt(max_px / max(ref.area, 1.0)))
    q, tpl, tpl_rgb, msk = ref.level(s)
    if msk.sum() < 64:
        return 0.0
    M = H @ np.linalg.inv(np.diag([q, q, 1.0]))
    rect = cv2.warpPerspective(frame_rgb, M, (tpl.shape[1], tpl.shape[0]),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    rg = _gray(rect)
    m = _in_front(tpl_rgb, rect, msk, max(2.0, 0.012 * math.sqrt(msk.sum()))) > 0
    size = math.sqrt(float(msk.sum()))
    s1, s2 = max(0.8, 0.008 * size), max(2.5, 0.035 * size)

    def dog(img, extra=0.0):
        return cv2.GaussianBlur(img, (0, 0), math.hypot(s1, extra)) - cv2.GaussianBlur(img, (0, 0), math.hypot(s2, extra))
    br = dog(rg)
    e_r = float((br[m] ** 2).mean())
    best = -1.0
    for extra in (0.0, 1.5, 3.0, 5.0):
        bt = dog(tpl, extra)
        a, b = bt[m] - bt[m].mean(), br[m] - br[m].mean()
        best = max(best, float((a * b).sum() / (math.sqrt((a * a).sum() * (b * b).sum()) + 1e-9)))
        if float((bt[m] ** 2).mean()) <= 1.5 * e_r:
            break
    return best


def refine_layout(ref, frame_rgb, H, evals=90, start=(0.03, 0.03, 3.0, 0.04, 0.03, 0.03)):
    """When ECC cannot work (very soft pictures): pattern search over shift, angle, size, then aspect and shear,
    maximizing verify() directly. Returns (H, verify value)."""
    q = _project(H, ref.quad)
    c = q.mean(0)
    size = math.sqrt(max(cv2.contourArea(q.astype(np.float32)), 1.0))

    def make(p):
        dx, dy, ang, ls, la, sh = p
        a = math.radians(ang)
        s, ax = math.exp(ls), math.exp(la)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        A = R @ np.diag([s * ax, s / ax]) @ np.array([[1.0, sh], [0.0, 1.0]])
        M = np.eye(3)
        M[:2, :2] = A
        T1 = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1]], np.float64)
        T2 = np.array([[1, 0, c[0] + dx * size], [0, 1, c[1] + dy * size], [0, 0, 1]], np.float64)
        return _norm(T2 @ M @ T1 @ H)

    best_p = np.zeros(6)
    best_v = verify(ref, frame_rgb, H)
    steps = np.array(start, np.float64)
    n = 0
    for active in ((0, 1, 2, 3), (0, 1, 2, 3, 4, 5)):
        st = steps.copy()
        while n < evals and st[list(active)].max() > 1e-3 * max(1.0, st.max()):
            moved = False
            for k in active:
                for sgn in (1, -1):
                    p = best_p.copy()
                    p[k] += sgn * st[k]
                    Hn = make(p)
                    if not (plausible(Hn, ref, frame_rgb.shape) and quad_ok(Hn, ref)):
                        continue
                    v = verify(ref, frame_rgb, Hn)
                    n += 1
                    if v > best_v + 1e-4:
                        best_v, best_p, moved = v, p, True
                        break
                if moved:
                    break
            if not moved:
                st[list(active)] *= 0.5
                if st[2] < 0.2:
                    break
    return make(best_p), best_v


def ecc_refine(ref, frame_rgb, H, levels=(0.5, 1.0), blur=(2.0, 1.2), iters=30, max_px=80000, eps=2e-4,
               max_dev=None):
    """Align the blurred print: the frame is rectified into reference space with H, ECC finds the rest.
    Blurring makes melted letters and real letters look alike, so the layout (blocks, logo, edges) decides; when the
    clip is softer than the reference, the reference is blurred to match. Per level first affine (stable on soft
    pictures), then the full perspective if it fits at least as well. What is in front of the print (a hand) is left
    out. A level that fails keeps the result of the one before."""
    base = min(1.0, _scale_of(H, ref), math.sqrt(max_px / max(ref.area, 1.0)))
    cc_out = 0.0
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
    H_start = H

    def ok(Hx):
        return plausible(Hx, ref, frame_rgb.shape) and quad_ok(Hx, ref, H_start, max_dev)
    for lv, bl in zip(levels, blur):
        q, tpl, tpl_rgb, msk = ref.level(base * lv)
        if msk.sum() < 64:
            continue
        S = np.diag([q, q, 1.0])
        M = H @ np.linalg.inv(S)                    # small reference -> frame
        rect = cv2.warpPerspective(frame_rgb, M, (tpl.shape[1], tpl.shape[0]),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        rg = _gray(rect)
        m = _in_front(tpl_rgb, rect, msk, max(2.0, 0.012 * math.sqrt(msk.sum())))
        # as soft as the clip: extra blur on the reference until its fine detail matches the frame's
        e_r, extra = _band_energy(rg, m), 0.0
        for x in (0.0, 1.0, 2.0, 3.5, 5.5):
            if _band_energy(cv2.GaussianBlur(tpl, (0, 0), x) if x else tpl, m) <= 1.5 * e_r:
                extra = x
                break
            extra = x
        t_b = cv2.GaussianBlur(tpl, (0, 0), math.hypot(bl, extra))
        r_b = cv2.GaussianBlur(rg, (0, 0), bl)
        cc_a, Wa = _ecc(t_b, r_b, m, cv2.MOTION_AFFINE, np.eye(2, 3, dtype=np.float32), crit)
        best = None
        if cc_a is not None:
            Ha = _norm(M @ Wa.astype(np.float64) @ S)
            if ok(Ha):
                best = (cc_a, Ha)
            else:
                Wa = None
        cc_h, Wh = _ecc(t_b, r_b, m, cv2.MOTION_HOMOGRAPHY, Wa if Wa is not None else np.eye(3, dtype=np.float32), crit)
        if cc_h is not None:
            Hh = _norm(M @ Wh.astype(np.float64) @ S)
            if ok(Hh) and (best is None or cc_h >= best[0] - 0.005):
                best = (cc_h, Hh)
        if best is not None:
            cc_out, H = best
    return H, float(cc_out)


def _quad_mask(H, ref, shape, shrink=0.1):
    q = _project(H, ref.quad)
    c = q.mean(0)
    q = c + (q - c) * (1 - shrink)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 1)
    return m


def lk_delta(prev_u8, cur_u8, mask):
    """How the surface moved from one frame to the next (optical flow on corners, forward-backward checked)."""
    pts = cv2.goodFeaturesToTrack(prev_u8, 400, 0.01, 5, mask=mask, blockSize=7)
    if pts is None or len(pts) < 8:
        return None
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_u8, cur_u8, pts, None, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(cur_u8, prev_u8, nxt, None, **lk)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.0)
    if ok.sum() < 8:
        return None
    Hd, _ = cv2.findHomography(pts[ok], nxt[ok], cv2.RANSAC, 2.0)
    return None if Hd is None else _norm(Hd)


def coarse_search(ref, frame_rgb, keep=4):
    """Last resort when SIFT finds nothing (print melted and the frame blurred): slide the blurred print over a small
    copy of the frame at 9 sizes and 13 angles (normalized correlation). Returns [(score, H)], best first."""
    fh, fw = frame_rgb.shape[:2]
    f = 220.0 / max(fh, fw)

    def band(img):   # text blocks and lines, not the slow light and colour of the surface
        return cv2.GaussianBlur(img, (0, 0), 0.8) - cv2.GaussianBlur(img, (0, 0), 3.5)

    small = band(cv2.resize(_gray(frame_rgb), (round(fw * f), round(fh * f)), interpolation=cv2.INTER_AREA))
    x0, y0 = [int(v) for v in ref.quad[0]]
    x1, y1 = [int(v) for v in ref.quad[2]]
    crop, cmask = ref.gray[y0:y1, x0:x1], ref.mask[y0:y1, x0:x1]
    ch, cw = crop.shape
    found = []
    for frac in np.geomspace(0.25, 1.3, 12):
        s = frac * max(small.shape) / math.hypot(cw, ch)
        tw, th = max(8, round(cw * s)), max(8, round(ch * s))
        t0 = band(cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA))
        m0 = cv2.resize(cmask, (tw, th), interpolation=cv2.INTER_AREA)
        for ang in np.arange(-60.0, 60.1, 5.0):
            R = cv2.getRotationMatrix2D((tw / 2, th / 2), ang, 1.0)
            c, si = abs(R[0, 0]), abs(R[0, 1])
            W2, H2 = int(th * si + tw * c) + 2, int(th * c + tw * si) + 2
            R[0, 2] += W2 / 2 - tw / 2
            R[1, 2] += H2 / 2 - th / 2
            if W2 >= small.shape[1] or H2 >= small.shape[0]:
                continue
            tr = cv2.warpAffine(t0, R, (W2, H2), flags=cv2.INTER_LINEAR)
            mr = (cv2.warpAffine(m0, R, (W2, H2), flags=cv2.INTER_LINEAR) > 0.5).astype(np.float32)
            if mr.sum() < 30:
                continue
            try:
                res = cv2.matchTemplate(small, tr, cv2.TM_CCOEFF_NORMED, mask=mr)
            except cv2.error:
                continue
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, mx, _, loc = cv2.minMaxLoc(res)
            A = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
            S = np.diag([tw / cw, th / ch, 1.0])
            Rm = np.vstack([R, [0, 0, 1]])
            T = np.array([[1, 0, loc[0]], [0, 1, loc[1]], [0, 0, 1]], np.float64)
            F = np.diag([1 / f, 1 / f, 1.0])
            found.append((float(mx), _norm(F @ T @ Rm @ S @ A)))
    found.sort(key=lambda c: -c[0])
    return found[:keep]


def _from_mask(mask, ref):
    """A first guess from a product mask: the reference outline onto the mask's rotated rectangle."""
    m = _u8(np.asarray(mask) > 0.5)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea))).astype(np.float32)
    s, d = box.sum(1), np.diff(box, axis=1).ravel()
    dst = np.float32([box[np.argmin(s)], box[np.argmin(d)], box[np.argmax(s)], box[np.argmax(d)]])
    return _norm(cv2.getPerspectiveTransform(ref.quad, dst).astype(np.float64))


def parse_corners(text):
    """'x,y x,y x,y x,y' (top-left, top-right, bottom-right, bottom-left of the reference print in the frame)."""
    nums = [float(v) for v in text.replace(";", " ").replace(",", " ").split()]
    if len(nums) != 8:
        raise ValueError("start_corners needs four points: 'x,y x,y x,y x,y' (top-left, top-right, bottom-right, "
                         "bottom-left)")
    return np.float32(nums).reshape(4, 2)


def shots(frames, threshold=0.045):
    """Where the clip cuts (a montage): mean difference of tiny grey frames above `threshold`. [(start, end), ...]"""
    n, fh, fw = frames.shape[:3]
    size = (96, max(8, round(96 * fh / fw)))
    small = [cv2.resize(_gray(f), size, interpolation=cv2.INTER_AREA) for f in frames]
    cuts = [t for t in range(1, n) if float(np.abs(small[t] - small[t - 1]).mean()) > threshold]
    edges = [0] + cuts + [n]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def track(frames, ref_img, track_mask=None, product_masks=None, start_corners="", start_frame=0, smooth=1.0,
          min_confidence=0.35, split_shots=True, progress=None, log=print):
    """Follow the reference print through the clip, shot by shot. Returns a dict for render()."""
    n, fh, fw = frames.shape[:3]
    auto = track_mask is None
    if auto:
        track_mask = product_mask(ref_img)
    ref = Reference(ref_img, track_mask)
    parts = shots(frames) if split_shots else [(0, n)]
    if len(parts) > 1:
        log(f"Product Text Restore: {len(parts)} shots (cuts at frames {', '.join(str(a) for a, _ in parts[1:])})")
    Hs, conf = [None] * n, [0.0] * n
    done = [0]
    for s0, s1 in parts:
        corners = start_corners if start_corners.strip() and s0 <= start_frame < s1 else ""
        try:
            _track_shot(frames, ref, s0, s1, product_masks, corners, start_frame, min_confidence, Hs, conf, done,
                        progress, log)
        except LookupError:
            if len(parts) == 1:
                raise RuntimeError("The reference was not found in the clip. Check that the reference shows the same "
                                   "product side, or connect product_masks (e.g. from SAM) or give start_corners "
                                   "(four corners of the print in the first frame: top-left, top-right, "
                                   "bottom-right, bottom-left).")
            log(f"Product Text Restore: frames {s0}-{s1 - 1}: print not found, left as they are")
    trk = _finish(Hs, conf, ref, parts, smooth, min_confidence, (fh, fw), track_mask, log)
    trk["track_mask_auto"] = auto
    return trk


def _track_shot(frames, ref, s0, s1, product_masks, start_corners, start_frame, min_confidence, Hs, conf, done,
                progress, log):
    n = frames.shape[0]
    fh, fw = frames.shape[1:3]
    grays = {}

    def g8(t):
        if t not in grays:
            grays[t] = _u8(_gray(frames[t]))
        return grays[t]

    def search(t):
        if product_masks is None:
            return None
        m = product_masks[min(t, len(product_masks) - 1)]
        return cv2.dilate(_u8(m > 0.5), np.ones((25, 25), np.uint8)) if m.max() > 0.5 else None

    def settle(t, H, deep=False):
        """Best pose near H in frame t: ECC (fast, precise on normal pictures), checked with verify(); on soft
        pictures, where ECC fails or makes it worse, the direct pattern search. Returns (H, fit)."""
        v0 = verify(ref, frames[t], H)
        Hr, c = ecc_refine(ref, frames[t], H, max_dev=0.25)
        v = verify(ref, frames[t], Hr) if c > 0 else -1.0
        if v0 >= v:
            Hr, v = H, v0
        if v < 0.6 or deep:
            Hs_, vs = refine_layout(ref, frames[t], Hr, evals=90 if deep else 40)
            if vs > v:
                Hr, v = Hs_, vs
        return Hr, v

    # 1. anchor: where the print is found best in this shot (or where the user put the corners)
    if start_corners.strip():
        anchor = int(min(max(start_frame, s0), s1 - 1))
        H0, c0 = settle(anchor, _norm(cv2.getPerspectiveTransform(ref.quad, parse_corners(start_corners))), deep=True)
        why = "start_corners"
        if c0 < min_confidence:
            log(f"Product Text Restore: start_corners fit only {c0:.2f}; check the corner order (top-left, top-right, "
                f"bottom-right, bottom-left of the print)")
    else:
        # candidates from several frames (SIFT, else a coarse search over sizes and angles, else the product mask),
        # each settled; the best layout fit wins
        m = s1 - s0
        cand = sorted(set([s0, s1 - 1] + list(range(s0, s1, max(1, m // 8)))))
        best = (-1.0, None, None, "")
        for t in cand:
            for inl, H in detect(ref, g8(t), search(t))[:3]:
                Hr, v = settle(t, H)
                if v > best[0]:
                    best = (v, t, Hr, f"SIFT, {inl} matching points")
            if best[0] >= 0.6:
                break
        if best[0] < min_confidence:
            for t in sorted(set([s0, (s0 + s1) // 2, s1 - 1])):
                for score, H in coarse_search(ref, frames[t], keep=3):
                    if plausible(H, ref, (fh, fw)):
                        Hr, v = settle(t, H, deep=True)
                        if v > best[0]:
                            best = (v, t, Hr, f"coarse search {score:.2f}")
                if best[0] >= 0.6:
                    break
        if best[0] < min_confidence and product_masks is not None:
            areas = [float((product_masks[min(t, len(product_masks) - 1)] > 0.5).sum()) for t in range(s0, s1)]
            t = s0 + int(np.argmax(areas))
            Hm = _from_mask(product_masks[min(t, len(product_masks) - 1)], ref)
            if Hm is not None and plausible(Hm, ref, (fh, fw)):
                Hr, v = settle(t, Hm, deep=True)
                if v > best[0]:
                    best = (v, t, Hr, "product mask")
        if best[1] is None or best[0] < min_confidence:
            raise LookupError("not found")
        c0, anchor, H0, why = best
    log(f"Product Text Restore: frames {s0}-{s1 - 1}: anchor frame {anchor} ({why}), fit {c0:.2f}")

    Hs[anchor], conf[anchor] = H0, c0
    done[0] += 1
    for step in (1, -1):
        H, t = H0, anchor + step
        while s0 <= t < s1:
            prev, cur = g8(t - step), g8(t)
            Hd = lk_delta(prev, cur, _quad_mask(H, ref, (fh, fw)))
            Hp = _norm(Hd @ H) if Hd is not None else H
            if not plausible(Hp, ref, (fh, fw)):
                Hp = H
            Hr, c = settle(t, Hp)
            # a hand moving over the print can drag the flow estimate along: also start from the last position
            if c < 0.6 and np.abs(_project(Hp, ref.quad) - _project(H, ref.quad)).max() > 2.0:
                Hr2, c2 = settle(t, H)
                if c2 > c:
                    Hr, c = Hr2, c2
            # look again with SIFT now and then and whenever the fit drops: following frame by frame can slowly slide
            # into a wrong pose that still fits halfway (a shear keeps horizontal lines of text in place)
            if c < 0.5 or abs(t - anchor) % 10 == 0:
                sm = cv2.dilate(_quad_mask(Hp, ref, (fh, fw), shrink=-0.6), np.ones((31, 31), np.uint8))
                for _, Hn in detect(ref, cur, sm)[:2]:
                    Hn, cn = settle(t, Hn)
                    if cn > c + 0.02:
                        Hr, c = Hn, cn
            if not plausible(Hr, ref, (fh, fw)):
                Hr, c = Hp, 0.0
            Hs[t], conf[t] = Hr, c
            H = Hr if c >= min_confidence else Hp
            done[0] += 1
            if progress:
                progress(done[0], n)
            t += step


def _finish(Hs, conf, ref, parts, smooth, min_confidence, frame_shape, track_mask, log):
    """Smooth the corners over time within each shot (centred, no lag); unsure frames do not pull the others."""
    n = len(Hs)
    quad = ref.quad
    P = np.full((n, 4, 2), np.nan)
    for t in range(n):
        if Hs[t] is not None and conf[t] >= min_confidence:
            P[t] = _project(Hs[t], quad)
    Ps = P.copy()
    if smooth > 0:
        r = max(1, int(math.ceil(3 * smooth)))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / smooth) ** 2)
        valid = np.isfinite(P[:, 0, 0]).astype(np.float64)
        Pz = np.nan_to_num(P)
        for s0, s1 in parts:
            for t in range(s0, s1):
                a, b = max(s0, t - r), min(s1, t + r + 1)
                w = k[a - t + r:b - t + r] * valid[a:b]
                if valid[t] and w.sum() > 0:
                    Ps[t] = (Pz[a:b] * w[:, None, None]).sum(0) / w.sum()
    Hsm = [None] * n
    for t in range(n):
        if np.all(np.isfinite(Ps[t])):
            Hsm[t] = _norm(cv2.getPerspectiveTransform(quad, Ps[t].astype(np.float32)).astype(np.float64))
    good = sum(1 for t in range(n) if Hsm[t] is not None)
    log(f"Product Text Restore: print followed in {good} of {n} frames, mean alignment "
        f"{np.mean([c for c in conf if c > 0]) if any(c > 0 for c in conf) else 0:.2f}")
    return {"H": Hsm, "conf": conf, "quad": quad, "ref_shape": (ref.h, ref.w), "frame_shape": frame_shape,
            "shots": parts, "min_confidence": min_confidence, "track_mask": track_mask}


# ------------------------------------------------------------------------------------------------ putting the print back
def _grad2(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return gx * gx + gy * gy


def softness(gray, region, reblur=1.5):
    """How soft the picture is around the print: Gaussian sigma (px) of its strongest edges. Reblur method: an edge
    of softness s keeps the share s / sqrt(s^2 + r^2) of its gradient energy when blurred once more by r, so sharp
    edges lose much, soft ones little. Measured on the strongest edges only. None if there are too few."""
    sel = region > 0
    if sel.sum() < 200:
        return None
    g0 = _grad2(gray)
    if not (g0[sel] > 1e-6).any():
        return None
    thr = np.percentile(g0[sel], 85)
    m = cv2.dilate(((g0 >= thr) & sel).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    m &= sel
    e0 = float(g0[m].sum())
    e1 = float(_grad2(cv2.GaussianBlur(gray, (0, 0), reblur))[m].sum())
    if e0 <= 1e-9:
        return None
    r = min(max(e1 / e0, 1e-3), 0.995)
    return float(reblur * r / math.sqrt(1 - r * r))


def _surface(img, mask, win):
    """The surface without its letters: a median over `win` pixels removes strokes of either polarity (dark print on
    glass, light print on a dark box); outside the mask the nearest inside colour is used, so the edge stays clean."""
    m = mask > 0.5
    if not m.any():
        return img
    src = img.copy()
    if not m.all():
        # fill outside with the mask's own colours (pushed outwards), not with the background around the product
        dist, idx = cv2.distanceTransformWithLabels(_u8(~m), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(m)
        lab_at = np.zeros(idx.max() + 1, np.int64)
        inside_idx = idx[m]
        lab_at[inside_idx] = np.arange(len(ys))
        nearest = lab_at[idx]
        src = img[ys[nearest], xs[nearest]].reshape(img.shape)
        src[m] = img[m]
    u = _u8(src)
    k = int(min(255, max(3, win | 1)))
    scale = 1.0
    if k > 61:                                     # big windows on a smaller copy (same result for a smooth surface)
        scale = 61.0 / k
        u = cv2.resize(u, (max(1, round(u.shape[1] * scale)), max(1, round(u.shape[0] * scale))),
                       interpolation=cv2.INTER_AREA)
        k = 61
    med = cv2.medianBlur(u, k).astype(np.float32) / 255.0
    med = cv2.GaussianBlur(med, (0, 0), max(1.0, k / 6.0))
    if scale != 1.0:
        med = cv2.resize(med, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return med


def _fill(img, valid, sigma):
    """Smooth surface from the valid pixels only (normalized convolution); holes (where the print is) are filled from
    further away, doubling the radius until everything is covered."""
    v = valid.astype(np.float32)
    out, filled = None, None
    s = sigma
    for _ in range(6):
        den = _blur(v, s)
        est = _blur(img * v[..., None], s) / np.maximum(den, 1e-4)[..., None]
        ok = den > 0.15
        if out is None:
            out, filled = est, ok
        else:
            out[~filled] = est[~filled]
            filled = filled | ok
        if filled.all():
            break
        s *= 2
    return out


def _lab(img):
    return cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2Lab)


def _pyramid(img, mask):
    levels = [(img, mask)]
    while min(levels[-1][0].shape[:2]) > 64:
        i, m = levels[-1]
        size = (max(1, i.shape[1] // 2), max(1, i.shape[0] // 2))
        levels.append((cv2.resize(i, size, interpolation=cv2.INTER_AREA), cv2.resize(m, size, interpolation=cv2.INTER_AREA)))
    return levels


def _fine_fit(wimg, wmsk, fr, inside, size, strength):
    """Video models move edges and lines a little (a box drawn a bit wider, a line a bit lower). A smooth, capped
    optical-flow correction on the blurred layout moves the print there; letters stay rigid (the flow is smoothed
    over 12 % of the print's size). Off by default: on thin frame lines it can bend them."""
    m = inside > 0
    if m.sum() < 64:
        return wimg, wmsk
    s = max(1.0, 0.012 * size)

    def norm(img):
        g = cv2.GaussianBlur(_gray(img), (0, 0), s)
        mu, sd = g[m].mean(), g[m].std() + 1e-6
        return np.clip((g - mu) / sd * 40.0 + 128.0, 0, 255).astype(np.uint8)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(norm(wimg), norm(fr), None)
    sig = max(2.0, 0.12 * size)
    fx = _masked_blur(flow[..., 0], inside, sig)
    fy = _masked_blur(flow[..., 1], inside, sig)
    mag = np.sqrt(fx * fx + fy * fy)
    k = np.minimum(1.0, 0.03 * size / (mag + 1e-6)) * strength
    h, w = inside.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = (gx - fx * k).astype(np.float32), (gy - fy * k).astype(np.float32)
    return (cv2.remap(wimg, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
            cv2.remap(wmsk, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))


def render(frames, ref_img, trk, restore_mask=None, occluders=None, strength=1.0, lighting="light", print_size=0.05,
           margin=0.0, soften=1.0, fine_fit=0.0, area="print only", edge_margin=2.0, feather=2.0, occlusion="auto",
           occlusion_threshold=20.0, progress=None, log=print):
    """Put the reference print onto the clip's own surface. Returns (frames, alpha masks, occlusion masks).
    print_size: strokes up to this fraction of the print's size count as print (the median window).
    margin: + enlarges, - shrinks the area by this fraction of the print's size; 0 = automatic: an automatic product
    mask is pulled in by 7 % (the clip keeps its own product edges, frame lines, corners and a lid seen from above;
    models keep those, it is the small print that melts), a given mask is enlarged by 3 % (cleans up melted letters
    just outside the reference print).
    soften: the print is made as soft as the clip around it (1 = exactly, 0 = leave it sharp).
    fine_fit: smooth non-rigid correction towards the clip's layout (0 = off)."""
    n, fh, fw = frames.shape[:3]
    auto = restore_mask is None and trk.get("track_mask_auto", False)
    if restore_mask is None:
        restore_mask = trk["track_mask"]
    if margin == 0:
        margin = -0.07 if auto else 0.03
    if margin != 0:
        g = max(1, round(abs(margin) * math.sqrt(float(restore_mask.sum()))))
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))
        restore_mask = (cv2.dilate if margin > 0 else cv2.erode)(restore_mask.astype(np.float32), kern)
        restore_mask = np.minimum(restore_mask, 1.0)
    light_blur = print_size
    ref = np.ascontiguousarray(ref_img, np.float32)
    pyr = _pyramid(ref, restore_mask.astype(np.float32))
    region_quad = _bbox_quad(restore_mask)
    ss = 2                                         # render at twice the size, then shrink: no moire on small letters
    out = np.empty_like(frames)
    alphas = np.zeros((n, fh, fw), np.float32)
    occ_full = np.zeros((n, fh, fw), np.uint8)
    parts = [None] * n
    conf = np.array([c if trk["H"][t] is not None else 0.0 for t, c in enumerate(trk["conf"])], np.float64)
    mc = trk["min_confidence"]
    # confidence ramp, smoothed over +-2 frames so the print fades instead of popping; never on an unsure frame
    ramp = np.clip((conf - mc) / 0.08, 0, 1)
    ramp = np.convolve(np.pad(ramp, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    ramp[conf < mc] = 0.0

    def roi_of(t):
        H = trk["H"][t]
        q = _project(H, region_quad)
        size = math.sqrt(max(cv2.contourArea(q.astype(np.float32)), 1.0))
        pad = int(6 + 3 * feather + edge_margin)
        x0, y0 = np.floor(q.min(0)).astype(int) - pad
        x1, y1 = np.ceil(q.max(0)).astype(int) + pad
        return size, max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)

    # how soft the clip is around the print (its strongest edges outside the print), smoothed over +-4 frames
    soft = np.full(n, np.nan)
    if soften > 0:
        lowest = pyr[-1][1]
        for t in range(n):
            if trk["H"][t] is None or ramp[t] <= 0:
                continue
            size, x0, y0, x1, y1 = roi_of(t)
            e = round(0.12 * size)                  # look a bit further around the print than the paste area
            x0, y0, x1, y1 = max(0, x0 - e), max(0, y0 - e), min(fw, x1 + e), min(fh, y1 + e)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            kk = len(pyr) - 1
            D = np.diag([2.0 ** kk, 2.0 ** kk, 1.0])
            Tm = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
            pm = cv2.warpPerspective(lowest, Tm @ trk["H"][t] @ D, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
            d = max(3, round(0.04 * size))
            ring = cv2.dilate((pm > 0.5).astype(np.uint8), np.ones((2 * d + 1, 2 * d + 1), np.uint8)) == 0
            # a wider window than the ROI pad: take the frame around it too
            soft[t] = softness(_gray(frames[t, y0:y1, x0:x1]), ring.astype(np.uint8)) or np.nan
        for s0, s1 in trk.get("shots", [(0, n)]):
            v = soft[s0:s1].copy()
            for t in range(s0, s1):
                w = soft[max(s0, t - 4):min(s1, t + 5)]
                w = w[np.isfinite(w)]
                v[t - s0] = np.median(w) if len(w) else np.nan
            soft[s0:s1] = v
        ok = np.isfinite(soft)
        if ok.any():
            log(f"Product Text Restore: softness of the clip around the print {np.nanmin(soft):.1f}-"
                f"{np.nanmax(soft):.1f} px (median {np.nanmedian(soft):.1f})")

    # The reference side once, in the reference (stable over time; per frame it is only warped along): where the
    # print is (pixels that clearly differ from the reference's wide surroundings), blocks of small text closed into
    # solid areas, the reference's surface without the print, and how much print each pixel holds.
    size_ref = math.sqrt(max(float(restore_mask.sum()), 1.0))
    scw = min(1.0, 700.0 / size_ref)
    wsz = (max(8, round(ref.shape[1] * scw)), max(8, round(ref.shape[0] * scw)))
    refw = cv2.resize(ref, wsz, interpolation=cv2.INTER_AREA)
    mw = (cv2.resize(restore_mask.astype(np.float32), wsz, interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
    szw = size_ref * scw
    wide = _surface(refw, mw, max(5, int(3 * light_blur * szw) | 1))
    dif0 = np.linalg.norm(_lab(refw) - _lab(wide), axis=2)
    p95 = float(np.percentile(dif0[mw > 0], 95)) if (mw > 0).any() else 30.0
    # threshold from the reference's own contrast (a soft reference has faint small print)
    prt_w = ((dif0 > float(np.clip(0.3 * p95, 5.0, 10.0))) & (mw > 0)).astype(np.uint8)
    # one polarity: ink on glass is darker than its surface; a highlight in the reference's glass is lighter and is
    # not print (unless strongly coloured, like a blue line). Light print on a dark box: the other way round.
    lab_w, lab_s = _lab(refw), _lab(wide)
    dl = lab_w[..., 0] - lab_s[..., 0]
    chroma = np.linalg.norm(lab_w[..., 1:] - lab_s[..., 1:], axis=2)
    strong = (dif0 > 0.6 * p95) & (mw > 0)
    if strong.sum() > 50:
        light_share = float((dl[strong] > 0).mean())
        if light_share < 0.25:
            prt_w &= ((dl < 0) | (chroma > 32)).astype(np.uint8)
        elif light_share > 0.75:
            prt_w &= ((dl > 0) | (chroma > 32)).astype(np.uint8)
    clw = max(3, round(0.025 * szw)) | 1
    block_w = cv2.morphologyEx(prt_w, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (clw, clw)))
    sr_w = _fill(refw, (mw > 0) & (cv2.dilate(block_w, np.ones((3, 3), np.uint8)) == 0), max(2.0, light_blur * szw * 0.5))
    dist_w = np.linalg.norm(_lab(refw) - _lab(sr_w), axis=2)
    typ = float(np.percentile(dist_w[prt_w > 0], 60)) if prt_w.any() else 30.0
    cover_w = np.clip(dist_w / max(typ, 8.0), 0.0, 1.0)
    maps_a = np.ascontiguousarray(sr_w, np.float32)
    maps_b = np.ascontiguousarray(np.dstack([cover_w, block_w, prt_w]), np.float32)
    S_w_inv = np.linalg.inv(np.diag([scw, scw, 1.0]))
    lum = np.float32([0.299, 0.587, 0.114])
    light_print = bool(prt_w.any() and np.median((refw @ lum)[prt_w > 0]) > np.median((sr_w @ lum)[prt_w > 0]) + 0.05)

    k_state = [None, None]                         # print brightness, smoothed within a shot
    for t in range(n):
        H = trk["H"][t]
        if H is None or ramp[t] <= 0:
            continue
        size, x0, y0, x1, y1 = roi_of(t)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        rw, rh = x1 - x0, y1 - y0
        T = np.array([[ss, 0, -x0 * ss], [0, ss, -y0 * ss], [0, 0, 1]], np.float64)
        Hroi = T @ H                                # reference -> supersampled region of interest
        scale = ss * size / math.sqrt(max(float(restore_mask.sum()), 1.0))
        k = int(min(len(pyr) - 1, max(0, math.floor(math.log2(1.0 / max(scale, 1e-6))))))
        lvl_img, lvl_msk = pyr[k]
        D = np.diag([2.0 ** k, 2.0 ** k, 1.0])
        M = Hroi @ D
        wimg = cv2.warpPerspective(lvl_img, M, (rw * ss, rh * ss), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wmsk = cv2.warpPerspective(lvl_msk, M, (rw * ss, rh * ss), flags=cv2.INTER_LINEAR, borderValue=0)
        wimg = cv2.resize(wimg, (rw, rh), interpolation=cv2.INTER_AREA)
        wmsk = cv2.resize(wmsk, (rw, rh), interpolation=cv2.INTER_AREA)
        fr = frames[t, y0:y1, x0:x1]
        inside = (wmsk > 0.5).astype(np.float32)
        if inside.sum() < 16:
            continue
        # the reference-side maps, warped like the print
        Mw = Hroi @ S_w_inv
        sr = cv2.resize(cv2.warpPerspective(maps_a, Mw, (rw * ss, rh * ss), flags=cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_REPLICATE), (rw, rh), interpolation=cv2.INTER_AREA)
        mb = cv2.resize(cv2.warpPerspective(maps_b, Mw, (rw * ss, rh * ss), flags=cv2.INTER_LINEAR, borderValue=0),
                        (rw, rh), interpolation=cv2.INTER_AREA)
        cover, block, prt = mb[..., 0], (mb[..., 1] > 0.5).astype(np.uint8), (mb[..., 2] > 0.5).astype(np.uint8)
        if soften > 0 and np.isfinite(soft[t]):
            own = softness(_gray(wimg), (inside > 0).astype(np.uint8)) or 0.7
            extra = soften * math.sqrt(max(soft[t] ** 2 - own ** 2, 0.0))
            if extra > 0.3:                         # the print and its coverage equally soft
                wimg = cv2.GaussianBlur(wimg, (0, 0), extra)
                cover = cv2.GaussianBlur(cover, (0, 0), extra)
        if fine_fit > 0:
            wimg, wmsk = _fine_fit(wimg, wmsk, fr, inside, size, fine_fit)
            inside = (wmsk > 0.5).astype(np.float32)
            if inside.sum() < 16:
                continue
        cover = cover[..., None]
        # Only the print moves over: the clip keeps its own surface (colour, light, glass, blur) and only its melted
        # letters are swapped. The clip's surface = the picture without the print, filled in from the pixels around
        # it, the print area generously enlarged (melted or slightly shifted letters are left out too). Twice: the
        # second time also without what turned out to be in front (a hand), so it does not tint the surface.
        so = max(1.5, 0.015 * size)
        occ = np.zeros((rh, rw), np.uint8)
        dd = max(2, round(0.02 * size))
        ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dd + 1, 2 * dd + 1))
        hole = cv2.dilate(block, ell)
        sig_s = max(2.0, light_blur * size * 0.5)
        k_raw = 1.0
        if light_print and prt.any():               # light print on a darker surface
            near = (hole > 0) & (inside > 0)
            if near.any():
                pf, pw = np.percentile((fr @ lum)[near], 97), np.percentile((wimg @ lum)[prt > 0], 97)
                k_raw = float(np.clip(pf / max(pw, 0.05), 0.6, 1.4))
        shot_t = next((i for i, (a_, b_) in enumerate(trk.get("shots", [(0, n)])) if a_ <= t < b_), 0)
        if k_state[0] is None or k_state[1] != shot_t:
            k_now = k_raw
        else:
            k_now = 0.85 * k_state[0] + 0.15 * k_raw
        k_state[0], k_state[1] = k_now, shot_t
        use = inside
        for rnd in range(2 if occlusion == "auto" else 1):
            sf = _fill(fr, (use > 0) & (hole == 0), sig_s)
            if lighting == "add":                   # the difference to the reference surface, on the clip's surface
                relit = sf + (wimg - sr)
            else:
                # the print in its own colours, the rest the clip's surface (models often draw the surface in a
                # different shade, which says nothing about the light). The print's brightness follows the clip's
                # own (melted) print: for light print its brightest values against the reference's, smoothed over
                # the frames of the shot; dark ink stays as it is.
                # unmixing: a reference pixel is cover x ink + (1 - cover) x its surface; that surface share is
                # swapped for the clip's (no pink of a hand behind the reference's glass on the clip's bottle)
                relit = (wimg - (1 - cover) * sr) * k_now + (1 - cover) * sf
            relit = np.clip(relit, 0, 1)
            if occlusion != "auto":
                break
            # in front of the print (a hand): where the clip differs a lot from the relit print (coarse, letters
            # average out). It has to start on the free surface: inside the print a differently drawn or melted
            # graphic differs just as much and is exactly what gets replaced. From there it grows into the print as
            # far as the clip keeps differing (a finger lying across letters).
            a = cv2.cvtColor(_masked_blur(fr, inside, so).astype(np.float32), cv2.COLOR_RGB2Lab)
            b = cv2.cvtColor(_masked_blur(relit, inside, so).astype(np.float32), cv2.COLOR_RGB2Lab)
            de = np.linalg.norm(a - b, axis=2)
            raw = ((de > occlusion_threshold) & (inside > 0)).astype(np.uint8)
            weak = ((de > 0.5 * occlusion_threshold) & (inside > 0)).astype(np.uint8)   # skin over light letters
            seed = cv2.morphologyEx(raw * (hole == 0), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if seed.any():                          # a hand is big; melted smears next to the print are small
                n_s, lab_s, st_s, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
                big = [k for k in range(1, n_s) if st_s[k, cv2.CC_STAT_AREA] >= (0.06 * size) ** 2]
                seed = np.isin(lab_s, big).astype(np.uint8) if big else np.zeros_like(seed)
            occ = np.zeros_like(raw)
            if seed.any():
                n_lab, lab_weak = cv2.connectedComponents(weak, connectivity=8)
                keep = np.unique(lab_weak[seed > 0])
                occ = np.isin(lab_weak, keep[keep > 0]).astype(np.uint8)
            d = max(1, round(0.01 * size))
            occ = cv2.dilate(occ, np.ones((2 * d + 1, 2 * d + 1), np.uint8))
            if rnd == 0:
                use = inside * (1 - cv2.dilate(occ, np.ones((2 * d + 1, 2 * d + 1), np.uint8)))
                if use.sum() < 0.3 * inside.sum():
                    break
        if occlusion == "auto" and occ.sum() > 0.6 * inside.sum():   # mostly "covered": rather a bad fit than a hand
            ramp[t] = 0.0
            continue
        occ_full[t, y0:y1, x0:x1] = occ
        if area == "print only":
            # only where the reference has print (plus a margin for the melted strokes around it): elsewhere the clip
            # stays exactly as it is, so the edge of the area cannot cut through the clip's own lines and shimmer.
            # Within the outer 3 % of the area nothing is replaced: frame lines along the edge stay as the clip drew
            # them (a reference line next to the clip's own, a little apart, reads as a second, reddish line).
            pm = cv2.dilate(block.astype(np.float32) * (wmsk > 0.95), ell)
            pm = cv2.GaussianBlur(pm, (0, 0), max(1.0, dd / 2.0))
            dist = cv2.distanceTransform((wmsk > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
            band = np.clip(dist / max(1.0, 0.03 * size), 0.0, 1.0)
            wmsk = wmsk * pm * band
        parts[t] = (x0, y0, x1, y1, relit.astype(np.float16), wmsk.astype(np.float16))
        if progress:
            progress(t + 1, 2 * n)

    for t in range(n):
        frame = frames[t].copy()
        p = parts[t]
        if p is not None and ramp[t] > 0:
            x0, y0, x1, y1, relit, wmsk = p
            relit, wmsk = relit.astype(np.float32), wmsk.astype(np.float32)
            a = wmsk.copy()
            if edge_margin > 0:
                e = max(1, round(edge_margin))
                a = cv2.erode(a, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
            if feather > 0:
                a = cv2.GaussianBlur(a, (0, 0), feather)
            occ = occ_full[max(0, t - 1):t + 2, y0:y1, x0:x1].max(0).astype(np.float32)   # +-1 frame: no flicker
            if occluders is not None:
                om = occluders[min(t, len(occluders) - 1), y0:y1, x0:x1]
                occ = np.maximum(occ, (om > 0.5).astype(np.float32))
            if occ.any():
                occ = cv2.GaussianBlur(occ, (0, 0), max(1.0, feather))
                a = a * (1.0 - np.clip(occ * 1.5, 0, 1))
            a = np.clip(a * strength * ramp[t], 0, 1)
            frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1 - a[..., None]) + relit * a[..., None]
            alphas[t, y0:y1, x0:x1] = a
        out[t] = frame
        if progress:
            progress(n + t + 1, 2 * n)
    used = int(sum(1 for t in range(n) if parts[t] is not None and ramp[t] > 0))
    log(f"Product Text Restore: print restored in {used} of {n} frames")
    return out, alphas, occ_full


# ------------------------------------------------------------------------------------------------ pictures to check
def draw_track_frame(frame, trk, t):
    """The followed outline on one frame: green = sure, orange = unsure, nothing = lost."""
    img = _u8(frame).copy()
    H, c = trk["H"][t], trk["conf"][t]
    if H is not None:
        q = np.round(_project(H, trk["quad"])).astype(np.int32)
        col = (40, 220, 60) if c >= trk["min_confidence"] + 0.05 else (255, 160, 0)
        cv2.polylines(img, [q.reshape(-1, 1, 2)], True, col, 2, cv2.LINE_AA)
    cv2.putText(img, f"{t}  fit {c:.2f}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img.astype(np.float32) / 255.0


def draw_track(frames, trk):
    return np.stack([draw_track_frame(frames[t], trk, t) for t in range(len(frames))])


def draw_restore_frame(frame, alpha, occ):
    """Where the print went (green tint) and what was left alone as being in front of it (red tint)."""
    a = alpha[..., None]
    g = a * np.float32([0.0, 0.35, 0.0])
    r = (occ[..., None] > 0) * np.float32([0.45, 0.0, 0.0])
    return np.clip(frame * (1 - 0.35 * a) + g + r * (a < 0.5), 0, 1)


def draw_restore(frames, alphas, occ):
    return np.stack([draw_restore_frame(frames[t], alphas[t], occ[t]) for t in range(len(frames))])
