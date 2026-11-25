"""Perception for align_blocks from the policy-visible observation only."""

import cv2
import numpy as np

from . import geom



class DepthAudit:
    """Shape/dtype/unit/validity record of the depth channel, for the report."""

    def __init__(self):
        self.records = []

    def add(self, depth, where="cam_head", step=0):
        if depth is None:
            self.records.append({"where": where, "step": int(step), "present": False})
            return {"present": False}
        d = np.asarray(depth)
        rec = {
            "where": where,
            "step": int(step),
            "present": True,
            "shape": list(d.shape),
            "dtype": str(d.dtype),
            "finite_frac": float(np.isfinite(d).mean()) if d.size else 0.0,
        }
        if d.dtype.kind in "fiu" and d.size:
            fin = d[np.isfinite(d)]
            if fin.size:
                rec.update(
                    {
                        "pos_frac": float((fin > 0).mean()),
                        "min": float(fin.min()),
                        "median": float(np.median(fin)),
                        "max": float(fin.max()),
                        "unit_guess": "m" if 0.05 <= float(np.median(fin[fin > 0])) <= 20.0 else "unknown",
                    }
                )
        self.records.append(rec)
        return rec

    def summary(self):
        if not self.records:
            return {"present": False}
        last = self.records[-1]
        return {
            "present": bool(last.get("present")),
            "shape": last.get("shape"),
            "dtype": last.get("dtype"),
            "unit_guess": last.get("unit_guess"),
            "finite_frac": last.get("finite_frac"),
            "n_records": len(self.records),
        }


class TablePlane:
    """Dominant plane of the head depth image, as ``1/d = a*u + b*v + c``."""

    def __init__(self, coef=None, inlier_frac=0.0, resid_thresh=0.0, shape=None):
        self.coef = coef
        self.inlier_frac = float(inlier_frac)
        self.resid_thresh = float(resid_thresh)
        self.shape = shape

    @property
    def ok(self):
        return self.coef is not None

    def predict_inv_depth(self, uv):
        uv = np.asarray(uv, dtype=np.float64)
        a, b, c = self.coef
        return a * uv[..., 0] + b * uv[..., 1] + c

    def residual(self, depth):
        """``1/d - plane``: positive where the surface stands above the table."""
        if not self.ok:
            return None
        d = np.asarray(depth, dtype=np.float64)
        h, w = d.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        with np.errstate(divide="ignore", invalid="ignore"):
            resid = 1.0 / d - (self.coef[0] * u + self.coef[1] * v + self.coef[2])
        resid[~np.isfinite(resid)] = 0.0
        return resid

    def protrusion(self, depth, thresh=None):
        """Boolean mask of surfaces closer to the camera than the table plane."""
        if not self.ok:
            return None
        r = self.residual(depth)
        if r is None:
            return None
        return r > (self.resid_thresh if thresh is None else float(thresh))

    @classmethod
    def fit(cls, depth, stride=6, iters=300, tol=0.006, seed=0):
        """RANSAC fit of ``1/d`` on the sampled pixels of a depth frame."""
        d = np.asarray(depth, dtype=np.float64) if depth is not None else None
        if d is None or d.ndim != 2:
            return cls()
        h, w = d.shape
        vv, uu = np.mgrid[0:h:stride, 0:w:stride]
        dd = d[0:h:stride, 0:w:stride]
        good = np.isfinite(dd) & (dd > 0.05) & (dd < 20.0)
        if int(good.sum()) < 60:
            return cls(shape=(h, w))
        u = uu[good].astype(np.float64)
        v = vv[good].astype(np.float64)
        inv = 1.0 / dd[good]
        A = np.stack([u, v, np.ones_like(u)], axis=1)
        rng = np.random.default_rng(seed)
        best, best_n = None, 0
        n = len(inv)
        for _ in range(int(iters)):
            idx = rng.choice(n, size=3, replace=False)
            Am = A[idx]
            if abs(np.linalg.det(Am)) < 1e-12:
                continue
            coef, *_ = np.linalg.lstsq(Am, inv[idx], rcond=None)
            cnt = int((np.abs(A @ coef - inv) < tol).sum())
            if cnt > best_n:
                best, best_n = coef, cnt
        if best is None:
            return cls(shape=(h, w))
        inl = np.abs(A @ best - inv) < tol
        if int(inl.sum()) >= 3:
            coef, *_ = np.linalg.lstsq(A[inl], inv[inl], rcond=None)
        else:
            coef = best
        return cls(coef=coef, inlier_frac=best_n / float(n), resid_thresh=tol, shape=(h, w))


def table_region_from_plane(plane, depth, tol_scale=1.5, grow=31):
    """Image region covered by the fitted tabletop plane (inliers, dilated).

    Background structures behind the table (wall, window, floor) are not on the
    tabletop plane, so they are excluded from this region even when they are
    long, light and straight.
    """
    if plane is None or not plane.ok or depth is None:
        return None
    r = plane.residual(depth)
    if r is None:
        return None
    inl = (np.abs(r) <= tol_scale * max(plane.resid_thresh, 1e-4)).astype(np.uint8)
    inl = cv2.morphologyEx(inl, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    inl = cv2.morphologyEx(inl, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    comp = _largest_component(inl > 0, 1)
    if comp is None:
        return None
    return cv2.dilate(comp.astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0




def _hsv(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]).astype(np.uint8), cv2.COLOR_RGB2HSV)


def _largest_component(mask, min_area=1):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < min_area:
        return None
    return lab == i


def table_mask_rgb(rgb, min_frac=0.08):
    """Fallback table mask from RGB when depth is unavailable.

    The tabletop is the largest smooth low-saturation, mid-brightness region.
    Only used to (a) report an RGB-only batch and (b) mask obviously non-scene
    pixels; cube detection still needs depth.
    """
    hsv = _hsv(rgb)
    s, v = hsv[..., 1], hsv[..., 2]
    h, w = rgb.shape[:2]
    cand = (s <= 90) & (v >= 35) & (v <= 235)
    cand[: int(h * 0.10), :] = False
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    return _largest_component(cand, int(min_frac * h * w))


class ColourModel:
    """Appearance of the blocks, learned online from the episode's first clean frame.

    At the first observation the arms are at home, so the compact protrusions
    that agree in size are the blocks; their pixels give a hue/saturation
    histogram.  Later frames keep only protruding pixels with that appearance,
    which separates the blocks from an arm reaching over the table.  Nothing
    about the block colour is assumed in advance.
    """

    def __init__(self, hist=None, n_px=0):
        self.hist = hist
        self.n_px = int(n_px)

    @property
    def ok(self):
        return self.hist is not None and self.n_px >= 50

    @classmethod
    def learn(cls, rgb, masks):
        hsv = _hsv(rgb)
        sel = np.zeros(rgb.shape[:2], bool)
        for m in masks:
            sel |= np.asarray(m, bool)
        sel = cv2.erode(sel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        n = int(sel.sum())
        if n < 50:
            return cls()
        hist = cv2.calcHist([hsv], [0, 1], sel.astype(np.uint8), [30, 16], [0, 180, 0, 256])
        hist = hist / max(float(hist.sum()), 1.0)
        return cls(hist=hist, n_px=n)

    def likelihood(self, rgb):
        if not self.ok:
            return None
        hsv = _hsv(rgb)
        h = (hsv[..., 0].astype(np.int32) * 30) // 180
        sat = (hsv[..., 1].astype(np.int32) * 16) // 256
        return self.hist[np.clip(h, 0, 29), np.clip(sat, 0, 15)]

    def mask(self, rgb, frac=0.02):
        lk = self.likelihood(rgb)
        if lk is None:
            return None
        m = lk >= frac
        return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0


def protruding_blobs(plane, depth, mask_extra=None, min_area=90, max_area_frac=0.06, growth=4, thresh=None):
    """Compact blobs standing on the table (from the depth plane residual)."""
    if plane is None or not plane.ok:
        return []
    prot = plane.protrusion(depth, thresh=thresh)
    if prot is None:
        return []
    h, w = prot.shape
    obj = prot.astype(np.uint8)
    obj[: int(h * 0.06), :] = 0
    if mask_extra is not None and mask_extra.shape == (h, w):
        obj[~mask_extra.astype(bool)] = 0
    obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(obj, connectivity=8)
    blobs = []
    for i in range(1, n):
        if float(st[i, cv2.CC_STAT_AREA]) < min_area:
            continue
        b = _blob_from_mask((lab == i).astype(np.uint8), growth, min_area, max_area_frac * h * w, w, h)
        if b is not None:
            blobs.append(b)
    blobs.sort(key=lambda b: -b["area"])
    return blobs


def rect_ratio(blob):
    """Long/short side of the blob's minimum-area rectangle in the image."""
    poly = blob["poly"]
    if len(poly) < 3:
        return 1.0
    (_, _), (rw, rh), _ = cv2.minAreaRect(poly.astype(np.float32))
    return max(rw, rh) / max(1.0, min(rw, rh))


def split_along_axis(blob, k, min_area=4):
    """Cut a merged silhouette of ``k`` equal blocks into ``k`` equal-pixel slices.

    Blocks standing side by side in a row touch in the image; their union is
    elongated along the row, and equal blocks contribute equal pixel counts, so
    slicing along the long axis at the pixel-count quantiles separates them.
    """
    raw = blob["raw"]
    ys, xs = np.nonzero(raw)
    if xs.size < k * min_area:
        return [blob]
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    _, d = geom.line_through(pts)
    proj = (pts - pts.mean(axis=0)) @ d
    cuts = np.quantile(proj, np.linspace(0, 1, k + 1)[1:-1])
    label = np.searchsorted(cuts, proj)
    h, w = raw.shape
    parts = []
    for j in range(k):
        m = np.zeros((h, w), np.uint8)
        sel = label == j
        m[ys[sel], xs[sel]] = 1
        b = _blob_from_mask(m, blob["growth"], min_area, float("inf"), w, h)
        if b is not None:
            b["split_from"] = k
            parts.append(b)
    return parts if len(parts) == k else [blob]


def split_merged(blobs, n=3):
    """Split blobs that look like several touching blocks (for the row-formed case).

    Callers must pass block-coloured blobs only: an arm reaching over the table
    is also elongated, and slicing it would invent blocks.
    """
    singles = [b for b in blobs if rect_ratio(b) < 1.45 and b["convexity"] >= 0.8]
    ref = float(np.median([b["area"] for b in singles])) if singles else None
    out = []
    for b in blobs:
        r = rect_ratio(b)
        k = 1
        if r >= 1.5:
            k = int(round(b["area"] / ref)) if ref else int(round(r))
            k = max(1, min(k, n))
        out.extend(split_along_axis(b, k) if k > 1 else [b])
    out.sort(key=lambda b: -b["area"])
    return out


def _blob_from_mask(comp, growth, min_area, max_area, w, h):
    ys, xs = np.nonzero(comp)
    if xs.size == 0:
        return None
    x, y = int(xs.min()), int(ys.min())
    bw, bh = int(xs.max() - x + 1), int(ys.max() - y + 1)
    area = float(xs.size)
    if area < min_area or area > max_area:
        return None
    if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
        return None
    fill = area / max(1.0, bw * bh)
    if fill < 0.35:
        return None
    mask = cv2.dilate(comp.astype(np.uint8), np.ones((growth, growth), np.uint8)) > 0
    poly = geom.mask_polygon(mask)
    return {
        "mask": mask,
        "raw": comp.astype(bool),
        "growth": growth,
        "area": area,
        "bbox": (x, y, bw, bh),
        "fill": fill,
        "centroid": np.array([xs.mean(), ys.mean()]),
        "poly": poly,
        "convexity": geom.convexity(poly),
    }


def select_cubes(blobs, n=3, size_ratio=(0.55, 1.8), aspect_max=2.0):
    """The ``n`` near-equal-sized compact blobs (the task's cubes).

    Touching blocks merge into one silhouette; when the plain selection fails,
    merged silhouettes are split and the selection is retried.
    """
    got = _select(blobs, n, size_ratio, aspect_max)
    if got or len(blobs) == 0:
        return got
    return _select(split_merged(blobs, n), n, size_ratio, aspect_max)


def _select(blobs, n, size_ratio, aspect_max):
    cand = []
    for b in blobs:
        x, y, bw, bh = b["bbox"]
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > aspect_max or b["convexity"] < 0.75:
            continue
        cand.append(b)
    if len(cand) < n:
        return []
    best, best_score = None, -1e9
    for i, ref_b in enumerate(cand):
        ref = ref_b["area"]
        group = [b for b in cand if size_ratio[0] * ref <= b["area"] <= size_ratio[1] * ref]
        if len(group) < n:
            continue
        group = sorted(group, key=lambda b: -b["area"])[:n]
        areas = np.array([b["area"] for b in group], dtype=float)
        score = float(areas.mean()) * float(np.exp(-areas.std() / max(areas.mean(), 1e-6)))
        if score > best_score:
            best, best_score = group, score
    if best is None:
        return []
    return sorted(best, key=lambda b: float(b["centroid"][0]))


def opposite_corners(mask, growth_px=0):
    """Extent of a blob measured in the image, for logging only."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
