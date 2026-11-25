"""Head-camera RGB-D perception for play_tic_tac_toe.

Inputs are the formal head RGB and depth (distance to the image plane, metres)
and the calibration map ``M`` the policy fits online (see ``geom``).  Nothing
here knows camera parameters, the table height, the board or piece sizes or
their positions: the table is the dominant flat surface, the board is the
largest low plateau standing on it, pieces are small bumps on the table or
the board.  All metric quantities are in the calibrated end-effector space of
one arm (the end-effector position that puts that arm's fingertip on the
surface point), so a target read here is directly an action target.
"""

import math

import cv2
import numpy as np

from . import geom as G



def toggle_blobs(img_a, img_b, depth_a=None, depth_b=None, thr=40, dthr=0.008, min_area=12):
    """Pixels that changed between two frames, grouped into blobs (largest first)."""
    d = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16)).max(axis=2) > thr
    if depth_a is not None and depth_b is not None:
        dd = np.abs(np.nan_to_num(depth_a) - np.nan_to_num(depth_b)) > dthr
        d = d | dd
    raw = d
    d = (cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0) & raw
    dil = cv2.dilate(d.astype(np.uint8), np.ones((11, 11), np.uint8))
    n, lab, _, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    blobs = []
    for i in range(1, n):
        sel = d & (lab == i)
        area = int(sel.sum())
        if area < min_area:
            continue
        vs, us = np.nonzero(sel)
        pix = np.stack([us, vs], axis=1).astype(np.float64)
        blobs.append({"area": area, "pix": pix, "centroid": pix.mean(axis=0), "mask": sel})
    blobs.sort(key=lambda b: -b["area"])
    return blobs


def blob_tip(pix, vdir, frac=0.12):
    """Mean of the blob pixels furthest along ``vdir`` (the image direction of 'down')."""
    vdir = np.asarray(vdir, np.float64)
    vdir = vdir / max(np.linalg.norm(vdir), 1e-9)
    proj = pix @ vdir
    thr = np.quantile(proj, 1.0 - frac)
    return pix[proj >= thr].mean(axis=0)


def jaw_tip(pix, vdir, frac=0.12, gap_px=6.0):
    """Jaw-centre fingertip pixel: midpoint of the two fingertip clusters at the far end along ``vdir``.

    The pixels that change when a jaw opens are both fingers; their lowest
    parts (along the image direction of 'down') split into two clusters across
    ``vdir``.  Returns ``(px, n_clusters)``; with one visible finger the single
    cluster is returned and flagged.
    """
    vdir = np.asarray(vdir, np.float64)
    vdir = vdir / max(np.linalg.norm(vdir), 1e-9)
    perp = np.array([-vdir[1], vdir[0]])
    proj = pix @ vdir
    end = pix[proj >= np.quantile(proj, 1.0 - frac)]
    if len(end) < 4:
        return end.mean(axis=0), 1
    a = np.sort(end @ perp)
    gaps = np.diff(a)
    k = int(np.argmax(gaps))
    if gaps[k] < gap_px:
        return end.mean(axis=0), 1
    cut = 0.5 * (a[k] + a[k + 1])
    side = end @ perp
    left, right = end[side < cut], end[side >= cut]
    if min(len(left), len(right)) < 0.15 * len(end):
        big = left if len(left) > len(right) else right
        return big.mean(axis=0), 1
    tips = []
    for c in (left, right):
        pc = c @ vdir
        tips.append(c[pc >= np.quantile(pc, 0.5)].mean(axis=0))
    return 0.5 * (tips[0] + tips[1]), 2


def vanishing_point(p0, seg, max_dist_px=10.0, min_len=8.0):
    """Least-squares common point of the image lines ``p0 + t seg`` (the image of 'down').

    Vertical world lines (an end-effector moved straight down) converge in the
    image; with a camera looking down steeply the point lies inside or near the
    frame, so 'down' differs strongly across the image.  A line whose distance
    from the fitted point exceeds ``max_dist_px`` is dropped once (a distance,
    not an angle: short lines near the point have large angular noise but
    constrain it well).  Returns ``(vp, kept)``; ``vp`` is None when the lines
    are too few or too parallel.  If dropping makes the set degenerate, the
    fit on all lines is kept.
    """
    p0 = np.asarray(p0, np.float64).reshape(-1, 2)
    seg = np.asarray(seg, np.float64).reshape(-1, 2)
    L = np.linalg.norm(seg, axis=1)

    def fit(keep):
        if keep.sum() < 3:
            return None
        u = seg[keep] / L[keep, None]
        n = np.stack([-u[:, 1], u[:, 0]], 1)
        w = L[keep] / L[keep].mean()
        A = n * w[:, None]
        if np.linalg.eigvalsh(A.T @ A / len(A))[0] < 0.02:
            return None
        return np.linalg.solve(A.T @ A, A.T @ ((n * p0[keep]).sum(1) * w))

    keep = L >= min_len
    vp = fit(keep)
    if vp is None:
        return None, keep
    u = seg / np.maximum(L[:, None], 1e-9)
    dist = np.abs((vp - p0) @ np.array([[0.0, 1.0], [-1.0, 0.0]]) * u).sum(1)
    bad = keep & (dist > max_dist_px)
    if bad.any():
        vp2 = fit(keep & ~bad)
        if vp2 is not None:
            return vp2, keep & ~bad
    return vp, keep


def down_dir(px, vp, fallback, min_dist=20.0):
    """Image direction of 'down' at ``px``: towards the vanishing point when known, else ``fallback``."""
    if vp is not None:
        v = np.asarray(vp, np.float64) - np.asarray(px, np.float64)
        n = float(np.linalg.norm(v))
        if n >= min_dist:
            return v / n
    f = np.asarray(fallback, np.float64)
    return f / max(np.linalg.norm(f), 1e-9)


def tip_depth(px, mask, depth_a, depth_b, win=4):
    """Nearest surface depth of the changed pixels around ``px`` in either frame (the finger)."""
    h, w = mask.shape
    u, v = int(round(px[0])), int(round(px[1]))
    u0, u1 = max(u - win, 0), min(u + win + 1, w)
    v0, v1 = max(v - win, 0), min(v + win + 1, h)
    m = mask[v0:v1, u0:u1]
    if not m.any():
        return None
    da = np.where(np.isfinite(depth_a[v0:v1, u0:u1]), depth_a[v0:v1, u0:u1], np.inf)
    db = np.where(np.isfinite(depth_b[v0:v1, u0:u1]), depth_b[v0:v1, u0:u1], np.inf)
    vals = np.minimum(da, db)[m]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size == 0:
        return None
    return float(np.percentile(vals, 20))




def gold_mask(img):
    """Saturated yellow/gold pixels (the player rings, also the board lines)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] >= 18) & (hsv[..., 0] <= 40) & (hsv[..., 1] > 100) & (hsv[..., 2] > 90)


def dark_yellow_mask(img):
    """Yellow/gold pixels at any brightness above near-black (the opponent's X pieces in shadow read olive, V ~ 30-90)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] >= 15) & (hsv[..., 0] <= 40) & (hsv[..., 1] > 100) & (hsv[..., 2] > 15)


def cell_gold_gain(img, img0, pm, board, r_frac=0.30, mask=gold_mask):
    """Per board cell: gold pixels (head RGB) inside a disc of r_frac * pitch around the cell centre, minus the same
    disc in ``img0`` (the empty board seen from the same pose).  The disc is mapped at board-top height with the
    calibrated head map, so the board's own gold grid lines cancel against ``img0``.  ``mask``: the pixel test
    (gold_mask, or dark_yellow_mask for CELL_YEL)."""
    h, w = img.shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    px = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
    xy = pm.xy(px, np.full(len(px), board.top_z)).reshape(h, w, 2)
    g, g0 = mask(img), mask(img0)
    out = {}
    for k in range(9):
        m = np.linalg.norm(xy - board.cell_xy(k), axis=-1) < r_frac * board.pitch
        out[k] = int((g & m).sum()) - int((g0 & m).sum())
    return out


def jaw_centre_u(img, dark_thr=45, min_area=3000):
    """Image column between the two finger silhouettes (dark blobs reaching the bottom edge), or None."""
    h, w = img.shape[:2]
    dk = (img.max(axis=2) < dark_thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dk)
    tips = []
    for i in range(1, n):
        if st[i, 4] < min_area or st[i, 1] + st[i, 3] < h - 5:
            continue
        ys, xs = np.nonzero(lab == i)
        tips.append(float(xs[ys == ys.min()].mean()))
    if len(tips) < 2:
        return None
    tips.sort()
    left = max(t for t in tips if t < w / 2) if any(t < w / 2 for t in tips) else None
    right = min(t for t in tips if t >= w / 2) if any(t >= w / 2 for t in tips) else None
    if left is None or right is None:
        return None
    return 0.5 * (left + right)


def wrist_rings(img, min_area=400):
    """Ring-like gold blobs in a wrist image: [{"c": (u, v), "area", "bbox"}], board lines rejected."""
    h, w = img.shape[:2]
    m = gold_mask(img).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < min_area or bw > 0.7 * w or bh > 0.7 * h:
            continue
        fill = a / float(bw * bh)
        aspect = max(bw, bh) / float(max(min(bw, bh), 1))
        if fill < 0.2 or aspect > 3.0:
            continue
        out.append({"c": np.array(cen[i], float), "area": int(a), "bbox": [int(x), int(y), int(bw), int(bh)]})
    return out


def held_mask(img, c, grow=19, min_px=4000):
    """Mask of the held ring at the hold check: the closed gold component nearest wrist pixel ``c`` (the ring the hold
    check measured), dilated by ``grow`` px, and its pixel count; None when it has fewer than ``min_px`` pixels."""
    m = gold_mask(img).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmin([np.linalg.norm(cen[j] - np.asarray(c, float)) for j in range(1, n)]))
    n0 = int(st[i, 4])
    if n0 < min_px:
        return None
    return cv2.dilate((lab == i).astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0, n0


def held_overlap(img, hm):
    """Gold pixels of ``img`` inside the dilated hold-check ring mask, per hold-check ring pixel (~0.8-1.0 while the
    ring keeps its pose in the jaw; it drops when the ring turns in the jaw or leaves it)."""
    md, n0 = hm
    return float((md & gold_mask(img)).sum()) / float(n0)


def jaw_roi_mask(img, u_jaw, half_w=130, v0=150, v1=440):
    """Gold pixels in the region between the fingers (what a held ring occupies)."""
    m = gold_mask(img)
    roi = np.zeros(m.shape, bool)
    u0, u1 = int(max(u_jaw - half_w, 0)), int(min(u_jaw + half_w, m.shape[1]))
    roi[v0:v1, u0:u1] = True
    return m & roi


def gray_smooth(img, sigma=2.0):
    """Blurred grey image (int16): pixel-level render noise averages out, moving arms do not."""
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), sigma).astype(np.int16)


def smooth_change(ga, gb, thr=25):
    """Pixels whose smoothed grey value changed by more than ``thr`` between two ``gray_smooth`` images."""
    return int((np.abs(ga - gb) > thr).sum())


def frame_change(a, b, thr=30, step=2):
    """Number of pixels (on a 1/step grid, rescaled) whose colour changed by more than ``thr``."""
    if a is None or b is None:
        return 0
    x = np.abs(a[::step, ::step].astype(np.int16) - b[::step, ::step].astype(np.int16)).max(axis=2) > thr
    return int(x.sum()) * step * step




def table_plane_mask(depth, iters=200, tol=0.003, seed=0):
    """Fit the dominant plane to the depth image without intrinsics.

    A plane in camera space is a plane in lifted coordinates ``(u d, v d, d)``,
    so ``d_hat(u, v) = -e / (a u + b v + c)``.  Returns
    ``(plane, inlier_mask, above_mask)`` where ``above_mask`` marks pixels that
    are closer to the camera than the plane by more than 4 mm (things standing
    on it).
    """
    h, w = depth.shape
    rng = np.random.default_rng(seed)
    vv, uu = np.mgrid[0:h:4, 0:w:4]
    d = depth[::4, ::4]
    ok = np.isfinite(d) & (d > 0.05)
    U, V, D = uu[ok].astype(float), vv[ok].astype(float), d[ok].astype(float)
    if U.size < 50:
        return None, None, None
    L = np.stack([U * D, V * D, D, np.ones_like(D)], axis=1)
    best, best_n = None, -1
    for _ in range(iters):
        idx = rng.choice(U.size, 3, replace=False)
        A = L[idx]
        _, _, vt = np.linalg.svd(A)
        pl = vt[-1]
        den = pl[0] * U + pl[1] * V + pl[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            dh = -pl[3] / den
        n = int((np.abs(dh - D) < tol).sum())
        if n > best_n:
            best, best_n = pl, n
    den = best[0] * U + best[1] * V + best[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        inl = np.abs(-best[3] / den - D) < tol
    _, _, vt = np.linalg.svd(L[inl])
    pl = vt[-1]
    vv, uu = np.mgrid[0:h, 0:w]
    den = pl[0] * uu + pl[1] * vv + pl[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        dh = -pl[3] / den
    dfull = np.where(np.isfinite(depth), depth, np.inf)
    inlier = np.abs(dh - dfull) < tol
    above = (dh - dfull) > 0.004
    hull_mask = np.zeros((h, w), np.uint8)
    pts = np.argwhere(cv2.erode(inlier.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if len(pts) > 10:
        hull = cv2.convexHull(pts[:, ::-1].astype(np.int32))
        cv2.fillPoly(hull_mask, [hull], 1)
    above &= hull_mask > 0
    return pl, inlier, above


def plane_depth(pl, u, v):
    """Image-plane depth of the fitted table plane at pixel(s) (u, v); inf where the ray misses it."""
    den = pl[0] * np.asarray(u, float) + pl[1] * np.asarray(v, float) + pl[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = -pl[3] / den
    return np.where(np.isfinite(d) & (d > 0), d, np.inf)




class Heightfield:
    """Top-down max-height map of the scene in one arm's calibrated frame."""

    def __init__(self, P, valid, rgb, box, res=0.0025):
        """``P`` (H, W, 3) per-pixel points and their ``valid`` mask, binned top-down over ``box``."""
        self.res = res
        self.x0, self.x1, self.y0, self.y1 = box
        nx = int(math.ceil((self.x1 - self.x0) / res))
        ny = int(math.ceil((self.y1 - self.y0) / res))
        self.shape = (ny, nx)
        valid = valid.copy()
        ix = np.floor((P[..., 0] - self.x0) / res).astype(np.int64)
        iy = np.floor((P[..., 1] - self.y0) / res).astype(np.int64)
        valid &= (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        self.pix_bin = np.where(valid, iy * nx + ix, -1)
        z = np.full(ny * nx, -np.inf)
        flat = self.pix_bin[valid]
        np.maximum.at(z, flat, P[..., 2][valid])
        self.z = z.reshape(ny, nx)
        self.z[~np.isfinite(self.z)] = np.nan
        self.points = P
        self.valid = valid
        self.rgb = rgb

    def xy_of(self, iy, ix):
        return np.stack([self.x0 + (np.asarray(ix) + 0.5) * self.res, self.y0 + (np.asarray(iy) + 0.5) * self.res], -1)

    def table_z(self):
        z = self.z[np.isfinite(self.z)]
        if z.size < 100:
            return None
        lo, hi = np.percentile(z, 2), np.percentile(z, 98)
        bins = np.arange(lo, hi + 0.001, 0.001)
        if len(bins) < 3:
            return float(np.median(z))
        hist, edges = np.histogram(z, bins=bins)
        k = int(np.argmax(hist))
        sel = z[(z >= edges[k] - 0.001) & (z <= edges[k + 1] + 0.001)]
        return float(np.median(sel))

    def mean_rgb(self, bin_mask):
        """Mean colour of the image pixels that landed in the selected bins."""
        if self.rgb is None:
            return None
        sel = self.valid & bin_mask.reshape(-1)[np.clip(self.pix_bin, 0, None)]
        if not sel.any():
            return None
        return self.rgb[sel].reshape(-1, 3).mean(axis=0)


def _components(mask, min_bins=1):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_bins:
            out.append(lab == i)
    return out


class BoardModel:
    """3x3 grid: centre, unit axes and pitch in the calibrated frame."""

    def __init__(self, center, angle_rad, pitch, size, top_z):
        self.center = np.asarray(center, float)
        self.angle = float(angle_rad)
        self.pitch = float(pitch)
        self.size = np.asarray(size, float)
        self.top_z = float(top_z)
        self.pitch_source = "footprint"
        self.pitch_x = None
        self.pitch_y = None

    @property
    def axes(self):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return np.array([c, s]), np.array([-s, c])

    def pitches(self):
        return (self.pitch if self.pitch_x is None else self.pitch_x,
                self.pitch if self.pitch_y is None else self.pitch_y)

    def cell_xy(self, k):
        i, j = k % 3 - 1, k // 3 - 1
        ax, ay = self.axes
        px, py = self.pitches()
        return self.center + px * i * ax + py * j * ay

    def cells(self):
        return np.array([self.cell_xy(k) for k in range(9)])

    def to_grid(self, xy):
        ax, ay = self.axes
        d = np.asarray(xy, float) - self.center
        return np.array([d @ ax, d @ ay]) / self.pitch

    def nearest_cell(self, xy):
        d = np.linalg.norm(self.cells() - np.asarray(xy, float), axis=1)
        k = int(np.argmin(d))
        return k, float(d[k])

    def inside(self, xy, margin=0.0):
        ax, ay = self.axes
        d = np.asarray(xy, float) - self.center
        return abs(d @ ax) <= self.size[0] / 2 + margin and abs(d @ ay) <= self.size[1] / 2 + margin

    def as_dict(self):
        return {"center": np.round(self.center, 4).tolist(), "angle_deg": round(math.degrees(self.angle), 2),
                "pitch": round(self.pitch, 4), "size": np.round(self.size, 4).tolist(),
                "top_z": round(self.top_z, 4), "pitch_source": self.pitch_source,
                "pxy": [round(v, 4) for v in self.pitches()]}


def _rect_angle(rect):
    """Angle of the rectangle axis closest to the frame x axis, in (-45, 45] degrees."""
    (cx, cy), (w, h), a = rect
    a = (a + 45.0) % 90.0 - 45.0
    return math.radians(a)


def fit_table_plane(hf):
    """Plane z = a x + b y + c through the dominant horizontal surface of the heightfield.

    Returns ``(coef, tz_mode)`` or ``(None, None)``.  Fitting a plane rather than
    a constant keeps small calibration tilts out of the object heights.
    """
    tz = hf.table_z()
    if tz is None:
        return None, None
    iy, ix = np.nonzero(np.isfinite(hf.z) & (np.abs(hf.z - tz) < 0.006))
    if len(iy) < 100:
        return None, None
    xy = hf.xy_of(iy, ix)
    zz = hf.z[iy, ix]
    A = np.column_stack([xy, np.ones(len(zz))])
    keep = np.ones(len(zz), bool)
    coef = None
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], zz[keep], rcond=None)
        r = np.abs(A @ coef - zz)
        keep = r < max(0.002, 2.5 * float(np.median(r[keep])))
    return coef, tz


def parse_scene(hf, exclude_xy=(), exclude_r=0.07, max_h=0.09, footprint_centre=False, table_bump=0.004,
                tall_split=None):
    """Board and pieces from a heightfield.  Returns a dict (board may be None).

    ``footprint_centre``: a piece off the board is placed at its footprint centre, not at the median of its highest
    bins (see policy.RING_FOOTPRINT); pieces on the board keep the highest-bins median.
    ``table_bump``: relief above the table plane for a piece bin off the board (on the board: 4 mm always; see
    policy.TABLE_BUMP).
    ``tall_split``: off the board, bins higher than this are their own objects and the low bins touching them are
    dropped, so a low piece next to a tall one (a ring beside a parked gripper) is not merged into it; low pieces
    are kept only if they have a bin above 4 mm (see policy.TALL_SPLIT).  On the board nothing changes."""
    out = {"table_z": None, "board": None, "pieces": []}
    coef, tz = fit_table_plane(hf)
    if coef is None:
        return out
    out["table_z"] = tz
    out["table_tilt_mrad"] = round(float(np.hypot(coef[0], coef[1])) * 1000, 2)
    z = hf.z
    finite = np.isfinite(z)
    iy, ix = np.mgrid[0:hf.shape[0], 0:hf.shape[1]]
    gxy = hf.xy_of(iy, ix)
    plane = coef[0] * gxy[..., 0] + coef[1] * gxy[..., 1] + coef[2]
    h = np.where(finite, z - plane, np.nan)
    excl = np.zeros(hf.shape, bool)
    for e in exclude_xy:
        excl |= np.linalg.norm(gxy - np.asarray(e, float)[:2], axis=-1) < exclude_r
    band = finite & (h > 0.0015) & (h < max_h) & ~excl
    band_c = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    bin_area = hf.res * hf.res
    comps = _components(band_c, min_bins=int(0.004 / bin_area))
    board = None
    board_top_h = None
    if comps:
        comp = max(comps, key=lambda m: int(m.sum()))
        hv = h[comp & finite]
        if hv.size:
            bins = np.arange(0.0015, max_h, 0.001)
            hist, edges = np.histogram(hv, bins=bins)
            k = int(np.argmax(hist))
            top = float(np.median(hv[(hv >= edges[k] - 0.001) & (hv <= edges[k + 1] + 0.001)]))
            surf = comp & finite & (np.abs(h - top) < 0.003)
            surf = cv2.morphologyEx(surf.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            jy, jx = np.nonzero(surf)
            if len(jy) > 20:
                pts = hf.xy_of(jy, jx)
                rect = cv2.minAreaRect(pts.astype(np.float32))
                ang = _rect_angle(rect)
                c, s_ = math.cos(ang), math.sin(ang)
                ax, ay = np.array([c, s_]), np.array([-s_, c])
                pa, pb = pts @ ax, pts @ ay
                lo_a, hi_a = np.percentile(pa, [0.5, 99.5])
                lo_b, hi_b = np.percentile(pb, [0.5, 99.5])
                center = 0.5 * (lo_a + hi_a) * ax + 0.5 * (lo_b + hi_b) * ay
                size = (float(hi_a - lo_a + hf.res), float(hi_b - lo_b + hf.res))
                board_top_h = top
                cz = coef[0] * center[0] + coef[1] * center[1] + coef[2]
                board = BoardModel(center, ang, min(size) / 3.0, size, cz + top)
                board.surface_bins = int(surf.sum())
    out["board"] = board
    support_h = np.zeros(hf.shape)
    on_board = np.zeros(hf.shape, bool)
    if board is not None:
        ax, ay = board.axes
        d = gxy - board.center
        on_board = (np.abs(d @ ax) <= board.size[0] / 2 + 0.004) & (np.abs(d @ ay) <= board.size[1] / 2 + 0.004)
        support_h = np.where(on_board, board_top_h, 0.0)
    rel = h - support_h
    bump = finite & (rel > np.where(on_board, 0.004, table_bump)) & (rel < max_h) & ~excl
    if tall_split is not None:
        fin = finite & (rel < max_h) & ~excl
        tall = fin & ~on_board & (rel > tall_split)
        gap = (cv2.dilate(tall.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~tall & ~on_board
        low = fin & ~on_board & (rel > table_bump) & (rel <= tall_split) & ~gap
        n_low, lab = cv2.connectedComponents(low.astype(np.uint8), connectivity=8)
        keep = np.zeros(n_low, bool)
        keep[np.unique(lab[low & (rel > 0.004)])] = True
        keep[0] = False
        bump = (fin & on_board & (rel > 0.004)) | tall | keep[lab]
    bump = cv2.morphologyEx(bump.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    for comp in _components(bump, min_bins=max(int(0.00015 / bin_area), 3)):
        area = float(comp.sum()) * bin_area
        if area > 0.006:
            continue
        rv = rel[comp]
        hmax = float(np.nanmax(rv))
        topm = comp & (rel >= 0.75 * hmax)
        ty, tx = np.nonzero(topm)
        cy, cx = np.nonzero(comp)
        fxy = hf.xy_of(cy, cx)
        fc = 0.5 * (fxy.min(axis=0) + fxy.max(axis=0))
        ob = bool(on_board[comp].mean() > 0.5)
        xy = fc if (footprint_centre and not ob) or len(fxy) < 6 else np.median(hf.xy_of(ty, tx), axis=0)
        base = float(np.nanmedian((plane + support_h)[comp]))
        out["pieces"].append({
            "xy": xy,
            "top_z": base + hmax,
            "base_z": base,
            "height": hmax,
            "area_cm2": area * 1e4,
            "extent": float(np.max(np.linalg.norm(fxy - xy, axis=1))),
            "on_board": ob,
            "rgb": hf.mean_rgb(topm),
        })
    return out


def grid_lines(img, pm, board, h_top, search=0.35):
    """Inner grid lines of the board from the head RGB: per board axis the two line positions.

    Gold pixels of the image are mapped to the board top plane (``pm.xy`` at height ``h_top``) and
    expressed in board coordinates (a, b).  Lines parallel to one axis pile up at constant
    coordinate along the other; the two inner lines are the histogram peaks nearest -p/2 and +p/2
    of the footprint model.  Returns ({"a": (lo, hi), "b": (lo, hi)}, n_pixels) or (None, n).
    """
    if img is None or board is None:
        return None, 0
    m = gold_mask(img)
    vs, us = np.nonzero(m)
    if len(us) < 50:
        return None, int(len(us))
    xy = pm.xy(np.stack([us, vs], 1).astype(float), h_top)
    ax, ay = board.axes
    d = xy - board.center
    a, b = d @ ax, d @ ay
    half = 0.5 * np.asarray(board.size, float)
    keep = (np.abs(a) < 0.95 * half[0]) & (np.abs(b) < 0.95 * half[1])
    a, b = a[keep], b[keep]
    if len(a) < 50:
        return None, int(len(a))
    out = {}
    for name, coord, p0 in (("a", a, board.size[0] / 3.0), ("b", b, board.size[1] / 3.0)):
        res = 0.001
        lim = 1.5 * p0
        bins = np.arange(-lim, lim + res, res)
        hist, edges = np.histogram(coord, bins=bins)
        ctr = 0.5 * (edges[:-1] + edges[1:])
        pk = []
        for sgn in (-1, 1):
            sel = np.abs(ctr - sgn * p0 / 2) < search * p0
            if not sel.any() or hist[sel].max() < 8:
                return None, int(len(a))
            i = np.flatnonzero(sel)[int(np.argmax(hist[sel]))]
            bg = float(np.median(hist[sel]))
            if hist[i] < 2.5 * max(bg, 1.0):
                return None, int(len(a))
            w = np.abs(coord - ctr[i]) < 0.003
            pk.append(float(np.mean(coord[w])))
        out[name] = tuple(pk)
    return out, int(len(a))


def refine_grid(board, placed_xy):
    """Fit centre/pitch of the grid to piece positions known to be on cells.

    Each piece is assigned to its nearest cell under the current model; the
    centre and pitch are then the least-squares solution of
    ``xy = c + p (i ax + j ay)``.  Returns the number of pieces used.
    """
    if board is None or len(placed_xy) == 0:
        return 0
    ax, ay = board.axes
    rows, rhs = [], []
    for xy in placed_xy:
        g = board.to_grid(xy)
        i, j = int(np.clip(round(g[0]), -1, 1)), int(np.clip(round(g[1]), -1, 1))
        off = i * ax + j * ay
        rows.append([1.0, 0.0, off[0]])
        rhs.append(xy[0])
        rows.append([0.0, 1.0, off[1]])
        rhs.append(xy[1])
    A, b = np.array(rows), np.array(rhs)
    has_off = np.abs(A[:, 2]).max() > 1e-9
    if not has_off:
        board.center = np.mean(np.asarray(placed_xy, float), axis=0)
        return len(placed_xy)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    if 0.6 * board.pitch < sol[2] < 1.5 * board.pitch:
        board.center = sol[:2]
        board.pitch = float(sol[2])
        board.pitch_source = f"fit{len(placed_xy)}"
    return len(placed_xy)
