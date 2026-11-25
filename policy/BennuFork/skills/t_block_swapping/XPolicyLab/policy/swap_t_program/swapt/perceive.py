"""Head-camera RGB-D perception for swap_T without camera parameters.

The head camera's ``depth`` channel is distance to the image plane, so a camera
point is ``d * K^-1 [u, v, 1]`` and any world point is an affine function of
``q = (u*d, v*d, d)``: ``X = M q + t``.  ``M`` (9 numbers) and a per-arm ``t``
are fitted online from the arm's own fingertip pixels (found by opening the
fingers of a still arm) at end-effector positions the robot reports.  The
fitted point is "where link6 must be for this arm's fingertip feature to be at
that pixel", so a per-arm tool offset is absorbed into ``t``.

Objects are segmented by height above the table plane measured through the same
map, so nothing depends on the blocks' colour, size or the camera pose.
"""


import cv2
import numpy as np

from . import geom as G

SIDES = ("left", "right")




class DepthMap:
    def __init__(self, M, t, rms, n, kind):
        self.M = M
        self.t = t
        self.rms = rms
        self.n = n
        self.kind = kind

    def offset(self, side=None):
        if side is None:
            return np.mean([self.t[s] for s in self.t], axis=0)
        return self.t[side]

    def world(self, u, v, d, side=None):
        q = np.stack([np.asarray(u, float) * d, np.asarray(v, float) * d, np.asarray(d, float)], axis=-1)
        return q @ self.M.T + self.offset(side)

    def world_image(self, depth, side=None):
        H, W = depth.shape
        vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
        d = depth.astype(np.float64)
        return self.world(uu, vv, d, side)

    def pixel(self, xyz, side=None):
        """Inverse map: world point -> (u, v, d)."""
        q = np.linalg.solve(self.M, np.asarray(xyz, float) - self.offset(side))
        return np.array([q[0] / q[2], q[1] / q[2], q[2]])


def fit_depth_map(points, max_res=0.008):
    """points: list of (side, u, v, d, xyz).  Returns (DepthMap or None, used mask)."""
    if len(points) < 5:
        return None, None
    sides = sorted({p[0] for p in points})
    keep = np.ones(len(points), bool)
    while True:
        idx = np.nonzero(keep)[0]
        if len(idx) < 3 + len(sides) + 1:
            return None, keep
        Q = np.array([[points[i][1] * points[i][3], points[i][2] * points[i][3], points[i][3]] for i in idx])
        S = np.array([[1.0 if points[i][0] == s else 0.0 for s in sides] for i in idx])
        A = np.hstack([Q, S])
        Y = np.array([points[i][4] for i in idx])
        sol, *_ = np.linalg.lstsq(A, Y, rcond=None)
        sv = np.linalg.svd(A / np.maximum(np.abs(A).max(0), 1e-9), compute_uv=False)
        res = np.linalg.norm(A @ sol - Y, axis=1)
        if res.max() > max_res and len(idx) > max(6, 3 + len(sides) + 1):
            keep[idx[int(np.argmax(res))]] = False
            continue
        M = sol[:3].T
        t = {s: sol[3 + k] for k, s in enumerate(sides)}
        rms = float(np.sqrt((res ** 2).mean()))
        kind = f"affine_qd_{len(idx)}of{len(points)}_cond{sv[0] / max(sv[-1], 1e-12):.0f}"
        return DepthMap(M, t, rms, len(idx), kind), keep


def fit_depth_map_parity(points, parity, max_res=0.008, min_keep=9):
    """Like fit_depth_map, with one offset per (arm, toggle direction); each arm then uses the mean of its opening and closing offsets."""
    keys = sorted({(p[0], q) for p, q in zip(points, parity)})
    if len(points) < min_keep:
        return None, None
    keep = np.ones(len(points), bool)
    while True:
        idx = np.nonzero(keep)[0]
        Q = np.array([[points[i][1] * points[i][3], points[i][2] * points[i][3], points[i][3]] for i in idx])
        S = np.array([[1.0 if (points[i][0], parity[i]) == k else 0.0 for k in keys] for i in idx])
        A = np.hstack([Q, S])
        Y = np.array([points[i][4] for i in idx])
        sol, *_ = np.linalg.lstsq(A, Y, rcond=None)
        sv = np.linalg.svd(A / np.maximum(np.abs(A).max(0), 1e-9), compute_uv=False)
        res = np.linalg.norm(A @ sol - Y, axis=1)
        if res.max() > max_res and len(idx) > min_keep:
            keep[idx[int(np.argmax(res))]] = False
            continue
        M = sol[:3].T
        offs = {k: sol[3 + j] for j, k in enumerate(keys)}
        sides = sorted({p[0] for p in points})
        t = {s: np.mean([v for k, v in offs.items() if k[0] == s], axis=0) for s in sides}
        rms = float(np.sqrt((res ** 2).mean()))
        kind = f"affine_qd_parity_{len(idx)}of{len(points)}_cond{sv[0] / max(sv[-1], 1e-12):.0f}"
        dm = DepthMap(M, t, rms, len(idx), kind)
        dm.parity_offsets = {f"{k[0]}_{'close' if k[1] else 'open'}": v for k, v in offs.items()}
        return dm, keep




def toggle_blobs(img_a, img_b, thr=40, min_area=12):
    """Pixels that changed between two frames, grouped into blobs (largest first)."""
    d = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16)).max(axis=2) > thr
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    dd = cv2.dilate(d.astype(np.uint8), np.ones((11, 11), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dd, connectivity=8)
    blobs = []
    for i in range(1, n):
        sel = d & (lab == i)
        area = int(sel.sum())
        if area < min_area:
            continue
        vs, us = np.nonzero(sel)
        blobs.append({"area": area, "mask": sel, "centroid": np.array([us.mean(), vs.mean()])})
    blobs.sort(key=lambda b: -b["area"])
    return blobs


def finger_feature(blob, depth_before, depth_after):
    """(u, v, d) of the opened fingers: blob pixels where the open fingers now are."""
    m = blob["mask"]
    arrived = m & (depth_after < depth_before - 0.003)
    if int(arrived.sum()) < 8:
        arrived = m
        d_src = np.minimum(depth_before, depth_after)
    else:
        d_src = depth_after
    vs, us = np.nonzero(arrived)
    d = d_src[vs, us]
    ok = np.isfinite(d) & (d > 0)
    if ok.sum() < 5:
        return None
    return np.array([us[ok].mean(), vs[ok].mean(), float(np.median(d[ok]))]), int(ok.sum())




def table_height(Z, region):
    """Mode of the world height over the work region (the table plane dominates it)."""
    z = Z[region]
    z = z[np.isfinite(z)]
    if z.size < 500:
        return None
    lo, hi = np.percentile(z, [2, 98])
    hist, edges = np.histogram(z, bins=max(10, int((hi - lo) / 0.001)), range=(lo, hi))
    i = int(np.argmax(hist))
    sel = z[(z >= edges[max(0, i - 2)]) & (z <= edges[min(len(edges) - 1, i + 3)])]
    return float(np.median(sel))


def table_plane(X, Y, Z, region, iters=4, tol=0.003, max_pts=20000):
    """Robust plane z = a x + b y + c over the work region (the table dominates it)."""
    sel = region & np.isfinite(Z)
    idx = np.flatnonzero(sel)
    if idx.size < 500:
        return None
    if idx.size > max_pts:
        idx = idx[np.linspace(0, idx.size - 1, max_pts).astype(int)]
    x, y, z = X.ravel()[idx], Y.ravel()[idx], Z.ravel()[idx]
    z0 = table_height(Z, region)
    keep = np.abs(z - z0) < 0.01
    coef = np.array([0.0, 0.0, z0])
    for _ in range(iters):
        if keep.sum() < 200:
            break
        A = np.stack([x[keep], y[keep], np.ones(int(keep.sum()))], 1)
        coef, *_ = np.linalg.lstsq(A, z[keep], rcond=None)
        res = z - (coef[0] * x + coef[1] * y + coef[2])
        keep = np.abs(res) < tol
    return coef


TOP_FRAC = 0.5


def find_blocks(depth, dmap, region_xy, min_h=0.006, max_h=0.07, res=0.001, min_area_m2=4e-4):
    """Objects standing on the table in the work region.

    region_xy: (x0, x1, y0, y1) in the arm frame.  Returns (table_z, blocks) with
    blocks sorted by top area; each block has its top-face points (world xy),
    top height, raster polygon and pixel mask.
    """
    P = dmap.world_image(depth)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    x0, x1, y0, y1 = region_xy
    finite = np.isfinite(Z) & (depth > 0)
    region = finite & (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    tz = table_height(Z, region)
    if tz is None:
        return None, []
    coef = table_plane(X, Y, Z, region)
    if coef is None:
        h = Z - tz
    else:
        h = Z - (coef[0] * X + coef[1] * Y + coef[2])
    obj = region & (h > min_h) & (h < max_h)
    obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(obj, connectivity=8)
    blocks = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 40:
            continue
        comp = lab == i
        hz = h[comp]
        top_h = float(np.percentile(hz, 90))
        top = comp & (h > TOP_FRAC * top_h)
        pts = np.stack([X[top], Y[top]], axis=1)
        if len(pts) < 20:
            continue
        poly, area = raster_polygon(pts, res)
        if poly is None or area < min_area_m2:
            continue
        blocks.append({"pts": pts, "poly": poly, "area": area, "top_h": top_h, "mask": comp, "top_mask": top,
                       "px": np.argwhere(comp).mean(0)[::-1]})
    blocks.sort(key=lambda b: -b["area"])
    return tz, blocks


def raster_polygon(pts, res=0.001, close_px=3):
    """Outline of a 2D point set (top-face samples) via a fine raster."""
    lo = pts.min(0) - 5 * res
    ij = np.round((pts - lo) / res).astype(int)
    size = ij.max(0) + 6
    if size[0] * size[1] > 4_000_000:
        return None, 0.0
    img = np.zeros((size[1], size[0]), np.uint8)
    img[ij[:, 1], ij[:, 0]] = 1
    k = 2 * close_px + 1
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    if n <= 1:
        return None, 0.0
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    poly = G.mask_polygon(lab == j)
    if len(poly) < 5:
        return None, 0.0
    poly = poly * res + lo
    return poly, G.polygon_area(poly)




def analyse_t(poly, step=0.002):
    """Stem axis and grasp point of a T-shaped outline (world xy).

    Returns dict: centroid, theta (deg, direction stem->crossbar), stem/bar widths,
    grasp (xy, on the stem axis midway along the stem), junction distance.
    """
    c = G.polygon_centroid(poly)
    th0 = G.dominant_axis_deg(poly)
    lo, hi = poly.min(0), poly.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], 0.001), np.arange(lo[1], hi[1], 0.001))
    cand = np.stack([gx.ravel(), gy.ravel()], 1)
    if len(cand) >= 60000:
        return None
    m = G.rasterize([poly], lo, 0.001, (gx.shape[0], gx.shape[1]))
    inside = m.ravel()
    if inside.sum() < 30:
        return None
    pts = cand[inside]
    best = None
    for k in range(4):
        th = th0 + 90.0 * k
        R = G.rot2(-th)
        q = (pts - c) @ R.T
        xs, ys = q[:, 0], q[:, 1]
        xmin, xmax = xs.min(), xs.max()
        L = xmax - xmin
        if L < 0.02:
            continue
        edges = np.arange(xmin, xmax + step, step)
        widths, mids, centers = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (xs >= a) & (xs < b)
            if sel.sum() < 2:
                continue
            widths.append(ys[sel].max() - ys[sel].min())
            centers.append(0.5 * (ys[sel].max() + ys[sel].min()))
            mids.append(0.5 * (a + b))
        widths, mids, centers = map(np.array, (widths, mids, centers))
        if len(widths) < 6:
            continue
        far = mids > xmax - 0.25 * L
        near = mids < xmin + 0.6 * L
        if not far.any() or not near.any():
            continue
        w_bar = float(np.median(widths[far]))
        w_stem = float(np.median(widths[near]))
        score = (w_bar - w_stem) / max(w_bar, 1e-6) - 2.0 * float(np.std(centers[near])) / max(w_stem, 1e-6)
        if best is None or score > best["score"]:
            jmask = widths > 0.5 * (w_bar + w_stem)
            x_j = float(mids[jmask].min()) if jmask.any() else xmax - 0.25 * L
            y_axis = float(np.median(centers[near]))
            best = {"score": score, "theta": G.wrap_deg(th), "w_bar": w_bar, "w_stem": w_stem, "x_min": float(xmin),
                    "x_max": float(xmax), "x_j": x_j, "y_axis": y_axis, "length": float(L)}
    if best is None:
        return None
    R = G.rot2(best["theta"])
    xg = min(0.0, best["x_j"] - 0.012)
    xg = max(xg, best["x_min"] + 0.008)
    grasp = c + R @ np.array([xg, best["y_axis"]])
    best.update({"centroid": c, "grasp": grasp, "stem_len": best["x_j"] - best["x_min"], "n": int(len(pts))})
    return best


def relative_rotation(poly_a, poly_b, guess):
    """Rotation (deg) of outline A about its centroid that best overlays outline B."""
    th, iou = G.best_rotation(poly_a, poly_b, step=1.0, res=0.0007, fine=0.05, around=guess, span=25.0)
    return th, iou


PLAN_AGREE_DEG = 25.0
PLAN_IOU_SLACK = 0.06
CHECK_SPAN_DEG = 30.0
CHECK_FAR_IOU = 0.7
CHECK_FAR_MARGIN = 0.10
CHECK_MIN_IOU = 0.5


def plan_rotation(A, B, trust_axes=False):
    """Turn (deg, CCW) that takes T ``A`` onto T ``B``; returns (rot, iou_at_rot, info)."""
    rel_g, iou_g = relative_rotation(A["poly"], B["poly"], None)
    rel_e = G.wrap_deg(B["t"]["theta"] - A["t"]["theta"])
    _, iou_e = G.best_rotation(A["poly"], B["poly"], step=1.0, res=0.0007, fine=1.0, around=rel_e, span=0.0)
    diff = G.wrap_deg(rel_e - rel_g)
    if trust_axes:
        rot, iou, src = rel_e, iou_e, "axes"
    elif abs(diff) <= PLAN_AGREE_DEG or iou_e >= iou_g - PLAN_IOU_SLACK:
        rot, iou, src = rel_e, iou_e, "edge"
    else:
        rot, iou, src = rel_g, iou_g, "iou"
    return rot, iou, {"src": src, "rel_iou": rel_g, "iou_global": iou_g, "rel_edge": rel_e, "iou_edge": iou_e,
                      "diff": diff}


def check_rotation(poly_cur, poly_tgt):
    """Remaining turn (deg, CCW) of a placed T onto its target outline: (rot, iou, src)."""
    r_w, i_w = G.best_rotation(poly_cur, poly_tgt, step=1.0, res=0.0007, fine=0.05, around=0.0,
                               span=CHECK_SPAN_DEG)
    r_g, i_g = relative_rotation(poly_cur, poly_tgt, None)
    if abs(r_g) > CHECK_SPAN_DEG and i_g >= CHECK_FAR_IOU and i_g >= i_w + CHECK_FAR_MARGIN:
        return r_g, i_g, "global"
    return r_w, i_w, "near"


RGB_ROI_PX = 4
RGB_MAG_PCT = 70.0
RGB_MIN_COH = 0.5
RGB_MIN_N = 100


def wrap45(a):
    """Wrap an angle of a rectangle-like outline (period 90 deg) to [-45, 45)."""
    return (a + 45.0) % 90.0 - 45.0


def top_plane_xy(dmap, u, v, z):
    """Arm-frame xy where the camera ray through pixel (u, v) meets the plane at height z."""
    a = np.stack([u, v, np.ones_like(u)], -1) @ dmap.M.T
    t = dmap.offset(None)
    d = (z - t[2]) / a[..., 2]
    return a[..., :2] * d[..., None] + t[:2]


def rgb_edge_yaw(img, dmap, mask, z):
    """Dominant edge direction (deg, period 90, arm frame) of the RGB edges around ``mask``.

    img: HxWx3 RGB uint8; mask: the block's pixels from depth; z: block-top height.
    Returns (deg, coherence, n); coherence = |sum w e^{4i th}| / sum w.
    """
    k = 2 * RGB_ROI_PX + 1
    roi = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    ys, xs = np.nonzero(roi)
    if ys.size < 50:
        return 0.0, 0.0, 0
    y0, x0 = max(0, int(ys.min()) - 2), max(0, int(xs.min()) - 2)
    y1, x1 = int(ys.max()) + 3, int(xs.max()) + 3
    lab = cv2.cvtColor(np.ascontiguousarray(img[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
    ix = [cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3) for c in range(3)]
    iy = [cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3) for c in range(3)]
    jxx = sum(a * a for a in ix)
    jyy = sum(b * b for b in iy)
    jxy = sum(a * b for a, b in zip(ix, iy))
    mag = np.sqrt(np.maximum(jxx + jyy, 0.0))
    ang = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    r = roi[y0:y1, x0:x1]
    m = r & (mag > np.percentile(mag[r], RGB_MAG_PCT))
    vs, us = np.nonzero(m)
    if us.size < 10:
        return 0.0, 0.0, int(us.size)
    a = ang[vs, us].astype(np.float64)
    w = mag[vs, us].astype(np.float64)
    u0, v0 = us + float(x0), vs + float(y0)
    e = top_plane_xy(dmap, u0 - 2.0 * np.sin(a), v0 + 2.0 * np.cos(a), z) - top_plane_xy(dmap, u0, v0, z)
    zc = np.sum(w * np.exp(4j * np.arctan2(e[:, 1], e[:, 0])))
    return float(np.degrees(np.angle(zc)) / 4.0), float(abs(zc) / max(w.sum(), 1e-9)), int(us.size)


def refine_rotation(rot, th_cur, th_tgt):
    """``rot`` moved to the RGB yaw difference (period 90 deg) nearest to it."""
    return rot + wrap45(G.wrap_deg(th_tgt - th_cur) - rot)
