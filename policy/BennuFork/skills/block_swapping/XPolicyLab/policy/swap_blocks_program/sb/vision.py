"""Head-camera RGB-D perception for swap_blocks."""

import math

import cv2
import numpy as np


class CameraMap:
    def __init__(self, A, t, offsets, base, rms=None, n=0):
        self.A = np.asarray(A, float)
        self.t = np.asarray(t, float)
        self.Ainv = np.linalg.inv(self.A)
        self.base = base
        self.offsets = {k: np.asarray(v, float) for k, v in offsets.items()}
        self.rms = rms
        self.n = n
        self.w = np.zeros(2)
        self.residuals = None
        self.kind = None

    def world_q(self, q):
        return np.asarray(q, float) @ self.A.T + self.t

    def world(self, u, v, d):
        u, v, d = (np.asarray(x, float) for x in (u, v, d))
        return self.world_q(np.stack([u * d, v * d, d], axis=-1))

    def image(self, P):
        """Inverse map: scene point(s) -> (u, v, d)."""
        q = (np.asarray(P, float) - self.t) @ self.Ainv.T
        d = q[..., 2]
        return q[..., 0] / d, q[..., 1] / d, d

    def offset(self, side):
        return self.offsets.get(side, np.zeros(3))

    def summary(self):
        return {
            "base": self.base,
            "n": self.n,
            "rms": None if self.rms is None else round(float(self.rms), 5),
            "offsets": {k: np.round(v, 4).tolist() for k, v in self.offsets.items()},
            "w_xy": np.round(self.w, 4).tolist(),
            "kind": self.kind,
        }


def _yaw_block(yaw):
    """(R(yaw) - I) restricted to xy: the horizontal shift of a finger offset w when the wrist yaws."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c - 1.0, -s], [s, c - 1.0]])


def _solve_map(samples, idx, per_arm=False):
    """Joint linear fit  ee = A q + t + off[side] - (R(yaw) - I) w  over samples ``idx``.

    ``w`` (horizontal finger offset from the end-effector point) is fitted only if some sample is yawed.
    """
    sides = []
    for i in idx:
        if samples[i]["side"] not in sides:
            sides.append(samples[i]["side"])
    base = "left" if "left" in sides else sides[0]
    extra = [s for s in sides if s != base] if per_arm else []
    yawed = len({round(samples[i].get("yaw", 0.0), 3) for i in idx if abs(samples[i].get("yaw", 0.0)) > 1e-6}) >= 2
    nb = 4 + len(extra)
    nw = 2 if yawed else 0
    rows, rhs = [], []
    for i in idx:
        smp = samples[i]
        feat = np.array([*smp["q"], 1.0] + [1.0 if smp["side"] == e else 0.0 for e in extra])
        Rw = _yaw_block(smp.get("yaw", 0.0))
        for k in range(3):
            r = np.zeros(3 * nb + nw)
            r[k * nb : (k + 1) * nb] = feat
            if nw and k < 2:
                r[3 * nb :] = -Rw[k]
            rows.append(r)
            rhs.append(smp["ee"][k])
    X, Y = np.array(rows), np.array(rhs)
    if len(idx) < nb + 2 or np.linalg.matrix_rank(X, tol=1e-9) < X.shape[1]:
        return None
    th, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = np.linalg.norm((X @ th - Y).reshape(-1, 3), axis=1)
    W = th[: 3 * nb].reshape(3, nb)
    offsets = {base: np.zeros(3)}
    offsets.update({e: W[:, 4 + k] for k, e in enumerate(extra)})
    w = np.clip(th[3 * nb :], -0.01, 0.01) if nw else np.zeros(2)
    return W[:, :3], W[:, 3], offsets, base, res, w


def fit_camera_map(samples, max_drop=None, drop_tol=0.006, per_arm=False):
    """Least-squares camera map from finger samples ({q, ee, side, yaw}); drops up to ``max_drop`` outliers.

    Returns (CameraMap or None, dropped sample indices).  The fitted horizontal finger offset is ``cmap.w``.
    """
    idx = list(range(len(samples)))
    dropped = []
    if max_drop is None:
        max_drop = max(2, int(0.3 * len(samples)))
    while True:
        sol = _solve_map(samples, idx, per_arm=per_arm)
        if sol is None:
            return None, dropped
        A, t, offsets, base, res, w = sol
        worst = int(np.argmax(res))
        if res[worst] > drop_tol and len(dropped) < max_drop and len(idx) > 7:
            dropped.append(idx.pop(worst))
            continue
        rms = float(np.sqrt(np.mean(res ** 2)))
        try:
            cmap = CameraMap(A, t, offsets, base, rms=rms, n=len(idx))
        except np.linalg.LinAlgError:
            return None, dropped
        cmap.w = np.asarray(w, float)
        cmap.residuals = res
        return cmap, dropped


def tip_q(cmap, qs, band=0.012):
    """Mean [u d, v d, d] of the lowest finger points (within ``band`` of the lowest), balanced over the two lobes."""
    P = cmap.world_q(qs)
    low = P[:, 2] < P[:, 2].min() + band
    if low.sum() < 6:
        return None
    xy = P[low, :2]
    c = xy.mean(axis=0)
    if len(xy) >= 6:
        ev, evec = np.linalg.eigh(np.cov((xy - c).T))
        proj = (xy - c) @ evec[:, 1]
        a, b = proj < 0, proj >= 0
        if min(a.sum(), b.sum()) >= 3 and ev[1] > 4.0 * max(ev[0], 1e-12):
            return 0.5 * (qs[low][a].mean(axis=0) + qs[low][b].mean(axis=0))
    return qs[low].mean(axis=0)


def fit_camera_map_tips(samples, rounds=3, **kw):
    """Shared map for both arms; a per-arm translation is used only if it fits clearly better and is small.

    Both arms are the same model and are driven with the same pointing-down orientation, so their
    fingertips sit at the same offset from the reported end-effector point.  A free per-arm
    translation would trade off against the image x scale (each arm covers only its own half).
    """
    shared, dr = _fit_tips(samples, rounds, per_arm=False, **kw)
    if shared is None or shared.rms < 0.006:
        return shared, dr
    arm, dr2 = _fit_tips(samples, rounds, per_arm=True, **kw)
    if arm is not None and arm.rms < 0.6 * shared.rms and all(np.linalg.norm(v) < 0.03 for v in arm.offsets.values()):
        return arm, dr2
    return shared, dr


def _fit_tips(samples, rounds=3, **kw):
    """Finger-centroid map, or the fingertip refit if it fits better (sb2 real samples: centroid 2.8 mm,
    tips 15 mm; the synthetic world favours tips because its fingers are partly hidden)."""
    cen, dr = fit_camera_map(samples, **kw)
    tip, dr2 = _refit_tips(samples, cen, rounds, **kw)
    if tip is not None and (cen is None or tip.rms < 0.8 * cen.rms):
        tip.kind = "tips"
        return tip, dr2
    if cen is not None:
        cen.kind = "centroid"
    return cen, dr


def _refit_tips(samples, cmap, rounds=3, **kw):
    """Re-fit on each sample's lowest finger points, starting from the centroid map ``cmap``."""
    if cmap is None:
        return None, []
    dropped = []
    for _ in range(rounds):
        tips = []
        for smp in samples:
            q = tip_q(cmap, smp["qs"]) if smp.get("qs") is not None else None
            if q is not None:
                tips.append({**smp, "q": q})
        if len(tips) < 8:
            break
        new, dr = fit_camera_map(tips, **kw)
        if new is None:
            break
        cmap, dropped = new, dr
    return cmap, dropped


def finger_point(cmap, smp):
    """Scene point of a finger sample, measured with the same feature the map was fitted on."""
    if getattr(cmap, "kind", None) == "tips" and smp.get("qs") is not None:
        q = tip_q(cmap, smp["qs"])
        if q is not None:
            return cmap.world_q(q)
    return cmap.world_q(smp["q"])


def level_map(cmap, coef, max_slope=0.15):
    """Shear the map's z so the fitted table plane z = a x + b y + c becomes level.

    The finger feature can sit at a view-dependent height on the finger, which tilts the map's z; the
    table is the one large surface the robot can stand things on, so it is taken as level.  Returns
    the removed slope (a, b) or None if it is implausibly large.
    """
    a, b = float(coef[0]), float(coef[1])
    if abs(a) > max_slope or abs(b) > max_slope:
        return None
    cmap.A = cmap.A.copy()
    cmap.A[2] = cmap.A[2] - a * cmap.A[0] - b * cmap.A[1]
    cmap.t = cmap.t.copy()
    cmap.t[2] = cmap.t[2] - a * cmap.t[0] - b * cmap.t[1]
    cmap.Ainv = np.linalg.inv(cmap.A)
    return a, b


def ee_for_scene(cmap, side, P, yaw=0.0):
    """End-effector position for arm ``side`` at wrist yaw ``yaw`` (rad) that puts its finger centroid on scene ``P``."""
    e = np.asarray(P, float) + cmap.offset(side)
    e[:2] = e[:2] - _yaw_block(yaw) @ cmap.w
    return e


def spread_angle(cmap, qs):
    """Direction (deg, mod 180) of the largest spread of finger points in scene xy (the closing axis)."""
    xy = cmap.world_q(qs)[:, :2]
    xy = xy - xy.mean(axis=0)
    if len(xy) < 10:
        return None, None
    ev, evec = np.linalg.eigh(np.cov(xy.T))
    v = evec[:, 1]
    return math.degrees(math.atan2(v[1], v[0])) % 180.0, float(math.sqrt(max(ev[1], 0.0) / max(ev[0], 1e-12)))




def rgb_motion(rgb0, rgb1, thr=30):
    """Pixels whose colour changed by more than ``thr`` (any channel) between two RGB frames, or None.

    d1 (ft5 model depth): the predicted depth of a static scene changes by several mm from frame to
    frame, so a depth difference alone marked 4k-150k "finger" pixels per toggle (c9: 0/16 camera
    maps passed).  Rendered RGB of a still scene changes in 0-14 such pixels per frame pair, a
    toggling gripper in 1k-3k, a moving arm in 10k+.
    """
    if rgb0 is None or rgb1 is None:
        return None
    a = np.asarray(rgb0, np.int16)
    b = np.asarray(rgb1, np.int16)
    if a.shape != b.shape or a.ndim != 3:
        return None
    m = np.max(np.abs(a - b), axis=2) > thr
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0


def toggle_points(d0, d1, thr=0.004, min_px=15, center=None, gate_px=90, group_px=80, motion=None):
    """Finger surface points from two depth frames of a still arm that opened or closed its gripper.

    A pixel whose depth changed by more than ``thr`` holds a finger in the frame where it is
    closer.  ``motion`` (``rgb_motion`` of the same two frames) keeps only pixels that visibly
    moved.  Returns {"q": mean [u d, v d, d], "n": count, "px": mean pixel} or None.
    """
    if d0 is None or d1 is None:
        return None
    d0 = np.asarray(d0, float)
    d1 = np.asarray(d1, float)
    valid = np.isfinite(d0) & np.isfinite(d1) & (d0 > 0) & (d1 > 0)
    diff = np.where(valid, d1 - d0, 0.0)
    ch = valid & (np.abs(diff) > thr)
    if motion is not None and motion.shape == ch.shape:
        ch &= motion
    if center is not None and np.all(np.isfinite(center)):
        vv, uu = np.mgrid[0 : ch.shape[0], 0 : ch.shape[1]]
        ch &= (uu - center[0]) ** 2 + (vv - center[1]) ** 2 < gate_px ** 2
    if ch.sum() < min_px:
        return None
    dd = cv2.dilate(ch.astype(np.uint8), np.ones((9, 9), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dd, connectivity=8)
    sizes = [int((ch & (lab == i)).sum()) for i in range(n)]
    if n <= 1:
        return None
    best = 1 + int(np.argmax(sizes[1:]))
    if sizes[best] < min_px:
        return None
    keep = [i for i in range(1, n) if sizes[i] >= 6 and np.linalg.norm(cen[i] - cen[best]) < group_px]
    sel = ch & np.isin(lab, keep)
    vs, us = np.nonzero(sel)
    dsel = np.where(diff[vs, us] < 0, d1[vs, us], d0[vs, us])
    qs = np.stack([us * dsel, vs * dsel, dsel], axis=1).astype(float)
    uv = np.stack([us, vs], axis=1).astype(float)
    c = uv.mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov((uv - c).T))
    proj = (uv - c) @ evec[:, 1]
    lo, hi = np.percentile(proj, [2, 98])
    mid = 0.5 * (lo + hi)
    a, b = proj < mid, proj >= mid
    frac = float(min(a.mean(), b.mean()))
    if frac < 0.12 or ev[1] < 1.8 * max(ev[0], 1e-9):
        return None
    q = 0.5 * (qs[a].mean(axis=0) + qs[b].mean(axis=0))
    px = 0.5 * (uv[a].mean(axis=0) + uv[b].mean(axis=0))
    return {"q": q, "qs": qs, "n": int(len(qs)), "px": px, "lobe_frac": round(frac, 3)}


def toggle_groups(d0, d1, thr=0.004, min_px=15, min_gap_px=30, motion=None):
    """Finger samples of both grippers toggled at once: (left_sample, right_sample), either may be None.

    Changed-pixel blobs are split into two sets at the widest gap between blob centres along image u
    (the arms stay >= 15 cm apart during calibration, the fingers of one gripper are a few cm apart).
    Proximity grouping instead can split one gripper's two fingers into two "arms".  ``motion`` as in
    ``toggle_points``.
    """
    if d0 is None or d1 is None:
        return None, None
    d0 = np.asarray(d0, float)
    d1 = np.asarray(d1, float)
    valid = np.isfinite(d0) & np.isfinite(d1) & (d0 > 0) & (d1 > 0)
    diff = np.where(valid, d1 - d0, 0.0)
    ch = valid & (np.abs(diff) > thr)
    if motion is not None and motion.shape == ch.shape:
        ch &= motion
    dd = cv2.dilate(ch.astype(np.uint8), np.ones((9, 9), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dd, connectivity=8)
    comps = [i for i in range(1, n) if int((ch & (lab == i)).sum()) >= 6]
    if not comps:
        return None, None
    comps.sort(key=lambda i: cen[i][0])
    us = np.array([cen[i][0] for i in comps])
    gaps = np.diff(us)
    if len(gaps) and gaps.max() >= min_gap_px:
        k = int(np.argmax(gaps)) + 1
        sets = (comps[:k], comps[k:])
    else:
        sets = (comps, [])
    out = []
    for grp in sets:
        if not grp:
            out.append(None)
            continue
        out.append(_finger_from_mask(np.isin(lab, grp) & ch, diff, d0, d1))
    if not sets[1]:
        return out[0], "single"
    return out[0], out[1]


def _finger_from_mask(sel, diff, d0, d1):
    vs, us = np.nonzero(sel)
    if len(us) < 15:
        return None
    dsel = np.where(diff[vs, us] < 0, d1[vs, us], d0[vs, us])
    qs = np.stack([us * dsel, vs * dsel, dsel], axis=1).astype(float)
    uv = np.stack([us, vs], axis=1).astype(float)
    c = uv.mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov((uv - c).T))
    proj = (uv - c) @ evec[:, 1]
    lo, hi = np.percentile(proj, [2, 98])
    mid = 0.5 * (lo + hi)
    a, b = proj < mid, proj >= mid
    frac = float(min(a.mean(), b.mean()))
    if frac < 0.12 or ev[1] < 1.8 * max(ev[0], 1e-9):
        return None
    q = 0.5 * (qs[a].mean(axis=0) + qs[b].mean(axis=0))
    px = 0.5 * (uv[a].mean(axis=0) + uv[b].mean(axis=0))
    return {"q": q, "qs": qs, "n": int(len(qs)), "px": px, "lobe_frac": round(frac, 3)}




def fit_plane(P, tol=0.003, iters=150, seed=0, min_cos=0.95):
    """Dominant near-horizontal plane z = a x + b y + c; returns (coef, inlier_fraction) or None."""
    P = np.asarray(P, float)
    if len(P) < 50:
        return None
    rng = np.random.default_rng(seed)
    sub = P[rng.choice(len(P), min(len(P), 4000), replace=False)]
    best = None
    for _ in range(iters):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        L = np.linalg.norm(nrm)
        if L < 1e-12:
            continue
        nrm = nrm / L
        if abs(nrm[2]) < min_cos:
            continue
        cnt = int((np.abs((sub - a) @ nrm) < tol).sum())
        if best is None or cnt > best[0]:
            best = (cnt, a, nrm)
    if best is None:
        return None
    _, a0, n0 = best
    inl = np.abs((P - a0) @ n0) < tol
    X = np.c_[P[inl, 0], P[inl, 1], np.ones(int(inl.sum()))]
    coef, *_ = np.linalg.lstsq(X, P[inl, 2], rcond=None)
    return coef, float(inl.mean())


def plane_z(coef, x, y):
    return coef[0] * np.asarray(x) + coef[1] * np.asarray(y) + coef[2]


def height_map(depth, cmap, plane=None):
    """Scene points and heights above the table plane for every head-depth pixel.

    ``plane`` re-uses an earlier table fit (the table does not move); otherwise it is fitted.
    """
    if depth is None:
        return None
    depth = np.asarray(depth, float)
    if depth.ndim == 3:
        depth = depth[..., 0]
    H, W = depth.shape
    vv, uu = np.mgrid[0:H, 0:W].astype(float)
    valid = np.isfinite(depth) & (depth > 0)
    P = np.full((H, W, 3), np.nan)
    P[valid] = cmap.world(uu[valid], vv[valid], depth[valid])
    inl = None
    if plane is None:
        pl = fit_plane(P[valid])
        if pl is None:
            return None
        plane, inl = pl
    h = np.full((H, W), np.nan)
    pv = P[valid]
    h[valid] = pv[:, 2] - plane_z(plane, pv[:, 0], pv[:, 1])
    return {"P": P, "h": h, "valid": valid, "plane": np.asarray(plane, float), "plane_inlier": inl}


def _rect(xy):
    """minAreaRect of xy points (metres): centre, sorted dims, yaw of one side in degrees (mod 90), corners."""
    r = cv2.minAreaRect((np.asarray(xy) * 1000.0).astype(np.float32))
    box = cv2.boxPoints(r) / 1000.0
    e = box[1] - box[0]
    yaw = math.degrees(math.atan2(e[1], e[0]))
    yaw = (yaw + 45.0) % 90.0 - 45.0
    return np.array(r[0], float) / 1000.0, sorted(float(v) / 1000.0 for v in r[1]), yaw, box


def _cell_area(xy, cell=0.003):
    if len(xy) == 0:
        return 0.0
    return len(np.unique(np.floor(np.asarray(xy) / cell).astype(np.int64), axis=0)) * cell * cell


def plateaus(hm, lo=0.003, hi=0.12, step_tol=0.0035, min_px=30, avoid=(), avoid_r=0.05):
    """Flat object surfaces above the table.

    A pixel is an edge if the heights in its 5x5 neighbourhood span more than ``step_tol``;
    the remaining object pixels split into 4-connected flat patches.  Each patch reports its
    height, top rectangle in scene xy, fill ratio and the level of the flat surface around it.
    ``avoid`` are scene points (the visible fingers of each arm): patches near them are excluded.
    """
    h, valid, P = hm["h"], hm["valid"], hm["P"]
    hz = np.nan_to_num(h, nan=0.0)
    k5 = np.ones((5, 5), np.uint8)
    hmax = cv2.dilate(np.where(valid, hz, -1.0).astype(np.float32), k5)
    hmin = cv2.erode(np.where(valid, hz, 1.0).astype(np.float32), k5)
    edge = (hmax - hmin) > step_tol
    obj = valid & (hz > lo) & (hz < hi)
    flat = obj & ~edge
    flat_all = valid & ~edge
    n, lab, st, _ = cv2.connectedComponentsWithStats(flat.astype(np.uint8), connectivity=4)
    Hh, Ww = h.shape
    avoid = [np.asarray(a, float) for a in avoid]
    out = []
    for i in range(1, n):
        x0, y0, w, hh, area_px = st[i]
        if area_px < min_px:
            continue
        m = lab == i
        hmed = float(np.median(hz[m]))
        mu = m.astype(np.uint8)
        grow = (cv2.dilate(mu, k5) > 0) & obj & (np.abs(hz - hmed) < 0.004)
        pts = P[grow]
        ctr, dims, yaw, box = _rect(pts[:, :2])
        area = _cell_area(pts[:, :2])
        fill = area / max(dims[0] * dims[1], 1e-8)
        r = int(max(4, min(25, 0.35 * math.sqrt(area_px))))
        ring = (cv2.dilate(mu, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0) & ~grow & flat_all
        ring_h = hz[ring]
        lower = ring_h[ring_h < hmed - 0.004]
        sup = float(np.median(lower)) if len(lower) >= 10 else 0.0
        border = bool(x0 <= 1 or y0 <= 1 or x0 + w >= Ww - 1 or y0 + hh >= Hh - 1)
        near = min((float(np.linalg.norm(ctr - a[:2])) for a in avoid), default=9.0)
        out.append(
            {
                "id": len(out),
                "h": hmed,
                "z": float(np.median(pts[:, 2])),
                "xy": ctr,
                "dims": dims,
                "side": 0.5 * (dims[0] + dims[1]),
                "yaw": yaw,
                "box": box,
                "area": area,
                "fill": fill,
                "sup": sup,
                "px": int(area_px),
                "bbox_px": [int(x0), int(y0), int(w), int(hh)],
                "border": border,
                "near_finger": round(near, 3),
                "excluded": bool(border or near < avoid_r),
                "pix": np.nonzero(m),
            }
        )
    return out


OBJ_S_MIN = 120
OBJ_V_MIN = 110


def to_hsv(rgb):
    return cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2HSV)


def colored_top(p, hsv):
    """True unless the patch's own RGB pixels are dark (robot) or pale (mat, table)."""
    pix = p.get("pix")
    if hsv is None or pix is None or len(pix[0]) == 0:
        return True
    return float(np.median(hsv[..., 1][pix])) >= OBJ_S_MIN and float(np.median(hsv[..., 2][pix])) >= OBJ_V_MIN


def ref_hsv(ps, hsv):
    """Hue (circular mean), saturation and value of the given patches' pixels."""
    idx = [p["pix"] for p in ps if p.get("pix") is not None and len(p["pix"][0])]
    if hsv is None or not idx:
        return None
    hh = np.concatenate([hsv[..., 0][i] for i in idx]).astype(float) * (np.pi / 90.0)
    hue = (math.degrees(math.atan2(np.mean(np.sin(hh)), np.mean(np.cos(hh)))) / 2.0) % 180.0
    S = np.concatenate([hsv[..., 1][i] for i in idx])
    Vv = np.concatenate([hsv[..., 2][i] for i in idx])
    return [round(hue, 1), float(np.median(S)), float(np.median(Vv))]


def ray_xy(cmap, u, v, z):
    """Scene xy where the head-camera rays through pixels (u, v) reach scene height ``z``."""
    r = np.stack([u, v, np.ones_like(u)], axis=-1).astype(float) @ cmap.A.T
    d = (z - cmap.t[2]) / r[..., 2]
    return (r * d[..., None] + cmap.t)[..., :2]


def rgb_cubes(rgb, hm, cmap, ref, min_px=40, hue_tol=6.0):
    """Cube candidates from colour (``ref``: hue/sat/value learned from the two initial cubes).

    Each blob of cube colour (button cap removed) gives one plateau-like record.  Its xy is the median
    head-depth point of the bright top-face pixels (same frame as the depth plateaus); its yaw and dims
    come from those pixels' camera rays cut at the top height, so the sharp RGB edges set the yaw.
    """
    if rgb is None or hm is None or ref is None or cmap is None:
        return []
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[:2] != hm["h"].shape:
        return []
    hsv = to_hsv(rgb).astype(np.int16)
    dh = np.abs(hsv[..., 0] - ref[0])
    dh = np.minimum(dh, 180 - dh)
    m = (dh <= hue_tol) & (hsv[..., 1] >= max(OBJ_S_MIN, 0.7 * ref[1])) & (hsv[..., 2] >= max(OBJ_V_MIN, 0.6 * ref[2]))
    m &= ~cap_mask(rgb) & hm["valid"]
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    hz, P = hm["h"], hm["P"]
    out = []
    for i in range(1, n):
        if st[i, 4] < min_px:
            continue
        sel = lab == i
        ok = sel & np.isfinite(hz)
        if ok.sum() < min_px // 2:
            continue
        htop = float(np.percentile(hz[ok], 90))
        if htop < 0.012:
            continue
        top = ok & (hsv[..., 2] >= np.percentile(hsv[..., 2][sel], 50))
        if top.sum() < 10:
            top = ok
        xy = np.median(P[top][:, :2], axis=0)
        vs, us = np.nonzero(top)
        z = float(plane_z(hm["plane"], xy[0], xy[1])) + htop
        _, dims, yaw, box = _rect(ray_xy(cmap, us, vs, z))
        x0, y0, w, hh = (int(v) for v in st[i, :4])
        out.append({"id": -2, "h": htop, "z": z, "xy": xy, "dims": dims, "side": 0.5 * (dims[0] + dims[1]),
                    "yaw": yaw, "box": box, "area": _cell_area(P[top][:, :2]), "fill": 1.0, "sup": 0.0,
                    "px": int(st[i, 4]), "bbox_px": [x0, y0, w, hh], "border": False, "near_finger": 9.0,
                    "excluded": False, "rgb": True})
    return out


def cube_like(p, side=None, h_top=None):
    d0, d1 = p["dims"]
    if p["excluded"] or d0 < 0.012 or d1 > 0.12 or d1 / max(d0, 1e-6) > 1.4 or p["fill"] < 0.6 or p["h"] < 0.012:
        return False
    if side is not None and not (0.6 * side <= p["side"] <= 1.45 * side):
        return False
    if h_top is not None and abs(p["h"] - h_top) > 0.015:
        return False
    return True


LOOSE_RATIO = 2.0
LOOSE_MIN_SEP = 0.03


def loose_cube(p):
    d0, d1 = p["dims"]
    return (not p["excluded"] and d0 >= 0.012 and d1 <= 0.06 and d1 / max(d0, 1e-6) <= LOOSE_RATIO
            and p["fill"] >= 0.5 and p["h"] >= 0.012)


def cap_mask(rgb):
    """Pixels of the orange button cap."""
    hsv = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2HSV)
    m = (hsv[..., 0] >= 3) & (hsv[..., 0] <= 15) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 190)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def rgb_caps(rgb, hm, min_px=150):
    """Button-cap candidates from colour: one plateau-like record per large cap-coloured blob."""
    if rgb is None or hm is None:
        return []
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[:2] != hm["h"].shape:
        return []
    m = cap_mask(rgb) & hm["valid"]
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if st[i, 4] < min_px:
            continue
        sel = lab == i
        h = hm["h"][sel]
        P = hm["P"][sel]
        ok = np.isfinite(h)
        if ok.sum() < min_px:
            continue
        htop = float(np.percentile(h[ok], 90))
        if htop < 0.008:
            continue
        pts = P[ok & (h >= 0.6 * htop)]
        _, dims, yaw, box = _rect(pts[:, :2])
        x0, y0, w, hh = (int(v) for v in st[i, :4])
        out.append({"id": -1, "h": htop, "z": float(np.median(pts[:, 2])), "xy": np.median(pts[:, :2], axis=0),
                    "dims": dims, "side": 0.5 * (dims[0] + dims[1]), "yaw": yaw, "box": box,
                    "area": _cell_area(pts[:, :2]), "fill": 1.0, "sup": 0.0, "px": int(st[i, 4]),
                    "bbox_px": [x0, y0, w, hh], "border": False, "near_finger": 9.0, "excluded": False})
    return out


MAT_HUE_TOL = 8
MAT_SV_TOL = 40
MAT_FIT_RMS = 0.004
MAT_MAX_SHIFT = 0.025


def rgb_mat_centre(rgb, hm, cmap, mat, ref_d=None):
    """(record, None) with the scene xy / diameter of ``mat``'s disc in the head RGB, or (None, reason)."""
    if rgb is None or hm is None or cmap is None or mat is None or mat.get("pix") is None:
        return None, "no_input"
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[:2] != hm["h"].shape:
        return None, "shape"
    pix = mat["pix"]
    if len(pix[0]) < 30:
        return None, "few_plateau_px"
    hsv = to_hsv(rgb).astype(np.int16)
    ref = np.median(hsv[pix], axis=0)
    dh = np.abs(hsv[..., 0] - ref[0])
    dh = np.minimum(dh, 180 - dh)
    m = (dh <= MAT_HUE_TOL) & (np.abs(hsv[..., 1] - ref[1]) <= MAT_SV_TOL) & (np.abs(hsv[..., 2] - ref[2]) <= MAT_SV_TOL)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ids, cnt = np.unique(lab[pix], return_counts=True)
    keep = [(c, i) for i, c in zip(ids, cnt) if i != 0]
    if not keep:
        return None, "no_colour_blob"
    i = max(keep)[1]
    if not 0.8 * len(pix[0]) <= st[i, 4] <= 3.0 * len(pix[0]):
        return None, "blob_size"
    cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=len)[:, 0, :].astype(float)
    if len(c) < 20:
        return None, "short_contour"
    z = float(plane_z(hm["plane"], mat["xy"][0], mat["xy"][1])) + float(mat["h"])
    xy = ray_xy(cmap, c[:, 0], c[:, 1], z)
    M = np.c_[2.0 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(M, (xy ** 2).sum(axis=1), rcond=None)[0]
    ctr = sol[:2]
    r = float(math.sqrt(max(sol[2] + ctr @ ctr, 0.0)))
    rms = float(np.sqrt(np.mean((np.linalg.norm(xy - ctr, axis=1) - r) ** 2)))
    rec = {"xy": ctr, "diam": 2.0 * r, "rms": rms, "px": int(st[i, 4]), "plateau_px": int(len(pix[0]))}
    if rms > MAT_FIT_RMS:
        return None, "circle_rms"
    if ref_d is not None and not 0.75 * ref_d <= 2.0 * r <= 1.3 * ref_d:
        return None, "diameter"
    if float(np.linalg.norm(ctr - np.asarray(mat["xy"], float))) > MAT_MAX_SHIFT:
        return None, "shift"
    return rec, None


def classify_initial(plats, hm=None, rgb=None):
    """Pick the two cubes, the empty mat and the button among the plateaus.

    Cubes: the pair of square, well-filled top patches that are most alike (height, size) and
    rise above the surface around them by about their side.  Mats: wide low patches; the empty
    one is the mat whose rectangle holds no cube, with height and size like the occupied mats.
    Button: the largest cap-coloured blob near the mat row (``rgb_caps``, needs ``hm`` and ``rgb``),
    else the highest remaining compact patch.  Ambiguities are reported, never guessed silently.
    """
    out = {"cubes": [], "empty_mat": None, "button": None, "side": None, "notes": []}
    caps = rgb_caps(rgb, hm)

    def on_cap(p):
        return any(np.linalg.norm(p["xy"] - c["xy"]) < max(0.6 * c["side"], 0.015) for c in caps)

    cand = [p for p in plats if not p["excluded"]]
    cubes = [p for p in cand if cube_like(p) and not on_cap(p)]
    min_sep = 0.0
    hsv = None
    if rgb is not None and hm is not None and np.asarray(rgb).ndim == 3 and np.asarray(rgb).shape[:2] == hm["h"].shape:
        hsv = to_hsv(rgb)
        coloured = [p for p in cubes if colored_top(p, hsv)]
        if len(coloured) >= 2:
            dropped = [p["id"] for p in cubes if not any(p is c for c in coloured)]
            if dropped:
                out["notes"].append("rgb_veto_" + "_".join(str(i) for i in dropped))
            cubes = coloured
        else:
            loose = [p for p in cand if loose_cube(p) and not on_cap(p) and colored_top(p, hsv)]
            if len(loose) >= 2:
                out["notes"].append("rgb_loose_" + "_".join(str(p["id"]) for p in loose))
                cubes = loose
                min_sep = LOOSE_MIN_SEP
            else:
                out["notes"].append("rgb_veto_insufficient")
    best = None
    for i in range(len(cubes)):
        for j in range(i + 1, len(cubes)):
            a, b = cubes[i], cubes[j]
            if np.linalg.norm(a["xy"] - b["xy"]) < min_sep:
                continue
            score = abs(a["h"] - b["h"]) / 0.004 + abs(a["side"] - b["side"]) / 0.004
            for c in (a, b):
                score += 2.0 * abs((c["h"] - c["sup"]) - c["side"]) / c["side"]
                score += 2.0 * (c["dims"][1] / c["dims"][0] - 1.0) + 2.0 * (1.0 - min(1.0, c["fill"]))
            if best is None or score < best[0]:
                best = (score, a, b)
    if best is None:
        out["notes"].append("no_cube_pair")
        return out
    _, a, b = best
    out["cubes"] = [a, b]
    out["cube_score"] = round(float(best[0]), 3)
    out["cube_hsv"] = ref_hsv([a, b], hsv)
    side = 0.5 * (a["side"] + b["side"])
    h_top = 0.5 * (a["h"] + b["h"])
    out["side"] = side
    out["h_top"] = h_top
    out["mat_level"] = 0.5 * (a["sup"] + b["sup"])
    rest = [p for p in cand if p is not a and p is not b]
    cube_centre = 0.5 * (a["xy"] + b["xy"])
    mats = [p for p in rest if p["h"] < 0.6 * h_top and 1.1 * side <= p["dims"][1] < 0.30 and p["dims"][0] >= 0.8 * side
            and np.linalg.norm(p["xy"] - cube_centre) <= 0.25 and not on_cap(p)]

    def holds_cube(m):
        return any(np.linalg.norm(m["xy"] - c["xy"]) < 0.5 * m["dims"][0] for c in (a, b))

    occ = [m for m in mats if holds_cube(m)]
    free = [m for m in mats if not holds_cube(m)]
    out["occupied_mats"] = occ
    ref_dim = float(np.mean([m["dims"][1] for m in occ])) if occ else None
    ref_h = out["mat_level"] if out["mat_level"] > 0.003 else (float(np.mean([m["h"] for m in occ])) if occ else None)
    scored = []
    for m in free:
        cost = 0.0
        if ref_h is not None:
            cost += abs(m["h"] - ref_h) / 0.004
        if ref_dim is not None:
            cost += abs(m["dims"][1] - ref_dim) / max(ref_dim, 1e-3)
        cost += 0.5 * abs(m["dims"][1] / max(m["dims"][0], 1e-6) - 1.0)
        scored.append((cost, m))
    if scored:
        scored.sort(key=lambda x: x[0])
        out["empty_mat"] = scored[0][1]
        out["mat_cost"] = round(float(scored[0][0]), 3)
        if len(scored) > 1 and scored[1][0] - scored[0][0] < 0.5:
            out["notes"].append("empty_mat_ambiguous")
    else:
        out["notes"].append("empty_mat_not_found")
    used = set(id(m) for m in mats)
    row = [a["xy"], b["xy"]] + ([out["empty_mat"]["xy"]] if out["empty_mat"] is not None else [])
    centre = np.mean(row, axis=0)
    near = sorted((c for c in caps if np.linalg.norm(c["xy"] - centre) <= 0.25), key=lambda c: -c["px"])
    if near:
        out["button"] = near[0]
        out["notes"].append("rgb_button" if len(near) == 1 else f"rgb_button_candidates_{len(near)}")
        return out
    btn = []
    for p in rest:
        if id(p) in used or p["dims"][1] > 0.10 or p["area"] < 4.0e-4 or p["fill"] < 0.6 or p["h"] < 0.008:
            continue
        dist = float(np.linalg.norm(p["xy"] - centre))
        if dist > 0.25:
            continue
        btn.append((dist - 0.5 * math.sqrt(p["area"]), p))
    if btn:
        btn.sort(key=lambda x: x[0])
        out["button"] = btn[0][1]
        if len(btn) > 1:
            out["notes"].append(f"button_candidates_{len(btn)}")
    else:
        out["notes"].append("button_not_found")
    return out


def brief(p):
    if p is None:
        return None
    return {
        "id": p["id"],
        "xy": np.round(p["xy"], 4).tolist(),
        "h": round(p["h"], 4),
        "dims": [round(v, 4) for v in p["dims"]],
        "yaw": round(p["yaw"], 1),
        "fill": round(p["fill"], 2),
        "sup": round(p["sup"], 4),
        "px": p["px"],
        "excluded": p["excluded"],
        "bbox_px": p["bbox_px"],
    }


def draw(img_bgr, cmap, plats, tags=None):
    """Overlay plateau rectangles (projected back through the camera map) on a BGR head image."""
    colours = {"cube": (0, 255, 0), "mat": (255, 0, 255), "empty": (255, 128, 0), "button": (0, 255, 255)}
    tags = tags or {}
    for p in plats:
        kind = tags.get(p["id"])
        col = colours.get(kind, (128, 128, 128))
        u, v, _ = cmap.image(np.c_[p["box"], np.full(len(p["box"]), p["z"])])
        pts = np.stack([u, v], axis=1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img_bgr, [pts], True, col, 1 if kind is None else 2)
    return img_bgr




def finger_mask(pairs, thr=0.004):
    """Wrist-image pixels a finger occupies in either gripper state, from (depth_open, depth_closed) pairs."""
    m = None
    for a, b in pairs:
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        ch = ok & (np.abs(a - b) > thr)
        m = ch if m is None else (m | ch)
    if m is None:
        return None
    return cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0


def hold_check(d_grasp, d_lift, lift, fmask=None, win=(0.25, 0.75, 0.35, 1.0)):
    """Did the closed gripper carry something up?

    Compares the wrist depth at the grasp pose with the depth after lifting by ``lift`` metres.
    Whatever moves with the gripper keeps its depth; the table and a dropped cube recede by about
    ``lift``.  Finger pixels (``fmask``) are ignored.  Returns (held, stats).
    """
    if d_grasp is None or d_lift is None:
        return None, {"why": "no_wrist_depth"}
    a = np.asarray(d_grasp, float)
    b = np.asarray(d_lift, float)
    H, W = a.shape[:2]
    u0, u1, v0, v1 = int(win[0] * W), int(win[1] * W), int(win[2] * H), int(win[3] * H)
    m = np.zeros((H, W), bool)
    m[v0:v1, u0:u1] = True
    m &= np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if fmask is not None and fmask.shape == m.shape:
        m &= ~fmask
    if m.sum() < 200:
        return None, {"why": "window_empty", "n": int(m.sum())}
    dz = (b - a)[m]
    static = np.abs(dz) < 0.25 * lift
    near = a[m] < np.percentile(a[m], 30) + 0.01
    frac_static = float(static.mean())
    frac_static_near = float(static[near].mean()) if near.any() else 0.0
    stats = {
        "n": int(m.sum()),
        "static": round(frac_static, 3),
        "static_near": round(frac_static_near, 3),
        "dz_med": round(float(np.median(dz)), 4),
        "near_depth": round(float(np.median(a[m][near])), 4) if near.any() else None,
    }
    return frac_static_near > 0.6 and frac_static > 0.15, stats
