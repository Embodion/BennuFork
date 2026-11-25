"""Tabletop perception from one head RGB-D frame in an arm's ee-target space."""

import cv2
import numpy as np

from .variant import V

CELL = 0.004
TOOL_HMIN = 0.02


def fit_table_plane(X, iters=300, tol=0.004, seed=0):
    """Largest near-horizontal plane z = a x + b y + c."""
    pts = X.reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 100:
        return None
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(len(pts), size=min(len(pts), 25000), replace=False)]
    best, best_n = None, -1
    for _ in range(iters):
        p = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if abs(n[2]) < 0.95:
            continue
        k = int((np.abs((sub - p[0]) @ n) < tol).sum())
        if k > best_n:
            best_n, best = k, (n, p[0])
    if best is None:
        return None
    n, p0 = best
    inl = sub[np.abs((sub - p0) @ n) < tol]
    A = np.c_[inl[:, 0], inl[:, 1], np.ones(len(inl))]
    coef, *_ = np.linalg.lstsq(A, inl[:, 2], rcond=None)
    return coef


def height_map(X, coef):
    a, b, c = coef
    h = (X[..., 2] - (a * X[..., 0] + b * X[..., 1] + c)) / np.sqrt(1 + a * a + b * b)
    return h


def _cells(xy):
    c = np.unique(np.floor(xy / CELL).astype(np.int64), axis=0)
    return (c + 0.5) * CELL


def _main_xy_cluster(P, hh, min_keep=0.6):
    """Keep the points of the largest xy-connected cluster on the footprint grid.

    Image-connected pixels can back-project far apart (depth edges, a fit that is
    slightly off at the edge of the calibrated volume); those stray points would
    stretch the footprint.  If the main cluster holds < ``min_keep`` of the
    points the component is genuinely spread out and is left as is."""
    if len(P) < 10:
        return P, hh
    ij = np.floor(P[:, :2] / CELL).astype(np.int64)
    lo = ij.min(0)
    ij -= lo
    size = ij.max(0) + 1
    if size[0] * size[1] > 4_000_000:
        return P, hh
    grid = np.zeros((int(size[0]), int(size[1])), np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(grid, connectivity=8)
    if n <= 2:
        return P, hh
    pl = lab[ij[:, 0], ij[:, 1]]
    counts = np.bincount(pl, minlength=n)
    counts[0] = 0
    main = int(np.argmax(counts))
    keep = pl == main
    if keep.mean() < min_keep:
        return P, hh
    return P[keep], hh[keep]


class Obj:
    def __init__(self, idx, mask, X, h, rgb):
        self.idx = idx
        self.mask = mask
        vs, us = np.nonzero(mask)
        self.uv = np.array([us.mean(), vs.mean()])
        self.npx = int(len(us))
        P = X[vs, us]
        hh = h[vs, us]
        good = np.isfinite(P).all(1)
        P, hh = P[good], hh[good]
        P, hh = _main_xy_cluster(P, hh)
        self.P, self.h = P, hh
        self.hmax = float(np.percentile(hh, 95)) if len(hh) else 0.0
        self.cells = _cells(P[:, :2]) if len(P) else np.zeros((0, 2))
        self.area = len(self.cells) * CELL * CELL
        self.centroid = self.cells.mean(0) if len(self.cells) else np.zeros(2)
        if len(self.cells) >= 3:
            (cx, cy), (w, l), ang = cv2.minAreaRect(self.cells.astype(np.float32) * 1000.0)
            w, l = w / 1000.0 + CELL, l / 1000.0 + CELL
            if w > l:
                w, l, ang = l, w, ang + 90.0
            self.rect = (np.array([cx, cy]) / 1000.0, float(w), float(l), float(ang))
        else:
            self.rect = (self.centroid, CELL, CELL, 0.0)
        self.rgb = rgb[vs, us].mean(0) if rgb is not None else np.zeros(3)
        self.kind = "unknown"
        self.touches_edge = False

    @property
    def width(self):
        return self.rect[1]

    @property
    def length(self):
        return self.rect[2]

    def axis(self):
        """Unit principal axis of the footprint (xy) and the perpendicular."""
        c = self.cells - self.cells.mean(0)
        if len(c) < 3:
            return np.array([1.0, 0.0]), np.array([0.0, 1.0])
        w, v = np.linalg.eigh(c.T @ c)
        a = v[:, 1]
        return a, np.array([-a[1], a[0]])

    def info(self):
        return {
            "kind": self.kind,
            "xy": np.round(self.centroid, 4).tolist(),
            "uv": np.round(self.uv, 1).tolist(),
            "npx": self.npx,
            "area_cm2": round(self.area * 1e4, 1),
            "w": round(self.width, 3),
            "l": round(self.length, 3),
            "ang": round(self.rect[3], 1),
            "hmax": round(self.hmax, 4),
            "rgb": np.round(self.rgb).astype(int).tolist(),
            "edge": bool(self.touches_edge),
            "top_wl": getattr(self, "top_wl", None),
        }


def top_rect(o, frac=0.75):
    """(w, l) of the top face (points above ``frac`` of the height): planar, so
    free of the height-dependent shear a slightly-off camera fit gives side faces."""
    top = o.P[o.h > frac * o.hmax] if len(o.P) else o.P
    if len(top) < 4:
        return o.width, o.length
    c = _cells(top[:, :2])
    if len(c) < 3:
        return o.width, o.length
    (_, _), (w, l_), _ = cv2.minAreaRect(c.astype(np.float32) * 1000.0)
    w, l_ = w / 1000.0 + CELL, l_ / 1000.0 + CELL
    return min(w, l_), max(w, l_)


def is_cube_like(o):
    if not (0.008 <= o.hmax <= 0.09 and o.area <= 0.006):
        return False
    w, l_ = top_rect(o)
    o.top_wl = (round(w, 3), round(l_, 3))
    return 0.012 <= w and l_ <= 0.075 and l_ / max(w, 1e-6) <= 1.8


class Scene:
    def __init__(self, rgb, depth, fit, side="left", min_px=25, h_obj=0.007, h_max=0.12):
        self.side = side
        self.rgb = None if rgb is None else np.asarray(rgb)[..., :3]
        self.X = fit.cloud(depth, side)
        self.coef = fit_table_plane(self.X)
        self.ok = self.coef is not None
        self.objs = []
        if not self.ok:
            return
        self.h = height_map(self.X, self.coef)
        valid = np.isfinite(self.h)
        table = (valid & (np.abs(self.h) < 0.005)).astype(np.uint8)
        table = cv2.morphologyEx(table, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(table, connectivity=8)
        if n <= 1:
            self.ok = False
            return
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        tmask = (lab == big).astype(np.uint8)
        cnts, _ = cv2.findContours(tmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(tmask)
        if cnts:
            hull = cv2.convexHull(np.concatenate(cnts, axis=0))
            cv2.fillConvexPoly(filled, hull, 1)
        self.table_mask = tmask > 0
        self.filled = filled > 0
        objm = (self.filled & valid & (self.h > h_obj) & (self.h < h_max)).astype(np.uint8)
        objm = cv2.morphologyEx(objm, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(objm, connectivity=8)
        border = cv2.dilate((~self.filled).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        H, W = objm.shape
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_px:
                continue
            m = lab == i
            o = Obj(i, m, self.X, self.h, self.rgb)
            if len(o.cells) < 3:
                continue
            x0, y0, w, hgt = stats[i, :4]
            o.touches_edge = bool((m & border).any()) or x0 == 0 or y0 == 0 or x0 + w >= W or y0 + hgt >= H
            self.objs.append(o)
        self.classify()

    def classify(self):
        edge_out = bool(V.get("edge_not_task"))
        for o in self.objs:
            if o.hmax > 0.2 or (len(o.h) and np.median(o.h) > 0.12) or (o.touches_edge and o.hmax > 0.12):
                o.kind = "robot"
            elif edge_out and o.touches_edge:
                o.kind = "edge"
            elif is_cube_like(o):
                o.kind = "cube"
        big = [o for o in self.objs if o.kind == "unknown" and o.area > 0.003 and o.hmax >= TOOL_HMIN]
        if len(big) == 1 and self.rgb is not None:
            parts = self._color_split(big[0])
            if parts:
                self.objs.remove(big[0])
                self.objs.extend(parts)
                big = parts
                self.split_note = {"split": "color", "areas_cm2": [round(p.area * 1e4, 1) for p in parts]}
        big.sort(key=lambda o: o.area / max(o.length, 1e-6), reverse=True)
        if big:
            big[0].kind = "dustpan"
        if len(big) > 1:
            cand = [o for o in big[1:] if o.length > 0.12]
            if cand:
                max(cand, key=lambda o: o.length).kind = "broom"
        cubes = [o for o in self.objs if o.kind == "cube"]
        if cubes:
            unit = float(np.median([c.area for c in cubes]))
            for o in list(self.objs):
                if o.kind != "unknown" or o.length > 0.16 or o.hmax > 0.09:
                    continue
                k = int(round(o.area / unit))
                if 2 <= k <= 5:
                    o.kind = "cubes_merged"
                    o.split = k

    def _color_split(self, o, min_area=0.004, min_dist=45.0):
        """Split one merged tool component (broom lying against the dustpan) by colour (k=2)."""
        vs, us = np.nonzero(o.mask)
        if len(vs) < 200:
            return None
        cols = self.rgb[vs, us].astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        cv2.setRNGSeed(0)
        _, lab, cen = cv2.kmeans(cols, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        if float(np.linalg.norm(cen[0] - cen[1])) < min_dist:
            return None
        parts = []
        for k in range(2):
            m = np.zeros_like(o.mask)
            m[vs[lab.ravel() == k], us[lab.ravel() == k]] = True
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, cl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            if n <= 1:
                return None
            big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            ob = Obj(o.idx * 10 + k, cl == big, self.X, self.h, self.rgb)
            if ob.area < min_area:
                return None
            parts.append(ob)
        return parts

    def of(self, kind):
        return [o for o in self.objs if o.kind == kind]

    def first(self, kind):
        lst = self.of(kind)
        return max(lst, key=lambda o: o.area) if lst else None

    def summary(self):
        return {
            "ok": self.ok,
            "split": getattr(self, "split_note", None),
            "plane": None if not self.ok else np.round(self.coef, 5).tolist(),
            "objs": [o.info() for o in self.objs],
        }




def cube_grasp(o):
    """Top-face centre (xy), face angle (deg, mod 90) and height of a cube component."""
    top = o.P[o.h > 0.6 * o.hmax] if len(o.P) else o.P
    if len(top) < 5:
        top = o.P
    xy = top[:, :2].mean(0)
    cells = _cells(top[:, :2])
    ang = o.rect[3]
    if len(cells) >= 4:
        ang = cv2.minAreaRect(cells.astype(np.float32) * 1000.0)[2]
    return xy, float(ang % 90.0), o.hmax


def split_cubes(o, k, seed=0):
    """Split a merged component into k cube-sized parts: list of (xy, angle, height)."""
    pts = o.P[o.h > 0.5 * o.hmax][:, :2].astype(np.float32)
    if len(pts) < k * 4:
        return []
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    cv2.setRNGSeed(seed)
    _, lab, cen = cv2.kmeans(pts, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    out = []
    for j in range(k):
        sel = pts[lab.ravel() == j]
        ang = cv2.minAreaRect(sel * 1000.0)[2] if len(sel) >= 4 else 0.0
        out.append((cen[j].astype(float), float(ang % 90.0), o.hmax))
    return out


def dustpan_target(o):
    """Drop point in the wide (pan) part of the dustpan footprint.

    Returns dict with target xy, pan polygon (xy hull), floor and rim heights.
    """
    a, b = o.axis()
    c0 = o.cells.mean(0)
    s = (o.cells - c0) @ a
    t = (o.cells - c0) @ b
    bins = np.floor(s / 0.01).astype(int)
    widths = {}
    for k in np.unique(bins):
        tt = t[bins == k]
        widths[k] = tt.max() - tt.min() + CELL
    wcell = np.array([widths[k] for k in bins])
    wmax = wcell.max()
    pan = wcell >= 0.6 * wmax
    neg = wcell[s < 0].mean() if (s < 0).any() else 0
    pos = wcell[s >= 0].mean() if (s >= 0).any() else 0
    side_sel = (s >= 0) if pos >= neg else (s < 0)
    if (pan & side_sel).sum() >= 10:
        pan &= side_sel
    pc = o.cells[pan]
    target = pc.mean(0)
    hull = cv2.convexHull((pc * 1000).astype(np.float32)).reshape(-1, 2) / 1000.0
    d = np.linalg.norm(o.P[:, :2] - target, axis=1)
    near = o.h[d < 0.03]
    floor = float(np.percentile(near, 20)) if len(near) > 5 else float(np.percentile(o.h, 20))
    return {
        "xy": target,
        "hull": hull,
        "floor": floor,
        "rim": float(np.percentile(o.h, 97)),
        "axis": a,
        "pan_width": float(wmax),
        "extent_x": (float(o.cells[:, 0].min()), float(o.cells[:, 0].max())),
    }


def broom_grasp(o):
    """Grasp point on the narrow (handle) half of a broom footprint and the handle direction."""
    a, b = o.axis()
    c0 = o.cells.mean(0)
    s = (o.cells - c0) @ a
    t = (o.cells - c0) @ b
    bins = np.floor(s / 0.01).astype(int)
    keys = np.unique(bins)
    width = {k: (t[bins == k].max() - t[bins == k].min() + CELL) for k in keys}
    neg = np.mean([width[k] for k in keys if k < 0] or [1.0])
    pos = np.mean([width[k] for k in keys if k >= 0] or [1.0])
    handle_sign = 1.0 if pos < neg else -1.0
    hs = s * handle_sign
    sel = (hs > 0.15 * hs.max()) & (hs < 0.7 * hs.max())
    if sel.sum() < 3:
        sel = hs > 0
    xy = o.cells[sel].mean(0)
    d = np.linalg.norm(o.P[:, :2] - xy, axis=1)
    hh = o.h[d < 0.015]
    hgt = float(np.percentile(hh, 90)) if len(hh) > 3 else o.hmax
    return {
        "xy": xy,
        "axis_deg": float(np.degrees(np.arctan2(a[1], a[0]))),
        "h": hgt,
        "extent_x": (float(o.cells[:, 0].min()), float(o.cells[:, 0].max())),
    }


def point_in_poly(p, poly, margin=0.0):
    if poly is None or len(poly) < 3:
        return False
    r = cv2.pointPolygonTest((np.asarray(poly) * 1000).astype(np.float32), (float(p[0] * 1000), float(p[1] * 1000)), True)
    return r >= -margin * 1000




def _width_profile(o, bin_m=0.01):
    a, b = o.axis()
    c0 = o.cells.mean(0)
    s = (o.cells - c0) @ a
    t = (o.cells - c0) @ b
    bins = np.floor(s / bin_m).astype(int)
    width = {}
    for k in np.unique(bins):
        tt = t[bins == k]
        width[k] = tt.max() - tt.min() + CELL
    wcell = np.array([width[k] for k in bins])
    return a, c0, s, t, wcell


def broom_model(o):
    """Head (wide end) and handle (narrow end) of a broom footprint.

    ``axis`` points from the head centre toward the handle end.  Distances are
    measured along it from the head centre.
    """
    a, c0, s, t, w = _width_profile(o)
    wmax = w.max()
    neg = w[s < 0].mean() if (s < 0).any() else 0.0
    pos = w[s >= 0].mean() if (s >= 0).any() else 0.0
    head_sign = 1.0 if pos > neg else -1.0
    head = (w >= 0.5 * wmax) & (s * head_sign > 0)
    if head.sum() < 5:
        head = s * head_sign > 0.5 * (s * head_sign).max()
    hc = o.cells[head].mean(0)
    axis = -a * head_sign
    along = (o.cells - hc) @ axis
    head_half = float(np.abs((o.cells[head] - hc) @ axis).max()) + CELL / 2
    handle_end = float(along.max())
    hdl = (along > head_half + 0.01)
    d = np.linalg.norm(o.P[:, :2][:, None, :] - o.cells[hdl][None, ::7, :], axis=2).min(1) if hdl.sum() else None
    if d is not None:
        hh = o.h[d < 0.006]
        h_handle = float(np.percentile(hh, 90)) if len(hh) > 3 else o.hmax
    else:
        h_handle = o.hmax
    hd = o.P[np.linalg.norm(o.P[:, :2] - hc, axis=1) < 0.03]
    hz = (o.h[np.linalg.norm(o.P[:, :2] - hc, axis=1) < 0.03])
    return {
        "head_xy": hc,
        "axis": axis,
        "axis_deg": float(np.degrees(np.arctan2(axis[1], axis[0]))),
        "head_half": head_half,
        "head_width": float(wmax),
        "handle_len": max(0.0, handle_end - head_half),
        "length": handle_end + head_half,
        "h_handle": h_handle,
        "h_head": float(np.percentile(hz, 90)) if len(hz) > 3 else o.hmax,
        "n_head_pts": int(len(hd)),
    }


def broom_candidates(bm, n=7, min_remain=None):
    """Grasp candidates along the broom, farthest first, with the info needed to pick one.

    Each candidate is ``(xy, along, remain)`` on the broom centreline, ``along``
    measured from the head-centre edge.  Only points that keep at least
    ``min_remain`` of broom beyond them (for the second hand) are returned.
    """
    L = bm["head_half"] + 0.01 + bm["handle_len"]
    if min_remain is None:
        min_remain = max(0.08, 0.4 * L)
    out = []
    for i in range(n):
        a = L * (i + 0.5) / n
        out.append((bm["head_xy"] + bm["axis"] * a, float(a), float(L - a)))
    return [c for c in out if c[2] >= min_remain]


def broom_point(bm, frac):
    """Point on the handle at ``frac`` of the handle length from the head edge."""
    return bm["head_xy"] + bm["axis"] * (bm["head_half"] + 0.01 + frac * max(bm["handle_len"] - 0.02, 0.0))


def _end_widths(s, w, end=0.03):
    lo = w[s < s.min() + end]
    hi = w[s > s.max() - end]
    return (float(np.median(lo)) if len(lo) else 0.0), (float(np.median(hi)) if len(hi) else 0.0)


def pan_model(o):
    """Dustpan: pan centre, opening (entry) point and outward opening direction, handle grip point.

    The handle is the narrow end of the footprint (width compared over the last
    3 cm at each end; whole-half means are biased because the pan need not be
    centred in the footprint)."""
    a, c0, s, t, w = _width_profile(o)
    wmax = w.max()
    w_lo, w_hi = _end_widths(s, w)
    pan_sign = 1.0 if w_hi >= w_lo else -1.0
    sp = (o.P[:, :2] - c0) @ a
    hp_lo = o.h[sp < sp.min() + 0.03]
    hp_hi = o.h[sp > sp.max() - 0.03]
    zlo = float(np.percentile(hp_lo, 90)) if len(hp_lo) > 5 else 0.0
    zhi = float(np.percentile(hp_hi, 90)) if len(hp_hi) > 5 else 0.0
    kb = np.floor(sp / 0.01).astype(int)
    prof = {k: float(np.percentile(o.h[kb == k], 95)) for k in np.unique(kb) if (kb == k).sum() > 3}
    cue = "width"
    if prof:
        kwall = max(prof, key=prof.get)
        wall_s = (kwall + 0.5) * 0.01
        span_lo, span_hi = wall_s - sp.min(), sp.max() - wall_s
        if max(prof.values()) - min(zlo, zhi) > 0.015:
            pan_sign = 1.0 if span_hi < span_lo else -1.0
            near_lo = o.h[(sp < wall_s - 0.01) & (sp > wall_s - 0.05)]
            near_hi = o.h[(sp > wall_s + 0.01) & (sp < wall_s + 0.05)]
            m_lo = float(np.median(near_lo)) if len(near_lo) > 5 else 1.0
            m_hi = float(np.median(near_hi)) if len(near_hi) > 5 else 1.0
            w_near_lo = w[(s < wall_s - 0.01) & (s > wall_s - 0.05)]
            w_near_hi = w[(s > wall_s + 0.01) & (s < wall_s + 0.05)]
            wl = float(np.median(w_near_lo)) if len(w_near_lo) else 0.0
            wh = float(np.median(w_near_hi)) if len(w_near_hi) else 0.0
            score_hi = (wh - wl) + (m_lo - m_hi)
            pan_sign = 1.0 if score_hi >= 0 else -1.0
            cue = "wall"
    if V.get("pan_width_first") and max(w_lo, w_hi) > V["pan_wf_ratio"] * max(min(w_lo, w_hi), 1e-3):
        pan_sign = 1.0 if w_hi >= w_lo else -1.0
        cue = "width"
    o.pan_cue = {"cue": cue, "pan_sign": pan_sign, "w_ends": [round(w_lo, 3), round(w_hi, 3)],
                 "z_ends": [round(zlo, 3), round(zhi, 3)]}
    pan = (w >= 0.6 * wmax)
    side = s * pan_sign > -0.02
    if (pan & side).sum() >= 10:
        pan &= side
    pc = o.cells[pan]
    C = pc.mean(0)
    hull = cv2.convexHull((pc * 1000).astype(np.float32)).reshape(-1, 2) / 1000.0
    handle = (~pan) & (s * pan_sign < 0)
    v = a * pan_sign
    hp = o.cells[handle].mean(0) if handle.sum() >= 5 else None
    if V.get("pan_tip_grasp"):
        sv = (o.cells - o.cells.mean(0)) @ (a * pan_sign)
        smin = float(sv.min())
        sel = (sv >= smin + V["pan_tip_in"] - 0.01) & (sv <= smin + V["pan_tip_in"] + 0.01)
        if sel.sum() >= 3:
            hp = o.cells[sel].mean(0)
    ext = float(((pc - C) @ v).max())
    E = C + v * ext
    dC = np.linalg.norm(o.P[:, :2] - C, axis=1)
    near = o.h[dC < 0.03]
    floor = float(np.percentile(near, 20)) if len(near) > 5 else float(np.percentile(o.h, 20))
    hh = None
    if hp is not None:
        dh = np.linalg.norm(o.P[:, :2] - hp, axis=1)
        z = o.h[dh < 0.015]
        hh = float(np.percentile(z, 90)) if len(z) > 3 else None
    return {
        "xy": C,
        "entry": E,
        "out": v,
        "half_len": ext,
        "hull": hull,
        "floor": floor,
        "rim": float(np.percentile(o.h, 97)),
        "pan_width": float(wmax),
        "handle_xy": hp,
        "handle_h": hh,
        "handle_axis_deg": float(np.degrees(np.arctan2(v[1], v[0]))),
        "cue": getattr(o, "pan_cue", None),
        "extent_x": (float(o.cells[:, 0].min()), float(o.cells[:, 0].max())),
    }
