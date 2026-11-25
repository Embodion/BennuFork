"""Scene perception for solve_equation from the formal head camera (RGB + depth)."""

import itertools
import math

import cv2
import numpy as np

from . import geom as G

RES = 0.002
OBJ_MIN_H = 0.004
ARM_MIN_H = 0.075




def world_cloud(model, depth, is_right=0.5):
    xyz = model.cloud(depth, is_right=is_right)
    return xyz


def fit_world_plane(xyz, mask):
    """z = a x + b y + c over mask pixels (robust); returns (abc, inlier_frac, resid_m)."""
    pts = xyz[mask & np.isfinite(xyz[..., 2])]
    if len(pts) < 300:
        return None, 0.0, None
    rng = np.random.default_rng(0)
    if len(pts) > 20000:
        pts = pts[rng.choice(len(pts), 20000, replace=False)]
    A = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
    best, best_n = None, 0
    for _ in range(100):
        idx = rng.choice(len(pts), 3, replace=False)
        try:
            abc = np.linalg.solve(A[idx], pts[idx, 2])
        except np.linalg.LinAlgError:
            continue
        n = int((np.abs(A @ abc - pts[:, 2]) < 0.002).sum())
        if n > best_n:
            best, best_n = abc, n
    if best is None:
        return None, 0.0, None
    inl = np.abs(A @ best - pts[:, 2]) < 0.002
    abc, *_ = np.linalg.lstsq(A[inl], pts[inl, 2], rcond=None)
    res = float(np.sqrt(np.mean((A[inl] @ abc - pts[inl, 2]) ** 2)))
    return abc, float(inl.mean()), res


def height_map(xyz, plane):
    a, b, c = plane
    return xyz[..., 2] - (a * xyz[..., 0] + b * xyz[..., 1] + c)


def raster(xyz, h, img, valid, bounds=None, res=RES):
    """Top-down max-height raster of the scene: returns dict(hmax, rgb, origin, res, shape)."""
    m = valid & np.isfinite(h)
    pts = xyz[m]
    hv = h[m]
    cols = img[m]
    if bounds is None:
        lo = np.percentile(pts[:, :2], 1, axis=0) - 0.05
        hi = np.percentile(pts[:, :2], 99, axis=0) + 0.05
    else:
        lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    shape = (int(math.ceil((hi[1] - lo[1]) / res)) + 1, int(math.ceil((hi[0] - lo[0]) / res)) + 1)
    ix = ((pts[:, 0] - lo[0]) / res).astype(int)
    iy = ((pts[:, 1] - lo[1]) / res).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < shape[1]) & (iy < shape[0])
    ix, iy, hv, cols = ix[ok], iy[ok], hv[ok], cols[ok]
    hmax = np.full(shape, np.nan)
    order = np.argsort(hv)
    hmax[iy[order], ix[order]] = hv[order]
    rgb = np.zeros(shape + (3,), np.uint8)
    rgb[iy[order], ix[order]] = cols[order]
    k = np.ones((3, 3), np.float32)
    for _ in range(2):
        seen = np.isfinite(hmax)
        if seen.all() or not seen.any():
            break
        val = np.where(seen, hmax, 0.0).astype(np.float32)
        cnt = cv2.filter2D(seen.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)
        tot = cv2.filter2D(val, -1, k, borderType=cv2.BORDER_CONSTANT)
        hole = ~seen & (cnt >= 2)
        hmax[hole] = tot[hole] / cnt[hole]
        rgb_f = cv2.blur(rgb.astype(np.float32) * seen[..., None], (3, 3)) / np.maximum(cv2.blur(seen.astype(np.float32), (3, 3)), 1e-6)[..., None]
        rgb[hole] = rgb_f[hole].astype(np.uint8)
    return {"hmax": hmax, "rgb": rgb, "origin": lo, "res": res, "shape": shape}


def cell_to_xy(r, rc):
    rc = np.asarray(rc, float)
    return r["origin"] + (rc[..., ::-1] + 0.5) * r["res"]


def xy_to_cell(r, xy):
    xy = np.asarray(xy, float)
    return ((xy - r["origin"]) / r["res"]).astype(int)[..., ::-1]




def plateaus(r, min_area_m2=3e-4, max_area_m2=0.03, step_m=0.0025):
    """Flat regions above the table, split wherever the height steps by more than ``step_m``.

    A tile lying on a mat, a loose tile touching it and the mat's visible rim
    become separate plateaus.  Arm-height cells are excluded.
    """
    hm = np.nan_to_num(r["hmax"], nan=0.0).astype(np.float32)
    arm = hm > ARM_MIN_H
    arm = cv2.dilate(arm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    elev = (hm > OBJ_MIN_H) & ~arm
    edge = np.zeros_like(elev)
    for dy, dx in ((0, 1), (1, 0)):
        d = np.abs(hm - np.roll(np.roll(hm, -dy, 0), -dx, 1)) > step_m
        edge |= d
        edge |= np.roll(np.roll(d, dy, 0), dx, 1)
    flat = elev & ~edge
    n, lab, st, _ = cv2.connectedComponentsWithStats(flat.astype(np.uint8), connectivity=4)
    cell = r["res"] ** 2
    near_arm = cv2.dilate(arm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    out = []
    for i in range(1, n):
        a_cells = st[i, cv2.CC_STAT_AREA]
        area = a_cells * cell
        if area < min_area_m2 or area > max_area_m2:
            continue
        m = lab == i
        mg = (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & elev
        mg &= np.abs(hm - float(np.median(hm[m]))) < step_m
        hv = hm[m]
        top = float(np.median(hv))
        xy = cell_to_xy(r, np.argwhere(mg))
        (cx, cy), (w, h), ang = cv2.minAreaRect(xy.astype(np.float32))
        ring = (cv2.dilate(mg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~mg & np.isfinite(r["hmax"]) & ~arm
        rh = hm[ring]
        below = float(np.percentile(rh, 50)) if rh.size else 0.0
        out.append({
            "id": len(out), "area": float(mg.sum() * cell), "xy": np.array([cx, cy]), "top_xy": np.array([cx, cy]),
            "size": (float(max(w, h)), float(min(w, h))), "yaw": float(G.wrap90(ang)), "top_yaw": float(G.wrap90(ang)),
            "top": top, "top_area": float(mg.sum() * cell), "top_size": (float(max(w, h)), float(min(w, h))),
            "ring_h": below, "ring_frac_raised": float((rh > OBJ_MIN_H).mean()) if rh.size else 0.0,
            "fill": float(mg.sum() * cell / max(w * h, 1e-9)), "mask": mg,
            "touches_arm": bool((mg & near_arm).any()),
        })
    return out


def _split_merged(r, o, tile_area):
    """Split a plateau that is several touching tiles of equal height (distance-transform peaks + watershed)."""
    k = int(round(o["area"] / tile_area))
    if k < 2 or k > 4:
        return [o]
    m = o["mask"].astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    half_cells = 0.5 * math.sqrt(tile_area) / r["res"]
    peaks = (dist >= 0.6 * half_cells).astype(np.uint8)
    n, lab = cv2.connectedComponents(peaks, connectivity=8)
    if n - 1 < 2:
        return [o]
    markers = lab.astype(np.int32)
    markers[(m == 0)] = n
    vis = np.dstack([(255 * m).astype(np.uint8)] * 3)
    cv2.watershed(vis, markers)
    parts = []
    cell = r["res"] ** 2
    for i in range(1, n):
        mg = (markers == i) & (m > 0)
        if mg.sum() * cell < 0.4 * tile_area:
            continue
        xy = cell_to_xy(r, np.argwhere(mg))
        (cx, cy), (w, h), ang = cv2.minAreaRect(xy.astype(np.float32))
        q = dict(o)
        q.update(area=float(mg.sum() * cell), xy=np.array([cx, cy]), top_xy=np.array([cx, cy]),
                 size=(float(max(w, h)), float(min(w, h))), yaw=float(G.wrap90(ang)), top_yaw=float(G.wrap90(ang)),
                 top_area=float(mg.sum() * cell), top_size=(float(max(w, h)), float(min(w, h))), mask=mg, split_from=o["id"])
        parts.append(q)
    return parts if len(parts) >= 2 else [o]


def objects(r, **kw):
    """Plateaus (touching equal-height tiles split apart) with a 'step' estimate."""
    raw = plateaus(r, **kw)
    if raw:
        a = np.array([o["area"] for o in raw])
        sq = [o["area"] for o in raw if o["fill"] > 0.8 and o["size"][1] > 0.7 * o["size"][0]]
        tile_area = float(np.median(sq)) if sq else float(np.median(a))
        out = []
        for o in raw:
            if o["area"] > 1.6 * tile_area and (o["fill"] < 0.8 or o["size"][1] < 0.7 * o["size"][0] or o["area"] > 1.9 * tile_area):
                out.extend(_split_merged(r, o, tile_area))
            else:
                out.append(o)
        for i, o in enumerate(out):
            o["id"] = i
    else:
        out = raw
    for o in out:
        o["low"] = o["ring_h"]
        o["step"] = o["top"] - o["ring_h"] if o["ring_frac_raised"] > 0.5 else 0.0
    return out


def _levels(vals, tol=0.003):
    """Group heights into levels (sorted ascending): list of (mean, members idx)."""
    order = np.argsort(vals)
    groups = []
    for i in order:
        if groups and vals[i] - groups[-1][-1][1] < tol:
            groups[-1].append((i, vals[i]))
        else:
            groups.append([(i, vals[i])])
    return [(float(np.mean([v for _, v in g])), [i for i, _ in g]) for g in groups]


def _fit_row(stacked, line_tol=0.012):
    """Line through >= 3 stacked tiles with regular spacing; returns (members sorted along +x, u, gap) or None."""
    pts = np.array([o["xy"] for o in stacked])
    best = None
    for i, j in itertools.combinations(range(len(pts)), 2):
        d = pts[j] - pts[i]
        L = np.linalg.norm(d)
        if L < 0.03:
            continue
        u = d / L
        if u[0] < 0:
            u = -u
        nrm = np.array([-u[1], u[0]])
        on = np.where(np.abs((pts - pts[i]) @ nrm) < line_tol)[0]
        if len(on) < 3:
            continue
        t = np.sort((pts[on] - pts[i]) @ u)
        gaps = np.diff(t)
        g0 = float(np.min(gaps))
        if g0 < 0.03:
            continue
        mult = gaps / g0
        if not np.all(np.abs(mult - np.round(mult)) < 0.2) or np.round(mult).sum() > 4:
            continue
        sc = (len(on), -float(np.round(mult).sum()))
        if best is None or sc > best[0]:
            best = (sc, on, u, g0)
    if best is None:
        return None
    _, on, u, g0 = best
    members = sorted([stacked[k] for k in on], key=lambda o: float(o["xy"] @ u))
    t = np.array([float((o["xy"] - members[0]["xy"]) @ u) for o in members])
    k = np.round(t / g0)
    P = np.array([o["xy"] for o in members])
    A = np.c_[k, np.ones_like(k)]
    sol, *_ = np.linalg.lstsq(A, P, rcond=None)
    step, p0 = sol[0], sol[1]
    gap = float(np.linalg.norm(step))
    return members, step / gap, gap, p0, k.astype(int)


def parse_scene(objs):
    """Split objects into the equation row (stacked tiles + the empty mat) and loose tiles.

    Stacked tiles are the tile-sized plateaus on the highest level that has >= 3
    of them on a line; the five slots follow from their spacing, and the empty one
    is confirmed by a lower plateau (the bare mat) at the predicted position.
    Returns dict(row=[slot...] left->right, loose=[obj...], info) or None.
    """
    usable = [o for o in objs if not o["touches_arm"]]
    if len(usable) < 5:
        return None
    tops = np.array([o["top"] for o in usable])
    lv = _levels(tops)
    areas = np.array([o["area"] for o in usable])
    tile_area = float(np.median(areas))
    tileish = [k for k, o in enumerate(usable) if 0.5 * tile_area < o["area"] < 1.6 * tile_area]
    fit = None
    stacked = []
    for mean, idx in sorted(lv, key=lambda t: -t[0]):
        cand = [usable[k] for k in idx if k in tileish]
        if len(cand) >= 3:
            fit = _fit_row(cand)
            if fit is not None:
                stacked = cand
                break
    if fit is None:
        return None
    members, u, gap, p0, kidx = fit
    stack_top = float(np.median([o["top"] for o in members]))
    span = int(kidx.max() - kidx.min()) + 1
    if span > 5:
        return None
    lo_options = range(int(kidx.max()) - 4, int(kidx.min()) + 1)
    best = None
    for lo in lo_options:
        slots = list(range(lo, lo + 5))
        free = [k for k in slots if k not in set(kidx.tolist())]
        score = 0.0
        for k in free:
            p = p0 + u * gap * k
            mats = [o for o in usable if np.linalg.norm(o["xy"] - p) < 0.3 * gap and o["top"] < stack_top - 0.002]
            score += 1.0 if mats else -0.5
        if best is None or score > best[0]:
            best = (score, lo)
    lo = best[1]
    member_ids = {o["id"] for o in members}
    slot_list = []
    for k in range(lo, lo + 5):
        p = p0 + u * gap * k
        if k in set(kidx.tolist()):
            o = members[list(kidx).index(k)]
            slot_list.append({"xy": o["xy"].copy(), "obj": o, "kind": "stack"})
            continue
        mats = [o for o in usable if np.linalg.norm(o["xy"] - p) < 0.3 * gap and o["top"] < stack_top - 0.002]
        o = max(mats, key=lambda o: o["area"]) if mats else None
        slot_list.append({"xy": (o["xy"].copy() if o is not None else p), "obj": o, "kind": "empty" if o else "missing"})
    loose = []
    for k in tileish:
        o = usable[k]
        if o["id"] in member_ids or o["ring_frac_raised"] > 0.5:
            continue
        if min(np.linalg.norm(o["xy"] - sl["xy"]) for sl in slot_list) < 0.45 * gap:
            continue
        loose.append(o)
    return {"row": slot_list, "loose": loose, "dir": u, "gap": gap,
            "info": {"n_objs": len(objs), "n_usable": len(usable), "n_stacked": len(members), "slots": 5,
                     "gap_m": round(gap, 4), "tile_area_cm2": round(tile_area * 1e4, 1),
                     "levels_mm": [round(m * 1e3, 1) for m, _ in lv], "n_loose": len(loose), "empty_score": best[0]}}




def tile_crop(model, img, center_xy, z, yaw_deg, half, out=64, is_right=0.5, margin=1.0):
    """Top-down crop (out x out) of the horizontal square face at height z (world), rows = +y up."""
    s = half * margin
    g = (np.arange(out) + 0.5) / out * 2 - 1
    gx, gy = np.meshgrid(g * s, -g * s)
    c, sn = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    wx = center_xy[0] + c * gx - sn * gy
    wy = center_xy[1] + sn * gx + c * gy
    pts = np.stack([wx.ravel(), wy.ravel(), np.full(wx.size, z)], axis=1)
    uvz = model.to_pixel(pts, is_right=is_right)
    mx = uvz[:, 0].reshape(out, out).astype(np.float32)
    my = uvz[:, 1].reshape(out, out).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def glyph_mask(crop, inner=0.78, polarity=None):
    """Binary glyph by Otsu inside the central part of the face.

    ``polarity``: "dark" / "light" glyph, decided once per episode by majority over all tiles;
    None picks the minority class of this crop.
    """
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    n = g.shape[0]
    a = int(n * (1 - inner) / 2)
    core = g[a:n - a, a:n - a]
    if core.size == 0 or core.std() < 4:
        return None, {"contrast": float(core.std()) if core.size else 0.0}
    thr, _ = cv2.threshold(core, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = core < thr
    if polarity == "dark":
        m = dark
    elif polarity == "light":
        m = ~dark
    else:
        m = dark if dark.mean() < 0.5 else ~dark
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    fg = core[m]
    bg = core[~m]
    info = {"contrast": float(abs(fg.mean() - bg.mean())) if fg.size and bg.size else 0.0,
            "ink": float(m.mean()), "thr": float(thr), "dark_glyph": bool(dark.mean() < 0.5)}
    return m, info


def normalize_glyph(m, size=32):
    """Crop to the ink bounding box, keep aspect ratio, pad to a square, resize, blur."""
    if m is None or m.sum() < 6:
        return None
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = m[y0:y1, x0:x1].astype(np.float32)
    h, w = sub.shape
    side = max(h, w)
    pad = np.zeros((side, side), np.float32)
    pad[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = sub
    out = cv2.resize(pad, (size - 4, size - 4), interpolation=cv2.INTER_AREA)
    out = cv2.copyMakeBorder(out, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    return cv2.GaussianBlur(out, (3, 3), 0.8)



DIGITS = [str(d) for d in range(10)]
OPS = ["plus", "minus", "multiplication", "division"]
CLASSES = DIGITS + OPS + ["equal"]
_FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX)


def _draw_op(name, size=96, th=10):
    im = np.zeros((size, size), np.uint8)
    c = size // 2
    a = int(size * 0.32)
    if name == "plus":
        cv2.line(im, (c - a, c), (c + a, c), 255, th)
        cv2.line(im, (c, c - a), (c, c + a), 255, th)
    elif name == "minus":
        cv2.line(im, (c - a, c), (c + a, c), 255, th)
    elif name == "multiplication":
        b = int(a * 0.75)
        cv2.line(im, (c - b, c - b), (c + b, c + b), 255, th)
        cv2.line(im, (c - b, c + b), (c + b, c - b), 255, th)
    elif name == "division":
        cv2.line(im, (c - a, c), (c + a, c), 255, th)
        cv2.circle(im, (c, c - int(a * 0.7)), th // 2 + 3, 255, -1)
        cv2.circle(im, (c, c + int(a * 0.7)), th // 2 + 3, 255, -1)
    elif name == "equal":
        d = int(a * 0.38)
        cv2.line(im, (c - a, c - d), (c + a, c - d), 255, th)
        cv2.line(im, (c - a, c + d), (c + a, c + d), 255, th)
    return im > 0


def _draw_digit(ch, font, thick, size=96):
    im = np.zeros((size, size), np.uint8)
    (tw, th), base = cv2.getTextSize(ch, font, 2.2, thick)
    cv2.putText(im, ch, ((size - tw) // 2, (size + th) // 2), font, 2.2, 255, thick, cv2.LINE_AA)
    return im > 127


def build_templates(extra=None):
    T = {c: [] for c in CLASSES}
    for d in DIGITS:
        for f in _FONTS:
            for t in (4, 7, 10):
                g = normalize_glyph(_draw_digit(d, f, t))
                if g is not None:
                    T[d].append(g)
    for o in OPS + ["equal"]:
        for t in (7, 11, 15):
            g = normalize_glyph(_draw_op(o, th=t))
            if g is not None:
                T[o].append(g)
    if extra:
        for k, lst in extra.items():
            T.setdefault(k, []).extend(lst)
    return T


def _sim(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def class_scores(mask, templates, rotations=(0, 1, 2, 3)):
    out = {}
    for k in rotations:
        g = normalize_glyph(np.rot90(mask, k) if mask is not None else None)
        if g is None:
            out[k] = {c: 0.0 for c in templates}
            continue
        sc = {}
        for c, lst in templates.items():
            sc[c] = max((_sim(g, t) for t in lst), default=0.0)
        out[k] = sc
    return out




def hungarian(cost):
    """Minimum-cost assignment for a rectangular cost matrix (rows <= cols); returns col per row."""
    cost = np.asarray(cost, float)
    n, m = cost.shape
    transposed = False
    if n > m:
        cost = cost.T
        n, m = m, n
        transposed = True
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            ans[p[j] - 1] = j - 1
    if transposed:
        inv = [-1] * m
        for i, j in enumerate(ans):
            inv[j] = i
        return inv
    return ans


def assign_loose(score_rows, classes):
    """Assign loose tiles to classes (each class at most once)."""
    if not score_rows:
        return [], []
    S = np.array([[r.get(c, 0.0) for c in classes] for r in score_rows])
    cols = hungarian(-S)
    labels, margins = [], []
    for i, j in enumerate(cols):
        if j < 0:
            labels.append(None)
            margins.append(0.0)
            continue
        own = S[i, j]
        other = np.max(np.delete(S[i], j)) if S.shape[1] > 1 else 0.0
        labels.append(classes[j])
        margins.append(float(own - other))
    return labels, margins




def calc(a, op, b):
    if op == "plus":
        return a + b
    if op == "minus":
        return a - b if a - b >= 0 else None
    if op == "multiplication":
        return a * b
    if op == "division":
        return a // b if b != 0 and a % b == 0 else None
    return None


def solve_missing(vals, missing):
    """vals: {0: a, 1: op, 2: b, 4: c} without ``missing``; returns the list of valid values."""
    space = OPS if missing == 1 else list(range(10))
    sols = []
    for cand in space:
        v = dict(vals)
        v[missing] = cand
        if any(v.get(k) is None for k in (0, 1, 2, 4)):
            continue
        r = calc(v[0], v[1], v[2])
        if r is not None and r == v[4]:
            sols.append(cand)
    return sols


def solve_soft(slot_scores, missing):
    """Choose the missing value maximising joint confidence over readings of the known slots."""
    known = [k for k in (0, 1, 2, 4) if k != missing]
    tops = {}
    for k in known:
        items = sorted(slot_scores[k].items(), key=lambda kv: -kv[1])[:4]
        tops[k] = items
    agg = {}
    best_reading = {}
    for combo in itertools.product(*[tops[k] for k in known]):
        p = 1.0
        vals = {}
        for k, (val, pr) in zip(known, combo):
            vals[k] = val
            p *= pr
        for s in solve_missing(vals, missing):
            agg[s] = agg.get(s, 0.0) + p
            if s not in best_reading or p > best_reading[s][0]:
                best_reading[s] = (p, dict(vals))
    out = [(v, p, best_reading[v][1]) for v, p in agg.items()]
    out.sort(key=lambda t: -t[1])
    return out


def softmax_scores(sc, classes, temp=0.05):
    x = np.array([sc.get(c, 0.0) for c in classes])
    e = np.exp((x - x.max()) / temp)
    p = e / e.sum()
    return {c: float(pi) for c, pi in zip(classes, p)}
