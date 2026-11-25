"""solve_equation scene parsing from the formal head camera, in image space (RGB + depth)."""

import itertools
import math

import cv2
import numpy as np

from . import geom as G

OPS = ["plus", "minus", "multiplication", "division"]
DIGITS = [str(d) for d in range(10)]


def hsv_of(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]).astype(np.uint8), cv2.COLOR_RGB2HSV)


def table_mask(hsv):
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    return ((h <= 18) | (h >= 170)) & (s >= 55) & (s <= 175) & (v >= 40) & (v <= 205)


def table_plane(rgb, depth):
    """Image-space inverse-depth plane of the table: (abc, inlier_frac)."""
    hsv = hsv_of(rgb)
    m = table_mask(hsv)
    m[: int(0.25 * m.shape[0])] = False
    return G.fit_table_plane(depth, m, iters=150, tol=0.003)


def components(mask, min_area):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < min_area:
            continue
        out.append({"mask": lab == i, "area": a, "c": np.array(cen[i], float),
                    "bbox": (int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3]))})
    return out


def masks(rgb, s_map):
    hsv = hsv_of(rgb)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    sm = np.nan_to_num(s_map, nan=0.0)
    up = sm > 0.004
    up_wood = cv2.dilate(up.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    wood = (h >= 14) & (h <= 26) & (s >= 35) & (s <= 110) & (v >= 170)
    dark = (s <= 45) & (v <= 115) & up
    white = (s <= 45) & (v >= 200) & up
    colour = (s >= 120) & (v >= 140) & ~((h >= 5) & (h <= 16) & (v < 190))
    k = np.ones((3, 3), np.uint8)
    wood = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    colour_raw = colour.copy()
    colour = cv2.morphologyEx(colour.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    return {"wood": wood, "dark": dark, "white": white, "colour": colour, "colour_raw": colour_raw, "s": sm, "hsv": hsv}


def colour_name(hsv_pix):
    h = float(np.median(hsv_pix[:, 0]))
    if h < 12 or h > 165:
        return "red"
    if 18 <= h <= 40:
        return "yellow"
    if 95 <= h <= 135:
        return "blue"
    return f"h{int(h)}"


def disc_of(comp, m):
    """Fill a disc component (dark disc with its white symbol, or a mat with what lies on it)."""
    filled = cv2.morphologyEx(comp["mask"].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    full = np.zeros_like(filled)
    cv2.drawContours(full, [hull], -1, 1, -1)
    if len(c) >= 5:
        (cx, cy), (ax1, ax2), ang = cv2.fitEllipse(c)
    else:
        (cx, cy), r = cv2.minEnclosingCircle(c)
        ax1 = ax2 = 2 * r
        ang = 0.0
    return {"full": full > 0, "c": np.array([cx, cy]), "axes": (max(ax1, ax2), min(ax1, ax2)), "ang": ang,
            "area_hull": float(cv2.contourArea(hull)), "area": comp["area"]}


def find_mats(M, min_area=120):
    """Wooden discs.  A mat partly covered by a piece is the union of its visible wood (hull)."""
    comps = components(M["wood"], min_area)
    mats = []
    for cpt in comps:
        d = disc_of(cpt, M)
        if d is None:
            continue
        ecc = d["axes"][1] / max(d["axes"][0], 1e-6)
        if ecc < 0.3:
            continue
        mats.append(d)
    return mats


def row_of_mats(mats, n=5):
    """The n mats on one line with regular spacing (image space; projective spacing tolerated)."""
    if len(mats) < n - 1:
        return None
    P = np.array([m["c"] for m in mats])
    best = None
    for idx in itertools.combinations(range(len(mats)), min(n, len(mats))):
        pts = P[list(idx)]
        order = np.argsort(pts[:, 0])
        pts = pts[order]
        d = pts[-1] - pts[0]
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        u = d / L
        nrm = np.array([-u[1], u[0]])
        off = (pts - pts[0]) @ nrm
        gaps = np.diff((pts - pts[0]) @ u)
        if np.any(gaps <= 0):
            continue
        spread = float(np.std(gaps) / np.mean(gaps))
        score = float(np.abs(off).max()) / max(np.mean(gaps), 1e-6) + spread
        if best is None or score < best[0]:
            best = (score, [idx[i] for i in order])
    if best is None or best[0] > 0.35:
        return None
    return [mats[i] for i in best[1]], best[0]


def pieces(M, min_area=60):
    """Loose / placed pieces: dark operator discs (with white symbol) and coloured digits."""
    out = []
    dark_plus_white = M["dark"] | (M["white"] & (cv2.dilate(M["dark"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0))
    for cpt in components(dark_plus_white, min_area):
        d = disc_of(cpt, M)
        if d is None:
            continue
        sym = d["full"] & M["white"]
        s_top = float(np.percentile(M["s"][d["full"]], 80))
        ecc = d["axes"][1] / max(d["axes"][0], 1e-6)
        if s_top > 0.06 or ecc < 0.45 or sym.sum() < 15:
            continue
        out.append({"kind": "op", "c": d["c"], "full": d["full"], "sym": sym, "axes": d["axes"],
                    "area": int(d["full"].sum()), "s_top": s_top})
    raw = M.get("colour_raw")
    survivors = components(M["colour"], min_area)
    raw_lab = None
    if raw is not None and survivors:
        _, raw_lab = cv2.connectedComponents(raw.astype(np.uint8), connectivity=8)
        owner = {}
        for j, c in enumerate(survivors):
            for lb in np.unique(raw_lab[c["mask"]]):
                owner.setdefault(int(lb), []).append(j)
    for cpt in survivors:
        msk = cpt["mask"]
        if raw_lab is not None:
            lbs = [int(lb) for lb in np.unique(raw_lab[msk]) if lb != 0]
            if lbs and all(len(owner.get(lb, [])) == 1 for lb in lbs):
                full = np.isin(raw_lab, lbs) | msk
                if int(full.sum()) <= 2000:
                    msk = full
                    cpt = dict(cpt, mask=msk, area=int(msk.sum()), c=np.array([np.nonzero(msk)[1].mean(), np.nonzero(msk)[0].mean()]))
        if float(np.percentile(M["s"][msk], 80)) > 0.06 or cpt["area"] > 2000:
            continue
        out.append({"kind": "digit", "c": cpt["c"], "full": msk, "sym": msk, "area": cpt["area"],
                    "colour": colour_name(M["hsv"][msk]), "s_top": float(np.percentile(M["s"][msk], 80))})
    return out


def parse(rgb, depth, plane_abc=None):
    """Full image-space parse; returns dict with row (5 slots), target slot, loose pieces, info."""
    info = {}
    if plane_abc is None:
        plane_abc, frac = table_plane(rgb, depth)
        info["plane_frac"] = round(frac, 3)
    if plane_abc is None:
        return None, {"why": "no_table_plane", **info}
    s_map = G.height_ratio(depth, plane_abc)
    M = masks(rgb, s_map)
    mats = find_mats(M)
    info["n_mats"] = len(mats)
    r = None
    if len(mats) >= 6:
        r6 = row_of_mats(mats, 6)
        if r6 is not None and r6[1] <= 0.15:
            r = r6
    if r is None:
        r = row_of_mats(mats)
    if r is None:
        return None, {"why": "no_mat_row", **info, "mats": [np.round(m["c"], 1).tolist() for m in mats]}
    row, row_score = r
    info["row_score"] = round(row_score, 3)
    info["n_row"] = len(row)
    pcs = pieces(M)
    slots = []
    used = set()
    centres = np.array([m["c"] for m in row], float)
    gap = float(np.mean(np.linalg.norm(np.diff(centres, axis=0), axis=1))) if len(row) > 1 else 0.0
    for mt in row:
        hull = cv2.dilate(mt["full"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        on = [i for i, p in enumerate(pcs) if i not in used and hull[int(round(p["c"][1])), int(round(p["c"][0]))]]
        if not on and gap > 0:
            on = [i for i, p in enumerate(pcs) if i not in used
                  and np.linalg.norm(np.asarray(p["c"], float) - mt["c"]) < 0.4 * gap
                  and int(np.argmin(np.linalg.norm(centres - np.asarray(p["c"], float), axis=1))) == len(slots)]
        if on:
            i = max(on, key=lambda i: pcs[i]["area"])
            used.add(i)
            slots.append({"mat": mt, "piece": pcs[i]})
        else:
            slots.append({"mat": mt, "piece": None})
    if len(row) == 4:
        return None, {"why": "only_4_mats", **info}
    empties = [k for k, s in enumerate(slots) if s["piece"] is None]
    info["empties"] = empties
    loose = [p for i, p in enumerate(pcs) if i not in used]
    info["n_loose_digits"] = sum(p["kind"] == "digit" for p in loose)
    info["n_loose_ops"] = sum(p["kind"] == "op" for p in loose)
    return {"slots": slots, "loose": loose, "M": M, "s_map": s_map, "plane": plane_abc,
            "row_dir": row[-1]["c"] - row[0]["c"]}, info




def _norm(mask, size=32):
    if mask is None or mask.sum() < 6:
        return None
    ys, xs = np.nonzero(mask)
    sub = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = sub.shape
    side = max(h, w)
    pad = np.zeros((side, side), np.float32)
    pad[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = sub
    out = cv2.resize(pad, (size - 4, size - 4), interpolation=cv2.INTER_AREA)
    out = cv2.copyMakeBorder(out, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    return cv2.GaussianBlur(out, (3, 3), 0.8)


def _sim(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def _sym_core(sym):
    """The symbol without isolated single pixels (components < 2 px, the same rule as op_features' component count)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(sym.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 2
    return keep[lab]


def op_features(p):
    """Operator symbol features from the white symbol mask inside a dark disc (rotation-invariant-ish)."""
    sym = _sym_core(p["sym"])
    if sym.sum() < 4:
        return None
    n, lab, st, cen = cv2.connectedComponentsWithStats(sym.astype(np.uint8), connectivity=8)
    comps = [(st[i, cv2.CC_STAT_AREA], cen[i]) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 2]
    ys, xs = np.nonzero(sym)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    elong = max(w, h) / max(min(w, h), 1.0)
    fill = float(sym.sum()) / max(w * h, 1.0)
    return {"n_comp": len(comps), "elong": elong, "fill": fill, "area": int(sym.sum())}


def classify_op(p):
    """plus / minus / multiplication / division / equal from the symbol's shape.

    division: >= 3 white components (bar + two dots); equal: two bars (2 comps, each elongated);
    minus: one elongated bar; plus vs multiplication: one cross, axis-aligned vs diagonal in the image
    (the operator discs lie unrotated on the table; the head camera keeps the world axes roughly
    horizontal/vertical in the image).
    """
    f = op_features(p)
    if f is None:
        return {"equal": 0.2, "plus": 0.2, "minus": 0.2, "multiplication": 0.2, "division": 0.2}, f
    sc = {k: 0.02 for k in ("plus", "minus", "multiplication", "division", "equal")}
    if f["n_comp"] >= 3:
        sc["division"] = 1.0
    elif f["n_comp"] == 2:
        sc["equal"] = 1.0
        sc["division"] = 0.3
    elif f["elong"] > 2.2:
        sc["minus"] = 1.0
    else:
        sym = _sym_core(p["sym"]).astype(np.uint8)
        ys, xs = np.nonzero(sym)
        cx, cy = xs.mean(), ys.mean()
        dx, dy = xs - cx, ys - cy
        r = np.hypot(dx, dy) + 1e-6
        ang = np.degrees(np.arctan2(dy, dx)) % 90.0
        far = r > 0.5 * r.max()
        axial = float(np.mean(np.minimum(ang[far], 90 - ang[far]) < 22.5))
        sc["plus"] = axial
        sc["multiplication"] = 1.0 - axial
    tot = sum(sc.values())
    return {k: v / tot for k, v in sc.items()}, f


def assign_digits(row_digits, loose_digits):
    """Read digits by matching silhouettes against this episode's other digits."""
    T = digit_templates()
    def cls_scores(p):
        g = _norm(p["sym"])
        out = {}
        for d, lst in T.items():
            best = 0.0
            for t in lst:
                for k in range(4):
                    best = max(best, _sim(np.rot90(g, k), t)) if g is not None else 0.0
            out[d] = best
        return out
    loose_sc = [cls_scores(p) for p in loose_digits]
    S = np.array([[r[d] for d in DIGITS] for r in loose_sc]) if loose_sc else np.zeros((0, 10))
    from .vision import hungarian
    cols = hungarian(-S) if len(loose_sc) else []
    loose_lab = [DIGITS[j] if j >= 0 else None for j in cols]
    row_lab = []
    row_sc = []
    for p in row_digits:
        sc = cls_scores(p)
        g = _norm(p["sym"])
        best_l, best_s = None, -1.0
        for q, lab in zip(loose_digits, loose_lab):
            gq = _norm(q["sym"])
            if g is None or gq is None:
                continue
            s = max(_sim(np.rot90(g, k), gq) for k in range(4))
            if q.get("colour") == p.get("colour"):
                s += 0.05
            if s > best_s:
                best_l, best_s = lab, s
        sc2 = dict(sc)
        if best_l is not None:
            sc2[best_l] = max(sc2[best_l], best_s)
        row_sc.append(sc2)
        row_lab.append(max(sc2, key=sc2.get))
    return row_lab, loose_lab, row_sc, loose_sc


_TPL = None


def digit_templates():
    global _TPL
    if _TPL is None:
        T = {d: [] for d in DIGITS}
        for d in DIGITS:
            for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX):
                for th in (8, 12, 16):
                    im = np.zeros((96, 96), np.uint8)
                    (tw, tht), _ = cv2.getTextSize(d, font, 2.4, th)
                    cv2.putText(im, d, ((96 - tw) // 2, (96 + tht) // 2), font, 2.4, 255, th, cv2.LINE_AA)
                    g = _norm(im > 127)
                    if g is not None:
                        T[d].append(g)
        _TPL = T
    return _TPL



HOLES = {"0": 1, "1": 0, "2": 0, "3": 0, "4": 1, "5": 0, "6": 1, "7": 0, "8": 2, "9": 1}
DIGIT_TOP_VFRAC = 0.92


def digit_mask(rgb, p, pad=16, s_map=None, base_s=None):
    """Tight mask of a digit's top face from the formal RGB; returns (mask, filled, n_holes, origin).

    ``s_map``/``base_s`` are kept for the callers and not used: depth only selects the pieces (scene.parse).
    No closing: it filled the 2-3 px holes of 6/8/9.
    """
    x0, y0 = int(p["c"][0]) - pad, int(p["c"][1]) - pad
    x0, y0 = max(x0, 0), max(y0, 0)
    crop = rgb[y0:y0 + 2 * pad + 1, x0:x0 + 2 * pad + 1]
    hsv = hsv_of(crop).astype(int)
    pm = p["full"][y0:y0 + 2 * pad + 1, x0:x0 + 2 * pad + 1]
    if pm.sum() < 10:
        return None, None, 0, (x0, y0)
    hue = hsv[..., 0][pm]
    ang = np.deg2rad(hue * 2.0)
    hm = (np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180
    dh = np.abs(((hsv[..., 0] - hm) + 90) % 180 - 90)
    body = (dh <= 12) & (hsv[..., 1] >= 90) & (cv2.dilate(pm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if body.sum() < 10:
        return None, None, 0, (x0, y0)
    vtop = float(np.percentile(hsv[..., 2][body], 90))
    m = (body & (hsv[..., 2] >= DIGIT_TOP_VFRAC * vtop)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None, None, 0, (x0, y0)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == i).astype(np.uint8)
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    outer = [c for c, h in zip(cnts, hier[0]) if h[3] < 0]
    cv2.drawContours(filled, outer, -1, 1, -1)
    holes = [c for c, h in zip(cnts, hier[0]) if h[3] >= 0 and cv2.contourArea(c) >= 1.0]
    return m > 0, filled > 0, len(holes), (x0, y0)


_TPL2 = None


def digit_templates2():
    """Rounded thick-stroke numerals (the scene's digits are balloon-like), with holes, 40x40 masks."""
    global _TPL2
    if _TPL2 is None:
        T = {d: [] for d in DIGITS}
        for d in DIGITS:
            for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
                for th in (14, 20, 26):
                    for sx in (0.8, 1.0):
                        im = np.zeros((160, 160), np.uint8)
                        (tw, tht), _ = cv2.getTextSize(d, font, 3.2, th)
                        cv2.putText(im, d, ((160 - tw) // 2, (160 + tht) // 2), font, 3.2, 255, th, cv2.LINE_AA)
                        if sx != 1.0:
                            im = cv2.resize(im, (int(160 * sx), 160))
                        T[d].append(_fit40(im > 127))
        _TPL2 = T
    return _TPL2


def _fit40(mask, size=40):
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return None
    sub = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = sub.shape
    s = (size - 6) / max(h, w)
    sub = cv2.resize(sub, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.float32)
    oy, ox = (size - sub.shape[0]) // 2, (size - sub.shape[1]) // 2
    out[oy:oy + sub.shape[0], ox:ox + sub.shape[1]] = sub
    return out


def _iou(a, b):
    inter = np.minimum(a, b).sum()
    uni = np.maximum(a, b).sum()
    return float(inter / uni) if uni > 0 else 0.0


def read_digit(rgb, p, v_stretch=1.33, rot_range=50, step=5, s_map=None, base_s=None, hole_prior=True):
    m, filled, nh, _ = digit_mask(rgb, p, s_map=s_map, base_s=base_s)
    if m is None:
        return {d: 0.0 for d in DIGITS}, {"holes": None}
    big = cv2.resize(m.astype(np.uint8) * 255, None, fx=4, fy=4 * v_stretch, interpolation=cv2.INTER_LINEAR)
    T = digit_templates2()
    sc = {d: 0.0 for d in DIGITS}
    best_rot = {}
    h, w = big.shape
    for a in range(-rot_range, rot_range + 1, step):
        R = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        diag = int(math.hypot(h, w)) + 2
        R[0, 2] += (diag - w) / 2
        R[1, 2] += (diag - h) / 2
        rim = cv2.warpAffine(big, R, (diag, diag)) > 127
        g = _fit40(rim)
        if g is None:
            continue
        for d, lst in T.items():
            s = max(_iou(g, t) for t in lst)
            if s > sc[d]:
                sc[d] = s
                best_rot[d] = a
    for d in DIGITS:
        if hole_prior and nh is not None and HOLES[d] != min(nh, 2):
            sc[d] -= 0.06 * abs(HOLES[d] - min(nh, 2))
    return sc, {"holes": nh, "rot": best_rot}


def _shape_vec(rgb, p, s_map, base_s, v_stretch=1.33):
    m, _, _, _ = digit_mask(rgb, p, s_map=s_map, base_s=base_s)
    if m is None:
        return None
    big = cv2.resize(m.astype(np.uint8) * 255, None, fx=4, fy=4 * v_stretch, interpolation=cv2.INTER_LINEAR) > 127
    return big


def shape_sim(a, b, rot_range=90, step=6):
    """Best IoU between two digit masks over relative rotations (same physical asset => high)."""
    if a is None or b is None:
        return 0.0
    gb = _fit40(b)
    h, w = a.shape
    best = 0.0
    au = a.astype(np.uint8) * 255
    for ang in range(-rot_range, rot_range + 1, step):
        R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        diag = int(math.hypot(h, w)) + 2
        R[0, 2] += (diag - w) / 2
        R[1, 2] += (diag - h) / 2
        g = _fit40(cv2.warpAffine(au, R, (diag, diag)) > 127)
        if g is not None:
            best = max(best, _iou(g, gb))
    return best


def read_all_digits(rgb, res):
    from .vision import hungarian
    s_map = res["s_map"]
    mat_s = [float(np.median(s_map[sl["mat"]["full"] & res["M"]["wood"]])) if (sl["mat"]["full"] & res["M"]["wood"]).any() else 0.0
             for sl in res["slots"]]
    loose = [p for p in res["loose"] if p["kind"] == "digit"]
    lsc = [read_digit(rgb, p, s_map=s_map, base_s=0.0)[0] for p in loose]
    S_ = np.array([[r[d] for d in DIGITS] for r in lsc]) if lsc else np.zeros((0, 10))
    cols = hungarian(-S_) if len(lsc) else []
    loose_lab = []
    for i, j in enumerate(cols):
        own = S_[i, j]
        other = np.max(np.delete(S_[i], j))
        loose_lab.append((loose[i], DIGITS[j], float(own - other)))
    shapes = [_shape_vec(rgb, p, s_map, 0.0) for p in loose]
    row_lab = {}
    diag = {}
    for k, sl in enumerate(res["slots"]):
        p = sl["piece"]
        if p is None or p["kind"] != "digit":
            continue
        tsc, _ = read_digit(rgb, p, s_map=s_map, base_s=mat_s[k], hole_prior=False)
        sv = _shape_vec(rgb, p, s_map, mat_s[k])
        sims = []
        for (q, lab, _), shp in zip(loose_lab, shapes):
            if q.get("colour") != p.get("colour"):
                continue
            sims.append((shape_sim(sv, shp), lab))
        sims.sort(key=lambda t: -t[0])
        comb = dict(tsc)
        best = sorted(comb.items(), key=lambda kv: -kv[1])
        row_lab[k] = (best[0][0], float(best[0][1] - best[1][1]))
        diag[k] = {"tpl": sorted(((d, round(v, 3)) for d, v in tsc.items()), key=lambda t: -t[1])[:3],
                   "shape": [(lab, round(s, 3)) for s, lab in sims[:3]]}
    return row_lab, loose_lab, diag
