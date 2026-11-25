"""Head-camera perception for press_by_number_program."""

import math

import cv2
import numpy as np

PAIR_ROW_TOL = 8.0


def hsv(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]).astype(np.uint8), cv2.COLOR_RGB2HSV)


def table_mask(h, s, v):
    return (h >= 3) & (h <= 22) & (s >= 45) & (v >= 40) & (v <= 215)


def red_mask(h, s, v):
    return ((h >= 168) | (h <= 12)) & (s >= 120) & (v >= 195)


def card_mask(h, s, v):
    """Bright, weakly saturated surfaces: the light-wood cards (H 13-20, S 6-98, V ~217) or white cards."""
    return (s <= 135) & (v >= 185)


def blue_mask(h, s, v):
    return (h >= 92) & (h <= 132) & (s >= 80) & (v >= 40)


def components(mask, min_area=1):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < min_area:
            continue
        x, y, w, hh = (int(st[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                                cv2.CC_STAT_HEIGHT))
        out.append({"mask": lab == i, "area": a, "bbox": (x, y, w, hh), "center": np.array(cen[i], float)})
    out.sort(key=lambda c: -c["area"])
    return out


def _depth_at(depth, mask, q=50):
    if depth is None:
        return None
    d = np.asarray(depth, float)[mask]
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0:
        return None
    return float(np.percentile(d, q))


def _compactness(c):
    x, y, w, h = c["bbox"]
    fill = c["area"] / float(max(w * h, 1))
    aspect = min(w, h) / float(max(w, h, 1))
    return fill, aspect




def find_buttons(rgb, depth=None, min_area=25):
    """Red and blue button caps: {"red": [..], "blue": [..]} each sorted by area.

    A cap is a compact colour blob (bounding-box fill >= 0.45, aspect >= 0.3).
    Each entry has center (u, v), area, bbox, mask and the cap's depth (median
    of the inner pixels).
    """
    H, S, V = (c for c in np.moveaxis(hsv(rgb), 2, 0))
    out = {}
    for name, m in (("red", red_mask(H, S, V)), ("blue", blue_mask(H, S, V))):
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        caps = []
        for c in components(m, min_area):
            fill, aspect = _compactness(c)
            if fill < 0.45 or aspect < 0.3:
                continue
            inner = cv2.erode(c["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if inner.sum() < 5:
                inner = c["mask"]
            c["depth"] = _depth_at(depth, inner)
            c["fill"] = round(fill, 3)
            c["aspect"] = round(aspect, 3)
            caps.append(c)
        out[name] = caps
    return out


def pick_layout(buttons):
    """Two red caps and one blue cap, or None."""
    reds = buttons.get("red", [])[:4]
    blues = buttons.get("blue", [])[:2]
    if len(reds) < 2 or not blues:
        return None
    blue = blues[0]
    best = None
    for i in range(len(reds)):
        for j in range(i + 1, len(reds)):
            a, b = reds[i], reds[j]
            ratio = min(a["area"], b["area"]) / float(max(a["area"], b["area"]))
            score = ratio * math.sqrt(a["area"] + b["area"])
            if best is None or score > best[0]:
                best = (score, a, b)
    _, a, b = best
    da = np.linalg.norm(a["center"] - blue["center"])
    db = np.linalg.norm(b["center"] - blue["center"])
    first, second = (a, b) if da >= db else (b, a)
    return {"red_first": first, "red_second": second, "blue": blue}




def find_card(rgb, depth, button, others=(), exclude=None):
    """The card standing behind ``button``: the largest non-table blob above it in the image.

    Search window: horizontally within 2.5 cap widths of the cap centre and
    vertically from 7 cap heights above it down to just above the cap.  Pixels
    of any button cap are excluded.  Returns a dict with mask/bbox/center or None.
    """
    hh, ww = rgb.shape[:2]
    H, S, V = (c for c in np.moveaxis(hsv(rgb), 2, 0))
    x, y, w, h = button["bbox"]
    size = max(w, h, 6)
    cu, cv_ = button["center"]
    u0, u1 = int(max(0, cu - 2.5 * size)), int(min(ww, cu + 2.5 * size))
    v0, v1 = int(max(0, cv_ - 7.0 * size)), int(max(0, y - 1))
    if u1 - u0 < 4 or v1 - v0 < 4:
        return None
    cand = card_mask(H, S, V) & ~red_mask(H, S, V) & ~blue_mask(H, S, V)
    for b in (button, *others):
        cand &= ~(cv2.dilate(b["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if exclude is not None:
        cand &= ~exclude
    win = np.zeros_like(cand)
    win[v0:v1, u0:u1] = True
    cand &= win
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    comps = components(cand, max(12, int(0.3 * button["area"])))
    if not comps:
        return None
    def score(c):
        return c["area"] / (1.0 + abs(c["center"][0] - cu) / size)

    c = max(comps, key=score)
    filled = _fill_holes(c["mask"])
    c["mask"] = filled
    c["depth"] = _depth_at(depth, filled)
    c["window"] = (u0, v0, u1, v1)
    return c


def _fill_holes(mask):
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 1, thickness=-1)
    return out > 0



GLYPH = 32
_FONTS = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_PLAIN,
    cv2.FONT_HERSHEY_COMPLEX_SMALL,
)
_TEMPLATES = None


def normalise_glyph(mask):
    """Crop a binary glyph to its bounding box and fit it, aspect kept, into a GLYPHxGLYPH canvas."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    crop = mask[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.float32)
    h, w = crop.shape
    s = (GLYPH - 4) / float(max(h, w))
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((GLYPH, GLYPH), np.float32)
    oy, ox = (GLYPH - nh) // 2, (GLYPH - nw) // 2
    out[oy: oy + nh, ox: ox + nw] = r
    return out


def holes(mask, min_frac=0.03):
    """Number of enclosed holes of a binary glyph and their mean vertical position (0 top .. 1 bottom)."""
    m = mask.astype(np.uint8)
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return 0, None
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return 0, None
    area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    pos = []
    for i, hrow in enumerate(hier[0]):
        if hrow[3] >= 0 and cv2.contourArea(cnts[i]) >= min_frac * area:
            my = cnts[i][:, 0, 1].mean()
            pos.append((my - ys.min()) / max(1.0, ys.max() - ys.min()))
    return len(pos), (float(np.mean(pos)) if pos else None)


def _render(digit, font, thick, scale=3.0):
    txt = str(digit)
    (tw, th), base = cv2.getTextSize(txt, font, scale, thick)
    img = np.zeros((th + base + 20, tw + 20), np.uint8)
    cv2.putText(img, txt, (10, th + 10), font, scale, 255, thick, cv2.LINE_AA)
    return img > 127


def templates():
    global _TEMPLATES
    if _TEMPLATES is None:
        out = []
        for d in range(1, 10):
            for f in _FONTS:
                for thick in (3, 6, 9, 12):
                    m = _render(d, f, thick)
                    g = normalise_glyph(m)
                    if g is None:
                        continue
                    nh, hp = holes(m)
                    out.append({"digit": d, "font": int(f), "thick": thick, "glyph": _prep(g), "holes": nh,
                                "hole_pos": hp, "aspect": _aspect(m)})
        keep = []
        for d in range(1, 10):
            ts = [t for t in out if t["digit"] == d]
            for t in ts:
                if sum(1 for u in ts if u["holes"] == t["holes"]) >= 0.3 * len(ts):
                    keep.append(t)
        _TEMPLATES = keep
    return _TEMPLATES


def _aspect(mask):
    ys, xs = np.nonzero(mask)
    return (xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)


def _prep(g):
    b = cv2.GaussianBlur(g, (5, 5), 1.2)
    b = b - b.mean()
    n = np.linalg.norm(b)
    return b / n if n > 1e-9 else b


def classify_glyph(mask):
    g = normalise_glyph(mask)
    if g is None:
        return None, 0.0, 0.0, {}
    gp = _prep(g)
    nh, hp = holes(mask)
    asp = _aspect(mask)
    best = {}
    for t in templates():
        sc = float(np.sum(gp * t["glyph"]))
        if t["holes"] != nh:
            sc -= 0.25
        elif nh == 1 and hp is not None and t["hole_pos"] is not None and abs(hp - t["hole_pos"]) > 0.3:
            sc -= 0.15
        sc -= 0.3 * abs(math.log(max(asp, 0.05) / max(t["aspect"], 0.05))) * 0.5
        if sc > best.get(t["digit"], -9):
            best[t["digit"]] = sc
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    d, s = ranked[0]
    margin = s - ranked[1][1] if len(ranked) > 1 else s
    return d, s, margin, {k: round(v, 3) for k, v in ranked}


def card_glyph(rgb, card):
    """Binary digit mask (in a deskewed card crop) for a detected card, plus debug crops.

    The card's minimum-area rectangle sets the deskew angle; inside the card the
    glyph is the minority Otsu class (dark-on-light or light-on-dark), keeping
    blobs that do not touch the card border.
    """
    mask = card["mask"].astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(cnt)
    while ang > 45:
        ang -= 90
    while ang < -45:
        ang += 90
    pad = int(max(rw, rh) * 0.6) + 4
    x0, y0 = int(max(0, cx - pad)), int(max(0, cy - pad))
    x1, y1 = int(min(rgb.shape[1], cx + pad)), int(min(rgb.shape[0], cy + pad))
    crop = rgb[y0:y1, x0:x1]
    cm = mask[y0:y1, x0:x1]
    up = 4 if max(crop.shape[:2]) < 120 else 2
    crop = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    cm = cv2.resize(cm, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    M = cv2.getRotationMatrix2D(((cx - x0) * up, (cy - y0) * up), ang, 1.0)
    crop = cv2.warpAffine(crop, M, (crop.shape[1], crop.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    cm = cv2.warpAffine(cm, M, (cm.shape[1], cm.shape[0]), flags=cv2.INTER_NEAREST) > 0
    short = max(4.0, min(rw, rh) * up)
    k_in = max(3, int(round(0.06 * short)))
    k_band = max(k_in + 2, int(round(0.10 * short)))
    inner = cv2.erode(cm.astype(np.uint8), np.ones((k_in, k_in), np.uint8)) > 0
    if inner.sum() < 30:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    vals = gray[inner]
    thr, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (gray < thr) & inner
    light = (gray >= thr) & inner
    glyph = dark if dark.sum() <= light.sum() else light
    glyph = cv2.morphologyEx(glyph.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    band = cm & ~(cv2.erode(cm.astype(np.uint8), np.ones((k_band, k_band), np.uint8)) > 0)
    all_comps = components(glyph, max(4, int(0.004 * inner.sum())))
    comps = [c for c in all_comps if not (c["mask"] & band).any()]
    if not comps:
        comps = [c for c in all_comps if (c["mask"] & band).sum() < 0.25 * c["area"]]
    if not comps:
        return {"glyph": None, "crop": crop, "card_mask": cm, "angle": ang}
    main = comps[0]
    g = main["mask"].copy()
    for c in comps[1:3]:
        if c["area"] >= 0.15 * main["area"] and np.linalg.norm(c["center"] - main["center"]) < 0.6 * max(rw, rh) * up:
            g |= c["mask"]
    contrast = float(abs(np.mean(gray[g]) - np.mean(gray[inner & ~g]))) if (inner & ~g).any() else 0.0
    return {"glyph": g, "crop": crop, "card_mask": cm, "angle": round(float(ang), 1),
            "glyph_frac": round(float(g.sum()) / float(inner.sum()), 3), "contrast": round(contrast, 1)}


def read_card(rgb, card):
    info = card_glyph(rgb, card)
    if info is None or info.get("glyph") is None:
        return {"digit": None, "why": "no_glyph", "info": info}
    d, s, m, ranked = classify_glyph(info["glyph"])
    nh, hp = holes(info["glyph"])
    return {"digit": d, "score": round(s, 3), "margin": round(m, 3), "ranked": ranked, "holes": nh,
            "glyph_frac": info.get("glyph_frac"), "contrast": info.get("contrast"), "angle": info.get("angle"),
            "info": info}




def toggle_feature(img_a, img_b, depth_a=None, depth_b=None, thr=40, min_area=12, expect=None, gate=80.0,
                   side_u=None, pair=False):
    """Image feature of fingers that opened/closed between two still frames."""
    diff = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16)).max(axis=2) > thr
    diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    dd = cv2.dilate(diff.astype(np.uint8), np.ones((11, 11), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dd, connectivity=8)
    blobs = []
    for i in range(1, n):
        sel = diff & (lab == i)
        area = int(sel.sum())
        if area < min_area:
            continue
        vs, us = np.nonzero(sel)
        c = np.array([us.mean(), vs.mean()])
        if expect is not None and np.linalg.norm(c - np.asarray(expect[:2], float)) > gate:
            continue
        if side_u is not None and not (side_u[0] <= c[0] <= side_u[1]):
            continue
        blobs.append((area, sel, c))
    if not blobs:
        return None
    blobs.sort(key=lambda b: -b[0])
    if depth_a is None or depth_b is None:
        area, sel, c = blobs[0]
        return {"u": float(c[0]), "v": float(c[1]), "d": None, "area": area, "n_depth_px": 0,
                "n_blobs": len(blobs), "why": "no_depth"}
    da_full = np.asarray(depth_a, float)
    db_full = np.asarray(depth_b, float)
    changed = np.abs(da_full - db_full) > 0.008
    for area, sel, c in blobs:
        moved = sel & changed
        n_depth = int(moved.sum())
        if n_depth < max(8, area // 6):
            continue
        merged = 1
        if pair:
            for area2, sel2, c2 in blobs:
                if sel2 is sel or abs(float(c2[1]) - float(c[1])) > PAIR_ROW_TOL:
                    continue
                moved2 = sel2 & changed
                if int(moved2.sum()) < max(8, area2 // 6):
                    continue
                moved = moved | moved2
                area += area2
                merged += 1
            n_depth = int(moved.sum())
        vs, us = np.nonzero(moved)
        c = np.array([us.mean(), vs.mean()])
        da = da_full[moved]
        db = db_full[moved]
        dm = np.fmin(np.where(da > 0, da, np.nan), np.where(db > 0, db, np.nan))
        dm = dm[np.isfinite(dm)]
        if dm.size == 0:
            continue
        return {"u": float(c[0]), "v": float(c[1]), "d": float(np.median(dm)), "area": area,
                "n_depth_px": n_depth, "n_blobs": len(blobs), "merged": merged}
    area, sel, c = blobs[0]
    return {"u": float(c[0]), "v": float(c[1]), "d": None, "area": area, "n_depth_px": int((sel & changed).sum()),
            "n_blobs": len(blobs), "why": "no_depth_change"}
