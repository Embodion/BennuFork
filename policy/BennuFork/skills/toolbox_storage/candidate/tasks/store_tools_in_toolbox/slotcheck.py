from __future__ import annotations

import numpy as np
from scipy import ndimage

HALF, RES = .19, .0005
RIM = .044
W_BOX = .2771
B_WALL = (.0531, -.1349)
SLOT = dict(medium=(.0842, -.0194), longest=(-.0628, .012), compact=(.0751, .0947), slim=(-.0009, -.011))
ROI = dict(longest=(-.040, .040, -.135, .135), slim=(-.032, .032, -.105, .095), medium=(-.045, .045, -.100, .078))
CAL = dict(longest=('xlow', -.053, -.0632, 'y02', -.077, -.0927),
           medium=('cx', -.091, .0806, 'y02', .056, -.1022),
           slim=('xlow', -.086, -.0072, 'y02', -.089, -.0865))
VALID = dict(longest=dict(wid=(.012, .022), n=(5500, 9500), len=(.125, .190)),
             medium=dict(wid=(.048, .068), n=(9500, 15000), len=(.110, .185)),
             slim=dict(wid=(.011, .020), n=(3800, 6500), len=(.095, .135)))


def _hsv(rgb):
    a = rgb.astype(np.float32) / 255.
    mx, mn = a.max(-1), a.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    i = m & (mx == r)
    h[i] = ((g - b)[i] / d[i]) % 6
    j = m & (mx == g) & ~i
    h[j] = (b - r)[j] / d[j] + 2
    k = m & ~i & ~j
    h[k] = (r - g)[k] / d[k] + 4
    return h * 60, np.where(mx > 0, d / np.maximum(mx, 1e-6), 0), mx


def _ortho(img, K, T, z, c):
    n = int(2 * HALF / RES)
    xs = c[0] - HALF + RES * (np.arange(n) + .5)
    ys = c[1] + HALF - RES * (np.arange(n) + .5)
    X, Y = np.meshgrid(xs, ys)
    pc = (np.stack([X, Y, np.full_like(X, z)], -1) - T[:3, 3]) @ T[:3, :3]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = K[0, 0] * pc[..., 0] / (-pc[..., 2]) + K[0, 2]
        v = K[1, 2] - K[1, 1] * pc[..., 1] / (-pc[..., 2])
    ok = (pc[..., 2] < 0) & np.isfinite(u) & np.isfinite(v)
    ui = np.where(ok, np.round(u), -1).astype(int)
    vi = np.where(ok, np.round(v), -1).astype(int)
    ok &= (ui >= 0) & (ui < img.shape[1]) & (vi >= 0) & (vi < img.shape[0])
    out = np.zeros((n, n) + img.shape[2:], img.dtype)
    out[ok] = img[vi[ok], ui[ok]]
    return out, ok, xs, ys


def _edge(vals, good):
    vals, good = np.asarray(vals, float), np.asarray(good, bool)
    if good.sum() < 40:
        return None
    v = vals[good]
    v = v[np.abs(v - np.median(v)) < 6]
    return float(v.mean()) if len(v) >= 30 else None


def measure(rgb, depth, K, T, table_z, box_c, hand_depth=.15, by_hint=None):
    """-> dict(ok, why, box=(x, y), eps, tools={cls: dict(dx, dy, valid, why, n, len, wid, ang)})"""
    K, T = np.asarray(K, float), np.asarray(T, float)
    rgb = np.asarray(rgb)[:, :, :3].astype(np.uint8)
    seen = np.ones(rgb.shape[:2], np.uint8)
    if depth is not None:
        seen[np.asarray(depth) < hand_depth] = 0
    z = float(table_z) + RIM
    o, okp, xs, ys = _ortho(rgb, K, T, z, box_c)
    sm, _, _, _ = _ortho(seen, K, T, z, box_c)
    valid = okp & (sm > 0)
    h, s, v = _hsv(o)
    teal = valid & (h > 150) & (h < 215) & (s > .12)
    wood = valid & ((h < 32) | (h > 335)) & (s > .28) & ~teal
    yellow = valid & (h >= 38) & (h <= 68) & (s > .55) & (v > .45)
    neutral = valid & (s < .10) & (v > .13)
    N = o.shape[0]
    woodc = ndimage.binary_opening(wood, iterations=2)
    blob = ndimage.binary_opening(okp & ~woodc, iterations=6)
    lab, n = ndimage.label(blob)
    if n == 0:
        return dict(ok=False, why='no_box')
    sz = ndimage.sum(blob, lab, range(1, n + 1))
    b = ndimage.binary_fill_holes(lab == (1 + int(np.argmax(sz))))
    rows = np.where(b.any(1))[0]
    r0, r1 = rows[0], rows[-1]
    rr = np.arange(int(r0 + .25 * (r1 - r0)), int(r0 + .75 * (r1 - r0)))
    rr = rr[b[rr].any(1)]
    if len(rr) < 60:
        return dict(ok=False, why='box_small')
    last = np.array([np.where(b[i])[0][-1] for i in rr])
    first = np.array([np.where(b[i])[0][0] for i in rr])
    eR = _edge(last, [(l + 8 < N and woodc[i, l + 8]) for i, l in zip(rr, last)])
    eL = _edge(first, [(f >= 8 and woodc[i, f - 8]) for i, f in zip(rr, first)])
    if eR is None or eL is None:
        return dict(ok=False, why='no_side_edges')
    xr, xl = box_c[0] - HALF + RES * (eR + .5), box_c[0] - HALF + RES * (eL + .5)
    eps = (xr - xl) / W_BOX - 1
    if abs(eps) > .06:
        return dict(ok=False, why='box_width', eps=round(float(eps), 4))
    cam = T[:2, 3]
    bx = cam[0] + ((xr + xl) / 2 - cam[0]) / (1 + eps)
    tealc = ndimage.binary_opening(teal, iterations=3)
    cols = np.where(tealc.sum(0) > 100)[0]
    if len(cols) < 100:
        return dict(ok=False, why='no_teal')
    c0, c1 = cols[0], cols[-1]
    cc = np.arange(int(c0 + .2 * (c1 - c0)), int(c0 + .8 * (c1 - c0)))
    lastr = np.array([np.where(tealc[:, j])[0][-1] for j in cc if tealc[:, j].any()])
    if len(lastr) < 60:
        return dict(ok=False, why='no_near_edge')
    med = np.median(lastr)
    vv = lastr[np.abs(lastr - med) < 8]
    below = int(min(med + 10, N - 1))
    by_src = 'near_edge'
    if woodc[below, cc].mean() < .5:
        if by_hint is None:
            return dict(ok=False, why='near_edge_cut')
        by, by_src = float(by_hint), 'hint'
    else:
        yB = box_c[1] + HALF - RES * (vv.mean() + .5)
        by = yB - (B_WALL[0] * (cam[1] - yB) + B_WALL[1])
    X, Y = np.meshgrid(xs, ys)
    Xc = cam[0] + (X - cam[0]) / (1 + eps) - bx
    Yc = cam[1] + (Y - cam[1]) / (1 + eps) - by
    out = dict(ok=True, why=None, box=(float(bx), float(by)), eps=round(float(eps), 4), by_src=by_src, tools={})
    for cls, (x0, x1, y0, y1) in ROI.items():
        sx, sy = SLOT[cls]
        roi = (Xc > sx + x0) & (Xc < sx + x1) & (Yc > sy + y0) & (Yc < sy + y1)
        mk = (neutral | yellow if cls == 'medium' else neutral) & roi
        mk = ndimage.binary_opening(mk, iterations=2)
        if cls == 'medium':
            mk = ndimage.binary_closing(mk, iterations=3)
        lab, n = ndimage.label(mk)
        rec = dict(valid=False, why=None)
        out['tools'][cls] = rec
        if n == 0:
            rec['why'] = 'no_mask'
            continue
        sz = ndimage.sum(mk, lab, range(1, n + 1))
        if cls == 'medium':
            mk = np.isin(lab, 1 + np.where(sz > .15 * sz.max())[0])
        else:
            mk = lab == (1 + int(np.argmax(sz)))
        if mk.sum() < 300:
            rec['why'] = 'small_mask'
            continue
        x, y = Xc[mk], Yc[mk]
        C = np.cov(np.stack([x - x.mean(), y - y.mean()]))
        w, V = np.linalg.eigh(C)
        a = V[:, 1]
        f = dict(n=int(mk.sum()), cx=float(x.mean()), cy=float(y.mean()), y02=float(np.quantile(y, .02)),
                 xlow=float(np.median(x[y < np.quantile(y, .35)])), len=float(4 * np.sqrt(w[1])),
                 wid=float(4 * np.sqrt(max(w[0], 0.))),
                 ang=float((np.degrees(np.arctan2(a[0], a[1])) + 90) % 180 - 90))
        fx, px, ox, fy, py, oy = CAL[cls]
        camd = (f['cx'] - (cam[0] - bx), f['cy'] - (cam[1] - by))
        rec.update(dx=round(f[fx] - px * camd[0] - ox, 5), dy=round(f[fy] - py * camd[1] - oy, 5),
                   n=f['n'], len=round(f['len'], 4), wid=round(f['wid'], 4), ang=round(f['ang'], 1))
        end = roi & (Yc < f['y02'] + .012) & (Yc > f['y02'] - .010) & (np.abs(Xc - f['xlow']) < .02)
        if end.sum() == 0 or valid[end].mean() < .97:
            rec['why'] = 'end_unseen'
            continue
        bad = [k for k, (lo, hi) in VALID[cls].items() if not lo <= f[k] <= hi]
        if bad:
            rec['why'] = 'shape_' + '+'.join(bad)
            continue
        rec['valid'] = True
    out['tools']['compact'] = _tape(valid, h, s, v, Xc, Yc)
    return out


def _tape(valid, h, s, v, Xc, Yc):
    yel = valid & (h >= 38) & (h <= 68) & (s > .55) & (v > .45)
    sx, sy = SLOT['compact']
    roi = (np.abs(Xc - sx) < .055) & (Yc > sy - .040) & (Yc < sy + .055)
    mk = ndimage.binary_closing(yel & roi, iterations=4)
    mk = ndimage.binary_opening(ndimage.binary_fill_holes(mk), iterations=3)
    lab, n = ndimage.label(mk)
    if n == 0:
        return dict(valid=False, why='no_mask')
    sz = ndimage.sum(mk, lab, range(1, n + 1))
    mk = lab == (1 + int(np.argmax(sz)))
    if mk.sum() < 4000:
        return dict(valid=False, why='small_mask', n=int(mk.sum()))
    ring = ndimage.binary_dilation(mk, iterations=6) & ~mk
    vis = float(valid[ring].mean())
    edge = mk & ~ndimage.binary_erosion(mk)
    x, y = Xc[edge], Yc[edge]
    best = None
    for th in np.arange(-45, 45, .5):
        c, sn = np.cos(np.radians(th)), np.sin(np.radians(th))
        a, b = x * c + y * sn, -x * sn + y * c
        da, db = np.quantile(a, .99) - np.quantile(a, .01), np.quantile(b, .99) - np.quantile(b, .01)
        if best is None or da * db < best[0]:
            best = (da * db, float(th), float(da), float(db))
    rec = dict(valid=vis > .97, why=None if vis > .97 else 'cut', n=int(mk.sum()), yaw=best[1],
               w=round(best[2], 4), hgt=round(best[3], 4), cx=round(float(Xc[mk].mean() - sx), 4),
               cy=round(float(Yc[mk].mean() - sy), 4))
    if rec['valid'] and not (.045 <= best[2] <= .062 and .050 <= best[3] <= .068):
        rec.update(valid=False, why='shape')
    return rec
