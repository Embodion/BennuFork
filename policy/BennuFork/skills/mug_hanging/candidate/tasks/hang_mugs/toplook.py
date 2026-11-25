from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

TL_DEFAULTS = dict(
    tl_prompts=['mug', 'cup'], tl_min_score=0.2, tl_min_px=1500, tl_border=3,
    tl_fit_band=[0.015, 0.006, 0.004], tl_max_dc=0.03, tl_max_dr=0.015, tl_min_arc=150.0,
    tl_bin_deg=4.0, tl_peak=0.008, tl_min_width=8.0, tl_max_width=110.0, tl_hfrac=0.5, tl_min_prom=0.010,
)


def _cast(xx, yy, K, T, z):
    """pixel centres -> world xy on the horizontal plane at height z (USD camera axes: x right, y up, -z forward)."""
    rays = np.stack(((xx - K[0, 2]) / K[0, 0], -(yy - K[1, 2]) / K[1, 1], -np.ones(len(xx))), axis=1)
    dw = rays @ T[:3, :3].T
    o = T[:3, 3]
    t = (z - o[2]) / np.where(np.abs(dw[:, 2]) < 1e-9, -1e-9, dw[:, 2])
    P = o[None, :] + t[:, None] * dw
    return P[:, :2], t > 0


def _project(points, K, T):
    cam = (np.asarray(points) - T[:3, 3]) @ T[:3, :3]
    opt = cam * np.array([1., -1., -1.])
    pix = opt @ K.T
    return pix[..., :2] / np.maximum(pix[..., 2:], 1e-6)


def _circle_fit(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    c = sol[:2]
    return c, math.sqrt(max(sol[2] + c @ c, 1e-9))


def pick_mask(dets, K, T, mug, min_px):
    """the SAM3 mug mask around the projected survey rim centre (largest overlap with the projected rim disc)"""
    c, r, top = np.asarray(mug['center'], float), float(mug['radius']), float(mug['top_z'])
    th = np.linspace(0, 2 * math.pi, 36, endpoint=False)
    ring = np.column_stack((c[0] + r * np.cos(th), c[1] + r * np.sin(th), np.full(len(th), top)))
    pix = _project(ring, K, T)
    best, bo = None, 0.0
    for d in dets:
        m = d['mask']
        if int(m.sum()) < min_px:
            continue
        H, W = m.shape
        col = np.round(pix[:, 0]).astype(int)
        row = np.round(pix[:, 1]).astype(int)
        inside = (col >= 0) & (col < W) & (row >= 0) & (row < H)
        pc_ = pix.mean(axis=0)
        hit, n = 0, 0
        for s in (0.3, 0.6, 0.9):
            q = pc_ + s * (pix - pc_)
            cc, rr = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
            ok = (cc >= 0) & (cc < W) & (rr >= 0) & (rr < H)
            n += int(ok.sum())
            hit += int(m[rr[ok], cc[ok]].sum())
        o = hit / max(n, 1) if n >= 12 else 0.0
        dm = ndimage.binary_dilation(m, iterations=6)
        o2 = float(dm[row[inside], col[inside]].mean()) if inside.sum() >= 8 else 0.0
        o = max(o, o2)
        if o > bo:
            best, bo = d, o
    return best, bo


def measure(rgb, K, T, mug, tz, sam, p):
    out = dict(ok=False)
    try:
        K, T = np.asarray(K, float), np.asarray(T, float)
        q = dict(TL_DEFAULTS)
        q.update({k: v for k, v in (p or {}).items() if k in TL_DEFAULTS})
        dets = sam.detect(rgb, q['tl_prompts'], min_score=float(q['tl_min_score']))
        out['n_dets'] = len(dets)
        d, ovl = pick_mask(dets, K, T, mug, int(q['tl_min_px']))
        if d is None or ovl < 0.4:
            out['why'] = 'no_mask'
            return out
        out.update(score=round(float(d['score']), 3), ovl=round(ovl, 2), px=int(d['mask'].sum()))
        return _from_mask(d['mask'], K, T, mug, tz, q, out)
    except Exception as exc:
        out['why'] = f'{type(exc).__name__}: {exc}'[:120]
        return out


def _from_mask(mask, K, T, mug, tz, q, out):
    H, W = mask.shape
    c0, r0, top = np.asarray(mug['center'], float), float(mug['radius']), float(mug['top_z'])
    m = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == int(np.argmax(sizes)) + 1
    b = int(q['tl_border'])
    edge = m & ~ndimage.binary_erosion(m)
    yy, xx = np.nonzero(edge)
    inb = (xx >= b) & (xx < W - b) & (yy >= b) & (yy < H - b)
    out['cut'] = round(1.0 - float(inb.mean()), 2) if len(xx) else 1.0
    xx, yy = xx[inb].astype(float), yy[inb].astype(float)
    if len(xx) < 60:
        out['why'] = 'few_edge'
        return out
    E, ok = _cast(xx, yy, K, T, top)
    E = E[ok]
    c, r = c0.copy(), r0
    for band in q['tl_fit_band']:
        res = np.abs(np.linalg.norm(E - c, axis=1) - r)
        sel = res < float(band)
        if sel.sum() < 30:
            break
        c, r = _circle_fit(E[sel])
    a_in = np.degrees(np.arctan2(E[sel, 1] - c[1], E[sel, 0] - c[0])) if sel.sum() else np.array([])
    arc = float(len(np.unique(np.floor(a_in / 5.0))) * 5.0)
    out.update(arc=arc, c_fit=np.round(c, 4).tolist(), r_fit=round(float(r), 4),
               dc=round(float(np.linalg.norm(c - c0)), 4), dr=round(float(r - r0), 4))
    circle_ok = (arc >= float(q['tl_min_arc']) and np.linalg.norm(c - c0) <= float(q['tl_max_dc'])
                 and abs(r - r0) <= float(q['tl_max_dr']))
    out['circle_ok'] = bool(circle_ok)
    if not circle_ok:
        c, r = c0.copy(), r0
    bw = float(q['tl_bin_deg'])
    nb = int(round(360.0 / bw))
    v = E - c
    rad = np.linalg.norm(v, axis=1)
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360.0
    bi = np.minimum((ang / bw).astype(int), nb - 1)
    rho = np.full(nb, np.nan)
    for k in range(nb):
        s = rad[bi == k]
        if len(s):
            rho[k] = float(s.max())
    have = np.isfinite(rho)
    if have.sum() < nb * 0.4:
        out['why'] = 'few_bins'
        return out
    base = float(np.nanmedian(rho))
    out['base'] = round(base, 4)
    hi = have & (rho > base + float(q['tl_peak']))
    if not hi.any():
        out['why'] = 'no_handle'
        return out
    hb = hi | (np.roll(hi, 1) & np.roll(hi, -1))
    runs, k0 = [], None
    start = int(np.argmin(hb)) if not hb.all() else 0
    for j in range(nb + 1):
        k = (start + j) % nb
        if j < nb and hb[k]:
            if k0 is None:
                k0 = j
        elif k0 is not None:
            idx = [(start + t) % nb for t in range(k0, j)]
            runs.append(idx)
            k0 = None
    if not runs:
        out['why'] = 'no_run'
        return out
    area = lambda idx: float(np.nansum(np.clip(rho[idx] - base, 0, None)))
    runs.sort(key=area, reverse=True)
    idx = runs[0]
    width = len(idx) * bw
    prom = float(np.nanmax(rho[idx]) - base)
    out.update(width=width, prom=round(prom, 4), n_runs=len(runs),
               run2=round(area(runs[1]) / max(area(idx), 1e-9), 2) if len(runs) > 1 else 0.0)
    if not (float(q['tl_min_width']) <= width <= float(q['tl_max_width'])) or prom < float(q['tl_min_prom']):
        out['why'] = 'bad_peak'
        return out
    zh = tz + float(q['tl_hfrac']) * (top - tz)
    ys, xs = np.nonzero(m)
    Pm, okm = _cast(xs.astype(float), ys.astype(float), K, T, top)
    vm = Pm - c
    am = np.degrees(np.arctan2(vm[:, 1], vm[:, 0])) % 360.0
    bm = np.minimum((am / bw).astype(int), nb - 1)
    selh = okm & np.isin(bm, idx) & (np.linalg.norm(vm, axis=1) > base + 0.003)
    if selh.sum() < 40:
        out['why'] = 'few_handle_px'
        return out
    Ph, _ = _cast(xs[selh].astype(float), ys[selh].astype(float), K, T, zh)
    vh = Ph - c
    cen = vh.mean(axis=0)
    nrm = float(np.linalg.norm(cen))
    if nrm < 1e-6:
        out['why'] = 'degenerate'
        return out
    hd = cen / nrm
    out.update(ok=True, center=[float(c[0]), float(c[1])], radius=float(r), handle_dir=[float(hd[0]), float(hd[1])],
               reach=round(float(np.quantile(vh @ hd, 0.97)), 4), hpx=int(selh.sum()),
               touch=bool(((xs[selh] < b) | (xs[selh] >= W - b) | (ys[selh] < b) | (ys[selh] >= H - b)).any()))
    return out
