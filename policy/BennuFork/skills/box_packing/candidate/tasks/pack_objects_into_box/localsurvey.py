from __future__ import annotations

import json
from pathlib import Path

import numpy as np

NB = 8
WTS = (1., .5, .5)
PHRASES = {
    'box': ['cardboard box', 'open box'],
    'car': ['toy car', 'car', 'toy truck'],
    'electric_toothbrush': ['toothbrush', 'electric toothbrush', 'white stick'],
    'hammer': ['hammer', 'wooden handle'],
    'shoe': ['shoe', 'sneaker'],
}
SIZE = {
    'car': dict(L=(.07, .20), W=(.02, .11), H=(.008, .12)),
    'electric_toothbrush': dict(L=(.08, .21), W=(.006, .05), H=(.008, .06)),
    'hammer': dict(L=(.07, .20), W=(.006, .05), H=(.006, .07)),
    'shoe': dict(L=(.06, .30), W=(.03, .13), H=(.035, .25)),
}
ROBOT_Y = -.33
_TMPL = None


def templates():
    global _TMPL
    if _TMPL is None:
        _TMPL = json.loads((Path(__file__).with_name('heading_templates.json')).read_text())
    return _TMPL


def above_table(pts, rgb, table_z):
    ok = np.isfinite(pts).all(1) & (pts[:, 2] > table_z + .003) & (pts[:, 2] < table_z + .30)
    return pts[ok], (None if rgb is None else rgb[ok])


def profile(pts, table_z):
    """(axis a, NBx3 profile along +a: q90 height, width, point share)."""
    xy = pts[:, :2]
    c0 = xy.mean(0)
    a = np.linalg.eigh(np.cov((xy - c0).T))[1][:, -1]
    s = (xy - c0) @ a
    lo, hi = np.quantile(s, [.01, .99])
    u = (s - (lo + hi) / 2) / max(hi - lo, 1e-6)
    h = pts[:, 2] - table_z
    t = (xy - c0) @ np.array([-a[1], a[0]])
    b = np.linspace(-.5, .5, NB + 1)
    P = np.full((NB, 3), np.nan)
    for i in range(NB):
        k = (u >= b[i]) & (u < b[i + 1])
        if k.sum() > 3:
            P[i] = [np.quantile(h[k], .9), np.ptp(t[k]), k.mean()]
    return a, P


def car_model(rgb):
    med = np.median(rgb, 0)
    return 'car_black' if med.mean() < 70 else ('car_yellow' if med[2] < .75 * med[0] else 'car_silver')


def _dist(P, T):
    d = 0.
    for j, w in enumerate(WTS):
        sd = float(T['sd'][j])
        if sd > 0:
            d += w * float(np.nansum(np.abs(P[:, j] - np.asarray(T['prof'], float)[:, j]))) / sd
    return d


def heading(name, pts, rgb, table_z):
    """Front unit vector (xy) from the depth profile; returns (heading, info). pts/rgb already above-table."""
    T = templates()
    a, P = profile(pts, table_z)
    key = name
    if name == 'car':
        key = car_model(rgb) if rgb is not None and len(rgb) else 'car_silver'
    tm = T[key]
    d_fwd, d_rev = _dist(P, tm), _dist(P[::-1], tm)
    h = a if d_fwd < d_rev else -a
    return [float(h[0]), float(h[1])], dict(model=key, d_fwd=round(d_fwd, 2), d_rev=round(d_rev, 2),
                                            margin=round(abs(d_fwd - d_rev) / max(d_fwd + d_rev, 1e-6), 3))


_RGBT = None


def rgb_templates():
    global _RGBT
    if _RGBT is None:
        _RGBT = json.loads((Path(__file__).with_name('rgb_templates.json')).read_text())
    return _RGBT


def rgb_profile(pts, rgb):
    """(axis a, NBx4 colour profile along +a: mean grey, r and b chromaticity, share of the object's darkest
    quarter). pts/rgb aligned (one row per mask pixel), above-table. Uses depth only for the axis / bin positions,
    so it holds up where the model depth flattens heights (shoe heel, car roof)."""
    xy = pts[:, :2]
    c0 = xy.mean(0)
    a = np.linalg.eigh(np.cov((xy - c0).T))[1][:, -1]
    s = (xy - c0) @ a
    lo, hi = np.quantile(s, [.01, .99])
    u = (s - (lo + hi) / 2) / max(hi - lo, 1e-6)
    g = rgb.mean(1)
    ch = rgb / np.maximum(rgb.sum(1, keepdims=True), 1)
    feat = np.stack([g / 255, ch[:, 0], ch[:, 2], (g < np.quantile(g, .25)).astype(float)], 1)
    b = np.linspace(-.5, .5, NB + 1)
    P = np.full((NB, feat.shape[1]), np.nan)
    for i in range(NB):
        k = (u >= b[i]) & (u < b[i + 1])
        if k.sum() > 3:
            P[i] = feat[k].mean(0)
    return a, P


def heading_rgb(name, pts, rgb):
    """Front unit vector from the colour profile vs a fixed per-class template (back -> front) and its mirror."""
    key = car_model(rgb) if name == 'car' else name
    t = rgb_templates()[key]
    m, sd = np.asarray(t['prof'], float), np.asarray(t['sd'], float)
    a, P = rgb_profile(pts, rgb)
    d_fwd = float(np.nansum(np.abs(P - m) / sd))
    d_rev = float(np.nansum(np.abs(P[::-1] - m) / sd))
    h = a if d_fwd < d_rev else -a
    info = dict(model=key, cue='rgb', d_fwd=round(d_fwd, 2), d_rev=round(d_rev, 2),
                margin=round(abs(d_fwd - d_rev) / max(d_fwd + d_rev, 1e-6), 3))
    if key == 'car_silver':
        xy = pts[:, :2]
        s = (xy - xy.mean(0)) @ a
        lo, hi = np.quantile(s, [.01, .99])
        u = (s - (lo + hi) / 2) / max(hi - lo, 1e-6)
        dark = rgb.mean(1) < 90
        if dark.sum() > 10:
            sd = float(u[dark].mean())
            info['dark_u'] = round(sd, 3)
            if abs(sd) >= .015:
                h = -a if sd > 0 else a
                info['cue'] = 'rgb_dark'
    return [float(h[0]), float(h[1])], info


_RCT = None


def rcar_templates():
    global _RCT
    if _RCT is None:
        _RCT = json.loads((Path(__file__).with_name('rcar_templates.json')).read_text())
    return _RCT


def rcar_profile(xy, rgb, nb=8):
    c0 = xy.mean(0)
    a = np.linalg.eigh(np.cov((xy - c0).T))[1][:, -1]
    s = (xy - c0) @ a
    lo, hi = np.quantile(s, [.01, .99])
    u = (s - (lo + hi) / 2) / max(hi - lo, 1e-6)
    g = rgb.mean(1)
    ch = rgb / np.maximum(rgb.sum(1, keepdims=True), 1)
    feat = np.stack([g / max(g.mean(), 1.), ch[:, 0] - ch[:, 0].mean(), ch[:, 2] - ch[:, 2].mean(),
                     ch[:, 1] - ch[:, 1].mean(), (g < np.quantile(g, .25)).astype(float),
                     (g > np.quantile(g, .75)).astype(float)], 1)
    b = np.linspace(-.5, .5, nb + 1)
    P = np.full((nb, feat.shape[1]), np.nan)
    for i in range(nb):
        k = (u >= b[i]) & (u < b[i + 1])
        if k.sum() > 3:
            P[i] = feat[k].mean(0)
    return a, P


def heading_rcar(xy, rgb):
    """Front unit vector of a car from the random-model colour templates (back -> front, one per model): the
    model and the direction with the smallest distance over all models and both directions."""
    t = rcar_templates()
    a, P = rcar_profile(xy, rgb, int(t['nb']))
    sd = np.asarray(t['sd'], float)
    best = None
    for key, m in t['models'].items():
        m = np.asarray(m, float)
        d_fwd = float(np.nansum(np.abs(P - m) / sd))
        d_rev = float(np.nansum(np.abs(P[::-1] - m) / sd))
        if best is None or min(d_fwd, d_rev) < best[0]:
            best = (min(d_fwd, d_rev), key, d_fwd, d_rev)
    _, key, d_fwd, d_rev = best
    h = a if d_fwd < d_rev else -a
    return [float(h[0]), float(h[1])], dict(model=key, d_fwd=round(d_fwd, 2), d_rev=round(d_rev, 2),
                                            margin=round(abs(d_fwd - d_rev) / max(d_fwd + d_rev, 1e-6), 3))


def _iou(a, b):
    i = np.logical_and(a, b).sum()
    return float(i) / max(float(np.logical_or(a, b).sum()), 1.)


def _overlap(a, b):
    """Share of the smaller mask covered by the other."""
    i = np.logical_and(a, b).sum()
    return float(i) / max(float(min(a.sum(), b.sum())), 1.)


def candidates(dets, cls, min_score=.01):
    out = []
    for rank, ph in enumerate(PHRASES[cls]):
        for sc, m in dets.get(ph, []):
            if sc < min_score or m.sum() < 30:
                continue
            for c in out:
                if _iou(c['mask'], m) >= .5:
                    c['n'] += 1
                    if sc > c['score']:
                        c['score'] = float(sc)
                    break
            else:
                out.append(dict(score=float(sc), mask=m, phrase=ph, n=1, rank=rank))
    return sorted(out, key=lambda c: -c['score'])


def size_ok(cls, g, table_z):
    r = SIZE[cls]
    H = float(g['top']) - table_z
    return r['L'][0] <= g['length'] <= r['L'][1] and r['W'][0] <= g['width_local'] <= r['W'][1] and r['H'][0] <= H <= r['H'][1]


def where_of(g, box, table_z):
    """'in_box' if the object's xy centre lies inside the box footprint, else 'table' (anything outside the box is
    to be packed, also when it leans on the box or another object)."""
    c = np.asarray(g['center'], float) - np.asarray(box['center'], float)
    u, v = np.asarray(box['long_axis'], float), np.asarray(box['short_axis'], float)
    if abs(c @ u) < box['length'] / 2 + .005 and abs(c @ v) < box['width'] / 2 + .005:
        return 'in_box'
    return 'table'


def ground(dets, cloud_of, table_z, box_geometry, object_geometry, max_cands=8, box_cloud_of=None, defer=None,
           rescue=None):
    """Pick the box and at most one candidate per object class."""
    log = {}
    box = None
    for c in candidates(dets, 'box')[:3]:
        try:
            g = box_geometry((box_cloud_of or cloud_of)(c['mask']), table_z)
        except Exception as exc:
            log.setdefault('box_reject', []).append(str(exc)[:80])
            continue
        if box is None or (box[1]['note'] != 'measured' and g['note'] == 'measured'):
            box = (c, g)
        if g['note'] == 'measured':
            break
    bmask = box[0]['mask'] if box else None
    pool = []
    for cls in SIZE:
        for c in candidates(dets, cls)[:max_cands]:
            pool.append((c['score'], cls, c))
    pool.sort(key=lambda x: -x[0])
    taken, rej, resc = {}, [], {}

    def consider(sc, cls, c, late):
        if bmask is not None and _iou(c['mask'], bmask) > .5:
            rej.append((cls, round(sc, 3), 'is_box')); return late
        if any(_overlap(c['mask'], t[0]['mask']) > .5 for t in taken.values()):
            rej.append((cls, round(sc, 3), 'overlap')); return late
        try:
            g = object_geometry(cloud_of(c['mask']), table_z)
        except Exception:
            rej.append((cls, round(sc, 3), 'geom'))
            gp = _plane_geom(cls, c, table_z, object_geometry, rescue)
            if gp is not None and sc >= rescue.get('geom_min_score', .85) and cls not in resc and \
                    gp['center'][1] >= ROBOT_Y and (where_of(gp, box[1], table_z) if box else 'table') == 'table':
                resc[cls] = (c, gp, 'table')
            return late
        if late is not None and g['center'][1] < ROBOT_Y:
            rej.append((cls, round(sc, 3), 'robot_zone')); late.append((sc, cls, c)); return late
        w = where_of(g, box[1], table_z) if box else 'table'
        if late is not None and defer and w == 'in_box' and cls in defer['classes'] and sc < defer['max_score'] and \
                (cls not in defer.get('strong', {}) or any(cl == cls and s2 >= defer['strong'][cls] and c2 is not c
                                                           for s2, cl, c2 in pool)):
            rej.append((cls, round(sc, 3), 'inbox_defer')); late.append((sc, cls, c)); return late
        if w != 'in_box' and not size_ok(cls, g, table_z):
            rej.append((cls, round(sc, 3), 'size %.3f/%.3f/%.3f' % (g['length'], g['width_local'], g['top'] - table_z)))
            if rescue and sc >= rescue['min_score'] and cls not in resc:
                gp = _plane_geom(cls, c, table_z, object_geometry, rescue)
                if gp is not None:
                    resc[cls] = (c, gp, w)
                elif _rescue_ok(cls, g, rescue):
                    resc[cls] = (c, g, w)
            return late
        taken[cls] = (c, g, w)
        return late

    late = []
    for sc, cls, c in pool:
        if cls not in taken:
            late = consider(sc, cls, c, late)
    for cls, (c, g, w) in resc.items():
        if cls in taken or any(cl == cls and sc > c['score'] for sc, cl, _ in late):
            continue
        lo, hi = rescue['H'][cls]
        raw = (round(g['length'], 3), round(g['width_local'], 3), round(g['top'] - table_z, 3))
        g['top'] = table_z + float(np.clip(g['top'] - table_z, lo, hi))
        g['top_local'] = table_z + float(np.clip(g['top_local'] - table_z, lo, hi))
        g['length'] = float(min(g['length'], rescue['L_cap'][cls]))
        g['size_rescue'] = raw
        taken[cls] = (c, g, w)
        log.setdefault('size_rescue', []).append((cls, round(c['score'], 3), *raw))
    for sc, cls, c in sorted(late, key=lambda x: -x[0]):
        if cls not in taken:
            consider(sc, cls, c, None)
    log['rejected'] = rej[:12]
    return box, taken, log


def _plane_geom(cls, c, table_z, object_geometry, rescue):
    if not rescue or rescue.get('plane_cloud') is None:
        return None
    try:
        g = object_geometry(rescue['plane_cloud'](c['mask'], .5 * float(rescue['H_mid'][cls])), table_z)
    except Exception:
        return None
    g['plane_footprint'] = True
    return g if _rescue_ok(cls, g, rescue) else None


def _rescue_ok(cls, g, rescue):
    r = SIZE[cls]
    return .9 * r['L'][0] <= g['length'] <= float(rescue.get('L_max', .26)) and \
        .9 * r['W'][0] <= g['width_local'] <= float(rescue.get('W_gain', 1.5)) * r['W'][1]
