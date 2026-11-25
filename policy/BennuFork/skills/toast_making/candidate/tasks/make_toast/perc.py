"""make_toast perception: bread slices, toaster slots, lever. Observation-only (RGB + ft7 model depth + calibration).

Pixel -> world uses the frame's own K / camera pose (USD axes, as agraph.vendor.perception_geometry). Slot openings
and slice top edges are located by intersecting the mask pixels' rays with a horizontal plane whose height comes
from the depth around them (ray-plane: insensitive to the model depth's per-pixel scale errors).
"""
from __future__ import annotations

import numpy as np

from agraph.local_vision import mask_cloud
from agraph.vendor.perception_geometry import backproject


def pixel_rays(K, T, uv):
    """World ray origins (camera centre) and unit directions for pixel coords uv (N,2)."""
    K, T = np.asarray(K, float), np.asarray(T, float)
    uv = np.asarray(uv, float).reshape(-1, 2)
    cam = np.stack(((uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))), 1)
    cam = cam * np.array([1., -1., -1.])
    d = cam @ T[:3, :3].T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return T[:3, 3], d


def ray_plane(K, T, uv, z):
    o, d = pixel_rays(K, T, uv)
    s = (float(z) - o[2]) / np.where(np.abs(d[:, 2]) < 1e-6, -1e-6, d[:, 2])
    return o + d * s[:, None]


def ray_plane_n(K, T, uv, p0, n):
    """Pixel rays intersected with the plane through p0 with normal n (world)."""
    o, d = pixel_rays(K, T, uv)
    n = np.asarray(n, float)
    den = d @ n
    den = np.where(np.abs(den) < 1e-6, 1e-6, den)
    s = ((np.asarray(p0, float) - o) @ n) / den
    return o + d * s[:, None], s


def held_slice_extent(sam, frame, P, tcp, n, log=None):
    """Held slice seen by the head camera: SAM3 bread masks -> rays on the slice plane (through the jaw centre,
    normal = closing axis); the mask whose ft7 points lie on that plane near the hand is the held slice.
    Returns dict(d=centre offset from the TCP along the horizontal in-plane direction u, width, u) or None."""
    tcp = np.asarray(tcp, float)
    n = np.asarray(n, float) / np.linalg.norm(n)
    u = np.cross(n, [0., 0., 1.])
    u /= np.linalg.norm(u)
    dets = detect(sam, frame, P['bread_phrases'], float(P['bread_min_score']))
    best = None
    for dd in dets:
        uv = _pix(dd['mask'])
        if len(uv) < 50:
            continue
        pts, s = ray_plane_n(frame['K'], frame['T_world_camera'], uv, tcp, n)
        if (s <= 0).any():
            continue
        rel = pts - tcp
        near = float(np.median(np.linalg.norm(rel, axis=1)))
        cl = _cloud(frame, dd['mask'])
        off = float(np.median(np.abs((cl - tcp) @ n))) if len(cl) > 20 else 9.
        if near > float(P.get('held_near', .1)) or off > float(P.get('held_plane_tol', .04)):
            continue
        a = rel @ u
        lo, hi = np.percentile(a, [1, 99])
        z = rel[:, 2]
        cand = dict(d=float((lo + hi) / 2), width=float(hi - lo), lo=float(lo), hi=float(hi),
                    zlo=float(np.percentile(z, 1)), zhi=float(np.percentile(z, 99)), near=near, plane_off=off,
                    score=float(dd['score']), px=int(dd['px']), u=u.tolist())
        if best is None or near < best['near']:
            best = cand
    if log:
        log('held_extent', n_dets=len(dets), best=best)
    return best


def held_slice_upright(sam, frame, P, tcp, n, log=None, select='near', pct=1.):
    tcp = np.asarray(tcp, float)
    n = np.asarray(n, float) / np.linalg.norm(n)
    u = np.cross(n, [0., 0., 1.])
    u /= np.linalg.norm(u)
    dets = detect(sam, frame, P['bread_phrases'], float(P['bread_min_score']))
    best = None
    for dd in dets:
        uv = _pix(dd['mask'])
        if len(uv) < 50:
            continue
        pts, s = ray_plane_n(frame['K'], frame['T_world_camera'], uv, tcp, n)
        if (s <= 0).any():
            continue
        rel = pts - tcp
        near = float(np.median(np.linalg.norm(rel, axis=1)))
        cl = _cloud(frame, dd['mask'])
        off = float(np.median(np.abs((cl - tcp) @ n))) if len(cl) > 20 else 9.
        if near > float(P.get('held_near', .1)) or off > float(P.get('held_plane_tol', .04)):
            continue
        a = rel @ u
        lo, hi = np.percentile(a, [pct, 100. - pct])
        z = rel[:, 2]
        cand = dict(d=float((lo + hi) / 2), width=float(hi - lo), lo=float(lo), hi=float(hi),
                    zlo=float(np.percentile(z, 1)), zhi=float(np.percentile(z, 99)), near=near, plane_off=off,
                    score=float(dd['score']), px=int(dd['px']), u=u.tolist(), bottom_deg=None)
        xs, ys = [], []
        w = hi - lo
        for c in np.linspace(lo + .2 * w, hi - .2 * w, 9):
            k = np.abs(a - c) < w * .04
            if k.sum() > 5:
                xs.append(c)
                ys.append(np.percentile(z[k], 3))
        if len(xs) >= 5:
            cand['bottom_deg'] = float(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0])))
        if best is None or (cand['score'] > best['score'] if select == 'score' else near < best['near']):
            best = cand
    if log:
        log('hover_extent', n_dets=len(dets), best=best)
    return best


def flat_slice_extent(sam, frame, P, tcp, e1, z_face, log=None, pred=None, want_angle=False):
    tcp = np.asarray(tcp, float)
    e1 = np.r_[np.asarray(e1, float)[:2], 0.]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross([0., 0., 1.], e1)
    dets = detect(sam, frame, P['bread_phrases'], float(P['bread_min_score']))
    best = None
    for dd in dets:
        uv = _pix(dd['mask'])
        if len(uv) < 50:
            continue
        pts = ray_plane(frame['K'], frame['T_world_camera'], uv, z_face)
        rel = pts[:, :2] - tcp[:2]
        a, b = rel @ e1[:2], rel @ e2[:2]
        near = float(np.median(np.hypot(a, b)))
        if near > float(P.get('flat_near', .12)):
            continue
        lo_a, hi_a = np.percentile(a, [2, 98])
        lo_b, hi_b = np.percentile(b, [2, 98])
        cand = dict(far=float(hi_a), back=float(lo_a), mid=float((lo_b + hi_b) / 2), width=float(hi_b - lo_b),
                    depth=float(hi_a - lo_a), near=near, score=float(dd['score']), px=int(dd['px']))
        if want_angle:
            cand['_ab'] = (a, b)
        cand['key'] = near if pred is None else abs(cand['far'] - pred[0]) + abs(cand['mid'] - pred[1])
        if best is None or cand['key'] < best['key']:
            best = cand
    if want_angle and best is not None:
        try:
            best['ang'], best['ang_spread'], best['ang_parts'] = flat_slice_angle(*best.pop('_ab'))
        except Exception:
            best.pop('_ab', None)
    if log:
        log('flat_extent', n_dets=len(dets), best=best)
    return best


def flat_slice_angle(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    parts = {}
    lo, hi = np.percentile(b, [2, 98])
    w = hi - lo
    xs, ys = [], []
    for c in np.linspace(lo + .2 * w, hi - .2 * w, 9):
        m = np.abs(b - c) < w * .04
        if m.sum() > 5:
            xs.append(c)
            ys.append(np.percentile(a[m], 97))
    if len(xs) >= 5:
        parts['far'] = -float(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0]))) - 4.26
    far = np.percentile(a, 98)
    side = []
    for sgn in (1., -1.):
        xs, ys = [], []
        for c in np.linspace(far - .075, far - .015, 7):
            m = np.abs(a - c) < .004
            if m.sum() > 5:
                xs.append(c)
                ys.append(np.percentile(sgn * b[m], 97) * sgn)
        if len(xs) >= 4:
            side.append(float(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0]))))
    if side:
        parts['side'] = float(np.mean(side)) - 2.35
    best = None
    for t in np.arange(-25., 25.1, .5):
        c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
        u, v = a * c + b * s, -a * s + b * c
        ar = (np.percentile(u, 99) - np.percentile(u, 1)) * (np.percentile(v, 99) - np.percentile(v, 1))
        if best is None or ar < best[0]:
            best = (ar, t)
    parts['rect'] = float(best[1]) - 4.37
    vals = list(parts.values())
    return float(np.median(vals)), float(max(vals) - min(vals)), {k: round(v, 2) for k, v in parts.items()}


def _pix(mask):
    v, u = np.nonzero(mask)
    return np.stack((u, v), 1).astype(float)


def _cloud(frame, mask):
    c = mask_cloud(frame['depth'], frame['K'], frame['T_world_camera'], mask)
    return c[np.isfinite(c).all(1)] if len(c) else np.zeros((0, 3))


def _dilate(mask, r):
    m = np.asarray(mask, bool)
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def detect(sam, frame, phrases, min_score, crop=None, keep=8, min_pixels=30):
    prompts = [dict(phrase=p, crop=list(crop)) if crop is not None else p for p in phrases]
    return sam.detect(frame['rgb'], prompts, min_score=min_score, keep=keep, min_pixels=min_pixels)


def find_slices(sam, frame, P, log=None, exclude=None, min_top=None):
    """Bread slices standing in the shelf."""
    dets = detect(sam, frame, P['bread_phrases'], float(P['bread_min_score']))
    rows = []
    for d in dets:
        if d['px'] > int(P['bread_max_px']) or d['px'] < int(P['bread_min_px']):
            continue
        c = _cloud(frame, d['mask'])
        if len(c) < 30:
            continue
        rows.append(dict(score=float(d['score']), px=int(d['px']), mask=d['mask'], cloud=c,
                         med=np.median(c, 0), top_z=float(np.percentile(c[:, 2], 95))))
    if min_top is not None:
        low = [r['top_z'] for r in rows if r['top_z'] < min_top]
        rows = [r for r in rows if r['top_z'] >= min_top]
        if low and log:
            log('slices_below_min_top', top_z=low, min_top=min_top)
    if exclude is not None:
        dropped = [r['med'][:2].tolist() for r in rows if exclude(r['med'][:2])]
        rows = [r for r in rows if not exclude(r['med'][:2])]
        if dropped and log:
            log('slices_excluded', xy=dropped)
    if not rows:
        return None
    rows.sort(key=lambda r: -r['score'])
    seed = rows[0]
    row = [r for r in rows if np.hypot(*(r['med'][:2] - seed['med'][:2])) < float(P['row_radius'])]
    row = row[:int(P['max_slices'])]
    top_z = float(np.median([r['top_z'] for r in row]))
    low = float(P.get('row_low_drop', 0.))
    if low > 0 and len(row) > 1:
        keep = [r for r in row if r['top_z'] > top_z - low]
        if len(keep) < len(row) and log:
            log('slices_low_dropped', top_z=[r['top_z'] for r in row if r not in keep], ref=top_z)
        row = keep or row
        top_z = float(np.median([r['top_z'] for r in row]))
    C = np.array([r['med'][:2] for r in row])
    if len(row) >= 3:
        u, s, vt = np.linalg.svd(C - C.mean(0))
        axis = vt[0]
    else:
        pts = row[0]['cloud'][:, :2]
        u, s, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
        axis = vt[1]
    axis = axis / np.linalg.norm(axis)
    if axis[0] < 0:
        axis = -axis
    K, T = frame['K'], frame['T_world_camera']
    out = []
    for r in row:
        c = r['cloud']
        band = c[c[:, 2] > r['top_z'] - float(P['top_band'])]
        ctr = np.median(band if len(band) > 20 else c, 0)
        m = r['mask']
        cols = np.nonzero(m.any(0))[0]
        top_uv = np.array([[u, np.argmax(m[:, u])] for u in cols], float)
        rp = ray_plane(K, T, top_uv, top_z - float(P['edge_drop']))
        out.append(dict(score=r['score'], px=r['px'], top_z=r['top_z'], center=ctr[:2].tolist(),
                        center_rp=np.median(rp[:, :2], 0).tolist(), med=r['med'].tolist(),
                        along=float(ctr[:2] @ axis)))
    out.sort(key=lambda s: s['along'])
    if log:
        log('slices', n=len(out), axis=axis.tolist(), top_z=top_z,
            slices=[{k: v for k, v in s.items()} for s in out])
    return dict(slices=out, axis=axis.tolist(), top_z=top_z)


def find_toaster(sam, frame, P, avoid_xy=(), log=None):
    """Toaster slot openings. Returns dict(slots=[dict(center, long_axis, width, length)], top_z, body_center,
    yaw_axis) or None."""
    dets = detect(sam, frame, P['slot_phrases'], float(P['slot_min_score']), min_pixels=int(P['slot_min_px']))
    K, T = frame['K'], frame['T_world_camera']
    cands = []
    for d in dets:
        m = d['mask']
        ring = _dilate(m, int(P['ring_px'])) & ~_dilate(m, 2)
        rc = _cloud(frame, ring)
        if len(rc) < 30:
            continue
        top_z = float(np.percentile(rc[:, 2], float(P['top_pct'])))
        pts = ray_plane(K, T, _pix(m), top_z)[:, :2]
        ctr = np.median(pts, 0)
        if any(np.hypot(*(ctr - np.asarray(a[:2], float))) < float(P['slot_clear_of_bread']) for a in avoid_xy):
            continue
        u, s, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
        long_axis = vt[0]
        if long_axis[1] < 0:
            long_axis = -long_axis
        w_axis = np.array([-long_axis[1], long_axis[0]])
        a = (pts - ctr) @ long_axis
        b = (pts - ctr) @ w_axis
        length = float(np.percentile(a, 97) - np.percentile(a, 3))
        width = float(np.percentile(b, 97) - np.percentile(b, 3))
        cands.append(dict(score=float(d['score']), px=int(d['px']), center=ctr, long_axis=long_axis, width=width,
                          length=length, top_z=top_z))
    ok = [c for c in cands if float(P['slot_len'][0]) < c['length'] < float(P['slot_len'][1])
          and top_z_ok(c['top_z'], P)]
    if log:
        log('slot_cands', cands=[dict(score=c['score'], px=c['px'], center=c['center'].tolist(),
                                      long=c['long_axis'].tolist(), width=c['width'], length=c['length'],
                                      top_z=c['top_z']) for c in cands])
    if not ok:
        return None
    ok.sort(key=lambda c: -c['score'])
    narrow = [c for c in ok if c['width'] <= float(P['merged_min_width'])]
    best = narrow[0] if narrow else ok[0]
    w_axis = np.array([-best['long_axis'][1], best['long_axis'][0]])
    pair, side_hint = None, 0.
    for c in ok:
        if c is best:
            continue
        dd = c['center'] - best['center']
        across = float(dd @ w_axis)
        similar = max(c['width'], best['width']) < 1.5 * min(c['width'], best['width'])
        if (abs(float(dd @ best['long_axis'])) < .03 and .015 < abs(across) < .075 and similar
                and abs(float(c['long_axis'] @ best['long_axis'])) > .95):
            pair = c
            break
        if not similar and abs(across) < .06 and c['width'] > best['width'] and side_hint == 0.:
            side_hint = float(np.sign(across))
    if pair is not None:
        slots = [best, pair]
    elif best['width'] > float(P['merged_min_width']) and not (
            P.get('split_min_pitch') and best['width'] / 2 < float(P['split_min_pitch'])):
        q = best['width'] / 4
        slots = [dict(best, center=best['center'] + w_axis * q, width=best['width'] / 2),
                 dict(best, center=best['center'] - w_axis * q, width=best['width'] / 2)]
    else:
        slots = [best]
    halves = len(slots) == 2 and abs(float((slots[1]['center'] - slots[0]['center']) @ w_axis)) < .035
    if P.get('hole_fallback') and (len(slots) == 1 or halves) and frame.get('depth') is not None:
        try:
            hs = slots_from_holes(frame, best['center'], best['long_axis'], best['top_z'], P)
        except Exception:
            hs = None
        lr, wr = P.get('hole_len', [.06, .135]), P.get('hole_wid', [.015, .055])
        hs = [h for h in (hs or []) if lr[0] < h['length'] < lr[1] and wr[0] < h['width'] < wr[1]]
        a0 = float(best['center'] @ best['long_axis'])
        def at(h):
            c = np.asarray(h['center'], float)
            return c + best['long_axis'] * (a0 - float(c @ best['long_axis']))
        if len(hs) == 2 and .035 < abs(float((hs[1]['center'] - hs[0]['center']) @ w_axis)) < .075:
            slots = [dict(best, center=at(h), width=h['width'], holes=True) for h in hs]
        if log:
            log('slot_holes', n=len(hs), used=bool(slots and slots[0].get('holes')))
    top_z = float(np.median([s['top_z'] for s in slots]))
    la = np.mean([s['long_axis'] * np.sign(s['long_axis'] @ slots[0]['long_axis']) for s in slots], 0)
    la /= np.linalg.norm(la)
    lb = float(P.get('slot_long_bias', 0.))
    if lb:
        slots = [dict(s, center=s['center'] + la * lb) for s in slots]
    body = np.mean([s['center'] for s in slots], 0)
    res = dict(slots=[dict(center=s['center'].tolist(), width=s['width'], length=s['length'], score=s['score'])
                      for s in slots], top_z=top_z, long_axis=la.tolist(), body_center=body.tolist(),
               side_hint=side_hint)
    if log:
        log('toaster', **res)
    return res


def top_z_ok(z, P):
    lo, hi = P['toaster_top_above_table']
    return float(P['table_z']) + lo < z < float(P['table_z']) + hi


def find_lever(sam, frame, toaster, P, log=None):
    """Lever on the toaster face toward the robot."""
    K, T = frame['K'], frame['T_world_camera']
    body = np.asarray(toaster['body_center'], float)
    la = np.asarray(toaster['long_axis'], float)
    pts = []
    for sx in (-.15, .15):
        for sy in (-.1, .1):
            for z in (float(P['table_z']), toaster['top_z']):
                p = np.r_[body + la * sx + np.array([-la[1], la[0]]) * sy, z]
                pts.append(p)
    from agraph.vendor.perception_geometry import project
    uv = project(np.array(pts), np.asarray(K, float), np.asarray(T, float))
    h, w = frame['depth'].shape[:2]
    crop = [max(0, float(uv[:, 0].min())), max(0, float(uv[:, 1].min())), min(w - 1, float(uv[:, 0].max())),
            min(h - 1, float(uv[:, 1].max()))]
    dets = detect(sam, frame, P['lever_phrases'], float(P['lever_min_score']), crop=crop, min_pixels=15)
    best = None
    for d in dets:
        if d['px'] > int(P['lever_max_px']):
            continue
        c = _cloud(frame, d['mask'])
        if len(c) < 8:
            continue
        xyz = np.median(c, 0)
        rel = xyz[:2] - body
        along = float(rel @ la)
        across = float(rel @ np.array([-la[1], la[0]]))
        if not (float(P['table_z']) + .005 < xyz[2] < toaster['top_z'] - .01):
            continue
        lo, hi = P['lever_along']
        if not (lo < along < hi and abs(across) < float(P['lever_across'])):
            continue
        key = d['score']
        if best is None or key > best[0]:
            best = (key, dict(xyz=xyz.tolist(), score=float(d['score']), px=int(d['px']), phrases=d['phrases'],
                              along=along, across=across, top=float(np.percentile(c[:, 2], 90))))
    if log:
        log('lever', crop=crop, found=best is not None, lever=None if best is None else best[1],
            n=len(dets))
    return None if best is None else best[1]


def slots_from_holes(frame, center, long_axis, top_z, P):
    """Slot openings from depth: over the toaster top (ray-plane at the rim height, around a detected opening),
    pixels whose depth point lies well below the rim look into a slot. Their rim-plane footprint is the openings'
    outline (no SAM mask extent involved); split across the width axis at the largest gap in coverage.
    Returns list of dict(center, width, length) (1 or 2) or None."""
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    depth = np.asarray(frame['depth'], float).squeeze()
    h, w = depth.shape
    vv, uu = np.mgrid[:h, :w]
    uv = np.stack((uu.ravel(), vv.ravel()), 1).astype(float)
    rp = ray_plane(K, T, uv, top_z)[:, :2]
    la = np.asarray(long_axis, float)
    wa = np.array([-la[1], la[0]])
    a = (rp - center) @ la
    b = (rp - center) @ wa
    R = P.get('hole_region', [0.08, 0.09])
    sel = (np.abs(b) < R[0]) & (np.abs(a) < R[1])
    if sel.sum() < 100:
        return None

    d = depth.ravel()
    o = T[:3, 3]
    cam = np.stack(((uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))), 1)
    zw = (cam * d[:, None] * np.array([1., -1., -1.])) @ T[:3, :3].T
    zw = zw[:, 2] + o[2]
    hole = sel & np.isfinite(d) & (zw < top_z - float(P.get('hole_depth', .03))) & (zw > float(P['table_z']) + .01)
    if hole.sum() < 80:
        return None
    hb, ha = b[hole], a[hole]
    edges = np.arange(-R[0], R[0] + 1e-9, .002)
    cnt, _ = np.histogram(hb, edges)
    minc = max(3, int(.15 * np.percentile(cnt[cnt > 0], 90))) if (cnt > 0).any() else 3
    on = cnt >= minc
    runs, k = [], 0
    while k < len(on):
        if on[k]:
            j = k
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            runs.append((edges[k], edges[j + 1], int(cnt[k:j + 1].sum())))
            k = j + 1
        else:
            k += 1
    runs = [r for r in runs if r[1] - r[0] >= float(P.get('hole_min_width', .012))]
    runs.sort(key=lambda r: -r[2])
    runs = sorted(runs[:2], key=lambda r: r[0])
    out = []
    for lo, hi, n in runs:
        m = (hb >= lo) & (hb <= hi)
        al = ha[m]
        alo, ahi = np.percentile(al, 3), np.percentile(al, 97)
        cw = (lo + hi) / 2
        ca = (alo + ahi) / 2
        out.append(dict(center=(np.asarray(center, float) + wa * cw + la * ca), width=float(hi - lo),
                        length=float(ahi - alo), n=n))
    return out or None


def lever_look(frame, xyz, w, P):
    """Head-frame lever state (pure image processing, no model): sample the robot-facing face plane on a grid
    around the detected lever (across x vertical, metres), classify pixels against the body brightness of two side
    strips: dark = slot the lever runs in, bright = white knob on a grey body. Returns centroids (m, relative to
    xyz) or None when the grid is off-image. Pressed lever: dark centroid rises (more slot visible above the knob),
    bright knob centroid drops."""
    from agraph.vendor.perception_geometry import project
    rgb = np.asarray(frame['rgb'])
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    xyz = np.asarray(xyz, float)
    w3 = np.r_[np.asarray(w, float)[:2], 0.]
    st = float(P['lv_step'])
    t = np.arange(float(P['lv_zlo']), float(P['lv_zhi']) + 1e-9, st)
    t = t[xyz[2] + t > float(P['table_z']) + float(P['lv_table_clear'])]
    h, wd = rgb.shape[:2]

    def sample(s):
        S, Z = np.meshgrid(s, t)
        pts = xyz[None] + S.ravel()[:, None] * w3[None] + Z.ravel()[:, None] * np.r_[0, 0, 1.][None]
        cam = (pts - T[:3, 3]) @ T[:3, :3] * np.array([1., -1., -1.])
        if (cam[:, 2] < .05).any():
            return None
        uv = np.round(project(pts, K, T)).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < wd) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if ok.mean() < .9:
            return None
        g = np.full(len(pts), np.nan)
        g[ok] = rgb[uv[ok, 1], uv[ok, 0], :3].astype(float).mean(1)
        return g, S.ravel(), Z.ravel()
    hw, sw = float(P['lv_half']), float(P['lv_side'])
    col = sample(np.arange(-hw, hw + 1e-9, st))
    side = sample(np.r_[np.arange(-sw - .015, -sw, st), np.arange(sw, sw + .015, st)])
    if col is None or side is None or len(t) < 5:
        return None
    g, S, Z = col
    med = float(np.nanmedian(side[0]))
    dark = g < float(P['lv_dark']) * med
    bright = g > max(float(P['lv_bright']) * med, med + 40)
    out = dict(med=round(med, 1), dark_frac=round(float(dark.mean()), 3), bright_frac=round(float(bright.mean()), 3))
    if dark.sum() >= 3:
        out.update(dz=float(Z[dark].mean()), ds=float(S[dark].mean()))
    if bright.sum() > 5:
        out.update(bz=float(Z[bright].mean()), bs=float(S[bright].mean()))
    return out


def slot_bread(frame, center, long_axis, length, width, top_z, P):
    """Head-frame slot occupancy (pure image processing, no model): fraction of bread-coloured pixels (hue 32-65
    deg, saturation > .25, value > .45) on a grid over the slot opening at the rim height. An empty slot shows its
    dark interior or the toaster body; a slice in it (seated or sticking up) shows its yellow crust/crumb.
    Returns the fraction, or None when the opening is off-image."""
    from agraph.vendor.perception_geometry import project
    rgb = np.asarray(frame['rgb'])
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    la = np.r_[np.asarray(long_axis, float)[:2], 0.]
    la /= np.linalg.norm(la)
    wa = np.array([-la[1], la[0], 0.])
    st = float(P.get('occ_step', .002))
    A, B = np.meshgrid(np.arange(-length / 2, length / 2 + 1e-9, st), np.arange(-width / 2, width / 2 + 1e-9, st))
    pts = np.r_[np.asarray(center, float)[:2], float(top_z)][None] + A.ravel()[:, None] * la + B.ravel()[:, None] * wa
    uv = np.round(project(pts, K, T)).astype(int)
    h, wd = rgb.shape[:2]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < wd) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if ok.mean() < .9:
        return None
    x = rgb[uv[ok, 1], uv[ok, 0], :3].astype(float) / 255.
    mx, mn = x.max(1), x.min(1)
    d = mx - mn + 1e-9
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    sat = (mx - mn) / (mx + 1e-6)
    br = (hue > float(P.get('occ_hue', [32, 65])[0])) & (hue < float(P.get('occ_hue', [32, 65])[1])) \
        & (sat > float(P.get('occ_sat', .25))) & (mx > float(P.get('occ_val', .45)))
    return float(br.mean())
