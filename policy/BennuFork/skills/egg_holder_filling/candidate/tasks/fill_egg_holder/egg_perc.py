"""Depth + colour perception for fill_egg_holder (branch r0A_alt)."""
from __future__ import annotations

import math
import numpy as np
from scipy import ndimage

RES = .0025
X0, X1, Y0, Y1 = -.60, .60, -.40, .25


def world_points(frame):
    depth = np.asarray(frame['depth'], float)
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    h, w = depth.shape
    yy, xx = np.mgrid[:h, :w]
    rays = np.stack(((xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(depth)), -1)
    cam = rays * depth[..., None] * np.array([1., -1., -1.])
    P = cam @ T[:3, :3].T + T[:3, 3]
    P[~np.isfinite(depth) | (depth < .015)] = np.nan
    return P


def table_height(P, fallback=.765):
    z = P[..., 2]
    ws = (P[..., 0] > -.6) & (P[..., 0] < .6) & (P[..., 1] > -.36) & (P[..., 1] < .2)
    pts = z[ws & (z > .70) & (z < .82)]
    if len(pts) < 500:
        return float(fallback)
    hist, edges = np.histogram(pts, bins=np.arange(.70, .82, .002))
    k = int(np.argmax(hist))
    band = pts[(pts >= edges[k] - .003) & (pts <= edges[k + 1] + .003)]
    return float(np.median(band))


def cell(xy):
    return int((xy[1] - Y0) / RES), int((xy[0] - X0) / RES)


def cell_xy(r, c):
    return np.array([X0 + (c + .5) * RES, Y0 + (r + .5) * RES])


def maps(P, rgb, drop=None):
    """-> (hm max z per cell, NaN unobserved; col rgb of the top-most point per cell)."""
    H, W = int((Y1 - Y0) / RES), int((X1 - X0) / RES)
    pts = P.reshape(-1, 3)
    cols = np.asarray(rgb, float).reshape(-1, 3)
    ok = np.isfinite(pts).all(1)
    if drop is not None:
        ok &= ~drop.reshape(-1)
    pts, cols = pts[ok], cols[ok]
    r = ((pts[:, 1] - Y0) / RES).astype(int)
    c = ((pts[:, 0] - X0) / RES).astype(int)
    inb = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    pts, cols, r, c = pts[inb], cols[inb], r[inb], c[inb]
    idx = r * W + c
    order = np.argsort(pts[:, 2])
    hm = np.full(H * W, -np.inf)
    col = np.zeros((H * W, 3))
    hm[idx[order]] = pts[order, 2]
    col[idx[order]] = cols[order]
    hm = hm.reshape(H, W)
    col = col.reshape(H, W, 3)
    filled = ndimage.maximum_filter(hm, 3)
    hole = ~np.isfinite(hm) & np.isfinite(filled)
    hm = np.where(np.isfinite(hm), hm, filled)
    for k in range(3):
        col[..., k] = np.where(hole, ndimage.maximum_filter(col[..., k], 3), col[..., k])
    hm[~np.isfinite(hm)] = np.nan
    return hm, col


def rect(xy):
    """Min-area rectangle: center, yaw of long side, (long, short)."""
    best = None
    for deg in np.arange(0., 180., 1.5):
        t = np.radians(deg)
        u = np.array([np.cos(t), np.sin(t)])
        v = np.array([-u[1], u[0]])
        a, b = xy @ u, xy @ v
        lo_a, hi_a = np.quantile(a, [.01, .99])
        lo_b, hi_b = np.quantile(b, [.01, .99])
        area = (hi_a - lo_a) * (hi_b - lo_b)
        if (hi_a - lo_a) >= (hi_b - lo_b) and (best is None or area < best[0]):
            best = (area, t, u, v, lo_a, hi_a, lo_b, hi_b)
    _, t, u, v, lo_a, hi_a, lo_b, hi_b = best
    center = u * (lo_a + hi_a) / 2 + v * (lo_b + hi_b) / 2
    return center, float(t), (float(hi_a - lo_a), float(hi_b - lo_b))


def _xy(rr, cc):
    return np.stack([X0 + (cc + .5) * RES, Y0 + (rr + .5) * RES], 1)


def white_mask(col):
    mx, mn = col.max(-1), col.min(-1)
    return (mn > 175) & (mx - mn < 22)


def egg_mask(col):
    R, G, B = col[..., 0], col[..., 1], col[..., 2]
    return (R > 200) & (B > 160) & (R - B > 12) & (R - B < 58) & (R - G < 28) & (G - B > 4)


def find_holder(rel, col, p):
    for la in p['lid_above_try']:
        h = _find_holder(rel, col, dict(p, lid_above=la))
        if h is not None and min(h['dims']) >= p['base_min']:
            h['lid_above_used'] = la
            return h
    return None


def _find_holder(rel, col, p):
    above = np.nan_to_num(rel, nan=-1) > p['above']
    wm = white_mask(col) & above
    wm = ndimage.binary_opening(wm, iterations=1)
    lab, n = ndimage.label(ndimage.binary_closing(wm, iterations=2))
    best = None
    for i in range(1, n + 1):
        rr, cc = np.nonzero(lab == i)
        if len(rr) < p['holder_min_cells']:
            continue
        if best is None or len(rr) > len(best[0]):
            best = (rr, cc)
    if best is None:
        return None
    rr, cc = best
    M = np.zeros(rel.shape, bool)
    M[rr, cc] = True
    M = ndimage.binary_dilation(M, iterations=4) & above & ~ndimage.binary_dilation(egg_mask(col), iterations=1)
    lab2, _ = ndimage.label(M)
    keep = np.unique(lab2[rr, cc])
    M = np.isin(lab2, keep[keep > 0])
    rr, cc = np.nonzero(M)
    h = np.nan_to_num(rel[rr, cc])
    lid = (h > p['lid_above']) & white_mask(col)[rr, cc]
    base_sel = ~lid
    xy = _xy(rr, cc)
    if base_sel.sum() < 50:
        return None
    center, yaw, dims = rect(xy[base_sel])
    if lid.sum() >= 20:
        u = np.array([np.cos(yaw), np.sin(yaw)])
        v = np.array([-u[1], u[0]])
        d = xy[lid].mean(0) - center
        n0 = u * np.sign(d @ u) if abs(d @ u) >= abs(d @ v) else v * np.sign(d @ v)
        s_all = xy @ n0
        s_lid = float(np.quantile(s_all[lid], .05))
        base_sel = base_sel & (s_all < s_lid - .004)
        if base_sel.sum() >= 50:
            center, yaw, dims = rect(xy[base_sel])
    if base_sel.sum() < 50:
        return None
    hb = h[base_sel]
    rim = float(np.quantile(hb, .8))
    out = dict(center=center, yaw=yaw, dims=dims, rim=rim, n=len(rr), rr=rr, cc=cc,
               lid_n=int(lid.sum()), lid_top=float(h.max()))
    u = np.array([np.cos(yaw), np.sin(yaw)])
    v = np.array([-u[1], u[0]])
    if lid.sum() >= 20:
        d = xy[lid].mean(0) - center
        cand = [(abs(d @ u), u * np.sign(d @ u), dims[0]), (abs(d @ v), v * np.sign(d @ v), dims[1])]
        cand.sort(key=lambda c: -c[0])
        n_out, half = cand[0][1], cand[0][2] / 2
        out['hinge_dir'] = n_out
        out['lid_xy'] = xy[lid].mean(0)
        s = (xy[lid] - center) @ n_out
        out['lid_s'] = (float(np.quantile(s, .05)), float(np.quantile(s, .95)))
        out['base_half_n'] = float(half)
    lows = base_sel & (h < p['cup_floor_below'])
    a = (xy - center) @ u
    b = (xy - center) @ v
    cups = []
    for sa in (-1, 1):
        for sb in (-1, 1):
            guess = center + sa * dims[0] / 4 * u + sb * dims[1] / 4 * v
            q = lows & (np.sign(a) == sa) & (np.sign(b) == sb) & (np.abs(a) < dims[0] / 2 - .006) & \
                (np.abs(b) < dims[1] / 2 - .006)
            if q.sum() >= 8:
                c = xy[q].mean(0)
                if np.linalg.norm(c - guess) > .015:
                    c = guess
            else:
                c = guess
            cups.append(c)
    out['cups'] = [np.asarray(c) for c in cups]
    if p.get('cup_tmpl') and 'hinge_dir' in out:
        out['cups_raw'] = out['cups']
        out['cups'] = _cup_template(out, p)
    out['base_mask_cells'] = (rr[base_sel], cc[base_sel])
    return out


def _cup_template(h, p):
    """md: rigid 2x2 cup template."""
    n = np.asarray(h['hinge_dir'], float)
    n = n / np.linalg.norm(n)
    w = np.array([-n[1], n[0]])
    c0 = np.asarray(h['center'], float) + n * (p['tmpl_half_n'] - h['base_half_n'])
    if p.get('tmpl_x_bias'):
        a, b = p['tmpl_x_bias']
        c0[0] -= a + b * float(h['center'][0])
    T = [c0 + sa * p['tmpl_pitch_w'] / 2 * w + sb * p['tmpl_pitch_n'] / 2 * n for sa in (-1, 1) for sb in (-1, 1)]
    from itertools import permutations
    raw = h['cups']
    best = min(permutations(range(4)), key=lambda pm: sum(np.linalg.norm(raw[i] - T[j]) for i, j in enumerate(pm)))
    h['tmpl_center'] = c0
    return [np.asarray(T[j]) for j in best]


def _bil(g, u, v):
    H, W = g.shape
    u = np.clip(u, 0, W - 1.001)
    v = np.clip(v, 0, H - 1.001)
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u - x0, v - y0
    return (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x0 + 1] * fx * (1 - fy) + g[y0 + 1, x0] * (1 - fx) * fy
            + g[y0 + 1, x0 + 1] * fx * fy)


def _project(K, T, X):
    c = ((X - T[:3, 3]) @ T[:3, :3]) * np.array([1., -1., -1.])
    return K[0, 0] * c[..., 0] / c[..., 2] + K[0, 2], K[1, 1] * c[..., 1] / c[..., 2] + K[1, 2]


def _fit_hole(g, K, T, zp, c0, p):
    """One top-plate hole: search of centre (on the plate plane z = zp) and radius maximising the median
    contrast g(ring just outside) - g(ring just inside) of the projected circle; 1 mm grid, then .25 mm."""
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.stack((np.cos(th), np.sin(th)), -1)
    rs = np.arange(p['hole_r'][0], p['hole_r'][1] + 1e-9, .001)

    def search(c, span, step, radii):
        dx = np.arange(-span, span + 1e-9, step)
        C = np.stack(np.meshgrid(dx, dx, indexing='ij'), -1).reshape(-1, 2) + c
        best = (-1e9, None, None)
        for r in radii:
            side = []
            for rr in (r + .0015, r - .0015):
                X = np.concatenate([C[:, None, :] + rr * ring[None], np.full((len(C), len(th), 1), zp)], -1)
                side.append(_bil(g, *_project(K, T, X)))
            s = np.median(side[0] - side[1], 1)
            k = int(np.argmax(s))
            if s[k] > best[0]:
                best = (float(s[k]), C[k], float(r))
        return best
    c, edge = c0, True
    for _ in range(2):
        _, c1, r1 = search(c, p['hole_span'], .001, rs)
        edge = bool(np.abs(c1 - c).max() > p['hole_span'] - .0005)
        c = c1
        if not edge:
            break
    sc, c2, r2 = search(c, .0015, .00025, [r for r in rs if abs(r - r1) < .0015])
    return dict(c=c2, r=r2, score=sc, off=float(np.linalg.norm(c2 - c0)), edge=edge or float(np.linalg.norm(c2 - c0)) > .025)


def fit_holes(frame, rgb, h, tz, p):
    """f1026d: the 4 top-plate holes are darker discs on the white plate in the head RGB."""
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    g = np.asarray(rgb, float)[..., :3].mean(2)
    zp = tz + p['hole_zp']
    tm = [np.asarray(c, float) for c in h['cups']]
    fits = [_fit_hole(g, K, T, zp, c, p) for c in tm]
    good = [f['score'] >= p['hole_min_score'] and not f['edge']
            and p['hole_r'][0] < f['r'] < p['hole_r'][1] for f in fits]
    info = dict(ok=False, score=[round(f['score'], 1) for f in fits], r=[round(f['r'], 4) for f in fits],
                off=[round(f['off'], 4) for f in fits], good=good)
    h['hole_fit'] = info
    if sum(good) < 3:
        info['why'] = 'few good holes'
        return
    sh = np.mean([fits[i]['c'] - tm[i] for i in range(4) if good[i]], 0)
    holes = [fits[i]['c'] if good[i] else tm[i] + sh for i in range(4)]
    D = lambda i, j: float(np.linalg.norm(holes[i] - holes[j]))
    sides = [(D(0, 1), D(2, 3)), (D(0, 2), D(1, 3)), (D(0, 3), D(1, 2))]
    info['sides'] = [[round(a, 4), round(b, 4)] for a, b in sides]
    if max(abs(a - b) for a, b in sides) > p['hole_rigid_tol'] or not all(.035 < a < .08 for a, _ in sides[:2]):
        info['why'] = 'not rigid'
        return
    n = np.asarray(h['hinge_dir'], float)
    n = n / np.linalg.norm(n)
    gc = np.mean(holes, 0)
    cups = []
    for q in holes:
        o = q - gc
        o = o - (o @ n) * n
        o = o / max(np.linalg.norm(o), 1e-9)
        cups.append(q + p['hole_aim'][0] * o + p['hole_aim'][1] * n)
    info.update(ok=True, holes=[np.round(q, 4).tolist() for q in holes])
    h['cups_tmpl'] = tm
    h['cups'] = cups


def find_eggs(P, rgb, tz, holder, p):
    """Egg cores in image space: warm cream pixels, opened to drop the speckled basket weave; each core blob
    -> world points -> center (xy of its upper part), top height, long-axis yaw (from the loose egg mask
    around the core)."""
    rgb = np.asarray(rgb, float)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    loose = (R > 185) & (B > 135) & (R - B > 10) & (R - B < 70) & (R - G < 34)
    core = (R > 200) & (B > 150) & (R - B > 12) & (R - B < 62) & (R - G < 30)
    core = ndimage.binary_opening(core, structure=np.ones((3, 3)), iterations=2)
    lab, n = ndimage.label(core)
    Hm = None
    if holder is not None:
        Hm = np.zeros((int((Y1 - Y0) / RES), int((X1 - X0) / RES)), bool)
        Hm[holder['rr'], holder['cc']] = True
        Hm = ndimage.binary_dilation(Hm, iterations=2)
    eggs = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < p['egg_min_px']:
            continue
        pts = P[m]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < p['egg_min_px'] // 2:
            continue
        rel = pts[:, 2] - tz
        if np.median(rel) < p['egg_above']:
            continue
        top = float(np.quantile(rel, .95))
        hi = pts[rel >= top - .006]
        c = hi[:, :2].mean(0)
        if holder is not None:
            u = np.array([np.cos(holder['yaw']), np.sin(holder['yaw'])])
            v = np.array([-u[1], u[0]])
            d = c - holder['center']
            if abs(d @ u) < holder['dims'][0] / 2 + .012 and abs(d @ v) < holder['dims'][1] / 2 + .012:
                continue
        if Hm is not None:
            r_, c_ = cell(c)
            if 0 <= r_ < Hm.shape[0] and 0 <= c_ < Hm.shape[1] and Hm[r_, c_]:
                continue
        grown = m.copy()
        for _ in range(6):
            grown = ndimage.binary_dilation(grown) & (loose | m)
        gp = P[grown]
        gp = gp[np.isfinite(gp).all(1)]
        gp = gp[(gp[:, 2] - tz > top - .03) & (np.linalg.norm(gp[:, :2] - c, axis=1) < .04)]
        xy = gp[:, :2] if len(gp) >= 20 else pts[:, :2]
        cen, yaw, dims = rect(xy)
        eggs.append(dict(center=c, blob_center=cen, yaw=yaw, dims=dims, top=top, n=int(m.sum()),
                         px=np.argwhere(m).mean(0)))
    return eggs


def _kmeans(xy, k, iters=20):
    rng = np.random.default_rng(0)
    best = None
    for trial in range(4):
        cen = xy[rng.choice(len(xy), k, replace=False)]
        for _ in range(iters):
            d = ((xy[:, None] - cen[None]) ** 2).sum(-1)
            lab = d.argmin(1)
            new = np.array([xy[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)])
            if np.allclose(new, cen):
                break
            cen = new
        cost = float(d.min(1).sum())
        if best is None or cost < best[0]:
            best = (cost, lab)
    lab = best[1]
    return [np.nonzero(lab == j)[0] for j in range(k)]


def scan(frame, rgb, hand_points=None, params=None):
    p = dict(above=.005, holder_min_cells=300, lid_above=.07, lid_above_try=(.07, .09, .11), base_min=.08, cup_floor_below=.025, egg_above=.008,
             egg_min_px=110, hand_radius=.012, table_z_fallback=.765,
             cup_tmpl=True, tmpl_pitch_w=.062, tmpl_pitch_n=.054, tmpl_half_n=.0565,
             hole_fit=False, hole_zp=.0447, hole_span=.012, hole_r=(.018, .028), hole_min_score=8., hole_rigid_tol=.003,
             hole_aim=(0., 0.))
    p.update(params or {})
    P = world_points(frame)
    tz = table_height(P, p['table_z_fallback'])
    drop = None
    if hand_points is not None and len(hand_points):
        from scipy.spatial import cKDTree
        flat = P.reshape(-1, 3)
        ok = np.isfinite(flat).all(1)
        d = np.full(len(flat), np.inf)
        d[ok], _ = cKDTree(hand_points).query(flat[ok], k=1, distance_upper_bound=.05)
        drop = (d < p['hand_radius']).reshape(P.shape[:2])
    hm, col = maps(P, rgb, drop)
    rel = hm - tz
    holder = find_holder(rel, col, p)
    if p.get('hole_fit') and holder is not None and 'hinge_dir' in holder:
        try:
            fit_holes(frame, rgb, holder, tz, p)
        except Exception as exc:
            holder['hole_fit'] = dict(ok=False, why='error ' + repr(exc)[:80])
    eggs = find_eggs(P, rgb, tz, holder, p)
    return dict(table_z=tz, hm=hm, rel=rel, col=col, holder=holder, eggs=eggs)


def surface_max(sc, xy, r=.01, exclude=None):
    """Max observed rel height within radius r of xy (optionally excluding a boolean cell mask)."""
    if sc.get('rel') is None:
        return None
    rr, cc = cell(xy)
    k = int(np.ceil(r / RES))
    rel = sc['rel']
    r0, r1, c0, c1 = max(rr - k, 0), min(rr + k + 1, rel.shape[0]), max(cc - k, 0), min(cc + k + 1, rel.shape[1])
    win = rel[r0:r1, c0:c1]
    if exclude is not None:
        win = np.where(exclude[r0:r1, c0:c1], np.nan, win)
    win = win[np.isfinite(win)]
    return float(win.max()) if len(win) else None


def refine_egg(record, tz, expect_xy, p=None):
    """Egg pose from a close top-down wrist frame: cream core blob nearest the expected center (<= 3.5 cm);
    center = xy of its upper part, yaw = long side of the min-area rectangle of that upper part.
    -> dict(center, yaw, dims, top, n) or None."""
    q = dict(min_px=250, max_dist=.035, open_iter=3, cap=.012, wood_min_px=300, pca_yaw=False, pca_max_len=.065,
             pca_min_el=1.1, egg_r=.021)
    q.update(p or {})
    P = world_points(record)
    rgb = np.asarray(record['rgb'], float)[..., :3]
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    core = (R > 195) & (B > 145) & (R - B > 10) & (R - B < 64) & (R - G < 32)
    core = ndimage.binary_opening(core, structure=np.ones((3, 3)), iterations=q['open_iter'])
    lab, n = ndimage.label(core)
    best = None
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < q['min_px']:
            continue
        pts = P[m]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < q['min_px'] // 2:
            continue
        rel = pts[:, 2] - tz
        top = float(np.quantile(rel, .97))
        hi = pts[rel >= top - q['cap']]
        c = hi[:, :2].mean(0)
        d = float(np.linalg.norm(c - np.asarray(expect_xy)))
        if d > q['max_dist']:
            continue
        if best is None or d < best[0]:
            cen, yaw, dims = rect(hi[:, :2])
            best = (d, dict(center=cen, yaw=yaw, dims=dims, top=top, n=int(m.sum()), shift=d), m)
    if best is None:
        return None
    best[1]['table_w'] = _wood_z(P, R, G, B, tz, q)
    if q['pca_yaw']:
        try:
            yaw2, el, ln = _plane_pca(record, best[2], tz + best[1]['top'] - q['egg_r'])
            best[1].update(yaw_cap=best[1]['yaw'], yaw_pca=yaw2, el=round(el, 3), len_pca=round(ln, 4))
            if el >= q['pca_min_el'] and ln <= q['pca_max_len']:
                best[1]['yaw'] = yaw2
        except Exception:
            pass
    return best[1]


def _plane_pca(record, m, zc):
    K, T = np.asarray(record['K'], float), np.asarray(record['T_world_camera'], float)
    yy, xx = np.nonzero(m)
    d = np.stack(((xx - K[0, 2]) / K[0, 0], -(yy - K[1, 2]) / K[1, 1], -np.ones(len(xx))), -1) @ T[:3, :3].T
    s = (zc - T[2, 3]) / d[:, 2]
    xy = T[:2, 3] + d[:, :2] * s[:, None]
    w, V = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
    v = V[:, -1]
    a = xy @ v
    lo, hi = np.quantile(a, [.01, .99])
    return float(math.atan2(v[1], v[0]) % math.pi), float(math.sqrt(w[-1] / max(w[0], 1e-12))), float(hi - lo)


def refine_egg_masks(record, tz, expect_xy, masks, p=None):
    q = dict(min_px=250, max_dist=.035, cap=.012, wood_min_px=300, erode=2)
    q.update(p or {})
    P = world_points(record)
    rgb = np.asarray(record['rgb'], float)[..., :3]
    best = None
    for m in masks:
        m = ndimage.binary_erosion(np.asarray(m, bool), iterations=q['erode'])
        if m.sum() < q['min_px']:
            continue
        pts = P[m]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < q['min_px'] // 2:
            continue
        rel = pts[:, 2] - tz
        top = float(np.quantile(rel, .97))
        hi = pts[rel >= top - q['cap']]
        c = hi[:, :2].mean(0)
        d = float(np.linalg.norm(c - np.asarray(expect_xy)))
        if d > q['max_dist']:
            continue
        if best is None or d < best[0]:
            cen, yaw, dims = rect(hi[:, :2])
            best = (d, dict(center=cen, yaw=yaw, dims=dims, top=top, n=int(m.sum()), shift=d, src='sam3'))
    if best is None:
        return None
    best[1]['table_w'] = _wood_z(P, rgb[..., 0], rgb[..., 1], rgb[..., 2], tz, q)
    return best[1]


def _wood_z(P, R, G, B, tz, q):
    wood = (R > 60) & (R < 170) & (R - B > 40) & (G < R * .75) & np.isfinite(P[..., 2])
    wood = ndimage.binary_erosion(wood, iterations=3)
    zw = P[..., 2][wood]
    zw = zw[(zw > tz - .04) & (zw < tz + .045)]
    return float(np.median(zw)) if len(zw) > q['wood_min_px'] else None
