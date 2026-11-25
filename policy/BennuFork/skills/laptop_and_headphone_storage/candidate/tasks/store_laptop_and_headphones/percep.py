"""Depth-only scene parsing for store_laptop_and_headphones (head RGB-D + calibration only).

table plane (depth histogram), headphones (largest low cluster in front of the robot), bridge of the lying
headband (band side = low cells away from the tall ear cups), headphone-stand saddle (highest points on the
robot's left, > 18 cm above the table). No semantic call, no sim state.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from agraph.vendor.perception_geometry import backproject

CELL = .005


def cloud(frame, stride=1):
    pts = backproject(np.asarray(frame['depth']), np.asarray(frame['K']), np.asarray(frame['T_world_camera']), None,
                      stride)
    return pts[np.isfinite(pts).all(1)]


def table_height(pts, prior=.74):
    sel = (np.abs(pts[:, 0]) < .5) & (pts[:, 1] > -.35) & (pts[:, 1] < .15) & (pts[:, 2] > prior - .05) & \
          (pts[:, 2] < prior + .08)
    if sel.sum() < 300:
        return float(prior)
    z = pts[sel, 2]
    hist, edges = np.histogram(z, bins=np.arange(prior - .05, prior + .08, .002))
    i = int(np.argmax(hist))
    return float((edges[i] + edges[i + 1]) / 2)


def height_grid(pts, x0, x1, y0, y1, zmin, zmax, cell=CELL):
    sel = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1) & (pts[:, 2] > zmin) & \
          (pts[:, 2] < zmax)
    p = pts[sel]
    nx, ny = int(math.ceil((x1 - x0) / cell)), int(math.ceil((y1 - y0) / cell))
    H = np.full((nx, ny), -np.inf)
    if len(p):
        ix = np.clip(((p[:, 0] - x0) / cell).astype(int), 0, nx - 1)
        iy = np.clip(((p[:, 1] - y0) / cell).astype(int), 0, ny - 1)
        np.maximum.at(H, (ix, iy), p[:, 2])
    return H


def cell_xy(ix, iy, x0, y0, cell=CELL):
    return np.c_[x0 + (np.asarray(ix) + .5) * cell, y0 + (np.asarray(iy) + .5) * cell]


def count_grid(pts, x0, x1, y0, y1, zmin, zmax, cell=CELL):
    sel = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1) & (pts[:, 2] > zmin) & \
          (pts[:, 2] < zmax)
    p = pts[sel]
    nx, ny = int(math.ceil((x1 - x0) / cell)), int(math.ceil((y1 - y0) / cell))
    C = np.zeros((nx, ny), int)
    if len(p):
        np.add.at(C, (np.clip(((p[:, 0] - x0) / cell).astype(int), 0, nx - 1),
                      np.clip(((p[:, 1] - y0) / cell).astype(int), 0, ny - 1)), 1)
    return C


def find_headset(pts, table_z, bases_xy, exclude_hulls=(), min_pts=1, max_area=0, cup_pca=0., debug=False, cup_split=None,
                 keep_xy=None, keep_r=.015):
    """Largest low connected blob in front of the robot."""
    x0, x1, y0, y1 = -.5, .5, -.40, .08
    H = height_grid(pts, x0, x1, y0, y1, table_z + .007, table_z + .13)
    if min_pts > 1:
        H[count_grid(pts, x0, x1, y0, y1, table_z + .007, table_z + .13) < min_pts] = -np.inf
    occ = np.isfinite(H)
    gi, gj = np.indices(H.shape)
    xy_all = np.stack([x0 + (gi + .5) * CELL, y0 + (gj + .5) * CELL], axis=-1)
    for b in bases_xy:
        occ &= np.linalg.norm(xy_all - np.asarray(b)[None, None, :2], axis=2) > .16
    for c, ax, hl, hw in exclude_hulls:
        rel = xy_all - np.asarray(c)[None, None, :2]
        u = np.asarray(ax, float)[:2]
        occ &= ~((np.abs(rel @ u) < hl) & (np.abs(rel @ np.r_[-u[1], u[0]]) < hw))
    if keep_xy is not None and len(keep_xy):
        K = np.zeros_like(occ)
        ki = ((np.asarray(keep_xy)[:, 0] - x0) / CELL).astype(int)
        kj = ((np.asarray(keep_xy)[:, 1] - y0) / CELL).astype(int)
        ok = (ki >= 0) & (ki < K.shape[0]) & (kj >= 0) & (kj < K.shape[1])
        K[ki[ok], kj[ok]] = True
        occ &= ndimage.binary_dilation(K, iterations=max(int(round(keep_r / CELL)), 0)) if keep_r > 0 else K
    lab, n = ndimage.label(occ)
    blobs = []
    for k in range(1, n + 1):
        mk = lab == k
        a = int(mk.sum())
        if a < 25:
            continue
        hk = H[mk] - table_z
        flat = float(np.mean(np.abs(hk - np.median(hk)) < .006))
        ymin = float(xy_all[mk][:, 1].min())
        plateau = (a > 300 and flat > .55) or ymin > -.04
        blobs.append(dict(k=k, area=a, flat=flat, ymin=ymin, plateau=plateau))
    cand = [b for b in blobs if not b['plateau']]
    if not cand:
        raise ValueError(f'no headset blob: {blobs}')
    main = max([b for b in cand if b['area'] <= max_area] or cand, key=lambda b: b['area']) if max_area else \
        max(cand, key=lambda b: b['area'])
    m = lab == main['k']
    dist = ndimage.distance_transform_edt(~m) * CELL
    for b in cand:
        if b is not main and b['area'] >= 25 and float(dist[lab == b['k']].min()) < .035:
            m |= lab == b['k']
    m &= np.isfinite(H)
    ix, iy = np.nonzero(m)
    h = H[ix, iy] - table_z
    xy = cell_xy(ix, iy, x0, y0)
    hmax = float(np.percentile(h, 98))
    tall = h > .6 * hmax
    low = h < .5 * hmax
    if tall.sum() < 10 or low.sum() < 10:
        raise ValueError(f'headset split failed tall={int(tall.sum())} low={int(low.sum())}')
    C = xy[tall].mean(0)
    d = xy[low].mean(0) - C
    d /= max(np.linalg.norm(d), 1e-9)
    if cup_pca:
        w, V = np.linalg.eigh(np.cov((xy[tall] - C).T))
        if w[1] >= cup_pca * max(w[0], 1e-12):
            dn = np.array([-V[1, 1], V[0, 1]])
            d = dn if dn @ d >= 0 else -dn
    split_diag = None
    if cup_split:
        Pt = xy[tall]
        tstd = float(np.sqrt(np.linalg.eigvalsh(np.cov((Pt - Pt.mean(0)).T))[1]))
        cs = _two_cups(xy[h > float(cup_split[0]) * hmax])
        split_diag = dict(tstd=round(tstd, 4))
        if cs is not None:
            dn = np.array([-(cs[1] - cs[0])[1], (cs[1] - cs[0])[0]])
            dn /= np.linalg.norm(dn)
            C2 = (cs[0] + cs[1]) / 2
            dn = dn if dn @ (xy[low].mean(0) - C2) >= 0 else -dn
            turn = float(np.degrees(np.arccos(np.clip(dn @ d, -1, 1))))
            sep = float(np.linalg.norm(cs[1] - cs[0]))
            split_diag.update(sep=round(sep, 4), turn=round(turn, 1))
            if sep >= float(cup_split[1]) and tstd <= float(cup_split[2]) and turn <= float(cup_split[3]):
                C, d = C2, dn
                split_diag['used'] = True
    proj = (xy - C) @ d
    t = np.array([-d[1], d[0]])
    lat = (xy - C) @ t
    pmax = float(proj.max())
    edge = (proj > pmax - .012) & (np.abs(lat - np.median(lat[proj > pmax - .012])) < .03)
    lat0 = float(np.median(lat[edge]))
    br = C + d * (pmax - .007) + t * lat0
    near = np.linalg.norm(xy - br, axis=1) < .02
    band_top = float(np.percentile(H[ix, iy][near], 90)) if near.sum() >= 3 else table_z + .03
    out = dict(center=xy.mean(0).tolist(), cups=C.tolist(), d=d.tolist(), bridge=br.tolist(), band_top=band_top,
               hmax=hmax, cells=int(m.sum()), n_edge=int(edge.sum()),
               extent=[float(proj.min()), pmax, float(lat.min()), float(lat.max())])
    if split_diag is not None:
        out['split'] = split_diag
    if debug:
        out.update(_xy=xy, _h=h)
    return out


def _two_cups(P, iters=20):
    if len(P) < 20:
        return None
    w, V = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    s = (P - P.mean(0)) @ V[:, 1]
    lab = s > 0
    for _ in range(iters):
        if lab.all() or (~lab).all():
            return None
        c0, c1 = P[~lab].mean(0), P[lab].mean(0)
        new = np.linalg.norm(P - c1, axis=1) < np.linalg.norm(P - c0, axis=1)
        if (new == lab).all():
            break
        lab = new
    if min(lab.sum(), (~lab).sum()) < 8:
        return None
    return P[~lab].mean(0), P[lab].mean(0)


def headset_left(f0, f1, hs, table_z):
    P0 = backproject(np.asarray(f0['depth']), np.asarray(f0['K']), np.asarray(f0['T_world_camera']), None, 1)
    P1 = backproject(np.asarray(f1['depth']), np.asarray(f1['K']), np.asarray(f1['T_world_camera']), None, 1)
    ok = np.isfinite(P0).all(1) & np.isfinite(P1).all(1)
    C, d = np.asarray(hs['cups'], float), np.asarray(hs['d'], float)
    t = np.array([-d[1], d[0]])
    e = hs['extent']
    X = P0[:, :2] - C
    pr, la = X @ d, X @ t
    m = ok.copy()
    m[ok] = ((pr[ok] > e[0]) & (pr[ok] < e[1]) & (la[ok] > e[2]) & (la[ok] < e[3]) &
             (P0[ok, 2] > table_z + .012) & (P0[ok, 2] < table_z + .13))
    n = int(m.sum())
    if n < 30:
        return None, n
    same = np.linalg.norm(P1[m] - P0[m], axis=1) < .012
    return float(same.mean()), n


def find_saddle(pts, table_z, min_pts=1, top_pct=100., dome_ratio=0.):
    """Headphone-stand saddle (curved pad on a post, > 18 cm above the table, robot's left). Long axis (the
    arc the headband rests along) = direction of strongest downward curvature of a quadratic fitted to the
    top-surface height grid."""
    x0, y0 = -.6, -.2
    H = height_grid(pts, x0, -.08, y0, .25, table_z + .18, table_z + .45)
    if min_pts > 1:
        H[count_grid(pts, x0, -.08, y0, .25, table_z + .18, table_z + .45) < min_pts] = -np.inf
    ix, iy = np.nonzero(np.isfinite(H))
    if len(ix) < 30:
        raise ValueError(f'no saddle points ({len(ix)})')
    z = H[ix, iy]
    xy = cell_xy(ix, iy, x0, y0)
    top = float(np.percentile(z, top_pct))
    m = z > top - .035
    c = xy[m].mean(0)
    X = xy[m] - c
    A = np.c_[np.ones(len(X)), X, X[:, 0] ** 2, X[:, 0] * X[:, 1], X[:, 1] ** 2]
    co = np.linalg.lstsq(A, z[m], rcond=None)[0]
    Q = np.array([[co[3], co[4] / 2], [co[4] / 2, co[5]]])
    w, V = np.linalg.eigh(Q)
    s = V[:, 0]
    if s[0] < 0:
        s = -s
    mode = 'curv'
    if dome_ratio and w[1] < 0 and w[0] / w[1] < dome_ratio:
        lw, LV = np.linalg.eigh(X.T @ X / len(X))
        s = LV[:, 1]
        if s[0] < 0:
            s = -s
        mode = 'pca'
    ridge = m & (z > top - .008)
    rc = xy[ridge].mean(0) if ridge.sum() >= 3 else c
    return dict(center=c.tolist(), ridge=rc.tolist(), top_z=top, axis=s.tolist(),
                yaw_deg=math.degrees(math.atan2(s[1], s[0])), curv=w.tolist(), n=int(m.sum()), mode=mode)


def find_stand_base(pts, table_z, near_xy, r=.12, h=(.004, .025), half=(.097, .062), cell=.004):
    """Headphone-stand pose from its base plate (17.8 x 10.4 cm, ~2 cm tall, long side = the saddle arc): cells 0.4-2.5 cm above the table within r of the saddle, PCA long axis refitted on the cells inside the plate rectangle (drops neighbouring clutter)."""
    hz = pts[:, 2] - table_z
    d = np.linalg.norm(pts[:, :2] - np.asarray(near_xy, float), axis=1)
    p = pts[(d < r) & (hz > h[0]) & (hz < h[1])]
    if len(p) < 50:
        raise ValueError(f'no stand base points ({len(p)})')
    xy = (np.unique(np.floor(p[:, :2] / cell).astype(int), axis=0) + .5) * cell
    keep = np.ones(len(xy), bool)
    for _ in range(3):
        X = xy[keep]
        c = X.mean(0)
        _, V = np.linalg.eigh(np.cov((X - c).T))
        s = V[:, 1] if V[0, 1] >= 0 else -V[:, 1]
        n = np.r_[-s[1], s[0]]
        keep = (np.abs((xy - c) @ s) < half[0]) & (np.abs((xy - c) @ n) < half[1])
        if keep.sum() < 50:
            raise ValueError('stand base fit lost')
    u, v = (xy[keep] - c) @ s, (xy[keep] - c) @ n
    c = c + s * (np.percentile(u, 97) + np.percentile(u, 3)) / 2 + n * (np.percentile(v, 97) + np.percentile(v, 3)) / 2
    return dict(center=c.tolist(), axis=s.tolist(), yaw_deg=math.degrees(math.atan2(s[1], s[0])),
                L=float(np.percentile(u, 98) - np.percentile(u, 2)), W=float(np.percentile(v, 98) - np.percentile(v, 2)),
                n=int(keep.sum()))


def _lid_ransac(YZ, thr=.006, iters=400, a_rng=(30., 120.)):
    """Dominant steep line in the y-z plane (the open lid) among lid-height points that may include clutter
    behind the laptop. Returns the inlier mask or None."""
    rng = np.random.default_rng(0)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(YZ), 2, replace=False)
        v = YZ[j] - YZ[i]
        n = float(np.linalg.norm(v))
        if n < .02:
            continue
        v = v / n
        if v[1] < 0:
            v = -v
        if not a_rng[0] < math.degrees(math.atan2(v[1], v[0])) < a_rng[1]:
            continue
        inl = np.abs((YZ - YZ[i]) @ np.array([-v[1], v[0]])) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    return best


def _x_run(x, cell=.005, min_frac=.15):
    """Longest contiguous x interval of well-populated bins (the lid width, without clutter beside it)."""
    edges = np.arange(x.min(), x.max() + cell, cell)
    if len(edges) < 3:
        return float(x.min()), float(x.max())
    hist, edges = np.histogram(x, bins=edges)
    ok = hist >= min_frac * np.median(hist[hist > 0])
    best, cur = (0, 0), None
    for k, o in enumerate(ok):
        if o:
            cur = (cur[0], k + 1) if cur else (k, k + 1)
            if cur[1] - cur[0] > best[1] - best[0]:
                best = cur
        else:
            cur = None
    return float(edges[best[0]]), float(edges[best[1]])


def find_laptop(pts, table_z, robust=False):
    """Open laptop on its riser: base top height (flat mode), lid points above it; lid line in the y-z plane
    (PCA), hinge = lid line at the base-top height. Returns dict or raises ValueError. ``robust``: when the PCA
    fit is implausible (clutter behind / beside the laptop), refit on the RANSAC lid line and the contiguous lid
    width."""
    out = _find_laptop(pts, table_z)
    if not robust or (55. < out['lid_angle'] < 85. and .10 < out['lid_len'] < .15):
        return out
    reg = (pts[:, 0] > -.22) & (pts[:, 0] < .30) & (pts[:, 1] > -.12) & (pts[:, 1] < .28)
    lid = pts[reg & (pts[:, 2] > out['base_top'] + .02) & (pts[:, 2] < table_z + .40) & (pts[:, 1] > -.02)]
    inl = _lid_ransac(lid[:, 1:3])
    if inl is None or inl.sum() < 150:
        return out
    x_lo, x_hi = _x_run(lid[inl, 0])
    sel = np.ones(len(pts), bool)
    keep = (pts[:, 0] < x_lo - .005) | (pts[:, 0] > x_hi + .005)
    hi = pts[:, 2] > out['base_top'] + .02
    YZ = pts[:, 1:3]
    c0 = lid[inl, 1:3].mean(0)
    w, V = np.linalg.eigh(np.cov((lid[inl, 1:3] - c0).T))
    u = V[:, 1]
    off = np.abs((YZ - c0) @ np.array([-u[1], u[0]])) > .012
    sel &= ~(hi & (off | keep))
    try:
        r = _find_laptop(pts[sel], table_z)
    except ValueError:
        return out
    r['fit'] = 'ransac'
    r['old_angle'] = out['lid_angle']
    return r


def _find_laptop(pts, table_z):
    reg = (pts[:, 0] > -.22) & (pts[:, 0] < .30) & (pts[:, 1] > -.12) & (pts[:, 1] < .28)
    mid = reg & (pts[:, 2] > table_z + .04) & (pts[:, 2] < table_z + .12) & (pts[:, 1] < .05)
    if mid.sum() < 200:
        raise ValueError('no laptop riser')
    hist, edges = np.histogram(pts[mid, 2], bins=np.arange(table_z + .04, table_z + .12, .002))
    i = int(np.argmax(hist))
    riser = float((edges[i] + edges[i + 1]) / 2)
    above = reg & (pts[:, 2] > riser - .004) & (pts[:, 2] < riser + .03) & (pts[:, 1] < .05)
    hist, edges = np.histogram(pts[above, 2], bins=np.arange(riser - .004, riser + .03, .002))
    base_top = riser
    for j in range(len(hist) - 1, -1, -1):
        if hist[j] > 150:
            base_top = float((edges[j] + edges[j + 1]) / 2)
            break
    lid = pts[reg & (pts[:, 2] > base_top + .02) & (pts[:, 2] < table_z + .40) & (pts[:, 1] > -.02)]
    if len(lid) < 150:
        raise ValueError(f'too few lid points ({len(lid)})')
    xm = float(np.median(lid[:, 0]))
    lid = lid[np.abs(lid[:, 0] - xm) < .13]
    x_lo, x_hi = np.percentile(lid[:, 0], [2, 98])
    lid = lid[(lid[:, 0] > x_lo) & (lid[:, 0] < x_hi)]
    YZ = lid[:, 1:3]
    c = YZ.mean(0)
    w, V = np.linalg.eigh(np.cov((YZ - c).T))
    u = V[:, 1] if V[1, 1] > 0 else -V[:, 1]
    if abs(u[1]) < 1e-6:
        u = np.array([1e-6, 1.])
    t_h = (base_top - c[1]) / u[1]
    hinge = c + u * t_h
    proj = (YZ - c) @ u
    top = c + u * float(np.percentile(proj, 99))
    lid_len = float(np.linalg.norm(top - hinge))
    xin = (pts[:, 0] > x_lo + .02) & (pts[:, 0] < x_hi - .02) & (pts[:, 1] > -.20) & (pts[:, 1] < hinge[0])
    flat = pts[xin & (np.abs(pts[:, 2] - base_top) < .004)]
    front_y = float(np.percentile(flat[:, 1], 1)) if len(flat) > 50 else float(hinge[0] - lid_len)
    ang = math.degrees(math.atan2(u[1], u[0]))
    return dict(riser=riser, base_top=base_top, x_lo=float(x_lo), x_hi=float(x_hi), hinge_yz=hinge.tolist(),
                top_yz=top.tolist(), lid_len=lid_len, front_y=front_y, lid_angle=ang, n_lid=int(len(lid)))


def find_rack(pts, table_z, avoid_xy=None, avoid_r=.0):
    """Vertical laptop rack on the robot's right: narrow blob(s) 1-9 cm tall at x > 0.18. Slot axis = principal
    horizontal axis of the rack points; center = mean. ``avoid_xy`` drops points near the headset."""
    sel = (pts[:, 0] > .18) & (pts[:, 0] < .55) & (pts[:, 1] > -.30) & (pts[:, 1] < .08) & \
          (pts[:, 2] > table_z + .008) & (pts[:, 2] < table_z + .11)
    p = pts[sel]
    if avoid_xy is not None and avoid_r > 0:
        p = p[np.linalg.norm(p[:, :2] - np.asarray(avoid_xy)[None, :2], axis=1) > avoid_r]
    if len(p) < 40:
        raise ValueError(f'no rack points ({len(p)})')
    H = height_grid(p, .18, .55, -.30, .08, -1, 9)
    occ = np.isfinite(H) & (H < table_z + .066)
    lab, n = ndimage.label(ndimage.binary_dilation(occ, iterations=2))
    sizes = ndimage.sum(occ, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    ix, iy = np.nonzero((lab == k) & occ)
    xy = cell_xy(ix, iy, .18, -.30)
    c = xy.mean(0)
    X = xy - c
    w, V = np.linalg.eigh(X.T @ X / len(X))
    s = V[:, 1]
    if s[1] < 0:
        s = -s
    along, across = X @ s, X @ V[:, 0]
    return dict(center=c.tolist(), axis=s.tolist(), yaw_deg=math.degrees(math.atan2(s[1], s[0])),
                length=float(np.ptp(along)), width=float(np.ptp(across)), top_z=float(np.percentile(H[ix, iy], 95)),
                cells=int(len(ix)))


def _closed_plausible(r):
    return r['n'] >= 1500 and .15 < r['W'] < .21 and .09 < r['D'] < .15


def find_closed_laptop(frame, table_z, robust=False, prior=None):
    """Closed laptop = bright, unsaturated (silver/white lid) pixels 5-13 cm above the table in front of the
    robot. Returns center, width axis w (longer side, x-ish), depth axis dd (toward the hinge, +y-ish), sizes,
    top z and the front-edge midpoint. ``robust``: if that misses or gives a non-laptop-sized patch (tinted
    room light, coloured / dark lids, bright clutter), use the largest uniformly coloured non-black image
    region at riser height instead (the riser is black)."""
    rgb = np.asarray(frame['rgb']).astype(float)
    pts = backproject(np.asarray(frame['depth']), np.asarray(frame['K']), np.asarray(frame['T_world_camera']), None, 1)
    pts = pts.reshape(rgb.shape[0], rgb.shape[1], 3)
    fin = np.isfinite(pts).all(2)
    band = fin.copy()
    band[fin] = (pts[fin, 2] > table_z + .05) & (pts[fin, 2] < table_z + .13) & (pts[fin, 0] > -.25) & \
        (pts[fin, 0] < .30) & (pts[fin, 1] > -.32) & (pts[fin, 1] < .20)
    if prior is not None:
        c0, w0 = np.asarray(prior['center'], float), np.asarray(prior['w'], float)
        w0 = w0 / np.linalg.norm(w0)
        d0 = np.array([-w0[1], w0[0]])
        X = np.where(fin[..., None], pts[..., :2] - c0, 9.)
        band &= (np.abs(X @ w0) < prior['W'] / 2 + prior['pad']) & (np.abs(X @ d0) < prior['D'] / 2 + prior['pad'])
    bright = (rgb.mean(2) > 165) & ((rgb.max(2) - rgb.min(2)) < 40)
    err = old = None
    try:
        old = _closed_fit(pts[bright & band])
        if not robust or _closed_plausible(old):
            return old
    except ValueError as exc:
        if not robust:
            raise
        err = exc
    best = None
    lab, n = ndimage.label(ndimage.binary_opening(band & (rgb.mean(2) > 45), iterations=2))
    for k in np.argsort(-ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)))[:6] + 1:
        mk = lab == k
        if mk.sum() < 1000:
            break
        med = np.median(rgb[mk], 0)
        mk &= np.abs(rgb - med).max(2) < 45
        try:
            r = _closed_fit(pts[mk])
        except ValueError:
            continue
        r['mode'] = 'region'
        if _closed_plausible(r) and (best is None or r['n'] > best['n']):
            best = r
    if best is None and prior is not None:
        try:
            r = _closed_fit(pts[band & (rgb.mean(2) > 45)])
            r['mode'] = 'window'
            if _closed_plausible(r):
                return r
        except ValueError:
            pass
    if best is None:
        if old is not None:
            return old
        raise err
    return best


def _closed_fit(P):
    if len(P) < 300:
        raise ValueError(f'closed laptop not seen ({len(P)} px)')
    ztop = float(np.percentile(P[:, 2], 60))
    P = P[np.abs(P[:, 2] - ztop) < .012]
    c = np.median(P[:, :2], 0)
    P = P[np.linalg.norm(P[:, :2] - c, axis=1) < .16]
    c = P[:, :2].mean(0)
    X = P[:, :2] - c
    w_, V = np.linalg.eigh(X.T @ X / len(X))
    w = V[:, 1]
    if w[0] < 0:
        w = -w
    dd = np.array([-w[1], w[0]])
    if dd[1] < 0:
        dd = -dd
    a, b = X @ w, X @ dd
    a0, a1 = np.percentile(a, [1.5, 98.5])
    b0, b1 = np.percentile(b, [1.5, 98.5])
    c = c + w * (a0 + a1) / 2 + dd * (b0 + b1) / 2
    W, D = float(a1 - a0), float(b1 - b0)
    if D > W:
        w, dd, W, D = dd * np.sign(dd[0] or 1.), None, D, W
        dd = np.array([-w[1], w[0]])
        if dd[1] < 0:
            dd = -dd
    front = c - dd * D / 2
    return dict(center=c.tolist(), w=w.tolist(), dd=dd.tolist(), W=W, D=D, top_z=float(ztop), front=front.tolist(),
                n=int(len(P)))


def riser_side_edges(frame, closed, table_z):
    """Riser top beside the closed laptop, walked outward from each width end of the laptop along w within the
    laptop's depth band (5 mm bins, riser top = band median 3-30 mm below the laptop top). Returns
    dict(z, lo, hi): riser top z and the riser edge positions along w relative to the laptop center
    (lo < -W/2 < W/2 < hi when the riser extends past both ends)."""
    p = backproject(np.asarray(frame['depth']), np.asarray(frame['K']), np.asarray(frame['T_world_camera']), None, 1)
    p = p.reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    c, w, dd = np.asarray(closed['center'], float), np.asarray(closed['w'], float), np.asarray(closed['dd'], float)
    W, D, top = closed['W'], closed['D'], closed['top_z']
    a, b = (p[:, :2] - c) @ w, (p[:, :2] - c) @ dd
    band = (np.abs(b) < D / 2 - .012) & (p[:, 2] > table_z + .02)
    side = band & (np.abs(a) > W / 2 + .006) & (np.abs(a) < W / 2 + .20) & (p[:, 2] < top - .003) & (p[:, 2] > top - .03)
    if side.sum() < 20:
        return dict(z=None, lo=-W / 2, hi=W / 2)
    zr = float(np.median(p[side, 2]))
    edges = []
    for sgn in (-1., 1.):
        e = W / 2
        for k in range(1, 41):
            m = band & (np.abs(sgn * a - (W / 2 + .005 * k)) < .0025)
            if m.sum() < 3 or abs(float(np.median(p[m, 2])) - zr) > .004:
                break
            e = W / 2 + .005 * k
        edges.append(sgn * e)
    return dict(z=zr, lo=float(edges[0]), hi=float(edges[1]))


def riser_east(frame, closed, table_z, thick=.013):
    """f22_k: the black riser top east of the closed laptop (which still lies square on it), from head RGB: every
    pixel ray is intersected with the riser-top plane (laptop top - ``thick``), so the dark riser's noisy model
    depth is not used. Walks outward from the laptop's east width end along its width axis in 5 mm bins inside
    the laptop's depth band while most of a bin is black; also returns the depth range of the black top in that
    strip. Returns dict(z, hi, b0, b1, n, w, dd): the riser's east end along w and its depth range along dd, both
    relative to the laptop center; w is the width axis pointing east (+x-ish)."""
    rgb = np.asarray(frame['rgb']).astype(float)
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    c, w, dd = np.asarray(closed['center'], float), np.asarray(closed['w'], float), np.asarray(closed['dd'], float)
    if w[0] < 0:
        w = -w
    W, D, top = float(closed['W']), float(closed['D']), float(closed['top_z'])
    zr = top - thick
    vv, uu = np.mgrid[:rgb.shape[0], :rgb.shape[1]]
    ray = np.stack(((uu - K[0, 2]) / K[0, 0], -(vv - K[1, 2]) / K[1, 1], -np.ones(uu.shape)), -1) @ T[:3, :3].T
    t = (zr - T[2, 3]) / np.where(np.abs(ray[..., 2]) > 1e-6, ray[..., 2], -1e-6)
    xy = T[:2, 3] + ray[..., :2] * t[..., None]
    a, b = (xy - c) @ w, (xy - c) @ dd
    black = rgb.mean(2) < 45
    zpix = np.full(rgb.shape[:2], np.nan)
    dep = np.asarray(frame['depth'], float).squeeze()
    good = np.isfinite(dep) & (dep > .015) & (dep < 20)
    zpix[good] = backproject(dep, K, T, None, 1)[:, 2]
    raised = zpix > table_z + .045
    band = (t > 0) & (np.abs(b) < D / 2 - .012)
    e, n = W / 2, 0
    miss = 0
    for k in range(1, 41):
        m = band & (np.abs(a - (W / 2 + .005 * k)) < .0025)
        on = m.sum() >= 3 and float(black[m].mean()) > .6 and float(raised[m].mean()) > .5
        if not on:
            miss += 1
            if k > 2 or miss > 2:
                break
            continue
        e = W / 2 + .005 * k
        n += int(m.sum())
    strip = (t > 0) & black & raised & (a > W / 2 + .008) & (a < e - .002) & (np.abs(b) < .16)
    if strip.sum() >= 30:
        b0, b1 = (float(v) for v in np.percentile(b[strip], [3, 97]))
    else:
        b0, b1 = -D / 2, D / 2
    return dict(z=float(zr), hi=float(e), b0=b0, b1=b1, n=n, w=w.tolist(), dd=dd.tolist())


def _rack_comp(H, ix, iy, table_z):
    xy = cell_xy(ix, iy, .18, -.30)
    c = xy.mean(0)
    X = xy - c
    w, V = np.linalg.eigh(X.T @ X / len(X))
    s = V[:, 1]
    if s[1] < 0:
        s = -s
    along, across = X @ s, X @ V[:, 0]
    h = H[ix, iy] - table_z
    return dict(L=float(np.ptp(along)), W=float(np.ptp(across)), top=float(np.percentile(h, 95)), med=float(np.median(h)))


def _rack_plausible(m, cells):
    return cells >= 30 and .06 <= m['L'] <= .125 and m['W'] <= .05 and m['top'] >= .038 and m['top'] - m['med'] <= .02


def find_rack_walls(pts, table_z, avoid_xy=None, avoid_r=.0, min_pts=4, wall_h=.025, plausible=False, axis=None, prior=None):
    """Model-depth tolerant rack: model depth adds sparse flying pixels and smears the wall bases outward, so
    only cells with >= ``min_pts`` points whose top is 2.5-6.6 cm above the table (the two wall blocks) are kept;
    largest 8-connected component; slot axis = principal axis of the wall cells; center = middle of their extent
    (along and across)."""
    sel = (pts[:, 0] > .18) & (pts[:, 0] < .55) & (pts[:, 1] > -.30) & (pts[:, 1] < .08) & \
          (pts[:, 2] > table_z + .008) & (pts[:, 2] < table_z + .11)
    p = pts[sel]
    if avoid_xy is not None and avoid_r > 0:
        p = p[np.linalg.norm(p[:, :2] - np.asarray(avoid_xy)[None, :2], axis=1) > avoid_r]
    if len(p) < 40:
        raise ValueError(f'no rack points ({len(p)})')
    H = height_grid(p, .18, .55, -.30, .08, -1, 9)
    nx, ny = H.shape
    ix = np.clip(((p[:, 0] - .18) / CELL).astype(int), 0, nx - 1)
    iy = np.clip(((p[:, 1] + .30) / CELL).astype(int), 0, ny - 1)
    cnt = np.zeros(H.shape, int)
    np.add.at(cnt, (ix, iy), 1)
    occ = np.isfinite(H) & (H < table_z + .066) & (H > table_z + wall_h) & (cnt >= min_pts)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    if n == 0:
        raise ValueError('no rack wall cells')
    sizes = ndimage.sum(occ, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    pick = 'largest'
    if plausible:
        ix, iy = np.nonzero(lab == k)
        if not _rack_plausible(_rack_comp(H, ix, iy, table_z), len(ix)):
            for j in np.argsort(-sizes):
                ix, iy = np.nonzero(lab == j + 1)
                if _rack_plausible(_rack_comp(H, ix, iy, table_z), len(ix)):
                    k, pick = int(j) + 1, 'plausible'
                    break
    in_prior = None
    if prior:
        box, yr = prior['box'], prior['yaw']
        def _info(j):
            jx, jy = np.nonzero(lab == j)
            cxy = cell_xy(jx, jy, .18, -.30)
            c0 = cxy.mean(0)
            X0 = cxy - c0
            V0 = np.linalg.eigh(X0.T @ X0 / len(X0))[1]
            yaw0 = math.degrees(math.atan2(V0[1, 1], V0[0, 1])) % 180.
            m0 = _rack_comp(H, jx, jy, table_z)
            inb = box[0] <= c0[0] <= box[1] and box[2] <= c0[1] <= box[3] and m0['L'] <= float(prior.get('max_len', .15))
            return inb, inb and yr[0] <= yaw0 <= yr[1] and _rack_plausible(m0, len(jx)), len(jx)
        in_prior = bool(_info(k)[0])
        if not in_prior:
            cands = [(j + 1,) + _info(j + 1) for j in range(n) if sizes[j] >= 30]
            cands = [t for t in cands if t[1]]
            if cands:
                k = max(cands, key=lambda t: (t[2], t[3]))[0]
                pick, in_prior = 'prior', True
    ix, iy = np.nonzero(lab == k)
    xy = cell_xy(ix, iy, .18, -.30)
    c = xy.mean(0)
    X = xy - c
    w, V = np.linalg.eigh(X.T @ X / len(X))
    if axis is not None:
        V = np.c_[[-axis[1], axis[0]], axis]
    s = V[:, 1]
    if s[1] < 0:
        s = -s
    along, across = X @ s, X @ V[:, 0]
    c = c + s * (along.max() + along.min()) / 2 + V[:, 0] * (across.max() + across.min()) / 2
    return dict(center=c.tolist(), axis=s.tolist(), yaw_deg=math.degrees(math.atan2(s[1], s[0])),
                length=float(np.ptp(along)), width=float(np.ptp(across)), top_z=float(np.percentile(H[ix, iy], 95)),
                cells=int(len(ix)), pick=pick, **({} if in_prior is None else dict(in_prior=in_prior)))


def find_slot_profile(pts, rack, table_z, crest_h=.040, back_off=.016, half_len=.035, cam_xy=None):
    """Slot from the rack's height profile across its normal n (model depth fills the slot, so no gap is seen): the crest (p80 height >= crest_h) spans back wall + slot + front wall; the back side drops steeply, the front side has a sloped face."""
    P = pts[np.isfinite(pts).all(1)]
    c, s = np.asarray(rack['center'], float), unit2(rack['axis'])
    n = np.array([-s[1], s[0]])
    a, b = (P[:, :2] - c) @ s, (P[:, :2] - c) @ n
    m = np.abs(a) < half_len
    b, z = b[m], P[m, 2] - table_z
    bins = np.arange(-.05, .0501, .002)
    h = np.array([np.percentile(z[np.abs(b - b0) < .001], 80) if (np.abs(b - b0) < .001).sum() >= 3 else np.nan
                  for b0 in bins])
    hi = np.isfinite(h) & (h >= crest_h) & (np.abs(bins) < .035)
    if hi.sum() < 4:
        return dict(off=0., gap=None, mode='profile_fail')
    idx = np.nonzero(hi)[0]
    i0, i1 = int(idx.min()), int(idx.max())

    def ramp(i, step):
        k, j = 0, i + step
        while 0 <= j < len(bins) and np.isfinite(h[j]) and h[j] > .008:
            k, j = k + 1, j + step
        return k
    rl, rr = ramp(i0, -1), ramp(i1, 1)
    if cam_xy is not None:
        rr, rl = (1, 0) if (np.asarray(cam_xy, float)[:2] - c) @ n > 0 else (0, 1)
    if rl <= rr:
        side, off = -1, float(bins[i0] - .001 + back_off)
    else:
        side, off = 1, float(bins[i1] + .001 - back_off)
    return dict(off=off, gap=None, mode='profile', side=side, crest=[float(bins[i0]), float(bins[i1])], ramps=[rl, rr])


def find_slot_template(pts, rack, table_z, half_len=.035, h_mid=.03, b_mid=.0165, cell=.001, cam_xy=None):
    """Slot centre from the visible sloped outer face of the rack (mesh profile: crest 4.86 cm over |b| 7-13 mm,
    outer faces fall linearly to the floor at |b| ~21 mm; the face crosses 3 cm at |b| = 16.5 mm). The far-side
    face is self-occluded / smeared by model depth, so only the side with the longer ramp is used: the b where
    the p80 profile crosses ``h_mid`` there, moved ``b_mid`` back toward the crest."""
    sl = find_slot_profile(pts, rack, table_z, half_len=half_len, cam_xy=cam_xy)
    if sl.get('mode') != 'profile':
        return dict(sl, mode='template_fail')
    P = pts[np.isfinite(pts).all(1)]
    c, s = np.asarray(rack['center'], float), unit2(rack['axis'])
    n = np.array([-s[1], s[0]])
    a, b = (P[:, :2] - c) @ s, (P[:, :2] - c) @ n
    m = np.abs(a) < half_len
    b, z = b[m], P[m, 2] - table_z
    bins = np.arange(-.05, .0501, cell)
    h = np.array([np.percentile(z[np.abs(b - b0) < cell], 80) if (np.abs(b - b0) < cell).sum() >= 3 else np.nan
                  for b0 in bins])
    ramp_side = -sl['side']
    i_cr = int(np.argmin(np.abs(bins - sl['crest'][0 if ramp_side < 0 else 1])))
    j, prev = i_cr, None
    while 0 <= j < len(bins):
        if np.isfinite(h[j]) and h[j] < h_mid:
            if prev is None:
                break
            hb, ha = h[prev], h[j]
            bx = bins[prev] + (bins[j] - bins[prev]) * (hb - h_mid) / max(hb - ha, 1e-6)
            return dict(sl, off=float(bx - ramp_side * b_mid), mode='template', b_cross=float(bx))
        if np.isfinite(h[j]):
            prev = j
        j += ramp_side
    return dict(sl, mode='template_fail')


def held_plate_top(frame, xy, axis, table_z, zmin, zmax=None, a_rng=(.03, .09), b_max=.03, any_colour=False, min_n=30):
    """Top of the held upright laptop in the rack: bright, unsaturated pixels above ``zmin`` within ``b_max`` of
    the slot plane, on the far (+axis, away from the robot) half of the plate only, where the white arm links
    do not reach; returns (p97 z, pixel count) or (None, n). ``any_colour``: drop the colour gate (dark / tinted
    plates under coloured room light) and keep only the geometric gate."""
    rgb = np.asarray(frame['rgb']).astype(float)
    pts = backproject(np.asarray(frame['depth']), np.asarray(frame['K']), np.asarray(frame['T_world_camera']), None, 1)
    pts = pts.reshape(rgb.shape[0], rgb.shape[1], 3)
    bright = np.isfinite(pts).all(2)
    if not any_colour:
        bright &= (rgb.mean(2) > 150) & ((rgb.max(2) - rgb.min(2)) < 40)
    P = pts[bright]
    sx = unit2(axis)
    a = (P[:, :2] - np.asarray(xy)[None]) @ sx
    b = (P[:, :2] - np.asarray(xy)[None]) @ np.array([-sx[1], sx[0]])
    P = P[(P[:, 2] > zmin) & (P[:, 2] < (table_z + .35 if zmax is None else zmax)) & (a > a_rng[0]) & (a < a_rng[1]) & (np.abs(b) < b_max)]
    if len(P) < min_n:
        return None, int(len(P))
    return float(np.percentile(P[:, 2], 97)), int(len(P))


def rack_body_points(frame, rack, table_z, grow=.005, nmax=600):
    """f22_v: points of the rack body as seen now (inside the measured rack rectangle, from 2 cm above the table to
    its top), thinned to ``nmax``."""
    X = cloud(frame)[:, :3]
    s = unit2(rack['axis'])
    d = X[:, :2] - np.asarray(rack['center'], float)[None]
    m = ((np.abs(d @ s) < rack['length'] / 2 + grow) & (np.abs(d @ np.array([-s[1], s[0]])) < rack['width'] / 2 + grow) &
         (X[:, 2] > table_z + .02) & (X[:, 2] < rack['top_z'] + .006))
    B = X[m]
    return B[::max(1, len(B) // nmax)]


def points_seen(frame, B, tol=.004):
    """f22_v: which world points ``B`` the head camera still sees (depth at their pixel not nearer than the point)."""
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    opt = ((np.asarray(B, float) - T[:3, 3]) @ T[:3, :3]) * np.array([1., -1., -1.])
    px = opt @ K.T
    u, v = np.round(px[:, 0] / px[:, 2]).astype(int), np.round(px[:, 1] / px[:, 2]).astype(int)
    dep = np.asarray(frame['depth'], float)
    dep = dep.reshape(dep.shape[0], dep.shape[1])
    inb = (opt[:, 2] > .05) & (u >= 0) & (u < dep.shape[1]) & (v >= 0) & (v < dep.shape[0])
    d = np.full(len(B), np.nan)
    d[inb] = dep[v[inb], u[inb]]
    return np.isfinite(d) & (d > opt[:, 2] - tol)


def held_plate_tilt(frame, B, tcp, axis, W, D, inset, thick=.014, thetas=np.arange(-50., 51., 2.)):
    """f22_v: tilt of the held plate about the slot axis from which rack-body points ``B`` (all seen before the pick) it hides from the head camera now."""
    T = np.asarray(frame['T_world_camera'], float)
    C = T[:3, 3]
    tcp = np.asarray(tcp, float)
    seen = points_seen(frame, B)
    s = np.r_[unit2(axis), 0.]
    n = np.r_[-s[1], s[0], 0.]
    if n @ (C - tcp) < 0:
        n = -n
    z = np.array([0., 0., 1.])
    best = None
    for th in thetas:
        a = math.radians(float(th))
        dn = -math.cos(a) * z + math.sin(a) * n
        m = math.cos(a) * n + math.sin(a) * z
        p0 = tcp + m * thick / 2
        den = (B - C) @ m
        t = ((p0 - C) @ m) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        r = C + t[:, None] * (B - C) - p0
        occ = (t > 0) & (t < 1) & (np.abs(r @ s) < W / 2) & (r @ dn > -inset) & (r @ dn < D - inset)
        sc = float(np.mean(occ != seen))
        if best is None or sc > best[1] + 1e-9 or (abs(sc - best[1]) <= 1e-9 and abs(th) < abs(best[0])):
            best = (float(th), sc)
    return dict(theta=best[0], agree=best[1], seen=float(seen.mean()), n=n)


def find_slot(pts, rack):
    """Slot of the vertical rack: across the rack (normal n), the two wall crests reach the rack top and the slot
    between them is unseen or low. Returns the gap middle along n relative to the rack center and its width."""
    P = pts[np.isfinite(pts).all(1)]
    c, s = np.asarray(rack['center'], float), unit2(rack['axis'])
    n = np.array([-s[1], s[0]])
    a, b = (P[:, :2] - c) @ s, (P[:, :2] - c) @ n
    m = np.abs(a) < max(rack['length'] / 2 - .015, .01)
    a, b, z = a[m], b[m], P[m, 2]
    top = rack['top_z']
    bins = np.arange(-.03, .0301, .002)
    state = []
    for b0 in bins:
        k = np.abs(b - b0) < .001
        zz = np.percentile(z[k], 80) if k.sum() >= 3 else np.nan
        state.append(1 if (np.isfinite(zz) and zz > top - .006) else 0)
    state = np.array(state)
    best = None
    i = 0
    while i < len(bins):
        if state[i] == 0 and i > 0 and state[i - 1] == 1:
            j = i
            while j < len(bins) and state[j] == 0:
                j += 1
            if j < len(bins) and (best is None or j - i > best[1] - best[0]):
                best = (i, j)
            i = j
        else:
            i += 1
    if best is None:
        return dict(off=0., gap=None)
    b0, b1 = bins[best[0]] - .001, bins[best[1] - 1] + .001
    return dict(off=float((b0 + b1) / 2), gap=float(b1 - b0))


def unit2(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fit_standing_plate(P, table_z, cam_xyz, thick=.012, top_band=.015):
    """Closed laptop that slipped out of the pinch and now stands / leans (e.g. against the riser front):
    ``P`` = its mask cloud (SAM3 'laptop' x depth). Plane by PCA; e = horizontal in-plane axis, u = in-plane up,
    n = plate normal toward the camera. Returns the top-edge midpoint on the mid-plane (thick/2 behind the seen
    face), the axes, the in-plane extents along e / u and the lean from vertical; raises ValueError if the
    patch is not a standing plate."""
    P = P[np.isfinite(P).all(1)]
    P = P[P[:, 2] > table_z + .01]
    if len(P) < 300:
        raise ValueError(f'standing plate: {len(P)} pts')
    c = np.median(P, 0)
    P = P[np.linalg.norm(P - c, axis=1) < .25]
    c = P.mean(0)
    _, sv, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[2]
    if np.dot(n, np.asarray(cam_xyz, float) - c) < 0:
        n = -n
    e = np.cross([0, 0, 1.], n)
    if np.linalg.norm(e) < .3:
        raise ValueError('standing plate: lying flat')
    e /= np.linalg.norm(e)
    u = np.cross(n, e)
    if u[2] < 0:
        u, e = -u, -e
    a, b = (P - c) @ e, (P - c) @ u
    ext_e = float(np.percentile(a, 97) - np.percentile(a, 3))
    btop = float(np.percentile(b, 98))
    top = np.abs(b - btop) < top_band
    if top.sum() < 20:
        raise ValueError('standing plate: no top edge')
    am = .5 * (np.percentile(a[top], 3) + np.percentile(a[top], 97))
    G = c + e * am + u * btop - n * thick / 2
    lean = float(np.degrees(np.arccos(np.clip(u[2], -1, 1))))
    return dict(G=G.tolist(), e=e.tolist(), u=u.tolist(), n=n.tolist(), W=ext_e,
                H=float(btop - np.percentile(b, 3)), top_z=float(G[2]), lean=lean, rms=float(sv[2] / np.sqrt(len(P))),
                npts=int(len(P)))


def _ray_plane(u, v, K, T, h):
    """World xy where the head-camera rays through pixels (u, v) meet the plane z = h (USD camera axes)."""
    d = np.stack(((u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones_like(u)), -1) @ T[:3, :3].T
    t = (h - T[2, 3]) / d[..., 2]
    return T[:3, 3][:2] + d[..., :2] * t[..., None]


def rack_yaw_rgb(frame, rack, table_z, sam, crop=(90, 80), near_px=30, min_score=.1, grad_min=20., h=.03,
                 phrases=('laptop stand', 'wooden stand', 'stand', 'rack', 'box'), px_rng=(150, 3500), line_fit=False):
    """Rack slot yaw from the head RGB alone (no depth): SAM3 mask of the stand near the depth rack centre, image edge directions inside it, each mapped to the world through the ray / horizontal-plane intersection (a horizontal world line keeps its direction on any horizontal plane, so the plane height does not matter); the box edges vote one direction mod 90 deg; the long axis = the candidate nearest the depth yaw."""
    from agraph.vendor.perception_geometry import project
    rgb = np.asarray(frame['rgb'])
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    uv = project(np.r_[rack['center'], table_z + h][None], K, T)[0]
    H, Wd = rgb.shape[:2]
    box = [max(0., uv[0] - crop[0]), max(0., uv[1] - crop[1]), min(Wd - 1., uv[0] + crop[0]), min(H - 1., uv[1] + crop[1])]
    dets = sam.detect(rgb, [dict(phrase=ph, crop=box) for ph in phrases], min_score=min_score)
    best = None
    for d in dets:
        ys, xs = np.nonzero(d['mask'])
        if np.hypot(xs.mean() - uv[0], ys.mean() - uv[1]) < near_px and px_rng[0] <= len(xs) <= px_rng[1] and \
                (best is None or d['score'] > best['score']):
            best = d
    if best is None:
        raise ValueError(f'no stand mask near the depth rack ({len(dets)} dets)')
    g = ndimage.gaussian_filter(rgb.astype(float).mean(2), 1.0)
    gx, gy = ndimage.sobel(g, 1), ndimage.sobel(g, 0)
    mag = np.hypot(gx, gy)
    v, u = np.nonzero(ndimage.binary_dilation(best['mask'], iterations=2) & (mag > grad_min))
    if len(u) < 30:
        raise ValueError(f'few stand edges ({len(u)})')
    tx, ty = -gy[v, u], gx[v, u]
    nn = np.hypot(tx, ty)
    tx, ty = tx / nn, ty / nn
    p0 = _ray_plane(u.astype(float), v.astype(float), K, T, table_z + h)
    p1 = _ray_plane(u + 3 * tx, v + 3 * ty, K, T, table_z + h)
    a = np.degrees(np.arctan2(p1[:, 1] - p0[:, 1], p1[:, 0] - p0[:, 0])) % 90
    w = mag[v, u]
    hist = np.zeros(90)
    for k in range(-3, 4):
        np.add.at(hist, (np.round(a).astype(int) + k) % 90, w * math.exp(-k * k / 4.))
    pk = int(np.argmax(hist))
    da = ((a - pk + 45) % 90) - 45
    m = np.abs(da) < 4
    th = pk + float((da[m] * w[m]).sum() / w[m].sum())
    lines = 0
    if line_fit:
        r = math.radians(th)
        dv, nv = np.array([math.cos(r), math.sin(r)]), np.array([-math.sin(r), math.cos(r)])
        for dirv, perp, base in ((dv, nv, 0.), (nv, -dv, 90.)):
            sel = np.abs(((a - (pk + base) % 90 + 45) % 90) - 45) < 4 if base == 0 else None
            if sel is None:
                continue
            P = p0[m]
            off = P @ perp
            dirs, wts = [], []
            for b0 in np.unique(np.round(off / .003)):
                q = P[np.abs(off / .003 - b0) <= .5]
                along = q @ dirv
                if len(q) < 12 or np.ptp(along) < .04:
                    continue
                X = q - q.mean(0)
                ev, V = np.linalg.eigh(X.T @ X)
                v = V[:, 1] if V[:, 1] @ dirv > 0 else -V[:, 1]
                dirs.append(math.degrees(math.atan2(v[1], v[0]))), wts.append(len(q) * np.ptp(along))
            if dirs:
                d0 = math.degrees(math.atan2(dv[1], dv[0]))
                dd = np.array([((x - d0 + 45) % 90) - 45 for x in dirs])
                ok = np.abs(dd) < 3
                if ok.any():
                    th = th + float((dd[ok] * np.array(wts)[ok]).sum() / np.array(wts)[ok].sum())
                    lines = int(ok.sum())
    ry = float(rack['yaw_deg'])
    dy = min((((th + 90 * k) - ry + 90) % 180 - 90 for k in range(-4, 5)), key=abs)
    return dict(yaw_deg=ry + dy, d_yaw=float(dy), px=int(best['mask'].sum()),
                score=float(best['score']), peak=float(hist[pk] / hist.sum()), edges=int(len(u)), lines=lines)


def _poly_mask(shape, poly):
    from PIL import Image, ImageDraw
    im = Image.new('L', (int(shape[1]), int(shape[0])), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, q)) for q in poly], fill=1)
    return np.asarray(im, bool)


def held_plate_lean(frame, tcp, axis, W, d_below, phis=np.arange(-30., 31., 1.5), psis=np.arange(-12., 13., 4.),
                    a0s=np.arange(-.03, .031, .015)):
    """Lean of the held upright plate about the slot axis from the head RGB only (no depth): the plate below the pinch is modelled as a W x d_below rectangle hanging from ``tcp`` (rotated by phi about the slot axis s, psi about its normal n, shifted a0 along s); the hypothesis whose projection best covers the bright unsaturated (white plate) pixels near the hand wins."""
    from agraph.vendor.perception_geometry import project
    rgb = np.asarray(frame['rgb'])[:, :, :3].astype(float)
    mx, mn = rgb.max(2), rgb.min(2)
    m = (mx / 255. > .55) & ((mx - mn) / np.maximum(mx, 1.) < .22)
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    tcp = np.asarray(tcp, float)
    s = np.r_[unit2(axis), 0.]
    n = np.r_[-s[1], s[0], 0.]
    z = np.array([0., 0., 1.])
    c, top, bot = project(np.array([tcp - z * d_below * .5, tcp, tcp - z * d_below]), K, T)
    r = int(max(60, min(160, abs(bot[1] - top[1]) * 2.2)))
    H, Wd = m.shape
    x0, y0 = max(0, int(c[0] - r)), max(0, int(c[1] - r))
    x1, y1 = min(Wd, int(c[0] + r)), min(H, int(c[1] + r))
    M = m[y0:y1, x0:x1]
    nm = max(1., float(M.sum()))

    def rot(ax, deg):
        ax = np.asarray(ax, float) / np.linalg.norm(ax)
        a = math.radians(deg)
        Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + math.sin(a) * Kx + (1 - math.cos(a)) * Kx @ Kx
    best = None
    for psi in psis:
        Rps = rot(n, psi)
        for phi in phis:
            R = Rps @ rot(s, phi)
            u, sp = R @ z, R @ s
            for a0 in a0s:
                C = tcp + a0 * sp
                P = np.array([C - sp * W / 2 - u * .02, C + sp * W / 2 - u * .02, C + sp * W / 2 - u * d_below,
                              C - sp * W / 2 - u * d_below])
                px = project(P, K, T)
                if len(px) < 4:
                    continue
                Rm = _poly_mask(M.shape, px - [x0, y0])
                sc = float((Rm & M).sum()) / max(1., float(Rm.sum())) - .5 * float((M & ~Rm).sum()) / nm
                if best is None or sc > best[3]:
                    best = (float(phi), float(psi), float(a0), sc)
    return best
