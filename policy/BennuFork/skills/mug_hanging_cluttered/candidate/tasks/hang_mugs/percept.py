"""hang_mugs perception from one head RGB-D frame (ft7 model depth): table plane, mug tree, mugs.

Pure geometry on the back-projected cloud (no semantic call, no asset constants):
  rack : the only structure much taller than the mugs. Pole axis = centre of the slim vertical part between
         the base plate and the lowest branches (front-surface bias corrected by the measured pole radius).
         Branch yaw = 4-fold circular mean of the branch points around the pole (branches leave the pole at
         right angles to each other); branch levels = height clusters of the branch points along the yaw axis.
  mugs : xy components of the low points (outside the rack base disc); rim circle fit on the top band;
         handle = points outside the body circle (direction, outer reach, height).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from agraph.vendor.perception_geometry import backproject


def cloud(frame, stride=1, ws_x=(-0.62, 0.62), ws_y=(-0.36, 0.22)):
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    pts = backproject(frame['depth'], K, T, None, stride=int(stride))
    keep = ((pts[:, 0] > ws_x[0]) & (pts[:, 0] < ws_x[1]) & (pts[:, 1] > ws_y[0]) & (pts[:, 1] < ws_y[1])
            & (pts[:, 2] > 0.6) & (pts[:, 2] < 1.4))
    return pts[keep], T[:3, 3].copy()


def table_z(pts, fallback=0.765):
    z = pts[(pts[:, 2] > 0.68) & (pts[:, 2] < 0.84), 2]
    if len(z) < 500:
        return float(fallback)
    hist, edges = np.histogram(z, bins=np.arange(0.68, 0.84, 0.002))
    k = int(np.argmax(hist))
    peak = z[(z >= edges[k] - 0.002) & (z <= edges[k + 1] + 0.002)]
    return float(np.median(peak))


def circle_fit(xy):
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack((x, y, np.ones_like(x)))
    sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    return np.array([cx, cy]), math.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0))


def robust_circle(xy, iters=3, keep=0.004):
    c, r = circle_fit(xy)
    for _ in range(iters):
        res = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        sel = res < max(keep, np.quantile(res, 0.6))
        if sel.sum() < 12:
            break
        c, r = circle_fit(xy[sel])
    return c, r


def find_rack(pts, tz, cam, p):
    high = pts[pts[:, 2] > tz + p['rack_min_height']]
    if len(high) < 80:
        return None, dict(reason='no_tall_structure', n_high=int(len(high)))
    g = 0.01
    lo = high[:, :2].min(axis=0) - 2 * g
    ij = np.floor((high[:, :2] - lo) / g).astype(int)
    occ = np.zeros(ij.max(axis=0) + 3, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(ndimage.binary_closing(occ, iterations=1), structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    best, best_n = None, 0
    for k in range(1, n + 1):
        C = high[pl == k]
        if len(C) < 40 or C[:, 1].min() < p['front_edge_y']:
            continue
        if np.max(np.ptp(C[:, :2], axis=0)) > 0.30:
            continue
        bx = p.get('rack_box')
        if bx:
            mx, my = np.median(C[:, 0]), np.median(C[:, 1])
            if not (bx[0] <= mx <= bx[1] and bx[2] <= my <= bx[3]):
                continue
        if len(C) > best_n:
            best, best_n = C, len(C)
    if best is None:
        return None, dict(reason='no_free_tall_component', n_high=int(len(high)), components=int(n))
    high = best
    c0 = np.median(high[:, :2], axis=0)
    near = pts[np.linalg.norm(pts[:, :2] - c0, axis=1) < p['rack_radius']]
    rack = near[near[:, 2] > tz + 0.004]
    top = float(np.quantile(rack[:, 2], 0.995))
    band = rack[(rack[:, 2] > tz + p['pole_band'][0]) & (rack[:, 2] < tz + p['pole_band'][1])]
    band = band[np.linalg.norm(band[:, :2] - c0, axis=1) < 0.05]
    if len(band) < 30:
        band = high[np.linalg.norm(high[:, :2] - c0, axis=1) < 0.03]
    cxy = np.median(band[:, :2], axis=0)
    pr = float(np.clip((np.quantile(band[:, 0], 0.95) - np.quantile(band[:, 0], 0.05)) / 2, 0.006, 0.025))
    view = cxy - cam[:2]
    view = view / max(np.linalg.norm(view), 1e-9)
    pole = cxy + view * pr * float(p['pole_bias_frac'])
    d = rack[:, :2] - pole
    r = np.hypot(d[:, 0], d[:, 1])
    br = rack[(r > pr + p['branch_min_gap']) & (r < p['branch_max_r']) & (rack[:, 2] > tz + p['pole_band'][1] - 0.02)]
    pl = rack[(r > pr + 0.02) & (r < 0.10) & (rack[:, 2] < tz + 0.06)]
    plate_top = float(np.quantile(pl[:, 2], 0.9)) if len(pl) >= 30 else tz + 0.02
    info = dict(pole=pole.round(4).tolist(), pole_r=round(pr, 4), top_z=round(top, 4), n_branch=int(len(br)),
                plate_top=round(plate_top, 4),
                pole_points=int(len(band)))
    if len(br) < 40:
        return None, dict(info, reason='no_branch_points')
    db = br[:, :2] - pole
    rb = np.hypot(db[:, 0], db[:, 1])
    ang = np.arctan2(db[:, 1], db[:, 0])
    w = np.clip(rb - pr, 0, None)
    m4 = np.sum(w * np.exp(4j * ang))
    yaw = float(np.angle(m4) / 4.0)
    info['yaw_deg'] = round(math.degrees(yaw), 1)
    info['yaw_strength'] = round(float(np.abs(m4) / max(np.sum(w), 1e-9)), 3)
    pegs = []
    for k, sgn in ((0, 1.0), (1, -1.0)):
        u = sgn * np.array([math.cos(yaw), math.sin(yaw)])
        along = db @ u
        perp = np.abs(db @ np.array([-u[1], u[0]]))
        sel = (along > pr + p['branch_min_gap']) & (perp < p['branch_perp_tol'])
        P = br[sel]
        a = along[sel]
        if len(P) < 15:
            continue
        zs = np.sort(P[:, 2])
        gaps = np.diff(zs)
        cuts = [zs[i] + gaps[i] / 2 for i in np.nonzero(gaps > p['level_gap'])[0]]
        edges = [-np.inf] + cuts + [np.inf]
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (P[:, 2] > lo) & (P[:, 2] <= hi)
            if s.sum() < int(p['peg_min_points']):
                continue
            Q, aq = P[s], a[s]
            A = np.column_stack((aq, np.ones_like(aq)))
            coef, *_ = np.linalg.lstsq(A, Q[:, 2], rcond=None)
            slope = float(coef[0])
            if not (-0.2 < slope < 1.2):
                slope = float(p['peg_slope_prior'])
                coef = np.array([slope, float(np.median(Q[:, 2] - slope * aq))])
            tip = float(np.quantile(aq, 0.95))
            pegs.append(dict(side=int(sgn), u=u.round(5).tolist(), slope=round(slope, 3),
                             z0=round(float(coef[1]), 4), tip_r=round(tip, 4), n=int(s.sum()),
                             z_mid=round(float(coef[1] + slope * 0.055), 4)))
    info['pegs'] = pegs
    return dict(pole=pole, pole_r=pr, yaw=yaw, top_z=top, pegs=pegs, plate_top=plate_top), info


def find_mugs(pts, tz, rack, p, exclude=None):
    obj = pts[(pts[:, 2] > tz + p['obj_min_above_table']) & (pts[:, 2] < tz + p['mug_max_height'])]
    if rack is not None:
        obj = obj[np.linalg.norm(obj[:, :2] - rack['pole'], axis=1) > p['rack_base_r']]
    if exclude is not None and len(obj):
        obj = exclude(obj)
    if not len(obj):
        return [], dict(n_obj=0)
    g = float(p['grid'])
    lo = obj[:, :2].min(axis=0) - 3 * g
    ij = np.floor((obj[:, :2] - lo) / g).astype(int)
    occ = np.zeros(ij.max(axis=0) + 4, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=2))
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    mugs, rejected = [], []
    for k in range(1, n + 1):
        C = obj[pl == k]
        if len(C) < int(p['min_points']):
            continue
        d = describe_mug(C, tz, p)
        ok = (p['mug_foot'][0] <= d['footprint'] <= p['mug_foot'][1] and p['mug_h'][0] <= d['height'] <= p['mug_h'][1])
        (mugs if ok else rejected).append(d)
    return mugs, dict(n_obj=int(len(obj)), components=int(n), rejected=[dict(c=r['center'], h=r['height'],
                                                                             f=r['footprint']) for r in rejected])


def describe_mug(C, tz, p):
    top = float(np.quantile(C[:, 2], 0.98))
    ring = C[C[:, 2] > top - p['rim_band']]
    bb = (C[:, :2].min(axis=0) + C[:, :2].max(axis=0)) / 2
    foot = float(np.max(np.ptp(C[:, :2], axis=0)))
    if len(ring) >= 20:
        c, r = robust_circle(ring[:, :2])
        method = 'rim_circle'
        if not (0.025 < r < 0.075) or np.linalg.norm(c - bb) > 0.045:
            c, r, method = bb, foot / 2 * 0.8, 'bbox'
    else:
        c, r, method = bb, foot / 2 * 0.8, 'bbox'
    dd = C[:, :2] - c
    rad = np.linalg.norm(dd, axis=1)
    out = C[(rad > r + p['handle_gap']) & (C[:, 2] > tz + 0.01)]
    hd, hout, hz, nh = None, None, None, int(len(out))
    if nh >= int(p['handle_min_points']):
        v = out[:, :2] - c
        a = np.arctan2(v[:, 1], v[:, 0])
        m = np.mean(np.exp(1j * a))
        if abs(m) > 0.6:
            ang = float(np.angle(m))
            hd = [math.cos(ang), math.sin(ang)]
            proj = v @ np.asarray(hd)
            hout = float(np.quantile(proj, 0.95))
            hz = float(np.median(out[:, 2]))
    rb = p.get('r_body')
    if rb:
        body = C[C[:, 2] > tz + 0.02]
        v = body[:, :2] - c
        db = np.linalg.norm(v, axis=1)
        if hd is not None:
            db = db[(v @ np.asarray(hd)) / np.maximum(db, 1e-9) < 0.5]
        if len(db) >= 50:
            r = float(np.clip(max(r, float(np.quantile(db, float(rb)))), r, r + 0.015))
    return dict(center=[float(c[0]), float(c[1])], radius=float(r), top_z=top, height=top - tz, footprint=foot,
                method=method, points=int(len(C)), handle_dir=hd, handle_out=hout, handle_z=hz, handle_points=nh)


def _project(points, K, T):
    cam = (np.asarray(points) - T[:3, 3]) @ T[:3, :3]
    opt = cam * np.array([1., -1., -1.])
    pix = opt @ K.T
    return pix[..., :2] / np.maximum(pix[..., 2:], 1e-6)


def branch_mask(mask, depth, K, T, pole, pole_r, tz, p):
    """Tree mask split by depth: (branch pixels, neutral pixels = pole shaft / base plate)."""
    H, W = mask.shape
    yy, xx = np.nonzero(mask)
    z = np.asarray(depth, float)[yy, xx]
    rays = np.stack(((xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones(len(xx))), axis=1)
    P = (rays * z[:, None] * np.array([1., -1., -1.])) @ T[:3, :3].T + T[:3, 3]
    r = np.linalg.norm(P[:, :2] - pole, axis=1)
    neutral = (r < pole_r + p['pole_neutral_gap']) | (P[:, 2] < tz + p['plate_neutral_z'])
    nm = np.zeros_like(mask)
    nm[yy[neutral], xx[neutral]] = True
    bm = mask & ~nm
    return bm, nm


def fit_branches(mask, K, T, pole, pole_r, tz, top_z, p, neutral=None):
    """Tree branch pose from the head-image mask of the tree (SAM3) + the depth pole axis."""
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    sd = np.clip(inside, 0, 3.0) - np.clip(outside, 0, 6.0)
    if neutral is not None:
        sd[neutral] = 0.0
    H, W = mask.shape
    s = np.linspace(pole_r + p['fit_s'][0], pole_r + p['fit_s'][1], 12)
    psis = np.radians(np.arange(-90, 90, 1.0))
    z0s = np.arange(tz + 0.06, top_z + 0.005, 0.0025)
    ks = np.array(p['fit_slopes'])

    def score(psi, z0, k):
        """z0, k broadcastable arrays -> mean signed distance over both branches."""
        tot = 0.0
        for sg in (1.0, -1.0):
            u = sg * np.array([math.cos(psi), math.sin(psi)])
            xy = pole[None, :] + s[:, None] * u[None, :]
            z = z0[..., None] + k[..., None] * s
            P = np.stack(np.broadcast_arrays(xy[:, 0], xy[:, 1], z), axis=-1)
            pix = _project(P.reshape(-1, 3), K, T).reshape(P.shape[:-1] + (2,))
            col = np.clip(np.round(pix[..., 0]).astype(int), 0, W - 1)
            row = np.clip(np.round(pix[..., 1]).astype(int), 0, H - 1)
            tot = tot + sd[row, col].mean(axis=-1)
        return tot / 2

    Z0, KK = np.meshgrid(z0s, ks, indexing='ij')
    prof = np.empty((len(psis), len(z0s)))
    kbest = np.empty((len(psis), len(z0s)))
    for i, psi in enumerate(psis):
        sc = score(psi, Z0, KK)
        j = np.argmax(sc, axis=1)
        prof[i] = sc[np.arange(len(z0s)), j]
        kbest[i] = ks[j]

    def levels(i):
        pr = prof[i]
        out = []
        for j in np.argsort(pr)[::-1]:
            if pr[j] < p['fit_min_score']:
                break
            if all(abs(z0s[j] - z0s[o]) > p['level_gap'] for o in out):
                out.append(j)
        return out

    def axis_score(i):
        lv = levels(i)
        return sum(prof[i][j] for j in lv[:2]), lv

    scores = [axis_score(i) for i in range(len(psis))]
    i_best = int(np.argmax([v[0] for v in scores]))
    lv = scores[i_best][1]
    i_orth = (i_best + 90) % 180
    lv_o = scores[i_orth][1]
    if len(lv_o) > len(lv):
        i_best, lv = i_orth, lv_o

    def consistent(i, lv_):
        if len(lv_) < 2:
            return False
        a_, b_ = lv_[:2]
        return abs(kbest[i][a_] - kbest[i][b_]) <= p.get('fit_slope_tol', 0.2) and abs(z0s[a_] - z0s[b_]) >= p.get('fit_level_min_gap', 0.10)
    if p.get('fit_consistency', True) and not consistent(i_best, lv):
        for i in np.argsort([-v[0] for v in scores]):
            for j in (int(i), int((i + 90) % 180)):
                if consistent(j, scores[j][1]):
                    i_best, lv = j, scores[j][1]
                    break
            else:
                continue
            break
    psi = float(psis[i_best])
    best = (sum(prof[i_best][j] for j in lv[:2]), psi)
    for d in np.radians(np.arange(-1.0, 1.01, 0.25)):
        tot = 0.0
        for j in lv[:2]:
            sc = score(psi + d, Z0[j:j + 1], KK[j:j + 1])
            tot += float(sc.max())
        if tot > best[0]:
            best = (tot, psi + d)
    psi = best[1]
    out = []
    for j in sorted(lv[:2], key=lambda j: z0s[j]):
        zz = np.arange(z0s[j] - 0.004, z0s[j] + 0.0041, 0.001)
        kk = np.arange(max(ks[0], kbest[i_best][j] - 0.08), kbest[i_best][j] + 0.081, 0.02)
        Zf, Kf = np.meshgrid(zz, kk, indexing='ij')
        sc = score(psi, Zf, Kf)
        a, b = np.unravel_index(int(np.argmax(sc)), sc.shape)
        z0, k = float(Zf[a, b]), float(Kf[a, b])
        tips = []
        for sg in (1.0, -1.0):
            u = sg * np.array([math.cos(psi), math.sin(psi)])
            ss = np.arange(pole_r + 0.02, 0.16, 0.002)
            P = np.column_stack((pole[0] + ss * u[0], pole[1] + ss * u[1], z0 + k * ss))
            pix = _project(P, K, T)
            col = np.clip(np.round(pix[:, 0]).astype(int), 0, W - 1)
            row = np.clip(np.round(pix[:, 1]).astype(int), 0, H - 1)
            on = mask[row, col] | (outside[row, col] <= 1.0)
            n = int(np.argmin(on)) if not on.all() else len(on)
            tips.append(float(ss[max(n - 1, 0)]))
        out.append(dict(z0=round(z0, 4), slope=round(k, 3), score=round(float(sc[a, b]), 2), tip_r=tips))
    ok = len(out) >= 2 and abs(out[0]['slope'] - out[1]['slope']) <= p.get('fit_slope_tol', 0.2) and \
        abs(out[0]['z0'] - out[1]['z0']) >= p.get('fit_level_min_gap', 0.10)
    return dict(psi=psi, levels=out, n_levels=len(lv), axis_score=round(float(best[0]), 2), consistent=bool(ok))


def mug_clouds_from_masks(dets, depth, K, T, tz, p):
    """Per SAM3 'mug' detection: eroded mask -> depth points above the table."""
    out = []
    for d in dets:
        m = ndimage.binary_erosion(d['mask'], iterations=int(p['mask_erode']))
        if m.sum() < 30:
            m = d['mask']
        P = backproject(depth, K, T, m, stride=1)
        P = P[(P[:, 2] > tz + p['obj_min_above_table']) & (P[:, 2] < tz + p['mug_max_height'])]
        if len(P) >= int(p['min_points']) // 3:
            out.append((d, P))
    return out


def handle_from_mask(mask, K, T, mug, tz, p):
    """Handle direction/reach from the image: mug mask pixels outside the projected body cylinder, cast onto the
    horizontal plane at the handle height. Returns (dir, reach, n_px) or (None, None, n_px)."""
    from PIL import Image, ImageDraw
    c, r, top = np.asarray(mug['center'], float), float(mug['radius']), float(mug['top_z'])
    th = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    ring = np.column_stack((c[0] + r * np.cos(th), c[1] + r * np.sin(th)))
    pts = np.vstack((np.column_stack((ring, np.full(len(th), top))), np.column_stack((ring, np.full(len(th), tz)))))
    pix = _project(pts, K, T)
    from scipy.spatial import ConvexHull
    try:
        hull = pix[ConvexHull(pix).vertices]
    except Exception:
        return None, None, 0
    H, W = mask.shape
    img = Image.new('1', (W, H), 0)
    ImageDraw.Draw(img).polygon([tuple(v) for v in hull], fill=1)
    body = ndimage.binary_dilation(np.asarray(img, bool), iterations=int(p['handle_body_dilate']))
    hm = mask & ~body
    hm = ndimage.binary_opening(hm, iterations=1)
    lab, n = ndimage.label(hm)
    if n == 0:
        return None, None, 0
    sizes = ndimage.sum(hm, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    yy, xx = np.nonzero(lab == k)
    if len(xx) < int(p['handle_min_px']):
        return None, None, int(len(xx))
    zh = tz + 0.5 * (top - tz)
    rays = np.stack(((xx - K[0, 2]) / K[0, 0], -(yy - K[1, 2]) / K[1, 1], -np.ones(len(xx))), axis=1)
    dw = rays @ T[:3, :3].T
    o = T[:3, 3]
    t = (zh - o[2]) / dw[:, 2]
    P = o[None, :] + t[:, None] * dw
    v = P[:, :2] - c
    m = np.mean(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9), axis=0)
    if np.linalg.norm(m) < 0.5:
        return None, None, int(len(xx))
    hd = m / np.linalg.norm(m)
    reach = float(np.quantile(v @ hd, 0.9))
    return [float(hd[0]), float(hd[1])], reach, int(len(xx))
