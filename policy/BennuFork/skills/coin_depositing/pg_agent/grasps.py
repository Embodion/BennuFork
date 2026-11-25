"""Grasp selection from an OBSERVED world-frame point cloud (perception: SAM 3 mask x estimated depth). Copied from
pg_organize/grasps.py; the asset-mesh lookup was removed - the planner only sees what the cameras measured.

For a closing direction c (horizontal, yaw psi) the width profile w(z) = max(c.q) - min(c.q) over points in 5 mm height
bins is computed in the world frame of the live object pose. A pinch band z0 is feasible when every bin the tilted pads
cover (z0 .. z0 + pad_cover) is narrower than the opening, and secure when the object does not get narrower directly
above the band. Reach is checked at the pick hover, the pick band and (optionally) the place pose."""
import math
import numpy as np
from . import robot as S
from .rigid import rotation

BIN = 0.005
PALM_BACK = 0.058
PALM_RADIUS = 0.030

def width_profile(points_world, c):
    z = points_world[:, 2]; s = points_world @ c
    lo = z.min(); idx = np.floor((z - lo) / BIN).astype(int); n = idx.max() + 1
    prof = np.full(n, np.nan)
    for i in range(n):
        m = idx == i
        if m.sum() >= 3: prof[i] = s[m].max() - s[m].min()
    for i in range(n):
        if np.isnan(prof[i]):
            j = [k for k in (i - 1, i + 1, i - 2, i + 2) if 0 <= k < n and not np.isnan(prof[k])]
            prof[i] = prof[j[0]] if j else 0.
    return lo, prof

def palm_clear(pts_world, tcp, psi, theta, z0):
    """True when the palm cylinder behind the fingertips misses the object points above the pinch band."""
    above = pts_world[pts_world[:, 2] > z0 + 0.008]
    if len(above) == 0: return True
    a = S.approach_axis(S.grasp_quaternion(psi, theta, 0.))
    rel = above - tcp; t = rel @ (-a)
    seg = np.clip(t, PALM_BACK - 0.012, PALM_BACK + 0.03)
    perp = np.linalg.norm(rel - np.outer(seg, -a), axis=1)
    return not np.any((t > PALM_BACK - 0.012) & (perp < PALM_RADIUS))

def band_centre_xy(pts_world, c, z0, cover):
    """Centre of the object slice the pads cover, along the closing axis and across it (so the TCP sits mid-slice)."""
    m = (pts_world[:, 2] >= z0 - BIN / 2) & (pts_world[:, 2] <= z0 + cover + BIN / 2)
    sl = pts_world[m] if m.sum() >= 3 else pts_world
    s = sl @ c; perp = np.array([-c[1], c[0], 0.]); t = sl @ perp
    centre = 0.5 * (s.max() + s.min()) * c + 0.5 * (t.max() + t.min()) * perp
    return centre[:2]

def plan_grasp(pts_w, p, arm, place=None, psis=(0., 15., -15., 30., -30., 45., -45., 60., -60., 75., -75., 90.),
               thetas=(45., 60., 75., 90.), psi_fixed=None, theta_fixed=None, min_z=None, max_z=None, min_width=0.006, pad_margin=None, min_reach=None, pre_back=None, across='slice', auto_width=0.070):
    """Best grasp dict(ok, centre, psi, theta, closing, width, tcp_z, top_z, bottom_z, height, model, reach, reason).
    place: optional dict(tcp=xyz, q=quaternion) whose wrist reach is also enforced."""
    pts_w = np.asarray(pts_w, float); centre = pts_w.mean(0)
    top_z = float(pts_w[:, 2].max()); bottom_z = float(pts_w[:, 2].min())
    name = 'object'
    max_open = S.GRIPPER_OPEN - (p['pad_margin'] if pad_margin is None else pad_margin); cover = int(round(p['pad_cover'] / BIN)); best = []
    z_floor = max(bottom_z, S.TABLE_Z) + p['min_tcp_above_table']
    if min_z is not None: z_floor = max(z_floor, min_z)
    z_ceil = top_z - max(0.004, min(0.6 * p['pad_cover'], 0.4 * (top_z - bottom_z)))
    if max_z is not None: z_ceil = min(z_ceil, max_z)
    psi_list = (psi_fixed,) if psi_fixed is not None else psis
    theta_list = (theta_fixed,) if theta_fixed is not None else thetas
    pref = (lambda psi: psi <= 0.) if arm == 'left' else (lambda psi: psi >= 0.)
    for psi in psi_list:
        c = np.array([-math.cos(math.radians(psi)), -math.sin(math.radians(psi)), 0.])
        lo, prof = width_profile(pts_w, c); n = len(prof)
        for i in range(n):
            z0 = lo + (i + 0.5) * BIN
            if z0 < z_floor or z0 > z_ceil: continue
            band = prof[i:i + cover + 1]
            if band.max() > max_open: continue
            w0 = prof[i]
            if w0 < min_width: continue
            above = prof[i + 1:i + 4]
            narrowing = float(w0 - above.min()) if len(above) else 0.
            below = prof[max(0, i - 3):i]
            wider_below = float(below.max() - w0) if len(below) else 0.
            xy = band_centre_xy(pts_w, c, z0, p['pad_cover'])
            if across == 'auto':
                ss = pts_w[:, :2] @ c[:2]; w_ = float(np.percentile(ss, 98) - np.percentile(ss, 2))
                tp_ = pts_w[pts_w[:, 2] > top_z - 0.01][:, :2]
                if w_ < auto_width and len(tp_) >= 20: xy = 0.5 * (np.percentile(tp_, 2, 0) + np.percentile(tp_, 98, 0))
                else: xy = 0.5 * (np.percentile(pts_w[:, :2], 2, 0) + np.percentile(pts_w[:, :2], 98, 0))
            if across == 'topfoot':
                tp_ = pts_w[pts_w[:, 2] > top_z - 0.01][:, :2]
                fp_ = 0.5 * (np.percentile(pts_w[:, :2], 2, 0) + np.percentile(pts_w[:, :2], 98, 0))
                if len(tp_) >= 20: xy = 0.5 * (0.5 * (np.percentile(tp_, 2, 0) + np.percentile(tp_, 98, 0)) + fp_)
                else: xy = fp_
            if across == 'top':
                tp_ = pts_w[pts_w[:, 2] > top_z - 0.01][:, :2]
                if len(tp_) >= 20: xy = 0.5 * (np.percentile(tp_, 2, 0) + np.percentile(tp_, 98, 0))
            if across in ('footprint', 'round'):
                perp = np.array([-c[1], c[0]]); tt = pts_w[:, :2] @ perp
                mid = 0.5 * (np.percentile(tt, 2) + np.percentile(tt, 98))
                if across == 'round':
                    ss = pts_w[:, :2] @ c[:2]; w = float(np.percentile(ss, 98) - np.percentile(ss, 2))
                    lo_t, hi_t = np.percentile(tt, 2), np.percentile(tt, 98)
                    if hi_t - lo_t < 0.8 * w:
                        near_lo = perp[1] > 0
                        ax = (lo_t + 0.5 * w - 0.01) if near_lo else (hi_t - 0.5 * w + 0.01)
                        mid = max(mid, ax) if near_lo else min(mid, ax)
                xy = xy + (mid - float(xy @ perp)) * perp
            for theta in theta_list:
                tcp = np.array([xy[0], xy[1], z0])
                if theta_fixed is None and not palm_clear(pts_w, tcp, psi, theta, z0): continue
                q = S.grasp_quaternion(psi, theta, 0.)
                reach = max(S.wrist_reach(arm, S.wrist_from_tcp(tcp, q)), S.wrist_reach(arm, S.wrist_from_tcp(tcp + [0, 0, p['hover']], q)))
                if place is not None: reach = max(reach, S.wrist_reach(arm, S.wrist_from_tcp(place['tcp'], place.get('q', q))))
                if reach > p['reach_limit']: continue
                if min_reach is not None:
                    pre = tcp - (p['standoff'] if pre_back is None else pre_back) * S.approach_axis(q)
                    if S.wrist_reach(arm, S.wrist_from_tcp(pre, q)) < min_reach: continue
                hooked = (-narrowing) > 0.004
                insecure = (not hooked) and wider_below > 0.003
                tight = int(band.max() > max_open - 0.012)
                mid = bottom_z + 0.5 * (top_z - bottom_z); pad_c = z0 + 0.5 * p['pad_cover']
                below = int(pad_c < mid - 0.005)
                loose = int(w0 > max_open - 0.025)
                score = (int(insecure), tight, loose, below, 0 if hooked else 1, round(abs(pad_c - (mid + 0.01)) / 0.02), 0 if pref(psi) else 1,
                         0 if abs(psi) <= p['psi_easy'] else 1, int(theta > 60.), round(w0 / 0.01))
                best.append(dict(score=score, psi=float(psi), theta=float(theta), closing=c, width=float(w0), tcp_z=float(z0), tcp_xy=xy,
                                 narrowing=narrowing, wider_below=wider_below, reach=float(reach)))
                break
    if not best and across == 'round':
        return plan_grasp(pts_w, p, arm, place=place, psis=psis, thetas=thetas, psi_fixed=psi_fixed, theta_fixed=theta_fixed, min_z=min_z,
                          max_z=max_z, min_width=min_width, pad_margin=pad_margin, min_reach=min_reach, pre_back=pre_back, across='footprint')
    if not best:
        return dict(ok=False, reason=f'{name}: no reachable pinch band fits opening {max_open:.3f} (arm {arm})', centre=centre, top_z=top_z,
                    bottom_z=bottom_z, height=float(top_z - bottom_z), model=name)
    best.sort(key=lambda d: d['score'])
    g = best[0]
    return dict(ok=True, centre=centre, tcp=np.array([g['tcp_xy'][0], g['tcp_xy'][1], g['tcp_z']]), psi=g['psi'], theta=g['theta'], closing=g['closing'],
                width=g['width'], tcp_z=g['tcp_z'], top_z=top_z, bottom_z=bottom_z, height=float(top_z - bottom_z), model=name,
                narrowing=g['narrowing'], wider_below=g['wider_below'], reach=g['reach'], n_candidates=len(best),
                reason=f'band z {g["tcp_z"]-S.TABLE_Z:.3f} above table, width {g["width"]:.3f}, psi {g["psi"]:.0f}, theta {g["theta"]:.0f}, reach {g["reach"]:.2f}',
                alternatives=[dict(psi=b['psi'], theta=b['theta'], tcp_z=b['tcp_z'], width=b['width'], reach=b['reach']) for b in best[1:6]])
