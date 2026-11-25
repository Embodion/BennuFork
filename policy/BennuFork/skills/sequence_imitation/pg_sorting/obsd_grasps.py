import math
import numpy as np
from . import scene as S

BIN = 0.005
PCT = 3.
PALM_BACK = 0.058
PALM_RADIUS = 0.030

def width_profile(points_world, c):
    z = points_world[:, 2]; s = points_world @ c
    lo = z.min(); idx = np.floor((z - lo) / BIN).astype(int); n = idx.max() + 1
    prof = np.full(n, np.nan)
    for i in range(n):
        m = idx == i
        if m.sum() >= 3: lo_, hi_ = np.percentile(s[m], [PCT, 100. - PCT]) if m.sum() >= 20 else (s[m].min(), s[m].max()); prof[i] = hi_ - lo_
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

def jaws_clear(avoid, tcp, c, z0, cover, finger_half=0.012, finger_thick=0.010, jaw_open=None):
    """True when no neighbour point lies in the region the fully opened jaws sweep while closing: along the closing axis within half the opening plus a finger thickness of the TCP, across it within half a finger width, between the band bottom and its top."""
    rel = np.asarray(avoid, float) - tcp
    s = rel @ c; perp = np.array([-c[1], c[0], 0.]); t = rel @ perp
    inside = (np.abs(s) <= (S.GRIPPER_OPEN if jaw_open is None else jaw_open) / 2 + finger_thick) & (np.abs(t) <= finger_half) & (rel[:, 2] >= -0.012) & (rel[:, 2] <= cover + 0.012)
    return not bool(inside.any())

def band_centre_xy(pts_world, c, z0, cover):
    """Centre of the object slice the pads cover, along the closing axis and across it (so the TCP sits mid-slice)."""
    m = (pts_world[:, 2] >= z0 - BIN / 2) & (pts_world[:, 2] <= z0 + cover + BIN / 2)
    sl = pts_world[m] if m.sum() >= 3 else pts_world
    s = sl @ c; perp = np.array([-c[1], c[0], 0.]); t = sl @ perp
    (s0, s1), (t0, t1) = (np.percentile(s, [PCT, 100. - PCT]), np.percentile(t, [PCT, 100. - PCT])) if len(sl) >= 20 else ((s.min(), s.max()), (t.min(), t.max()))
    centre = 0.5 * (s0 + s1) * c + 0.5 * (t0 + t1) * perp
    return centre[:2]

def plan_grasp(obj, p, arm, place=None, psis=(0., 15., -15., 30., -30., 45., -45., 60., -60., 75., -75., 90.),
               thetas=(45., 60., 75., 90.), psi_fixed=None, theta_fixed=None, min_z=None, max_z=None, min_width=0.006, pad_margin=None,
               avoid=None, jaw_open=None, sweep_margin=0.010):
    """Best grasp dict(ok, centre, psi, theta, closing, width, tcp_z, top_z, bottom_z, height, model, reach, reason).
    place: optional dict(tcp=xyz, q=quaternion) whose wrist reach is also enforced.
    avoid: optional world points of NEIGHBOURING objects; a band whose open jaws would sweep them is skipped.
    jaw_open: optional reduced opening the hand approaches with (jaws_clear=1): limits both the band width and the sweep.
    sweep_margin: clearance beyond each opened jaw (finger thickness + slack) that must be free of neighbour points."""
    pts_w = np.asarray(obj['points'], float)
    centre = pts_w.mean(0)
    top_z = float(pts_w[:, 2].max()); bottom_z = float(pts_w[:, 2].min())
    name = str(obj.get('label') or 'object')
    max_open = (S.GRIPPER_OPEN if jaw_open is None else jaw_open) - (p['pad_margin'] if pad_margin is None else pad_margin); cover = int(round(p['pad_cover'] / BIN)); best = []
    z_floor = max(bottom_z, S.TABLE_Z) + p['min_tcp_above_table']
    if min_z is not None: z_floor = max(z_floor, min_z)
    depth = p.get('min_contact', 0.004)
    z_ceil = top_z - depth if max_z is None else min(top_z - depth, max_z)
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
            for theta in theta_list:
                tcp = np.array([xy[0], xy[1], z0])
                if theta_fixed is None and not palm_clear(pts_w, tcp, psi, theta, z0): continue
                if avoid is not None and len(avoid) and not jaws_clear(avoid, tcp, c, z0, p['pad_cover'], finger_thick=sweep_margin, jaw_open=jaw_open): continue
                q = S.grasp_quaternion(psi, theta, 0.)
                pre_tcp = tcp - p.get('standoff', 0.07) * S.approach_axis(q)
                reach = max(S.wrist_reach(arm, S.wrist_from_tcp(tcp, q)), S.wrist_reach(arm, S.wrist_from_tcp(pre_tcp, q)),
                            S.wrist_reach(arm, S.wrist_from_tcp(tcp + [0, 0, p['hover']], q)))
                if place is not None: reach = max(reach, S.wrist_reach(arm, S.wrist_from_tcp(place['tcp'], place.get('q', q))))
                if reach > p['reach_limit']: continue
                hooked = (-narrowing) > 0.004
                insecure = (not hooked) and wider_below > 0.003
                score = (int(insecure), 0 if hooked else 1, int(w0 > max_open - 0.012), round(abs(z0 - (bottom_z + 0.5 * (top_z - bottom_z))) / 0.04),
                         round(w0 / 0.01), 0 if pref(psi) else 1, 0 if abs(psi) <= p['psi_easy'] else 1, int(theta > 60.))
                best.append(dict(score=score, psi=float(psi), theta=float(theta), closing=c, width=float(w0), tcp_z=float(z0), tcp_xy=xy,
                                 narrowing=narrowing, wider_below=wider_below, reach=float(reach)))
                break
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
