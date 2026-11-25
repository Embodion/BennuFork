import math
import numpy as np
from . import scene as S
from .rigid import rotation

BIN = 0.005


def width_profile(pts, c):
    z = pts[:, 2]; s = pts @ c
    lo = z.min(); idx = np.floor((z - lo) / BIN).astype(int); n = int(idx.max()) + 1
    prof = np.full(n, np.nan)
    for i in range(n):
        m = idx == i
        if m.sum() >= 3: prof[i] = s[m].max() - s[m].min()
    for i in range(n):
        if np.isnan(prof[i]):
            j = [k for k in (i - 1, i + 1, i - 2, i + 2) if 0 <= k < n and not np.isnan(prof[k])]
            prof[i] = prof[j[0]] if j else 0.
    return lo, prof


def complete_from_top(pts, belt_z, top_band=0.012):
    """The head camera looks down from behind: it sees the object's top and one side, not the lower far side (o3b yogurt:
    no points below 3 cm, widths 2.9 cm instead of 6.5). Assume a prism - extrude the footprint of the top slab (the widest
    part the camera sees completely) down to the belt, merged with what was observed. Good for the upright, convex objects of
    this task (cups, cans, yogurt, figurine/toy bodies); overhangs below the top are still taken from the observed points."""
    pts = np.asarray(pts, float); top = float(np.percentile(pts[:, 2], 98))
    slab = pts[pts[:, 2] >= top - top_band]
    if len(slab) < 20: return pts
    zs = np.arange(belt_z + 0.0025, top - top_band, BIN)
    if not len(zs): return pts
    ext = np.repeat(slab[:, :2], len(zs), axis=0); zz = np.tile(zs, len(slab))
    return np.vstack([pts, np.c_[ext, zz]])


def mirror_far_side(pts, belt_z, top_band=0.012, ratio=0.5, cam_y=-0.41):
    pts = np.asarray(pts, float); top = float(np.percentile(pts[:, 2], 98))
    slab = pts[pts[:, 2] >= top - top_band]
    if len(slab) < 20: return pts, False
    cy = float(np.median(slab[:, 1])); s = np.sign(cy - cam_y) or 1.
    near = pts[(pts[:, 1] - cy) * s < 0]; far = pts[(pts[:, 1] - cy) * s >= 0]
    if len(near) < 20 or len(far) >= ratio * len(near): return pts, False
    m = near.copy(); m[:, 1] = 2 * cy - m[:, 1]
    return np.vstack([pts, m]), True


def _reach_risky(p, psi, reach):
    """reach_soft (fork conv_f11a, default 0 = off): 1 for a steep-yaw plan near the reach limit, so any other fitting yaw wins."""
    rs = float(p.get('reach_soft', 0.) or 0.)
    return int(rs > 0 and abs(psi) >= float(p.get('reach_soft_psi', 55.)) and reach >= rs)


def plan_grasp_points(pts, p, belt_z, arm='left', psis=(0., 15., -15., 75., -75., 90., 30., -30., 45., -45., 60., -60.)):
    """Best pinch on the observed points. Returns the dict the conveyor controller uses (ok, centre, psi, theta, tcp_z, top_z,
    bottom_z, height, width, reach, reason) - 'centre' is the observed footprint centre (x, y) at mid-height."""
    if p.get('mirror_far', False): pts, _ = mirror_far_side(pts, belt_z)
    pts = complete_from_top(pts, belt_z) if p.get('complete_shape', True) else np.asarray(pts, float)
    top_z = float(np.percentile(pts[:, 2], 98)); bottom_z = float(belt_z); h = top_z - bottom_z
    cxy = np.median(pts[:, :2], 0); centre = np.array([cxy[0], cxy[1], bottom_z + 0.5 * h])
    max_open = S.GRIPPER_OPEN - p['pad_margin'] - p.get('visual_margin', 0.); cover = int(round(p['pad_cover'] / BIN))
    if p.get('shape_mode', 0) >= 1 and h < p.get('flat_h', 0.036) and not p.get('no_flat', False):
        g = plan_flat(pts, p, bottom_z, top_z, centre, max_open, arm, psis)
        if g is not None: return g
    z_floor = bottom_z + p['min_tcp_above_belt']; z_ceil = top_z - min(p.get('min_top_gap', 0.015), 0.30 * h)
    if h >= p.get('band_min_height', 0.04):
        lo = p.get('band_lo', 0.40) if h >= p.get('band_tall_h', 0.) else p.get('band_lo_short', 0.40)
        hi = p.get('band_hi', 0.75)
        if h < p.get('band_tall_h', 0.) and p.get('band_hi_short', 0.) > 0: hi = p['band_hi_short']
        z_floor = max(z_floor, bottom_z + lo * h); z_ceil = min(z_ceil, bottom_z + hi * h)
    best = []
    for psi in psis:
        c = np.array([-math.cos(math.radians(psi)), -math.sin(math.radians(psi)), 0.])
        lo, prof = width_profile(pts, c)
        if p.get('shadow_profile', True):
            prof = np.maximum.accumulate(prof[::-1])[::-1]
        for i in range(len(prof)):
            z0 = lo + (i + 0.5) * BIN
            if z0 < z_floor or z0 > z_ceil: continue
            band = prof[i:i + cover + 1]
            if band.max() > max_open or prof[i] < 0.006: continue
            flat = h < p.get('flat_theta_h', 0.)
            for theta in ((60., 45.) if flat else (45., 60.)):
                q = S.grasp_quaternion(psi, theta, 0.); off = rotation(q) @ S.TCP_OFFSET
                lane_y = float(cxy[1]); base_x = S.BASE[arm][0]
                reach = max(S.wrist_reach(arm, [base_x, lane_y - off[1], belt_z + 0.17 - off[2]]), S.wrist_reach(arm, [base_x, lane_y - off[1], z0 - off[2]]))
                if reach > p['reach_limit']: continue
                diagonal = int(p.get('diag_lo', 20.) < abs(psi) < p.get('diag_hi', 55.))
                mid = bottom_z + (p.get('band_pref', 0.5) if h >= 0.08 else 0.5) * h
                score = (_reach_risky(p, psi, reach), diagonal, round(prof[i] / 0.01), int(theta > 45.) if not flat else int(theta < 60.), round(abs(z0 - mid) / 0.02))
                best.append(dict(score=score, psi=float(psi), theta=float(theta), tcp_z=float(z0), width=float(prof[i]), reach=float(reach)))
                break
    if not best and h >= p.get('band_min_height', 0.04) and h < p.get('band_tall_h', 0.) and p.get('band_hi_short', 0.) > 0:
        g = plan_grasp_points(pts, dict(p, band_hi_short=0., band_tall_h=0., mirror_far=False, complete_shape=False), belt_z, arm, psis)
        if g.get('ok'): g['reason'] = 'short band did not fit; ' + g['reason']; g['short_fallback'] = True
        return g
    if not best:
        return dict(ok=False, reason=f'observed object ({h*100:.1f} cm tall): no reachable pinch band fits opening {max_open:.3f}',
                    centre=centre, top_z=top_z, bottom_z=bottom_z, height=h)
    best.sort(key=lambda d: d['score']); g = best[0]
    return dict(ok=True, centre=centre, psi=g['psi'], theta=g['theta'], tcp_z=g['tcp_z'], width=g['width'], reach=g['reach'],
                top_z=top_z, bottom_z=bottom_z, height=h, n_candidates=len(best), short_band=bool(h >= p.get('band_min_height', 0.04) and h < p.get('band_tall_h', 0.) and p.get('band_hi_short', 0.) > 0),
                reason=f"observed band {(g['tcp_z']-bottom_z)*100:.1f} cm above belt ({(g['tcp_z']-bottom_z)/max(h,1e-6):.2f}h), "
                       f"width {g['width']:.3f}, psi {g['psi']:.0f}, theta {g['theta']:.0f}, reach {g['reach']:.2f}")


def plan_flat(pts, p, bottom_z, top_z, centre, max_open, arm, psis):
    z0 = bottom_z + p.get('flat_z', 0.012)
    t0 = float(p.get('flat_theta', 60.)); thetas = [t0] + [t for t in (60., 45.) if t < t0]
    xy = pts[:, :2]; lane_y = float(centre[1]); base_x = S.BASE[arm][0]; best = []
    pca = None
    if p.get('flat_yaw', 0) >= 1 and len(xy) >= 30:
        ev, evec = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
        if ev[1] > p.get('flat_elong', 1.5) * max(ev[0], 1e-9):
            e = evec[:, 0]; ang = math.degrees(math.atan2(-e[1], -e[0]))
            ang = (ang + 90.) % 180. - 90.
            pca = ang; span = p.get('flat_yaw_span', 30.)
            psis = sorted({round(ang + d, 1) for d in (0., 7.5, -7.5, 15., -15., 22.5, -22.5, 30., -30.) if abs(d) <= span}, key=lambda a: abs(a - ang))
            psis = [(a + 90.) % 180. - 90. for a in psis]
    for psi in psis:
        c = np.array([-math.cos(math.radians(psi)), -math.sin(math.radians(psi))])
        s = xy @ c; w = float(np.percentile(s, 98) - np.percentile(s, 2))
        if w > max_open or w < 0.006: continue
        for k, theta in enumerate(thetas):
            q = S.grasp_quaternion(psi, theta, 0.); off = rotation(q) @ S.TCP_OFFSET
            reach = max(S.wrist_reach(arm, [base_x, lane_y - off[1], bottom_z + 0.17 - off[2]]), S.wrist_reach(arm, [base_x, lane_y - off[1], z0 - off[2]]))
            if theta >= 90. and reach > p.get('reach_down', 0.46): continue
            if reach > p['reach_limit']: continue
            diagonal = int(p.get('diag_lo', 20.) < abs(psi) < p.get('diag_hi', 55.))
            sc = (_reach_risky(p, psi, reach),) + ((round(abs(((psi - pca) + 90.) % 180. - 90.) / 7.5), k) if pca is not None else (diagonal, round(w / 0.01), k))
            best.append(dict(score=sc, psi=float(psi), theta=float(theta), width=w, reach=float(reach)))
            break
    if not best: return None
    best.sort(key=lambda d: d['score']); g = best[0]; h = top_z - bottom_z
    return dict(ok=True, flat=True, centre=centre, psi=g['psi'], theta=g['theta'], tcp_z=float(z0), width=g['width'], reach=g['reach'],
                top_z=top_z, bottom_z=bottom_z, height=h, n_candidates=len(best),
                pca_yaw=pca, reason=f"flat ({h*100:.1f} cm){' pca %.0f' % pca if pca is not None else ''}: pinch {(z0-bottom_z)*100:.1f} cm above belt, footprint width {g['width']:.3f}, psi {g['psi']:.0f}, "
                       f"theta {g['theta']:.0f}, reach {g['reach']:.2f}")
