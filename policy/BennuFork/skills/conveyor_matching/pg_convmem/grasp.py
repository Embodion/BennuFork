"""Pinch planning on an OBSERVED belt-object point cloud (head-camera depth, fused over frames). Line-local variant of
pg_agent.grasps (that module is shared and not edited): widths are robust percentiles of the slice (edge 'flying' points no
longer veto a band), the band only spans the object's real height (flat objects: a 2 cm phone), and every yaw is tried.

Returns dict(ok, tcp, psi, theta, width, reason) with tcp in the frame of the points given."""
import math
import numpy as np
from pg_agent import robot as S

OPEN = S.GRIPPER_OPEN


def slice_width(pts, c, lo_q=4, hi_q=96):
    if len(pts) < 8: return None, None
    s = pts @ c; a, b = np.percentile(s, [lo_q, hi_q]); return float(b - a), 0.5 * (a + b)


def plan(pts, belt_z, arm='right', margin=0.012, reach_limit=0.55, hover=0.09, thetas=(90., 75., 60., 45., 30.), tall_h=0.15,
         psis=tuple(range(-75, 91, 15))):
    pts = np.asarray(pts, float); top = float(np.percentile(pts[:, 2], 98)); h = top - belt_z
    if h < 0.006: return dict(ok=False, reason=f'too flat ({h:.3f})')
    h_dense = float(np.percentile(pts[:, 2], 90)) - belt_z
    if h > 1.5 * max(h_dense, 0.02): h = 1.5 * max(h_dense, 0.02)
    if h < 0.045: zs = [belt_z + max(0.006, min(0.5 * h, h - 0.006))]
    else: zs = list(np.arange(belt_z + 0.35 * h, belt_z + min(0.85 * h, h - 0.010) + 1e-6, 0.008))
    zs_low = list(np.arange(belt_z + 0.25 * h, belt_z + 0.55 * h + 1e-6, 0.008)) if h >= 0.045 else zs
    best = []
    for z0 in zs:
        half = min(0.012, 0.5 * h)
        sl = pts[np.abs(pts[:, 2] - z0) <= half]
        if len(sl) < 15: sl = pts[(pts[:, 2] >= z0 - 0.01) & (pts[:, 2] <= z0 + 0.02)]
        if len(sl) < 15: continue
        for psi in psis:
            c = np.array([-math.cos(math.radians(psi)), -math.sin(math.radians(psi)), 0.]); n = np.array([-c[1], c[0], 0.])
            w, mid_c = slice_width(sl, c)
            if w is None or w > OPEN - margin: continue
            if h >= tall_h and w < 0.043: continue
            if h >= 0.045: w = max(w, slice_width(sl, np.array([1., 0., 0.]))[0])
            if w > OPEN - margin: continue
            w_above, _ = slice_width(pts[pts[:, 2] >= z0], c, 2, 98)
            top_ok = w_above is not None and w_above <= OPEN - margin
            _, mid_n = slice_width(sl, n)
            xy = mid_c * c[:2] + mid_n * n[:2]
            below = pts[pts[:, 2] < z0 - 0.004]
            w_below = slice_width(below, c)[0] if len(below) >= 20 else None
            heavy_above = bool(w_below is not None and w_below > w + 0.02)
            for theta in (thetas if ((top_ok and h < tall_h) or h < 0.045) else tuple(sorted(thetas))[:4]):
                if theta >= 60 and h >= 0.045 and not top_ok: continue
                tcp = np.array([xy[0], xy[1], z0]); q = S.grasp_quaternion(psi, theta, 0.)
                reach = max(S.wrist_reach(arm, S.wrist_from_tcp(tcp, q)), S.wrist_reach(arm, S.wrist_from_tcp(tcp + [0, 0, hover], q)))
                if reach > reach_limit: continue
                mid = belt_z + (0.5 if top_ok else 0.3) * h
                if h >= tall_h: score = (round(abs(z0 - (belt_z + 0.35 * h)) / 0.02), round(w / 0.01), abs(psi) > 60, -theta, reach); best.append(dict(score=score, tcp=np.array([xy[0], xy[1], z0]), psi=float(psi), theta=float(theta), width=w, reach=reach, z_rel=z0 - belt_z)); break
                score = (int(heavy_above), round(w / 0.01), abs(psi) > 60, (theta if (top_ok and h < tall_h) else -theta), round(abs(z0 - mid) / 0.01), reach)
                best.append(dict(score=score, tcp=tcp, psi=float(psi), theta=float(theta), width=w, reach=reach, z_rel=z0 - belt_z))
                break
    if not best: return dict(ok=False, reason=f'no pinch fits (h {h:.3f}, n {len(pts)})', height=h)
    best.sort(key=lambda d: d['score']); g = best[0]
    g.update(ok=True, height=h, reason=f"z {g['z_rel']:.3f} above belt, width {g['width']:.3f}, psi {g['psi']:.0f}, theta {g['theta']:.0f}, reach {g['reach']:.2f}, h {h:.3f}")
    return g


def plan_rim_side(pts, belt_z, arm='right', reach_limit=0.55, hover=0.09, z_cap=0.0, inset=0.0):
    pts = np.asarray(pts, float); top = float(np.percentile(pts[:, 2], 98)); h = top - belt_z
    xy = pts[:, :2]; c0 = 0.5 * (np.percentile(xy, 3, 0) + np.percentile(xy, 97, 0))
    z0 = belt_z + max(0.010, 0.62 * h)
    if z_cap > 0: z0 = min(z0, belt_z + z_cap)
    band = pts[np.abs(pts[:, 2] - z0) <= 0.008]
    if len(band) < 30: band = pts[pts[:, 2] <= z0 + 0.01]
    best = None
    for ang in np.radians(np.arange(-150, -29, 10)):
        d = np.array([math.cos(ang), math.sin(ang)]); r = float(np.percentile((band[:, :2] - c0) @ d, 97))
        rim = c0 + (r + 0.002 - inset) * d; tcp = np.array([rim[0], rim[1], z0])
        psi = math.degrees(math.atan2(d[1], d[0])) + 180.
        psi = (psi + 90.) % 180. - 90.
        for theta in (40., 50., 60.):
            q = S.grasp_quaternion(psi, theta, 0.)
            reach = max(S.wrist_reach(arm, S.wrist_from_tcp(tcp, q)), S.wrist_reach(arm, S.wrist_from_tcp(tcp + [0, 0, hover], q)))
            if reach > reach_limit: continue
            if best is None or reach < best['reach']: best = dict(tcp=tcp, psi=psi, theta=theta, width=0.02, reach=reach)
            break
    if best is None: return dict(ok=False, reason='rim-side: unreachable')
    best.update(ok=True, height=h, rim=True, reason=f"rim-side: psi {best['psi']:.0f}, theta {best['theta']:.0f}, z {best['tcp'][2] - belt_z:.3f}, reach {best['reach']:.2f}, h {h:.3f}")
    return best


def plan_rim(pts, belt_z, arm='right', reach_limit=0.55, hover=0.09):
    """Flat object wider than the opening in every direction (a plate): pinch its outer edge radially, top-down, at the WIDEST height."""
    pts = np.asarray(pts, float); top = float(np.percentile(pts[:, 2], 98)); h = top - belt_z
    xy = pts[:, :2]; c0 = 0.5 * (np.percentile(xy, 3, 0) + np.percentile(xy, 97, 0))
    z0 = belt_z + max(0.008, 0.85 * h)
    top_pts = pts[pts[:, 2] >= belt_z + 0.6 * h]
    if len(top_pts) < 40: top_pts = pts[pts[:, 2] >= z0 - 0.01]
    best = None
    for ang in np.radians(np.arange(-165, -14, 15)):
        d = np.array([math.cos(ang), math.sin(ang)]); r = float(np.percentile((top_pts[:, :2] - c0) @ d, 98))
        rim = c0 + r * d; tcp = np.array([rim[0], rim[1], z0])
        psi = math.degrees(math.atan2(d[1], d[0])) + 180.
        psi = (psi + 90.) % 180. - 90.
        q = S.grasp_quaternion(psi, 90., 0.)
        reach = max(S.wrist_reach(arm, S.wrist_from_tcp(tcp, q)), S.wrist_reach(arm, S.wrist_from_tcp(tcp + [0, 0, hover], q)))
        if reach > reach_limit: continue
        if best is None or reach < best['reach']: best = dict(tcp=tcp, psi=psi, theta=90., width=0.02, reach=reach)
    if best is None: return dict(ok=False, reason='rim: unreachable')
    best.update(ok=True, height=h, rim=True, reason=f"rim@edge: psi {best['psi']:.0f}, z {best['tcp'][2] - belt_z:.3f}, reach {best['reach']:.2f}, h {h:.3f}")
    return best


def plan_strip(pts, belt_z, arm='right', reach_limit=0.55, hover=0.09, margin=0.010, half=0.015, palm_back=0.050,
               psis=tuple(range(-80, 91, 10)), lever_first=False):
    """Local pinch on a narrow PART of an object that is wider than the opening everywhere else: the camera (o9-o25: body 11-16 cm in every direction below 8 cm, only the top 3 cm of the hump fit; held at 0.52-0.64, it pivoted about the jaw axis on the lift and slipped, 1 of 9) has a horizontal lens cylinder (~7.3 cm across, ~8 cm long) sticking out toward the robot."""
    pts = np.asarray(pts, float); top = float(np.percentile(pts[:, 2], 98)); h = top - belt_z
    cxy = 0.5 * (np.percentile(pts[:, :2], 3, 0) + np.percentile(pts[:, :2], 97, 0)); best = []
    for psi in psis:
        c = np.array([-math.cos(math.radians(psi)), -math.sin(math.radians(psi)), 0.]); n = np.array([-c[1], c[0], 0.])
        s_all = pts @ c; t_all = pts @ n
        for t0 in np.arange(np.percentile(t_all, 5), np.percentile(t_all, 95) + 1e-6, 0.01):
            m = np.abs(t_all - t0) <= half
            if m.sum() < 40: continue
            st = float(np.percentile(pts[m, 2], 98))
            if st - belt_z < 0.04: continue
            tip = belt_z + max(0.012, 0.5 * (st - belt_z))
            above = m & (pts[:, 2] >= tip - 0.015)
            if above.sum() < 30: continue
            a, b = np.percentile(s_all[above], [1, 99]); w = float(b - a)
            if w > OPEN - margin: continue
            nb = [(np.abs(t_all - t0 - d) <= 0.007) & (pts[:, 2] >= tip - 0.015) for d in (-half - 0.008, half + 0.008)]
            if any(k.sum() < 15 for k in nb): continue
            wn = [float(np.subtract(*np.percentile(s_all[k], [99, 1]))) for k in nb]
            if any(x < w - 0.010 or x > OPEN - margin + 0.004 for x in wn): continue
            low = m & (pts[:, 2] < tip - 0.015)
            if low.sum() >= 20 and float(np.subtract(*np.percentile(s_all[low], [98, 2]))) > w + 0.012: continue
            mid = 0.5 * (a + b)
            palm = (pts[:, 2] > tip + palm_back) & (np.abs(s_all - mid) <= 0.055) & (np.abs(t_all - t0) <= 0.04)
            if palm.sum() >= 5: continue
            xy = mid * c[:2] + t0 * n[:2]; tcp = np.array([xy[0], xy[1], tip]); q = S.grasp_quaternion(psi, 90., 0.)
            reach = max(S.wrist_reach(arm, S.wrist_from_tcp(tcp, q)), S.wrist_reach(arm, S.wrist_from_tcp(tcp + [0, 0, hover], q)))
            if reach > reach_limit: continue
            lever = float(np.linalg.norm(xy - cxy))
            sc = (round((tip - belt_z) / 0.01), round(w / 0.005), round(lever / 0.01), reach)
            if lever_first: sc = (round(lever / 0.01),) + sc
            best.append(dict(score=sc, tcp=tcp, psi=float(psi), theta=90., width=w,
                             reach=reach, z_rel=tip - belt_z, local=True))
    if not best: return dict(ok=False, reason=f'strip: no narrow part (h {h:.3f})')
    best.sort(key=lambda d: d['score']); g = best[0]
    g.update(ok=True, height=h, reason=f"strip: z {g['z_rel']:.3f}, width {g['width']:.3f}, psi {g['psi']:.0f}, "
                                       f"at {g['tcp'][0]:.3f},{g['tcp'][1]:.3f}, reach {g['reach']:.2f}, h {h:.3f}")
    return g


def min_width_below(pts, belt_z, z_top, psis=range(0, 180, 10)):
    """Narrowest horizontal extent (over yaws) of the object between 1 cm above the belt and z_top: > the opening means
    nothing below the band can be pinched (camera body 11-16 cm everywhere below 8 cm; an upright bottle 5.5 cm)."""
    sl = np.asarray(pts, float); sl = sl[(sl[:, 2] > belt_z + 0.01) & (sl[:, 2] < z_top)]
    if len(sl) < 30: return 0.
    return min(slice_width(sl, np.array([math.cos(math.radians(p)), math.sin(math.radians(p)), 0.]), 2, 98)[0] for p in psis)
