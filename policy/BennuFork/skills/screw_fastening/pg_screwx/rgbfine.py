"""Model-depth (depth_source=model, official env_cfg arx_x5) perception for fasten_screws."""
import math
import numpy as np
import cv2
from pg_agent.camera_geometry import nominal_cameras
from pg_agent.rigid import rotation
from . import scene as SC

TABLE_Z = SC.TABLE_Z


def cams(state):
    return nominal_cameras({k: np.asarray(v, float) for k, v in state.items()})


def cam_offset(arm, q):
    """Wrist-camera centre in the link6 frame (from the nominal camera model at an arbitrary pose)."""
    from . import motion as M
    w = np.r_[0., 0., 1., np.asarray(q, float)]
    st = {'left_ee_pose': w, 'right_ee_pose': w}
    T = cams(st)[f'cam_{arm}_wrist']['camera_to_world']
    return rotation(q).T @ (T[:3, 3] - w[:3])


def look_wrist_pose(arm, q, target_xy, cam_z):
    """Wrist pose (7) that puts the wrist camera at (target_xy, cam_z) with hand orientation q."""
    off = rotation(q) @ cam_offset(arm, q)
    return np.r_[np.r_[target_xy, cam_z] - off, q]


def ray(cam, uv):
    K = cam['K']; T = cam['camera_to_world']; uv = np.asarray(uv, float)
    d = T[:3, :3] @ np.array([(uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1], 1.])
    return T[:3, 3], d / np.linalg.norm(d)


def project(cam, p):
    T = np.linalg.inv(cam['camera_to_world']); pc = T[:3, :3] @ np.asarray(p, float) + T[:3, 3]
    if pc[2] <= 1e-6: return None
    K = cam['K']; return np.array([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]])


def chroma_mask(rgb, ref, thr=0.20):
    """Pixels whose colour matches ref (scene.color_dist, chromaticity-dominated)."""
    a = rgb.astype(float) + 1.; b = np.asarray(ref, float) + 1.
    ca = a / a.sum(-1, keepdims=True); cb = b / b.sum()
    d = np.linalg.norm(ca - cb, axis=-1) * 3. + np.abs(a.sum(-1) - b.sum()) / 765. * 0.5
    return d < thr


def paint_mask(rgb, ref_rgb):
    """Pixels of the same paint as ref under any lighting (lit top, shaded side): for a saturated paint the hue within 12 deg
    and saturation above max(0.55, ref - 0.25) (the wood is hue ~18 deg, saturation ~0.5); for a pale paint (white/grey
    ~0.02, pink ~0.14) low saturation within 0.07 of ref, bright, and for pink the hue within 30 deg. The head-camera
    reference comes from the lit top face; chroma_mask kept only the matching half of a nut in the wrist view (rdm_lo3:
    6-15 mm off)."""
    hsv = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2HSV).astype(float)
    h = hsv[..., 0] * 2.; sat = hsv[..., 1] / 255.; v = hsv[..., 2]
    r = cv2.cvtColor(np.asarray(ref_rgb, np.float32).reshape(1, 1, 3).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)[0, 0].astype(float)
    rh, rs, rv = r[0] * 2., r[1] / 255., r[2]
    dh = np.abs((h - rh + 180.) % 360. - 180.)
    if rs > 0.35: return (dh < 12.) & (sat > max(0.55, rs - 0.25)) & (v > 50)
    m = (np.abs(sat - rs) < 0.07) & (sat < 0.3) & (v > 120)
    if rs > 0.08: m &= dh < 30.
    return m


def silhouettes(obs, cam_name, ref_rgb, thr=0.22, min_area=150):
    """All paint-matching connected components (holes filled) -> list of dict(uv centroid, n, bbox, clipped, mask)."""
    rgb = np.asarray(obs['vision'][cam_name]['color']); H, W = rgb.shape[:2]
    m = paint_mask(rgb, ref_rgb)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < min_area: continue
        comp = (lab == k).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(comp); cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
        fy, fx = np.nonzero(filled); hole = float(len(fx) - comp.sum()) / max(len(fx), 1)
        edge = (fx.min() <= 1) or (fy.min() <= 1) or (fx.max() >= W - 2) or (fy.max() >= H - 2)
        out.append(dict(uv=np.array([fx.mean(), fy.mean()]), n=int(len(fx)), bbox=[int(fx.min()), int(fy.min()), int(fx.max()), int(fy.max())],
                        clipped=bool(edge), mask=comp.astype(bool), hole=hole))
    return out


def xy_on_plane(obs, cam_name, uv, z):
    o, d = ray(cams(obs['state'])[cam_name], uv)
    if abs(d[2]) < 1e-6: return None
    s = (z - o[2]) / d[2]
    return (o + s * d)[:2]


def object_mask(rgb, wood=None):
    """Pixels that are not table wood: chromaticity far from the wood colour (estimated as the median of the image's table
    band unless given), or very bright (the white/grey and pink paints), and not dark (robot black parts / shadows)."""
    a = rgb.astype(float) + 1.
    if wood is None:
        H = rgb.shape[0]; wood = np.median(a[int(H * 0.25):int(H * 0.6)].reshape(-1, 3), 0)
    ca = a / a.sum(-1, keepdims=True); cw = np.asarray(wood, float) / np.sum(wood)
    far = np.linalg.norm(ca - cw, axis=-1) > 0.09
    bright = a.min(-1) > 180.
    dark = a.max(-1) < 70.
    return (far | bright) & ~dark, wood


def paint_dist(a, b):
    """Paint distance robust to lighting (lit top vs shaded side): hue angle when both are saturated, saturation difference
    when both are pale (pink ~0.14 vs white/grey ~0.02), 1.0 across the two kinds."""
    def hs(c):
        c = np.asarray(c, float); mx, mn = c.max(), c.min(); s_ = (mx - mn) / max(mx, 1.)
        r, g, b_ = c; h = math.degrees(math.atan2(math.sqrt(3) * (g - b_), 2 * r - g - b_)) % 360.
        return h, s_
    (h1, s1), (h2, s2) = hs(a), hs(b)
    if s1 > 0.3 and s2 > 0.3: return min(abs(h1 - h2), 360. - abs(h1 - h2)) / 60.
    if s1 < 0.3 and s2 < 0.3: return abs(s1 - s2) * 5. + (min(abs(h1 - h2), 360. - abs(h1 - h2)) / 180. if min(s1, s2) > 0.07 else 0.)
    return 1.


def measure_coarse(obs):
    """Head camera, RGB + model depth: non-wood colour regions on the table, split into connected components, grouped by
    colour; within a colour the component reaching higher (model depth) is the bolt, the other the nut. Same output as
    scene.measure (nuts[i] pairs with bolts[i])."""
    cam = 'cam_head'; rgb = np.asarray(obs['vision'][cam]['color']); P, _ = SC.world_cloud(obs, cam)
    m, wood = object_mask(rgb)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    m &= (x > SC.XLIM[0]) & (x < SC.XLIM[1]) & (y > SC.YLIM[0]) & (y < SC.YLIM[1]) & (z > TABLE_Z + 0.004) & (z < TABLE_Z + 0.09)
    m &= np.isfinite(z)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 40: continue
        s_ = lab == k; pts = P[s_]; col = np.median(rgb[s_].astype(float), 0)
        comp = s_.astype(np.uint8); cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        filled = comp.copy(); cv2.drawContours(filled, [cnts[i] for i in range(len(cnts)) if hier[0][i][3] < 0], -1, 1, -1)
        hole = int(filled.sum() - comp.sum())
        top = float(np.percentile(pts[:, 2], 95)); band = pts[pts[:, 2] > top - 0.006]
        comps.append(dict(n=int(s_.sum()), rgb=col, top=top, zmed=float(np.median(pts[:, 2])), hole=hole, xy=np.median(band[:, :2], 0),
                          pts_top=band, height=top - TABLE_Z))
    comps = sorted(comps, key=lambda c: -c['n'])[:8]

    def pcost(i, j):
        return paint_dist(comps[i]['rgb'], comps[j]['rgb'])
    best = None; k_pairs = min(3, len(comps) // 2)

    def rec(left, chosen, cost):
        nonlocal best
        if len(chosen) == k_pairs:
            if best is None or cost < best[0]: best = (cost, list(chosen))
            return
        if len(left) < 2 * (k_pairs - len(chosen)): return
        i = left[0]
        for j in left[1:]:
            rest = [x for x in left if x not in (i, j)]
            rec(rest, chosen + [(i, j)], cost + pcost(i, j))
        rec(left[1:], chosen, cost)
    rec(list(range(len(comps))), [], 0.)
    N, B = [], []
    for i, j in (best[1] if best else []):
        a_, b_ = comps[i], comps[j]
        if a_['hole'] != b_['hole'] and max(a_['hole'], b_['hole']) >= 8: nut, bolt = (a_, b_) if a_['hole'] > b_['hole'] else (b_, a_)
        else: bolt, nut = (a_, b_) if a_['zmed'] >= b_['zmed'] else (b_, a_)
        ph, st_ = SC.hex_phase(nut['pts_top'], nut['xy'])
        N.append(dict(xy=nut['xy'], top=nut['top'], rgb=nut['rgb'], phase=ph if ph is not None else 0., phase_strength=st_,
                      cost=SC.color_dist(nut['rgb'], bolt['rgb'])))
        B.append(dict(xy=bolt['xy'], top=bolt['top'], rgb=bolt['rgb'], n=len(bolt['pts_top'])))

    return dict(nuts=N, bolts=B, n_blobs=len(comps), n_nuts=len(N), n_bolts=len(B), match_cost=round(best[0], 3) if best else None)


def kind_of(hole, ztop):
    if ztop > TABLE_Z + 0.040: return 'bolt'
    if ztop < TABLE_Z + 0.027: return 'nut'
    return 'nut' if hole > 0.05 else 'bolt'


def look_measure(obs, arm, ref_rgb, guess_xyz, kind, avoid_xy=(), max_px=170.):
    """From a straight-down wrist view: the colour silhouette of the right KIND nearest the guess -> dict(xy, z, ztop, phase, n, off_px, clipped) or None."""
    from pg_agent.perception import backproject
    cam_name = f'cam_{arm}_wrist'; cam = cams(obs['state'])[cam_name]
    D = np.asarray(obs['vision'][cam_name]['depth'], np.float32)
    uv0 = project(cam, guess_xyz)
    if uv0 is None: return None
    best = None
    for c in silhouettes(obs, cam_name, ref_rgb):
        pts = backproject(cam, D, c['mask'])
        if len(pts) < 30: continue
        z = float(np.median(pts[:, 2])); ztop = float(np.percentile(pts[:, 2], 90))
        if ztop < TABLE_Z + 0.008: continue
        is_bolt = kind_of(c['hole'], ztop) == 'bolt'
        if (kind == 'bolt') != is_bolt: continue
        xy = xy_on_plane(obs, cam_name, c['uv'], z)
        if xy is None: continue
        if kind == 'nut' and any(np.linalg.norm(xy - np.asarray(a)) < 0.025 for a in avoid_xy): continue
        d = float(np.linalg.norm(c['uv'] - uv0))
        if d > max_px: continue
        if best is None or d < best[0]: best = (d, c, z, ztop, xy)
    if best is None: return None
    _, sil, z, ztop, xy = best
    phase = None
    try:
        cnts, _ = cv2.findContours(sil['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
        wp = np.array([xy_on_plane(obs, cam_name, u, z) for u in c[::2]])
        d = wp - xy; r = np.hypot(d[:, 0], d[:, 1]); th = np.arctan2(d[:, 1], d[:, 0])
        zz = np.sum(r * np.exp(6j * th)); corner = math.degrees(np.angle(zz)) / 6.
        if abs(zz) / max(np.sum(r), 1e-9) > 0.02: phase = (corner + 30.) % 60.
    except Exception: pass
    return dict(xy=xy, z=z, ztop=ztop, phase=phase, n=sil['n'], clipped=sil['clipped'], hole=round(sil['hole'], 3),
                off_px=float(np.hypot(sil['uv'][0] - cam['K'][0, 2], sil['uv'][1] - cam['K'][1, 2])))


def paint_any(rgb):
    """Any paint (not wood, not the black robot): wood is hue 8-32 deg with saturation 0.3-0.78."""
    hsv = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2HSV).astype(float)
    h = hsv[..., 0] * 2.; sat = hsv[..., 1] / 255.; v = hsv[..., 2]
    wood = (h > 6.) & (h < 34.) & (sat > 0.16) & (sat < 0.8)
    pale = (sat < 0.22) & (np.asarray(rgb).min(-1) > 150)
    return ~wood & (v > 70) & ((sat > 0.5) | pale)


def scan_objects(obs, arm):
    """Straight-down wrist view from ~30 cm: every painted object -> list of dict(kind, xy, z, ztop, rgb, hole, n, clipped)."""
    from pg_agent.perception import backproject
    cam_name = f'cam_{arm}_wrist'; cam = cams(obs['state'])[cam_name]
    rgb = np.asarray(obs['vision'][cam_name]['color']); H, W = rgb.shape[:2]
    D = np.asarray(obs['vision'][cam_name]['depth'], np.float32)
    m = cv2.morphologyEx(paint_any(rgb).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 300: continue
        comp = (lab == k).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(comp); cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
        fy, fx = np.nonzero(filled); hole = float(len(fx) - comp.sum()) / max(len(fx), 1)
        clipped = bool(fx.min() <= 1 or fy.min() <= 1 or fx.max() >= W - 2 or fy.max() >= H - 2)
        pts = backproject(cam, D, comp.astype(bool))
        if len(pts) < 30: continue
        z = float(np.median(pts[:, 2])); ztop = float(np.percentile(pts[:, 2], 90))
        if ztop < TABLE_Z + 0.008 or ztop > TABLE_Z + 0.09: continue
        uv = np.array([fx.mean(), fy.mean()]); xy = xy_on_plane(obs, cam_name, uv, z)
        if xy is None: continue
        kind = kind_of(hole, ztop)
        out.append(dict(kind=kind, xy=xy, z=z, ztop=ztop, rgb=np.median(rgb[comp.astype(bool)].astype(float), 0), hole=round(hole, 3),
                        n=int(len(fx)), clipped=clipped, cam=arm))
    return out


def merge_scans(objs):
    """Objects seen by both wrists (near x = 0) -> one entry (the unclipped / larger view)."""
    keep = []
    for o in sorted(objs, key=lambda o: (o['clipped'], -o['n'])):
        if any(np.linalg.norm(o['xy'] - k['xy']) < 0.02 for k in keep): continue
        keep.append(o)
    return keep


def pair_scan(objs):
    """Scan objects -> scene dict like scene.measure (nuts[i] pairs with bolts[i]) or None. Every colour is on exactly one
    nut and one bolt, so objects are first matched in pairs by paint (best perfect matching, n <= 8), and within a pair
    the one reaching higher is the bolt (bolt tops 0.799-0.825, nut tops 0.778-0.795 under model depth; a per-object
    height / bore rule mislabelled 2 of 9 rdm_a-c scans); the bore decides only when the two tops are < 4 mm apart."""
    objs = sorted(objs, key=lambda o: -o['n'])[:8]
    if len(objs) < 2: return None
    k_pairs = min(3, len(objs) // 2); best = None

    def rec(left, chosen, cost):
        nonlocal best
        if len(chosen) == k_pairs:
            if best is None or cost < best[0]: best = (cost, list(chosen))
            return
        if len(left) < 2 * (k_pairs - len(chosen)): return
        i = left[0]
        for j in left[1:]:
            rec([x for x in left if x not in (i, j)], chosen + [(i, j)], cost + paint_dist(objs[i]['rgb'], objs[j]['rgb']))
        rec(left[1:], chosen, cost)
    rec(list(range(len(objs))), [], 0.)
    N, B = [], []
    for i, j in best[1]:
        a_, b_ = objs[i], objs[j]
        if abs(a_['ztop'] - b_['ztop']) >= 0.004: bo, nu = (a_, b_) if a_['ztop'] > b_['ztop'] else (b_, a_)
        else: nu, bo = (a_, b_) if a_['hole'] >= b_['hole'] else (b_, a_)
        N.append(dict(xy=nu['xy'], top=nu['ztop'], rgb=nu['rgb'], phase=0., cost=paint_dist(nu['rgb'], bo['rgb'])))
        B.append(dict(xy=bo['xy'], top=bo['ztop'], rgb=bo['rgb'], n=bo['n']))
    return dict(nuts=N, bolts=B, n_blobs=len(objs), n_nuts=len(N), n_bolts=len(B), match_cost=round(best[0], 3))
