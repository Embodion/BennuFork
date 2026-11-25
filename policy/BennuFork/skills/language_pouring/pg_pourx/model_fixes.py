import numpy as np
import cv2
from pg_agent.camera_geometry import nominal_cameras
from pg_agent import segment
from . import obsd_perception as P

MODEL_RIM_MARGIN = 0.012
FLAT_BOWL_MIN_H = 0.010


def measure_flat_bowl(cam, depth, mask, table_z):
    """measure_cup with the height gate lowered to FLAT_BOWL_MIN_H; the rim circle is fitted the same way."""
    Q = P.object_points(cam, depth, mask, erode_px=1); Q = Q[Q[:, 2] > table_z + 0.003]
    if len(Q) < 60: return None
    top = float(np.percentile(Q[:, 2], 99.8)); h = top - table_z
    if not FLAT_BOWL_MIN_H < h < 0.25: return dict(ok=False, reason=f'flat height {h:.3f}')
    slab = Q[Q[:, 2] > top - 0.008]
    rc = P.ransac_circle(slab[:, :2], tol=0.003, rmin=0.02, rmax=0.09)
    if rc is None: return dict(ok=False, reason='flat: no rim circle')
    c, r, inl = rc
    return dict(ok=True, centre=[float(c[0]), float(c[1])], top_z=top, height=h, radius=float(r), inliers=inl, n_points=int(len(Q)),
                flat_measured_top=top)


def locate_language_model(obs, min_score=0.35, bowl_top='own', bottle_neck='own'):
    rgb = obs['vision']['cam_head']['color']; depth = P.depth_of(obs, 'cam_head'); cam = nominal_cameras(obs['state'])['cam_head']
    table_z, tinfo = P.table_height(cam, depth)
    res = segment.text_masks(rgb, ('bottle', 'bowl'), min_score=0.25)
    bottles = []; bowls = []; flat = []; rej = []
    for d in res.get('bottle', []):
        if d['score'] < min_score: continue
        m = P.measure_bottle(cam, depth, d['mask'], table_z)
        if not m or not m.get('ok'): rej.append(dict(kind='bottle', box=d['box'], reason=(m or {}).get('reason', 'few points'))); continue
        er = cv2.erode(d['mask'].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        bottles.append(dict(m, score=float(d['score']), box=d['box'], rgb=rgb[er if er.sum() > 50 else d['mask']].mean(0).tolist()))
    for d in res.get('bowl', []):
        if d['score'] < min_score: continue
        m = P.measure_cup(cam, depth, d['mask'], table_z)
        dest = bowls
        if m and not m.get('ok') and str(m.get('reason', '')).startswith('height'):
            m = measure_flat_bowl(cam, depth, d['mask'], table_z); dest = flat
        if not m or not m.get('ok'): rej.append(dict(kind='bowl', box=d['box'], reason=(m or {}).get('reason', 'few points'))); continue
        er = cv2.erode(d['mask'].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        dest.append(dict(m, score=float(d['score']), box=d['box'], rgb=rgb[er if er.sum() > 50 else d['mask']].mean(0).tolist()))
    bottles = P._dedupe(bottles); bowls = P._dedupe(bowls)
    if flat and bowls:
        top = float(np.median([b['top_z'] for b in bowls]))
        for b in P._dedupe(flat):
            if len(bowls) >= 3: break
            if all(np.linalg.norm(np.asarray(b['centre']) - np.asarray(o['centre'])) > 0.05 for o in bowls):
                bowls.append(dict(b, top_z=top, height=top - table_z, rim_from_siblings=True))
    if bowl_top == 'median' and len(bowls) >= 3 and np.ptp([b['radius'] for b in bowls[:3]]) < 0.01:
        top = float(np.median([b['top_z'] for b in bowls[:3]]))
        bowls = [dict(b, measured_top_z=b['top_z'], top_z=top, height=top - table_z, rim_median=True) for b in bowls[:3]] + bowls[3:]
    if bottle_neck == 'min' and len(bottles) >= 3:
        neck = min(float(b['shape']['neck']) for b in bottles[:3])
        bottles = [dict(b, shape=dict(b['shape'], neck=neck, measured_neck=b['shape']['neck']), neck_min=True) for b in bottles[:3]] + bottles[3:]
    return dict(table_z=table_z, table=tinfo, bottles=bottles, bowls=bowls, rejected=rej)


def vase_target_model(target, margin=MODEL_RIM_MARGIN):
    return dict(target, top_z=float(target['top_z']) + margin, height=float(target['height']) + margin, model_rim_margin=margin)


SIL_JUMP_PX = 3.
SIL_DR = 0.008


def _silhouette_circle(cam, mask, top):
    cols = np.nonzero(mask.any(0))[0]
    if len(cols) < 6: return None
    vs = np.array([np.nonzero(mask[:, u])[0].min() for u in cols], float)
    k = int(np.argmin(vs)); lo = hi = k
    while lo > 0 and abs(vs[lo - 1] - vs[lo]) <= SIL_JUMP_PX and cols[lo] - cols[lo - 1] == 1: lo -= 1
    while hi < len(vs) - 1 and abs(vs[hi + 1] - vs[hi]) <= SIL_JUMP_PX and cols[hi + 1] - cols[hi] == 1: hi += 1
    cols, vs = cols[lo:hi + 1], vs[lo:hi + 1]
    if len(cols) < 6: return None
    o, d = P.pixel_rays(cam, cols.astype(float), vs - 0.5)
    t = (top - o[2]) / d[:, 2]; back = (o + t[:, None] * d)[:, :2]
    rc = P.ransac_circle(back, tol=0.003, rmin=0.012, rmax=0.09)
    return None if rc is None else (np.asarray(rc[0], float), float(rc[1]))


def vase_mouth_model(obs, sc):
    """sc = obsd_perception.locate_vase(obs) on model depth; returns sc with the vase centre replaced when the rule fires."""
    v = sc.get('vase')
    if not v: return sc
    rgb = obs['vision']['cam_head']['color']; depth = P.depth_of(obs, 'cam_head'); cam = nominal_cameras(obs['state'])['cam_head']
    tz = sc['table_z']; best = None
    for b in P.above_table_blobs(cam, depth, tz):
        m = P.measure_vessel(cam, depth, b, tz)
        if m and m.get('ok') and np.linalg.norm(np.asarray(m['centre']) - np.asarray(v['centre'])) < 1e-6: best = b; break
    if best is None: return sc
    Q = P.object_points(cam, depth, best, erode_px=1); Q = Q[Q[:, 2] > tz + 0.003]
    if len(Q) < 60: return sc
    cr = _silhouette_circle(cam, best, float(np.percentile(Q[:, 2], 98)))
    info = dict(sil_centre=None if cr is None else [round(float(x), 4) for x in cr[0]], sil_r=None if cr is None else round(cr[1], 4),
                depth_r=round(float(v['radius']), 4), used=False)
    if cr is not None and 0.020 <= cr[1] <= 0.045 and abs(cr[1] - float(v['radius'])) > SIL_DR:
        info['used'] = True; v = dict(v, centre=[float(cr[0][0]), float(cr[0][1])], depth_centre=v['centre'])
    return dict(sc, vase=dict(v, mouth_fix=info))


CUP_H = 0.0716
CUP_GUARD = 0.025


def cup_floor_model(cup, table_z, h0=CUP_H, guard=CUP_GUARD):
    h = float(cup['height'])
    if not (h0 - guard <= h < h0): return cup
    return dict(cup, height=h0, top_z=float(table_z) + h0, model_cup_floor=round(h0 - h, 4))
