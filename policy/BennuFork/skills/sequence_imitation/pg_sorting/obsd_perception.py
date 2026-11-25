import itertools
import math
import numpy as np
import cv2
from . import scene as S
from . import camera_geometry as CG

SIDE_Y = 0.0
TABLE_X = (-0.52, 0.52)
MIN_PTS = 25
FLOAT_MIN = 0.075
MAX_HEIGHT = 0.15
N_OBJECTS = 5
GRIPPER_CLEAR = 0.07


def head_camera(obs):
    cams = CG.nominal_cameras(obs['state'])
    return cams['cam_head']


def backproject(cam, depth, mask, erode_px=2):
    """World points for the mask's pixels (OpenCV pinhole, depth along camera +Z)."""
    m = mask.astype(np.uint8)
    if erode_px and m.sum() > 600: m = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    elif erode_px and m.sum() > 150: m = cv2.erode(m, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return np.zeros((0, 3))
    z = depth[ys, xs].astype(float); ok = np.isfinite(z) & (z > 0.05) & (z < 5.)
    xs, ys, z = xs[ok], ys[ok], z[ok]
    K = cam['K']; x = (xs - K[0, 2]) / K[0, 0] * z; y = (ys - K[1, 2]) / K[1, 1] * z
    pw = np.c_[x, y, z, np.ones_like(z)] @ cam['camera_to_world'].T
    return pw[:, :3]


def clean(pts):
    """Keep points above the table and drop statistical outliers (mixed edge pixels)."""
    pts = pts[pts[:, 2] > S.TABLE_Z + 0.003]
    if len(pts) < MIN_PTS: return pts
    med = np.median(pts, 0); mad = np.median(np.abs(pts - med), 0) * 1.4826 + 1e-3
    return pts[np.all(np.abs(pts - med) <= 4 * mad + 0.01, 1)]


def gripper_tcps(state):
    return [S.tcp_position(np.asarray(state[f'{a}_ee_pose'], float)) for a in ('left', 'right')]


def footprint_box(pts):
    xy = pts[:, :2]; c = xy.mean(0)
    if len(xy) >= 4:
        w, v = np.linalg.eigh(np.cov((xy - c).T)); a = v[:, 1]
    else:
        a = np.array([1., 0.])
    if a[0] < 0: a = -a
    b = np.array([-a[1], a[0]]); s = (xy - c) @ a; t = (xy - c) @ b
    s0, s1 = np.percentile(s, [3, 97]); t0, t1 = np.percentile(t, [3, 97])
    mid = c + 0.5 * (s0 + s1) * a + 0.5 * (t0 + t1) * b
    hs, ht = max(0.5 * (s1 - s0), 0.005), max(0.5 * (t1 - t0), 0.005)
    z0 = S.TABLE_Z; z1 = float(np.percentile(pts[:, 2], 98))
    yaw = math.atan2(a[1], a[0])
    q = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
    hz = max(0.5 * (z1 - z0), 0.004)
    centre = [float(mid[0]), float(mid[1]), z0 + hz]
    bbox = [[sx * hs, sy * ht, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    return dict(position=centre, quaternion_wxyz=q, bbox=bbox, yaw=yaw, half=[hs, ht, hz], height=z1 - z0)


def colour_hist(rgb, mask, bins=8):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV); px = hsv[mask.astype(bool)]
    h = np.histogram2d(px[:, 0], px[:, 1], bins=[bins, bins], range=[[0, 180], [0, 256]])[0]
    v = np.histogram(px[:, 2], bins=bins, range=(0, 256))[0]
    h = h / max(1, h.sum()); v = v / max(1, v.sum())
    return np.r_[h.ravel(), 0.5 * v]


def dedupe(cands, iou_max=0.5):
    """Largest-first (by cloud size); drop a candidate whose mask mostly coincides with a kept one (SAM2 parts/wholes, SAM3 duplicates)."""
    keep = []
    for c in sorted(cands, key=lambda c: -c['n']):
        if any((_mask_iou(c['mask'], k['mask']) > iou_max or _contained(c['mask'], k['mask']) > 0.8) and _same_place(c, k) for k in keep): continue
        keep.append(c)
    return keep


DEDUPE_WORLD = False


def _same_place(c, k, near=0.04):
    if not DEDUPE_WORLD: return True
    P_ = np.asarray(k['points'], float)[::4, :2]
    return float(np.min(np.linalg.norm(P_ - np.asarray(c['centroid'][:2]), axis=1))) < near


def _mask_iou(a, b):
    i = np.logical_and(a, b).sum(); u = np.logical_or(a, b).sum()
    return float(i) / max(1, u)


def _contained(a, b):
    return float(np.logical_and(a, b).sum()) / max(1, int(a.sum()))


def extrude_to_table(pts, step=0.004, max_extra=4000):
    """The head camera sees top faces and the camera-facing sides only."""
    if len(pts) == 0: return pts
    sub = pts[np.random.default_rng(0).permutation(len(pts))[:max(1, max_extra // 6)]]
    cols = []
    for p in sub:
        zs = np.arange(S.TABLE_Z + 0.002, p[2], step)
        if len(zs): cols.append(np.c_[np.full(len(zs), p[0]), np.full(len(zs), p[1]), zs])
    return np.vstack([pts] + cols) if cols else pts


def add_residuals(masks, min_res=120, max_child=0.85):
    ms = [np.asarray(m['mask'], bool) for m in masks]; areas = [int(m.sum()) for m in ms]; extra = []
    for i, M in enumerate(ms):
        if areas[i] < 2 * min_res or areas[i] > 6000: continue
        for j, K in enumerate(ms):
            if j == i or not (0.3 * areas[i] <= areas[j] <= max_child * areas[i]): continue
            if np.logical_and(M, K).sum() < 0.9 * areas[j]: continue
            R = M & ~K
            R = cv2.morphologyEx(R.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
            n, lab, st, _ = cv2.connectedComponentsWithStats(R.astype(np.uint8), 8)
            if n < 2: continue
            big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            if st[big, cv2.CC_STAT_AREA] < min_res: continue
            extra.append(dict(mask=lab == big, residual=True))
    return list(masks) + extra


def objects_from_masks(rgb, depth, cam, state, masks, min_area=60, max_area=6000, return_pool=False):
    """Every mask -> cleaned world cloud -> object candidate (centroid, box, colour, side). Robot, baskets and table are
    removed by geometry only. return_pool (model depth only): also return every candidate before dedupe."""
    masks = add_residuals(masks)
    tcps = gripper_tcps(state); out = []
    for m in masks:
        c = candidate(rgb, depth, cam, tcps, m['mask'], min_area, max_area)
        if c is not None: out.append(c)
    return (dedupe(out), out) if return_pool else dedupe(out)


def split_ours(ours, pool, n_objects=N_OBJECTS):
    ours = list(ours)
    while len(ours) < n_objects:
        best = None
        for k, K in enumerate(ours):
            inside = [c for c in pool if c is not K and _contained(c['mask'], K['mask']) > 0.8 and c['area'] < 0.85 * K['area']]
            for i in range(len(inside)):
                for j in range(i + 1, len(inside)):
                    a, b = inside[i], inside[j]
                    if _mask_iou(a['mask'], b['mask']) > 0.1: continue
                    cover = np.logical_or(a['mask'], b['mask']).sum() / max(1, K['area'])
                    gap = float(np.linalg.norm(a['centroid'][:2] - b['centroid'][:2]))
                    if cover >= 0.8 and gap >= 0.04 and (best is None or cover > best[0]): best = (cover, k, a, b)
        if best is None: break
        _, k, a, b = best
        for c in (a, b): c['side'] = 'ours'; c['split_union'] = True
        ours = ours[:k] + [a, b] + ours[k + 1:]
    return ours


def candidate(rgb, depth, cam, tcps, mask, min_area=60, max_area=6000):
    """One mask -> object candidate, or None when geometry says it is not an object."""
    mk = np.asarray(mask, bool); area = int(mk.sum())
    if area < min_area or area > max_area: return None
    pts = clean(backproject(cam, depth, mk))
    if len(pts) < MIN_PTS: return None
    c = pts.mean(0)
    if not (TABLE_X[0] <= c[0] <= TABLE_X[1]): return None
    top = float(np.percentile(pts[:, 2], 98))
    if top - S.TABLE_Z > MAX_HEIGHT: return None
    if float(np.percentile(pts[:, 2], 5)) - S.TABLE_Z > FLOAT_MIN: return None
    if any(np.linalg.norm(c[:2] - t[:2]) < GRIPPER_CLEAR and t[2] < S.TABLE_Z + 0.25 and top > t[2] - 0.03 for t in tcps): return None
    if min(np.linalg.norm(c[:2] - S.BASKET0_CENTRE), np.linalg.norm(c[:2] - S.BASKET1_CENTRE)) < 0.09 and (np.ptp(pts[:, 0]) > 0.12 or np.ptp(pts[:, 1]) > 0.12): return None
    box = footprint_box(pts)
    if max(box['half'][:2]) > 0.11: return None
    if c[1] < -0.40: return None
    pts = extrude_to_table(pts)
    return dict(mask=mk, area=area, points=pts, n=len(pts), centroid=c, box=box, side='demo' if c[1] > SIDE_Y else 'ours',
                hist=colour_hist(rgb, mk), height=box['height'], size=sorted([2 * box['half'][0], 2 * box['half'][1]]))


def split_mask(mask, cam=None, depth=None):
    ys, xs = np.nonzero(mask)
    if cam is not None and depth is not None:
        z = depth[ys, xs].astype(float); ok = np.isfinite(z) & (z > 0.05) & (z < 5.)
        ys, xs, z = ys[ok], xs[ok], z[ok]
        K = cam['K']; X = np.c_[(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z, np.ones_like(z)] @ cam['camera_to_world'].T
        X = X[:, :2] - X[:, :2].mean(0)
    else:
        X = np.c_[xs, ys].astype(float); X -= X.mean(0)
    a = np.linalg.eigh(np.cov(X.T))[1][:, 1]; s = X @ a
    c0, c1 = X[s <= np.median(s)].mean(0), X[s > np.median(s)].mean(0)
    for _ in range(20):
        lab = np.linalg.norm(X - c1, axis=1) < np.linalg.norm(X - c0, axis=1)
        if lab.all() or not lab.any(): break
        n0, n1 = X[~lab].mean(0), X[lab].mean(0)
        if np.linalg.norm(n0 - c0) + np.linalg.norm(n1 - c1) < 1e-4: break
        c0, c1 = n0, n1
    out = []
    for side in (~lab, lab):
        m = np.zeros_like(mask, bool); m[ys[side], xs[side]] = True
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        out.append(m)
    return out


def merge_fragments(rgb, depth, cam, state, ours, touch=0.012):
    tcps = gripper_tcps(state); ours = list(ours)
    while len(ours) > N_OBJECTS:
        best = None
        for a, b in itertools.combinations(range(len(ours)), 2):
            A = ours[a]['points'][::4, :2]; B = ours[b]['points'][::4, :2]
            if np.linalg.norm(ours[a]['centroid'][:2] - ours[b]['centroid'][:2]) > 0.15: continue
            g = float(np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min())
            if g < touch and (best is None or g < best[0]): best = (g, a, b)
        if best is None: break
        _, a, b = best
        m = candidate(rgb, depth, cam, tcps, ours[a]['mask'] | ours[b]['mask'])
        if m is None: break
        m['side'] = 'ours'; m['merged'] = True
        ours = [c for k, c in enumerate(ours) if k not in (a, b)] + [m]
    return ours


def _touch_gap(a, b):
    A = a['points'][::4, :2]; B = b['points'][::4, :2]
    if np.linalg.norm(a['centroid'][:2] - b['centroid'][:2]) > 0.15: return 9.
    return float(np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min())


def _unions_in(K, pool):
    inside = [c for c in pool if c is not K and _contained(c['mask'], K['mask']) > 0.8 and c['area'] < 0.85 * K['area']]
    out = []
    for i in range(len(inside)):
        for j in range(i + 1, len(inside)):
            a, b = inside[i], inside[j]
            if _mask_iou(a['mask'], b['mask']) > 0.1: continue
            if np.logical_or(a['mask'], b['mask']).sum() < 0.8 * K['area']: continue
            if np.linalg.norm(a['centroid'][:2] - b['centroid'][:2]) < 0.04: continue
            out.append((a, b))
    return out


def repair_pairing(rgb, depth, cam, state, demo, ours, pool, touch=0.012, rounds=3):
    """Frame 0, both sides: while fewer than five demo<->ours pairs exist, try local fixes; keep them only if the pair count finally grows (otherwise everything is rolled back)."""
    tcps = gripper_tcps(state); demo0, ours0 = list(demo), list(ours); log = []
    n_start = len(pair_objects(demo, ours)); neutral_used = False
    for _ in range(rounds):
        pairs = pair_objects(demo, ours); n_now = len(pairs)
        if n_now >= N_OBJECTS: break
        free = {'demo': {i for i in range(len(demo)) if i not in pairs}, 'ours': {j for j in range(len(ours)) if j not in pairs.values()}}
        best = None; neutral = None
        for side in ('demo', 'ours'):
            arr = demo if side == 'demo' else ours
            for a, b in itertools.combinations(range(len(arr)), 2):
                if a not in free[side] and b not in free[side]: continue
                if _touch_gap(arr[a], arr[b]) >= touch: continue
                m = candidate(rgb, depth, cam, tcps, arr[a]['mask'] | arr[b]['mask'])
                if m is None: continue
                m['side'] = side; m['merged'] = True
                new = [c for k, c in enumerate(arr) if k not in (a, b)] + [m]
                d2, o2 = (new, ours) if side == 'demo' else (demo, new)
                n = len(pair_objects(d2, o2)); move = (n, d2, o2, f'merge {side} {a},{b}')
                if n > n_now and (best is None or n > best[0]): best = move
                elif n == n_now and neutral is None: neutral = (n, d2, o2, f'merge {side} {a},{b} (neutral)')
            if len(arr) >= N_OBJECTS: continue
            for k, K in enumerate(arr):
                for a, b in _unions_in(K, pool):
                    new = arr[:k] + [dict(a, side=side, split_union=True), dict(b, side=side, split_union=True)] + arr[k + 1:]
                    d2, o2 = (new, ours) if side == 'demo' else (demo, new)
                    n = len(pair_objects(d2, o2))
                    if n > n_now and (best is None or n > best[0]): best = (n, d2, o2, f'split {side} {k}')
        if best is None and neutral is not None and not neutral_used: best = neutral; neutral_used = True
        if best is None: break
        _, demo, ours, what = best; log.append(what)
    if len(pair_objects(demo, ours)) <= n_start: return demo0, ours0, []
    return demo, ours, log

def _foot(c): return c['size'][0] * c['size'][1]


def repair_unions(rgb, depth, cam, state, demo, ours, long_ratio=1.6, area_ratio=2.0):
    pairs = pair_objects(demo, ours)
    if len(pairs) >= len(ours) or len(demo) >= len(ours) or len(ours) > N_OBJECTS: return demo, pairs
    tcps = gripper_tcps(state)
    for i, j in sorted(pairs.items(), key=lambda kv: -_foot(demo[kv[0]]) / _foot(ours[kv[1]])):
        d = demo[i]
        taller = d['height'] > 1.3 * ours[j]['height'] + 0.004
        if d['size'][1] < long_ratio * ours[j]['size'][1] and _foot(d) < area_ratio * _foot(ours[j]) and not taller: continue
        halves = [candidate(rgb, depth, cam, tcps, m) for m in split_mask(d['mask'], cam, depth)]
        if any(h is None for h in halves): continue
        for h in halves: h['side'] = 'demo'; h['split'] = True
        new = demo[:i] + halves + demo[i + 1:]
        p2 = pair_objects(new, ours)
        if len(p2) > len(pairs) and i in p2 and i + 1 in p2:
            return new, p2
    return demo, pairs


def in_basket(c, which):
    centre = S.BASKET0_CENTRE if which == 0 else S.BASKET1_CENTRE
    return abs(c[0] - centre[0]) < 0.10 and abs(c[1] - centre[1]) < 0.15


PAIR_HEIGHT_WEIGHT = 0.5


def set_height_weight(w):
    global PAIR_HEIGHT_WEIGHT
    PAIR_HEIGHT_WEIGHT = float(w)


def pair_cost(a, b, height_weight=0.5):
    """Appearance + size disagreement between a demo-side and an our-side object (same asset instance, any yaw)."""
    hd = 0.5 * float(np.abs(a['hist'] - b['hist']).sum())
    dh = abs(a['height'] - b['height']) / max(0.02, max(a['height'], b['height']))
    ds = sum(abs(x - y) for x, y in zip(a['size'], b['size'])) / max(0.03, sum(a['size']))
    return hd + height_weight * dh + 0.5 * ds


def pair_objects(demo, ours, skip=1.15):
    """Minimum-cost one-to-one pairing of demo-side to our-side objects (exact search, at most ~6 per side)."""
    if not demo or not ours: return {}
    C = np.array([[pair_cost(d, o, PAIR_HEIGHT_WEIGHT) for o in ours] for d in demo])
    best = [None, None]
    def rec(i, used, total, pick):
        if best[0] is not None and total >= best[0]: return
        if i == len(demo):
            best[0] = total; best[1] = dict(pick); return
        for j in np.argsort(C[i]):
            if j in used or C[i, j] >= skip: continue
            pick[i] = int(j); rec(i + 1, used | {int(j)}, total + C[i, j], pick); del pick[i]
        rec(i + 1, used, total + skip, pick)
    rec(0, frozenset(), 0., {})
    return best[1] or {}


def split_sides(cands, band=0.07):
    """Demo side (y > 0) vs our side (y < 0) at frame 0."""
    demo = [c for c in cands if c['centroid'][1] > band]; ours = [c for c in cands if c['centroid'][1] < -band]
    mid = sorted([c for c in cands if abs(c['centroid'][1]) <= band], key=lambda c: -c['centroid'][1])
    for c in mid:
        free_ours = [o for o in ours if not any(pair_cost(d, o) < 1.15 for d in demo)]
        free_demo = [d for d in demo if not any(pair_cost(d, o) < 1.15 for o in ours)]
        to_demo = min([pair_cost(c, o) for o in free_ours] + [9.])
        to_ours = min([pair_cost(d, c) for d in free_demo] + [9.])
        if to_demo < to_ours or (to_demo == to_ours and c['centroid'][1] > 0): demo.append(c)
        else: ours.append(c)
    for c in demo: c['side'] = 'demo'
    for c in ours: c['side'] = 'ours'
    return demo, ours


def is_fragment(cand, est, ratio=0.6, near=0.05):
    """A candidate much shorter (longest of footprint and height) than the estimate and close to it: a partly hidden view."""
    a = max(cand['size'] + [cand['height']]); b = max(list(est['size']) + [est['height']])
    return a < ratio * b and float(np.linalg.norm(np.asarray(cand['box']['position'][:2]) - np.asarray(est['position'][:2]))) < near


def estimate(cand, label):
    b = cand['box']
    return dict(position=list(b['position']), quaternion_wxyz=list(b['quaternion_wxyz']), bbox=b['bbox'], points=cand['points'],
                label=label, hist=cand['hist'], height=cand['height'], size=cand['size'])


def match_to_estimates(cands, estimates, max_move=0.15, still=None, miss=0.6, tumbled=(), claim=0.05):
    """Re-identify our-side objects in a new frame: one-to-one by appearance + size, gated by plausible movement; any label may stay unmatched (cost `miss`, e.g."""
    labels = [l for l, e in estimates.items() if e is not None]
    if not labels or not cands: return {}
    others = {l: np.asarray(estimates[l]['position'][:2], float) for l in labels}
    cost = {}
    for l in labels:
        e = estimates[l]; lim = (still or {}).get(l, max_move)
        ref = dict(hist=e['hist'], height=e['height'], size=e['size'])
        for j, c in enumerate(cands):
            move = float(np.linalg.norm(np.asarray(c['box']['position'][:2]) - np.asarray(e['position'][:2])))
            if move > lim: continue
            if l in tumbled:
                xy = np.asarray(c['box']['position'][:2], float)
                if any(np.linalg.norm(xy - v) < claim for k, v in others.items() if k != l): continue
                size = sorted(c['size'] + [c['height']]); rsize = sorted(e['size'] + [e['height']])
                if size[-1] < 0.6 * rsize[-1]:
                    cost[l, j] = pair_cost(ref, c) + 0.5 * move; continue
                ds = sum(abs(x - y) for x, y in zip(size, rsize)) / max(0.03, sum(rsize))
                cost[l, j] = min(0.5 * ds + 1.0 * move, pair_cost(ref, c) + 0.5 * move)
            else:
                cost[l, j] = pair_cost(ref, c) + 0.5 * move
    best = [None, None]
    def rec(i, used, total, pick):
        if best[0] is not None and total >= best[0]: return
        if i == len(labels):
            best[0] = total; best[1] = dict(pick); return
        l = labels[i]
        for j in sorted((j for j in range(len(cands)) if (l, j) in cost and j not in used), key=lambda j: cost[l, j]):
            pick[l] = j; rec(i + 1, used | {j}, total + cost[l, j], pick); del pick[l]
        rec(i + 1, used, total + miss, pick)
    rec(0, frozenset(), 0., {})
    return {l: cands[j] for l, j in (best[1] or {}).items()}
