"""stack_bowls (branch r0A_r6, strategy A): nest the three observed bowls into one stack."""
from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy import ndimage

from agraph import grasp_verify
from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult
from agraph.vendor.perception_geometry import backproject
from agraph.vendor.robot_io import IKFailure

TASK_ID = 'stack_bowls'
DEFAULT_CART_STEP = {}

DEFAULTS = dict(
    table_z_fallback=0.765, workspace_x=[-0.62, 0.62], workspace_y=[-0.36, 0.22], stride=2,
    obj_min_above_table=0.010, obj_max_above_table=0.11, hand_exclusion_radius=0.03, grid=0.005, min_points=120,
    bowl_diam=[0.06, 0.32], expected_bowls=3, rim_band=0.012,
    grasp_depth=0.026, rim_inset=0.007, pregrasp_grip=1.0, tcp_min_above_table=0.022, pre_height=0.08, lift_height=0.06,
    place_clearance=0.012, travel_margin=0.05, retreat_height=0.06,
    close_settle=10, open_settle=8, angle_offsets=[0, 35, -35, 70, -70, 110, -110, 180],
    leans=[25, 35, 0], plan_deadline_s=60.0, max_moves=6, min_actions_for_move=90,
    stack_merge_radius=0.06, abort_on_no_contact=True, max_reach_xy=0.68,
    held_check=True, held_max_correction=0.08, held_min_points=60, held_radius_tol=0.10,
    lift_tilt_check=True, max_held_tilt=38.0, tilt_min_points=150, tilt_min_radius_frac=0.5,
    split_footprint_ratio=1.35, split_disk_scale=0.9, split_min_cover=0.72, rim_profile_bins=16,
    rim_profile_tol=0.008, base_sum_weight=0.25,
    carry_cart_step=0.015, settle_before_check=4, relay=True, relay_fractions=[0.5, 0.35, 0.65],
    relay_side_offsets=[0.0, 0.08, -0.08], relay_clear=0.03, relay_deadline_s=40.0,
    relay_workspace_x=[-0.40, 0.40], relay_workspace_y=[-0.30, 0.10],
    wrist_verify=True,
    bowl_filter=True, like_r=[0.045, 0.10], like_h=[0.035, 0.105], like_elong=1.45, like_conc=0.025,
    like_inner_frac=0.45, like_hollow_n=15, like_later_r=[0.75, 1.3], like_later_elong=1.7, like_later_h=0.025,
    clutter_dilate=2, clutter_keep_r=1.15, clutter_far_r=1.5, clutter_min_comps=2,
    same_r=0.008, same_h=0.012, ring_band=0.012, ring_tol=0.012, ring_bins=24, ring_cover=0.55, ring_min_fp=1.2, tall_bowl_h=0.07, tall_obj_max=0.14,
    recover=False, recover_min_remaining=150, recover_max_recounts=3, recover_max_unstacks=2,
    recover_unstack_min_remaining=230, recover_extra_moves=4, recount_sam3=True, recount_min_score=0.4,
    recount_phrases=['bowl'], recount_r=[0.7, 1.35], recount_min_h=0.02, recount_far=1.25, recount_min_points=30,
    unstack_dist=[2.3, 2.9], unstack_angles=12, unstack_deadline_s=40.0, unstack_grasp_depth=0.018, recover_wait=6, lean_min_off=0.6,
    fail_near=False, fail_near_r=0.045,
    place_deep=False, place_deep_max=0.04, place_tip_margin=0.012, place_tip_below=0.013,
)


def P(ctx):
    p = dict(DEFAULTS)
    p.update(ctx.params.get('bowls', {}))
    return p


def _plain(v):
    return np.asarray(v).tolist() if isinstance(v, (np.ndarray, np.generic)) else str(v)


def _circle_fit(xy):
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack((x, y, np.ones_like(x)))
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0))
    return np.array([cx, cy]), r


def _table_z(pts, p):
    z = pts[(pts[:, 2] > 0.68) & (pts[:, 2] < 0.84), 2]
    if len(z) < 500:
        return float(p['table_z_fallback']), 'fallback'
    hist, edges = np.histogram(z, bins=np.arange(0.68, 0.84, 0.002))
    k = int(np.argmax(hist))
    peak = z[(z >= edges[k] - 0.002) & (z <= edges[k + 1] + 0.002)]
    return float(np.median(peak)), 'depth_histogram'


def _components(obj, p):
    g = float(p['grid'])
    lo = obj[:, :2].min(axis=0) - 3 * g
    ij = np.floor((obj[:, :2] - lo) / g).astype(int) + 0
    shape = ij.max(axis=0) + 4
    occ = np.zeros(shape, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_closing(occ, iterations=2)
    occ = ndimage.binary_fill_holes(occ)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    point_lab = lab[ij[:, 0], ij[:, 1]]
    return [obj[point_lab == k] for k in range(1, n + 1)]


def _describe(cloud, table_z, p, center=None, r_ref=None):
    top = float(np.quantile(cloud[:, 2], 0.98))
    ring = cloud[cloud[:, 2] > top - float(p['rim_band'])]
    bbox_c = (cloud[:, :2].min(axis=0) + cloud[:, :2].max(axis=0)) / 2
    half = float(np.mean(np.ptp(cloud[:, :2], axis=0))) / 2
    method = 'rim_circle'
    c, r = None, None
    if len(ring) >= 20:
        c, r = _circle_fit(ring[:, :2])
    if c is None or not (0.025 < r < 0.17) or np.linalg.norm(c - bbox_c) > 0.03:
        c, r, method = bbox_c, half, 'bbox'
    if center is not None and np.linalg.norm(np.asarray(center) - c) > 0.015:
        c, method = np.asarray(center, float), 'disk_split'
        if r_ref:
            r = float(r_ref)
    ev = np.linalg.eigvalsh(np.cov(cloud[:, :2].T))
    return dict(center=[float(c[0]), float(c[1])], radius=float(r), top_z=top, height=top - table_z,
                points=int(len(cloud)), footprint=float(2 * half),
                elongation=float(math.sqrt(ev[-1] / max(ev[0], 1e-9))), method=method,
                rim_profile=_rim_profile(cloud, c, r, top, p))


def _rim_profile(cloud, c, r, top, p):
    nb = int(p['rim_profile_bins'])
    d = cloud[:, :2] - np.asarray(c)
    rad = np.hypot(d[:, 0], d[:, 1])
    sel = (rad > 0.5 * r) & (rad < 1.25 * r)
    ang = np.arctan2(d[sel, 1], d[sel, 0])
    k = np.floor((ang + math.pi) / (2 * math.pi) * nb).astype(int) % nb
    z = cloud[sel, 2]
    out = []
    for i in range(nb):
        zi = z[k == i]
        out.append(round(float(np.quantile(zi, 0.98)), 4) if len(zi) >= 8 else None)
    return out


def _rim_z(bowl, u, p):
    """Rim height on the side u. A tilted bowl has a sinusoidal rim profile: fit z = a + b cos + c sin
    over the azimuth bins; use the fit at u only when the tilt amplitude exceeds the tolerance and the
    fit is good (an occlusion notch is not sinusoidal -> keep the global top)."""
    prof = bowl.get('rim_profile')
    top = bowl['top_z']
    if not prof:
        return top
    nb = len(prof)
    th = np.array([-math.pi + (i + 0.5) * 2 * math.pi / nb for i in range(nb) if prof[i] is not None])
    z = np.array([v for v in prof if v is not None], float)
    if len(z) < nb * 0.6:
        return top
    A = np.column_stack((np.ones_like(th), np.cos(th), np.sin(th)))
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    amp = float(np.hypot(coef[1], coef[2]))
    rms = float(np.sqrt(np.mean((A @ coef - z) ** 2)))
    if amp < float(p['rim_profile_tol']) or rms > 0.006:
        return top
    a = math.atan2(u[1], u[0])
    return float(min(coef[0] + coef[1] * math.cos(a) + coef[2] * math.sin(a), top))


def _split_disks(cloud, r, p, max_k=3):
    """Greedy disk matching on the filled xy occupancy of one component: centres of bowl-size disks."""
    g = float(p['grid'])
    lo = cloud[:, :2].min(axis=0) - 3 * g
    ij = np.floor((cloud[:, :2] - lo) / g).astype(int)
    occ = np.zeros(ij.max(axis=0) + 4, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=2)).astype(float)
    rk = max(2, int(round(float(p['split_disk_scale']) * r / g)))
    yy, xx = np.mgrid[-rk:rk + 1, -rk:rk + 1]
    disk = (xx * xx + yy * yy <= rk * rk).astype(float)
    centers = []
    for _ in range(max_k):
        cover = ndimage.convolve(occ, disk, mode='constant') / disk.sum()
        k = np.unravel_index(int(np.argmax(cover)), cover.shape)
        if cover[k] < float(p['split_min_cover']):
            break
        centers.append(lo + (np.array(k) + 0.5) * g)
        ii, jj = np.mgrid[0:occ.shape[0], 0:occ.shape[1]]
        occ[(ii - k[0]) ** 2 + (jj - k[1]) ** 2 <= (r / g) ** 2] = 0
    return centers


def _split2(cloud):
    xy = cloud[:, :2]
    _, vec = np.linalg.eigh(np.cov(xy.T))
    s = (xy - xy.mean(axis=0)) @ vec[:, -1]
    a, b = np.quantile(s, 0.25), np.quantile(s, 0.75)
    lab = np.abs(s - a) < np.abs(s - b)
    for _ in range(20):
        lab = np.abs(s - a) < np.abs(s - b)
        a2, b2 = s[lab].mean(), s[~lab].mean()
        if abs(a2 - a) + abs(b2 - b) < 1e-5:
            break
        a, b = a2, b2
    return [cloud[lab], cloud[~lab]]


def _concavity(cloud, d, p):
    """(top - median z of the points inside like_inner_frac x radius, number of such points)."""
    rad = np.linalg.norm(cloud[:, :2] - np.asarray(d['center']), axis=1)
    inner = cloud[rad < float(p['like_inner_frac']) * d['radius'], 2]
    return (float(d['top_z'] - np.median(inner)) if len(inner) else 0.0), int(len(inner))


def _hollow(cloud, d, p):
    conc, n = _concavity(cloud, d, p)
    return n < int(p['like_hollow_n']) or conc >= float(p['like_conc'])


def _bowl_like(cloud, d, p):
    """First survey: a single bowl seen from the head camera = round rim (circle fit), bowl-size radius and
    height, open (hollow or low) interior. Clutter (blocks, cups, boxes, plates, tools) fails one of these."""
    return (d['method'] == 'rim_circle' and p['like_r'][0] <= d['radius'] <= p['like_r'][1]
            and p['like_h'][0] <= d['height'] <= p['like_h'][1] and d['elongation'] <= float(p['like_elong'])
            and _hollow(cloud, d, p))


def _pick_triple(comps, tz, p, k):
    """The target bowls are identical: the largest cluster of bowl-like components with the same rim radius and
    height (at most k, most similar first). Returns (indices, r_ref, h_ref); (set(), None, None) if none."""
    cand = []
    for i, c in enumerate(comps):
        d = _describe(c, tz, p)
        if _bowl_like(c, d, p):
            cand.append((i, d['radius'], d['height']))
    like = [x[0] for x in cand]
    best = []
    for _, rs, hs in cand:
        cl = [x for x in cand if abs(x[1] - rs) <= float(p['same_r']) and abs(x[2] - hs) <= float(p['same_h'])]
        cl = sorted(cl, key=lambda x: abs(x[1] - rs) + 0.5 * abs(x[2] - hs))[:k]
        if len(cl) > len(best):
            best = cl
    if not best:
        return set(), None, None, like
    return ({x[0] for x in best}, float(np.median([x[1] for x in best])), float(np.median([x[2] for x in best])),
            like)


def _clutter_scene(comps, like, r_ref, p):
    cs = [np.mean(comps[i][:, :2], axis=0) for i in like]
    n = 0
    for i, c in enumerate(comps):
        if i in like:
            continue
        m = np.mean(c[:, :2], axis=0)
        if all(np.linalg.norm(m - q) > float(p['clutter_far_r']) * r_ref for q in cs):
            n += 1
    return n >= int(p['clutter_min_comps']) and len(comps) >= int(p['expected_bowls']) + int(p['clutter_min_comps'])


def _ring_search(cloud, tz, r_ref, h_ref, p, max_k):
    """Bowls merged with touching clutter: circle Hough of rim-height points (rim radius known from the clean
    bowls). A peak is a bowl when the rim covers most azimuths at that radius and its inside is hollow."""
    g = float(p['grid'])
    band = cloud[np.abs(cloud[:, 2] - (tz + h_ref)) < float(p['ring_band'])]
    if len(band) < 30:
        return []
    lo = band[:, :2].min(axis=0) - r_ref - 4 * g
    ij = np.floor((band[:, :2] - lo) / g).astype(int)
    shape = ij.max(axis=0) + int(r_ref / g) + 6
    occ = np.zeros(shape, float)
    occ[ij[:, 0], ij[:, 1]] = 1.0
    rk = int(round(r_ref / g)) + 2
    yy, xx = np.mgrid[-rk:rk + 1, -rk:rk + 1]
    rr = np.hypot(xx, yy) * g
    ring = (np.abs(rr - r_ref) <= 1.5 * g).astype(float)
    acc = ndimage.convolve(occ, ring, mode='constant')
    out, nb = [], int(p['ring_bins'])
    for _ in range(max_k):
        k = np.unravel_index(int(np.argmax(acc)), acc.shape)
        if acc[k] <= 0:
            break
        c = lo + (np.array(k) + 0.5) * g
        ii, jj = np.mgrid[0:acc.shape[0], 0:acc.shape[1]]
        acc[(ii - k[0]) ** 2 + (jj - k[1]) ** 2 <= (1.6 * r_ref / g) ** 2] = 0
        d = band[:, :2] - c
        rad = np.hypot(d[:, 0], d[:, 1])
        on = np.abs(rad - r_ref) < float(p['ring_tol'])
        if on.sum() < 10:
            continue
        az = np.floor((np.arctan2(d[on, 1], d[on, 0]) + math.pi) / (2 * math.pi) * nb).astype(int) % nb
        cover = len(set(az.tolist())) / nb
        part = cloud[np.linalg.norm(cloud[:, :2] - c, axis=1) < 1.1 * r_ref]
        inner = part[np.linalg.norm(part[:, :2] - c, axis=1) < float(p['like_inner_frac']) * r_ref, 2]
        hollow = len(inner) < int(p['like_hollow_n']) or (tz + h_ref - np.median(inner)) >= float(p['like_conc'])
        if cover >= float(p['ring_cover']) and hollow:
            out.append((c, part, round(cover, 2)))
    return out


def _part_like(part, d, tz, p):
    return p['like_h'][0] <= d['height'] <= 0.18 and _hollow(part, d, p)


def _later_like(cloud, d, r_ref, p):
    """Later surveys with clutter around: a bowl or a stack has about the reference radius, is round-ish
    and not flat. Fallen/tilted bowls stay acceptable (no hollow test)."""
    lo, hi = p['like_later_r']
    return (r_ref is None or lo * r_ref <= d['radius'] <= hi * r_ref) and \
        d['elongation'] <= float(p['like_later_elong']) and d['height'] >= float(p['like_later_h'])


def _clutter_cells(comps, rejected, bowls, r_ref, p):
    """World-grid xy cells of everything that is not a target bowl on the first survey (dilated), minus the
    disks around the target bowls; later surveys drop object points in these cells."""
    g = float(p['grid'])
    cells = set()
    keep = [np.asarray(b['center']) for b in bowls]
    rk = float(p['clutter_keep_r']) * (r_ref or 0.07)
    dil = int(p['clutter_dilate'])
    far = sorted({d['comp'] for d in rejected if 'comp' in d and all(
        np.linalg.norm(np.asarray(d['center']) - k) > float(p['clutter_far_r']) * (r_ref or 0.07) for k in keep)})
    if len(far) < int(p['clutter_min_comps']):
        return set()
    for i in sorted({d['comp'] for d in rejected if 'comp' in d}):
        for q in comps[i][:, :2]:
            if any(np.linalg.norm(q - b) < rk for b in keep):
                continue
            ij = np.floor(q / g).astype(int)
            for di in range(-dil, dil + 1):
                for dj in range(-dil, dil + 1):
                    cells.add((int(ij[0]) + di, int(ij[1]) + dj))
    return cells


def _on_clutter(ctx, xy, r, p):
    cells = ctx.facts.get('clutter_cells')
    if not cells:
        return False
    g = float(p['grid'])
    n = int(math.ceil(r / g))
    c0 = np.floor(np.asarray(xy) / g).astype(int)
    return any((int(c0[0]) + i, int(c0[1]) + j) in cells for i in range(-n, n + 1) for j in range(-n, n + 1)
               if (i * g) ** 2 + (j * g) ** 2 <= r * r)


def _drop_clutter(ctx, obj, cells, p):
    g = float(p['grid'])
    ij = np.floor(obj[:, :2] / g).astype(int)
    hit = np.array([(int(a), int(b)) in cells for a, b in ij], bool)
    keep = [np.asarray(b['center']) for b in ctx.facts.get('bowls0', [])]
    if ctx.facts.get('base_xy') is not None:
        keep.append(np.asarray(ctx.facts['base_xy']))
    rk = float(p['clutter_keep_r']) * float(ctx.facts.get('bowl_r') or 0.07)
    for b in keep:
        hit &= np.linalg.norm(obj[:, :2] - b, axis=1) >= rk
    return obj[~hit]


def sense(ctx, stage, expected=None):
    """Fresh head frame -> bowl list. Returns (bowls, info)."""
    p = P(ctx)
    t0 = time.monotonic()
    f = ctx.perception._new_frame(stage)
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    pts = backproject(f['depth'], K, T, None, stride=int(p['stride']))
    wx, wy = p['workspace_x'], p['workspace_y']
    pts = pts[(pts[:, 0] > wx[0]) & (pts[:, 0] < wx[1]) & (pts[:, 1] > wy[0]) & (pts[:, 1] < wy[1])
              & (pts[:, 2] > 0.6) & (pts[:, 2] < 1.2)]
    tz, tz_src = _table_z(pts, p)
    zmax = p['obj_max_above_table']
    if p['bowl_filter'] and ctx.facts.get('bowl_h', 0.0) > float(p['tall_bowl_h']):
        zmax = max(zmax, float(p['tall_obj_max']))
    obj = pts[(pts[:, 2] > tz + p['obj_min_above_table']) & (pts[:, 2] < tz + zmax)]
    n_before = len(obj)
    obj = ctx.perception.exclude(obj, radius=float(p['hand_exclusion_radius'])) if len(obj) else obj
    clutter = ctx.facts.get('clutter_cells') if p['bowl_filter'] else None
    if clutter and len(obj):
        obj = _drop_clutter(ctx, obj, clutter, p)
    comps = _components(obj, p) if len(obj) else []
    comps = [c for c in comps if len(c) >= int(p['min_points'])]
    dmin, dmax = p['bowl_diam']
    bowls, rejected = [], []
    r_ref = ctx.facts.get('bowl_r')
    picked, first, h_pick = None, r_ref is None, None
    if p['bowl_filter'] and first and comps:
        picked, r_pick, h_pick, like = _pick_triple(comps, tz, p, int(expected or p['expected_bowls']))
        if r_pick is not None and _clutter_scene(comps, like, r_pick, p):
            r_ref = r_pick
        else:
            picked, h_pick = None, None
    filt = bool(p['bowl_filter'] and ((first and r_ref is not None) or clutter))
    picked = picked or set()
    if r_ref is None:
        singles = [_describe(c, tz, p) for c in comps]
        rr = [d['radius'] for d in singles if d['method'] == 'rim_circle' and dmin <= d['footprint'] <= 0.2]
        r_ref = float(np.median(rr)) if rr else None
    for i, c in enumerate(comps):
        d = _describe(c, tz, p)
        if i in picked:
            bowls.append(d)
            continue
        if filt and first:
            need = int(expected or p['expected_bowls']) - len(picked) - sum(1 for b in bowls if b.get('ring'))
            if need > 0 and h_pick is not None and d['footprint'] > float(p['ring_min_fp']) * 2 * r_ref:
                for cc, part, cover in _ring_search(c, tz, r_ref, h_pick, p, need):
                    dd = _describe(part, tz, p, center=cc, r_ref=r_ref)
                    dd.update(ring=cover, method='ring_hough')
                    bowls.append(dd)
            d['comp'] = i
            rejected.append(d)
            continue
        if r_ref and d['footprint'] > float(p['split_footprint_ratio']) * 2 * r_ref:
            centers = _split_disks(c, r_ref, p)
            if len(centers) >= 2:
                cs = np.asarray(centers)
                lab = np.argmin(np.linalg.norm(c[:, None, :2] - cs[None], axis=2), axis=1)
                for k, cc in enumerate(cs):
                    part = c[lab == k]
                    if len(part) >= int(p['min_points']):
                        dd = _describe(part, tz, p, center=cc, r_ref=r_ref)
                        dd['split'] = 'disk'
                        if filt and not _part_like(part, dd, tz, p):
                            dd['comp'] = i
                            rejected.append(dd)
                            continue
                        bowls.append(dd)
                continue
        if expected and not filt and d['footprint'] > dmax * 0.6 and d['elongation'] > 1.45 \
                and len(comps) < expected:
            for part in _split2(c):
                if len(part) >= int(p['min_points']):
                    dd = _describe(part, tz, p)
                    dd['split'] = True
                    bowls.append(dd)
            continue
        ok = dmin <= d['footprint'] <= dmax * 1.6 and 0.015 < d['height'] < 0.18
        if ok and filt:
            ok = _later_like(c, d, r_ref, p)
        if ok:
            bowls.append(d)
        else:
            d['comp'] = i
            rejected.append(d)
    if filt and first:
        ctx.facts['clutter_cells'] = _clutter_cells(comps, rejected, bowls, r_ref, p)
    info = dict(frame=f['frame'], table_z=tz, table_src=tz_src, object_points=int(n_before), r_ref=r_ref,
                kept_points=int(len(obj)), components=len(comps), rejected=rejected, picked=sorted(picked),
                clutter_cells=len(ctx.facts.get('clutter_cells') or ()),
                elapsed_s=round(time.monotonic() - t0, 3))
    (f['directory'] / f'bowls_{stage}.json').write_text(json.dumps(dict(bowls=bowls, **info), indent=1,
                                                                  default=_plain))
    ctx.log('bowl_sense', stage=stage, n=len(bowls), bowls=bowls,
            **{k: v for k, v in info.items() if k != 'rejected'}, n_rejected=len(rejected))
    return bowls, info


def sense_semantic(ctx, stage):
    p = P(ctx)
    rows = ctx.perception.ground_all('bowl (each separate bowl or bowl stack on the table)', stage)
    tz = ctx.facts.get('table_z', p['table_z_fallback'])
    bowls = []
    for r in rows:
        cloud = np.asarray(r.cloud, float)
        cloud = cloud[cloud[:, 2] > tz + p['obj_min_above_table']]
        if len(cloud) >= 30:
            d = _describe(cloud, tz, p)
            d['method'] += '+semantic'
            bowls.append(d)
    ctx.log('bowl_sense_semantic', stage=stage, n=len(bowls), bowls=bowls)
    return bowls


def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def _frame(u, lean_deg, sign):
    """x = approach (down, wrist leaning outward by lean), y = closing axis ~ radial u, z = x cross y."""
    t = math.radians(lean_deg)
    u3 = np.array([u[0], u[1], 0.0])
    zz = np.array([0.0, 0.0, 1.0])
    x = -math.sin(t) * u3 - math.cos(t) * zz
    y = sign * (math.cos(t) * u3 - math.sin(t) * zz)
    return np.column_stack((x, y, np.cross(x, y)))


def _T(R, xyz):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(xyz, float)
    return T


def _poses(bowl, base, u, R, tz, p):
    rho = bowl['radius'] - p['rim_inset']
    c = np.asarray(bowl['center'])
    gz = max(_rim_z(bowl, u, p) - float(bowl.get('grasp_depth', p['grasp_depth'])), tz + p['tcp_min_above_table'])
    G = np.array([c[0] + rho * u[0], c[1] + rho * u[1], gz])
    bottom_offset = gz - float(bowl.get('bottom_z', tz))
    bc = np.asarray(base['center'])
    pz = base['top_z'] + p['place_clearance'] + bottom_offset
    if p['place_deep'] and not base.get('relay') and float(base.get('height') or 0.0) > 0.02:
        pz = min(pz, max(pz - p['place_deep_max'], base['top_z'] + p['place_tip_margin'] + p['place_tip_below']))
    Pp = np.array([bc[0] + rho * u[0], bc[1] + rho * u[1], pz])
    travel = max(gz + p['lift_height'], base['top_z'] + p['travel_margin'] + bottom_offset)
    return dict(pre=_T(R, G + [0, 0, p['pre_height']]), grasp=_T(R, G),
                lift=_T(R, [G[0], G[1], travel]), over=_T(R, [Pp[0], Pp[1], travel]),
                place=_T(R, Pp), retreat=_T(R, Pp + [0, 0, p['retreat_height']]))


def _ik_ok(io, arm, T):
    try:
        io.solve(arm, T)
        return True
    except IKFailure:
        return False


def _bad_lean(ctx, arm, bowl, lean):
    for a, c, l in ctx.facts.get('bad_leans', []):
        if a == arm and l == lean and np.linalg.norm(np.asarray(c) - np.asarray(bowl['center'])) < 0.05:
            return True
    return False


def grasp_candidate(ctx, arm, bowl, base, deadline, cache):
    key = (arm, tuple(np.round(bowl['center'], 3)), tuple(np.round(base['center'], 3)),
           len(ctx.facts.get('bad_leans', [])))
    if key in cache:
        return cache[key]
    p, io = P(ctx), ctx.skills.io
    tz = ctx.facts['table_z']
    abase = io.base_transform(arm)[:3, 3][:2]
    u0 = _unit(abase - np.asarray(bowl['center']))
    a0 = math.atan2(u0[1], u0[0])
    tried, found, t0 = 0, None, time.monotonic()
    far = max(np.linalg.norm(abase - np.asarray(bowl['center'])), np.linalg.norm(abase - np.asarray(base['center'])))
    if far > float(p['max_reach_xy']):
        ctx.log('grasp_candidate', arm=arm, bowl=bowl['center'], base=base['center'], tried=0, found=None,
                skipped='beyond_reach', far=round(float(far), 3))
        cache[key] = None
        return None
    for off in p['angle_offsets']:
        a = a0 + math.radians(off)
        u = np.array([math.cos(a), math.sin(a)])
        for lean in p['leans']:
            if _bad_lean(ctx, arm, bowl, lean):
                continue
            for sign in (1, -1):
                if time.monotonic() > deadline:
                    ctx.log('grasp_candidate', arm=arm, bowl=bowl['center'], tried=tried, found=None,
                            deadline=True, elapsed_s=round(time.monotonic() - t0, 2))
                    return None
                tried += 1
                R = _frame(u, lean, sign)
                poses = _poses(bowl, base, u, R, tz, p)
                if all(_ik_ok(io, arm, poses[k]) for k in ('grasp', 'place', 'lift', 'over', 'pre', 'retreat')):
                    found = dict(arm=arm, u=u.tolist(), lean=lean, sign=sign, offset=off, tried=tried,
                                 far=round(float(far), 3))
                    break
            if found:
                break
        if found:
            break
    ctx.log('grasp_candidate', arm=arm, bowl=bowl['center'], base=base['center'], tried=tried, found=found,
            elapsed_s=round(time.monotonic() - t0, 2))
    cache[key] = found
    return found


def _clamp_single(ctx, bowls, table_z, first):
    """md (model depth): a bowl next to a parked gripper reads 7-27 mm high (the gripper smears into its rim), so
    its rim grasp closed too high and the bowl hung tilted. All bowls start single and identical: a single bowl
    (any bowl on the first survey; later one lower than ``single_ratio`` x the median start height) higher than
    that median + ``single_tol`` gets the median height."""
    p, h0 = P(ctx), ctx.facts.get('bowl_h')
    if h0 is None or not p.get('clamp_single', True):
        return
    for b in bowls:
        single = first or b['height'] < float(p.get('single_ratio', 1.25)) * h0
        if single and b['height'] > h0 + float(p.get('single_tol', 0.003)):
            ctx.log('md_bowl_clamp', center=b['center'], top_z=round(b['top_z'], 4), height=round(b['height'], 4),
                    to=round(h0, 4))
            b['top_z'], b['height'] = float(table_z + h0), float(h0)


def survey(ctx):
    p = P(ctx)
    first = 'bowls0' not in ctx.facts
    bowls, info = sense(ctx, 'survey', expected=p['expected_bowls'] if first else None)
    ctx.facts['table_z'] = info['table_z']
    if first and len(bowls) != p['expected_bowls'] and p.get('semantic_fallback', False):
        try:
            sem = sense_semantic(ctx, 'survey_semantic')
        except Exception as exc:
            ctx.log('semantic_fallback_failed', error=f'{type(exc).__name__}: {exc}')
            sem = []
        if len(sem) == p['expected_bowls'] or (sem and abs(len(sem) - 3) < abs(len(bowls) - 3)):
            bowls = sem
    if not bowls:
        return NodeResult(UNKNOWN, 'no_bowls_observed', dict(info=info))
    if first:
        ctx.facts['bowls0'] = bowls
        rr = [b['radius'] for b in bowls if b['method'] == 'rim_circle']
        if rr:
            ctx.facts['bowl_r'] = float(np.median(rr))
        if len(bowls) >= 2:
            ctx.facts['bowl_h'] = float(np.median([b['height'] for b in bowls]))
    _clamp_single(ctx, bowls, info['table_z'], first)
    ctx.facts['bowls'] = bowls
    return NodeResult(PASS, None, dict(n=len(bowls), table_z=info['table_z']))


def _stack_index(ctx, bowls):
    base = ctx.facts.get('base_xy')
    if base is None:
        return None
    d = [np.linalg.norm(np.asarray(b['center']) - base) for b in bowls]
    k = int(np.argmin(d))
    return k if d[k] < P(ctx)['stack_merge_radius'] else None


def _reach(abase, a, *pts):
    return max(float(np.linalg.norm(abase[a] - np.asarray(q, float))) for q in pts)


def plan(ctx):
    p, io = P(ctx), ctx.skills.io
    bowls = ctx.facts['bowls']
    ctx.facts['next_move'] = None
    if len(bowls) <= 1:
        rec = _recover(ctx, bowls) if p['recover'] else None
        if rec is None:
            return NodeResult(PASS, 'single_stack_observed', dict(n=len(bowls)))
        if isinstance(rec, NodeResult):
            return rec
        bowls = ctx.facts['bowls'] = rec
    max_moves = p['max_moves'] + (int(p['recover_extra_moves']) if p['recover'] else 0)
    if ctx.facts.get('moves', 0) >= max_moves or ctx.remaining_actions() < p['min_actions_for_move']:
        return NodeResult(PASS, 'move_budget_used', dict(moves=ctx.facts.get('moves', 0),
                                                        remaining=ctx.remaining_actions()))
    deadline = time.monotonic() + float(p['plan_deadline_s'])
    cache = ctx.facts.setdefault('cand_cache', {})
    failed = ctx.facts.setdefault('failed_moves', {})
    arms = list(io.arms)
    abase = {a: io.base_transform(a)[:3, 3][:2] for a in arms}
    si = _stack_index(ctx, bowls)
    base_choices = [si] if si is not None else list(range(len(bowls)))

    def movers_for(b):
        rows = []
        for m in range(len(bowls)):
            if m == b:
                continue
            order = sorted(arms, key=lambda a: _reach(abase, a, bowls[m]['center'], bowls[b]['center']))
            rows.append((m, order))
        return rows

    def base_cost(b):
        rr = [_reach(abase, order[0], bowls[m]['center'], bowls[b]['center']) for m, order in movers_for(b)]
        return max(rr) + float(p['base_sum_weight']) * sum(rr)

    best, report = None, []
    for b in sorted(base_choices, key=base_cost):
        moves = []
        for m, order in movers_for(b):
            for a in order:
                mk = f'{a}:{np.round(bowls[m]["center"], 2).tolist()}'
                if _fail_count(ctx, failed, mk, a, bowls[m]['center']) >= 2:
                    continue
                cand = grasp_candidate(ctx, a, bowls[m], bowls[b], deadline, cache)
                if cand:
                    moves.append((m, a, cand, mk))
                    break
            if time.monotonic() > deadline:
                break
        report.append(dict(base=b, cost=round(base_cost(b), 3), feasible=len(moves)))
        if moves and (best is None or len(moves) > len(best[1])):
            best = (b, moves)
        if len(moves) == len(bowls) - 1 or time.monotonic() > deadline:
            break
    if p['relay'] and (best is None or len(best[1]) < len(bowls) - 1):
        b = best[0] if best is not None else (si if si is not None else min(base_choices, key=base_cost))
        served = set() if best is None else {r[0] for r in best[1]}
        stray = [m for m in range(len(bowls)) if m != b and m not in served]
        if best is None or ctx.facts.get('moves', 0) > 0 or si is not None:
            relay = _plan_relay(ctx, bowls, b, stray, abase, failed, cache)
            report.append(dict(relay=None if relay is None else 'found', stray=stray))
            if relay is not None and (best is None or si is not None):
                ctx.facts['next_move'] = relay
                if ctx.facts.get('base_xy') is None:
                    ctx.facts['base_xy'] = np.asarray(bowls[b]['center'], float)
                return NodeResult(PASS, 'relay', dict(base=bowls[b]['center'], bowl=relay['bowl']['center'],
                                                      spot=relay['base']['center'], arm=relay['cand']['arm'],
                                                      report=report))
    if best is None:
        if p['fail_near'] and ctx.facts.get('fail_xy') and not ctx.facts.get('fail_near_reset'):
            ctx.facts['fail_near_reset'], ctx.facts['fail_xy'] = True, []
            ctx.log('fail_near_reset', report=report)
            return plan(ctx)
        return NodeResult(FAIL, 'no_feasible_move', dict(report=report))
    b, moves = best
    m, a, cand, mk = min(moves, key=lambda r: _reach(abase, r[1], bowls[r[0]]['center']))
    ctx.facts['next_move'] = dict(base=bowls[b], bowl=bowls[m], cand=cand, key=mk)
    if ctx.facts.get('base_xy') is None:
        ctx.facts['base_xy'] = np.asarray(bowls[b]['center'], float)
    return NodeResult(PASS, None, dict(base=bowls[b]['center'], bowl=bowls[m]['center'], arm=a, cand=cand,
                                       feasible_movers=len(moves), report=report))


def _plan_relay(ctx, bowls, b, stray, abase, failed, cache):
    """Put a stray bowl down on a free table spot from which the OTHER arm has a feasible rim grasp
    and a place onto the stack. Bounded: few spots, own deadline."""
    p = P(ctx)
    tz = ctx.facts['table_z']
    deadline = time.monotonic() + float(p['relay_deadline_s'])
    bc = np.asarray(bowls[b]['center'], float)
    arms = list(abase)
    for m in stray:
        mc = np.asarray(bowls[m]['center'], float)
        r = bowls[m]['radius']
        d = bc - mc
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        src_arms = sorted(arms, key=lambda a: np.linalg.norm(abase[a] - mc))
        for a in src_arms:
            mk = f'{a}:{np.round(mc, 2).tolist()}'
            if _fail_count(ctx, failed, mk, a, mc) >= 2:
                continue
            for frac in p['relay_fractions']:
                for side in p['relay_side_offsets']:
                    if time.monotonic() > deadline:
                        return None
                    S = mc + frac * d + side * n
                    wx, wy = p['relay_workspace_x'], p['relay_workspace_y']
                    if not (wx[0] <= S[0] <= wx[1] and wy[0] <= S[1] <= wy[1]):
                        continue
                    others = [np.asarray(bowls[k]['center']) for k in range(len(bowls)) if k != m]
                    if any(np.linalg.norm(S - o) < r + bowls[0]['radius'] + p['relay_clear'] for o in others):
                        continue
                    if _on_clutter(ctx, S, r + p['relay_clear'], p):
                        continue
                    spot = dict(center=[float(S[0]), float(S[1])], radius=r, top_z=tz, height=0.0, relay=True)
                    put = grasp_candidate(ctx, a, bowls[m], spot, deadline, cache)
                    if not put:
                        continue
                    moved = dict(bowls[m], center=spot['center'])
                    take = None
                    for a2 in sorted(arms, key=lambda x: np.linalg.norm(abase[x] - bc)):
                        take = grasp_candidate(ctx, a2, moved, bowls[b], deadline, cache)
                        if take:
                            break
                    if take:
                        ctx.log('relay_plan', bowl=bowls[m]['center'], spot=spot['center'], put_arm=a,
                                take_arm=take['arm'])
                        return dict(base=spot, bowl=bowls[m], cand=put, key=mk, relay=True)
    return None


def _recount(ctx, bowls, p):
    """Missed bowls: SAM3 'bowl' masks in a fresh head frame (no workspace window, no clutter mask), each mask's
    depth points above the table -> rim description. Kept when bowl-size and away from every observed bowl."""
    from agraph.local_vision import Sam3Client, mask_cloud
    tz = ctx.facts['table_z']
    r_ref = float(ctx.facts.get('bowl_r') or 0.07)
    f = ctx.perception._new_frame('recount')
    dets = Sam3Client().detect(f['png'], list(p['recount_phrases']), min_score=float(p['recount_min_score']))
    found, rows, near = [], [], []
    for d in dets:
        cloud = mask_cloud(f['depth'], f['K'], f['T_world_camera'], d['mask'])
        cloud = cloud[(cloud[:, 2] > tz + p['obj_min_above_table']) & (cloud[:, 2] < tz + 0.2)]
        if len(cloud):
            cloud = ctx.perception.exclude(cloud, radius=float(p['hand_exclusion_radius']))
        row = dict(score=round(float(d['score']), 3), points=int(len(cloud)))
        rows.append(row)
        if len(cloud) < int(p['recount_min_points']):
            continue
        dd = _describe(cloud, tz, p)
        row.update(center=np.round(dd['center'], 3).tolist(), radius=round(dd['radius'], 3),
                   height=round(dd['height'], 3))
        lo, hi = p['recount_r']
        if not (lo * r_ref <= dd['radius'] <= hi * r_ref and dd['height'] >= float(p['recount_min_h'])):
            row['verdict'] = 'size'
            continue
        dist = min([np.linalg.norm(np.asarray(dd['center']) - np.asarray(b['center'])) for b in bowls + found] or [1.0])
        if dist < float(p['recount_far']) * r_ref:
            row['verdict'] = 'near_known'
            if dist > float(p['lean_min_off']) * r_ref and not any(
                    np.linalg.norm(np.asarray(dd['center']) - np.asarray(q['center'])) < 0.5 * r_ref for q in near):
                row['verdict'] = 'leaning'
                near.append(dd)
            continue
        dd['method'] += '+recount'
        row['verdict'] = 'bowl'
        found.append(dd)
    _clamp_single(ctx, found, tz, True)
    ctx.log('bowl_recount', n_dets=len(dets), found=len(found), leaning=len(near), rows=rows)
    return found, near


def _plan_unstack(ctx, stack, p, near=()):
    io = ctx.skills.io
    tz = ctx.facts['table_z']
    h0 = float(ctx.facts.get('bowl_h') or 0.05)
    r = float(ctx.facts.get('bowl_r') or stack['radius'])
    sc = np.asarray(stack['center'], float)
    movers = [dict(q, radius=r, bottom_z=tz, grasp_depth=float(p['unstack_grasp_depth'])) for q in near]
    movers.append(dict(stack, radius=r, bottom_z=float(stack['top_z']) - h0, grasp_depth=float(p['unstack_grasp_depth'])))
    deadline = time.monotonic() + float(p['unstack_deadline_s'])
    abase = {a: io.base_transform(a)[:3, 3][:2] for a in io.arms}
    cache = ctx.facts.setdefault('cand_cache', {})
    n = int(p['unstack_angles'])
    wx, wy = p['relay_workspace_x'], p['relay_workspace_y']
    for k in p['unstack_dist']:
        for i in range(n):
            a_ = 2 * math.pi * i / n
            S = sc + k * r * np.array([math.cos(a_), math.sin(a_)])
            if not (wx[0] <= S[0] <= wx[1] and wy[0] <= S[1] <= wy[1]) or _on_clutter(ctx, S, r + p['relay_clear'], p):
                continue
            spot = dict(center=[float(S[0]), float(S[1])], radius=r, top_z=tz, height=0.0, relay=True)
            if any(np.linalg.norm(S - np.asarray(q['center'])) < 2 * r + p['relay_clear'] for q in near):
                continue
            single = dict(stack, center=spot['center'], radius=r, top_z=tz + h0, height=h0, rim_profile=None)
            if not any(grasp_candidate(ctx, a2, single, stack, deadline, cache) for a2 in abase):
                continue
            for mover in movers:
                for a in sorted(abase, key=lambda x: np.linalg.norm(abase[x] - S)):
                    if time.monotonic() > deadline:
                        return None
                    put = grasp_candidate(ctx, a, mover, spot, deadline, cache)
                    if put:
                        return dict(base=spot, bowl=mover, cand=put, key=f'unstack:{a}', relay=True, unstack=True,
                                    leaning=mover is not movers[-1])
    return None


def _recover(ctx, bowls):
    """Plan sees <= 1 bowl while the episode still runs (success would have ended it): the stack is incomplete.
    Returns a new bowl list (recount found bowls), a NodeResult (unstack move planned), or None (give up)."""
    p, sk = P(ctx), ctx.skills
    rem, near = ctx.remaining_actions(), []
    if rem < int(p['recover_min_remaining']):
        return None
    if ctx.facts.get('recounts', 0) < int(p['recover_max_recounts']) and p['recount_sam3']:
        ctx.facts['recounts'] = ctx.facts.get('recounts', 0) + 1
        try:
            found, near = _recount(ctx, bowls, p)
        except Exception as exc:
            ctx.log('bowl_recount_failed', error=f'{type(exc).__name__}: {exc}'[:300])
            found = []
        if found:
            return list(bowls) + found
    if (len(bowls) == 1 and ctx.facts.get('unstacks', 0) < int(p['recover_max_unstacks'])
            and rem >= int(p['recover_unstack_min_remaining'])):
        sk._hold(list(sk.io.arms)[0], 1, int(p['recover_wait']))
        if ctx.remaining_actions() <= 0:
            return None
        mv = _plan_unstack(ctx, bowls[0], p, near)
        ctx.log('bowl_unstack_plan', found=mv is not None, leaning=bool(mv and mv.get('leaning')), n_near=len(near), remaining=ctx.remaining_actions())
        if mv is not None:
            ctx.facts['unstacks'] = ctx.facts.get('unstacks', 0) + 1
            ctx.facts['next_move'] = mv
            if ctx.facts.get('base_xy') is None:
                ctx.facts['base_xy'] = np.asarray(bowls[0]['center'], float)
            return NodeResult(PASS, 'unstack', dict(stack=bowls[0]['center'], spot=mv['base']['center'],
                                                    arm=mv['cand']['arm']))
    return None


def _fail_count(ctx, failed, mk, arm, center):
    """Failures of this arm on this bowl. The exact key rounds the bowl centre to 1 cm, and a failed grasp nudges the
    bowl, so with fail_near the count is over every failure of the arm within fail_near_r of the centre."""
    p = P(ctx)
    if not p['fail_near']:
        return failed.get(mk, 0)
    return sum(1 for a, c in ctx.facts.get('fail_xy', [])
               if a == arm and np.linalg.norm(np.asarray(c) - np.asarray(center)) < float(p['fail_near_r']))


def _mark_failed(ctx, mv):
    ctx.facts['failed_moves'][mv['key']] = ctx.facts['failed_moves'].get(mv['key'], 0) + 1
    ctx.facts.setdefault('fail_xy', []).append((mv['cand']['arm'], list(mv['bowl']['center'])))
    ctx.facts.get('cand_cache', {}).clear()


def execute(ctx):
    p, sk = P(ctx), ctx.skills
    io = sk.io
    mv = ctx.facts['next_move']
    cand = mv['cand']
    arm = cand['arm']
    u = np.asarray(cand['u'])
    R = _frame(u, cand['lean'], cand['sign'])
    poses = _poses(mv['bowl'], mv['base'], u, R, ctx.facts['table_z'], p)
    DEFAULT_CART_STEP.setdefault('v', float(sk.p['cart_step']))
    sk.p['cart_step'] = DEFAULT_CART_STEP['v']
    ctx.facts['moves'] = ctx.facts.get('moves', 0) + 1
    count0, phase = io.action_count, 'approach'
    fine = (sk.p['final_pos_tol'], sk.p['rot_tol'])
    ev = dict(arm=arm, cand=cand, goals={k: v[:3, 3].round(4).tolist() for k, v in poses.items()})
    t0 = time.monotonic()
    try:
        g0 = float(p['pregrasp_grip'])
        cur = io.tcp(arm)
        up = _T(R, [cur[0, 3], cur[1, 3], max(cur[2, 3], poses['pre'][2, 3])])
        sk._path(arm, [up, poses['pre']], g0)
        phase = 'descend'
        sk._path(arm, [poses['grasp']], g0, final_tol=fine)
        phase = 'close'
        sk._hold(arm, 0, p['close_settle'])
        fingers = np.asarray(io.fingers(arm), float).tolist()
        contact = sk._jaw_contact(arm)
        ev.update(fingers_closed=fingers, finger_stop=float(io.finger_stop(arm)), contact=contact)
        ctx.log('bowl_close', arm=arm, fingers=fingers, contact=contact, stop=ev['finger_stop'],
                actions=io.action_count - count0)
        if contact is False and p['abort_on_no_contact']:
            sk._hold(arm, 1, p['open_settle'])
            sk._path(arm, [poses['pre']], 1)
            sk.home(arm)
            _mark_failed(ctx, mv)
            ev.update(actions=io.action_count - count0, elapsed_s=round(time.monotonic() - t0, 2))
            return NodeResult(FAIL, 'empty_grasp', ev, io.action_count - count0)
        phase = 'lift'
        fast_step = sk.p['cart_step']
        sk.p['cart_step'] = float(p['carry_cart_step'])
        sk._path(arm, [poses['lift']], 0)
        if p['wrist_verify'] and _wrist_empty(ctx, arm, ev, 'after_lift'):
            return _abort_empty(ctx, arm, mv, ev, count0, t0, R, 'empty_after_lift')
        if p['lift_tilt_check']:
            sk._hold(arm, 0, p['settle_before_check'])
            phase = 'lift_check'
            floor = max(b['top_z'] for b in ctx.facts['bowls']) + 0.015
            lc = _measure_held(ctx, arm, mv['bowl']['radius'], u, floor, 'held_after_lift', p)
            lc.pop('_c', None)
            ev['lift_check'] = lc
            ctx.log('lift_check', **lc)
            if _too_tilted(lc, mv['bowl']['radius'], p):
                return _put_back(ctx, arm, mv, poses, cand, ev, count0, t0, R, at_lift=True)
        phase = 'carry'
        sk._path(arm, [poses['over']], 0)
        sk._hold(arm, 0, p['settle_before_check'])
        phase = 'held_check'
        if p['held_check']:
            shift = _held_offset(ctx, arm, mv, u, ev)
            if _too_tilted(ev.get('held_check', {}), mv['bowl']['radius'], p) and not mv.get('relay'):
                return _put_back(ctx, arm, mv, poses, cand, ev, count0, t0, R, at_lift=False)
            if shift is not None:
                moved = {k: poses[k].copy() for k in ('over', 'place', 'retreat')}
                for T in moved.values():
                    T[:2, 3] -= shift
                if all(_ik_ok(io, arm, moved[k]) for k in ('over', 'place', 'retreat')):
                    poses.update(moved)
                    ev['held_shift_applied'] = np.round(-shift, 4).tolist()
                    sk._path(arm, [poses['over']], 0)
                else:
                    ev['held_shift_applied'] = 'ik_rejected'
        if p['wrist_verify'] and _wrist_empty(ctx, arm, ev, 'over_stack'):
            return _abort_empty(ctx, arm, mv, ev, count0, t0, R, 'dropped_in_carry')
        phase = 'lower'
        if p['place_deep'] and not mv['base'].get('relay'):
            try:
                sk._path(arm, [poses['place']], 0, final_tol=fine)
            except IKFailure as exc:
                ev['deep_lower_blocked'] = str(exc.diagnostics)[:200]
                ctx.log('bowl_deep_lower_blocked', diag=str(exc.diagnostics)[:300])
        else:
            sk._path(arm, [poses['place']], 0, final_tol=fine)
        sk.p['cart_step'] = fast_step
        phase = 'release'
        sk._hold(arm, 1, p['open_settle'])
        phase = 'retreat'
        try:
            sk._path(arm, [poses['retreat']], 1)
        except IKFailure as exc:
            ctx.log('bowl_retreat_ikfail', diag=str(exc.diagnostics)[:300])
            ev['retreat_recovery'] = _lift_clear(ctx, arm, R)
    except IKFailure as exc:
        sk.p['cart_step'] = float(DEFAULT_CART_STEP.get('v', sk.p['cart_step']))
        ev.update(phase=phase, diagnostics=exc.diagnostics, ik_branch=dict(getattr(io, 'branch_stats', {})))
        ctx.log('bowl_move_ikfail', phase=phase, diag=str(exc.diagnostics)[:400])
        if io.g[arm] == 0:
            sk._hold(arm, 1, p['open_settle'])
        ev['recovery'] = _lift_clear(ctx, arm, R)
        sk.home(arm)
        _mark_failed(ctx, mv)
        ev.update(actions=io.action_count - count0, elapsed_s=round(time.monotonic() - t0, 2))
        return NodeResult(FAIL, 'motion_failed', ev, io.action_count - count0)
    sk.home(arm)
    ctx.facts.get('cand_cache', {}).clear()
    ev['ik_branch'] = dict(getattr(io, 'branch_stats', {}))
    ev.update(actions=io.action_count - count0, elapsed_s=round(time.monotonic() - t0, 2))
    ctx.log('bowl_move_done', arm=arm, actions=ev['actions'], elapsed_s=ev['elapsed_s'])
    return NodeResult(PASS, None, ev, io.action_count - count0)


def _wrist_empty(ctx, arm, ev, stage):
    """Hand raised clear of the table: the own wrist camera (ft7 depth) sees no bowl between / past the
    pads. Only a confident 'empty' counts; 'unknown' keeps the move going (commanded fingers carry no
    contact information)."""
    sk = ctx.skills
    view = getattr(sk.perception, 'wrist_views', {}).get(arm)
    row = grasp_verify.check_dropped(sk.io, arm, view, ctx.facts.get('table_z'))
    ev.setdefault('wrist_verify', {})[stage] = dict(verdict=row.get('verdict'), points=row.get('points'))
    ctx.log('bowl_wrist_verify', stage=stage, arm=arm, verdict=row.get('verdict'), points=row.get('points'))
    return row.get('verdict') == 'dropped'


def _abort_empty(ctx, arm, mv, ev, count0, t0, R, cause):
    """Raised hand is empty: open, raise clear, home; the next survey re-plans from what is on the table."""
    p, sk, io = P(ctx), ctx.skills, ctx.skills.io
    sk.p['cart_step'] = float(DEFAULT_CART_STEP.get('v', sk.p['cart_step']))
    sk._hold(arm, 1, p['open_settle'])
    sk.home(arm)
    _mark_failed(ctx, mv)
    ev.update(actions=io.action_count - count0, elapsed_s=round(time.monotonic() - t0, 2))
    return NodeResult(FAIL, cause, ev, io.action_count - count0)


def _measure_held(ctx, arm, bowl_r, u, floor_z, stage, p):
    """Head depth of the bowl in the hand: points near the predicted bowl centre (TCP - rho*u) above
    floor_z, hand excluded. Returns bbox centre / radius / top / tilt (plane fit of the upper half)."""
    io = ctx.skills.io
    try:
        f = ctx.perception._new_frame(stage)
    except Exception as exc:
        return dict(error=f'{type(exc).__name__}: {exc}')
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    pts = backproject(f['depth'], K, T, None, stride=1)
    tcp = io.tcp(arm)[:3, 3]
    rho = bowl_r - p['rim_inset']
    expect = tcp[:2] - rho * np.asarray(u)
    near = np.linalg.norm(pts[:, :2] - expect, axis=1) < bowl_r + 0.03
    sel = pts[near & (pts[:, 2] > floor_z) & (pts[:, 2] < tcp[2] + 0.06)]
    if len(sel):
        sel = ctx.perception.exclude(sel, radius=0.02)
    info = dict(stage=stage, frame=f['frame'], points=int(len(sel)), expect=np.round(expect, 4).tolist())
    if len(sel) < int(p['held_min_points']):
        info['verdict'] = 'too_few_points'
        return info
    top = float(np.quantile(sel[:, 2], 0.98))
    lo, hi = np.quantile(sel[:, :2], 0.02, axis=0), np.quantile(sel[:, :2], 0.98, axis=0)
    c = (lo + hi) / 2
    r = float(np.mean(hi - lo)) / 2
    ring = sel[sel[:, 2] > top - float(p['rim_band'])]
    if len(ring) >= 20:
        cc, rr = _circle_fit(ring[:, :2])
        info['circle'] = dict(center=np.round(cc, 4).tolist(), radius=round(float(rr), 4))
    upper = sel[sel[:, 2] > np.quantile(sel[:, 2], 0.5)]
    try:
        coef, *_ = np.linalg.lstsq(np.column_stack((upper[:, 0], upper[:, 1], np.ones(len(upper)))),
                                   upper[:, 2], rcond=None)
        tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
    except Exception:
        tilt = None
    info.update(observed=np.round(c, 4).tolist(), radius=round(float(r), 4), top_z=round(top, 4),
                tilt_deg=None if tilt is None else round(tilt, 1),
                expect_error=np.round(c - expect, 4).tolist())
    info['_c'] = c
    return info


def _too_tilted(info, bowl_r, p):
    """Large pitch in the hand: plane-fit tilt above the limit, on enough points. A strongly shrunken
    projected radius with large tilt is the same failure seen edge-on."""
    t = info.get('tilt_deg')
    r_ok = info.get('radius') is not None and info['radius'] >= float(p['tilt_min_radius_frac']) * bowl_r
    return (t is not None and info.get('points', 0) >= int(p['tilt_min_points']) and r_ok
            and t > float(p['max_held_tilt']))


def _put_back(ctx, arm, mv, poses, cand, ev, count0, t0, R, at_lift):
    """Bowl hangs pitched in the hand: return it to its own table spot (lower at the grasp pose),
    release, raise, home; this arm/lean is not used again for this bowl."""
    p, sk, io = P(ctx), ctx.skills, ctx.skills.io
    ev['put_back'] = dict(at_lift=at_lift)
    ctx.facts.setdefault('bad_leans', []).append((arm, list(mv['bowl']['center']), cand['lean']))
    ctx.log('bowl_put_back', arm=arm, lean=cand['lean'], at_lift=at_lift,
            tilt=(ev.get('lift_check') if at_lift else ev.get('held_check', {})).get('tilt_deg'))
    try:
        if not at_lift:
            sk._path(arm, [poses['lift']], 0)
        down = poses['grasp'].copy()
        down[2, 3] += 0.01
        sk._path(arm, [down], 0)
        sk._hold(arm, 1, p['open_settle'])
        sk._path(arm, [poses['pre']], 1)
    except IKFailure as exc:
        ctx.log('bowl_put_back_ikfail', diag=str(exc.diagnostics)[:300])
        if io.g[arm] == 0:
            sk._hold(arm, 1, p['open_settle'])
        ev['recovery'] = _lift_clear(ctx, arm, R)
    sk.p['cart_step'] = float(DEFAULT_CART_STEP.get('v', sk.p['cart_step']))
    sk.home(arm)
    ctx.facts.get('cand_cache', {}).clear()
    ev.update(actions=io.action_count - count0, elapsed_s=round(time.monotonic() - t0, 2))
    return NodeResult(FAIL, 'held_tilt_put_back', ev, io.action_count - count0)


def _held_offset(ctx, arm, mv, u, ev):
    """Held bowl hovering over the stack: observed centre vs stack centre -> xy shift, applied only
    when the observed radius is within held_radius_tol of the bowl radius (unoccluded, not pitched)."""
    p = P(ctx)
    base = mv['base']
    info = _measure_held(ctx, arm, mv['bowl']['radius'], u, base['top_z'] + 0.015, 'held_over_stack', p)
    c = info.pop('_c', None)
    info['target'] = np.round(base['center'], 4).tolist()
    ev['held_check'] = info
    if c is None:
        ctx.log('held_check', **info)
        return None
    shift = c - np.asarray(base['center'], float)
    info['shift'] = np.round(shift, 4).tolist()
    ok_r = abs(info['radius'] - mv['bowl']['radius']) <= p['held_radius_tol'] * mv['bowl']['radius']
    if not ok_r or np.linalg.norm(c - np.asarray(info['expect'])) > p['held_max_correction']:
        info['verdict'] = 'implausible'
        ctx.log('held_check', **info)
        return None
    info['verdict'] = 'shift'
    ctx.log('held_check', **info)
    return shift


def _lift_clear(ctx, arm, R):
    """After a failed motion: raise the open hand straight up before the joint-space home, so the
    home interpolation does not sweep the fingers through the bowls. Tries decreasing heights with
    the current and then the commanded hand rotation; returns what was achieved."""
    sk, io = ctx.skills, ctx.skills.io
    cur = io.tcp(arm)
    for h in (0.10, 0.06, 0.04, 0.02):
        for rot in (cur[:3, :3], R):
            goal = _T(rot, cur[:3, 3] + [0, 0, h])
            try:
                sk._path(arm, [goal], io.g[arm])
                return dict(lifted=h)
            except IKFailure:
                continue
    return dict(lifted=0.0)


def finish(ctx):
    sk = ctx.skills
    io = sk.io
    count0 = io.action_count
    for a in io.arms:
        if io.g[a] != 1:
            sk._hold(a, 1, P(ctx)['open_settle'])
    for _ in range(3):
        res = sk.home(None)
        if res.actions < int(sk.p['segment_max_actions']):
            break
    sk._hold(list(io.arms)[0], 1, 3)
    return NodeResult(PASS, None, dict(actions=io.action_count - count0), io.action_count - count0)


def dispatch(ctx):
    return NodeResult(PASS if ctx.facts.get('next_move') else FAIL, None if ctx.facts.get('next_move') else 'no_move')


def build_graph(ctx):
    nodes = dict(
        survey=Node('survey', survey, postcondition='bowls observed by depth in a fresh head frame'),
        plan=Node('plan', plan, postcondition='next move (base, bowl, arm, rim grasp) IK-feasible, or none left'),
        dispatch=Node('dispatch', dispatch, postcondition='a move is pending'),
        execute=Node('execute', execute, postcondition='bowl carried over the stack and released; arm home'),
        finish=Node('finish', finish, postcondition='both arms home, grippers open'),
    )
    edges = dict(
        survey={PASS: 'plan', FAIL: 'finish', UNKNOWN: 'finish'},
        plan={PASS: 'dispatch', FAIL: 'finish', UNKNOWN: 'finish'},
        dispatch={PASS: 'execute', FAIL: 'finish', UNKNOWN: 'finish'},
        execute={PASS: 'survey', FAIL: 'survey', UNKNOWN: 'survey'},
        finish={PASS: DONE, FAIL: DONE, UNKNOWN: DONE},
    )
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 6)),
                 max_transitions=int(ctx.params.get('max_transitions', 60)),
                 description='depth bowl survey -> bounded rim-grasp plan -> nest -> home')
