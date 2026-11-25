"""store_laptop_and_headphones, branch r0A_alt: depth-only, no semantic calls, no route search.

Stage 1 (headphones, 20 pts): one head RGB-D frame -> table plane, lying headset (largest low blob; bridge =
band end away from the tall ear cups), stand saddle (top > 18 cm, long axis from a fitted quadratic).
Top-down pinch of the headband bridge across the band thickness (left arm), lift, roll the hand 90 deg about
the band tangent so the cups hang below and the hand points horizontally with the closing axis vertical,
yaw so the band plane follows the saddle arc, come over the saddle ridge, lower, open partly (band drops
~2 cm onto the saddle), retreat backward. Then both arms home with grippers open.
Stage 2 (laptop, partial): right arm hooks the lid top from behind and sweeps it closed around the hinge.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult
from agraph.vendor.robot_io import IKFailure

from . import percep
from .lean import Collider, Mover, OutOfActions, pose, unit

TASK_ID = 'store_laptop_and_headphones'


def _rot(axis, deg):
    return Rotation.from_rotvec(unit(axis) * math.radians(deg)).as_matrix()


def _frame(app, close):
    x = unit(app)
    y = np.asarray(close, float)
    y = unit(y - x * (x @ y))
    return np.column_stack((x, y, np.cross(x, y)))


def _r(v):
    return np.round(np.asarray(v, float), 4).tolist()


def _f22_opts():
    """Fork switches (all default OFF): 'k=v,k=v' from the runner's opts variable; only f22_* keys are taken."""
    out = {}
    for kv in (os.environ.get('F21_OPTS') or os.environ.get('F12_OPTS') or '').split(','):
        if '=' not in kv:
            continue
        k, v = kv.split('=', 1)
        if not k.strip().startswith(('f22_', 'f24_')):
            continue
        v = v.strip()
        try:
            if '/' in v or ':' in v:
                out[k.strip()] = [[float(x) for x in it.split(':')] if ':' in it else float(it) for it in v.split('/')]
            else:
                out[k.strip()] = json.loads(v)
        except ValueError:
            out[k.strip()] = v
    return out


def _st(ctx):
    st = ctx.facts.get('alt')
    if st is None:
        p = dict(ctx.params.get('alt') or {})
        f22 = _f22_opts()
        p.update(f22)
        if p.get('f22_b') and p.get('f22_b_offs', 1):
            p['ins_guard_offsets'] = list(p.get('f22_b_guard_offsets', [-.006, .006, -.012, .012, -.018, .018]))
        if p.get('f22_b') and p.get('f22_b_lift'):
            p['lift_retries'] = int(p['f22_b_lift'])
        if f22:
            ctx.log('f22_opts', **f22)
        io = ctx.skills.io
        mv = Mover(io, ctx.log, p)
        lim = p.get('joint_limits_deg')
        if lim:
            for a, ch in mv.chain.items():
                ch.lo = np.radians([l[0] for l in lim])
                ch.hi = np.radians([l[1] for l in lim])
        st = dict(p=p, io=io, mv=mv, t0=time.time())
        ctx.facts['alt'] = st
        ctx.log('alt_start', base={a: _r(io.base_transform(a)[:3, 3]) for a in io.arms},
                fingers={a: _r(io.fingers(a)) for a in io.arms}, remaining=mv.remaining(), dls_ok=mv.dls_ok)
    return st


def _clean(d):
    return {k: (_r(v) if isinstance(v, (list, np.ndarray)) else v) for k, v in d.items()}


def _find_hs(ctx, st, f, pts, tz, bases):
    hs = _find_hs0(ctx, st, f, pts, tz, bases)
    if st['p'].get('f22_h') and st['p'].get('hs_cups'):
        try:
            hs = _f22_hs_pick(ctx, st, f, pts, tz, bases, hs)
        except Exception as exc:
            ctx.log('f22_h_error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
    if st['p'].get('hs_cups'):
        try:
            hs = _hs_cups(ctx, st, f, pts, tz, bases, hs)
        except Exception as exc:
            ctx.log('hs_cups_error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
    tc = st['p'].get('hs_top_clamp')
    if tc and hs.get('band_top') is not None and float(hs['band_top']) - tz > float(tc[0]):
        ctx.log('hs_top_clamp', band_top=round(float(hs['band_top']), 4), to=round(tz + float(tc[1]), 4))
        hs['band_top'] = tz + float(tc[1])
        st['hs_clamped'] = True
    return hs


def _f22_hs_pick(ctx, st, f, pts, tz, bases, hs):
    """f22_h: the depth blob taken for the headset can be a distractor (keyboard, plate, scale on cluttered tables).
    The 'ear cup' masks (the same local detector as hs_cups) lie within 15 cm of every true headset blob in our
    runs and of no distractor blob: when cups are seen but none near the blob, drop that blob and take the next
    one that has a cup near it. No cups seen at all, or no blob with a cup: keep the usual blob."""
    from agraph.local_vision import Sam3Client, mask_cloud
    p = st['p']
    dets = Sam3Client(timeout=60).detect(f['rgb'], ['ear cup'], min_score=float(p['hs_cups'][0]))
    ms = []
    for d in dets:
        c = mask_cloud(np.asarray(f['depth']), np.asarray(f['K']), np.asarray(f['T_world_camera']), d['mask'])
        c = c[np.isfinite(c).all(1)]
        c = c[(c[:, 2] > tz + .005) & (c[:, 2] < tz + .13)]
        if len(c) >= 30:
            ms.append(np.median(c[:, :2], 0))
    rad = float(p.get('f22_h_r', .15))

    def near(h):
        return sum(1 for m in ms if np.linalg.norm(m - np.asarray(h['center'])) <= rad)

    if not ms or near(hs):
        return hs
    kw = dict(max_area=int(p.get('hs_max_area', 0)), cup_pca=float(p.get('hs_cup_pca', 0.)), cup_split=p.get('hs_cup_split'))
    excl, cur, tried = list(st.get('f22_hulls') or ()), hs, [_r(hs['center'])]
    for _ in range(int(p.get('f22_h_tries', 3))):
        d = unit(cur['d'])
        t = np.array([-d[1], d[0]])
        e = cur['extent']
        excl.append((np.asarray(cur['cups'], float) + d * (e[0] + e[1]) / 2 + t * (e[2] + e[3]) / 2, d,
                     (e[1] - e[0]) / 2 + .015, (e[3] - e[2]) / 2 + .015))
        try:
            cur = percep.find_headset(pts, tz, bases, exclude_hulls=excl, **kw)
        except ValueError as exc:
            ctx.log('f22_h_pick', ok=False, cups=_r(ms), tried=tried, error=str(exc)[:80])
            return hs
        tried.append(_r(cur['center']))
        if near(cur):
            ctx.log('f22_h_pick', ok=True, cups=_r(ms), tried=tried, bridge=_r(cur['bridge']))
            return cur
    ctx.log('f22_h_pick', ok=False, cups=_r(ms), tried=tried)
    return hs


def _hs_cups(ctx, st, f, pts, tz, bases, hs):
    from agraph.local_vision import Sam3Client, mask_cloud
    p = st['p']
    ms, min_turn = float(p['hs_cups'][0]), float(p['hs_cups'][1])
    dets = Sam3Client(timeout=60).detect(f['rgb'], ['ear cup'], min_score=ms)
    cs = []
    for d in dets:
        c = mask_cloud(np.asarray(f['depth']), np.asarray(f['K']), np.asarray(f['T_world_camera']), d['mask'])
        c = c[np.isfinite(c).all(1)]
        c = c[(c[:, 2] > tz + .005) & (c[:, 2] < tz + .13)]
        if len(c) < 30:
            continue
        m = np.median(c[:, :2], 0)
        if np.linalg.norm(m - np.asarray(hs['center'])) > .15:
            continue
        if all(np.linalg.norm(m - x) > .05 for x in cs):
            cs.append(m)
        if len(cs) == 2:
            break
    if len(cs) < 2:
        ctx.log('hs_cups', n=len(dets), cups=len(cs))
        return hs
    C2 = (cs[0] + cs[1]) / 2
    v = cs[1] - cs[0]
    dn = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    if dn @ (np.asarray(hs['bridge']) - C2) < 0:
        dn = -dn
    turn = float(np.degrees(np.arccos(np.clip(dn @ np.asarray(hs['d']), -1, 1))))
    ctx.log('hs_cups', n=len(dets), cups=len(cs), sep=round(float(np.linalg.norm(v)), 4), turn=round(turn, 1))
    if turn < min_turn:
        return hs
    kw = dict(max_area=int(p.get('hs_max_area', 0)), cup_pca=float(p.get('hs_cup_pca', 0.)), cup_split=p.get('hs_cup_split'))
    dbg = percep.find_headset(pts, tz, bases, debug=True, **kw)
    xy, h = dbg['_xy'], dbg['_h']
    proj = (xy - C2) @ dn
    lat = (xy - C2) @ np.array([-dn[1], dn[0]])
    sel = np.abs(lat) < .03
    pmax = float(proj[sel].max() if sel.sum() else proj.max())
    br = C2 + dn * (pmax - .007)
    near = np.linalg.norm(xy - br, axis=1) < .02
    out = dict(hs, cups=C2.tolist(), d=dn.tolist(), bridge=br.tolist(), cups_turn=round(turn, 1))
    if near.sum() >= 3:
        out['band_top'] = tz + float(np.percentile(h[near], 90))
    ctx.log('hs_cups_used', bridge=_r(br), bridge0=_r(hs['bridge']), band_top=round(float(out['band_top']), 4))
    return out


def _find_hs0(ctx, st, f, pts, tz, bases):
    p = st['p']
    keep = None
    hs_sam = p.get('hs_sam')
    if hs_sam:
        try:
            from agraph.local_vision import Sam3Client, mask_cloud
            dets = Sam3Client(timeout=60).detect(f['rgb'], ['headphones'], min_score=float(hs_sam[0]))
            if dets:
                c = mask_cloud(np.asarray(f['depth']), np.asarray(f['K']), np.asarray(f['T_world_camera']), dets[0]['mask'])
                c = c[np.isfinite(c).all(1)]
                c = c[(c[:, 2] > tz + .007) & (c[:, 2] < tz + .13)]
                if len(c) > 20:
                    keep = c[:, :2]
            ctx.log('hs_sam', n=len(dets), score=round(float(dets[0]['score']), 3) if dets else None,
                    pts=None if keep is None else len(keep))
        except Exception as exc:
            ctx.log('hs_sam_error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
    kw = dict(max_area=int(p.get('hs_max_area', 0)), cup_pca=float(p.get('hs_cup_pca', 0.)), cup_split=p.get('hs_cup_split'))
    if st.get('f22_hulls'):
        kw['exclude_hulls'] = st['f22_hulls']
    if keep is not None:
        try:
            return percep.find_headset(pts, tz, bases, keep_xy=keep, keep_r=float(hs_sam[1]), **kw)
        except ValueError as exc:
            ctx.log('hs_sam_fallback', error=str(exc)[:160])
    return percep.find_headset(pts, tz, bases, **kw)


def _survey(ctx):
    st = _st(ctx)
    io = st['io']
    f = ctx.perception._new_frame('survey')
    pts = percep.cloud(f)
    tz = percep.table_height(pts, float(st['p'].get('table_prior', .74)))
    bases = [io.base_transform(a)[:2, 3] for a in io.arms]
    ev = dict(frame=f.get('frame'), table_z=round(tz, 4))
    if st['p'].get('hs_miss_defer') or st['p'].get('hs_miss_regrasp') is not None:
        st['survey_frame'] = f
    try:
        st['headset'] = _find_hs(ctx, st, f, pts, tz, bases)
        ev['headset'] = _clean(st['headset'])
    except ValueError as exc:
        ev['headset_error'] = str(exc)
    try:
        sp = st['p'].get('saddle_opts', {})
        st['saddle'] = percep.find_saddle(pts, tz, min_pts=int(sp.get('min_pts', 1)), top_pct=float(sp.get('top_pct', 100.)),
                                          dome_ratio=float(sp.get('dome_ratio', 0.)))
        ev['saddle'] = _clean(st['saddle'])
    except ValueError as exc:
        ev['saddle_error'] = str(exc)
    sm = st['p'].get('stand_model')
    if sm and 'saddle' in st:
        try:
            b = percep.find_stand_base(pts, tz, np.asarray(st['saddle']['ridge']) - [0, .015])
            ev['stand_base'] = _clean(b)
            st['stand_base'] = b
            if .16 < b['L'] < .185 and .095 < b['W'] < .12 and b['n'] >= 800:
                s = np.asarray(b['axis'])
                sd = dict(st['saddle'], axis=s.tolist(), yaw_deg=b['yaw_deg'], src='base')
                if len(sm) < 3 or sm[2]:
                    sd['ridge'] = (np.asarray(b['center']) + np.r_[-s[1], s[0]] * float(sm[0])).tolist()
                    if sm[1] is not None:
                        sd['top_z'] = tz + float(sm[1])
                st['saddle'] = sd
                ev['saddle'] = _clean(sd)
        except ValueError as exc:
            ev['stand_base_error'] = str(exc)
    if st['p'].get('saddle_wrist') and 'saddle' in st:
        try:
            fw = ctx.perception._new_frame('survey_lwrist', wrist='left')
            sw = percep.find_saddle(percep.cloud(fw), tz, min_pts=int(sp.get('min_pts', 1)),
                                    top_pct=float(sp.get('top_pct', 100.)), dome_ratio=float(sp.get('dome_ratio', 0.)))
            ev['saddle_wrist'] = _clean(sw)
            sh = st['saddle']
            dxy = float(np.linalg.norm(np.asarray(sw['ridge']) - np.asarray(sh['ridge'])))
            ok = dxy < .03 and abs(sw['top_z'] - sh['top_z']) < .02 and sw['n'] >= 30
            ev['saddle_wrist_ok'] = bool(ok)
            if ok and st['p'].get('saddle_wrist') == 'use':
                st['saddle'] = dict(sh, ridge=sw['ridge'], top_z=sw['top_z'], src='wrist')
        except Exception as exc:
            ev['saddle_wrist_error'] = f'{type(exc).__name__}: {str(exc)[:120]}'
    try:
        st['laptop'] = percep.find_laptop(pts, tz, robust=bool(st['p'].get('robust_percep')))
        ev['laptop'] = _clean(st['laptop'])
        if st['p'].get('hs_lap_guard'):
            st['lap_ob'] = _laptop_obstacle(st, pts, tz)
            ev['lap_ob'] = int(len(st['lap_ob']))
    except ValueError as exc:
        ev['laptop_error'] = str(exc)
    try:
        hs = st.get('headset')
        avoid = None if hs is None else np.mean([hs['bridge'], hs['cups']], 0)
        if st['p'].get('rack_mode') == 'walls':
            pr = None
            if st['p'].get('f22_r'):
                pr = dict(box=list(st['p'].get('f22_r_box', [.25, .38, -.18, -.03])),
                          yaw=list(st['p'].get('f22_r_yaw', [65., 115.])))

            def _rack(**kw):
                r = percep.find_rack_walls(pts, tz, avoid_xy=avoid, avoid_r=.12,
                                           plausible=bool(st['p'].get('rack_plausible')), **kw)
                if pr and not r.get('in_prior') and avoid is not None:
                    try:
                        r2 = percep.find_rack_walls(pts, tz, plausible=bool(st['p'].get('rack_plausible')), **kw)
                        if r2.get('in_prior'):
                            r = dict(r2, pick=r2['pick'] + '_noavoid')
                    except ValueError:
                        pass
                return r

            st['rack'] = _rack(prior=pr) if pr else _rack()
            if pr and st['rack'].get('pick') not in ('largest', 'plausible'):
                ctx.log('f22_r_pick', pick=st['rack'].get('pick'), center=_r(st['rack']['center']),
                        yaw=round(st['rack']['yaw_deg'], 1), cells=st['rack'].get('cells'))
            rr = st['p'].get('rack_rgb_yaw')
            if rr:
                try:
                    from agraph.local_vision import Sam3Client
                    ry = percep.rack_yaw_rgb(f, st['rack'], tz, Sam3Client(timeout=60))
                    ev['rack_rgb'] = _clean(ry)
                    if abs(ry['d_yaw']) <= float(rr[0]):
                        a = math.radians(ry['yaw_deg'])
                        ax_ = np.array([math.cos(a), math.sin(a)])
                        st['rack'] = dict(_rack(prior=pr, axis=ax_) if pr else _rack(axis=ax_),
                                          depth_yaw=st['rack']['yaw_deg'])
                except Exception as exc:
                    ev['rack_rgb_error'] = f'{type(exc).__name__}: {str(exc)[:160]}'
            cam = np.asarray(f['T_world_camera'], float)[:2, 3] if st['p'].get('slot_side_geom') else None
            tm = st['p'].get('slot_tmpl')
            st['rack']['slot'] = (percep.find_slot_template(pts, st['rack'], tz, h_mid=float(tm[0]), b_mid=float(tm[1]), cam_xy=cam)
                                  if tm else percep.find_slot_profile(pts, st['rack'], tz, cam_xy=cam))
        else:
            st['rack'] = percep.find_rack(pts, tz, avoid_xy=avoid, avoid_r=.12)
            st['rack']['slot'] = percep.find_slot(pts, st['rack'])
        ev['rack'] = _clean(st['rack'])
    except ValueError as exc:
        ev['rack_error'] = str(exc)
    st['table_z'] = tz
    ctx.log('survey', **ev)
    if 'headset' not in st or 'saddle' not in st:
        return NodeResult(FAIL, 'perception_failed', ev)
    return NodeResult(PASS, None, ev)


SEEDS = ([0, 1.5, 1.0, .5, 0, 0], [0, 2.0, 1.5, -.5, 0, 0], [.5, 2.0, 1.2, .8, .5, 3.], [-.5, 2.0, 1.2, .8, -.5, 3.],
         [0, 1.2, .6, .9, 0, 1.6], [.6, 2.2, 1.6, -.6, .3, -2.8], [-.6, 2.2, 1.6, -.6, -.3, 2.8], [0, 1.6, 1.6, -1., 0, 3.])


def _solve_multi(st, arm, T, seeds):
    if st['p'].get('f24_guard') and not np.isfinite(np.asarray(T, float)).all():
        return None
    mv = st['mv']
    ch = mv.chain[arm]
    best = None
    rng = np.random.default_rng(7)
    seeds = list(seeds) + [rng.uniform(ch.lo, ch.hi) for _ in range(int(st['p'].get('random_seeds', 24)))]
    for sd in seeds:
        q = ch.dls(T, np.clip(np.asarray(sd, float), ch.lo, ch.hi), iters=80)
        if q is not None:
            cost = float(np.sum(np.abs(q[:5] - np.asarray(seeds[0], float)[:5])))
            if best is None or cost < best[0]:
                best = (cost, q)
                break
    return None if best is None else best[1]


def _solve_branches(st, arm, T, seeds, k):
    ch = st['mv'].chain[arm]
    rng = np.random.default_rng(7)
    seeds = list(seeds) + [rng.uniform(ch.lo, ch.hi) for _ in range(int(st['p'].get('random_seeds', 24)))]
    out = []
    for sd in seeds:
        q = ch.dls(T, np.clip(np.asarray(sd, float), ch.lo, ch.hi), iters=80)
        if q is not None and all(float(np.max(np.abs(q - q2))) > .5 for q2 in out):
            out.append(q)
            if len(out) >= k:
                break
    return out


def _headset_plan(ctx, st, arm, sign, lean):
    """f22_hl (late headset only): see _headset_plan0. A plan whose chain fails with the tilted lift is planned
    again exactly as the start does."""
    if st['p'].get('f22_hl') and st.get('hs_late'):
        pl = _headset_plan0(ctx, st, arm, sign, lean, True)
        if pl['sol'] is not None or not pl.get('f22_hl'):
            return pl
    return _headset_plan0(ctx, st, arm, sign, lean, False)


def _headset_plan0(ctx, st, arm, sign, lean, hl):
    """Pose list for the headset hang (arm, closing-axis sign, lean of the approach about the closing axis),
    solved as one seeded chain starting at an IK solution of the grasp pose."""
    p, mv, io = st['p'], st['mv'], st['io']
    hs, sd, tz = st['headset'], st['saddle'], st['table_z']
    d = np.r_[unit(hs['d']), 0.]
    dz, din = st.get('hs_adj', (0., 0.))
    br = np.asarray(hs['bridge'], float) - d[:2] * din
    g_open = 1.
    pa, sb = p.get('hs_plate_adj'), st.get('stand_base')
    if pa and sb:
        u = np.asarray(sb['axis'], float)
        v = np.array([-u[1], u[0]])
        for s_ in np.arange(-.01, float(pa[0]), .002):
            rel = br + d[:2] * s_ - np.asarray(sb['center'], float)
            if abs(rel @ u) < sb['L'] / 2 and abs(rel @ v) < sb['W'] / 2:
                br = br - d[:2] * float(pa[1])
                g_open = float(pa[2])
                break
    if st.get('f24_open') is not None:
        g_open = min(g_open, float(st['f24_open']))
    gz = max(tz + float(p.get('grasp_min_h', .010)), hs['band_top'] - float(p.get('grasp_depth', .018)))
    if p.get('hs_gz_cap') is not None:
        gz = min(gz, tz + float(p['hs_gz_cap']))
    gz += dz
    if st.get('f24_br') is not None:
        br = np.asarray(st['f24_br'], float) - d[:2] * din
        gz = float(st['f24_gz']) + dz
    if st.get('hs_gz_force') is not None:
        gz = float(st['hs_gz_force'])
    if st.get('hs_br_shift') is not None:
        br = br + np.asarray(st['hs_br_shift'], float)
    if st.get('hs_br_abs') is not None:
        br = np.asarray(st['hs_br_abs'], float)
    Rg = _rot(sign * d, lean) @ _frame((0, 0, -1), sign * d)
    T_grasp = pose([br[0], br[1], gz], Rg)
    T_pre = pose(np.r_[br, gz] - Rg[:, 0] * float(p.get('pre_h', .07)), Rg)
    T_lift = pose([br[0], br[1], tz + float(p.get('lift_h', .12))], Rg)
    base = np.array([-.3 if arm == 'left' else .3, -.45])
    tb = unit(base - br)
    lift_kind, hl_used = 'default', None
    for i_, (lh, pull) in enumerate(p.get('lift_opts', [])):
        T_try = pose(np.r_[br + tb * float(pull), tz + float(lh)], Rg)
        if _solve_multi(st, arm, T_try, [io.q[arm]] + list(SEEDS)) is not None:
            T_lift = T_try
            lift_kind = '%.2f/%.2f' % (float(lh), float(pull))
            break
        if hl and i_ == 0:
            for dl in p.get('f22_hl_leans', [-10, -20, 10, -30]):
                dl = float(dl) * (1. if lean <= 0 else -1.)
                T2 = pose([br[0], br[1], tz + float(lh)], _rot(sign * d, lean + dl) @ _frame((0, 0, -1), sign * d))
                if _solve_multi(st, arm, T2, [io.q[arm]] + list(SEEDS)) is not None:
                    T_lift, hl_used = T2, round(lean + dl, 1)
                    lift_kind = 'tilt%+d' % int(round(lean + dl))
                    break
            if hl_used is not None:
                break
    t = np.cross(d, [0, 0, 1.])
    Rh = _rot(t, 90) @ Rg
    s = np.r_[unit(sd['axis']), 0.]
    app = np.cross([0, 0, 1.], s)
    if app[1] < 0:
        app = -app
    phi = math.degrees(math.atan2(np.cross(d, app)[2], d @ app))
    off = float(p.get('hs_phi_off', 0.))
    app_yaw = math.degrees(math.atan2(app[1], app[0]))
    for yaw_max, o in p.get('hs_phi_rule', []):
        if app_yaw < float(yaw_max):
            off = float(o)
            break
    Rf = _rot([0, 0, 1], phi + off) @ Rh
    ridge = np.asarray(sd['ridge'], float)
    top = float(sd['top_z'])
    xy_h = ridge - app[:2] * float(p.get('hang_back', .005))
    stage_xy = np.asarray(p.get('stage_xy', [-.24, -.14]), float)
    over = top + float(p.get('over_h', .06))
    T_turn = pose([stage_xy[0], stage_xy[1], top + float(p.get('stage_dz', -.02))], Rh)
    T_prehang = pose(np.r_[xy_h - app[:2] * float(p.get('prehang_back', .10)), over], Rf)
    T_over = pose(np.r_[xy_h, over], Rf)
    T_hang = pose(np.r_[xy_h, top + float(p.get('hang_h', .03))], Rf)
    T_out = pose(np.r_[xy_h - app[:2] * float(p.get('retreat', .12)), top + float(p.get('hang_h', .03))], Rf)
    seq = [('grasp', T_grasp), ('lift', T_lift), ('turn', T_turn), ('prehang', T_prehang),
           ('over', T_over), ('hang', T_hang), ('out', T_out)]
    out = dict(arm=arm, sign=sign, lean=lean, seq=seq, sol=None, phi=phi + off, gz=gz, app=app.tolist(), fail='grasp_ik',
               open=g_open, lift_kind=lift_kind, f22_hl=hl_used)
    nb = int(p.get('hs_grasp_branches', 1))
    if nb > 1:
        qgs = _solve_branches(st, arm, T_grasp, [io.q[arm]] + list(SEEDS), nb)
    else:
        qg = _solve_multi(st, arm, T_grasp, [io.q[arm]] + list(SEEDS))
        qgs = [] if qg is None else [qg]
    if not qgs:
        return out
    for qg in qgs:
        qp = mv.chain[arm].dls(T_pre, qg)
        if qp is None or float(np.max(np.abs(qp - qg))) > 1.0:
            out['fail'] = 'pre_ik'
            continue
        back = mv.chain_ik(arm, [T_grasp], qp, piece=.03, rot_piece=.3)
        if back is None:
            out['fail'] = 'descend'
            continue
        sol = mv.chain_ik(arm, [T for _, T in seq[1:]], back[0][-1], piece=.05, rot_piece=.4)
        if sol is None:
            for j in range(2, len(seq) + 1):
                if mv.chain_ik(arm, [T for _, T in seq[1:j]], back[0][-1], piece=.05, rot_piece=.4) is None:
                    out['fail'] = seq[j - 1][0]
                    break
            continue
        break
    else:
        return out
    out['sol'] = [[qp]] + back + sol
    out['seq'] = [('pre', T_pre)] + seq
    out['fail'] = None
    if p.get('hs_guard', False):
        step, down = float(p.get('hs_guard_step', .005)), float(p.get('hs_guard_down', .03))
        Tg = [pose(T_hang[:3, 3] - [0, 0, step * (k + 1)], Rf) for k in range(int(round(down / step)))]
        gs = mv.chain_ik(arm, Tg, sol[4][-1], piece=.01, rot_piece=.3)
        out['guard'] = [] if gs is None else [(float(T[2, 3]), q[-1]) for T, q in zip(Tg, gs)]
    return out


def _laptop_obstacle(st, pts, tz):
    """Survey points of the open laptop (riser, base, lid) for the headset path check: the find_laptop box
    widened by 2 cm, 3-40 cm above the table, from the base front edge to just behind the lid top."""
    L = st.get('laptop')
    if L is None:
        return None
    pts = np.asarray(pts, float)
    pts = pts[np.isfinite(pts).all(1)]
    y1 = max(float(L['hinge_yz'][0]), float(L['top_yz'][0])) + .03
    m = ((pts[:, 0] > L['x_lo'] - .02) & (pts[:, 0] < L['x_hi'] + .02) & (pts[:, 1] > L['front_y'] - .005)
         & (pts[:, 1] < y1) & (pts[:, 2] > tz + .03) & (pts[:, 2] < tz + .40))
    return pts[m]


def _plan_hits(st, pl, ob):
    """Arm links / palm of a headset plan vs the laptop cloud: joint interpolation from the current command to
    'pre', then every planned piece. Returns None (clear) or dict(seg=first colliding segment, n=samples hit)."""
    p, mv, io = st['p'], st['mv'], st['io']
    if ob is None or len(ob) < 50:
        return None
    if 'collider' not in st:
        st['collider'] = Collider(io, mv.chain, margin=float(p.get('hs_coll_margin', .01)))
    col = st['collider']
    col.set_obstacles(ob)
    arm = pl['arm']
    names = [n for n, _ in pl['seq']]
    q0 = np.asarray(io.q[arm], float)
    qp = mv.unwrap(arm, np.asarray(pl['sol'][0][0], float), q0)
    k = max(2, int(np.ceil(np.max(np.abs(qp - q0)) / .05)))
    segs = [('move', [q0 + (qp - q0) * t for t in np.linspace(0, 1, k + 1)])]
    upto = p.get('hs_coll_upto', 'turn')
    for n, qs in zip(names, pl['sol']):
        segs.append((n, qs))
        if n == upto:
            break
    fing = bool(p.get('hs_coll_fingers', False))
    for n, qs in segs:
        tot = Counter()
        for q in qs:
            tot.update(col.hits(arm, np.asarray(q, float), fingers=fing))
        if sum(tot.values()) >= int(p.get('hs_coll_min', 3)):
            return dict(seg=n, n=int(sum(tot.values())), parts=dict(tot))
    return None


def _relay_plan(st, sign, lean, tgt):
    """Right-arm relay for headsets only the right arm can grasp (e.g. on the far right of the table): grasp as
    in _headset_plan, lift, carry the headset level by a pure translation so its bridge lands on ``tgt``, set it
    down, open, rise. The left arm then hangs it from there after a fresh survey."""
    p, mv, io = st['p'], st['mv'], st['io']
    hs, tz = st['headset'], st['table_z']
    d = np.r_[unit(hs['d']), 0.]
    br = np.asarray(hs['bridge'], float)
    gz = max(tz + float(p.get('grasp_min_h', .010)), hs['band_top'] - float(p.get('grasp_depth', .018)))
    if p.get('hs_gz_cap') is not None:
        gz = min(gz, tz + float(p['hs_gz_cap']))
    Rg = _rot(sign * d, lean) @ _frame((0, 0, -1), sign * d)
    sh = np.r_[np.asarray(tgt, float) - br, 0.]
    lz = tz + float(p.get('relay_lift_h', .09))
    T_grasp = pose(np.r_[br, gz], Rg)
    T_pre = pose(np.r_[br, gz] - Rg[:, 0] * float(p.get('pre_h', .07)), Rg)
    seq = [('grasp', T_grasp), ('lift', pose(np.r_[br, lz], Rg)), ('carry', pose(np.r_[br, lz] + sh, Rg)),
           ('place', pose(np.r_[br, gz + float(p.get('relay_place_dz', .012))] + sh, Rg)),
           ('up', pose(np.r_[br, lz] + sh, Rg))]
    qg = _solve_multi(st, 'right', T_grasp, [io.q['right']] + list(SEEDS))
    if qg is None:
        return None
    qp = mv.chain['right'].dls(T_pre, qg)
    if qp is None or float(np.max(np.abs(qp - qg))) > 1.0:
        return None
    sol = mv.chain_ik('right', [T for _, T in seq], qp, piece=.04, rot_piece=.3)
    if sol is None:
        return None
    return dict(pre=[qp], **{n: s_ for (n, _), s_ in zip(seq, sol)})


def _relay(ctx, st):
    """Execute the first feasible right-arm relay, then re-measure the headset. Returns actions used."""
    p, mv, io = st['p'], st['mv'], st['io']
    sol = None
    for tgt in p.get('relay_targets', [[-.02, -.14], [0., -.18], [-.06, -.18]]):
        for lean in p.get('leans', [0, -25, 25, -45, 45]):
            for sign in (1., -1.):
                sol = _relay_plan(st, sign, lean, tgt)
                if sol is not None:
                    break
            if sol is not None:
                break
        if sol is not None:
            break
    ctx.log('relay_plan', ok=sol is not None, tgt=tgt if sol is not None else None)
    if sol is None:
        return 0
    used = mv.joints_to({'right': sol['pre'][0]}, grips={'right': 1}, cap=float(p.get('cap_fast', .12)))
    used += mv.run_pieces('right', sol['grasp'], 1, cap=float(p.get('cap_slow', .06)), final_tol=.008)
    n = int(p.get('close_steps', 14))
    mv.hold('right', 0, n)
    used += n
    fin = _r(io.fingers('right'))
    for k in ('lift', 'carry', 'place'):
        used += mv.run_pieces('right', sol[k], 0, cap=float(p.get('cap_turn', .04)))
    mv.hold('right', 1, 8)
    used += 8
    used += mv.run_pieces('right', sol['up'], 1, cap=float(p.get('cap_slow', .06)))
    used += mv.joints_to({'right': mv.home_q['right']}, grips={'right': 1}, cap=float(p.get('cap_free', .18)))
    f = ctx.perception._new_frame('relay_survey')
    pts = percep.cloud(f)
    bases = [io.base_transform(a)[:2, 3] for a in io.arms]
    try:
        st['headset'] = _find_hs(ctx, st, f, pts, st['table_z'], bases)
    except ValueError as exc:
        ctx.log('relay_headset_error', error=str(exc)[:200])
    ctx.log('relay_done', fingers=fin, headset=_clean(st['headset']), used=used)
    return used


HS_AIM_PROMPT = (
    "Robot simulation. This is the wrist camera image ({w}x{h} px, pixel x to the right, y down; thin grey grid lines "
    "every 80 px are labelled) of a robot gripper hovering ~10 cm above a pair of headphones lying on a table. "
    "The gripper is about to close at the RED CROSS to pinch the headband (the thin arched band that connects the "
    "two ear cups). The table may also hold other objects (distractors); the dark V shapes at the bottom are the "
    "gripper's own fingers.\n"
    "Question 1: is the red cross directly on the headband (on the thin band itself, not on an ear cup, not on the "
    "table, not on another object)?\n"
    "Question 2: give a tight bounding box [x0, y0, x1, y1] in pixels of this image around the part of the "
    "HEADBAND that is closest to the red cross (a segment of the band about 60-150 px long; not the ear cups). "
    "If no headband is visible, box = null.\n"
    'Answer JSON only: {{"cross_on_band": true|false, "band_visible": true|false, "box": [x0,y0,x1,y1] or null, '
    '"confidence": 0-1, "reason": "few words"}}')


def _ray_plane(uv, K, T, z):
    """World points where the camera rays of pixels ``uv`` (N x 2) meet the horizontal plane z."""
    uv = np.asarray(uv, float)
    opt = np.column_stack(((uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))))
    d = (opt * np.array([1., -1., -1.])) @ T[:3, :3].T
    o = T[:3, 3]
    t = (z - o[2]) / np.where(np.abs(d[:, 2]) < 1e-6, -1e-6, d[:, 2])
    return o + d * t[:, None], t


def _f24_depth_aim(ctx, st, f, K, T, Pg, pl, cfg):
    """f24_aim: the band aim of alt.hs_aim without any model."""
    from agraph.local_vision import mask_cloud
    p = st['p']
    mn, mx = float(cfg[1]), float(cfg[2])
    a = [float(x) for x in p.get('f24_aim_win', [.004, .06, .07])]
    dep = np.asarray(f['depth'], float).squeeze()
    h, w = dep.shape[:2]
    ok = np.isfinite(dep) & (dep > .02)
    if float(pl.get('open', 1.)) >= .99:
        vv, uu = np.mgrid[0:h, 0:w]
        ok &= ~((vv >= .53 * h) & ((uu <= .21 * w) | (uu >= .79 * w)))
    W = np.asarray(mask_cloud(dep, K, T, ok), float).reshape(-1, 3)
    tz = float(st['table_z'])
    hh = W[:, 2] - tz
    C = W[(hh > a[0]) & (hh < a[1]) & (np.linalg.norm(W[:, :2] - Pg[:2], axis=1) < a[2])]
    nt = 0
    if p.get('f24_c') and len(C):
        Wt = np.asarray(mask_cloud(dep, K, T, ok & (dep > .09)), float).reshape(-1, 3)
        Wt = Wt[(Wt[:, 2] - tz > a[1]) & (Wt[:, 2] - tz < .25) & (np.linalg.norm(Wt[:, :2] - Pg[:2], axis=1) < a[2] + .02)]
        if len(Wt):
            key = lambda xy: (np.floor(xy[:, 0] / .005).astype(np.int64) + 100000) * 1000000 + np.floor(xy[:, 1] / .005).astype(np.int64) + 100000
            kt, kc = np.unique(key(Wt[:, :2])), key(C[:, :2])
            near_t = np.zeros(len(C), bool)
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    near_t |= np.isin(kc + dx * 1000000 + dy, kt)
            nt = int(near_t.sum())
            C = C[~near_t]
    if len(C) < 30:
        ctx.log('f24_aim', frame=f.get('frame'), skip='no_band', n=int(len(C)), nt=nt)
        return None
    dxy = np.linalg.norm(C[:, :2] - Pg[:2], axis=1)
    near = C[int(np.argmin(dxy))]
    loc = C[np.linalg.norm(C[:, :2] - near[:2], axis=1) < .012]
    tgt = np.median(loc[:, :2], axis=0)
    sh = tgt - Pg[:2]
    nsh = float(np.linalg.norm(sh))
    gz, ztop = None, None
    cz = C[np.linalg.norm(C[:, :2] - tgt, axis=1) < .02]
    if int(cfg[3]) and len(cz) >= 15:
        ztop = float(np.percentile(cz[:, 2], 90))
        gz_new = max(tz + float(p.get('grasp_min_h', .010)), ztop - float(p.get('grasp_depth', .018)))
        if gz_new < float(pl['gz']) - float(cfg[4]):
            gz = gz_new
    use = bool(nsh <= mx and (nsh >= mn or gz is not None))
    ctx.log('f24_aim', frame=f.get('frame'), n=int(len(C)), shift=_r(sh), d=round(nsh, 4), dmin=round(float(dxy.min()), 4),
            tgt=_r(tgt), ztop=None if ztop is None else round(ztop, 4), gz0=round(float(pl['gz']), 4),
            gz=None if gz is None else round(gz, 4), used=use)
    if p.get('f24_c') and float(pl.get('open', 1.)) >= 1.:
        base = sh if mn <= nsh <= mx else np.zeros(2)
        gzb = gz if (gz is not None and nsh <= mx) else None
        try:
            cs = _f24_corridor(ctx, st, f, dep, K, T, np.r_[Pg[:2] + base, float(pl['gz']) if gzb is None else gzb],
                               C if ztop is None else C[C[:, 2] < ztop + .01])
        except Exception as exc:
            cs = None
            ctx.log('f24_c', skip='error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
        if cs is not None:
            st['f24_c_sh'] = base + cs
            return base + cs, gzb
    if nsh > mx:
        return None
    if nsh < mn:
        return None if gz is None else (np.zeros(2), gz)
    return sh, gz


def _f24_dbg(ctx, st, arm, tag):
    if not st['p'].get('f24_dbg'):
        return
    try:
        f = ctx.perception._new_frame('f24_' + tag)
        fw = ctx.perception._new_frame('f24_' + tag + '_w', wrist=arm)
        ctx.log('f24_dbg', tag=tag, frame=f.get('frame'), wframe=fw.get('frame'), tcp=_r(st['io'].tcp(arm)[:3, 3]))
    except Exception as exc:
        ctx.log('f24_dbg', tag=tag, error=f'{type(exc).__name__}: {str(exc)[:120]}')


def _f24_corridor(ctx, st, f, dep, K, T, Pa, B):
    """f24_c: room for the open hand beside the pinch."""
    from agraph.local_vision import mask_cloud
    p = st['p']
    clear, smax, smin, hmin, nw, lo, hi, nmin, bgap, fin, clear_l = [float(x) for x in p.get(
        'f24_c_cfg', [.075, .03, .008, .045, .012, .012, .10, 400, .008, .042, .056])]
    if st.get('hs_late'):
        clear = clear_l
    h, w = dep.shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    ok = np.isfinite(dep) & (dep > .09) & ~((vv >= .53 * h) & ((uu <= .21 * w) | (uu >= .79 * w)))
    Q = np.asarray(mask_cloud(dep, K, T, ok), float).reshape(-1, 3) - Pa
    T = np.asarray(T, float)
    c = T[:3, 0].copy()
    a = -T[:3, 2] * np.cos(np.radians(29.6)) + T[:3, 1] * np.sin(np.radians(29.6))
    dv = unit(st['headset']['d'])
    ca = float(c[:2] @ dv)
    if abs(ca) < .9:
        ctx.log('f24_c', frame=f.get('frame'), skip='axis', ca=round(ca, 3))
        return None
    if ca < 0:
        c = -c
    n = np.cross(c, a)
    xa, xc, xn = Q @ a, Q @ c, Q @ n
    m = (xa > -.10) & (xa < -hmin) & (np.abs(xn) < nw)
    D = []
    for side in (1., -1.):
        s_ = m & (side * xc > lo) & (side * xc < hi)
        D.append(float(np.percentile(side * xc[s_], 1)) if int(s_.sum()) >= nmin else None)
    Do, Di = D
    e = 0.
    Bq = np.asarray(B, float).reshape(-1, 3) - Pa
    bc = np.sort((Bq @ c)[np.abs(Bq @ n) < nw])
    for x in bc[bc > -.004]:
        if x - e > .004 or x > .06:
            break
        e = float(x)
    cap = min(smax, fin - e - bgap)
    s = 0.
    if Do is not None and Do < clear:
        s = min(clear - Do, cap)
        if Di is not None:
            s = min(s, (Di - Do) / 2.)
    use = bool(s >= smin)
    ctx.log('f24_c', frame=f.get('frame'), Do=None if Do is None else round(Do, 4), Di=None if Di is None else round(Di, 4),
            edge=round(e, 4), cap=round(cap, 4), s=round(max(s, 0.), 4), ca=round(ca, 3), late=bool(st.get('hs_late')),
            used=use)
    if not use:
        return None
    st['f24_c_s'] = float(s)
    return -dv * s


def _hs_aim(ctx, st, arm, pl, cfg):
    from PIL import Image, ImageDraw
    from agraph.vendor.perception_geometry import project
    src, mn, mx = str(cfg[0]), float(cfg[1]), float(cfg[2])
    io = st['io']
    f = ctx.perception._new_frame('hs_aim', wrist=arm)
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    Pg = np.asarray(dict(pl['seq'])['grasp'][:3, 3], float)
    uv0 = project(Pg[None], K, T)
    rgb = np.asarray(f['rgb'])
    h, w = rgb.shape[:2]
    if not len(uv0) or not (0 <= uv0[0][0] < w and 0 <= uv0[0][1] < h):
        ctx.log('hs_aim', frame=f.get('frame'), skip='pinch_off_image')
        return None
    u0, v0 = (float(x) for x in uv0[0])
    if st['p'].get('f24_aim'):
        return _f24_depth_aim(ctx, st, f, K, T, Pg, pl, cfg)
    mask, box, ans = None, None, None
    if src == 'api':
        im = Image.fromarray(rgb.copy())
        dr = ImageDraw.Draw(im)
        for x in range(80, w, 80):
            dr.line([(x, 0), (x, h)], fill=(150, 150, 150), width=1)
            dr.text((x + 2, 2), str(x), fill=(255, 255, 0))
        for y in range(80, h, 80):
            dr.line([(0, y), (w, y)], fill=(150, 150, 150), width=1)
            dr.text((2, y + 2), str(y), fill=(255, 255, 0))
        dr.line([(u0 - 12, v0), (u0 + 12, v0)], fill=(255, 0, 0), width=3)
        dr.line([(u0, v0 - 12), (u0, v0 + 12)], fill=(255, 0, 0), width=3)
        path = f['directory'] / 'hs_aim.png'
        im.save(path)
        try:
            ans = ctx.agent.ask('hs_band_aim', HS_AIM_PROMPT.format(w=w, h=h), images=[str(path)],
                                schema={'type': 'object', 'required': ['cross_on_band', 'box']})
        except Exception as exc:
            ctx.log('hs_aim', frame=f.get('frame'), skip='api_error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
            return None
        ctx.log('hs_aim_api', frame=f.get('frame'), uv=[round(u0), round(v0)], on=ans.get('cross_on_band'),
                vis=ans.get('band_visible'), box=ans.get('box'), conf=ans.get('confidence'),
                reason=str(ans.get('reason', ''))[:100])
        b = ans.get('box')
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            return None
        try:
            box = [float(np.clip(float(b[0]), 0, w - 1)), float(np.clip(float(b[1]), 0, h - 1)),
                   float(np.clip(float(b[2]), 0, w - 1)), float(np.clip(float(b[3]), 0, h - 1))]
        except (TypeError, ValueError):
            return None
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            return None
        try:
            mask, score, _ = ctx.perception.segmenter.segment(f['png'], f['rgb_sha256'], box)
        except Exception as exc:
            ctx.log('hs_aim', frame=f.get('frame'), skip='sam_error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
            return None
        bm = np.zeros_like(mask)
        bm[int(box[1]):int(box[3]) + 1, int(box[0]):int(box[2]) + 1] = True
        mask = mask & bm
    else:
        from agraph.local_vision import Sam3Client
        try:
            dets = Sam3Client(timeout=60).detect(rgb, ['headband'], min_score=float(cfg[6]) if len(cfg) > 6 else .3)
        except Exception as exc:
            ctx.log('hs_aim', frame=f.get('frame'), skip='sam3_error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
            return None
        best = None
        for d in dets:
            vv, uu = np.nonzero(d['mask'])
            if len(uu) < 30:
                continue
            dd = float(np.min(np.hypot(uu - u0, vv - v0)))
            if best is None or dd < best[0]:
                best = (dd, d['mask'], float(d['score']))
        ctx.log('hs_aim_sam3', frame=f.get('frame'), uv=[round(u0), round(v0)], n=len(dets),
                best=None if best is None else [round(best[0], 1), round(best[2], 3)])
        if best is None:
            return None
        mask = best[1]
    vv, uu = np.nonzero(mask)
    if len(uu) < 30:
        ctx.log('hs_aim', frame=f.get('frame'), skip='small_mask', n=int(len(uu)))
        return None
    if float(np.min(np.hypot(uu - u0, vv - v0))) < 4. and src != 'api':
        ctx.log('hs_aim', frame=f.get('frame'), skip='on_band')
        return None
    sel = np.linspace(0, len(uu) - 1, min(len(uu), 3000)).astype(int)
    zp = float(pl['gz']) + float(cfg[5])
    W, t = _ray_plane(np.column_stack((uu[sel], vv[sel])), K, T, zp)
    W = W[t > 0]
    if not len(W):
        return None
    dxy = np.linalg.norm(W[:, :2] - Pg[:2], axis=1)
    near = W[np.argmin(dxy)]
    loc = W[np.linalg.norm(W[:, :2] - near[:2], axis=1) < .012]
    tgt = np.median(loc[:, :2], axis=0)
    sh = tgt - Pg[:2]
    gz = None
    if int(cfg[3]):
        try:
            from agraph.local_vision import mask_cloud
            c = mask_cloud(np.asarray(f['depth']), K, T, mask)
            c = c[np.linalg.norm(c[:, :2] - tgt, axis=1) < .02]
            if len(c) >= 15:
                ztop = float(np.percentile(c[:, 2], 90))
                gz_new = max(st['table_z'] + float(st['p'].get('grasp_min_h', .010)),
                             ztop - float(st['p'].get('grasp_depth', .018)))
                if gz_new < float(pl['gz']) - float(cfg[4]):
                    gz = gz_new
                ctx.log('hs_aim_z', ztop=round(ztop, 4), n=int(len(c)), gz0=round(float(pl['gz']), 4),
                        gz=None if gz is None else round(gz, 4))
        except Exception as exc:
            ctx.log('hs_aim_z', error=f'{type(exc).__name__}: {str(exc)[:160]}')
    nsh = float(np.linalg.norm(sh))
    ctx.log('hs_aim', frame=f.get('frame'), src=src, n=int(len(uu)), shift=_r(sh), d=round(nsh, 4), zp=round(zp, 4),
            tgt=_r(tgt))
    if nsh > mx:
        return None
    if nsh < mn:
        return None if gz is None else (np.zeros(2), gz)
    return sh, gz


def _hs_touch(ctx, st, arm, pl, cfg):
    """alt.hs_touch [start above gz, step, lag, floor below tz, pinch below touch, max above gz, min remaining, close
    steps]: ft7 reads thin bands 1-2 cm high (head and wrist alike), so feel the band top instead. From above the
    planned pinch, close the jaw and step the closed fingertips straight down; the first step where the encoder TCP
    stays > lag above the command is the contact height. Returns (new pinch z or None, actions). The hand ends
    ``start`` above the old pinch with the jaw open, i.e. back on the planned approach line."""
    p, mv, io = st['p'], st['mv'], st['io']
    tz, gz = st['table_z'], float(pl['gz'])
    Tg = dict(pl['seq'])['grasp']
    R, xy = Tg[:3, :3], Tg[:2, 3]
    z0 = gz + float(cfg[0])
    used = mv.line(arm, pose([xy[0], xy[1], z0], R), 0, cap=float(p.get('cap_slow', .06)), final_tol=.006, settle=3)
    mv.hold(arm, 0, int(cfg[7]))
    used += int(cfg[7])
    zf, step, lag = tz - float(cfg[3]), float(cfg[1]), float(cfg[2])
    q, z, touch, trace = np.asarray(io.q[arm], float), z0, None, []
    ze_prev, slow = float(io.tcp(arm)[2, 3]), 0
    k = 0
    while True:
        if z > zf + 1e-6:
            z = max(zf, z - step)
            qn = mv.solve_near(arm, pose([xy[0], xy[1], z], R), q, allow_native=False, max_jump=.3)
            if qn is None:
                break
            q = qn
            io.q[arm] = q
        mv._act()
        used += 1
        k += 1
        ze = float(io.tcp(arm)[2, 3])
        trace.append(round(ze_prev - ze, 4))
        if k >= 3 and ze_prev - ze < lag:
            slow += 1
            if slow >= 2:
                touch = ze
                break
        else:
            slow = 0
        ze_prev = ze
        if k > 60:
            break
    if touch is not None and touch - z < .002:
        touch = None
    touch_floor = float(io.tcp(arm)[2, 3]) if touch is None else None
    if touch is not None:
        qs = mv.solve_near(arm, pose([xy[0], xy[1], float(io.tcp(arm)[2, 3])], R), q, allow_native=False, max_jump=.3)
        if qs is not None:
            io.q[arm] = qs
    used += mv.line(arm, pose([xy[0], xy[1], z0], R), 0, cap=float(p.get('cap_slow', .06)), final_tol=.006, settle=2)
    gz_new, raw = None, touch
    if touch is not None and touch < tz + float(cfg[8]):
        touch = None
    if touch is not None and not (len(cfg) > 9 and cfg[9]):
        g = max(tz + float(p.get('grasp_min_h', .010)), touch - float(cfg[4]))
        if g < gz + float(cfg[5]):
            gz_new = g
    ctx.log('hs_touch', gz0=round(gz, 4), tz=round(tz, 4), touch=None if raw is None else round(raw, 4), band=touch is not None,
            floor=None if touch_floor is None else round(touch_floor, 4), gz=None if gz_new is None else round(gz_new, 4),
            dz=trace[-12:], used=used)
    return gz_new, used


def _held_vis(ctx, arm):
    try:
        return ctx.skills._jaw_contact(arm)
    except Exception as exc:
        ctx.log('held_vis_error', arm=arm, error=f'{type(exc).__name__}: {str(exc)[:120]}')
        return None


def _hang_probe(ctx, st, pl, arm):
    """The held headset is held up at the hang pose (encoder TCP above the plan): the band sits on the flank of
    the saddle (ridge estimate off along the approach). Lift, shift along the approach by the next offset and
    lower again; keep the first offset where the hand gets down to the hang height (else the lowest one)."""
    p, mv, io = st['p'], st['mv'], st['io']
    T_h = dict(pl['seq'])['hang']
    z_h = float(T_h[2, 3])
    err0 = float(io.tcp(arm)[2, 3]) - z_h
    used = 0
    if err0 < float(p.get('probe_err', .008)) or mv.remaining() < mv.reserve + 200:
        return used
    app = np.r_[np.asarray(pl['app'], float)[:2], 0.]
    cap = float(p.get('cap_hang', .04))
    lift = float(p.get('probe_lift', .03))
    tried = [(0., err0)]
    best = (err0, 0.)
    try:
        for off in p.get('probe_offs', [.012, -.012, .024, -.024]):
            P = io.tcp(arm)[:3, 3]
            used += mv.line(arm, pose(P + [0, 0, max(0., z_h + lift - P[2])], T_h[:3, :3]), 0, cap=cap, final_tol=.008)
            used += mv.line(arm, pose(T_h[:3, 3] + app * off + [0, 0, lift], T_h[:3, :3]), 0, cap=cap, final_tol=.008)
            used += mv.line(arm, pose(T_h[:3, 3] + app * off, T_h[:3, :3]), 0, cap=cap, final_tol=.006, settle=4)
            e = float(io.tcp(arm)[2, 3]) - z_h
            tried.append((off, round(e, 4)))
            if e < best[0]:
                best = (e, off)
            if e < float(p.get('probe_ok', .005)):
                break
        if tried[-1][0] != best[1]:
            P = io.tcp(arm)[:3, 3]
            used += mv.line(arm, pose(P + [0, 0, max(0., z_h + lift - P[2])], T_h[:3, :3]), 0, cap=cap, final_tol=.008)
            used += mv.line(arm, pose(T_h[:3, 3] + app * best[1] + [0, 0, lift], T_h[:3, :3]), 0, cap=cap, final_tol=.008)
            used += mv.line(arm, pose(T_h[:3, 3] + app * best[1], T_h[:3, :3]), 0, cap=cap, final_tol=.006, settle=4)
    except IKFailure as exc:
        ctx.log('hang_probe_fail', error=str(exc)[:200])
    ctx.log('hang_probe', tried=tried, best=best[1], fingers=_r(io.fingers(arm)), used=used)
    return used


def _headset(ctx):
    st = _st(ctx)
    p, mv, io = st['p'], st['mv'], st['io']
    dx = p.get('hs_defer_x')
    ndx, lfx = p.get('f22_hs_defer_dx'), p.get('lid_first_x')
    near = bool(ndx is not None and st.get('headset') and 'laptop' in st and
                float(st['laptop']['x_lo']) - float(ndx) < float(st['headset']['bridge'][0]) <= (9. if lfx is None else float(lfx)))
    if near and not st.get('hs_late'):
        st['hs_deferred'] = True
        ctx.log('headset_deferred', bridge=_r(st['headset']['bridge']), f22_near=True)
        return NodeResult(FAIL, 'headset_deferred', dict(actions=0))
    if dx is not None and not st.get('hs_late') and st.get('headset') and float(st['headset']['bridge'][0]) > float(dx):
        st['hs_deferred'] = True
        ctx.log('headset_deferred', bridge=_r(st['headset']['bridge']))
        return NodeResult(FAIL, 'headset_deferred', dict(actions=0))
    used = 0
    rel = float(p.get('release_grip', .4))
    if st.pop('f24_blocked', None):
        st.pop('hs_adj', None)
    for k in ('f24_open', 'f24_br', 'f24_gz', 'f24_c_s', 'f24_c_sh'):
        st.pop(k, None)
    for attempt in range(int(p.get('grasp_attempts', 2))):
        if attempt:
            st['hs_adj'] = tuple(p.get('slip_adj', [-.010, 0.]) if st.get('hs_slipped') else p.get('retry_adj', [-.006, .006]))
        if st.get('f24_blocked'):
            zb = p.get('f24_z_adj', [0., .012, .55])
            st['hs_adj'] = (float(zb[0]), float(zb[1]))
            st['f24_open'] = float(zb[2])
        elif attempt and st.get('f24_c_sh') is not None:
            st['hs_br_shift'] = st['f24_c_sh']
        t0 = time.time()
        plans = []
        for arm in ('left', 'right'):
            for lean in p.get('leans', [0, -25, 25, -45, 45]):
                for sign in (1., -1.):
                    pl = _headset_plan(ctx, st, arm, sign, lean)
                    if (pl['sol'] is not None and lean and p.get('hs_lap_guard') and not st.get('hs_late')
                            and not st.get('relayed')):
                        hit = _plan_hits(st, pl, st.get('lap_ob'))
                        if hit is not None:
                            ctx.log('headset_lap_coll', arm=arm, sign=sign, lean=lean, **hit)
                            pl = dict(pl, sol=None, fail='lap_coll')
                    plans.append(pl)
                    if pl['sol'] is not None or time.time() - t0 > float(p.get('plan_seconds', 60)):
                        break
                if plans[-1]['sol'] is not None or time.time() - t0 > float(p.get('plan_seconds', 60)):
                    break
            if plans[-1]['sol'] is not None:
                break
        if attempt and st.get('f24_c_sh') is not None:
            st.pop('hs_br_shift', None)
        ok = [pl for pl in plans if pl['sol'] is not None]
        ctx.log('headset_plan', attempt=attempt, seconds=round(time.time() - t0, 2),
                tried=[(pl['arm'], pl['sign'], pl['lean'], pl['fail']) for pl in plans],
                phi=[round(pl['phi'], 1) for pl in plans], gz=round(plans[0]['gz'], 4), app=_r(plans[0]['app']))
        if (attempt == 0 and p.get('hs_defer_ik', False) and not st.get('hs_late')
                and plans[0]['fail'] in ('pre_ik', 'grasp_ik')):
            st['hs_deferred'] = True
            ctx.log('headset_deferred', bridge=_r(st['headset']['bridge']), fail=plans[0]['fail'])
            return NodeResult(FAIL, 'headset_deferred', dict(actions=used))
        if not ok and p.get('hs_late_relay', False) and not st.get('hs_late'):
            st['hs_deferred'] = True
            ctx.log('headset_deferred', bridge=_r(st['headset']['bridge']), fail=plans[0]['fail'])
            return NodeResult(FAIL, 'headset_deferred', dict(actions=used))
        relay = p.get('hs_relay', False) or (p.get('hs_late_relay', False) and st.get('hs_late')
                                             and mv.remaining() >= int(p.get('hs_relay_min', 230)))
        if not ok and relay and not st.get('relayed'):
            st['relayed'] = True
            st.pop('f24_br', None)
            st.pop('f24_gz', None)
            try:
                used += _relay(ctx, st)
            except (IKFailure, OutOfActions) as exc:
                ctx.log('relay_exec_error', error=f'{type(exc).__name__}: {str(exc)[:300]}', used=used)
                return NodeResult(FAIL, 'relay_exec_error', dict(actions=used))
            plans = []
            for lean in p.get('leans', [0, -25, 25, -45, 45]):
                for sign in (1., -1.):
                    plans.append(_headset_plan(ctx, st, 'left', sign, lean))
                    if plans[-1]['sol'] is not None:
                        break
                if plans[-1]['sol'] is not None:
                    break
            ok = [pl for pl in plans if pl['sol'] is not None]
            ctx.log('headset_plan_relay', tried=[(pl['arm'], pl['sign'], pl['lean'], pl['fail']) for pl in plans])
        if not ok:
            return NodeResult(FAIL, 'no_headset_plan', dict(tried=len(plans), actions=used))
        pl = ok[0]
        arm = pl['arm']
        sol = dict(zip([n for n, _ in pl['seq']], pl['sol']))
        try:
            go = float(pl.get('open', 1.))
            if go < 1:
                ctx.log('hs_plate_adj', open=go, bridge=_r(pl['seq'][1][1][:2, 3]))
            used += mv.joints_to({arm: sol['pre'][0]}, grips={arm: go}, cap=float(p.get('cap_fast', .12)))
            aim = p.get('hs_aim')
            if aim and not attempt and (not st.get('hs_aimed') or p.get('f24_aim')):
                st['hs_aimed'] = True
                try:
                    res = _hs_aim(ctx, st, arm, pl, aim)
                except Exception as exc:
                    res = None
                    ctx.log('hs_aim', skip='error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
                if res is not None:
                    st['hs_br_shift'] = res[0]
                    if res[1] is not None:
                        st['hs_gz_force'] = res[1]
                    try:
                        pl2 = _headset_plan(ctx, st, arm, pl['sign'], pl['lean'])
                    finally:
                        st.pop('hs_br_shift', None)
                        st.pop('hs_gz_force', None)
                    ctx.log('hs_aim_plan', fail=pl2['fail'], gz=round(float(pl2['gz']), 4))
                    if pl2['sol'] is None:
                        st.pop('f24_c_s', None)
                        st.pop('f24_c_sh', None)
                    if pl2['sol'] is not None:
                        pl, sol = pl2, dict(zip([n for n, _ in pl2['seq']], pl2['sol']))
                        go = float(pl.get('open', 1.))
                        used += mv.joints_to({arm: sol['pre'][0]}, grips={arm: go}, cap=float(p.get('cap_slow', .06)))
            tc = p.get('hs_touch')
            if (tc and not attempt and not st.get('hs_touched') and abs(float(pl['lean'])) < 1
                    and (not (len(tc) > 10 and tc[10]) or st.get('hs_clamped'))
                    and mv.remaining() >= mv.reserve + int(tc[6])):
                st['hs_touched'] = True
                try:
                    gz_t, u = _hs_touch(ctx, st, arm, pl, tc)
                    used += u
                except IKFailure as exc:
                    gz_t = None
                    ctx.log('hs_touch', skip='ik', error=str(exc)[:160])
                if gz_t is not None:
                    Tg = dict(pl['seq'])['grasp']
                    st['hs_gz_force'] = gz_t
                    st['hs_br_abs'] = Tg[:2, 3].copy()
                    try:
                        pl2 = _headset_plan(ctx, st, arm, pl['sign'], pl['lean'])
                    finally:
                        st.pop('hs_gz_force', None)
                        st.pop('hs_br_abs', None)
                    ctx.log('hs_touch_plan', fail=pl2['fail'], gz=round(float(pl2['gz']), 4))
                    if pl2['sol'] is not None:
                        pl, sol = pl2, dict(zip([n for n, _ in pl2['seq']], pl2['sol']))
                        go = float(pl.get('open', 1.))
                mv.hold(arm, go, int(p.get('open_steps', 6)))
                used += int(p.get('open_steps', 6))
                used += mv.joints_to({arm: sol['pre'][0]}, grips={arm: go}, cap=float(p.get('cap_slow', .06)))
            _f24_dbg(ctx, st, arm, 'pre')
            used += mv.run_pieces(arm, sol['grasp'], go, cap=float(p.get('cap_slow', .06)), final_tol=.008)
            _f24_dbg(ctx, st, arm, 'down')
            if p.get('f24_z'):
                zt = float(io.tcp(arm)[2, 3])
                blk = zt - float(pl['gz']) >= float(p.get('f24_z_min', .02))
                ctx.log('f24_desc', attempt=attempt, dz=round(zt - float(pl['gz']), 4), lean=pl['lean'], open=go,
                        late=bool(st.get('hs_late')), c_s=st.get('f24_c_s'))
                if (blk and not st.get('f24_blocked') and not st.get('f24_c_s')
                        and attempt + 1 < int(p.get('grasp_attempts', 2))):
                    nb = int(st.get('f24_z_n', 0))
                    st['f24_z_n'] = nb + 1
                    ctx.log('f24_z', attempt=attempt, n=nb, tcp_z=round(zt, 4), gz=round(float(pl['gz']), 4),
                            lean=pl['lean'], open=go, late=bool(st.get('hs_late')))
                    st['f24_blocked'] = True
                    st['f24_br'] = np.asarray(dict(pl['seq'])['grasp'][:2, 3], float).copy()
                    st['f24_gz'] = float(pl['gz'])
                    used += mv.joints_to({arm: sol['pre'][0]}, grips={arm: go}, cap=float(p.get('cap_slow', .06)))
                    continue
            n = int(p.get('close_steps', 14))
            mv.hold(arm, 0, n)
            used += n
            _f24_dbg(ctx, st, arm, 'closed')
            fin = _held_vis(ctx, arm)
            if fin is not False:
                if not p.get('hs_slip_retry', False):
                    break
                fin_closed = fin
                used += mv.run_pieces(arm, sol['lift'], 0, cap=float(p.get('cap_slow', .06)))
                fin = _held_vis(ctx, arm)
                if fin is not False:
                    st['hs_lifted'] = True
                    break
                st['hs_slipped'] = True
            ctx.log('headset_empty', attempt=attempt, fingers=fin, slipped=bool(st.get('hs_slipped')))
            mv.hold(arm, 1, 6)
            used += 6 + mv.joints_to({arm: sol['pre'][0]}, grips={arm: 1}, cap=float(p.get('cap_slow', .06)))
        except (IKFailure, OutOfActions) as exc:
            ctx.log('headset_exec_error', error=f'{type(exc).__name__}: {str(exc)[:300]}', used=used)
            return NodeResult(FAIL, 'headset_exec_error', dict(actions=used))
    else:
        return NodeResult(FAIL, 'headset_not_held', dict(actions=used))
    try:
        if not st.get('hs_lifted'):
            fin_closed = fin
            used += mv.run_pieces(arm, sol['lift'], 0, cap=float(p.get('cap_slow', .06)))
        thr = p.get('hs_miss_defer')
        if thr is not None and not st.get('hs_late') and st.get('survey_frame') is not None:
            try:
                fc = ctx.perception._new_frame('hs_lift_check')
                frac, npx = percep.headset_left(st['survey_frame'], fc, st['headset'], st['table_z'])
            except Exception as exc:
                frac, npx = None, 0
                ctx.log('hs_lift_check_error', error=f'{type(exc).__name__}: {str(exc)[:120]}')
            ctx.log('hs_lift_check', frame=fc.get('frame') if npx else None, frac=frac, n=npx)
            if frac is not None and frac > float(thr):
                mv.hold(arm, 1, 6)
                used += 6
                st['hs_deferred'] = st['hs_missed'] = True
                ctx.log('headset_missed', frac=round(frac, 3), used=used)
                return NodeResult(FAIL, 'headset_missed', dict(actions=used))
        _f24_dbg(ctx, st, arm, 'lift')
        fin_lift = _held_vis(ctx, arm)
        ctx.log('headset_grasp', arm=arm, fingers_closed=fin_closed, fingers_lift=fin_lift, used=used,
                tcp=_r(io.tcp(arm)[:3, 3]))
        if p.get('f22_hl') and st.get('hs_late'):
            if pl.get('f22_hl') is not None:
                ctx.log('f22_hl', lean=pl['lean'], lift_lean=pl['f22_hl'], fingers=_r(io.fingers(arm)))
            ctx.log('f22_hl_lift', kind=pl.get('lift_kind'), lean=pl['lean'], fingers=_r(io.fingers(arm)))
        mr = p.get('hs_miss_regrasp')
        missed = False
        if (mr is not None and st.get('survey_frame') is not None and not st.get('hs_regrasped')
                and not st.get('hs_late')):
            try:
                fc = ctx.perception._new_frame('hs_miss_check')
                frac, npx = percep.headset_left(st['survey_frame'], fc, st['headset'], st['table_z'])
            except Exception as exc:
                frac, npx, fc = None, 0, {}
                ctx.log('hs_miss_check_error', error=f'{type(exc).__name__}: {str(exc)[:120]}')
            missed = frac is not None and frac > float(mr)
            ctx.log('hs_miss_check', frame=fc.get('frame'), frac=None if frac is None else round(frac, 3), n=npx,
                    missed=missed)
        rg = p.get('hs_regrasp')
        if (fin_lift is False or missed) and rg and not st.get('hs_regrasped') and mv.remaining() >= int(rg[2]):
            st['hs_regrasped'] = True
            mv.hold(arm, 1, 6)
            used += 6
            st['hs_gz_force'] = max(st['table_z'] + float(rg[1]), float(pl['gz']) + float(rg[0]))
            if p.get('hs_regrasp_keep_xy'):
                st['hs_br_abs'] = dict(pl['seq'])['grasp'][:2, 3].copy()
            try:
                pl2 = _headset_plan(ctx, st, arm, pl['sign'], pl['lean'])
            finally:
                st.pop('hs_gz_force', None)
                st.pop('hs_br_abs', None)
            ctx.log('hs_regrasp_plan', gz=round(pl2['gz'], 4), gz0=round(float(pl['gz']), 4), fail=pl2['fail'])
            if pl2['sol'] is not None:
                sol2 = dict(zip([n for n, _ in pl2['seq']], pl2['sol']))
                go = float(pl2.get('open', 1.))
                used += mv.joints_to({arm: sol2['pre'][0]}, grips={arm: go}, cap=float(p.get('cap_slow', .06)))
                if p.get('hs_regrasp_reaim') and p.get('hs_aim'):
                    try:
                        res = _hs_aim(ctx, st, arm, pl2, p['hs_aim'])
                    except Exception as exc:
                        res = None
                        ctx.log('hs_reaim', skip='error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
                    if res is not None and float(np.linalg.norm(res[0])) > 0:
                        st['hs_br_abs'] = dict(pl2['seq'])['grasp'][:2, 3] + np.asarray(res[0], float)
                        st['hs_gz_force'] = float(pl2['gz']) if res[1] is None else min(float(pl2['gz']), float(res[1]))
                        try:
                            pl3 = _headset_plan(ctx, st, arm, pl['sign'], pl['lean'])
                        finally:
                            st.pop('hs_gz_force', None)
                            st.pop('hs_br_abs', None)
                        ctx.log('hs_reaim_plan', fail=pl3['fail'], shift=_r(res[0]))
                        if pl3['sol'] is not None:
                            pl2, sol2 = pl3, dict(zip([n for n, _ in pl3['seq']], pl3['sol']))
                            used += mv.joints_to({arm: sol2['pre'][0]}, grips={arm: go}, cap=float(p.get('cap_slow', .06)))
                used += mv.run_pieces(arm, sol2['grasp'], go, cap=float(p.get('cap_slow', .06)), final_tol=.008)
                n = int(p.get('close_steps', 14))
                mv.hold(arm, 0, n)
                used += n
                used += mv.run_pieces(arm, sol2['lift'], 0, cap=float(p.get('cap_slow', .06)))
                pl, sol = pl2, sol2
                fin_lift = _held_vis(ctx, arm)
            else:
                mv.hold(arm, 0, 6)
                used += 6
            ctx.log('hs_regrasp', fingers_lift=fin_lift, used=used, tcp=_r(io.tcp(arm)[:3, 3]))
        if fin_lift is False and p.get('hs_lift_defer', False):
            mv.hold(arm, 1, 6)
            used += 6
            if st.get('hs_late'):
                return NodeResult(FAIL, 'headset_missed_late', dict(actions=used))
            used += mv.joints_to({arm: mv.home_q[arm]}, grips={arm: 1}, cap=float(p.get('cap_free', .18)))
            st['hs_deferred'] = st['hs_missed'] = True
            ctx.log('headset_missed', src='wrist_lift', used=used)
            return NodeResult(FAIL, 'headset_missed', dict(actions=used))
        used += mv.run_pieces(arm, sol['turn'], 0, cap=float(p.get('cap_turn', .04)))
        if p.get('hs_snap', False):
            try:
                fo = ctx.perception._new_frame('hs_turn')
                ctx.log('hs_snap', at='turn', frame=fo.get('frame'), tcp=_r(io.tcp(arm)[:3, 3]),
                        R=_r(io.tcp(arm)[:3, :3]))
            except Exception as exc:
                ctx.log('hs_snap_error', error=str(exc)[:160])
        used += mv.run_pieces(arm, sol['prehang'], 0, cap=float(p.get('cap_turn', .04)))
        used += mv.run_pieces(arm, sol['over'], 0, cap=float(p.get('cap_slow', .06)))
        n = int(p.get('settle_swing', 10))
        mv.hold(arm, 0, n)
        used += n
        if p.get('hs_snap', False):
            try:
                fo = ctx.perception._new_frame('hs_over')
                ctx.log('hs_snap', at='over', frame=fo.get('frame'), tcp=_r(io.tcp(arm)[:3, 3]))
            except Exception as exc:
                ctx.log('hs_snap_error', error=str(exc)[:160])
        used += mv.run_pieces(arm, sol['hang'], 0, cap=float(p.get('cap_hang', .04)), final_tol=.008)
        ctx.log('headset_at_hang', fingers=_r(io.fingers(arm)), tcp=_r(io.tcp(arm)[:3, 3]), used=used)
        if p.get('hs_snap', False):
            try:
                fo = ctx.perception._new_frame('hs_hang')
                ctx.log('hs_snap', at='hang', frame=fo.get('frame'), tcp=_r(io.tcp(arm)[:3, 3]))
            except Exception as exc:
                ctx.log('hs_snap_error', error=str(exc)[:160])
        if p.get('hs_probe', False):
            used += _hang_probe(ctx, st, pl, arm)
        if pl.get('guard'):
            z_err = 0.
            for k, (zc, q) in enumerate(pl['guard']):
                used += mv.run_pieces(arm, [q], 0, cap=float(p.get('cap_guard', .02)), final_tol=.004,
                                      settle=int(p.get('guard_settle', 3)))
                z_err = float(io.tcp(arm)[2, 3]) - zc
                if z_err > float(p.get('hs_guard_err', .004)):
                    break
            ctx.log('headset_guard', steps=k + 1, z_err=round(z_err, 4), fingers=_r(io.fingers(arm)),
                    tcp=_r(io.tcp(arm)[:3, 3]), used=used)
        n = int(p.get('release_steps', 12))
        mv.hold(arm, rel, n)
        used += n
        used += mv.run_pieces(arm, sol['out'], rel, cap=float(p.get('cap_slow', .06)))
    except (IKFailure, OutOfActions) as exc:
        ctx.log('headset_exec_error', error=f'{type(exc).__name__}: {str(exc)[:300]}', used=used)
        return NodeResult(FAIL, 'headset_exec_error', dict(actions=used))
    return NodeResult(PASS, None, dict(actions=used, arm=arm))


def _lid_plan(st, arm='right', x_off=0., behind=None, pre_dz=None):
    """Close the lid with a hook: hand pointing forward and tilted down (closing axis along x, fingers closed),
    fingertips dropped in just behind the lid top edge, then swept forward/down along a circle around the
    measured hinge until the lid lies on the base. Tries a few tilts."""
    p, mv, io = st['p'], st['mv'], st['io']
    L = st['laptop']
    yh, zh = L['hinge_yz']
    ty, tz_ = L['top_yz']
    x_t = (L['x_lo'] + L['x_hi']) / 2 + float(p.get('lid_x_off', 0.))
    if x_off:
        x_t = float(np.clip(x_t + x_off, L['x_lo'] + .025, L['x_hi'] - .025))
    out = dict(arm=arm, sol=None, fail='no_tilt', x_t=x_t, r=0., angs=[])
    for tilt in p.get('lid_tilts', [45, 35, 55]):
        tr = math.radians(tilt)
        R = _frame((0, math.cos(tr), -math.sin(tr)), (1, 0, 0))
        ys, zs = ty + float(p.get('lid_behind', .03) if behind is None else behind), tz_ - float(p.get('lid_hook_depth', .012))
        r0 = math.hypot(ys - yh, zs - zh)
        a_s = math.degrees(math.atan2(zs - zh, ys - yh))
        r1 = float(p.get('lid_r_end_frac', .8)) * L['lid_len']
        z1 = float(p.get('lid_press_off', .016))
        a_end = float(p.get('lid_end_deg', 178))
        angs = list(np.arange(a_s, a_end, float(p.get('lid_step_deg', 10)))) + [a_end]
        sweep = []
        for a in angs:
            f = (a - a_s) / max(a_end - a_s, 1e-6)
            rr = r0 + (r1 - r0) * f
            ar = math.radians(a)
            n = np.array([math.sin(ar), -math.cos(ar)])
            y, z = np.array([yh, zh]) + rr * np.array([math.cos(ar), math.sin(ar)]) + f * z1 * n
            sweep.append(pose([x_t, y, z], R))
        T_pre = sweep[0].copy()
        T_pre[2, 3] += float(p.get('lid_pre_dz', .035) if pre_dz is None else pre_dz)
        T_up = sweep[-1].copy()
        T_up[:3, 3] += np.asarray(p.get('lid_up', [0, -.04, .06]), float)
        out.update(r=r0, angs=[round(float(a), 1) for a in angs], tilt=tilt)
        qa = _solve_multi(st, arm, T_pre, [io.q[arm]] + list(SEEDS))
        if qa is None:
            out['fail'] = f'pre_ik@{tilt}'
            continue
        seq = [('start', sweep[0])] + [(f'sw{k}', T) for k, T in enumerate(sweep[1:])] + [('up', T_up)]
        sol = mv.chain_ik(arm, [T for _, T in seq], qa, piece=.03, rot_piece=.3)
        if sol is None:
            for k in range(1, len(seq) + 1):
                if mv.chain_ik(arm, [T for _, T in seq[:k]], qa, piece=.03, rot_piece=.3) is None:
                    out['fail'] = f'{seq[k - 1][0]}@{tilt}'
                    break
            continue
        out.update(sol=[[qa]] + sol, seq=[('pre', T_pre)] + seq, fail=None)
        return out
    return out


def _f22_lid_alt(ctx, st, pl):
    """f22_lid_alt: no plan for the hook at the lid's middle (far laptop: 16 of 233 random episodes of our runs end
    there with 650 actions unused, and a lid still open after the first sweep is not swept again): hook nearer the
    right arm, then a shorter drop-in behind the lid."""
    p = st['p']
    if pl['sol'] is not None or not p.get('f22_lid_alt'):
        return pl
    for xo, bh, pz in p.get('f22_lid_alts', [[.03, None, None], [.05, None, None], [0., .03, .02], [.04, .03, .02],
                                             [.06, .025, .015]]):
        pl2 = _lid_plan(st, x_off=float(xo), behind=bh, pre_dz=pz)
        ctx.log('f22_lid_alt', x_off=xo, behind=bh, pre_dz=pz, fail=pl2['fail'], x_t=round(pl2['x_t'], 3))
        if pl2['sol'] is not None:
            return pl2
    return pl


def _lid(ctx):
    st = _st(ctx)
    p, mv, io = st['p'], st['mv'], st['io']
    if 'laptop' not in st:
        return NodeResult(FAIL, 'no_laptop', {})
    used0 = 0
    if np.linalg.norm(np.asarray(io.q['left'], float) - np.asarray(mv.home_q['left'], float)) > .05:
        try:
            used0 = mv.joints_to({'left': mv.home_q['left']}, grips={'left': 0}, cap=float(p.get('cap_fast', .12)))
        except (IKFailure, OutOfActions) as exc:
            ctx.log('left_home_error', error=str(exc)[:200])
    t0 = time.time()
    pl = _lid_plan(st)
    ctx.log('lid_plan', seconds=round(time.time() - t0, 2), fail=pl['fail'], x_t=round(pl['x_t'], 3), r=round(pl['r'], 3),
            angs=pl['angs'])
    pl = _f22_lid_alt(ctx, st, pl)
    if pl['sol'] is None:
        return NodeResult(FAIL, 'no_lid_plan', dict(fail=pl['fail']))
    arm = pl['arm']
    used = used0
    for k in range(1 + int(p.get('lid_recheck', 0))):
        try:
            used += mv.joints_to({arm: pl['sol'][0][0]}, grips={arm: 0}, cap=float(p.get('cap_fast', .12)))
            for (name, _), qs in zip(pl['seq'][1:], pl['sol'][1:]):
                used += mv.run_pieces(arm, qs, 0, cap=float(p.get('cap_lid', .05)), final_tol=.02, settle=2)
            ctx.log('lid_done', tcp=_r(io.tcp(arm)[:3, 3]), used=used)
        except (IKFailure, OutOfActions) as exc:
            ctx.log('lid_exec_error', error=f'{type(exc).__name__}: {str(exc)[:300]}', used=used)
            return NodeResult(FAIL, 'lid_exec_error', dict(actions=used))
        if k == int(p.get('lid_recheck', 0)):
            break
        try:
            used += mv.joints_to({arm: mv.home_q[arm]}, grips={arm: 0}, cap=float(p.get('cap_free', .18)))
            f = ctx.perception._new_frame(f'lid_check_{k}')
            L = percep.find_laptop(percep.cloud(f), st['table_z'], robust=bool(p.get('robust_percep')))
        except OutOfActions:
            return NodeResult(FAIL, 'lid_budget', dict(actions=used))
        except ValueError as exc:
            ctx.log('lid_check', k=k, open=False, error=str(exc)[:120])
            break
        is_open = 50. < L['lid_angle'] < 100. and L['n_lid'] > 1500
        ctx.log('lid_check', k=k, open=is_open, lid_angle=round(L['lid_angle'], 1), n_lid=L['n_lid'])
        if not is_open:
            break
        st['laptop'] = dict(L, front_y=st['laptop']['front_y'])
        pl = _f22_lid_alt(ctx, st, _lid_plan(st))
        if pl['sol'] is None:
            ctx.log('lid_replan_fail', fail=pl['fail'])
            break
    return NodeResult(PASS, None, dict(actions=used))


def _lid0(ctx):
    st = _st(ctx)
    thr = st['p'].get('lid_first_x')
    dx = st['p'].get('f22_lid_first_dx')
    near = bool(dx is not None and st.get('headset') and 'laptop' in st and
                float(st['headset']['bridge'][0]) > float(st['laptop']['x_lo']) - float(dx))
    if (thr is None or not st.get('headset') or float(st['headset']['bridge'][0]) <= float(thr)) and not near:
        return NodeResult(PASS, None, dict(actions=0))
    ctx.log('lid_first', bridge=_r(st['headset']['bridge']), **(dict(f22_near=True) if near else {}))
    st['lid_first_trig'] = True
    r = _lid(ctx)
    if r.status == PASS:
        st['lid_first_done'] = True
        mv = st['mv']
        try:
            mv.joints_to({'right': mv.home_q['right']}, grips={'right': 0}, cap=float(st['p'].get('cap_free', .18)))
        except (IKFailure, OutOfActions) as exc:
            ctx.log('lid_first_home_error', error=str(exc)[:200])
        if st['p'].get('hs_lap_guard') and st['p'].get('hs_lap_relid'):
            try:
                f = ctx.perception._new_frame('lap_ob_closed')
                st['lap_ob'] = _laptop_obstacle(st, percep.cloud(f), st['table_z'])
                ctx.log('lap_ob_closed', frame=f.get('frame'), n=None if st['lap_ob'] is None else int(len(st['lap_ob'])))
            except Exception as exc:
                ctx.log('lap_ob_closed_error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
    return r


def _f22_pure(ctx, st):
    """f22_k_def=2: the headset was not put off (hung, or tried, before the laptop) -> from here on the episode runs exactly as the start does: every f22_* switch is dropped and the two start parameters the switches had replaced are restored."""
    p = st['p']
    if p.get('f22_k_def') != 2 or st.get('hs_deferred') or st.get('f22_pure'):
        return
    base = ctx.params.get('alt') or {}
    keep = [str(k) for k in (p.get('f24_keep') or '').split('+') if k]
    for k in [k for k in p if k.startswith('f22_') and k not in keep]:
        p.pop(k)
    for k in ('ins_guard_offsets', 'lift_retries'):
        if k in base:
            p[k] = base[k]
        else:
            p.pop(k, None)
    st['f22_pure'] = True
    st['f22_k_off'] = 'not_deferred'
    ctx.log('f22_k_fallback', why='not_deferred', pure=True)


def _lid_main(ctx):
    st = _st(ctx)
    _f22_pure(ctx, st)
    if st.get('lid_first_done'):
        return NodeResult(PASS, None, dict(actions=0))
    return _lid(ctx)


def _chain_or_fail(st, arm, seq, q0, piece=.04, rot_piece=.35):
    """Seeded chain over named poses; returns (solutions, None) or (None, name of the first unreachable pose)."""
    mv = st['mv']
    sol = mv.chain_ik(arm, [T for _, T in seq], q0, piece=piece, rot_piece=rot_piece)
    if sol is not None:
        return sol, None
    for k in range(1, len(seq) + 1):
        if mv.chain_ik(arm, [T for _, T in seq[:k]], q0, piece=piece, rot_piece=rot_piece) is None:
            return None, seq[k - 1][0]
    return None, '?'


def _laptop_plan(st, arm='right', gx_off=None, yaw_scale=1., diag=None, pitch=0., flip=False):
    """Closed laptop measured after the lid sweep (st['closed']: center, width axis w, depth axis dd toward the
    hinge, sizes W/D, top z). (1) if its front edge does not overhang the riser by >= 3 cm, push it forward
    from behind the hinge edge; (2) pinch the overhanging front edge (closing axis vertical, approach from the
    front right, 75 deg off the depth axis); (3) lift and turn it upright (front edge up, hinge edge down,
    width along the rack slot) by one world rotation; (4) lower into the slot, release, back out."""
    p, mv, io = st['p'], st['mv'], st['io']
    C, rk = st['closed'], st['rack']
    c = np.asarray(C['center'], float)
    w2, d2 = unit(C['w']), unit(C['dd'])
    W, D = C['W'], C['D']
    top = _closed_top(st, C)
    riser_front = st['laptop']['front_y'] if 'laptop' in st else -.06
    front_mid = c - d2 * D / 2
    overhang = riser_front - float(front_mid[1])
    kview = C.get('f22_ov') is not None
    if kview:
        overhang = float(C['f22_ov'])
    push_d = 0.
    mo = float(p.get('min_overhang', .025))
    if p.get('lp_min_overhang') is not None:
        mo = min(mo, float(p['lp_min_overhang']))
    if not kview and overhang < mo and st.get('pushes', 0) < int(p.get('max_pushes', 2)):
        ov_goal = min(float(p.get('target_overhang', .040)), D / 2 - float(p.get('com_margin', .018)))
        push_d = float(np.clip(ov_goal - overhang, 0., float(p.get('push_max', .10))))
        if push_d < .008:
            push_d = 0.
    out = dict(arm=arm, fail=None, sol=None, push_d=push_d, overhang=overhang)
    sol = {}
    q = np.asarray(io.q[arm], float)
    if push_d > 0:
        ps = _push_seq(st, arm, q, push_d)
        if ps.get('fail'):
            out['fail'] = ps['fail']
            return out
        sol.update(ps['sol'])
        out['push_tilt'] = ps['tilt']
        q = ps['sol']['p3'][-1]
        c = c - d2 * push_d
    front_mid = c - d2 * D / 2
    th = math.radians(float(p.get('grasp_diag_deg', 75)) if diag is None else diag)
    a2 = -math.sin(th) * w2 + math.cos(th) * d2
    ph = math.radians(pitch)
    a0 = np.r_[a2 * math.cos(ph), -math.sin(ph)]
    Rg = _frame(a0, (0, 0, 1))
    if flip:
        Rg = Rg @ np.diag([1., -1., -1.])
    gx = float(p.get('grasp_x_off', -.02)) if gx_off is None else gx_off
    zg = top - float(p.get('grasp_z_below', .008))
    inset = float(p.get('grasp_inset', .016))
    if p.get('adaptive_inset', False):
        imin = float(p.get('grasp_inset_min', .009))
        if push_d == 0 and overhang < float(p.get('min_overhang', .025)) and p.get('lp_inset_min') is not None:
            imin = float(p['lp_inset_min'])
        inset = min(inset, max(imin, overhang + push_d - .002))
    if kview and p.get('f22_k_inset', .034):
        inset = float(np.clip(overhang - .004, float(p.get('grasp_inset_min', .009)), float(p.get('f22_k_inset', .034))))
    Pg = np.r_[front_mid + w2 * gx + d2 * inset, zg]
    T_g0 = pose(Pg - a0 * float(p.get('grasp_pre_back', .05)), Rg)
    ov_now = overhang + push_d
    drag = 0.
    if p.get('drag_regrasp', False) and not (kview and not p.get('f22_k_drag')):
        tov = float(p.get('drag_target_overhang', .04))
        so = p.get('drag_small_ov')
        if so and ov_now <= float(so[0]):
            tov = min(tov, float(so[1]))
        drag = float(np.clip(min(tov, D / 2 - float(p.get('drag_com_margin', .02)))
                             - ov_now, 0., float(p.get('drag_max', .03))))
        if drag < .008:
            drag = 0.
    seq2 = [('g1', pose(Pg, Rg))]
    ts = p.get('drag_two_stage')
    d_1 = drag
    if ts and drag > 0 and ov_now <= float(ts[0]) and drag > float(ts[1]) + .008:
        d_1 = float(ts[1])
    if drag > 0:
        seq2 += [('d1', pose(Pg - np.r_[d2 * d_1, -.002], Rg)), ('d2', pose(Pg, Rg))]
    if drag > d_1:
        seq2 += [('d3', pose(Pg - np.r_[d2 * (drag - d_1), -.002], Rg)), ('d4', pose(Pg, Rg))]
    seq2 += [('g2', pose(Pg + [0, 0, .03], Rg)), ('g3', pose(Pg + np.r_[-d2 * .06, .06], Rg))]
    qg0 = _solve_multi(st, arm, T_g0, [q] + list(SEEDS))
    if qg0 is None:
        out['fail'] = 'grasp_pre_ik'
        return out
    s2, f = _chain_or_fail(st, arm, seq2, qg0, piece=.03)
    if s2 is None:
        out['fail'] = f'grasp_{f}'
        return out
    c = c - d2 * drag
    out['drag'] = drag
    out['press_geo'] = dict(c=c.tolist(), w2=w2.tolist(), d2=d2.tolist(), a2=a2.tolist(), Pg=Pg.tolist(), W=W, D=D,
                            top=top, front=(c - d2 * D / 2).tolist(), riser_front=riser_front)
    sr = np.r_[unit(rk['axis']), 0.]
    nr = np.r_[-sr[1], sr[0], 0.]
    slot_c = np.asarray(rk['center'], float) + nr[:2] * (float((rk.get('slot') or {}).get('off') or 0.) +
                                                        float(p.get('slot_bias', 0.)))
    if kview:
        slot_c = slot_c + nr[:2] * float(p.get('f22_k_slot', -.007))
    R0 = np.column_stack((np.r_[w2, 0.], np.r_[d2, 0.], [0, 0, 1.]))
    a2h = np.r_[a2, 0.]
    Rt = _rot(np.cross(a2h, a0), pitch) if p.get('pad_tilt', True) and pitch > 0 else np.eye(3)
    cands = []
    for sgn in (1., -1.):
        s_ = sgn * sr
        R1 = np.column_stack((s_, [0, 0, -1.], np.cross(s_, [0, 0, -1.])))
        Q = R1 @ (Rt @ R0).T
        Rf0 = Q @ Rg
        yaw_fix = 0.
        if yaw_scale < 1:
            a = Rf0[:, 0]
            yaw_fix = (1 - yaw_scale) * math.atan2(np.cross(a * [1, 1, 0], [0, 1, 0])[2], a[1])
        Q = _rot([0, 0, 1], math.degrees(yaw_fix)) @ Q
        st['yaw_fix'] = math.degrees(yaw_fix)
        cands.append(((Q @ a0)[1], Q))
    cands.sort(key=lambda t: -t[0])
    if st.get('cand_rev'):
        cands = cands[::-1]
    floor = st['table_z'] + float(p.get('rack_floor_h', .012))
    s3 = None
    lifts = [tuple(x) for x in p.get('carry_lifts', [[.06, float(p.get('insert_above', .07))]])]
    for (c1_up, ins_above), (_, Q) in [(lv, cq) for lv in lifts for cq in cands]:
        T_c1 = pose(seq2[-1][1][:3, 3] + [0, 0, c1_up], Rg)
        Rf = Q @ Rg
        QR = Q @ Rt
        mid = zg if p.get('mid_at_tcp', True) else top - .0055
        rel = QR @ (np.r_[c, mid] - Pg)
        bottom_rel = QR @ (np.r_[c + d2 * D / 2, mid] - Pg)
        tgt = slot_c - rel[:2]
        z_ins = floor - bottom_rel[2]
        above = np.r_[tgt, z_ins + ins_above]
        seq3 = [('c1', T_c1), ('c2', pose(above, Rf)), ('c3', pose(np.r_[tgt, z_ins], Rf)),
                ('c4', pose(np.r_[tgt, z_ins] - Rf[:, 0] * float(p.get('ins_retreat', .08)), Rf))]
        if p.get('carry_flat'):
            seq3f = seq3[:1] + [('c2a', pose(above, Rg))] + seq3[1:]
            s3f, _ = _chain_or_fail(st, arm, seq3f, s2[-1][-1], piece=.04, rot_piece=.3)
            if s3f is not None:
                sol['c2a'] = s3f[1]
                s3 = [s3f[0]] + s3f[2:]
                break
        s3, f = _chain_or_fail(st, arm, seq3, s2[-1][-1], piece=.04, rot_piece=.3)
        if s3 is not None:
            break
        if p.get('front_skip_c1_fallback'):
            continue
        qa = _solve_multi(st, arm, pose(above, Rf), [s2[-1][-1]] + list(SEEDS))
        if qa is not None:
            s3b, f = _chain_or_fail(st, arm, seq3[2:], qa, piece=.03)
            if s3b is not None:
                c1s, _ = _chain_or_fail(st, arm, seq3[:1], s2[-1][-1])
                if c1s is not None:
                    s3 = [c1s[0], [qa]] + s3b
                    break
    if s3 is None:
        out['fail'] = f'carry_{f}'
        return out
    sol.update(g0=[qg0], c1=s3[0], c2=s3[1], c3=s3[2], c4=s3[3], **{n: s_ for (n, _), s_ in zip(seq2, s2)})
    out.update(sol=sol, yaw=math.degrees(math.atan2(Rf[1, 0], Rf[0, 0])), z_ins=z_ins, tgt=tgt.tolist(),
               slot_c=slot_c.tolist(), D=D)
    return out


def _press_plan(st, pl):
    p, mv, io = st['p'], st['mv'], st['io']
    cfg, g = p.get('drag_press'), pl.get('press_geo')
    if not cfg or not g or 'd1' not in (pl.get('sol') or {}):
        return None
    other = 'left' if pl['arm'] == 'right' else 'right'
    if not mv.dls_ok.get(other):
        return None
    behind, depth, side_frac = float(cfg[0]), float(cfg[1]), float(cfg[2])
    w2, d2, a2 = (np.asarray(g[k], float) for k in ('w2', 'd2', 'a2'))
    front = np.asarray(g['front'], float)
    W, D = float(g['W']), float(g['D'])
    s_edge = (float(g['riser_front']) - front[1]) / d2[1] if d2[1] > .3 else 0.
    s = float(np.clip(s_edge + behind, .03, D - .02))
    side = 1. if float(-a2 @ w2) > 0 else -1.
    lat = -side * side_frac * W / 2
    P = np.r_[front + d2 * s + w2 * lat, float(g['top'])]
    bxy = io.base_transform(other)[:2, 3]
    h = unit(np.r_[P[:2] - bxy, 0.])
    tip = float(p.get('press_tip', .0127))
    for tilt in (cfg[5] if len(cfg) > 5 else [0, 20, 35]):
        t = math.radians(float(tilt))
        app = h * math.sin(t) + np.r_[0, 0, -math.cos(t)]
        R = _frame(app, (-h[1], h[0], 0.))
        T = pose(P + [0, 0, tip * math.cos(t) - depth], R)
        Tp = pose(P + [0, 0, tip * math.cos(t) - depth + float(p.get('press_pre', .05))], R)
        q0 = _solve_multi(st, other, Tp, [np.asarray(io.q[other], float), mv.home_q[other]] + list(SEEDS))
        if q0 is None:
            continue
        dn = mv.chain_ik(other, [T], q0, piece=.02)
        if dn is None:
            continue
        return dict(arm=other, pre=q0, down=dn[0], P=P.tolist(), tilt=float(tilt), s=round(s, 3), lat=round(lat, 3))
    return None


def _travel(qs, q0):
    """Joint path length (sum of per-piece max |dq|, rad) of a piece list from q0."""
    t, q = 0., np.asarray(q0, float)
    for x in qs:
        x = np.asarray(x, float)
        t += float(np.max(np.abs(x - q)))
        q = x
    return t


def _closed_top(st, C):
    """Closed-laptop top z for the pinch height."""
    top = float(C['top_z'])
    h, hx = st['p'].get('closed_top_min'), st['p'].get('closed_top_max')
    if h is not None:
        top = max(top, float(st['table_z']) + float(h))
    if hx is not None:
        top = min(top, float(st['table_z']) + float(hx))
    return top


def _edge_view(C, face=(0., -1.)):
    """Re-express a measured closed laptop so that dd is the inward normal of its robot-facing edge (the edge whose outward normal points most toward -y) and w the edge direction (+x-ish); W/D re-labelled to match."""
    c = np.asarray(C['center'], float)
    w, dd = unit(C['w']), unit(C['dd'])
    cands = [(w, C['W'], C['D']), (-w, C['W'], C['D']), (dd, C['D'], C['W']), (-dd, C['D'], C['W'])]
    fc = np.asarray(face, float)
    e, Dn, Wn = max(cands, key=lambda t: float(t[0] @ fc))
    d2 = -e
    w2 = np.array([d2[1], -d2[0]])
    return dict(center=c.tolist(), w=w2.tolist(), dd=d2.tolist(), W=float(Wn), D=float(Dn), top_z=C['top_z'],
                front=(c - d2 * Dn / 2).tolist(), n=C.get('n', 0))


def _turn_plan(st, theta, arm='right', gx=0., diag=0., pitch=20., dx=0., lvl=None, east=None, back=None, rb=None):
    """Quarter-turn the closed laptop in place (counter-clockwise seen from above): pinch the overhanging
    robot-facing edge from the front (the proven pinch), lift clear of the riser (the plate hangs tilted on the
    pads), turn by ``theta`` about the plate center while shifting it so the new robot-facing edge overhangs the
    riser front again, set it down, open, back out. Two such turns bring the hinge edge to the robot."""
    p, io = st['p'], st['io']
    C = st['closed']
    c = np.asarray(C['center'], float)
    w2, d2 = unit(C['w']), unit(C['dd'])
    W, D, top = C['W'], C['D'], _closed_top(st, C)
    riser_front = st['laptop']['front_y'] if 'laptop' in st else -.06
    front_mid = c - d2 * D / 2
    out = dict(arm=arm, fail=None, sol=None, push_d=0., overhang=riser_front - float(front_mid[1]), theta=theta)
    th = math.radians(diag)
    a2 = -math.sin(th) * w2 + math.cos(th) * d2
    ph = math.radians(pitch)
    a0 = np.r_[a2 * math.cos(ph), -math.sin(ph)]
    Rg = _frame(a0, (0, 0, 1))
    inset = float(p.get('grasp_inset', .016))
    zg = top - float(p.get('grasp_z_below', .008))
    Pg = np.r_[front_mid + w2 * gx + d2 * inset, zg]
    Rz = _rot([0, 0, 1], theta)[:2, :2]
    edges = [(Rz @ v, h) for v, h in ((w2, W / 2), (-w2, W / 2), (d2, D / 2), (-d2, D / 2))]
    e, h = min(edges, key=lambda t: t[0][1])
    tov = list(p.get('turn_overhangs', [.040, .025]))
    ov = min(float(tov[min(st.get('turn_i', 0), len(tov) - 1)]), h - float(p.get('turn_com_margin', .03)))
    cf = np.array([c[0] + dx, riser_front - ov + h * abs(e[1])])
    if east is not None:
        wE = unit(east['w'])
        eE, hE = max(edges, key=lambda t: float(t[0] @ wE))
        ovE = min(float(east['ov']), hE - float(east['margin']))
        mid, pt = np.asarray(east['mid'], float), np.asarray(east['pt'], float)
        cf = mid + wE * (float((pt - mid) @ wE) + ovE - hE + dx)
        if east.get('ns'):
            cf = cf + unit(east['dd']) * float(east['ns'])
        out['ov_east'] = ovE
        if east.get('sov'):
            dE = unit(east['dd'])
            eS, hS = max(edges, key=lambda t: float(t[0] @ -dE))
            sov = min(float(east['sov']), hS - float(east['margin']) - .01)
            cf = cf + dE * (hS - float(east['depth']) / 2 - sov)
            out['ov_south'] = sov
    lvl = min(float(p.get('turn_level_pitch', 10.)) if lvl is None else float(lvl), pitch)
    Lfar = max(W, D)
    Rlv = _rot(np.cross(a0, np.r_[a2, 0.]), pitch - lvl) if pitch > lvl else np.eye(3)
    lift = float(np.clip(math.sin(math.radians(lvl)) * Lfar + float(p.get('turn_lift_clear', .025)), .02, .075))
    pdz = math.sin(math.radians(lvl)) * Lfar + float(p.get('turn_place_dz', .005))
    if back is not None:
        pdz = float(p.get('f22_k_place_dz', .008))
    T_g0 = pose(Pg - a0 * (float(p.get('grasp_pre_back', .05)) if back is None else float(back)), Rg)
    q = np.asarray(io.q[arm], float)
    qg0 = _solve_multi(st, arm, T_g0, [q] + list(SEEDS))
    if qg0 is None:
        out['fail'] = 'turn_pre_ik'
        return out
    qgh = None
    if back is not None:
        T_gh = T_g0.copy()
        T_gh[2, 3] += float(p.get('f22_k_pre_up', .06))
        qgh = _solve_multi(st, arm, T_gh, [qg0])
    r0 = Pg[:2] - c
    Rh = Rlv @ Rg
    seq = [('g1', pose(Pg, Rg)), ('t0', pose(Pg + [0, 0, lift], Rh))]
    K = int(p.get('turn_steps', 4))
    for k in range(1, K + 1):
        t = k / K
        Rk = _rot([0, 0, 1], theta * t)
        ck = c + (cf - c) * t
        seq.append((f't{k}', pose(np.r_[ck + Rk[:2, :2] @ r0, zg + lift], Rk @ Rh)))
    Rk = _rot([0, 0, 1], theta) @ Rh
    Pe = np.r_[cf + Rz @ r0, zg + pdz]
    rb = float(p.get('turn_retreat', .035)) if rb is None else float(rb)
    base = seq + [('tp', pose(Pe, Rk)), ('tr1', pose(Pe - Rk[:, 0] * rb + [0, 0, .008], Rk)),
                  ('tr2', pose(Pe - Rk[:, 0] * rb + [0, 0, .06], Rk))]
    lv = p.get('turn_level_place')
    sol = None
    if lv and st.get('turn_i', 0) >= 1:
        Pl = Pe - [0, 0, float(lv[0])]
        dn = np.array([0, 0, float(lv[1])])
        low = seq + [('tp', pose(Pl, Rk)), ('tr0', pose(Pl - dn, Rk)), ('tr1', pose(Pl - Rk[:, 0] * rb - dn, Rk)),
                     ('tr2', pose(Pl - Rk[:, 0] * rb + [0, 0, .06], Rk))]
        sol, f = _chain_or_fail(st, arm, low, qg0, piece=.03, rot_piece=.3)
        if sol is not None:
            seq, Pe = low, Pl
    if sol is None:
        seq = base
        sol, f = _chain_or_fail(st, arm, seq, qg0, piece=.03, rot_piece=.3)
    if sol is None:
        out['fail'] = f'turn_{f}'
        return out
    out.update(sol=dict(g0=[qg0], **{n: s_ for (n, _), s_ in zip(seq, sol)}), names=[n for n, _ in seq], cf=cf.tolist(),
               lift=lift, Pe=Pe.tolist(), Re=Rk, low=any(n == 'tr0' for n, _ in seq))
    if qgh is not None:
        out['sol']['gh'] = [qgh]
    return out


def _push_seq(st, arm, q, push_d):
    """Rake the closed laptop toward the robot by push_d: hand pointing away from the robot (along the depth
    axis toward the hinge) and tilted down, gripper OPEN with the closing axis along the laptop width, so the two
    fingertips touch the hinge edge symmetrically about its middle (two-point contact, no turning). Fingertips at
    half the laptop thickness (never on the riser top), slow straight stroke, then lift away from the edge."""
    p = st['p']
    C = st['closed']
    c = np.asarray(C['center'], float)
    w2, d2 = unit(C['w']), unit(C['dd'])
    D, top = C['D'], C['top_z']
    back = c + d2 * (D / 2 + float(p.get('push_behind', .012)))
    zp = top - float(p.get('push_low', .005))
    fail = 'push_pre_ik'
    for tilt in p.get('push_tilts', [45, 30, 60]):
        t = math.radians(tilt)
        Rp = _frame(np.r_[d2 * math.cos(t), -math.sin(t)], np.r_[w2, 0.])
        T_p0 = pose(np.r_[back + d2 * .01, top + .05], Rp)
        q0 = _solve_multi(st, arm, T_p0, [q] + list(SEEDS))
        if q0 is None:
            fail = 'push_pre_ik'
            continue
        seq1 = [('p1', pose(np.r_[back, zp], Rp)), ('p2', pose(np.r_[back - d2 * push_d, zp], Rp)),
                ('p3', pose(np.r_[back - d2 * (push_d - .02), top + .07], Rp))]
        s1, f = _chain_or_fail(st, arm, seq1, q0, piece=.02)
        if s1 is None:
            fail = f'push_{f}'
            continue
        return dict(fail=None, tilt=tilt, sol=dict(p0=[q0], p1=s1[0], p2=s1[1], p3=s1[2]))
    return dict(fail=fail)


def _push_side_seq(st, arm, q, push_d):
    """Rake the closed laptop sideways along +w by push_d with the LEFT hand: hand pointing along +w, tilted
    down, gripper open with the closing axis along the depth axis, so the two fingertips touch the left width
    end symmetrically about its middle; fingertips at half the laptop thickness, slow stroke, then lift away."""
    p = st['p']
    C = st['closed']
    c = np.asarray(C['center'], float)
    w2, d2 = unit(C['w']), unit(C['dd'])
    W, top = C['W'], C['top_z']
    back = c - w2 * (W / 2 + float(p.get('push_behind', .012)))
    zp = top - float(p.get('push_low', .005))
    fail = 'spush_pre_ik'
    for tilt in p.get('push_tilts', [45, 30, 60]):
        t = math.radians(tilt)
        Rp = _frame(np.r_[w2 * math.cos(t), -math.sin(t)], np.r_[d2, 0.])
        q0 = _solve_multi(st, arm, pose(np.r_[back - w2 * .01, top + .05], Rp), [q] + list(SEEDS))
        if q0 is None:
            continue
        seq1 = [('p1', pose(np.r_[back, zp], Rp)), ('p2', pose(np.r_[back + w2 * push_d, zp], Rp)),
                ('p3', pose(np.r_[back + w2 * (push_d - .03), top + .07], Rp))]
        s1, f = _chain_or_fail(st, arm, seq1, q0, piece=.02)
        if s1 is None:
            fail = f'spush_{f}'
            continue
        return dict(fail=None, tilt=tilt, sol=dict(p0=[q0], p1=s1[0], p2=s1[1], p3=s1[2]))
    return dict(fail=fail)


def _side_plan(st, arm='right', gd=0., yaw_scale=1., diag=0., pitch=20.):
    p, io = st['p'], st['io']
    C, rk = st['closed'], st['rack']
    c = np.asarray(C['center'], float)
    w2, d2 = unit(C['w']), unit(C['dd'])
    W, D, top = C['W'], C['D'], C['top_z']
    E = C.get('riser') or dict(hi=W / 2)
    overhang = W / 2 - float(E['hi'])
    push_d = 0.
    if overhang < float(p.get('side_min_overhang', .03)) and st.get('pushes', 0) < int(p.get('max_pushes', 2)):
        ov_goal = min(float(p.get('side_target_overhang', .042)), W / 2 - float(p.get('side_com_margin', .04)))
        push_d = float(np.clip(ov_goal - overhang, 0., float(p.get('push_max', .10))))
        if push_d < .008:
            push_d = 0.
    out = dict(arm=arm, push_arm='left', fail=None, sol=None, push_d=push_d, overhang=overhang)
    sol = {}
    if push_d > 0:
        ps = _push_side_seq(st, 'left', np.asarray(io.q['left'], float), push_d)
        if ps.get('fail'):
            out['fail'] = ps['fail']
            return out
        sol.update(ps['sol'])
        out['push_tilt'] = ps['tilt']
        c = c + w2 * push_d
    q = np.asarray(io.q[arm], float)
    th = math.radians(diag)
    a2 = -math.cos(th) * w2 + math.sin(th) * d2
    ph = math.radians(pitch)
    a0 = np.r_[a2 * math.cos(ph), -math.sin(ph)]
    Rg = _frame(a0, (0, 0, 1))
    zg = top - float(p.get('grasp_z_below', .008))
    Pg = np.r_[c + w2 * (W / 2 - float(p.get('side_inset', .02))) + d2 * gd, zg]
    T_g0 = pose(Pg - a0 * float(p.get('grasp_pre_back', .05)), Rg)
    seq2 = [('g1', pose(Pg, Rg)), ('g2', pose(Pg + [0, 0, .03], Rg)), ('g3', pose(Pg + np.r_[w2 * .04, .07], Rg))]
    qg0 = _solve_multi(st, arm, T_g0, [q] + list(SEEDS))
    if qg0 is None:
        out['fail'] = 'grasp_pre_ik'
        return out
    s2, f = _chain_or_fail(st, arm, seq2, qg0, piece=.03)
    if s2 is None:
        out['fail'] = f'grasp_{f}'
        return out
    sr = np.r_[unit(rk['axis']), 0.]
    nr = np.r_[-sr[1], sr[0], 0.]
    sl = rk.get('slot') or {}
    slot_c = np.r_[np.asarray(rk['center'], float), 0.] + nr * float(sl.get('off') or 0.)
    R0 = np.column_stack((np.r_[w2, 0.], np.r_[d2, 0.], [0, 0, 1.]))
    cands = []
    for sgn in (1., -1.):
        s_ = sgn * sr
        R1 = np.column_stack((s_, [0, 0, 1.], np.cross(s_, [0, 0, 1.])))
        Q = R1 @ R0.T
        if yaw_scale < 1:
            a = (Q @ Rg)[:, 0]
            yaw_fix = (1 - yaw_scale) * math.atan2(np.cross(a * [1, 1, 0], [0, 1, 0])[2], a[1])
            Q = _rot([0, 0, 1], math.degrees(yaw_fix)) @ Q
        cands.append(((Q @ a0)[1], Q))
    cands.sort(key=lambda t: -t[0])
    floor = st['table_z'] + float(p.get('rack_floor_h', .012))
    T_c1 = pose(seq2[-1][1][:3, 3] + [0, 0, .04], Rg)
    s3 = None
    for _, Q in cands:
        Rf = Q @ Rg
        mid = top - .0055
        rel = Q @ (np.r_[c, mid] - Pg)
        bottom_rel = Q @ (np.r_[c - d2 * D / 2, mid] - Pg)
        tgt = slot_c[:2] - rel[:2]
        z_ins = floor - bottom_rel[2]
        above = np.r_[tgt, z_ins + float(p.get('insert_above', .07))]
        seq3 = [('c1', T_c1), ('c2', pose(above, Rf)), ('c3', pose(np.r_[tgt, z_ins], Rf)),
                ('c4', pose(np.r_[tgt, z_ins] - Rf[:, 0] * float(p.get('ins_retreat', .08)), Rf))]
        s3, f = _chain_or_fail(st, arm, seq3, s2[-1][-1], piece=.04, rot_piece=.3)
        if s3 is not None:
            break
        qa = _solve_multi(st, arm, pose(above, Rf), [s2[-1][-1]] + list(SEEDS))
        if qa is not None:
            s3b, f = _chain_or_fail(st, arm, seq3[2:], qa, piece=.03)
            if s3b is not None:
                c1s, _ = _chain_or_fail(st, arm, seq3[:1], s2[-1][-1])
                if c1s is not None:
                    s3 = [c1s[0], [qa]] + s3b
                    break
    if s3 is None:
        out['fail'] = f'carry_{f}'
        return out
    sol.update(g0=[qg0], c1=s3[0], c2=s3[1], c3=s3[2], c4=s3[3], **{n: s_ for (n, _), s_ in zip(seq2, s2)})
    out.update(sol=sol, yaw=math.degrees(math.atan2(Rf[1, 0], Rf[0, 0])), z_ins=z_ins, tgt=tgt.tolist(),
               slot_c=slot_c.tolist(), D=D)
    return out


def _f22_front(ctx, st):
    """f22_f: the survey reads the riser's front edge from points at the laptop base height in front of the hinge;
    another object at that height in front of the laptop (or a base the depth camera sees only in part) moves it
    by centimetres, and the rake then pulls the plate off the riser. In the first closed view the plate still lies
    where the survey saw it, with its front edge at the riser front (our runs: within 7 mm). A survey value further
    than ``f22_f_lim`` before / behind the plate's front edge is replaced by the plate's front edge, provided the
    plate has not moved since the survey (its back edge still lies at the surveyed hinge line)."""
    p, C = st['p'], st['closed']
    if 'laptop' not in st:
        return
    L = st['laptop']
    fy, pf = float(L['front_y']), float(C['front'][1])
    yaw = abs(math.degrees(math.atan2(float(C['w'][1]), float(C['w'][0]))))
    yaw = min(yaw, 180. - yaw)
    back = float(C['center'][1]) + float(C['D']) / 2 * abs(float(unit(C['dd'])[1]))
    moved = abs(float(L['hinge_yz'][0]) - back)
    lo, hi = [float(v) for v in p.get('f22_f_lim', [.025, .025])]
    if (yaw <= float(p.get('f22_f_yaw', 15.)) and moved <= float(p.get('f22_f_still', .02))
            and (fy < pf - lo or fy > pf + hi)):
        st['laptop'] = dict(L, front_y=pf)
        ctx.log('f22_f_front', old=round(fy, 4), new=round(pf, 4), yaw=round(yaw, 1), moved=round(moved, 4))


def _f22_riser(ctx, st, f, C):
    """f22_k: the riser's east end and depth middle, from the head frame of the first closed-laptop view (the
    plate still lies square on the riser, the black riser top shows beside it). None when it cannot be measured."""
    p = st['p']
    try:
        E = percep.riser_east(f, C, st['table_z'], thick=float(p.get('f22_k_thick', .013)))
    except Exception as exc:
        ctx.log('f22_riser', error=f'{type(exc).__name__}: {str(exc)[:160]}')
        return None
    c, w, dd = np.asarray(C['center'], float), unit(E['w']), unit(E['dd'])
    ov0 = (float(st['laptop']['front_y']) - float(C['front'][1])) if 'laptop' in st else 0.
    bf = -float(C['D']) / 2 + ov0 / max(float(dd[1]), .5)
    depth = float(E['b1']) - bf
    dflt = float(p.get('f22_k_riser_depth', .135))
    if not .10 < depth < .17:
        depth = dflt
    R = dict(w=w.tolist(), dd=dd.tolist(), pt=(c + w * E['hi']).tolist(), mid=(c + dd * (bf + depth / 2)).tolist(),
             z=E['z'], ext=float(E['hi'] - C['W'] / 2), depth=depth, back=float(E['b1']), n=E['n'])
    R['ok'] = bool(E['n'] >= int(p.get('f22_k_riser_px', 60)))
    ctx.log('f22_riser', **_clean(R))
    return R


def _f22_east(st, ov=None):
    R, p = st['f22_riser'], st['p']
    return dict(w=R['w'], dd=R['dd'], depth=R['depth'], pt=R['pt'], mid=R['mid'],
                ov=float(p.get('f22_k_ov', .03)) if ov is None else ov, sov=float(p.get('f22_k_sov', 0.)),
                margin=float(p.get('f22_k_margin', .02)))


def _f22_ns(st, east, theta=-90.):
    """f22_k_ns: where along the riser's east end to set the plate down so that the usual east pinch (-30 deg, pitch 20, at the middle of the hinge edge) has the rack crest clear of the hand."""
    p, C = st['p'], st['closed']
    if not st.get('rack'):
        return 0., {}
    wE, dE = unit(east['w']), unit(east['dd'])
    Rz = _rot([0, 0, 1], theta)[:2, :2]
    w2, d2 = unit(C['w']), unit(C['dd'])
    hE = max(abs(float((Rz @ v) @ wE)) * h for v, h in ((w2, C['W'] / 2), (d2, C['D'] / 2)))
    ovE = min(float(east['ov']), hE - float(east['margin']))
    mid, pt = np.asarray(east['mid'], float), np.asarray(east['pt'], float)
    cf0 = mid + wE * (float((pt - mid) @ wE) + ovE - hE)
    lim = min(float(p['f22_k_ns']), float(east['depth']) / 2 - float(east['margin']))
    pw = dict(p, f22_k_rack_w=float(p.get('f22_k_rack_w', .03)) + float(p.get('f22_k_ns_w', .01)))
    mg = {}
    for ns in p.get('f22_k_ns_list', [0., .01, -.01, .02, -.02, .03, -.03, .04, -.04]):
        if abs(ns) > lim + 1e-6:
            continue
        Cr = dict(C, center=(cf0 + dE * ns).tolist(), w=(Rz @ w2).tolist(), dd=(Rz @ d2).tolist())
        Cv = _edge_view(Cr, face=wE)
        Cv['f22_ov'] = float((np.asarray(Cv['front'], float) - pt) @ wE)
        mg[ns] = min(_f22_rack_margin(dict(st, p=pw, closed=Cv), -30, 20), 9.)
    thr = float(p.get('f22_k_rack_min', .014))
    ok = [ns for ns in mg if mg[ns] >= thr]
    ns = min(ok, key=abs) if ok else max(mg, key=lambda k: (mg[k], -abs(k)))
    return float(ns), mg


def _f22_turn_search(st, thetas, east=None):
    """Clockwise quarter turn (f22_k): the hand comes in from the right along the overhanging robot-facing edge
    (diag > 0) and pinches it ``gxe`` in from its right-hand end, so that it ends pointing away from the robot at the
    plate's robot-side end. The pre-pose is backed off past the plate's end. -> (plan, fails, combo, s)."""
    p = st['p']
    t0 = time.time()
    lim = float(p.get('laptop_plan_seconds', 40))
    fails, tp, combo = [], None, None
    dps = p.get('f22_k_turn_dp', [[75, 20], [90, 20], [60, 20], [75, 30], [45, 20]])
    Wc = float(st['closed']['W'])
    dxs = p.get('f22_k_dx', [0., -.01, -.02]) if east is not None else p.get('turn_dx', [0., -.03, -.06, -.08, .03])
    for theta in thetas:
        for dg, ph in dps:
            for gxe in p.get('f22_k_gxe', [.035, .05, .025]):
                gx = round(Wc / 2 - float(gxe), 4)
                for lv in p.get('turn_level_pitches', [10, 5, 20]):
                    for dx in dxs:
                        tp = _turn_plan(st, theta, gx=gx, diag=dg, pitch=ph, dx=dx, lvl=lv, east=east,
                                        back=float(gxe) + float(p.get('f22_k_clear', .035)), rb=float(gxe) + .02)
                        fails.append(tp['fail'])
                        combo = (theta, gx, dg, ph, dx, lv)
                        if tp['sol'] is not None or time.time() - t0 > lim:
                            return tp, fails, combo, time.time() - t0
    return tp, fails, combo, time.time() - t0


def _f22_rack_margin(st, dg, ph, gx=0.):
    """f22_k: height left between the hand and the rack crest at the east pinch. The rack stands 8-12 cm east of
    the riser end, i.e. under the hand: in 16 of 53 east pinches the hand came to rest on the crest 4-5 cm before
    the pinch pose and closed on nothing. Fitted on those 53 (our traces): the hand needs ``f22_k_rack_h`` (57.5 mm)
    between the pinch height + rise of the pitched hand and the crest wherever the rack lies 4-12 cm behind the
    pinch point and within 3 cm of the hand axis (stalled: margin <= +7 mm in 16 of 16; clean: >= +2 mm).
    -> margin in m (9. = no rack under the hand)."""
    p, C, rk = st['p'], st['closed'], st['rack']
    c, w2, d2 = np.asarray(C['center'], float), unit(C['w']), unit(C['dd'])
    inset = float(np.clip(float(C.get('f22_ov', .03)) - .004, float(p.get('grasp_inset_min', .009)), float(p.get('f22_k_inset', .034))))
    Pg = c - d2 * float(C['D']) / 2 + d2 * inset + w2 * float(gx)
    th = math.radians(dg)
    a2 = -math.sin(th) * w2 + math.cos(th) * d2
    rc, ax = np.asarray(rk['center'], float)[:2], unit(np.asarray(rk['axis'], float)[:2])
    nx = np.array([-ax[1], ax[0]])
    hl = max(float(rk.get('L', .10)), .10) / 2
    pts = np.array([rc + ax * u + nx * v for u in np.linspace(-hl, hl, 25) for v in (-.02, 0., .02)])
    S, LT = (pts - Pg) @ -a2, (pts - Pg) @ np.array([a2[1], -a2[0]])
    s1, s2 = [float(v) for v in p.get('f22_k_rack_s', [.04, .12])]
    m = (np.abs(LT) < float(p.get('f22_k_rack_w', .03))) & (S > s1) & (S < s2)
    if not m.any():
        return 9.
    z0 = _closed_top(st, C) - float(p.get('grasp_z_below', .008)) - float(rk['top_z'])
    return float(np.min(z0 + math.tan(math.radians(ph)) * S[m])) - float(p.get('f22_k_rack_h', .0575))


def _f22_kcombos(p, st=None, ctx=None):
    dps = [list(x) for x in p.get('f22_k_grasp_dp', [[-30, 20], [-45, 20], [-15, 20], [-30, 30], [-60, 20], [0, 20], [-45, 30]])]
    if st is not None and p.get('f22_k_rack', 1):
        dps = [list(x) for x in p.get('f22_k_rack_dp', [[-30, 20], [-45, 20], [-15, 20], [-60, 20], [0, 20], [15, 20],
                                                        [-30, 30], [-45, 30], [-15, 30], [0, 30], [-60, 30]])]
        pf = int(float(p.get('f22_k_rack_pf', 0)))
        if pf == 1:
            dps = [list(x) for x in p.get('f22_k_rack_dp_pf', [[-30, 20], [-45, 30], [-30, 30], [-45, 20], [-60, 20], [-15, 20],
                                                               [-15, 30], [0, 20], [15, 20], [0, 30], [-60, 30]])]
        elif pf == 2:
            dps = [list(x) for x in p.get('f22_k_rack_dp_sq', [[0, 20], [-15, 20], [-30, 20], [-45, 30], [-30, 30], [-45, 20],
                                                               [-60, 20], [15, 20], [0, 30], [-15, 30], [-60, 30]])]
        elif pf == 3:
            dps = [list(x) for x in p.get('f22_k_rack_dp3', [[-30, 20, 0.], [-30, 20, .04], [-30, 20, .05], [-30, 20, .06],
                                                             [-45, 30, 0.], [-30, 20, .02], [-45, 20, .04], [-30, 30, 0.],
                                                             [-45, 20, 0.], [-60, 20, 0.], [-15, 20, 0.], [-15, 30, 0.],
                                                             [0, 20, 0.], [15, 20, 0.], [0, 30, 0.], [-60, 30, 0.]])]
        dps = [x if len(x) > 2 else x + [None] for x in dps]
        tried = [list(x) for x in st.get('f22_k_tried', [])]
        seen = [x[:2] for x in tried] if pf != 3 else [x[:3] for x in tried]
        dps = [x for x in dps if (x[:2] if pf != 3 else [x[0], x[1], float(x[2] or 0.)]) not in seen] or dps
        mg = {tuple(x): _f22_rack_margin(st, x[0], x[1], float(x[2] or 0.)) for x in dps}
        thr = float(p.get('f22_k_rack_min', .014))
        order = [x for x in dps if mg[tuple(x)] >= thr] + sorted([x for x in dps if mg[tuple(x)] < thr], key=lambda x: -mg[tuple(x)])
        if p.get('f22_k_zalt') and st.get('f22_k_nhigh'):
            lo = float(p.get('f22_k_zalt_min', .008))
            alt = [x for x in order if x[1] <= 20 and mg[tuple(x)] >= lo]
            order = alt + [x for x in order if x not in alt]
        if ctx is not None and (order[0] != dps[0] or tried):
            ctx.log('f22_k_rack', first=dps[0][:2], m_first=round(min(mg[tuple(dps[0])], 9.), 4),
                    order=[x if x[2] is not None else x[:2] for x in order[:4]],
                    m=[round(min(mg[tuple(x)], 9.), 4) for x in order[:4]], tried=tried)
        gxs = p.get('f22_k_grasp_gx', [0., -.02, .02, -.04])
        return [(ys, gx, dg, ph) for dg, ph, g3 in order
                for ys in p.get('yaw_scales', [1., .5]) for gx in (gxs if g3 is None else [float(g3)])]
    return [(ys, gx, dg, ph) for dg, ph in dps
            for ys in p.get('yaw_scales', [1., .5]) for gx in p.get('f22_k_grasp_gx', [0., -.02, .02, -.04])]


def _f22_closed(ctx, st, f):
    """Closed laptop at the pick."""
    p = st['p']
    pr = st.get('f22_p_prior') if p.get('f22_p') else None
    C, err = None, None
    try:
        C = percep.find_closed_laptop(f, st['table_z'], robust=bool(p.get('robust_percep')))
    except ValueError as exc:
        if pr is None:
            raise
        err = exc
    if C is not None and (pr is None or percep._closed_plausible(C)):
        if p.get('f22_p') and percep._closed_plausible(C):
            st['f22_p_prior'] = dict(center=C['center'], w=C['w'], W=C['W'], D=C['D'], pad=float(p.get('f22_p_pad', .03)))
        return C
    try:
        C2 = percep.find_closed_laptop(f, st['table_z'], robust=True, prior=pr)
        ok = percep._closed_plausible(C2)
        ctx.log('f22_p_closed', ok=ok, W=round(C2['W'], 3), D=round(C2['D'], 3), n=C2['n'], center=_r(C2['center']),
                mode=C2.get('mode'), usual=None if C is None else [round(C['W'], 3), round(C['D'], 3), C['n']])
        if ok:
            return C2
    except ValueError as exc:
        ctx.log('f22_p_closed', ok=False, error=str(exc)[:80])
    if C is None:
        raise err
    return C


def _f22_kview(st, C):
    """Measured closed laptop re-expressed for the edge facing the riser's east end, with its overhang there."""
    R = st['f22_riser']
    Cv = _edge_view(C, face=R['w'])
    ov = float((np.asarray(Cv['front'], float) - np.asarray(R['pt'], float)) @ np.asarray(R['w'], float))
    return dict(Cv, f22_ov=ov)


def _laptop(ctx):
    st = _st(ctx)
    p, mv, io = st['p'], st['mv'], st['io']
    if 'rack' not in st:
        return NodeResult(FAIL, 'no_rack', {})
    used = 0
    side = p.get('lp_mode', 'front') == 'side'
    fast, slow = float(p.get('cap_fast', .12)), float(p.get('cap_slow', .06))
    turns = list(p.get('turn_deg', []))
    kon = bool(p.get('f22_k')) and not st.get('f22_k_off') and not side
    if kon and p.get('f22_k_def') and not st.get('hs_deferred'):
        kon = False
        st['f22_k_off'] = 'not_deferred'
        ctx.log('f22_k_fallback', why='not_deferred')
    if kon:
        turns = [-90.]
    elif st.get('f22_k_cw'):
        turns = [-90., -90.]
    for rnd in range(int(p.get('turn_rounds', 5))):
        if st.get('turn_i', 0) >= len(turns):
            break
        try:
            used += mv.joints_to({'right': mv.home_q['right'], 'left': mv.home_q['left']},
                                 grips={'right': 0, 'left': 1}, cap=float(p.get('cap_free', .18)))
            f = ctx.perception._new_frame(f'turn_obs_{rnd}')
            st['closed'] = _edge_view(percep.find_closed_laptop(f, st['table_z'], robust=bool(p.get('robust_percep'))))
            ctx.log('turn_obs', frame=f.get('frame'), turn_i=st.get('turn_i', 0), **_clean(st['closed']))
            if p.get('f22_f') and st.get('turn_i', 0) == 0 and not st.get('pushes', 0) and not st.get('f22_f_done'):
                st['f22_f_done'] = True
                _f22_front(ctx, st)
            if p.get('f22_k') and st.get('turn_i', 0) == 0 and 'f22_riser' not in st:
                st['f22_riser'] = _f22_riser(ctx, st, f, st['closed'])
                if kon and not (st['f22_riser'] or {}).get('ok'):
                    kon = False
                    st['f22_k_off'] = 'riser'
                    turns = list(p.get('turn_deg', []))
                    ctx.log('f22_k_fallback', why='riser')
        except OutOfActions:
            return NodeResult(FAIL, 'laptop_budget', dict(actions=used))
        except ValueError as exc:
            ctx.log('closed_laptop_error', error=str(exc))
            return NodeResult(FAIL, 'closed_laptop_not_seen', dict(actions=used))
        C = st['closed']
        riser_front = st['laptop']['front_y'] if 'laptop' in st else -.06
        overhang = riser_front - float(C['front'][1])
        t0 = time.time()
        if overhang < float(p.get('min_overhang', .025)) and st.get('turn_pushes', 0) < int(p.get('max_pushes', 2)):
            ov_goal = min(float(p.get('target_overhang', .040)), C['D'] / 2 - float(p.get('com_margin', .018)))
            push_d = float(np.clip(ov_goal - overhang, 0., float(p.get('push_max', .10))))
            ps = _push_seq(st, 'right', np.asarray(io.q['right'], float), push_d) if push_d >= .008 else dict(fail='small')
            ctx.log('turn_push_plan', overhang=round(overhang, 3), push_d=round(push_d, 3), fail=ps.get('fail'))
            if not ps.get('fail'):
                sol = ps['sol']
                try:
                    used += mv.joints_to({'right': sol['p0'][0]}, grips={'right': 1}, cap=fast)
                    used += mv.run_pieces('right', sol['p1'], 1, cap=float(p.get('cap_push', .008)) * 2, final_tol=.01)
                    used += mv.run_pieces('right', sol['p2'], 1, cap=float(p.get('cap_push', .008)), final_tol=.01)
                    used += mv.run_pieces('right', sol['p3'], 1, cap=slow)
                except (IKFailure, OutOfActions) as exc:
                    ctx.log('laptop_exec_error', error=f'{type(exc).__name__}: {str(exc)[:300]}', used=used)
                    return NodeResult(FAIL, 'push_exec_error', dict(actions=used))
                st['turn_pushes'] = st.get('turn_pushes', 0) + 1
                if not p.get('turn_push_predict', False):
                    continue
                sh = -np.asarray(C['dd'], float) * push_d * float(p.get('push_ratio', .88))
                C = dict(C, center=(np.asarray(C['center']) + sh).tolist(), front=(np.asarray(C['front']) + sh).tolist())
                st['closed'] = C
                overhang = riser_front - float(C['front'][1])
                ctx.log('turn_push_predicted', center=_r(C['center']), overhang=round(overhang, 3))
        theta0 = float(turns[st.get('turn_i', 0)])
        yaw = math.degrees(math.atan2(C['w'][1], C['w'][0]))
        if p.get('turn_align_riser', False) and st.get('turn_i', 0) == 0 and 'riser_yaw' not in st:
            st['riser_yaw'] = yaw if float(p.get('riser_yaw_min', 0.)) <= abs(yaw) < float(p.get('riser_yaw_max', 20.)) else 0.
        ref = st.get('riser_yaw', 0.) if p.get('turn_align_riser', False) else 0.
        res = yaw - ref
        thetas = [theta0 - res, theta0] if abs(res) > float(p.get('turn_align_min_deg', 4.)) else [theta0]
        if ref and theta0 - yaw not in thetas:
            thetas.append(theta0 - yaw)
        thetas += [theta0 + d_ for d_ in p.get('turn_theta_fallback', [])]
        fails = []
        tp = None
        if theta0 < 0:
            east = _f22_east(st) if kon and st.get('turn_i', 0) == 0 else None
            if east is not None and p.get('f22_k_ns'):
                east['ns'], nm = _f22_ns(st, east, thetas[0])
                ctx.log('f22_k_ns', ns=east['ns'], m={str(k): round(v, 4) for k, v in nm.items()})
            tp, fails, (theta, gx, dg, ph, dx, lv), _ = _f22_turn_search(st, thetas, east=east)
            if tp['sol'] is None and east is not None and east.get('ns'):
                ctx.log('f22_k_ns_off', fail=tp['fail'])
                east['ns'] = 0.
                tp, fails, (theta, gx, dg, ph, dx, lv), _ = _f22_turn_search(st, thetas, east=east)
            if tp['sol'] is None and east is not None:
                ctx.log('f22_k_fallback', why='turn_plan', fail=tp['fail'], fails=fails[:8], seconds=round(time.time() - t0, 2))
                kon = False
                st['f22_k_off'] = 'turn_plan'
                turns = list(p.get('turn_deg', []))
                theta0 = float(turns[0])
                thetas = [theta0 - res, theta0] if abs(res) > float(p.get('turn_align_min_deg', 4.)) else [theta0]
                if ref and theta0 - yaw not in thetas:
                    thetas.append(theta0 - yaw)
                thetas += [theta0 + d_ for d_ in p.get('turn_theta_fallback', [])]
                fails, tp, t0 = [], None, time.time()
            elif tp['sol'] is not None and east is not None:
                ctx.log('f22_k_turn', cf=_r(tp['cf']), ov=round(tp['ov_east'], 3), sov=round(tp.get('ov_south', 0.), 3), ns=east.get('ns', 0.),
                        theta=round(theta, 1), dg=dg, gx=gx, gh='gh' in tp['sol'])
        for theta, dg, ph in [] if tp is not None else [(t_, dg, ph) for t_ in thetas
                              for dg, ph in p.get('turn_diag_pitch', [[0, 20], [15, 20], [0, 30]])]:
            for gx in p.get('turn_gx', [0., -.02, .02]):
                for dx, lv in [(dx, lv) for lv in p.get('turn_level_pitches', [10, 5, 20])
                               for dx in p.get('turn_dx', [0., -.03, -.06, -.08, .03])]:
                    tp = _turn_plan(st, theta, gx=gx, diag=dg, pitch=ph, dx=dx, lvl=lv)
                    fails.append(tp['fail'])
                    if tp['sol'] is not None or time.time() - t0 > float(p.get('laptop_plan_seconds', 40)):
                        break
                if tp['sol'] is not None or time.time() - t0 > float(p.get('laptop_plan_seconds', 40)):
                    break
            if tp['sol'] is not None or time.time() - t0 > float(p.get('laptop_plan_seconds', 40)):
                break
        ctx.log('turn_plan', turn_i=st.get('turn_i', 0), theta=round(theta, 1), yaw=round(yaw, 1), ref=round(ref, 1), seconds=round(time.time() - t0, 2),
                overhang=round(overhang, 3), fail=tp['fail'], fails=fails[:8],
                **({} if tp['sol'] is None else dict(cf=_r(tp['cf']), lift=round(tp['lift'], 3), gx=gx, dg=dg, ph=ph, dx=dx, lvl=lv,
                                                          low=tp.get('low'))))
        if tp['sol'] is None:
            return NodeResult(FAIL, 'no_turn_plan', dict(fail=tp['fail'], actions=used))
        sol = tp['sol']
        try:
            if 'gh' in sol:
                used += mv.joints_to({'right': sol['gh'][0]}, grips={'right': 1}, cap=float(p.get('cap_free', .18)), settle=0)
            used += mv.joints_to({'right': sol['g0'][0]}, grips={'right': 1}, cap=float(p.get('cap_free', .18)))
            used += mv.run_pieces('right', sol['g1'], 1, cap=slow, final_tol=.008)
            n = int(p.get('turn_close_steps', 10))
            mv.hold('right', 0, n)
            used += n
            ctx.log('turn_grasp', fingers=_r(io.fingers('right')), used=used)
            first_tr = 'tr0' if 'tr0' in tp['names'] else 'tr1'
            for k in tp['names'][1:]:
                if k == first_tr:
                    mv.hold('right', 0, int(p.get('turn_place_settle', 6)))
                    used += int(p.get('turn_place_settle', 6))
                    Te = pose(np.asarray(tp['Pe'], float), tp['Re'])
                    for fix in range(int(p.get('turn_fix_tries', 2))):
                        err = np.asarray(tp['Pe'], float) - io.tcp('right')[:3, 3]
                        ctx.log('turn_at_place', tcp=_r(io.tcp('right')[:3, 3]), goal=_r(tp['Pe']), err=_r(err),
                                q_cmd=_r(io.q['right']), q=_r(io.joints('right')), used=used)
                        if np.linalg.norm(err[:2]) < float(p.get('turn_fix_tol', .01)):
                            break
                        try:
                            used += mv.line('right', Te, 0, cap=float(p.get('cap_turn_flat', .05)), final_tol=.008)
                        except IKFailure as exc:
                            ctx.log('turn_fix_fail', error=str(exc)[:200])
                            break
                    n = int(p.get('open_steps', 8))
                    mv.hold('right', 1, n)
                    used += n
                    ctx.log('turn_placed', tcp=_r(io.tcp('right')[:3, 3]), used=used)
                g = 1 if k in ('tr0', 'tr1', 'tr2') else 0
                used += mv.run_pieces('right', sol[k], g, cap=float(p.get('cap_turn_flat', .05)) if k.startswith('t') else slow)
                if k == 't0':
                    ctx.log('turn_lifted', fingers=_r(io.fingers('right')), used=used)
        except (IKFailure, OutOfActions) as exc:
            ctx.log('laptop_exec_error', error=f'{type(exc).__name__}: {str(exc)[:300]}', used=used)
            return NodeResult(FAIL, 'turn_exec_error', dict(actions=used))
        st['turn_i'] = st.get('turn_i', 0) + 1
        if theta0 < 0:
            st['f22_k_cw'] = True
            if p.get('f22_p') and tp.get('cf') is not None:
                Rz_ = _rot([0, 0, 1], theta)[:2, :2]
                st['f22_p_prior'] = dict(center=np.asarray(tp['cf'], float).tolist(), w=(Rz_ @ unit(C['w'])).tolist(),
                                         W=float(C['W']), D=float(C['D']), pad=float(p.get('f22_p_pad', .03)))
    tries = 1 + int(p.get('lift_retries', 0))
    for attempt in range(tries):
        for rnd in range(int(p.get('max_pushes', 2)) + 1):
            try:
                used += mv.joints_to({'right': mv.home_q['right'], 'left': mv.home_q['left']},
                                     grips={'right': 0, 'left': 1}, cap=float(p.get('cap_free', .18)))
                f = ctx.perception._new_frame(f'closed_laptop_{rnd}' if not attempt else f'closed_laptop_r{attempt}_{rnd}')
                st['closed'] = _f22_closed(ctx, st, f)
                if p.get('f22_v') and st.get('rack'):
                    try:
                        B_ = percep.rack_body_points(f, st['rack'], st['table_z'])
                        B_ = B_[percep.points_seen(f, B_)] if len(B_) else B_
                        st['f22_v_B'] = B_ if len(B_) >= int(p.get('f22_v_min_pts', 60)) else None
                        ctx.log('f22_v_pts', n=int(len(B_)))
                    except Exception as exc:
                        st['f22_v_B'] = None
                        ctx.log('f22_v_pts', error=f'{type(exc).__name__}: {str(exc)[:120]}')
                if side:
                    st['closed']['riser'] = percep.riser_side_edges(f, st['closed'], st['table_z'])
                if kon and st.get('f22_k_cw'):
                    st['closed'] = _f22_kview(st, st['closed'])
                ctx.log('closed_laptop', frame=f.get('frame'), **_clean(st['closed']))
                if kon and st.get('f22_k_cw') and st['closed']['f22_ov'] < float(p.get('f22_k_ov_min', .015)):
                    st['f22_k_off'] = 'ov'
                    ctx.log('f22_k_fallback', why='ov', ov=round(st['closed']['f22_ov'], 3))
                    r2 = _laptop(ctx)
                    r2.evidence['actions'] = int(r2.evidence.get('actions', 0)) + used
                    return r2
            except OutOfActions:
                return NodeResult(FAIL, 'laptop_budget', dict(actions=used))
            except ValueError as exc:
                ctx.log('closed_laptop_error', error=str(exc))
                return NodeResult(FAIL, 'closed_laptop_not_seen', dict(actions=used))
            t0 = time.time()
            fails = []
            if side:
                combos = [(ys, gd, dg, ph) for dg, ph in p.get('side_diag_pitch', [[0, 20], [20, 20], [0, 30], [35, 20], [20, 35]])
                          for ys in p.get('yaw_scales', [1., .5]) for gd in p.get('side_gd', [0., .015, -.015])]
            else:
                combos = [(ys, gx, dg, ph) for dg, ph in p.get('grasp_diag_pitch', [[0, 20], [15, 20], [0, 30], [30, 20], [75, 0]])
                          for ys in p.get('yaw_scales', [1., .5]) for gx in p.get('grasp_x_offs', [-.02, .02, -.05])]
                if st['closed'].get('f22_ov') is not None:
                    combos = _f22_kcombos(p, st, ctx)
            lc = p.get('grasp_low_c2')
            first = None
            for ys, gx, dg, ph in combos:
                if side:
                    pl = _side_plan(st, gd=gx, yaw_scale=ys, diag=dg, pitch=ph)
                else:
                    pl = _laptop_plan(st, gx_off=gx, yaw_scale=ys, diag=dg, pitch=ph)
                fails.append(pl['fail'])
                if lc and not side and pl['sol'] is not None and not pl['push_d']:
                    tr = _travel(pl['sol']['c2'], pl['sol']['c1'][-1])
                    if first is None:
                        first = (pl, tr)
                    if tr > float(lc[0]) and time.time() - t0 < float(lc[1]):
                        continue
                    if tr > float(lc[0]):
                        pl = first[0]
                    ctx.log('grasp_low_c2', c2_first=round(first[1], 2), c2=round(_travel(pl['sol']['c2'], pl['sol']['c1'][-1]), 2),
                            n=len(fails), combo=[ys, gx, dg, ph])
                    break
                if pl['sol'] is not None or time.time() - t0 > float(p.get('laptop_plan_seconds', 40)):
                    break
            if lc and first is not None and pl['sol'] is None:
                pl = first[0]
            ctx.log('laptop_plan', round=rnd, seconds=round(time.time() - t0, 2), fail=pl['fail'], fails=fails[:8],
                    push_d=pl['push_d'], overhang=round(pl['overhang'], 3),
                    **({} if pl['sol'] is None else dict(yaw=round(pl['yaw'], 1), z_ins=round(pl['z_ins'], 3),
                                                         tgt=_r(pl['tgt']))))
            if st['closed'].get('f22_ov') is not None:
                if pl['sol'] is None:
                    st['f22_k_off'] = 'pick_plan'
                    ctx.log('f22_k_fallback', why='pick_plan', fail=pl['fail'])
                    r2 = _laptop(ctx)
                    r2.evidence['actions'] = int(r2.evidence.get('actions', 0)) + used
                    return r2
                pl['f22_k'] = True
                st.setdefault('f22_k_tried', []).append([dg, ph, float(gx)])
                ctx.log('f22_k_pick', ov=round(st['closed']['f22_ov'], 3), combo=[ys, gx, dg, ph],
                        rack_m=round(min(_f22_rack_margin(st, dg, ph, gx), 9.), 4) if st.get('rack') else None,
                        c2=round(_travel(pl['sol']['c2'], pl['sol']['c1'][-1]), 2), remaining=mv.remaining())
            if pl['sol'] is None and not (pl['push_d'] > 0 and str(pl['fail']).startswith(('grasp', 'carry'))):
                return NodeResult(FAIL, 'no_laptop_plan', dict(fail=pl['fail'], actions=used))
            if pl['push_d'] <= 0:
                break
            if pl['sol'] is not None:
                sol = pl['sol']
            else:
                pa = pl.get('push_arm', 'right')
                ps = (_push_side_seq if side else _push_seq)(st, pa, np.asarray(io.q[pa], float), pl['push_d'])
                if ps.get('fail'):
                    return NodeResult(FAIL, 'no_push_plan', dict(fail=ps['fail'], actions=used))
                sol = ps['sol']
            try:
                pa = pl.get('push_arm', 'right')
                used += mv.joints_to({pa: sol['p0'][0]}, grips={pa: 1}, cap=fast)
                used += mv.run_pieces(pa, sol['p1'], 1, cap=float(p.get('cap_push', .008)) * 2, final_tol=.01)
                used += mv.run_pieces(pa, sol['p2'], 1, cap=float(p.get('cap_push', .008)), final_tol=.01)
                used += mv.run_pieces(pa, sol['p3'], 1, cap=slow)
            except (IKFailure, OutOfActions) as exc:
                ctx.log('laptop_exec_error', error=f'{type(exc).__name__}: {str(exc)[:300]}', used=used)
                return NodeResult(FAIL, 'push_exec_error', dict(actions=used))
            st['pushes'] = st.get('pushes', 0) + 1
        if pl['sol'] is None:
            return NodeResult(FAIL, 'no_laptop_plan', dict(fail=pl['fail'], actions=used))
        arm, sol = pl['arm'], pl['sol']
        pr = None
        if p.get('drag_press') and not side and attempt == 0 and st['closed'].get('f22_ov') is None:
            t1 = time.time()
            pr = _press_plan(st, pl)
            ok_rem = mv.remaining() >= mv.reserve + int(p['drag_press'][3])
            ctx.log('drag_press_plan', ok=pr is not None, rem_ok=ok_rem, remaining=mv.remaining(),
                    seconds=round(time.time() - t1, 2), **({} if pr is None else dict(P=_r(pr['P']), tilt=pr['tilt'],
                                                                                     s=pr['s'], lat=pr['lat'])))
            if not ok_rem:
                pr = None
        try:
            if pr:
                used += mv.joints_to({arm: sol['g0'][0], pr['arm']: pr['pre']}, grips={arm: 1, pr['arm']: 0},
                                     cap=float(p.get('cap_free', .18)))
            else:
                used += mv.joints_to({arm: sol['g0'][0]}, grips={arm: 1}, cap=float(p.get('cap_free', .18)))
            used += mv.run_pieces(arm, sol['g1'], 1, cap=slow, final_tol=.008)
            n = int(p.get('close_steps', 14))
            mv.hold(arm, 0, n)
            used += n
            ctx.log('laptop_grasp', fingers=_r(io.fingers(arm)), tcp=_r(io.tcp(arm)[:3, 3]), used=used)
            if pl.get('f22_k') and p.get('f22_k_zchk') and attempt < tries - 1:
                zh = float(io.tcp(arm)[2, 3]) - _closed_top(st, st['closed'])
                if zh > float(p.get('f22_k_zchk_z', -.0045)) and mv.remaining() >= mv.reserve + int(p.get('lift_retry_min', 150)):
                    m = int(p.get('open_steps', 8))
                    mv.hold(arm, 1, m)
                    used += m
                    used += mv.joints_to({arm: sol['g0'][0]}, grips={arm: 1}, cap=slow)
                    ctx.log('f22_k_high', z=round(zh, 4), combo=st['f22_k_tried'][-1], attempt=attempt, used=used,
                            remaining=mv.remaining())
                    st['f22_k_nhigh'] = st.get('f22_k_nhigh', 0) + 1
                    st['lift_retry'] = attempt + 1
                    continue
            if 'd1' in sol:
                used += mv.run_pieces(arm, sol['d1'], 0, cap=float(p.get('cap_drag', .02)), final_tol=.006)
                if pr:
                    used += mv.run_pieces(pr['arm'], pr['down'], 0, cap=float(p['drag_press'][4]), final_tol=.006,
                                          settle=3)
                    ctx.log('drag_press_down', tcp=_r(io.tcp(pr['arm'])[:3, 3]), used=used)
                m = int(p.get('open_steps', 8))
                mv.hold(arm, 1, m)
                used += m
                used += mv.run_pieces(arm, sol['d2'], 1, cap=float(p.get('cap_drag', .02)), final_tol=.006)
                mv.hold(arm, 0, n)
                used += n
                if pr:
                    used += mv.joints_to({pr['arm']: pr['pre']}, cap=.08, settle=1)
                    used += mv.joints_to({pr['arm']: mv.home_q[pr['arm']]}, grips={pr['arm']: 1},
                                         cap=float(p.get('cap_free', .18)), settle=1)
                    ctx.log('drag_press_up', used=used)
                ctx.log('laptop_regrasp', drag=round(pl.get('drag', 0.), 3), fingers=_r(io.fingers(arm)),
                        tcp=_r(io.tcp(arm)[:3, 3]), used=used, stage2='d3' in sol)
            if 'd3' in sol:
                used += mv.run_pieces(arm, sol['d3'], 0, cap=float(p.get('cap_drag', .02)), final_tol=.006)
                m = int(p.get('open_steps', 8))
                mv.hold(arm, 1, m)
                used += m
                used += mv.run_pieces(arm, sol['d4'], 1, cap=float(p.get('cap_drag', .02)), final_tol=.006)
                mv.hold(arm, 0, n)
                used += n
                ctx.log('laptop_regrasp2', fingers=_r(io.fingers(arm)), tcp=_r(io.tcp(arm)[:3, 3]), used=used)
            for k in ('g2', 'g3', 'c1'):
                used += mv.run_pieces(arm, sol[k], 0, cap=slow)
            ctx.log('laptop_lifted', fingers=_r(io.fingers(arm)), used=used)
            if attempt < tries - 1:
                held = _held_vis(ctx, arm)
                fmax = float(np.max(io.fingers(arm)))
                if p.get('f22_b_lift') and held is not False and fmax < float(p.get('f22_b_lift_f', -.009)):
                    ctx.log('f22_b_lift', held_vis=held, fingers=round(fmax, 4))
                    held = False
                retry = held is False and mv.remaining() >= mv.reserve + int(p.get('lift_retry_min', 150))
                ctx.log('lift_check', attempt=attempt, held=held, retry=retry, remaining=mv.remaining())
                if retry:
                    st['lift_retry'] = attempt + 1
                    continue
            if 'c2a' in sol:
                used += mv.run_pieces(arm, sol['c2a'], 0, cap=float(p.get('cap_carry_flat', slow)), final_tol=.012, settle=4)
                ctx.log('laptop_carried_flat', tcp=_r(io.tcp(arm)[:3, 3]), used=used)
            cu = float(p.get('cap_upright', p.get('cap_turn', .04)))
            slow_up = p.get('cap_upright_slow')
            if slow_up and mv.remaining() >= int(slow_up[1]):
                cu = float(slow_up[0])
                ctx.log('upright_slow', cap=cu, remaining=mv.remaining())
            fc = p.get('c2_fast')
            if fc:
                tr = _travel(sol['c2'], sol['c1'][-1])
                if tr > float(fc[0]):
                    cu = max(cu, float(fc[1]))
                ctx.log('c2_fast', travel=round(tr, 2), cap=cu, remaining=mv.remaining())
            for k, q in enumerate(sol['c2']):
                last = k == len(sol['c2']) - 1
                used += mv.run_pieces(arm, [q], 0, cap=cu, final_tol=.012 if last else .06, settle=6 if last else 1)
                if p.get('drop_abort', False) and _held_vis(ctx, arm) is False:
                    ctx.log('laptop_dropped', piece=k, fingers=_r(io.fingers(arm)), used=used)
                    return NodeResult(FAIL, 'laptop_dropped', dict(actions=used))
            rs = p.get('restand')
            if rs and mv.remaining() >= mv.reserve + int(rs[0]):
                held = _held_vis(ctx, arm)
                ctx.log('restand_check', held=held, remaining=mv.remaining())
                if held is False:
                    u2, pl2 = _restand(ctx, st, arm, pl)
                    used += u2
                    if pl2 is None:
                        return NodeResult(FAIL, 'restand_failed', dict(actions=used))
                    pl, sol = pl2, pl2['sol']
            sa = p.get('ins_settle_above')
            if sa and mv.remaining() >= mv.reserve + int(sa[1]):
                mv.hold(arm, 0, int(sa[0]))
                used += int(sa[0])
                ctx.log('ins_settle_above', steps=int(sa[0]), remaining=mv.remaining())
            if p.get('ins_guard', False):
                used += _guarded_insert(ctx, st, arm, pl)
            else:
                used += mv.run_pieces(arm, sol['c3'], 0, cap=float(p.get('cap_hang', .04)), final_tol=.008)
            ctx.log('laptop_inserted', fingers=_r(io.fingers(arm)), tcp=_r(io.tcp(arm)[:3, 3]), used=used)
            if p.get('insert_check', False):
                used += _insert_search(ctx, st, arm, pl)
            if p.get('api_ins_verify'):
                used += _api_insert_verify(ctx, st, arm, pl)
            n = int(p.get('release_steps', 12))
            rel = float(p.get('laptop_release_grip', .5))
            rp = p.get('ins_repinch')
            if p.get('repinch_only_lid_first') and not st.get('lid_first_trig'):
                rp = None
            if rp:
                T = io.tcp(arm)
                rise = float(T[2, 3] - float(pl['z_ins']))
                down = min(rise - float(rp[2]), float(rp[1]), float(T[2, 3] - st['rack']['top_z'] - .02))
                if rise > float(rp[0]) and down > .005 and mv.remaining() >= mv.reserve + 60:
                    m = int(p.get('open_steps', 8))
                    mv.hold(arm, rel, m)
                    used += m
                    used += mv.line(arm, pose(T[:3, 3] - [0, 0, down], T[:3, :3]), rel,
                                    cap=float(p.get('cap_hang', .025)), final_tol=.006)
                    mv.hold(arm, 0, int(p.get('close_steps', 14)))
                    used += int(p.get('close_steps', 14))
                    ctx.log('ins_repinch', rise=round(rise, 4), down=round(down, 4), tcp=_r(io.tcp(arm)[:3, 3]), used=used)
            ls_ = p.get('lap_rel_stage')
            if ls_:
                mv.hold(arm, float(ls_[0]), int(ls_[1]))
                used += int(ls_[1])
                ctx.log('lap_rel_stage', grip=float(ls_[0]), steps=int(ls_[1]), tcp=_r(io.tcp(arm)[:3, 3]), used=used)
            mv.hold(arm, rel, n)
            used += n
            used += mv.run_pieces(arm, sol['c4'], rel, cap=slow)
        except (IKFailure, OutOfActions) as exc:
            ctx.log('laptop_exec_error', error=f'{type(exc).__name__}: {str(exc)[:300]}', used=used)
            return NodeResult(FAIL, 'laptop_exec_error', dict(actions=used))
        return NodeResult(PASS, None, dict(actions=used))


def _restand(ctx, st, arm, pl):
    """The wrist saw an empty jaw above the slot: the plate slipped out on the way up and mostly ends up standing or leaning against the riser front."""
    p, mv, io = st['p'], st['mv'], st['io']
    used = 0
    try:
        from agraph.local_vision import Sam3Client, mask_cloud
        f = ctx.perception._new_frame('restand')
        tz = st['table_z']
        dets = Sam3Client(timeout=60).detect(f['rgb'], ['laptop'], min_score=.3)
        cam = np.asarray(f['T_world_camera'], float)[:3, 3]
        best = None
        for d in dets:
            try:
                c = mask_cloud(np.asarray(f['depth']), np.asarray(f['K']), np.asarray(f['T_world_camera']), d['mask'])
                r = percep.fit_standing_plate(c, tz, cam)
            except ValueError:
                continue
            G = r['G']
            ok = (r['lean'] < float(p.get('restand_max_lean', 55)) and .08 < r['W'] < .22 and r['rms'] < .012 and
                  -.25 < G[0] < .35 and -.30 < G[1] < .10 and G[2] > tz + .05 and
                  np.linalg.norm(np.asarray(G[:2]) - io.tcp(arm)[:2, 3]) > .08)
            ctx.log('restand_det', score=round(float(d['score']), 3), ok=ok, G=_r(G), lean=round(r['lean'], 1),
                    W=round(r['W'], 3), H=round(r['H'], 3), rms=round(r['rms'], 4))
            if ok and (best is None or d['score'] > best[0]):
                best = (d['score'], r)
    except Exception as exc:
        ctx.log('restand_error', stage='percep', error=f'{type(exc).__name__}: {str(exc)[:160]}')
        return used, None
    if best is None:
        ctx.log('restand_skip', why='no standing plate', n=len(dets))
        return used, None
    r = best[1]
    G, e, u, n = (np.asarray(r[k], float) for k in ('G', 'e', 'u', 'n'))
    C, rk = st['closed'], st['rack']
    Wl, Dl = float(C['W']), float(C['D'])
    Hv = Dl if abs(r['W'] - Wl) < abs(r['W'] - Dl) else Wl
    riser_top = float(C['top_z']) - float(p.get('restand_plate_t', .015))
    dp = float(np.clip(G[2] - riser_top - .015, float(p.get('restand_dp_min', .012)), float(p.get('restand_dp', .025))))
    P0 = G - u * dp
    sr = np.r_[unit(rk['axis']), 0.]
    nr = np.r_[-sr[1], sr[0], 0.]
    slot_c = np.asarray(pl['slot_c'], float)
    floor = st['table_z'] + float(p.get('rack_floor_h', .012))
    z_ins = floor + Hv - dp
    src = np.column_stack((e, u, n))
    t0 = time.time()
    plan = None
    for sgn_s in sorted((1., -1.), key=lambda s_: -float(np.dot(s_ * sr, e))):
        s_ = sgn_s * sr
        Q = np.column_stack((s_, [0, 0, 1.], np.cross(s_, [0, 0, 1.]))) @ src.T
        for cl in (n, -n):
            Rg = _frame(-u, cl)
            Rq = Q @ Rg
            qpre = _solve_multi(st, arm, pose(P0 + u * .06, Rg), [np.asarray(io.q[arm], float)] + list(SEEDS))
            if qpre is None:
                continue
            seq = [('g1', pose(P0, Rg)), ('l1', pose(P0 + [0, 0, .06], Rg)), ('l2', pose(P0 + [0, 0, .10], Rq)),
                   ('c2', pose(np.r_[slot_c, z_ins + float(p.get('insert_above', .07))], Rq)),
                   ('c3', pose(np.r_[slot_c, z_ins], Rq)),
                   ('c4', pose(np.r_[slot_c, z_ins] - Rq[:, 0] * float(p.get('ins_retreat', .08)), Rq))]
            s2, fl = _chain_or_fail(st, arm, seq, qpre, piece=.03, rot_piece=.3)
            if s2 is not None:
                plan = (qpre, dict(zip([k for k, _ in seq], s2)))
                break
            ctx.log('restand_plan_fail', sgn=sgn_s, fail=fl)
        if plan is not None or time.time() - t0 > 30:
            break
    if plan is None:
        ctx.log('restand_skip', why='no plan', seconds=round(time.time() - t0, 2))
        return used, None
    qpre, sol = plan
    ctx.log('restand_plan', P0=_r(P0), dp=round(dp, 4), Hv=round(Hv, 3), z_ins=round(z_ins, 4), lean=round(r['lean'], 1),
            seconds=round(time.time() - t0, 2))
    try:
        used += mv.joints_to({arm: qpre}, grips={arm: 1}, cap=float(p.get('cap_free', .18)))
        used += mv.run_pieces(arm, sol['g1'], 1, cap=float(p.get('cap_slow', .06)), final_tol=.006)
        nc = int(p.get('close_steps', 14))
        mv.hold(arm, 0, nc)
        used += nc
        for k in ('l1', 'l2'):
            used += mv.run_pieces(arm, sol[k], 0, cap=float(p.get('cap_slow', .06)))
        used += mv.run_pieces(arm, sol['c2'], 0, cap=float(p.get('cap_fast', .12)), final_tol=.012)
    except (IKFailure, OutOfActions) as exc:
        ctx.log('restand_error', stage='exec', error=f'{type(exc).__name__}: {str(exc)[:200]}', used=used)
        raise
    ctx.log('restand_done', held=_held_vis(ctx, arm), tcp=_r(io.tcp(arm)[:3, 3]), used=used)
    return used, dict(pl, sol=dict(c3=sol['c3'], c4=sol['c4']), z_ins=z_ins, D=Hv, restand=True)


def _guarded_insert(ctx, st, arm, pl):
    """c3 with contact guard: the last part of the descent (from the wall crests + margin down to the planned floor contact) runs in small Cartesian steps; after each step the finger gap sum and the encoder TCP height are compared with the values before contact."""
    p, mv, io = st['p'], st['mv'], st['io']
    rk = st['rack']
    s = np.r_[unit(rk['axis']), 0.]
    n = np.r_[-s[1], s[0], 0.]
    cap = float(p.get('cap_hang', .025))
    floor = st['table_z'] + float(p.get('rack_floor_h', .012))
    wall = float(rk['top_z'])
    z_ins = float(pl['z_ins'])
    T_end = io.tcp(arm, q=pl['sol']['c3'][-1])
    T0 = io.tcp(arm, q=np.asarray(io.q[arm], float))
    fine = min(float(T0[2, 3] - z_ins), max(0., wall - floor) + float(p.get('ins_guard_margin', .015)))
    stp = float(p.get('ins_guard_step', .005))
    dfs, dzs = float(p.get('ins_guard_df', .0015)), float(p.get('ins_guard_dz', .003))
    offs = [0.] + list(p.get('ins_guard_offsets', [-.006, .006]))
    if pl.get('f22_k') and float(p.get('f22_k_slot', -.007)) < 0 and p.get('f22_k_offs', 1):
        offs = [0.] + [-float(o) for o in offs[1:]]
    used = 0
    pa = p.get('pre_bottom_align')
    sh = _pre_bottom_shift(ctx, st, arm, pl, pa) if pa else 0.
    if sh:
        T_end = T_end.copy()
        T_end[:3, 3] += n * sh
    for k, off in enumerate(offs):
        Te = T_end.copy()
        Te[:3, 3] += n * off
        Tm = Te.copy()
        Tm[2, 3] += fine
        qs = mv.chain_ik(arm, [Tm], np.asarray(io.q[arm], float), piece=.03, rot_piece=.3)
        if qs is None:
            ctx.log('ins_guard', k=k, fail='ik_mid')
            break
        used += mv.run_pieces(arm, qs[0], 0, cap=cap, final_tol=.006, settle=4)
        f0 = float(np.sum(io.fingers(arm)))
        nst = max(1, int(round(fine / stp)))
        hit, qprev = None, np.asarray(io.q[arm], float)
        for i in range(1, nst + 1):
            Tp = Tm.copy()
            Tp[2, 3] -= fine * i / nst
            q = mv.solve_near(arm, Tp, np.asarray(io.q[arm], float), allow_native=False)
            if q is None:
                ctx.log('ins_guard', k=k, fail='ik_step', i=i)
                break
            used += mv.joints_to({arm: q}, cap=cap, tol=.004, settle=4)
            fs = float(np.sum(io.fingers(arm)))
            dz = float(io.tcp(arm)[2, 3] - Tp[2, 3])
            if fs - f0 > dfs or dz > dzs:
                hit = dict(i=i, df=round((fs - f0) * 1e3, 2), dz=round(dz * 1e3, 2),
                           bottom=round(float(Tp[2, 3] - z_ins + floor + dz), 4))
                break
            qprev = q
        if hit is None:
            ctx.log('ins_guard', k=k, off=off, hit=None, f0=round(f0 * 1e3, 2), used=used)
            break
        used += mv.joints_to({arm: qprev}, cap=cap, tol=.004, settle=4)
        hit.update(k=k, off=off, f0=round(f0 * 1e3, 2), f_back=round(float(np.sum(io.fingers(arm))) * 1e3, 2), used=used)
        on_wall = hit['bottom'] > wall - float(p.get('ins_guard_wall_ok', .008))
        hit['on_wall'] = on_wall
        ctx.log('ins_guard', **hit)
        if not on_wall or k == len(offs) - 1 or mv.remaining() < mv.reserve + 60:
            break
        try:
            T = io.tcp(arm, q=np.asarray(io.q[arm], float))
            used += mv.line(arm, pose(T[:3, 3] + [0, 0, .015], T[:3, :3]), 0, cap=cap, final_tol=.006)
        except IKFailure as exc:
            ctx.log('ins_guard', k=k, fail='lift', error=str(exc)[:200])
            break
    if sh:
        T = io.tcp(arm, q=np.asarray(io.q[arm], float))
        bz = float(T[2, 3] - z_ins)
        if bz < float(pa[4]):
            try:
                used += mv.line(arm, pose(T[:3, 3] - n * sh, T[:3, :3]), 0, cap=float(pa[5]), final_tol=.004)
                ctx.log('pre_align_back', shift=round(sh, 4), bz=round(bz, 4), used=used)
            except IKFailure as exc:
                ctx.log('pre_align_back', shift=round(sh, 4), fail='ik', error=str(exc)[:200])
        else:
            ctx.log('pre_align_back', shift=round(sh, 4), bz=round(bz, 4), skip='not_down')
    return used


def _pre_bottom_shift(ctx, st, arm, pl, pa):
    p, mv, io = st['p'], st['mv'], st['io']
    if mv.remaining() < mv.reserve + int(pa[3]):
        ctx.log('pre_align', skip='budget', remaining=mv.remaining())
        return 0.
    floor = st['table_z'] + float(p.get('rack_floor_h', .012))
    D = float(pl['z_ins']) - floor
    try:
        f = ctx.perception._new_frame('pre_align')
        fit = percep.held_plate_lean(f, io.tcp(arm)[:3, 3], st['rack']['axis'], float(st['closed']['W']), D)
    except Exception as exc:
        ctx.log('pre_align', skip='fit_error', error=f'{type(exc).__name__}: {str(exc)[:160]}')
        return 0.
    if fit is None:
        ctx.log('pre_align', skip='no_fit')
        return 0.
    phi, psi, a0, sc = fit
    sh = 0.
    if phi >= float(pa[0]):
        sh = -float(np.clip(D * math.sin(math.radians(float(pa[1]) * phi)), 0., float(pa[2])))
    ctx.log('pre_align', phi=phi, psi=psi, a0=a0, score=round(sc, 3), D=round(D, 4), shift=round(sh, 4))
    return sh


def _f22_untilt(ctx, st, arm, pl, f, T, top, ok, k):
    p, mv = st['p'], st['mv']
    B = st.get('f22_v_B')
    if B is None or st.get('f22_v_n', 0) >= int(p.get('f22_v_max', 2)):
        return 0
    rk = st['rack']
    D, wall = float(pl['D']), float(rk['top_z'])
    floor = st['table_z'] + float(p.get('rack_floor_h', .012))
    tcp = np.asarray(T[:3, 3], float)
    inset = float(np.clip(top - tcp[2], .005, .05))
    try:
        r = percep.held_plate_tilt(f, B, tcp, rk['axis'], float(st['closed']['W']), D, inset)
    except Exception as exc:
        ctx.log('f22_v_tilt', k=k, error=f'{type(exc).__name__}: {str(exc)[:120]}')
        return 0
    delta = (D - inset) * math.sin(math.radians(r['theta']))
    act = (abs(delta) >= float(p.get('f22_v_ok', .03) if ok else p.get('f22_v_no', .02)) and
           r['agree'] >= float(p.get('f22_v_agree', .6)))
    ctx.log('f22_v_tilt', k=k, theta=r['theta'], agree=round(r['agree'], 2), seen=round(r['seen'], 2),
            delta=round(delta, 4), inset=round(inset, 4), ok=ok, act=act)
    if not act:
        return 0
    cap_ = float(p.get('f22_v_cap', 30.))
    th = float(np.clip(float(p.get('f22_v_gain', .8)) * r['theta'], -cap_, cap_))
    a = math.radians(th)
    z = np.array([0., 0., 1.])
    dn = -math.cos(a) * z + math.sin(a) * np.asarray(r['n'], float)
    s = np.r_[unit(rk['axis']), 0.]
    R = _rot(s, th)
    if (R @ dn) @ z > -.999:
        R = _rot(s, -th)
    z_up = max(float(tcp[2]), wall + .015 + (D - inset))
    z_dn = max(floor + (D - inset) + float(p.get('insert_press', .004)), wall + .02,
               float(tcp[2]) - float(p.get('insert_max_down', .06)))
    st['f22_v_n'] = st.get('f22_v_n', 0) + 1
    used, cap = 0, float(p.get('cap_hang', .025))
    xy = np.asarray(tcp[:2], float)
    sh = 0.
    if p.get('f22_v_recentre', True):
        n2 = np.array([-s[1], s[0]])
        slot0 = np.asarray(rk['center'], float) + n2 * (float((rk.get('slot') or {}).get('off') or 0.) +
                                                         float(p.get('slot_bias', 0.)))
        res = (D - inset) * math.sin(math.radians(r['theta'] - th)) * float(np.asarray(r['n'], float)[:2] @ n2)
        lim = float(p.get('f22_v_shift_max', .03))
        sh = float(np.clip((slot0 - xy) @ n2 - res, -lim, lim))
        xy = xy + n2 * sh
    try:
        used += mv.line(arm, pose([tcp[0], tcp[1], z_up], T[:3, :3]), 0, cap=cap, final_tol=.006)
        used += mv.line(arm, pose([xy[0], xy[1], z_up], R @ T[:3, :3]), 0, cap=cap, final_tol=.006)
        used += mv.line(arm, pose([xy[0], xy[1], z_dn], R @ T[:3, :3]), 0, cap=cap, final_tol=.006)
        ctx.log('f22_v_fix', k=k, turn=round(th, 1), z_up=round(z_up, 4), z_dn=round(z_dn, 4), shift=round(sh, 4),
                used=used)
    except IKFailure as exc:
        st['f22_v_n'] = int(p.get('f22_v_max', 2))
        ctx.log('f22_v_fail', k=k, turn=round(th, 1), error=str(exc)[:200], used=used)
    return used


def _insert_search(ctx, st, arm, pl):
    """Closed-loop slot entry while still holding: the head camera measures the top of the upright plate;
    bottom = top - D. If the bottom is not >= 2 cm below the wall crests the plate sits on a wall (it slips up
    in the pinch, so the TCP height cannot tell): lift it clear, shift across the slot by the next offset and
    lower so that the bottom reaches the rack floor."""
    p, mv, io = st['p'], st['mv'], st['io']
    rk = st['rack']
    s = np.r_[unit(rk['axis']), 0.]
    n = np.r_[-s[1], s[0], 0.]
    slot_xy = np.asarray(pl['slot_c'], float)
    D, tz = float(pl['D']), st['table_z']
    wall = float(rk['top_z'])
    floor = tz + float(p.get('rack_floor_h', .012))
    used = 0
    offs = list(p.get('insert_offsets', [-.006, .006, -.012, .012]))
    cur_off = 0.
    for k in range(len(offs) + 1):
        mv.hold(arm, 0, int(p.get('insert_settle', 3)))
        used += int(p.get('insert_settle', 3))
        f = ctx.perception._new_frame(f'insert_{k}')
        top, npx = percep.held_plate_top(f, slot_xy, rk['axis'], tz, wall + .015,
                                         zmax=floor + D + float(p.get('insert_top_window', .06)))
        if top is None and p.get('ins_any_colour'):
            top, npx = percep.held_plate_top(f, slot_xy, rk['axis'], tz, wall + .015, any_colour=True,
                                             zmax=floor + D + float(p.get('insert_top_window', .06)))
        nr = p.get('ins_none_recheck')
        if top is None and nr:
            mv.hold(arm, 0, int(nr[0]))
            used += int(nr[0])
            f = ctx.perception._new_frame(f'insert_{k}r')
            top, npx = percep.held_plate_top(f, slot_xy, rk['axis'], tz, wall + .015, any_colour=True,
                                             a_rng=(float(nr[2]), float(nr[3])), min_n=int(nr[1]),
                                             zmax=floor + D + float(p.get('insert_top_window', .06)))
            ctx.log('ins_none_recheck', k=k, top=None if top is None else round(top, 4), n=npx)
        T = io.tcp(arm)
        if k == 0:
            Pref = T[:3, 3].copy()
        bottom = None if top is None else top - D
        ok = bottom is not None and bottom < wall - float(p.get('insert_depth_ok', .02))
        ctx.log('insert_check', k=k, top=None if top is None else round(top, 4), n=npx,
                bottom=None if bottom is None else round(bottom, 4), wall=round(wall, 4), ok=ok, tcp=_r(T[:3, 3]))
        if (pl.get('f22_k') and p.get('f22_v') and bottom is not None and k < len(offs) and
                mv.remaining() >= mv.reserve + int(p.get('f22_v_budget', 60))):
            u_ = _f22_untilt(ctx, st, arm, pl, f, T, top, ok, k)
            if u_:
                used += u_
                cur_off = 0.
                continue
        if ok or bottom is None or k == len(offs) or mv.remaining() < mv.reserve + 40:
            break
        lift = max(0., bottom - wall) + .015
        doff = offs[k] - cur_off
        cur_off = offs[k]
        P0 = T[:3, 3]
        sh = n * doff
        if p.get('insert_anchor'):
            sh = Pref + n * offs[k] - P0
            sh[2] = 0.
        down = min(bottom - floor, float(p.get('insert_max_down', .06)))
        try:
            used += mv.line(arm, pose(P0 + [0, 0, lift], T[:3, :3]), 0, cap=float(p.get('cap_hang', .025)), final_tol=.006)
            used += mv.line(arm, pose(P0 + sh + [0, 0, lift], T[:3, :3]), 0, cap=float(p.get('cap_hang', .025)),
                            final_tol=.004)
            used += mv.line(arm, pose(P0 + sh + [0, 0, -down + float(p.get('insert_press', .004))], T[:3, :3]), 0,
                            cap=float(p.get('cap_hang', .025)), final_tol=.006)
        except IKFailure as exc:
            ctx.log('insert_fix_fail', error=str(exc)[:200])
            break
    return used


API_INS_PROMPT = (
    "Robot simulation, overhead camera crop. A robot gripper holds a closed laptop (a thin plate, standing "
    "vertically) and has just lowered it to insert its bottom edge into a small laptop stand (a low block with a "
    "narrow slot, usually wooden/brown, sometimes another colour) on the table.\n"
    "When the laptop is correctly inside the slot, part of the stand is visible right in front of the laptop's lower "
    "part (the stand's near wall overlaps the bottom of the laptop in the image). When the laptop missed the slot and "
    "landed on the camera side of the stand, the stand is hidden behind the laptop and no stand is visible near the "
    "laptop's bottom (or only a sliver peeks out at the very bottom/side edge).\n"
    "Question: is the stand's near wall clearly visible in front of the laptop's lower part?\n"
    "Also: in the image, on which side of the laptop's bottom edge is the stand's slot (where the laptop should move "
    "to)? \"left\" or \"right\" in image coordinates, \"under\" if already inside, \"unknown\" if not visible.\n"
    'Answer JSON only: {"stand_in_front": true|false, "stand_visible": "front"|"behind_sliver"|"side"|"none", '
    '"stand_side": "left"|"right"|"under"|"unknown", "confidence": 0-1, "reason": "few words"}')


def _api_crop(ctx, st, arm, k):
    """Head frame cropped (220 px, x2) around the held plate's lower half for the semantic check."""
    from PIL import Image
    from agraph.vendor.perception_geometry import project
    f = ctx.perception._new_frame(f'insert_api_{k}')
    T = st['io'].tcp(arm)
    c = np.r_[T[:2, 3], (T[2, 3] + st['table_z']) / 2]
    u, v = project(c[None], np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float))[0]
    h, w = np.asarray(f['rgb']).shape[:2]
    S = 110
    x0, y0 = int(min(max(u - S, 0), w - 2 * S)), int(min(max(v - S, 0), h - 2 * S))
    path = f['directory'] / 'api_crop.png'
    Image.fromarray(np.asarray(f['rgb'])).crop((x0, y0, x0 + 2 * S, y0 + 2 * S)).resize((4 * S, 4 * S)).save(path)
    rk = st['rack']
    n = np.r_[-unit(rk['axis'])[1], unit(rk['axis'])[0], 0.]
    du = project(np.array([c + n * .03]), np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float))[0][0] - u
    st['api_img_right'] = n if du > 0 else -n
    return str(path)


def _api_seated(ctx, st, arm, k):
    try:
        ans = ctx.agent.ask('laptop_insert_verify', API_INS_PROMPT, images=[_api_crop(ctx, st, arm, k)],
                            schema={'type': 'object', 'required': ['stand_in_front']})
    except Exception as exc:
        ctx.log('api_ins_verify', k=k, error=f'{type(exc).__name__}: {str(exc)[:160]}')
        return None
    v = ans.get('stand_in_front')
    st['api_side'] = ans.get('stand_side')
    ctx.log('api_ins_verify', k=k, seated=v, side=ans.get('stand_side'), visible=ans.get('stand_visible'),
            conf=ans.get('confidence'), reason=str(ans.get('reason', ''))[:100])
    return v if isinstance(v, bool) else None


def _api_insert_verify(ctx, st, arm, pl):
    p, mv, io = st['p'], st['mv'], st['io']
    shift, lift, need = [float(x) for x in p['api_ins_verify']]
    lift = max(lift, float(st['rack']['top_z']) - st['table_z'] + .02)
    used = 0
    T0 = io.tcp(arm)
    P0 = T0[:3, 3].copy()
    seated = _api_seated(ctx, st, arm, 0)
    if seated is not False:
        return used
    side = st.get('api_side')
    right = st.get('api_img_right')
    if right is None:
        return used
    if side in ('left', 'right'):
        dirn = right if side == 'right' else -right
        offs = [dirn * shift, dirn * 2 * shift]
    else:
        offs = [right * shift, -right * shift]
    cap = float(p.get('api_ins_cap', p.get('cap_hang', .025)))
    for k, off in enumerate(offs, 1):
        if mv.remaining() < mv.reserve + need:
            ctx.log('api_ins_fix_skip', k=k, remaining=mv.remaining())
            break
        try:
            T = io.tcp(arm)
            for Tg in (pose(T[:3, 3] + [0, 0, lift], T0[:3, :3]), pose(P0 + off + [0, 0, lift], T0[:3, :3]),
                       pose(P0 + off + [0, 0, -float(p.get('insert_press', .004))], T0[:3, :3])):
                try:
                    used += mv.line(arm, Tg, 0, cap=cap, final_tol=.006)
                except IKFailure:
                    qs = mv.chain_ik(arm, [Tg], np.asarray(io.q[arm], float), piece=.01, rot_piece=.2)
                    if qs is None:
                        raise
                    used += mv.run_pieces(arm, qs[0], 0, cap=cap, final_tol=.006, settle=4)
            ctx.log('api_ins_fix', k=k, off=_r(off), side=side, tcp=_r(io.tcp(arm)[:3, 3]), used=used)
        except (IKFailure, OutOfActions) as exc:
            ctx.log('api_ins_fix_fail', k=k, error=f'{type(exc).__name__}: {str(exc)[:200]}')
            break
        seated = _api_seated(ctx, st, arm, k)
        if seated is not False:
            break
        if side not in ('left', 'right') and st.get('api_side') in ('left', 'right'):
            break
    return used

def _home(ctx):
    st = _st(ctx)
    n = st['p'].get('home_open_only')
    if n:
        try:
            st['mv'].hold('left', 1, 0)
            st['mv'].hold('right', 1, int(n), homing=True)
        except OutOfActions:
            return NodeResult(FAIL, 'no_actions_for_home', {})
        return NodeResult(PASS, None, dict(actions=int(n), remaining=st['mv'].remaining(), open_only=True))
    try:
        used = st['mv'].home()
    except OutOfActions:
        return NodeResult(FAIL, 'no_actions_for_home', {})
    return NodeResult(PASS, None, dict(actions=used, remaining=st['mv'].remaining()))


def _f22_hs_again(ctx, st):
    """f22_b: after the laptop work, is the headset still lying on the table?"""
    from agraph.local_vision import Sam3Client, mask_cloud
    p, mv, io = st['p'], st['mv'], st['io']
    used = mv.joints_to({'right': mv.home_q['right'], 'left': mv.home_q['left']}, grips={'right': 1, 'left': 1},
                        cap=float(p.get('cap_free', .18)))
    f = ctx.perception._new_frame('f22_b_hs')
    tz = st['table_z']
    bases = [io.base_transform(a)[:2, 3] for a in io.arms]
    try:
        hs = _find_hs(ctx, st, f, percep.cloud(f), tz, bases)
    except ValueError as exc:
        ctx.log('f22_b_hs', found=False, why=str(exc)[:80], used=used)
        return used, None
    dets = Sam3Client(timeout=60).detect(f['rgb'], ['ear cup'], min_score=float(p['hs_cups'][0]))
    ms = []
    for d in dets:
        c = mask_cloud(np.asarray(f['depth']), np.asarray(f['K']), np.asarray(f['T_world_camera']), d['mask'])
        c = c[np.isfinite(c).all(1)]
        c = c[(c[:, 2] > tz + .005) & (c[:, 2] < tz + .13)]
        if len(c) >= 30:
            ms.append(np.median(c[:, :2], 0))
    ctr = np.asarray(hs['center'], float)
    ncup = sum(1 for m in ms if np.linalg.norm(m - ctr) <= float(p.get('f22_h_r', .15)))
    d_stand = float(np.linalg.norm(ctr - np.asarray(st['saddle']['ridge'], float)[:2])) if st.get('saddle') else 9.
    d_rack = float(np.linalg.norm(ctr - np.asarray(st['rack']['center'], float)[:2])) if st.get('rack') else 9.
    ok = ncup >= 1 and d_stand > float(p.get('f22_b_stand_r', .15)) and d_rack > float(p.get('f22_b_rack_r', .10))
    ctx.log('f22_b_hs', found=True, on_table=bool(ok), cups=ncup, n_det=len(dets), center=_r(ctr), bridge=_r(hs['bridge']),
            d_stand=round(d_stand, 3), d_rack=round(d_rack, 3), frame=f.get('frame'), used=used)
    return used, (hs if ok else None)


def _f22_rack_hull(st):
    rk = st.get('rack')
    if not rk:
        return ()
    return ((np.asarray(rk['center'], float), unit(rk['axis']), max(float(rk.get('length') or 0.), .10) / 2 + .05, .055),)


def _headset_late(ctx):
    """The start's late headset node, then (f22_b) further attempts while the headset is still on the table."""
    st = _st(ctx)
    pb = st['p']
    if pb.get('f22_l') or pb.get('f22_b'):
        st['f22_hulls'] = _f22_rack_hull(st)
    r = _headset_late0(ctx)
    if not (pb.get('f22_b') and pb.get('f22_b_hs', 1) and pb.get('hs_cups') and 'headset' in st):
        return r
    used_all = int(r.evidence.get('actions', 0))
    for n in range(int(pb.get('f22_b_hs_max', 1))):
        if st['mv'].remaining() < int(pb.get('f22_b_hs_min', 190)):
            break
        try:
            used, hs = _f22_hs_again(ctx, st)
        except Exception as exc:
            ctx.log('f22_b_hs', error=f'{type(exc).__name__}: {str(exc)[:160]}')
            break
        used_all += used
        if hs is None:
            break
        st['headset'] = hs
        st['hs_late'] = True
        st['hs_aimed'] = True
        for k in ('hs_regrasped', 'hs_lifted', 'hs_slipped', 'hs_adj', 'relayed', 'hs_touched'):
            st.pop(k, None)
        ctx.log('f22_b_hs_retry', n=n, bridge=_r(hs['bridge']), remaining=st['mv'].remaining())
        r = _headset(ctx)
        used_all += int(r.evidence.get('actions', 0))
    r.evidence['actions'] = used_all
    return r


def _headset_late0(ctx):
    st = _st(ctx)
    if not st.get('hs_deferred'):
        return NodeResult(PASS, None, dict(actions=0))
    st['hs_late'] = True
    left = st['mv'].remaining()
    if left < int(st['p'].get('hs_late_min', 150)):
        ctx.log('headset_late_skip', remaining=left)
        return NodeResult(FAIL, 'headset_late_budget', dict(actions=0))
    try:
        used = st['mv'].joints_to({'right': st['mv'].home_q['right']}, grips={'right': 1},
                                  cap=float(st['p'].get('cap_free', .18)))
    except (IKFailure, OutOfActions) as exc:
        ctx.log('headset_late_error', error=str(exc)[:200])
        return NodeResult(FAIL, 'headset_late_budget', dict(actions=0))
    if st.get('hs_missed') or st['p'].get('f22_l'):
        try:
            used += st['mv'].joints_to({'left': st['mv'].home_q['left']}, grips={'left': 1},
                                       cap=float(st['p'].get('cap_free', .18)))
            f = ctx.perception._new_frame('hs_late_survey')
            bases = [st['io'].base_transform(a)[:2, 3] for a in st['io'].arms]
            old = np.asarray(st['headset']['bridge'], float) if st.get('headset') else None
            st['headset'] = _find_hs(ctx, st, f, percep.cloud(f), st['table_z'], bases)
            ctx.log('hs_late_survey', frame=f.get('frame'), headset=_clean(st['headset']))
            if not st.get('hs_missed'):
                ctx.log('f22_l_survey', moved=None if old is None else round(float(np.linalg.norm(
                    np.asarray(st['headset']['bridge'], float) - old)), 4), bridge=_r(st['headset']['bridge']))
        except (ValueError, IKFailure, OutOfActions) as exc:
            ctx.log('hs_late_survey_error', error=f'{type(exc).__name__}: {str(exc)[:200]}')
    r = _headset(ctx)
    r.evidence['actions'] = int(r.evidence.get('actions', 0)) + used
    return r


def build_graph(ctx):
    nodes = dict(survey=Node('survey', _survey, postcondition='headset + saddle localized from depth'),
                 headset=Node('headset', _headset, postcondition='headset released over the saddle'),
                 lid0=Node('lid0', _lid0, postcondition='lid closed first when the headset carry crosses the laptop'),
                 lid=Node('lid', _lid_main, postcondition='laptop lid swept closed'),
                 laptop=Node('laptop', _laptop, postcondition='laptop released upright in the rack slot'),
                 headset_late=Node('headset_late', _headset_late, postcondition='deferred headset hung'),
                 home=Node('home', _home, postcondition='both arms at start joints, grippers open'))
    edges = dict(survey={PASS: 'lid0', FAIL: 'home', UNKNOWN: 'home'},
                 lid0={PASS: 'headset', FAIL: 'headset', UNKNOWN: 'headset'},
                 headset={PASS: 'lid', FAIL: 'lid', UNKNOWN: 'lid'},
                 lid={PASS: 'laptop', FAIL: 'headset_late', UNKNOWN: 'headset_late'},
                 laptop={PASS: 'headset_late', FAIL: 'headset_late', UNKNOWN: 'headset_late'},
                 headset_late={PASS: 'home', FAIL: 'home', UNKNOWN: 'home'},
                 home={PASS: DONE, FAIL: DONE, UNKNOWN: DONE})
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 4)),
                 max_transitions=int(ctx.params.get('max_transitions', 20)),
                 description='depth-only headset hang, then home')
