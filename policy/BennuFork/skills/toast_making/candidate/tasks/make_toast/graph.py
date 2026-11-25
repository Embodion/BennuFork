"""make_toast: two bread slices from the shelf into the two toaster slots, press the lever, arms home."""
from __future__ import annotations

import threading
import time

import numpy as np

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult
from agraph.local_vision import Sam3Client, mask_cloud
from agraph.vendor.robot_io import IKFailure
from agraph.skills import BudgetExhausted

from . import perc, slotcheck
from . import f26

TASK_ID = 'make_toast'
JAW_K, JAW_0 = 0.108, -0.0192
PATH_LINKS = ('link3', 'link4', 'link5', 'link6', 'link7', 'link8')
AWAY = np.array([0., 1., 0.])


def _gap_cmd(gap):
    return float(np.clip((gap - JAW_0) / JAW_K, 0., 1.))


def _pose(R, xyz):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def _down(closing, tilt_deg=0., away=None):
    """x = approach (down, optionally pitched toward ``away``), y = closing axis (horizontal), z = x cross y."""
    y = np.r_[np.asarray(closing, float)[:2], 0.]
    y /= np.linalg.norm(y)
    x = np.array([0., 0., -1.])
    if tilt_deg and away is not None:
        long = np.cross(y, [0., 0., 1.])
        if float(long[:2] @ np.asarray(away, float)[:2]) < 0:
            long = -long
        t = np.radians(tilt_deg)
        x = long * np.sin(t) - np.array([0., 0., 1.]) * np.cos(t)
    return np.column_stack((x, y, np.cross(x, y)))


def _sam(ctx):
    if 'sam' not in ctx.facts:
        ctx.facts['sam'] = Sam3Client(timeout=float(ctx.params.get('sam3_timeout', 60)))
    return ctx.facts['sam']


_PLOCK = threading.RLock()


def _head(ctx, stage):
    with _PLOCK:
        ctx.perception.observe(stage)
        return ctx.perception._last


def _wrist(ctx, arm, stage):
    with _PLOCK:
        meta = ctx.perception.observe_wrist(arm, stage)
        if not meta.get('available'):
            return None
        return ctx.perception.last_views[meta['camera']]


def _solve_ok(ctx, arm, T, max_joint_dev=None):
    """IK feasible (and, with ``max_joint_dev``, no joint farther than that from the arm's start joints: far
    branches near the reach limit fold the arm through itself on the way)."""
    try:
        q = np.asarray(ctx.skills.io.solve(arm, T)['joint_value'], float)
    except IKFailure:
        return False
    if max_joint_dev is not None:
        dev = float(np.max(np.abs(q - ctx.skills.home_q[arm])[:5]))
        if dev > float(max_joint_dev):
            return False
    return True


def _linear(ctx, arm, goal_xyz, R, grip, step, tol=None, final_tol=None, final_max=None):
    sk = ctx.skills
    start = sk.io.tcp(arm)[:3, 3]
    goal = np.asarray(goal_xyz, float)
    n = max(1, int(np.ceil(np.linalg.norm(goal - start) / step)))
    used = 0
    for k in range(1, n + 1):
        last = k == n
        used += sk._goto(arm, _pose(R, start + (goal - start) * k / n), grip,
                         tol=final_tol if (last and final_tol) else tol,
                         max_actions=final_max if (last and final_max) else None)
    return used


def _path_low(ctx, arm, q0, q1, n=12):
    """Lowest link-origin height along the straight joint path q0 -> q1 (encoder FK, URDF)."""
    io = ctx.skills.io
    lo = np.inf
    for f in np.linspace(0., 1., n):
        tf = io.link_transforms(arm, q=q0 + (q1 - q0) * f, fingers=np.zeros(2))
        lo = min(lo, min(float(T[2, 3]) for name, T in tf.items() if name in PATH_LINKS))
    return lo


def _joint_goto(ctx, arm, T, grip, max_actions=80, tol=.01):
    """Large re-orientations: IK once, then straight joint-space steps (<= home_joint_step rad per action).
    A path dipping a link toward the table is re-solved a few times (other IK branch), else raised first."""
    sk, io = ctx.skills, ctx.skills.io
    floor = float(ctx.params['grasp_mt'].get('path_floor', .80))
    q0 = io.joints(arm)
    goal = None
    for _ in range(int(ctx.params['grasp_mt'].get('path_resolves', 4))):
        cand = np.asarray(io.solve(arm, T)['joint_value'], float)
        if _path_low(ctx, arm, q0, cand) > floor:
            goal = cand
            break
        goal = cand if goal is None else goal
    else:
        ctx.log('joint_path_low', arm=arm, target=T[:3, 3].round(3).tolist())
    step = float(sk.p['home_joint_step'])
    used = 0
    for _ in range(int(max_actions)):
        d = goal - io.joints(arm)
        if float(np.max(np.abs(d))) < tol:
            break
        sk._guard()
        io.q[arm] = io.joints(arm) + d * min(1., step / max(float(np.max(np.abs(d))), 1e-12))
        io.g[arm] = grip
        io.step()
        used += 1
    return used


def _via_high(ctx, arm, T, grip, zs=None):
    """Long moves: rise straight up (current orientation), re-orient high above the goal, then come down.
    Keeps hand and forearm above the toaster / shelf instead of sweeping through them."""
    G = ctx.params['grasp_mt']
    io = ctx.skills.io
    cur = io.tcp(arm)
    goal = T[:3, 3]
    if np.linalg.norm(goal[:2] - cur[:2, 3]) <= float(G['via_min_dist']):
        return _joint_goto(ctx, arm, T, grip)
    for zh in (zs or G['via_z']):
        zh = max(zh, goal[2], cur[2, 3])
        up = _pose(cur[:3, :3], [cur[0, 3], cur[1, 3], zh])
        over = _pose(T[:3, :3], [goal[0], goal[1], zh])
        if _solve_ok(ctx, arm, up) and _solve_ok(ctx, arm, over):
            try:
                _linear(ctx, arm, up[:3, 3], up[:3, :3], grip, .04, tol=(.01, .1))
                _joint_goto(ctx, arm, over, grip)
                _linear(ctx, arm, goal, T[:3, :3], grip, .03, tol=(.008, .08))
                return 0
            except IKFailure as exc:
                ctx.log('via_high_failed', arm=arm, z=zh, error=str(exc.diagnostics)[:160])
                break
    return _joint_goto(ctx, arm, T, grip)


def _go_home(ctx, arm):
    """Raise above the scene half way back, then the joint-space home."""
    sk, io = ctx.skills, ctx.skills.io
    try:
        Th = io.tcp(arm, q=sk.home_q[arm])
        cur = io.tcp(arm)
        if np.linalg.norm(Th[:2, 3] - cur[:2, 3]) > float(ctx.params['grasp_mt']['via_min_dist']):
            up = cur.copy()
            up[2, 3] = max(cur[2, 3], float(ctx.params['grasp_mt']['via_z'][0]))
            if _solve_ok(ctx, arm, up):
                _joint_goto(ctx, arm, up, io.g[arm], max_actions=30)
    except Exception as exc:
        ctx.log('go_home_raise_failed', arm=arm, error=str(exc)[:160])
    return sk.home(arm)


def _survey(ctx, stage):
    P = ctx.params['perception_mt']
    f = _head(ctx, stage)
    sam = _sam(ctx)
    row0 = ctx.facts.get('row')
    min_top = None if row0 is None or not P.get('min_top_below') else float(row0['top_z']) - float(P['min_top_below'])
    sl = perc.find_slices(sam, f, P, log=ctx.log, exclude=_in_toaster(ctx), min_top=min_top)
    return f, sl


def _in_toaster(ctx):
    """xy -> True inside a (slightly grown) slot rectangle of the surveyed toaster."""
    t = ctx.facts.get('toaster')
    m = float(ctx.params['perception_mt'].get('exclude_margin', 0.))
    if t is None or m <= 0:
        return None
    la = np.asarray(t['long_axis'], float)[:2]
    la = la / np.linalg.norm(la)
    w = np.array([-la[1], la[0]])
    S = [(np.asarray(s['center'], float)[:2], .5 * float(s.get('length') or .13) + m, .5 * float(s.get('width') or .03) + m)
         for s in t['slots']]
    return lambda xy: any(abs(float((np.asarray(xy) - c) @ la)) < hl and abs(float((np.asarray(xy) - c) @ w)) < hw
                          for c, hl, hw in S)


def _survey_node(ctx):
    P = ctx.params['perception_mt']
    f, sl = _survey(ctx, 'survey')
    avoid = [] if sl is None else [x['center'] for x in sl['slices']]
    toaster = perc.find_toaster(_sam(ctx), f, P, avoid_xy=avoid, log=ctx.log)
    n = ctx.facts['survey_tries'] = ctx.facts.get('survey_tries', 0) + 1
    if sl is None or toaster is None or len(sl['slices']) < 2:
        if n >= 3:
            return NodeResult(FAIL, 'survey_failed', dict(slices=None if sl is None else len(sl['slices']),
                                                          toaster=toaster is not None))
        return NodeResult(UNKNOWN, 'survey_retry', {})
    if len(toaster['slots']) < 2:
        toaster = _second_slot(ctx, f, toaster)
    toaster = f26.top_fix(ctx, f, toaster)
    ctx.facts.update(toaster=toaster, row=sl, slots_free=list(range(len(toaster['slots']))))
    try:
        ctx.facts['lever'] = perc.find_lever(_sam(ctx), f, f26.lev_t(ctx, toaster), P, log=ctx.log)
    except Exception as exc:
        ctx.log('lever_survey_failed', error=str(exc)[:200])
    return NodeResult(PASS, None, dict(slices=len(sl['slices']), slots=len(toaster['slots'])))


def _second_slot(ctx, f, toaster):
    """Only one slot opening seen: mirror it across the toaster body centre (SAM3 body mask, ray-plane at top)."""
    P = ctx.params['perception_mt']
    s0 = np.asarray(toaster['slots'][0]['center'], float)
    la = np.asarray(toaster['long_axis'], float)
    w = np.array([-la[1], la[0]])
    pitch = float(np.clip(toaster['slots'][0]['width'] + float(P['divider']), .025, .07))
    side = float(toaster.get('side_hint') or 0.)
    how = 'wide_mask_side'
    if side == 0.:
        dets = perc.detect(_sam(ctx), f, P['body_phrases'], float(P['body_min_score']))
        best = None
        for d in dets:
            pts = perc.ray_plane(f['K'], f['T_world_camera'], perc._pix(d['mask']), toaster['top_z'])[:, :2]
            c = np.median(pts, 0)
            if np.linalg.norm(c - s0) < .08 and (best is None or d['score'] > best[0]):
                best = (d['score'], c)
        if best is not None:
            side, how = (1. if float((best[1] - s0) @ w) >= 0 else -1.), 'body_side'
        else:
            side, how = 1., 'default'
    off = pitch
    ctx.log('second_slot', how=how, side=side, pitch=pitch)
    s1 = s0 + w * off * side
    toaster = dict(toaster)
    toaster['slots'] = [toaster['slots'][0], dict(toaster['slots'][0], center=s1.tolist(), mirrored=True)]
    return toaster


def _slice_target(ctx, sl):
    """Next slice: the free end of the row nearest the toaster (outer finger never between slices)."""
    t = np.asarray(ctx.facts['toaster']['body_center'], float)
    axis = np.asarray(sl['axis'], float)
    s = sl['slices']
    ends = [s[0], s[-1]]
    ends.sort(key=lambda r: np.linalg.norm(np.asarray(r['center']) - t))
    tgt = ends[0]
    outward = axis if tgt is s[-1] else -axis
    if len(s) == 1:
        outward = axis if float((np.asarray(tgt['center']) - t) @ axis) < 0 else -axis
    return tgt, outward


def _corrected(ctx, c):
    b = ctx.params['grasp_mt']['head_bias_xy']
    return np.asarray(c[:2], float) - np.asarray(b, float)


def _wrist_refine(ctx, arm, center, axis, top_z, outward=None):
    """Wrist frame above the slice: SAM3 slice masks, depth points of the top band, the detection nearest the
    expected centre gives its row coordinate. Returns (center_xy, info)."""
    G = ctx.params['grasp_mt']
    f = _wrist(ctx, arm, 'wrist_slice')
    if f is None:
        return center, dict(ok=False, why='no_wrist')
    try:
        dets = perc.detect(_sam(ctx), f, ctx.params['perception_mt']['bread_phrases'], .25, keep=8)
    except Exception as exc:
        return center, dict(ok=False, why=str(exc)[:120])
    rows = []
    for d in dets:
        c = mask_cloud(f['depth'], f['K'], f['T_world_camera'], d['mask'])
        c = c[np.isfinite(c).all(1)] if len(c) else c
        if len(c) < 30:
            continue
        zt = float(np.percentile(c[:, 2], 95))
        band = c[c[:, 2] > zt - float(G['wrist_band'])]
        if len(band) < 15:
            continue
        m = np.median(band[:, :2], 0)
        rows.append(dict(xy=m, along=float((m - center) @ axis), top=zt, n=len(band), score=float(d['score'])))
    if not rows:
        return center, dict(ok=False, why='no_dets', n=len(dets))
    near = [r for r in rows if abs(r['along']) < float(G['wrist_max_shift'])]
    if not near:
        return center, dict(ok=False, why='none_near', rows=[dict(along=r['along'], top=r['top'], n=r['n']) for r in rows])
    if outward is not None and G.get('wrist_pick_end', True):
        sgn = float(np.sign(np.asarray(outward) @ axis))
        best = max(near, key=lambda r: sgn * r['along'])
    else:
        best = min(near, key=lambda r: abs(r['along']))
    info = dict(ok=True, along=best['along'], top=best['top'],
                rows=[dict(along=r['along'], top=r['top'], n=r['n']) for r in rows])
    if info['ok']:
        center = center + axis * best['along']
    return center, info


def _wrist_held(ctx, arm):
    """Held slice = a bread mask over the hand-fixed image centre between the finger tips (the slice stands in the
    jaw's mid-plane, seen edge-on as a band down the middle of the wrist image). Pure image test, no depth."""
    G = ctx.params['grasp_mt']
    f = _wrist(ctx, arm, 'wrist_held')
    if f is None:
        return dict(held=None, why='no_wrist')
    if G.get('wrist_held_mode') == 'depth':
        u0, v0, u1, v1 = [int(x) for x in G['wrist_depth_box']]
        d = np.asarray(f['depth'], float)[v0:v1, u0:u1]
        d = d[np.isfinite(d)]
        if not len(d):
            return dict(held=None, why='no_depth')
        med = float(np.median(d))
        return dict(held=bool(med < float(G['wrist_depth_max'])), med=round(med, 3))
    try:
        dets = perc.detect(_sam(ctx), f, ctx.params['perception_mt']['bread_phrases'], float(G['wrist_held_score']),
                           keep=6)
    except Exception as exc:
        return dict(held=None, why=str(exc)[:120])
    u0, v0, u1, v1 = [int(x) for x in G['wrist_held_box']]
    area = float((u1 - u0) * (v1 - v0))
    cov = 0.
    for d in dets:
        cov = max(cov, float(np.asarray(d['mask'])[v0:v1, u0:u1].sum()) / area)
    return dict(held=bool(cov >= float(G['wrist_held_cov'])), cov=round(cov, 3), n=len(dets))


def _slot_R(ctx, slot_idx, axis, tilt):
    t = ctx.facts['toaster']
    la = np.asarray(t['long_axis'], float)
    w = np.array([-la[1], la[0]])
    if float(w @ np.asarray(axis)) < 0:
        w = -w
    return _down(w, tilt, away=AWAY), np.asarray(t['slots'][slot_idx]['center'], float)


def _plan(ctx, center, axis, top_z, slots):
    """First IK-feasible (arm, approach tilt, slot): pre-grasp, grasp, lift, above-slot, release.
    The approach is pitched about the closing axis (slice normal) toward the robot side, so the slice stays
    upright in the hand; the same tilt at the slot keeps it upright there."""
    G = ctx.params['grasp_mt']
    toaster_top = ctx.facts['toaster']['top_z']
    gz = top_z - float(G['grasp_below_top'])
    carry_z = max(top_z + float(G['lift_above_top']), toaster_top + float(G['carry_above_toaster']))
    rel_z = toaster_top + float(G['release_above_toaster'])
    io = ctx.skills.io
    tgt = np.mean([ctx.facts['toaster']['slots'][i]['center'] for i in slots], 0)
    arms = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - tgt))
    tried = []
    for arm in arms:
        for tilt in G['tilts']:
            if (arm, tilt) in ctx.facts.get('approach_failed', set()):
                tried.append((arm, tilt, 'approach_failed_before'))
                continue
            R = _down(axis, tilt, away=AWAY)
            pre = np.array([center[0], center[1], gz]) - R[:, 0] * float(G['pregrasp'])
            first = [_pose(R, pre), _pose(R, [center[0], center[1], gz]), _pose(R, [center[0], center[1], carry_z])]
            jd = G.get('max_joint_dev')
            if not all(_solve_ok(ctx, arm, T, jd) for T in first):
                tried.append((arm, tilt, 'grasp'))
                continue
            for si in slots:
                sR, sxy = _slot_R(ctx, si, axis, tilt)
                mid = (np.asarray(center) + sxy) / 2
                second = [_pose(R, [mid[0], mid[1], carry_z]), _pose(sR, [sxy[0], sxy[1], carry_z]),
                          _pose(sR, [sxy[0], sxy[1], rel_z])]
                if all(_solve_ok(ctx, arm, T, jd) for T in second):
                    return dict(arm=arm, tilt=tilt, R=R, sR=sR, slot=si, sxy=sxy, gz=gz, carry_z=carry_z,
                                rel_z=rel_z, pre=pre)
                tried.append((arm, tilt, 'slot%d' % si))
    ctx.log('plan_failed', tried=tried, center=list(center), top_z=top_z, carry_z=carry_z)
    return None


def _insert_node(ctx):
    P, G = ctx.params, ctx.params['grasp_mt']
    _install_unwrap(ctx)
    RF = G.get('refill') or {}
    if (RF.get('enabled') and ctx.facts.get('inserted', 0) >= 2 and ctx.facts.get('refills', 0) < int(RF['max'])
            and ctx.remaining_actions() >= int(RF['min_actions'])):
        if _refill_scan(ctx, _head(ctx, 'refill_check'), RF):
            ctx.facts['no_rel'] = True
    V = ctx.params.get('verify_mt') or {}
    if (V.get('enabled') and ctx.facts.get('inserted', 0) >= 2 and ctx.facts.get('rescues', 0) < int(V['max_rescues'])
            and ctx.remaining_actions() >= int(V['min_actions'])):
        r = _stuck_rescue(ctx, V)
        if r is not None:
            return r
    if ctx.facts.get('inserted', 0) >= 2:
        return NodeResult(PASS, 'two_inserted')
    if ctx.facts.get('insert_failures', 0) >= int(G['max_failures']):
        return NodeResult(PASS, 'too_many_failures')
    if ctx.remaining_actions() < int(G['reserve_actions']):
        return NodeResult(PASS, 'budget')
    f_s, sl = _survey(ctx, f"insert_{ctx.facts.get('inserted', 0)}_{ctx.facts.get('insert_failures', 0)}")
    if (RF.get('enabled') and RF.get('check_first') and ctx.facts.get('inserted', 0) == 1
            and len(ctx.facts.get('filled', [])) == 1 and not ctx.facts.get('occ_checked1')):
        ctx.facts['occ_checked1'] = True
        _refill_scan(ctx, f_s, RF)
    if sl is None or not sl['slices']:
        ctx.facts['insert_failures'] = ctx.facts.get('insert_failures', 0) + 1
        return NodeResult(FAIL, 'no_slices')
    toaster = ctx.facts['toaster']
    tgt, outward = _slice_target(ctx, sl)
    axis = np.asarray(sl['axis'], float)
    if G.get('axis_from_first') and ctx.facts.get('pick1', {}).get('axis') is not None:
        ctx.log('axis_from_first', resurvey=np.round(axis, 3).tolist(), used=ctx.facts['pick1']['axis'])
        axis = np.asarray(ctx.facts['pick1']['axis'], float)
        outward = np.asarray(ctx.facts['pick1']['out'], float)
    center = _corrected(ctx, tgt['center'])
    top_z = float(tgt['top_z'])
    free = ctx.facts['slots_free']
    free.sort(key=lambda i: -np.linalg.norm(np.asarray(toaster['slots'][i]['center']) - center))
    D = P.get('demo_mt') or {}
    if D.get('enabled') and D.get('slot_near_first') and len(free) > 1:
        free.reverse()
        ctx.log('slot_order', order=list(free), near_first=True)
    if ctx.facts.get('suspect'):
        free.sort(key=lambda i: i in ctx.facts['suspect'])
    D = P.get('demo_mt') or {}
    RP = G.get('rel_pitch')
    ctx.facts.pop('pick_override', None)
    FE = G.get('far_end')
    fe_plan = None
    if (FE and D.get('enabled') and ctx.facts.get('inserted', 0) == 1 and ctx.facts.get('pick1') and not ctx.facts.get('no_rel')
            and ctx.facts.get('fe_tries', 0) < int(FE['max_tries'])
            and ctx.facts.get('demo_failures', 0) < int(D.get('max_failures', 99))):
        p1 = ctx.facts['pick1']
        o1 = np.asarray(p1['out'], float)
        pv = np.array([-o1[1], o1[0]])
        ob = float(G['outer_bias']) + float((G.get('arm_bias') or {}).get('left', 0.))
        want = np.asarray(p1['c'][:2], float) - o1 * (float(FE['dist']) + float(ctx.facts.get('fe_next', 0.)))
        dets = [_corrected(ctx, x['center']) for x in sl['slices']]
        far = min(dets, key=lambda x: float(x @ o1))
        dev = float((far - want) @ o1)
        info = dict(want0=np.round(want, 4).tolist(), far_det=np.round(far, 4).tolist(), dev=round(dev, 4),
                    try_=ctx.facts.get('fe_tries', 0), delta=ctx.facts.get('fe_next', 0.), n=len(dets))
        if abs(dev) <= float(FE['max_dev']):
            want = want + pv * (float((far - want) @ pv) + float(FE['across_bias']))
            top_fe = float(p1['top'])
            fe_plan = _plan_demo(ctx, want + o1 * ob, axis, top_fe, free)
            info['plan'] = fe_plan is not None
            if fe_plan is not None:
                ctx.facts['fe_tries'] = ctx.facts.get('fe_tries', 0) + 1
                ctx.facts['pick_override'] = want.tolist()
                center, outward, top_z = want + o1 * ob, -o1, top_fe
                info['used'] = True
            else:
                ctx.facts['fe_tries'] = int(FE['max_tries'])
        ctx.log('far_end', want=np.round(want, 4).tolist(), **info)
    if (fe_plan is None and RP and D.get('enabled') and ctx.facts.get('inserted', 0) == 1 and ctx.facts.get('pick1')
            and not ctx.facts.get('no_rel')
            and ctx.facts.get('rel_tries', 0) < len(RP['deltas'])):
        p1 = ctx.facts['pick1']
        o1 = np.asarray(p1['out'], float)
        ob = float(G['outer_bias']) + float((G.get('arm_bias') or {}).get('left', 0.))
        want = np.asarray(p1['c'][:2], float) + o1 * (-float(RP['pitch']) + float(RP['deltas'][ctx.facts.get('rel_tries', 0)]))
        if RP.get('perp_from_det'):
            pv = np.array([-o1[1], o1[0]])
            want = want + pv * float((np.asarray(center, float) - want) @ pv)
        dev = float((np.asarray(center, float) + o1 * ob - want) @ o1)
        info = dict(want=np.round(want, 4).tolist(), det=np.round(center, 4).tolist(), dev=round(dev, 4),
                    try_=ctx.facts.get('rel_tries', 0), top_det=round(top_z, 4), top1=round(float(p1['top']), 4))
        if abs(dev) <= float(RP['max_dev']):
            want = f26.pick2_aim(ctx, want, o1, dev, info)
            ctx.facts['rel_tries'] = ctx.facts.get('rel_tries', 0) + 1
            ctx.facts['pick_override'] = want.tolist()
            center = want - o1 * ob
            outward = o1
            if RP.get('top_from_first'):
                top_z = float(p1['top'])
            info['used'] = True
        ctx.log('rel_pitch', **info)
    if D.get('enabled') and ctx.facts.get('demo_failures', 0) < int(D.get('max_failures', 99)):
        dp = fe_plan if fe_plan is not None else _plan_demo(ctx, center, axis, top_z, free)
        if dp is not None and (P.get('chain_mt') or {}).get('enabled'):
            dp = _chain_select(ctx, dp, center, axis, outward, top_z, free)
        if dp is not None:
            res = _demo_transfer(ctx, dp, center, axis, outward, top_z)
            ctx.facts.pop('pick_override', None)
            if fe_plan is not None and res.status != PASS:
                dz = res.evidence.get('descend_z')
                deep = dz is not None and dz < top_z - float(G.get('probe_deep_below', 1.))
                ctx.facts['fe_next'] = float(ctx.facts.get('fe_next', 0.)) + (-1. if deep else 1.) * float(FE['step'])
                if res.cause != 'empty_after_lift':
                    ctx.facts['fe_tries'] = int(FE['max_tries'])
            if res.status == PASS:
                ctx.facts['inserted'] = ctx.facts.get('inserted', 0) + 1
                if RP and ctx.facts['inserted'] == 1 and res.evidence.get('c_cmd'):
                    ctx.facts['pick1'] = dict(c=res.evidence['c_cmd'], out=np.asarray(outward, float).tolist(),
                                              top=float(top_z))
                    if G.get('axis_from_first'):
                        ctx.facts['pick1']['axis'] = np.asarray(axis, float).tolist()
                si = int(res.evidence.get('slot', dp['slot']))
                if si in free:
                    free.remove(si)
                _filled(ctx, si, res.evidence.get('slot_xy'))
                return NodeResult(UNKNOWN, 'inserted', res.evidence, res.actions)
            ctx.facts['insert_failures'] = ctx.facts.get('insert_failures', 0) + 1
            if res.cause == 'ik_failure':
                ctx.facts['demo_failures'] = ctx.facts.get('demo_failures', 0) + 1
            return NodeResult(FAIL, res.cause, res.evidence, res.actions)
        if D.get('only'):
            ctx.facts['insert_failures'] = ctx.facts.get('insert_failures', 0) + 1
            return NodeResult(FAIL, 'no_demo_plan')
    ctx.facts.pop('pick_override', None)
    _lever_join(ctx, 'single_arm_plan')
    plan = _plan(ctx, center, axis, top_z, free)
    H = P.get('handover_mt') or {}
    if plan is not None and H.get('enabled') and plan['arm'] == 'right' and center[0] < float(H['prefer_below_x']):
        hp = _plan_handover(ctx, center, axis, top_z, free)
        plan = hp if hp is not None else plan
    elif plan is None and H.get('enabled'):
        plan = _plan_handover(ctx, center, axis, top_z, free)
    if plan is None:
        ctx.facts['insert_failures'] = ctx.facts.get('insert_failures', 0) + 1
        return NodeResult(FAIL, 'no_feasible_arm')
    si, sxy, sR = plan['slot'], plan['sxy'], plan['sR']
    if 'Rl' in plan:
        res = _handover_transfer(ctx, plan, center, axis, outward, top_z)
    else:
        res = _transfer(ctx, plan, center, axis, outward, top_z, si, sxy, sR)
    if res.status == PASS:
        ctx.facts['inserted'] = ctx.facts.get('inserted', 0) + 1
        free.remove(si)
        _filled(ctx, si, sxy)
        return NodeResult(UNKNOWN, 'inserted', res.evidence, res.actions)
    ctx.facts['insert_failures'] = ctx.facts.get('insert_failures', 0) + 1
    return NodeResult(FAIL, res.cause, res.evidence, res.actions)


def _stuck_rescue(ctx, V):
    li_all = ctx.facts.get('ins_li') or {}
    out = dict(checked=[])
    for si in list(ctx.facts.get('filled', [])):
        li = li_all.get(int(si))
        if li is None:
            continue
        try:
            v = slotcheck.verdict(ctx, li, f"verify_{si}_{ctx.facts.get('rescues', 0)}")
        except BudgetExhausted:
            raise
        except Exception as exc:
            out['checked'].append(dict(slot=int(si), error=str(exc)[:160]))
            continue
        rec = dict(slot=int(si), state=v.get('state'), api=v.get('api'), local=v.get('local'))
        out['checked'].append(rec)
        if v.get('state') == 'absent':
            continue
        if v.get('state') == 'stuck':
            ctx.facts['rescues'] = ctx.facts.get('rescues', 0) + 1
            a0 = ctx.skills.io.action_count
            try:
                out['regrasp'] = slotcheck.regrasp_reinsert(ctx, li, v)
            except BudgetExhausted:
                raise
            except Exception as exc:
                out['regrasp'] = dict(error=str(exc)[:160])
            out['action'] = 'regrasp'
            out['actions'] = int(ctx.skills.io.action_count - a0)
            ctx.log('stuck_rescue', **out)
            return NodeResult(UNKNOWN, 'stuck_rescue', out, out['actions'])
    ctx.log('stuck_rescue', **out)
    ctx.facts['rescues'] = int(V['max_rescues'])
    return None


def _filled(ctx, si, sxy=None):
    t = ctx.facts['toaster']
    c = np.asarray(t['slots'][si]['center'], float)[:2]
    if sxy is not None and np.linalg.norm(np.asarray(sxy, float)[:2] - c) < .02:
        c = np.asarray(sxy, float)[:2]
    ctx.facts.setdefault('filled', []).append(int(si))
    ctx.facts.setdefault('filled_xy', {})[int(si)] = c.tolist()


def _refill_scan(ctx, f, RF):
    """Filled slots whose opening shows no bread in head frame f (perc.slot_bread < empty_frac): back to free,
    one fewer inserted, remembered as suspect (ordered last). Returns the freed slot indices."""
    t = ctx.facts['toaster']
    out, fr = [], {}
    for si in list(ctx.facts.get('filled', [])):
        s = t['slots'][si]
        try:
            v = perc.slot_bread(f, ctx.facts['filled_xy'][si], t['long_axis'], float(s.get('length') or .13),
                                float(s.get('width') or .03), float(t['top_z']), ctx.params['perception_mt'])
        except Exception as exc:
            ctx.log('slot_occupancy_failed', error=str(exc)[:160])
            v = None
        fr[si] = None if v is None else round(v, 4)
        if v is not None and v < float(RF['empty_frac']):
            out.append(si)
    for si in out:
        ctx.facts['filled'].remove(si)
        if si not in ctx.facts['slots_free']:
            ctx.facts['slots_free'].append(si)
        ctx.facts['inserted'] = max(0, ctx.facts.get('inserted', 0) - 1)
        ctx.facts.setdefault('suspect', []).append(si)
    if out:
        ctx.facts['refills'] = ctx.facts.get('refills', 0) + 1
    ctx.log('slot_occupancy', frac=fr, freed=out, inserted=ctx.facts.get('inserted', 0),
            remaining=ctx.remaining_actions())
    return out


def _pick(ctx, plan, center, axis, outward, top_z, ev, st):
    """Approach, wedge the open fingers down between the slices, close, lift to carry height, held checks.
    Returns the grasp xy, or None when the hand came up empty (then opened and homed). st['stage'] tracks progress."""
    G = ctx.params['grasp_mt']
    sk, io = ctx.skills, ctx.skills.io
    arm, R = plan['arm'], plan['R']
    tol = (float(G['tol_pos']), float(G['tol_rot']))
    fine = (float(G['tol_fine']), float(G['tol_rot']))
    fmax = int(G['fine_max'])
    open_cmd = _gap_cmd(float(G['jaw_gap']))
    st['stage'] = 'approach'
    back = plan['pre'] - np.array([center[0], center[1], plan['gz']])
    dith = list(G.get('retry_dither') or [0.])
    k = int(ctx.facts.get('insert_failures', 0)) % len(dith)
    ev['aim_adj'] = float(ctx.facts.get('aim_adj', 0.))
    ob = float(G['outer_bias']) + float((G.get('arm_bias') or {}).get(arm, 0.))
    ev['arm_bias'] = float((G.get('arm_bias') or {}).get(arm, 0.))
    c = (np.asarray(center, float) + np.asarray(outward, float) * (ob + ev['aim_adj'])
         + np.asarray(axis, float) * float(dith[k]) + np.asarray(plan.get('grip_shift', [0., 0.]), float))
    ev['dither'] = float(dith[k])
    ov = ctx.facts.pop('pick_override', None) if G.get('rel_pitch') else None
    if ov is not None:
        ev['rel_pitch'] = dict(c_det=np.round(c, 4).tolist(), c=np.round(ov, 4).tolist())
        c = np.asarray(ov, float)
    _via_high(ctx, arm, _pose(R, [c[0] + back[0], c[1] + back[1], plan['gz'] + back[2]]), open_cmd)
    sk._goto(arm, _pose(R, [c[0] + back[0], c[1] + back[1], plan['gz'] + back[2]]), open_cmd, tol=fine,
             max_actions=fmax)
    if G.get('wrist_refine'):
        c2, info = _wrist_refine(ctx, arm, np.asarray(center, float), axis, top_z, outward)
        ev['wrist'] = info
        if info.get('ok'):
            c = c2 + np.asarray(outward, float) * ob
            _linear(ctx, arm, [c[0] + back[0], c[1] + back[1], plan['gz'] + back[2]], R, open_cmd, .06,
                    tol=tol, final_tol=fine, final_max=fmax)
    st['stage'] = 'descend'
    z0 = top_z + float(G['descend_start_above'])
    _linear(ctx, arm, [c[0], c[1], z0], R, open_cmd, .015, tol=tol, final_tol=fine, final_max=fmax)
    zmin = top_z - float(G['descend_max_below'])
    deep_z = top_z - float(G.get('probe_deep_below', 1.))
    probes, best = [], None
    base_c = np.asarray(c, float).copy()
    for k, dx in enumerate(G.get('probe_shifts') or [0.]):
        pc = base_c + np.asarray(outward, float) * float(dx)
        if k:
            _linear(ctx, arm, [io.tcp(arm)[0, 3], io.tcp(arm)[1, 3], z0], R, open_cmd, .015, tol=tol)
            _linear(ctx, arm, [pc[0], pc[1], z0], R, open_cmd, .015, tol=tol, final_tol=fine, final_max=fmax)
        z, stall = z0, None
        while z > zmin + 1e-4:
            z = max(zmin, z - float(G['descend_step']))
            try:
                sk._goto(arm, _pose(R, [pc[0], pc[1], z]), open_cmd, tol=(.002, .08),
                         max_actions=int(G['descend_step_actions']))
            except IKFailure:
                pass
            got = float(io.tcp(arm)[2, 3])
            if got > z + float(G['stall_m']):
                stall = got
                break
        reached = float(io.tcp(arm)[2, 3])
        probes.append(dict(dx=float(dx), stall=stall, z=reached))
        if best is None or reached < best[1] - 1e-3:
            best = (k, reached, pc.copy())
        if stall is None or reached < deep_z:
            break
    if probes and best[0] != len(probes) - 1:
        pc = best[2]
        _linear(ctx, arm, [io.tcp(arm)[0, 3], io.tcp(arm)[1, 3], z0], R, open_cmd, .015, tol=tol)
        _linear(ctx, arm, [pc[0], pc[1], z0], R, open_cmd, .015, tol=tol, final_tol=fine, final_max=fmax)
        z = z0
        while z > best[1] + 1e-4:
            z = max(best[1], z - float(G['descend_step']))
            try:
                sk._goto(arm, _pose(R, [pc[0], pc[1], z]), open_cmd, tol=(.002, .08),
                         max_actions=int(G['descend_step_actions']))
            except IKFailure:
                pass
            if float(io.tcp(arm)[2, 3]) > z + float(G['stall_m']):
                break
    c = best[2] if best is not None else c
    stall = probes[-1]['stall'] if probes else None
    ev.update(descend_stall=stall, descend_z=float(io.tcp(arm)[2, 3]), descend_from=z0, probes=probes)
    ev['tcp_grasp'] = io.tcp(arm)[:3, 3].round(4).tolist()
    st['stage'] = 'close'
    sk._hold(arm, 0, int(G['close_hold']))
    st['stage'] = 'lift'
    st['c'] = np.asarray(c, float).copy()
    lz = plan['carry_z']
    if (G.get('lift_cap') or {}).get('enabled'):
        lz = _lift_cap(ctx, arm, R, c, lz, ev)
    _linear(ctx, arm, [c[0], c[1], lz], R, 0, .03, tol=tol)
    held = sk._jaw_contact(arm)
    ev['held_after_lift'] = held
    decided = False
    if G.get('wrist_held'):
        wh = _wrist_held(ctx, arm)
        ev['wrist_held'] = wh
        if wh.get('held') is not None and G.get('wrist_held_decide', True):
            held, decided = wh['held'], True
    if G.get('head_lift_check', True) and not decided:
        try:
            _, sl2 = _survey(ctx, 'after_lift')
            still = [] if sl2 is None else [x for x in sl2['slices'] if np.linalg.norm(
                _corrected(ctx, x['center']) - np.asarray(c)) < float(G['still_radius'])
                and abs(float(x['top_z']) - top_z) < .025]
            ev['still_in_shelf'] = len(still)
            if still:
                held = False
        except Exception as exc:
            ev['lift_check_error'] = str(exc)[:120]
    if held is False:
        if G.get('aim_adapt'):
            deep = ev.get('descend_z', 9.) < top_z - float(G.get('probe_deep_below', 1.))
            a0 = float(ctx.facts.get('aim_adj', 0.))
            a1 = a0 - float(G['aim_in_step']) if deep else a0 + float(G['aim_out_step'])
            ctx.facts['aim_adj'] = float(np.clip(a1, *G['aim_range']))
            ev['aim_next'] = ctx.facts['aim_adj']
        sk._hold(arm, 1, 2)
        _go_home(ctx, arm)
        return None
    if G.get('rel_pitch'):
        ev['c_cmd'] = np.round(np.asarray(c, float), 4).tolist()
    return c


def _lift_cap(ctx, arm, R, c, lz, ev):
    LC = ctx.params['grasp_mt']['lift_cap']
    io = ctx.skills.io
    if _solve_ok(ctx, arm, _pose(R, [c[0], c[1], lz])):
        return lz
    z0 = float(io.tcp(arm)[2, 3])
    zmin = z0 + float(LC.get('min_rise', .075))
    z = lz - float(LC.get('step', .01))
    while z >= zmin - 1e-6:
        if _solve_ok(ctx, arm, _pose(R, [c[0], c[1], z])):
            ev['lift_cap'] = round(z, 4)
            return z
        z -= float(LC.get('step', .01))
    ev['lift_cap'] = 'none'
    return lz


def _insert_release(ctx, arm, sR, sxy, carry_z, rel_z, ev, ok_below=None, deeper=None, tol_xy=None):
    """Lower the held slice over the slot in steps; a slice resting on the rim stops the arm (measured TCP) ->
    lift, shift across, retry. Then open and rise."""
    G = ctx.params['grasp_mt']
    sk, io = ctx.skills, ctx.skills.io
    tol = (float(G['tol_pos']), float(G['tol_rot']))
    fine = (float(G['tol_fine']), float(G['tol_rot']))
    fmax = int(G['fine_max'])
    wax = sR[:, 1]
    tries = []
    g_in = _gap_cmd(float(G['ins_gap'])) if G.get('ins_gap') is not None else 0
    for k, dx in enumerate([0.] + list(G['insert_shifts'])):
        p = np.array([sxy[0], sxy[1]]) + wax[:2] * dx
        _linear(ctx, arm, [p[0], p[1], carry_z], sR, 0, .02,
                tol=tol, final_tol=fine if tol_xy is None else (float(tol_xy), fine[1]), final_max=fmax)
        z, ok = io.tcp(arm)[2, 3], True
        while z > rel_z + 1e-4:
            z = max(rel_z, z - float(G['insert_step']))
            try:
                sk._goto(arm, _pose(sR, [p[0], p[1], z]), g_in, tol=(.003 if tol_xy is None else float(tol_xy), .08),
                         max_actions=6)
            except IKFailure:
                pass
            if io.tcp(arm)[2, 3] > z + float(G['insert_stall_m']):
                ok = ok_below is not None and float(io.tcp(arm)[2, 3]) < ok_below
                break
        tries.append(dict(dx=dx, ok=ok, z=float(io.tcp(arm)[2, 3])))
        if ok:
            break
        _linear(ctx, arm, [p[0], p[1], io.tcp(arm)[2, 3] + float(G['insert_lift_back'])], sR, 0, .02, tol=tol)
    ev['insert_tries'] = tries
    deeper = float(G.get('release_deeper', 0.)) if deeper is None else float(deeper)
    if deeper > 0 and tries and tries[-1]['ok']:
        z = io.tcp(arm)[2, 3]
        zd = rel_z - deeper
        while z > zd + 1e-4:
            z = max(zd, z - float(G['insert_step']) / 2)
            try:
                sk._goto(arm, _pose(sR, [p[0], p[1], z]), g_in, tol=(.003, .08), max_actions=6)
            except IKFailure:
                break
            if io.tcp(arm)[2, 3] > z + float(G['insert_stall_m']):
                break
    ev['tcp_release'] = io.tcp(arm)[:3, 3].round(4).tolist()
    RO_ = G.get('rel_soft') or {}
    RU_ = G.get('rel_unload') or {}
    if RU_.get('enabled'):
        q_ = io.tcp(arm)[:3, 3].copy()
        try:
            sk._goto(arm, _pose(sR, [q_[0], q_[1], q_[2] + float(RU_['up'])]), g_in, tol=(.002, .08),
                     max_actions=int(RU_['up_actions']))
        except IKFailure:
            pass
        sk._hold(arm, g_in, int(RU_['settle']))
        g_ = _gap_cmd(float(RU_['gap']))
        sk._hold(arm, g_, int(RU_['gap_hold']))
        q2 = io.tcp(arm)[:3, 3].copy()
        try:
            _linear(ctx, arm, [q2[0], q2[1], q2[2] + float(RU_['rise'])], sR, g_, .01, tol=tol)
        except IKFailure:
            pass
        sk._hold(arm, 1, int(RU_.get('open_after', 2)))
        ev['rel_unload'] = dict(up=round(float(q2[2] - q_[2]), 4), rise=round(float(io.tcp(arm)[2, 3] - q2[2]), 4))
    elif RO_.get('enabled'):
        for gap_, n_ in RO_.get('stages', []):
            sk._hold(arm, _gap_cmd(float(gap_)), int(n_))
        q_ = io.tcp(arm)[:3, 3].copy()
        try:
            sk._goto(arm, _pose(sR, [q_[0], q_[1], q_[2] - float(RO_['down'])]), 1, tol=(.002, .08),
                     max_actions=int(RO_['down_actions']))
        except IKFailure:
            pass
        sk._hold(arm, 1, int(RO_.get('open_after', 2)))
        ev['rel_soft'] = round(float(io.tcp(arm)[2, 3] - q_[2]), 4)
    else:
        sk._hold(arm, 1, int(G['open_hold']))
    _linear(ctx, arm, [sxy[0], sxy[1], carry_z], sR, 1, .03, tol=tol)
    if ((ctx.params.get('f21') or {}).get('tamp') or {}).get('enabled'):
        _f21_tamp(ctx, arm, sR, ev)


def _f21_tamp(ctx, arm, sR, ev):
    T = ctx.params['f21']['tamp']
    sk, io = ctx.skills, ctx.skills.io
    c0 = io.action_count
    rec = dict(arm=arm)
    try:
        toaster = ctx.facts['toaster']
        top = float(toaster['top_z'])
        la = np.asarray(toaster['long_axis'], float)[:2]
        la = la / np.linalg.norm(la)
        rel = np.asarray(ev.get('tcp_release', io.tcp(arm)[:3, 3]), float)[:2]
        cs = [np.asarray(s_['center'], float)[:2] for s_ in toaster['slots']]
        c = min(cs, key=lambda x: float(np.linalg.norm(x - rel)))
        rec['slot_xy'] = c.round(4).tolist()
        z_hi = float(io.tcp(arm)[2, 3])
        zt = top + float(T['z_min'])
        zs = min(top + float(T['safe']), z_hi)
        tol = (.006, .08)

        def probe(xy, z_to, tag):
            z, hit = float(io.tcp(arm)[2, 3]), None
            while z > z_to + 1e-4:
                z = max(z_to, z - float(T['step']))
                try:
                    sk._goto(arm, _pose(sR, [xy[0], xy[1], z]), 0, tol=(.003, .08), max_actions=int(T['step_actions']))
                except IKFailure:
                    pass
                if io.tcp(arm)[2, 3] > z + float(T['stall_m']):
                    hit = float(io.tcp(arm)[2, 3])
                    break
            rec[tag] = None if hit is None else round(hit - top, 4)
            return hit
        _linear(ctx, arm, [c[0], c[1], z_hi], sR, 0, .02, tol=tol)
        hit = probe(c, zt, 'h1')
        if hit is not None and hit - top >= float(T['min_h']):
            narrow = bool(ctx.facts.get('f21_gap'))
            if T.get('sweep') and not narrow:
                rec['sweep'] = []
                for sg in (1., -1.):
                    a = c + la * sg * float(T['sweep_from'])
                    b = c + la * sg * float(T['sweep_to'])
                    try:
                        zc = float(io.tcp(arm)[2, 3])
                        _linear(ctx, arm, [io.tcp(arm)[0, 3], io.tcp(arm)[1, 3], max(zc, zs)], sR, 0, .03, tol=tol)
                        _linear(ctx, arm, [a[0], a[1], zs], sR, 0, .03, tol=tol)
                        _linear(ctx, arm, [a[0], a[1], top + float(T['sweep_z'])], sR, 0, .02, tol=tol)
                        m = max(1, int(np.ceil(float(np.linalg.norm(b - a)) / .01)))
                        for k in range(1, m + 1):
                            q = a + (b - a) * k / m
                            try:
                                sk._goto(arm, _pose(sR, [q[0], q[1], top + float(T['sweep_z'])]), 0, tol=(.003, .08),
                                         max_actions=int(T['step_actions']))
                            except IKFailure:
                                pass
                        got = float((io.tcp(arm)[:2, 3] - c) @ la) * sg
                        rec['sweep'].append(round(got, 4))
                        _linear(ctx, arm, [io.tcp(arm)[0, 3], io.tcp(arm)[1, 3], zs], sR, 0, .03, tol=tol)
                    except IKFailure as exc:
                        rec['sweep'].append(str(exc.diagnostics)[:60])
                try:
                    _linear(ctx, arm, [io.tcp(arm)[0, 3], io.tcp(arm)[1, 3], zs], sR, 0, .03, tol=tol)
                    _linear(ctx, arm, [c[0], c[1], zs], sR, 0, .03, tol=tol)
                except IKFailure as exc:
                    rec['recentre_ik'] = str(exc.diagnostics)[:60]
            if T.get('press'):
                probe(c, zt, 'h2')
                sk._hold(arm, 0, int(T.get('hold', 3)))
                rec['h2_end'] = round(float(io.tcp(arm)[2, 3]) - top, 4)
        _linear(ctx, arm, [io.tcp(arm)[0, 3], io.tcp(arm)[1, 3], z_hi], sR, 0, .03, tol=tol)
        sk._hold(arm, 1, 2)
    except IKFailure as exc:
        rec['ik'] = str(exc.diagnostics)[:120]
        try:
            sk._hold(arm, 1, 2)
        except Exception:
            pass
    except Exception as exc:
        rec['error'] = f'{type(exc).__name__}: {str(exc)[:120]}'
    rec['actions'] = int(io.action_count - c0)
    ev['f21_tamp'] = rec
    ctx.log('f21_tamp', **rec)


def _transfer(ctx, plan, center, axis, outward, top_z, si, sxy, sR):
    G = ctx.params['grasp_mt']
    sk, io = ctx.skills, ctx.skills.io
    arm, R = plan['arm'], plan['R']
    count0 = io.action_count
    tol = (float(G['tol_pos']), float(G['tol_rot']))
    fine = (float(G['tol_fine']), float(G['tol_rot']))
    fmax = int(G['fine_max'])
    ev = dict(arm=arm, tilt=plan['tilt'], slice=np.asarray(center).tolist(), top_z=top_z, slot=si,
              slot_xy=np.asarray(sxy).tolist(), open_cmd=_gap_cmd(float(G['jaw_gap'])))
    st = dict(stage='approach')
    stage = 'approach'
    try:
        c = _pick(ctx, plan, center, axis, outward, top_z, ev, st)
        stage = st['stage']
        if c is None:
            return _done(ctx, FAIL, 'empty_after_lift', count0, ev)
        stage = 'carry'
        if G.get('held_offset'):
            sxy = _held_offset_target(ctx, arm, sR, sxy, ev)
        mid = (np.asarray(c) + sxy) / 2
        if G.get('carry_mode') == 'mid_rotate':
            ev['carry'] = _carry_mid_rotate(ctx, arm, R, sR, mid, sxy, plan['carry_z'], tol)
        else:
            _joint_goto(ctx, arm, _pose(R, [mid[0], mid[1], plan['carry_z']]), 0)
            _via_high(ctx, arm, _pose(sR, [sxy[0], sxy[1], plan['carry_z']]), 0)
        sk._goto(arm, _pose(sR, [sxy[0], sxy[1], plan['carry_z']]), 0, tol=fine, max_actions=fmax)
        stage = 'insert'
        _insert_release(ctx, arm, sR, sxy, plan['carry_z'], plan['rel_z'], ev)
        _go_home(ctx, arm)
    except IKFailure as exc:
        stage = st['stage'] if stage == 'approach' else stage
        ev.update(stage=stage, ik=str(exc.diagnostics)[:300])
        if stage == 'approach' and G.get('skip_failed_approach', True):
            ctx.facts.setdefault('approach_failed', set()).add((arm, plan['tilt']))
            d = exc.diagnostics if isinstance(exc.diagnostics, dict) else {}
            if float(d.get('position_error') or 0.) > float(G.get('approach_block_arm_m', 9.)):
                ctx.facts['approach_failed'] |= {(arm, t) for t in G['tilts']}
        if stage == 'insert' and G.get('safe_fail') and 'tcp_release' not in ev and st.get('c') is not None:
            ev['put_back'] = _put_back(ctx, plan, st['c'], arm=arm, z_grasp=ev.get('descend_z'))
        elif stage in ('insert',):
            sk._hold(arm, 1, int(G['open_hold']))
            try:
                _linear(ctx, arm, io.tcp(arm)[:3, 3] + [0, 0, .08], io.tcp(arm)[:3, :3], 1, .03)
            except IKFailure:
                pass
        elif stage in ('lift', 'close') and G.get('safe_fail'):
            sk._hold(arm, 1, int(G['open_hold']))
            try:
                _linear(ctx, arm, io.tcp(arm)[:3, 3] + [0, 0, .06], io.tcp(arm)[:3, :3], 1, .03, tol=(.01, .1))
            except IKFailure:
                pass
        elif stage == 'carry' and G.get('safe_fail') and st.get('c') is not None:
            ev['put_back'] = _put_back(ctx, plan, st['c'], arm=arm, z_grasp=ev.get('descend_z'))
        _go_home(ctx, arm)
        return _done(ctx, FAIL, 'ik_failure', count0, ev)
    return _done(ctx, PASS, None, count0, ev)


def _rz(phi):
    c, s_ = np.cos(phi), np.sin(phi)
    return np.array([[c, -s_, 0.], [s_, c, 0.], [0., 0., 1.]])


def _solve_seeded(ctx, arm, T, seed):
    from agraph.vendor.robot_io import mat2quat
    io = ctx.skills.io
    robot = io.arms[arm]
    T = np.asarray(T, float)
    pose = np.r_[T[:3, 3] - T[:3, 0] * float(robot.gripper_bias), mat2quat(T[:3, :3])]
    res = io.rm.solve_ik(pose.tolist(), 0, robot, trans='world', now_qpos=np.asarray(seed, float))
    if res['status'] != 'Success':
        return None
    q = np.asarray(res['joint_value'], float)
    if float(np.linalg.norm(io.tcp(arm, q=q)[:3, 3] - T[:3, 3])) > .006:
        return None
    if (ctx.params.get('chain_mt') or {}).get('unwrap'):
        q = _unwrap_q(ctx, q, seed)
    return q


def _unwrap_q(ctx, q, ref):
    lo, hi = _stops(ctx)
    lo, hi = np.maximum(lo, -10.), np.minimum(hi, 10.)
    q, ref = np.asarray(q, float), np.asarray(ref, float)
    alt = ref + (q - ref + np.pi) % (2 * np.pi) - np.pi
    return np.where((alt >= lo) & (alt <= hi), alt, q)


def _install_unwrap(ctx):
    io = ctx.skills.io
    if not (ctx.params.get('chain_mt') or {}).get('unwrap') or getattr(io, '_f2_unwrap', None) is not None:
        return
    orig = io.solve
    stat = io._f2_unwrap = dict(calls=0, changed=0, max_saved=0.)

    def solve(arm, T):
        res = orig(arm, T)
        if threading.current_thread().name == 'lever_async':
            return res
        stat['calls'] += 1
        q = np.asarray(res['joint_value'], float)
        cur = io.joints(arm)
        q2 = _unwrap_q(ctx, q, cur)
        if np.any(np.abs(q2 - q) > 1e-9):
            stat['changed'] += 1
            stat['max_saved'] = max(stat['max_saved'], float(np.max(np.abs(q - cur)) - np.max(np.abs(q2 - cur))))
            res = dict(res)
            res['joint_value'] = q2.tolist() if isinstance(res['joint_value'], list) else q2
        return res
    io.solve = solve


def _stops(ctx):
    lo, hi = np.full(6, -np.inf), np.full(6, np.inf)
    for i, (l, h) in ((ctx.params.get('chain_mt') or {}).get('stops') or {}).items():
        lo[int(i)], hi[int(i)] = float(l), float(h)
    return lo, hi


def _seg_poses(p0, p1, R, step):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / float(step))))
    return [_pose(R, p0 + (p1 - p0) * k / n) for k in range(1, n + 1)]


class _Chain:
    def __init__(self, ctx, arm, q=None):
        C = ctx.params['chain_mt']
        self.ctx, self.arm = ctx, arm
        self.q = np.asarray(ctx.skills.io.joints(arm) if q is None else q, float)
        self.lo, self.hi = _stops(ctx)
        self.jump, self.big = float(C['max_jump']), float(C['max_joint_move'])
        self.turn = float(C.get('turn_jump', C['max_jump']))
        self.n, self.fail = 0, None
        self.path = []

    def T(self):
        return self.ctx.skills.io.tcp(self.arm, q=self.q)

    def go(self, poses, label, joint=False, turn=False):
        """Seeded IK through poses; joint=True: one joint-space move (any jump up to max_joint_move, wrist roll
        excluded); turn=True: in-place re-orientation steps (_turn_in_place falls back to a joint move, so only
        jumps > turn_jump fail). False (and self.fail set) on IK failure, stop violation or branch jump."""
        if self.fail is not None:
            return False
        for T in poses:
            self.n += 1
            q2 = _solve_seeded(self.ctx, self.arm, T, self.q)
            if q2 is None:
                self.fail = (label, 'ik', np.round(T[:3, 3], 3).tolist())
                return False
            if not (np.all(q2 >= self.lo) and np.all(q2 <= self.hi)):
                self.fail = (label, 'stop', np.round(q2, 2).tolist())
                return False
            d = np.abs(q2 - self.q)
            jump = float(np.max(d[:5])) if joint else float(np.max(d))
            lim = self.big if joint else (self.turn if turn else self.jump)
            if jump > lim:
                self.fail = (label, 'jump', round(jump, 2))
                return False
            self.q = q2
            self.path.append((label, q2))
        return True

    def via(self, T):
        """_via_high from the chain state: rise, joint move high over the goal, Cartesian down."""
        G = self.ctx.params['grasp_mt']
        cur = self.T()
        goal = T[:3, 3]
        if np.linalg.norm(goal[:2] - cur[:2, 3]) <= float(G['via_min_dist']):
            return self.go([T], 'via_joint', joint=True)
        for zh in G['via_z']:
            zh = max(zh, goal[2], cur[2, 3])
            up = _pose(cur[:3, :3], [cur[0, 3], cur[1, 3], zh])
            over = _pose(T[:3, :3], [goal[0], goal[1], zh])
            if _solve_ok(self.ctx, self.arm, up) and _solve_ok(self.ctx, self.arm, over):
                return (self.go(_seg_poses(cur[:3, 3], up[:3, 3], up[:3, :3], .04), 'via_up')
                        and self.go([over], 'via_over', joint=True)
                        and self.go(_seg_poses(over[:3, 3], goal, T[:3, :3], .03), 'via_down'))
        return self.go([T], 'via_joint', joint=True)


def _pick_c(ctx, plan, center, axis, outward):
    """The jaw xy _pick will aim at (same terms, retry dither and pick override included, nothing consumed)."""
    G = ctx.params['grasp_mt']
    if outward is None:
        return np.asarray(center, float)
    ov = ctx.facts.get('pick_override') if G.get('rel_pitch') else None
    if ov is not None:
        return np.asarray(ov, float)
    dith = list(G.get('retry_dither') or [0.])
    k = int(ctx.facts.get('insert_failures', 0)) % len(dith)
    ob = float(G['outer_bias']) + float((G.get('arm_bias') or {}).get(plan['arm'], 0.))
    return (np.asarray(center, float) + np.asarray(outward, float) * (ob + float(ctx.facts.get('aim_adj', 0.)))
            + np.asarray(axis, float) * float(dith[k]) + np.asarray(plan.get('grip_shift', [0., 0.]), float))


def _chain_pick(ctx, plan, center, axis, outward, top_z):
    """Left pick route: via pre-grasp, descend to the deepest probe, lift to the carry height."""
    G = ctx.params['grasp_mt']
    ch = _Chain(ctx, plan['arm'])
    R = plan['R']
    c = _pick_c(ctx, plan, center, axis, outward)
    back = plan['pre'] - np.array([center[0], center[1], plan['gz']])
    pre = np.array([c[0] + back[0], c[1] + back[1], plan['gz'] + back[2]])
    z0, zmin = top_z + float(G['descend_start_above']), top_z - float(G['descend_max_below'])
    (ch.via(_pose(R, pre))
     and ch.go(_seg_poses(pre, [c[0], c[1], z0], R, .015), 'descend0')
     and ch.go(_seg_poses([c[0], c[1], z0], [c[0], c[1], zmin], R, .01), 'descend')
     and ch.go(_seg_poses([c[0], c[1], zmin], [c[0], c[1], plan['carry_z']], R, .015), 'lift'))
    return ch


def _chain_to_hand(ctx, ch, plan, center, axis, outward):
    """Left carry from the lift point to the handover point and the turn to the flat pose (plan['to_mode'])."""
    D = ctx.params['demo_mt']
    R, R_P, P_h = plan['R'], plan['R_P'], np.asarray(plan['P_h'], float)
    lift = ch.T()[:3, 3]
    zl = max(float(lift[2]), float(P_h[2]))
    step = float(D['turn_step_deg'])
    if plan.get('to_mode') == 'turn_then_carry':
        (ch.go([_pose(Rk, lift) for Rk in _rot_toward(R, R_P, step)], 'turn_l', turn=True)
         and ch.go(_seg_poses(lift, [P_h[0], P_h[1], zl], R_P, .03), 'to_hand')
         and ch.go(_seg_poses([P_h[0], P_h[1], zl], P_h, R_P, .03), 'to_hand_down'))
    else:
        (ch.go(_seg_poses(lift, [P_h[0], P_h[1], zl], R, .03), 'to_hand')
         and ch.go(_seg_poses([P_h[0], P_h[1], zl], P_h, R, .03), 'to_hand_down')
         and ch.go([_pose(Rk, P_h) for Rk in _rot_toward(R, R_P, step)], 'turn_l', turn=True))
    return ch


def _chain_select(ctx, dp, center, axis, outward, top_z, free):
    ctx.facts['chain_ik'] = 0
    ok, info = _chain_demo(ctx, dp, center, axis, outward, top_z)
    if ok:
        ctx.log('chain_check', ok=True, **info)
        return dp
    ctx.facts['chain_recv_fail'] = []
    dp2 = _plan_demo(ctx, center, axis, top_z, free, outward=outward, chain=True)
    ctx.log('chain_check', ok=False, **info, replan=dp2 is not None, ik=ctx.facts.get('chain_ik'),
            recv_fail=[list(map(str, x)) for x in ctx.facts.get('chain_recv_fail', [])[:8]],
            new=None if dp2 is None else dict(tilt=dp2['tilt'], P_h=np.asarray(dp2['P_h']).tolist(),
                                              slot=dp2['slot'], theta=dp2['demo']['theta']))
    return dp2 if dp2 is not None else dp


def _chain_demo(ctx, dp, center, axis, outward, top_z):
    """Whole demo plan: left pick + carry + turn, right take + roll + insert. -> (ok, info)."""
    chp = _chain_pick(ctx, dp, center, axis, outward, top_z)
    n = chp.n
    fail = chp.fail
    if fail is None:
        cht = _chain_to_hand(ctx, _Chain(ctx, 'left', chp.q), dp, center, axis, outward)
        n, fail = n + cht.n, cht.fail
    if fail is None:
        chr_ = _chain_right(ctx, dp['demo'], dp['zc'], dp['rel_z'])
        n, fail = n + chr_.n, (None if chr_.fail is None else ('R',) + tuple(chr_.fail))
    ctx.facts['chain_ik'] = ctx.facts.get('chain_ik', 0) + n
    return fail is None, dict(n=n, fail=fail)


def _chain_right(ctx, rp, zc, rel_z):
    """Right route of a receiver plan: via take pre-pose, in to the take, rise, to the roll point, roll, over the
    slot, down to the deepest release."""
    G, D = ctx.params['grasp_mt'], ctx.params['demo_mt']
    ch = _Chain(ctx, 'right', q=ctx.facts.get('_chain_right_q'))
    R_Q, R_ins = rp['R_Q'], rp['R_ins']
    TQ, pre, RP = np.asarray(rp['TCP_Q'], float), np.asarray(rp['pre'], float), np.asarray(rp['roll_at'], float)
    sxy, zr = np.asarray(rp['sxy'], float), float(rp['roll_at'][2])
    ok = (ch.via(_pose(R_Q, pre))
          and ch.go(_seg_poses(pre, TQ, R_Q, .015), 'take')
          and ch.go(_seg_poses(TQ, [TQ[0], TQ[1], zr], R_Q, .02), 'roll_up')
          and ch.go(_seg_poses([TQ[0], TQ[1], zr], RP, R_Q, .03), 'to_roll')
          and ch.go([_pose(Rk, RP) for Rk in _rot_toward(R_Q, R_ins, float(D['turn_step_deg']))], 'roll', turn=True)
          and ch.go(_seg_poses(RP, [sxy[0], sxy[1], zr], R_ins, .03), 'carry'))
    if ok and zr > zc + 1e-3:
        ok = ch.go(_seg_poses([sxy[0], sxy[1], zr], [sxy[0], sxy[1], zc], R_ins, .02), 'carry_down')
    if ok:
        ch.go(_seg_poses([sxy[0], sxy[1], zc], [sxy[0], sxy[1], rel_z - float(D['deeper'])], R_ins, .01), 'insert')
    return ch


def _plan_handover(ctx, center, axis, top_z, slots):
    """Shelf beyond the right arm, slots beyond the left arm: the left hand picks the slice (grip shifted toward
    the robot along the top edge), carries it to the handover point, turns it there about vertical so the top
    edge runs along +x, and the right hand takes the other half of the top edge from the +x side (both hands
    pitched outward, mirror images). The right hand then turns about vertical only (slice stays upright) to the
    slot. Among feasible left options the one with the smallest joint change for the turn is used."""
    G, H = ctx.params['grasp_mt'], ctx.params['handover_mt']
    io = ctx.skills.io
    toaster_top = ctx.facts['toaster']['top_z']
    gz = top_z - float(G['grasp_below_top'])
    carry_z = max(top_z + float(G['lift_above_top']), toaster_top + float(G['carry_above_toaster']))
    rel_z = toaster_top + float(G['release_above_toaster'])
    axis = np.asarray(axis, float)
    edge = np.array([-axis[1], axis[0]])
    if edge[1] > 0:
        edge = -edge
    shift = edge * float(H['left_shift'])
    gxy = np.asarray(center, float) + shift
    Rz = _rz(np.radians(float(H['turn_deg'])))
    q_home = io.joints('left')
    lefts, tried = [], []
    for tl, sgn in [(t_, s_) for t_ in H['left_tilts'] for s_ in (1., -1.)]:
        R = _down(axis * sgn, tl, away=AWAY)
        pre = np.array([gxy[0], gxy[1], gz]) - R[:, 0] * float(G['pregrasp'])
        if not all(_solve_ok(ctx, 'left', T) for T in (_pose(R, pre), _pose(R, [gxy[0], gxy[1], gz]),
                                                       _pose(R, [gxy[0], gxy[1], carry_z]))):
            tried.append(('L', tl, 'grasp'))
            continue
        Rl = Rz @ R
        c_off = (Rz @ np.r_[-shift, 0.])[:2]
        for hx, hy, hz in H['points']:
            pl = np.array([hx, hy]) - c_off
            PL = np.r_[pl, hz]
            qa = _solve_seeded(ctx, 'left', _pose(R, PL), q_home)
            qb = None if qa is None else _solve_seeded(ctx, 'left', _pose(Rl, PL), qa)
            if qb is None or not _solve_ok(ctx, 'left', _pose(Rl, PL - Rl[:, 0] * float(H['retreat']))):
                tried.append(('L', tl, 'hand', hx, hy, hz))
                continue
            lefts.append((float(np.max(np.abs(qb - qa))), tl, sgn, R, Rl, c_off, pl, PL, qb))
    lefts.sort(key=lambda x: x[0])
    for jump, tl, sgn, R, Rl, c_off, pl, PL, qb in lefts:
        if jump > float(H['max_turn_jump']):
            tried.append(('L', tl, 'jump', round(jump, 2)))
            continue
        xdir = c_off / max(np.linalg.norm(c_off), 1e-9)
        PR = np.r_[pl + xdir * float(H['grip_sep']), PL[2]]
        for tr, sr in [(t_, s_) for t_ in H['right_tilts'] for s_ in (1., -1.)]:
            Rr = _down(Rl[:, 1] * sr, tr, away=np.r_[-xdir, 0.])
            if not (_solve_ok(ctx, 'right', _pose(Rr, PR))
                    and _solve_ok(ctx, 'right', _pose(Rr, PR - Rr[:, 0] * float(H['approach'])))):
                tried.append(('R', tr, 'take', list(PL)))
                continue
            c_rel = np.r_[(pl + c_off) - PR[:2], 0.]
            v = Rr.T @ c_rel
            t = ctx.facts['toaster']
            la = np.asarray(t['long_axis'], float)
            wv = np.array([-la[1], la[0]])
            a_r = np.arctan2(Rr[1, 1], Rr[0, 1])
            for si in slots:
                sxy = np.asarray(t['slots'][si]['center'], float)
                for base in (np.arctan2(wv[1], wv[0]) - a_r, np.arctan2(-wv[1], -wv[0]) - a_r):
                    Ri = _rz(base) @ Rr
                    if float(Ri[:2, 0] @ AWAY[:2]) < 0:
                        continue
                    txy = sxy - (Ri @ v)[:2]
                    if all(_solve_ok(ctx, 'right', _pose(Ri, [txy[0], txy[1], z])) for z in (carry_z, rel_z)):
                        pre_c = np.array([center[0], center[1], gz]) - R[:, 0] * float(G['pregrasp'])
                        return dict(arm='left', tilt=tl, R=R, pre=pre_c, gz=gz, carry_z=carry_z, rel_z=rel_z,
                                    grip_shift=shift.tolist(), Rl=Rl, PL=PL, Rr=Rr, PR=PR, tilt_r=tr, qturn=qb,
                                    turn_jump=jump, sR=Ri, txy=txy, slot=si, sxy=sxy, v=v.tolist())
                tried.append(('R', tr, 'slot%d' % si))
    ctx.log('handover_plan_failed', tried=tried[:40], center=list(center))
    return None


def _put_back(ctx, plan, c, arm='left', z_grasp=None):
    """A hand still holds the slice after a failed handover / carry: back over its shelf gap (same xy, original
    orientation), down in steps to the grasp height (stop where the arm stops following), open, rise.
    A slice let go anywhere else lies flat = the four-upright check fails for the rest of the episode."""
    G = ctx.params['grasp_mt']
    sk, io = ctx.skills, ctx.skills.io
    R = plan['R']
    zg = float(z_grasp if z_grasp is not None else plan['gz'] + .008)
    try:
        _via_high(ctx, arm, _pose(R, [c[0], c[1], plan['carry_z']]), 0)
        sk._goto(arm, _pose(R, [c[0], c[1], plan['carry_z']]), 0, tol=(float(G['tol_fine']), float(G['tol_rot'])),
                 max_actions=int(G['fine_max']))
        z = float(io.tcp(arm)[2, 3])
        while z > zg + 1e-4:
            z = max(zg, z - .01)
            try:
                sk._goto(arm, _pose(R, [c[0], c[1], z]), 0, tol=(.003, .08), max_actions=6)
            except IKFailure:
                pass
            if io.tcp(arm)[2, 3] > z + .006:
                break
        ok = True
    except IKFailure as exc:
        ok = str(exc.diagnostics)[:120]
    sk._hold(arm, 1, int(G['open_hold']))
    try:
        _linear(ctx, arm, io.tcp(arm)[:3, 3] + [0, 0, .06], io.tcp(arm)[:3, :3], 1, .03, tol=(.01, .1))
    except IKFailure:
        pass
    return ok


def _handover_transfer(ctx, plan, center, axis, outward, top_z):
    G, H = ctx.params['grasp_mt'], ctx.params['handover_mt']
    sk, io = ctx.skills, ctx.skills.io
    count0 = io.action_count
    fine = (float(G['tol_fine']), float(G['tol_rot']))
    tol = (float(G['tol_pos']), float(G['tol_rot']))
    fmax = int(G['fine_max'])
    open_cmd = _gap_cmd(float(H['take_gap']))
    si, sxy, Ri, txy = plan['slot'], plan['sxy'], plan['sR'], plan['txy']
    ev = dict(arm='handover', tilt=plan['tilt'], tilt_r=plan['tilt_r'], slice=np.asarray(center).tolist(),
              top_z=top_z, slot=si, slot_xy=np.asarray(sxy).tolist(), PL=plan['PL'].round(4).tolist(),
              v=np.round(plan['v'], 4).tolist())
    st = dict(stage='approach')
    stage = 'approach'
    holder = 'left'
    c = np.asarray(center, float)
    try:
        c = _pick(ctx, plan, center, axis, outward, top_z, ev, st)
        stage = st['stage']
        if c is None:
            return _done(ctx, FAIL, 'empty_after_lift', count0, ev)
        stage = 'turn'
        Rl, PL = plan['Rl'], plan['PL']
        try:
            _linear(ctx, 'left', PL, plan['R'], 0, .03, tol=tol)
            qb = np.asarray(plan['qturn'], float)
            for _ in range(int(H['turn_max_actions'])):
                d = qb - io.joints('left')
                if float(np.max(np.abs(d))) < .01:
                    break
                sk._guard()
                io.q['left'] = io.joints('left') + d * min(1., float(H['turn_joint_step']) / float(np.max(np.abs(d))))
                io.g['left'] = 0
                io.step()
            ev['turned_at'] = io.tcp('left')[:3, 3].round(4).tolist()
            ev['turn_jump'] = round(float(plan['turn_jump']), 3)
        except IKFailure as exc:
            ev['turn_fallback'] = str(exc.diagnostics)[:160]
            _via_high(ctx, 'left', _pose(Rl, PL), 0)
        sk._goto('left', _pose(Rl, PL), 0, tol=fine, max_actions=fmax)
        PLm = io.tcp('left')[:3, 3]
        ev['PL_meas'] = PLm.round(4).tolist()
        stage = 'take'
        Rr = plan['Rr']
        xdir = plan['PR'][:2] - PL[:2]
        xdir = xdir / np.linalg.norm(xdir)
        PR = np.r_[PLm[:2] + xdir * float(H['grip_sep']), PLm[2]]
        _via_high(ctx, 'right', _pose(Rr, PR - Rr[:, 0] * float(H['approach'])), open_cmd)
        _linear(ctx, 'right', PR, Rr, open_cmd, .015, tol=tol, final_tol=fine, final_max=fmax)
        ev['PR_meas'] = io.tcp('right')[:3, 3].round(4).tolist()
        sk._hold('right', 0, int(G['close_hold']))
        sk._hold('left', 1, int(G['open_hold']))
        holder = 'right'
        stage = 'release_left'
        try:
            _linear(ctx, 'left', PLm - Rl[:, 0] * float(H['retreat']), Rl, 1, .03, tol=tol)
        except IKFailure as exc:
            ev['left_retreat'] = str(exc.diagnostics)[:160]
            try:
                _joint_goto(ctx, 'left', _pose(Rl, PLm - Rl[:, 0] * float(H['retreat'])), 1, max_actions=30)
            except IKFailure:
                pass
        _go_home(ctx, 'left')
        stage = 'carry'
        rz = io.tcp('right')[:3, 3]
        _linear(ctx, 'right', [rz[0], rz[1], max(rz[2], plan['carry_z'])], Rr, 0, .03, tol=tol)
        _via_high(ctx, 'right', _pose(Ri, [txy[0], txy[1], plan['carry_z']]), 0)
        sk._goto('right', _pose(Ri, [txy[0], txy[1], plan['carry_z']]), 0, tol=fine, max_actions=fmax)
        stage = 'insert'
        _insert_release(ctx, 'right', Ri, txy, plan['carry_z'], plan['rel_z'], ev)
        _go_home(ctx, 'right')
    except IKFailure as exc:
        stage = stage if stage not in ('approach',) else st['stage']
        ev.update(stage=stage, ik=str(exc.diagnostics)[:300])
        if stage in ('turn', 'take') and holder == 'left':
            sk._hold('right', 1, int(G['open_hold']))
            try:
                _go_home(ctx, 'right')
            except Exception:
                pass
            ev['put_back'] = _put_back(ctx, plan, c, z_grasp=ev.get('descend_z'))
        elif stage in ('insert', 'take'):
            sk._hold('right', 1, int(G['open_hold']))
        sk._hold('left', 1, 2)
        for a in ('left', 'right'):
            try:
                _go_home(ctx, a)
            except Exception:
                pass
        return _done(ctx, FAIL, 'ik_failure', count0, ev)
    return _done(ctx, PASS, None, count0, ev)


def _rot_toward(R0, R1, step_deg):
    from scipy.spatial.transform import Rotation, Slerp
    rots = Rotation.from_matrix(np.stack([R0, R1]))
    n = max(1, int(np.ceil(np.degrees((rots[1] * rots[0].inv()).magnitude()) / float(step_deg))))
    sl = Slerp([0., 1.], rots)
    return [sl([k / n]).as_matrix()[0] for k in range(1, n + 1)]


def _turn_in_place(ctx, arm, R1, grip, step_deg, tol):
    """Re-orient about the TCP in small Cartesian steps; any IK gap -> seeded IK + slow joint steps to the goal."""
    sk, io = ctx.skills, ctx.skills.io
    p = io.tcp(arm)[:3, 3].copy()
    try:
        for Rk in _rot_toward(io.tcp(arm)[:3, :3], R1, step_deg):
            sk._goto(arm, _pose(Rk, p), grip, tol=tol)
        return 'cartesian'
    except IKFailure:
        pass
    q = _solve_seeded(ctx, arm, _pose(R1, p), io.joints(arm))
    if q is None:
        q = _solve_seeded(ctx, arm, _pose(R1, p), sk.home_q[arm])
    if q is None:
        q = np.asarray(io.solve(arm, _pose(R1, p))['joint_value'], float)
    for _ in range(150):
        d = q - io.joints(arm)
        if float(np.max(np.abs(d))) < .01:
            break
        sk._guard()
        io.q[arm] = io.joints(arm) + d * min(1., .06 / float(np.max(np.abs(d))))
        io.g[arm] = grip
        io.step()
    return 'joint'


def _demo_slice_frames(R_g, axis, psi, k, s):
    """Grasp-time slice frame (up = z, along, normal = row axis) and the picker's handover orientation that lays the
    slice flat (normal = s*z) with in-plane axis k*90 deg from e1 = yaw psi."""
    n = np.r_[np.asarray(axis, float)[:2], 0.]
    n /= np.linalg.norm(n)
    S_g = np.column_stack((np.array([0., 0., 1.]), np.cross(n, [0., 0., 1.]), n))
    e1 = np.array([np.cos(psi), np.sin(psi), 0.])
    nz = np.array([0., 0., float(s)])
    u = _rz(k * np.pi / 2) @ e1
    S_t = np.column_stack((u, np.cross(nz, u), nz))
    R_P = S_t @ S_g.T @ R_g
    return R_P, e1


def _plan_over(ctx):
    dl = ctx.facts.get('_plan_dl')
    if dl is not None and time.time() > dl:
        if not ctx.facts.get('_plan_dl_logged'):
            ctx.facts['_plan_dl_logged'] = True
            ctx.log('plan_deadline', s=float(ctx.params['demo_mt'].get('plan_deadline_s', 0)))
        return True
    return False


def _plan_dl_set(ctx):
    s_ = ctx.params['demo_mt'].get('plan_deadline_s')
    ctx.facts['_plan_dl'] = time.time() + float(s_) if s_ else None
    ctx.facts['_plan_dl_logged'] = False


def _plan_demo(ctx, center, axis, top_z, slots, outward=None, chain=False):
    """Demo route: left hand picks (shelf side), carries to the handover point and lays the slice flat (jaw closing
    vertical), right hand takes the free edge from the +x side, rolls the slice upright (gripped edge on top) and
    inserts it straight down. First IK-feasible combination."""
    G, D = ctx.params['grasp_mt'], ctx.params['demo_mt']
    io = ctx.skills.io
    t = ctx.facts['toaster']
    toaster_top = t['top_z']
    gz = top_z - float(G['grasp_below_top'])
    carry_l = max(top_z + float(D.get('pick_lift_above', G['lift_above_top'])), float(D['pick_lift_z']))
    half, gd = float(D['half']), float(D['grip_depth'])
    zc = toaster_top + 2 * half - gd + float(D['carry_clear'])
    rel_z = toaster_top + float(D['rel_above'])
    la = np.asarray(t['long_axis'], float)
    w = np.r_[-la[1], la[0], 0.]
    tried = []
    _plan_dl_set(ctx)
    C = ctx.params.get('chain_mt') or {}
    cands = [(tl, sg) for tl in D['pick_tilts'] for sg in ((1., -1.) if chain else (1.,))]
    for tl, sg in cands:
        if _plan_over(ctx):
            break
        if ('left', tl) in ctx.facts.get('approach_failed', set()):
            continue
        R = _down(np.asarray(axis, float) * sg, tl, away=AWAY)
        pre = np.array([center[0], center[1], gz]) - R[:, 0] * float(G['pregrasp'])
        if not all(_solve_ok(ctx, 'left', T) for T in (_pose(R, pre), _pose(R, [center[0], center[1], gz]),
                                                       _pose(R, [center[0], center[1], (gz + carry_l) / 2]),
                                                       _pose(R, [center[0], center[1], carry_l]))):
            tried.append(('pick', tl))
            continue
        chp = None
        if chain:
            if ctx.facts.get('chain_ik', 0) > int(C['max_ik']):
                tried.append(('chain_budget', tl))
                break
            chp = _chain_pick(ctx, dict(arm='left', R=R, pre=pre, gz=gz, carry_z=carry_l), center, axis, outward,
                              top_z)
            ctx.facts['chain_ik'] = ctx.facts.get('chain_ik', 0) + chp.n
            if chp.fail is not None:
                tried.append(('chain_pick', tl, sg, chp.fail[0], chp.fail[1]))
                continue
        TCP_g = np.array([center[0], center[1], gz])
        c_g = np.array([center[0], center[1], top_z - half])
        for hp in D['points']:
            P_h = np.asarray(hp, float)
            for psi in D['psi_deg']:
                for k in D.get('ks', [2]):
                    for s in (1., -1.):
                        if _plan_over(ctx):
                            break
                        R_P, e1 = _demo_slice_frames(R, axis, np.radians(psi), k, s)
                        a = R_P[:, 0]
                        if a @ e1 < float(D['picker_min_dot']) or abs(a[2]) > float(D['picker_max_z']):
                            continue
                        if not _solve_ok(ctx, 'left', _pose(R_P, P_h)):
                            tried.append(('hand', tl, psi, k, s))
                            continue
                        zl = max(carry_l, float(P_h[2]))
                        lift_pt = np.array([center[0], center[1], carry_l])
                        line = [np.r_[lift_pt[:2] + (P_h[:2] - lift_pt[:2]) * a_, zl] for a_ in (.5, 1.)] + [P_h]
                        if all(_solve_ok(ctx, 'left', _pose(R, x)) for x in line):
                            to_mode = 'carry_then_turn'
                        elif D.get('turn_first', True) and all(_solve_ok(ctx, 'left', _pose(R_P, x))
                                                              for x in [lift_pt, np.r_[lift_pt[:2], zl]] + line):
                            to_mode = 'turn_then_carry'
                        else:
                            tried.append(('to_hand', tl, psi, k, s))
                            continue
                        if chp is not None:
                            cht = _chain_to_hand(ctx, _Chain(ctx, 'left', chp.q),
                                                 dict(R=R, R_P=R_P, P_h=P_h, carry_z=carry_l, to_mode=to_mode),
                                                 center, axis, outward)
                            ctx.facts['chain_ik'] = ctx.facts.get('chain_ik', 0) + cht.n
                            if cht.fail is not None:
                                tried.append(('chain_to_hand', tl, sg, cht.fail[0], cht.fail[1]))
                                continue
                        c_h = P_h + R_P @ R.T @ (c_g - TCP_g)
                        rel = c_h - P_h
                        far, mid = float(rel @ e1) + half, float(rel @ np.cross([0., 0., 1.], e1))
                        rp = _plan_receiver(ctx, P_h, e1, far, mid, slots, zc, rel_z, w, chain=chain)
                        if rp is None:
                            tried.append(('recv', tl, psi, k, s))
                            continue
                        ctx.log('demo_plan', tilt=tl, P_h=P_h.tolist(), psi=psi, k=k, s=s, far=far, mid=mid,
                                slot=rp['slot'], theta=rp['theta'], to_mode=to_mode, chain=bool(chain), sign=sg)
                        return dict(arm='left', tilt=tl, R=R, pre=pre, gz=gz, carry_z=carry_l, R_P=R_P, P_h=P_h,
                                    to_mode=to_mode,
                                    e1=e1, far=far, mid=mid, zc=zc, rel_z=rel_z, w=w, slot=rp['slot'],
                                    sxy=rp['sxy'], sR=rp['R_ins'], demo=rp)
    ctx.log('demo_plan_failed', tried=tried[:60], center=list(center))
    return None


def _plan_receiver(ctx, P_h, e1, far, mid, slots, zc, rel_z, w, prefer=None, chain=False):
    """Right-hand take pose on the flat slice's free edge (grip_depth in from it, laterally at its middle) whose
    orientation becomes the upright insertion pose over a slot after a pure roll."""
    D = ctx.params['demo_mt']
    e1 = np.r_[np.asarray(e1, float)[:2], 0.]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross([0., 0., 1.], e1)
    TCP_Q = np.asarray(P_h, float) + e1 * (far - float(D['grip_depth'])) + e2 * mid
    t = ctx.facts['toaster']
    order = list(slots) if prefer is None else [prefer] + [x for x in slots if x != prefer]
    cache = ctx.facts.setdefault('ins_ok_cache', {})
    for si in order:
        sxy = np.asarray(t['slots'][si]['center'], float)
        for th in D['ins_tilts']:
            if _plan_over(ctx):
                return None
            for cs in (1., -1.):
                R_ins = _down(w * cs, th, away=AWAY)
                key = (si, th, cs, round(float(zc), 3), round(float(rel_z), 3))
                if key not in cache:
                    cache[key] = all(_solve_ok(ctx, 'right', T) for T in (
                        _pose(R_ins, [sxy[0], sxy[1], zc]), _pose(R_ins, [sxy[0], sxy[1], rel_z])))
                if not cache[key]:
                    continue
                for s in (1., -1.):
                    nz = np.array([0., 0., s])
                    S_h = np.column_stack((e1, np.cross(nz, e1), nz))
                    S_i = np.column_stack((np.array([0., 0., 1.]), np.cross(w, [0., 0., 1.]), w))
                    R_Q = S_h @ S_i.T @ R_ins
                    if R_Q[:, 0] @ (-e1) < .5:
                        continue
                    pre = TCP_Q - R_Q[:, 0] * float(D['take_approach'])
                    Ts = (_pose(R_Q, TCP_Q), _pose(R_Q, pre), _pose(R_Q, TCP_Q + [0, 0, float(D['take_lift'])]))
                    if not all(_solve_ok(ctx, 'right', T) for T in Ts):
                        continue
                    zr = max(float(TCP_Q[2]) + float(D['take_lift']), float(zc))
                    for f in D.get('roll_fracs', [0., .5, 1.]):
                        xy = TCP_Q[:2] + (sxy - TCP_Q[:2]) * float(f)
                        RP = np.r_[xy, zr]
                        line_q = [np.r_[TCP_Q[:2] + (xy - TCP_Q[:2]) * a, zr] for a in (.5, 1.)]
                        line_i = [np.r_[xy + (sxy - xy) * a, zr] for a in (0., .5, 1.)]
                        if (all(_solve_ok(ctx, 'right', _pose(R_Q, x)) for x in line_q)
                                and all(_solve_ok(ctx, 'right', _pose(R_ins, x)) for x in line_i)):
                            rp = dict(slot=si, sxy=sxy, theta=th, R_ins=R_ins, R_Q=R_Q, TCP_Q=TCP_Q, pre=pre,
                                      roll_at=RP, roll_f=float(f), s=s)
                            if chain:
                                C = ctx.params['chain_mt']
                                if ctx.facts.get('chain_ik', 0) > int(C['max_ik']):
                                    return None
                                chr_ = _chain_right(ctx, rp, zc, rel_z)
                                ctx.facts['chain_ik'] = ctx.facts.get('chain_ik', 0) + chr_.n
                                if chr_.fail is not None:
                                    ctx.facts.setdefault('chain_recv_fail', []).append(
                                        (si, th, cs, s, f, chr_.fail[0], chr_.fail[1]))
                                    continue
                            return rp
    return None


def _take_restage(ctx, rp0, plan, Pm, R_P, e1, far, mid, ev):
    D = ctx.params['demo_mt']
    TR, C = D['take_restage'], ctx.params['chain_mt']
    sk, io = ctx.skills, ctx.skills.io
    zc, rel_z = plan['zc'], plan['rel_z']
    slots = [rp0['slot']] + [s_ for s_ in ctx.facts['slots_free'] if s_ != rp0['slot']]
    qr = np.asarray(io.joints('right'), float)
    qh = np.asarray(sk.home_q['right'], float)
    starts = [('cur', None)]
    if float(np.max(np.abs(qr - qh))) > float(TR.get('home_dq', .05)):
        starts.append(('home', qh))
    Ps = [np.asarray(Pm, float)] + [np.asarray(Pm, float) + np.asarray(d_, float) for d_ in TR['shifts']]
    _plan_dl_set(ctx)
    ctx.facts['chain_ik'] = 0
    max_ik0 = C['max_ik']
    C['max_ik'] = int(TR.get('max_ik', 2500))
    tried, found = [], None
    try:
        for P in Ps:
            moved = float(np.linalg.norm(P - Pm)) > 1e-4
            if moved:
                chl = _Chain(ctx, 'left')
                if not chl.go(_seg_poses(Pm, P, R_P, .02), 'restage_l'):
                    tried.append(('left', np.round(P, 3).tolist()))
                    continue
            for nm, q0 in starts:
                if _plan_over(ctx) or ctx.facts.get('chain_ik', 0) > int(C['max_ik']):
                    break
                ctx.facts['_chain_right_q'] = q0
                ctx.facts['chain_recv_fail'] = []
                rp = _plan_receiver(ctx, P, e1, far, mid, slots, zc, rel_z, plan['w'], chain=True)
                if rp is None:
                    tried.append((nm, np.round(P, 3).tolist(), ctx.facts.get('chain_ik')))
                    continue
                ch = _chain_right(ctx, rp, zc, rel_z)
                if ch.fail is not None:
                    tried.append((nm, 'recheck', list(map(str, ch.fail))))
                    continue
                rp['via_qs'] = [q_ for lb, q_ in ch.path if lb.startswith('via')]
                found = dict(rp=rp, start=nm, P=P, moved=moved)
                break
            if found is not None:
                break
    finally:
        ctx.facts.pop('_chain_right_q', None)
        C['max_ik'] = max_ik0
    ev['take_restage'] = dict(found=None if found is None else dict(start=found['start'],
                                                                   P=np.round(found['P'], 3).tolist(),
                                                                   slot=int(found['rp']['slot'])),
                              tried=tried[:10], ik=ctx.facts.get('chain_ik'))
    if found is None:
        return Pm, None
    if found['start'] == 'home':
        sk.home('right')
    if found['moved']:
        _linear(ctx, 'left', found['P'], R_P, 0, .02, tol=(float(ctx.params['grasp_mt']['tol_pos']),
                                                           float(ctx.params['grasp_mt']['tol_rot'])))
        Pm = io.tcp('left')[:3, 3].copy()
        ev['P_meas2'] = Pm.round(4).tolist()
    return Pm, found


def _demo_transfer(ctx, plan, center, axis, outward, top_z):
    G, D = ctx.params['grasp_mt'], ctx.params['demo_mt']
    sk, io = ctx.skills, ctx.skills.io
    count0 = io.action_count
    fine = (float(G['tol_fine']), float(G['tol_rot']))
    tol = (float(G['tol_pos']), float(G['tol_rot']))
    fmax = int(G['fine_max'])
    ev = dict(arm='demo', tilt=plan['tilt'], slice=np.asarray(center).tolist(), top_z=top_z, slot=plan['slot'],
              slot_xy=np.asarray(plan['sxy']).tolist(), P_h=plan['P_h'].tolist(), theta=plan['demo']['theta'])
    st = dict(stage='approach')
    stage = 'approach'
    holder = 'left'
    c = np.asarray(center, float)
    try:
        c = _pick(ctx, plan, center, axis, outward, top_z, ev, st)
        stage = st['stage']
        if c is None:
            return _done(ctx, FAIL, 'empty_after_lift', count0, ev)
        _lever_join(ctx, 'to_hand')
        stage = 'to_hand'
        R, R_P, P_h = plan['R'], plan['R_P'], plan['P_h']
        TCP_g = np.asarray(ev.get('tcp_grasp') or [c[0], c[1], plan['gz']], float)
        zl = max(float(io.tcp('left')[2, 3]), float(P_h[2]))
        Rc = R
        if plan.get('to_mode') == 'turn_then_carry':
            ev['turn_l'] = _turn_in_place(ctx, 'left', R_P, 0, float(D['turn_step_deg']), tol)
            Rc = R_P
        _linear(ctx, 'left', [P_h[0], P_h[1], zl], Rc, 0, .03, tol=tol)
        if zl > P_h[2] + 1e-3:
            _linear(ctx, 'left', P_h, Rc, 0, .03, tol=tol)
        if Rc is R:
            ev['turn_l'] = _turn_in_place(ctx, 'left', R_P, 0, float(D['turn_step_deg']), tol)
        sk._goto('left', _pose(R_P, P_h), 0, tol=fine, max_actions=fmax)
        Pm = io.tcp('left')[:3, 3].copy()
        ev['P_meas'] = Pm.round(4).tolist()
        e1 = plan['e1']
        e2 = np.cross([0., 0., 1.], e1)
        c_g = np.array([c[0], c[1], top_z - float(D['half'])])
        Rm = io.tcp('left')[:3, :3]
        relc = Rm @ R.T @ (c_g - TCP_g)
        far, mid = float(relc @ e1) + float(D['half']), float(relc @ e2)
        ev['pred'] = dict(far=round(far, 4), mid=round(mid, 4))
        if D.get('measure', True):
            try:
                f = _head(ctx, 'flat_slice')
                m = perc.flat_slice_extent(_sam(ctx), f, ctx.params['perception_mt'], Pm, e1,
                                           float(Pm[2]) + float(D['face_above_tcp']), log=ctx.log, pred=(far, mid),
                                           want_angle=bool(D.get('flat_ang')))
            except Exception as exc:
                m = None
                ev['flat_error'] = str(exc)[:120]
            if m is not None:
                wr = D['width_ok']
                use = (wr[0] <= m['width'] <= wr[1] and abs(m['far'] - far) < float(D['far_tol'])
                       and abs(m['mid'] - mid) < float(D['mid_tol']))
                ev['flat'] = dict(far=round(m['far'], 4), mid=round(m['mid'], 4), width=round(m['width'], 4),
                                  used=bool(use))
                if 'ang' in m:
                    ev['flat_ang'] = dict(ang=round(m['ang'], 2), spread=round(m['ang_spread'], 2),
                                          parts=m['ang_parts'])
                if use:
                    far, mid = m['far'], m['mid']
        stage = 'take'
        _plan_dl_set(ctx)
        rp = _plan_receiver(ctx, Pm, e1, far, mid, [plan['slot']] + [s_ for s_ in ctx.facts['slots_free']
                                                                     if s_ != plan['slot']],
                            plan['zc'], plan['rel_z'], plan['w']) or plan['demo']
        C = ctx.params.get('chain_mt') or {}
        if C.get('enabled') and C.get('recheck_take', True):
            ctx.facts['chain_ik'] = 0
            chr_ = _chain_right(ctx, rp, plan['zc'], plan['rel_z'])
            if chr_.fail is not None:
                ctx.facts['chain_recv_fail'] = []
                rp2 = _plan_receiver(ctx, Pm, e1, far, mid, [plan['slot']] + [s_ for s_ in ctx.facts['slots_free']
                                                                              if s_ != plan['slot']],
                                     plan['zc'], plan['rel_z'], plan['w'], chain=True)
                ev['chain_take'] = dict(fail=list(map(str, chr_.fail)), replan=rp2 is not None,
                                        ik=ctx.facts.get('chain_ik'))
                if rp2 is not None:
                    rp = rp2
            TR = D.get('take_restage') or {}
            if chr_.fail is not None and TR.get('enabled'):
                Pm, restage = _take_restage(ctx, rp, plan, Pm, R_P, e1, far, mid, ev)
                if restage is not None:
                    rp = restage['rp']
        if D.get('ins_bias_deg'):
            rp = _inplane_bias(ctx, rp, plan, ev)
        ev['slot'] = int(rp['slot'])
        ev['_rp'] = rp
        open_cmd = _gap_cmd(float(D['take_gap']))
        TR_ = D.get('take_restage') or {}
        R_Q, TCP_Q = rp['R_Q'], rp['TCP_Q']
        ev['TCP_Q'] = np.round(TCP_Q, 4).tolist()
        if rp.get('via_qs') is not None:
            n_, cap = 0, int(TR_.get('via_total', 160))
            for q_ in rp['via_qs']:
                if n_ >= cap:
                    break
                q_ = _unwrap_q(ctx, q_, io.joints('right'))
                n_ += _joint_to_q(ctx, 'right', q_, open_cmd, max_actions=min(int(TR_.get('via_max', 60)), cap - n_))
                if TR_.get('abort_err') is not None:
                    e_ = float(np.linalg.norm(io.tcp('right')[:3, 3] - io.tcp('right', q=q_)[:3, 3]))
                    if e_ > float(TR_['abort_err']):
                        ev['take_replay_abort'] = round(e_, 4)
                        break
            err_ = float(np.linalg.norm(io.tcp('right')[:3, 3] - io.tcp('right', q=rp['via_qs'][-1])[:3, 3]))
            ev['take_replay'] = dict(n=n_, err=round(err_, 4))
            if err_ > float(TR_.get('replay_ok', .03)):
                _via_high(ctx, 'right', _pose(R_Q, rp['pre']), open_cmd)
        else:
            _via_high(ctx, 'right', _pose(R_Q, rp['pre']), open_cmd)
        sk._goto('right', _pose(R_Q, rp['pre']), open_cmd, tol=fine, max_actions=fmax)
        _linear(ctx, 'right', TCP_Q, R_Q, open_cmd, .015, tol=tol, final_tol=fine, final_max=fmax)
        ev['Q_meas'] = io.tcp('right')[:3, 3].round(4).tolist()
        sk._hold('right', 0, int(G['close_hold']))
        sk._hold('left', 1, int(G['open_hold']))
        holder = 'right'
        stage = 'release_left'
        try:
            _linear(ctx, 'left', Pm - R_P[:, 0] * float(D['retreat']), R_P, 1, .03, tol=tol)
        except IKFailure as exc:
            ev['left_retreat'] = str(exc.diagnostics)[:160]
        _go_home(ctx, 'left')
        stage = 'roll'
        q = io.tcp('right')[:3, 3]
        RP = np.asarray(rp['roll_at'], float)
        zr = float(RP[2])
        _linear(ctx, 'right', [q[0], q[1], zr], R_Q, 0, .02, tol=tol)
        _linear(ctx, 'right', RP, R_Q, 0, .03, tol=tol)
        ev['roll'] = (_turn_in_place(ctx, 'right', rp['R_ins'], 0, float(D['turn_step_deg']), tol), rp['roll_f'])
        stage = 'carry'
        sxy, R_ins = rp['sxy'], rp['R_ins']
        _linear(ctx, 'right', [sxy[0], sxy[1], zr], R_ins, 0, .03, tol=tol)
        if zr > plan['zc'] + 1e-3:
            _linear(ctx, 'right', [sxy[0], sxy[1], plan['zc']], R_ins, 0, .02, tol=tol)
        sk._goto('right', _pose(R_ins, [sxy[0], sxy[1], plan['zc']]), 0, tol=fine, max_actions=fmax)
        if D.get('hover_fix', {}).get('enabled'):
            sxy = _hover_fix(ctx, R_ins, sxy, rp, plan, ev)
        if D.get('eye_fix', {}).get('enabled'):
            ctx.facts.pop('_eye_R', None)
            sxy = _eye_fix(ctx, R_ins, sxy, rp, plan, ev)
            if ctx.facts.get('_eye_R') is not None:
                R_ins = ctx.facts.pop('_eye_R')
        if D.get('pre_settle') and _ac_gate(ctx):
            sk._hold('right', 0, int(D['pre_settle']))
        stage = 'insert'
        ctx.facts.setdefault('ins_li', {})[int(rp['slot'])] = dict(
            slot=int(rp['slot']), sxy=np.asarray(sxy, float)[:2].tolist(), R_ins=np.asarray(R_ins, float).tolist(),
            zc=float(plan['zc']), rel_z=float(plan['rel_z']))
        txy = None
        if (ev.get('eye_fix') or {}).get('it'):
            txy = D['eye_fix'].get('servo_tol')
        _insert_release(ctx, 'right', R_ins, sxy, plan['zc'], plan['rel_z'], ev,
                        ok_below=plan['zc'] - float(D['ok_depth']), deeper=float(D['deeper']), tol_xy=txy)
        plan['slot'] = rp['slot']
        _go_home(ctx, 'right')
    except IKFailure as exc:
        _lever_join(ctx, 'ik_failure')
        ev.update(stage=stage if stage != 'approach' else st['stage'], ik=str(exc.diagnostics)[:300])
        stage = ev['stage']
        if stage == 'approach' and G.get('skip_failed_approach', True):
            ctx.facts.setdefault('approach_failed', set()).add(('left', plan['tilt']))
        if stage in ('lift', 'close'):
            sk._hold('left', 1, int(G['open_hold']))
            try:
                _linear(ctx, 'left', io.tcp('left')[:3, 3] + [0, 0, .06], io.tcp('left')[:3, :3], 1, .03,
                        tol=(.01, .1))
            except IKFailure:
                pass
        elif holder == 'left' and stage in ('to_hand', 'take'):
            sk._hold('right', 1, int(G['open_hold']))
            try:
                _go_home(ctx, 'right')
            except Exception:
                pass
            ev['put_back'] = _put_back(ctx, plan, c, z_grasp=ev.get('descend_z'))
        elif holder == 'right' and stage in ('roll', 'carry') and D.get('rescue', True):
            try:
                rp_ = ev.get('_rp') or plan['demo']
                sxy, R_ins = rp_['sxy'], rp_['R_ins']
                ctx.facts.setdefault('ins_li', {})[int(rp_['slot'])] = dict(
                    slot=int(rp_['slot']), sxy=np.asarray(sxy, float)[:2].tolist(),
                    R_ins=np.asarray(R_ins, float).tolist(), zc=float(plan['zc']), rel_z=float(plan['rel_z']))
                _via_high(ctx, 'right', _pose(R_ins, [sxy[0], sxy[1], plan['zc']]), 0)
                sk._goto('right', _pose(R_ins, [sxy[0], sxy[1], plan['zc']]), 0, tol=fine, max_actions=fmax)
                _insert_release(ctx, 'right', R_ins, sxy, plan['zc'], plan['rel_z'], ev,
                                ok_below=plan['zc'] - float(D['ok_depth']), deeper=float(D['deeper']))
                ev['rescued'] = True
                ev.pop('_rp', None)
                plan['slot'] = rp_['slot']
                _go_home(ctx, 'right')
                return _done(ctx, PASS, None, count0, ev)
            except IKFailure as exc2:
                ev['rescue_failed'] = str(exc2.diagnostics)[:160]
                sk._hold('right', 1, int(G['open_hold']))
        elif stage == 'insert':
            sk._hold('right', 1, int(G['open_hold']))
        ev.pop('_rp', None)
        for a in ('left', 'right'):
            try:
                _go_home(ctx, a)
            except Exception:
                pass
        return _done(ctx, FAIL, 'ik_failure', count0, ev)
    ev.pop('_rp', None)
    return _done(ctx, PASS, None, count0, ev)


def _ac_gate(ctx):
    AG = ctx.params['demo_mt'].get('ac_gate') or {}
    if not AG.get('enabled'):
        return True
    if '_ac_gate' not in ctx.facts:
        lens = [float(s_.get('length', 0.)) for s_ in ctx.facts['toaster']['slots']]
        lo, hi = AG.get('len_band', [.109, .135])
        on = not (lens and lo <= min(lens) <= hi)
        ctx.facts['_ac_gate'] = on
        ctx.log('ac_gate', on=on, lens=[round(x, 4) for x in lens])
    return ctx.facts['_ac_gate']


def _narrow_toaster(ctx):
    D = ctx.params['demo_mt']
    lens = [float(s_.get('length', 1.)) for s_ in ctx.facts['toaster']['slots']]
    return bool(lens) and min(lens) < float(D.get('ins_bias_max_len', .125))


def _inplane_bias(ctx, rp, plan, ev):
    from scipy.spatial.transform import Rotation
    D = ctx.params['demo_mt']
    if not _narrow_toaster(ctx) or 's' not in rp:
        return rp
    w = np.r_[np.asarray(plan['w'], float)[:2], 0.]
    w /= np.linalg.norm(w)
    deg = float(D['ins_bias_deg'])
    fa = ev.get('flat_ang')
    if D.get('flat_ang') and fa and fa['spread'] <= float(D.get('flat_ang_spread', 5.)):
        deg = float(np.clip(float(D['flat_t_target']) - float(D['flat_t0']) + float(fa['ang']),
                            -float(D['flat_ang_max']), float(D['flat_ang_max'])))
    y = ev['ins_bias'] = dict(s=float(rp['s']), deg=round(deg, 2), used=False)
    h = float(D['half']) - float(D['grip_depth'])
    u = np.cross(w, [0., 0., 1.])
    RP = np.asarray(rp['roll_at'], float)
    for fr in D.get('ins_bias_fracs', [1.]):
        phi = -float(rp['s']) * np.radians(deg * float(fr))
        Rn = Rotation.from_rotvec(w * phi).as_matrix() @ rp['R_ins']
        sn = np.asarray(rp['sxy'], float) + h * np.sin(phi) * u[:2]
        if D.get('ins_long_shift'):
            la = np.asarray(ctx.facts['toaster']['long_axis'], float)[:2]
            la = la / np.linalg.norm(la) * (1. if la[1] >= 0 else -1.)
            sn = sn + la * float(D['ins_long_shift'])
        if D.get('ins_lever_shift'):
            sn = sn + _lever_shift(ctx, rp, y)
        pts = [RP, np.r_[(RP[:2] + sn) / 2, RP[2]], np.r_[sn, RP[2]], np.r_[sn, plan['zc']], np.r_[sn, plan['rel_z']]]
        if all(_solve_ok(ctx, 'right', _pose(Rn, x)) for x in pts):
            y.update(used=True, frac=float(fr))
            return dict(rp, R_ins=Rn, sxy=sn)
    return rp


def _lever_dir(ctx):
    """Unit xy along the slot toward the lever end (same rule as _lever_shift)."""
    lv = ctx.facts.get('lever') or {}
    la = np.asarray(ctx.facts['toaster']['long_axis'], float)[:2]
    la = la / np.linalg.norm(la)
    if lv.get('along') is not None and abs(float(lv['along'])) > .03:
        return la * np.sign(float(lv['along']))
    return -la * (1. if la[1] >= 0 else -1.)


def _hover_fix(ctx, R_ins, sxy, rp, plan, ev):
    H = ctx.params['demo_mt']['hover_fix']
    G = ctx.params['grasp_mt']
    sk, io = ctx.skills, ctx.skills.io
    y = ev['hover_fix'] = dict(it=[])
    if H.get('narrow_only', True) and not _narrow_toaster(ctx):
        y['skip'] = 'wide'
        return sxy
    sxy = np.asarray(sxy, float)
    try:
        c0 = np.asarray(ctx.facts['toaster']['slots'][int(rp['slot'])]['center'], float)[:2]
        xl = _lever_dir(ctx)
    except Exception as exc:
        y['skip'] = str(exc)[:80]
        return sxy
    goal = c0 + xl * float(H.get('target_off', .0015))
    zc = float(plan['zc'])
    for it in range(int(H.get('iters', 2))):
        if H.get('settle'):
            sk._hold('right', 0, int(H['settle']))
        try:
            f = _head(ctx, 'hover_fix')
            T = io.tcp('right')
            m = perc.held_slice_upright(_sam(ctx), f, ctx.params['perception_mt'], T[:3, 3], T[:3, 1], log=ctx.log)
        except Exception as exc:
            y['it'].append(dict(error=str(exc)[:80]))
            break
        if m is None:
            y['it'].append(dict(found=False))
            break
        u = np.asarray(m['u'], float)[:2]
        u /= np.linalg.norm(u)
        if float(u @ xl) < 0:
            u, dm = -u, -m['d']
        else:
            dm = m['d']
        wr = H.get('width', [.10, .135])
        rec = dict(d=round(float(dm), 4), width=round(m['width'], 4), bdeg=None if m.get('bottom_deg') is None
                   else round(m['bottom_deg'], 2), tcp=T[:2, 3].round(4).tolist())
        y['it'].append(rec)
        if not (wr[0] <= m['width'] <= wr[1]) or abs(dm) > float(H.get('max_d', .025)):
            rec['use'] = False
            break
        cen = float(T[:2, 3] @ u) + dm
        err = float(goal @ u) - cen
        rec['err'] = round(err, 4)
        if abs(err) < float(H.get('ok', .0015)):
            break
        if abs(err) > float(H.get('max_move', .015)):
            rec['use'] = False
            break
        new = sxy + u * (float(T[:2, 3] @ u) + err - float(sxy @ u))
        if not all(_solve_ok(ctx, 'right', _pose(R_ins, [new[0], new[1], z])) for z in (zc, float(plan['rel_z']))):
            rec['use'] = 'no_ik'
            break
        sk._goto('right', _pose(R_ins, [new[0], new[1], zc]), 0,
                 tol=(float(G['tol_fine']), float(G['tol_rot'])), max_actions=int(G['fine_max']))
        rec['use'] = True
        sxy = new
    y['sxy'] = np.round(sxy, 4).tolist()
    return sxy


def _joint_to_q(ctx, arm, goal, grip, max_actions=80, tol=.01):
    """Straight joint-space steps to a given joint goal (as _joint_goto, without re-solving)."""
    sk, io = ctx.skills, ctx.skills.io
    step = float(sk.p['home_joint_step'])
    used = 0
    for _ in range(int(max_actions)):
        d = goal - io.joints(arm)
        if float(np.max(np.abs(d))) < tol:
            break
        sk._guard()
        io.q[arm] = io.joints(arm) + d * min(1., step / max(float(np.max(np.abs(d))), 1e-12))
        io.g[arm] = grip
        io.step()
        used += 1
    return used


def _eye_pose(ctx, c, n, sides, X):
    """Left-wrist camera pose looking face-on at the held slice (optical axis along -/+n onto c): first IK solution
    within max_dq of the current joints whose joint path stays above the floor. X = camera in tool frame."""
    from scipy.spatial.transform import Rotation
    E = ctx.params['demo_mt']['eye_fix']
    io = ctx.skills.io
    q0 = io.joints('left')
    floor = float(ctx.params['grasp_mt'].get('path_floor', .80))
    Xi = np.linalg.inv(X)
    for sg in sides:
        for dist in E['dist']:
            for hz in E['up']:
                P = c + sg * n * float(dist) + np.array([0., 0., float(hz)])
                f = (c - P) / np.linalg.norm(c - P)
                zc = -f
                y0 = np.array([0., 0., 1.]) - f[2] * f
                y0 /= np.linalg.norm(y0)
                for roll in E['rolls']:
                    y = Rotation.from_rotvec(f * np.radians(float(roll))).apply(y0)
                    C = np.eye(4)
                    C[:3, :3] = np.column_stack((np.cross(y, zc), y, zc))
                    C[:3, 3] = P
                    Tt = C @ Xi
                    try:
                        q = np.asarray(io.solve('left', Tt)['joint_value'], float)
                    except IKFailure:
                        continue
                    if float(np.max(np.abs(q - q0)[:6])) > float(E['max_dq']):
                        continue
                    if _path_low(ctx, 'left', q0, q) <= floor:
                        continue
                    return Tt, q, dict(side=sg, dist=dist, up=hz, roll=roll)
    return None


def _eye_fix(ctx, R_ins, sxy, rp, plan, ev):
    E = ctx.params['demo_mt']['eye_fix']
    G = ctx.params['grasp_mt']
    sk, io = ctx.skills, ctx.skills.io
    y = ev['eye_fix'] = dict(it=[])
    if E.get('narrow_only', True) and not _narrow_toaster(ctx):
        y['skip'] = 'wide'
        return sxy
    sxy = np.asarray(sxy, float)
    a0 = io.action_count
    moved = False
    try:
        t = ctx.facts['toaster']
        c0 = np.asarray(t['slots'][int(rp['slot'])]['center'], float)[:2]
        xl = _lever_dir(ctx)
        goal = c0 + xl * float(E.get('target_off', .0015))
        if 'eye_X' not in ctx.facts:
            f0 = _wrist(ctx, 'left', 'eye_cal')
            if f0 is None:
                y['skip'] = 'no_wrist'
                return sxy
            ctx.facts['eye_X'] = np.linalg.inv(io.tcp('left')) @ np.asarray(f0['T_world_camera'], float)
        Tr = io.tcp('right')
        n = np.r_[Tr[:2, 1], 0.]
        n /= np.linalg.norm(n)
        c = Tr[:3, 3] + np.array([0., 0., -float(E.get('aim_below', .03))])
        out = float((c0 - np.asarray(t['body_center'], float)[:2]) @ n[:2])
        sides = [1., -1.] if out >= 0 else [-1., 1.]
        pose = _eye_pose(ctx, c, n, sides, ctx.facts['eye_X'])
        if pose is None:
            y['skip'] = 'no_eye_pose'
            return sxy
        Tt, qg, info = pose
        y['pose'] = info
        moved = True
        y['go'] = _joint_to_q(ctx, 'left', qg, 1, max_actions=int(E.get('move_max', 60)))
        zc = float(plan['zc'])
        it = 0
        while it < int(E.get('iters', 2)) + y.get('lv_used', 0):
            it += 1
            if E.get('settle'):
                sk._hold('right', 0, int(E['settle']))
            f = _wrist(ctx, 'left', 'eye_fix')
            if f is None:
                y['it'].append(dict(found='no_wrist'))
                break
            T = io.tcp('right')
            m = perc.held_slice_upright(_sam(ctx), f, ctx.params['perception_mt'], T[:3, 3], T[:3, 1], log=ctx.log,
                                        select=E.get('select', 'score'), pct=float(E.get('pct', .5)))
            if m is None:
                y['it'].append(dict(found=False))
                break
            u = np.asarray(m['u'], float)[:2]
            u /= np.linalg.norm(u)
            dm = float(m['d'])
            if float(u @ xl) < 0:
                u, dm = -u, -dm
            wr = E.get('width', [.105, .13])
            rec = dict(d=round(dm, 4), width=round(m['width'], 4), bdeg=None if m.get('bottom_deg') is None
                       else round(m['bottom_deg'], 2), tcp=T[:2, 3].round(4).tolist())
            y['it'].append(rec)
            if not (wr[0] <= m['width'] <= wr[1]) or abs(dm) > float(E.get('max_d', .025)):
                rec['use'] = False
                break
            LV = E.get('level') or {}
            if (LV.get('enabled') and _ac_gate(ctx) and m.get('bottom_deg') is not None and y.get('lv_n', 0) < int(LV.get('max', 1))
                    and abs(float(m['bottom_deg']) - float(LV.get('target', 0.))) >= float(LV['dead'])):
                from scipy.spatial.transform import Rotation
                y['lv_n'] = y.get('lv_n', 0) + 1
                th = float(np.clip(float(m['bottom_deg']) - float(LV.get('target', 0.)), -float(LV['max_deg']),
                                   float(LV['max_deg'])))
                nn = np.r_[T[:2, 1], 0.]
                nn /= np.linalg.norm(nn)
                Rn = Rotation.from_rotvec(nn * np.radians(th)).as_matrix()
                h = float(ctx.params['demo_mt']['half']) - float(ctx.params['demo_mt']['grip_depth'])
                cp = T[:3, 3] + T[:3, 0] * h
                pn = cp + Rn @ (T[:3, 3] - cp)
                Rnew = Rn @ np.asarray(R_ins, float)
                rec['level'] = round(th, 2)
                if all(_solve_ok(ctx, 'right', _pose(Rnew, [pn[0], pn[1], z])) for z in (zc, float(plan['rel_z']))):
                    try:
                        sk._goto('right', _pose(Rnew, [pn[0], pn[1], zc]), 0,
                                 tol=(float(E.get('servo_tol', G['tol_fine'])), float(LV.get('rot_tol', G['tol_rot']))),
                                 max_actions=int(LV.get('max_actions', G['fine_max'])))
                    except IKFailure as exc:
                        rec['level_servo'] = str(exc.diagnostics)[:100]
                    sxy = sxy + (pn[:2] - T[:2, 3])
                    R_ins = Rnew
                    ctx.facts['_eye_R'] = Rnew
                    rec['level_used'] = True
                    y['lv_used'] = y.get('lv_used', 0) + 1
                    continue
                rec['level_used'] = 'no_ik'
            err = float(goal @ u) - (float(T[:2, 3] @ u) + dm)
            rec['err'] = round(err, 4)
            new = sxy + u * (float(T[:2, 3] @ u) + err - float(sxy @ u))
            if abs(err) < float(E.get('ok', .0015)):
                sxy = new
                break
            if abs(err) > float(E.get('max_move', .015)):
                rec['use'] = False
                break
            if not all(_solve_ok(ctx, 'right', _pose(R_ins, [new[0], new[1], z])) for z in (zc, float(plan['rel_z']))):
                rec['use'] = 'no_ik'
                break
            sk._goto('right', _pose(R_ins, [new[0], new[1], zc]), 0,
                     tol=(float(E.get('servo_tol', G['tol_fine'])), float(G['tol_rot'])), max_actions=int(G['fine_max']))
            rec['use'] = True
            rec['moved'] = io.tcp('right')[:2, 3].round(4).tolist()
            sxy = new
    except IKFailure as exc:
        y['ik'] = str(exc.diagnostics)[:120]
    except BudgetExhausted:
        raise
    except Exception as exc:
        y['error'] = str(exc)[:120]
    finally:
        if moved:
            try:
                _go_home(ctx, 'left')
            except Exception as exc:
                y['home_error'] = str(exc)[:80]
    y['sxy'] = np.round(sxy, 4).tolist()
    y['actions'] = int(io.action_count - a0)
    return sxy


def _lever_shift(ctx, rp, y):
    D = ctx.params['demo_mt']
    S = D['ins_lever_shift']
    lv = ctx.facts.get('lever') or {}
    t = ctx.facts['toaster']
    la = np.asarray(t['long_axis'], float)[:2]
    la = la / np.linalg.norm(la)
    if lv.get('along') is not None and abs(float(lv['along'])) > .03:
        xl = la * np.sign(float(lv['along']))
    else:
        xl = -la * (1. if la[1] >= 0 else -1.)
    yl = np.array([-xl[1], xl[0]])
    side = float((np.asarray(rp['sxy'], float) - np.asarray(t['body_center'], float)[:2]) @ yl)
    m = float(S['neg_y'] if side < 0 else S['pos_y'])
    y['lever_shift'] = dict(side=round(side, 4), m=m)
    return xl * m


def _held_offset_target(ctx, arm, sR, sxy, ev):
    """Where the held slice sits along its width relative to the TCP (head camera, slice-plane rays): shift the
    slot target so the slice centre, not the TCP, lands on the slot centre (grip point sd 7-10 mm along the width
    vs +-4 mm slot length margin on the grey toaster)."""
    G = ctx.params['grasp_mt']
    io = ctx.skills.io
    try:
        f = _head(ctx, 'held_offset')
        T = io.tcp(arm)
        m = perc.held_slice_extent(_sam(ctx), f, ctx.params['perception_mt'], T[:3, 3], T[:3, 1], log=ctx.log)
    except Exception as exc:
        ev['held_offset'] = dict(error=str(exc)[:120])
        return sxy
    if m is None:
        ev['held_offset'] = dict(found=False)
        return sxy
    wr = G.get('held_width', [.10, .135])
    use = wr[0] <= m['width'] <= wr[1] and abs(m['d']) <= float(G.get('held_max_d', .025))
    ev['held_offset'] = dict(d=round(m['d'], 4), width=round(m['width'], 4), used=bool(use),
                             zlo=round(m['zlo'], 4), near=round(m['near'], 4))
    if not use:
        return sxy
    T = io.tcp(arm)
    u_tool = T[:3, :3].T @ np.asarray(m['u'], float)
    u_slot = sR @ u_tool
    return np.asarray(sxy, float) - m['d'] * u_slot[:2]


def _carry_mid_rotate(ctx, arm, R, sR, mid, sxy, carry_z, tol):
    """Held slice hangs ~7 cm below the TCP: translate straight (Cartesian) to the midpoint over free table, turn
    about vertical there in small Cartesian steps (TCP fixed), then translate straight over the slot. Any IK gap ->
    the joint-space route for the rest."""
    from scipy.spatial.transform import Rotation, Slerp
    io = ctx.skills.io
    G = ctx.params['grasp_mt']
    zc = max(carry_z, float(io.tcp(arm)[2, 3]))
    try:
        _linear(ctx, arm, [mid[0], mid[1], zc], R, 0, .03, tol=tol)
        rots = Rotation.from_matrix(np.stack([R, sR]))
        ang = float((rots[1] * rots[0].inv()).magnitude())
        n = max(1, int(np.ceil(np.degrees(ang) / float(G.get('rotate_step_deg', 10)))))
        sl = Slerp([0., 1.], rots)
        for k in range(1, n + 1):
            ctx.skills._goto(arm, _pose(sl([k / n]).as_matrix()[0], [mid[0], mid[1], zc]), 0, tol=tol)
        _linear(ctx, arm, [sxy[0], sxy[1], zc], sR, 0, .03, tol=tol)
        if zc > carry_z + 1e-3:
            _linear(ctx, arm, [sxy[0], sxy[1], carry_z], sR, 0, .02, tol=tol)
        return 'cartesian'
    except IKFailure as exc:
        ctx.log('carry_fallback', arm=arm, error=str(exc.diagnostics)[:200])
        _via_high(ctx, arm, _pose(sR, [sxy[0], sxy[1], carry_z]), 0)
        return 'fallback'


def _done(ctx, status, cause, count0, ev):
    _lever_join(ctx, 'done')
    used = int(ctx.skills.io.action_count) - int(count0)
    ev['actions'] = used
    if getattr(ctx.skills.io, '_f2_unwrap', None) is not None:
        ev['unwrap'] = dict(ctx.skills.io._f2_unwrap)
    ctx.log('transfer', status=status, cause=cause, **ev)
    return NodeResult(status, cause, ev, used)


class _Lockstep:
    """r12B: two controller threads, one native action per round. Each thread sets its own arm's joint/grip command
    and calls io.step(); the action is sent once every active thread has arrived (the arm of a thread busy with
    perception/planning waits; a thread that leaves stops holding the other back)."""
    TIMEOUT = 600.

    def __init__(self, ctx):
        self.ctx, self.io = ctx, ctx.skills.io
        self.cv = threading.Condition()
        self.active, self.waiting, self.gen = set(), set(), 0
        self.main = threading.get_ident()
        self.step0, self.joints0 = self.io.step, self.io.joints
        self.thread, self.res, self.err, self.alive, self.joined = None, None, None, False, False
        self.home_err = None
        self.io.step, self.io.joints = self.step, self.joints

    def _fire(self):
        self.step0()
        self.gen += 1
        self.waiting.clear()
        self.cv.notify_all()

    def step(self):
        me = threading.get_ident()
        with self.cv:
            if me not in self.active or len(self.active) < 2:
                self.step0()
                self.gen += 1
                self.cv.notify_all()
                return
            self.waiting.add(me)
            if self.waiting >= self.active:
                return self._fire()
            g, t0 = self.gen, time.time()
            while self.gen == g:
                self.cv.wait(timeout=5.)
                if self.gen == g and time.time() - t0 > self.TIMEOUT:
                    self.active = {me}
                    self.ctx.log('lever_async_timeout')
                    return self._fire()

    def enter(self):
        with self.cv:
            self.active.add(threading.get_ident())

    def leave(self):
        with self.cv:
            me = threading.get_ident()
            self.active.discard(me)
            self.waiting.discard(me)
            if self.waiting and self.waiting >= self.active:
                self._fire()

    def joints(self, arm):
        if arm == 'right' and self.alive and threading.get_ident() == self.main:
            return np.asarray(self.ctx.skills.home_q['right'], float).copy()
        return self.joints0(arm)


def _lever_join(ctx, where=''):
    ls = getattr(ctx.skills.io, '_lever_async', None)
    if ls is None or ls.joined:
        return
    a0 = ctx.skills.io.action_count
    ls.leave()
    ls.thread.join()
    ls.joined = True
    res = ls.res
    sk = ctx.skills
    for _ in range(3):
        if float(np.max(np.abs(sk.io.joints('right') - sk.home_q['right']))) < float(sk.p['home_tol']):
            break
        sk.home('right')
    f26.join_home(ctx)
    ls.home_err = round(float(np.max(np.abs(sk.io.joints('right') - sk.home_q['right']))), 4)
    ctx.log('lever_async_join', where=where, waited=int(ctx.skills.io.action_count - a0), home_err=ls.home_err,
            status=getattr(res, 'status', None), cause=getattr(res, 'cause', None), error=ls.err)
    if res is not None and getattr(res, 'cause', None) == 'lever_ik' and not ctx.facts.get('lever_sync_retry'):
        ctx.facts['lever_sync_retry'] = True
        ctx.facts.pop('lever_arms', None)
        try:
            _lever_body(ctx)
        except IKFailure as exc:
            ctx.log('lever_sync_retry_failed', error=str(exc.diagnostics)[:160])


def _lever_node(ctx):
    L = ctx.params['lever_mt']
    if ctx.facts.get('lever_done'):
        return NodeResult(PASS, 'already_pressed')
    if not L.get('first') and ctx.facts.get('inserted', 0) < int(L['min_inserted']):
        return NodeResult(PASS, 'skipped_not_enough_bread')
    ctx.facts['lever_done'] = True
    A = L.get('async') or {}
    near = None
    try:
        body = np.asarray(ctx.facts['toaster']['body_center'], float)[:2]
        near = min(float(np.linalg.norm(np.asarray(x['center'], float)[:2] - body)) for x in ctx.facts['row']['slices'])
    except Exception:
        pass
    if A.get('enabled') and near is not None and near < float(A.get('min_dist', 0.)):
        ctx.log('lever_async_skip', near=round(near, 3))
    if (A.get('enabled') and L.get('first') and L.get('mode') == 'probe'
            and near is not None and near >= float(A.get('min_dist', 0.))):
        ls = _Lockstep(ctx)
        ctx.skills.io._lever_async = ls
        ctx.facts['lever_arms'] = ['right']
        lg = ctx.log
        llock = threading.RLock()

        def log(event, **kw):
            with llock:
                lg(event, **kw)
        for o in (ctx, ctx.skills, ctx.perception):
            try:
                if getattr(o, 'log', None) is lg:
                    o.log = log
            except Exception:
                pass
        rm = ctx.skills.io.rm
        ik0, iklock = rm.solve_ik, threading.Lock()

        def solve_ik(*a, **k):
            with iklock:
                return ik0(*a, **k)
        rm.solve_ik = solve_ik

        def run():
            ls.enter()
            try:
                ls.res = _lever_body(ctx)
            except BaseException as exc:
                ls.err = f'{type(exc).__name__}: {str(exc)[:160]}'
                ls.res = NodeResult(FAIL, 'lever_async_error')
            finally:
                ls.alive = False
                ls.leave()
        ls.enter()
        ls.alive = True
        ls.thread = threading.Thread(target=run, name='lever_async', daemon=True)
        ls.thread.start()
        return NodeResult(PASS, 'lever_async')
    return _lever_body(ctx)


def _lever_body(ctx):
    with f26.lever_scope(ctx):
        return _lever_body0(ctx)


def _lever_body0(ctx):
    L = ctx.params['lever_mt']
    if L.get('mode') != 'probe':
        return _lever_v1(ctx)
    res = _lever_probe(ctx)
    again = 0
    FL = (ctx.params.get('f21') or {}).get('lever') or {}
    f21r = bool(FL.get('enabled') and FL.get('rounds') and ctx.facts.get('f21_gap'))
    for k in range(int(FL['rounds']) if f21r else int(L.get('recheck_rounds', 0))):
        if ctx.skills.io.action_count > int(FL.get('max_actions', L['recheck_max_actions']) if f21r else L['recheck_max_actions']):
            break
        if (L.get('rescue') or {}).get('no_recheck') and isinstance(res.evidence, dict) and res.evidence.get("rescue"):
            break
        if _lever_check(ctx) != 'up':
            break
        res = _lever_probe(ctx, again=k + 1)
        again = k + 1
    if again:
        st_ = _lever_check(ctx)
        if f21r:
            ctx.log('f21_lever', rounds=again, final=st_)
    return res


def _find_lever_now(ctx, stage):
    f = _head(ctx, stage)
    lever = None
    try:
        lever = perc.find_lever(_sam(ctx), f, f26.lev_t(ctx), ctx.params['perception_mt'], log=ctx.log)
    except Exception as exc:
        ctx.log('lever_detect_failed', error=str(exc)[:200])
    return f, (lever if lever is not None else ctx.facts.get('lever'))


def _lever_check(ctx):
    """'down' / 'up' / None (no reference or view unusable). Pure image processing on a fresh head frame vs the
    pre-press frame (perc.lever_look): white body (t0) -> the slot above the knob shows (dark centroid rises);
    grey body with a white knob (t1) -> the bright centroid drops."""
    ref = ctx.facts.get('lever_ref')
    if not ref:
        return None
    L = ctx.params['lever_mt']
    try:
        f = _head(ctx, 'lever_check')
        now = perc.lever_look(f, ref['xyz'], ref['w'], ctx.params['perception_mt'])
    except Exception as exc:
        ctx.log('lever_check', error=str(exc)[:160])
        return None
    pre = ref['look']
    state, why = None, None
    if now is not None:
        if pre.get('bright_frac', 0) > float(L['recheck_bright_frac']) and 'bz' in pre and 'bz' in now:
            d = now['bz'] - pre['bz']
            state, why = ('down' if d < -float(L['recheck_bright_drop']) else 'up'), dict(bright_dz=round(d, 4))
        elif pre.get('bright_frac', 0) <= .02 and pre.get('dark_frac', 1) < float(L['recheck_dark_max']) \
                and 'dz' in pre and 'dz' in now:
            d = now['dz'] - pre['dz']
            state, why = ('down' if d > float(L['recheck_dark_rise']) else 'up'), dict(dark_dz=round(d, 4))
            FL = (ctx.params.get('f21') or {}).get('lever') or {}
            if FL.get('enabled') and FL.get('band') and ctx.facts.get('f21_gap'):
                s2 = 'down' if float(FL['band'][0]) < d < float(FL['band'][1]) else 'up'
                if s2 != state:
                    why['f21_band'] = [state, s2]
                    state = s2
    ctx.log('lever_check', state=state, why=why, now=now, pre=pre)
    return state


def _drive(ctx, arm, qs, grip, per=3, push=0):
    """Step through joint waypoints (per actions each), then hold the last one `push` actions."""
    sk, io = ctx.skills, ctx.skills.io
    for qt in qs:
        qa = io.joints(arm)
        for k in range(1, per + 1):
            sk._guard()
            io.q[arm] = qa + (qt - qa) * k / per
            io.g[arm] = grip
            io.step()
            f26.tick(ctx, arm, 'r')
    for _ in range(push):
        sk._guard()
        io.q[arm] = qs[-1]
        io.g[arm] = grip
        io.step()
        f26.tick(ctx, arm, 'r')


def _press_slide(ctx, arm, R, top_xyz, bot_xyz, ev, grip, out_dir):
    """Edge-finding press: come down until something at lever-top height stops the finger, keep pushing down a few
    mm while sliding outward 0.5 mm per step; the measured TCP dropping = the finger fell onto the lever's free
    outer strip -> press straight down from there. Returns (q at the top, measured bottom TCP) or None."""
    L = ctx.params['lever_mt']
    io = ctx.skills.io
    top = np.asarray(top_xyz, float)
    q0 = io.joints(arm)
    z0 = float(io.tcp(arm)[2, 3])
    rec = dict()
    qs = _ik_line(ctx, arm, R, top, top - [0, 0, float(L['slide_probe'])], q0, .01)
    if qs is None:
        ev['blocked'] = 'slide_ik'
        return None
    _drive(ctx, arm, qs, grip, push=6)
    zb = float(io.tcp(arm)[2, 3])
    rec['contact_drop'] = round(z0 - zb, 4)
    if z0 - zb < float(L['slide_probe']) - .006:
        p = io.tcp(arm)[:3, 3].copy()
        zc = zb - float(L['slide_press'])
        prev = io.joints(arm)
        k = 0
        for k in range(1, int(float(L['slide_max']) / float(L['slide_step'])) + 1):
            tgt = np.r_[p[:2] + np.asarray(out_dir[:2], float) * float(L['slide_step']) * k, zc]
            q = _solve_seeded(ctx, arm, _pose(R, tgt), prev)
            if q is None:
                break
            _drive(ctx, arm, [q], grip, per=2)
            prev = q
            if float(io.tcp(arm)[2, 3]) < zb - float(L['slide_drop']):
                break
        rec.update(slid=round(float(L['slide_step']) * k, 4), drop_after_slide=round(z0 - float(io.tcp(arm)[2, 3]), 4))
    cur = io.tcp(arm)[:3, 3]
    qs = _ik_line(ctx, arm, R, cur, np.r_[cur[:2], float(bot_xyz[2])], io.joints(arm), .01)
    if qs is not None:
        _drive(ctx, arm, qs, grip, push=int(L['push_actions']))
    ev.setdefault('slides', []).append(rec)
    return q0


def _press_retreat(ctx, arm, R, top_xyz, ev, grip, out, q0, z0):
    io = ctx.skills.io
    Tb = io.tcp(arm)
    zb = float(Tb[2, 3])
    ev.setdefault('press_bottoms', []).append(Tb[:3, 3].round(4).tolist())
    q1 = io.joints(arm)
    path = None
    if out is not None:
        bot = Tb[:3, 3]
        if ctx.params['lever_mt'].get('retreat_up_first'):
            path = _ik_line(ctx, arm, R, bot, np.r_[bot[:2], float(top_xyz[2])], q1, .01)
        if path is None:
            path = _ik_line(ctx, arm, R, bot, bot + out, q1, .005)
            if path is not None:
                up = _ik_line(ctx, arm, R, bot + out, np.r_[(bot + out)[:2], float(top_xyz[2])], path[-1], .01)
                path = None if up is None else path + up
    if path is None:
        path = [q0]
    _drive(ctx, arm, path, grip)
    return z0 - zb


def _ik_line(ctx, arm, R, p0, p1, seed, step):
    """Seeded IK every `step` metres along the straight line p0 -> p1 (fixed orientation); None on a gap/jump."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    m = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
    out, prev = [], np.asarray(seed, float)
    for j in range(1, m + 1):
        q = _solve_seeded(ctx, arm, _pose(R, p0 + (p1 - p0) * j / m), prev)
        if q is None or float(np.max(np.abs(q - prev))) > .4:
            return None
        out.append(q)
        prev = q
    return out


def _lever_probe(ctx, again=0):
    """Closed fingers come down well outside the robot-facing end face (above the lever: it sits >= 4 cm under
    the toaster top), move toward the body until the measured TCP stops following (fingers touch the face),
    back off a few mm so the finger rests over the lever, then press straight down in steps."""
    L = ctx.params['lever_mt']
    sk, io = ctx.skills, ctx.skills.io
    toaster = f26.lev_t(ctx)
    f, lever = _find_lever_now(ctx, 'lever')
    la = np.asarray(toaster['long_axis'], float)
    w = np.array([-la[1], la[0]])
    body = np.asarray(toaster['body_center'], float)
    top = float(toaster['top_z'])
    if lever is not None:
        xy = np.asarray(lever['xyz'][:2], float)
        along0, across = float((xy - body) @ la), float((xy - body) @ w)
    else:
        face = _front_face(ctx, f, toaster)
        if face is None:
            return NodeResult(FAIL, 'lever_not_found')
        along0, across = face, 0.
    raw = [s_ for s_ in toaster['slots'] if not s_.get('mirrored')]
    gap_mode = False
    if L.get('gap_mode') and len(raw) == 2:
        sp = float(np.linalg.norm(np.subtract(raw[0]['center'], raw[1]['center'])))
        gap_mode = (all(s_['length'] >= float(L['gap_min_len']) and s_['width'] <= float(L['gap_max_w']) for s_ in raw)
                    and float(L['gap_pitch'][0]) <= sp <= float(L['gap_pitch'][1]))
    gp = _gap_cmd(float(L['gap_jaw'])) if gap_mode else 0.
    FL = (ctx.params.get('f21') or {}).get('lever') or {}
    ctx.facts['f21_gap'] = bool(gap_mode)
    pdepth = float(L['press_depth'])
    if FL.get('enabled') and gap_mode and FL.get('gap_depth'):
        pdepth = float(FL['gap_depth'])
    if gap_mode:
        across = 0.
    if lever is not None and not again:
        try:
            look = perc.lever_look(f, lever['xyz'], w, ctx.params['perception_mt'])
        except Exception as exc:
            look = None
            ctx.log('lever_look_failed', error=str(exc)[:160])
        if look is not None:
            ctx.facts['lever_ref'] = dict(xyz=list(lever['xyz']), w=w.tolist(), look=look)
    ref = ctx.facts.get('lever_ref')
    if ref and not gap_mode and L.get('knob_across_fix'):
        lk = ref['look']
        if lk.get('bright_frac', 0) > float(L['recheck_bright_frac']) and 'bs' in lk \
                and float(L['knob_fix_min']) < abs(lk['bs']) < float(L['knob_fix_max']):
            across = float((np.asarray(ref['xyz'][:2]) - body) @ w) + float(lk['bs'])
    start_along = along0 - float(L['probe_out'])
    zp = top - float(L['probe_below_top'])

    def at(a, z):
        p = body + la * a + w * across
        return [p[0], p[1], z]
    above = at(start_along, top + float(L['above']))
    start = at(start_along, zp)
    count0 = io.action_count
    order = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - np.asarray(start[:2])))
    chosen = None
    options = []
    fo = float(L['gap_jaw']) / 2 + .0015 if gap_mode else 0.

    def sh(x, sg):
        return list(np.r_[np.asarray(x[:2]) - w * sg * fo, x[2]])
    for a, sg in [(a_, s_) for a_ in order for s_ in (float(L['wsign']), -float(L['wsign']))]:
        if ctx.facts.get('lever_arms') and a not in ctx.facts['lever_arms']:
            continue
        R = _down(w * sg, float(L['tilt']), away=np.r_[la, 0.])
        if all(_solve_ok(ctx, a, _pose(R, sh(x, sg))) for x in (above, start, at(along0, zp - pdepth))):
            options.append((a, sg, R))
    if not options:
        return NodeResult(FAIL, 'lever_ik', dict(lever=lever))
    ev = dict(lever=lever, along0=along0, across=across, top=top, gap_mode=gap_mode, again=again)
    if pdepth != float(L['press_depth']):
        ev['f21_depth'] = pdepth
    reached = False
    for chosen, sg, R in options[:2]:
        ev.update(arm=chosen, wsign=sg)
        try:
            if np.linalg.norm(io.tcp(chosen)[:3, 3] - io.tcp(chosen, q=sk.home_q[chosen])[:3, 3]) > .1:
                _go_home(ctx, chosen)
            _via_high(ctx, chosen, _pose(R, sh(above, sg)), gp, zs=L.get('via_z'))
            _linear(ctx, chosen, sh(start, sg), R, gp, .02, tol=(.004, .06), final_tol=(.003, .06), final_max=20)
            reached = True
            break
        except IKFailure as exc:
            ev.setdefault('approach_failed', []).append(str(exc.diagnostics)[:120])
            try:
                _go_home(ctx, chosen)
            except Exception:
                pass
    if not reached:
        ev['actions'] = io.action_count - count0
        ctx.log('lever_press', **ev)
        return NodeResult(FAIL, 'lever_approach', ev, ev['actions'])
    try:
        a, contact = start_along, None
        in_max = float(L['probe_in_max']) if lever is not None else float(L.get('probe_in_max_nolever', L['probe_in_max']))
        while not gap_mode and a < along0 + in_max:
            a += float(L['probe_step'])
            try:
                sk._goto(chosen, _pose(R, sh(at(a, zp), sg)), gp, tol=(.002, .08), max_actions=int(L['probe_step_actions']))
            except IKFailure:
                pass
            got = float((io.tcp(chosen)[:2, 3] - body) @ la)
            f26.probe_log(ctx, a, got)
            if got < a - float(L['probe_stall']):
                contact = got
                break
        ev['contact'] = contact
        press_a = (contact - float(L['back_off'])) if contact is not None else along0 - float(L['no_contact_out'])
        ev['press_along'] = press_a
        tries = []
        pa, ci, last = press_a, 0, None
        across_offs = [0.] + [float(x) for x in L['gap_across_offsets' if gap_mode else 'across_offsets']]
        step = float(L['search_step'])
        corr = 0.
        lb = float(ctx.params['perception_mt'].get('slot_long_bias', 0.))
        gap_seq = [float(x) - lb for x in L['gap_along_seq']]
        blk, mis = None, None
        pa = gap_seq[0] if gap_mode else pa
        if gap_mode and again and FL.get('enabled') and FL.get('along_seq'):
            sq = [float(x) for x in FL['along_seq']]
            pa += sq[(again - 1) % len(sq)]
            ev['f21_along'] = round(pa, 4)
        lw_ = f26.lw_on(ctx, toaster, gap_mode)
        for it in range(f26.lw_tries(ctx) if lw_ else int(L['max_tries'])):
            if it >= int(L['max_tries']) and last != 'lw_up':
                break
            dx = across_offs[ci % len(across_offs)] + corr
            f21x = 0.
            if gap_mode and FL.get('enabled') and FL.get('across') and (again or FL.get('across_first')):
                f21x = float(FL['across'].get(str(int(sg)), 0.))
                dx += f21x
                ev['f21_across'] = round(dx, 4)
            at_p = lambda z: sh(list(np.r_[np.asarray(at(pa, z))[:2] + w * dx, z]), sg)
            if gap_mode:
                _linear(ctx, chosen, at_p(zp), R, gp, .01, tol=(.003, .08), final_max=12)
                try:
                    sk._goto(chosen, _pose(R, at_p(zp)), gp, tol=(.0012, .06), max_actions=int(L['gap_fine_max']))
                except IKFailure:
                    pass
                fa0 = float((io.tcp(chosen)[:2, 3] - body) @ w) + sg * fo - f21x
            else:
                _linear(ctx, chosen, at_p(zp), R, gp, .01, tol=(.003, .08), final_max=12)
                for k_ in range(3 if lw_ else 0):
                    s_ = f26.lw_aim(ctx, chosen, w, it, k_)
                    if not s_:
                        break
                    dx += s_
                    try:
                        sk._goto(chosen, _pose(R, at_p(zp)), gp, tol=(.0012, .06), max_actions=int(L['gap_fine_max']))
                    except IKFailure:
                        pass
            depth = _press_once(ctx, chosen, R, at_p(zp), at_p(zp - pdepth), ev, grip=gp,
                                out=-np.r_[la, 0.] * float(L['retreat_slide']),
                                slide=gap_mode and bool(L.get('slide')),
                                wp_step=L.get('wp_step') if gap_mode else L.get('wp_step_probe'))
            tries.append(dict(along=round(pa, 4), across=round(dx, 4), depth=None if depth is None else round(depth, 4)))
            if depth is None:
                break
            Q = L.get('rescue')
            if Q and it == 0 and not gap_mode and depth < float(Q['trig']):
                rq = _lever_rescue(ctx, chosen, sg, R, la, w, at, sh, pa, zp, gp,
                                   along_lever=along0 if lever is not None else None)
                ev['rescue'] = rq
                ev['pressed'] = bool(rq.get('pressed'))
                break
            if gap_mode:
                fa = float((np.asarray(ev['press_bottoms'][-1][:2]) - body) @ w) + sg * fo
                tries[-1].update(finger_top=round(fa0, 4), finger_bottom=round(fa, 4))
            lws = f26.lw_state(ctx, chosen, it, depth) if lw_ else None
            if lws is not None:
                tries[-1]['lw'] = lws
                if lws == 'down':
                    ev['pressed'] = True
                    break
                last = 'lw_up'
                continue
            lo = float(L['gap_pressed_depth' if gap_mode else 'blocked_depth'])
            hi = float(L['gap_miss_depth']) if gap_mode and L.get('gap_miss_depth') is not None else float(L['miss_depth'])
            if lo <= depth <= hi:
                ev['pressed'] = True
                break
            if gap_mode and float(L['gap_partial_depth']) <= depth < lo:
                last = 'partial'
                continue
            res = 'blocked' if depth < lo else 'miss'
            if gap_mode:
                if abs(fa0) > float(L['gap_across_tol']):
                    corr = float(np.clip(corr - fa0, -.01, .01))
                if res == 'blocked':
                    blk = pa if blk is None else min(blk, pa)
                else:
                    mis = pa if mis is None else max(mis, pa)
                if blk is not None and mis is not None:
                    if blk - mis < float(L['gap_min_bracket']):
                        break
                    pa = (blk + mis) / 2
                else:
                    pa = pa - step if res == 'blocked' else pa + step
            elif res == 'blocked':
                pa -= step if last != 'miss' else step / 2
            else:
                pa += step if last != 'blocked' else step / 2
                if last == 'blocked':
                    ci += 1
            last = res
        ev['tries'] = tries
        if (L.get('repress_shallow') and ev.get('pressed') and tries and tries[-1]['depth'] is not None
                and tries[-1]['depth'] < float(L['repress_shallow'])):
            _linear(ctx, chosen, at_p(zp), R, gp, .01, tol=(.003, .08), final_max=12)
            d2 = _press_once(ctx, chosen, R, at_p(zp), at_p(zp - float(L['press_depth']) - float(L.get('repress_extra', 0.))),
                             ev, grip=gp, out=-np.r_[la, 0.] * float(L['retreat_slide']),
                             slide=gap_mode and bool(L.get('slide')),
                             wp_step=L.get('wp_step') if gap_mode else L.get('wp_step_probe'))
            ev['repress'] = None if d2 is None else round(d2, 4)
        _linear(ctx, chosen, sh(at(press_a - float(L['retreat_out']), zp + .02), sg), R, gp, .02, tol=(.01, .1))
        _linear(ctx, chosen, sh(above, sg), R, gp, .03, tol=(.01, .1))
    except IKFailure as exc:
        ev['ik'] = str(exc.diagnostics)[:200]
    ev['actions'] = io.action_count - count0
    f26.press_flush(ctx)
    ctx.log('lever_press', **ev)
    try:
        _go_home(ctx, chosen)
    except Exception as exc:
        ctx.log('lever_home_failed', error=str(exc)[:160])
    return NodeResult(PASS, None, ev, ev['actions'])


def _lever_rescue(ctx, arm, sg, R0, la, w, at, sh, pa0, zp, gp, along_lever=None):
    """Random-toaster lever: presses stepped outward from the first (shallow) one; each goes down as one joint
    segment, then holds the bottom target while the TCP still creeps (heavily damped lever: 00004 damping 2000),
    then out-and-up. blocked (< ok) -> further out; miss (> miss) -> back in half a step; else pressed.
    Options: tilt (re-orient, done high above the start), closing ('long' = closing axis along the toaster long
    axis), start ('lever' = begin at the detected lever along instead of the shallow press), repress_below (a
    pressed try shallower than this is pressed once more at the same spot: 00002 needs 7.3 cm of lever travel)."""
    Q = ctx.params['lever_mt']['rescue']
    sk, io = ctx.skills, ctx.skills.io
    rec = dict(tries=[])
    R = R0
    out = -np.r_[la, 0.] * float(ctx.params['lever_mt']['retreat_slide'])
    start = pa0 - float(Q['out0'])
    if Q.get('start') == 'lever' and along_lever is not None:
        start = min(float(along_lever), pa0) - float(Q['out0'])
    hi = zp + float(Q.get('hi', .04))
    if Q.get('tilt') is not None or Q.get('closing') == 'long':
        cl = np.r_[la, 0.] if Q.get('closing') == 'long' else w * sg
        Rt = _down(cl, float(Q.get('tilt') or 0.), away=np.r_[la, 0.])
        shr = (lambda x, s_: x) if Q.get('closing') == 'long' else sh
        far = start - float(Q['step']) * (int(Q['max_tries']) - 1)
        if all(_solve_ok(ctx, arm, _pose(Rt, shr(at(a, z), sg)))
               for a, z in ((start, hi), (start, zp - float(Q['depth'])), (far, zp))):
            try:
                if Q.get('rise_first'):
                    p_ = io.tcp(arm)[:3, 3]
                    _linear(ctx, arm, [p_[0], p_[1], hi], R0, gp, .02, tol=(.01, .1))
                _joint_goto(ctx, arm, _pose(Rt, shr(at(start, hi), sg)), gp)
                R, sh = Rt, shr
            except IKFailure as exc:
                rec['tilt_failed'] = str(exc.diagnostics)[:120]
        else:
            rec['tilt_ik'] = False
    rec['tilt'] = None if R is R0 else float(Q.get('tilt') or 0.)
    pa, step, again = start, float(Q['step']), 0
    for k in range(int(Q['max_tries']) + 1):
        if k == int(Q['max_tries']) and not again:
            break
        top_p, bot_p = sh(at(pa, zp), sg), sh(at(pa, zp - float(Q['depth'])), sg)
        try:
            _linear(ctx, arm, top_p, R, gp, .01, tol=(.003, .08), final_max=12)
        except IKFailure as exc:
            rec['approach_ik'] = str(exc.diagnostics)[:120]
            break
        q0 = io.joints(arm)
        z0 = float(io.tcp(arm)[2, 3])
        qb = _solve_seeded(ctx, arm, _pose(R, bot_p), q0)
        if qb is None or float(np.max(np.abs(qb - q0))) > float(ctx.params['lever_mt']['max_joint_jump']):
            rec['blocked'] = 'bottom_ik'
            break
        wps = [qb]
        if Q.get('path_check'):
            off = max(float(np.linalg.norm(io.tcp(arm, q=q0 + (qb - q0) * f)[:3, 3]
                                           - (np.asarray(top_p) + (np.subtract(bot_p, top_p)) * f)))
                      for f in (.25, .5, .75))
            if off > float(Q['path_check']):
                seq = _ik_line(ctx, arm, R, top_p, bot_p, q0, .01)
                rec.setdefault('path_fix', []).append(round(off, 3))
                if seq is None:
                    rec['blocked'] = 'path'
                    break
                wps = seq
        n = int(Q['press_actions'])
        qa, per = q0, max(1, n // len(wps))
        for qw in wps:
            for j in range(1, per + 1):
                sk._guard()
                io.q[arm] = qa + (qw - qa) * j / per
                io.g[arm] = gp
                io.step()
            qa = qw
        qb = wps[-1]
        zl, held = float(io.tcp(arm)[2, 3]), 0
        while held < int(Q['hold_max']):
            sk._guard()
            io.q[arm] = qb
            io.g[arm] = gp
            io.step()
            held += 1
            if held % int(Q['creep_every']) == 0:
                zn = float(io.tcp(arm)[2, 3])
                if zl - zn < float(Q['creep_min']):
                    break
                zl = zn
        depth = _press_retreat(ctx, arm, R, top_p, rec, gp, out, q0, z0)
        rec['tries'].append(dict(along=round(pa, 4), depth=round(depth, 4), held=held))
        if again:
            break
        if depth < float(Q['ok']):
            pa -= step
        elif depth > float(Q['miss']):
            pa += step / 2
        else:
            rec['pressed'] = True
            if depth < float(Q.get('repress_below', 0.)):
                again = 1
                continue
            break
    if R is not R0:
        try:
            p_ = io.tcp(arm)[:3, 3]
            _linear(ctx, arm, [p_[0], p_[1], hi], R, gp, .02, tol=(.01, .1))
            _joint_goto(ctx, arm, _pose(R0, sh(at(pa0 - float(ctx.params['lever_mt']['retreat_out']), hi), sg)), gp)
        except IKFailure as exc:
            rec['tilt_back_failed'] = str(exc.diagnostics)[:120]
    return rec


def _press_once(ctx, arm, R, top_xyz, bot_xyz, ev, grip=0., out=None, slide=False, wp_step=None):
    """One IK for the bottom pose near the current joints, straight joint-space steps down (a per-step Cartesian IK
    may flip branch mid-press), hold, back up the same joint path. Returns the measured TCP drop (m) or None.
    out: slide this far horizontally (away from the end face) at the bottom before rising, so a finger that went
    down in front of / beside the lever does not hook it on the way up."""
    L = ctx.params['lever_mt']
    sk, io = ctx.skills, ctx.skills.io
    q0 = io.joints(arm)
    z0 = float(io.tcp(arm)[2, 3])
    if slide:
        if _press_slide(ctx, arm, R, top_xyz, bot_xyz, ev, grip, out / np.linalg.norm(out)) is None:
            return None
        return _press_retreat(ctx, arm, R, top_xyz, ev, grip, out, q0, z0)
    qb = None
    for _ in range(4):
        cand = np.asarray(io.solve(arm, _pose(R, bot_xyz))['joint_value'], float)
        if float(np.max(np.abs(cand - q0))) < float(L['max_joint_jump']):
            qb = cand
            break
    if qb is None:
        ev['blocked'] = 'branch_jump'
        return None
    n = int(L['press_actions'] if wp_step else L.get('press_actions_probe', L['press_actions']))
    f26.snap(ctx, arm, 'top')
    wps = [qb]
    m = int(np.ceil(np.linalg.norm(np.subtract(bot_xyz, top_xyz)) / float(wp_step or 1e9)))
    if m > 1:
        seq, prev = [], q0
        for j in range(1, m + 1):
            qj = _solve_seeded(ctx, arm, _pose(R, np.asarray(top_xyz, float) + (np.subtract(bot_xyz, top_xyz)) * j / m), prev)
            if qj is None or float(np.max(np.abs(qj - prev))) > .4:
                seq = None
                break
            seq.append(qj)
            prev = qj
        if seq:
            wps = seq
    qa = q0
    per = max(1, n // len(wps))
    for qw in wps:
        for k in range(1, per + 1):
            sk._guard()
            io.q[arm] = qa + (qw - qa) * k / per
            io.g[arm] = grip
            io.step()
            f26.tick(ctx, arm, 'd')
        qa = qw
    qb = wps[-1]
    for _ in range(int(L['push_actions'])):
        sk._guard()
        io.q[arm] = qb
        io.g[arm] = grip
        io.step()
        f26.tick(ctx, arm, 'p')
    f26.snap(ctx, arm, 'bot')
    d_ = _press_retreat(ctx, arm, R, top_xyz, ev, grip, out, q0, z0)
    f26.snap(ctx, arm, 'up')
    return d_


def _lever_v1(ctx):
    L = ctx.params['lever_mt']
    sk, io = ctx.skills, ctx.skills.io
    toaster = f26.lev_t(ctx)
    f, lever = _find_lever_now(ctx, 'lever')
    if lever is None:
        return NodeResult(FAIL, 'lever_not_found')
    la = np.asarray(toaster['long_axis'], float)
    w = np.array([-la[1], la[0]])
    xyz = np.asarray(lever['xyz'], float)
    top = float(lever.get('top', xyz[2]))
    body = np.asarray(toaster['body_center'], float)
    face = _front_face(ctx, f, toaster)
    along = float((xyz[:2] - body) @ la)
    if face is not None:
        along = face - float(L['face_out'])
    p = body + la * along + w * float((xyz[:2] - body) @ w)
    R = _down(w, float(L["tilt"]), away=np.r_[la, 0.])
    count0 = io.action_count
    arm = min(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - p))
    order = [arm] + [a for a in io.arms if a != arm]
    above = [p[0], p[1], top + float(L['above'])]
    start = [p[0], p[1], top + float(L['start_above'])]
    bottom = [p[0], p[1], top - float(L['press_depth'])]
    chosen = None
    for a in order:
        if all(_solve_ok(ctx, a, _pose(R, x)) for x in (above, start)):
            chosen = a
            break
    if chosen is None:
        return NodeResult(FAIL, 'lever_ik', dict(lever=lever))
    ev = dict(arm=chosen, lever=lever, press_xy=p.tolist(), face_along=face)
    tol = (float(L['tol']), .08)
    try:
        _via_high(ctx, chosen, _pose(R, above), 0)
        _linear(ctx, chosen, start, R, 0, .02, tol=(.004, .06), final_max=20)
        try:
            qb = np.asarray(io.solve(chosen, _pose(R, bottom))['joint_value'], float)
            for _ in range(int(L['push_actions'])):
                sk._guard()
                io.q[chosen] = qb
                io.g[chosen] = 0
                io.step()
        except IKFailure as exc:
            ev['blocked'] = str(exc.diagnostics)[:200]
        ev['tcp_bottom'] = io.tcp(chosen)[:3, 3].round(4).tolist()
        sk._hold(chosen, 0, int(L['hold']))
        _linear(ctx, chosen, above, R, 0, .03, tol=tol)
    except IKFailure as exc:
        ev['ik'] = str(exc.diagnostics)[:200]
    ev['actions'] = io.action_count - count0
    ctx.log('lever_press', **ev)
    return NodeResult(PASS, None, ev, ev['actions'])


def _front_face(ctx, f, toaster):
    """Along-axis coordinate (from the slot-pair centre, +long axis = away from the robot) of the toaster's
    robot-facing top edge: low percentile of top-surface depth points over the toaster footprint."""
    try:
        c = perc.backproject(f['depth'], np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float), stride=2)
    except Exception:
        return None
    body = np.asarray(toaster['body_center'], float)
    la = np.asarray(toaster['long_axis'], float)
    w = np.array([-la[1], la[0]])
    rel = c[:, :2] - body
    a, b = rel @ la, rel @ w
    m = (np.abs(c[:, 2] - toaster['top_z']) < .012) & (np.abs(b) < .06) & (np.abs(a) < .2)
    if m.sum() < 50:
        return None
    return float(np.percentile(a[m], 2))


def _home_err(ctx, arm):
    io = ctx.skills.io
    Th, T = io.tcp(arm, q=ctx.skills.home_q[arm]), io.tcp(arm)
    dp = float(np.max(np.abs(T[:3, 3] - Th[:3, 3])))
    c = (np.trace(Th[:3, :3].T @ T[:3, :3]) - 1.) / 2.
    return dp, float(np.degrees(np.arccos(np.clip(c, -1., 1.))))


def _home_node(ctx):
    _lever_join(ctx, 'home')
    used = 0
    io = ctx.skills.io
    arms = list(io.arms)
    FR = ctx.params['lever_mt'].get('final_repress') or {}
    if (FR.get('enabled') and ctx.facts.get('lever_done') and ctx.params['lever_mt'].get('mode') == 'probe'
            and int(ctx.facts.get('inserted', 0)) >= int(FR.get('min_inserted', 2))
            and ctx.remaining_actions() >= int(FR['min_left'])):
        c0 = io.action_count
        try:
            r_ = _lever_probe(ctx, again=9)
            ctx.log('final_repress', status=getattr(r_, 'status', None), cause=getattr(r_, 'cause', None),
                    actions=int(io.action_count - c0))
        except IKFailure as exc:
            ctx.log('final_repress', error=str(exc.diagnostics)[:160], actions=int(io.action_count - c0))
        used += int(io.action_count - c0)
    for arm in arms:
        io.g[arm] = 1
    for _ in range(2):
        used += ctx.skills.home().actions
    H = ctx.params.get('home_mt', {})
    errs = {}
    for arm in arms:
        for k in range(int(H.get('retries', 2))):
            dp, dr = _home_err(ctx, arm)
            errs.setdefault(arm, []).append((round(dp, 3), round(dr, 1)))
            if dp < float(H.get('pos_ok', .04)) and dr < float(H.get('rot_ok', 8.)):
                break
            c0 = io.action_count
            Th = io.tcp(arm, q=ctx.skills.home_q[arm])
            try:
                cur = io.tcp(arm)
                up = _pose(cur[:3, :3], [cur[0, 3], cur[1, 3], max(float(cur[2, 3]), float(H.get('up_z', 1.02)))])
                if _solve_ok(ctx, arm, up):
                    _linear(ctx, arm, up[:3, 3], up[:3, :3], 1, .04, tol=(.01, .1))
                _via_high(ctx, arm, _pose(Th[:3, :3], Th[:3, 3] + np.r_[0., 0., float(H.get('above', .06))]), 1)
                _linear(ctx, arm, Th[:3, 3], Th[:3, :3], 1, .03, tol=(.01, .1))
            except IKFailure as exc:
                ctx.log('home_fix_failed', arm=arm, error=str(exc.diagnostics)[:160])
            used += io.action_count - c0
            dp, dr = _home_err(ctx, arm)
            if not (dp < float(H.get('pos_ok', .04)) and dr < float(H.get('rot_ok', 8.))):
                used += ctx.skills.home(arm).actions
        errs[arm].append(tuple(round(x, 3) for x in _home_err(ctx, arm)))
    used += ctx.skills._hold(arms[0], 1, 3)
    ctx.log('home_check', errs=errs)
    return NodeResult(PASS, None, dict(actions=used, errs=errs), used)


def build_graph(ctx):
    ctx.log('robot_start', tcp={a: ctx.skills.io.tcp(a).round(4).tolist() for a in ctx.skills.io.arms})
    nodes = dict(
        survey=Node('survey', _survey_node, postcondition='slices and toaster slots localised'),
        insert=Node('insert', _insert_node, requires=('toaster',), postcondition='one slice per visit into a slot'),
        lever=Node('lever', _lever_node, postcondition='lever pressed down'),
        home=Node('home', _home_node, postcondition='arms at start joints, grippers open'),
    )
    first = bool(ctx.params['lever_mt'].get('first'))
    edges = dict(
        survey={PASS: 'lever' if first else 'insert', FAIL: 'home', UNKNOWN: 'survey'},
        insert={PASS: 'home' if first else 'lever', FAIL: 'insert', UNKNOWN: 'insert'},
        lever={PASS: 'insert' if first else 'home', FAIL: 'insert' if first else 'home',
               UNKNOWN: 'insert' if first else 'home'},
        home={PASS: DONE, FAIL: DONE, UNKNOWN: DONE},
    )
    f26.install(ctx)
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 10)),
                 max_transitions=int(ctx.params.get('max_transitions', 30)),
                 description='SAM3+ft7 survey -> slice transfers into toaster slots -> lever -> home')
