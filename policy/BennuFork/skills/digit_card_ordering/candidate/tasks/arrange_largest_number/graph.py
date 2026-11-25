from __future__ import annotations

import numpy as np
from PIL import Image

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult
from agraph.local_vision import Sam3Client
from agraph.vendor.robot_io import IKFailure

from . import digits as D

TASK_ID = 'arrange_largest_number'
FINGER_OPEN_GAP = .088


def _pose(R, xyz):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _frame(closing, tilt_deg=0., away=(0., 1., 0.)):
    """x = approach (down, pitched by tilt toward ``away``), y = closing axis, z = x cross y."""
    y = np.asarray(closing, float)
    y = y / np.linalg.norm(y)
    long = np.cross(y, [0., 0., 1.])
    if float(long[:2] @ np.asarray(away[:2])) < 0:
        long = -long
    t = np.radians(tilt_deg)
    x = long * np.sin(t) - np.array([0., 0., 1.]) * np.cos(t)
    return np.column_stack((x, y, np.cross(x, y)))


def _sam3(ctx):
    if 'sam3' not in ctx.facts:
        ctx.facts['sam3'] = Sam3Client()
    return ctx.facts['sam3']


def _head(ctx, stage):
    ctx.perception.observe(stage)
    rec = ctx.perception._last
    P = ctx.params['perc']
    table_z, digs, diag = D.find_digits(rec, P, exclude=ctx.perception.exclude)
    ctx.facts['occ_xy'] = diag.pop('occ_xy')
    return rec, table_z, digs, diag


def _survey_node(ctx):
    P = ctx.params['perc']
    rec, table_z, digs, diag = _head(ctx, 'survey')
    mats = D.find_mats(rec, _sam3(ctx), P, table_z)
    n = len(mats) if 4 <= len(mats) <= 5 else max(4, min(5, len(digs)))
    kept, dropped = D.color_group(digs, n, float(P['color_group_dist']))
    ctx.log('survey', frame=rec['frame'], table_z=table_z, mats=mats, digits=kept,
            dropped=[dict(center=d['center'], color=d['color']) for d in dropped], diag=diag)
    if len(mats) < 4 or not kept:
        ctx.facts['survey_retries'] = ctx.facts.get('survey_retries', 0) + 1
        if ctx.facts['survey_retries'] >= 3:
            return NodeResult(FAIL, 'survey_failed', dict(mats=len(mats), digits=len(kept)))
        return NodeResult(UNKNOWN, 'survey_retry', dict(mats=len(mats), digits=len(kept)))
    I = ctx.params['inspect']
    for i, d in enumerate(kept):
        d['id'] = i
        d['head'] = _read(ctx, rec, d, table_z + max(.008, min(.025, d['height'])), float(I['head_res']),
                          float(I['half']), tag=f'head{i}')
        _apply_read(d, d['head'])
        h = d['head'] or {}
        ctx.log('head_read', id=i, value=h.get('digit'), score=h.get('score'), margin=h.get('margin'),
                yaw_deg=float(np.degrees(h['yaw'])) if h else None, table=h.get('table'))
    ctx.facts.update(table_z=table_z, mats=mats, digits=kept)
    return NodeResult(PASS, None, dict(mats=len(mats), digits=len(kept)))


def _arm_for(ctx, xy):
    return 'left' if xy[0] < 0 else 'right'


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


def _tols(ctx):
    P = ctx.params
    return (float(P['tol_pos']), float(P['tol_rot'])), (float(P['tol_fine_pos']), float(P['tol_rot']))


def _read(ctx, frame, d, plane, res, half, tag=None, only=None, min_valid=.9, span_deg=50):
    """Classify digit d in ``frame`` (top view on z = plane around d's centre) -> dict or None."""
    img, valid = D.top_view(frame, d['center'], plane, half=half, res=res)
    if valid.mean() < min_valid:
        return None
    mask = D.segment(img, valid, d['color'], ctx.params['perc'].get('seg_mode', 'otsu'))
    D.TIE35 = bool(ctx.params['perc'].get('tie35'))
    D.REAL = bool(ctx.params['perc'].get('real_templates'))
    c = None
    if ctx.params['perc'].get('seg_multi') and mask is not None:
        m2 = D.segment(img, valid, d['color'], 'chroma')
        if m2 is not None and m2.sum() >= 50:
            c = D.classify(mask, res=res, only=only, span_deg=span_deg)
            c2 = D.classify(m2, res=res, only=only, span_deg=span_deg)
            if c2['score'] > c['score']:
                mask, c = m2, c2
    if ctx.params['perc'].get('seg_sam') and mask is not None:
        m3 = _sam_digit(ctx, img, valid)
        if m3 is not None:
            if c is None:
                c = D.classify(mask, res=res, only=only, span_deg=span_deg)
            c3 = D.classify(m3, res=res, only=only, span_deg=span_deg)
            if c3['score'] > c['score']:
                mask, c = m3, c3
    if tag is not None and 'directory' in frame:
        Image.fromarray(img).save(frame['directory'] / f'top_{tag}.png')
        if mask is not None:
            Image.fromarray((mask * 255).astype(np.uint8)).save(frame['directory'] / f'mask_{tag}.png')
    if mask is None:
        return None
    if c is None:
        c = D.classify(mask, res=res, only=only, span_deg=span_deg)
    ys, xs = np.nonzero(mask)
    wx = d['center'][0] - half + (xs + .5) * res
    wy = d['center'][1] + half - (ys + .5) * res
    Rm = _rz(c['yaw'])[:2, :2]
    loc = np.stack([wx, wy], 1) @ Rm
    lo, hi = loc.min(0), loc.max(0)
    centre = ((lo + hi) / 2) @ Rm.T
    ext = (hi - lo).tolist()
    up = D.upright(mask, c['yaw'])
    bands = D.grasp_bands(up, res, **ctx.params['grasp']['bands'])
    S = ctx.params['grasp'].get('stroke') or {}
    if c['digit'] in S.get('digits', []):
        ang = D.grasp_bands_angle(up, res, S['angles_deg'], **ctx.params['grasp']['bands'])
        ex = S.get('exclusive')
        if ang and (c['digit'] in ex if isinstance(ex, list) else ex):
            bands = ang
        else:
            bands = sorted(bands + ang, key=lambda r: -r[0])
    as_dict = lambda b: dict(score=b[0], axis=b[1], off=b[2], span=b[3],
                             ang=b[4] if len(b) > 4 else (np.pi / 2 if b[1] == 'y' else 0.))
    if bands:
        c['grasp'] = as_dict(bands[0])
    RT = ctx.params['grasp'].get('retry') or {}
    if RT.get('angles_deg') is not None:
        alts = D.grasp_bands(up, res, **ctx.params['grasp']['bands']) + \
            D.grasp_bands_angle(up, res, RT['angles_deg'], **ctx.params['grasp']['bands'])
        fams, seen = [], set()
        for b in bands + sorted(alts, key=lambda r: -r[0]):
            g = as_dict(b)
            if _fam(g) not in seen:
                seen.add(_fam(g))
                fams.append(g)
        c['grasps'] = fams
    c.update(centre=centre.tolist(), ext=ext,
             ok=bool(np.hypot(*(centre - np.asarray(d['center']))) < .025 and .01 < max(ext) < .07))
    return c


def _sam_digit(ctx, img, valid):
    """Central SAM3 'toy number' mask of a top view (None when nothing digit-sized near the centre)."""
    try:
        dets = _sam3(ctx).detect(img, ['toy number'], keep=5, min_score=.1)
    except Exception as exc:
        ctx.log('sam_digit_failed', error=str(exc)[:200])
        return None
    c = np.array(img.shape[:2]) / 2
    best = None
    for det in dets:
        m = det['mask'] & valid
        ys, xs = np.nonzero(m)
        if len(ys) < 50 or m.mean() > .6:
            continue
        key = (float(np.min(np.hypot(ys - c[0], xs - c[1]))) > 10, -float(det['score']))
        if best is None or key < best[0]:
            best = (key, m)
    return None if best is None else best[1]


def _fam(g):
    return g['axis'] if g['axis'] in ('x', 'y') else int(30 * round(np.degrees(g['ang']) / 30))


def _apply_read(d, c):
    if c is not None and c['ok']:
        d.update(yaw=float(c['yaw']), center=list(c['centre']), w=float(c['ext'][0]), h=float(c['ext'][1]),
                 grasp=c.get('grasp'), grasps=c.get('grasps'))


def _view_frames():
    """Down-looking hand frames for the inspection (closing axis +-x, +-y)."""
    return [_frame(v, 0.) for v in ([1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.])]


def _look(ctx, arm, d, table_z, alt=0):
    """Wrist frame with the camera above digit d (camera offset in the hand frame learnt on first capture).
    alt > 0: a different view for a second look (frames rotated, so the camera sits on another side; heights
    reordered)."""
    I = ctx.params['inspect']
    tol, fine = _tols(ctx)
    off_h = np.asarray(ctx.facts.get('cam_off_hand', I['cam_off_hand_guess']), float)
    q0 = ctx.skills.io.joints(arm)
    goal = None
    hs = list(I['view_heights'])
    frames = _view_frames()
    if alt:
        hs = hs[1:] + hs[:1]
        frames = frames[alt:] + frames[:alt]
    for hz in hs:
        for R in frames:
            off = R @ off_h
            xyz = [d['center'][0] - off[0], d['center'][1] - off[1], table_z + float(hz)]
            try:
                q = ctx.skills.kin.ik(arm, _pose(R, xyz), seed=q0)
            except IKFailure:
                continue
            if float(np.max(np.abs(q - q0))) <= float(ctx.params['grasp']['max_approach_jump']):
                goal = q
                break
        if goal is not None:
            break
    if goal is None:
        raise IKFailure(dict(reason='no_view_pose', arm=arm, digit=d['id']))
    _follow(ctx, arm, [goal], 1)
    rec = ctx.perception._new_frame(f"inspect_{d['id']}", wrist=arm)
    T = np.asarray(rec['T_world_camera'], float)
    o, z = T[:3, 3], -T[:3, 2]
    if z[2] < -.2:
        hit = o + z * (table_z - o[2]) / z[2]
        tcp = ctx.skills.io.tcp(arm)
        ctx.facts['cam_off_hand'] = (tcp[:3, :3].T @ np.r_[hit[:2] - tcp[:2, 3], 0.]).tolist()
    return rec


def _inspect_one(ctx, arm, d, table_z):
    I = ctx.params['inspect']
    rec = _look(ctx, arm, d, table_z)
    plane = table_z + max(.008, min(.025, d['height']))
    c = _read(ctx, rec, d, plane, float(I['res']), float(I['half']), tag='wrist')
    if c is None:
        ctx.log('inspect_relook', id=d['id'], cam_off_hand=ctx.facts.get('cam_off_hand'))
        rec = _look(ctx, arm, d, table_z)
        c = _read(ctx, rec, d, plane, float(I['res']), float(I['half']), tag='wrist')
    if c is None:
        ctx.log('inspect', id=d['id'], arm=arm, frame=rec['frame'], ok=False, reason='no_mask')
        return False
    d['wrist'] = c
    _apply_read(d, c)
    ctx.log('inspect', id=d['id'], arm=arm, frame=rec['frame'], ok=c['ok'], value=c['digit'], score=c['score'],
            margin=c['margin'], holes=c['holes'], yaw_deg=float(np.degrees(c['yaw'])), centre=c['centre'],
            ext=c['ext'], table=c['table'], cam_off_hand=ctx.facts.get('cam_off_hand'))
    return True


def _need_wrist(ctx, d):
    h = d.get('head')
    I = ctx.params['inspect']
    return h is None or h['margin'] < float(I['skip_margin']) or h['score'] < float(I['skip_score'])


def _short(ctx):
    return len(ctx.facts['digits']) < len(ctx.facts['mats'])


def _find_missing(ctx, table_z):
    """Fewer digits than pads: a parked hand may have hidden one in the survey. With an arm raised, look again
    with the head camera for a same-coloured component away from the known digits and the pads."""
    try:
        rec, tz, digs, _ = _head(ctx, f"missing_{len(ctx.facts['digits'])}")
    except Exception as exc:
        ctx.log('missing_failed', error=str(exc)[:200])
        return []
    new = []
    import cv2
    known = ctx.facts['digits']
    lab = lambda c: cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_RGB2LAB).astype(float)[0, 0]
    ref = np.mean([lab(d['color']) for d in known], 0)
    I = ctx.params['inspect']
    for o in sorted(digs, key=lambda o: np.linalg.norm(lab(o['color']) - ref)):
        if not _short(ctx):
            break
        if np.linalg.norm(lab(o['color']) - ref) > float(ctx.params['perc']['color_group_dist']):
            continue
        if min(np.hypot(o['center'][0] - d['center'][0], o['center'][1] - d['center'][1]) for d in known) < .04:
            continue
        if min(np.hypot(o['center'][0] - m['center'][0], o['center'][1] - m['center'][1])
               for m in ctx.facts['mats']) < .04:
            continue
        o['id'] = len(known)
        o['head'] = _read(ctx, rec, o, table_z + max(.008, min(.025, o['height'])), float(I['head_res']),
                          float(I['half']), tag=f"head{o['id']}")
        _apply_read(o, o['head'])
        known.append(o)
        new.append(o)
        h = o['head'] or {}
        ctx.log('missing_found', id=o['id'], center=o['center'], value=h.get('digit'), score=h.get('score'),
                frame=rec['frame'])
    return new


def _inspect_node(ctx):
    table_z = ctx.facts['table_z']
    used0 = ctx.skills.io.action_count
    for arm in ('left', 'right'):
        todo = [d for d in ctx.facts['digits'] if _arm_for(ctx, d['center']) == arm and _need_wrist(ctx, d)]
        todo.sort(key=lambda d: d['center'][1], reverse=True)
        moved = False
        for d in todo:
            for a in (arm, 'right' if arm == 'left' else 'left'):
                try:
                    if a != arm and moved:
                        ctx.skills.home(arm)
                        moved = False
                    _inspect_one(ctx, a, d, table_z)
                    if a != arm:
                        ctx.skills.home(a)
                    else:
                        moved = True
                    break
                except IKFailure as exc:
                    ctx.log('inspect_ik', id=d['id'], arm=a, diag=str(exc.diagnostics)[:200])
        if _short(ctx) and ctx.params['inspect'].get('find_missing'):
            if not moved:
                side = [d for d in ctx.facts['digits'] if _arm_for(ctx, d['center']) == arm]
                if side:
                    try:
                        _inspect_one(ctx, arm, max(side, key=lambda d: d['center'][1]), table_z)
                        moved = True
                    except IKFailure as exc:
                        ctx.log('inspect_ik', arm=arm, diag=str(exc.diagnostics)[:200])
            if moved:
                for o in _find_missing(ctx, table_z):
                    if _need_wrist(ctx, o):
                        try:
                            _inspect_one(ctx, arm, o, table_z)
                        except IKFailure as exc:
                            ctx.log('inspect_ik', id=o['id'], arm=arm, diag=str(exc.diagnostics)[:200])
        if moved:
            ctx.skills.home(arm)
    for d in ctx.facts['digits']:
        _fuse(ctx, d)
    RL = ctx.params['inspect'].get('relook')
    if RL:
        _relook(ctx, table_z, RL)
    U = ctx.params['inspect'].get('unique')
    if U:
        _unique_values(ctx, float(U))
    used = ctx.skills.io.action_count - used0
    vals = [d.get('value') for d in ctx.facts['digits']]
    ctx.log('inspected', values=vals, actions=used,
            head=[(d.get('head') or {}).get('digit') for d in ctx.facts['digits']],
            wrist=[(d.get('wrist') or {}).get('digit') for d in ctx.facts['digits']])
    return NodeResult(PASS, None, dict(values=vals), used)


def _fuse(ctx, d):
    srcs = [(src, wgt) for src, wgt in (('wrist', 1.), ('wrist2', 1.),
                                        ('head', float(ctx.params['inspect']['head_weight']))) if d.get(src)]
    if any(d[src].get('ok', True) for src, _ in srcs):
        srcs = [(src, wgt) for src, wgt in srcs if d[src].get('ok', True)]
    tot = {}
    for src, wgt in srcs:
        for k, v in d[src]['table'].items():
            tot[int(k)] = tot.get(int(k), 0.) + wgt * float(v)
    if tot:
        d['value'] = max(tot, key=tot.get)
        d['value_scores'] = tot


def _relook(ctx, table_z, RL):
    """Head and wrist name different digits and the fused margin is small: one more wrist view from another side
    (a highlight or a neighbour's shadow rarely spoils both), fused with the same weight as the first."""
    todo = []
    for d in ctx.facts['digits']:
        h, w, t = d.get('head'), d.get('wrist'), d.get('value_scores')
        if not (h and w and t and w.get('ok', True)) or h['digit'] == w['digit']:
            continue
        f = sorted(t.values(), reverse=True)
        if len(f) > 1 and f[0] - f[1] < float(RL.get('margin', .1)):
            todo.append(d)
    todo = todo[:int(RL.get('max', 3))]
    I = ctx.params['inspect']
    for d in todo:
        arm = _arm_for(ctx, d['center'])
        for a in (arm, 'right' if arm == 'left' else 'left'):
            try:
                rec = _look(ctx, a, d, table_z, alt=1)
            except IKFailure as exc:
                ctx.log('relook_ik', id=d['id'], arm=a, diag=str(exc.diagnostics)[:200])
                continue
            plane = table_z + max(.008, min(.025, d['height']))
            c = _read(ctx, rec, d, plane, float(I['res']), float(I['half']), tag='wrist2')
            old = d.get('value')
            if c is not None and c['ok']:
                d['wrist2'] = c
                _fuse(ctx, d)
            ctx.log('relook', id=d['id'], arm=a, frame=rec['frame'], value=(c or {}).get('digit'),
                    score=(c or {}).get('score'), ok=(c or {}).get('ok'), old=old, new=d.get('value'),
                    table=(c or {}).get('table'))
            ctx.skills.home(a)
            break


def _unique_values(ctx, lam):
    digs = [d for d in ctx.facts['digits'] if d.get('value_scores')]
    vals = [d['value'] for d in digs]
    if len(set(vals)) == len(vals):
        return
    import itertools
    cands = [sorted(d['value_scores'], key=d['value_scores'].get, reverse=True)[:4] for d in digs]
    best = None
    for combo in itertools.product(*cands):
        s = sum(d['value_scores'][v] for d, v in zip(digs, combo)) - lam * (len(combo) - len(set(combo)))
        if best is None or s > best[0]:
            best = (s, combo)
    for d, v in zip(digs, best[1]):
        d['value'] = int(v)
    ctx.log('unique_values', old=vals, new=[int(v) for v in best[1]])


def _assign_node(ctx):
    digs = ctx.facts['digits']
    mats = ctx.facts['mats']
    order = sorted(digs, key=lambda d: (-(d.get('value') if d.get('value') is not None else -1),
                                        -(d.get('cls') or {}).get('score', 0)))
    for k, d in enumerate(order):
        d['mat'] = k if k < len(mats) else None
    ctx.log('assign', order=[(d['id'], d.get('value'), d['mat']) for d in order])
    return NodeResult(PASS, None, dict(order=[d.get('value') for d in order]))


def _solve_ok(ctx, arm, T):
    cache = ctx.facts.setdefault('ik_cache', {})
    key = (arm, tuple(np.round(T[:3, 3], 3)), tuple(np.round(T[:3, :3].ravel(), 2)))
    if key not in cache:
        try:
            ctx.skills.io.solve(arm, T)
            cache[key] = True
        except IKFailure:
            cache[key] = False
    return cache[key]


def _rot_steps(R, yaw, max_deg=15.):
    n = max(1, int(np.ceil(abs(np.degrees(yaw)) / max_deg)))
    return [_rz(-yaw * k / n) @ R for k in range(1, n + 1)]


def _follow(ctx, arm, qs, grip, final_tol=None, step=None):
    """Joint-interpolate through planned waypoints (<= step rad per action per joint); enough actions for the
    largest joint change. Raises IKFailure(tracking_error) when a waypoint is not reached."""
    sk, io = ctx.skills, ctx.skills.io
    step = float(step or sk.p['home_joint_step'])
    used = 0
    for i, q in enumerate(qs):
        q = np.asarray(q, float)
        last = i == len(qs) - 1
        tol = (final_tol or .012) if last else .04
        cap = int(np.ceil(float(np.max(np.abs(q - io.joints(arm)))) / step)) + 8
        for _ in range(cap):
            delta = q - io.joints(arm)
            if float(np.max(np.abs(delta))) <= tol:
                break
            sk._guard()
            io.q[arm] = io.joints(arm) + delta * min(1., step / max(float(np.max(np.abs(delta))), 1e-12))
            io.g[arm] = grip
            io.step()
            used += 1
        err = float(np.max(np.abs(q - io.joints(arm))))
        if err > tol * 2:
            raise IKFailure(dict(reason='tracking_error', arm=arm, waypoint=i, of=len(qs), joint_error=err, tol=tol))
    return used


def _pieces(a, b, step):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
    return [a + (b - a) * k / n for k in range(1, n + 1)]


def _chain(ctx, arm, segs, q0):
    """Seeded IK along the waypoint segments [(name, [T...])]; consecutive solutions must stay close (no branch
    flip). Returns {name: [q...]} or None."""
    kin = ctx.skills.kin
    jump = float(ctx.params['grasp']['max_joint_jump'])
    q, out = np.asarray(q0, float), {}
    for k, (name, poses) in enumerate(segs):
        qs = []
        for T in poses:
            try:
                q1 = kin.ik(arm, T, seed=q)
            except IKFailure:
                return None
            if float(np.max(np.abs(q1 - q))) > (jump if k > 0 else float(ctx.params['grasp']['max_approach_jump'])):
                return None
            qs.append(q1)
            q = q1
        out[name] = qs
    return out


def _plan(ctx, arm, d, goal_xy, goal_top, table_z):
    """Joint-space plan: pick digit d, turn it upright (yaw 0) above the pick spot, carry, place at goal_xy on a
    support of top goal_top, retreat. Every waypoint solved by IK seeded with the previous one."""
    G = ctx.params['grasp']
    io = ctx.skills.io
    base = io.base_transform(arm)[:3, 3]
    yaw = float(d['yaw'])
    gb = d.get('grasp') if G.get('use_bands', True) else None
    bad = d.get('bad_fam') or []
    if gb is not None and _fam(gb) in bad:
        gb = next((g for g in d.get('grasps') or [] if _fam(g) not in bad), gb)
    off = np.asarray(gb['off'] if gb else [0., 0.], float)
    c = np.asarray(d['center'], float) + _rz(yaw)[:2, :2] @ off
    m = np.asarray(goal_xy, float) + off
    ax = yaw + (float(gb.get('ang', np.pi / 2 if gb['axis'] == 'y' else 0.)) if gb else 0.)
    cx = np.array([np.cos(ax), np.sin(ax), 0.])
    gz = max(d['top_z'] - float(G['grasp_below_top']), table_z + float(G['grasp_min_above_table']))
    vstep, tstep = float(ctx.params['vertical_step']), float(ctx.params['travel_step'])
    budget = int(G['max_ik_per_plan'])
    n0 = ctx.skills.kin.calls['ik']
    best = None
    for sign in (1., -1.):
        for tilt in G['tilts']:
            if ctx.skills.kin.calls['ik'] - n0 > budget:
                break
            if [arm, float(tilt), sign] in (d.get('ik_bad') or []):
                continue
            R = _frame(sign * cx, tilt, np.r_[c - base[:2], 0.])
            rots = _rot_steps(R, yaw)
            Rp = rots[-1]
            z = gz
            while io.hand_min_z(arm, _pose(R, [c[0], c[1], z])) < table_z + float(G['hand_table_clearance']) \
                    and z - gz < .03:
                z += .003
            rel_z = goal_top + (z - table_z) + float(G['release_clearance'])
            carry_z = table_z + float(G['carry_height'])
            grasp = np.array([c[0], c[1], z])
            pre = grasp - R[:, 0] * float(G['pregrasp_height'])
            lift = np.array([c[0], c[1], carry_z])
            above = np.array([m[0], m[1], carry_z])
            rel = np.array([m[0], m[1], rel_z])
            segs = [('approach', [_pose(R, pre)]),
                    ('descend', [_pose(R, p) for p in _pieces(pre, grasp, vstep)]),
                    ('lift', [_pose(R, p) for p in _pieces(grasp, lift, vstep)]),
                    ('rotate', [_pose(Rk, lift) for Rk in rots]),
                    ('carry', [_pose(Rp, p) for p in _pieces(lift, above, tstep)]),
                    ('place', [_pose(Rp, p) for p in _pieces(above, rel, vstep)]),
                    ('retreat', [_pose(Rp, p) for p in _pieces(rel, rel + [0, 0, float(G['retreat_height'])], vstep)])]
            qs = None
            if G.get('rot_carry') and len(rots) > 1:
                n = max(len(_pieces(lift, above, tstep)), len(rots))
                rc = [_pose(_rz(-yaw * k / n) @ R, lift + (above - lift) * k / n) for k in range(1, n + 1)]
                qs = _chain(ctx, arm, segs[:3] + [('rotate', []), ('carry', rc)] + segs[5:], io.joints(arm))
            if qs is None:
                qs = _chain(ctx, arm, segs, io.joints(arm))
            if qs is None:
                continue
            motion = float(np.abs(np.diff(np.array([io.joints(arm)] + sum(qs.values(), [])), axis=0)).sum())
            if best is None or motion < best['motion']:
                best = dict(arm=arm, R=R, rots=rots, gz=z, rel_z=rel_z, carry_z=carry_z, tilt=tilt, sign=sign,
                            goal=(m - off).tolist(), qs=qs, motion=motion, grasp_xy=c.tolist(), band=gb,
                            span=float(gb['span']) if gb else float(d['w']))
    return best


def _match(ctx, digs, d):
    mats = ctx.facts['mats']
    held = {o['mat'] for o in ctx.facts['digits'] if o.get('placed')} if R.get('free_mats') else set(range(len(mats)))
    free = [o for o in digs if all(np.hypot(o['center'][0] - mm['center'][0], o['center'][1] - mm['center'][1]) > .03
                                   for k, mm in enumerate(mats) if k in held)]
    best = min(free, key=lambda o: np.hypot(o['center'][0] - d['center'][0], o['center'][1] - d['center'][1]),
               default=None)
    if best is None:
        return None, 1.
    return best, float(np.hypot(best['center'][0] - d['center'][0], best['center'][1] - d['center'][1]))


def _refresh(ctx):
    """Fresh head frame: update unplaced digits (centre/top by nearest depth component; staged or lost digits also
    re-read for yaw/centre from the head view)."""
    try:
        rec, table_z, digs, _ = _head(ctx, f"refresh_{ctx.facts.get('transfers', 0)}")
    except Exception as exc:
        ctx.log('refresh_failed', error=str(exc)[:200])
        return
    I = ctx.params['inspect']
    R = ctx.params.get('refresh') or {}
    if R.get('strict'):
        _refresh_strict(ctx, rec, table_z, digs, R)
        return
    for d in ctx.facts['digits']:
        if d.get('placed'):
            continue
        best, dist = _match(ctx, digs, d)
        lim = .15 if d.get('lost') or d.get('staged') else .04
        if best is None or dist > lim:
            continue
        if dist > .008:
            ctx.log('refresh_move', id=d['id'], old=d['center'], new=best['center'], dist=dist)
            d['center'], d['top_z'] = best['center'], best['top_z']
        if d.get('lost') or d.get('staged'):
            c = _read(ctx, rec, d, table_z + max(.008, min(.025, best['height'])), float(I['head_res']),
                      float(I['half']), tag=f"re{d['id']}")
            if c is not None and c['ok']:
                _apply_read(d, c)
                ctx.log('refresh_read', id=d['id'], value=c['digit'], yaw_deg=float(np.degrees(c['yaw'])),
                        centre=c['centre'])
            d['lost'] = d['staged'] = False


def _refresh_strict(ctx, rec, table_z, digs, R):
    """One component per digit: settled digits claim their nearest component first (tight radius); staged or
    lost digits then take the nearest unclaimed one, only if a free read of it does not clearly name another
    digit; the yaw/centre then come from a read restricted to the known value."""
    I = ctx.params['inspect']
    mats = ctx.facts['mats']
    held = {o['mat'] for o in ctx.facts['digits'] if o.get('placed')} if R.get('free_mats') else set(range(len(mats)))
    free = [o for o in digs if all(np.hypot(o['center'][0] - mm['center'][0], o['center'][1] - mm['center'][1]) > .03
                                   for k, mm in enumerate(mats) if k in held)]
    taken = set()
    todo = [d for d in ctx.facts['digits'] if not d.get('placed')]
    todo.sort(key=lambda d: bool(d.get('lost') or d.get('staged')))
    for d in todo:
        loose = bool(d.get('lost') or d.get('staged'))
        lim = float(R.get('loose_radius', .15)) if loose else .04
        cand = sorted((float(np.hypot(o['center'][0] - d['center'][0], o['center'][1] - d['center'][1])), i)
                      for i, o in enumerate(free) if i not in taken)
        hit = near_rej = None
        if d.get('lost') and R.get('lost_wide'):
            lim = float(R['lost_wide'])
        acc = R.get('far_accept')
        for dist, i in cand:
            if dist > lim:
                break
            if not loose:
                hit = (dist, i)
                break
            o = free[i]
            plane = table_z + max(.008, min(.025, o['height']))
            probe = dict(d, center=o['center'])
            c = _read(ctx, rec, probe, plane, float(I['head_res']), float(I['half']), tag=f"re{d['id']}",
                      span_deg=90 if d.get('lost') else 50)
            v = d.get('value')
            flip = R.get('flip69') and c is not None and {c['digit'], v} == {6, 9} and \
                not any(o is not d and o.get('value') == c['digit'] for o in ctx.facts['digits'])
            if flip:
                ctx.log('refresh_flip69', id=d['id'], value=v, read=c['digit'], center=o['center'], dist=dist)
                d['flip69'] = d['was_flip'] = True
            if c is not None and v is not None and c['digit'] != v and not flip and \
                    c['score'] - float(c['table'].get(v, -9)) > float(R.get('reject_margin', .08)):
                ctx.log('refresh_reject', id=d['id'], value=v, read=c['digit'], score=c['score'],
                        known_score=c['table'].get(v), center=o['center'], dist=dist)
                if acc and dist <= .04 and near_rej is None:
                    near_rej = (dist, i)
                continue
            if acc and dist > .04 and v is not None and not flip and \
                    (c is None or (c['digit'] != v and float(c['table'].get(v, -9)) < float(acc))):
                ctx.log('refresh_skip_far', id=d['id'], value=v, center=o['center'], dist=dist,
                        read=None if c is None else c['digit'])
                continue
            hit = (dist, i)
            break
        if hit is None and near_rej is not None:
            hit = near_rej
        if hit is None:
            if loose:
                ctx.log('refresh_unmatched', id=d['id'], center=d['center'], lost=bool(d.get('lost')))
                d['blind'] = bool(d.get('lost'))
                if d.get('lost') and R.get('unmatched_try'):
                    d['tries'] = d.get('tries', 0) + 1
            continue
        dist, i = hit
        d.pop('blind', None)
        taken.add(i)
        o = free[i]
        if dist > .008:
            ctx.log('refresh_move', id=d['id'], old=d['center'], new=o['center'], dist=dist)
            d['center'], d['top_z'] = o['center'], o['top_z']
        if loose:
            c = _read(ctx, rec, d, table_z + max(.008, min(.025, o['height'])), float(I['head_res']),
                      float(I['half']), tag=f"rk{d['id']}", only=d.get('value'),
                      span_deg=(180 if d.pop('flip69', False) else int(R.get('lost_span', 90))) if d.get('lost')
                      else 50)
            if c is not None and c['ok']:
                _apply_read(d, c)
                ctx.log('refresh_read', id=d['id'], value=c['digit'], yaw_deg=float(np.degrees(c['yaw'])),
                        centre=c['centre'], score=c['score'])
            d['lost'] = d['staged'] = False


def _staging_spots(ctx, d):
    S = ctx.params['staging']
    others = [o for o in ctx.facts['digits'] if o is not d and not o.get('placed')]
    occ = ctx.facts.get('occ_xy') if S.get('clutter_clear') else None
    if occ is not None and len(occ):
        occ = occ[np.hypot(occ[:, 0] - d['center'][0], occ[:, 1] - d['center'][1]) > .04]
    free = [xy for xy in S['spots']
            if all(np.hypot(o['center'][0] - xy[0], o['center'][1] - xy[1]) > float(S['clear']) for o in others)]
    if occ is None or not len(occ):
        yield from free
        return
    near = lambda xy, pts: len(pts) and float(np.min(np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1]))) < \
        float(S['clutter_clear'])
    hi = occ[occ[:, 2] > .01]
    tiers = ([xy for xy in free if not near(xy, occ)], [xy for xy in free if near(xy, occ) and not near(xy, hi)],
             [xy for xy in free if near(xy, hi)])
    for t in tiers:
        yield from t


def _arrange_node(ctx):
    P = ctx.params
    if ctx.remaining_actions() < int(P['reserve_for_home']) + int(P['min_actions_per_transfer']):
        fp = P.get('final_push')
        left = [d for d in ctx.facts['digits'] if not d.get('placed') and d.get('mat') is not None
                and d.get('tries', 0) < int(P['max_tries_per_digit'])]
        if not (fp and left and ctx.remaining_actions() >= int(fp)):
            return NodeResult(PASS, 'budget_reserved_for_home')
        ctx.log('final_push', remaining=ctx.remaining_actions(), left=[d['id'] for d in left])
    table_z = ctx.facts['table_z']
    mats = ctx.facts['mats']
    todo = [d for d in ctx.facts['digits'] if not d.get('placed') and d.get('mat') is not None
            and d.get('tries', 0) < int(P['max_tries_per_digit'])]
    if not todo:
        return NodeResult(PASS, 'all_done')
    if ctx.facts.get('transfers', 0):
        _refresh(ctx)
    todo.sort(key=lambda d: d['mat'])
    RL = P.get('relocate') or {}
    for d in todo:
        mat = mats[d['mat']]
        mat_top = min(max(mat['top_z'], table_z + .002), table_z + .01)
        first = _arm_for(ctx, d['center'])
        if RL.get('skip_blind') and d.get('blind'):
            ctx.log('skip_blind', id=d['id'], tries=d.get('tries', 0))
            continue
        if RL.get('ik_swap') and d.get('ik_arm') == first:
            first = 'right' if first == 'left' else 'left'
        if RL.get('wrist') and d.pop('relocate', False):
            _relocate(ctx, first, d, table_z)
        plan = None
        for arm in (first, 'right' if first == 'left' else 'left'):
            plan = _plan(ctx, arm, d, mat['center'], mat_top, table_z)
            if plan is not None:
                break
        staged = False
        if plan is None:
            for xy in _staging_spots(ctx, d):
                for arm in (first, 'right' if first == 'left' else 'left'):
                    p1 = _plan(ctx, arm, d, xy, table_z, table_z)
                    if p1 is None:
                        continue
                    probe = dict(d, center=list(xy), yaw=0.)
                    other = 'right' if arm == 'left' else 'left'
                    if _plan(ctx, other, probe, mat['center'], mat_top, table_z) is not None:
                        plan, staged = p1, True
                        break
                if plan is not None:
                    break
        d['tries'] = d.get('tries', 0) + (0 if staged else 1)
        if plan is None:
            d['tries'] = int(P['max_tries_per_digit'])
            ctx.log('no_plan', id=d['id'])
            continue
        res = _transfer(ctx, plan, d, table_z, staged)
        ctx.facts['transfers'] = ctx.facts.get('transfers', 0) + 1
        if res.status == PASS:
            if staged:
                d.update(center=list(plan['goal']), yaw=0., staged=True, stagings=d.get('stagings', 0) + 1)
                if d['stagings'] > 1:
                    d['tries'] = int(P['max_tries_per_digit'])
            else:
                d['placed'] = True
        else:
            d['lost'] = True
            if plan['band'] and 'dropped' in str(res.cause):
                d.setdefault('bad_fam', []).append(_fam(plan['band']))
            if 'dropped' in str(res.cause):
                d['relocate'] = True
            if res.cause == 'ik_failure':
                d['ik_arm'] = plan['arm']
                if RL.get('ik_ban'):
                    d.setdefault('ik_bad', []).append([plan['arm'], float(plan['tilt']), float(plan['sign'])])
        return NodeResult(UNKNOWN, res.cause or 'transferred', res.evidence, res.actions)
    return NodeResult(PASS, 'no_feasible_transfer')


def _relocate(ctx, arm, d, table_z):
    """Dropped digit, re-found in the head frame (1 mm): wrist top view at that spot (0.5 mm), read with the
    known value -> centre/yaw/grasp for the retry (head-only retries close on nothing 1 in 5)."""
    I = ctx.params['inspect']
    RL = ctx.params.get('relocate') or {}
    try:
        rec = _look(ctx, arm, d, table_z)
    except IKFailure as exc:
        ctx.log('relocate', id=d['id'], arm=arm, ok=False, reason='no_view_pose')
        return
    plane = table_z + max(.008, min(.025, float(d['top_z']) - table_z))
    c = _read(ctx, rec, d, plane, float(I['res']), float(I['half']), tag=f"rl{d['id']}", only=d.get('value'),
              span_deg=180 if d.get('was_flip') else 90)
    ok = c is not None and c['ok'] and c['score'] >= float(RL.get('min_score', .3))
    ctx.log('relocate', id=d['id'], arm=arm, frame=rec['frame'], ok=ok, score=None if c is None else c['score'],
            old=d['center'], centre=None if c is None else c['centre'],
            yaw_deg=None if c is None else float(np.degrees(c['yaw'])))
    if ok:
        _apply_read(d, c)


def _transfer(ctx, plan, d, table_z, staged=False):
    G = ctx.params['grasp']
    sk, io = ctx.skills, ctx.skills.io
    arm, qs = plan['arm'], plan['qs']
    count0 = io.action_count
    c, m = d['center'], plan['goal']
    open_cmd = float(np.clip((plan['span'] + float(G['open_margin'])) / FINGER_OPEN_GAP, .3, 1.))
    hs = float(G['held_joint_step'])
    ev = dict(arm=arm, id=d['id'], value=d.get('value'), mat=d['mat'], staged=staged, center=c,
              yaw_deg=float(np.degrees(d['yaw'])), grasp_z=plan['gz'], rel_z=plan['rel_z'], tilt=plan['tilt'],
              sign=plan['sign'], open_cmd=open_cmd, goal=m, grasp_xy=plan['grasp_xy'], band=plan['band'])
    stage = 'approach'
    marks = ev['stage_actions'] = {}
    t0 = [io.action_count]

    def mark(name):
        marks[name] = io.action_count - t0[0]
        t0[0] = io.action_count
    try:
        _follow(ctx, arm, qs['approach'], open_cmd)
        mark(stage)
        stage = 'descend'
        _follow(ctx, arm, qs['descend'], open_cmd, final_tol=float(G['fine_joint_tol']))
        mark(stage)
        stage = 'close'
        sk._hold(arm, 0, int(G['close_hold_actions']))
        ev['tcp_at_close'] = io.tcp(arm)[:3, 3].tolist()
        mark(stage)
        stage = 'lift'
        _follow(ctx, arm, qs['lift'], 0, step=hs)
        held = sk._jaw_contact(arm)
        ev['held_after_lift'] = held
        if held is False:
            sk._hold(arm, 1, 2)
            sk.home(arm)
            return _done(ctx, FAIL, 'dropped_after_lift', count0, ev)
        mark(stage)
        stage = 'rotate'
        _follow(ctx, arm, qs['rotate'], 0, step=hs)
        mark(stage)
        stage = 'carry'
        _follow(ctx, arm, qs['carry'], 0, step=hs)
        held = sk._jaw_contact(arm)
        ev['held_after_carry'] = held
        if held is False:
            sk._hold(arm, 1, 2)
            sk.home(arm)
            return _done(ctx, FAIL, 'dropped_in_carry', count0, ev)
        mark(stage)
        if (G.get('inhand') or {}).get('enable'):
            stage = 'inhand'
            adj = _inhand_adjust(ctx, plan, d, ev)
            if adj is not None:
                qs = dict(qs, place=adj['place'], retreat=adj['retreat'])
            mark(stage)
        stage = 'place'
        _follow(ctx, arm, qs['place'], 0, final_tol=float(G['fine_joint_tol']), step=hs)
        ev['tcp_at_release'] = io.tcp(arm)[:3, 3].tolist()
        mark(stage)
        stage = 'release'
        RL = G.get('release') or {}
        if RL.get('slow') and not (staged and RL.get('fast_staged')):
            n_open = int(RL['open_steps'])
            for k in range(1, n_open + 1):
                sk._hold(arm, min(1., open_cmd) * k / n_open, 1)
            sk._hold(arm, min(1., open_cmd), int(RL['settle_actions']))
            _follow(ctx, arm, qs['retreat'], min(1., open_cmd), step=float(RL['retreat_step']))
        else:
            sk._hold(arm, min(1., open_cmd), int(G['open_hold_actions']))
            _follow(ctx, arm, qs['retreat'], min(1., open_cmd))
        mark(stage)
        stage = 'home_arm'
        sk._hold(arm, 1, 1)
        sk.home(arm)
        mark(stage)
    except IKFailure as exc:
        ev.update(stage=stage, ik=str(exc.diagnostics)[:300])
        if stage in ('lift', 'rotate', 'carry', 'place'):
            try:
                tcp = io.tcp(arm)
                q = sk.kin.ik(arm, _pose(tcp[:3, :3], [tcp[0, 3], tcp[1, 3], plan['gz'] + .01]), seed=io.joints(arm))
                _follow(ctx, arm, [q], 0)
            except IKFailure:
                pass
            sk._hold(arm, 1, int(G['open_hold_actions']))
        sk.home(arm)
        return _done(ctx, FAIL, 'ik_failure', count0, ev)
    return _done(ctx, PASS, None, count0, ev)


def _inhand_adjust(ctx, plan, d, ev):
    """Above the pad: wrist view of the held digit (top face on the plane through the TCP height), read with the
    known value -> in-hand yaw and centre. Turn the hand about the digit centre by -yaw and shift so the centre
    lands on the pad; re-plan place/retreat from there. None = no (credible) correction."""
    G = ctx.params['grasp']
    H = G['inhand']
    sk, io = ctx.skills, ctx.skills.io
    arm = plan['arm']
    tcp = io.tcp(arm)
    off = np.asarray(plan['band']['off'] if plan['band'] else [0., 0.], float)
    exp = tcp[:2, 3] - off
    top = tcp[2, 3] + (float(d['top_z']) - float(plan['gz']))
    try:
        rec = ctx.perception._new_frame(f"hold_{d['id']}_{ctx.facts.get('transfers', 0)}", wrist=arm)
    except Exception as exc:
        ev['inhand'] = dict(error=str(exc)[:120])
        return None
    c = _read(ctx, rec, dict(d, center=exp.tolist()), top, float(ctx.params['inspect']['res']), float(H['half']),
              tag='hold', only=d.get('value'), min_valid=float(H['min_valid']))
    if c is None:
        ev['inhand'] = dict(read=None, frame=rec['frame'])
        return None
    psi = float(c['yaw'])
    cen = np.asarray(c['centre'], float)
    err = cen - exp
    info = dict(frame=rec['frame'], score=round(float(c['score']), 3), yaw_deg=round(float(np.degrees(psi)), 1),
                err=np.round(err, 4).tolist(), area=c['area_m2'])
    ev['inhand'] = info
    if c['score'] < float(H['min_score']) or abs(np.degrees(psi)) > float(H['max_yaw_deg']) \
            or float(np.linalg.norm(err)) > float(H['max_pos']):
        info['applied'] = 'implausible'
        return None
    if abs(np.degrees(psi)) < float(H['min_yaw_deg']) and float(np.linalg.norm(err)) < float(H['min_pos']):
        info['applied'] = 'small'
        return None
    Rz = _rz(-psi)
    R1 = Rz @ tcp[:3, :3]
    goal = np.asarray(plan['goal'], float)
    new_xy = goal + Rz[:2, :2] @ (tcp[:2, 3] - cen)
    z = tcp[2, 3]
    n = max(2, int(np.ceil(abs(np.degrees(psi)) / 10.)), int(np.ceil(np.linalg.norm(new_xy - tcp[:2, 3]) / .01)))
    adj = [_pose(_rz(-psi * k / n) @ tcp[:3, :3], np.r_[tcp[:2, 3] + (new_xy - tcp[:2, 3]) * k / n, z])
           for k in range(1, n + 1)]
    above = np.r_[new_xy, z]
    rel = np.r_[new_xy, plan['rel_z']]
    vstep = float(ctx.params['vertical_step'])
    segs = [('adjust', adj), ('place', [_pose(R1, p) for p in _pieces(above, rel, vstep)]),
            ('retreat', [_pose(R1, p) for p in _pieces(rel, rel + [0, 0, float(G['retreat_height'])], vstep)])]
    qs = _chain(ctx, arm, segs, io.joints(arm))
    if qs is None:
        info['applied'] = 'no_ik'
        return None
    try:
        _follow(ctx, arm, qs['adjust'], 0, step=float(G['held_joint_step']))
    except IKFailure:
        info['applied'] = 'tracking'
        raise
    info['applied'] = True
    return qs


def _done(ctx, status, cause, count0, ev):
    used = int(ctx.skills.io.action_count) - int(count0)
    ev['actions'] = used
    ctx.log('transfer', status=status, cause=cause, **ev)
    return NodeResult(status, cause, ev, used)


def _verify_node(ctx):
    """Head frame with both arms home: each placed digit must sit on its pad (centre within fix_pos, |yaw| within
    fix_yaw_deg). Misplaced ones are re-read (centre/yaw/grasp) and sent back to arrange; unreadable ones are left alone."""
    P = ctx.params
    V = P['verify']
    ctx.facts['verify_rounds'] = ctx.facts.get('verify_rounds', 0) + 1
    if ctx.facts['verify_rounds'] > int(V['max_rounds']):
        return NodeResult(PASS, 'verify_rounds_exhausted')
    if ctx.remaining_actions() < int(P['reserve_for_home']) + int(P['min_actions_per_transfer']):
        return NodeResult(PASS, 'budget_reserved_for_home')
    try:
        rec, table_z, digs, _ = _head(ctx, f"verify_{ctx.facts['verify_rounds']}")
    except Exception as exc:
        ctx.log('verify_failed', error=str(exc)[:200])
        return NodeResult(PASS, 'verify_unavailable')
    I = P['inspect']
    mats = ctx.facts['mats']
    redo, good = [], []
    for d in ctx.facts['digits']:
        if not d.get('placed'):
            continue
        mat = mats[d['mat']]
        mc = np.asarray(mat['center'], float)
        thick = max(.008, min(.025, d['top_z'] - table_z))
        mat_top = min(max(mat['top_z'], table_z + .002), table_z + .01)
        probe = dict(d, center=mc.tolist())
        c = _read(ctx, rec, probe, mat_top + thick, float(I['head_res']), float(I['half']), tag=f"ver{d['id']}",
                  only=d.get('value'))
        if c is None or not (float(V['min_area']) < c['area_m2'] < float(V['max_area'])):
            empty = not any(np.hypot(o['center'][0] - mc[0], o['center'][1] - mc[1]) < .03 for o in digs)
            ctx.log('verify_digit', id=d['id'], value=d.get('value'), unreadable=True,
                    area=None if c is None else c['area_m2'], empty=empty)
            if empty and V.get('empty_pad'):
                d.update(placed=False, lost=True)
                d['tries'] = min(d.get('tries', 0), int(P['max_tries_per_digit']) - 1)
                redo.append((d['id'], None, None))
            continue
        err = float(np.hypot(*(np.asarray(c['centre']) - mc)))
        yaw = float(np.degrees(c['yaw']))
        good_read = c['score'] >= float(V['min_score'])
        bad = good_read and (err > float(V['fix_pos']) or
                             (abs(yaw) > float(V['fix_yaw_deg']) and d.get('value') != 0))
        if V.get('low_redo') and not good_read and c['score'] > float(V.get('low_min', -.2)) \
                and err > float(V['fix_pos']):
            bad = True
        ctx.log('verify_digit', id=d['id'], value=d.get('value'), err=err, yaw_deg=yaw, bad=bool(bad),
                score=c['score'], area=c['area_m2'])
        if good_read and not bad:
            good.append(d['id'])
        if bad:
            d.update(placed=False, center=list(c['centre']), yaw=float(c['yaw']), top_z=mat_top + thick,
                     grasp=c.get('grasp'), grasps=c.get('grasps'), w=float(c['ext'][0]), h=float(c['ext'][1]))
            d['tries'] = min(d.get('tries', 0), int(P['max_tries_per_digit']) - 1)
            redo.append((d['id'], round(err, 3), round(yaw)))
    if V.get('offmat'):
        redo += _verify_offmat(ctx, rec, table_z, digs, [r[0] for r in redo] + (good if V.get('offmat_skip_good') else []))
    ctx.log('verify', round=ctx.facts['verify_rounds'], redo=redo)
    if redo:
        return NodeResult(UNKNOWN, 'fix_needed', dict(redo=redo))
    return NodeResult(PASS, 'verified')


def _verify_offmat(ctx, rec, table_z, digs, skip):
    """Head-depth digit components lying off every pad but within reach of one (a placed digit that slid or
    bounced off its pad): give that pad's digit the component's centre, re-read its yaw (value known, +-90 deg)
    and send it back to arrange. Components at unplaced digits are ignored."""
    P = ctx.params
    V = P['verify']
    I = P['inspect']
    mats = ctx.facts['mats']
    mc = np.array([m['center'] for m in mats], float)
    unplaced = [np.asarray(o['center'], float) for o in ctx.facts['digits'] if not o.get('placed')]
    out = []
    for g in digs:
        gc = np.asarray(g['center'], float)
        dm = np.hypot(*(mc - gc).T)
        near = dm.min() < float(V['offmat_clear'])
        if (near and not V.get('offmat_near')) or dm.min() > float(V.get('offmat_radius', V['search_radius'])):
            continue
        if any(np.hypot(*(u - gc)) < .03 for u in unplaced):
            continue
        k = int(np.argmin(dm))
        d = next((o for o in ctx.facts['digits'] if o.get('mat') == k and o.get('placed') and o['id'] not in skip),
                 None)
        if d is None:
            continue
        c = _read(ctx, rec, dict(d, center=gc.tolist()), table_z + max(.008, min(.025, g['height'])),
                  float(I['head_res']), float(I['half']), tag=f"off{d['id']}", only=d.get('value'), span_deg=90)
        ok = c is not None and c['score'] >= float(V['offmat_min_score'])
        ctx.log('verify_offmat', id=d['id'], value=d.get('value'), mat=k, center=gc.tolist(), dist=float(dm.min()),
                score=None if c is None else c['score'], yaw_deg=None if c is None else float(np.degrees(c['yaw'])))
        if not ok:
            continue
        cc = c['centre'] if c['ok'] else gc.tolist()
        if near and np.hypot(*(np.asarray(cc) - mc[k])) <= float(V['fix_pos']) and \
                (abs(np.degrees(c['yaw'])) <= float(V['fix_yaw_deg']) or d.get('value') == 0):
            continue
        d.update(placed=False, center=list(cc), yaw=float(c['yaw']), top_z=g['top_z'], grasp=c.get('grasp'), grasps=c.get('grasps'),
                 w=float(c['ext'][0]), h=float(c['ext'][1]))
        d['tries'] = min(d.get('tries', 0), int(P['max_tries_per_digit']) - 1)
        skip = skip + [d['id']]
        out.append((d['id'], round(float(dm.min()), 3), round(float(np.degrees(c['yaw'])))))
    return out


def _home_node(ctx):
    used = 0
    for arm in ctx.skills.io.arms:
        used += ctx.skills._hold(arm, 1, 0)
    for _ in range(2):
        used += ctx.skills.home().actions
    return NodeResult(PASS, None, dict(actions=used), used)


def build_graph(ctx):
    nodes = dict(
        survey=Node('survey', _survey_node, postcondition='digits (depth) and pads (SAM3) localised'),
        inspect=Node('inspect', _inspect_node, requires=('digits',), postcondition='digit values from wrist views'),
        assign=Node('assign', _assign_node, postcondition='pad index per digit (descending value, left to right)'),
        arrange=Node('arrange', _arrange_node, postcondition='one transfer per visit; PASS when done'),
        verify=Node('verify', _verify_node, postcondition='placed digits checked on their pads from the head view'),
        home=Node('home', _home_node, postcondition='both arms back at start joints, grippers open'),
    )
    edges = dict(
        survey={PASS: 'inspect', FAIL: 'home', UNKNOWN: 'survey'},
        inspect={PASS: 'assign', FAIL: 'assign', UNKNOWN: 'assign'},
        assign={PASS: 'arrange', FAIL: 'home', UNKNOWN: 'arrange'},
        arrange={PASS: 'verify', FAIL: 'arrange', UNKNOWN: 'arrange'},
        verify={PASS: 'home', FAIL: 'home', UNKNOWN: 'arrange'},
        home={PASS: DONE, FAIL: DONE, UNKNOWN: DONE},
    )
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 12)),
                 max_transitions=int(ctx.params.get('max_transitions', 40)),
                 description='depth digits + SAM3 pads -> wrist top-view digit reading -> sorted pick-and-place -> home')
