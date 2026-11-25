from __future__ import annotations

import numpy as np

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult
from agraph.vendor.robot_io import IKFailure

from agraph.vendor.perception_geometry import backproject

from .blocks import _describe, _split2, cube_penalty, find_blocks, pick_targets

TASK_ID = 'stack_blocks'
FINGER_OPEN_GAP = .088


def _robot_front_y(ctx):
    """Robot bases/mount occupy the strip behind this y (fixed base calibration + declared margin)."""
    io = ctx.skills.io
    return max(float(io.base_transform(a)[1, 3]) for a in io.arms) + float(ctx.params['blocks']['robot_front_margin'])


def _survey(ctx, stage):
    """Fresh head frame -> (table_z, blocks) from depth only. The height window grows with the
    measured block height once known (stack of three) but stays below the parked fingers."""
    meta = ctx.perception.observe(stage)
    rec = ctx.perception._last
    bp = ctx.params['blocks']
    window = float(bp['max_above_table'])
    if 'block_h' in ctx.facts:
        window = min(float(bp['max_window']), max(float(bp['max_above_table']), 3 * ctx.facts['block_h'] + .01))
    table_z, blocks, diag = find_blocks(rec['depth'], rec['K'], rec['T_world_camera'], bp,
                                        exclude=ctx.perception.exclude, robot_front_y=_robot_front_y(ctx),
                                        max_above=window)
    ctx.log('block_survey', stage=stage, frame=meta['frame'], table_z=table_z,
            blocks=[dict(center=b['center'], top_z=b['top_z'], height=b['height'], sides=b['sides'],
                         yaw=b['yaw'], points=b['points'], face_points=b['face_points']) for b in blocks],
            diag=diag)
    ctx.facts['survey_window'] = window
    return table_z, blocks


def _low_blocks(ctx, window):
    """psrnd: same head frame, height window cut just above one block."""
    rec = ctx.perception._last
    try:
        _, low, _ = find_blocks(rec['depth'], rec['K'], rec['T_world_camera'], ctx.params['blocks'],
                                exclude=ctx.perception.exclude, robot_front_y=_robot_front_y(ctx), max_above=window)
    except ValueError:
        return []
    return low


def _target_score(ctx, blocks, window):
    bp = ctx.params['blocks']
    return sum(cube_penalty(b, bp, window) for b in blocks) + 4. * (3 - len(blocks))


def _block_h(blocks):
    hs = [b['height'] for b in blocks if b['height'] > .015]
    return float(np.median(hs)) if hs else .03


def _side(blk):
    return float(max(blk['sides']))


def _pose(R, xyz):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def _closing_axes(ctx, blk, others):
    """Candidate closing axes (unit, horizontal): the block's two face normals, each with both signs,
    ordered by (no jaw/neighbour overlap first, then closeness to the demo closing axis)."""
    c0 = np.asarray(ctx.params['demo']['closing_axis'], float)
    side = _side(blk)
    half_gap = _open_gap(ctx, blk) / 2 + float(ctx.params['grasp']['finger_thickness'])
    half_w = float(ctx.params['grasp']['finger_width']) / 2
    rows = []
    for k in range(4):
        t = blk['yaw'] + k * np.pi / 2
        c = np.array([np.cos(t), np.sin(t), 0.])
        v = np.array([-c[1], c[0], 0.])
        clear = np.inf
        for o in others:
            d = np.asarray(o['center'][:2]) - np.asarray(blk['center'][:2])
            u, w = abs(float(d @ c[:2])), abs(float(d @ v[:2]))
            so = _side(o) / 2 * 1.42
            if w < half_w + so:
                clear = min(clear, u - so - half_gap)
        rows.append((clear < float(ctx.params['grasp']['neighbour_margin']), -float(c @ c0), c, clear))
    if blk.get('neighbour') is not None:
        nd = np.asarray(blk['neighbour'][:2], float) - np.asarray(blk['center'][:2], float)
        nd /= max(np.linalg.norm(nd), 1e-6)
        rows.sort(key=lambda r: (abs(float(r[2][:2] @ nd)) > .7, r[0], r[1]))
        return [(r[2], r[3]) for r in rows]
    rows.sort(key=lambda r: (r[0], r[1]))
    return [(r[2], r[3]) for r in rows]


def _frame(closing, tilt_deg, away):
    """x = approach (down, pitched by tilt toward ``away``), y = closing axis, z = x cross y."""
    y = np.asarray(closing, float)
    long = np.cross(y, [0., 0., 1.])
    if float(long[:2] @ np.asarray(away[:2])) < 0:
        long = -long
    t = np.radians(tilt_deg)
    x = long * np.sin(t) - np.array([0., 0., 1.]) * np.cos(t)
    return np.column_stack((x, y, np.cross(x, y)))


def _open_gap(ctx, blk):
    g = ctx.params['grasp']
    return min(FINGER_OPEN_GAP, _side(blk) + float(g['open_margin']))


def _open_cmd(ctx, blk):
    return float(np.clip(_open_gap(ctx, blk) / FINGER_OPEN_GAP, .3, 1.))


def _solve_ok(ctx, arm, T):
    cache = ctx.facts.setdefault('ik_cache', {})
    key = (arm, tuple(np.round(T[:3, 3], 3)), tuple(np.round(T[:3, :3].ravel(), 2)))
    if key not in cache:
        try:
            ctx.skills.io.solve(arm, T)
            cache[key] = True
        except IKFailure:
            cache[key] = False
        ctx.facts['ik_solves'] = ctx.facts.get('ik_solves', 0) + 1
    return cache[key]


def _heights(ctx, blk, support_top, table_z, carry_above):
    d = ctx.params['demo']
    gz = max(blk['top_z'] - float(d['grasp_below_top']), table_z + float(d['grasp_min_above_table']))
    in_hand = gz - table_z
    rel_z = support_top + in_hand + float(d['release_clearance'])
    carry_z = max(gz + carry_above, support_top + in_hand + float(d['carry_clearance']))
    return gz, rel_z, carry_z


def _arm_order(blk):
    return ['left', 'right'] if blk['center'][0] < 0 else ['right', 'left']


def _transfer_plan(ctx, arm, blk, others, site_xy, support_top, table_z):
    """First IK-feasible (closing axis, tilt, carry height) for this arm, or None. Poses checked:
    grasp, pre-grasp (backed off along the approach axis), release, above-site, lift."""
    io = ctx.skills.io
    g = ctx.params['grasp']
    base = io.base_transform(arm)[:3, 3]
    c = np.asarray(blk['center'][:2], float)
    start = ctx.facts.get('ik_solves', 0)
    for closing, clear in _closing_axes(ctx, blk, others):
        for tilt in g['tilts']:
            R = _frame(closing, tilt, np.r_[c - base[:2], 0.])
            for carry_above in g['carry_above_grasp']:
                if ctx.facts.get('ik_solves', 0) - start > int(g['max_ik_solves_per_plan']):
                    return None
                gz, rel_z, carry_z = _heights(ctx, blk, support_top, table_z, float(carry_above))
                pre = np.array([c[0], c[1], gz]) - R[:, 0] * float(ctx.params['demo']['pregrasp_height'])
                poses = [_pose(R, [c[0], c[1], gz]), _pose(R, pre),
                         _pose(R, [site_xy[0], site_xy[1], rel_z]), _pose(R, [site_xy[0], site_xy[1], carry_z]),
                         _pose(R, [c[0], c[1], carry_z])]
                for f in (.25, .5, .75):
                    poses.append(_pose(R, [c[0] + (site_xy[0] - c[0]) * f, c[1] + (site_xy[1] - c[1]) * f, carry_z]))
                if all(_solve_ok(ctx, arm, T) for T in poses):
                    return dict(arm=arm, R=R, closing=closing.tolist(), jaw_clearance=float(clear), tilt=float(tilt),
                                carry_above=float(carry_above), gz=gz, rel_z=rel_z, carry_z=carry_z,
                                pre_offset=float(ctx.params['demo']['pregrasp_height']))
    return None


def _plan_for(ctx, blk, others, site_xy, support_top, table_z, skip_arm=None):
    for arm in _arm_order(blk):
        if arm not in ctx.skills.io.arms or arm == skip_arm:
            continue
        plan = _transfer_plan(ctx, arm, blk, others, site_xy, support_top, table_z)
        if plan is not None:
            return plan
    return None


def _plan_site(ctx, table_z, blocks):
    """Stacking site. The native task defines no location (only pairwise stacking), so prefer an
    observed block left in place as the base (two transfers) if both other blocks have an IK-feasible
    transfer onto it; else the declared fallback site (three transfers) if clear of observed blocks."""
    h = _block_h(blocks)
    options = []
    for i, base in enumerate(blocks):
        others = [b for j, b in enumerate(blocks) if j != i]
        others.sort(key=lambda b: np.hypot(b['center'][0] - base['center'][0], b['center'][1] - base['center'][1]))
        arms, support = [], base['top_z']
        for b in others:
            plan = _plan_for(ctx, b, [o for o in blocks if o is not b], base['center'], support, table_z)
            if plan is None:
                break
            arms.append((plan['arm'], plan['tilt']))
            support += h
        ok = len(arms) == len(others)
        ctx.log('site_option', kind='base_block', index=i, center=base['center'], feasible=ok, arms=arms,
                ik_solves=ctx.facts.get('ik_solves', 0))
        if ok:
            tilt_cost = sum(t for _, t in arms) / 100.
            options.append((0, tilt_cost + abs(base['center'][0]) / 10,
                            dict(kind='base_block', xy=list(base['center']), base=i)))
    fb = ctx.params['fallback_site']
    if fb.get('enabled', True):
        xy = list(fb['xy'])
        clear = all(np.hypot(b['center'][0] - xy[0], b['center'][1] - xy[1]) > float(fb['min_clear']) for b in blocks)
        ok, support = clear, table_z
        if ok:
            for b in blocks:
                if _plan_for(ctx, b, [o for o in blocks if o is not b], xy, support, table_z) is None:
                    ok = False
                    break
                support += h
        ctx.log('site_option', kind='fallback_site', xy=xy, clear=clear, feasible=ok,
                ik_solves=ctx.facts.get('ik_solves', 0))
        if ok:
            options.append((1, 0., dict(kind='fallback_site', xy=xy, base=None)))
    if not options:
        return None
    options.sort(key=lambda o: (o[0], o[1]))
    return options[0][2]


def _survey_node(ctx):
    table_z, blocks = _survey(ctx, 'survey')
    bp = ctx.params['blocks']
    win = ctx.facts.get('survey_window')
    full = pick_targets(blocks, bp, 3, win)
    lw = float(bp.get('low_window', .05))
    tall = [b for b in blocks if b['height'] > float(bp.get('tall_h', .058))]
    low = [c for c in _low_blocks(ctx, lw) if all(np.hypot(c['center'][0] - t['center'][0], c['center'][1] - t['center'][1])
                                                  > float(bp.get('tall_clear', .035)) for t in tall)]
    low = pick_targets(low, bp, 3, None)
    s_full, s_low = _target_score(ctx, full, win), _target_score(ctx, low, None)
    blocks = low if s_low < s_full - .5 else full
    ctx.log('targets', blocks=[b['center'] for b in blocks], source='low' if blocks is low else 'full',
            score_full=s_full, score_low=s_low, low=[b['center'] for b in low])
    if len(blocks) < 3:
        ctx.facts['survey_retries'] = ctx.facts.get('survey_retries', 0) + 1
        if ctx.facts['survey_retries'] >= int(ctx.params['max_survey_retries']):
            if len(blocks) < 2:
                return NodeResult(FAIL, 'too_few_blocks', dict(found=len(blocks)))
        else:
            return NodeResult(UNKNOWN, 'too_few_blocks', dict(found=len(blocks)))
    blocks = blocks[:3]
    ctx.facts['targets'] = [list(b['center']) for b in blocks]
    site = _plan_site(ctx, table_z, blocks)
    if site is None:
        i = int(np.argmin([abs(b['center'][0]) + abs(b['center'][1] + .2) for b in blocks]))
        site = dict(kind='base_block_unchecked', xy=list(blocks[i]['center']), base=i)
    ctx.facts.update(table_z=table_z, site=site, block_h=_block_h(blocks),
                     block_pts=float(np.median([b['points'] for b in blocks])))
    ctx.log('site_chosen', ik_solves=ctx.facts.get('ik_solves', 0), **site)
    return NodeResult(PASS, None, dict(site=site, blocks=len(blocks)))


def _stack_state(ctx, table_z, blocks, site_xy=None, loose=None):
    """Split observed blocks into the stack (highest block near the site) and free blocks; layers by height."""
    site_xy = ctx.facts['site']['xy'] if site_xy is None else site_xy
    h = ctx.facts['block_h']
    r = float(ctx.params['site_match_radius'])
    near = [b for b in blocks if np.hypot(b['center'][0] - site_xy[0], b['center'][1] - site_xy[1]) < r]
    stack = max(near, key=lambda b: b['top_z']) if near else None
    free = [b for b in blocks if b is not stack and b not in near]
    if loose is not None:
        free = [b for b in loose if np.hypot(b['center'][0] - site_xy[0], b['center'][1] - site_xy[1]) >= r]
    tg = ctx.facts.get('targets', [])

    def at_target(b, rad):
        return any(np.hypot(b['center'][0] - t[0], b['center'][1] - t[1]) < rad for t in tg)
    free = [b for b in free if b['height'] < float(ctx.params.get('free_max_layers', 1.6)) * h
            or (at_target(b, .03) and b['height'] < 1.9 * h)]
    if 'targets' in ctx.facts:
        bp, win = ctx.params['blocks'], ctx.facts.get('survey_window')
        pen = {id(b): cube_penalty(b, bp, win) for b in free}
        cap = float(bp.get('cube', {}).get('max_penalty', 4.))
        r_t = float(ctx.params.get('target_track_radius', .06))
        near_t = [b for b in free if pen[id(b)] < cap and at_target(b, r_t)]
        free = near_t or [b for b in free if pen[id(b)] == 0.]
    layers = 0 if stack is None else int(round((stack['top_z'] - table_z) / h))
    return stack, layers, free


def _dead_reckoned(ctx, blocks, free):
    """md: model depth reads a stack of identical blocks as one block from the head view, so count our own
    releases: a released block counts once it is no longer seen at its pick spot. Bounded by 3 - free blocks."""
    pend = ctx.facts.pop('pending_place', None)
    n = int(ctx.facts.get('dr_layers', 0))
    if pend is not None:
        back = [b for b in blocks if np.hypot(b['center'][0] - pend['xy'][0], b['center'][1] - pend['xy'][1]) < .03]
        if not back:
            n = max(n, int(pend['layers']) + 1)
    n = min(n, 3 - len(free))
    ctx.facts['dr_layers'] = n
    return n


def _end_verify_due(ctx):
    P = ctx.params
    v = P.get('end_verify', {})
    return (bool(v.get('enabled', False)) and ctx.facts.get('verifies', 0) < int(v.get('max_verifies', 2))
            and ctx.remaining_actions() >= int(P['reserve_for_home']) + int(v.get('min_remaining', 150)))


def _relaxed_free(ctx, blocks, loose, free, stack):
    """Loose blocks for the end verification: the normal free list, plus one-layer-high cube-like clusters
    anywhere off the stack (full and low windows, no target-spot tracking), plus 'ghosts': blocks seen free
    in the previous stack state that neither were picked nor are seen now (merged with clutter / a parked
    finger in this frame); each ghost is tried once."""
    v = ctx.params.get('end_verify', {})
    bp, win = ctx.params['blocks'], ctx.facts.get('survey_window')
    h = ctx.facts['block_h']
    site = ctx.facts['site']['xy']
    r_site = float(ctx.params['site_match_radius'])
    cap = float(bp.get('cube', {}).get('max_penalty', 4.))
    out = list(free)

    def dist(a, b):
        return float(np.hypot(a['center'][0] - b[0], a['center'][1] - b[1]))

    def new(b):
        return all(dist(b, o['center']) > .03 for o in out)

    def on_stack(b):
        return dist(b, site) < r_site or (stack is not None and dist(b, stack['center']) < float(v.get('stack_clear', .045)))
    for b in list(loose or []) + list(blocks):
        if on_stack(b) or b['height'] > float(v.get('max_layers', 1.9)) * h:
            continue
        same_h = abs(b['height'] - h) <= float(v.get('relaxed_h_tol', 1.)) and \
            max(b['sides']) <= float(v.get('relaxed_side_ratio', 9.)) * max(h, .02)
        if cube_penalty(b, bp, win) <= min(cap, float(v.get('relaxed_max_penalty', cap))) and same_h and new(b):
            out.append(dict(b, relaxed=True))
    picked = ctx.facts.get('picked', []) + ctx.facts.get('ghost_tried', [])
    if v.get('ghosts', True):
        for b in ctx.facts.get('last_free', []):
            if on_stack(b) or any(dist(b, q) < .03 for q in picked):
                continue
            if new(b) and all(dist(b, o['center']) > .03 for o in blocks):
                out.append(dict(b, ghost=True))
    return out


def _relay(ctx, free, blocks, site_xy, support_top, table_z):
    """V3: no arm can carry a loose block to the stack (cross-table): put it down on a free table spot between
    the block and the stack from which the other arm can take it to the stack. Not a placement (no layer)."""
    v = ctx.params.get('end_verify', {})
    n = int(ctx.facts.get('relays', 0))
    if n >= int(v.get('max_relays', 2)):
        return None
    clear = float(v.get('relay_clear', .06))
    for b in free:
        c, st = np.asarray(b['center'][:2], float), np.asarray(site_xy[:2], float)
        others = [o for o in blocks if o is not b]
        for frac in v.get('relay_fractions', [.5, .35, .65]):
            S = c + float(frac) * (st - c)
            if any(np.hypot(o['center'][0] - S[0], o['center'][1] - S[1]) < clear for o in blocks) or \
                    np.hypot(*(S - st)) < clear:
                continue
            for arm in _arm_order(b):
                put = _transfer_plan(ctx, arm, b, others, list(S), table_z, table_z)
                if put is None:
                    continue
                moved = dict(b, center=[float(S[0]), float(S[1])])
                take = _plan_for(ctx, moved, others, site_xy, support_top, table_z, skip_arm=arm)
                if take is None:
                    continue
                ctx.facts['relays'] = n + 1
                ctx.log('relay', block=b['center'], spot=moved['center'], put_arm=arm, take_arm=take['arm'])
                res = _transfer(ctx, put, b, list(S), table_z, table_z)
                ctx.facts['transfers'] = ctx.facts.get('transfers', 0) + 1
                if res.status == PASS:
                    ctx.facts.setdefault('targets', []).append(moved['center'])
                else:
                    ctx.facts['failures'] = ctx.facts.get('failures', 0) + 1
                return NodeResult(UNKNOWN if res.status == PASS else FAIL, 'relay' if res.status == PASS else res.cause,
                                  res.evidence, res.actions)
    return None


def _split_beside(ctx, stack, site_xy):
    """V5: the stack cluster is one layer high but holds two blocks: the block just placed landed beside the base
    (touching, merged into one cluster; its top face may be tilted so the top band shows one block only). 2-means
    split of ALL cluster points of the same head frame; return (part nearest the pre-transfer site, other) or None."""
    rec = ctx.perception._last
    bp = ctx.params['blocks']
    h = ctx.facts['block_h']
    pts = backproject(rec['depth'], np.asarray(rec['K'], float), np.asarray(rec['T_world_camera'], float),
                      stride=int(bp.get('stride', 1)))
    tz = ctx.facts['table_z']
    c = np.asarray(stack['center'][:2], float)
    m = (np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) < .065) & (pts[:, 2] > tz + float(bp['min_above_table'])) & \
        (pts[:, 2] < tz + 1.5 * h)
    pts = pts[m]
    if len(pts) and ctx.perception.exclude is not None:
        pts = ctx.perception.exclude(pts)
    if len(pts) < 2 * int(bp['min_points']):
        return None
    parts = [_describe(q, tz, float(bp['top_band'])) for q in _split2(pts)]
    if any(q['points'] < int(bp['min_points']) or max(q['sides']) > float(bp['max_side']) for q in parts):
        return None
    if np.hypot(parts[0]['center'][0] - parts[1]['center'][0], parts[0]['center'][1] - parts[1]['center'][1]) < .7 * float(min(stack['sides'])):
        return None
    parts.sort(key=lambda b: np.hypot(b['center'][0] - site_xy[0], b['center'][1] - site_xy[1]))
    return parts[0], parts[1]


def _near_lost(ctx, blocks, loose, stack):
    """V5: terminal state with fewer than 3 observed layers and no loose block: the missing block fell off the
    stack and lies near it (behind it, beside a parked finger), where the clutter filters (target spots, xy bounds,
    point count) reject it. Candidates: one-layer-ish clusters 3.5-13 cm from the stack, each tried once."""
    lp = ctx.params.get('lost', {})
    h = ctx.facts['block_h']
    c0 = ctx.facts['site']['xy'] if stack is None else stack['center']
    tried = ctx.facts.get('lost_tried', [])
    out = []
    for b in list(loose or []) + list(blocks):
        d = float(np.hypot(b['center'][0] - c0[0], b['center'][1] - c0[1]))
        if not float(lp.get('near_min', .035)) <= d <= float(lp.get('near_r', .13)):
            continue
        if not float(lp.get('h_lo', .5)) * h <= b['height'] <= float(lp.get('h_hi', 1.8)) * h:
            continue
        if b['points'] < int(lp.get('min_points', 40)) or max(b['sides']) > float(ctx.params['blocks']['max_side']):
            continue
        if any(np.hypot(b['center'][0] - q[0], b['center'][1] - q[1]) < .03 for q in tried + [o['center'] for o in out]):
            continue
        out.append(dict(b, relaxed=True, lost=True))
    out.sort(key=lambda b: abs(b['height'] - h))
    return out[:1]


def _stack_node(ctx):
    P = ctx.params
    if ctx.remaining_actions() < int(P['reserve_for_home']) + int(P['min_actions_per_transfer']):
        return NodeResult(PASS, 'budget_reserved_for_home')
    if ctx.facts.get('failures', 0) >= int(P['max_transfer_failures']):
        return NodeResult(PASS, 'too_many_failures')
    table_z = ctx.facts['table_z']
    _, blocks = _survey(ctx, f"stack_{ctx.facts.get('transfers', 0)}")
    loose = None
    if 'targets' in ctx.facts:
        loose = _low_blocks(ctx, ctx.facts['block_h'] + float(ctx.params['blocks'].get('loose_margin', .012)))
    stack, layers, free = _stack_state(ctx, table_z, blocks, loose=loose)
    lp = P.get('lost', {})
    pend = ctx.facts.get('pending_place')
    if lp.get('enabled') and pend is not None and stack is not None and \
            (max(stack['sides']) >= float(lp.get('split_long', .052)) or
             stack['points'] >= float(lp.get('split_pts_ratio', 1.8)) * ctx.facts.get('block_pts', 1e9)) and \
            stack['height'] < float(lp.get('beside_max_layers', 1.5)) * ctx.facts['block_h'] and \
            ctx.facts.get('beside_fixes', 0) < int(lp.get('max_fixes', 2)):
        sp = _split_beside(ctx, stack, pend.get('site', ctx.facts['site']['xy']))
        ctx.log('lost_beside', stack=stack['center'], sides=stack['sides'], points=stack['points'], found=sp is not None,
                parts=None if sp is None else [b['center'] for b in sp])
        if sp is not None:
            base, fallen = sp
            ps = pend.get('site')
            if ps is not None and np.hypot(base['center'][0] - ps[0], base['center'][1] - ps[1]) < .015:
                base = dict(base, center=list(ps))
            ctx.facts['beside_fixes'] = ctx.facts.get('beside_fixes', 0) + 1
            ctx.facts.pop('pending_place', None)
            ctx.facts['placed'] = max(0, int(ctx.facts.get('placed', 0)) - 1)
            stack = base
            layers = int(round((stack['top_z'] - table_z) / ctx.facts['block_h']))
            ctx.facts['dr_layers'] = layers
            free = [dict(fallen, neighbour=list(base['center']))] + \
                [b for b in free if np.hypot(b['center'][0] - fallen['center'][0], b['center'][1] - fallen['center'][1]) > .03]
    dr = _dead_reckoned(ctx, blocks, free)
    ctx.log('stack_state', layers=layers, dr_layers=dr, stack=None if stack is None else stack['center'],
            stack_top=None if stack is None else stack['top_z'], free=[b['center'] for b in free])
    observed = layers
    layers = max(layers, dr)
    term = 'three_layers_observed' if layers >= 3 else (None if free else 'no_free_block_observed')
    merged = False
    if term and _end_verify_due(ctx):
        ctx.facts['verifies'] = ctx.facts.get('verifies', 0) + 1
        vr = float(ctx.params.get('end_verify', {}).get('resite_r', 0.))
        h = ctx.facts['block_h']
        near_site = [b for b in blocks if vr > 0 and np.hypot(b['center'][0] - ctx.facts['site']['xy'][0],
                                                                b['center'][1] - ctx.facts['site']['xy'][1]) < vr]
        tall = max(near_site, key=lambda b: b['top_z']) if near_site else None
        if tall is not None and (stack is None or tall['top_z'] > stack['top_z'] + .5 * h):
            ctx.log('end_verify_resite', old=None if stack is None else stack['center'], new=tall['center'],
                    top=tall['top_z'])
            stack = tall
            observed = int(round((stack['top_z'] - table_z) / h))
            ctx.facts['site']['xy'] = list(stack['center'])
        cap = int(ctx.facts.get('placed', 0)) + (1 if str(ctx.facts['site'].get('kind', '')).startswith('base_block') else 0)
        merged = stack is not None and observed > cap
        obs = min(observed, cap)
        rel = _relaxed_free(ctx, blocks, loose, free, stack)
        if not rel and obs < 3 and P.get('lost', {}).get('enabled'):
            rel = _near_lost(ctx, blocks, loose, stack)
            ctx.log('lost_near', found=[b['center'] for b in rel], obs=obs)
        ctx.log('end_verify', cause=term, layers=layers, observed=observed, dr=dr, cap=cap,
                free=[b['center'] for b in rel], ghosts=sum(1 for b in rel if b.get('ghost')))
        if rel and obs < 3:
            ctx.facts['dr_layers'] = obs
            layers, free, term = obs, rel, None
    ctx.facts['last_free'] = [{k: v for k, v in b.items() if k != 'ghost'} for b in free]
    if term == 'three_layers_observed':
        return NodeResult(PASS, term, dict(layers=layers))
    if term:
        return NodeResult(PASS, term, dict(layers=layers))
    if stack is not None and not merged:
        ctx.facts['site']['xy'] = list(stack['center'])
    site_xy = list(ctx.facts['site']['xy'])
    support_top = table_z if stack is None else stack['top_z']
    if merged:
        support_top = min(support_top, table_z + layers * ctx.facts['block_h'] + .006)
    if stack is not None and layers > 0:
        support_top = max(support_top, table_z + layers * ctx.facts['block_h'])
    free.sort(key=lambda b: (1 if b.get('ghost') else 2 if b.get('relaxed') else 0,
                             np.hypot(b['center'][0] - site_xy[0], b['center'][1] - site_xy[1])))
    avoid = ctx.facts.setdefault('avoid', [])
    plan = blk = None
    for b in free:
        bad = [a for (xy, a) in avoid if np.hypot(xy[0] - b['center'][0], xy[1] - b['center'][1]) < .02]
        others = [o for o in blocks if o is not b]
        plan = _plan_for(ctx, b, others, site_xy, support_top, table_z, skip_arm=bad[0] if bad else None)
        if plan is not None:
            blk = b
            break
    if plan is None and avoid and _end_verify_due(ctx) and ctx.params.get('end_verify', {}).get('avoid_reset', False) \
            and not ctx.facts.get('avoid_reset'):
        ctx.facts['avoid_reset'] = True
        ctx.log('avoid_reset', avoid=list(avoid))
        avoid.clear()
        for b in free:
            others = [o for o in blocks if o is not b]
            plan = _plan_for(ctx, b, others, site_xy, support_top, table_z)
            if plan is not None:
                blk = b
                break
    if plan is None and _end_verify_due(ctx) and ctx.params.get('end_verify', {}).get('relay', False):
        rel = _relay(ctx, free, blocks, site_xy, support_top, table_z)
        if rel is not None:
            return rel
    if plan is None:
        ctx.log('no_feasible_transfer', free=[b['center'] for b in free], site=site_xy)
        return NodeResult(PASS, 'no_feasible_transfer', dict(layers=layers))
    res = _transfer(ctx, plan, blk, site_xy, support_top, table_z)
    ctx.facts['transfers'] = ctx.facts.get('transfers', 0) + 1
    if res.status == PASS:
        ctx.facts['pending_place'] = dict(xy=list(blk['center']), layers=layers, site=list(site_xy))
        ctx.facts['placed'] = ctx.facts.get('placed', 0) + 1
        ctx.facts.setdefault('picked', []).append(list(blk['center']))
    if blk.get('ghost'):
        ctx.facts.setdefault('ghost_tried', []).append(list(blk['center']))
    if blk.get('lost'):
        ctx.facts.setdefault('lost_tried', []).append(list(blk['center']))
    if res.status != PASS:
        ctx.facts['failures'] = ctx.facts.get('failures', 0) + 1
        if res.cause == 'ik_failure':
            avoid.append((list(blk['center']), plan['arm']))
    return NodeResult(UNKNOWN if res.status == PASS else FAIL, res.cause or 'transferred', res.evidence, res.actions)


def _linear(ctx, arm, goal_xyz, R, grip, step, tol=None, final_tol=None, final_max=None):
    """Straight Cartesian segment in pieces of <= step metres, servoing each piece (IK per action)."""
    sk = ctx.skills
    start = sk.io.tcp(arm)[:3, 3]
    goal = np.asarray(goal_xyz, float)
    n = max(1, int(np.ceil(np.linalg.norm(goal - start) / step)))
    used = 0
    for k in range(1, n + 1):
        last = k == n
        W = _pose(R, start + (goal - start) * k / n)
        used += sk._goto(arm, W, grip, tol=final_tol if (last and final_tol) else tol,
                         max_actions=final_max if (last and final_max) else None)
    return used


def _refresh_site(ctx, arm, site_xy, support_top, table_z):
    """After the lift (0 actions): re-observe the stack top; accept a nearby cluster at the expected height."""
    try:
        _, blocks = _survey(ctx, 'after_lift')
    except Exception as exc:
        ctx.log('after_lift_survey_failed', error=str(exc)[:200])
        return site_xy, support_top
    tcp = ctx.skills.io.tcp(arm)[:3, 3]
    best = None
    for b in blocks:
        if np.hypot(b['center'][0] - tcp[0], b['center'][1] - tcp[1]) < .04:
            continue
        d = np.hypot(b['center'][0] - site_xy[0], b['center'][1] - site_xy[1])
        if d < float(ctx.params['refresh_radius']) and abs(b['top_z'] - support_top) < .012:
            if best is None or d < best[0]:
                best = (d, b)
    if best is None:
        ctx.log('after_lift_site', found=False)
        return site_xy, support_top
    b = best[1]
    ctx.log('after_lift_site', found=True, shift=best[0], new=b['center'], top=b['top_z'])
    return list(b['center']), float(b['top_z'])


def _transfer(ctx, plan, blk, site_xy, support_top, table_z):
    P = ctx.params
    d = P['demo']
    sk, io = ctx.skills, ctx.skills.io
    arm, R = plan['arm'], plan['R']
    count0 = io.action_count
    gz, carry_z = plan['gz'], plan['carry_z']
    in_hand = gz - table_z
    c = blk['center']
    open_cmd = _open_cmd(ctx, blk)
    raised = 0.
    while io.hand_min_z(arm, _pose(R, [c[0], c[1], gz])) < table_z + float(d['hand_table_clearance']) and raised < .03:
        gz += .003
        raised += .003
    in_hand = gz - table_z
    ev = dict(arm=arm, block=c, block_top=blk['top_z'], block_yaw=blk['yaw'], grasp_z=gz, raised=raised,
              tilt=plan['tilt'], closing=plan['closing'], jaw_clearance=plan['jaw_clearance'], open_cmd=open_cmd,
              site=site_xy, support_top=support_top, carry_z=carry_z)
    tol = (float(P['tol_pos']), float(P['tol_rot']))
    fine = (float(P['tol_fine_pos']), float(P['tol_rot']))
    fmax = int(P['fine_max_actions'])
    vstep, tstep = float(P['vertical_step']), float(P['travel_step'])
    approach_dir = R[:, 0]
    stage = 'approach'
    try:
        pre = np.array([c[0], c[1], gz]) - approach_dir * plan['pre_offset']
        _linear(ctx, arm, pre, R, open_cmd, tstep, tol=tol, final_tol=fine, final_max=fmax)
        ev['n_approach'] = io.action_count - count0
        stage = 'descend'
        _linear(ctx, arm, [c[0], c[1], gz], R, open_cmd, vstep, tol=tol, final_tol=fine, final_max=fmax)
        ev['fingers_open'] = io.fingers(arm).tolist()
        ev['tcp_at_grasp'] = io.tcp(arm)[:3, 3].tolist()
        ev['hand_min_z_above_table'] = io.hand_min_z(arm) - table_z
        stage = 'close'
        sk._hold(arm, 0, int(d['close_hold_actions']))
        tcp = io.tcp(arm)[:3, 3]
        held = sk._jaw_contact(arm)
        ev.update(fingers_closed=io.fingers(arm).tolist(), jaw_contact=held, tcp_at_close=tcp.tolist(),
                  n_to_close=io.action_count - count0)
        if held is False:
            sk._hold(arm, open_cmd, int(d['open_hold_actions']))
            _linear(ctx, arm, np.array(tcp) - approach_dir * .06, R, open_cmd, vstep, tol=tol)
            sk.home(arm)
            return _done(ctx, FAIL, 'empty_grasp', count0, ev)
        a = np.cross([0., 0., 1.], R[:, 1])
        off = float((np.asarray(c[:2]) - tcp[:2]) @ a[:2])
        ev['in_hand_offset'] = off
        stage = 'lift'
        _linear(ctx, arm, [tcp[0], tcp[1], carry_z], R, 0, vstep, tol=tol)
        if sk._jaw_contact(arm) is False:
            sk.home(arm)
            return _done(ctx, FAIL, 'dropped_after_lift', count0, ev)
        site_xy, support_top = _refresh_site(ctx, arm, site_xy, support_top, table_z)
        rel_z = support_top + in_hand + float(d['release_clearance'])
        carry_z = max(carry_z, support_top + in_hand + float(d['carry_clearance']))
        tx, ty = site_xy[0] - off * a[0], site_xy[1] - off * a[1]
        ev.update(site_used=site_xy, support_used=support_top, release_z=rel_z)
        stage = 'carry'
        _linear(ctx, arm, [tx, ty, carry_z], R, 0, tstep, tol=tol, final_tol=fine, final_max=fmax)
        stage = 'place_descend'
        _linear(ctx, arm, [tx, ty, rel_z], R, 0, vstep, tol=tol, final_tol=fine, final_max=fmax)
        ev['tcp_at_release'] = io.tcp(arm)[:3, 3].tolist()
        ev['n_to_release'] = io.action_count - count0
        stage = 'release'
        sk._hold(arm, open_cmd, int(d['open_hold_actions']))
        _linear(ctx, arm, np.array([tx, ty, rel_z]) - approach_dir * float(d['retreat_height']), R, open_cmd,
                vstep, tol=tol)
        stage = 'home_arm'
        sk._hold(arm, 1, 1)
        sk.home(arm)
    except IKFailure as exc:
        ev.update(stage=stage, ik=str(exc.diagnostics)[:300])
        if stage in ('lift', 'carry', 'place_descend'):
            sk._hold(arm, 1, int(d['open_hold_actions']))
        sk.home(arm)
        return _done(ctx, FAIL, 'ik_failure', count0, ev)
    return _done(ctx, PASS, None, count0, ev)


def _done(ctx, status, cause, count0, ev):
    used = int(ctx.skills.io.action_count) - int(count0)
    ev['actions'] = used
    ctx.log('transfer', status=status, cause=cause, **ev)
    return NodeResult(status, cause, ev, used)


def _home_node(ctx):
    used = 0
    for arm in ctx.skills.io.arms:
        used += ctx.skills._hold(arm, 1, 0)
    for _ in range(2):
        used += ctx.skills.home().actions
    return NodeResult(PASS, None, dict(actions=used), used)


def build_graph(ctx):
    ctx.log('robot_start', tcp={a: ctx.skills.io.tcp(a).round(4).tolist() for a in ctx.skills.io.arms},
            fingers={a: ctx.skills.io.fingers(a).tolist() for a in ctx.skills.io.arms})
    nodes = dict(
        survey=Node('survey', _survey_node, postcondition='three blocks localised from depth; stacking site chosen'),
        stack=Node('stack', _stack_node, requires=('site',),
                   postcondition='one block transfer per visit; PASS when 3 layers observed or nothing feasible'),
        home=Node('home', _home_node, postcondition='both arms back at start joints, grippers open'),
    )
    edges = dict(
        survey={PASS: 'stack', FAIL: 'home', UNKNOWN: 'survey'},
        stack={PASS: 'home', FAIL: 'stack', UNKNOWN: 'stack'},
        home={PASS: DONE, FAIL: DONE, UNKNOWN: DONE},
    )
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 10)),
                 max_transitions=int(ctx.params.get('max_transitions', 30)),
                 description='depth-only block survey -> scripted demo-parameterised transfers -> home')
