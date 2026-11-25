"""build_tower, branch r0B_lean: lean act-observe-retry stacking graph."""
from __future__ import annotations

import numpy as np

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult
from agraph.vendor.robot_io import IKFailure

from .lean import Lean, wrap

TASK_ID = 'build_tower'
CUBE_KINDS = ('cube', 'cube?')


def _L(ctx):
    if 'lean' not in ctx.facts:
        ctx.facts['lean'] = Lean(ctx)
    return ctx.facts['lean']


def _arm_for(xy):
    return 'left' if xy[0] < 0 else 'right'


def _p(ctx, key, default):
    return ctx.params.get('lean', {}).get(key, default)


def _clean(info):
    return {k: v for k, v in info.items() if k not in ('blobs', 'scan')}


def _half_xy(obj):
    c, s = abs(np.cos(obj['yaw'])), abs(np.sin(obj['yaw']))
    return c * obj['length'] / 2 + s * obj['width'] / 2, s * obj['length'] / 2 + c * obj['width'] / 2


def _rect_hit(obj, cx, cy, half_l, half_w, margin):
    hx, hy = _half_xy(obj)
    return abs(obj['center'][0] - cx) < half_l + margin + hx and abs(obj['center'][1] - cy) < half_w + margin + hy


def _reach_count(ctx, cx, cy):
    """Top-down IK checks (no motion) of the tower's key release poses; returns failures list."""
    L = _L(ctx)
    tz = L.table_z
    s0, s1 = float(_p(ctx, 'pillar_offset', 0.13)), float(_p(ctx, 'top_offset', 0.08))
    hp, hb = 0.5 * np.pi, np.pi
    checks = [('pillar_l', ['left'], [cx - s0, cy, tz + 0.025], [0.0, hb]),
              ('pillar_r', ['right'], [cx + s0, cy, tz + 0.025], [0.0, hb]),
              ('board0', ['left', 'right'], [cx, cy, tz + 0.055], [hp, -hp]),
              ('top_l', ['left', 'right'], [cx - s1, cy, tz + 0.085], [0.0, hb]),
              ('top_r', ['right', 'left'], [cx + s1, cy, tz + 0.085], [0.0, hb]),
              ('board7', ['left', 'right'], [cx, cy, tz + 0.115], [hp, -hp]),
              ('plank', ['left', 'right'], [cx, cy, tz + 0.13], [0.0, hp, hb, -hp]),
              ('wedge', ['left', 'right'], [cx, cy, tz + 0.165], [0.0, hp, hb, -hp]),
              ('wedge_above', ['left', 'right'], [cx, cy, tz + 0.19], [0.0, hp, hb, -hp])]
    fails = []
    for name, arms, xyz, yaws in checks:
        if not any(L.reach(a, xyz, yaws) is not None for a in arms):
            fails.append(name)
    return fails


def _choose_layout(ctx, blobs):
    L = _L(ctx)
    boards0 = [b for b in blobs if b['kind'] == 'board0']
    cubes = [b for b in blobs if b['kind'] in CUBE_KINDS]
    if not boards0 or len(cubes) < 2:
        return None
    b0 = max(boards0, key=lambda b: b['length'])
    half_l, half_w = b0['length'] / 2, b0['width'] / 2
    s0 = float(_p(ctx, 'pillar_offset', 0.13))
    left = [c for c in cubes if c['center'][0] < 0]
    right = [c for c in cubes if c['center'][0] >= 0]
    options = [(pl, pr) for pl in (left or cubes) for pr in (right or cubes) if pl is not pr]
    pref_y = float(_p(ctx, 'pref_y', -0.19))
    others_static = [b for b in blobs if b is not b0 and b['kind'] not in CUBE_KINDS + ('unknown', 'cube_part')]
    rows = []
    for pl, pr in options:
        rest = [c for c in cubes if c is not pl and c is not pr]
        for cy in np.arange(float(_p(ctx, 'y_min', -0.22)), float(_p(ctx, 'y_max', -0.08)) + 1e-9, 0.01):
            for cx in (0.0, -0.02, 0.02, -0.04, 0.04, -0.06, 0.06):
                hits = sum(_rect_hit(o, cx, cy, half_l, half_w, 0.015) for o in rest + others_static)
                cost = 10 * hits + abs(cy - pref_y) * 10 + abs(cx) * 5
                rows.append((cost, cx, float(cy), pl, pr, hits))
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])
    best, tried = None, []
    for cost, cx, cy, pl, pr, hits in rows[:int(_p(ctx, 'layout_reach_candidates', 12))]:
        key = (cx, cy)
        if key in [t[0] for t in tried]:
            continue
        fails = _reach_count(ctx, cx, cy)
        tried.append((key, fails))
        if best is None or len(fails) < len(best[-1]):
            best = (cost, cx, cy, pl, pr, hits, fails)
        if not fails:
            break
    cost, cx, cy, pl, pr, hits, fails = best
    stash = _rect_hit(b0, cx, cy, half_l, half_w, 0.01)
    b7 = [b for b in blobs if b['kind'] == 'board7']
    lay = dict(cx=cx, cy=cy, s0=s0, pillar_left=pl, pillar_right=pr, board0=b0, hits=hits, cost=cost,
               board7_xy=b7[0]['center'] if b7 else [0.0, -0.3], board7_top=float(b7[0]['top']) if b7 else None,
               board7_blob=dict(b7[0]) if b7 else None,
               left_target=[cx - s0, cy], right_target=[cx + s0, cy], stash=bool(stash), reach_fail=fails)
    L.log('lean_layout', cx=cx, cy=cy, hits=hits, cost=cost, pl=pl['center'], pr=pr['center'], stash=bool(stash),
          reach=[(list(k), f) for k, f in tried])
    return lay


def _find(blobs, kinds, near=None, exclude_near=(), radius=0.035):
    """Blobs of ``kinds`` sorted by distance to ``near``; blobs within ``radius`` of exclude_near are skipped."""
    rows = [b for b in blobs if b['kind'] in kinds]
    rows = [b for b in rows if all(np.linalg.norm(np.subtract(b['center'], e)) > radius for e in exclude_near)]
    if near is not None:
        rows.sort(key=lambda b: np.linalg.norm(np.subtract(b['center'], near)))
    return rows


def _budget_ok(ctx, need):
    return _L(ctx).remaining() > need + int(_p(ctx, 'home_reserve', 40))


def _synth_cubes(ctx, sc, have, exclude_near=(), radius=0.035):
    L = _L(ctx)
    if not _p(ctx, 'synth_cubes', False) or L.table_z is None:
        return []
    ch = _cube_h(ctx)
    out = []
    for b in ctx.facts.get('init_cubes') or []:
        xy = b['center']
        if _on_tower(ctx, xy) or any(np.linalg.norm(np.subtract(xy, e)) < max(radius, 0.04) for e in exclude_near):
            continue
        if any(np.linalg.norm(np.subtract(xy, c['center'])) < 0.04 for c in have):
            continue
        h = L.height_at(sc, xy, radius=0.012)
        if h is None or not (0.022 < h - L.table_z < 0.065):
            continue
        top = float(h) if abs(h - L.table_z - ch) < 0.008 else float(L.table_z + ch)
        out.append(dict(b, kind='cube', top=top, height=top - L.table_z, synth=True))
    if out:
        L.log('lean_synth_cubes', n=len(out), cands=[[round(v, 3) for v in c['center']] + [round(c['top'], 4)]
                                                      for c in out])
    return out


def _clear_view(ctx, label, sc, blobs, need):
    """r4R_wide: parked grippers shadow the table next to them in the head view (a brick there shows up as a
    truncated 'unknown' blob). When ``need(blobs)`` fails, swing the empty arms outward and re-survey."""
    if need(blobs) or not _p(ctx, 'clear_view', True):
        return sc, blobs
    sc2, blobs2 = _L(ctx).clear_survey(label)
    return sc2, blobs2


def _on_tower(ctx, xy):
    """xy on the tower footprint (long board placed at board0_mid with board0_yaw), with a small margin."""
    mid, yaw = ctx.facts.get('board0_mid'), ctx.facts.get('board0_yaw')
    if mid is None or yaw is None:
        return False
    d = np.subtract(xy, mid)
    a = abs(d[0] * np.cos(yaw) + d[1] * np.sin(yaw))
    b = abs(-d[0] * np.sin(yaw) + d[1] * np.cos(yaw))
    return a < float(_p(ctx, 'tower_half_len', 0.20)) and b < float(_p(ctx, 'tower_half_wid', 0.045))


def _h_ok(ctx, h, expected):
    """md v4: ft7 reads a brick stacked on the long board up to 15 mm high, so the upper tolerance is wider
    (``verify_tol_hi``); a brick standing on end (+22 mm) or on a wrong support (+38 mm) is still rejected."""
    tol = float(_p(ctx, 'verify_tol', 0.012))
    return -tol < h - expected < float(_p(ctx, 'verify_tol_hi', tol))


def _transfer(ctx, label, kinds, pick_near, target_xy, support_z, expect_h, clear_z=None, arm=None,
              yaw_target=None, exclude_near=(), tries=3, exclude_radius=0.035, yaw_options=None,
              accept_kind=None, synth=None, top_cap=None, exclude_tower=False):
    """Pick an object of ``kinds`` (nearest to pick_near), place it at target_xy on support_z and verify
    in a fresh survey that the surface at target_xy rose to support_z + expect_h. Returns (ok, info).
    md: model depth reads a board stacked on an identical board 2-3 cm low and breaks it into partial blobs, and
    reads the thin plank ~1.5 cm low, so with ``accept_kind`` a failed height check is still accepted when the
    object left its pick spot and either a blob of accept_kind covers target_xy or no blob of ``kinds`` is seen
    anywhere else. ``synth`` (a blob dict) replaces the first attempt's observed object (known stash pose).
    ``top_cap`` = (xy, top): a candidate within 4 cm of xy has its top capped at ``top`` (md v3: the lone board7 left
    behind after the stash re-pick reads ~2 cm high, so the grasp closed above it). ``exclude_tower``: blobs on the
    tower footprint are never candidates nor 'seen elsewhere' (md v5: model depth splits the tower into fragments that
    classify as plank/wedge; a plank retry lifted a board out of the tower)."""
    L = _L(ctx)
    info = dict(label=label, attempts=[])
    bad_arms = set()
    for attempt in range(tries):
        if not _budget_ok(ctx, 70):
            info['cause'] = 'budget'
            return False, info
        sc, blobs = L.survey(f'{label}_pick{attempt}')
        cands = _find(blobs, kinds, near=pick_near, exclude_near=exclude_near, radius=exclude_radius)
        if exclude_tower:
            cands = [b for b in cands if not _on_tower(ctx, b['center'])]
        if synth is not None and attempt == 0:
            cands = [dict(synth)] + cands
        if not cands and 'cube' in kinds and _p(ctx, 'synth_cubes', False):
            cands = (_find(blobs, ('cube_part',), near=pick_near, exclude_near=exclude_near, radius=exclude_radius)
                     or sorted(_synth_cubes(ctx, sc, [], exclude_near, exclude_radius),
                               key=lambda b: np.linalg.norm(np.subtract(b['center'], pick_near))))
            if exclude_tower:
                cands = [b for b in cands if not _on_tower(ctx, b['center'])]
        if not cands:
            sc, blobs = _clear_view(ctx, f'{label}_pick{attempt}', sc, blobs, lambda bl: False)
            cands = _find(blobs, kinds, near=pick_near, exclude_near=exclude_near, radius=exclude_radius)
            if exclude_tower:
                cands = [b for b in cands if not _on_tower(ctx, b['center'])]
            if not cands and 'cube' in kinds:
                cands = _find(blobs, ('cube_part',), near=pick_near, exclude_near=exclude_near, radius=exclude_radius)
        if not cands:
            info['cause'] = 'not_found'
            info['attempts'].append(dict(stage='find', kinds=list(kinds)))
            return False, info
        obj = cands[0]
        if top_cap is not None and np.linalg.norm(np.subtract(obj['center'], top_cap[0])) < 0.04 \
                and obj['top'] > top_cap[1]:
            info.setdefault('top_capped', []).append([round(obj['top'], 4), round(top_cap[1], 4)])
            obj = dict(obj, top=float(top_cap[1]), height=float(top_cap[1] - L.table_z))
        if synth is not None and attempt == 0:
            info['synth'] = [round(v, 4) for v in obj['center']] + [round(obj['top'], 4)]
        kind = obj['kind'] if obj['kind'] in ('board0', 'board7', 'plank', 'wedge') else 'cube'
        use = arm or _arm_for(obj['center'])
        if arm is None:
            closing = (obj['yaw'] if yaw_target is None else yaw_target) + (0.0 if kind == 'wedge' else np.pi / 2)
            yaws = [closing + o for o in (yaw_options or (0.0, np.pi))]
            z_est = support_z + expect_h
            order = [use, 'right' if use == 'left' else 'left']
            if abs(obj['center'][0]) < 0.1:
                order.sort(key=lambda a: abs(target_xy[0] - (-0.3 if a == 'left' else 0.3)))
            order.sort(key=lambda a: a in bad_arms)
            for a in order:
                if (L.reach(a, [target_xy[0], target_xy[1], z_est], yaws) is not None
                        and L.reach(a, [target_xy[0], target_xy[1], z_est + 0.03], yaws) is not None):
                    use = a
                    break
        try:
            r = L.pick(use, obj, kind, sc=sc)
        except IKFailure as exc:
            r = dict(ok=False, cause='ik_exc', diag=str(exc)[:200])
        if not r['ok'] and str(r.get('cause', '')).startswith('ik'):
            other = 'right' if use == 'left' else 'left'
            L.go_home([use])
            try:
                r = L.pick(other, obj, kind, sc=sc)
                use = other
            except IKFailure as exc:
                r = dict(ok=False, cause='ik_exc', diag=str(exc)[:200])
        info['attempts'].append(dict(stage='pick', arm=use, obj=obj['center'], kind=obj['kind'], **{
            k: v for k, v in r.items() if k in ('ok', 'cause', 'ratio', 'ratio_lift', 'tilt', 'actions')}))
        if not r['ok']:
            L.go_home([use])
            pick_near = obj['center']
            continue
        yaw_delta = 0.0
        if yaw_target is not None:
            d = wrap(yaw_target - obj['yaw'])
            yaw_delta = float((d + np.pi / 2) % np.pi - np.pi / 2)
        try:
            pr = L.place(use, target_xy, support_z, yaw_delta=yaw_delta, clear_z=clear_z, yaw_options=yaw_options)
        except IKFailure as exc:
            pr = dict(ok=False, cause='ik_exc', diag=str(exc)[:200])
        info['attempts'].append(dict(stage='place', arm=use, **{k: v for k, v in pr.items()
                                                                 if k in ('ok', 'cause', 'err', 'actions', 'fails')}))
        if not pr['ok']:
            bad_arms.add(use)
            try:
                L.place(use, obj['center'], L.table_z)
            except Exception:
                L.open(use)
            L.held.pop(use, None)
            L.go_home([use])
            continue
        L.go_home([use])
        sc2, blobs2 = L.survey(f'{label}_verify{attempt}')
        h = L.height_at(sc2, target_xy, radius=0.015)
        ok = h is not None and _h_ok(ctx, h, support_z + expect_h)
        by_kind = False
        if not ok and accept_kind is not None:
            hit = [b for b in blobs2 if b['kind'] == accept_kind
                   and np.linalg.norm(np.subtract(b['center'], target_xy)) < 0.05]
            left = [b for b in blobs2 if b['kind'] in kinds
                    and np.linalg.norm(np.subtract(b['center'], obj['center'])) < 0.05]
            elsewhere = [b for b in blobs2 if b['kind'] in kinds
                         and np.linalg.norm(np.subtract(b['center'], target_xy)) > 0.06
                         and not (exclude_tower and _on_tower(ctx, b['center']))]
            by_kind = ok = (not left and np.linalg.norm(np.subtract(obj['center'], target_xy)) > 0.06
                            and (bool(hit) or not elsewhere))
        info['attempts'].append(dict(stage='verify', height=h, expected=support_z + expect_h, ok=ok, by_kind=by_kind))
        if ok:
            info['blobs'] = blobs2
            info['scan'] = sc2
            return True, info
        pick_near = target_xy
    info['cause'] = info.get('cause', 'retries_exhausted')
    return False, info


def _pair_transfer(ctx, label, targets, pick_near, support_z, expect_h, yaw_target, clear_z=None, exclude_near=(),
                   prefer_long=False):
    """Both arms at once: left arm carries a cube to targets['left'], right arm to targets['right'].
    One shared survey/verify. Returns (done_sides, info); sides not done fall back to sequential _transfer."""
    L = _L(ctx)
    info = dict(label=label, mode='pair')
    if not _p(ctx, 'parallel_cubes', True) or not _budget_ok(ctx, 220):
        info['cause'] = 'skipped'
        return {}, info
    sc, blobs = L.survey(f'{label}_pair_pick')
    cands = _find(blobs, CUBE_KINDS, exclude_near=exclude_near)
    if len(cands) < 2 and _p(ctx, 'synth_cubes', False):
        cands = _find(blobs, CUBE_KINDS + ('cube_part',), exclude_near=exclude_near)
        cands = cands + _synth_cubes(ctx, sc, cands, exclude_near)
    if len(cands) < 2:
        sc, blobs = _clear_view(ctx, f'{label}_pair_pick', sc, blobs, lambda bl: False)
        cands = _find(blobs, CUBE_KINDS, exclude_near=exclude_near)
        if len(cands) < 2:
            cands = _find(blobs, CUBE_KINDS + ('cube_part',), exclude_near=exclude_near)
    z_est = support_z + expect_h
    closing = yaw_target + np.pi / 2
    yaws = [closing, closing + np.pi]
    reach_ok = {}
    for a in ('left', 'right'):
        t = targets[a]
        reach_ok[a] = (L.reach(a, [t[0], t[1], z_est], yaws) is not None
                       and L.reach(a, [t[0], t[1], z_est + 0.03], yaws) is not None)
    if not all(reach_ok.values()):
        info['cause'] = 'target_reach'
        info['reach'] = reach_ok
        return {}, info
    dist = lambda b, xy: float(np.linalg.norm(np.subtract(b['center'], xy)))
    opts = sorted(((dist(cl, pick_near['left']) + dist(cr, pick_near['right']), i, j)
                   for i, cl in enumerate(cands) for j, cr in enumerate(cands)
                   if i != j and cl['center'][0] < cr['center'][0] - 0.06), key=lambda r: r[0])
    plans = None
    for _, i, j in opts[:6]:
        pl = L.plan_pick('left', cands[i], 'cube', sc=sc, prefer_long=prefer_long)
        pr = L.plan_pick('right', cands[j], 'cube', sc=sc, prefer_long=prefer_long) if pl is not None else None
        if pl is not None and pr is not None:
            plans = dict(left=pl, right=pr)
            break
    if plans is None:
        info['cause'] = 'no_pair_plan'
        info['n_cands'] = len(cands)
        return {}, info
    picks = L.exec_picks(plans)
    info['picks'] = {a: {k: v for k, v in r.items() if k in ('ok', 'cause', 'ratio', 'ratio_lift', 'tilt', 'actions')}
                     for a, r in picks.items()}
    held = [a for a, r in picks.items() if r['ok']]
    pplans, back = {}, []
    for a in held:
        d = wrap(yaw_target - plans[a]['obj']['yaw'])
        yaw_delta = float((d + np.pi / 2) % np.pi - np.pi / 2)
        pp, fails = L.plan_place(a, targets[a], support_z, yaw_delta=yaw_delta, clear_z=clear_z)
        if pp is None:
            back.append(a)
            info.setdefault('place_fail', {})[a] = fails[:4]
        else:
            pplans[a] = pp
    if pplans:
        info['places'] = L.exec_places(pplans)
    for a in back:
        try:
            L.place(a, plans[a]['obj']['center'], L.table_z)
        except Exception:
            L.open(a)
        L.held.pop(a, None)
    L.go_home()
    done = {}
    if pplans:
        sc2, blobs2 = L.survey(f'{label}_pair_verify')
        info['verify'] = {}
        for a in pplans:
            h = L.height_at(sc2, targets[a], radius=0.015)
            ok = h is not None and _h_ok(ctx, h, z_est)
            info['verify'][a] = dict(height=h, expected=z_est, ok=ok)
            if ok:
                done[a] = True
    info['tried'] = sorted(pplans)
    L.log('lean_pair', label=label, done=sorted(done), tried=sorted(pplans), held=held)
    return done, info


def _node_survey(ctx):
    L = _L(ctx)
    sc, blobs = L.survey('initial')

    def complete(bl):
        k = [b['kind'] for b in bl]
        return (sum(x in CUBE_KINDS for x in k) >= 4 and all(x in k for x in ('board0', 'board7', 'plank', 'wedge')))
    if not complete(blobs):
        sc2, blobs2 = _clear_view(ctx, 'initial', sc, blobs, complete)
        score = lambda bl: sum(b['kind'] != 'unknown' for b in bl)
        if score(blobs2) >= score(blobs):
            sc, blobs = sc2, blobs2
    ctx.facts['init_cubes'] = [dict(center=list(map(float, b['center'])), yaw=float(b['yaw']),
                                    **{k: b[k] for k in b if k not in ('center', 'yaw')})
                               for b in blobs if b['kind'] in CUBE_KINDS + ('cube_part',)
                               or (b['kind'] == 'unknown' and 0.03 < b['height'] < 0.048
                                   and 0.04 < b['length'] < 0.085 and b['px'] > 400 and min(b['rgb']) > 180)]
    lay = _choose_layout(ctx, blobs)
    kinds = {}
    for b in blobs:
        kinds[b['kind']] = kinds.get(b['kind'], 0) + 1
    if lay is None:
        return NodeResult(FAIL, 'layout_unavailable', dict(kinds=kinds))
    ctx.facts['layout'] = lay
    return NodeResult(PASS, evidence=dict(kinds=kinds, cx=lay['cx'], cy=lay['cy'], hits=lay['hits']))


def _node_stash(ctx):
    """If the tower footprint covers the long board, park the long board on the short board first."""
    lay = ctx.facts['layout']
    if not lay['stash']:
        return NodeResult(PASS, evidence=dict(stash=False))
    L = _L(ctx)
    sc, blobs = L.survey('stash_find')
    sc, blobs = _clear_view(ctx, 'stash_find', sc, blobs, lambda bl: any(b['kind'] == 'board7' for b in bl))
    b7 = [b for b in blobs if b['kind'] == 'board7']
    if not b7:
        return NodeResult(FAIL, 'board7_not_seen')
    b7 = b7[0]
    ok, info = _transfer(ctx, 'stash', ('board0',), lay['board0']['center'], b7['center'], b7['top'],
                         L.thickness('board0'), clear_z=b7['top'] + 0.01, yaw_target=b7['yaw'], tries=2,
                         accept_kind='board0')
    ev = _clean(info)
    if ok:
        ctx.facts['stash_xy'] = b7['center']
        ctx.facts['stash_top'] = float(b7['top'] + L.thickness('board0'))
        ctx.facts['stash_yaw'] = float(b7['yaw'])
        return NodeResult(PASS, evidence=ev)
    return NodeResult(FAIL, 'stash_failed', ev)


def _cube_h(ctx):
    return float(_p(ctx, 'cube_h', 0.038))


def _node_pillars(ctx):
    L = _L(ctx)
    lay = ctx.facts['layout']
    done = ctx.facts.setdefault('pillars_done', {})
    ev = {}
    near = {s: lay[f'pillar_{s}']['center'] for s in ('left', 'right')}
    if not done and not ctx.facts.get('pillars_pair_tried'):
        ctx.facts['pillars_pair_tried'] = True
        tg = {s: lay[f'{s}_target'] for s in ('left', 'right')}
        pd, pinfo = _pair_transfer(ctx, 'pillars', tg, near, L.table_z, _cube_h(ctx), lay['board0']['yaw'] + np.pi / 2)
        ev['pair'] = _clean(pinfo)
        done.update(pd)
        for s in pinfo.get('tried', []):
            if s not in pd:
                near[s] = tg[s]
    for side in ('left', 'right'):
        if side in done:
            continue
        src = dict(center=near[side])
        ok, info = _transfer(ctx, f'pillar_{side}', CUBE_KINDS, src['center'], lay[f'{side}_target'], L.table_z,
                             _cube_h(ctx), arm=None, exclude_near=[lay[f'{o}_target'] for o in done],
                             yaw_target=lay['board0']['yaw'] + np.pi / 2)
        ev[side] = _clean(info)
        if ok:
            done[side] = True
    if len(done) == 2:
        return NodeResult(PASS, evidence=ev)
    return NodeResult(FAIL, 'pillar_not_built', ev)


def _measured_near(ctx, kinds, xy, radius=0.04, label='measure'):
    L = _L(ctx)
    sc, blobs = L.survey(label)
    rows = [b for b in blobs if np.linalg.norm(np.subtract(b['center'], xy)) < radius]
    if kinds:
        rows = [b for b in rows if b['kind'] in kinds] or rows
    rows.sort(key=lambda b: np.linalg.norm(np.subtract(b['center'], xy)))
    return (rows[0] if rows else None), sc, blobs


def _stash_board0(ctx):
    """md: the stashed board0 as placed (board7 centre/yaw, board7 top + board thickness): the head model depth
    of the two stacked boards is a low, broken hump, so the observed blob is not usable for the re-pick."""
    if 'stash_top' not in ctx.facts:
        return None
    lay = ctx.facts['layout']['board0']
    top = ctx.facts['stash_top']
    return dict(center=list(map(float, ctx.facts['stash_xy'])), yaw=ctx.facts['stash_yaw'], top=top,
                height=top - _L(ctx).table_z, length=lay.get('length', 0.36), width=lay.get('width', 0.06),
                kind='board0', rgb=lay.get('rgb', [0, 0, 0]), px=0)


def _node_board0(ctx):
    lay = ctx.facts['layout']
    pl, sc, blobs = _measured_near(ctx, CUBE_KINDS, lay['left_target'], label='pillars_measure')
    pr = [b for b in blobs if np.linalg.norm(np.subtract(b['center'], lay['right_target'])) < 0.04]
    pr = pr[0] if pr else None
    if pl is None or pr is None:
        return NodeResult(FAIL, 'pillars_not_seen', dict(left=pl and pl['center'], right=pr and pr['center']))
    mid = (np.asarray(pl['center']) + np.asarray(pr['center'])) / 2
    d = np.subtract(pr['center'], pl['center'])
    yaw = float(np.arctan2(d[1], d[0]))
    support = float(min(pl['top'], pr['top']))
    b0 = lay['board0']
    ok, info = _transfer(ctx, 'board0', ('board0',), ctx.facts.get('stash_xy', b0['center']), mid.tolist(), support, 0.02,
                         clear_z=support + 0.01, yaw_target=yaw, synth=_stash_board0(ctx))
    ev = _clean(info)
    ev.update(mid=mid.tolist(), support=support)
    if ok:
        ctx.facts['board0_mid'] = mid.tolist()
        ctx.facts['board0_yaw'] = yaw
        return NodeResult(PASS, evidence=ev)
    return NodeResult(FAIL, 'board0_not_placed', ev)


def _node_top_cubes(ctx):
    b0, sc, blobs = _measured_near(ctx, ('board0',), ctx.facts['board0_mid'], radius=0.06, label='board0_measure')
    if b0 is None:
        return NodeResult(FAIL, 'board0_not_seen')
    yaw = ctx.facts['board0_yaw']
    u = np.array([np.cos(yaw), np.sin(yaw)])
    c = np.asarray(b0['center'])
    if np.linalg.norm(c - np.asarray(ctx.facts['board0_mid'])) > float(_p(ctx, 'measure_trust', 0.01)):
        c = np.asarray(ctx.facts['board0_mid'], dtype=float)
    s1 = float(_p(ctx, 'top_offset', 0.08))
    support = float(b0['top'])
    ctx.facts['board0_meas'] = dict(center=c.tolist(), top=support)
    lay = ctx.facts['layout']
    exclude = [lay['left_target'], lay['right_target']]
    done = ctx.facts.setdefault('top_done', {})
    ev = {}
    if not done and not ctx.facts.get('top_pair_tried'):
        ctx.facts['top_pair_tried'] = True
        tg = {'left': (c - s1 * u).tolist(), 'right': (c + s1 * u).tolist()}
        if tg['left'][0] > tg['right'][0]:
            tg = {'left': tg['right'], 'right': tg['left']}
        pd, pinfo = _pair_transfer(ctx, 'top', tg, tg, support, _cube_h(ctx), yaw + np.pi / 2, clear_z=support,
                                   exclude_near=exclude, prefer_long=bool(_p(ctx, 'top_pair_long_grasp', True)))
        ev['pair'] = _clean(pinfo)
        for a in pd:
            s_name = 'left' if np.allclose(tg[a], (c - s1 * u).tolist()) else 'right'
            done[s_name] = tg[a]
    for side, sgn in (('left', -1), ('right', 1)):
        if side in done:
            continue
        tgt = (c + sgn * s1 * u).tolist()
        ok, info = _transfer(ctx, f'top_{side}', CUBE_KINDS, tgt, tgt, support, _cube_h(ctx),
                             clear_z=support, exclude_near=exclude + list(done.values()), yaw_target=yaw + np.pi / 2)
        ev[side] = _clean(info)
        if ok:
            done[side] = tgt
    if len(done) == 2:
        ctx.facts['top_targets'] = done
        return NodeResult(PASS, evidence=ev)
    return NodeResult(FAIL, 'top_cube_not_placed', ev)


def _node_board7(ctx):
    L = _L(ctx)
    tops = ctx.facts['top_targets']
    sc, blobs = L.survey('topcubes_measure')
    hs = [h for h in (L.height_at(sc, tops['left'], 0.012), L.height_at(sc, tops['right'], 0.012)) if h is not None]
    b0 = ctx.facts['board0_meas']
    mid = (np.asarray(tops['left']) + np.asarray(tops['right'])) / 2
    off = mid - np.asarray(b0['center'])
    if np.linalg.norm(off) > 0.025:
        mid = np.asarray(b0['center']) + off * 0.025 / np.linalg.norm(off)
    support = min(hs) if hs else b0['top'] + _cube_h(ctx)
    tower = ctx.facts['board0_meas']['center']
    src = [b for b in _find(blobs, ('board7',), near=ctx.facts['layout']['board7_xy'], exclude_near=[tower], radius=0.06)
           if not _on_tower(ctx, b['center'])]
    if not src:
        _, blobs = _clear_view(ctx, 'board7_find', sc, blobs, lambda bl: False)
        src = [b for b in _find(blobs, ('board7',), near=ctx.facts['layout']['board7_xy'], exclude_near=[tower], radius=0.06)
           if not _on_tower(ctx, b['center'])]
    synth = None
    if not src and ctx.facts['layout'].get('board7_blob') is not None:
        synth = dict(ctx.facts['layout']['board7_blob'])
        src = [synth]
    if not src:
        return NodeResult(FAIL, 'board7_not_seen')
    b7i = ctx.facts['layout'].get('board7_blob')
    if (synth is None and b7i is not None and _p(ctx, 'board7_untruncate', False)
            and src[0]['length'] < b7i['length'] - 0.02
            and np.linalg.norm(np.subtract(src[0]['center'], b7i['center'])) < 0.06):
        L.log('lean_board7_untruncate', seen=[round(v, 4) for v in src[0]['center']] + [round(src[0]['length'], 3)],
              init=[round(v, 4) for v in b7i['center']] + [round(b7i['length'], 3)])
        synth = dict(src[0], center=list(b7i['center']), yaw=b7i['yaw'], length=b7i['length'])
        src = [synth]
    b7_top = ctx.facts['layout'].get('board7_top')
    cap = (ctx.facts['layout']['board7_xy'], b7_top + 0.003) if b7_top is not None else None
    ok, info = _transfer(ctx, 'board7', ('board7',), src[0]['center'], mid.tolist(), support, 0.02,
                         clear_z=support + 0.01, yaw_target=ctx.facts['board0_yaw'], exclude_near=[tower],
                         exclude_radius=0.06, accept_kind='board7', top_cap=cap, synth=synth, exclude_tower=True)
    ev = _clean(info)
    if ok:
        ctx.facts['board7_mid'] = mid.tolist()
        ctx.facts['board7_top'] = support + 0.02
        return NodeResult(PASS, evidence=ev)
    return NodeResult(FAIL, 'board7_not_placed', ev)


def _node_plank(ctx):
    L = _L(ctx)
    b7, sc, blobs = _measured_near(ctx, ('board7',), ctx.facts['board7_mid'], radius=0.06, label='board7_measure')
    c = ctx.facts['board7_mid']
    trust = float(_p(ctx, 'measure_trust', 0.01))
    if b7 and b7['kind'] == 'board7' and np.linalg.norm(np.subtract(b7['center'], c)) < trust:
        c = b7['center']
    top = b7['top'] if b7 else ctx.facts['board7_top']
    if abs(top - ctx.facts['board7_top']) > 0.01:
        top = ctx.facts['board7_top']
    yaw = ctx.facts['board0_yaw']
    if b7 and b7['kind'] == 'board7' and abs(wrap(2 * (b7['yaw'] - yaw))) / 2 < np.radians(5):
        yaw = b7['yaw']
    src = [b for b in blobs if b['kind'] == 'plank' and np.linalg.norm(np.subtract(b['center'], c)) > 0.06
           and not _on_tower(ctx, b['center'])]
    if not src:
        _, blobs = _clear_view(ctx, 'plank_find', sc, blobs, lambda bl: False)
        src = [b for b in blobs if b['kind'] == 'plank' and np.linalg.norm(np.subtract(b['center'], c)) > 0.06
           and not _on_tower(ctx, b['center'])]
    if not src:
        return NodeResult(FAIL, 'plank_not_seen')
    th = L.thickness('plank', src[0]['height'])
    ok, info = _transfer(ctx, 'plank', ('plank',), src[0]['center'], c, top, th, clear_z=top, tries=2,
                         yaw_target=yaw, exclude_near=[c], exclude_radius=0.06, accept_kind='plank', exclude_tower=True)
    ev = _clean(info)
    ev.update(board7=list(map(float, c)), board7_yaw=float(yaw))
    if ok:
        ctx.facts['plank_c'] = list(map(float, c))
        ctx.facts['plank_top'] = top + th
        ctx.facts['plank_yaw'] = float(yaw)
        return NodeResult(PASS, evidence=ev)
    return NodeResult(FAIL, 'plank_not_placed', ev)


def _node_wedge(ctx):
    """Roof prism ridge-up on the plank centre, ridge across the plank's long axis (prism x || plank x)."""
    L = _L(ctx)
    pk, sc, blobs = _measured_near(ctx, ('plank',), ctx.facts['plank_c'], radius=0.04, label='plank_measure')
    c = ctx.facts['plank_c']
    top = ctx.facts['plank_top']
    yaw = ctx.facts['plank_yaw']
    if pk is not None and pk['kind'] == 'plank':
        if np.linalg.norm(np.subtract(pk['center'], c)) < float(_p(ctx, 'measure_trust', 0.01)):
            c = pk['center']
            if abs(wrap(2 * (pk['yaw'] - yaw))) / 2 < np.radians(5):
                yaw = pk['yaw']
        top = max(float(pk['top']), top)
    src = [b for b in blobs if b['kind'] == 'wedge' and np.linalg.norm(np.subtract(b['center'], c)) > 0.05
           and not _on_tower(ctx, b['center'])]
    if not src:
        _, blobs = _clear_view(ctx, 'wedge_find', sc, blobs, lambda bl: False)
        src = [b for b in blobs if b['kind'] == 'wedge' and np.linalg.norm(np.subtract(b['center'], c)) > 0.05
           and not _on_tower(ctx, b['center'])]
    if not src:
        return NodeResult(FAIL, 'wedge_not_seen')
    th = L.thickness('wedge', src[0]['height'])
    ok, info = _transfer(ctx, 'wedge', ('wedge',), src[0]['center'], c, top, th, clear_z=top, tries=2,
                         yaw_target=yaw + np.pi / 2, exclude_near=[c], exclude_radius=0.05, accept_kind='wedge',
                         exclude_tower=True)
    ev = _clean(info)
    ev.update(plank=list(map(float, c)), plank_top=float(top), plank_yaw=float(yaw))
    return NodeResult(PASS if ok else FAIL, None if ok else 'wedge_not_placed', ev)


def _node_home(ctx):
    L = _L(ctx)
    for a in L.arms:
        L.grip(a, 1)
    used = L.go_home()
    L.hold(3)
    L.log('lean_end', ik_calls=L.ik_calls, ik_time=round(L.ik_time, 2), remaining=L.remaining())
    return NodeResult(PASS, evidence=dict(actions=used, ik_calls=L.ik_calls, ik_time=round(L.ik_time, 2)))


def _guarded(fn):
    def run(ctx):
        try:
            return fn(ctx)
        except (KeyError, ValueError, IndexError, TypeError, ZeroDivisionError, IKFailure) as exc:
            import traceback
            _L(ctx).log('lean_node_error', error=repr(exc), tb=traceback.format_exc()[-1500:])
            return NodeResult(FAIL, 'node_error:' + type(exc).__name__, dict(error=repr(exc)[:300]))
    return run


def build_graph(ctx):
    order = ['survey', 'stash', 'pillars', 'board0', 'top_cubes', 'board7', 'plank', 'wedge', 'home']
    runs = dict(survey=_node_survey, stash=_node_stash, pillars=_node_pillars, board0=_node_board0, top_cubes=_node_top_cubes,
                board7=_node_board7, wedge=_node_wedge, plank=_node_plank, home=_node_home)
    nodes = {n: Node(n, _guarded(runs[n]), postcondition=f'{n} stage measured in a fresh head depth survey') for n in order}
    edges = {n: {PASS: order[i + 1], FAIL: 'home', UNKNOWN: 'home'} for i, n in enumerate(order[:-1])}
    edges['home'] = {PASS: DONE, FAIL: DONE, UNKNOWN: DONE}
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 2)),
                 max_transitions=int(ctx.params.get('max_transitions', 20)),
                 description='lean act-observe-retry tower: depth blobs, top-down grasps, measured-support release')
