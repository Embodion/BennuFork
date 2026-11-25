from __future__ import annotations

import numpy as np
from scipy import ndimage

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult

from . import slotcheck as SC
from . import tools_lean as TL
from .motion import IKFailure, Mover, pose

TASK_ID = 'store_tools_in_toolbox'

DEFAULTS = dict(only=None, head_grip=(), head_side_offset=.022, vmax=.14, vmax_fine=.05, vmax_lift=.035, vmax_loaded=.06, settle_tol=.02, max_settle=4,
                close_actions=10, open_actions=5, press=True, press_depth=.006,
                pregrasp_above=.06, hand_table_clearance=.002, max_grasp_width=.060, end_margin=.012,
                head_clearance=.015, narrow_width=.035,
                tilts=[0, 15, 30, 45], travel_above_grasp=.08, release_gap=.008, finger_clear=.004,
                retreat=.06, max_tool_attempts=2, attempt_cost=150, table_z_fallback=.765,
                small_tool_len=.09, max_tool_h=.085, probe_lift=.02, probe_settle=3, max_probe=5, probe_step=.012,
                probe_min_shift=.003, regrasp_hover=.012, level_frac=.5, tilt_frac=.3, heavy_frac=.35,
                light_frac=1.4, hang=False, hang_offset=.045, hang_clear=.035, arc_n=9, arc_settle=2,
                hang_settle=6, touch_press=.004, hang_max_shift=.06,
                travel_low=.045, pregrasp_low=.035,
                surf_win=1, rel_yaw_deg=(0., 3., -3.), rel_shift=(0., .0025, -.0025), rel_pen_deg=.004, rel_pen_shift=.003,
                stray_max=2, stray_cost=300, stray_min_cells=50, stray_adjacent=.03, stray_lift=.07, stray_release=.025,
                stray_drop=(.11, .08, .14), stray_free_r=.05, keep_slot=True, slot_filled=.5, keep_slot_dims=.035,
                stray_top_grip=.02, high_carry=True, high_fracs=(1., .67, .33), descend_step=.025,
                slide=True, slide_gap=.012, slide_clear=.03, slide_align=.7, slide_step=.03, slide_margin=3,
                slide_jump=.6, slide_hand_margin=.004, slide_max_extra=.04, slide_settle=2, over_check=False,
                seat_fix=True, seat_rounds=2, seat_raise=.0155, seat_press_into=.009, seat_peak_band=.003,
                seat_cost=60, seat_raise_cls=dict(longest=.016, slim=.018, medium=.016, compact=.012),
                long_back=.008, clear_hands=True, clear_near=.025,
                clear_moves=((.14, -.04, .03), (.10, -.10, .03), (.0, -.12, .06), (.16, .0, .05)),
                no_probe_cls=('medium',), s_back_cls=dict(slim=.007),
                reseat=True, reseat_lift=.02, reseat_shift=.004, reseat_cost=90, reseat_max_raise=.03,
                fix_place=True, fix_max=2, fix_cost=95, fix_lift=.03, fix_max_raise=.04, fix_max_dyaw_deg=60.,
                fix_margin_cls=dict(compact=.004, medium=.004, longest=.0045, slim=-.003),
                fix_dyaw_deg=10., fix_err=.025, fix_dil=12, fix_ignore=(), fix_yaw_mod_pi=False,
                wrist_box=False, wrist_box_views=((.20, 45.), (.25, 45.), (.18, 30.), (.22, 30.), (.15, 45.), (.25, 30.), (.15, 20.), (.20, 55.)), wrist_box_cover=.8, wrist_cav_above_floor=.012, wrist_refine_t=False, clear_keep_before=False, survey_retries=0, expect_tools=4, blocked_search=False, blocked_z=.004, blocked_step=.008, blocked_lift=.015, wrist_prior_deg=9., wrist_prior_r=.03,
                tape_probe=False, tape_probe_down=.01, tape_probe_more=0., contact_lower=False, contact_down=.015, wrist_seat=False, wrist_seat_margin=.003, wrist_seat_rounds=2, wrist_seat_cost=45,
                open_press=False, open_press_n=2, open_press_thr=.008, open_press_into=.006, open_press_into2=.010, open_press_hold=4, open_press_cost=40, open_press_band=.003,
                air_fix=False, air_rounds=2, air_cost=60, air_hand_r=.012, air_band=.015, air_above_rim=.008, air_near=.04, air_min_cells=40, air_max_t=.03, air_max_deg=12., air_deg_step=1.5, air_w_back=.5, air_max_cost=.006, air_min_gain=.0005, air_min_t=.003, air_min_deg=2.,
                air_view_h=(.20, .28, .36), air_view_tilt=(30., 45., 60.), air_view_shift=(-.06, 0., .06), air_view_az=(-35., 0., 35.), air_min_vis=.5, air_w_vis=1.5, air_view_frac=.8, air_hand_gap=.06, air_ray_plane=False, air_plane_frac=.7, air_hand_cal=False, air_cal_tol=.04, air_cal_min=30, air_cal_max=.25, air_require_cal=False, air_cap_t=None, air_cap_deg=None, air_cls=None, air_rot_only=False,
                fake_filter=False, real_long_len=.12, real_long_w=.026, real_compact_w=.045,
                fix_tilt_cls=dict(compact=7.8, longest=9.), fix_tilt_shift=.004, compact_alt_tol_deg=10.,
                tilt_press=True, tilt_press_into=.003, tilt_press_d=(.018, .010),
                tilt_press_rounds=2, tilt_press_d2=(.024, .018), compact_low_first=True,
                rgb_slots=False, rgb_rim=.047, rgb_width=(.265, .285), rgb_box_off=(.001, .126), rgb_box_tol=.015,
                rgb_slot_tmpl=dict(longest=(-.0611, -.1161), slim=(-.0041, -.1279), medium=(.0853, -.1450),
                                   compact=(.0762, -.0391)), rgb_dyaw=0.,
                api_review=False, api_final=False, api_after=('dropped_in_carry',), api_max_calls=6, api_rounds=2,
                api_margin=.06, api_up=3., api_min_frac=.4, api_ok_err=.012, api_ok_deg=6., api_ok_margin=-.008,
                api_check_seated=True, api_seated_err=.03, tape_relocate=False, reloc_d=(.09, .12, .06), reloc_release=.006,
                f4_cls=(), f4_clear=None, f4_pre_hold=None, f4_vlift=None, f4_vover=None, f4_vdesc=None, f4_sweep=False,
                f4_no_contact=False, f8_probe_cls=(), f8_step=.003, f8_max_regrasp=1, f8_lift=None, f8_tilt_frac=None, f8_need_both=True,
                f8_mode='head', f8_deg=6., f8_margin=.03, f8_step_cls=None, f8_hi_deg_cls=None,
                f6_yaw_search=(), contact_down_cls=None, ty_cls=(), ty_deg=3., ty_margin=.01, ty_max=25., ty_settle=2, ty_apply=True, ty_min_px=300, ty_min_el=2., ty_abs=None,
                tbo=False, tbo_step=.003, tbo_lag=.0015, tbo_up=0., tsy=False, tsy_deg=6., tsy_lift=.012, tsy_down=.004,
                tsy_above=.04, tsy_cost=60, soa=False, soa_r=8, hbo_cls=(),
                rv=False, rv_cls=('longest', 'medium'), rv_z=1.0, rv_rounds=2, rv_cost=45, rv_fix_cost=90,
                rv_max_shift=.008, rv_max_per_tool=1, rv_keep_z=1.0,
                rv_t=False, rv_t_deg=5., rv_t_blind=True, rv_t_cost=60,
                rv_lean_budget=False, rv_fix_min=72, rv_t_min=68, rv_look_min=40,
                rv_z_cls=None, rv_graise_max_cls=None,
                rv_floor=None, rv_by_hint=False, rv_by_off=.1312, rv_feat=None, rv_feat_shx=None, rv_floor_cls=None, rv_pri=None,
                rv_release_z=False, rv_release_up=.001,
                rv_narrow=False, rv_narrow_margin=.006, rv_narrow_down=.024, rv_narrow_cls=('longest', 'medium'),
                rv_win=dict(longest=(-.0015, .0025), medium=(-.002, .0049), slim=(.006, .0125)))


def _f4(p, tool):
    return tool_class(tool) in (p.get('f4_cls') or ())


def _P(ctx):
    p = dict(DEFAULTS)
    p.update(ctx.params.get('lean') or {})
    return p


def _bm_params(ctx):
    p = _P(ctx)
    return {k: p[k] for k in ('cav_above_floor', 'wall_margin', 'rot_penalty_perp') if k in p}


def _hands(ctx):
    try:
        return np.concatenate(ctx.skills.io.hand_collision_world_hulls())
    except Exception as exc:
        ctx.log('lean_hand_exclusion_unavailable', error=repr(exc))
        return None


def _arm_hand_pts(io, arm):
    T = io.link_transforms(arm)
    return np.concatenate([v @ T[n][:3, :3].T + T[n][:3, 3] for n, v, _, _ in io.hand_meshes(arm)])


def _near_hands(ctx, frame, sc, idx=None):
    """Arms whose hand (or its head-camera shadow on the table) touches a tool silhouette: a gripper parked
    at home hides the end of a tool lying next to it, and the truncated silhouette mis-places the grasp
    and the slot match. -> {arm: min distance (m)}"""
    p, io = _P(ctx), ctx.skills.io
    cam = np.asarray(frame['T_world_camera'], float)[:3, 3]
    tz = sc['table_z']
    out = {}
    for arm in io.arms:
        H = _arm_hand_pts(io, arm)
        H = H[H[:, 2] > tz + .003]
        if not len(H):
            continue
        lam = (cam[2] - tz) / np.maximum(cam[2] - H[:, 2], 1e-3)
        S = cam[:2] + (H[:, :2] - cam[:2]) * lam[:, None]
        Q = np.concatenate([H[:, :2], S, .5 * (H[:, :2] + S)])
        from scipy.spatial import cKDTree
        tr = cKDTree(Q)
        for k, t in enumerate(sc['tools']):
            d = float(tr.query(t['xy'], k=1)[0].min())
            if d < p['clear_near']:
                out[arm] = round(min(d, out.get(arm, 1.)), 4)
                if idx is not None:
                    idx.add(k)
    return out


def _substitute_survey(ctx, sc, idx):
    """A tool next to a parked hand that has not moved since the (hand-cleared) survey: its visible cells lie
    inside the survey silhouette -> use the full survey record instead of the truncated one. -> indices left."""
    from scipy import ndimage
    S0 = ctx.facts.get('survey_tools') or []
    left = set()
    for k in sorted(idx):
        t = sc['tools'][k]
        hit = None
        for s in S0:
            M = np.zeros(sc['rel'].shape, bool)
            M[s['rr'], s['cc']] = True
            M = ndimage.binary_dilation(M, iterations=1)
            inside = float(M[t['rr'], t['cc']].mean())
            if inside >= .92:
                hit = s
                break
        if hit is None:
            left.add(k)
        elif hit['n'] >= t['n']:
            sc['tools'][k] = dict(hit)
    return left


def _clear_hands(ctx, arms):
    """Move each listed arm's hand outward/back off the table (IK-checked); -> arms moved."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    moved = []
    for arm in arms:
        out = 1. if io.base_transform(arm)[0, 3] > 0 else -1.
        T0 = io.tcp(arm)
        for dx, dy, dz in p['clear_moves']:
            T = T0.copy()
            T[:3, 3] += [out * dx, dy, dz]
            try:
                mv.ik(arm, T, io.joints(arm))
            except IKFailure:
                continue
            try:
                mv.move_pose(arm, T, 1)
            except IKFailure:
                continue
            moved.append(arm)
            break
    return moved


def _drop_fakes(ctx, sc, stage):
    """md (model depth): the depth smear under/around a parked gripper and along the toolbox wall comes out as
    short thin "tools" (0.04-0.10 m x 0.01-0.04 m) in every scan; they made every verify scan clear both hands
    (~33 actions each) and counted against the per-tool budget. Real tools are long (>= 0.145 m, >= 0.032 m wide)
    or compact and wide (tape, >= 0.055 m); keep those only."""
    p = _P(ctx)
    if not p.get('fake_filter'):
        return sc
    keep, drop = [], []
    for t in sc['tools']:
        L, W = float(t['dims'][0]), float(t['dims'][1])
        real = (L >= p['real_long_len'] and W >= p['real_long_w']) or (W >= p['real_compact_w'] and W >= .7 * L)
        (keep if real else drop).append(t)
    S0 = ctx.facts.get('survey_tools') or []
    if drop and S0:
        def inside(t, s, it=2):
            M = np.zeros(sc['rel'].shape, bool)
            M[s['rr'], s['cc']] = True
            return float(ndimage.binary_dilation(M, iterations=it)[t['rr'], t['cc']].mean())
        placed = ctx.facts.get('placed_idx') or []
        for t in list(drop):
            for j, s in enumerate(S0):
                if j not in placed and inside(t, s) >= .5 and not any(inside(k, s) >= .5 for k in keep):
                    keep.append(dict(s))
                    drop = [d for d in drop if d is not t]
                    ctx.log('lean_fake_subst', stage=stage, dims=np.round(t['dims'], 3).tolist(),
                            survey=np.round(s['dims'], 3).tolist())
                    break
    if drop:
        ctx.log('lean_fake_drop', stage=stage, dims=[np.round(t['dims'], 3).tolist() for t in drop],
                centers=[np.round(t['center'], 3).tolist() for t in drop])
    sc['tools'] = keep
    return sc


def _merge_before(ctx, sc, before, stage):
    p = _P(ctx)

    def inside(t, s_, it=2):
        M = np.zeros(sc['rel'].shape, bool)
        M[s_['rr'], s_['cc']] = True
        return float(ndimage.binary_dilation(M, iterations=it)[t['rr'], t['cc']].mean())
    for s_ in before:
        Ls = float(s_['dims'][0])
        if Ls < p['real_long_len'] or float(s_['dims'][1]) < p['real_long_w']:
            continue
        parts = [t for t in sc['tools'] if inside(t, s_) >= .5]
        if all(float(t['dims'][0]) < .8 * Ls for t in parts):
            sc['tools'] = [t for t in sc['tools'] if not any(t is q for q in parts)] + [dict(s_)]
            ctx.log('lean_merge_before', stage=stage, restored=np.round(s_['dims'], 3).tolist(),
                    parts=[np.round(t['dims'], 3).tolist() for t in parts])


def _scan_params(ctx, frame):
    p = _P(ctx)
    if not p.get('table_z_median'):
        return p
    P = TL.world_points(frame)
    hist = ctx.facts.setdefault('tz_hist', [])
    hist.append(TL.table_height(P, p.get('table_z_fallback', .765)))
    return dict(p, table_z_fixed=float(np.median(hist)))


def _scan(ctx, stage):
    ctx.perception.observe(stage)
    frame = ctx.perception._last
    sc = _drop_fakes(ctx, TL.scan(frame, _hands(ctx), _scan_params(ctx, frame)), stage)
    if _P(ctx)['clear_hands'] and sc['tools'] and ctx.facts.get('mover') is not None:
        idx = set()
        try:
            near = _near_hands(ctx, frame, sc, idx)
            if near and ctx.facts.get('survey_tools') is not None:
                left = _substitute_survey(ctx, sc, idx)
                ctx.log('lean_clear_subst', stage=stage, near=near, near_tools=sorted(idx), left=sorted(left))
                if not left:
                    near = {}
        except Exception as exc:
            near = {}
            ctx.log('lean_clear_hands_error', error=repr(exc)[:200])
        if near:
            try:
                moved = _clear_hands(ctx, sorted(near))
            except Exception as exc:
                moved = []
                ctx.log('lean_clear_hands_error', error=repr(exc)[:200])
                ctx.facts['mover'].home()
            if moved:
                ctx.perception.observe(stage + '_clear')
                frame = ctx.perception._last
                dims0 = [np.round(t['dims'], 3).tolist() for t in sc['tools']]
                before = sc['tools']
                sc = _drop_fakes(ctx, TL.scan(frame, _hands(ctx), _scan_params(ctx, frame)), stage + '_clear')
                if ctx.facts.get('survey_tools') is None and _P(ctx).get('clear_keep_before'):
                    _merge_before(ctx, sc, before, stage)
                ctx.facts['mover'].home(moved)
                ctx.log('lean_clear_hands', stage=stage, near=near, moved=moved, dims_before=dims0,
                        dims_after=[np.round(t['dims'], 3).tolist() for t in sc['tools']])
            else:
                ctx.log('lean_clear_hands', stage=stage, near=near, moved=[])
    sc['frame'] = frame['frame']
    sc['cam'] = np.asarray(frame['T_world_camera'], float)[:3, 3].copy()
    p = _P(ctx)
    if p.get('tape_rgb_u'):
        try:
            sc['yellow'] = TL.yellow_blobs(frame, sc['table_z'] + float(p['tape_rgb_h']))
        except Exception as exc:
            sc['yellow'] = []
            ctx.log('lean_tape_rgb_error', error=repr(exc)[:200])
    box0 = ctx.facts.get('box0')
    if box0 is None and sc['box'] is not None:
        ctx.facts['box0'] = box0 = sc['box']
        ctx.facts['inside0'] = TL.box_maps(sc, _bm_params(ctx))['inside']
    elif box0 is not None and (sc['box'] is None or
                               np.max(np.abs(np.subtract(sc['box']['dims'], box0['dims']))) > .012):
        ctx.log('lean_box_from_survey', stage=stage,
                seen=None if sc['box'] is None else np.round(sc['box']['dims'], 4).tolist())
        sc['box'] = box0
    sc['strays'] = _strays(sc, ctx.facts.get('inside0'), p) if box0 is not None else []
    match, bm = (None, None)
    if sc['box'] is not None and sc['tools']:
        match, bm = TL.match_slots(sc, _bm_params(ctx))
    elif sc['box'] is not None:
        bm = TL.box_maps(sc, _bm_params(ctx))
    sticky = []
    if match is not None:
        prev = ctx.facts.get('assign')
        if prev is None:
            ctx.facts['assign'] = [dict(center=np.asarray(t['center'], float), yaw=t['yaw'], dims=t['dims'], match=m,
                                        hmax=float(t['hmax']),
                                        F=TL.footprint(m, t['xy'], sc['rel'].shape))
                                   for t, m in zip(sc['tools'], match)]
        else:
            used = set()
            for k, t in enumerate(sc['tools']):
                for ai, a in enumerate(prev):
                    dyw = abs((t['yaw'] - a['yaw'] + np.pi / 2) % np.pi - np.pi / 2)
                    if (np.linalg.norm(np.subtract(t['center'], a['center'])) < .015 and dyw < np.radians(8)
                            and abs(t['dims'][0] - a['dims'][0]) < .012):
                        shift = np.subtract(t['center'], a['center'])
                        match[k] = dict(a['match'], C0=a['match']['C0'] + shift, t=a['match']['C1'] - a['match']['C0'] - shift)
                        sticky.append(k)
                        used.add(ai)
                        break
            if p['keep_slot']:
                _rematch_moved(ctx, sc, match, sticky, used, prev, bm)
    sc['match'], sc['bm'] = match, bm
    ctx.log('lean_scan', sticky=sticky, stage=stage,
            strays=[dict(center=np.round(t['center'], 3).tolist(), dims=np.round(t['dims'], 3).tolist(), n=t['n'])
                    for t in sc['strays']], frame=frame['frame'], table_z=round(sc['table_z'], 4),
            box=None if sc['box'] is None else dict(center=np.round(sc['box']['center'], 4).tolist(),
                                                    dims=np.round(sc['box']['dims'], 4).tolist()),
            floor=None if bm is None else round(bm['floor'], 4),
            tools=[dict(center=np.round(t['center'], 4).tolist(), dims=np.round(t['dims'], 4).tolist(),
                        yaw_deg=round(np.degrees(t['yaw']), 1), hmax=round(t['hmax'], 4),
                        dyaw=None if match is None else round(float(np.degrees(match[k]['dyaw'])), 1),
                        t=None if match is None else np.round(match[k]['t'], 4).tolist(),
                        fit=None if match is None else round(match[k]['score'], 3),
                        alt=None if match is None else np.round(match[k]['alt'], 3).tolist())
                   for k, t in enumerate(sc['tools'])])
    return sc


def _rematch_moved(ctx, sc, match, sticky, used, prev, bm):
    """A tool that moved since the survey (dropped, pushed) keeps the slot the survey assigned to its size class: among survey assignments not explained by an unmoved tool and whose target footprint is still empty, take the closest in size, and fit the tool's current silhouette to that footprint."""
    p = _P(ctx)
    rel = sc['rel']
    free = []
    for ai, a in enumerate(prev):
        if ai in used:
            continue
        v = rel[a['F']]
        filled = float(np.mean(np.nan_to_num(v, nan=0.) > bm['floor'] + .008)) if v.size else 1.
        if filled < p['slot_filled']:
            free.append(ai)
    for k, t in enumerate(sc['tools']):
        if k in sticky or not free:
            continue
        cost = [(abs(t['dims'][0] - prev[ai]['dims'][0]) + abs(t['dims'][1] - prev[ai]['dims'][1]), ai) for ai in free]
        c, ai = min(cost)
        if c > p['keep_slot_dims']:
            ctx.log('lean_rematch_none', tool=np.round(t['center'], 3).tolist(), cost=round(c, 4))
            continue
        m = TL.match_to_footprint(sc, t, prev[ai]['F'])
        if m is None:
            continue
        ctx.log('lean_rematch_slot', tool=np.round(t['center'], 3).tolist(), assign=ai, cost=round(c, 4),
                dyaw=round(float(np.degrees(m['dyaw'])), 1), fit=round(m['score'], 3),
                was=round(float(np.degrees(match[k]['dyaw'])), 1))
        match[k] = m
        free.remove(ai)


def _strays(sc, inside0, p):
    """Above-table blobs just outside the survey toolbox footprint that are not separate tools: tools that
    fell onto the rim (their outside part) or lie against the box wall. Pseudo-tool dicts for grasp_section."""
    from scipy import ndimage
    if inside0 is None:
        return []
    relz = np.nan_to_num(sc['rel'], nan=-1)
    m = (relz > .005) & (relz < .085) & ~ndimage.binary_dilation(inside0, iterations=3)
    for t in sc['tools']:
        m[t['rr'], t['cc']] = False
    near = ndimage.binary_dilation(inside0, iterations=int(p['stray_adjacent'] / TL.RES))
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        rr, cc = np.nonzero(lab == i)
        if len(rr) < int(p['stray_min_cells']) or not near[rr, cc].any():
            continue
        xy = np.stack([TL.X0 + (cc + .5) * TL.RES, TL.Y0 + (rr + .5) * TL.RES], 1)
        center, yaw, dims = TL.rect(xy)
        if dims[0] < .03 or dims[0] > .3:
            continue
        out.append(dict(center=center, yaw=yaw, dims=dims, xy=xy, rr=rr, cc=cc, n=len(rr),
                        hts=np.nan_to_num(sc['rel'][rr, cc]), hmax=float(np.nanmax(sc['rel'][rr, cc]))))
    out.sort(key=lambda d: -d['n'])
    return out


def grasp_section(tool, p, s_target=None):
    """Graspable cross-section (width <= max_grasp_width, away from the ends) nearest s_target (axial
    coordinate along the tool's long axis u, from its center), by default the height-weighted (volume)
    centroid. Returns (xy, closing_dir_xy, width, top_rel, long_dir_xy, s, u) or None."""
    u = np.array([np.cos(tool['yaw']), np.sin(tool['yaw'])])
    v = np.array([-u[1], u[0]])
    d = tool['xy'] - tool['center']
    a, b, h = d @ u, d @ v, tool['hts']
    if tool['dims'][0] < p['small_tool_len']:
        return np.asarray(tool['center'], float), v, float(tool['dims'][1]), float(np.quantile(h, .95)), u, 0., u
    w = np.maximum(h, 1e-3)
    ac = float(np.sum(a * w) / np.sum(w))
    s_target0 = s_target
    area_off = (p.get('grasp_area_off_cls') or {}).get(tool_class(tool)) if s_target is None else None
    if area_off is not None:
        hs = float(_heavy_dir(tool) @ u)
        s_target = float(np.mean(a)) + float(area_off) * hs
    ctr_off = (p.get('grasp_center_off_cls') or {}).get(tool_class(tool)) if area_off is not None else None
    if ctr_off is not None:
        s_target = float(ctr_off) * float(_heavy_dir(tool) @ u)
    w_off = (p.get('grasp_world_off_cls') or {}).get(tool_class(tool)) if s_target0 is None else None
    if w_off is not None:
        s_target = float(np.asarray(w_off, float) @ u)
    lo, hi = np.quantile(a, [.01, .99])
    secs = []
    step = float((p.get('grasp_sec_step_cls') or {}).get(tool_class(tool), .005))
    for s in np.arange(lo + p['end_margin'], hi - p['end_margin'] + 1e-9, step):
        m = np.abs(a - s) < .006
        if m.sum() < 4:
            continue
        b0, b1 = np.quantile(b[m], [.02, .98])
        secs.append((s, b0, b1, b1 - b0, float(np.quantile(h[m], .95))))
    if not secs:
        return None
    target = ac if s_target is None else float(s_target)
    back = (p.get('s_back_cls') or {}).get(tool_class(tool)) if s_target is None else None
    if back:
        target = ac - float(back) * np.sign(ac)
    wide = [x[0] for x in secs if x[3] > p['max_grasp_width']]
    best = None
    for s, b0, b1, width, top in secs:
        if width > p['max_grasp_width'] or any(abs(s - x) < p['head_clearance'] for x in wide):
            continue
        cost = abs(s - target)
        if best is None or cost < best[0]:
            best = (cost, s, (b0 + b1) / 2, width, top)
    if best is None:
        return None
    _, s, bmid, width, top = best
    narrow = [(x[0], .5 * (x[1] + x[2])) for x in secs if x[3] <= p['narrow_width']]
    uu, vv = u, v
    if len(narrow) >= 5:
        ss, mm = np.array(narrow).T
        k = float(np.polyfit(ss, mm, 1)[0])
        ang = float(np.arctan(k))
        if abs(ang) < np.radians(15):
            uu = np.cos(ang) * u + np.sin(ang) * v
            vv = np.array([-uu[1], uu[0]])
    return tool['center'] + u * s + v * bmid, vv, float(width), top, uu, float(s), u


def head_section(tool, p):
    """Grip across the dense head of a long tool with the jaw closing ALONG the tool axis u: the center of mass
    then lies in the vertical plane of the closing axis, so gravity exerts no torque about it (the pivot that
    turns side grips into hanging tools). The fingers squeeze the head's two faces normal to u; the grip line
    is offset sideways (head_side_offset) to the side where the head does not extend back along the handle
    (away from a hammer claw), so the handle-side finger clears the handle. Returns the grasp_section tuple
    (xy, closing_dir, width, top_rel, lean_dir, s, u) or None."""
    u = np.array([np.cos(tool['yaw']), np.sin(tool['yaw'])])
    v = np.array([-u[1], u[0]])
    d = tool['xy'] - tool['center']
    a, b, h = d @ u, d @ v, tool['hts']
    lo, hi = np.quantile(a, [.01, .99])
    wide_hi = np.ptp(b[a > hi - .035]) if (a > hi - .035).sum() > 3 else 0.
    wide_lo = np.ptp(b[a < lo + .035]) if (a < lo + .035).sum() > 3 else 0.
    sg = 1. if wide_hi >= wide_lo else -1.
    a = sg * a
    end = float(np.quantile(a, .99))
    off = float(p['head_side_offset'])
    best = None
    for side in (1., -1.):
        band = (side * b > off - .006) & (side * b < off + .006)
        if band.sum() < 6:
            continue
        ab = a[band]
        near = ab[ab > end - .06]
        if len(near) < 4:
            continue
        a0, a1 = float(np.quantile(near, .03)), float(np.quantile(near, .97))
        width = a1 - a0
        if width > p['max_grasp_width'] or width < .01:
            continue
        top = float(np.quantile(h[band][ab > end - .06], .95))
        if best is None or a0 > best[0]:
            best = (a0, a1, width, top, side)
    if best is None:
        return None
    a0, a1, width, top, side = best
    sm = .5 * (a0 + a1)
    xy = tool['center'] + u * (sg * sm) + v * (side * off)
    return xy, u, float(width), top, v, float(sg * sm), u


def hang_target(tool, p):
    """Deliberately off-center grip for pendulum placement: grip hang_offset from the volume centroid toward
    one end, so the other end swings down deterministically. Of the two sides, prefer the one whose grasp
    section is narrow (a thin handle, not spread handles or a head). Returns (s_target, a_low_end)."""
    u = np.array([np.cos(tool['yaw']), np.sin(tool['yaw'])])
    a, h = (tool['xy'] - tool['center']) @ u, np.maximum(tool['hts'], 1e-3)
    ac = float(np.sum(a * h) / np.sum(h))
    lo, hi = np.quantile(a, [.01, .99])
    opts = []
    for sgn, low in ((1., lo), (-1., hi)):
        st = ac + sgn * p['hang_offset']
        sec = grasp_section(tool, p, st)
        if sec is None:
            continue
        width, s_act = sec[2], sec[5]
        if sgn * (s_act - ac) < .02:
            continue
        near_low = abs(low - ac) <= abs((hi if low == lo else lo) - ac)
        opts.append((width > p['narrow_width'], not near_low, width, st, float(low)))
    if not opts:
        return (ac + p['hang_offset'], float(lo)) if ac - lo <= hi - ac else (ac - p['hang_offset'], float(hi))
    opts.sort()
    return opts[0][3], opts[0][4]


def _rot(c_xy, lean_xy, tilt_deg):
    """TCP rotation: approach x down, tilted by tilt_deg toward lean_xy; closing axis y = c_xy."""
    c = np.array([c_xy[0], c_xy[1], 0.])
    lean = np.array([lean_xy[0], lean_xy[1], 0.])
    tr = np.radians(tilt_deg)
    x = np.sin(tr) * lean - np.cos(tr) * np.array([0., 0., 1.])
    return np.column_stack((x, c, np.cross(x, c)))


def _surface_z(sc, xy, w=2):
    r, c = TL.cell(xy)
    hm = sc['hm']
    if not (0 <= r < hm.shape[0] and 0 <= c < hm.shape[1]):
        return None
    win = hm[max(r - w, 0):r + w + 1, max(c - w, 0):c + w + 1]
    win = win[np.isfinite(win)]
    return float(win.max()) if len(win) else None


def _release_lift(ctx, sc, arm, T_place, fingers, win=None):
    """Extra TCP height so no finger/palm point at T_place is below the observed toolbox surface."""
    p = _P(ctx)
    win = int(p['surf_win'] if win is None else win)
    pts = ctx.skills.io.hand_points(arm, T_place, [float(np.mean(fingers))])
    box = sc['box']
    need = 0.
    half = .5 * max(box['dims']) + .01
    for q in pts[::7]:
        if np.max(np.abs(q[:2] - box['center'])) > half:
            continue
        s = _surface_z(sc, q[:2], win)
        if s is not None:
            need = max(need, s + p['finger_clear'] - q[2])
    return float(need)


def _best_release(ctx, sc, arm, base, fingers, compact=False):
    """Release pose near the planned place pose that lets the fingers go lowest: the hand may turn by a few
    degrees about the vertical through the grip and shift a few mm along the closing axis (both well inside
    the slot fit tolerance); each candidate is lifted until no finger point is below the observed surface.
    A high release drops the tool from 2.5-3 cm and it lands on the insert ridges (iteration-9 seat checks).
    Returns (T_release, extra, log)."""
    p = _P(ctx)
    if compact:
        p = dict(p, surf_win=2, rel_yaw_deg=(0.,), rel_shift=(0.,))
    cdir = base[:3, 1]
    cands = []
    for dd in p['rel_yaw_deg']:
        for sh in p['rel_shift']:
            T = base.copy()
            T[:3, :3] = _rz(np.radians(dd)) @ base[:3, :3]
            T[:3, 3] = base[:3, 3] + sh * cdir
            need = _release_lift(ctx, sc, arm, T, fingers, p['surf_win'])
            cost = need + p['rel_pen_deg'] * abs(dd) / 3. + p['rel_pen_shift'] * abs(sh) / .0025
            cands.append((cost, need, dd, sh, T))
    cands.sort(key=lambda c: c[0])
    log = [(round(c[1], 4), c[2], round(c[3] * 1000, 1)) for c in cands[:4]]
    return cands, log


def _rz(th):
    c, s_ = np.cos(th), np.sin(th)
    return np.array([[c, -s_, 0.], [s_, c, 0.], [0., 0., 1.]])


def _heavy_dir(tool):
    """Unit xy direction (survey frame) from the tool center toward its wider end (hammer head)."""
    u = np.array([np.cos(tool['yaw']), np.sin(tool['yaw'])])
    v = np.array([-u[1], u[0]])
    d = tool['xy'] - tool['center']
    a, b = d @ u, d @ v
    hi, lo = a > a.max() - .035, a < a.min() + .035
    w_hi = np.ptp(b[hi]) if hi.sum() > 3 else 0.
    w_lo = np.ptp(b[lo]) if lo.sum() > 3 else 0.
    return u if w_hi >= w_lo else -u


def plan_tool(ctx, sc, k, arms, s_target=None, tilts=None, hang=None, low=False, swap=False):
    """IK-checked waypoints for moving tool k by its matched rigid motion (yaw dyaw about vertical +
    translation). The hand keeps its grasp rotation until transport, where it turns by dyaw."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    if low:
        p = dict(p, travel_above_grasp=p['travel_low'], pregrasp_above=p['pregrasp_low'])
    tool, m = sc['tools'][k], sc['match'][k]
    hang = bool(p['hang']) and tool['dims'][0] >= p['small_tool_len'] if hang is None else hang
    a_low = None
    if hang:
        s_target, a_low = hang_target(tool, p)
    head = s_target is None and not hang and TL_class(tool) in (p.get('head_grip') or ())
    sec = head_section(tool, p) if head else None
    if sec is None:
        head = False
        sec = grasp_section(tool, p, s_target)
    if sec is None:
        return None, dict(cause='no_graspable_section', dims=tool['dims'])
    gxy, cdir, width, top_rel, udir, s_ax, u_ax = sec
    wmax = p['max_grasp_width'] + .002
    if (p.get('tape_cdir_x') and TL_class(tool) == 'compact' and not hang and abs(float(cdir[0])) < .7
            and tool['dims'][0] <= float(p['tape_cdir_x_wmax'])):
        wmax = float(p['tape_cdir_x_wmax'])
        swap = not swap
    if swap:
        if tool['dims'][0] > wmax:
            return None, dict(cause='swap_too_wide', dims=tool['dims'])
        cdir, udir = np.asarray(udir, float), np.asarray(cdir, float)
        width = float(tool['dims'][0])
    corr_u = None
    if p.get('tape_rgb_u') and TL_class(tool) == 'compact' and not hang and m.get('rgb') and sc.get('yellow'):
        c = np.asarray(tool['center'], float)
        dl = [np.linalg.norm(y[0] - c) for y in sc['yellow']]
        j = int(np.argmin(dl))
        if dl[j] < float(p['tape_rgb_r']):
            Y = np.asarray(sc['yellow'][j][0], float)
            u = np.array([-cdir[1], cdir[0]], float)
            u = u / max(np.linalg.norm(u), 1e-9)
            go = np.asarray(p['tape_grip_u'], float)
            co = np.asarray(p['tape_ctr_u'], float)
            dg = float((Y + go - np.asarray(gxy, float)) @ u)
            corr_u = float((c - (Y + co)) @ u)
            if max(abs(dg), abs(corr_u)) < float(p['tape_rgb_max']):
                gxy = np.asarray(gxy, float) + dg * u
                ctx.log('lean_tape_rgb_u', dg=round(dg, 4), corr=round(corr_u, 4), d=round(float(dl[j]), 4),
                        u=np.round(u, 2).tolist(), npx=int(sc['yellow'][j][1]))
            else:
                ctx.log('lean_tape_rgb_u', skip='max', dg=round(dg, 4), corr=round(corr_u, 4))
                corr_u = None
    dest = TL.rigid(m, gxy)
    if corr_u is not None:
        dest = dest + corr_u * u
    if TL_class(tool) == 'longest' and p['long_back']:
        dest = dest - (_rz(m['dyaw'])[:2, :2] @ _heavy_dir(tool)) * float(p['long_back'])
    href = (p.get('handle_ref_cls') or {}).get(TL_class(tool))
    if href is not None and m.get('rgb'):
        c = np.asarray(tool['center'], float)
        corr = np.array([0. if h is None else float(c[i] - gxy[i] - h) for i, h in enumerate(href)])
        corr = np.clip(corr, -float(p.get('handle_ref_max', .025)), float(p.get('handle_ref_max', .025)))
        dest = dest + corr
    Rz = _rz(m['dyaw'])
    tz = sc['table_z']
    dz_slot = sc['bm']['floor']
    rejects = []
    fallback = None
    for arm in arms:
        base = io.base_transform(arm)[:3, 3][:2]
        out = dest - base
        lean = udir if (Rz[:2, :2] @ udir) @ out >= 0 else -udir
        q_now = io.joints(arm)
        for tilt in (tilts or p['tilts']):
            best = None
            for csign in (1., -1.):
                R = _rot(csign * cdir, lean, tilt)
                Rp = Rz @ R
                x = R[:, 0]
                G = pose(R, [gxy[0], gxy[1], tz + top_rel])
                tip = G[2, 3] - io.hand_min_z(arm, G)
                gz = min(tz + tip + p['hand_table_clearance'], tz + top_rel + .03)
                G = pose(R, [gxy[0], gxy[1], gz])
                Pl = pose(Rp, [dest[0], dest[1], gz + dz_slot + p['release_gap']])
                travel = max(gz + p['travel_above_grasp'], Pl[2, 3] + .05)
                cz = max(abs(x[2]), .5)
                W = dict(grasp=G, pre=pose(R, G[:3, 3] - x * p['pregrasp_above'] / cz),
                         probe=pose(R, G[:3, 3] + [0., 0., p['probe_lift']]),
                         lift=pose(R, [G[0, 3], G[1, 3], travel]), over=pose(Rp, [Pl[0, 3], Pl[1, 3], travel]),
                         place=Pl)
                names = ['place', 'grasp', 'over', 'pre', 'lift']
                if hang:
                    r = abs(a_low - s_ax)
                    e_xy = TL.rigid(m, gxy + u_ax * (a_low - s_ax))
                    dvec = dest - e_xy
                    dhat = dvec / max(np.linalg.norm(dvec), 1e-6)
                    box_top = tz + float(sc['box']['hmax'])
                    travel = max(travel, box_top + r + p['hang_clear'], gz + r + .03)
                    arc = []
                    for phi in np.radians(np.linspace(90., 0., int(p['arc_n']) + 1)):
                        xy = e_xy + r * np.cos(phi) * dhat
                        arc.append(pose(Rp, [xy[0], xy[1], Pl[2, 3] + r * np.sin(phi)]))
                    W.update(lift=pose(R, [G[0, 3], G[1, 3], travel]),
                             over=pose(Rp, [e_xy[0], e_xy[1], travel]), arc=arc, e_xy=e_xy, dhat=dhat, r=r)
                    W['arc_mid'] = arc[len(arc) // 2]
                    W['arc_top'] = arc[0]
                    names += ['arc_top', 'arc_mid']
                qs = {}
                n = None
                try:
                    for n in names:
                        qs[n] = mv.ik(arm, W[n], q_now)
                except IKFailure as exc:
                    rejects.append((arm, tilt, int(csign), n, exc.diagnostics.get('reason')))
                    continue
                W['high'] = None
                if p['high_carry'] and not hang and not low and tool['dims'][0] >= p['small_tool_len']:
                    aa = (tool['xy'] - tool['center']) @ u_ax
                    a_lo, a_hi = np.quantile(aa, [.01, .99])
                    max_end = float(max(s_ax - a_lo, a_hi - s_ax))
                    t_hi = tz + float(sc['box']['hmax']) + max_end + p['hang_clear']
                    for fr in p['high_fracs']:
                        th = travel + fr * (t_hi - travel)
                        if th <= travel + .01:
                            break
                        try:
                            Wl = pose(R, [G[0, 3], G[1, 3], th])
                            Wo = pose(Rp, [Pl[0, 3], Pl[1, 3], th])
                            Wm = pose(Rp, [Pl[0, 3], Pl[1, 3], .5 * (th + Pl[2, 3])])
                            mv.ik(arm, Wl, q_now)
                            mv.ik(arm, Wo, q_now)
                            mv.ik(arm, Wm, q_now)
                        except IKFailure:
                            continue
                        W.update(lift=Wl, over=Wo, high=round(float(th - tz), 4), high_want=round(float(t_hi - tz), 4))
                        break
                W['slide'] = None
                if p['slide'] and not hang and not low and tool['dims'][0] >= p['small_tool_len']:
                    W['slide'], sdiag = _plan_slide(ctx, sc, tool, m, arm, R, Rp, gxy, dest, gz, Pl, qs['grasp'], width)
                    if W['slide'] is None:
                        rejects.append((arm, tilt, int(csign), 'slide', sdiag))
                cost = float(np.sum(np.abs(qs['pre'] - q_now))) + float(np.sum(np.abs(qs['place'] - qs['grasp'])))
                if W['slide'] is None and p['slide'] and tool['dims'][0] >= p['small_tool_len']:
                    cost += 100.
                if best is None or cost < best[0]:
                    best = (cost, dict(arm=arm, tilt=tilt, csign=csign, W=W, gz=gz, travel=travel, width=width,
                                       tool=tool, tip=tip, t=np.asarray(m['t'], float), match=m, s=s_ax, u=u_ax,
                                       grasp_xy=np.asarray(gxy, float), dyaw=float(m['dyaw']), hang=hang,
                                       a_low=a_low, low=low, head=head, top_rel=float(top_rel),
                                       z_seat=float(gz + dz_slot)))
            if best is not None:
                want_slide = p['slide'] and not hang and not low and tool['dims'][0] >= p['small_tool_len']
                if not want_slide or best[1]['W'].get('slide') is not None:
                    return best[1], dict(rejects=rejects[-12:])
                if fallback is None:
                    fallback = best[1]
    if fallback is not None:
        if p.get('slide_log'):
            ctx.log('lean_slide_rejects', cls=TL_class(tool), tool=np.round(tool['center'], 3).tolist(),
                    rejects=[list(r[:4]) + [str(r[4])[:80]] for r in rejects if len(r) > 4][-16:])
        return fallback, dict(rejects=rejects[-12:])
    return None, dict(cause='no_ik_plan', rejects=rejects[-12:])


def _slide_path(g0, S, dyaw, n, via=None):
    if via is None:
        return [(g0 + f * (S - g0), f * dyaw) for f in np.linspace(0., 1., n + 1)[1:]]
    l1, l2 = float(np.linalg.norm(via - g0)), float(np.linalg.norm(S - via))
    L = max(l1 + l2, 1e-9)
    out = []
    for f in np.linspace(0., 1., n + 1)[1:]:
        t = f * L
        xy = g0 + (t / max(l1, 1e-9)) * (via - g0) if t <= l1 else via + ((t - l1) / max(l2, 1e-9)) * (S - via)
        out.append((xy, f * dyaw))
    return out


def _plan_slide(ctx, sc, tool, m, arm, R, Rp, gxy, dest, gz, Pl, q_grasp, width):
    """Drag-then-hop transfer for a long tool (no hanging load over a long carry): keep the gripped tool on the
    table and drag it, mostly along the closing axis (the trailing finger pushes it), to a staging spot just
    outside the toolbox wall nearest to it, where the tool already has its slot yaw and lies at the slot
    position shifted straight out through that wall; then lift only enough to clear the rim, move straight
    in over the slot and descend. Returns (slide dict | None, diag)."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    box = sc['box']
    c = np.asarray(box['center'], float)
    bu = np.array([np.cos(box['yaw']), np.sin(box['yaw'])])
    bv = np.array([-bu[1], bu[0]])
    hu, hv = .5 * box['dims'][0], .5 * box['dims'][1]
    rel_t = np.asarray(tool['center'], float) - c
    n, h = max([(bu, hu), (-bu, hu), (bv, hv), (-bv, hv)], key=lambda x: float(rel_t @ x[0]) - x[1])
    cl = Rp[:2, 1] / max(np.linalg.norm(Rp[:2, 1]), 1e-6)
    if abs(float(cl @ n)) < p['slide_align']:
        return None, 'misaligned'
    Fp = TL.rigid(m, tool['xy'])
    s0 = max(0., h + p['slide_gap'] - float(((Fp - c) @ n).min()))
    rim = sc['table_z'] + float(box['hmax'])
    S = None
    for extra in np.arange(0., p['slide_max_extra'] + 1e-9, .005):
        S_try = dest + (s0 + extra) * n
        T = pose(Rp, [S_try[0], S_try[1], gz])
        pts = io.hand_points(arm, T, [.5 * float(width)])
        low = pts[pts[:, 2] < rim + float(p.get('slide_rim_clear', .01))]
        if not len(low):
            S = S_try
            break
        loc = low[:, :2] - c
        outside = (np.abs(loc @ bu) > hu + p['slide_hand_margin']) | (np.abs(loc @ bv) > hv + p['slide_hand_margin'])
        if outside.all():
            S, s0 = S_try, s0 + extra
            break
    if S is None:
        dpen = float(np.max(np.minimum(hu + p['slide_hand_margin'] - np.abs(loc @ bu),
                                       hv + p['slide_hand_margin'] - np.abs(loc @ bv))[~outside]))
        zrel = float(np.min(low[~outside][:, 2]) - rim)
        return None, f'hand_hits_wall_n{int((~outside).sum())}_d{dpen:.3f}_z{zrel:.3f}_s{s0:.3f}'
    relz = np.nan_to_num(sc['rel'], nan=-1.)
    from scipy import ndimage
    occ = (relz > .006) & (relz < p['max_tool_h'])
    own = np.zeros(occ.shape, bool)
    own[tool['rr'], tool['cc']] = True
    occ &= ~ndimage.binary_dilation(own, iterations=4)
    own_m = p.get('slide_own_rect')
    if own_m is not None:
        rr_, cc_ = np.mgrid[0:occ.shape[0], 0:occ.shape[1]]
        dx_ = TL.X0 + (cc_ + .5) * TL.RES - float(tool['center'][0])
        dy_ = TL.Y0 + (rr_ + .5) * TL.RES - float(tool['center'][1])
        uu_ = np.array([np.cos(tool['yaw']), np.sin(tool['yaw'])])
        om_a, om_b = (own_m, own_m) if np.isscalar(own_m) else own_m
        occ &= ~((np.abs(dx_ * uu_[0] + dy_ * uu_[1]) <= .5 * float(tool['dims'][0]) + float(om_a))
                 & (np.abs(-dx_ * uu_[1] + dy_ * uu_[0]) <= .5 * float(tool['dims'][1]) + float(om_b)))
    rob_n = p.get('slide_robot_ex')
    if rob_n:
        occ &= ~ndimage.binary_dilation(relz >= p['max_tool_h'], iterations=int(rob_n))
    soa_n = None
    if p.get('soa'):
        try:
            H = io.hand_points(arm, io.tcp(arm))
            tz = float(sc['table_z'])
            H = H[H[:, 2] > tz + .003]
            if len(H) and sc.get('cam') is not None:
                cam = np.asarray(sc['cam'], float)
                lam = (cam[2] - tz) / np.maximum(cam[2] - H[:, 2], 1e-3)
                S_ = cam[:2] + (H[:, :2] - cam[:2]) * lam[:, None]
                Q = np.concatenate([H[:, :2], S_, .5 * (H[:, :2] + S_)])
                hm = np.zeros(occ.shape, bool)
                r_ = ((Q[:, 1] - TL.Y0) / TL.RES).astype(int)
                c_ = ((Q[:, 0] - TL.X0) / TL.RES).astype(int)
                ok_ = (r_ >= 0) & (r_ < occ.shape[0]) & (c_ >= 0) & (c_ < occ.shape[1])
                hm[r_[ok_], c_[ok_]] = True
                hm = ndimage.binary_dilation(hm, iterations=int(p['soa_r']))
                soa_n = int((occ & hm).sum())
                occ &= ~hm
        except Exception as exc:
            soa_n = repr(exc)[:80]
    occ = ndimage.binary_dilation(occ, iterations=int(p['slide_margin']))
    g0 = np.asarray(gxy, float)
    d = np.asarray(tool['xy'], float) - g0

    def swept(via):
        L = float(np.linalg.norm(S - g0)) if via is None else \
            float(np.linalg.norm(via - g0) + np.linalg.norm(S - via))
        nseg = max(1, int(np.ceil(L / p['slide_step'])))
        for gp, yw in _slide_path(g0, S, float(m['dyaw']), max(nseg, 4 if via is None else 2 * nseg), via):
            cc_, ss_ = np.cos(yw), np.sin(yw)
            pts = gp + d @ np.array([[cc_, -ss_], [ss_, cc_]]).T
            r = ((pts[:, 1] - TL.Y0) / TL.RES).astype(int)
            col = ((pts[:, 0] - TL.X0) / TL.RES).astype(int)
            ok = (r >= 0) & (r < occ.shape[0]) & (col >= 0) & (col < occ.shape[1])
            if not ok.all():
                return 'off_map', L, nseg
            hit = int(occ[r, col].sum())
            if hit > 3:
                hz = np.nanmax(np.where(occ[r, col], relz[r, col], np.nan))
                graze = p.get('slide_graze')
                if graze is not None and hit <= int(graze[0]) and hz < float(graze[1]):
                    continue
                hx = pts[occ[r, col]].mean(0)
                return f'blocked_{hit}_z{hz:.3f}_at{hx[0]:.3f},{hx[1]:.3f}', L, nseg
        return None, L, nseg

    def drag_ik(via, nseg):
        q_prev, drag = q_grasp, []
        for gp, yw in _slide_path(g0, S, float(m['dyaw']), nseg, via):
            T = pose(_rz(yw) @ R, [gp[0], gp[1], gz])
            try:
                q = mv.ik(arm, T, q_prev)
            except IKFailure:
                return None, None, 'drag_ik'
            if float(np.max(np.abs(q - q_prev))) > p['slide_jump']:
                return None, None, 'drag_jump'
            drag.append(T)
            q_prev = q
        return drag, q_prev, 'ok'

    why, dist, nseg = swept(None)
    via = None
    if why is not None:
        if why == 'off_map' or not p.get('slide_via') or \
                (p.get('slide_via_cls') and TL_class(tool) not in p['slide_via_cls']):
            return None, why
        g_s = S - g0
        perp = np.array([-g_s[1], g_s[0]]) / max(np.linalg.norm(g_s), 1e-9)
        cands = sorted(((abs(b), fa, b) for v in p['slide_via'] for b in (v, -v) for fa in (.5, .3, .7)),
                       key=lambda x: (x[0], abs(x[1] - .5)))
        found = None
        for _, fa, b in cands:
            V = g0 + fa * g_s + b * perp
            w2, L2, n2 = swept(V)
            if w2 is not None:
                continue
            dr, qe, w3 = drag_ik(V, 2 * n2)
            if dr is None:
                continue
            found = (V, L2, n2, dr, qe)
            break
        if found is None:
            return None, why + '_novia'
        via, dist, nseg, drag, q_prev = found
    else:
        drag, q_prev, w3 = drag_ik(None, nseg)
        if drag is None:
            return None, w3
    f4 = _f4(p, tool)
    clear = p['f4_clear'] if f4 and p.get('f4_clear') is not None else p['slide_clear']
    zh = gz + float(box['hmax']) + float(clear)
    hop = pose(Rp, [S[0], S[1], zh])
    over = pose(Rp, [dest[0], dest[1], max(zh, Pl[2, 3])])
    try:
        for T in (hop, over):
            q = mv.ik(arm, T, q_prev)
            if float(np.max(np.abs(q - q_prev))) > 1.2:
                return None, 'hop_jump'
            q_prev = q
    except IKFailure:
        return None, 'hop_ik'
    out = dict(drag=drag, hop=hop, over=over, S=S, n=n, s=round(float(s0), 4), dist=round(dist, 4))
    if soa_n is not None:
        out['soa'] = soa_n
    if via is not None:
        out['via'] = np.round(via, 4).tolist()
    if f4 and p.get('f4_sweep'):
        g = float(p['slide_gap'])
        out['rise'] = [pose(Rp, [S[0] - f * g * n[0], S[1] - f * g * n[1], gz + a * (zh - gz)])
                       for f, a in ((.15, .45), (.45, .85), (.75, 1.))]
    return out, 'ok'


def _arm_order(io, a_xy, b_xy):
    def cost(arm):
        base = io.base_transform(arm)[:3, 3][:2]
        return np.linalg.norm(np.subtract(a_xy, base)) + np.linalg.norm(np.subtract(b_xy, base))
    return sorted(io.arms, key=cost)


def _held(ctx, arm):
    return ctx.skills._jaw_contact(arm) is not False


def _jaw_gap(io, arm, v):
    """Inner jaw gap (m) with both fingers at joint value v (same construction as RobotIO.jaw_span)."""
    robot = io.arms[arm]
    axis = io.closing_axis(arm)
    bounds = []
    for _, vertices, J, motion_axis in io.hand_meshes(arm):
        if np.linalg.norm(motion_axis) == 0:
            continue
        pts = vertices @ J[:3, :3].T + J[:3, 3] + J[:3, :3] @ (motion_axis * v)
        pr = pts @ axis
        bounds.append((pr.min(), pr.max()))
    bounds.sort()
    return float(bounds[-1][0] - bounds[0][1])


def _width_fingers(io, arm, width):
    lo, hi = float(io.finger_stop(arm)), float(max(io.arms[arm].gripper_scale))
    g_lo, g_hi = _jaw_gap(io, arm, lo), _jaw_gap(io, arm, hi)
    if not np.isfinite(width) or abs(g_hi - g_lo) < 1e-6:
        return np.array([hi, hi])
    a, b = (lo, hi) if g_hi > g_lo else (hi, lo)
    for _ in range(30):
        m = .5 * (a + b)
        if _jaw_gap(io, arm, m) < width:
            a = m
        else:
            b = m
    v = .5 * (a + b)
    return np.array([v, v])


def _wrist(ctx, arm, stage):
    try:
        ctx.perception.observe_wrist(arm, stage)
    except Exception as exc:
        ctx.log('lean_wrist_unavailable', arm=arm, error=repr(exc)[:200])


def _press(ctx, sc, plan, arm, up):
    """Seat a tool that may rest tilted on a cavity edge: closed gripper pressed onto the expected
    seated top surface at the tool's translated footprint center, then back up."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    tool = plan['tool']
    xy = TL.rigid(plan['match'], tool['center'])
    seated_top = sc['table_z'] + sc['bm']['floor'] + tool['hmax']
    R = up[:3, :3]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [xy[0], xy[1], seated_top + .05]
    low = io.hand_points(arm, T, [float(io.finger_stop(arm))])[:, 2].min()
    T[2, 3] -= (low - (seated_top - p['press_depth']))
    above = T.copy()
    above[2, 3] += .03
    try:
        q_above = mv.ik(arm, above, io.q[arm])
        q_press = mv.ik(arm, T, q_above)
    except IKFailure:
        return 'press_ik_fail'
    mv.joint_move({arm: q_above}, {arm: 0}, vmax=p['vmax'])
    mv.joint_move({arm: q_press}, {arm: 0}, vmax=p['vmax_fine'], max_settle=3)
    err = float(io.tcp(arm)[2, 3] - T[2, 3])
    mv.joint_move({arm: q_above}, {arm: 0}, vmax=p['vmax_fine'], max_settle=0)
    mv.hold(3, {arm: 1})
    return round(err, 4)


def _grip(ctx, arm, W):
    """pre -> grasp -> close. Returns (contact, ev)."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    mv.move_pose(arm, W['pre'], 1)
    mv.line(arm, W['grasp'], 1, pieces=2, vmax=p['vmax_fine'])
    err = np.round(io.tcp(arm)[:3, 3] - W['grasp'][:3, 3], 4).tolist()
    mv.hold(p['close_actions'], {arm: 0})
    return _held(ctx, arm), dict(tcp_err_grasp=err, fingers=np.round(io.fingers(arm), 4).tolist())


def _probe_tilt(ctx, sc, plan, f8=False):
    """Lift probe_lift with the tool gripped and measure, from a fresh head depth frame, how far each end of
    the tool rose. An end that stays on the table is the heavy side (the tool pivots about the closing
    axis toward its center of mass). Returns (verdict, rises): verdict in {'level', 'lo', 'hi', 'unknown'}
    ('lo'/'hi' = the center of mass lies toward smaller/larger axial coordinate than the grasp)."""
    p = _P(ctx)
    ctx.perception.observe('probe')
    frame = ctx.perception._last
    sc2 = TL.scan(frame, _hands(ctx), _scan_params(ctx, frame))
    d = float(p['f8_lift'] if f8 and p.get('f8_lift') else p['probe_lift'])
    tilt_frac = float(p['f8_tilt_frac'] if f8 and p.get('f8_tilt_frac') is not None else p['tilt_frac'])
    tool = plan['tool']
    r_lo, r_hi = TL.lift_rise(tool, sc2['rel'], plan['s'], plan['u'], d)
    rises = (None if r_lo is None else round(r_lo, 4), None if r_hi is None else round(r_hi, 4), frame['frame'])
    if r_lo is not None and r_hi is not None:
        if max(r_lo, r_hi) < p['heavy_frac'] * d:
            return 'unknown', rises
        if abs(r_lo - r_hi) > tilt_frac * d:
            return ('lo' if r_lo < r_hi else 'hi'), rises
        return 'level', rises
    one = r_lo if r_lo is not None else r_hi
    if one is None or (f8 and p.get('f8_need_both')):
        return 'unknown', rises
    side = 'lo' if r_lo is not None else 'hi'
    other = 'hi' if side == 'lo' else 'lo'
    if one < p['heavy_frac'] * d:
        return side, rises
    if one > p['light_frac'] * d:
        return other, rises
    return 'level', rises


def _f8_proj(f, X):
    """Pixels (u, v) and depth of world points X in recorded frame f (own K / USD camera pose)."""
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    Y = (np.asarray(X, float) - T[:3, 3]) @ T[:3, :3]
    d = -Y[:, 2]
    return np.stack([K[0, 2] + K[0, 0] * Y[:, 0] / np.maximum(d, 1e-6),
                     K[1, 2] - K[1, 1] * Y[:, 1] / np.maximum(d, 1e-6)], 1), d


def _f8_finger_mask(ctx, plan, f, T):
    """Pixels of the gripping hand (each hand mesh's projected convex hull at the tool-width finger opening, dilated)
    in the arm's own wrist frame f; None when unavailable or implausible (> half the image)."""
    try:
        from PIL import Image, ImageDraw
        from scipy.spatial import ConvexHull
        io = ctx.skills.io
        arm = plan['arm']
        v = float(_width_fingers(io, arm, plan['width'])[0])
        robot = io.arms[arm]
        h, w = f['rgb'].shape[:2]
        img = Image.new('L', (w, h), 0)
        dr = ImageDraw.Draw(img)
        for _, vertices, J, axis in io.hand_meshes(arm):
            loc = vertices @ J[:3, :3].T + J[:3, 3] + J[:3, :3] @ (axis * v)
            loc[:, 0] -= float(robot.gripper_bias)
            uv, d = _f8_proj(f, loc @ T[:3, :3].T + T[:3, 3])
            uv = uv[d > .005]
            if len(uv) < 3:
                continue
            uv = np.clip(uv, -2 * w, 3 * w)
            hull = ConvexHull(uv)
            dr.polygon([tuple(map(float, uv[i])) for i in hull.vertices], fill=1)
        m = ndimage.binary_dilation(np.asarray(img, bool), iterations=4)
        return None if m.mean() > .5 else m
    except Exception:
        return None


def _f8_wrist_tilt(ctx, sc, plan, fA, fB, TA, TB):
    p = _P(ctx)
    tool = plan['tool']
    X = np.c_[tool['xy'], sc['table_z'] + np.maximum(np.asarray(tool['hts'], float), .003)]
    uvA, dA = _f8_proj(fA, X)
    h, w = fA['rgb'].shape[:2]
    vis = (dA > .02) & (uvA[:, 0] >= 0) & (uvA[:, 0] < w) & (uvA[:, 1] >= 0) & (uvA[:, 1] < h)
    vis &= np.abs((tool['xy'] - np.asarray(tool['center'], float)) @ np.asarray(plan['u'], float) - plan['s']) > .025
    info = dict(n_vis=int(vis.sum()))
    if vis.sum() < 10:
        return 'unknown', dict(info, why='not_in_view')
    x0, y0 = np.maximum(uvA[vis].min(0) - 12, 0)
    x1, y1 = np.minimum(uvA[vis].max(0) + 12, [w - 1, h - 1])
    box = [float(x0), float(y0), float(x1), float(y1)]
    info['box'] = np.round(box, 1).tolist()
    try:
        mA, sA, _ = ctx.perception.segmenter.segment(fA['png'], fA['rgb_sha256'], box)
        mB, sB, _ = ctx.perception.segmenter.segment(fB['png'], fB['rgb_sha256'], box)
    except Exception as exc:
        return 'unknown', dict(info, why='sam_error', err=str(exc)[:100])
    info.update(sA=round(float(sA), 3), sB=round(float(sB), 3), nA=int(mA.sum()), nB=int(mB.sum()))
    if min(sA, sB) < .5 or min(mA.sum(), mB.sum()) < 200:
        return 'unknown', dict(info, why='sam_weak')
    fm = _f8_finger_mask(ctx, plan, fA, TA)
    if fm is not None:
        mA, mB = mA & ~fm, mB & ~fm
        info['finger_px'] = int(fm.sum())
    iou = float((mA & mB).sum()) / float(max((mA | mB).sum(), 1))
    info['iou'] = round(iou, 3)
    try:
        from PIL import Image
        Image.fromarray((mA.astype(np.uint8) * 255)).save(fA['directory'] / 'f8_mask.png')
        Image.fromarray((mB.astype(np.uint8) * 255)).save(fB['directory'] / 'f8_mask.png')
    except Exception:
        pass
    if min(mA.sum(), mB.sum()) < 200:
        return 'unknown', dict(info, why='mask_in_fingers')
    vv, uu = np.nonzero(mA[::2, ::2])
    vv, uu = 2 * vv, 2 * uu
    K, T = np.asarray(fA['K'], float), np.asarray(fA['T_world_camera'], float)
    dirs = np.stack([(uu - K[0, 2]) / K[0, 0], -(vv - K[1, 2]) / K[1, 1], -np.ones(len(uu))], 1) @ T[:3, :3].T
    zt = float(sc['table_z'] + np.median(np.asarray(tool['hts'], float)))
    ok = dirs[:, 2] < -1e-3
    tt = (zt - T[2, 3]) / np.where(ok, dirs[:, 2], -1.)
    ok &= (tt > .02) & (tt < .6)
    if ok.sum() < 50:
        return 'unknown', dict(info, why='no_plane')
    Xm = T[:3, 3] + tt[ok, None] * dirs[ok]
    P = TA[:3, 3]
    u = np.asarray(plan['u'], float)
    c = np.array([-u[1], u[0], 0.])
    Kc = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    M = TB @ np.linalg.inv(TA)
    scores = []
    for th in np.arange(-24., 24.1, 1.5):
        a = np.radians(th)
        R = np.eye(3) + np.sin(a) * Kc + (1 - np.cos(a)) * Kc @ Kc
        XB = ((Xm - P) @ R.T + P) @ M[:3, :3].T + M[:3, 3]
        uvB, dB = _f8_proj(fB, XB)
        g = (dB > .02) & (uvB[:, 0] >= 0) & (uvB[:, 0] < w - 1) & (uvB[:, 1] >= 0) & (uvB[:, 1] < h - 1)
        W_ = np.zeros((h, w), bool)
        W_[uvB[g, 1].astype(int), uvB[g, 0].astype(int)] = True
        W_ = ndimage.binary_dilation(W_, iterations=2)
        sc_ = float((W_ & mB).sum()) / float(max((W_ | mB).sum(), 1))
        scores.append((sc_, th))
    s0 = dict((t_, v_) for v_, t_ in scores)[0.]
    sbest, th = max(scores)
    info.update(theta=round(float(th), 1), iou_fit=round(sbest, 3), iou_0=round(s0, 3))
    if abs(th) < float(p['f8_deg']) or sbest - s0 < float(p['f8_margin']):
        return 'level', info
    a = np.radians(th)
    R = np.eye(3) + np.sin(a) * Kc + (1 - np.cos(a)) * Kc @ Kc
    dz = ((Xm - P) @ R.T)[:, 2] - (Xm - P)[:, 2]
    a_ax = (Xm[:, :2] - np.asarray(tool['center'], float)) @ u
    k = float(np.polyfit(a_ax, dz, 1)[0])
    info['dz_slope'] = round(k, 3)
    return ('hi' if k < 0 else 'lo'), info


def _ty_stripe_yaw(f, p):
    """World yaw (deg, mod 180) of the tape's red label stripe in a wrist frame: largest red blob -> ft7 depth sets
    the plane height (median) -> camera rays onto that plane -> xy PCA axis. (None, info) when not seen."""
    a = np.asarray(f['rgb']).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = (r > 110) & (r > 2.2 * g) & (r > 2.0 * b)
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n == 0:
        return None, dict(why='no_stripe')
    sz = ndimage.sum(m, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sz)))
    vv, uu = np.nonzero(m)
    if len(uu) < int(p['ty_min_px']):
        return None, dict(why='small', n=int(len(uu)))
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    d = np.asarray(f['depth'], float)[vv, uu]
    ok = np.isfinite(d) & (d > .02) & (d < 1.)
    if ok.sum() < int(p['ty_min_px']) // 2:
        return None, dict(why='depth', n=int(ok.sum()))
    Y = np.stack([(uu - K[0, 2]) / K[0, 0], -(vv - K[1, 2]) / K[1, 1], -np.ones(len(uu))], 1)
    zp = float(np.median((T[:3, 3] + (Y[ok] * d[ok, None]) @ T[:3, :3].T)[:, 2]))
    dirs = Y @ T[:3, :3].T
    t = (zp - T[2, 3]) / np.where(dirs[:, 2] < -1e-3, dirs[:, 2], -1.)
    P = (T[:3, 3] + t[:, None] * dirs)[(t > .02) & (t < 1.)]
    if len(P) < int(p['ty_min_px']) // 2:
        return None, dict(why='plane')
    w, V = np.linalg.eigh(np.cov((P[:, :2] - P[:, :2].mean(0)).T))
    el = float(np.sqrt(w[-1] / max(w[0], 1e-12)))
    info = dict(n=int(len(uu)), el=round(el, 2), z=round(zp, 4))
    if el < float(p['ty_min_el']):
        return None, dict(info, why='round')
    return float(np.degrees(np.arctan2(V[1, -1], V[0, -1]))), info


def _ty_yaw(ctx, sc, plan, fA, fB, TA, TB):
    p = _P(ctx)
    ya, ia = _ty_stripe_yaw(fA, p)
    yb, ib = _ty_stripe_yaw(fB, p)
    info = dict(a=ia, b=ib)
    if yb is None or (ya is None and p.get('ty_abs') is None):
        return None, dict(info, why='stripe')
    Ra, Rb = np.asarray(fA['T_world_camera'], float)[:3, :3], np.asarray(fB['T_world_camera'], float)[:3, :3]
    Rc = Rb @ Ra.T
    hd = float(np.degrees(np.arctan2(Rc[1, 0], Rc[0, 0])))
    info.update(yaw_b=round(yb, 1), hand=round(hd, 1))
    th = None
    if ya is not None:
        th = float((yb - ya - hd + 90.) % 180. - 90.)
        info.update(theta_rel=round(th, 1), yaw_a=round(ya, 1))
    if p.get('ty_abs') is not None:
        th = float((yb - float(p['ty_abs']) + 45.) % 90. - 45.)
    info['theta'] = round(th, 1)
    if abs(th) > float(p['ty_max']):
        return None, dict(info, why='edge')
    if abs(th) < float(p['ty_deg']):
        return 0., info
    return th, info


def _ty_fix(ctx, sc, plan, ty_a, Pl, q_pl, ev):
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    arm = plan['arm']
    rec = ev['ty'] = {}
    try:
        mv.hold(int(p['ty_settle']), {arm: 0})
        TB = io.tcp(arm).copy()
        rec['cnt'] = int(io.action_count)
        fB = ctx.perception._new_frame('ty_b', wrist=arm)
        th, info = _ty_yaw(ctx, sc, plan, ty_a[0], fB, ty_a[1], TB)
    except Exception as exc:
        rec.update(why='error', err=repr(exc)[:160])
        return Pl, q_pl
    rec.update(info)
    if not th or not p.get('ty_apply'):
        return Pl, q_pl
    Rz = _rz(np.radians(-th))
    Tc = TB.copy()
    Tc[:3, :3] = Rz[:3, :3] @ TB[:3, :3]
    Pn = Pl.copy()
    Pn[:2, 3] = Rz[:2, :2] @ (Pl[:2, 3] - TB[:2, 3]) + TB[:2, 3]
    Pn[:3, :3] = Rz[:3, :3] @ Pl[:3, :3]
    try:
        qn = mv.ik(arm, Pn, io.joints(arm))
        mv.ik(arm, Tc, io.joints(arm))
    except IKFailure:
        rec['skip'] = 'ik'
        return Pl, q_pl
    try:
        mv.line(arm, Tc, 0, pieces=1, vmax=p['vmax_fine'])
    except IKFailure:
        rec['skip'] = 'move_ik'
        return Pl, q_pl
    rec['applied'] = round(-th, 1)
    ctx.log('lean_ty', arm=arm, **{k: v for k, v in rec.items() if k != 'box'})
    return Pn, qn


def _pendulum_place(ctx, sc, plan, ev):
    """Carry the hanging tool over the slot end, measure its low end in head depth, align that end with the
    slot spot, touch down and swing the hand along a circle about the end until the tool lies flat.
    Returns the final TCP pose (release pose)."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    arm, W = plan['arm'], plan['W']
    r, e_xy, dhat = W['r'], W['e_xy'], W['dhat']
    Rp = W['place'][:3, :3]
    z0 = W['place'][2, 3]
    mv.move_pose(arm, W['over'], 0, vmax=p['vmax_loaded'])
    mv.hold(p['hang_settle'], {arm: 0})
    ctx.perception.observe('hang')
    frame = ctx.perception._last
    hand = io.tcp(arm)[:3, 3]
    tip, npts = TL.hanging_tip(frame, _hands(ctx), hand, r + .03, sc['table_z'] + float(sc['box']['hmax']) + .005)
    hv = dict(r=round(r, 4), frame=frame['frame'], npts=npts, e_xy=np.round(e_xy, 4).tolist())
    phi0 = np.pi / 2
    corr = np.zeros(2)
    if tip is not None:
        drop = float(hand[2] - tip[2])
        phi0 = float(np.clip(np.arcsin(np.clip(drop / max(r, 1e-3), -1., 1.)), np.radians(25), np.pi / 2))
        want = e_xy - (tip[:2] - hand[:2])
        nominal = e_xy + r * np.cos(phi0) * dhat
        c = want - nominal
        if np.linalg.norm(c) < p['hang_max_shift']:
            corr = c
        hv.update(tip=np.round(tip, 4).tolist(), drop=round(drop, 4), phi0_deg=round(np.degrees(phi0), 1),
                  corr=np.round(corr, 4).tolist())
    ev['hang'] = hv
    ctx.log('lean_hang', **hv)
    phis = np.linspace(phi0, 0., max(2, int(np.ceil(np.degrees(phi0) / (90. / p['arc_n']))) + 1))

    def at(phi, dz=0.):
        xy = e_xy + r * np.cos(phi) * dhat + corr * (phi / phi0)
        return pose(Rp, [xy[0], xy[1], z0 + r * np.sin(phi) + dz])
    try:
        mv.line(arm, at(phis[0], .015), 0, pieces=1, vmax=p['vmax_fine'])
        mv.line(arm, at(phis[0], -p['touch_press']), 0, pieces=1, vmax=p['vmax_fine'])
        for phi in phis[1:]:
            mv.move_pose(arm, at(phi, -p['touch_press'] * np.sin(phi)), 0, vmax=p['vmax_fine'],
                         max_settle=p['arc_settle'])
    except IKFailure as exc:
        hv['arc_ik_fail'] = str(exc.diagnostics.get('reason'))
    return at(0.)


def _smooth_path(ctx, arm, Ts, grip, vmax, max_settle=None):
    """One joint trajectory through IK waypoints (seeded chain) with a single smoothstep time profile over
    the whole path: no stop-and-go between waypoints (each stop jerks a weakly gripped tool)."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    q0 = np.asarray(io.q[arm], float).copy()
    meas = io.joints(arm)
    if np.max(np.abs(meas - q0)) > .05:
        q0 = meas
    qs = [q0]
    for T in Ts:
        q = mv.ik(arm, T, qs[-1])
        if float(np.max(np.abs(q - qs[-1]))) > 2. * p['slide_jump']:
            raise IKFailure(dict(reason='smooth_path_branch_jump', jump=round(float(np.max(np.abs(q - qs[-1]))), 3)))
        qs.append(q)
    seg = np.array([float(np.max(np.abs(qs[i + 1] - qs[i]))) for i in range(len(qs) - 1)])
    L = float(seg.sum())
    io.g[arm] = grip
    if L < 1e-4:
        return 0
    n = max(2, int(np.ceil(1.5 * L / float(vmax))))
    cum = np.concatenate([[0.], np.cumsum(seg)])
    used = 0
    for i in range(1, n + 1):
        f = i / n
        f = f * f * (3. - 2. * f)
        x = f * L
        j = int(min(np.searchsorted(cum, x, side='right') - 1, len(seg) - 1))
        a = 0. if seg[j] < 1e-9 else (x - cum[j]) / seg[j]
        io.q[arm] = qs[j] + (qs[j + 1] - qs[j]) * min(max(a, 0.), 1.)
        mv.step()
        used += 1
    tol = float(p['settle_tol'])
    for _ in range(int(p['max_settle'] if max_settle is None else max_settle)):
        if float(np.max(np.abs(io.joints(arm) - qs[-1]))) < tol:
            break
        mv.step()
        used += 1
    return used


def _slide_carry(ctx, plan, ev):
    """Set the probed tool back on the table, drag it to the staging spot outside the nearest wall, lift it just
    over the rim and move straight in over its slot."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    arm, W = plan['arm'], plan['W']
    sl = W['slide']
    a0 = io.action_count
    mv.line(arm, W['grasp'], 0, pieces=1, vmax=p['vmax_lift'])
    mv.hold(2, {arm: 0})
    _smooth_path(ctx, arm, sl['drag'], 0, p['vmax_fine'], max_settle=2)
    f4 = _f4(p, plan['tool'])
    mv.hold(int(p['f4_pre_hold'] if f4 and p.get('f4_pre_hold') is not None else p['slide_settle']), {arm: 0})
    S = sl['S']
    ev['slide'] = dict(via=sl.get('via'), s=sl['s'], dist=sl['dist'], n=np.round(sl['n'], 3).tolist(),
                       S=np.round(S, 4).tolist(), held_after_drag=_held(ctx, arm),
                       err_drag=np.round(io.tcp(arm)[:3, 3] - sl['drag'][-1][:3, 3], 4).tolist())
    if sl.get('soa') is not None:
        ev['slide']['soa'] = sl['soa']
    if f4 and sl.get('rise'):
        a, b = sl['rise'][-1][:3, 3], sl['over'][:3, 3]
        npc = max(2, int(np.ceil(np.linalg.norm(b - a) / .03)))
        Ts = list(sl['rise'])
        for k2 in range(1, npc + 1):
            T = sl['over'].copy()
            T[:3, 3] = a + (b - a) * k2 / npc
            Ts.append(T)
        try:
            _smooth_path(ctx, arm, Ts, 0, p.get('f4_vover') or p.get('slide_over_vmax') or p['vmax_loaded'])
        except IKFailure:
            ev['slide']['f4'] = 'sweep_ik'
        else:
            mv.hold(int(p.get('slide_over_hold', 2)), {arm: 0})
            ev['held_after_lift'] = _held(ctx, arm)
            ev['slide']['f4'] = 'sweep'
            ev['slide']['actions'] = io.action_count - a0
            return
    _smooth_path(ctx, arm, [sl['hop']], 0, p['f4_vlift'] if f4 and p.get('f4_vlift') else p['vmax_lift'])
    mv.hold(2, {arm: 0})
    ev['held_after_lift'] = _held(ctx, arm)
    _wrist(ctx, arm, 'after_hop')
    if f4:
        ev['slide']['f4'] = 'low'
    if ev['held_after_lift']:
        Ts = []
        a, b = sl['hop'][:3, 3], sl['over'][:3, 3]
        npc = max(2, int(np.ceil(np.linalg.norm(b - a) / .03)))
        for k2 in range(1, npc + 1):
            T = sl['over'].copy()
            T[:3, 3] = a + (b - a) * k2 / npc
            Ts.append(T)
        _smooth_path(ctx, arm, Ts, 0, (p.get('f4_vover') if f4 else None) or p.get('slide_over_vmax') or p['vmax_loaded'])
        mv.hold(int(p.get('slide_over_hold', 2)), {arm: 0})
    ev['slide']['actions'] = io.action_count - a0


def execute(ctx, sc, k, plan):
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    arm = plan['arm']
    a0 = io.action_count
    view_arm = None
    ev = dict(cls=tool_class(plan['tool']), arm=arm, tilt=plan['tilt'], csign=plan['csign'], width=round(plan['width'], 4),
              grasp_xy=np.round(plan['grasp_xy'], 4).tolist(), t=np.round(plan['t'], 4).tolist(),
              dyaw_deg=round(np.degrees(plan['dyaw']), 1), gz=round(plan['gz'], 4), tip=round(plan['tip'], 4))
    contact, e = _grip(ctx, arm, plan['W'])
    ev.update(e, contact=contact)
    if not contact:
        mv.hold(p['open_actions'], {arm: 1})
        mv.move_pose(arm, plan['W']['pre'], 1)
        mv.home([arm])
        ev['actions'] = io.action_count - a0
        return False, 'empty_grasp', ev
    probes = []
    long_tool = plan['tool']['dims'][0] >= p['small_tool_len']
    lo_b, hi_b = None, None
    no_probe = tool_class(plan['tool']) in (p.get('no_probe_cls') or ())
    f8 = tool_class(plan['tool']) in (p.get('f8_probe_cls') or ())
    n_probe = int(p['max_probe'])
    f8_st, f8_sg = None, None
    if f8:
        no_probe, n_probe = False, int(p['f8_max_regrasp']) + 1
    for rnd in range(n_probe if long_tool and not plan['hang'] and not plan.get('head')
                     and not no_probe else 0):
        W = plan['W']
        if f8 and p.get('f8_mode') == 'wrist':
            TA = io.tcp(arm).copy()
            try:
                fA = ctx.perception._new_frame('f8_a', wrist=arm)
            except Exception as exc:
                ctx.log('lean_probe', f8=True, verdict='unknown', rises=dict(why='capture', err=repr(exc)[:160]))
                break
        if f8 and p.get('f8_lift'):
            Wp = W['grasp'].copy()
            Wp[2, 3] += float(p['f8_lift'])
            mv.line(arm, Wp, 0, pieces=1, vmax=p['vmax_lift'])
        else:
            mv.line(arm, W['probe'], 0, pieces=1, vmax=p['vmax_lift'])
        mv.hold(p['probe_settle'], {arm: 0})
        if f8 and p.get('f8_mode') == 'wrist':
            try:
                fB = ctx.perception._new_frame('f8_b', wrist=arm)
                verdict, rises = _f8_wrist_tilt(ctx, sc, plan, fA, fB, TA, io.tcp(arm))
            except Exception as exc:
                verdict, rises = 'unknown', dict(why='error', err=repr(exc)[:160])
        else:
            verdict, rises = _probe_tilt(ctx, sc, plan, f8=f8)
        rec = dict(round=rnd, s=round(plan['s'], 4), verdict=verdict, rises=rises, held=_held(ctx, arm))
        if f8:
            rec.update(f8=True, cnt=int(io.action_count), tool=tool_class(plan['tool']))
        if f8 and verdict == 'hi' and isinstance(rises, dict) and rises.get('theta') is not None:
            hi_deg = (p.get('f8_hi_deg_cls') or {}).get(tool_class(plan['tool']))
            if hi_deg is not None and abs(float(rises['theta'])) < float(hi_deg):
                verdict = rec['verdict'] = 'level'
                rec['hi_benign'] = True
        probes.append(rec)
        ctx.log('lean_probe', **rec)
        if verdict in ('level', 'unknown') or not rec['held']:
            break
        if f8 and rnd >= int(p['f8_max_regrasp']):
            break
        s0 = plan['s']
        if f8:
            sg = 1. if verdict == 'hi' else -1.
            if f8_st is None:
                f8_st = float((p.get('f8_step_cls') or {}).get(tool_class(plan['tool']), p['f8_step']))
            elif f8_sg is not None and sg != f8_sg:
                f8_st *= .5
            f8_sg = sg
            s1 = s0 + sg * f8_st
            rec['step'] = round(sg * f8_st, 4)
        elif verdict == 'hi':
            lo_b = s0
            s1 = .5 * (s0 + hi_b) if hi_b is not None else s0 + p['probe_step']
        else:
            hi_b = s0
            s1 = .5 * (s0 + lo_b) if lo_b is not None else s0 - p['probe_step']
        tilts = [plan['tilt']] + [t for t in p['tilts'] if t != plan['tilt']]
        new, _diag = plan_tool(ctx, sc, k, [arm], s_target=s1, tilts=tilts, low=plan.get('low', False))
        if new is None or abs(new['s'] - s0) < (.4 * f8_st if f8 else p['probe_min_shift']):
            rec['stop'] = 'no_better_section' if new is not None else 'no_plan'
            break
        mv.line(arm, W['grasp'], 0, pieces=1, vmax=p['vmax_lift'])
        mv.hold(p['open_actions'], {arm: 1})
        hover = W['grasp'].copy()
        hover[2, 3] += p['regrasp_hover']
        mv.line(arm, hover, 1, pieces=1, vmax=p['vmax_fine'])
        h2 = new['W']['grasp'].copy()
        h2[2, 3] += p['regrasp_hover']
        mv.line(arm, h2, 1, pieces=1, vmax=p['vmax_fine'])
        mv.line(arm, new['W']['grasp'], 1, pieces=1, vmax=p['vmax_fine'])
        mv.hold(p['close_actions'], {arm: 0})
        plan = new
        if not _held(ctx, arm):
            rec['regrasp_empty'] = True
            mv.hold(p['open_actions'], {arm: 1})
            mv.home([arm])
            ev.update(probes=probes, actions=io.action_count - a0)
            return False, 'empty_regrasp', ev
    ev['probes'] = probes
    ev['s_final'] = round(plan['s'], 4)
    W = plan['W']
    slide = W.get('slide')
    ty_a = None
    if tool_class(plan['tool']) in (p.get('ty_cls') or ()) and not plan['hang']:
        try:
            ty_a = (ctx.perception._new_frame('ty_a', wrist=arm), io.tcp(arm).copy())
        except Exception as exc:
            ev['ty'] = dict(why='capture_a', err=repr(exc)[:120])
    if slide is not None:
        _slide_carry(ctx, plan, ev)
    else:
        mv.line(arm, W['lift'], 0, pieces=1, vmax=p['vmax_lift'], smooth=True)
        mv.hold(2, {arm: 0})
        ev['held_after_lift'] = _held(ctx, arm)
        _wrist(ctx, arm, 'after_lift')
    if not ev['held_after_lift']:
        mv.hold(p['open_actions'], {arm: 1})
        mv.home([arm])
        ev['actions'] = io.action_count - a0
        return False, 'slipped_on_lift', ev
    if plan['hang']:
        Pl = _pendulum_place(ctx, sc, plan, ev)
    else:
        cands, ev['release_cands'] = _best_release(ctx, sc, arm, W['place'], _width_fingers(io, arm, plan['width']),
                                                   compact=plan['tool']['dims'][0] < p['small_tool_len'])
        Pl, q_pl = W['place'], None
        for _cost, extra, dd, sh, T in cands[:4]:
            T = T.copy()
            T[2, 3] += extra
            try:
                q_pl = mv.ik(arm, T, io.joints(arm))
            except IKFailure:
                continue
            Pl = T
            ev.update(release_extra=round(extra, 4), release_dyaw=dd, release_shift=round(sh, 4))
            break
        if q_pl is None:
            ev['release_extra_ik_fail'] = True
        if slide is None:
            mv.move_pose(arm, W['over'], 0, vmax=p['vmax_loaded'], smooth=True)
            mv.hold(2, {arm: 0})
        if p['over_check']:
            ev['held_over'] = _held(ctx, arm)
            if not ev['held_over']:
                _record_place(ctx, sc, plan, Pl, False, store='drop_rec')
                mv.hold(p['open_actions'], {arm: 1})
                mv.home([arm])
                ev['actions'] = io.action_count - a0
                return False, 'dropped_in_carry', ev
        Pl, q_pl, view_arm = _air_fix(ctx, sc, plan, Pl, q_pl, ev)
        if ty_a is not None:
            Pl, q_pl = _ty_fix(ctx, sc, plan, ty_a, Pl, q_pl, ev)
        if slide is not None:
            Ts = []
            z0 = float(io.tcp(arm)[2, 3])
            nd = max(2, int(np.ceil((z0 - Pl[2, 3]) / p['descend_step'])))
            for k2 in range(1, nd + 1):
                T = Pl.copy()
                T[2, 3] = z0 + (Pl[2, 3] - z0) * k2 / nd
                Ts.append(T)
            try:
                _smooth_path(ctx, arm, Ts, 0, (p.get('f4_vdesc') if _f4(p, plan['tool']) else None)
                             or p.get('slide_desc_vmax') or p['vmax_fine'])
            except IKFailure:
                ev['descend_ik_fail'] = True
                if q_pl is not None:
                    mv.joint_move({arm: q_pl}, {arm: 0}, vmax=p['vmax_fine'])
        ev['high'] = W.get('high')
        if slide is not None:
            pass
        elif W.get('high') is not None:
            ev['high_want'] = W.get('high_want')
            _wrist(ctx, arm, 'over_high')
            n = max(2, int(np.ceil((io.tcp(arm)[2, 3] - Pl[2, 3]) / p['descend_step'])))
            try:
                mv.line(arm, Pl, 0, pieces=n, vmax=p['vmax_fine'])
            except IKFailure:
                ev['descend_ik_fail'] = True
                if q_pl is not None:
                    mv.joint_move({arm: q_pl}, {arm: 0}, vmax=p['vmax_fine'])
        elif q_pl is not None:
            mv.joint_move({arm: q_pl}, {arm: 0}, vmax=p['vmax_fine'])
        else:
            mv.line(arm, Pl, 0, pieces=2, vmax=p['vmax_fine'])
    ev['tcp_err_place'] = np.round(io.tcp(arm)[:3, 3] - Pl[:3, 3], 4).tolist()
    if (p.get('blocked_search') and plan['tool']['dims'][0] < p['small_tool_len']
            and ev['tcp_err_place'][2] > p['blocked_z']):
        Pl = _blocked_search(ctx, arm, Pl, ev)
    elif p.get('tape_probe') and plan['tool']['dims'][0] < p['small_tool_len']:
        Pl = _tape_probe(ctx, arm, Pl, ev)
    elif p.get('f4_no_contact') and _f4(p, plan['tool']) and not plan['hang']:
        ev['contact_lower'] = 'f4_skip'
    elif p.get('contact_lower') and plan['tool']['dims'][0] >= p['small_tool_len'] and not plan['hang']:
        Pl0 = Pl
        if ev.get('cls') in (p.get('hbo_cls') or ()):
            down = (p.get('contact_down_cls') or {}).get(ev.get('cls'))
            Pl, rec = _tbo_lower(ctx, arm, Pl, float(p['contact_down'] if down is None else down))
            ev['contact_lower'] = rec if isinstance(rec, dict) else 'ik'
        else:
            Pl = _contact_lower(ctx, arm, Pl, ev)
        if ev.get('cls') in (p.get('pr_cls') or ()):
            Pl = _pivot_replace(ctx, arm, Pl0, Pl, ev)
    ev['held_at_place'] = _held(ctx, arm)
    _record_place(ctx, sc, plan, Pl, ev['held_at_place'])
    mv.hold(p['open_actions'], {arm: 1})
    up = Pl.copy()
    up[2, 3] += p['retreat']
    try:
        mv.move_pose(arm, up, 1)
    except IKFailure:
        ev['retreat_ik_fail'] = True
    if p['press'] and not ev.get('retreat_ik_fail'):
        ev['press'] = _press(ctx, sc, plan, arm, up)
    if p.get('tsy') and tool_class(plan['tool']) == 'compact' and not plan['hang'] and not ev.get('retreat_ik_fail'):
        _tsy_fix(ctx, sc, plan, arm, Pl, ev)
    mv.home([arm] + ([view_arm] if view_arm else []))
    ev['actions'] = io.action_count - a0
    return True, None, ev


def _note_cam(ctx, arm, rec):
    """Fixed URDF 'camera' link -> rendered wrist camera transform (mount_check: positions agree to ~1 mm)."""
    try:
        L = ctx.skills.io.link_transforms(arm)['camera']
        ctx.facts['cam_off'] = np.linalg.inv(L) @ np.asarray(rec['T_world_camera'], float)
        ctx.facts['cam_K'] = np.asarray(rec['K'], float)
    except Exception as exc:
        ctx.log('lean_cam_off_failed', error=repr(exc)[:160])


def _project(ctx, arm, q, X):
    """Pixels (u, v) and depth of world points X for the wrist camera of `arm` at joints q."""
    io = ctx.skills.io
    Tc = io.link_transforms(arm, q=q)['camera'] @ ctx.facts['cam_off']
    K = ctx.facts['cam_K']
    Y = (np.asarray(X, float) - Tc[:3, 3]) @ Tc[:3, :3]
    d = -Y[:, 2]
    u = K[0, 2] + K[0, 0] * Y[:, 0] / np.maximum(d, 1e-6)
    v = K[1, 2] - K[1, 1] * Y[:, 1] / np.maximum(d, 1e-6)
    return u, v, d


def _view_pose(ctx, sc, arm, X, avoid, occl=None):
    """md v15: wrist view of the hovering tool for `arm`: 'stand back + lean out' hand poses around the tool;
    keep the IK-feasible one that puts the expected tool cells X (world, at hover height) nearest the image
    centre, all inside the frame, at 0.15-0.45 m, with the hand >= air_hand_gap from the points `avoid`.
    Falls back to the survey wrist view of that arm when the camera offset is unknown."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    if ctx.facts.get('cam_off') is None:
        wv = ctx.facts.get('wrist_view')
        return (wv[1], None) if wv is not None and wv[0] == arm else (None, None)
    K = ctx.facts['cam_K']
    cx, cy = K[0, 2], K[1, 2]
    P = X.mean(0)
    out0 = P[:2] - io.base_transform(arm)[:3, 3][:2]
    out0 = out0 / max(np.linalg.norm(out0), 1e-6)
    from scipy.spatial import cKDTree
    tree = cKDTree(avoid) if avoid is not None and len(avoid) else None
    best = None
    q0 = mv.home_q[arm]
    for az in p['air_view_az']:
        out = _rz(np.radians(az))[:2, :2] @ out0
        perp = np.array([-out[1], out[0]])
        for h, tilt, sh, c in [(h, t, s_, c_) for h in p['air_view_h'] for t in p['air_view_tilt']
                               for s_ in p['air_view_shift'] for c_ in (perp, -perp)]:
                    xy = P[:2] - (h * np.tan(np.radians(tilt)) + sh) * out
                    T = pose(_rot(c, out, tilt), [xy[0], xy[1], P[2] + h])
                    try:
                        q = mv.ik(arm, T, q0)
                    except IKFailure:
                        continue
                    u, v, d = _project(ctx, arm, q, X)
                    if d.min() < .15 or d.max() > .45:
                        continue
                    e = max(float(np.max(np.abs(u - cx))) / cx, float(np.max(np.abs(v - cy))) / cy)
                    if e > p['air_view_frac']:
                        continue
                    if tree is not None:
                        Lt = io.link_transforms(arm, q=q)
                        H = np.concatenate([vv @ Lt[n][:3, :3].T + Lt[n][:3, 3] for n, vv, _, _ in io.hand_meshes(arm)])
                        if float(tree.query(H, k=1)[0].min()) < p['air_hand_gap']:
                            continue
                    vis = 1.
                    if occl is not None:
                        hu, hv, hd = _project(ctx, arm, q, occl)
                        W8, H8 = int(2 * cx) // 8 + 1, int(2 * cy) // 8 + 1
                        near = np.full((H8, W8), np.inf)
                        okh = (hd > .02) & (hu >= 0) & (hu < 2 * cx) & (hv >= 0) & (hv < 2 * cy)
                        np.minimum.at(near, ((hv[okh] // 8).astype(int), (hu[okh] // 8).astype(int)), hd[okh])
                        near = ndimage.minimum_filter(near, 3)
                        iu = np.clip((u // 8).astype(int), 0, W8 - 1)
                        iv = np.clip((v // 8).astype(int), 0, H8 - 1)
                        vis = float(np.mean(near[iv, iu] > d - .005))
                        if vis < p['air_min_vis']:
                            continue
                    cost = e + float(p['air_w_vis']) * (1. - vis) + .02 * float(np.sum(np.abs(q - q0)))
                    if best is None or cost < best[0]:
                        best = (cost, T, dict(h=h, tilt=tilt, sh=sh, az=az, e=round(e, 3), vis=round(vis, 3),
                                              d=round(float(d.mean()), 3)))
    return (best[1], best[2]) if best is not None else (None, None)


def _air_expected(ctx, plan):
    """Survey silhouette of the held tool carried by the hand's planar motion (grasp -> now), at hover height."""
    io = ctx.skills.io
    Tn = io.tcp(plan['arm'])
    M = Tn[:3, :3] @ plan['W']['grasp'][:3, :3].T
    Rz = _rz(float(np.arctan2(M[1, 0], M[0, 0])))[:2, :2]
    E = (np.asarray(plan['tool']['xy'], float) - plan['grasp_xy']) @ Rz.T + Tn[:2, 3]
    bottom = float(Tn[2, 3] - plan['gz'])
    return E, bottom


def _air_register(O, E, c, p):
    """Rigid 2D motion (dth about c, t) that carries the expected tool cells E onto the observed cells O:
    min mean dist(O -> moved E) (capped 2 cm) + air_w_back * mean dist(moved E -> O) (capped 1 cm; the
    gripper and the view hide parts of the tool). Grid search on the 2.5 mm map."""
    res = TL.RES
    lo = np.minimum(O.min(0), E.min(0)) - .06
    hi = np.maximum(O.max(0), E.max(0)) + .06
    shp = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)

    def raster(X):
        m = np.ones(shp, bool)
        r = np.clip(((X[:, 1] - lo[1]) / res).astype(int), 0, shp[0] - 1)
        q = np.clip(((X[:, 0] - lo[0]) / res).astype(int), 0, shp[1] - 1)
        m[r, q] = False
        return ndimage.distance_transform_edt(m) * res

    DE, DO = raster(E), raster(O)

    def look(D, X):
        r = np.clip(((X[..., 1] - lo[1]) / res).astype(int), 0, shp[0] - 1)
        q = np.clip(((X[..., 0] - lo[0]) / res).astype(int), 0, shp[1] - 1)
        return D[r, q]

    tmax, step = float(p['air_max_t']), res
    g = np.arange(-tmax, tmax + 1e-9, step)
    TT = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    best = None
    for th in np.radians(np.arange(-p['air_max_deg'], p['air_max_deg'] + 1e-9, p['air_deg_step'])):
        R = _rz(th)[:2, :2]
        Ob = (O - c) @ R + c
        Ef = (E - c) @ R.T + c
        cO = np.minimum(look(DE, Ob[None] - (TT @ R)[:, None]), .02).mean(1)
        cE = np.minimum(look(DO, Ef[None] + TT[:, None]), .01).mean(1)
        cost = cO + float(p['air_w_back']) * cE
        k = int(np.argmin(cost))
        if best is None or cost[k] < best[0]:
            best = (float(cost[k]), float(th), TT[k].copy(), float(cO[k]), float(cE[k]))
    k0 = int(np.argmin(np.abs(TT).sum(1)))
    c0O = float(np.minimum(look(DE, O), .02).mean())
    c0E = float(np.minimum(look(DO, E), .01).mean())
    return best, (c0O + float(p['air_w_back']) * c0E, c0O, c0E)


def _air_measure(ctx, sc, plan, va, stage, Et):
    """Other-arm wrist frame of the hovering tool -> (observed cells xy, expected cells xy, centre) or a cause."""
    p, io = _P(ctx), ctx.skills.io
    arm, tool = plan['arm'], plan['tool']
    rec = ctx.perception._new_frame(stage, wrist=va)
    if ctx.facts.get('cam_off') is None:
        _note_cam(ctx, va, rec)
    depth = np.asarray(rec['depth'], float)
    hcal = None
    if p.get('air_hand_cal'):
        Tw, K = np.asarray(rec['T_world_camera'], float), np.asarray(rec['K'], float)
        Hp = _arm_hand_pts(io, arm)
        Y = (Hp - Tw[:3, 3]) @ Tw[:3, :3]
        dk = -Y[:, 2]
        ok = dk > .03
        u = (K[0, 2] + K[0, 0] * Y[ok, 0] / dk[ok]).astype(int)
        v = (K[1, 2] - K[1, 1] * Y[ok, 1] / dk[ok]).astype(int)
        dk = dk[ok]
        h_, w_ = depth.shape
        inb = (u >= 0) & (u < w_) & (v >= 0) & (v < h_)
        u, v, dk = u[inb], v[inb], dk[inb]
        zb = np.full(depth.shape, np.inf)
        np.minimum.at(zb, (v, u), dk)
        front = dk <= zb[v, u] + .002
        do = depth[v[front], u[front]]
        df = dk[front]
        good = np.isfinite(do) & (np.abs(do - df) < p['air_cal_tol'])
        if good.sum() >= int(p['air_cal_min']):
            sc_ = float(np.median(df[good] / do[good]))
            hcal = dict(s=round(sc_, 4), n=int(good.sum()), d=round(float(np.median(df[good] - do[good])), 4))
            if abs(sc_ - 1.) < p['air_cal_max']:
                depth = depth * sc_
        else:
            hcal = dict(n=int(good.sum()))
    fw = dict(depth=depth, K=rec['K'], T_world_camera=rec['T_world_camera'], frame=rec['frame'])
    P = TL.world_points(fw).reshape(-1, 3)
    P = P[np.isfinite(P).all(1)]
    H = _hands(ctx)
    if H is not None and len(H):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(H).query(P, k=1, distance_upper_bound=.05)
        P = P[d > p['air_hand_r']]
    tz = sc['table_z']
    _E, bottom = _air_expected(ctx, plan)
    E = Et
    rim = ctx.facts.get('rim_w') or float(sc['box']['hmax'])
    zlo = tz + max(bottom - p['air_band'], rim + p['air_above_rim'])
    zhi = tz + bottom + float(tool['hmax']) + p['air_band']
    Q = P[(P[:, 2] > zlo) & (P[:, 2] < zhi)]
    if p.get('air_ray_plane') and len(Q):
        C = np.asarray(rec['T_world_camera'], float)[:3, 3]
        zp = tz + bottom + float(p['air_plane_frac']) * float(tool['hmax'])
        dz = Q[:, 2] - C[2]
        ok = dz < -.02
        Q = Q[ok]
        Q = C + (Q - C) * ((zp - C[2]) / dz[ok])[:, None]
    near = np.zeros(len(Q), bool)
    if len(Q):
        from scipy.spatial import cKDTree
        dq, _ = cKDTree(E).query(Q[:, :2], k=1, distance_upper_bound=.06)
        near = dq < p['air_near']
    Q = Q[near]
    if len(Q) < 20:
        return None, dict(cause='few_pts', n=int(len(Q)), band=[round(zlo - tz, 4), round(zhi - tz, 4)])
    cells = np.unique(np.floor(Q[:, :2] / TL.RES).astype(int), axis=0)
    O = (cells + .5) * TL.RES
    if len(O) < int(p['air_min_cells']):
        return None, dict(cause='few_cells', n=int(len(O)))
    return (O, E, E.mean(0)), dict(n=int(len(O)), band=[round(zlo - tz, 4), round(zhi - tz, 4)], hcal=hcal)


def _air_fix(ctx, sc, plan, Pl, q_pl, ev):
    """md v15: in-air correction. The tool hangs in the hand over its slot (after the hop / at the carry
    height). The other arm puts its wrist camera at the toolbox view (wrist ft7 is clean), the tool cells in a
    height band around the expected tool are registered to the planned footprint, and the hand (plus the
    release pose) is moved by the inverse of the measured in-hand error before the descent. Up to air_rounds
    looks; the view arm stays out until the placing arm goes home. -> (Pl, q_pl, view arm | None)"""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    arm = plan['arm']
    others = [a for a in io.arms if a != arm]
    if not p.get('air_fix') or not others or not _held(ctx, arm):
        return Pl, q_pl, None
    if p.get('air_cls') and tool_class(plan['tool']) not in p['air_cls']:
        return Pl, q_pl, None
    if ctx.remaining_actions() < int(p['air_cost']) + 2 * mv.home_cost():
        ev['air'] = 'budget'
        return Pl, q_pl, None
    va = others[0]
    Et = (np.asarray(plan['tool']['xy'], float) - plan['grasp_xy']) @ _rz(plan['dyaw'])[:2, :2].T + plan['W']['place'][:2, 3]
    E, bottom = _air_expected(ctx, plan)
    X = np.c_[E, np.full(len(E), sc['table_z'] + bottom + .5 * float(plan['tool']['hmax']))]
    Hp = _arm_hand_pts(io, arm)
    Tv, vinfo = _view_pose(ctx, sc, va, X, np.r_[Hp, X], occl=Hp)
    if Tv is None and (ctx.facts.get('wrist_view') or (None,))[0] == va:
        Tv, vinfo = ctx.facts['wrist_view'][1], 'survey_view'
    if Tv is None:
        ev['air'] = 'no_view'
        return Pl, q_pl, None
    a0 = io.action_count
    try:
        mv.move_pose(va, Tv, 1)
    except IKFailure:
        ev['air'] = 'view_ik'
        return Pl, q_pl, None
    rounds = []
    for rnd in range(int(p['air_rounds'])):
        try:
            got, info = _air_measure(ctx, sc, plan, va, f'air_{rnd}', Et)
        except Exception as exc:
            rounds.append(dict(err=repr(exc)[:120]))
            break
        rounds.append(info)
        if got is None:
            break
        O, E, c = got
        best, ident = _air_register(O, E, c, p)
        cost, th, t, cO, cE = best
        info.update(cost=round(cost, 4), cO=round(cO, 4), cE=round(cE, 4), ident=round(ident[0], 4),
                    dth=round(float(np.degrees(th)), 1), t=np.round(t, 4).tolist())
        edge = (abs(np.degrees(th)) >= p['air_max_deg'] - 1e-6 or np.max(np.abs(t)) >= p['air_max_t'] - 1e-6)
        if edge or cO > p['air_max_cost'] or ident[0] - cost < p['air_min_gain']:
            info['skip'] = 'edge' if edge else ('cost' if cO > p['air_max_cost'] else 'gain')
            break
        if np.linalg.norm(t) < p['air_min_t'] and abs(np.degrees(th)) < p['air_min_deg']:
            info['skip'] = 'small'
            break
        if p.get('air_require_cal') and not (info.get('hcal') or {}).get('s'):
            info['skip'] = 'no_cal'
            break
        cap = float(p.get('air_cap_t') or 1.)
        if np.linalg.norm(t) > cap:
            t = t * cap / np.linalg.norm(t)
        capd = np.radians(float(p.get('air_cap_deg') or 90.))
        th = float(np.clip(th, -capd, capd))
        if p.get('air_rot_only'):
            if abs(np.degrees(th)) < p['air_min_deg']:
                info['skip'] = 'small'
                break
            t = np.zeros(2)
        Ri = _rz(-th)

        def inv(T):
            T2 = T.copy()
            xy = Ri[:2, :2] @ (T[:2, 3] - c - t) + c
            T2[:2, 3] = xy
            T2[:3, :3] = Ri[:3, :3] @ T[:3, :3]
            return T2
        Tc = inv(io.tcp(arm))
        Pn = inv(Pl)
        try:
            qn = mv.ik(arm, Pn, io.joints(arm))
            mv.ik(arm, Tc, io.joints(arm))
        except IKFailure:
            info['skip'] = 'ik'
            break
        mv.line(arm, Tc, 0, pieces=1, vmax=p['vmax_fine'])
        mv.hold(2, {arm: 0})
        Pl, q_pl = Pn, qn
        info['applied'] = True
    ev['air'] = dict(view=va, vinfo=vinfo, rounds=rounds, actions=io.action_count - a0)
    ctx.log('lean_air', arm=arm, cls=tool_class(plan['tool']), **ev['air'])
    return Pl, q_pl, va


def _contact_lower(ctx, arm, Pl, ev):
    """md v14: long tools."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    a0 = io.action_count
    T = Pl.copy()
    down = (p.get('contact_down_cls') or {}).get(ev.get('cls'))
    T[2, 3] -= float(p['contact_down'] if down is None else down)
    try:
        mv.line(arm, T, 0, pieces=3, vmax=p['vmax_fine'])
    except IKFailure:
        ev['contact_lower'] = 'ik'
        return Pl
    z = float(io.tcp(arm)[2, 3])
    out = T.copy()
    out[2, 3] = min(z, float(Pl[2, 3]))
    ev['contact_lower'] = dict(stop=round(z - float(T[2, 3]), 4), dz=round(float(Pl[2, 3]) - out[2, 3], 4),
                               actions=io.action_count - a0)
    return out


def _pivot_replace(ctx, arm, Pl0, Pl, ev):
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    cl = ev.get('contact_lower')
    if not isinstance(cl, dict) or cl['stop'] >= float(p['pr_stop']):
        return Pl
    if ctx.remaining_actions() < int(p['pr_cost']) + 2 * mv.home_cost():
        ev['pr'] = 'budget'
        return Pl
    a0 = io.action_count
    down = (p.get('contact_down_cls') or {}).get(ev.get('cls'))
    down = float(p['contact_down'] if down is None else down)
    c = np.array(Pl0[:3, 1], float)
    c[2] = 0.
    c /= max(np.linalg.norm(c), 1e-9)
    st = float(p['pr_step'])

    def lower(sh):
        T = Pl0.copy()
        T[:3, 3] += sh * c
        up = T.copy()
        up[2, 3] += float(p['pr_lift'])
        T2 = T.copy()
        T2[2, 3] -= down
        mv.line(arm, up, 0, pieces=1, vmax=p['vmax_fine'])
        mv.line(arm, T2, 0, pieces=3, vmax=p['vmax_fine'])
        z = float(io.tcp(arm)[2, 3])
        out = T2.copy()
        out[2, 3] = min(z, float(T[2, 3]))
        return round(z - float(T2[2, 3]), 4), out

    best = (float(cl['stop']), 0., Pl)
    tried, last = [], 0.
    for sh in (st, -st):
        try:
            stop, out = lower(sh)
        except IKFailure:
            tried.append([sh, 'ik'])
            continue
        last = sh
        tried.append([sh, stop])
        if stop > best[0] + float(p['pr_gain']):
            best = (stop, sh, out)
        if stop >= float(p['pr_stop']) + float(p['pr_gain']):
            break
    res = best[2]
    if best[1] != last:
        try:
            stop, res = lower(best[1])
            tried.append(['back', best[1], stop])
        except IKFailure:
            tried.append(['back', best[1], 'ik'])
    ev['pr'] = dict(stop0=cl['stop'], tried=tried, pick=best[1], actions=io.action_count - a0)
    ctx.log('lean_pivot_replace', arm=arm, **ev['pr'])
    return res


def _tape_probe(ctx, arm, Pl, ev):
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    a0 = io.action_count
    T = Pl.copy()
    T[2, 3] -= float(p['tape_probe_down'])
    try:
        mv.line(arm, T, 0, pieces=2, vmax=p['vmax_fine'])
    except IKFailure:
        ev['tape_probe'] = 'ik'
        return Pl
    stop = float(io.tcp(arm)[2, 3] - T[2, 3])
    rec = dict(stop=round(stop, 4))
    out = T
    if stop > p['blocked_z']:
        out = _blocked_search(ctx, arm, T, ev)
        rec['search'] = ev.get('blocked_search')
    elif float(p.get('tape_probe_more') or 0.) > 0. and p.get('tbo'):
        out, rec['more'] = _tbo_lower(ctx, arm, T, float(p['tape_probe_more']))
    elif float(p.get('tape_probe_more') or 0.) > 0.:
        T2 = T.copy()
        T2[2, 3] -= float(p['tape_probe_more'])
        try:
            mv.line(arm, T2, 0, pieces=2, vmax=p['vmax_fine'])
            z = float(io.tcp(arm)[2, 3])
            out = T2.copy()
            out[2, 3] = min(z, float(T[2, 3]))
            rec['more'] = dict(stop=round(z - float(T2[2, 3]), 4), dz=round(float(T[2, 3]) - out[2, 3], 4))
        except IKFailure:
            rec['more'] = 'ik'
    rec['actions'] = io.action_count - a0
    ev['tape_probe'] = rec
    ctx.log('lean_tape_probe', arm=arm, **rec)
    return out


def _tbo_lower(ctx, arm, T, more):
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    n = max(1, int(np.ceil(more / float(p['tbo_step']))))
    z, k, stall = float(io.tcp(arm)[2, 3]), 0, False
    try:
        for k in range(1, n + 1):
            Tk = T.copy()
            Tk[2, 3] = float(T[2, 3]) - more * k / n
            mv.line(arm, Tk, 0, pieces=1, vmax=p['vmax_fine'])
            z = float(io.tcp(arm)[2, 3])
            if z - float(Tk[2, 3]) > float(p['tbo_lag']):
                stall = True
                break
    except IKFailure:
        return T, 'ik'
    out = T.copy()
    out[2, 3] = min(z, float(T[2, 3])) + float(p['tbo_up'])
    try:
        mv.line(arm, out, 0, pieces=1, vmax=p['vmax_fine'])
    except IKFailure:
        pass
    rec = dict(stop=round(z - (float(T[2, 3]) - more), 4), dz=round(float(T[2, 3]) - out[2, 3], 4), steps=k,
               stall=stall, tbo=True)
    return out, rec


def _tsy_fix(ctx, sc, plan, arm, Pl, ev):
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    rec = ev['tsy'] = {}
    up = Pl.copy()
    up[2, 3] += p['retreat']
    try:
        mv.move_pose(arm, up, 1)
        mv.hold(int(p['ty_settle']), {arm: 1})
        f = ctx.perception._new_frame('tsy', wrist=arm)
        yb, info = _ty_stripe_yaw(f, p)
    except Exception as exc:
        rec.update(why='error', err=repr(exc)[:160])
        return
    rec.update(info)
    if yb is None or p.get('ty_abs') is None:
        rec['why'] = rec.get('why') or 'stripe'
        return
    th = float((yb - float(p['ty_abs']) + 45.) % 90. - 45.)
    rec.update(yaw=round(yb, 1), theta=round(th, 1))
    if abs(th) < float(p['tsy_deg']) or abs(th) > float(p['ty_max']):
        ctx.log('lean_tsy', arm=arm, **rec)
        return
    if ctx.remaining_actions() < int(p['tsy_cost']) + 2 * mv.home_cost():
        rec['why'] = 'budget'
        ctx.log('lean_tsy', arm=arm, **rec)
        return
    a0 = io.action_count
    G = Pl.copy()
    G[:3, :3] = _rz(np.radians(th))[:3, :3] @ Pl[:3, :3]
    Ga = G.copy()
    Ga[2, 3] += float(p['tsy_above'])
    L = Pl.copy()
    L[2, 3] += float(p['tsy_lift'])
    Lg = G.copy()
    Lg[2, 3] += float(p['tsy_lift'])
    closed = False
    try:
        for T in (Ga, G, Lg, L):
            mv.ik(arm, T, io.joints(arm))
        mv.move_pose(arm, Ga, 1)
        mv.line(arm, G, 1, pieces=2, vmax=p['vmax_fine'])
        mv.hold(p['close_actions'], {arm: 0})
        closed = True
        mv.line(arm, Lg, 0, pieces=1, vmax=p['vmax_fine'])
        mv.line(arm, L, 0, pieces=1, vmax=p['vmax_fine'])
        out, rec['lower'] = _tbo_lower(ctx, arm, L, float(p['tsy_lift']) + float(p['tsy_down']))
    except IKFailure as exc:
        rec['why'] = 'ik_' + str(getattr(exc, 'diagnostics', {}).get('reason', ''))[:40]
        out = None
    if closed or out is not None:
        mv.hold(p['open_actions'], {arm: 1})
    try:
        mv.move_pose(arm, up, 1)
    except IKFailure:
        pass
    try:
        mv.hold(int(p['ty_settle']), {arm: 1})
        y2, i2 = _ty_stripe_yaw(ctx.perception._new_frame('tsy2', wrist=arm), p)
        rec['after'] = None if y2 is None else round(float((y2 - float(p['ty_abs']) + 45.) % 90. - 45.), 1)
    except Exception as exc:
        rec['after'] = 'err'
    rec['actions'] = io.action_count - a0
    ctx.log('lean_tsy', arm=arm, **rec)


def _blocked_search(ctx, arm, Pl, ev):
    """md v8: the hand stopped > blocked_z above the release pose (encoders only): the compact tool sits on an insert
    ridge (ft7 cavity targets for the tape are ~1 cm off). Lift, try +-blocked_step shifts in y then x, keep the
    first that lets the hand reach within blocked_z of the release height (else the lowest one)."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    a0 = io.action_count
    best = (float(io.tcp(arm)[2, 3] - Pl[2, 3]), Pl)
    tried, last = [], Pl
    st = float(p['blocked_step'])
    for dd in (p.get('f6_yaw_search') or ()):
        T = Pl.copy()
        T[:3, :3] = _rz(np.radians(float(dd))) @ Pl[:3, :3]
        up = T.copy()
        up[2, 3] += p['blocked_lift']
        try:
            mv.line(arm, up, 0, pieces=1, vmax=p['vmax_fine'])
            mv.line(arm, T, 0, pieces=2, vmax=p['vmax_fine'])
        except IKFailure:
            tried.append(['yaw', dd, 'ik'])
            continue
        dz = float(io.tcp(arm)[2, 3] - T[2, 3])
        last = T
        tried.append(['yaw', dd, round(dz, 4)])
        if dz < best[0]:
            best = (dz, T)
        if dz <= p['blocked_z']:
            break
    yaw_ok = best[0] <= p['blocked_z']
    for dx, dy in (() if yaw_ok else ((0, st), (0, -st), (st, 0), (-st, 0))):
        T = Pl.copy()
        T[0, 3] += dx
        T[1, 3] += dy
        up = T.copy()
        up[2, 3] += p['blocked_lift']
        try:
            mv.line(arm, up, 0, pieces=1, vmax=p['vmax_fine'])
            mv.line(arm, T, 0, pieces=2, vmax=p['vmax_fine'])
        except IKFailure:
            tried.append([dx, dy, 'ik'])
            continue
        dz = float(io.tcp(arm)[2, 3] - T[2, 3])
        last = T
        tried.append([dx, dy, round(dz, 4)])
        if dz < best[0]:
            best = (dz, T)
        if dz <= p['blocked_z']:
            break
    if best[1] is not last:
        up = best[1].copy()
        up[2, 3] += p['blocked_lift']
        try:
            mv.line(arm, up, 0, pieces=1, vmax=p['vmax_fine'])
            mv.line(arm, best[1], 0, pieces=2, vmax=p['vmax_fine'])
        except IKFailure:
            pass
    ev['blocked_search'] = dict(tried=tried, best=round(best[0], 4), actions=io.action_count - a0)
    ctx.log('lean_blocked_search', arm=arm, **ev['blocked_search'])
    return best[1]


def _table_free(sc, xy, r):
    rr, cc = TL.cell(xy)
    k = int(r / TL.RES)
    rel = sc['rel']
    if not (k <= rr < rel.shape[0] - k and k <= cc < rel.shape[1] - k):
        return False
    win = rel[rr - k:rr + k + 1, cc - k:cc + k + 1]
    return bool(np.isfinite(win).mean() > .7 and np.nanmax(win) < .006)


def recover_stray(ctx, sc, st, top=False, drops=None, release=None):
    """Pick the part of a fallen tool that sticks out of the toolbox footprint, carry it a short way further
    out and set it down on free table, so the next scan sees the whole tool and the normal loop re-plans it."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    a0 = io.action_count
    s_target = None
    if top:
        u = np.array([np.cos(st['yaw']), np.sin(st['yaw'])])
        s_target = float(((st['xy'] - st['center']) @ u)[int(np.argmax(st['hts']))])
    sec = grasp_section(st, p, s_target)
    ev = dict(center=np.round(st['center'], 3).tolist(), dims=np.round(st['dims'], 3).tolist(), top=top)
    if sec is None:
        return False, 'stray_no_section', ev
    gxy, cdir, width, top_rel, udir, _s, _u = sec
    tz = sc['table_z']
    box = sc['box']
    half = .5 * np.asarray(box['dims']).max()
    out = np.asarray(gxy, float) - np.asarray(box['center'], float)
    out /= max(np.linalg.norm(out), 1e-6)
    side = np.array([np.sign(out[0]) or 1., 0.])
    fixed = drops
    drops = []
    for d in (() if fixed is not None else p['stray_drop']):
        for direc in (out, side):
            for ang in (0., 30., -30.):
                c_, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                dv = np.array([c_ * direc[0] - s_ * direc[1], s_ * direc[0] + c_ * direc[1]])
                xy = gxy + d * dv
                if not (-.48 < xy[0] < .48 and -.30 < xy[1] < .15):
                    continue
                if np.max(np.abs(xy - box['center'])) < half + .06 or not _table_free(sc, xy, p['stray_free_r']):
                    continue
                drops.append(xy)
    if fixed is not None:
        drops = [np.asarray(xy, float) for xy in fixed]
    if not drops:
        return False, 'stray_no_drop_spot', ev
    plan = None
    for arm in _arm_order(io, gxy, gxy):
        base = io.base_transform(arm)[:3, 3][:2]
        lean = udir if udir @ (gxy - base) >= 0 else -udir
        q_now = io.joints(arm)
        for tilt in p['tilts']:
            for csign in (1., -1.):
                R = _rot(csign * cdir, lean, tilt)
                G = pose(R, [gxy[0], gxy[1], tz + top_rel])
                tip = G[2, 3] - io.hand_min_z(arm, G)
                gz = min(tz + tip + p['hand_table_clearance'], tz + top_rel + .03)
                if top:
                    gz = max(gz, tz + tip + top_rel - p['stray_top_grip'])
                G = pose(R, [gxy[0], gxy[1], gz])
                x = R[:, 0]
                pre = pose(R, G[:3, 3] - x * p['pregrasp_above'] / max(abs(x[2]), .5))
                lift = pose(R, [gxy[0], gxy[1], max(gz, tz + st['hmax']) + p['stray_lift']])
                try:
                    for T in (pre, G, lift):
                        mv.ik(arm, T, q_now)
                except IKFailure:
                    continue
                for xy in drops:
                    over = pose(R, [xy[0], xy[1], lift[2, 3]])
                    down = pose(R, [xy[0], xy[1], gz + (p['stray_release'] if release is None else release)])
                    try:
                        mv.ik(arm, over, q_now)
                        mv.ik(arm, down, q_now)
                    except IKFailure:
                        continue
                    plan = dict(arm=arm, tilt=tilt, pre=pre, G=G, lift=lift, over=over, down=down, drop=xy)
                    break
                if plan:
                    break
            if plan:
                break
        if plan:
            break
    if plan is None:
        return False, 'stray_no_ik_plan', ev
    arm = plan['arm']
    ev.update(arm=arm, tilt=plan['tilt'], grasp_xy=np.round(gxy, 3).tolist(), drop=np.round(plan['drop'], 3).tolist(),
              width=round(float(width), 4))
    mv.move_pose(arm, plan['pre'], 1)
    mv.line(arm, plan['G'], 1, pieces=2, vmax=p['vmax_fine'])
    mv.hold(p['close_actions'], {arm: 0})
    ev['contact'] = _held(ctx, arm)
    if not ev['contact']:
        mv.hold(p['open_actions'], {arm: 1})
        mv.move_pose(arm, plan['pre'], 1)
        mv.home([arm])
        ev['actions'] = io.action_count - a0
        return False, 'stray_empty_grasp', ev
    mv.line(arm, plan['lift'], 0, pieces=1, vmax=p['vmax_lift'], smooth=True)
    mv.move_pose(arm, plan['over'], 0, vmax=p['vmax_loaded'], smooth=True)
    mv.line(arm, plan['down'], 0, pieces=1, vmax=p['vmax_fine'])
    ev['held_at_drop'] = _held(ctx, arm)
    mv.hold(p['open_actions'], {arm: 1})
    up = plan['down'].copy()
    up[2, 3] += p['retreat']
    try:
        mv.move_pose(arm, up, 1)
    except IKFailure:
        ev['retreat_ik_fail'] = True
    mv.home([arm])
    ev['actions'] = io.action_count - a0
    return True, None, ev



def _seat_peaks(sc, p):
    """Placed tools that do not lie flat in their pocket (observed only): the head-scan height inside each tool's
    survey target footprint is compared with the height the tool had lying flat on the table (survey hmax) above
    the cavity floor. A long tool tilted by a few degrees, or resting on a ledge / neighbour, sticks up by more
    than seat_raise (seated tools: +0.1..+1.2 cm, mostly the pocket's own relief). Returns [(i, raise, peak_xy)],
    highest first."""
    out = []
    bm, rel = sc.get('bm'), sc['rel']
    assign = sc.get('_assign') or []
    if bm is None or not assign:
        return out
    for i, a in enumerate(assign):
        F = a['F']
        h = np.where(F, rel, np.nan)
        if not np.isfinite(h).any():
            continue
        exp = float(sc['_floor0']) + float(a['hmax'])
        pk = float(np.nanquantile(h, .99))
        thr = (p.get('seat_raise_cls') or {}).get(tool_class(a), p['seat_raise'])
        if pk - exp < thr:
            continue
        rr, cc = np.nonzero(np.isfinite(h) & (h > pk - p['seat_peak_band']))
        if len(rr) < 3:
            continue
        xy = np.mean([TL.cell_xy(r, c) for r, c in zip(rr, cc)], axis=0)
        out.append((i, pk - exp, xy, pk))
    return sorted(out, key=lambda x: -x[1])


def _press_at(ctx, sc, arm, xy, z_target, yaw):
    """Closed gripper, fingertips pressed to z_target (world) at xy, then back up. The hand leans radially away
    from the arm base by 0/15/30/45 deg (a vertical hand only reaches 0.2-0.35 m from the base) with the closing
    axis across the lean, so the two closed fingertips press side by side."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    base = io.base_transform(arm)[:3, 3][:2]
    out = np.asarray(xy, float) - base
    out = out / (np.linalg.norm(out) + 1e-9)
    c = np.array([-out[1], out[0]])
    for tilt in p['tilts']:
        R = _rot(c, out, tilt)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, [xy[0], xy[1], z_target + .06]
        low_pts = io.hand_points(arm, T, [float(io.finger_stop(arm))])
        T[2, 3] -= (low_pts[:, 2].min() - z_target)
        pts = io.hand_points(arm, T, [float(io.finger_stop(arm))])
        lowest = pts[np.argmin(pts[:, 2])]
        T[0, 3] -= lowest[0] - xy[0]
        T[1, 3] -= lowest[1] - xy[1]
        above = T.copy()
        above[2, 3] += .04
        try:
            q_above = mv.ik(arm, above, io.q[arm])
            q_press = mv.ik(arm, T, q_above)
        except IKFailure:
            continue
        mv.joint_move({arm: q_above}, {arm: 0}, vmax=p['vmax'])
        mv.joint_move({arm: q_press}, {arm: 0}, vmax=p['vmax_fine'], max_settle=4)
        err = float(io.tcp(arm)[2, 3] - T[2, 3])
        mv.joint_move({arm: q_above}, {arm: 0}, vmax=p['vmax_fine'], max_settle=0)
        mv.hold(3, {arm: 1})
        mv.home([arm])
        return dict(tilt=tilt, err=round(err, 4))
    return 'press_ik_fail'


def _record_place(ctx, sc, plan, Pl, held, store='placed'):
    """Remember how each survey-assigned tool was released (arm, release pose, seated grip height) so a tool
    found sticking up after all are in can be gripped again at the same spot (observed raise added)."""
    assign = ctx.facts.get('assign') or []
    if not assign:
        return
    C1 = np.asarray(plan['match']['C1'], float)
    d = [float(np.linalg.norm(np.asarray(a['match']['C1'], float) - C1)) for a in assign]
    i = int(np.argmin(d))
    if d[i] > .02:
        return
    if store == 'placed':
        ctx.facts['last_placed'] = i
        if i not in ctx.facts.setdefault('placed_idx', []):
            ctx.facts['placed_idx'].append(i)
    tool = plan['tool']
    heavy = None
    if tool_class(tool) == 'longest':
        heavy = (_rz(plan['dyaw'])[:2, :2] @ _heavy_dir(tool)).tolist()
    ctx.facts.setdefault(store, {})[i] = dict(
        arm=plan['arm'], Pl=np.asarray(Pl, float).copy(), z_seat=float(plan.get('z_seat', Pl[2, 3])),
        top_seat=float(sc['table_z'] + sc['bm']['floor'] + plan.get('top_rel', 0.)), held=bool(held),
        heavy=heavy, cls=tool_class(tool), width=float(plan.get('width', np.nan)))


def _reseat(ctx, sc, i, rnd, sh_abs=None, no_lift=False, graise_max=None, release_z=False):
    """Grip a placed tool that sticks up again where it was released (open hand straight down to the
    observed grip height), lift reseat_lift, shift a few mm (hammer: toward the handle, away from the far end
    wall its head rides up), lower to the release height and let go. Pressing such tools does not move them
    (the hand stops 2-13 mm above target: the tool rests on a ridge/neighbour, not on a spring)."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    rec = (ctx.facts.get('placed') or {}).get(i)
    if rec is None or not rec['held']:
        return 'no_record'
    arm, Pl = rec['arm'], rec['Pl']
    xy = Pl[:2, 3]
    zs = _surface_z(sc, xy, w=1)
    graise = 0. if zs is None else float(np.clip(zs - rec['top_seat'], 0., p['reseat_max_raise']))
    if graise_max is not None:
        graise = min(graise, float(graise_max))
    G = Pl.copy()
    G[2, 3] = rec['z_seat'] + graise
    if release_z:
        G[2, 3] = Pl[2, 3]
    up = G.copy()
    up[2, 3] += .06
    sh = np.zeros(2)
    if rec.get('heavy') is not None:
        sh = -np.asarray(rec['heavy'], float) * float(p['reseat_shift']) * (1 if rnd == 0 else 0)
    if sh_abs is not None:
        sh = np.asarray(sh_abs, float)
    L1 = G.copy()
    L1[2, 3] += p['reseat_lift']
    L2 = L1.copy()
    L2[:2, 3] += sh
    D = Pl.copy()
    D[:2, 3] += sh
    D[2, 3] = max(Pl[2, 3], rec['z_seat'] + p['release_gap'])
    if release_z:
        D[2, 3] = Pl[2, 3] + float(p['rv_release_up'])
    R = D.copy()
    R[2, 3] += p['retreat']
    try:
        q_up = mv.ik(arm, up, io.q[arm])
        qs = [mv.ik(arm, T, q_up) for T in (G, L1, L2, D, R)]
    except IKFailure:
        return 'reseat_ik_fail'
    a0 = io.action_count
    if release_z:
        ctx.log('lean_rv_grasp', arm=arm, z_release=round(float(Pl[2, 3]), 4), z_seat=round(float(rec['z_seat']), 4),
                graise=round(graise, 4), cls=rec.get('cls'))
    mv.joint_move({arm: q_up}, {arm: 1}, vmax=p['vmax'])
    mv.line(arm, G, 1, pieces=2, vmax=p['vmax_fine'])
    mv.hold(p['close_actions'], {arm: 0})
    if not _held(ctx, arm):
        mv.hold(p['open_actions'], {arm: 1})
        mv.move_pose(arm, up, 1)
        mv.home([arm])
        return dict(empty=True, graise=round(graise, 4), act=io.action_count - a0)
    if no_lift:
        mv.hold(3, {arm: 0})
    else:
        mv.line(arm, L1, 0, pieces=1, vmax=p['vmax_lift'])
        mv.hold(2, {arm: 0})
        if np.linalg.norm(sh) > 0:
            mv.line(arm, L2, 0, pieces=1, vmax=p['vmax_fine'])
        mv.line(arm, D, 0, pieces=1, vmax=p['vmax_fine'])
    held = _held(ctx, arm)
    mv.hold(p['open_actions'], {arm: 1})
    try:
        mv.move_pose(arm, R, 1)
    except IKFailure:
        pass
    mv.home([arm])
    return dict(arm=arm, graise=round(graise, 4), shift=np.round(sh, 4).tolist(), held=held,
                act=io.action_count - a0)


def _rv_step_down(ctx, arm, T, more, grip):
    """Lower from pose T by up to ``more`` in tbo_step steps with the gripper command ``grip``; stop at the first
    step the hand lags > tbo_lag. -> (pose where the hand stopped, dict)"""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    n = max(1, int(np.ceil(more / float(p['tbo_step']))))
    z, k, stall = float(io.tcp(arm)[2, 3]), 0, False
    for k in range(1, n + 1):
        Tk = T.copy()
        Tk[2, 3] = float(T[2, 3]) - more * k / n
        try:
            mv.line(arm, Tk, grip, pieces=1, vmax=p['vmax_fine'])
        except IKFailure:
            break
        z = float(io.tcp(arm)[2, 3])
        if z - float(Tk[2, 3]) > float(p['tbo_lag']):
            stall = True
            break
    out = T.copy()
    out[2, 3] = min(z, float(T[2, 3]))
    try:
        mv.line(arm, out, grip, pieces=1, vmax=p['vmax_fine'])
    except IKFailure:
        pass
    return out, dict(dz=round(float(T[2, 3]) - out[2, 3], 4), steps=k, stall=stall)


def _rv_regrasp(ctx, sc, i, sh):
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    rec = (ctx.facts.get('placed') or {}).get(i)
    if rec is None or not rec['held']:
        return 'no_record'
    arm, Pl = rec['arm'], rec['Pl']
    width = float(rec.get('width', np.nan))
    if not np.isfinite(width):
        return 'no_width'
    lo, hi = float(min(io.arms[arm].gripper_scale)), float(max(io.arms[arm].gripper_scale))
    v = float(_width_fingers(io, arm, width + 2 * float(p['rv_narrow_margin']))[0])
    g = float(np.clip((v - lo) / max(hi - lo, 1e-9), .05, 1.))
    G = Pl.copy()
    up = G.copy()
    up[2, 3] += .06
    L2 = G.copy()
    L2[:2, 3] += np.asarray(sh, float)
    L2[2, 3] += p['reseat_lift']
    D = Pl.copy()
    D[:2, 3] += np.asarray(sh, float)
    try:
        q_up = mv.ik(arm, up, io.q[arm])
        for T in (G, L2, D):
            mv.ik(arm, T, q_up)
    except IKFailure:
        return 'reseat_ik_fail'
    a0 = io.action_count
    mv.joint_move({arm: q_up}, {arm: 1}, vmax=p['vmax'])
    mv.hold(4, {arm: g})
    mv.line(arm, G, g, pieces=2, vmax=p['vmax_fine'])
    Gs, dn = _rv_step_down(ctx, arm, G, float(p['rv_narrow_down']), g)
    ctx.log('lean_rv_grasp', arm=arm, cls=rec.get('cls'), narrow=True, g=round(g, 3), width=round(width, 4),
            z_release=round(float(Pl[2, 3]), 4), z_seat=round(float(rec['z_seat']), 4),
            z_grasp=round(float(Gs[2, 3]), 4), down=dn)
    mv.hold(p['close_actions'], {arm: 0})
    L1 = Gs.copy()
    L1[2, 3] += p['reseat_lift']
    mv.line(arm, L1, 0, pieces=1, vmax=p['vmax_lift'])
    mv.hold(2, {arm: 0})
    held = _held(ctx, arm)
    if np.linalg.norm(sh) > 0:
        L2[2, 3] = L1[2, 3]
        mv.line(arm, L2, 0, pieces=1, vmax=p['vmax_fine'])
    D[2, 3] = Gs[2, 3] + .004
    mv.line(arm, D, 0, pieces=1, vmax=p['vmax_fine'])
    Ds, dn2 = _rv_step_down(ctx, arm, D, .010, 0)
    mv.hold(p['open_actions'], {arm: g})
    R = Ds.copy()
    R[2, 3] += p['retreat']
    try:
        mv.move_pose(arm, R, g)
    except IKFailure:
        pass
    mv.home([arm])
    return dict(arm=arm, narrow=True, shift=np.round(sh, 4).tolist(), held=held, down=dn, down2=dn2,
                act=io.action_count - a0)


def _rv_look(ctx, sc, stage='rv_wrist'):
    io, mv = ctx.skills.io, ctx.facts['mover']
    arm, T = ctx.facts['wrist_view']
    try:
        mv.move_pose(arm, T, 1)
        rec = ctx.perception._new_frame(stage, wrist=arm)
        fw = dict(depth=rec['depth'], K=rec['K'], T_world_camera=rec['T_world_camera'], frame=rec['frame'])
        sw = TL.scan(fw, _hands(ctx), dict(_P(ctx), table_z_fixed=None))
    finally:
        mv.home([arm])
    try:
        hint = None
        if _P(ctx).get('rv_by_hint') and ctx.facts.get('rgb_box_c') is not None:
            hint = float(ctx.facts['rgb_box_c'][1]) - float(_P(ctx)['rv_by_off'])
        meas = SC.measure(rec['rgb'], rec['depth'], rec['K'], rec['T_world_camera'], float(sc['table_z']),
                          np.asarray(sc['box']['center'], float)[:2], by_hint=hint)
    except Exception as exc:
        meas = dict(ok=False, why='error:' + repr(exc)[:120])
    meas['frame'] = rec['frame']
    inside = ctx.facts.get('inside0')
    if inside is None:
        inside = TL.box_maps(sc, _bm_params(ctx))['inside']
    ok = inside & np.isfinite(sw['rel'])
    scw = dict(sc)
    rel = sc['rel'].copy()
    rel[ok] = sw['rel'][ok]
    scw['rel'] = rel
    return scw, meas


def _rv_stage(ctx, sc):
    p, mv = _P(ctx), ctx.facts['mover']
    assign = ctx.facts.get('assign') or []
    log, done, keep = [], {}, set()
    for rnd in range(int(p['rv_rounds']) + 1):
        lean = bool(p.get('rv_lean_budget'))
        if ctx.remaining_actions() < (int(p['rv_look_min']) if lean else int(p['rv_cost']) + mv.home_cost()):
            log.append(dict(round=rnd, cause='budget'))
            break
        scw, meas = _rv_look(ctx, sc)
        rec = dict(round=rnd, ok=bool(meas.get('ok')), why=meas.get('why'), frame=meas.get('frame'),
                   by_src=meas.get('by_src'),
                   box=None if not meas.get('ok') else np.round(meas['box'], 4).tolist(), eps=meas.get('eps'),
                   tools=meas.get('tools'))
        log.append(rec)
        if not meas.get('ok'):
            ctx.log('lean_rv_look', **rec)
            break
        cands, keep, blind, soft = [], set(), None, []
        pri = {c: n for n, c in enumerate(reversed(list(p.get('rv_pri') or ())), 1)}
        for i, a in enumerate(assign):
            cls = tool_class(a)
            t = (meas.get('tools') or {}).get(cls)
            if cls == 'compact' and p.get('rv_t') and done.get(i, 0) < int(p['rv_max_per_tool']):
                if t and (t.get('valid') or t.get('why') == 'shape'):
                    z = abs(t['yaw']) / float(p['rv_t_deg']) if t.get('valid') else 1.5
                    t['z'] = round(float(z), 2)
                    if z > 1.:
                        cands.append((z, 0, i, 0., cls, 0.))
                    else:
                        soft.append((z, 0, i, 0., cls, 0.))
                elif p.get('rv_t_blind'):
                    blind = i
                continue
            feat = (p.get('rv_feat') or {}).get(cls)
            hot = bool(feat and t and t.get('dy') is not None and t.get(feat[0]) is not None
                       and float(t[feat[0]]) > float(feat[1])
                       and (t.get('valid') or t.get('why') == 'shape_' + feat[0]))
            if cls not in p['rv_win'] or not t or not (t.get('valid') or hot):
                continue
            lo, hi = p['rv_win'][cls]
            c, hw = (lo + hi) / 2, (hi - lo) / 2
            z = abs(t['dy'] - c) / hw
            shx = 0.
            if hot:
                z = max(z, float(feat[2]))
                t['hot'] = True
                shx = float((p.get('rv_feat_shx') or {}).get(cls, 0.))
            t['z'] = round(float(z), 2)
            if z <= p['rv_keep_z']:
                keep.add(i)
            if (cls in p['rv_cls'] and z > float((p.get('rv_z_cls') or {}).get(cls, p['rv_z']))
                    and done.get(i, 0) < int(p['rv_max_per_tool'])):
                cands.append((z, pri.get(cls, 0), i, c - t['dy'], cls, shx))
            elif (cls in p['rv_cls'] and done.get(i, 0) < int(p['rv_max_per_tool'])
                  and (p.get('rv_floor_cls') is None or cls in p['rv_floor_cls'])):
                soft.append((z, pri.get(cls, 0), i, c - t['dy'], cls, shx))
        if not cands and p.get('rv_floor') is not None:
            soft = [q for q in soft if q[0] >= float(p['rv_floor'])]
            if soft:
                cands.append(max(soft))
                rec['soft'] = True
        if not cands and blind is not None:
            cands.append((0., 0, blind, 0., 'compact', 0.))
        ctx.log('lean_rv_look', **rec)
        if not cands or rnd == int(p['rv_rounds']):
            break
        z, _, i, shy, cls, shx = max(cands)
        need = (int(p['rv_t_min'] if cls == 'compact' else p['rv_fix_min']) if lean
                else int(p['rv_fix_cost']) + int(p['rv_cost']) + mv.home_cost())
        if ctx.remaining_actions() < need:
            rec['cause'] = 'fix_budget'
            ctx.log('lean_rv_budget', round=rnd, cls=cls, remaining=int(ctx.remaining_actions()), need=int(need))
            break
        sh = np.array([float(shx), float(np.clip(shy, -p['rv_max_shift'], p['rv_max_shift']))])
        ctx.log('lean_rv_fix', round=rnd, tool=i, cls=cls, z=round(float(z), 2), shift=np.round(sh, 4).tolist())
        try:
            if p.get('rv_narrow') and cls in p['rv_narrow_cls']:
                rs = _rv_regrasp(ctx, sc, i, sh)
            else:
                rs = _reseat(ctx, scw, i, rnd, sh_abs=sh, no_lift=cls == 'compact',
                             graise_max=(p.get('rv_graise_max_cls') or {}).get(cls),
                             release_z=bool(p.get('rv_release_z')))
        except IKFailure:
            rs = 'reseat_motion_ik_fail'
            mv.home()
        rec['fix'] = dict(tool=i, cls=cls, z=round(float(z), 2), shift=np.round(sh, 4).tolist(), res=rs)
        done[i] = done.get(i, 0) + 1
    ctx.facts['rv_keep'] = sorted(keep)
    ctx.log('lean_rv', rounds=log)
    return log


def _wrist_look(ctx, sc):
    """Wrist frame from the survey wrist view; returns the head scan with the box footprint replaced by it."""
    io, mv = ctx.skills.io, ctx.facts['mover']
    arm, T = ctx.facts['wrist_view']
    try:
        mv.move_pose(arm, T, 1)
        rec = ctx.perception._new_frame('seat_wrist', wrist=arm)
        fw = dict(depth=rec['depth'], K=rec['K'], T_world_camera=rec['T_world_camera'], frame=rec['frame'])
        sw = TL.scan(fw, _hands(ctx), dict(_P(ctx), table_z_fixed=None))
    finally:
        mv.home([arm])
    inside = ctx.facts.get('inside0')
    if inside is None:
        inside = TL.box_maps(sc, _bm_params(ctx))['inside']
    ok = inside & np.isfinite(sw['rel'])
    scw = dict(sc)
    rel = sc['rel'].copy()
    rel[ok] = sw['rel'][ok]
    scw['rel'] = rel
    ring = inside & ~ndimage.binary_erosion(inside, iterations=4) & np.isfinite(sw['rel'])
    rim = float(np.quantile(sw['rel'][ring], .9)) if ring.sum() > 20 else ctx.facts.get('rim_w')
    return scw, sw, inside, rim


def _open_press_target(sw, a, band):
    """High point of a placed tool in the wrist map: (peak xy, peak rel height, unit tool axis from the peak
    toward the footprint center) from the target footprint a['F']."""
    rr, cc = np.nonzero(a['F'])
    if len(rr) < 5:
        return None
    X = np.array([TL.cell_xy(r, c) for r, c in zip(rr, cc)])
    h = sw['rel'][rr, cc]
    ok = np.isfinite(h)
    if ok.sum() < 5:
        return None
    pk = float(np.quantile(h[ok], .98))
    hi = ok & (h > pk - band)
    xy = X[hi].mean(axis=0)
    ctr = X.mean(axis=0)
    w, V = np.linalg.eigh(np.cov((X - ctr).T))
    u = V[:, -1]
    if np.dot(ctr - xy, u) < 0:
        u = -u
    return xy, pk, u


def _open_press(ctx, arm, xy, z_target, u):
    """md v18: press a placed tool down at its high point with the gripper OPEN."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    base = io.base_transform(arm)[:3, 3][:2]
    out = np.asarray(xy, float) - base
    out = out / (np.linalg.norm(out) + 1e-9)
    u = np.asarray(u, float) / (np.linalg.norm(u) + 1e-9)
    lean = np.array([-u[1], u[0]])
    if np.dot(lean, out) < 0:
        lean = -lean
    fo = [float(max(io.arms[arm].gripper_scale))]
    for tilt in p['tilts']:
        for c in (u, -u):
            R = _rot(c, lean, tilt)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, [xy[0], xy[1], z_target + .06]
            pts = io.hand_points(arm, T, fo)
            side = (pts - T[:3, 3]) @ np.array([u[0], u[1], 0.])
            fp = pts[side < -.005]
            if len(fp) == 0:
                continue
            lo = fp[np.argmin(fp[:, 2])]
            T[0, 3] -= lo[0] - xy[0]
            T[1, 3] -= lo[1] - xy[1]
            T[2, 3] -= lo[2] - z_target
            above = T.copy()
            above[2, 3] += .04
            try:
                q_above = mv.ik(arm, above, io.q[arm])
                q_press = mv.ik(arm, T, q_above)
            except IKFailure:
                continue
            a0 = io.action_count
            mv.joint_move({arm: q_above}, {arm: 1}, vmax=p['vmax'])
            mv.joint_move({arm: q_press}, {arm: 1}, vmax=p['vmax_fine'], max_settle=2)
            mv.hold(int(p['open_press_hold']), {arm: 1})
            err = float(io.tcp(arm)[2, 3] - T[2, 3])
            mv.joint_move({arm: q_above}, {arm: 1}, vmax=p['vmax_fine'], max_settle=0)
            mv.home([arm])
            return dict(arm=arm, tilt=tilt, err=round(err, 4), act=io.action_count - a0)
    return 'open_press_ik_fail'


def _press_arm(ctx, i, xy):
    rec = (ctx.facts.get('placed') or {}).get(i)
    if rec is not None:
        return rec['arm']
    io = ctx.skills.io
    return min(('left', 'right'), key=lambda a: float(np.linalg.norm(io.base_transform(a)[:2, 3] - xy)))


def _wrist_seat(ctx, sc):
    """md v13: after all tools are in, look at the box with the wrist camera (ft7 reads flat surfaces to +-0.5 mm there, the head map is 1-2 cm too high inside the box) and compare each tool's top with the toolbox rim (native cover: tool z_max < box z_max)."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    log = []
    assign = ctx.facts.get('assign') or []
    done = set(ctx.facts.get('rv_keep') or ()) if p.get('rv') else set()
    for rnd in range(int(p['wrist_seat_rounds']) + 1):
        if ctx.remaining_actions() < int(p['wrist_seat_cost']) + mv.home_cost():
            log.append(dict(cause='budget'))
            break
        scw, sw, inside, rim = _wrist_look(ctx, sc)
        if rim is None:
            log.append(dict(cause='no_rim'))
            break
        inner = ndimage.binary_erosion(inside, iterations=4) & np.isfinite(sw['rel'])
        tops = []
        for i, a in enumerate(assign):
            m = a['F'] & inner
            if m.sum() < 5:
                tops.append(None)
                continue
            tops.append(round(float(np.quantile(sw['rel'][m], .98)) - rim, 4))
        high = [(t, i) for i, t in enumerate(tops) if t is not None and t > -p['wrist_seat_margin'] and i not in done]
        rec = dict(round=rnd, rim=round(rim, 4), rim_survey=ctx.facts.get('rim_w'), excess=tops,
                   cls=[tool_class(a) for a in assign])
        log.append(rec)
        if (not high and not p.get('open_press')) or rnd == int(p['wrist_seat_rounds']):
            break
        if p.get('open_press'):
            cand = sorted([(t, i) for i, t in enumerate(tops) if t is not None and t > -p['open_press_thr']],
                          reverse=True)[:int(p['open_press_n'])]
            if not cand:
                break
            rec['press'] = []
            for t, i in cand:
                if ctx.remaining_actions() < int(p['open_press_cost']) + mv.home_cost():
                    rec['cause'] = 'press_budget'
                    break
                tg = _open_press_target(sw, assign[i], p['open_press_band'])
                if tg is None:
                    rec['press'].append(dict(tool=i, res='no_target'))
                    continue
                xy, pk, u = tg
                into = p['open_press_into'] if rnd == 0 else p['open_press_into2']
                try:
                    rs = _open_press(ctx, _press_arm(ctx, i, xy), xy, float(sw['table_z']) + pk - into, u)
                except IKFailure:
                    rs = 'open_press_motion_ik_fail'
                    mv.home()
                rec['press'].append(dict(tool=i, excess=t, xy=np.round(xy, 4).tolist(), res=rs))
            if ctx.remaining_actions() < int(p['wrist_seat_cost']) + mv.home_cost():
                break
            continue
        t, i = max(high)
        if ctx.remaining_actions() < int(p['reseat_cost']) + int(p['wrist_seat_cost']) + mv.home_cost():
            rec['cause'] = 'reseat_budget'
            break
        try:
            rs = _reseat(ctx, scw, i, rnd)
        except IKFailure:
            rs = 'reseat_motion_ik_fail'
            mv.home()
        rec['reseat'] = dict(tool=i, res=rs)
        done.add(i)
    ctx.log('lean_wrist_seat', rounds=log)
    return log


def _seat_fix(ctx, sc):
    """After every tool is in the box: press down the high point of each tool that sticks up toward the rim."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    log = []
    for rnd in range(int(p['seat_rounds'])):
        sc['_assign'] = ctx.facts.get('assign')
        sc['_floor0'] = ctx.facts.get('floor0', sc['bm']['floor'])
        peaks = _seat_peaks(sc, p)
        log.append(dict(round=rnd, peaks=[(i, round(r, 4), np.round(xy, 3).tolist()) for i, r, xy, _ in peaks]))
        if not peaks:
            break
        acted = False
        for i, rz, xy, pk in peaks:
            if ctx.remaining_actions() < int(p['seat_cost']) + mv.home_cost():
                log.append(dict(cause='seat_budget'))
                break
            if p.get('reseat') and ctx.remaining_actions() >= int(p['reseat_cost']) + mv.home_cost():
                try:
                    rs = _reseat(ctx, sc, i, rnd)
                except IKFailure:
                    rs = 'reseat_motion_ik_fail'
                    mv.home()
                log.append(dict(tool=i, raise_=round(rz, 4), reseat=rs))
                if isinstance(rs, dict):
                    acted = True
                    continue
            a = ctx.facts['assign'][i]
            yaw = float(a['yaw'] + a['match'].get('dyaw', 0.))
            z = sc['table_z'] + pk - p['seat_press_into']
            res = None
            rr, cc = np.nonzero(a['F'])
            cen = np.mean([TL.cell_xy(r, c) for r, c in zip(rr, cc)], axis=0)
            dvec = cen - xy
            L = float(np.linalg.norm(dvec))
            for d in (0., .015, .03, .045):
                if d > L:
                    break
                q_xy = xy + dvec / (L + 1e-9) * d
                zc = _surface_z(sc, q_xy, w=1)
                zq = (zc if zc is not None else z + p['seat_press_into']) - p['seat_press_into'] - .005 * rnd
                zq = max(zq, sc['table_z'] + sc['_floor0'] + a['hmax'] - .004)
                for arm in _arm_order(io, q_xy, q_xy):
                    try:
                        res = _press_at(ctx, sc, arm, q_xy, zq, yaw)
                    except IKFailure:
                        res = 'press_motion_ik_fail'
                        mv.home()
                    if res != 'press_ik_fail':
                        log.append(dict(tool=i, arm=arm, raise_=round(rz, 4), d=d, err=res))
                        acted = True
                        break
                if res != 'press_ik_fail':
                    break
            if res == 'press_ik_fail':
                log.append(dict(tool=i, cause='press_ik_fail'))
        if not acted:
            break
        sc = _scan(ctx, f'seat_{rnd}')
        ctx.facts['scan'] = sc
    sc.pop('_assign', None)
    sc.pop('_floor0', None)
    ctx.log('lean_seat_fix', rounds=log)
    return log

def _wrist_box(ctx, sc):
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    box = sc['box']
    bxy = np.asarray(box['center'], float)
    order = sorted(io.arms, key=lambda a: abs(io.base_transform(a)[0, 3] - bxy[0]))
    tz = sc['table_z']
    log = dict(tried=[])
    for arm in order:
        out = bxy - io.base_transform(arm)[:3, 3][:2]
        out = out / max(np.linalg.norm(out), 1e-6)
        perp = np.array([-out[1], out[0]])
        cands = [(h, tilt, c) for h, tilt in p['wrist_box_views'] for c in (perp, -perp)]
        T, used = None, None
        for h, tilt, c in cands:
            R = _rot(c, out, tilt)
            xy = bxy - h * np.tan(np.radians(tilt)) * out
            Tc = pose(R, [xy[0], xy[1], tz + .03 + h])
            try:
                mv.ik(arm, Tc, io.joints(arm))
            except IKFailure:
                continue
            T, used = Tc, [h, tilt, np.round(c, 2).tolist()]
            break
        if T is None:
            log['tried'].append([arm, 'ik'])
            continue
        dz = used
        try:
            mv.move_pose(arm, T, 1)
        except IKFailure:
            log['tried'].append([arm, used, 'move_ik'])
            mv.home([arm])
            continue
        try:
            rec = ctx.perception._new_frame('box_wrist', wrist=arm)
            _note_cam(ctx, arm, rec)
            fw = dict(depth=rec['depth'], K=rec['K'], T_world_camera=rec['T_world_camera'], frame=rec['frame'])
            sw = TL.scan(fw, _hands(ctx), dict(_P(ctx), table_z_fixed=None))
        except Exception as exc:
            log['tried'].append([arm, dz, repr(exc)[:120]])
            mv.home([arm])
            continue
        mv.home([arm])
        inside = TL.box_maps(sc, _bm_params(ctx))['inside']
        ctx.facts['wrist_view'] = (arm, T.copy())
        ring = inside & ~ndimage.binary_erosion(inside, iterations=4) & np.isfinite(sw['rel'])
        if ring.sum() > 20:
            ctx.facts['rim_w'] = float(np.quantile(sw['rel'][ring], .9))
        inner = ndimage.binary_erosion(inside, iterations=2)
        ok = inner & np.isfinite(sw['rel'])
        cover = float(ok.sum() / max(inner.sum(), 1))
        log['tried'].append([arm, dz, round(cover, 3), round(float(sw['table_z']), 4)])
        if cover < p['wrist_box_cover']:
            continue
        rel_head, match_head = sc['rel'], sc['match']
        rel = sc['rel'].copy()
        rel[ok] = sw['rel'][ok]
        sc['rel'] = rel
        bmp = dict(_bm_params(ctx), cav_above_floor=p['wrist_cav_above_floor'])
        if p.get('wrist_refine_t'):
            bmp.update(prior=[dict(C1=np.asarray(m['C1'], float), dyaw=float(m['dyaw'])) for m in match_head],
                       prior_deg=p['wrist_prior_deg'], prior_r=p['wrist_prior_r'])
        try:
            match, bm = TL.match_slots(sc, bmp)
        except Exception as exc:
            sc['rel'] = rel_head
            log['tried'].append([arm, dz, 'match', repr(exc)[:120]])
            break
        if p.get('wrist_refine_t'):
            log['dC1'] = [round(float(np.linalg.norm(np.asarray(m['C1']) - np.asarray(m0['C1']))), 4)
                          for m, m0 in zip(match, match_head)]
        sc['match'], sc['bm'] = match, bm
        ctx.facts['bm_params_override'] = bmp
        ctx.facts['assign'] = [dict(center=np.asarray(t['center'], float), yaw=t['yaw'], dims=t['dims'], match=m,
                                    hmax=float(t['hmax']), F=TL.footprint(m, t['xy'], sc['rel'].shape))
                               for t, m in zip(sc['tools'], match)]
        ctx.facts['inside0'] = TL.box_maps(sc, bmp)['inside']
        log.update(used=[arm, dz], floor=round(float(bm['floor']), 4),
                   tools=[dict(center=np.round(t['center'], 4).tolist(), dyaw=round(float(np.degrees(m['dyaw'])), 1),
                               t=np.round(m['t'], 4).tolist(), fit=round(m['score'], 3))
                          for t, m in zip(sc['tools'], match)])
        ctx.log('lean_wrist_box', **log)
        return sc
    ctx.log('lean_wrist_box', **log)
    return sc


def _survey(ctx):
    p = _P(ctx)
    ctx.facts['mover'] = Mover(ctx, p)
    io = ctx.skills.io
    try:
        ctx.log('lean_robot', jaw_span={a: round(io.jaw_span(a), 4) for a in io.arms},
                bases={a: np.round(io.base_transform(a)[:3, 3], 3).tolist() for a in io.arms})
    except Exception as exc:
        ctx.log('lean_robot_info_failed', error=repr(exc))
    sc = _scan(ctx, 'survey')
    for k in range(int(p.get('survey_retries', 0))):
        if sc['box'] is None or len(sc['tools']) >= int(p['expect_tools']):
            break
        keep = {f: ctx.facts.pop(f, None) for f in ('assign', 'box0', 'inside0')}
        sc2 = _scan(ctx, f'survey_retry{k}')
        ctx.log('lean_survey_retry', k=k, n_before=len(sc['tools']), n_after=len(sc2['tools']))
        if len(sc2['tools']) > len(sc['tools']) and sc2['box'] is not None:
            sc = sc2
        else:
            ctx.facts.update(keep)
    if p.get('wrist_box') and sc['box'] is not None and sc['tools'] and sc.get('match') is not None:
        try:
            sc = _wrist_box(ctx, sc)
        except Exception as exc:
            ctx.log('lean_wrist_box_error', error=repr(exc)[:300])
            ctx.facts['mover'].home()
    if p.get('rgb_slots') and sc['box'] is not None and sc['tools'] and sc.get('match') is not None:
        try:
            _rgb_slots(ctx, sc)
        except Exception as exc:
            ctx.log('lean_rgb_slots_error', error=repr(exc)[:300])
    ctx.facts['scan'] = sc
    ctx.facts['survey_tools'] = [dict(t) for t in sc['tools']]
    if sc['box'] is not None:
        bm0 = TL.box_maps(sc, _bm_params(ctx))
        ctx.facts['floor0'] = float(bm0['floor'])
        wall = bm0['inside'] & ~ndimage.binary_erosion(bm0['inside'], iterations=4) & np.isfinite(sc['rel'])
        if wall.sum() > 20:
            ctx.facts['rim'] = float(np.quantile(sc['rel'][wall], .9))
    ev = dict(box=sc['box'] is not None, tools=len(sc['tools']))
    if sc['box'] is None or not sc['tools']:
        return NodeResult(UNKNOWN, 'scene_not_parsed', ev)
    return NodeResult(PASS, None, ev)


def _rgb_slots(ctx, sc):
    p = _P(ctx)
    frame = ctx.perception._last
    rb = TL.rgb_box(frame, sc['table_z'], p['rgb_rim'])
    log = dict(frame=frame['frame'])
    if rb is not None:
        ctx.facts['rgb_box_c'] = np.asarray(rb['c'], float).copy()
    if rb is None:
        ctx.log('lean_rgb_slots', **log, used=False, why='no_blob')
        return
    off = rb['c'] - np.asarray(sc['box']['center'], float) - np.asarray(p['rgb_box_off'], float)
    log.update(c=np.round(rb['c'], 4).tolist(), width=round(rb['width'], 4), npx=rb['npx'],
               off=np.round(off, 4).tolist())
    if not (p['rgb_width'][0] <= rb['width'] <= p['rgb_width'][1]) or np.max(np.abs(off)) > p['rgb_box_tol']:
        ctx.log('lean_rgb_slots', **log, used=False, why='implausible')
        return
    cls = [tool_class(t) for t in sc['tools']]
    match = sc['match']
    changed = []
    for k, (t, m) in enumerate(zip(sc['tools'], match)):
        c = cls[k]
        if cls.count(c) != 1 or c not in p['rgb_slot_tmpl']:
            continue
        tgt = rb['c'] + np.asarray(p['rgb_slot_tmpl'][c], float)
        dyaw = np.radians(float(p['rgb_dyaw']))
        R = _rz(dyaw)[:2, :2]
        C0 = np.asarray(m['C0'], float)
        C1 = tgt - R @ (np.asarray(t['center'], float) - C0)
        changed.append(dict(cls=c, dC1=round(float(np.linalg.norm(C1 - np.asarray(m['C1'], float))), 4),
                            ddyaw=round(float(np.degrees(m['dyaw'] - dyaw)), 1)))
        match[k] = dict(m, C1=C1, t=C1 - C0, dyaw=dyaw, same_spot=[], rgb=True)
    sc['match'] = match
    ctx.facts['assign'] = [dict(center=np.asarray(t['center'], float), yaw=t['yaw'], dims=t['dims'], match=m,
                                hmax=float(t['hmax']), F=TL.footprint(m, t['xy'], sc['rel'].shape))
                           for t, m in zip(sc['tools'], match)]
    ctx.log('lean_rgb_slots', **log, used=True, tools=changed)


def TL_class(tool):
    return tool_class(tool)


def tool_class(tool):
    """Coarse class from the observed top-view footprint only (length x width)."""
    L, Wd = tool['dims']
    if L < .09:
        return 'compact'
    if L > .19:
        return 'longest'
    return 'slim' if Wd < .046 else 'medium'


def _key(tool):
    return tuple(np.round(tool['center'], 2).tolist())


def _relocate_tape(ctx, sc, k):
    p, io = _P(ctx), ctx.skills.io
    tool = sc['tools'][k]
    c = np.asarray(tool['center'], float)
    box = sc['box']
    half = .5 * np.asarray(box['dims']).max()
    drops = []
    for arm in _arm_order(io, c, c):
        b = io.base_transform(arm)[:3, 3][:2]
        u = (b - c) / max(np.linalg.norm(b - c), 1e-6)
        for d in p['reloc_d']:
            for ang in (0., 30., -30.):
                cs, sn = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                xy = c + d * np.array([cs * u[0] - sn * u[1], sn * u[0] + cs * u[1]])
                if not (-.48 < xy[0] < .48 and -.30 < xy[1] < .15):
                    continue
                if np.max(np.abs(xy - box['center'])) < half + .05 or not _table_free(sc, xy, p['stray_free_r']):
                    continue
                drops.append(xy)
    if not drops:
        return False, 'reloc_no_spot', dict(center=np.round(c, 3).tolist())
    return recover_stray(ctx, sc, tool, drops=drops, release=p['reloc_release'])


def _try_stray(ctx, sc, history):
    """Recover one stray (tool resting on / against the toolbox rim) when no regular tool is left to try."""
    p, mv = _P(ctx), ctx.facts['mover']
    if not sc.get('strays') or ctx.facts.get('stray_n', 0) >= int(p['stray_max']):
        return False
    if ctx.remaining_actions() < int(p['stray_cost']) + mv.home_cost():
        history.append(dict(cause='stray_budget', remaining=ctx.remaining_actions()))
        return False
    ctx.facts['stray_n'] = ctx.facts.get('stray_n', 0) + 1
    try:
        ok, cause, ev = recover_stray(ctx, sc, sc['strays'][0], top=ctx.facts['stray_n'] >= 2)
    except IKFailure as exc:
        ok, cause, ev = False, 'stray_ik_failure_in_motion', dict(diag=str(exc.diagnostics)[:300])
        mv.home()
    rec = dict(stray=True, ok=ok, cause=cause, ev=ev)
    history.append(rec)
    ctx.log('lean_stray', **rec)
    return bool(ev.get('actions'))


def _wrap(a):
    return float(np.angle(np.exp(1j * a)))


def _tool_tilt(t, q, rel1, N):
    """Tilt of a placed tool (observed only): its survey height profile (lying flat on the table) mapped by the
    silhouette match q onto the new head map; the residual new - survey height is fit with a plane (robust).
    Returns (tilt_deg, uphill unit xy in world, n) or None. Seated tools: compact 2-7 deg, hammer <= 3 deg;
    a tape resting on its pocket edge 28-37 deg, a hammer rolled onto its pocket ridge 11-18 deg."""
    m = t['mask']
    er = ndimage.binary_erosion(np.pad(m, 1), iterations=1)[1:-1, 1:-1]
    rr, cc = np.nonzero(er)
    if len(rr) < 30:
        return None
    xy0 = np.stack([TL.cell_xy(t['r0'] + r, t['c0'] + c) for r, c in zip(rr, cc)])
    h0 = t['prof'][rr, cc]
    idx = np.array([TL.cell(x) for x in TL.rigid(q, xy0)])
    ok = (idx[:, 0] >= 0) & (idx[:, 0] < rel1.shape[0]) & (idx[:, 1] >= 0) & (idx[:, 1] < rel1.shape[1])
    idx, h0, xy0 = idx[ok], h0[ok], xy0[ok]
    h1 = rel1[idx[:, 0], idx[:, 1]]
    k = np.isfinite(h1) & N[idx[:, 0], idx[:, 1]] & (h0 > .003)
    if k.sum() < 30:
        return None
    u = np.array([np.cos(t['yaw']), np.sin(t['yaw'])])
    v = np.array([-u[1], u[0]])
    d = xy0[k] - np.asarray(t['center'])
    A = np.stack([np.ones(k.sum()), d @ u, d @ v], 1)
    r = h1[k] - h0[k]
    w = np.ones(len(r), bool)
    for _ in range(3):
        x = np.linalg.lstsq(A[w], r[w], rcond=None)[0]
        e = r - A @ x
        s_ = max(1.4826 * float(np.median(np.abs(e[w]))), .001)
        w = np.abs(e) < 2.5 * s_
        if w.sum() < 20:
            return None
    g = _rz(q['dyaw'])[:2, :2] @ (x[1] * u + x[2] * v)
    n = float(np.linalg.norm(g))
    return float(np.degrees(np.arctan(n))), g / max(n, 1e-9), int(w.sum())


def _place_check(ctx, sc0, sc1, i):
    """Where did the tool just released into its pocket actually come to rest (observed only)? New cells of the
    head height map (sc1 vs the scan before this placement, sc0) near the tool's survey target footprint are
    matched with its survey silhouette (yaw + offset); margin = toolbox rim height - the tool's top. Seated tools
    lie >= 0.6 cm below the rim (32 runs); a tool on a ridge, a wall or a neighbour sticks out above it."""
    p = _P(ctx)
    assign, tools = ctx.facts.get('assign') or [], ctx.facts.get('survey_tools') or []
    rim = ctx.facts.get('rim')
    if i is None or i >= len(assign) or i >= len(tools) or rim is None:
        return None
    a, t = assign[i], tools[i]
    d = np.nan_to_num(sc1['rel'], nan=-1.) - np.nan_to_num(sc0['rel'], nan=-1.)
    N = (d > .006) & ndimage.binary_dilation(a['F'], iterations=int(p['fix_dil'])) & np.isfinite(sc1['rel'])
    if N.sum() < .4 * t['n']:
        return dict(cause='few_cells', n=int(N.sum()))
    q = TL.match_to_footprint(sc1, t, N, yaw_step_deg=2.)
    if q is None:
        return dict(cause='no_pose', n=int(N.sum()))
    m = a['match']
    C1 = np.asarray(m['C1'], float)
    if tool_class(t) == 'longest' and p['long_back']:
        C1 = C1 - (_rz(m['dyaw'])[:2, :2] @ _heavy_dir(t)) * float(p['long_back'])
    top = float(np.quantile(sc1['rel'][N], .995))
    dl = _wrap(q['dyaw'] - m['dyaw'])
    if tool_class(t) == 'compact':
        dl = float((dl + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    elif p.get('fix_yaw_mod_pi'):
        dl = float((dl + np.pi / 2) % np.pi - np.pi / 2)
    out = dict(cls=tool_class(t), n=int(N.sum()), q=q, C1=C1, dl=dl,
               err=float(np.linalg.norm(np.asarray(q['C1'], float) - C1)), margin=float(rim - top))
    tthr = (p.get('fix_tilt_cls') or {}).get(out['cls'])
    tl = None
    if tthr is not None:
        try:
            tl = _tool_tilt(t, q, sc1['rel'], N)
        except Exception:
            tl = None
    if tl is not None:
        out['tilt'], out['uphill'] = tl[0], tl[1]
    thr = (p['fix_margin_cls'] or {}).get(out['cls'], .004)
    out['why'] = [w for w, bad in (('margin', out['margin'] < thr),
                                   ('yaw', abs(np.degrees(out['dl'])) > p['fix_dyaw_deg']),
                                   ('offset', out['err'] > p['fix_err']),
                                   ('tilt', tthr is not None and out.get('tilt', 0.) > tthr)) if bad
                  and w not in (p.get('fix_ignore') or ())]
    return out


def _fix_move(ctx, sc, i, chk, n=0, rec=None):
    """Grip the tool where it is now and move it by the observed error back to its intended pose: the release
    pose Pl recorded for it is carried along the error (rotation dl about the tool's target center, then the
    observed offset) to find the original grip point on the tool now; open hand straight down there, close,
    lift above the pocket relief, move to Pl (xy and yaw), lower to the release height, open, retreat."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    if rec is None:
        rec = (ctx.facts.get('placed') or {}).get(i)
    if rec is None:
        return 'no_record'
    if abs(np.degrees(chk['dl'])) > p['fix_max_dyaw_deg']:
        return 'turn_too_large'
    arm, Pl0 = rec['arm'], rec['Pl']
    Pl = Pl0.copy()
    shift = None
    if 'tilt' in (chk.get('why') or []) and chk.get('cls') == 'compact' and chk.get('uphill') is not None:
        shift = -np.asarray(chk['uphill'], float) * float(p['fix_tilt_shift']) * (n + 1)
        Pl[:2, 3] += shift
    Rd = _rz(chk['dl'])
    G = Pl0.copy()
    G[:3, :3] = Rd @ Pl0[:3, :3]
    G[:2, 3] = np.asarray(chk['q']['C1'], float) + Rd[:2, :2] @ (Pl0[:2, 3] - chk['C1'])
    zs = _surface_z(sc, G[:2, 3], w=1)
    if chk.get('pts') is not None:
        pts = chk['pts']
        near = pts[np.linalg.norm(pts[:, :2] - G[:2, 3], axis=1) < .012]
        if len(near) >= 5:
            zs = float(np.quantile(near[:, 2], .9))
    graise = 0. if zs is None else float(np.clip(zs - rec['top_seat'], 0., p['fix_max_raise']))
    G[2, 3] = rec['z_seat'] + graise
    D = Pl.copy()
    D[2, 3] = max(Pl[2, 3], rec['z_seat'] + p['release_gap'])
    R = D.copy()
    R[2, 3] += p['retreat']
    sol = None
    for up_dz, lift in ((.07, p['fix_lift']), (.045, p['fix_lift']), (.045, .015), (.03, .01)):
        up = G.copy()
        up[2, 3] += up_dz
        zl = max(G[2, 3], Pl[2, 3]) + lift
        L1 = G.copy()
        L1[2, 3] = zl
        L2 = Pl.copy()
        L2[2, 3] = zl
        try:
            q_up = mv.ik(arm, up, io.q[arm])
            for T in (G, L1, L2, D):
                mv.ik(arm, T, q_up)
        except IKFailure:
            continue
        sol = (up_dz, lift)
        break
    if sol is None:
        return 'fix_ik_fail'
    a0 = io.action_count
    mv.joint_move({arm: q_up}, {arm: 1}, vmax=p['vmax'])
    mv.line(arm, G, 1, pieces=2, vmax=p['vmax_fine'])
    mv.hold(p['close_actions'], {arm: 0})
    if not _held(ctx, arm):
        mv.hold(p['open_actions'], {arm: 1})
        mv.move_pose(arm, up, 1)
        mv.home([arm])
        return dict(empty=True, graise=round(graise, 4), act=io.action_count - a0)
    mv.line(arm, L1, 0, pieces=1, vmax=p['vmax_lift'])
    mv.hold(2, {arm: 0})
    mv.line(arm, L2, 0, pieces=3, vmax=p['vmax_fine'])
    mv.line(arm, D, 0, pieces=1, vmax=p['vmax_fine'])
    held = _held(ctx, arm)
    mv.hold(p['open_actions'], {arm: 1})
    try:
        mv.move_pose(arm, R, 1)
    except IKFailure:
        pass
    mv.home([arm])
    return dict(arm=arm, graise=round(graise, 4), held=held, act=io.action_count - a0, up_lift=sol,
                shift=None if shift is None else np.round(shift, 4).tolist())


def _press_tilted(ctx, sc, i, chk, n=0):
    """A tape lying tilted 25-40 deg in its pocket (high side leaning on the pocket edge): gripping it again
    grips it tilted and puts it back tilted (302/310/339: 2 regrips each, tilt unchanged). Instead press its high
    side down with the closed fingertips to the height its top has when seated flat."""
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    t = (ctx.facts.get('survey_tools') or [])[i]
    a = ctx.facts['assign'][i]
    floor0 = ctx.facts.get('floor0', sc['bm']['floor'] if sc.get('bm') else 0.)
    z = float(sc['table_z'] + floor0 + t['hmax'] - p['tilt_press_into'] - .002 * n)
    yaw = float(a['yaw'] + a['match'].get('dyaw', 0.))
    c = np.asarray(chk['q']['C1'], float)
    up = np.asarray(chk['uphill'], float)
    for d in (p['tilt_press_d'] if n == 0 else tuple(p['tilt_press_d2'])):
        xy = c + up * d
        for arm in _arm_order(io, xy, xy):
            try:
                res = _press_at(ctx, sc, arm, xy, z, yaw)
            except IKFailure:
                res = 'press_motion_ik_fail'
                mv.home()
            if isinstance(res, dict):
                res.update(arm=arm, d=d, z=round(z, 4))
                return res
    return 'press_ik_fail'


def _fix_after_place(ctx, sc0, sc, it, n_left):
    """Check the tool placed last; while it is not seated (sticks above the rim / turned / off), grip it again
    where it lies and move it back by the observed error. Returns the latest scan."""
    p, mv = _P(ctx), ctx.facts['mover']
    i = ctx.facts.get('last_placed')
    if i is None or sc.get('box') is None:
        return sc
    log = []
    for n in range(int(p['fix_max']) + 1):
        chk = _place_check(ctx, sc0, sc, i)
        if chk is None:
            break
        row = {k: v for k, v in chk.items() if k not in ('q', 'uphill')}
        if 'tilt' in row:
            row['tilt'] = round(float(row['tilt']), 1)
            row['uphill'] = np.round(chk['uphill'], 2).tolist()
        for k in ('margin', 'err', 'dl'):
            if k in row:
                row[k] = round(float(np.degrees(row[k]) if k == 'dl' else row[k]), 4)
        row['C1'] = np.round(chk['C1'], 4).tolist() if 'C1' in chk else None
        log.append(row)
        if chk.get('why') and chk.get('cls') in (p.get('fix_skip_cls') or ()):
            log.append(dict(skip='cls'))
            break
        if not chk.get('why') or n == int(p['fix_max']):
            break
        if ctx.remaining_actions() < int(p['fix_cost']) + n_left * int(p['attempt_cost']) + mv.home_cost():
            log.append(dict(cause='fix_budget', remaining=ctx.remaining_actions()))
            break
        try:
            if (p.get('tilt_press') and n < int(p['tilt_press_rounds']) and chk.get('cls') == 'compact'
                    and 'tilt' in chk['why'] and chk.get('uphill') is not None):
                rs = _press_tilted(ctx, sc, i, chk, n)
                if not isinstance(rs, dict):
                    log.append(dict(press=rs))
                    rs = _fix_move(ctx, sc, i, chk, n)
            else:
                rs = _fix_move(ctx, sc, i, chk, n)
        except IKFailure:
            rs = 'fix_motion_ik_fail'
            mv.home()
        log.append(dict(fix=rs))
        if not isinstance(rs, dict):
            break
        sc = _scan(ctx, f'fix_{it}_{n}')
        ctx.facts['scan'] = sc
    ctx.log('lean_place_fix', tool=int(i), rounds=log)
    return sc


API_NAMES = dict(longest='claw hammer (black/steel, the longest tool)', slim='adjustable wrench (silver/black)',
                 medium='pliers (yellow-black handles)', compact='tape measure (small yellow block)')
API_STATES = ('seated', 'misplaced_in_box', 'on_table', 'in_gripper', 'not_visible')
API_IMAGE_CONTRACT = (
    'Image contract: exactly ONE image is supplied (the file listed below); open it with the Read tool. No '
    'other tool or file is available: do not run commands and do not crop, enlarge or save copies.')


def _api_px(f, X):
    """World points (n,3) -> pixel (u, v) in the head frame f (inverse of TL.world_points)."""
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    cam = (np.atleast_2d(X) - T[:3, 3]) @ T[:3, :3]
    d = -cam[:, 2]
    return np.stack((K[0, 0] * cam[:, 0] / d + K[0, 2], K[1, 1] * (-cam[:, 1]) / d + K[1, 2]), 1)


def _api_review(ctx, sc, tag):
    from PIL import Image
    p = _P(ctx)
    n = ctx.facts.get('api_calls', 0)
    if n >= int(p['api_max_calls']) or sc.get('box') is None:
        return None
    f = ctx.perception._last
    box = sc['box']
    c, h = np.asarray(box['center'], float), .5 * np.asarray(box['dims'], float).max() + float(p['api_margin'])
    z = sc['table_z'] + float(ctx.facts.get('rim') or .045)
    corners = np.array([[c[0] + sx * h, c[1] + sy * h, zz] for sx in (-1, 1) for sy in (-1, 1)
                        for zz in (sc['table_z'], z)])
    uv = _api_px(f, corners)
    rgb = f['rgb']
    H, W = rgb.shape[:2]
    x0, y0 = int(max(0, np.floor(uv[:, 0].min()))), int(max(0, np.floor(uv[:, 1].min())))
    x1, y1 = int(min(W, np.ceil(uv[:, 0].max()))), int(min(H, np.ceil(uv[:, 1].max())))
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None
    up = float(p['api_up'])
    Sw, Sh = int((x1 - x0) * up), int((y1 - y0) * up)
    big = Image.fromarray(np.ascontiguousarray(rgb[y0:y1, x0:x1])).resize((Sw, Sh), Image.BICUBIC)
    path = ctx.perception.out / f'api_review_{n + 1:02d}_{tag}.png'
    big.save(path)
    ctx.facts['api_calls'] = n + 1
    names = '; '.join(f'"{k}" = {v}' for k, v in API_NAMES.items())
    prompt = (
        f'The attached image ({Sw}x{Sh} px) is an enlarged view from a camera above and in front of a table. '
        'It shows a dark teal plastic toolbox insert with four tool-shaped pockets (one each for a claw hammer, an '
        'adjustable wrench, a pair of pliers and a tape measure). A robot is putting the four tools into their '
        'pockets. Tools: ' + names + '.\n'
        'For EACH of the four tools report its state:\n'
        ' "seated": it lies flat down inside its own matching pocket (only its top surface visible, roughly level '
        'with or below the box rim, outline aligned with the pocket);\n'
        ' "misplaced_in_box": it is in/on the toolbox but NOT properly in its own pocket: lying diagonally across '
        'pockets or dividers, resting on the rim or a divider, partly hanging over the box wall, in the wrong pocket, '
        'standing up, or clearly tilted/raised;\n'
        ' "on_table": lying on the table outside the toolbox;\n'
        ' "in_gripper": held by a robot gripper;\n'
        ' "not_visible": not in the image.\n'
        f'For every visible tool give a tight bounding box [x0, y0, x1, y1] in image pixels (0..{Sw - 1}, 0..{Sh - 1}) '
        'around the WHOLE tool.\n'
        'Return JSON only: {"tools": {"longest": {"state": ..., "box": [..] or null}, "slim": {...}, "medium": {...}, '
        '"compact": {...}}, "notes": "few words"}.\n' + API_IMAGE_CONTRACT)
    try:
        ans = ctx.agent.ask('toolbox_review', prompt, images=[str(path)],
                            schema={'type': 'object', 'required': ['tools']})
    except Exception as exc:
        ctx.log('api_review', tag=tag, error=f'{type(exc).__name__}: {exc}'[:200])
        return None
    out, rows = {}, {}
    for k, v in (ans.get('tools') or {}).items():
        if k not in API_NAMES or not isinstance(v, dict):
            continue
        st = v.get('state') if v.get('state') in API_STATES else 'not_visible'
        b = None
        try:
            bb = np.asarray(v.get('box'), float)
            if bb.shape == (4,) and bb[0] < bb[2] and bb[1] < bb[3]:
                b = [x0 + bb[0] / up, y0 + bb[1] / up, x0 + bb[2] / up, y0 + bb[3] / up]
        except (TypeError, ValueError):
            b = None
        out[k] = (st, b)
        rows[k] = dict(state=st, box=None if b is None else np.round(b, 1).tolist())
    ctx.log('api_review', tag=tag, frame=f['frame'], crop=[x0, y0, x1, y1], tools=rows, notes=str(ans.get('notes'))[:200])
    return out


def _api_check(ctx, sc, i, b):
    """SAM3 mask of tool i inside pixel box b -> its height-map cells -> survey silhouette pose -> error vs its
    pocket target (same fields as _place_check). None when the mask is unusable."""
    p = _P(ctx)
    f = ctx.perception._last
    t, a = ctx.facts['survey_tools'][i], ctx.facts['assign'][i]
    try:
        mask, score, _prov = ctx.perception.segmenter.segment(f['png'], f['rgb_sha256'], b)
    except Exception as exc:
        return dict(cause='sam_error', error=str(exc)[:120])
    if score < .5 or mask.sum() < 30:
        return dict(cause='sam_weak', score=round(float(score), 3))
    mask = ndimage.binary_erosion(mask, iterations=1)
    P = TL.world_points(f)[mask]
    P = P[np.isfinite(P).all(1)]
    P = P[P[:, 2] > sc['table_z'] + .004]
    N = np.zeros(sc['rel'].shape, bool)
    for x in P:
        r, c = TL.cell(x[:2])
        if 0 <= r < N.shape[0] and 0 <= c < N.shape[1]:
            N[r, c] = True
    N = ndimage.binary_closing(N, iterations=1) & np.isfinite(sc['rel'])
    if N.sum() < float(p['api_min_frac']) * t['n']:
        return dict(cause='few_cells', n=int(N.sum()), need=int(t['n']))
    q = TL.match_to_footprint(sc, t, N, yaw_step_deg=2.)
    if q is None:
        return dict(cause='no_pose', n=int(N.sum()))
    m = a['match']
    C1 = np.asarray(m['C1'], float)
    if tool_class(t) == 'longest' and p['long_back']:
        C1 = C1 - (_rz(m['dyaw'])[:2, :2] @ _heavy_dir(t)) * float(p['long_back'])
    dl = _wrap(q['dyaw'] - m['dyaw'])
    if tool_class(t) == 'compact':
        dl = float((dl + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    elif p.get('fix_yaw_mod_pi'):
        dl = float((dl + np.pi / 2) % np.pi - np.pi / 2)
    top = float(np.quantile(sc['rel'][N], .995))
    return dict(cls=tool_class(t), n=int(N.sum()), q=q, C1=C1, dl=dl, sam=round(float(score), 3), pts=P,
                err=float(np.linalg.norm(np.asarray(q['C1'], float) - C1)),
                margin=float((ctx.facts.get('rim') or .045) - top))


def _api_fix(ctx, sc, tag, only=None):
    p, mv = _P(ctx), ctx.facts['mover']
    if not p.get('api_review') or not ctx.facts.get('assign') or not ctx.facts.get('survey_tools'):
        return sc
    for rnd in range(int(p['api_rounds'])):
        if ctx.remaining_actions() < int(p['fix_cost']) + mv.home_cost():
            ctx.log('api_fix', tag=tag, round=rnd, cause='budget', remaining=ctx.remaining_actions())
            return sc
        rv = _api_review(ctx, sc, f'{tag}_{rnd}')
        if not rv:
            return sc
        st = {i: rv.get(tool_class(t), ('', None)) for i, t in enumerate(ctx.facts['survey_tools'])}
        cand = [i for i in st if st[i][0] == 'misplaced_in_box' and st[i][1] is not None and (only is None or i in only)]
        cand += [i for i in st if st[i][0] == 'seated' and st[i][1] is not None and (only is None or i in only)
                 and p.get('api_check_seated')]
        moved = False
        for i in cand:
            if ctx.remaining_actions() < int(p['fix_cost']) + mv.home_cost():
                break
            chk = _api_check(ctx, sc, i, rv[tool_class(ctx.facts['survey_tools'][i])][1])
            row = {k: (round(float(np.degrees(v)), 1) if k == 'dl' else round(float(v), 4) if isinstance(v, float) else v)
                   for k, v in chk.items() if k not in ('q', 'C1', 'pts')}
            if 'q' not in chk:
                ctx.log('api_fix', tag=tag, round=rnd, tool=i, check=row)
                continue
            if st[i][0] == 'seated' and chk['err'] < p['api_seated_err']:
                continue
            if (chk['err'] < p['api_ok_err'] and abs(np.degrees(chk['dl'])) < p['api_ok_deg']
                    and chk['margin'] > p['api_ok_margin']):
                ctx.log('api_fix', tag=tag, round=rnd, tool=i, check=row, skip='geometry_ok')
                continue
            rec = (ctx.facts.get('placed') or {}).get(i) or (ctx.facts.get('drop_rec') or {}).get(i)
            try:
                rs = _fix_move(ctx, sc, i, chk, rec=rec)
            except IKFailure:
                rs = 'fix_motion_ik_fail'
                mv.home()
            ctx.log('api_fix', tag=tag, round=rnd, tool=i, check=row, fix=rs)
            if isinstance(rs, dict):
                moved = True
                break
        if not moved:
            return sc
        sc = _scan(ctx, f'api_{tag}_{rnd}')
        ctx.facts['scan'] = sc
    return sc


def _store(ctx):
    p, io, mv = _P(ctx), ctx.skills.io, ctx.facts['mover']
    sc = ctx.facts['scan']
    history, attempts, skipped = [], {}, []
    for it in range(12):
        if sc['box'] is None:
            break
        if not sc['tools'] or sc['match'] is None:
            if sc['tools'] or not _try_stray(ctx, sc, history):
                break
            sc = _scan(ctx, f'verify_{it}')
            ctx.facts['scan'] = sc
            continue
        only = p.get('only')
        todo = [k for k, tool in enumerate(sc['tools'])
                if not any(np.linalg.norm(np.subtract(_key(tool), s)) < .03 for s in skipped)
                and (not only or tool_class(tool) in only)]
        if not todo:
            if _try_stray(ctx, sc, history):
                sc = _scan(ctx, f'verify_{it}')
                ctx.facts['scan'] = sc
                continue
            break
        need = int(p['attempt_cost']) + mv.home_cost()
        if ctx.remaining_actions() < need:
            history.append(dict(cause='budget_reserve', remaining=ctx.remaining_actions()))
            break
        todo.sort(key=lambda k: -sc['match'][k]['score'])
        acted = False
        deferred = []

        def run(k, plan):
            ctx.facts['last_placed'] = None
            tool = sc['tools'][k]
            key = _key(tool)
            attempts[key] = attempts.get(key, 0) + 1
            try:
                ok, cause, ev = execute(ctx, sc, k, plan)
            except IKFailure as exc:
                ok, cause, ev = False, 'ik_failure_in_motion', dict(diag=str(exc.diagnostics)[:300])
                mv.home()
            rec = dict(tool=np.round(tool['center'], 3).tolist(), dims=np.round(tool['dims'], 3).tolist(),
                       fit=round(sc['match'][k]['score'], 3), ok=ok, cause=cause, ev=ev)
            history.append(rec)
            ctx.log('lean_attempt', **rec)
            if attempts[key] >= int(p['max_tool_attempts']):
                skipped.append(key)
        for k in todo:
            tool = sc['tools'][k]
            dest = TL.rigid(sc['match'][k], tool['center'])
            plan, diag = plan_tool(ctx, sc, k, _arm_order(io, tool['center'], dest))
            m0 = sc['match'][k]
            alts, late = list(m0.get('same_spot', [])), []
            if tool_class(tool) == 'compact':
                tol = np.radians(p['compact_alt_tol_deg'])
                late = [a for a in alts if abs((a['dyaw'] - m0['dyaw'] + np.pi / 4) % (np.pi / 2) - np.pi / 4) >= tol]
                alts = [a for a in alts if abs((a['dyaw'] - m0['dyaw'] + np.pi / 4) % (np.pi / 2) - np.pi / 4) < tol]
                have = [a['dyaw'] for a in alts]
                for kq in (1, -1, 2):
                    dy = _wrap(m0['dyaw'] + kq * np.pi / 2)
                    if all(abs(_wrap(dy - h)) > tol for h in have):
                        alts.append(dict(C1=m0['C1'], dyaw=dy, score=m0['score']))
                        have.append(dy)
            if plan is None and tool_class(tool) == 'compact' and p.get('compact_low_first'):
                plan, diag = plan_tool(ctx, sc, k, _arm_order(io, tool['center'], dest), low=True)
                ctx.log('lean_low_plan', tool=np.round(tool['center'], 3).tolist(), planned=plan is not None, first=True)
                for low in (False, True):
                    if plan is not None:
                        break
                    plan, diag = plan_tool(ctx, sc, k, _arm_order(io, tool['center'], dest), low=low, swap=True)
                    ctx.log('lean_swap_plan', tool=np.round(tool['center'], 3).tolist(), low=low, planned=plan is not None)
            for alt in alts:
                if plan is not None:
                    break
                sc['match'][k] = dict(m0, C1=alt['C1'], t=alt['C1'] - m0['C0'], dyaw=alt['dyaw'], score=alt['score'])
                plan, diag = plan_tool(ctx, sc, k, _arm_order(io, tool['center'], dest))
                ctx.log('lean_alt_yaw', tool=np.round(tool['center'], 3).tolist(),
                        dyaw=round(float(np.degrees(alt['dyaw'])), 1), planned=plan is not None)
            if plan is None:
                sc['match'][k] = m0
                plan, diag = plan_tool(ctx, sc, k, _arm_order(io, tool['center'], dest), low=True)
                ctx.log('lean_low_plan', tool=np.round(tool['center'], 3).tolist(), planned=plan is not None)
            for alt in late:
                if plan is not None:
                    break
                sc['match'][k] = dict(m0, C1=alt['C1'], t=alt['C1'] - m0['C0'], dyaw=alt['dyaw'], score=alt['score'])
                plan, diag = plan_tool(ctx, sc, k, _arm_order(io, tool['center'], dest))
                ctx.log('lean_alt_yaw', tool=np.round(tool['center'], 3).tolist(), late=True,
                        dyaw=round(float(np.degrees(alt['dyaw'])), 1), planned=plan is not None)
            if plan is None:
                sc['match'][k] = m0
            if plan is None and p['hang'] and tool['dims'][0] >= p['small_tool_len']:
                ctx.log('lean_hang_plan_failed', tool=np.round(tool['center'], 3).tolist(),
                        **{k2: str(v) for k2, v in diag.items()})
                plan, diag = plan_tool(ctx, sc, k, _arm_order(io, tool['center'], dest), hang=False)
            if (plan is not None and p.get('tape_relocate') and tool_class(tool) == 'compact'
                    and abs(_wrap(sc['match'][k]['dyaw'] - m0['dyaw'])) > np.radians(45)
                    and ctx.facts.get('reloc_n', 0) < 1):
                ctx.facts['reloc_n'] = ctx.facts.get('reloc_n', 0) + 1
                sc['match'][k] = m0
                ctx.facts['last_placed'] = None
                try:
                    ok, cause, ev = _relocate_tape(ctx, sc, k)
                except IKFailure as exc:
                    ok, cause, ev = False, 'reloc_ik_failure', dict(diag=str(exc.diagnostics)[:300])
                    mv.home()
                rec = dict(reloc=True, ok=ok, cause=cause, ev=ev)
                history.append(rec)
                ctx.log('lean_reloc', **rec)
                if ev.get('actions'):
                    acted = True
                    break
                plan, diag = plan_tool(ctx, sc, k, _arm_order(io, tool['center'], dest))
                for alt in alts + late:
                    if plan is not None:
                        break
                    sc['match'][k] = dict(m0, C1=alt['C1'], t=alt['C1'] - m0['C0'], dyaw=alt['dyaw'], score=alt['score'])
                    plan, diag = plan_tool(ctx, sc, k, _arm_order(io, tool['center'], dest))
            if plan is None:
                skipped.append(_key(tool))
                history.append(dict(tool=np.round(tool['center'], 3).tolist(), planned=False,
                                    **{k2: str(v) for k2, v in diag.items()}))
                ctx.log('lean_plan_failed', **history[-1])
                continue
            if (p['slide'] and tool['dims'][0] >= p['small_tool_len'] and plan['W'].get('slide') is None
                    and not plan.get('low')):
                deferred.append((k, plan))
                ctx.log('lean_slide_deferred', tool=np.round(tool['center'], 3).tolist(),
                        why=[str(r[-1]) for r in diag.get('rejects', []) if r[3] == 'slide'][-4:])
                continue
            run(k, plan)
            acted = True
            break
        if not acted and deferred:
            run(*deferred[0])
            acted = True
        if not acted and not _try_stray(ctx, sc, history):
            break
        sc0 = sc
        sc = _scan(ctx, f'verify_{it}')
        ctx.facts['scan'] = sc
        if acted and history and history[-1].get('cause') in (p.get('api_after') or ()):
            try:
                sc = _api_fix(ctx, sc, f'drop{it}')
            except Exception as exc:
                ctx.log('api_fix_error', error=repr(exc)[:300])
                ctx.facts['mover'].home()
            ctx.facts['scan'] = sc
        if acted and p['fix_place'] and history and history[-1].get('ok'):
            try:
                sc = _fix_after_place(ctx, sc0, sc, it, len(sc['tools'] or []))
            except Exception as exc:
                ctx.log('lean_place_fix_error', error=repr(exc)[:300])
                ctx.facts['mover'].home()
            ctx.facts['scan'] = sc
    left = len(sc['tools'] or [])
    if left == 0 and p.get('api_final'):
        try:
            sc = _api_fix(ctx, sc, 'final')
        except Exception as exc:
            ctx.log('api_fix_error', error=repr(exc)[:300])
            ctx.facts['mover'].home()
        ctx.facts['scan'] = sc
        left = len(sc['tools'] or [])
    if left == 0 and p.get('rv') and sc.get('box') is not None and ctx.facts.get('wrist_view'):
        try:
            history.append(dict(rv=_rv_stage(ctx, sc)))
        except Exception as exc:
            ctx.log('lean_rv_error', error=repr(exc)[:300])
            ctx.facts['mover'].home()
    if left == 0 and p.get('wrist_seat') and sc.get('box') is not None and ctx.facts.get('wrist_view'):
        try:
            history.append(dict(wrist_seat=_wrist_seat(ctx, sc)))
        except Exception as exc:
            ctx.log('lean_wrist_seat_error', error=repr(exc)[:300])
            ctx.facts['mover'].home()
    elif left == 0 and p['seat_fix'] and sc.get('box') is not None:
        try:
            history.append(dict(seat_fix=_seat_fix(ctx, sc)))
        except Exception as exc:
            ctx.log('lean_seat_fix_error', error=repr(exc)[:300])
    return NodeResult(PASS if left == 0 else FAIL, None if left == 0 else 'tools_left',
                      dict(history=history, tools_left=left))


def _home(ctx):
    mv = ctx.facts.get('mover')
    if mv is None:
        return NodeResult(UNKNOWN, 'no_mover')
    used = mv.home()
    err = {a: float(np.max(np.abs(ctx.skills.io.joints(a) - mv.home_q[a]))) for a in mv.home_q}
    return NodeResult(PASS, None, dict(actions=used, joint_err=err))


def build_graph(ctx):
    nodes = dict(survey=Node('survey', _survey, postcondition='toolbox and tools measured'),
                 store=Node('store', _store, postcondition='no tool left on the table'),
                 home=Node('home', _home, postcondition='both arms at start joints, grippers open'))
    edges = dict(survey={PASS: 'store', FAIL: 'home', UNKNOWN: 'home'},
                 store={PASS: 'home', FAIL: 'home', UNKNOWN: 'home'},
                 home={PASS: DONE, FAIL: DONE, UNKNOWN: DONE})
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 2)),
                 max_transitions=int(ctx.params.get('max_transitions', 6)),
                 description='lean act-observe-retry tool storing by silhouette-cavity matching')
