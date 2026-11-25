from __future__ import annotations

import math
import time

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult

from . import egg_perc as EP
from .motion import IKFailure, Mover, OutOfActions, down_frame, pose, tilted

TASK_ID = 'fill_egg_holder'

DEFAULTS = dict(
    joint_cap=.17, cart_piece=.05, park_mode='table', table_z_prior=.74,
    park_table_xyz=((.42, -.32, .97), (.45, -.28, .97), (.40, -.36, 1.0), (.48, -.25, 1.0), (.38, -.30, .95)),
    wrist_top_tol=.03, wrist_max_dist=.05, wood_off_max=.025, fuse_shift=.015, top_bias=.004, pre_look=False, sam3_wrist=True, sam3_endpoint='http://127.0.0.1:18891', sam3_timeout=20, sam3_min_score=.3, pre_max_dist=.02, pre_top_tol=.015, home_reserve_actions=60, park_raise=.06, park_swing=1.2,
    tilts=(0, 15, 30, 45), egg_half=.0175, grasp_below_top=.021, pre_above=.06, lift=.08,
    grasp_open=.065, close_actions=7, held_min=.004,
    carry_z=.17, retreat_z=.24, loaded_yaw_piece_deg=10., place_gap=.007, egg_len=.047, center_frac=.25,
    place_pitches=(90, 85, 80, 75, 70, 65, 55, 45, 35, 25), max_release_lift=.03, pitch_w=.08, max_stall=2, max_lean=20., cross_r=.09, holder_skip=.03, max_blocked=2, careful=False, careful_arms=('right',), careful_cap=.035, careful_close=14, careful_piece=.02, asym_tol=.004, recenter_tries=2, recenter_open=8, recenter_arms=('left', 'right'), view_above=.10, wrist_refine=True,
    grasp_shift_arm={}, lift_asym_tol=.006, unfill=True, verify_max=1, verify_min_left=90, narrow_tol=.0185, narrow_arms=(), putbacks=2, putback_min_left=220, putback_above=.003, place_center=True, max_lean_fallback=30., place_spins=(25., -25., 50., -50., 75., -75.), arm_r=.22, arm_margin=.008, arm_margin_finger=.0, arm_closed_finger=.019, arm_skip_r=.045, spin_lean_ok=10.,
    gv_center=False, gv_putback_tol=None, gv_putback_arms=('left', 'right'),
    gv_img=False, gv_img_rows=(.625, .917), gv_img_dark=45, gv_img_m_per_px=.0002, gv_img_held=False, gv_img_empty_px=100.,
    rel_slow=None, relay=False, relay_max=1, relay_min_left=250, relay_x=(-.25, .26, .03), relay_y=(-.37, .06, .03),
    relay_holder_m=.05, relay_egg_r=.07, relay_flat=.01, relay_top=.045, relay_drop=.01, relay_spots=12, free_cap=None, park_cap=.16,
    gv_obj_held=False, gv_obj_band=.3, gv_obj_area=12000, gv_obj_recheck=1,
    egg_len_min=.030, egg_len_max=.060, grasp_dyaws=(90., 67.5, 112.5), place_open=.050, release_wait=3, max_egg_attempts=8, loaded_cap=.065,
    finger_clear=.005, lid_closed_below=.11, lid_sweep=True, lid_sweep_margin=.012, lid_sweep_pad=.012, reuse_scan=True, reuse_egg_r=.03, reuse_top_max=.08, reuse_seat_top=.06, cross_fallback=False, cross_min_left=200,
    lid_fb_tol=None, regrasp=False, regrasp_max=1, regrasp_min_left=220, grasp_endpoint='http://127.0.0.1:18895', regrasp_tilt_max=45.,
    regrasp_open_pad=.016, regrasp_open_min=.046, regrasp_c_max=.025, regrasp_dyaw=(0., 180.), regrasp_dyaw_fb=None,
    regrasp_top_hm=False, regrasp_top_rim=.06, regrasp_carry_z=None, place_chk=(),
    place_fix=False, fix_view='out', fix_max=1, fix_near=.045, fix_long=.052, fix_long_max=.075, fix_off=.03, fix_top=1., fix_min_left=250,
    nudge=False, nudge_long=.048, nudge_off=.03, nudge_multi_long=.095, nudge_max=2, nudge_cost=45, nudge_z=.015, nudge_back=.012,
    nudge_stop=.008, nudge_clear=.02,
    lie_fix='', lie_area=6000, lie_aspect=1.15, lie_score=.5, lie_hole_r=.035, lie_max=2, lie_push_z=.012, lie_push_back=.012,
    lie_push_stop=0., lie_cost=45, lie_rg_min_left=150, lie_push_axis=False, lie_half=(.022, .03),
    lie_early=False, lie_total_max=2, lie_rounds=1,
    lie_press_top=.026, lie_press_depth=.006, lie_press_off=.0, lie_press_drag=.012, lie_press_sink=.006, lie_press_hold=2, lie_pca=False, lie_pca_z=.05, lie_shift=0., lie_shift_z=.008, lie_shift_a=.0235,
    grasp_off=0., grasp_off_frac=.22, pre_pitch=None, pitch_bias_arm={}, place_rad_shift_arm={}, desc_seg=None, gv_putback_pts={}, putback_look=False, putback_open_w=None, putback_back=None, recl_pts={}, recl_shift=.005, recl_open_w=.050, recl_open_n=3, recl_close=5, recl_min_left=150, arm_dist_bias={}, close_stage_arm={}, oc_carry_pts={}, oc_carry_cap=.035, oc_carry_ramp=0, tilt_look=(), tilt_r=.05,
    funnel=False, funnel_mode='squeeze', funnel_h=.062, funnel_max=2, funnel_cost=70, funnel_w=.044, funnel_squeezes=2,
    funnel_close=4, funnel_lift=.03, rel_squeeze=False, rel_squeeze_turn=True, rel_squeeze_lift=True,
    api_audit=False, api_drop=False, api_rounds=2, api_crop=80, api_up=4, api_max_calls=6, api_rg_min_left=150,
    api_drop_min_left=200, api_rim_clear=None, api_on_holder_r=.075, api_max_fix=2, api_egg_len=(.03, .075), api_box_iou=.15, api_near_r=.06,
    api_lie_push=False, api_push_max=2, api_rg_far_only=False,
    api_leave_lying=False, drop_skip=False, lid_chk_skip=False, last_relax=None, lie_rg=None,
    lid=True, lid_hook_depth=.018, lid_open_gap=.030, lid_end_deg=-55., lid_step_deg=12., press=True,
    press_depth=.004, lid_closed_h=.044, press_below=.16, seat=True, seat_above=.022, seat_rel=.015, seat_rel_rim=.012, seat_to=.012,
    seat_cost=30, lid_cost=90, lid_mode='push', push_behind=.018,
    push_below_top=.025, push_dist=.07, push_drop=.03,
    grasp_tol=.005, pick_cands=6, dyaw_low_pen=.008, dyaw_obl_pen=0., wrist_pca_yaw=False, grasp_settle=10, grasp_stall=0., smooth=False, grasp_open_arm=dict(), close_ramp_arm=dict(), loaded_cap_arm=dict(left=.085), loaded_yaw_piece_arm=dict(left=20.), grasp_block_dz=.021, grasp_extra_low=.006, contact_dz=.003, contact_up=.002, bad_grasp_pen=.05,
    press_front=.03, press_depth_hold=.008, final_hold=False, press_after_push=False, push_tries=2, lid_settle=12,
    wall=None, wall_arms=('left', 'right'), wall_cos=.5, wall_rmin=.025, wall_shift=0., wall_roll=0., wall_open=None,
    wall_shift_arms=None, wall_shift_cos=None, wall_tan_pen=0., wall_dz=0.,
    scan=dict(), f21=None)


def _P(ctx):
    p = dict(DEFAULTS)
    p.update(ctx.params.get('lean') or {})
    return p


def _st(ctx):
    st = ctx.facts.get('egg')
    if st is None:
        p = _P(ctx)
        io = ctx.skills.io
        st = dict(p=p, io=io, t0=time.time(), mv=Mover(io, ctx.log, p), park_q=None, filled=[], attempts=0)
        ctx.facts['egg'] = st
        jaw = {}
        for a in io.arms:
            try:
                jaw[a] = dict(span=round(io.jaw_span(a), 4), stop=round(io.finger_stop(a), 4))
            except Exception as exc:
                jaw[a] = str(exc)[:100]
        ctx.log('egg_start', home_tcp={a: io.tcp(a)[:3, 3].round(4).tolist() for a in io.arms},
                base={a: io.base_transform(a)[:3, 3].round(4).tolist() for a in io.arms}, jaw=jaw,
                remaining=st['mv'].remaining())
    return st


def _side(io, arm):
    return float(np.sign(io.base_transform(arm)[0, 3]) or 1.)


def _grip_cmd(io, arm, width):
    try:
        span = float(io.jaw_span(arm))
    except Exception:
        span = .0888
    return float(np.clip(width / max(span, 1e-3), 0., 1.))


def _held(ctx, arm):
    return ctx.skills._jaw_contact(arm) is not False


def _gv(ctx, arm, kind):
    """grasp_verify row for the current frame (check_offcenter / check_dropped); None when unavailable."""
    sk = ctx.skills
    gvm = getattr(sk, 'grasp_verify', None)
    if gvm is None:
        return None
    view = getattr(ctx.perception, 'wrist_views', {}).get(arm)
    try:
        tz = sk._table_z() if hasattr(sk, '_table_z') else None
        row = getattr(gvm, kind)(sk.io, arm, view, tz)
    except Exception as exc:
        return dict(verdict='unknown', reason=str(exc)[:100])
    p = _st(ctx)['p']
    if view is not None and (p['gv_img'] or p['gv_img_held']):
        try:
            px, gap = _img_jaw(np.asarray(view()['rgb']), p)
        except Exception:
            px, gap = None, None
        row['px_off'], row['gap_px'] = px, gap
        row['s_img'] = None if px is None else round(-px * p['gv_img_m_per_px'], 4)
        if p['gv_img_held'] and gap is not None:
            held = gap >= p['gv_img_empty_px']
            row['verdict_occ'] = row.get('verdict')
            row['verdict'] = ('held' if held else 'dropped') if kind == 'check_dropped' else ('held' if held else 'empty')
    if view is not None and p['gv_obj_held']:
        held = _obj_held(ctx, arm, view, p)
        for _ in range(int(p['gv_obj_recheck']) if held is False else 0):
            _st(ctx)['mv'].hold(arm, 0, 1)
            held = _obj_held(ctx, arm, view, p)
            if held is not False:
                break
        row['obj'] = _st(ctx).pop('obj_last', None)
        if held is not None:
            row['verdict_occ'] = row.get('verdict')
            row['verdict'] = ('held' if held else 'dropped') if kind == 'check_dropped' else ('held' if held else 'empty')
    cw = row.get('centroid_world')
    if kind == 'check_offcenter' and cw is not None and row.get('verdict') == 'held':
        try:
            T = np.asarray(sk.io.tcp(arm), float)
            c = T[:3, :3] @ np.asarray(sk.io.closing_axis(arm), float)
            row['s_axis'] = round(float(np.dot(np.asarray(cw, float) - T[:3, 3], c)), 4)
        except Exception:
            pass
    return row


def _obj_held(ctx, arm, view, p):
    try:
        from agraph.local_vision import Sam3Client
        rgb = np.asarray(view()['rgb'])[..., :3]
        dets = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout']).detect(rgb, ['egg'], keep=10, min_score=p['sam3_min_score'])
    except Exception:
        return None
    H, W = rgb.shape[:2]
    h2, sc, best = H // 2, (W / 640.) * (H / 480.), (0., 0)
    for d in dets:
        m = np.asarray(d['mask'], bool)
        if m.shape != (H, W):
            continue
        lo = m[h2:]
        band, area = float(lo[:int(.5 * (H - h2)), W // 2 - 20:W // 2 + 20].mean()), int(lo.sum())
        if (band, area) > best:
            best = (round(band, 3), area)
    _st(ctx)['obj_last'] = dict(n=len(dets), band=best[0], area=best[1])
    return best[0] >= p['gv_obj_band'] and best[1] >= p['gv_obj_area'] * sc


def _img_jaw(rgb, p):
    a = np.asarray(rgb)[..., :3]
    H, W = a.shape[:2]
    dark = a.max(2) < p['gv_img_dark']
    r0, r1 = int(p['gv_img_rows'][0] * H), int(p['gv_img_rows'][1] * H)
    c, mids, gaps = W // 2, [], []
    for r in range(r0, r1, max(1, H // 120)):
        L, R = np.nonzero(dark[r, :c])[0], np.nonzero(dark[r, c:])[0]
        if len(L) and len(R):
            mids.append(.5 * (L.max() + c + R.min()))
            gaps.append(c + R.min() - L.max())
        else:
            gaps.append(W)
    px = round(float(np.median(mids)) - W / 2, 1) if len(mids) >= .6 * max(len(gaps), 1) else None
    return px, float(np.median(gaps)) * 640. / W


def _cam_offset(ctx, arm):
    """Wrist camera pose in the TCP frame (USD camera axes), from one rendered wrist pose at the current joints."""
    view = getattr(ctx.perception, 'wrist_views', {}).get(arm)
    if view is None:
        return None
    try:
        Tc = np.asarray(view()['T_world_camera'], float)
    except Exception:
        return None
    return np.linalg.inv(np.asarray(ctx.skills.io.tcp(arm), float)) @ Tc


def _table_park(ctx, st, arm, X):
    """md: park pose with the gripper pointing down beside the work area so the wrist camera looks AT THE TABLE
    (rd_depth's joint three-view prediction fails for all views, head included, when a wrist faces a wall/floor).
    Among IK-feasible (position, closing yaw) candidates: the camera's view ray must hit the table well inside
    its extent; prefer the hit point nearest the work-area center line. -> (q, info) or None."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    s = _side(io, arm)
    q0 = mv.home_q[arm].copy()
    tz = p['table_z_prior']
    best = None
    for (x, y, z) in p['park_table_xyz']:
        for yd in range(0, 360, 30):
            T = pose([s * x, y, z], down_frame(math.radians(yd)))
            C = T @ X
            d = -C[:3, 2]
            if d[2] > -.5:
                continue
            hit = C[:3, 3] + d * (C[2, 3] - tz) / -d[2]
            if not (-.5 < hit[0] < .5 and -.33 < hit[1] < .15):
                continue
            q = mv.solve_near(arm, T, q0)
            if q is None:
                continue
            score = abs(hit[1] + .12) + .3 * abs(hit[0] - s * .25)
            if best is None or score < best[0]:
                best = (score, q, dict(tcp=[round(s * x, 3), y, z], yaw=yd, hit=np.round(hit, 3).tolist(),
                                       cam=np.round(C[:3, 3], 3).tolist()))
    return None if best is None else best[1:]


def _compute_park(ctx, st):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    park = {}
    if p['park_mode'] == 'table':
        for arm in io.arms:
            X = _cam_offset(ctx, arm)
            r = None if X is None else _table_park(ctx, st, arm, X)
            if r is not None:
                park[arm] = r[0]
                ctx.log('park_choice', arm=arm, mode='table', **r[1])
        if len(park) == len(io.arms):
            st['park_q'] = park
            return
        ctx.log('park_table_failed', got=list(park))
        park = {}
    for arm in io.arms:
        q0 = mv.home_q[arm].copy()
        T = io.tcp(arm, q=q0)
        T[2, 3] += p['park_raise']
        q_up = mv.solve_near(arm, T, q0)
        if q_up is None:
            q_up = q0
        best = None
        for sgn in (1., -1.):
            q = q_up.copy()
            q[0] += sgn * p['park_swing']
            x = io.tcp(arm, q=q)[:3, 3]
            score = x[0] * _side(io, arm) - x[1]
            if best is None or score > best[0]:
                best = (score, q, x)
        park[arm] = best[1]
        ctx.log('park_choice', arm=arm, tcp=best[2].round(3).tolist())
    st['park_q'] = park


def _park(ctx, arms=None):
    st = _st(ctx)
    io, mv = ctx.skills.io, st['mv']
    if st['park_q'] is None:
        _compute_park(ctx, st)
    arms = arms or list(io.arms)
    return mv.joints_to({a: st['park_q'][a] for a in arms}, grips={a: 1 for a in arms}, cap=st['p']['park_cap'], settle=2)


def _scan(ctx, stage):
    st = _st(ctx)
    io = ctx.skills.io
    ctx.perception.observe(stage)
    f = ctx.perception._last
    rgb = np.asarray(f['rgb'])[..., :3]
    data = dict(depth=f['depth'], K=f['K'], T_world_camera=f['T_world_camera'])
    try:
        hands = np.concatenate(io.hand_collision_world_hulls())
    except Exception:
        hands = None
    try:
        sc = EP.scan(data, rgb, hands, st['p']['scan'])
    except Exception as exc:
        ctx.log('scan_error', stage=stage, error=repr(exc)[:200])
        sc = dict(table_z=st['scan']['table_z'] if st.get('scan') else .765, hm=None, rel=None, col=None,
                  holder=None, eggs=[])
    h = sc['holder']
    ctx.log('egg_scan', stage=stage, frame=f.get('frame'), table_z=round(sc['table_z'], 4),
            holder=None if h is None else dict(center=h['center'].round(3).tolist(), yaw=round(math.degrees(h['yaw']), 1),
                                               dims=np.round(h['dims'], 3).tolist(), rim=round(h['rim'], 3),
                                               lid_top=round(h['lid_top'], 3), lid_n=h['lid_n'],
                                               hinge=np.round(h.get('hinge_dir', [0, 0]), 2).tolist(),
                                               lid_s=np.round(h.get('lid_s', (0, 0)), 3).tolist(),
                                               half_n=round(h.get('base_half_n', 0), 3),
                                               cups=[c.round(4).tolist() for c in h['cups']], hole_fit=h.get('hole_fit')),
            eggs=[dict(c=e['center'].round(3).tolist(), yaw=round(math.degrees(e['yaw'])), dims=np.round(e['dims'], 3).tolist(),
                       top=round(e['top'], 3), n=e['n']) for e in sc['eggs']])
    sc['holder_raw'] = h
    h0 = st.get('holder0')
    if h0 is None:
        if h is not None:
            st['holder0'] = h
    else:
        ok = (h is not None and np.linalg.norm(h['center'] - h0['center']) < .025 and h['lid_top'] < .2
              and ('hinge_dir' not in h or 'hinge_dir' not in h0 or float(h['hinge_dir'] @ h0['hinge_dir']) > .7))
        if not ok:
            ctx.log('holder_sticky', stage=stage)
            sc['sticky'] = True
            sc['holder'] = dict(h0, lid_top=h0['lid_top'] if h is None or h['lid_top'] >= .2 else h['lid_top'])
        else:
            sc['holder'] = dict(h, cups=[np.asarray(c, float) for c in h0['cups']], yaw=h0['yaw'],
                                hinge_dir=h0.get('hinge_dir', h.get('hinge_dir')))
            if 'hinge_dir' not in h0 and 'hinge_dir' not in h:
                sc['holder'].pop('hinge_dir', None)
        u = np.array([np.cos(h0['yaw']), np.sin(h0['yaw'])])
        v = np.array([-u[1], u[0]])
        keep = []
        for e in sc['eggs']:
            d = e['center'] - h0['center']
            m = st['p']['holder_skip']
            if abs(d @ u) < h0['dims'][0] / 2 + m and abs(d @ v) < h0['dims'][1] / 2 + m:
                continue
            keep.append(e)
        sc['eggs'] = keep
    sc['frame'] = dict(rgb=rgb, data=data)
    if st.get('basket_c') is None and len(sc['eggs']) >= 3:
        st['basket_c'] = np.mean([np.asarray(e['center'], float)[:2] for e in sc['eggs']], axis=0)
    st['scan'] = sc
    if not sc.get('sticky') and sc['holder'] is not None:
        st['clean_scan'] = sc
        st['tried_since_clean'] = []
    return sc


def _reuse_scan(ctx, st):
    """md23: right after a placement the placing hand still hides the holder (sticky scan: cups unreadable) and
    md16-md21 parked (~15 actions) and rescanned before almost every next egg. Plan the next egg from the last
    clean scan instead: its free cups minus the ones filled since, its eggs minus the ones tried since (the wrist
    close-up at View re-locates the egg)."""
    sc, cl = st['scan'], st.get('clean_scan')
    if not st['p']['reuse_scan'] or not sc.get('sticky') or cl is None or st.get('last_r') != 'placed':
        return False
    tried = st.get('tried_since_clean', [])
    eggs = [e for e in cl['eggs'] if e['top'] < st['p']['reuse_top_max'] and
            all(np.linalg.norm(np.asarray(e['center'], float) - t) > st['p']['reuse_egg_r'] for t in tried)]
    if not eggs:
        return False
    rel = cl.get('rel')
    if rel is not None:
        rel = rel.copy()
        rr, cc = np.indices(rel.shape)
        x, y = EP.X0 + (cc + .5) * EP.RES, EP.Y0 + (rr + .5) * EP.RES
        for i in st['filled']:
            c = cl['holder']['cups'][i]
            m = np.hypot(x - c[0], y - c[1]) < .022
            rel[m] = np.fmax(rel[m], st['p']['reuse_seat_top'])
    st['scan'] = dict(cl, eggs=eggs, reused=True, rel=rel)
    st['scan'].pop('lid_strip', None)
    ctx.log('reuse_scan', eggs=[e['center'].round(3).tolist() for e in eggs], filled=list(st['filled']))
    return True


def _lid_strip(sc):
    """md16: boolean cell mask of the standing lid's foot strip (hinge-axis coordinate > lid_s[0] - .008 from the holder center)."""
    if 'lid_strip' in sc:
        return sc['lid_strip']
    h = sc.get('holder')
    m = None
    if h is not None and 'hinge_dir' in h and 'lid_s' in h and sc.get('rel') is not None:
        rr, cc = np.indices(sc['rel'].shape)
        x = EP.X0 + (cc + .5) * EP.RES - h['center'][0]
        y = EP.Y0 + (rr + .5) * EP.RES - h['center'][1]
        m = x * h['hinge_dir'][0] + y * h['hinge_dir'][1] > h['lid_s'][0] - .008
    sc['lid_strip'] = m
    return m


def _cup_free(sc, cup):
    """Cup looks empty."""
    h = EP.surface_max(sc, cup, r=.012, exclude=_lid_strip(sc))
    rr, cc = EP.cell(cup)
    k = int(np.ceil(.012 / EP.RES))
    col = sc['col'][max(rr - k, 0):rr + k + 1, max(cc - k, 0):cc + k + 1]
    egg = float(EP.egg_mask(col).mean()) if col.size else 0.
    white = float(EP.white_mask(col).mean()) if col.size else 0.
    if egg >= .25:
        free = False
    elif egg < .1 and white >= .5 and (h is None or h < sc['holder']['rim'] + .06):
        free = True
    else:
        free = h is None or h < sc['holder']['rim'] + .006
    return free, h, (round(egg, 2), round(white, 2))


def _tip_drop(ctx, st, arm):
    """Distance from the TCP down to the lowest finger point of a top-down hand (URDF hand meshes)."""
    key = 'tip_drop_' + arm
    if key not in st:
        try:
            T = pose([0., 0., 1.], down_frame(0.))
            st[key] = float(1. - ctx.skills.io.hand_min_z(arm, T))
        except Exception:
            st[key] = .01
        ctx.log('tip_drop', arm=arm, value=round(st[key], 4))
    return st[key]


def _finger_margin(sc, egg, yaw, half_open, z_tip_rel):
    """min over both fingers of (finger tip height - highest surface under the finger), ignoring the
    target egg itself (cells within 1.9 cm of its center)."""
    rel = sc['rel']
    c = egg['center']
    d = np.array([math.cos(yaw), math.sin(yaw)])
    worst = 1.
    for s in (-1., 1.):
        f = c + s * (half_open + .006) * d
        rr, cc = EP.cell(f)
        k = 4
        r0, r1, c0, c1 = max(rr - k, 0), min(rr + k + 1, rel.shape[0]), max(cc - k, 0), min(cc + k + 1, rel.shape[1])
        win = rel[r0:r1, c0:c1]
        yy, xx = np.mgrid[r0:r1, c0:c1]
        cx = EP.X0 + (xx + .5) * EP.RES
        cy = EP.Y0 + (yy + .5) * EP.RES
        far = np.hypot(cx - c[0], cy - c[1]) > .019
        w = win[far & np.isfinite(win)]
        h = float(w.max()) if len(w) else 0.
        worst = min(worst, z_tip_rel - h)
    return worst


def _wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _place_yaw(io, arm, cup):
    """Tangential closing axis at the cup (perpendicular to the arm-base -> cup direction): an outward lean
    about it pitches the egg's long axis (held across its short axis) toward vertical."""
    r = np.asarray(cup, float) - io.base_transform(arm)[:2, 3]
    return math.atan2(r[1], r[0]) + math.pi / 2


def _egg_axis_h(R, egg_yaw):
    """Egg long axis in the hand frame of grasp rotation R (the egg lies flat with its axis at egg_yaw)."""
    return np.asarray(R, float).T @ np.array([math.cos(egg_yaw), math.sin(egg_yaw), 0.])


def _grasp_yaws(ctx, st, arm, egg, ref_yaw=None):
    """Closing-axis yaws across the egg (dyaw 90 +- 22.5 from its long axis) sorted by finger clearance; each
    yaw represented (mod 2 pi) nearest ``ref_yaw`` so the later wrist turn to the place yaw is <= 90 deg."""
    p = st['p']
    sc = st['scan']
    z_tip_rel = egg['top'] - p['grasp_below_top'] - _tip_drop(ctx, st, arm)
    half = p['grasp_open_arm'].get(arm, p['grasp_open']) / 2
    out = []
    for dyaw in p['grasp_dyaws']:
        yaw = egg['yaw'] + math.radians(dyaw)
        if ref_yaw is not None:
            yaw = ref_yaw + _wrap_pi(yaw - ref_yaw)
            if abs(_wrap_pi(yaw - ref_yaw)) > math.pi / 2:
                yaw = yaw - math.copysign(math.pi, _wrap_pi(yaw - ref_yaw))
        m = _finger_margin(sc, egg, yaw, half, z_tip_rel)
        pref = .003 * (1. - abs(dyaw - 90.) / 22.5)
        if dyaw < 89.:
            pref -= p['dyaw_low_pen']
        if abs(dyaw - 90.) > 1.:
            pref -= p['dyaw_obl_pen']
        if p['wall'] and p['wall_tan_pen'] and arm in p['wall_arms'] and st.get('basket_c') is not None:
            r = np.asarray(egg['center'], float)[:2] - st['basket_c']
            if np.linalg.norm(r) >= p['wall_rmin']:
                pref -= p['wall_tan_pen'] * abs(math.cos(yaw - math.atan2(r[1], r[0])))
        for bc, by in st.get('bad_grasps', []):
            if np.linalg.norm(bc - np.asarray(egg['center'], float)) < .02 and \
                    abs(_wrap_pi(2 * (yaw - by))) < math.radians(30):
                pref -= p['bad_grasp_pen']
        out.append((m + pref, m, dyaw, yaw))
    out.sort(key=lambda t: -t[0])
    return out


def _pick_poses(st, egg, R, z):
    p = st['p']
    G = pose([egg['center'][0], egg['center'][1], z], R)
    Pre = G.copy()
    Pre[:3, 3] += -R[:, 0] * p['pre_above']
    L = G.copy()
    L[2, 3] += p['lift']
    return Pre, G, L


def _plan_pick(ctx, st, arm, egg, ref_yaw=None):
    for pk in _pick_cands(ctx, st, arm, egg, ref_yaw):
        return pk
    return None


def _pick_cands(ctx, st, arm, egg, ref_yaw=None):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    tz = st['scan']['table_z']
    base_xy = io.base_transform(arm)[:2, 3]
    z = tz + egg['top'] - p['grasp_below_top'] - p['grasp_extra_low']
    seed = np.asarray(io.q[arm], float)
    from_park = (p['park_mode'] == 'table' and st.get('park_q') is not None
                 and float(np.max(np.abs(seed - st['park_q'][arm]))) < .05)
    if from_park:
        seed = mv.home_q[arm].copy()
    yaws = _grasp_yaws(ctx, st, arm, egg, ref_yaw)
    for tilt in p['tilts']:
        for _, margin, dyaw, yaw in yaws:
            R = tilted(down_frame(yaw), base_xy, egg['center'], tilt)
            Pre, G, L = _pick_poses(st, egg, R, z)
            View = Pre.copy()
            View[2, 3] = tz + egg['top'] + p['view_above']
            qs = mv.chain_ik(arm, [View, Pre, G, L], seed, first_native=True)
            if qs is not None and p['lid_sweep'] and st.get('lid_check'):
                path = (_joint_path(st['park_q'][arm], qs[0][-1]) if from_park else []) + \
                    [q for piece in qs for q in list(piece[::2]) + [piece[-1]]]
                sw = _lid_sweep(ctx, st, arm, path)
                if sw > st.get('lid_tol', 0.):
                    st['lid_rej_pick'] = st.get('lid_rej_pick', 0) + 1
                    st['lid_rej_pick_min'] = round(min(st.get('lid_rej_pick_min', 1.), sw), 3)
                    continue
            if qs is not None:
                yield dict(arm=arm, tilt=tilt, dyaw=float(dyaw), yaw=yaw, margin=round(float(margin), 4), View=View,
                           Pre=Pre, G=G, L=L, R=R, q_lift=qs[-1][-1], q_view=qs[0][-1] if from_park else None)


def _release_clear(ctx, st, arm, T, finger):
    """Extra height so no hand point at T is below the observed surface (+3 mm) over the holder."""
    io = ctx.skills.io
    sc = st['scan']
    h = sc['holder']
    try:
        pts = io.hand_points(arm, T, [finger])
    except Exception:
        return 0.
    need = 0.
    tz = sc['table_z']
    for q in pts[::5]:
        if np.linalg.norm(q[:2] - h['center']) > .12:
            continue
        s = EP.surface_max(sc, q[:2], r=.004)
        if s is not None:
            need = max(need, tz + s + .003 - q[2])
    return float(need)


_ARM_LINKS = ('link4', 'link5', 'link6', 'link7', 'link8')


def _arm_local(io, arm):
    """Subsampled URDF collision vertices per link (link frame) + a 5 cm cube of points at the wrist camera,
    which has no collision mesh."""
    cache = io.__dict__.setdefault('_egg_arm_local', {})
    if arm in cache:
        return cache[arm]
    import xml.etree.ElementTree as ET
    from pathlib import Path
    import trimesh
    robot = io.arms[arm]
    tree = ET.parse(robot.urdf_path).getroot()
    links = {n.get('name'): n for n in tree.findall('link')}
    out = {}
    for name in _ARM_LINKS:
        vs = []
        for col in links[name].findall('collision') if name in links else []:
            mesh = col.find('geometry/mesh')
            if mesh is None:
                continue
            m = trimesh.load(str(Path(robot.urdf_path).parent / mesh.get('filename')))
            if not hasattr(m, 'vertices'):
                continue
            v = np.asarray(m.vertices, float)
            v = v * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            o = col.find('origin')
            if o is not None:
                C = np.eye(4)
                C[:3, :3] = Rotation.from_euler('xyz', np.fromstring(o.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                C[:3, 3] = np.fromstring(o.get('xyz', '0 0 0'), sep=' ')
                v = v @ C[:3, :3].T + C[:3, 3]
            vs.append(v[::max(1, len(v) // 400)])
        if vs:
            out[name] = np.concatenate(vs)
    g = np.linspace(-.025, .025, 3)
    out['camera'] = np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3)
    cache[arm] = out
    return out


def _arm_clear(ctx, st, arm, q_pieces, finger):
    """v28: worst depth (m) by which any wrist/camera/finger point of any joint piece of a place chain
    [Ab, Rel, Up, Out] lies below the observed surface (+margin) within arm_r of the holder; 0 = clear.
    Fingers closed (held egg) before the release, open to `finger` after it."""
    io, p = ctx.skills.io, st['p']
    sc = st['scan']
    rel = sc.get('rel')
    if rel is None:
        return 0.
    try:
        loc = _arm_local(io, arm)
    except Exception as e:
        ctx.log('arm_clear_error', err=str(e)[:120])
        return 0.
    key = id(rel)
    if st.get('_arm_hm_key') != key:
        from scipy import ndimage
        st['_arm_hm'] = ndimage.maximum_filter(np.where(np.isfinite(rel), rel, -1.), size=3)
        st['_arm_hm_key'] = key
    hm = st['_arm_hm']
    tz, hc = sc['table_z'], np.asarray(sc['holder']['center'], float)
    q0 = q_pieces[0][0]
    t0 = io.tcp(arm, q=q0)[:2, 3] if hasattr(io, 'tcp') else None
    need, worst = 0., None
    for k, qs in enumerate(q_pieces):
        fv = finger if k >= 2 else p['arm_closed_finger']
        for q in ([qs[-1]] if k == 0 else qs[::2] + [qs[-1]]):
            Ts = io.link_transforms(arm, q=q, fingers=[fv, fv])
            for name, v in loc.items():
                T = Ts['camera'] if name == 'camera' else Ts.get(name)
                if T is None:
                    continue
                P = v @ T[:3, :3].T + T[:3, 3]
                P = P[np.linalg.norm(P[:, :2] - hc, axis=1) < p['arm_r']]
                if not len(P):
                    continue
                r = ((P[:, 1] - EP.Y0) / EP.RES).astype(int)
                c = ((P[:, 0] - EP.X0) / EP.RES).astype(int)
                ok = (r >= 0) & (r < hm.shape[0]) & (c >= 0) & (c < hm.shape[1])
                if t0 is not None:
                    ok &= np.linalg.norm(P[:, :2] - t0, axis=1) > p['arm_skip_r']
                if not ok.any():
                    continue
                s = hm[r[ok], c[ok]]
                m = p['arm_margin_finger'] if name in ('link7', 'link8') else p['arm_margin']
                d = np.where(s > -.5, tz + s + m - P[ok, 2], -1.)
                if float(d.max()) > need:
                    need, worst = float(d.max()), (k, name)
    st['arm_worst'] = worst
    return need


def _arm_local_all(io, arm):
    """md22: subsampled collision vertices of every non-base arm link (+ the wrist camera cube), link frames."""
    cache = io.__dict__.setdefault('_egg_arm_local_all', {})
    if arm in cache:
        return cache[arm]
    import xml.etree.ElementTree as ET
    from pathlib import Path
    import trimesh
    robot = io.arms[arm]
    tree = ET.parse(robot.urdf_path).getroot()
    out = {}
    for link in tree.findall('link'):
        name = link.get('name')
        if 'base' in name:
            continue
        vs = []
        for col in link.findall('collision'):
            mesh = col.find('geometry/mesh')
            if mesh is None:
                continue
            m = trimesh.load(str(Path(robot.urdf_path).parent / mesh.get('filename')))
            if not hasattr(m, 'vertices'):
                continue
            v = np.asarray(m.vertices, float) * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            o = col.find('origin')
            if o is not None:
                C = np.eye(4)
                C[:3, :3] = Rotation.from_euler('xyz', np.fromstring(o.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                C[:3, 3] = np.fromstring(o.get('xyz', '0 0 0'), sep=' ')
                v = v @ C[:3, :3].T + C[:3, 3]
            vs.append(v[::max(1, len(v) // 150)])
        if vs:
            out[name] = np.concatenate(vs)
    g = np.linspace(-.025, .025, 3)
    out['camera'] = np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3)
    cache[arm] = out
    return out


def _lid_box(st):
    sc = st['scan']
    h = sc.get('holder')
    p = st['p']
    if h is None or 'hinge_dir' not in h or 'lid_s' not in h or h['lid_top'] < p['lid_closed_below']:
        return None
    n = np.asarray(h['hinge_dir'], float)
    t = np.array([-n[1], n[0]])
    pad = p['lid_sweep_pad']
    return (np.asarray(h['center'], float), n, t, h['lid_s'][0] - pad, h['lid_s'][1] + pad,
            max(h['dims']) / 2 + pad, sc['table_z'] + h['lid_top'] + p['lid_sweep_margin'])


def _lid_sweep(ctx, st, arm, qs, box=None):
    io = ctx.skills.io
    box = box or _lid_box(st)
    if box is None or not len(qs):
        return 0.
    c, n, t, s0, s1, th, ztop = box
    need = 0.
    try:
        loc = _arm_local_all(io, arm)
        for q in qs:
            Ts = io.link_transforms(arm, q=q)
            for name, v in loc.items():
                T = Ts.get(name)
                if T is None:
                    continue
                P = v @ T[:3, :3].T + T[:3, 3]
                d = P[:, :2] - c
                s, tt = d @ n, d @ t
                m = (s > s0) & (s < s1) & (np.abs(tt) < th)
                if m.any():
                    need = max(need, float(ztop - P[m, 2].min()))
    except Exception as e:
        ctx.log('lid_sweep_error', err=str(e)[:160])
        st['p']['lid_sweep'] = False
        return 0.
    return need


def _joint_path(q0, q1, step=.15):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    k = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / step)))
    return [q0 + (q1 - q0) * i / k for i in range(k + 1)]


def _place_target(st, R, cup, zr, L, e_h=None):
    """TCP pose whose held egg (center at the TCP, long axis R @ e_h, default R[:,2]) has its LOWER end above
    the cup center at height zr."""
    p = st['p']
    a = R[:, 2] if e_h is None else R @ (e_h / max(np.linalg.norm(e_h), 1e-9))
    s = -a if a[2] > 0 else a
    tip = np.array([cup[0], cup[1], zr])
    E = tip - .5 * L * s
    E[:2] += (1. - p['center_frac']) * (.5 * L * s[:2])
    return pose(E, R)


def _plan_place(ctx, st, arm, cup, q_lift, g_yaw, e_h=None, max_lean=None):
    """v16: the egg must enter the deep cup (nearly) upright -- a 25 deg lean gives a ~5 cm footprint that
    jams on the rim (v12-v15: 13/60 placed eggs lay across the cup). The place yaw puts the egg's TRUE axis
    (dyaw 67.5/112.5 included) in the vertical radial plane, and pitches are ranked by lean + release lift."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    sc = st['scan']
    tz, h = sc['table_z'], sc['holder']
    base_xy = io.base_transform(arm)[:2, 3]
    zr = tz + h['rim'] + p['place_gap']
    y0 = _place_yaw(io, arm, cup)
    if e_h is not None and math.hypot(e_h[1], e_h[2]) > .3:
        beta = math.atan2(-e_h[2], e_h[1])
        y0 = math.atan2(*(np.asarray(cup, float) - base_xy)[::-1]) - beta
    y0 = g_yaw + _wrap_pi(y0 - g_yaw)
    if abs(_wrap_pi(y0 - g_yaw)) > math.pi / 2:
        y0 -= math.copysign(math.pi, _wrap_pi(y0 - g_yaw))
    finger = float(np.clip(p['place_open'] / 2, 0., .044))
    max_lean = p['max_lean'] if max_lean is None else max_lean
    rej = st.setdefault('place_rej', dict(lift=0, lean=0, ik=0, min_lift=1.))
    bias = float(p['pitch_bias_arm'].get(arm, 0.))
    for b in ((bias, 0.) if bias else (0.,)):
        best = None
        for spin in (0.,) + tuple(p['place_spins']):
            ml = max_lean if best is None else min(max_lean, p['spin_lean_ok'])
            pl = _place_spin(ctx, st, arm, cup, q_lift, g_yaw, e_h, y0, base_xy, zr, tz, finger, ml, rej, spin, b)
            if pl is None:
                continue
            if pl['lean'] <= p['spin_lean_ok']:
                if best is not None:
                    pl['lean_from'] = best['lean']
                return pl
            best = best or pl
        if best is not None:
            return best
    return None


def _place_spin(ctx, st, arm, cup, q_lift, g_yaw, e_h, y0, base_xy, zr, tz, finger, max_lean, rej, spin, bias=0.):
    mv, p = st['mv'], st['p']
    if spin and abs(_wrap_pi(y0 + math.radians(spin) - g_yaw)) > math.pi / 2:
        return None
    Rz = Rotation.from_rotvec([0., 0., math.radians(spin)]).as_matrix()
    cands = []
    for pitch in p['place_pitches']:
        R = Rz @ tilted(down_frame(y0), base_xy, cup, pitch)
        a = R @ e_h if e_h is not None else R[:, 2]
        lean = math.degrees(math.acos(min(1., abs(a[2]) / max(np.linalg.norm(a), 1e-9))))
        if lean > max_lean:
            rej['lean'] += 1
            continue
        Rel = _place_target(st, R, cup, zr, p['egg_len'], e_h)
        if bias:
            Rel[:3, :3] = Rz @ tilted(down_frame(y0), base_xy, cup, pitch + bias)
        rs = float(p['place_rad_shift_arm'].get(arm, 0.))
        if rs:
            d = np.asarray(cup, float)[:2] - base_xy
            Rel[:2, 3] += rs * d / max(float(np.linalg.norm(d)), 1e-9)
        lift = _release_clear(ctx, st, arm, Rel, finger)
        rej['min_lift'] = round(min(rej['min_lift'], lift), 4)
        if lift > p['max_release_lift']:
            rej['lift'] += 1
            continue
        cands.append((lift + p['pitch_w'] * lean / 90., pitch, Rel, lift, lean))
    cands.sort(key=lambda c: c[0])
    for _, pitch, Rel, lift, lean in cands:
        Rel[2, 3] += lift
        Ab = Rel.copy()
        Ab[2, 3] = max(tz + p['carry_z'], Rel[2, 3] + .05)
        Up = Rel.copy()
        Up[2, 3] += .06
        Out = Rel.copy()
        Out[2, 3] = tz + p['retreat_z']
        q = mv.chain_ik(arm, [Ab, Rel, Up, Out], q_lift, first_native=True)
        if q is not None and p['lid_sweep'] and st.get('lid_check'):
            path = [x for piece in q for x in list(piece[::2]) + [piece[-1]]]
            if st.get('park_q') is not None:
                path += _joint_path(q[-1][-1], st['park_q'][arm])
            sw = _lid_sweep(ctx, st, arm, path)
            if sw > st.get('lid_tol', 0.):
                rej['lid'] = rej.get('lid', 0) + 1
                rej['lid_min'] = round(min(rej.get('lid_min', 1.), sw), 3)
                continue
        if q is not None:
            need = _arm_clear(ctx, st, arm, q, finger)
            if spin and need > 0.:
                rej['arm'] = rej.get('arm', 0) + 1
                rej['arm_min'] = round(min(rej.get('arm_min', 1.), need), 3)
                rej['arm_worst'] = st.get('arm_worst')
                continue
            turn = abs(_wrap_pi(y0 + math.radians(spin) - g_yaw))
            return dict(cup=cup, tilt=pitch, lean=round(lean, 1), Ab=Ab, Rel=Rel, Up=Up, Out=Out, lift=round(lift, 4), bias=bias,
                        turn=round(math.degrees(turn), 1), spin=spin, arm_need=round(need, 4), arm_worst=st.get('arm_worst'))
        rej['ik'] += 1
    return None


def _crosses_holder(base_xy, egg_xy, hc, r):
    """True when the straight base->egg reach passes within r of the holder center, beyond the holder."""
    b, e, c = (np.asarray(v, float)[:2] for v in (base_xy, egg_xy, hc))
    d = e - b
    t = float(np.clip((c - b) @ d / max(d @ d, 1e-9), 0., 1.))
    return t < .95 and np.linalg.norm(e - c) > r and np.linalg.norm(b + t * d - c) < r


def _one_egg(ctx, st):
    """md22: first plan with the lid-sweep check; if that leaves no plan at all, plan again without it."""
    st['lid_check'] = bool(st['p']['lid_sweep'])
    st['lid_tol'] = 0.
    st.pop('lid_rej_pick', None)
    real = st['scan']
    if _reuse_scan(ctx, st):
        r = _one_egg_plan(ctx, st)
        if r in ('placed', 'grasp_missed'):
            return r
        st['scan'] = real
        st['lid_check'] = bool(st['p']['lid_sweep'])
    r = _one_egg_plan(ctx, st)
    if r == 'no_feasible_plan' and st['lid_check']:
        ctx.log('lid_sweep_fallback', pick_rej=st.get('lid_rej_pick', 0), tol=st['p']['lid_fb_tol'])
        if st['p']['lid_fb_tol'] is None:
            st['lid_check'] = False
        else:
            st['lid_tol'] = float(st['p']['lid_fb_tol'])
        try:
            r = _one_egg_plan(ctx, st)
        finally:
            st['lid_tol'] = 0.
    if r == 'no_feasible_plan' and st['p']['cross_fallback'] and st['mv'].remaining() >= st['p']['cross_min_left']:
        st['lid_check'] = bool(st['p']['lid_sweep'])
        st['allow_cross'] = True
        try:
            r = _one_egg_plan(ctx, st)
        finally:
            st['allow_cross'] = False
        ctx.log('cross_fallback', result=r)
    lr = st['p']['last_relax']
    if r == 'no_feasible_plan' and lr and st['mv'].remaining() >= lr['min_left']:
        p = st['p']
        keep = {k: p[k] for k in ('max_release_lift', 'max_lean_fallback', 'place_spins')}
        p.update(max_release_lift=float(lr['lift']), max_lean_fallback=float(lr['lean']),
                 place_spins=tuple(keep['place_spins']) + tuple(lr.get('spins', ())))
        try:
            r = _one_egg_plan(ctx, st)
        finally:
            p.update(keep)
        ctx.log('last_relax', result=r, left=st['mv'].remaining())
    if r == 'no_feasible_plan' and st['p']['relay']:
        st['scan'] = real
        r = _relay(ctx, st) or r
    return r


def _relay_drop(ctx, st, arm, q_lift, R, X):
    """Put-down plan for a relay: the held egg lowered (hand rotation R kept, so the egg keeps its yaw) to just above
    the table at X, released, hand raised. Shaped like a place plan for _execute."""
    mv, p = st['mv'], st['p']
    tz = st['scan']['table_z']
    D = pose([X[0], X[1], tz + p['relay_top'] - p['grasp_below_top'] + p['relay_drop']], R)
    Ab = D.copy()
    Ab[2, 3] = tz + p['carry_z']
    Up = D.copy()
    Up[2, 3] += .08
    if mv.chain_ik(arm, [Ab, D, Up], q_lift, first_native=True) is None:
        return None
    return dict(cup=np.asarray(X, float), i=None, relay=True, tilt=0, lean=0., Ab=Ab, Rel=D, Up=Up, Out=Up, lift=0.,
                turn=0., spin=0.)


def _relay(ctx, st):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    sc = st['scan']
    h = sc.get('holder')
    free = st.get('free_cups') or []
    if h is None or not sc['eggs'] or not free or st.get('relays', 0) >= p['relay_max'] or \
            mv.remaining() < p['relay_min_left']:
        return None
    if st.get('park_q') is None or any(float(np.max(np.abs(io.joints(a) - st['park_q'][a]))) > .05 for a in io.arms):
        return None
    st['lid_check'] = bool(p['lid_sweep'])
    st['lid_tol'] = 0.
    hc = np.asarray(h['center'], float)
    u = np.array([np.cos(h['yaw']), np.sin(h['yaw'])])
    v = np.array([-u[1], u[0]])
    spots = []
    for x in np.arange(*p['relay_x']):
        for y in np.arange(*p['relay_y']):
            X = np.array([x, y])
            d = X - hc
            if abs(d @ u) < h['dims'][0] / 2 + p['relay_holder_m'] and abs(d @ v) < h['dims'][1] / 2 + p['relay_holder_m']:
                continue
            if any(np.linalg.norm(X - np.asarray(e['center'], float)) < p['relay_egg_r'] for e in sc['eggs']):
                continue
            s = EP.surface_max(sc, X, r=.03)
            if s is None or s > p['relay_flat']:
                continue
            spots.append(X)
    spots.sort(key=lambda X: np.linalg.norm(X - hc))
    eggs = sorted(sc['eggs'], key=lambda e: np.linalg.norm(e['center'] - hc))
    tried = nb = 0
    for egg in eggs:
        for A in io.arms:
            B = [a for a in io.arms if a != A][0]
            bB = io.base_transform(B)[:2, 3]
            if _crosses_holder(io.base_transform(A)[:2, 3], egg['center'], hc, p['cross_r']):
                continue
            pks = []
            for pk in _pick_cands(ctx, st, A, egg):
                pks.append(pk)
                if len(pks) >= 3:
                    break
            if not pks:
                continue
            n = 0
            for X in spots:
                if _crosses_holder(bB, X, hc, p['cross_r']):
                    continue
                if n >= p['relay_spots']:
                    break
                fake = dict(egg, center=X, top=p['relay_top'])
                pkB = _plan_pick(ctx, st, B, fake, _place_yaw(io, B, free[0][1]))
                if pkB is None:
                    continue
                n += 1
                plB = None
                for i, c, _, _, _ in free:
                    plB = _plan_place(ctx, st, B, c, pkB['q_lift'], pkB['yaw'], _egg_axis_h(pkB['R'], fake['yaw']))
                    if plB is not None:
                        break
                st.pop('place_rej', None)
                if plB is None:
                    continue
                nb += 1
                for pk in pks:
                    pl = _relay_drop(ctx, st, A, pk['q_lift'], pk['R'], X)
                    if pl is None:
                        continue
                    st['relays'] = st.get('relays', 0) + 1
                    ctx.log('relay', arm=A, to=B, egg=egg['center'].round(3).tolist(), spot=np.round(X, 3).tolist(),
                            cup=int(i), spots=len(spots), tried=n)
                    return _execute(ctx, st, egg, pk, pl)
            tried += n
    ctx.log('relay_none', spots=len(spots), tried=tried, b_place=nb, free=[int(c[0]) for c in free])
    return None


def _one_egg_plan(ctx, st):
    io = ctx.skills.io
    sc = st['scan']
    h = sc['holder']
    if h is None:
        return 'no_holder'
    if not sc['eggs']:
        return 'no_eggs'
    if h['lid_top'] < st['p']['lid_closed_below']:
        return 'lid_closed'
    cups = []
    p_ = st['p']
    for i, c in enumerate(h['cups']):
        free, hz, ew = _cup_free(sc, c)
        if i in st['filled'] and p_['unfill'] and not sc.get('reused') and ew[0] < .1 and ew[1] >= .5 and hz is not None and hz < h['rim'] + .06:
            st['filled'].remove(i)
            ctx.log('unfill', cup=i, ew=ew, h=round(hz, 3))
        if i in st['filled']:
            free = False
        cups.append((i, c, free, hz, ew))
    free_cups = [c for c in cups if c[2]]
    ctx.log('cups_state', cups=[dict(i=i, free=bool(f), h=None if z is None else round(z, 3), ew=ew) for i, _, f, z, ew in cups])
    st['free_cups'] = free_cups
    if not free_cups:
        return 'no_free_cup'
    hc = h['center']
    eggs = sorted(sc['eggs'], key=lambda e: np.linalg.norm(e['center'] - hc))
    nd = h.get('hinge_dir', np.zeros(2))
    for max_lean in (st['p']['max_lean'], st['p']['max_lean_fallback']):
        first = max_lean == st['p']['max_lean']
        for egg in eggs:
            nb = sum(np.linalg.norm(bc - np.asarray(egg['center'], float)) < .02 for bc, _ in st.get('bad_grasps', []))
            if nb >= st['p']['max_blocked']:
                first and ctx.log('egg_given_up', egg=egg['center'].round(3).tolist(), blocked=int(nb))
                continue
            arms = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - egg['center'])
                          + st['p']['arm_dist_bias'].get(a, 0.))
            for arm in arms:
                base_xy = io.base_transform(arm)[:2, 3]
                if _crosses_holder(base_xy, egg['center'], hc, st['p']['cross_r']) and not st.get('allow_cross'):
                    first and ctx.log('cross_reach_skip', arm=arm, egg=egg['center'].round(3).tolist())
                    continue
                order = sorted(free_cups, key=lambda c: (round(float((c[1] - h['center']) @ nd) / .02),
                                                         -np.linalg.norm(c[1] - base_xy)))
                n_pk, pl = 0, None
                for pk in _pick_cands(ctx, st, arm, egg, _place_yaw(io, arm, order[0][1])):
                    n_pk += 1
                    for i, c, _, _, _ in order:
                        pl = _plan_place(ctx, st, arm, c, pk['q_lift'], pk['yaw'], _egg_axis_h(pk['R'], egg['yaw']), max_lean)
                        if pl is not None:
                            pl['i'] = i
                            break
                    if pl is not None or n_pk >= st['p']['pick_cands']:
                        break
                if n_pk == 0:
                    first and ctx.log('pick_infeasible', arm=arm, egg=egg['center'].round(3).tolist())
                    continue
                if pl is None:
                    ctx.log('place_infeasible', arm=arm, egg=egg['center'].round(3).tolist(), picks=n_pk, max_lean=max_lean,
                             rej=dict(st.pop('place_rej', {})))
                    continue
                st.pop('place_rej', None)
                ctx.log('plan_found', arm=arm, pick_rank=n_pk, tilt=pk['tilt'], pitch=pl['tilt'], max_lean=max_lean,
                        lid_check=st.get('lid_check'), lid_rej_pick=st.get('lid_rej_pick', 0))
                return _execute(ctx, st, egg, pk, pl)
    return 'no_feasible_plan'


def _sam3_refine(ctx, st, rec, tz, egg, ev):
    p = st['p']
    t0 = time.time()
    try:
        from agraph.local_vision import Sam3Client
        dets = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout']).detect(
            np.asarray(rec['rgb'])[..., :3], ['egg'], keep=10, min_score=p['sam3_min_score'])
    except Exception as exc:
        ev['sam3'] = 'unavailable: ' + str(exc)[:60]
        return None
    r = EP.refine_egg_masks(rec, tz, egg['center'], [d['mask'] for d in dets], dict(max_dist=p['wrist_max_dist']))
    ev['sam3'] = dict(n=len(dets), dt=round(time.time() - t0, 2),
                      dims=None if r is None else np.round(r['dims'], 3).tolist())
    return r


def _refine(ctx, st, arm, egg, pk, pl, ev):
    """Wrist look from the view pose: refined egg center/yaw -> new grasp + place plans (same cup/tilt) when
    they are IK-feasible; otherwise the head-camera plans stay."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    try:
        rec = ctx.perception._new_frame('egg_wrist', wrist=arm)
    except Exception as exc:
        ev['wrist'] = 'unavailable: ' + str(exc)[:80]
        return pk, pl
    tz = st['scan']['table_z']
    pca = p['wrist_pca_yaw']
    if isinstance(pca, (list, tuple)):
        pca = arm in pca
    r = EP.refine_egg(rec, tz, egg['center'], dict(max_dist=p['wrist_max_dist'], pca_yaw=pca))
    if p['sam3_wrist'] and (r is None or not (p['egg_len_min'] <= r['dims'][0] <= p['egg_len_max'])):
        r = _sam3_refine(ctx, st, rec, tz, egg, ev) or r
    if r is None:
        ev['wrist'] = 'no_egg'
        return pk, pl
    ev['wrist'] = dict(c=np.round(r['center'], 4).tolist(), yaw=round(math.degrees(r['yaw'])), dims=np.round(r['dims'], 3).tolist(),
                       top=round(r['top'], 3), shift=round(r['shift'], 4))
    if 'yaw_pca' in r:
        ev['wrist'].update(yaw_cap=round(math.degrees(r['yaw_cap'])), yaw_pca=round(math.degrees(r['yaw_pca'])), el=r['el'],
                           len_pca=r['len_pca'])
    if not (p['egg_len_min'] <= r['dims'][0] <= p['egg_len_max']):
        ev['wrist_used'] = False
        return pk, pl
    off = 0. if r.get('table_w') is None else float(np.clip(r['table_w'] - tz, -p['wood_off_max'], p['wood_off_max']))
    wtop = r['top'] - off
    top = (.5 * (wtop + egg['top']) if r['shift'] < p['fuse_shift'] else wtop) - p['top_bias']
    ev['top_fused'] = dict(off=round(off, 4), wtop=round(wtop, 4), top=round(top, 4))
    egg2 = dict(egg, center=np.asarray(r['center']), yaw=r['yaw'],
                top=float(np.clip(top, egg['top'] - p['wrist_top_tol'], egg['top'] + p['wrist_top_tol'])))
    base_xy = io.base_transform(arm)[:2, 3]
    z = tz + egg2['top'] - p['grasp_below_top'] - p['grasp_extra_low']
    seed = np.asarray(io.q[arm], float)
    for _, margin, dyaw, yaw in _grasp_yaws(ctx, st, arm, egg2, _place_yaw(io, arm, pl['cup'])):
        R = tilted(down_frame(yaw), base_xy, egg2['center'], pk['tilt'])
        Pre, G, L = _pick_poses(st, egg2, R, z)
        qs = mv.chain_ik(arm, [Pre, G, L], seed)
        if qs is None:
            continue
        pl2 = _relay_drop(ctx, st, arm, qs[-1][-1], R, pl['cup']) if pl.get('relay') else \
            _plan_place(ctx, st, arm, pl['cup'], qs[-1][-1], yaw, _egg_axis_h(R, egg2['yaw']))
        if pl2 is None:
            continue
        pl2['i'] = pl['i']
        ev['wrist_used'] = dict(dyaw=float(dyaw), margin=round(float(margin), 4))
        return dict(pk, Pre=Pre, G=G, L=L, R=R, yaw=yaw, dyaw=float(dyaw), egg_used=egg2), pl2
    ev['wrist_used'] = False
    return pk, pl


def _pre_look(ctx, st, arm, egg, pk, ev):
    """md: second stationary wrist look from Pre (closer, ~8 cm above the egg): average its egg center/top (table-offset
    corrected) with the estimate behind G, re-aim G/L when the short chain stays IK-feasible."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    ref = pk.get('egg_used') or egg
    try:
        rec = ctx.perception._new_frame('egg_pre', wrist=arm)
    except Exception as exc:
        ev['pre'] = 'unavailable'
        return pk
    tz = st['scan']['table_z']
    r = EP.refine_egg(rec, tz, ref['center'], dict(max_dist=p['pre_max_dist']))
    if r is None or not (p['egg_len_min'] <= r['dims'][0] <= p['egg_len_max']):
        ev['pre'] = 'no_egg' if r is None else dict(dims=np.round(r['dims'], 3).tolist())
        return pk
    off = 0. if r.get('table_w') is None else float(np.clip(r['table_w'] - tz, -p['wood_off_max'], p['wood_off_max']))
    top2 = r['top'] - off - p['top_bias']
    top = float(np.clip(.5 * (ref['top'] + top2), ref['top'] - p['pre_top_tol'], ref['top'] + p['pre_top_tol']))
    c = .5 * (np.asarray(ref['center'], float) + np.asarray(r['center'], float))
    ev['pre'] = dict(c=np.round(r['center'], 4).tolist(), top=round(top2, 4), off=round(off, 4), shift=round(r['shift'], 4),
                     used=False)
    G2 = pk['G'].copy()
    G2[:2, 3] = c
    G2[2, 3] = tz + top - p['grasp_below_top']
    L2 = G2.copy()
    L2[2, 3] += p['lift']
    if mv.chain_ik(arm, [G2, L2], np.asarray(io.q[arm], float)) is None:
        return pk
    ev['pre']['used'] = True
    return dict(pk, G=G2, L=L2)


def _wall_adjust(ctx, st, arm, egg, pk, g_open, gsh, ev):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    bc = st.get('basket_c')
    if bc is None:
        return pk, g_open
    r = np.asarray(egg['center'], float)[:2] - bc
    rn = float(np.linalg.norm(r))
    if rn < p['wall_rmin']:
        return pk, g_open
    G = pk['G']
    c = G[:3, :3] @ np.asarray(io.closing_axis(arm), float)
    ch = c[:2] / max(np.linalg.norm(c[:2]), 1e-9)
    cosv = float(ch @ (r / rn))
    w = dict(cos=round(cosv, 2), r=round(rn, 3))
    if abs(cosv) < p['wall_cos']:
        ev['wall'] = w
        return pk, g_open
    out = {k: pk[k].copy() for k in ('Pre', 'G', 'L')}
    do_shift = bool(p['wall_shift']) and arm in (p['wall_shift_arms'] or p['wall_arms']) and \
        abs(cosv) >= (p['wall_shift_cos'] if p['wall_shift_cos'] is not None else p['wall_cos'])
    if p['wall_dz']:
        for k in ('G', 'L'):
            out[k][2, 3] += float(p['wall_dz'])
        w['dz'] = float(p['wall_dz'])
    if do_shift:
        for k in out:
            out[k][:3, 3] -= gsh * (out[k][:3, :3] @ np.asarray(io.closing_axis(arm), float))
            out[k][:3, 3] += -float(p['wall_shift']) * cosv * np.r_[ch, 0.]
        w['shift'] = round(-float(p['wall_shift']) * cosv, 4)
    if p['wall_roll']:
        zt = G[:3, :3][:, 2]
        sgn = math.copysign(1., cosv)
        for th in (math.radians(p['wall_roll']), -math.radians(p['wall_roll'])):
            Rz = Rotation.from_rotvec(zt * th).as_matrix()
            if (Rz @ (sgn * c))[2] > 0:
                break
        for k in ('Pre', 'G'):
            out[k][:3, :3] = Rz @ out[k][:3, :3]
        w['roll'] = round(math.degrees(th), 1)
    if do_shift or p['wall_roll'] or p['wall_dz']:
        qs = mv.chain_ik(arm, [out['Pre'], out['G'], out['L']], np.asarray(io.q[arm], float))
        if qs is None:
            w['no_ik'] = True
            ev['wall'] = w
            return pk, g_open
        pk = dict(pk, **out)
    if p['wall_open']:
        g_open = _grip_cmd(io, arm, float(p['wall_open']))
        w['open'] = float(p['wall_open'])
    ev['wall'] = w
    return pk, g_open


def _execute(ctx, st, egg, pk, pl):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    arm = pk['arm']
    st['attempts'] += 1
    st.setdefault('tried_since_clean', []).append(np.asarray(egg['center'], float).copy())
    ev = dict(arm=arm, egg=egg['center'].round(3).tolist(), egg_yaw=round(math.degrees(egg['yaw'])),
              egg_top=round(egg['top'], 3), tilt=pk['tilt'], dyaw=pk['dyaw'], margin=pk['margin'], cup=pl['i'],
              cup_xy=np.round(pl['cup'], 3).tolist(), step0=io.action_count)
    for other in io.arms:
        if other != arm and float(np.max(np.abs(io.joints(other) - st['park_q'][other]))) > .05:
            _park(ctx, [other])
    ph = ev['ph'] = {}
    tick = [io.action_count]
    sm = bool(p['smooth'])

    def mark(k):
        ph[k] = ph.get(k, 0) + io.action_count - tick[0]
        tick[0] = io.action_count
    mark('park_other')
    g_open = _grip_cmd(io, arm, p['grasp_open_arm'].get(arm, p['grasp_open']))
    fc = p['free_cap'] or p['joint_cap']
    if pk.get('q_view') is not None:
        mv.joints_to({arm: pk['q_view']}, grips={arm: g_open}, cap=fc)
    else:
        mv.line(arm, pk['View'], g_open, cap=fc)
    mark('view')
    if p['wrist_refine']:
        pk, pl = _refine(ctx, st, arm, egg, pk, pl, ev)
    ev.update(pitch=pl['tilt'], lean=pl.get('lean'), turn=pl['turn'], rel_lift=pl['lift'], dyaw_exec=pk['dyaw'],
              spin=pl.get('spin'), arm_need=pl.get('arm_need'), arm_worst=pl.get('arm_worst'), bias=pl.get('bias'),
              lean_from=pl.get('lean_from'))
    if p['grasp_off'] and not pl.get('relay'):
        _grasp_offset(pk, pl, egg, ev, p)
    _goff = ((p['f21'] or {}).get('goff') or {}).get(arm)
    if _goff and not p['grasp_off'] and not pl.get('relay') and not st.get('f21_no_goff'):
        _grasp_offset(pk, pl, egg, ev, dict(p, grasp_off=float(_goff)))
        ev['f21_goff'] = ev.get('grasp_off')
    gsh = float(p['grasp_shift_arm'].get(arm, 0.))
    if gsh:
        try:
            c = np.asarray(io.closing_axis(arm), float)
            for k in ('Pre', 'G', 'L'):
                T = pk[k].copy()
                T[:3, 3] += gsh * (T[:3, :3] @ c)
                pk[k] = T
            ev['grasp_shift'] = gsh
        except Exception:
            pass
    if p['wall'] and arm in p['wall_arms']:
        pk, g_open = _wall_adjust(ctx, st, arm, egg, pk, g_open, gsh, ev)
    mv.line(arm, pk['Pre'], g_open, cap=fc)
    if p['pre_look']:
        pk = _pre_look(ctx, st, arm, egg, pk, ev)
    mark('pre')
    mv.line(arm, pk['G'], g_open, piece=.03, final_tol=p['grasp_tol'], settle=p['grasp_settle'], stall=p['grasp_stall'])
    mark('down')
    ev['grasp_err'] = np.round(io.tcp(arm)[:3, 3] - pk['G'][:3, 3], 4).tolist()
    if ev['grasp_err'][2] > p['grasp_block_dz']:
        st.setdefault('bad_grasps', []).append((np.asarray(egg['center'], float).copy(), float(pk['yaw'])))
        ev['result'] = 'grasp_blocked'
        mv.line(arm, pk['Pre'], g_open)
        ev['actions'] = io.action_count - ev['step0']
        ctx.log('egg_attempt', **ev)
        return 'grasp_missed'
    if ev['grasp_err'][2] > p['contact_dz']:
        Gc = pk['G'].copy()
        Gc[2, 3] = io.tcp(arm)[2, 3] + p['contact_up']
        mv.line(arm, Gc, g_open, piece=.02, final_tol=p['grasp_tol'], settle=2)
        pk = dict(pk, G=Gc)
        ev['contact'] = True
    careful = p['careful'] and (arm in p['careful_arms'] or arm in st.setdefault('dropped_arms', set()))
    cap = p['careful_cap'] if careful else p['loaded_cap_arm'].get(arm, p['loaded_cap'])
    ev['careful'] = bool(careful)
    n_close = p['careful_close'] if careful else p['close_actions']
    nr = int(p['close_ramp_arm'].get(arm, 0))
    for k in range(nr):
        mv.hold(arm, g_open * (1. - (k + 1.) / (nr + 1.)), 1)
    cs = p['close_stage_arm'].get(arm)
    if cs:
        mv.hold(arm, _grip_cmd(io, arm, float(cs[0])), int(cs[1]))
        ev['close_stage'] = list(cs)
    mv.hold(arm, 0, n_close)
    mark('close')
    _recenter(ctx, st, arm, pk, g_open, n_close, ev)
    mark('recenter')
    mv.line(arm, pk['L'], 0, cap=cap, smooth=sm)
    mark('lift')
    ev['fingers'] = round(float(np.mean(io.fingers(arm))), 4)
    gv = _gv(ctx, arm, 'check_offcenter')
    if gv is not None:
        ev['gv'] = dict(verdict=gv.get('verdict'), points=gv.get('points'), offset=gv.get('offset_m'),
                        s_axis=gv.get('s_axis'))
        st['gv_s'] = gv.get('s_img') if p['gv_img'] else gv.get('s_axis')
        st['gv_pts'] = gv.get('points')
        ev['gv'].update(px=gv.get('px_off'), s_img=gv.get('s_img'), gap=gv.get('gap_px'), obj=gv.get('obj'))
    else:
        st['gv_s'] = st['gv_pts'] = None
    if (gv is not None and gv.get('verdict') == 'empty') or (gv is None and not _held(ctx, arm)):
        ev['result'] = 'grasp_missed'
        ctx.log('egg_attempt', **ev)
        mv.hold(arm, 1, 2)
        return 'grasp_missed'
    if (p['f21'] or {}).get('reclose') and not _f21_reclose(ctx, st, arm, pk, cap, n_close, ev):
        ev['result'] = 'grasp_missed'
        ev['actions'] = io.action_count - ev['step0']
        ctx.log('egg_attempt', **ev)
        mv.hold(arm, 1, 2)
        return 'grasp_missed'
    if not _reclose(ctx, st, arm, pk, cap, ev):
        ev['result'] = 'grasp_missed'
        ev['actions'] = io.action_count - ev['step0']
        ctx.log('egg_attempt', **ev)
        mv.hold(arm, 1, 2)
        return 'grasp_missed'
    if not _putback(ctx, st, arm, pk, g_open, n_close, cap, ev):
        ev['result'] = 'grasp_missed'
        ev['actions'] = io.action_count - ev['step0']
        ctx.log('egg_attempt', **ev)
        mv.hold(arm, 1, 2)
        return 'grasp_missed'
    _center_place(ctx, st, arm, pl, ev)
    mark('putback')
    if p['pre_pitch'] and not pl.get('relay'):
        T = pl['Ab'].copy()
        T[:3, 3] = pk['L'][:3, 3] + [0., 0., float(p['pre_pitch'][0])]
        try:
            mv.line(arm, T, 0, cap=float(p['pre_pitch'][1]), yaw_piece=math.radians(10.))
            ev['pre_pitch'] = True
        except IKFailure:
            ev['pre_pitch'] = False
        mark('prepitch')
    yp = math.radians(p['loaded_yaw_piece_arm'].get(arm, p['loaded_yaw_piece_deg']))
    ocp = p['oc_carry_pts'].get(arm)
    ramp = 0
    if ocp and (st.get('gv_pts') or 0) > ocp and not pl.get('relay'):
        cap = min(cap, float(p['oc_carry_cap']))
        ramp = int(p['oc_carry_ramp'])
        ev['oc_carry'] = True
    mv.line(arm, pl['Ab'], 0, cap=cap, yaw_piece=yp, smooth=sm, ramp=ramp)
    mark('carry')
    if p['tilt_look'] and not pl.get('relay'):
        _tilt_look(ctx, st, arm, ev)
    gd = _gv(ctx, arm, 'check_dropped')
    ev['gv_above_cup'] = None if gd is None else dict(verdict=gd.get('verdict'), points=gd.get('points'), gap=gd.get('gap_px'),
                                                   obj=gd.get('obj'))
    if pl.get('relay'):
        mv.line(arm, pl['Rel'], 0, piece=.03, cap=cap, smooth=sm, stall=p['grasp_stall'])
        mark('descend')
        mv.hold(arm, _grip_cmd(io, arm, p['place_open']), p['release_wait'])
        mv.line(arm, pl['Up'], 1, smooth=sm)
        mark('release')
        ev['result'] = 'dropped_in_carry' if gd is not None and gd.get('verdict') == 'dropped' else 'relayed'
        ev['actions'] = io.action_count - ev['step0']
        ctx.log('egg_attempt', **ev)
        return 'relayed'
    if p['drop_skip'] and gd is not None and gd.get('verdict') == 'dropped':
        mv.hold(arm, 0, 1)
        gd2 = _gv(ctx, arm, 'check_dropped')
        ev['drop_recheck'] = None if gd2 is None else gd2.get('verdict')
        if gd2 is not None and gd2.get('verdict') == 'dropped':
            mv.hold(arm, 1, 1)
            mark('descend')
            mv.line(arm, pl['Out'], 1, smooth=sm, cap=p['free_cap'])
            mark('out')
            ev['result'] = 'dropped_in_carry'
            ev['drop_skip'] = True
            st.setdefault('dropped_arms', set()).add(arm)
            st['n_drop'] = st.get('n_drop', 0) + 1
            ev['actions'] = io.action_count - ev['step0']
            ctx.log('egg_attempt', **ev)
            return 'placed'
    if p['desc_seg']:
        M = pl['Rel'].copy()
        M[2, 3] += float(p['desc_seg'][0])
        mv.line(arm, M, 0, piece=p['careful_piece'] if careful else .03, cap=cap, smooth=sm)
        if int(p['desc_seg'][2]):
            mv.hold(arm, 0, int(p['desc_seg'][2]))
        mv.line(arm, pl['Rel'], 0, piece=.01, cap=float(p['desc_seg'][1]))
    else:
        mv.line(arm, pl['Rel'], 0, piece=p['careful_piece'] if careful else .03, cap=cap, smooth=sm)
    rec = dict(arm=arm, Rel=pl['Rel'].copy(), Up=pl['Up'].copy(), q_rel=np.asarray(io.q[arm], float).copy())
    ev['fingers_at_release'] = round(float(np.mean(io.fingers(arm))), 4)
    g_rel = _grip_cmd(io, arm, p['place_open'])
    mark('descend')
    mv.hold(arm, g_rel, p['release_wait'])
    if p['rel_squeeze']:
        _rel_squeeze(ctx, st, arm, pl, g_rel, ev)
    if p['rel_slow']:
        U1 = pl['Rel'].copy()
        U1[2, 3] += float(p['rel_slow'][0])
        mv.line(arm, U1, g_rel, cap=float(p['rel_slow'][1]))
    mv.line(arm, pl['Up'], g_rel, smooth=sm)
    rec['q_up'] = np.asarray(io.q[arm], float).copy()
    mark('release')
    if 'up' in p['place_chk']:
        _place_check(ctx, st, arm, pl, ev, 'up')
    mv.line(arm, pl['Out'], 1, smooth=sm, cap=p['free_cap'])
    rec['q_out'] = np.asarray(io.q[arm], float).copy()
    mark('out')
    if 'out' in p['place_chk']:
        _place_check(ctx, st, arm, pl, ev, 'out')
    ev['result'] = 'dropped_in_carry' if gd is not None and gd.get('verdict') == 'dropped' else 'placed'
    if ev['result'] != 'placed':
        st.setdefault('dropped_arms', set()).add(arm)
        st['n_drop'] = st.get('n_drop', 0) + 1
    if ev['result'] == 'placed':
        st['filled'].append(pl['i'])
        st.setdefault('rel_rec', {})[pl['i']] = rec
    ev['actions'] = io.action_count - ev['step0']
    ctx.log('egg_attempt', **ev)
    if ev['result'] == 'placed' and p['place_fix']:
        _place_fix(ctx, st, pl, ev)
    return 'placed'


def _held_axis(rec, dets, T, c, r):
    """f1026h: the held egg in one view: the SAM3 'egg' mask with the most model-depth points within r of the TCP.
    Returns the 3D PCA axis of those points and, from the mask's 2D principal direction, the egg axis angle th
    (deg) in the pinch plane (perpendicular to the closing axis c, th = 0 vertical) whose projection matches it."""
    P = EP.world_points(rec)
    K, Tc = np.asarray(rec['K'], float), np.asarray(rec['T_world_camera'], float)
    best = None
    for d in dets:
        m = np.asarray(d['mask'], bool)
        if m.shape != P.shape[:2]:
            continue
        Q = P[m]
        ok = np.isfinite(Q[:, 0]) & (np.linalg.norm(Q - T[:3, 3], axis=1) < r)
        if best is None or ok.sum() > best[0]:
            best = (int(ok.sum()), m, Q[ok], round(float(d.get('score', 0.)), 2))
    if best is None or best[0] < 30:
        return dict(n=0 if best is None else best[0])
    n, m, Q, sc = best
    out = dict(n=n, area=int(m.sum()), score=sc)
    w, V = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))
    a = V[:, -1] if V[2, -1] >= 0 else -V[:, -1]
    out.update(ax3=np.round(a, 3).tolist(), tilt3=round(math.degrees(math.acos(min(1., abs(a[2])))), 1),
               ev3=np.round(np.sqrt(np.maximum(w[::-1], 0)), 4).tolist(), mean3=np.round(Q.mean(0) - T[:3, 3], 4).tolist())
    yy, xx = np.nonzero(m)
    top = int(yy.min())
    out['f'] = [top] + [int(m[min(top + k, m.shape[0] - 1)].sum()) for k in (10, 30, 60)] + [round(m.sum() / 1e3, 3)]
    C2 = np.cov(np.stack((xx, yy)).astype(float))
    w2, V2 = np.linalg.eigh(C2)
    d2 = V2[:, -1]
    out.update(dir2=round(math.degrees(math.atan2(d2[1], d2[0])), 1), elong=round(float(np.sqrt(w2[-1] / max(w2[0], 1e-9))), 2),
               c2=[round(float(xx.mean()), 1), round(float(yy.mean()), 1)])
    u = np.array([0., 0., 1.]) - c * c[2]
    u /= max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(c, u)
    X = Q.mean(0)
    pj = lambda Y: np.array([float(np.ravel(z)[0]) for z in EP._project(K, Tc, Y[None, :])])
    best2 = None
    for th in range(-90, 91, 2):
        t = math.radians(th)
        aw = math.cos(t) * u + math.sin(t) * v
        g = pj(X + .02 * aw) - pj(X - .02 * aw)
        ln = float(np.hypot(*g))
        if ln < 1e-6:
            continue
        dang = abs(_wrap_pi(2. * (math.atan2(g[1], g[0]) - math.atan2(d2[1], d2[0])))) / 2.
        if best2 is None or dang < best2[0]:
            best2 = (dang, th, ln)
    if best2 is not None:
        out.update(th2=best2[1], res2=round(math.degrees(best2[0]), 1), plen=round(best2[2], 1))
    return out


def _tilt_look(ctx, st, arm, ev):
    """f1026h (log only): look at the held egg at carry end from the views in tilt_look (own / other wrist, head)."""
    io, p = ctx.skills.io, st['p']
    T = np.asarray(io.tcp(arm), float)
    try:
        c = T[:3, :3] @ np.asarray(io.closing_axis(arm), float)
    except Exception:
        c = T[:3, 0]
    tl = ev['tl'] = dict(tcp=np.round(T[:3, 3], 4).tolist(), R=np.round(T[:3, :3], 4).tolist(), c=np.round(c, 4).tolist(),
                         step=io.action_count)
    other = [a for a in io.arms if a != arm]
    for view in p['tilt_look']:
        t0 = time.time()
        try:
            w = arm if view == 'own' else (other[0] if view == 'other' else None)
            rec = ctx.perception._new_frame('tilt_' + view, wrist=w)
            from agraph.local_vision import Sam3Client
            dets = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout']).detect(
                np.asarray(rec['rgb'])[..., :3], ['egg'], keep=12, min_score=p['sam3_min_score'])
            r = _held_axis(rec, dets, T, c, p['tilt_r'])
            r.update(frame=rec['frame'], ndet=len(dets))
        except Exception as exc:
            r = dict(err=str(exc)[:80])
        r['dt'] = round(time.time() - t0, 2)
        tl[view] = r


def _grasp_offset(pk, pl, egg, ev, p):
    e = pk.get('egg_used') or egg
    e_h = _egg_axis_h(pk['R'], e['yaw'])
    e_h = e_h / max(np.linalg.norm(e_h), 1e-9)
    s_h = e_h if (pl['Rel'][:3, :3] @ e_h)[2] < 0 else -e_h
    u = pk['R'] @ s_h
    u[2] = 0.
    u = u / max(np.linalg.norm(u), 1e-9)
    d = float(p['grasp_off'])
    w = ev.get('wrist')
    if isinstance(w, dict) and w.get('dims'):
        d = min(d, p['grasp_off_frac'] * float(w['dims'][0]))
    for k in ('Pre', 'G', 'L'):
        T = pk[k].copy()
        T[:3, 3] -= d * u
        pk[k] = T
    s = pl['Rel'][:3, :3] @ s_h
    for k in ('Ab', 'Rel', 'Up'):
        T = pl[k].copy()
        T[:3, 3] -= d * s
        pl[k] = T
    ev['grasp_off'] = round(d, 4)


def _rel_squeeze(ctx, st, arm, pl, g_rel, ev):
    """f1026e: right after the release the open jaws still straddle the egg in its hole: close to funnel_w (egg
    ~.041) and reopen -- centres it along the closing axis / stands a tilted one up -- turn the hand 90 deg about
    the approach axis and again, then lift straight up before the planned Up (no wrist turn near the egg)."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    a0 = io.action_count
    g_sq = _grip_cmd(io, arm, p['funnel_w'])
    T = pl['Rel'].copy()
    d = ev['rel_squeeze'] = dict(turned=None)
    try:
        for turn in ((0., 90.) if p['rel_squeeze_turn'] else (0.,)):
            if turn:
                for sg in (1., -1.):
                    Tt = T.copy()
                    Tt[:3, :3] = T[:3, :3] @ Rotation.from_euler('x', sg * turn, degrees=True).as_matrix()
                    try:
                        mv.line(arm, Tt, g_rel, cap=p['joint_cap'], settle=2)
                        d['turned'] = sg
                        break
                    except IKFailure:
                        continue
                if d['turned'] is None:
                    break
            for _ in range(int(p['funnel_squeezes'])):
                mv.hold(arm, g_sq, p['funnel_close'])
                mv.hold(arm, g_rel, 2)
        if d['turned'] is not None and p['rel_squeeze_lift']:
            U = io.tcp(arm).copy()
            U[2, 3] = pl['Up'][2, 3] - .02
            mv.line(arm, U, g_rel)
    except IKFailure as exc:
        d['ik_error'] = str(exc)[:120]
    d['acts'] = io.action_count - a0


def _place_fix(ctx, st, pl, ev):
    """md41: the wrist check right after the release (_place_check) sees the egg of the target cup lying (long
    footprint) / off the cup centre -> re-pick it at once, across its short axis, and place it again (md39 re-pick
    path); the hand is still over the holder and the budget is at its largest here."""
    p = st['p']
    if st.get('fixing') or len(st.setdefault('fixed', [])) >= p['fix_max']:
        return
    r = (ev.get('pchk') or {}).get(p['fix_view'])
    if not isinstance(r, dict) or not r.get('inst'):
        return
    x = r['inst'][0]
    if x['off'] > p['fix_near'] or x['long'] > p['fix_long_max'] or not (x['long'] > p['fix_long'] or x['off'] > p['fix_off'] or x['top'] > p['fix_top']):
        return
    sc = st['scan']
    h = sc['holder']
    fx = dict(cup=pl['i'], inst=x, left=st['mv'].remaining())
    if fx['left'] < p['fix_min_left']:
        fx['skip'] = 'budget'
        ctx.log('place_fix', **fx)
        return
    st['fixed'].append(pl['i'])
    yaw = math.radians(x['yaw'])
    egg = dict(center=np.asarray(x['c'], float), yaw=yaw, top=float(x['top'] + h['rim']), dims=np.array([x['long'], x['short']]),
               n=x['n'])
    yc = yaw + math.pi / 2
    gs = [dict(closing=np.array([math.cos(yc), math.sin(yc), 0.]), observed_span=float(x['short']), tilt=0., score=0.)]
    st['fixing'] = True
    try:
        fx['go'] = _regrasp_go(ctx, st, sc, fx, pl['i'], egg, gs)
    except (IKFailure, OutOfActions) as exc:
        fx['error'] = type(exc).__name__
        if isinstance(exc, OutOfActions):
            raise
    finally:
        st['fixing'] = False
        ctx.log('place_fix', **{k: v for k, v in fx.items() if k != 'tries'}, tries=fx.get('tries'))


def _place_check(ctx, st, arm, pl, ev, tag):
    p = st['p']
    sc = st['scan']
    tz, h = sc['table_z'], sc['holder']
    out = ev.setdefault('pchk', {})
    try:
        rec = ctx.perception._new_frame('pchk_' + tag, wrist=arm)
    except Exception as exc:
        out[tag] = 'unavailable: ' + str(exc)[:60]
        return None
    r = out[tag] = dict(frame=rec['frame'])
    t0 = time.time()
    try:
        from agraph.local_vision import Sam3Client
        dets = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout']).detect(
            np.asarray(rec['rgb'])[..., :3], ['egg'], keep=10, min_score=p['sam3_min_score'])
    except Exception as exc:
        r['sam3'] = 'unavailable: ' + str(exc)[:60]
        return None
    P = EP.world_points(rec)
    cup = np.asarray(pl['cup'], float)
    inst = []
    for d in dets:
        m = ndimage.binary_erosion(np.asarray(d['mask'], bool), iterations=2)
        Q = P[m]
        Q = Q[np.isfinite(Q).all(1)]
        Q = Q[(Q[:, 2] > tz + .005) & (Q[:, 2] < tz + .2)]
        if len(Q) < 30:
            continue
        c = np.median(Q[:, :2], 0)
        if np.linalg.norm(c - np.asarray(h['center'], float)) > .10:
            continue
        _, yaw, dims = EP.rect(Q[:, :2])
        inst.append(dict(c=np.round(c, 4).tolist(), off=round(float(np.linalg.norm(c - cup)), 4), long=round(float(dims[0]), 4),
                         short=round(float(dims[1]), 4), top=round(float(np.quantile(Q[:, 2], .95) - tz - h['rim']), 4),
                         n=int(len(Q)), px=int(m.sum()), score=round(float(d.get('score', 0.)), 2), yaw=round(math.degrees(yaw))))
    inst.sort(key=lambda x: x['off'])
    r.update(n=len(dets), inst=inst[:5], dt=round(time.time() - t0, 2))
    return r


def _reclose(ctx, st, arm, pk, cap, ev):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    thr, pts = p['recl_pts'].get(arm), st.get('gv_pts')
    if thr is None or pts is None or pts <= thr or mv.remaining() < p['recl_min_left']:
        return True
    a0 = io.action_count
    try:
        c = pk['L'][:3, :3] @ np.asarray(io.closing_axis(arm), float)
    except Exception:
        return True
    G = pk['L'].copy()
    G[2, 3] -= p['lift']
    Down = G.copy()
    Down[2, 3] += p['putback_above']
    G2, L2 = G.copy(), pk['L'].copy()
    G2[:3, 3] += float(p['recl_shift']) * c
    L2[:3, 3] += float(p['recl_shift']) * c
    mv.line(arm, Down, 0, piece=.02, cap=cap)
    mv.hold(arm, _grip_cmd(io, arm, float(p['recl_open_w'])), int(p['recl_open_n']))
    mv.line(arm, G2, _grip_cmd(io, arm, float(p['recl_open_w'])), piece=.02, final_tol=p['grasp_tol'], settle=2)
    mv.hold(arm, 0, int(p['recl_close']))
    mv.line(arm, L2, 0, cap=cap)
    pk['L'] = L2
    gv = _gv(ctx, arm, 'check_offcenter')
    st['gv_s'] = None if gv is None else gv.get('s_img') if p['gv_img'] else gv.get('s_axis')
    st['gv_pts'] = None if gv is None else gv.get('points')
    ev['recl'] = dict(pts0=pts, pts1=st['gv_pts'], v=None if gv is None else gv.get('verdict'), n=io.action_count - a0)
    return not ((gv is not None and gv.get('verdict') == 'empty') or (gv is None and not _held(ctx, arm)))


def _putback(ctx, st, arm, pk, g_open, n_close, cap, ev):
    """v23: the right hand lifts eggs either centered (.020/.020) or in one fixed off-center state
    (.0248/.0146, the same after a TCP-shifted re-close = a hand property, not where the egg sat); v20-v22
    off-center lifts dropped 15/20 in carry, centered ones 2/34. An off-center lift is set back down where it
    was picked, released, the hand backs off along the approach axis and grasps afresh. False = egg lost."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    for _ in range(p['putbacks']):
        fp = np.asarray(io.fingers(arm), float)
        narrow = (len(fp) >= 2 and arm in p['narrow_arms'] and abs(fp[0] - fp[1]) <= p['lift_asym_tol']
                  and .5 * (fp[0] + fp[1]) < p['narrow_tol'] and _held(ctx, arm))
        asym = len(fp) >= 2 and abs(fp[0] - fp[1]) > p['lift_asym_tol']
        tol, s_ax = p['gv_putback_tol'], st.get('gv_s')
        off = tol is not None and arm in p['gv_putback_arms'] and s_ax is not None and abs(s_ax) > tol
        thr, pts = p['gv_putback_pts'].get(arm), st.get('gv_pts')
        if thr is not None and pts is not None and pts > thr:
            off = True
            ev['pts_putback'] = ev.get('pts_putback', 0) + 1
        if not (asym or narrow or off) or mv.remaining() < p['putback_min_left']:
            break
        if off:
            ev['gv_putback'] = ev.get('gv_putback', 0) + 1
        if narrow:
            ev['narrow_putback'] = ev.get('narrow_putback', 0) + 1
        G = pk['L'].copy()
        G[2, 3] -= p['lift']
        Down = G.copy()
        Down[2, 3] += p['putback_above']
        Back = G.copy()
        Back[:3, 3] += -G[:3, 0] * p['pre_above']
        if p['putback_back'] is not None:
            Back = G.copy()
            Back[:3, 3] += -G[:3, 0] * float(p['putback_back'])
        g_pb = g_open if p['putback_open_w'] is None else _grip_cmd(io, arm, float(p['putback_open_w']))
        mv.line(arm, Down, 0, piece=.02, cap=cap)
        mv.hold(arm, g_pb, p['recenter_open'])
        mv.line(arm, Back, g_pb)
        if p['putback_look'] and pk.get('egg_used') is not None:
            pk2 = _pre_look(ctx, st, arm, pk['egg_used'], dict(pk, G=G.copy(), L=pk['L'].copy()), ev)
            if isinstance(ev.get('pre'), dict) and ev['pre'].get('used'):
                gsh = float(p['grasp_shift_arm'].get(arm, 0.))
                sh = np.zeros(3)
                try:
                    sh = gsh * (G[:3, :3] @ np.asarray(io.closing_axis(arm), float))
                except Exception:
                    pass
                xy = pk2['G'][:2, 3] + sh[:2]
                ev['pb_look'] = np.round(xy - G[:2, 3], 4).tolist()
                G[:2, 3] = xy
                pk['L'] = pk['L'].copy()
                pk['L'][:2, 3] = xy
        mv.line(arm, G, g_pb, piece=.03, final_tol=p['grasp_tol'], settle=p['grasp_settle'])
        mv.hold(arm, 0, n_close)
        mv.line(arm, pk['L'], 0, cap=cap)
        gv = _gv(ctx, arm, 'check_offcenter')
        st['gv_s'] = None if gv is None else gv.get('s_img') if p['gv_img'] else gv.get('s_axis')
        st['gv_pts'] = None if gv is None else gv.get('points')
        ev.setdefault('putback', []).append(dict(before=np.round(fp, 4).tolist(), s_after=st['gv_s'], pts_after=st['gv_pts'],
                                                 gv_after=None if gv is None else gv.get('verdict')))
        if (gv is not None and gv.get('verdict') == 'empty') or (gv is None and not _held(ctx, arm)):
            return False
    return True


def _center_place(ctx, st, arm, pl, ev):
    io, p = ctx.skills.io, st['p']
    fp = np.asarray(io.fingers(arm), float)
    if p['gv_center'] and st.get('gv_s') is not None:
        s = float(st['gv_s'])
        if not p['place_center'] or abs(s) <= .5 * p['asym_tol']:
            return
    elif not p['place_center'] or len(fp) < 2 or abs(fp[0] - fp[1]) <= p['asym_tol']:
        return
    else:
        s = .5 * float(fp[0] - fp[1])
    try:
        c = np.asarray(io.closing_axis(arm), float)
    except Exception:
        return
    for k in ('Ab', 'Rel', 'Up'):
        T = pl[k].copy()
        T[:3, 3] -= s * (T[:3, :3] @ c)
        pl[k] = T
    ev['place_shift'] = round(s, 4)


def _recenter(ctx, st, arm, pk, g_open, n_close, ev):
    """v20: every carried-egg drop had an asymmetric grip at lift (fingers ~.025/.015 = egg 5 mm off the jaw
    center along the closing axis), every kept egg a symmetric one (.020/.020). After closing, an asymmetric
    grip is re-done with the TCP shifted by half the finger difference along the closing axis (URDF finger-0
    direction; the sign is flipped if the retry got worse)."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    fp = np.asarray(io.fingers(arm), float)
    ev['fingers_close'] = np.round(fp, 4).tolist()
    if len(fp) < 2 or abs(fp[0] - fp[1]) <= p['asym_tol'] or not _held(ctx, arm):
        return
    if arm not in p['recenter_arms']:
        ev['recenter_skip'] = True
        return
    try:
        c = np.asarray(io.closing_axis(arm), float)
    except Exception:
        return
    G = pk['G'].copy()
    sgn, tries = 1., []
    for _ in range(p['recenter_tries']):
        d = float(fp[0] - fp[1])
        G2 = G.copy()
        G2[:3, 3] += sgn * .5 * d * (G[:3, :3] @ c)
        mv.hold(arm, g_open, p['recenter_open'])
        mv.line(arm, G2, g_open, piece=.02, final_tol=p['grasp_tol'], settle=p['grasp_settle'])
        mv.hold(arm, 0, n_close)
        fp2 = np.asarray(io.fingers(arm), float)
        tries.append(np.round(fp2, 4).tolist())
        if abs(fp2[0] - fp2[1]) > abs(d) + .001:
            sgn = -sgn
        G, fp = G2, fp2
        if abs(fp[0] - fp[1]) <= p['asym_tol'] or not _held(ctx, arm):
            break
    ev['recenter'] = tries
    pk['L'] = G.copy()
    pk['L'][2, 3] += p['lift']


def _f21_reclose(ctx, st, arm, pk, cap, n_close, ev):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    c = p['f21']['reclose']
    if arm not in c.get('arms', ('right',)):
        return True
    for k in range(int(c.get('max', 1))):
        r0 = float(np.mean(io.fingers(arm)))
        if r0 < float(c.get('thr', .011)) or mv.remaining() < int(c.get('min_left', 150)):
            return True
        a0 = io.action_count
        G = pk['G'].copy()
        Down = G.copy()
        Down[2, 3] += float(c.get('above', .003))
        g_o = _grip_cmd(io, arm, float(c.get('open_w', .058)))
        mv.line(arm, Down, 0, piece=.02, cap=cap, stall=p['grasp_stall'])
        mv.hold(arm, g_o, int(c.get('open_n', 5)))
        sh = float(c.get('shift', 0.))
        L2 = pk['L'].copy()
        if sh:
            try:
                d = sh * (G[:3, :3] @ np.asarray(io.closing_axis(arm), float))
                G2 = G.copy()
                G2[:3, 3] += d
                L2[:3, 3] += d
                mv.line(arm, G2, g_o, piece=.02, final_tol=p['grasp_tol'], settle=2)
            except Exception:
                L2 = pk['L'].copy()
        mv.hold(arm, 0, int(c.get('close_n', n_close)))
        mv.line(arm, L2, 0, cap=cap)
        pk['L'] = L2
        r1 = float(np.mean(io.fingers(arm)))
        gv = _gv(ctx, arm, 'check_offcenter')
        st['gv_s'] = None if gv is None else gv.get('s_img') if p['gv_img'] else gv.get('s_axis')
        st['gv_pts'] = None if gv is None else gv.get('points')
        rec = dict(arm=arm, before=round(r0, 4), after=round(r1, 4), v=None if gv is None else gv.get('verdict'),
                   n=io.action_count - a0, k=k)
        ev.setdefault('f21_reclose', []).append(rec)
        ev['fingers'] = round(r1, 4)
        ctx.log('f21_reclose', **rec)
        if (gv is not None and gv.get('verdict') == 'empty') or (gv is None and not _held(ctx, arm)):
            return False
    return True


def _f21_early(ctx, st):
    p, mv = st['p'], st['mv']
    c = p['f21']['early_rg']
    sc = st['scan']
    h = sc.get('holder')
    if h is None or h['lid_top'] < p['lid_closed_below'] or sc.get('frame') is None or sc.get('rel') is None:
        return False
    done = st.setdefault('f21_rg', [])
    if len(done) >= int(c.get('max', 2)) or mv.remaining() < int(c.get('min_left', 220)):
        return False
    try:
        from agraph.local_vision import Sam3Client
        cl = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout'])
        eggs = lying_eggs_sam3(sc, h, lambda im: cl.detect(im, ['egg'], keep=10, min_score=p['sam3_min_score']), p)
    except Exception as exc:
        ctx.log('f21_early', error=f'{type(exc).__name__}: {exc}'[:160])
        return False
    eggs = sorted([e for e in eggs if e['cup'] not in done and e['aspect'] >= float(c.get('aspect', 0.))
                   and (c.get('unfilled', True) or e['cup'] in st['filled'])], key=lambda e: -e['area'])
    if not eggs:
        return False
    e = eggs[0]
    done.append(e['cup'])
    was_filled = e['cup'] in st['filled']
    yaw, cen = (e['yaw_pca'], np.asarray(e['c_pca'], float)) if 'yaw_pca' in e else (e['yaw'], e['center'])
    gs = []
    for dy in c.get('dyaws', (90.,)):
        yc = yaw + math.radians(float(dy))
        gs.append(dict(closing=np.array([math.cos(yc), math.sin(yc), 0.]), observed_span=float(e['dims'][1]), tilt=0., score=0.))
    egg = dict(center=cen, yaw=yaw, top=e['top'], dims=np.array(e['dims'], float), mask=e['mask'])
    rg = dict(cup=e['cup'], area=e['area'], aspect=e['aspect'], dc=e['dc'], top=round(e['top'], 3), left=mv.remaining(),
              was_filled=was_filled, n_found=len(eggs))
    a0 = st['io'].action_count
    n_att = st['attempts']
    st['f21_no_goff'] = True
    try:
        moved = bool(_regrasp_go(ctx, st, sc, rg, e['cup'], egg, gs))
    except OutOfActions:
        raise
    except Exception as exc:
        rg['error'] = f'{type(exc).__name__}: {exc}'[:160]
        moved = False
    finally:
        st['f21_no_goff'] = False
    st['attempts'] = n_att
    rg['acts'] = st['io'].action_count - a0
    ctx.log('f21_early', **{k: v for k, v in rg.items() if k != 'gs'})
    if not (moved or rg['acts'] > 0):
        return False
    _park(ctx)
    return True


def _eggs(ctx):
    st = _st(ctx)
    p = st['p']
    results = []
    stall = 0
    try:
        _park(ctx)
        verified = 0
        while st['attempts'] < p['max_egg_attempts'] and stall < p['max_stall']:
            if len(st['filled']) >= 4:
                if not p['unfill'] or verified >= p['verify_max'] or st['mv'].remaining() < p['verify_min_left']:
                    break
                verified += 1
                _park(ctx)
                _scan(ctx, f'verify_{verified}')
            else:
                _scan(ctx, f'eggs_{st["attempts"]}')
            if p['lie_early'] and st['filled'] and _lie_early(ctx, st):
                continue
            if (p['f21'] or {}).get('early_rg') and _f21_early(ctx, st):
                continue
            if p['api_drop'] and st.get('n_drop', 0) > st.get('api_drop_seen', 0):
                st['api_drop_seen'] = st['n_drop']
                if st['mv'].remaining() >= p['api_drop_min_left']:
                    ev_ = dict(at=st['io'].action_count)
                    try:
                        _park(ctx)
                        sc_ = _scan(ctx, 'api_drop')
                        moved = sc_['holder'] is not None and not sc_.get('sticky') and _api_audit(ctx, st, sc_, ev_, 'drop')
                    except OutOfActions:
                        raise
                    except Exception as exc:
                        ev_['error'] = f'{type(exc).__name__}: {exc}'[:200]
                        moved = False
                    ctx.log('api_drop', **ev_)
                    if moved:
                        _park(ctx)
                        continue
            try:
                r = _one_egg(ctx, st)
            except IKFailure as exc:
                r = 'ik_failure'
                ctx.log('egg_ik_failure', error=str(exc)[:400])
                st['attempts'] += 1
            results.append(r)
            st['last_r'] = r
            stall = 0 if r in ('placed', 'grasp_missed', 'ik_failure', 'relayed') else stall + 1
            parked = all(float(np.max(np.abs(st['io'].joints(a) - st['park_q'][a]))) < .05 for a in st['io'].arms)
            if r not in ('placed', 'grasp_missed', 'ik_failure', 'relayed'):
                if parked or r == 'lid_closed':
                    break
                _park(ctx)
                continue
            if r != 'placed':
                _park(ctx)
    except OutOfActions:
        results.append('out_of_actions')
    return NodeResult(PASS if st['filled'] else FAIL, None if st['filled'] else 'no_egg_placed',
                      dict(results=results, filled=st['filled'], remaining=st['mv'].remaining()))


def _press_lid(ctx, st, h, tz, ev):
    """Closed gripper pressed onto the closed lid at the base center: finger tips 4 mm below the observed
    lid top, then back up."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    c = h['center']
    nd = h.get('hinge_dir', np.array([1., 0.]))
    arms = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - c))
    hold = bool(p['final_hold'])
    if hold:
        c = np.asarray(c, float) - nd * p['press_front']
        arms = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - c))
    for arm in arms:
        base_xy = io.base_transform(arm)[:2, 3]
        closed = h['rim'] + p['lid_closed_h']
        z = tz + closed - (p['press_depth_hold'] if hold else p['press_depth']) + _tip_drop(ctx, st, arm)
        above = tz + max(h['lid_top'], closed) + .04 + _tip_drop(ctx, st, arm)
        for tilt in p['tilts']:
            R = tilted(down_frame(math.atan2(nd[1], nd[0]) + math.pi / 2), base_xy, c, tilt)
            A = pose([c[0], c[1], above], R)
            B = pose([c[0], c[1], z], R)
            if mv.chain_ik(arm, [A, B, A], st['park_q'][arm], first_native=True) is not None:
                mv.line(arm, A, 0)
                mv.line(arm, B, 0, piece=.02, cap=.05)
                mv.hold(arm, 0, 3)
                ev['press'] = dict(arm=arm, tilt=tilt, err_z=round(float(io.tcp(arm)[2, 3] - z), 4))
                if hold:
                    st['holding'] = arm
                    ev['press']['hold'] = True
                    return True
                mv.line(arm, A, 0)
                return True
    ev['press'] = 'ik'
    return False


def lying_eggs_sam3(sc, h, dets, p, crop=64, up=4):
    """f1026f: eggs lying across a hole."""
    fr = sc.get('frame')
    if fr is None:
        return []
    rgb, data = np.asarray(fr['rgb'])[..., :3], fr['data']
    K, T = np.asarray(data['K'], float), np.asarray(data['T_world_camera'], float)
    tz = sc['table_z']
    pc = np.linalg.inv(T) @ np.r_[np.asarray(h['center'], float), tz + .03, 1.]
    u, v = K[0, 0] * pc[0] / -pc[2] + K[0, 2], -K[1, 1] * pc[1] / -pc[2] + K[1, 2]
    H, W = rgb.shape[:2]
    x0, y0 = int(np.clip(u - crop, 0, W - 2 * crop)), int(np.clip(v - crop, 0, H - 2 * crop))
    from PIL import Image
    big = np.array(Image.fromarray(np.ascontiguousarray(rgb[y0:y0 + 2 * crop, x0:x0 + 2 * crop]).astype(np.uint8))
                   .resize((2 * crop * up, 2 * crop * up), Image.BICUBIC))
    P_all = EP.world_points(data)
    out = []
    for d in dets(big):
        m = np.asarray(d['mask'], bool)
        if m.sum() < p['lie_area'] or float(d.get('score', 1.)) < p['lie_score']:
            continue
        ys, xs = np.nonzero(m)
        ev_ = np.sort(np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float))))
        aspect = math.sqrt(ev_[1] / max(ev_[0], 1e-9))
        if aspect < p['lie_aspect']:
            continue
        ms = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((2 * crop, 2 * crop))) > 127
        full = np.zeros((H, W), bool)
        full[y0:y0 + 2 * crop, x0:x0 + 2 * crop] = ms
        P = P_all[full]
        P = P[np.isfinite(P).all(1)]
        if len(P) < 20:
            continue
        c = np.median(P[:, :2], 0)
        dc = [float(np.linalg.norm(np.asarray(q, float) - c)) for q in h['cups']]
        i = int(np.argmin(dc))
        if dc[i] > p['lie_hole_r']:
            continue
        _, yaw, dims = EP.rect(P[:, :2])
        e_ = dict(cup=i, center=c, yaw=float(yaw), dims=dims, pts=P[:, :2], top=float(np.quantile(P[:, 2] - tz, .95)),
                  mask=full, area=int(m.sum()), aspect=round(aspect, 3), score=round(float(d.get('score', 1.)), 3),
                  dc=round(dc[i], 4))
        if p.get('lie_pca'):
            ys_, xs_ = np.nonzero(full)
            rx, ry = (xs_ - K[0, 2]) / K[0, 0], -(ys_ - K[1, 2]) / K[1, 1]
            dirs = (T[:3, :3] @ np.stack([rx, ry, -np.ones_like(rx)])).T
            t_ = (tz + p['lie_pca_z'] - T[2, 3]) / dirs[:, 2]
            Q = T[None, :2, 3] + t_[:, None] * dirs[:, :2]
            w_, v_ = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))
            e_.update(yaw_pca=float(math.atan2(v_[1, 1], v_[0, 1])), c_pca=Q.mean(0))
        out.append(e_)
    return out


def _lie_early(ctx, st):
    """f1026f: right after a placement (the next fresh eggs / verify scan), a SAM3-flagged lying egg in a filled cup is re-picked and placed again at once (md39 path, closing axis across the SAM3 short side)."""
    p, mv = st['p'], st['mv']
    sc = st['scan']
    h = sc.get('holder')
    if h is None or h['lid_top'] < p['lid_closed_below'] or sc.get('frame') is None:
        return False
    need = p['lie_cost'] + p['lid_cost'] if p['lie_fix'] == 'push' else p['lie_rg_min_left']
    if st.get('lie_n', 0) >= p['lie_total_max'] or mv.remaining() < need:
        return False
    try:
        from agraph.local_vision import Sam3Client
        cl = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout'])
        eggs = lying_eggs_sam3(sc, h, lambda im: cl.detect(im, ['egg'], keep=10, min_score=p['sam3_min_score']), p)
    except Exception as exc:
        ctx.log('lie_early', error=f'{type(exc).__name__}: {exc}'[:160])
        return False
    eggs = sorted([e for e in eggs if e['cup'] in st['filled']], key=lambda e: -e['area'])
    if not eggs:
        return False
    e = eggs[0]
    st['lie_n'] = st.get('lie_n', 0) + 1
    if p['lie_fix'] == 'push':
        a0 = st['io'].action_count
        try:
            r = _lie_push(ctx, st, sc, e)
        except OutOfActions:
            raise
        except Exception as exc:
            r = dict(cup=e['cup'], error=f'{type(exc).__name__}: {exc}'[:160])
        r.update(area=e['area'], aspect=e['aspect'], acts=st['io'].action_count - a0, mode='push')
        ctx.log('lie_early', **r)
        _park(ctx)
        return 'arm' in r
    yc = e['yaw'] + math.pi / 2
    gs = [dict(closing=np.array([math.cos(yc), math.sin(yc), 0.]), observed_span=float(e['dims'][1]), tilt=0., score=0.)]
    egg = dict(center=e['center'], yaw=e['yaw'], top=e['top'], dims=np.array(e['dims'], float), mask=e['mask'])
    rg = dict(cup=e['cup'], area=e['area'], aspect=e['aspect'], left=mv.remaining())
    a0 = st['io'].action_count
    try:
        moved = bool(_regrasp_go(ctx, st, sc, rg, e['cup'], egg, gs))
    except OutOfActions:
        raise
    except Exception as exc:
        rg['error'] = f'{type(exc).__name__}: {exc}'[:160]
        moved = False
    rg['acts'] = st['io'].action_count - a0
    ctx.log('lie_early', **rg)
    _park(ctx)
    return moved


def _lie_push(ctx, st, sc, e):
    """f1026f: closed jaws from beyond the lying egg's far end toward its cup centre (see _lie_fix). -> record dict
    ('arm' present when a motion was made)."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    h, tz = sc['holder'], sc['table_z']
    cup = np.asarray(h['cups'][e['cup']], float)
    if p['lie_shift'] > 0 and 'yaw_pca' in e:
        return _lie_shift(ctx, st, sc, e)
    far = e['pts'][int(np.argmax(np.linalg.norm(e['pts'] - cup, axis=1)))]
    if p['lie_push_axis']:
        ua = np.array([math.cos(e['yaw']), math.sin(e['yaw'])])
        a = float(np.clip(e['dims'][0] / 2, *p['lie_half']))
        far = max((e['center'] + a * ua, e['center'] - a * ua), key=lambda q_: float(np.linalg.norm(q_ - cup)))
    d = cup - far
    dist = float(np.linalg.norm(d))
    if dist < .01:
        return dict(cup=e['cup'], skip='short')
    d = d / dist
    S, E = far - d * p['lie_push_back'], cup - d * p['lie_push_stop']
    z = tz + h['rim'] + p['lie_push_z']
    r = dict(cup=e['cup'], travel=round(dist + p['lie_push_back'] - p['lie_push_stop'], 3), d=np.round(d, 2).tolist())
    ok = False
    for arm in sorted(io.arms, key=lambda a_: np.linalg.norm(io.base_transform(a_)[:2, 3] - far)):
        base_xy = io.base_transform(arm)[:2, 3]
        td = _tip_drop(ctx, st, arm)
        for si, seed in enumerate((np.asarray(io.q[arm], float), mv.home_q[arm].copy())):
            for tilt in p['tilts']:
                R = tilted(down_frame(math.atan2(d[1], d[0]) + math.pi / 2), base_xy, S, tilt)
                A = pose([S[0], S[1], max(z + .05, tz + h['rim'] + .07) + td], R)
                B = pose([S[0], S[1], z + td], R)
                C = pose([E[0], E[1], z + td], R)
                D = pose([E[0], E[1], max(z + .05, tz + h['rim'] + .07) + td], R)
                ch = mv.chain_ik(arm, [A, B, C, D], seed, first_native=True)
                if ch is None:
                    continue
                r.update(arm=arm, tilt=tilt, home_seed=si)
                a0 = io.action_count
                try:
                    mv.run_pieces(arm, ch[0], 0)
                    mv.line(arm, B, 0, piece=.02, cap=.05)
                    mv.line(arm, C, 0, piece=.01, cap=.03)
                    mv.line(arm, D, 0)
                except IKFailure as exc:
                    r['ik_error'] = str(exc)[:120]
                r['acts'] = io.action_count - a0
                ok = True
                break
            if ok:
                break
        if ok:
            break
    if not ok:
        r['ik'] = False
    return r


def _lie_shift(ctx, st, sc, e):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    h, tz = sc['holder'], sc['table_z']
    cup = np.asarray(h['cups'][e['cup']], float)
    c = np.asarray(e['c_pca'], float)
    u = np.array([math.cos(e['yaw_pca']), math.sin(e['yaw_pca'])])
    sgn = 1. if float(np.dot(c - cup, u)) >= 0 else -1.
    z = tz + h['rim'] + p['lie_shift_z']
    r = dict(cup=e['cup'], mode='shift', shift=p['lie_shift'], off=round(float(np.dot(c - cup, u)), 4))
    _cfg = (p.get('f21') or {}).get('shift2')
    if _cfg:
        try:
            return _f21_shift(ctx, st, sc, e, _cfg, c, u, sgn, z, r)
        except OutOfActions:
            raise
        except Exception as exc:
            r = dict(cup=e['cup'], mode='shift', shift=p['lie_shift'], off=r.get('off'), f21_error=f'{type(exc).__name__}: {exc}'[:160])
    for s_ in (sgn, -sgn):
        d = s_ * u
        end = c - d * p['lie_shift_a']
        S, E = end - d * p['lie_push_back'], end + d * p['lie_shift']
        for arm in sorted(io.arms, key=lambda a_: np.linalg.norm(io.base_transform(a_)[:2, 3] - S)):
            base_xy = io.base_transform(arm)[:2, 3]
            td = _tip_drop(ctx, st, arm)
            for si, seed in enumerate((np.asarray(io.q[arm], float), mv.home_q[arm].copy())):
                for tilt in p['tilts']:
                    R = tilted(down_frame(math.atan2(d[1], d[0]) + math.pi / 2), base_xy, S, tilt)
                    A = pose([S[0], S[1], z + .05 + td], R)
                    B = pose([S[0], S[1], z + td], R)
                    C = pose([E[0], E[1], z + td], R)
                    D = pose([E[0], E[1], z + .05 + td], R)
                    ch = mv.chain_ik(arm, [A, B, C, D], seed, first_native=True)
                    if ch is None:
                        continue
                    r.update(arm=arm, tilt=tilt, home_seed=si, sgn=s_, d=np.round(d, 2).tolist())
                    a0 = io.action_count
                    try:
                        mv.run_pieces(arm, ch[0], 0)
                        mv.line(arm, B, 0, piece=.02, cap=.05)
                        mv.line(arm, C, 0, piece=.005, cap=.02)
                        mv.line(arm, D, 0)
                    except IKFailure as exc:
                        r['ik_error'] = str(exc)[:120]
                    r['acts'] = io.action_count - a0
                    return r
    r['ik'] = False
    return r


def _f21_wrist_need(ctx, st, arm, qs):
    io, p, sc = ctx.skills.io, st['p'], st['scan']
    rel = sc.get('rel')
    if rel is None:
        return 0.
    try:
        loc = _arm_local(io, arm)
    except Exception as exc:
        ctx.log('arm_clear_error', err=str(exc)[:120])
        return 0.
    from scipy import ndimage
    hm = ndimage.maximum_filter(np.where(np.isfinite(rel), rel, -1.), size=3)
    tz, hc = sc['table_z'], np.asarray(sc['holder']['center'], float)
    need = 0.
    for q in qs:
        Ts = io.link_transforms(arm, q=q, fingers=[p['arm_closed_finger']] * 2)
        for name in ('link4', 'link5', 'link6', 'camera'):
            v, T = loc.get(name), Ts.get(name)
            if v is None or T is None:
                continue
            P = v @ T[:3, :3].T + T[:3, 3]
            P = P[np.linalg.norm(P[:, :2] - hc, axis=1) < p['arm_r']]
            if not len(P):
                continue
            rr = ((P[:, 1] - EP.Y0) / EP.RES).astype(int)
            cc = ((P[:, 0] - EP.X0) / EP.RES).astype(int)
            ok = (rr >= 0) & (rr < hm.shape[0]) & (cc >= 0) & (cc < hm.shape[1])
            if not ok.any():
                continue
            sf = hm[rr[ok], cc[ok]]
            dd = np.where(sf > -.5, tz + sf + p['arm_margin'] - P[ok, 2], -1.)
            need = max(need, float(dd.max()))
    return need


def _f21_shift(ctx, st, sc, e, cfg, c, u, sgn, z, r):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    if cfg.get('rim_cap') is not None:
        rim = min(float(sc['holder']['rim']), float(cfg['rim_cap']))
        z = sc['table_z'] + rim + p['lie_shift_z']
        r['rim'] = [round(float(sc['holder']['rim']), 3), round(rim, 3)]
    npush = st.setdefault('f21_npush', {})
    if cfg.get('alt') and npush.get(r['cup'], 0) % 2:
        sgn = -sgn
        r['alt'] = True
    cands = []
    for s_ in (sgn, -sgn):
        d = s_ * u
        end = c - d * p['lie_shift_a']
        S, E = end - d * p['lie_push_back'], end + d * p['lie_shift']
        for arm in sorted(io.arms, key=lambda a_: np.linalg.norm(io.base_transform(a_)[:2, 3] - S)):
            base_xy = io.base_transform(arm)[:2, 3]
            td = _tip_drop(ctx, st, arm)
            for flip in (0., math.pi) + tuple(cfg.get('yaws', ())):
                got = None
                S_ = S - d * float(cfg.get('yaw_back', 0.)) if abs(math.sin(flip)) > .5 else S
                for si, seed in enumerate((np.asarray(io.q[arm], float), mv.home_q[arm].copy())):
                    for tilt in p['tilts']:
                        R = tilted(down_frame(math.atan2(d[1], d[0]) + math.pi / 2 + flip), base_xy, S_, tilt)
                        A = pose([S_[0], S_[1], z + .05 + td], R)
                        B = pose([S_[0], S_[1], z + td], R)
                        C = pose([E[0], E[1], z + td], R)
                        D = pose([E[0], E[1], z + .05 + td], R)
                        ch = mv.chain_ik(arm, [A, B, C, D], seed, first_native=True)
                        if ch is not None:
                            got = (si, tilt, A, B, C, D, ch)
                            break
                    if got:
                        break
                if not got:
                    continue
                si, tilt, A, B, C, D, ch = got
                try:
                    sw = _lid_sweep(ctx, st, arm, [q for piece in ch for q in piece]) if p['lid_sweep'] else 0.
                    wn = _f21_wrist_need(ctx, st, arm, [ch[0][-1]] + list(ch[1]) + list(ch[2]))
                except Exception as exc:
                    r['need_error'] = str(exc)[:120]
                    sw = wn = 0.
                cands.append(dict(n=len(cands), s=s_, arm=arm, flip=round(math.degrees(flip)), si=si, tilt=tilt, sw=round(sw, 3),
                                  wn=round(wn, 3), need=max(sw, wn), P=(A, B, C, D), ch=ch, d=d))
    r['cands'] = [dict(n=k['n'], s=k['s'], arm=k['arm'], flip=k['flip'], sw=k['sw'], wn=k['wn']) for k in cands]
    if not cands:
        r['ik'] = False
        return r
    tol = float(cfg.get('tol', 0.))
    bad = st.setdefault('f21_stalled', set())
    ck = lambda k: (r['cup'], k['arm'], k['s'], k['flip'])
    if cfg.get('rank', True):
        cands.sort(key=lambda k: (ck(k) in bad, k['need'] > tol, k['need'] if k['need'] > tol else 0., k['n']))
    a0 = io.action_count
    r['tries'] = []
    safe = bool(cfg.get('safe'))
    z_min = sc['table_z'] + float(cfg.get('safe_z', .09))

    def path_ok(arm_, q_from, pieces):
        qs = [np.asarray(q_from, float)] + [np.asarray(q_, float) for q_ in pieces]
        for qa, qb in zip(qs[:-1], qs[1:]):
            qb = mv.unwrap(arm_, qb, qa)
            if qa is not qs[0] and float(np.max(np.abs(qb - qa))) > float(cfg.get('safe_jump', .8)):
                return False
            n_ = max(1, int(math.ceil(float(np.max(np.abs(qb - qa))) / .25)))
            for j_ in range(1, n_ + 1):
                if float(np.asarray(io.tcp(arm_, q=qa + (qb - qa) * j_ / n_), float)[2, 3]) < z_min - (.0 if qa is qs[0] else .06):
                    return False
        return True

    def push(arm_, k_, t_, q_from, direct=False):
        """-> True when the push was made, False when it stalled / was unsafe (hand lifted back out)."""
        A_, B_, C_, D_ = k_['P']
        ch_ = k_['ch']
        ap_ = [ch_[0][-1]] if direct else list(ch_[0])
        if safe:
            if not path_ok(arm_, q_from, ap_ + list(ch_[1]) + list(ch_[2]) + list(ch_[3])):
                t_['unsafe'] = True
                return False
            mv.run_pieces(arm_, ap_, 0)
            mv.run_pieces(arm_, ch_[1], 0, cap=.05)
        else:
            mv.run_pieces(arm_, ap_, 0)
            mv.line(arm_, B_, 0, piece=.02, cap=.05)
        zerr = float(np.asarray(io.tcp(arm_), float)[2, 3] - B_[2, 3])
        t_['zerr'] = round(zerr, 4)
        if zerr > float(cfg.get('stall', .012)) or (safe and zerr < -float(cfg.get('low', .015))):
            t_['stall'] = True
            bad.add(ck(k_))
            if safe:
                mv.joints_to({arm_: ch_[0][-1]}, cap=.05)
            else:
                mv.line(arm_, A_, 0)
            return False
        if safe:
            mv.run_pieces(arm_, ch_[2], 0, cap=.02)
        else:
            mv.line(arm_, C_, 0, piece=.005, cap=.02)
        t_['cerr'] = np.round(np.asarray(io.tcp(arm_), float)[:3, 3] - C_[:3, 3], 4).tolist()
        if safe:
            mv.run_pieces(arm_, ch_[3], 0)
        else:
            mv.line(arm_, D_, 0)
        return True

    n_try = 0
    for k in cands:
        if n_try >= int(cfg.get('tries', 2)):
            break
        if n_try and mv.remaining() < p['lie_cost'] + p['lid_cost']:
            r['tries'].append(dict(skip='budget'))
            break
        if n_try:
            _park(ctx)
        arm = k['arm']
        t = dict(n=k['n'], arm=arm, s=k['s'], flip=k['flip'], need=round(k['need'], 3))
        r['tries'].append(t)
        try:
            ok_ = push(arm, k, t, io.q[arm])
            if t.get('unsafe'):
                continue
            n_try += 1
            r.update(arm=arm, tilt=k['tilt'], home_seed=k['si'], sgn=k['s'], d=np.round(k['d'], 2).tolist(), flip=k['flip'])
            if not ok_:
                continue
            npush[r['cup']] = npush.get(r['cup'], 0) + 1
            if cfg.get('both') and mv.remaining() >= p['lid_cost'] + int(cfg.get('both_cost', 30)):
                k2 = [q_ for q_ in cands if q_['arm'] == arm and q_['s'] == -k['s'] and ck(q_) not in bad]
                k2.sort(key=lambda q_: (q_['flip'] != k['flip'], q_['need']))
                for kb in k2[:2]:
                    t2 = dict(n=kb['n'], arm=arm, s=kb['s'], flip=kb['flip'], back=True)
                    r['tries'].append(t2)
                    push(arm, kb, t2, io.q[arm], direct=True)
                    if not t2.get('unsafe'):
                        break
        except IKFailure as exc:
            t['ik_error'] = r['ik_error'] = str(exc)[:120]
        break
    r['acts'] = io.action_count - a0
    return r


def _lie_press(ctx, st, sc, e):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    h, tz = sc['holder'], sc['table_z']
    cup = np.asarray(h['cups'][e['cup']], float)
    yaw, ec = (e['yaw_pca'], e['c_pca']) if p['lie_pca'] and 'yaw_pca' in e else (e['yaw'], e['center'])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    sgn = 1. if float(np.dot(np.asarray(ec, float) - cup, u)) >= 0 else -1.
    z_top = tz + h['rim'] + p['lie_press_top']
    zb = z_top - p['lie_press_depth']
    r = dict(cup=e['cup'], mode='press', drag=p['lie_press_drag'])
    ok = False
    for s_ in (sgn, -sgn):
        d = s_ * u
        P0 = (np.asarray(ec, float) if p['lie_pca'] and 'c_pca' in e else cup) + d * p['lie_press_off']
        P1 = P0 + d * p['lie_press_drag']
        for arm in sorted(io.arms, key=lambda a_: np.linalg.norm(io.base_transform(a_)[:2, 3] - cup)):
            base_xy = io.base_transform(arm)[:2, 3]
            td = _tip_drop(ctx, st, arm)
            for si, seed in enumerate((np.asarray(io.q[arm], float), mv.home_q[arm].copy())):
                for tilt in p['tilts']:
                    R = tilted(down_frame(math.atan2(d[1], d[0]) + math.pi / 2), base_xy, P0, tilt)
                    A = pose([P0[0], P0[1], z_top + .05 + td], R)
                    B = pose([P0[0], P0[1], zb + td], R)
                    C = pose([P1[0], P1[1], zb - p['lie_press_sink'] + td], R)
                    D = pose([P1[0], P1[1], z_top + .05 + td], R)
                    ch = mv.chain_ik(arm, [A, B, C, D], seed, first_native=True)
                    if ch is None:
                        continue
                    r.update(arm=arm, tilt=tilt, home_seed=si, sgn=s_, d=np.round(d, 2).tolist())
                    a0 = io.action_count
                    try:
                        mv.run_pieces(arm, ch[0], 0)
                        mv.line(arm, B, 0, piece=.01, cap=.03)
                        if p['lie_press_drag'] > 0 or p['lie_press_sink'] > 0:
                            mv.line(arm, C, 0, piece=.005, cap=.02)
                        if p['lie_press_hold']:
                            mv.hold(arm, 0, int(p['lie_press_hold']))
                        mv.line(arm, D, 0)
                    except IKFailure as exc:
                        r['ik_error'] = str(exc)[:120]
                    r['acts'] = io.action_count - a0
                    ok = True
                    break
                if ok:
                    break
            if ok:
                break
        if ok:
            break
    if not ok:
        r['ik'] = False
    return r


def _lie_fix(ctx, st, sc, ev):
    """f1026f: SAM3-flagged lying egg(s) at the lid scan -> 'push' (closed jaws, from beyond the egg's far end toward
    its cup centre along the long axis, so the pushed end drops into the hole) or 'regrasp' (md39 re-pick across the
    short axis, same cup). True when a motion was made (the caller rescans)."""
    mv, p = st['mv'], st['p']
    h = sc['holder']
    from agraph.local_vision import Sam3Client
    cl = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout'])
    eggs = lying_eggs_sam3(sc, h, lambda im: cl.detect(im, ['egg'], keep=10, min_score=p['sam3_min_score']), p)
    rec = ev['lie'] = dict(found=[dict(cup=e['cup'], area=e['area'], aspect=e['aspect'], dc=e['dc'], top=round(e['top'], 3),
                                       c=np.round(e['center'], 3).tolist()) for e in eggs], left=mv.remaining(), done=[])
    moved = False
    for e in eggs[:int(p['lie_max'])]:
        if p['lie_fix'] == 'regrasp':
            if st.get('lie_n', 0) >= p['lie_total_max']:
                rec['done'].append(dict(cup=e['cup'], skip='total_max'))
                break
            st['lie_n'] = st.get('lie_n', 0) + 1
            if mv.remaining() < p['lie_rg_min_left']:
                rec['done'].append(dict(cup=e['cup'], skip='budget'))
                break
            yc = e['yaw'] + math.pi / 2
            gs = [dict(closing=np.array([math.cos(yc), math.sin(yc), 0.]), observed_span=float(e['dims'][1]), tilt=0., score=0.)]
            egg = dict(center=e['center'], yaw=e['yaw'], top=e['top'], dims=np.array(e['dims'], float), mask=e['mask'])
            rg = dict(cup=e['cup'])
            try:
                moved |= bool(_regrasp_go(ctx, st, sc, rg, e['cup'], egg, gs))
            finally:
                rec['done'].append({k: v for k, v in rg.items() if k != 'gs'})
            continue
        lrg = p['lie_rg']
        if lrg and st.get('lie_rnd', 0) in lrg['rounds'] and not rec.get('rg') and mv.remaining() >= lrg['min_left']:
            rec['rg'] = True
            yaw, cen = (e['yaw_pca'], np.asarray(e['c_pca'], float)) if 'yaw_pca' in e else (e['yaw'], e['center'])
            yc = yaw + math.pi / 2
            gs = [dict(closing=np.array([math.cos(yc), math.sin(yc), 0.]), observed_span=float(e['dims'][1]), tilt=0., score=0.)]
            egg = dict(center=cen, yaw=yaw, top=e['top'], dims=np.array(e['dims'], float), mask=e['mask'])
            rg = dict(cup=e['cup'], mode='regrasp', left=mv.remaining())
            a0 = st['io'].action_count
            try:
                ok_ = bool(_regrasp_go(ctx, st, sc, rg, e['cup'], egg, gs))
            except OutOfActions:
                raise
            except Exception as exc:
                rg['error'] = f'{type(exc).__name__}: {exc}'[:160]
                ok_ = False
            rg['acts'] = st['io'].action_count - a0
            rec['done'].append({k: v for k, v in rg.items() if k != 'gs'})
            if ok_:
                moved = True
                continue
            if rg['acts']:
                moved = True
                _park(ctx)
        if mv.remaining() < p['lie_cost'] + p['lid_cost']:
            rec['done'].append(dict(cup=e['cup'], skip='budget'))
            break
        if p['lie_early'] and st.get('lie_n', 0) >= p['lie_total_max']:
            rec['done'].append(dict(cup=e['cup'], skip='total_max'))
            break
        st['lie_n'] = st.get('lie_n', 0) + 1
        r = (_lie_press if p['lie_fix'] == 'press' else _lie_push)(ctx, st, sc, e)
        moved |= 'arm' in r
        rec['done'].append(r)
    if moved:
        _park(ctx)
    return moved


API_IMAGE_CONTRACT = (
    'Image contract: exactly ONE image is supplied (the file listed below); open it with the Read tool. No '
    'other tool or file is available: do not run commands and do not crop, enlarge or save copies.')


def _api_view(ctx, st, sc, tag):
    from PIL import Image, ImageDraw
    p = st['p']
    fr, h = sc.get('frame'), sc['holder']
    if fr is None or h is None:
        return None
    rgb, data = np.asarray(fr['rgb'])[..., :3], fr['data']
    K, T = np.asarray(data['K'], float), np.asarray(data['T_world_camera'], float)
    tz = sc['table_z']

    def px(xy, z):
        pc = np.linalg.inv(T) @ np.r_[np.asarray(xy, float)[:2], z, 1.]
        return K[0, 0] * pc[0] / -pc[2] + K[0, 2], -K[1, 1] * pc[1] / -pc[2] + K[1, 2]
    crop, up = int(p['api_crop']), int(p['api_up'])
    u, v = px(h['center'], tz + .03)
    H, W = rgb.shape[:2]
    x0, y0 = int(np.clip(u - crop, 0, W - 2 * crop)), int(np.clip(v - crop, 0, H - 2 * crop))
    S = 2 * crop * up
    big = Image.fromarray(np.ascontiguousarray(rgb[y0:y0 + 2 * crop, x0:x0 + 2 * crop]).astype(np.uint8)).resize((S, S), Image.BICUBIC)
    canvas = Image.new('RGB', (2 * S + 16, S), (255, 255, 255))
    canvas.paste(big, (0, 0))
    canvas.paste(big, (S + 16, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=28)
    except Exception:
        font = None
    for i, c in enumerate(h['cups']):
        cu, cv = px(c, tz + h['rim'])
        X, Y = S + 16 + (cu - x0) * up, (cv - y0) * up
        rr = 7 * up
        draw.ellipse([X - rr, Y - rr, X + rr, Y + rr], outline=(255, 0, 0), width=2)
        draw.text((X + rr + 2, Y - rr - 6), str(i + 1), fill=(255, 0, 0), font=font)
    st['api_n_img'] = st.get('api_n_img', 0) + 1
    path = ctx.perception.out / f'api_audit_{st["api_n_img"]:02d}_{tag}.png'
    canvas.save(path)
    return path, dict(x0=x0, y0=y0, crop=crop, up=up, S=S, big=np.asarray(big))


def _api_ask(ctx, st, path, S):
    p = st['p']
    if st.get('api_calls', 0) >= p['api_max_calls']:
        return None
    st['api_calls'] = st.get('api_calls', 0) + 1
    prompt = (
        f'The attached image ({2 * S + 16}x{S} px) has two panels, each {S}x{S} px, showing the SAME enlarged view from '
        'a camera above a table: a white egg holder (a tray with 4 round holes, a hinged lid standing open at one side) '
        'during a robot task "put the 4 eggs into the 4 holes so each egg sits upright inside its hole". '
        'LEFT panel: raw view. RIGHT panel: identical, with the 4 holes marked by numbered red circles 1-4 '
        '(the circle is only a marker at the hole centre). The camera looks down at an angle, so round holes and '
        'upright eggs look slightly oval; a lying egg looks clearly long (about 1.4x longer than wide or more) and '
        'bulges over the hole rim.\n'
        'For each hole decide:\n'
        ' "upright": an egg sits down inside that hole, standing roughly vertical (you mostly see its round top, '
        'with the hole rim / a dark gap around it);\n'
        ' "lying": an egg lies on its side across or over that hole, or rests tilted on its rim (its whole side '
        'is visible, clearly elongated, sticking out over the tray surface or the neighbouring hole);\n'
        ' "empty": no egg in that hole (you see the hole / its dark inside).\n'
        'Then list EVERY egg visible in the LEFT panel that is NOT upright in a hole (lying across holes, lying '
        'on the tray, on the rim, or on the table next to the holder) with a tight bounding box in LEFT panel '
        f'pixel coordinates [x0, y0, x1, y1] (0..{S - 1}); give the number of the hole it lies over, or null.\n'
        'Return JSON only: {"holes": {"1": "upright|lying|empty", "2": ..., "3": ..., "4": ...}, '
        '"loose_eggs": [{"box": [x0, y0, x1, y1], "over_hole": number or null, "where": "few words"}], '
        '"notes": "few words"}.\n' + API_IMAGE_CONTRACT)
    try:
        ans = ctx.agent.ask('egg_holder_audit', prompt, images=[str(path)],
                            schema={'type': 'object', 'required': ['holes', 'loose_eggs']})
    except Exception as exc:
        ctx.log('api_audit', error=f'{type(exc).__name__}: {exc}'[:200])
        return None
    holes = {}
    for k, v in dict(ans.get('holes') or {}).items():
        try:
            i = int(k) - 1
        except (TypeError, ValueError):
            continue
        s = str(v).strip().lower()
        if 0 <= i < 4 and s in ('upright', 'lying', 'empty'):
            holes[i] = s
    loose = []
    for e in ans.get('loose_eggs') or []:
        try:
            b = [float(x) for x in e['box']][:4]
        except (TypeError, ValueError, KeyError):
            continue
        if len(b) == 4 and b[2] > b[0] + 4 and b[3] > b[1] + 4:
            oh = e.get('over_hole')
            try:
                oh = int(oh) - 1 if oh is not None else None
            except (TypeError, ValueError):
                oh = None
            loose.append(dict(box=b, over=oh if oh in (0, 1, 2, 3) else None, where=str(e.get('where', ''))[:40]))
    return dict(holes=holes, loose=loose, notes=str(ans.get('notes', ''))[:120])


def _api_eggs(ctx, st, sc, geo, loose):
    from PIL import Image
    p = st['p']
    data = sc['frame']['data']
    tz = sc['table_z']
    from agraph.local_vision import Sam3Client
    cl = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout'])
    S, crop, x0, y0 = geo['S'], geo['crop'], geo['x0'], geo['y0']
    try:
        dets = cl.detect(geo['big'], ['egg'], keep=12, min_score=p['sam3_min_score'])
    except Exception as exc:
        ctx.log('api_audit', sam3_error=str(exc)[:120])
        dets = []
    masks = [np.asarray(d['mask'], bool) for d in dets]
    P_all = EP.world_points(data)
    H, W = P_all.shape[:2]
    out = []
    for e in loose:
        bx0, by0, bx1, by1 = [int(np.clip(v, 0, S - 1)) for v in e['box']]
        bm = np.zeros((S, S), bool)
        bm[by0:by1 + 1, bx0:bx1 + 1] = True
        best, bi = None, 0.
        for m in masks:
            inter = float((m & bm).sum())
            iou = inter / max(1., float((m | bm).sum()))
            if iou > bi and inter >= .5 * m.sum():
                best, bi = m, iou
        src = 'det'
        if best is None or bi < p['api_box_iou']:
            try:
                d2 = cl.detect(geo['big'], [dict(phrase='egg', boxes=[[bx0, by0, bx1, by1]])], keep=3, min_score=.1)
                cand = [np.asarray(d['mask'], bool) for d in d2]
                cand = [m & bm for m in cand if (m & bm).sum() > 200]
                best = max(cand, key=lambda m: m.sum()) if cand else None
                src = 'box'
            except Exception as exc:
                ctx.log('api_audit', sam3_box_error=str(exc)[:120])
                best = None
        if best is None:
            out.append(dict(e, skip='no_mask'))
            continue
        ms = np.array(Image.fromarray(best.astype(np.uint8) * 255).resize((2 * crop, 2 * crop))) > 127
        full = np.zeros((H, W), bool)
        full[y0:y0 + 2 * crop, x0:x0 + 2 * crop] = ms
        P = P_all[full]
        P = P[np.isfinite(P).all(1)]
        if len(P) < 20:
            out.append(dict(e, skip='no_points'))
            continue
        c = np.median(P[:, :2], 0)
        _, yaw, dims = EP.rect(P[:, :2])
        out.append(dict(e, center=c, yaw=float(yaw), dims=np.asarray(dims, float), top=float(np.quantile(P[:, 2] - tz, .95)),
                        mask=full, pts=P[:, :2], src=src, iou=round(bi, 2)))
    return out


def _api_audit(ctx, st, sc, ev, stage):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    h = sc['holder']
    rec = dict(stage=stage, left=mv.remaining())
    ev.setdefault('api', []).append(rec)
    vw = _api_view(ctx, st, sc, stage)
    if vw is None:
        rec['skip'] = 'no_view'
        return False
    path, geo = vw
    ans = _api_ask(ctx, st, path, geo['S'])
    if ans is None:
        rec['skip'] = 'no_answer'
        return False
    rec.update(holes={str(k + 1): v for k, v in sorted(ans['holes'].items())}, n_loose=len(ans['loose']), notes=ans['notes'],
               filled0=list(st['filled']))
    upright = [i for i, s in ans['holes'].items() if s == 'upright']
    if len(ans['holes']) == 4:
        st['filled'] = sorted(set(upright))
    rec['filled'] = list(st['filled'])
    free = [i for i in range(len(h['cups'])) if i not in st['filled']]
    if not ans['loose'] or not free:
        return False
    eggs = _api_eggs(ctx, st, sc, geo, sorted(ans['loose'], key=lambda e: e['over'] is None))
    lying = [i for i, s in ans['holes'].items() if s == 'lying']
    tz = sc['table_z']
    done, moved = [], False
    rec['eggs'] = done
    for e in eggs:
        d = {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) and v.ndim == 1 else v) for k, v in e.items()
             if k not in ('mask', 'pts')}
        done.append(d)
        if 'skip' in e:
            continue
        if not (p['api_egg_len'][0] <= e['dims'][0] <= p['api_egg_len'][1]):
            d['skip'] = 'size'
            continue
        if st.get('api_fix', 0) >= p['api_max_fix'] * 2:
            d['skip'] = 'fix_max'
            break
        if p['api_leave_lying'] and e['over'] is not None and ans['holes'].get(e['over']) == 'lying':
            d['skip'] = 'lying_local'
            continue
        if p['api_lie_push'] and stage == 'lid':
            tgt = e['over'] if e['over'] is not None and e['over'] not in st['filled'] else None
            if tgt is not None and ans['holes'].get(tgt) != 'lying' and \
                    float(np.linalg.norm(np.asarray(h['cups'][tgt], float) - e['center'])) > p['lie_hole_r']:
                tgt = None
            if tgt is not None:
                if st.get('api_push', 0) >= p['api_push_max']:
                    d['skip'] = 'push_max'
                    continue
                if mv.remaining() < p['lie_cost'] + p['lid_cost']:
                    d['skip'] = 'budget'
                    break
                st['api_push'] = st.get('api_push', 0) + 1
                a0 = io.action_count
                ctx.log('api_push', cup=tgt, left=mv.remaining())
                try:
                    r = _lie_push(ctx, st, sc, dict(e, cup=tgt))
                except IKFailure as exc:
                    r = dict(cup=tgt, arm='?', ik_error=str(exc)[:120])
                except OutOfActions:
                    d.update(cup=tgt, push=dict(out_of_actions=True, acts=io.action_count - a0))
                    raise
                r['acts'] = io.action_count - a0
                ctx.log('api_push', **{k: v for k, v in r.items() if k != 'd'})
                d.update(cup=tgt, push=r)
                if 'arm' in r:
                    moved = True
                    break
                continue
            if p['api_rg_far_only'] and np.linalg.norm(e['center'] - np.asarray(h['center'], float)) < p['api_on_holder_r']:
                d['skip'] = 'on_tray'
                continue
        need = p['api_rg_min_left'] if stage == 'lid' else p['api_drop_min_left']
        if mv.remaining() < need:
            d['skip'] = 'budget'
            break
        free = [i for i in range(len(h['cups'])) if i not in st['filled']]
        if not free:
            d['skip'] = 'no_free'
            break
        dc = {i: float(np.linalg.norm(np.asarray(h['cups'][i], float) - e['center'])) for i in free}
        if e['over'] in free:
            cup = e['over']
        else:
            cup = min([i for i in free if i not in lying] or free, key=dc.get)
        if dc[cup] > p['api_near_r'] + .15:
            d['skip'] = 'far'
            continue
        st['api_fix'] = st.get('api_fix', 0) + 1
        yc = e['yaw'] + math.pi / 2
        gs = [dict(closing=np.array([math.cos(yc), math.sin(yc), 0.]), observed_span=float(e['dims'][1]), tilt=0., score=0.)]
        top = e['top']
        if p['api_rim_clear'] is not None and np.linalg.norm(e['center'] - np.asarray(h['center'], float)) < p['api_on_holder_r']:
            top = max(top, h['rim'] + p['grasp_below_top'] + p['grasp_extra_low'] + p['api_rim_clear'])
            d['top_used'] = round(top, 3)
        egg = dict(center=e['center'], yaw=e['yaw'], top=top, dims=e['dims'], mask=e['mask'])
        before, nd0 = list(st['filled']), st.get('n_drop', 0)
        rg = dict(cup=cup)
        try:
            go = bool(_regrasp_go(ctx, st, sc, rg, cup, egg, gs))
        except IKFailure as exc:
            rg['ik_error'] = str(exc)[:120]
            go = True
        st['scan'] = sc
        ok = go and rg.get('result') == 'placed' and st.get('n_drop', 0) == nd0
        st['filled'] = sorted(set(before + [cup])) if ok else before
        d.update(cup=cup, rg={k: v for k, v in rg.items() if k not in ('gs',)}, ok=ok)
        moved |= go
        if go:
            break
    if stage != 'lid' and not moved:
        st['filled'] = sorted(set(st['filled']) | set(lying))
    return moved


def _api_lid(ctx, st, sc, ev):
    p, mv = st['p'], st['mv']
    for rnd in range(int(p['api_rounds']) + int(p['api_max_fix'])):
        need = min(p['api_rg_min_left'], p['lie_cost'] + p['lid_cost']) if p['api_lie_push'] else p['api_rg_min_left']
        if mv.remaining() < need or st.get('api_calls', 0) >= p['api_max_calls']:
            break
        try:
            moved = _api_audit(ctx, st, sc, ev, 'lid')
        except (OutOfActions,):
            raise
        except Exception as exc:
            ev.setdefault('api', []).append(dict(error=f'{type(exc).__name__}: {exc}'[:200]))
            moved = False
        if not moved:
            break
        _park(ctx)
        sc2 = _scan(ctx, 'lid_api')
        if sc2['holder'] is None:
            break
        sc = sc2
    return sc


def _lid(ctx):
    st = _st(ctx)
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    if not p['lid']:
        return NodeResult(PASS, 'lid_disabled', {})
    try:
        _park(ctx)
        sc = _scan(ctx, 'lid')
    except OutOfActions:
        return NodeResult(FAIL, 'reserve', {})
    h = sc['holder']
    if h is None:
        return NodeResult(UNKNOWN, 'no_holder', {})
    tz = sc['table_z']
    ev = dict(step0=io.action_count, lid_top0=round(h['lid_top'], 3))
    if p['final_hold']:
        mv.reserve = 1
    try:
        if p['api_audit'] and h['lid_top'] >= p['lid_closed_below']:
            sc = _api_lid(ctx, st, sc, ev)
            h, tz = sc['holder'], sc['table_z']
        for rnd in range(int(p['lie_rounds']) if p['lie_fix'] and h['lid_top'] >= p['lid_closed_below'] else 0):
            if rnd:
                if not lf or not isinstance(ev.get('lie_after'), list) or not ev['lie_after']:
                    break
                ev['lie_r%d' % rnd] = dict(lie=ev.pop('lie', None), lie_after=ev.pop('lie_after'))
            st['lie_rnd'] = rnd
            try:
                lf = _lie_fix(ctx, st, sc, ev)
            except (IKFailure, OutOfActions):
                raise
            except Exception as exc:
                ev['lie_error'] = f'{type(exc).__name__}: {exc}'[:200]
                lf = False
                _park(ctx)
            if lf:
                sc2 = _scan(ctx, 'lid_lie')
                if sc2['holder'] is not None:
                    sc, h = sc2, sc2['holder']
                    try:
                        from agraph.local_vision import Sam3Client
                        cl = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout'])
                        ev['lie_after'] = [dict(cup=e['cup'], area=e['area'], aspect=e['aspect']) for e in lying_eggs_sam3(
                            sc, h, lambda im: cl.detect(im, ['egg'], keep=10, min_score=p['sam3_min_score']), p)]
                    except Exception as exc:
                        ev['lie_after'] = f'{type(exc).__name__}'
        if p['nudge'] and h['lid_top'] >= p['lid_closed_below'] and _nudge(ctx, st, sc, ev):
            sc = _scan(ctx, 'lid_nudged')
            if sc['holder'] is not None:
                h = sc['holder']
                ev['nudge_after'] = [dict(i=c['i'], long=round(c['long'], 3), off=round(c['off'], 3), bad=c['bad'])
                                     for c in seat_state(sc, h, p['nudge_long'], p['nudge_off'])['cups']]
        if p['regrasp'] and h['lid_top'] >= p['lid_closed_below'] and _regrasp(ctx, st, sc, ev):
            _park(ctx)
            sc = _scan(ctx, 'lid_regrasp')
            if sc['holder'] is not None:
                h = sc['holder']
                ev['regrasp_after'] = [dict(i=c['i'], long=round(c['long'], 3), off=round(c['off'], 3), bad=c['bad'])
                                       for c in seat_state(sc, h, p['nudge_long'], p['nudge_off'])['cups']]
        try:
            fun = p['funnel'] and h['lid_top'] >= p['lid_closed_below'] and _funnel(ctx, st, sc, ev)
        except (IKFailure, OutOfActions):
            raise
        except Exception as exc:
            ev['funnel_error'] = f'{type(exc).__name__}: {exc}'[:200]
            fun = False
            _park(ctx)
        if fun:
            sc2 = _scan(ctx, 'lid_funnel')
            if sc2['holder'] is not None:
                sc, h = sc2, sc2['holder']
                ev['funnel_after'] = [None if z is None else round(z, 3) for z in
                                      (EP.surface_max(sc, c, r=.015, exclude=_lid_strip(sc)) for c in h['cups'])]
        if p['seat'] and h['lid_top'] >= p['lid_closed_below']:
            _seat(ctx, st, sc, ev)
        pushed = False
        ev['lid_checks'] = []
        for k in range(int(p['push_tries'])):
            if not (h['lid_top'] >= p['lid_closed_below'] and 'hinge_dir' in h):
                break
            if k > 0 and mv.remaining() < p['lid_cost']:
                break
            pushed = (_push_lid if p['lid_mode'] == 'push' else _swing_lid)(ctx, st, h, tz, ev)
            if not pushed:
                break
            _park(ctx)
            if p['lid_chk_skip'] and k + 1 < int(p['push_tries']) and \
                    (mv.remaining() - p['lid_settle'] < p['lid_cost'] if p['lid_chk_skip'] == 'fix' else
                     mv.remaining() - mv.reserve < p['lid_settle'] + p['lid_cost']):
                ev['lid_chk_skipped'] = mv.remaining()
                break
            a0 = next(iter(io.arms))
            mv.hold(a0, 1, p['lid_settle'])
            sc2 = _scan(ctx, f'lid_check_{k}')
            h2 = sc2.get('holder_raw')
            lt = None if h2 is None else float(h2['lid_top'])
            if lt is not None and (lt >= .2 or np.linalg.norm(h2['center'] - h['center']) > .03):
                lt = None
            ev['lid_checks'].append(None if lt is None else round(lt, 3))
            if lt is None or lt < p['lid_closed_below']:
                break
            h = dict(h, lid_top=lt)
        if p['press'] and p['press_after_push'] and (pushed or h['lid_top'] < p['press_below']):
            _press_lid(ctx, st, h, tz, ev)
    except IKFailure as exc:
        ev['ik_error'] = str(exc)[:300]
    except OutOfActions:
        ev['out_of_actions'] = True
    ev['actions'] = io.action_count - ev['step0']
    ctx.log('lid_done', **ev)
    return NodeResult(PASS, None, ev)


def seat_state(sc, h, long_max=.048, off_max=.03, min_cells=40):
    """r2F: misseated eggs from the head colour grid."""
    col = sc.get('col')
    out = dict(cups=[], comps=[])
    if col is None or h is None:
        return out
    m = EP.egg_mask(col)
    rr, cc = np.indices(m.shape)
    xy = np.stack([EP.X0 + (cc + .5) * EP.RES, EP.Y0 + (rr + .5) * EP.RES], -1) - np.asarray(h['center'], float)
    u = np.array([math.cos(h['yaw']), math.sin(h['yaw'])])
    v = np.array([-u[1], u[0]])
    inside = (np.abs(xy @ u) < h['dims'][0] / 2 + .012) & (np.abs(xy @ v) < h['dims'][1] / 2 + .012)
    lab, n = ndimage.label(m & inside, structure=np.ones((3, 3)))
    comps = []
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k)
        if len(cells) < min_cells:
            continue
        pts = EP._xy(cells[:, 0], cells[:, 1])
        cen, yaw, dims = EP.rect(pts)
        comps.append(dict(center=cen, yaw=yaw, long=dims[0], short=dims[1], n=len(cells), pts=pts))
    out['comps'] = [(c['long'], c['short'], c['n']) for c in comps]
    for i, cup in enumerate(h['cups']):
        cup = np.asarray(cup, float)
        near = [c for c in comps if np.min(np.linalg.norm(c['pts'] - cup, axis=1)) < .01]
        if not near:
            out['cups'].append(dict(i=i, long=0., short=0., off=0., bad=False, xy=None))
            continue
        c = max(near, key=lambda c: c['n'])
        off = float(np.linalg.norm(c['center'] - cup))
        far = c['pts'][int(np.argmax(np.linalg.norm(c['pts'] - cup, axis=1)))]
        out['cups'].append(dict(i=i, long=c['long'], short=c['short'], off=off, bad=bool(c['long'] > long_max or off > off_max),
                                xy=c['center'], far=far, yaw=c['yaw'], comp=c,
                                n_cups=int(sum(np.min(np.linalg.norm(c['pts'] - np.asarray(q, float), axis=1)) < .01 for q in h['cups']))))
    return out


def lying_egg_sam3(sc, h, detect, crop=64, up=4, area_ratio=1.15):
    """r2F: the misseated egg = the largest SAM3 'egg' instance in the head-frame crop around the holder (a lying
    egg shows its whole side; r2F 5/5 centre and axis right). ``detect(rgb) -> masks``.
    -> egg dict (center, yaw = long axis of its world points, top, mask = full-frame pixels) or None."""
    fr = sc.get('frame')
    if fr is None:
        return None
    rgb, data = np.asarray(fr['rgb'])[..., :3], fr['data']
    K, T = np.asarray(data['K'], float), np.asarray(data['T_world_camera'], float)
    tz = sc['table_z']
    pc = np.linalg.inv(T) @ np.r_[np.asarray(h['center'], float), tz + .03, 1.]
    u, v = K[0, 0] * pc[0] / -pc[2] + K[0, 2], -K[1, 1] * pc[1] / -pc[2] + K[1, 2]
    H, W = rgb.shape[:2]
    x0, y0 = int(np.clip(u - crop, 0, W - 2 * crop)), int(np.clip(v - crop, 0, H - 2 * crop))
    from PIL import Image
    big = np.array(Image.fromarray(np.ascontiguousarray(rgb[y0:y0 + 2 * crop, x0:x0 + 2 * crop]).astype(np.uint8))
                   .resize((2 * crop * up, 2 * crop * up), Image.BICUBIC))
    masks = [np.asarray(m, bool) for m in detect(big)]
    masks = [m for m in masks if m.sum() > 50]
    if len(masks) < 2:
        return None
    areas = np.array([m.sum() for m in masks], float)
    k = int(np.argmax(areas))
    if areas[k] < area_ratio * float(np.median(np.delete(areas, k))):
        return None
    m = np.array(Image.fromarray(masks[k].astype(np.uint8) * 255).resize((2 * crop, 2 * crop))) > 127
    full = np.zeros((H, W), bool)
    full[y0:y0 + 2 * crop, x0:x0 + 2 * crop] = m
    P = EP.world_points(data)[full]
    P = P[np.isfinite(P).all(1)]
    if len(P) < 20:
        return None
    cen, yaw, dims = EP.rect(P[:, :2])
    return dict(center=np.median(P[:, :2], 0), yaw=float(yaw), top=float(np.quantile(P[:, 2] - tz, .95)),
                dims=dims, n=int(len(P)), area_ratio=round(float(areas[k] / np.median(np.delete(areas, k))), 2), mask=full)


def _regrasp_find(ctx, st, sc, ev):
    """md39: seat_state-flagged cup -> SAM3 lying egg -> :18895 grasps on its mask (head frame, ft7 depth), kept when
    near-vertical and centred on the egg. -> (cup, egg, grasps) or None; reasons go to ev['regrasp']."""
    p = st['p']
    h = sc['holder']
    ss = seat_state(sc, h, p['nudge_long'], p['nudge_off'])
    bad = [c for c in ss['cups'] if c['bad'] and (c.get('n_cups', 1) < 2 or c['long'] >= p['nudge_multi_long'])]
    ev['regrasp_seat'] = [dict(i=c['i'], long=round(c['long'], 3), off=round(c['off'], 3), bad=c['bad'],
                               n_cups=c.get('n_cups')) for c in ss['cups']]
    if not bad:
        return None
    rg = ev['regrasp'] = dict(bad=[c['i'] for c in bad], left=st['mv'].remaining())
    if rg['left'] < p['regrasp_min_left']:
        rg['skip'] = 'budget'
        return None
    try:
        from agraph.local_vision import Sam3Client
        cl = Sam3Client(p['sam3_endpoint'], timeout=p['sam3_timeout'])
        egg = lying_egg_sam3(sc, h, lambda im: [d['mask'] for d in cl.detect(im, ['egg'], keep=10, min_score=p['sam3_min_score'])])
    except Exception as exc:
        rg['sam3_error'] = str(exc)[:120]
        egg = None
    if egg is None:
        rg['skip'] = 'no_sam3_egg'
        return None
    cup = min(range(len(h['cups'])), key=lambda i: np.linalg.norm(np.asarray(h['cups'][i], float) - egg['center']))
    if not ss['cups'][cup]['bad']:
        rg.update(skip='cup_ok', cup=cup, egg=np.round(egg['center'], 3).tolist())
        return None
    rg.update(cup=cup, egg=np.round(egg['center'], 3).tolist(), yaw=round(math.degrees(egg['yaw'])), top=round(egg['top'], 3),
              dims=np.round(egg['dims'], 3).tolist())
    if np.linalg.norm(np.asarray(h['cups'][cup], float) - egg['center']) > .05:
        rg['skip'] = 'egg_far'
        return None
    if p['regrasp_top_hm']:
        hm = EP.surface_max(sc, egg['center'], r=.01, exclude=_lid_strip(sc))
        if hm is not None and hm < egg['top']:
            egg['top'] = float(hm)
        rg['top_used'] = round(egg['top'], 3)
        if egg['top'] > h['rim'] + p['regrasp_top_rim']:
            rg['skip'] = 'top_high'
            return None
    data = sc['frame']['data']
    try:
        from agraph.grasp_client import GraspClient
        gs = GraspClient(p['grasp_endpoint'], timeout=20).from_frame(
            np.asarray(data['depth'], float), np.asarray(data['K'], float), np.asarray(data['T_world_camera'], float),
            target_mask=egg['mask'], score_thres=.05)
    except Exception as exc:
        rg['grasp_error'] = str(exc)[:120]
        return None
    ok, seen = [], []
    for g in gs:
        tilt = math.degrees(math.acos(float(np.clip(-g['approach'][2], -1., 1.))))
        dc = float(np.linalg.norm(g['center'][:2] - egg['center']))
        seen.append((round(tilt), round(dc, 3)))
        dyaw = math.degrees(math.atan2(g['closing'][1], g['closing'][0]) - egg['yaw']) % 180.
        if tilt <= p['regrasp_tilt_max'] and dc <= p['regrasp_c_max'] and p['regrasp_dyaw'][0] <= dyaw <= p['regrasp_dyaw'][1]:
            ok.append(dict(g, tilt=tilt))
    rg.update(n_grasps=len(gs), n_ok=len(ok), gs=seen[:8])
    if not ok and p['regrasp_dyaw_fb'] is not None:
        yc = egg['yaw'] + math.radians(p['regrasp_dyaw_fb'])
        ok = [dict(closing=np.array([math.cos(yc), math.sin(yc), 0.]), observed_span=float(egg['dims'][1]), tilt=0., score=0.)]
        rg['fb_axis'] = True
    if not ok:
        rg['skip'] = 'no_grasp'
        return None
    return cup, egg, ok


def _regrasp(ctx, st, sc, ev):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    if len(st.setdefault('regrasped', [])) >= p['regrasp_max']:
        return False
    found = _regrasp_find(ctx, st, sc, ev)
    if found is None:
        return False
    cup, egg, gs = found
    return _regrasp_go(ctx, st, sc, ev['regrasp'], cup, egg, gs)


def _regrasp_go(ctx, st, sc, rg, cup, egg, gs):
    """md39 re-pick of a misseated egg (egg dict: center, yaw, top over the table, dims) along the closing axes of
    ``gs`` and place it again into ``cup``; md41 also calls it right after a placement. True = an attempt was made."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    h = sc['holder']
    if sc.get('rel') is None:
        rg['skip'] = 'no_rel'
        return False
    st.setdefault('regrasped', []).append(cup)
    if cup in st['filled']:
        st['filled'].remove(cup)
    rel = sc['rel'].copy()
    rr, cc = EP.cell(egg['center'])
    k = int(.024 / EP.RES)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    m = (yy ** 2 + xx ** 2 <= k * k) & (rr + yy >= 0) & (rr + yy < rel.shape[0]) & (cc + xx >= 0) & (cc + xx < rel.shape[1])
    rel[(rr + yy)[m], (cc + xx)[m]] = np.nan
    sc_plan = dict(sc, rel=rel)
    st['scan'] = sc_plan
    st['lid_check'] = bool(p['lid_sweep'])
    st['lid_tol'] = 0.
    saved = {k: p[k] for k in ('grasp_dyaws', 'grasp_open_arm', 'wrist_refine', 'pre_look', 'carry_z')}
    tries, r = [], None
    try:
        p['wrist_refine'] = p['pre_look'] = False
        if p['regrasp_carry_z'] is not None:
            p['carry_z'] = p['regrasp_carry_z']
        for g in gs[:4]:
            yaw_c = math.atan2(g['closing'][1], g['closing'][0])
            dyaw = math.degrees(yaw_c - egg['yaw']) % 180.
            span = float(g.get('observed_span') or .035)
            g_open = float(np.clip(span + p['regrasp_open_pad'], p['regrasp_open_min'], p['grasp_open']))
            e2 = egg
            p['grasp_dyaws'] = (dyaw,)
            p['grasp_open_arm'] = {a: g_open for a in io.arms}
            arms = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - e2['center']))
            for arm in arms:
                if _crosses_holder(io.base_transform(arm)[:2, 3], e2['center'], h['center'], p['cross_r']):
                    continue
                pk = next(iter(_pick_cands(ctx, st, arm, e2, _place_yaw(io, arm, h['cups'][cup]))), None)
                if pk is None:
                    tries.append(dict(arm=arm, dyaw=round(dyaw), r='pick'))
                    continue
                pl = None
                for max_lean in (p['max_lean'], p['max_lean_fallback']):
                    pl = _plan_place(ctx, st, arm, h['cups'][cup], pk['q_lift'], pk['yaw'], _egg_axis_h(pk['R'], egg['yaw']), max_lean)
                    if pl is not None:
                        break
                st.pop('place_rej', None)
                if pl is None:
                    tries.append(dict(arm=arm, dyaw=round(dyaw), r='place'))
                    continue
                pl['i'] = cup
                rg.update(arm=arm, dyaw=round(dyaw), open=round(g_open, 3), span=round(span, 3), g_tilt=round(g['tilt']),
                          score=round(g['score'], 3), fm=round(_finger_margin(sc, e2, pk['yaw'], g_open / 2,
                                                                              egg['top'] - p['grasp_below_top'] - _tip_drop(ctx, st, arm)), 4))
                r = _execute(ctx, st, e2, pk, pl)
                break
            if r is not None:
                break
    finally:
        p.update(saved)
        st['scan'] = sc
    rg['tries'] = tries
    if r is None:
        rg['skip'] = 'no_plan'
        st['filled'].append(cup)
        return False
    if cup not in st['filled']:
        st['filled'].append(cup)
    rg['result'] = r
    return True


def _nudge(ctx, st, sc, ev):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    h, tz = sc['holder'], sc['table_z']
    ss = seat_state(sc, h, p['nudge_long'], p['nudge_off'])
    ev['seat_state'] = [dict(i=c['i'], long=round(c['long'], 3), short=round(c['short'], 3), off=round(c['off'], 3),
                             bad=c['bad'], n=c.get('n_cups')) for c in ss['cups']]
    jobs, seen = [], []
    for c in ss['cups']:
        if not c['bad'] or c.get('comp') is None or any(c['comp'] is s for s in seen):
            continue
        comp = c['comp']
        cups = [q for q in ss['cups'] if q.get('comp') is comp]
        if len(cups) > 1:
            if comp['long'] < p['nudge_multi_long']:
                continue
            c = min(cups, key=lambda q: np.linalg.norm(comp['center'] - np.asarray(h['cups'][q['i']], float)))
        seen.append(comp)
        jobs.append(c)
    done = []
    for c in jobs[:int(p['nudge_max'])]:
        if mv.remaining() < p['nudge_cost'] + p['lid_cost']:
            done.append(dict(cup=c['i'], skip='budget'))
            break
        cup = np.asarray(h['cups'][c['i']], float)
        pts = c['comp']['pts']
        far = pts[int(np.argmax(np.linalg.norm(pts - cup, axis=1)))]
        d = cup - far
        dist = float(np.linalg.norm(d))
        if dist < .01:
            continue
        d = d / dist
        S = far - d * p['nudge_back']
        E = cup - d * p['nudge_stop']
        z = tz + h['rim'] + p['nudge_z']
        hs = EP.surface_max(sc, S, r=.008)
        rec = dict(cup=c['i'], long=round(c['long'], 3), off=round(c['off'], 3), travel=round(dist + p['nudge_back'] - p['nudge_stop'], 3),
                   hs=None if hs is None else round(hs, 3))
        press = hs is None or hs > h['rim'] + p['nudge_z'] + .006
        if press:
            S = E = np.asarray(c['comp']['center'], float)
            z = tz + h['rim'] + p['seat_to']
            rec['press'] = True
        arms = sorted(io.arms, key=lambda a_: np.linalg.norm(io.base_transform(a_)[:2, 3] - far))
        ok = False
        for arm in arms:
            base_xy = io.base_transform(arm)[:2, 3]
            td = _tip_drop(ctx, st, arm)
            for si, seed in enumerate((np.asarray(io.q[arm], float), mv.home_q[arm].copy())):
                for tilt in p['tilts']:
                    R = tilted(down_frame(math.atan2(d[1], d[0]) + math.pi / 2), base_xy, S, tilt)
                    A = pose([S[0], S[1], max(z + .05, tz + h['rim'] + .07) + td], R)
                    B = pose([S[0], S[1], z + td], R)
                    C = pose([E[0], E[1], z + td], R)
                    D = pose([E[0], E[1], max(z + .05, tz + h['rim'] + .07) + td], R)
                    ch = mv.chain_ik(arm, [A, B, C, D], seed, first_native=True)
                    if ch is None:
                        continue
                    rec.update(arm=arm, tilt=tilt, home_seed=si)
                    a0 = io.action_count
                    try:
                        mv.run_pieces(arm, ch[0], 0)
                        mv.line(arm, B, 0, piece=.02, cap=.05)
                        if not press:
                            mv.line(arm, C, 0, piece=.01, cap=.03)
                        mv.line(arm, D, 0)
                    except IKFailure as exc:
                        rec['ik_error'] = str(exc)[:120]
                    rec['acts'] = io.action_count - a0
                    ok = True
                    break
                if ok:
                    break
            if ok:
                break
        if not ok:
            rec['ik'] = False
        done.append(rec)
    ev['nudge'] = done
    if any('arm' in r for r in done):
        _park(ctx)
        return True
    return False


def _funnel(ctx, st, sc, ev):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    h, recs = sc['holder'], st.get('rel_rec', {})
    hzs = [EP.surface_max(sc, c, r=.015, exclude=_lid_strip(sc)) for c in h['cups']]
    ok = [z for z in hzs if z is not None and z <= h['rim'] + .06]
    flag = []
    for i, z in enumerate(hzs):
        if z is None or z > h['rim'] + .06 or i not in recs:
            continue
        if len(ok) >= 3 and float(np.median(ok)) > p['funnel_h']:
            continue
        if z >= p['funnel_h']:
            flag.append((z, i))
    flag.sort(reverse=True)
    fe = ev['funnel'] = dict(h=[None if z is None else round(z, 3) for z in hzs], flag=[i for _, i in flag], done=[])
    moved = False
    for z, i in flag[:int(p['funnel_max'])]:
        if mv.remaining() < p['funnel_cost'] + p['lid_cost']:
            fe['done'].append(dict(cup=i, skip='budget'))
            break
        r = recs[i]
        arm = r['arm']
        g_rel = _grip_cmd(io, arm, p['place_open'])
        d = dict(cup=i, arm=arm, z=round(z, 3))
        a0 = io.action_count
        try:
            mv.joints_to({arm: r['q_out']}, grips={arm: g_rel}, cap=p['free_cap'] or p['joint_cap'])
            mv.joints_to({arm: r['q_up']}, grips={arm: g_rel}, cap=p['free_cap'] or p['joint_cap'])
            moved = True
            mv.line(arm, r['Rel'], g_rel, piece=.02, cap=.05, stall=.002)
            d['err_z'] = round(float(io.tcp(arm)[2, 3] - r['Rel'][2, 3]), 4)
            if p['funnel_mode'] == 'regrasp':
                mv.hold(arm, 0, p['close_actions'])
                U = io.tcp(arm).copy()
                U[2, 3] += p['funnel_lift']
                mv.line(arm, U, 0, cap=p['loaded_cap'])
                mv.line(arm, r['Rel'], 0, piece=.02, cap=.05, stall=.002)
                mv.hold(arm, g_rel, p['release_wait'])
            else:
                g_sq = _grip_cmd(io, arm, p['funnel_w'])
                T = io.tcp(arm).copy()
                for turn in (0., 90.):
                    if turn:
                        Tt = T.copy()
                        Tt[:3, :3] = T[:3, :3] @ Rotation.from_euler('x', turn, degrees=True).as_matrix()
                        try:
                            mv.line(arm, Tt, g_rel, cap=p['joint_cap'])
                        except IKFailure:
                            Tt[:3, :3] = T[:3, :3] @ Rotation.from_euler('x', -turn, degrees=True).as_matrix()
                            mv.line(arm, Tt, g_rel, cap=p['joint_cap'])
                        d['turned'] = True
                    for _ in range(int(p['funnel_squeezes'])):
                        mv.hold(arm, g_sq, p['funnel_close'])
                        mv.hold(arm, g_rel, 2)
            U = io.tcp(arm).copy()
            U[2, 3] = max(U[2, 3], r['Up'][2, 3])
            mv.line(arm, U, g_rel)
            mv.joints_to({arm: r['q_out']}, grips={arm: 1}, cap=p['free_cap'] or p['joint_cap'])
        except IKFailure as exc:
            d['ik_error'] = str(exc)[:120]
        d['acts'] = io.action_count - a0
        fe['done'].append(d)
    if moved:
        _park(ctx)
    return moved


def _seat(ctx, st, sc, ev):
    """Eggs that stay tilted on a cup rim read > rim + 2.2 cm at the cup (upright eggs ~1.3-1.8 cm above the
    rim, v8 lid scans; tilted ones that did not count read 2.8-3.3 cm): press the egg's highest point down
    with the closed gripper."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    h = sc['holder']
    tz = sc['table_z']
    rel = sc.get('rel')
    if rel is None or h is None:
        return
    done = []
    ev['seat_h'] = []
    hzs = [EP.surface_max(sc, c, r=.015, exclude=_lid_strip(sc)) for c in h['cups']]
    for i, c in enumerate(h['cups']):
        hz = hzs[i]
        ev['seat_h'].append(None if hz is None else round(hz, 3))
        if hz is None or hz > h['rim'] + .06:
            continue
        if p['seat_rel']:
            others = [z for j, z in enumerate(hzs) if j != i and z is not None]
            if len(others) < 2 or hz < float(np.median(others)) + p['seat_rel'] or hz < h['rim'] + p['seat_rel_rim']:
                continue
        elif hz < h['rim'] + p['seat_above']:
            continue
        rr, cc = EP.cell(c)
        k = int(.015 / EP.RES)
        win = np.nan_to_num(rel[rr - k:rr + k + 1, cc - k:cc + k + 1], nan=-1)
        a, b = np.unravel_index(int(np.argmax(win)), win.shape)
        xy = EP.cell_xy(rr - k + a, cc - k + b)
        if mv.remaining() < p['seat_cost'] + p['lid_cost']:
            break
        arms = sorted(io.arms, key=lambda a_: np.linalg.norm(io.base_transform(a_)[:2, 3] - xy))
        for arm in arms:
            base_xy = io.base_transform(arm)[:2, 3]
            td = _tip_drop(ctx, st, arm)
            ok = False
            for tilt in p['tilts']:
                R = tilted(down_frame(h['yaw']), base_xy, xy, tilt)
                A = pose([xy[0], xy[1], tz + hz + .04 + td], R)
                B = pose([xy[0], xy[1], tz + h['rim'] + p['seat_to'] + td], R)
                if mv.chain_ik(arm, [A, B, A], np.asarray(io.q[arm], float), first_native=True) is not None:
                    mv.line(arm, A, 0)
                    mv.line(arm, B, 0, piece=.02, cap=.05)
                    mv.line(arm, A, 0)
                    done.append(dict(cup=i, h=round(hz, 3), arm=arm, tilt=tilt))
                    ok = True
                    break
            if ok:
                break
            done.append(dict(cup=i, h=round(hz, 3), ik=False))
    ev['seat'] = done
    if done:
        _park(ctx)


def _push_lid(ctx, st, h, tz, ev):
    """The open lid stands ~vertical (its 4-5 cm deep side walls face the base) and tips over easily: a closed
    gripper lowered just behind the lid's outer face near its top pushes it toward the base past vertical,
    gravity closes it; the press afterwards seats it."""
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    n = np.r_[h['hinge_dir'], 0.]
    c = np.r_[h['center'], 0.]
    out_s = h['lid_s'][1]
    top = tz + h['lid_top']
    ev.update(lid_out_s=round(out_s, 3), lid_top_abs=round(top, 3))
    arms = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - c[:2]))
    for arm in arms:
        base_xy = io.base_transform(arm)[:2, 3]
        td = _tip_drop(ctx, st, arm)
        for tilt in p['tilts']:
            R = tilted(down_frame(math.atan2(n[1], n[0]) + math.pi / 2), base_xy, c[:2] + n[:2] * out_s, tilt)
            P0 = c + n * (out_s + p['push_behind'])
            hi = pose(P0 + np.array([0, 0, top + .05 + td]), R)
            lo = pose(P0 + np.array([0, 0, top - p['push_below_top'] + td]), R)
            P1 = c + n * (out_s + p['push_behind'] - p['push_dist'])
            end = pose(P1 + np.array([0, 0, top - p['push_below_top'] - p['push_drop'] + td]), R)
            up = pose(P1 + np.array([0, 0, top + .05 + td]), R)
            if mv.chain_ik(arm, [hi, lo, end, up], st['park_q'][arm], first_native=True) is not None:
                ev.update(push_arm=arm, push_tilt=tilt)
                mv.line(arm, hi, 0)
                mv.line(arm, lo, 0, piece=.03)
                mv.line(arm, end, 0, piece=.02, cap=.06)
                mv.line(arm, up, 0)
                return True
    ev['push'] = 'ik'
    return False


def _swing_lid(ctx, st, h, tz, ev):
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    n = np.r_[h['hinge_dir'], 0.]
    c = np.r_[h['center'], 0.]
    hinge = c + n * h['base_half_n']
    hinge[2] = tz + h['rim']
    height = h['lid_top'] - h['rim']
    lean = max(h['lid_s'][1] - h['base_half_n'], 0.)
    L = float(np.hypot(height, lean))
    th0 = math.degrees(math.atan2(lean, height))
    r = L - p['lid_hook_depth']
    ev.update(hinge=hinge.round(3).tolist(), L=round(L, 3), th0=round(th0, 1))

    def at(th):
        t = math.radians(th)
        return hinge + r * (math.sin(t) * n + math.cos(t) * np.array([0., 0., 1.]))

    ths = list(np.arange(th0, p['lid_end_deg'] - 1e-6, -p['lid_step_deg'])) + [p['lid_end_deg']]
    arms = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - hinge[:2]))
    for arm in arms:
        base_xy = io.base_transform(arm)[:2, 3]
        for tilt in p['tilts']:
            R = tilted(down_frame(math.atan2(n[1], n[0])), base_xy, hinge[:2], tilt)
            Ts = [pose(at(th0) + np.array([0, 0, .06]), R)] + [pose(at(th), R) for th in ths]
            Ts.append(pose(at(ths[-1]) + np.array([0, 0, .08]), R))
            if mv.chain_ik(arm, Ts, st['park_q'][arm], first_native=True) is not None:
                ev.update(swing_arm=arm, swing_tilt=tilt)
                g = _grip_cmd(io, arm, p['lid_open_gap'])
                mv.line(arm, Ts[0], g)
                for T in Ts[1:]:
                    mv.line(arm, T, g, piece=.03)
                return True
    ev['swing'] = 'ik'
    return False


def _home(ctx):
    st = _st(ctx)
    if st.get('holding'):
        return NodeResult(PASS, None, dict(holding_lid=st['holding'], elapsed=round(time.time() - st['t0'], 1)))
    try:
        used = st['mv'].home()
    except OutOfActions:
        return NodeResult(FAIL, 'no_actions_for_home', {})
    return NodeResult(PASS, None, dict(actions=used, elapsed=round(time.time() - st['t0'], 1)))


def build_graph(ctx):
    nodes = dict(eggs=Node('eggs', _eggs, postcondition='eggs moved into free cups'),
                 lid=Node('lid', _lid, postcondition='lid swung closed'),
                 home=Node('home', _home, postcondition='both arms at start joints, grippers open'))
    edges = dict(eggs={PASS: 'lid', FAIL: 'lid', UNKNOWN: 'lid'},
                 lid={PASS: 'home', FAIL: 'home', UNKNOWN: 'home'},
                 home={PASS: DONE, FAIL: DONE, UNKNOWN: DONE})
    return Graph(task=TASK_ID, nodes=nodes, start='eggs', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 2)),
                 max_transitions=int(ctx.params.get('max_transitions', 6)),
                 description='lean depth+colour egg pick-and-place, lid hook swing, home')
