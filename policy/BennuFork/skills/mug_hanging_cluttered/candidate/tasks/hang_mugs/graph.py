"""hang_mugs (new.hang_mugs.f1026, v1): hang the three mugs on the mug tree."""
from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy import ndimage

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult
from agraph.vendor.perception_geometry import backproject
from agraph.vendor.robot_io import IKFailure

from tasks.hang_mugs import percept as pc
from tasks.hang_mugs import f25 as _f25
from tasks.hang_mugs import f24 as _f24

TASK_ID = 'hang_mugs'

DEFAULTS = dict(
    rack_min_height=0.17, rack_radius=0.16, front_edge_y=-0.30, pole_band=[0.04, 0.13], pole_bias_frac=0.8,
    branch_min_gap=0.010, branch_max_r=0.13, branch_perp_tol=0.018, level_gap=0.05, peg_min_points=12,
    fit_s=[0.012, 0.045], fit_slopes=[0.15, 0.25, 0.35, 0.45, 0.55, 0.65], fit_min_score=0.5, pole_neutral_gap=0.008, plate_neutral_z=0.045,
    peg_slope_prior=0.40, rack_base_r=0.05, hung_min_z=0.10, hung_min_score=0.15, hung_dilate_px=4, hung_peg_frac=0.4, hung_max_r=0.18, retry_dz=[0.0, 0.006, -0.006], obj_min_above_table=0.008, mug_max_height=0.13, grid=0.005,
    min_points=150, mug_foot=[0.05, 0.20], mug_h=[0.035, 0.12], rim_band=0.010, handle_gap=0.008,
    handle_min_points=12, hand_exclusion_radius=0.03, mask_erode=1, sam_min_score=0.3, tree_min_score=0.15, tree_min_px=400, sam_strong_score=0.7, expected_mugs=3, handle_body_dilate=1, handle_min_px=8,
    prefer_img_handle=False, img_handle_min_px=45, img_handle_strong_px=100000, hd_face_cos=None,
    tree_prompts=['wooden tree', 'wooden stand', 'mug rack'], mug_prompts=['mug', 'cup'],
    slot_frac=0.30, slot_z_frac=0.50, slot_top_d=None, slot_off=0.0, extent_from_reach=True, extent_off=0.03,
    grasp_depth=0.022, rim_inset=0.004, pregrasp_grip=1.0, pre_height=0.08, tcp_min_above_table=0.03,
    leans=[20, 0], leans_top=[20, 0, 40, -20], close_settle=10, open_settle=12,
    insert_s=[0.055, 0.080], pole_clear=0.022, tip_keep=0.012, insert_dz=0.0, reach_clip=[0.012, 0.04],
    pre_out=0.045, pre_up=0.04, approach_up=0.06, travel_clear=0.12, retreat_back=0.06, retreat_up=0.06,
    plan_deadline_s=90.0, bad_loc_r=0.03, bad_loc_max=100, hang_extent_margin=0.005, slide_in=0.02, plate_clear=0.01, insert_max_actions=12, search_offsets=[[0.0, 0.0], [0.007, 0.0], [0.0, 0.012], [0.0, -0.012], [0.007, 0.012], [0.007, -0.012]],
    turn_joint_arms=['right'], approach_joint=True, fit_require_consistent=True, plate_clear_strict=0.045, signs_by_arm={'left': [1, -1], 'right': [-1, 1]}, used_on_done=True, approach_max_dq=4.0, turn_max_dq=2.5, turn_joint_step=0.08, near_side=True, refit_tries=3,
    tip_in=0.02, settle_dz=0.012, grasp_depth_frac=0.45, grasp_depth_max=0.04, app_min_y=0.5, retreat_back_d=0.08,
    wide=False, grasp_angles_wide=[25.0, -25.0, 60.0, -60.0, 80.0, -80.0], leans_wide=[0, 15, -15, 30], free_by_count=False,
    reorient=False, restage=False, restage_spots=[[0.22, -0.13], [0.12, -0.17], [0.30, -0.05], [0.0, -0.15]], restage_lift=0.05, restage_step=0.04, restage_clear=0.03, restage_pole_clear=0.14, restage_bad_max=1, restage_max_dests=3, reorient_max=2, reorient_deltas=[60, -60, 120, -120, 180], reorient_lift=0.03, reorient_step_deg=20.0, reorient_deadline_s=60.0, mug_memory=False, deadline_continue=False, match=False, match_deadline_s=120.0, restage_grid=False, restage_leans=[0], restage_pole_pass=0.035, restage_goal_y=-0.18, restage_grid_y=[-0.22, -0.14, -0.06], restage_deltas=None,
    lean_first=False, signs_top_by_arm=None, peg_last=None,
    empty_relax_score=None,
    grasp_angles_by_arm=None,
    grasp_angles_low_by_arm=None,
    prein_soft=None,
    ins_early_abort=None,
    close_extra=None,
    carry_joint=None, carry_joint_step=0.08,
    lift_slow_d=None, lift_slow_step=0.008,
    rel_soft_g=None, rel_soft_n=4,
    gp_log=False,
    close_soft_g=None, close_soft_n=4,
    cap_lift=False,
    gp_log2=False,
    gp_log3=False, ph_log=False, turn_step_left=None,
    mug_type=None, mt_hb={'5': 0.034, '7': 0.034, '9': 0.053, '6': 0.050, '0': 0.052, '2': 0.034, '18': 0.039, '3': 0.044, '4': 0.038},
    mt_fr={'5': 0.50, '7': 0.50, '9': 0.70, '6': 0.70, '0': 0.70, '2': 0.50, '18': 0.57, '3': 0.64, '4': 0.50},
    prestage=False, prestage_max=2, prestage_min_actions=280, prestage_deadline_s=45.0, prestage_leans=[0, 15, 30],
    prestage_deltas=[0], prestage_grid_x=[-0.30, -0.225, -0.15, -0.075, 0.0, 0.075, 0.15, 0.225, 0.30],
    prestage_grid_y=[-0.24, -0.18, -0.12], prestage_max_dests=10, prestage_min_move=0.05, prestage_wide=False,
    approach_joint_step=None, prestage_nofeas=False, prestage_nofeas_deadline_s=None,
    prestage_skip_lying=False, plan_skip_lying=False, lying_h2r=0.95,
    search_min_actions=90, capture=False, ins_slow=0.0, occ_order=False, occ_size=False, tovl_last=False, occ_look=False, under_pre_up=None, under_slow=0.0, push_d=0.0, push_pole_clear=0.02, push_max_actions=None,
    wrist_align=False, wa_prompts=['handle'], wa_min_score=0.4, wa_low_score=0.12, wa_mug_tier=False, wa_hull_centroid=False, wa_low_tier=True, wa_depth_first=False, wa_near_m=0.16, wa_max_hole_px=20000, wa_min_handle_px=3000, wa_min_hole_px=300, wa_max_perp_px=110,
    rack_box=None, tip_sym=False, s_body=None, s_body_tip=0.006, r_body=None, pre_out_body=None, rnd_gate_h=None,
    m14_mid=False, m14_r=0.042, m14_ratio=1.65, m14_app=0.5, m14_tilt=0.0, m14_last=False, m14_zfrac=0.5, m14_both=False, rnd_over=None,
    pinch=False, pinch_min_r=0.040, pinch_rho=0.036, pinch_depth=0.02, pinch_open=0.5, pinch_tilt=30.0, pinch_out=0.044,
    pinch_in=0.012, pinch_dz=0.0, pinch_vdirs=[1, -1], pinch_only=False, pinch_up=0.05, pinch_ret=[0.06, 0.0, 0.05],
    pinch_push=False, pinch_skip_m14=True, pinch_first=True, pinch_lift=None,
    lift_up=None, seen_targeted_only=False,
    repush_short=None, repush_back=0.015, repush_dz=0.006, rel_down=0.0,
    mid_base=False, defer_lt=False,
    hd_vote=False, hd_vote_agree=30.0, hd_vote_face=-0.3, hd_vote_img_px=150,
    m14_sam=False, m14_pos=['light pink mug', 'pink mug with a face'], m14_neg=['red mug'], m14_sam_min=0.6, m14_sam_margin=0.15,
    m14_sam_ovl=0.3,
    m11_dz=0.0, m11_green=0.08, m11_img_max=0.3,
    mid_push_d=None, m11_low_push_d=None,
    reo_bad_loc=False, prestage_bad_max=None, moved_last=False, moved_r=0.05, api_moved=False, api_moved_max_calls=6,
    api_moved_cache_r=0.025, moved_skip_rule=False, moved_sam_min=0.6,
    api_tc=False, api_tc_dz=0.010, api_tc_retries=1, api_tc_max_calls=8, api_tc_wall_s=1700.0, lt_push_d=None,
    api_tc_low=False, api_tc_beside_dz=None,
    api_tc_putback=False, api_tc_pb_max=2,
    tc_ban=None, tc_ban_r=0.06, fail_near_r=None,
    up_levels=None, up_first=True, up_pitch_top=30.0, up_pitch_low=0.0, up_gyaws=[0.0, 20.0, -20.0], up_max_r=0.042,
    up_below_rim=0.025, up_grasp_h=0.04, up_hfrac=0.65, up_tip_in=0.015, up_pre_out=0.05, up_pre_back=0.08,
    up_push_d=0.0, up_settle_dz=0.0, up_back=0.07, up_back_up=0.02, up_ret_out=0.05, up_ret_up=0.05,
    up_pre_level='horiz', up_pre_pitched='horiz', up_pre_above=0.05,
    up_jstop=None,
    demo_jstop=None,
    api_tc_lat=None,
    lt_right=False,
    api_tc_nv=False,
    rim_look=False, rl_band=[-0.012, 0.004], rl_q=0.9, rl_min_pts=60, rl_thr=0.006, rl_max=0.05, rl_rel=True,
    rl_table_band=[0.02, 0.07], rl_handle_excl=40.0, rl_zwin=[-0.06, 0.03],
    nofeas_after_deadline=False,
    hd_probe=False, hdp_min_actions=200, hdp_max=2, hdp_up=0.06,
    hd_look=False, hdl_rin=0.008, hdl_rout=0.035, hdl_zlo=0.3, hdl_minp=40, hdl_agree=30.0, hdl_fire=45.0, hdl_fix_r=0.025,
    hdl_need_refit=False,
    tl=False, tl_dir=True, tl_center=True, tl_reach=False, tl_reo=True, tl_height=0.19, tl_yaw_step=30.0, tl_yaw_tries=5,
    tl_fire=3.0, tl_dc_fire=0.003, tl_reo_fire=12.0, tl_fix_r=0.03, tl_rack_clear=0.15, tl_at_pre=True, tl_max_dq=4.0,
    tl_min_arc_center=200.0,
    wa_max_along_px=260, wa_gain=1.0, wa_max=0.015, wa_min=0.002, wa_near=False, wa_near_gap=0.02, wa_stick_px=1500, probe=True, probe_dz=0.015, probe_max_actions=6, probe_capture_err=0.006, turn_frac=0.5, hand_min_z=0.075, grasp_angles=[180.0], turn_step_deg=15.0, max_attempts=8, min_actions_for_move=110, carry_cart_step=0.02,
)


RND_KEYS = ('tip_sym', 's_body', 'pre_out_body', 'r_body', 'm14_mid', 'pinch', 'lift_up', 'hd_face_cos')


def P(ctx):
    p = dict(DEFAULTS)
    p.update(ctx.params.get('mugs', {}))
    if p['rnd_gate_h'] is not None and not ctx.facts.get('small_tree', False):
        for k in RND_KEYS:
            p[k] = DEFAULTS[k]
    elif p['rnd_gate_h'] is not None and p['rnd_over']:
        p.update(p['rnd_over'])
    p['_pole_r'] = (ctx.facts.get('rack') or {}).get('pole_r')
    _f24.apply(p)
    _f25.apply(p)
    if p['f24_m14'] and ctx.facts.get('small_tree', False):
        p['m14_mid'] = True
        p['m14_tilt'] = float(p['f24_m14_tilt'])
    return p


def _plain(v):
    return np.asarray(v).tolist() if isinstance(v, (np.ndarray, np.generic)) else str(v)


def _T(R, xyz):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(xyz, float)
    return T


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _frame(u, lean_deg, sign):
    """TCP x = approach (down, wrist leaning outward along u by lean), y = closing axis ~ radial u."""
    t = math.radians(lean_deg)
    u3 = np.array([u[0], u[1], 0.0])
    zz = np.array([0.0, 0.0, 1.0])
    x = -math.sin(t) * u3 - math.cos(t) * zz
    y = sign * (math.cos(t) * u3 - math.sin(t) * zz)
    return np.column_stack((x, y, np.cross(x, y)))


def _ik_ok(io, arm, T):
    try:
        io.solve(arm, T)
        return True
    except IKFailure:
        return False


_LAST = {}


def _sam3(ctx):
    sam = ctx.facts.get('_sam3')
    if sam is None:
        from agraph.local_vision import Sam3Client
        sam = ctx.facts['_sam3'] = Sam3Client()
    return sam


def _m14_dets(ctx, rgb, p, cache):
    if cache is not False:
        return cache
    try:
        return {ph: _sam3(ctx).detect(rgb, [ph], min_score=0.05) for ph in p['m14_pos'] + p['m14_neg']}
    except Exception as exc:
        ctx.log('m14_sam_error', err=f'{type(exc).__name__}: {exc}'[:200])
        return None


def _green(rgb, mask=None):
    """fraction of (masked) pixels clearly green (G > R+15 and G > B+15)"""
    px = np.asarray(rgb, int)
    px = px[mask] if mask is not None else px.reshape(-1, 3)
    if len(px) == 0:
        return 0.0
    return float(np.mean((px[:, 1] > px[:, 0] + 15) & (px[:, 1] > px[:, 2] + 15)))


def _ovl_score(mask, dets, frac):
    best, n = 0.0, int(mask.sum())
    for d in dets:
        inter = int(np.logical_and(mask, d['mask']).sum())
        if inter >= frac * max(min(n, int(d['mask'].sum())), 1):
            best = max(best, float(d['score']))
    return best


def sense(ctx, stage, want_rack=True):
    p = P(ctx)
    t0 = time.monotonic()
    f = ctx.perception._new_frame(stage)
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    pts, cam = pc.cloud(f)
    tz = pc.table_z(pts)
    excl = lambda q: ctx.perception.exclude(q, radius=float(p['hand_exclusion_radius']))
    keep = excl(pts[pts[:, 2] > tz + 0.004])
    info = dict(frame=f['frame'], table_z=tz)
    sam_dets = {}
    for prompt_set in (p['tree_prompts'], p['mug_prompts']):
        try:
            sam_dets[prompt_set[0]] = _sam3(ctx).detect(f['rgb'], prompt_set, min_score=float(p['hung_min_score']))
        except Exception as exc:
            info[f'sam3_error_{prompt_set[0]}'] = f'{type(exc).__name__}: {exc}'[:200]
            sam_dets[prompt_set[0]] = None
    rack, rinfo, tree = None, {}, None
    if want_rack:
        for d, ero in [(d, e) for e in (0, 1) for d in sorted(sam_dets.get(p['tree_prompts'][0]) or [], key=lambda x: -x['score'])]:
            if d['score'] < float(p['tree_min_score']) or d['mask'].sum() < int(p['tree_min_px']):
                continue
            if rack is not None and rack.get('_fit_ok'):
                break
            mk = ndimage.binary_erosion(d['mask'], iterations=ero) if ero else ndimage.binary_dilation(d['mask'], iterations=2)
            C = backproject(f['depth'], K, T, mk, stride=1)
            C = C[(C[:, 2] > tz + 0.004) & (C[:, 2] < 1.4)]
            if len(C) < 200:
                continue
            r_, ri_ = pc.find_rack(excl(C), tz, cam, p)
            if r_ is not None:
                if rack is None:
                    rack, rinfo, tree = r_, ri_, d
                    rinfo['src'] = 'sam3_tree_mask'
                bm, nm = pc.branch_mask(d['mask'], f['depth'], K, T, r_['pole'], r_['pole_r'], tz, p)
                if pc.fit_branches(bm, K, T, r_['pole'], r_['pole_r'], tz, r_['top_z'], p, neutral=nm)['consistent']:
                    rack, rinfo, tree = r_, ri_, d
                    rinfo['src'] = 'sam3_tree_mask' + ('_eroded' if ero else '')
                    rack['_fit_ok'] = True
                    break
        if rack is None:
            rack, rinfo = pc.find_rack(keep, tz, cam, p)
            rinfo['src'] = 'depth_tallest'
            if rack is not None:
                pix = pc._project(np.array([[rack['pole'][0], rack['pole'][1], tz + 0.10]]), K, T)[0]
                col, row = int(round(pix[0])), int(round(pix[1]))
                for d in sam_dets.get(p['tree_prompts'][0]) or []:
                    m = d['mask']
                    if 0 <= row < m.shape[0] and 0 <= col < m.shape[1] and \
                            m[max(row - 3, 0):row + 4, max(col - 3, 0):col + 4].any():
                        tree = d
                        break
    info['rack'] = rinfo
    if rack is not None and p['rnd_gate_h'] is not None and 'small_tree' not in ctx.facts:
        ctx.facts['small_tree'] = bool(float(rack['top_z']) - tz < float(p['rnd_gate_h']))
        p = P(ctx)
        info['small_tree'] = ctx.facts['small_tree']
    if rack is not None:
        if tree is not None:
            bm, nm = pc.branch_mask(tree['mask'], f['depth'], K, T, rack['pole'], rack['pole_r'], tz, p)
            fit = pc.fit_branches(bm, K, T, rack['pole'], rack['pole_r'], tz, rack['top_z'], p, neutral=nm)
            if not fit['consistent'] and want_rack:
                rack['pegs'] = []
            info['fit'] = dict(psi_deg=round(math.degrees(fit['psi']), 2), levels=fit['levels'], n_levels=fit['n_levels'], consistent=fit['consistent'],
                               score=fit['axis_score'], tree_score=round(float(tree['score']), 3))
            if len(fit['levels']) >= 1 and (fit['consistent'] or not p['fit_require_consistent'] or ctx.facts.get('_fit_relax')):
                rack['yaw'] = fit['psi']
                rack['pegs'] = []
                for lv in fit['levels']:
                    if p['tip_sym'] and min(lv['tip_r']) < 0.75 * max(lv['tip_r']):
                        lv['tip_r'] = [max(lv['tip_r'])] * 2
                    for k, sg in enumerate((1.0, -1.0)):
                        u = sg * np.array([math.cos(fit['psi']), math.sin(fit['psi'])])
                        rack['pegs'].append(dict(side=int(sg), u=u.round(6).tolist(), slope=lv['slope'], z0=lv['z0'],
                                                 tip_r=lv['tip_r'][k], z_mid=round(lv['z0'] + lv['slope'] * 0.055, 4),
                                                 src='image_fit'))
                rack['src'] = 'image_fit'
        else:
            info['fit'] = dict(error='no_tree_mask', n_dets=len(sam_dets.get(p['tree_prompts'][0]) or []))
    mugs, minfo = [], {}
    dets = sam_dets.get(p['mug_prompts'][0])
    hung = []
    if dets:
        pole_xy = rack['pole'] if rack is not None else ctx.facts.get('rack', {}).get('pole')
        R_ = rack if rack is not None else ctx.facts.get('rack')
        for d in dets:
            if R_ is None or not R_.get('pegs'):
                break
            dm = ndimage.binary_dilation(d['mask'], iterations=int(p['hung_dilate_px']))
            H_, W_ = dm.shape
            for pg in R_['pegs']:
                u = np.asarray(pg['u'], float)
                ss = np.linspace(0.03, max(pg['tip_r'], 0.04), 8)
                Q = np.column_stack((R_['pole'][0] + ss * u[0], R_['pole'][1] + ss * u[1], pg['z0'] + pg['slope'] * ss))
                pix = pc._project(Q, K, T)
                col = np.clip(np.round(pix[:, 0]).astype(int), 0, W_ - 1)
                row = np.clip(np.round(pix[:, 1]).astype(int), 0, H_ - 1)
                if dm[row, col].mean() >= float(p['hung_peg_frac']):
                    hung.append(dict(peg=[pg['side'], round(pg['z_mid'], 2)], score=round(float(d['score']), 3)))
        m14_dets = False
        top = sorted(dets, key=lambda x: -x['score'])
        keep_d = [d for i, d in enumerate(top) if d['score'] >= float(p['sam_strong_score']) or
                  (i < int(p['expected_mugs']) and d['score'] >= float(ctx.facts.get('_smin_override') or p['sam_min_score']))]
        for d, C in pc.mug_clouds_from_masks(keep_d, f['depth'], K, T, tz, p):
            if pole_xy is not None and np.linalg.norm(np.median(C[:, :2], axis=0) - np.asarray(pole_xy)) < p['rack_base_r']:
                continue
            if np.median(C[:, 2]) > tz + p['hung_min_z']:
                continue
            C = excl(C)
            if len(C) < int(p['min_points']) // 3:
                continue
            C = _f24_hx(ctx, C, K, T, tz, p)
            m = pc.describe_mug(C, tz, p)
            m['sam_score'] = round(float(d['score']), 3)
            if p['mug_type'] and ctx.facts.get('small_tree') is False and not _lying(m, p):
                try:
                    m['mtype'] = _mug_type(f['rgb'], d['mask'], m, K, T, tz)
                except Exception as exc:
                    m['mtype'] = dict(cls=None, err=f'{type(exc).__name__}: {exc}'[:80])
            if (p['m11_dz'] or p['m11_low_push_d'] is not None) and ctx.facts.get('small_tree'):
                g_img = _green(f['rgb'])
                m['m11_g'] = [round(_green(f['rgb'], d['mask']), 3), round(g_img, 3)]
                m['m11_img'] = bool(m['m11_g'][0] >= float(p['m11_green']) and g_img < float(p['m11_img_max']))
            if p['m14_sam'] and ctx.facts.get('small_tree'):
                m14_dets = _m14_dets(ctx, f['rgb'], p, m14_dets)
                if m14_dets is not None:
                    sc = [_ovl_score(d['mask'], m14_dets.get(ph) or [], float(p['m14_sam_ovl'])) for ph in p['m14_pos'] + p['m14_neg']]
                    pos, neg = max(sc[:len(p['m14_pos'])]), max(sc[len(p['m14_pos']):] or [0.0])
                    m['m14_sc'] = [round(v, 3) for v in sc]
                    m['m14_img'] = bool(pos >= float(p['m14_sam_min']) and pos >= neg + float(p['m14_sam_margin']))
            try:
                hd, reach, npx = pc.handle_from_mask(d['mask'], K, T, m, tz, p)
            except Exception as exc:
                hd, reach, npx = None, None, f'{type(exc).__name__}: {exc}'[:80]
            m['img_handle'] = dict(dir=hd, reach=reach, px=npx)
            if hd is not None and isinstance(npx, int) and npx < int(p['img_handle_min_px']):
                hd = None
            if p['hd_vote'] and ctx.facts.get('small_tree') is False:
                v = np.asarray(m['center']) - cam[:2]
                v = v / max(np.linalg.norm(v), 1e-9)
                fc = float(p['hd_vote_face'])
                dep = m['handle_dir']
                new = None
                if dep is None and hd is not None and npx < int(p['hd_vote_img_px']):
                    new = (v.tolist(), None, 'vote_view_noimg')
                elif dep is not None and hd is not None and \
                        float(np.dot(dep, hd)) < math.cos(math.radians(float(p['hd_vote_agree']))):
                    if float(np.dot(dep, v)) < fc and float(np.dot(hd, v)) >= fc:
                        new = (list(hd), reach, 'vote_image')
                    else:
                        new = (v.tolist(), None, 'vote_view')
                if new is not None:
                    m['depth_handle'] = dict(dir=dep, reach=m['handle_out'])
                    m['handle_dir'], m['handle_out'], m['handle_src'] = new
                    hd = None
            if m['handle_dir'] is None and hd is None:
                v = np.asarray(m['center']) - cam[:2]
                m['handle_dir'] = (v / max(np.linalg.norm(v), 1e-9)).tolist()
                m['handle_src'] = 'occluded_view_dir'
            elif (hd is not None and m['handle_dir'] is not None and npx >= int(p['img_handle_strong_px'])
                  and float(np.dot(hd, m['handle_dir'])) < math.cos(math.radians(35))):
                m['depth_handle'] = dict(dir=m['handle_dir'], reach=m['handle_out'])
                m['handle_dir'], m['handle_out'] = hd, reach
                m['handle_src'] = 'image_over_depth'
            elif hd is not None and (m['handle_dir'] is None or p['prefer_img_handle']):
                m['handle_src'] = 'image'
                m['depth_handle'] = dict(dir=m['handle_dir'], reach=m['handle_out'])
                m['handle_dir'], m['handle_out'] = hd, reach
            if p['hd_face_cos'] is not None and m.get('handle_src') is None and m['handle_dir'] is not None:
                v = np.asarray(m['center']) - cam[:2]
                v = v / max(np.linalg.norm(v), 1e-9)
                fc = float(p['hd_face_cos'])
                if float(np.dot(m['handle_dir'], v)) < fc:
                    m['depth_handle'] = dict(dir=m['handle_dir'], reach=m['handle_out'])
                    if hd is not None and float(np.dot(hd, v)) >= fc:
                        m['handle_dir'], m['handle_out'], m['handle_src'] = hd, reach, 'image_face'
                    else:
                        m['handle_dir'], m['handle_out'], m['handle_src'] = v.tolist(), None, 'face_view_dir'
            if p['mug_foot'][0] <= m['footprint'] <= p['mug_foot'][1] * 1.2 and p['mug_h'][0] <= m['height'] <= p['mug_h'][1]:
                if all(np.linalg.norm(np.asarray(m['center']) - np.asarray(o['center'])) > 0.04 for o in mugs):
                    mugs.append(m)
        minfo = dict(src='sam3', n_dets=len(dets))
    if not mugs:
        mugs, minfo = pc.find_mugs(keep, tz, rack, p)
        minfo['src'] = 'depth_components'
    info['mug_info'] = minfo
    info['hung'] = hung
    ctx.facts['_hung_pegs'] = [h['peg'] for h in hung]
    info['elapsed_s'] = round(time.monotonic() - t0, 3)
    _LAST['frame'] = (f, K, T, tz, cam)
    (f['directory'] / f'hang_{stage}.json').write_text(json.dumps(dict(mugs=mugs, **info), indent=1, default=_plain))
    ctx.log('hang_sense', stage=stage, n_mugs=len(mugs), mug_list=mugs, **info)
    return rack, mugs, tz


def survey(ctx):
    rack, mugs, tz = sense(ctx, 'survey')
    for _ in range(int(P(ctx)['refit_tries'])):
        if (rack is not None and rack.get('pegs')) or (ctx.facts.get('rack') or {}).get('pegs'):
            break
        rack, mugs, tz = sense(ctx, 'survey_refit')
    if not ((rack is not None and rack.get('pegs')) or (ctx.facts.get('rack') or {}).get('pegs')):
        ctx.facts['_fit_relax'] = True
        rack, mugs, tz = sense(ctx, 'survey_relaxed')
        ctx.facts['_fit_relax'] = False
    if not mugs and P(ctx)['empty_relax_score'] is not None:
        ctx.facts['_smin_override'] = float(P(ctx)['empty_relax_score'])
        try:
            rack2, mugs, tz = sense(ctx, 'survey_empty')
        finally:
            ctx.facts.pop('_smin_override', None)
        if rack is None:
            rack = rack2
        ctx.log('empty_relax', n=len(mugs))
    rack, mugs, tz = _f24_ls(ctx, rack, mugs, tz)
    ctx.facts['table_z'] = tz
    if rack is not None and (ctx.facts.get('rack') is None or not ctx.facts['rack'].get('pegs')):
        ctx.facts['rack'] = rack
    if ctx.facts.get('rack') is None:
        return NodeResult(FAIL, 'no_rack', {})
    seen = ctx.facts.get('_hung_pegs', [])
    used = ctx.facts.setdefault('used_pegs', [])
    same = lambda a, b: a[0] == b[0] and abs(a[1] - b[1]) < 0.04
    if P(ctx)['seen_targeted_only']:
        targ = ctx.facts.setdefault('_targeted', [])
        if ctx.facts.get('pending') is not None:
            targ.append(tuple(ctx.facts['pending']['key']))
        fp = [k for k in seen if not any(same(k, t) for t in targ)]
        if fp:
            ctx.log('seen_untargeted', keys=fp)
        seen = [k for k in seen if any(same(k, t) for t in targ)]
    for k in seen:
        if not any(same(k, u) for u in used):
            used.append(tuple(k))
    pend = ctx.facts.pop('pending', None)
    _f24_bk_note(ctx, pend, mugs)
    if pend is not None:
        ok = any(same(pend['key'], k) for k in seen)
        if not ok:
            pf = ctx.facts.setdefault('peg_fail', {})
            pf[str(pend['key'])] = pf.get(str(pend['key']), 0) + 1
        ctx.log('hang_check', ok=ok, seen=seen, peg=pend['key'], dz=pend['dz'])
        if P(ctx)['used_on_done'] and not any(same(pend['key'], u) for u in used):
            used.append(tuple(pend['key']))
    ever = ctx.facts.setdefault('_seen_ever', [])
    for k in seen:
        if not any(same(k, e) for e in ever):
            ever.append(tuple(k))
    if P(ctx)['free_by_count'] and mugs:
        hung_est = max(0, int(P(ctx)['expected_mugs']) - len(mugs))
        unver = sorted([u for u in used if not any(same(u, e) for e in ever)], key=lambda u: -u[1])
        unver = _f24_bk_order(ctx, unver, same)
        freed = []
        while len(used) > hung_est and unver:
            u = unver.pop(0)
            used.remove(u)
            freed.append(u)
        if freed:
            pm = ctx.facts.setdefault('peg_mug', {})
            for u in freed:
                if str(tuple(u)) in pm:
                    ctx.facts.setdefault('mug_fails', []).append(pm.pop(str(tuple(u))))
            ctx.log('pegs_freed', freed=freed, n_table=len(mugs), hung_est=hung_est, mug_fails=ctx.facts.get('mug_fails'))
    for m in mugs:
        for c_, hd_ in ctx.facts.get('hd_fix', []):
            if np.linalg.norm(np.asarray(m['center']) - np.asarray(c_)) < float(P(ctx)['hdl_fix_r']):
                m['handle_dir'], m['handle_src'] = list(hd_), 'wrist_fix'
    _f24_m14_cls(ctx, mugs, P(ctx))
    if P(ctx)['tl']:
        _tl_apply(ctx, mugs, P(ctx))
    ctx.facts['mugs'] = mugs
    pp = P(ctx)
    if mugs and (pp['moved_last'] or pp['api_moved'] or pp['moved_skip_rule']):
        home = ctx.facts.get('_home_locs')
        if home is None:
            home = ctx.facts['_home_locs'] = [list(m['center']) for m in mugs]
        for m in mugs:
            m['moved'] = not any(np.linalg.norm(np.asarray(m['center']) - np.asarray(h)) < float(pp['moved_r']) for h in home)
        if pp['api_moved'] and any(m['moved'] for m in mugs):
            _moved_review(ctx, mugs, pp)
    if not mugs:
        return NodeResult(UNKNOWN, 'no_mugs_on_table', {})
    return NodeResult(PASS, None, dict(n=len(mugs)))


API_MOVED_PROMPT = (
    'The image shows {N} numbered close-up crops (left to right) from a robot head camera that looks down at a cluttered '
    'table from the front at about 60 degrees. Each crop is centred on an object that a depth+segmentation pipeline '
    'thinks is a ceramic mug (it may have fallen off a mug tree). Depth-measured sizes: {SIZES}.\n'
    'For each crop, say what is at the centre:\n'
    '- "upright": a mug standing on its bottom, opening facing up (rim seen as an ellipse, often part of the inside);\n'
    '- "lying": a mug tipped over onto its side or leaning at a clear angle (opening faces sideways);\n'
    '- "upside_down": a mug standing on its rim, closed bottom up;\n'
    '- "not_mug": the centre object is not a mug (another table item, the tree base, empty table);\n'
    '- "unsure": cannot tell.\n'
    'Judge by shape and where the opening points, not by colour (the lighting may be coloured). Give "confidence": '
    '"high" only if you are sure.\n'
    'Return JSON: {"mugs": [{"id": <crop number>, "pose": "upright" | "lying" | "upside_down" | "not_mug" | "unsure", '
    '"confidence": "high" | "low"}]}')


def _moved_bad(m):
    return m.get('pose_cls') in ('lying', 'upside_down', 'not_mug')


def _moved_review(ctx, mugs, p):
    cache = ctx.facts.setdefault('_api_mv', [])
    todo = []
    for m in mugs:
        if not m.get('moved'):
            continue
        c = np.asarray(m['center'], float)
        hit = next((e for e in cache if np.linalg.norm(np.asarray(e['c']) - c) < float(p['api_moved_cache_r'])), None)
        if hit is not None:
            m['pose_cls'] = hit['pose']
        else:
            todo.append((m, c))
    if not todo or _LAST.get('frame') is None:
        return
    f, K, T, tz, cam = _LAST['frame']
    rec = dict(n=len(todo), frame=f['frame'])
    n = ctx.facts.get('_api_mv_calls', 0)
    if n >= int(p['api_moved_max_calls']):
        rec['skip'] = 'max_calls'
        ctx.log('api_moved', **rec)
        return
    try:
        from PIL import Image, ImageDraw
        try:
            from PIL import ImageFont
            font = ImageFont.load_default(size=18)
        except Exception:
            font = None
        src = Image.fromarray(np.asarray(f['rgb'])[..., :3].astype(np.uint8))
        S = 320
        img = Image.new('RGB', (S * len(todo), S + 30), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        sizes = []
        for i, (m, c) in enumerate(todo):
            u = pc._project(np.array([[c[0], c[1], tz + 0.5 * float(m['height'])]]), K, T)[0]
            r_px = 70
            tile = src.crop((int(u[0]) - r_px, int(u[1]) - r_px, int(u[0]) + r_px, int(u[1]) + r_px)).resize((S, S))
            img.paste(tile, (i * S, 30))
            dr.text((i * S + 6, 4), f'{i + 1}', fill=(255, 0, 0), font=font)
            sizes.append(f'object {i + 1}: height above table {100 * float(m["height"]):.1f} cm, width {100 * float(m["footprint"]):.1f} cm')
        prompt = API_MOVED_PROMPT.replace('{N}', str(len(todo))).replace('{SIZES}', '; '.join(sizes))
        path = f['directory'] / f'api_moved_{n}.png'
        img.save(path)
        ctx.facts['_api_mv_calls'] = n + 1
        t0 = time.monotonic()
        ans = ctx.agent.ask('hang_moved_pose', prompt, images=[str(path)], schema={'type': 'object', 'required': ['mugs']})
        rec.update(dt=round(time.monotonic() - t0, 1), ans=ans.get('mugs'))
        got = {int(a.get('id', -1)): a for a in (ans.get('mugs') or []) if isinstance(a, dict)}
        for i, (m, c) in enumerate(todo):
            a = got.get(i + 1)
            pose = str(a.get('pose', '')).strip().lower() if a else ''
            if pose not in ('upright', 'lying', 'upside_down', 'not_mug', 'unsure'):
                continue
            if pose in ('lying', 'upside_down', 'not_mug') and str(a.get('confidence', 'high')).lower() != 'high':
                pose = 'unsure'
            m['pose_cls'] = pose
            cache.append(dict(c=c.tolist(), pose=pose))
        rec['labels'] = [[np.round(m['center'], 3).tolist(), m.get('pose_cls')] for m, _ in todo]
    except Exception as exc:
        rec['fail'] = f'{type(exc).__name__}: {exc}'[:160]
    ctx.log('api_moved', **rec)


def _pegs(ctx):
    """Usable branches (along the tree x axis), low level first; drop used ones."""
    rack = ctx.facts['rack']
    used = ctx.facts.setdefault('used_pegs', [])
    out = []
    for pg in rack['pegs']:
        key = (pg['side'], round(pg['z_mid'], 2))
        if any(k[0] == key[0] and abs(k[1] - key[1]) < 0.04 for k in used):
            continue
        out.append(dict(pg, key=key))
    out.sort(key=lambda g: g['z_mid'])
    return out


def _handle_dir(mug):
    if mug.get('handle_dir'):
        return np.asarray(mug['handle_dir'], float)
    return np.array([0.0, 1.0])


def _slot(mug, p, tz):
    """Handle opening centre (xy along the handle direction, z) in the table pose."""
    h = _handle_dir(mug)
    r = mug['radius']
    reach = mug.get('handle_out') or (r + 0.025)
    reach = float(np.clip(reach, r + p['reach_clip'][0], r + p['reach_clip'][1]))
    rho = r + float(p['slot_frac']) * (reach - r) + float(p['slot_off'])
    z = tz + float(p['slot_z_frac']) * mug['height']
    mc = (mug.get('mtype') or {}).get('cls')
    if p['mug_type'] and mc is not None:
        if p['mug_type'] == 'abs' and mc in p['mt_hb']:
            z = tz + float(p['mt_hb'][mc])
        elif p['mug_type'] == 'frac' and mc in p['mt_fr']:
            z = tz + float(p['mt_fr'][mc]) * mug['height']
    if p['m11_dz'] and mug.get('m11_img'):
        z += float(p['m11_dz'])
    if p.get('slot_top_d') is not None:
        z = mug['top_z'] - float(p['slot_top_d'])
    c = np.asarray(mug['center'])
    return np.array([c[0] + rho * h[0], c[1] + rho * h[1], z]), h


def _poses(ctx, mug, peg, arm, lean, sign, gside, s_ins, p, gang=180.0, dz=0.0):
    """Handle-up insertion. Grip the rim at 90 deg from the handle (gside=+1: counter-clockwise), from above,
    closing axis radial. Target mug frame: handle axis up, mug y axis along the branch so that the gripped side
    faces outward along the branch; the mug opening then faces the robot side or away from it (IK decides)."""
    tz = ctx.facts['table_z']
    rack = ctx.facts['rack']
    slot0, h = _slot(mug, p, tz)
    up = np.array([0.0, 0.0, 1.0])
    x0 = np.array([h[0], h[1], 0.0])
    y0 = np.cross(up, x0)
    R0 = np.column_stack((x0, y0, up))
    ca, sa = math.cos(math.radians(gang)), math.sin(math.radians(gang))
    g = np.array([ca * h[0] - sa * h[1], sa * h[0] + ca * h[1]])
    c = np.asarray(mug['center'])
    rho = mug['radius'] - p['rim_inset']
    gdep = float(np.clip(p['grasp_depth_frac'] * mug['height'], p['grasp_depth'], p['grasp_depth_max']))
    gz = max(mug['top_z'] - gdep, tz + p['tcp_min_above_table'])
    G = np.array([c[0] + rho * g[0], c[1] + rho * g[1], gz])
    Rg = _frame(g, lean, sign)
    pu = np.asarray(peg['u'], float)
    u3 = np.array([pu[0], pu[1], 0.0])
    yf = gside * u3
    Rf = np.column_stack((up, yf, np.cross(up, yf)))
    Rot = Rf @ R0.T
    if peg.get('side') in (2, 3) and p['m14_tilt']:
        th = math.radians(float(p['m14_tilt']))
        k_ = yf / np.linalg.norm(yf)
        Kx = np.array([[0, -k_[2], k_[1]], [k_[2], 0, -k_[0]], [-k_[1], k_[0], 0]])
        Rot = (np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx) @ Rot
    q_off, f25_deg = np.zeros(3), 0.0
    if p.get('f25_tilt_mm') and not peg.get('f25_nt') and _f25.tilt_on(ctx, peg, p):
        rho_s = float(np.linalg.norm(slot0[:2] - c[:2]))
        f25_deg = _f25.tilt_deg(rho_s, p, 0.5 if peg.get('f25_hf') else 1.0)
        th = -gside * math.radians(f25_deg)
        k_ = np.cross(up, yf)
        k_ = k_ / np.linalg.norm(k_)
        Kx = np.array([[0, -k_[2], k_[1]], [k_[2], 0, -k_[0]], [-k_[1], k_[0], 0]])
        Rd = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx
        Rot = Rd @ Rot
        q_off = rho_s * (Rd @ up - up)
    Rt = Rot @ Rg
    rel = Rot @ (G - slot0)
    pole = np.asarray(rack['pole'], float)

    def at(s, dz=0.0):
        q = np.array([pole[0] + s * pu[0], pole[1] + s * pu[1], peg['z0'] + peg['slope'] * s + dz])
        return _T(Rt, q + q_off + rel)

    s_tip = float(peg['tip_r'])
    ins = at(s_ins, dz)
    settle = at(s_ins, dz - p['settle_dz'])
    pre_out = float(p['pre_out'])
    if p['pre_out_body'] is not None:
        pre_out = max(pre_out, float(mug['radius']) + float(p['pre_out_body']))
    prein = at(s_tip + pre_out, dz)
    above = at(s_tip + pre_out, p['pre_up'])
    lift_z = max(gz + p['approach_up'], tz + p['travel_clear'] + (gz - tz))
    if p['lift_up'] is not None:
        lift_z = gz + float(p['lift_up'])
    turn_z = max(lift_z, above[2, 3])
    mid = (1 - p['turn_frac']) * G[:2] + p['turn_frac'] * above[:2, 3]
    a_t = Rt[:, 0]
    back = settle[:3, 3] - a_t * p['retreat_back_d']
    poses = dict(pre=_T(Rg, G + [0, 0, p['pre_height']]), grasp=_T(Rg, G), lift=_T(Rg, [G[0], G[1], lift_z]),
                 turn=_T(Rt, [mid[0], mid[1], turn_z]), above=above, prein=prein, insert=ins, settle=settle,
                 back=_T(Rt, back), retreat=_T(Rt, back + [0, 0, p['retreat_up']]))
    geo = dict(slot0=slot0.round(4).tolist(), approach=a_t.round(3).tolist(), s_ins=round(s_ins, 4),
               zf=np.cross(up, yf).round(5).tolist(), grip_out=round(float(rel @ u3), 4), rel=rel.round(5).tolist(),
               hole_hand=(Rt.T @ (-rel)).round(5).tolist())
    if p.get('f25_tilt_mm'):
        geo['f25_tilt'] = f25_deg
    return poses, geo


def _poses_up(ctx, mug, peg, arm, pitch, sign, gyaw, s_ins, p, dz=0.0):
    """Upright route: body grasp across the mug with the hand pointing at the handle (rotated gyaw), pitch below
    horizontal; the mug is only yawed so the handle points away from the robot perpendicular to the branch, the
    branch through the handle opening at up_hfrac of the height above the base."""
    tz = ctx.facts['table_z']
    rack = ctx.facts['rack']
    slot0, h = _slot(mug, p, tz)
    slot0 = np.array([slot0[0], slot0[1], tz + float(p['up_hfrac']) * mug['height']])
    zz = np.array([0.0, 0.0, 1.0])
    ah = _Rz(math.radians(gyaw)) @ np.array([h[0], h[1], 0.0])
    t = math.radians(pitch)
    x = math.cos(t) * ah - math.sin(t) * zz
    y = sign * np.cross(zz, ah)
    Rg = np.column_stack((x, y, np.cross(x, y)))
    c = np.asarray(mug['center'])
    gz = mug['top_z'] - float(p['up_below_rim']) if pitch >= 15 else tz + float(p['up_grasp_h'])
    gz = max(min(gz, mug['top_z'] - 0.01), tz + p['tcp_min_above_table'])
    G = np.array([c[0], c[1], gz])
    pu = np.asarray(peg['u'], float)
    u3 = np.array([pu[0], pu[1], 0.0])
    tdir = np.array([-pu[1], pu[0], 0.0])
    if tdir[1] < 0:
        tdir = -tdir
    Rot = _Rz(math.atan2(tdir[1], tdir[0]) - math.atan2(h[1], h[0]))
    Rt = Rot @ Rg
    rel = Rot @ (G - slot0)
    pole = np.asarray(rack['pole'], float)

    def at(s, dz=0.0):
        q = np.array([pole[0] + s * pu[0], pole[1] + s * pu[1], peg['z0'] + peg['slope'] * s + dz])
        return _T(Rt, q + rel)

    s_tip = float(peg['tip_r'])
    ins = at(s_ins, dz)
    settle = at(s_ins, dz - float(p['up_settle_dz']))
    prein = at(s_tip + p['up_pre_out'], dz)
    above = at(s_tip + p['up_pre_out'], p['pre_up'])
    lift_z = max(gz + p['approach_up'], tz + p['travel_clear'] + (gz - tz))
    turn_z = max(lift_z, above[2, 3])
    mid = (1 - p['turn_frac']) * G[:2] + p['turn_frac'] * above[:2, 3]
    at_h = Rot @ ah
    back = settle[:3, 3] - at_h * float(p['up_back']) + zz * float(p['up_back_up'])
    ret = back + u3 * float(p['up_ret_out']) + zz * float(p['up_ret_up'])
    mode = p['up_pre_pitched'] if pitch >= 15 else p['up_pre_level']
    if mode == 'axis':
        pre = _T(Rg, G - x * float(p['up_pre_back']))
    elif mode == 'above':
        pre = _T(Rg, [G[0], G[1], max(mug['top_z'] + float(p['up_pre_above']), gz + 0.06)])
    else:
        pre = _T(Rg, G - ah * float(p['up_pre_back']))
    poses = dict(pre=pre, grasp=_T(Rg, G), lift=_T(Rg, [G[0], G[1], lift_z]),
                 turn=_T(Rt, [mid[0], mid[1], turn_z]), above=above, prein=prein, insert=ins, settle=settle,
                 back=_T(Rt, back), retreat=_T(Rt, ret))
    return poses, dict(slot0=slot0.round(4).tolist(), approach=Rt[:, 0].round(3).tolist(), s_ins=round(s_ins, 4),
                       zf=tdir.round(5).tolist(), grip_out=round(float(rel @ u3), 4), rel=rel.round(5).tolist(),
                       up=pitch)


def _up_pitch(ctx, m, pg, p):
    """Pitch of the upright route for mug m on branch pg, or None when the route is off for it."""
    if not p['up_levels'] or m['radius'] > float(p['up_max_r']) or pg.get('side') in (2, 3):
        return None
    top = pg['z_mid'] > min(g['z_mid'] for g in ctx.facts['rack']['pegs']) + 0.05
    if p['up_levels'] == 'top' and not top:
        return None
    return float(p['up_pitch_top'] if top else p['up_pitch_low'])


def _jstop_why(io, a, poses, stops):
    q = io.joints(a)
    for k in ('pre', 'grasp', 'lift', 'turn', 'above', 'prein', 'insert', 'back', 'retreat'):
        try:
            q = _solve_from(io, a, poses[k], q)
        except IKFailure:
            return 'jik_' + k
        for j, (lo, hi) in zip((3, 4), stops):
            if not lo <= float(q[j]) <= hi:
                return 'jstop_' + k
    return None


def _up_option(ctx, m, pg, a, p, pitch, dz, deadline, stats):
    io = ctx.skills.io
    s_ins = float(max(pg['tip_r'] - p['up_tip_in'], p['insert_s'][0]))
    for gyaw in p['up_gyaws']:
        for sign in (1, -1):
            if time.monotonic() > deadline:
                stats['deadline'] = stats.get('deadline', 0) + 1
                return None
            stats['up_tried'] = stats.get('up_tried', 0) + 1
            poses, geo = _poses_up(ctx, m, pg, a, pitch, sign, gyaw, s_ins, p, dz)
            why = None
            if poses['insert'][1, 0] < 0.3:
                why = 'app_y'
            elif poses['insert'][2, 3] < ctx.facts['table_z'] + p['hand_min_z']:
                why = 'low'
            if why is None and a in p['turn_joint_arms']:
                try:
                    ql = _solve_from(io, a, poses['lift'], io.joints(a))
                    qt = _solve_from(io, a, poses['turn'], ql)
                    if float(np.max(np.abs(qt - ql))) > float(p['turn_max_dq']):
                        why = 'turn_dq'
                except IKFailure:
                    why = 'turn_ik'
            if why is None:
                for k in ('grasp', 'pre', 'lift', 'turn', 'above', 'prein', 'insert', 'back', 'retreat'):
                    if not _ik_ok(io, a, poses[k]):
                        why = 'ik_' + k
                        break
            if why is None and not all(_ik_ok(io, a, T) for T in _interp(poses['lift'], poses['turn'], 3)):
                why = 'ik_turnpath'
            if why is None and p['up_jstop']:
                why = _jstop_why(io, a, poses, p['up_jstop'])
            if why is not None:
                stats['up_' + why] = stats.get('up_' + why, 0) + 1
                continue
            return dict(mug=m, peg=pg, arm=a, lean=0, sign=sign, gside=0, s_ins=s_ins, gang=gyaw, dz=dz, up=pitch), geo
    return None


def _s_ins(mug, peg, p):
    s = float(max(peg['tip_r'] - p['tip_in'], p['insert_s'][0]))
    if p['s_body'] is not None:
        pr = float(np.clip(p['_pole_r'] if p.get('_pole_r') is not None else 0.012, 0.010, 0.016))
        s = max(s, min(pr + mug['radius'] + float(p['s_body']), float(peg['tip_r']) - float(p['s_body_tip'])))
    return s


def _interp(A, B, n):
    from scipy.spatial.transform import Rotation, Slerp
    sl = Slerp([0, 1], Rotation.from_matrix(np.stack([A[:3, :3], B[:3, :3]])))
    return [_T(sl([t]).as_matrix()[0], A[:3, 3] + t * (B[:3, 3] - A[:3, 3])) for t in np.linspace(0, 1, n + 2)[1:-1]]


def _hang_option(ctx, m, pg, a, p, gangs, leans, signs, dz, deadline, stats):
    pitch = _up_pitch(ctx, m, pg, p)
    if pitch is not None and p['up_first']:
        got = _up_option(ctx, m, pg, a, p, pitch, dz, deadline, stats)
        if got is not None:
            return got
    got = _demo_option(ctx, m, pg, a, p, gangs, leans, signs, dz, deadline, stats)
    if got is None and pitch is not None and not p['up_first']:
        got = _up_option(ctx, m, pg, a, p, pitch, dz, deadline, stats)
    return got


def _demo_option(ctx, m, pg, a, p, gangs, leans, signs, dz, deadline, stats):
    io = ctx.skills.io
    s_ins = _s_ins(m, pg, p)
    if pg.get('f25_nt') or pg.get('f25_hf'):
        pg = {k: v for k, v in pg.items() if k not in ('f25_nt', 'f25_hf')}
    pgvs = (pg,)
    if p.get('f25_tilt_mm') and p.get('f25_tilt_fb') and _f25.tilt_on(ctx, pg, p):
        pgvs = (pg, dict(pg, f25_hf=True), dict(pg, f25_nt=True)) if p.get('f25_tilt_half') else (pg, dict(pg, f25_nt=True))
    for gang, gside in [(ga, gs) for ga in gangs for gs in (1, -1)]:
        for lean in leans:
            for sign in signs:
                if time.monotonic() > deadline:
                    stats['deadline'] = stats.get('deadline', 0) + 1
                    return None
                if (float(gang), gside, lean, sign) in (p.get('_grip_skip') or ()):
                    stats['ban_grip'] = stats.get('ban_grip', 0) + 1
                    continue
                stats['tried'] = stats.get('tried', 0) + 1
                for pgv in pgvs:
                    poses, geo = _poses(ctx, m, pgv, a, lean, sign, gside, s_ins, p, gang, dz)
                    why = None
                    if poses['turn'][:3, 0] @ np.array([0, 0, 1.0]) > 0.5:
                        why = 'turn_up'
                    elif pg['side'] in (2, 3) and not p['mid_base'] and poses['insert'][:2, 0] @ np.asarray(pg['xr'], float) < p['m14_app']:
                        why = 'app_mid'
                    elif pg['side'] not in (2, 3) and poses['insert'][1, 0] < p['app_min_y']:
                        why = 'app_y'
                    elif geo['grip_out'] <= 0.0:
                        why = 'grip_out'
                    elif poses['insert'][2, 3] < ctx.facts['table_z'] + p['hand_min_z']:
                        why = 'low'
                    if why is None and pg['side'] in (2, 3) and _f24_m14_on(p) and p['f24_m14_win']:
                        why = _f24_m14_win(ctx, m, pg, gang, p, lean)
                    if why is None and a in p['turn_joint_arms']:
                        try:
                            ql = _solve_from(io, a, poses['lift'], io.joints(a))
                            qt = _solve_from(io, a, poses['turn'], ql)
                            if float(np.max(np.abs(qt - ql))) > float(p['turn_max_dq']):
                                why = 'turn_dq'
                        except IKFailure:
                            why = 'turn_ik'
                    if why is None:
                        for k in ('grasp', 'pre', 'lift', 'turn', 'above', 'prein', 'insert', 'back'):
                            if not _ik_ok(io, a, poses[k]):
                                why = 'ik_' + k
                                break
                    if why is None and not all(_ik_ok(io, a, T) for T in _interp(poses['lift'], poses['turn'], 3)):
                        why = 'ik_turnpath'
                    f24_js = bool(_f24_m14_on(p) and p['f24_m14_jstop'] and pg['side'] in (2, 3))
                    if why is None and (p['demo_jstop'] or f24_js):
                        js = _jstop_why(io, a, poses, p['up_jstop'] or [[-2.218, 1.78], [-1.55, 1.55]])
                        if js is not None:
                            if p['demo_jstop'] == 'log' and not f24_js:
                                geo = dict(geo, jstop=js)
                            else:
                                why = js
                    if why is not None:
                        stats[why] = stats.get(why, 0) + 1
                        continue
                    if len(pgvs) > 1:
                        k25 = 'f25_fb' if pgv.get('f25_nt') else 'f25_h' if pgv.get('f25_hf') else 'f25_t'
                        stats[k25] = stats.get(k25, 0) + 1
                    return dict(mug=m, peg=pgv, arm=a, lean=lean, sign=sign, gside=gside, s_ins=s_ins, gang=gang, dz=dz), geo
    return None


def _pinch_ok(m, p):
    return bool(p['pinch']) and float(m['radius']) >= float(p['pinch_min_r']) and not (p['pinch_skip_m14'] and p['m14_mid'] and _is_m14(m, p))


def _pinch_poses(ctx, mug, peg, sign, vdir, p, dz=0.0):
    """RND2 H1 wall pinch. Target mug frame: upright, turned so the handle points along v (horizontal, across the
    branch; vdir=+1: away from the robot), tilted pinch_tilt about the branch axis (top toward -v); the pinch point
    (pinch_rho from the centre, 90 deg from the handle) ends on the outward (+u) side. The handle opening (_slot) slides
    along the branch line."""
    tz = ctx.facts['table_z']
    rack = ctx.facts['rack']
    slot0, h = _slot(mug, p, tz)
    up = np.array([0.0, 0.0, 1.0])
    pu = np.asarray(peg['u'], float)
    u3 = np.array([pu[0], pu[1], 0.0])
    v = np.cross(up, u3)
    if v[1] < 0:
        v = -v
    v = vdir * v
    phi = math.atan2(v[1], v[0]) - math.atan2(h[1], h[0])
    Rz = _Rz(phi)
    n0 = Rz.T @ u3
    th = math.radians(float(p['pinch_tilt']))
    k_ = np.cross(v, up)
    Kx = np.array([[0, -k_[2], k_[1]], [k_[2], 0, -k_[0]], [-k_[1], k_[0], 0]])
    Rot = (np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx) @ Rz
    c = np.asarray(mug['center'])
    gz = max(mug['top_z'] - float(p['pinch_depth']), tz + p['tcp_min_above_table'])
    G = np.array([c[0] + float(p['pinch_rho']) * n0[0], c[1] + float(p['pinch_rho']) * n0[1], gz])
    Rg = _frame(n0[:2], 0.0, sign)
    Rt = Rot @ Rg
    rel = Rot @ (G - slot0)
    pole = np.asarray(rack['pole'], float)

    def at(s, ddz=0.0):
        q = np.array([pole[0] + s * pu[0], pole[1] + s * pu[1], peg['z0'] + peg['slope'] * s + dz + float(p['pinch_dz']) + ddz])
        return _T(Rt, q + rel)

    s_tip = float(peg['tip_r'])
    s_ins = s_tip - float(p['pinch_in'])
    ins = at(s_ins)
    prein = at(s_tip + float(p['pinch_out']))
    above = at(s_tip + float(p['pinch_out']), p['pre_up'])
    lift_z = max(gz + p['approach_up'], tz + p['travel_clear'] + (gz - tz))
    if p['pinch_lift'] is not None:
        lift_z = gz + float(p['pinch_lift'])
    turn_z = max(lift_z, above[2, 3])
    mid = (1 - p['turn_frac']) * G[:2] + p['turn_frac'] * above[:2, 3]
    a_t = Rt[:, 0]
    back = ins[:3, 3] - a_t * float(p['pinch_up'])
    r0, r1, r2 = (float(x) for x in p['pinch_ret'])
    ret = back + r0 * u3 - r1 * v + np.array([0.0, 0.0, r2])
    poses = dict(pre=_T(Rg, G + [0, 0, p['pre_height']]), grasp=_T(Rg, G), lift=_T(Rg, [G[0], G[1], lift_z]),
                 turn=_T(Rt, [mid[0], mid[1], turn_z]), above=above, prein=prein, insert=ins, settle=ins.copy(),
                 back=_T(Rt, back), retreat=_T(Rt, ret))
    return poses, dict(slot0=slot0.round(4).tolist(), approach=a_t.round(3).tolist(), s_ins=round(s_ins, 4),
                       zf=v.round(5).tolist(), grip_out=round(float(rel @ u3), 4), rel=rel.round(5).tolist(),
                       pinch=True, vdir=vdir, phi_deg=round(math.degrees((phi + math.pi) % (2 * math.pi) - math.pi), 1))


def _pinch_option(ctx, m, pg, a, p, dz, deadline, stats):
    """First IK-feasible (handle side, finger sign) wall pinch of mug m onto branch pg with arm a, or None."""
    io = ctx.skills.io
    for vdir in p['pinch_vdirs']:
        for sign in (1, -1):
            if time.monotonic() > deadline:
                stats['deadline'] = stats.get('deadline', 0) + 1
                return None
            stats['pinch_tried'] = stats.get('pinch_tried', 0) + 1
            poses, geo = _pinch_poses(ctx, m, pg, sign, vdir, p, dz)
            why = None
            if poses['insert'][2, 3] < ctx.facts['table_z'] + p['hand_min_z']:
                why = 'low'
            if why is None:
                try:
                    ql = _solve_from(io, a, poses['lift'], io.joints(a))
                    qt = _solve_from(io, a, poses['turn'], ql)
                    if float(np.max(np.abs(qt - ql))) > float(p['turn_max_dq']):
                        why = 'turn_dq'
                except IKFailure:
                    why = 'turn_ik'
            if why is None:
                for k in ('grasp', 'pre', 'lift', 'turn', 'above', 'prein', 'insert', 'back', 'retreat'):
                    if not _ik_ok(io, a, poses[k]):
                        why = 'ik_' + k
                        break
            if why is None and not all(_ik_ok(io, a, T) for T in _interp(poses['lift'], poses['turn'], 3)):
                why = 'ik_turnpath'
            if why is not None:
                stats['pinch_' + why] = stats.get('pinch_' + why, 0) + 1
                continue
            return dict(mug=m, peg=pg, arm=a, lean=0, sign=sign, gside=0, s_ins=geo['s_ins'], gang=0.0, dz=dz,
                        pinch=True, vdir=vdir), geo
    return None


def _occ(ctx):
    zall = min(g['z_mid'] for g in ctx.facts['rack']['pegs'])
    return {(int(u[0]), float(u[1]) > zall + 0.05) for u in ctx.facts.get('used_pegs', [])}, zall


def _tovl(ctx, pg):
    occ, zall = _occ(ctx)
    return pg['z_mid'] > zall + 0.05 and (int(pg['side']), False) in occ


def _left_top(ctx, pg):
    zall = min(g['z_mid'] for g in ctx.facts['rack']['pegs'])
    return pg['side'] not in (2, 3) and float(pg['u'][0]) < 0 and pg['z_mid'] > zall + 0.05


def _under(ctx, pg):
    occ, zall = _occ(ctx)
    return pg['z_mid'] <= zall + 0.05 and (int(pg['side']), True) in occ


def _look(ctx, mugs, pegs):
    """Per branch: fewest top-over-hung-low hangs this choice forces on the remaining mugs (incl. itself)."""
    import itertools
    occ, zall = _occ(ctx)
    free = [(int(g['side']), g['z_mid'] > zall + 0.05) for g in pegs]
    def cost(g, o):
        return int(g[1] and (g[0], False) in o)
    out = {}
    for g0, pg in zip(free, pegs):
        rest = [g for g in free if g != g0]
        r = max(0, min(len(mugs) - 1, len(rest)))
        best = 99
        for seq in itertools.permutations(rest, r):
            o, c = set(occ) | {g0}, cost(g0, occ)
            for g in seq:
                c += cost(g, o)
                o.add(g)
            best = min(best, c)
        out[pg['key']] = best if best < 99 else cost(g0, occ)
    return out


def _is_m14(m, p):
    """RND1: random mug instance 14 (wide and short). Its handle frame makes the native axis checks pass only when it
    hangs on the mid (rack -y) branch with the opening toward rack -x."""
    if p['f24_m14'] and p['f24_m14_keep']:
        if m.get('f24_is14') is not None:
            return bool(m['f24_is14'])
        if float(m['radius']) > float(p['f24_m14_rmax']):
            return False
    if p['m14_sam'] and m.get('m14_img') is not None:
        return bool(m['m14_img'])
    r = float(m['radius'])
    if _f24_m14_byh(m, p):
        return True
    return r >= float(p['m14_r']) and float(m['height']) / r <= float(p['m14_ratio'])


def _f24_m14_byh(m, p):
    r, h = float(m['radius']), float(m['height'])
    return bool(p['f24_m14'] and float(p['f24_m14_hmax']) > 0 and float(p['m14_r']) <= r <= float(p['f24_m14_rmax'])
                and h <= float(p['f24_m14_hmax']) and h / r > float(p['m14_ratio']))


def _mid_peg(ctx, p):
    """RND1: the mid-level branch along rack -y (between the two fitted x levels), synthesized from the fit."""
    rack = ctx.facts['rack']
    pegs = rack.get('pegs') or []
    zs = sorted({round(g['z0'], 4) for g in pegs})
    if (len(zs) < 2 and not (zs and _f24_m14_on(p) and p['f24_m14_peg'])) or rack.get('yaw') is None:
        return []
    lo = [g for g in pegs if abs(g['z0'] - zs[0]) < 1e-3]
    hi = [g for g in pegs if abs(g['z0'] - zs[-1]) < 1e-3]
    psi = float(rack['yaw'])
    if math.cos(psi) < 0:
        psi += math.pi
    z0 = lo[0]['z0'] + float(p['m14_zfrac']) * (hi[0]['z0'] - lo[0]['z0'])
    z0 = _f24_m14_z0(ctx, rack, pegs, lo, hi, z0, p)
    slope = 0.5 * (lo[0]['slope'] + hi[0]['slope'])
    tip = float(np.mean([g['tip_r'] for g in lo + hi]))
    zm = round(z0 + slope * 0.055, 4)
    used = ctx.facts.get('used_pegs', [])
    out = []
    for side, sg in ((2, 1.0), (3, -1.0))[:2 if p['m14_both'] else 1]:
        if not any(k[0] == side for k in used):
            out.append(dict(side=side, u=[round(sg * math.sin(psi), 6), round(-sg * math.cos(psi), 6)], slope=slope, z0=z0,
                            tip_r=tip, z_mid=zm, src='mid_synth', xr=[math.cos(psi), math.sin(psi)], key=(side, round(zm, 2))))
    return out


def _rows(ctx, mugs, pegs, p):
    io = ctx.skills.io
    abase = {a: io.base_transform(a)[:3, 3][:2] for a in io.arms}
    pole = np.asarray(ctx.facts['rack']['pole'])
    zlow = min(g['z_mid'] for g in pegs)
    rows = []
    for m_i, m in enumerate(mugs):
        for pg in pegs:
            tip = pole + np.asarray(pg['u']) * 0.08
            if p['m14_mid'] and not p['mid_base'] and (pg['side'] in (2, 3)) != _is_m14(m, p):
                continue
            for a in io.arms:
                cross = bool(p['near_side']) and (pg['u'][0] > 0) != (abase[a][0] > 0)
                if p['lt_right'] and _left_top(ctx, pg):
                    cross = abase[a][0] < 0
                if pg['side'] in (2, 3):
                    cross = False if p['mid_base'] else bool(abase[a][0] > 0)
                cost = np.linalg.norm(abase[a] - np.asarray(m['center'])) + np.linalg.norm(abase[a] - tip)
                rows.append((cross, pg['z_mid'] > zlow + 0.05, cost, m_i, pg['key'], a))
    last = [list(k) for k in (p['peg_last'] or [])]
    rank = {pg['key']: [int(pg['side']), int(pg['z_mid'] > zlow + 0.05)] in last for pg in pegs}
    nf = [sum(abs(m['radius'] - f[0]) < 0.006 and abs(m['height'] - f[1]) < 0.012 for f in ctx.facts.get('mug_fails', []))
          if p['mug_memory'] else 0 for m in mugs]
    if p['occ_look']:
        lk = _look(ctx, mugs, pegs)
        rows.sort(key=lambda r: (lk[r[4]], nf[r[3]], r[0], r[1], rank[r[4]], r[2]))
        return rows
    if not (p['occ_order'] or p['occ_size']):
        rows.sort(key=lambda r: (nf[r[3]], r[0], r[1], rank[r[4]], r[2]))
        return rows
    zall = min(g['z_mid'] for g in ctx.facts['rack']['pegs'])
    occ = {(int(u[0]), float(u[1]) > zall + 0.05) for u in ctx.facts.get('used_pegs', [])}
    pk = {pg['key']: (int(pg['side']), pg['z_mid'] > zall + 0.05) for pg in pegs}
    under = {k: (not v[1]) and (v[0], True) in occ for k, v in pk.items()}
    over = {k: v[1] and (v[0], False) in occ for k, v in pk.items()}
    ext = [m['radius'] + float(np.clip(m.get('handle_out') or (m['radius'] + 0.025), m['radius'] + 0.012, m['radius'] + 0.045))
           for m in mugs]
    def sz(r):
        if not (p['occ_size'] and pk[r[4]][1]):
            return 0.0
        return ext[r[3]] if over[r[4]] else -ext[r[3]]
    rows.sort(key=lambda r: (under[r[4]], nf[r[3]], r[0], r[1], bool(p['occ_size']) and over[r[4]], rank[r[4]], sz(r), r[2]))
    return rows


def _mug_type(rgb, mask, m, K, T, tz):
    im = np.asarray(rgb)[..., :3].astype(float)
    H, W = im.shape[:2]
    c, r, h = np.asarray(m['center'], float), float(m['radius']), float(m['height'])
    cam_c = T[:3, 3]
    v = c - cam_c[:2]
    v = v / max(np.linalg.norm(v), 1e-9)
    P_ = []
    for a in np.radians(np.linspace(-60, 60, 9)):
        ca, sa = math.cos(a), math.sin(a)
        d_ = -np.array([ca * v[0] - sa * v[1], sa * v[0] + ca * v[1]])
        for fz in np.linspace(0.25, 0.85, 6):
            P_.append([c[0] + 0.85 * r * d_[0], c[1] + 0.85 * r * d_[1], tz + fz * h])
    uv = np.round(pc._project(np.array(P_), K, T)).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    uv = uv[ok]
    dm = ndimage.binary_dilation(mask, iterations=2)
    inm = dm[uv[:, 1], uv[:, 0]]
    if inm.sum() >= 12:
        uv = uv[inm]
    b = np.median(im[uv[:, 1], uv[:, 0]], axis=0)
    Pi = np.array([[c[0] + dx, c[1] + dy, tz + 0.9 * h] for dx in (-.4 * r, 0, .4 * r) for dy in (-.4 * r, 0, .4 * r)])
    ui = np.round(pc._project(Pi, K, T)).astype(int)
    i_ = np.median(im[np.clip(ui[:, 1], 0, H - 1), np.clip(ui[:, 0], 0, W - 1)], axis=0)
    bR, bG, bB = b
    iR, iG, iB = i_
    cls = None
    if bR > 170 and bG > 140 and bB < 50:
        cls = '5'
    elif bB < 0.5 * bR and bR - bG > 20 and bR < 160 and 50 < iR < 140 and iB < 0.6 * iR:
        s_ = bR + iR
        cls = '7' if s_ >= 210 else ('9' if s_ <= 200 else None)
    elif bR - bG >= 18 and bB - bG >= 10:
        cls = '6'
    elif r >= 0.050 and m.get('method') == 'rim_circle':
        cls = '0'
    elif r < 0.038 and (bR < 40 or iR < 40):
        cls = '2'
    elif 0.037 <= r < 0.050:
        if iR - iB >= 6 and iR > 100:
            cls = '18'
        elif abs(iR - iB) <= 3 and iR > 200 and abs(bR - bB) <= 10:
            cls = '3'
    elif r < 0.034 and bR > 150 and iR > 190 and abs(iR - iB) <= 6:
        cls = '4'
    return dict(cls=cls, body=b.round(0).tolist(), inner=i_.round(0).tolist(), n=int(len(uv)))


def _lying(m, p):
    return m.get('method') == 'bbox' and m['height'] > float(p['lying_h2r']) * 2 * m['radius']


def _plate_ok(ctx, m, pg, p, clear):
    s_ins = _s_ins(m, pg, p)
    reach = float(np.clip(m.get('handle_out') or (m['radius'] + 0.025), m['radius'] + 0.012, m['radius'] + 0.045))
    hang_extent = (m['radius'] + reach if p['extent_from_reach'] else 2 * m['radius'] + p['extent_off']) \
        + p['hang_extent_margin']
    z_peg = pg['z0'] + pg['slope'] * max(s_ins - p['slide_in'], 0.03)
    floor = ctx.facts['rack'].get('plate_top', ctx.facts['table_z'] + 0.02)
    return z_peg - hang_extent >= floor + clear


def _same_peg(k1, k2):
    return k1[0] == k2[0] and abs(float(k1[1]) - float(k2[1])) < 0.04


def _ban(ctx, m, pg, a, p):
    if not p['tc_ban'] or not ctx.facts.get('_ban_on'):
        return None
    grips = set()
    for b in ctx.facts.get('tc_bans', []):
        if np.linalg.norm(np.asarray(m['center'][:2]) - np.asarray(b['c'][:2])) >= float(p['tc_ban_r']) \
                or not _same_peg(pg['key'], b['key']):
            continue
        if p['tc_ban'] == 'peg' or (p['tc_ban'] == 'arm_peg' and a == b['arm']):
            ctx.facts['_ban_hit'] = True
            return 'skip'
        if p['tc_ban'] == 'grip' and a == b['arm']:
            grips.add(tuple(b['grip']))
    if grips:
        ctx.facts['_ban_hit'] = True
    return grips or None


def _failed(ctx, failed, fk, a, m, key, p):
    if failed.get(fk, 0) >= 1:
        return True
    if p['fail_near_r'] is None:
        return False
    return any(f[0] == a and _same_peg(f[2], key) and
               np.linalg.norm(np.asarray(m['center'][:2]) - np.asarray(f[1][:2])) < float(p['fail_near_r'])
               for f in ctx.facts.get('failed_list', []))


def _mark_failed(ctx, mv):
    ctx.facts['failed'][mv['key']] = ctx.facts['failed'].get(mv['key'], 0) + 1
    ctx.facts.setdefault('failed_list', []).append((mv['arm'], list(mv['mug']['center']), tuple(mv['peg']['key'])))


def _gangs(p, a, low=False):
    gl = p['grasp_angles_low_by_arm']
    if low and gl and a in gl:
        return gl[a]
    ga = p['grasp_angles_by_arm']
    return ga[a] if ga and a in ga else p['grasp_angles']


def _low(ctx, pg):
    zall = min(g['z_mid'] for g in ctx.facts['rack']['pegs'])
    return not pg['z_mid'] > zall + 0.05


def plan(ctx):
    p = P(ctx)
    if not p['tc_ban'] or not ctx.facts.get('tc_bans'):
        return _plan(ctx, False)
    ctx.facts['_ban_on'], ctx.facts['_ban_hit'] = True, False
    try:
        res = _plan(ctx, True)
    finally:
        ctx.facts['_ban_on'] = False
    if res.status == FAIL and res.cause == 'banned_only':
        ctx.log('tc_ban_fallback', bans=len(ctx.facts.get('tc_bans', [])))
        return _plan(ctx, False)
    return res


def _plan0(ctx, ban_pass):
    p, io = P(ctx), ctx.skills.io
    ctx.facts['next'] = None
    if ctx.facts.get('attempts', 0) >= p['max_attempts'] or ctx.remaining_actions() < p['min_actions_for_move']:
        return NodeResult(FAIL, 'budget', dict(attempts=ctx.facts.get('attempts', 0), left=ctx.remaining_actions()))
    pegs = _pegs(ctx)
    mugs = ctx.facts['mugs']
    if (p['m14_mid'] or p['mid_base']) and (pegs or (_f24_m14_on(p) and p['f24_m14_peg'])):
        if not pegs:
            ctx.log('f24_m14_peg', act='no_x_branch')
        pegs = pegs + (_mid_peg(ctx, p) or [])
    if not pegs:
        return NodeResult(FAIL, 'no_free_branch', {})
    failed = ctx.facts.setdefault('failed', {})
    deadline = time.monotonic() + p['plan_deadline_s']
    zall = min(g['z_mid'] for g in ctx.facts['rack']['pegs'])
    rows = _rows(ctx, mugs, pegs, p)
    rows = _f24_big(ctx, mugs, rows, p, zall)
    rows = _f24_m14_rows(ctx, mugs, rows, p)
    if ctx.facts.get('_f24_rows') == 'm14' and not rows:
        return NodeResult(FAIL, 'f24_no_m14', {})
    rows = _f24_ls_rows(ctx, mugs, rows, p)
    if ctx.facts.get('_f24_rows') == 'ls' and not rows:
        return NodeResult(FAIL, 'f24_no_ls', {})
    if p['api_moved']:
        rows = [r for r in rows if not _moved_bad(mugs[r[3]])]
    if p['moved_skip_rule']:
        bad_mv = lambda m: m.get('moved') and (m.get('sam_score') is None or float(m['sam_score']) < float(p['moved_sam_min'])
                                                or m.get('method') != 'rim_circle')
        rows = [r for r in rows if not bad_mv(mugs[r[3]])]
    if p['moved_last']:
        rows.sort(key=lambda r: bool(mugs[r[3]].get('moved')))
    if p['plan_skip_lying'] and ctx.facts.get('attempts', 0) >= 1:
        rows = [r for r in rows if not _lying(mugs[r[3]], p)]
    if p['m14_mid'] and p['m14_last'] and any(not _is_m14(m, p) for m in mugs):
        rows.sort(key=lambda r: _is_m14(mugs[r[3]], p))
    bad = ctx.facts.setdefault('bad_locs', [])
    stats = {}
    if p['match']:
        got = _plan_match(ctx, mugs, pegs, rows, p, failed, bad, zall)
        if got is not None:
            return got
    stages = (['strict0'] if p['lean_first'] else []) + ['strict', 'relaxed'] + (['tovl'] if p['tovl_last'] else []) + \
        (['deferred'] if p['defer_lt'] else []) + (['wide'] if p['wide'] else [])
    for stage in stages:
        for cross, _, cost, m_i, key, a in rows:
            m = mugs[m_i]
            if sum(np.linalg.norm(np.asarray(m['center']) - np.asarray(b)) < p['bad_loc_r'] for b in bad) >= p['bad_loc_max']:
                continue
            pg = next(g for g in pegs if g['key'] == key)
            fk = f'{a}:{np.round(m["center"], 2).tolist()}:{key}'
            if _failed(ctx, failed, fk, a, m, key, p):
                continue
            bn = _ban(ctx, m, pg, a, p)
            if bn == 'skip':
                continue
            bn = _f24_m14_bans(ctx, m, pg, a, p, bn)
            if p['defer_lt'] and stage != 'wide' and (stage == 'deferred') != _left_top(ctx, pg):
                continue
            if p['tovl_last'] and stage not in ('wide', 'deferred') and (stage == 'tovl') != _tovl(ctx, pg):
                continue
            strict_ok = _plate_ok(ctx, m, pg, p, p['plate_clear_strict'])
            if stage in ('strict', 'strict0') and not strict_ok:
                continue
            if stage == 'relaxed' and (strict_ok or not _plate_ok(ctx, m, pg, p, p['plate_clear'])):
                continue
            if stage in ('wide', 'tovl', 'deferred') and not _plate_ok(ctx, m, pg, p, p['plate_clear']):
                continue
            k_fail = ctx.facts.get('peg_fail', {}).get(str(pg['key']), 0)
            dz = float(p['insert_dz']) + float(p['retry_dz'][k_fail % len(p['retry_dz'])])
            top = pg['z_mid'] > zall + 0.05
            gangs = p['grasp_angles_wide'] if stage == 'wide' else _gangs(p, a, not top)
            leans = p['leans_wide'] if stage == 'wide' else (p['leans_top'] if top else p['leans'])
            if stage == 'strict0':
                leans = [0]
            signs = (p['signs_top_by_arm'] or {}).get(a) if top else None
            pu = dict(p, pre_up=p['under_pre_up']) if p['under_pre_up'] is not None and _under(ctx, pg) else p
            if bn:
                pu = dict(pu, _grip_skip=bn)
            got = None
            if _pinch_ok(m, p) and pg['side'] not in (2, 3) and p['pinch_first']:
                got = _pinch_option(ctx, m, pg, a, pu, dz, deadline, stats)
            if got is None and not (_pinch_ok(m, p) and p['pinch_only'] and pg['side'] not in (2, 3)):
                got = _hang_option(ctx, m, pg, a, pu, gangs, leans, signs or p['signs_by_arm'].get(a, (1, -1)), dz, deadline, stats)
            if got is None and _pinch_ok(m, p) and pg['side'] not in (2, 3) and not p['pinch_first'] and not stats.get('deadline'):
                got = _pinch_option(ctx, m, pg, a, pu, dz, deadline, stats)
            if stats.get('deadline'):
                if p['deadline_continue']:
                    break
                return NodeResult(FAIL, 'plan_deadline', dict(stats=stats))
            if got is not None:
                nxt, geo = got
                nxt['key'] = fk
                if (p['under_pre_up'] is not None or p['under_slow']) and _under(ctx, pg):
                    nxt['under'] = True
                if p['prestage'] and not nxt.get('pinch') and (nxt['lean'] != 0 or (p['prestage_wide'] and stage == 'wide')):
                    pre = _plan_prestage(ctx, m, mugs, pegs, rows, p, stage)
                    if pre is not None:
                        ctx.facts['next'] = pre
                        return NodeResult(PASS, None, dict(kind='reorient', prestage=True, arm=pre['arm'], mug=m['center'],
                                                           dest=pre['dest'], delta=pre['delta'], lean_was=nxt['lean'],
                                                           stage_was=stage, hang=pre['hang'], stats=stats))
                ctx.facts['next'] = nxt
                return NodeResult(PASS, None, dict(arm=a, mug=m['center'], peg=pg, lean=nxt['lean'], sign=nxt['sign'],
                                                   gside=nxt['gside'], gang=nxt['gang'], dz=dz, stage=stage, stats=stats, **geo))
        if stats.get('deadline'):
            break
    if ban_pass and ctx.facts.get('_ban_hit') and not stats.get('deadline'):
        return NodeResult(FAIL, 'banned_only', dict(stats=stats))
    late = bool(p['nofeas_after_deadline'])
    if p['prestage'] and p['prestage_nofeas'] and (late or not stats.get('deadline')):
        for m_i in dict.fromkeys(r[3] for r in rows):
            if p['prestage_skip_lying'] and _lying(mugs[m_i], p):
                continue
            pre = _plan_prestage(ctx, mugs[m_i], mugs, pegs, rows,
                                 dict(p, _f24_nf_call=True,
                                      prestage_deadline_s=p['prestage_nofeas_deadline_s'] or p['prestage_deadline_s']), 'relaxed')
            if pre is not None:
                ctx.facts['next'] = pre
                return NodeResult(PASS, None, dict(kind='reorient', prestage=True, nofeas=True, arm=pre['arm'],
                                                   mug=mugs[m_i]['center'], dest=pre['dest'], delta=pre['delta'],
                                                   hang=pre['hang'], stats=stats))
    if p['reorient'] and ctx.facts.get('reoriented', 0) < int(p['reorient_max']):
        got = _plan_reorient(ctx, mugs, pegs, rows, p)
        if got is not None:
            ctx.facts['next'] = got
            return NodeResult(PASS, None, dict(kind='reorient', arm=got['arm'], mug=got['mug']['center'], delta=got['delta'],
                                               gdir=got['gdir'], stats=stats))
    if p['hd_probe'] and (late or not stats.get('deadline')):
        got = _plan_hdprobe(ctx, mugs, p)
        if got is not None:
            ctx.facts['next'] = got
            return NodeResult(PASS, None, dict(kind='hdprobe', arm=got['arm'], mug=got['mug']['center'], stats=stats))
    return NodeResult(FAIL, 'no_feasible_hang', dict(stats=stats, restage=ctx.facts.get('restage_stats'),
                                                     prestage=ctx.facts.get('prestage_stats')))


def _max_match(edges, mugs_left, pegs_left):
    """Size of a maximum mug->branch matching over feasible (mug, branch) edges (tiny sets: brute force)."""
    best = 0
    def rec(ms, used, n):
        nonlocal best
        best = max(best, n)
        if not ms or n + len(ms) <= best:
            return
        m, rest = ms[0], ms[1:]
        for k in pegs_left:
            if k not in used and (m, k) in edges:
                rec(rest, used | {k}, n + 1)
        rec(rest, used, n)
    rec(list(mugs_left), frozenset(), 0)
    return best


def _plan_match(ctx, mugs, pegs, rows, p, failed, bad, zall):
    """Matching-aware choice (strict/relaxed stages only): enumerate every feasible (mug, branch, arm), then take the
    first one in the usual greedy order whose branch still leaves a maximum matching for the other mugs. When the
    greedy first choice already does, the result is identical to the greedy plan. None -> fall back to greedy."""
    if len(mugs) < 2 or len(pegs) < 2:
        return None
    deadline = time.monotonic() + float(p['match_deadline_s'])
    feas, edges, st = {}, set(), {}
    for stage in ('strict', 'relaxed'):
        for cross, _, cost, m_i, key, a in rows:
            m = mugs[m_i]
            if (m_i, key, a) in feas:
                continue
            if sum(np.linalg.norm(np.asarray(m['center']) - np.asarray(b)) < p['bad_loc_r'] for b in bad) >= p['bad_loc_max']:
                continue
            pg = next(g for g in pegs if g['key'] == key)
            fk = f'{a}:{np.round(m["center"], 2).tolist()}:{key}'
            if _failed(ctx, failed, fk, a, m, key, p):
                continue
            bn = _ban(ctx, m, pg, a, p)
            if bn == 'skip':
                continue
            bn = _f24_m14_bans(ctx, m, pg, a, p, bn)
            strict_ok = _plate_ok(ctx, m, pg, p, p['plate_clear_strict'])
            if stage == 'strict' and not strict_ok:
                continue
            if stage == 'relaxed' and (strict_ok or not _plate_ok(ctx, m, pg, p, p['plate_clear'])):
                continue
            k_fail = ctx.facts.get('peg_fail', {}).get(str(pg['key']), 0)
            dz = float(p['insert_dz']) + float(p['retry_dz'][k_fail % len(p['retry_dz'])])
            top = pg['z_mid'] > zall + 0.05
            got = _hang_option(ctx, m, pg, a, dict(p, _grip_skip=bn) if bn else p, _gangs(p, a, not top), p['leans_top'] if top else p['leans'],
                               p['signs_by_arm'].get(a, (1, -1)), dz, deadline, st)
            if st.get('deadline'):
                ctx.log('match_deadline', n=len(feas))
                return None
            if got is not None:
                feas[(m_i, key, a)] = (stage, fk, dz, got)
                edges.add((m_i, key))
    if not feas:
        return None
    keys = sorted({k for _, k, _ in feas})
    allm = sorted({m for m, _, _ in feas})
    best = _max_match(edges, allm, keys)
    for stage in ('strict',):
        for cross, _, cost, m_i, key, a in rows:
            v = feas.get((m_i, key, a))
            if v is None or v[0] != stage:
                continue
            rest = _max_match(edges, [m for m in allm if m != m_i], [k for k in keys if k != key])
            if rest + 1 < best:
                continue
            _, fk, dz, (nxt, geo) = v
            nxt['key'] = fk
            ctx.facts['next'] = nxt
            pg = nxt['peg']
            ctx.log('plan_match', n_feas=len(feas), best=best, mug=m_i, peg=key, arm=a)
            return NodeResult(PASS, None, dict(arm=a, mug=mugs[m_i]['center'], peg=pg, lean=nxt['lean'], sign=nxt['sign'],
                                               gside=nxt['gside'], gang=nxt['gang'], dz=dz, stage=stage, stats=st,
                                               match=dict(best=best, n_feas=len(feas)), **geo))
    return None


def _rot_about(T, c, d):
    """Rotate pose T by d rad about the vertical axis through point c (xy)."""
    Rz = _Rz(d)
    out = T.copy()
    out[:3, :3] = Rz @ T[:3, :3]
    q = T[:3, 3] - np.array([c[0], c[1], 0.0])
    out[:3, 3] = Rz @ q + np.array([c[0], c[1], 0.0])
    return out


def _reorient_poses(ctx, m, gdir, sign, d, p, dest=None, lean=0):
    if dest is not None:
        return _restage_poses(ctx, m, gdir, sign, d, p, np.asarray(dest, float), lean)
    tz = ctx.facts['table_z']
    c = np.asarray(m['center'])
    rho = m['radius'] - p['rim_inset']
    gdep = float(np.clip(p['grasp_depth_frac'] * m['height'], p['grasp_depth'], p['grasp_depth_max']))
    gz = max(m['top_z'] - gdep, tz + p['tcp_min_above_table'])
    G = np.array([c[0] + rho * gdir[0], c[1] + rho * gdir[1], gz])
    Rg = _frame(gdir, 0, sign)
    grasp = _T(Rg, G)
    lift = _T(Rg, G + [0, 0, p['reorient_lift']])
    n = max(1, int(math.ceil(abs(math.degrees(d)) / p['reorient_step_deg'])))
    turn = [_rot_about(lift, c, d * k / n) for k in range(1, n + 1)]
    place = turn[-1].copy()
    place[2, 3] = G[2] + 0.004
    up = place.copy()
    up[2, 3] += p['pre_height']
    return dict(pre=_T(Rg, G + [0, 0, p['pre_height']]), grasp=grasp, lift=lift, turn=turn, place=place, up=up)


def _restage_poses(ctx, m, gdir, sign, d, p, dest, lean=0):
    """Carry the mug (top-down rim grasp) to table spot dest while turning it by d about its axis."""
    tz = ctx.facts['table_z']
    c = np.asarray(m['center'], float)
    rho = m['radius'] - p['rim_inset']
    gdep = float(np.clip(p['grasp_depth_frac'] * m['height'], p['grasp_depth'], p['grasp_depth_max']))
    gz = max(m['top_z'] - gdep, tz + p['tcp_min_above_table'])
    G = np.array([c[0] + rho * gdir[0], c[1] + rho * gdir[1], gz])
    Rg = _frame(gdir, lean, sign)
    lift = _T(Rg, G + [0, 0, p['restage_lift']])
    sh = np.array([dest[0] - c[0], dest[1] - c[1], 0.0])
    n = max(1, int(math.ceil(abs(math.degrees(d)) / p['reorient_step_deg'])),
            int(math.ceil(np.linalg.norm(sh) / p['restage_step'])))
    turn = []
    for k in range(1, n + 1):
        T = _rot_about(lift, c, d * k / n)
        T[:3, 3] += sh * k / n
        turn.append(T)
    place = turn[-1].copy()
    place[2, 3] = G[2] + 0.004
    up = place.copy()
    up[2, 3] += p['pre_height']
    return dict(pre=_T(Rg, G + [0, 0, p['pre_height']]), grasp=_T(Rg, G), lift=lift, turn=turn, place=place, up=up)


def _restage_dests(ctx, m, mugs, p):
    """Current spot first, then free reachable table spots away from the rack base and the other mugs."""
    out = []
    if not p['restage']:
        return [None]
    pole = np.asarray(ctx.facts['rack']['pole'], float)
    c = np.asarray(m['center'], float)
    if p['restage_grid']:
        sides = sorted({int(g['side']) for g in _pegs(ctx)})
        goals = [np.array([0.5 * (pole[0] + 0.3 * s), float(p['restage_goal_y'])]) for s in sides]
        for x in np.arange(-0.30, 0.301, 0.075):
            for y in p['restage_grid_y']:
                q = np.array([x, y])
                if np.linalg.norm(q - pole) < p['restage_pole_clear'] or np.linalg.norm(q - c) < 0.05:
                    continue
                if any(np.linalg.norm(q - np.asarray(o['center'])) < m['radius'] + o['radius'] + p['restage_clear'] + 0.03
                       for o in mugs if o is not m):
                    continue
                t = float(np.clip(np.dot(pole - c, q - c) / max(np.dot(q - c, q - c), 1e-9), 0.0, 1.0))
                if np.linalg.norm(c + t * (q - c) - pole) < m['radius'] + p['restage_pole_pass']:
                    continue
                out.append(q.round(3).tolist())
        out.sort(key=lambda q: min(np.linalg.norm(np.asarray(q) - g_) for g_ in goals) if goals else 0.0)
        return out[:int(p['restage_max_dests'])] + [None]
    for xy in p['restage_spots']:
        for sx in ((1, -1) if xy[0] else (1,)):
            q = np.array([sx * xy[0], xy[1]])
            if np.linalg.norm(q - pole) < p['restage_pole_clear'] or np.linalg.norm(q - c) < 0.05:
                continue
            if any(np.linalg.norm(q - np.asarray(o['center'])) < m['radius'] + o['radius'] + p['restage_clear'] + 0.03
                   for o in mugs if o is not m):
                continue
            out.append(q.tolist())
    out.sort(key=lambda q: np.linalg.norm(np.asarray(q) - c))
    return out[:int(p['restage_max_dests'])] + [None]


def _plan_reorient(ctx, mugs, pegs, rows, p):
    """No hang is feasible: find a yaw d such that the mug, turned in place by d about its axis, has a feasible hang,
    and a top-down rim grasp that can turn it there (continuous IK chain)."""
    io = ctx.skills.io
    deadline = time.monotonic() + p['reorient_deadline_s']
    bad = ctx.facts.setdefault('bad_locs', [])
    seen = set()
    rst = ctx.facts.setdefault('restage_stats', {})
    for _, _, _, m_i, key, a in rows:
        if m_i in seen:
            continue
        m = mugs[m_i]
        seen.add(m_i)
        if sum(np.linalg.norm(np.asarray(m['center']) - np.asarray(b)) < p['bad_loc_r'] for b in bad) >= p['restage_bad_max']:
            rst['bad_loc'] = rst.get('bad_loc', 0) + 1
            continue
        h = _handle_dir(m)
        rdl = p['restage_deltas']
        for dest, dd in [(q, dd) for q in _restage_dests(ctx, m, mugs, p)
                         for dd in (([0] + list(p['reorient_deltas'])) if rdl is None else list(rdl)) if q is not None
                         ] + [(None, dd) for dd in p['reorient_deltas']]:
            d = math.radians(dd)
            hd = _Rz(d)[:2, :2] @ h
            m2 = dict(m, handle_dir=hd.tolist())
            if dest is not None:
                m2['center'] = list(dest)
            ok = None
            for _, _, _, m_j, key2, a2 in rows:
                if m_j != m_i:
                    continue
                if time.monotonic() > deadline:
                    rst['deadline'] = rst.get('deadline', 0) + 1
                    break
                pg = next(g for g in pegs if g['key'] == key2)
                if not _plate_ok(ctx, m2, pg, p, p['plate_clear']):
                    continue
                ok = _hang_option(ctx, m2, pg, a2, p, _gangs(p, a2, _low(ctx, pg)), p['leans'], p['signs_by_arm'].get(a2, (1, -1)),
                                  float(p['insert_dz']), deadline, {})
                if ok:
                    break
            if not ok:
                rst['no_hang'] = rst.get('no_hang', 0) + 1
                continue
            rst['hang_ok'] = rst.get('hang_ok', 0) + 1
            for ra in io.arms:
                b = io.base_transform(ra)[:3, 3][:2]
                v = b - np.asarray(m['center'])
                v = v / max(np.linalg.norm(v), 1e-9)
                gas = (0.0, 30.0, -30.0, 60.0, -60.0) + ((90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0)
                                                          if p['restage_grid'] else ())
                for ga, sign, lean in [(ga, sg, ln) for ln in (p['restage_leans'] if dest is not None else [0])
                                       for ga in gas for sg in (1, -1)]:
                        gdir = _Rz(math.radians(ga))[:2, :2] @ v
                        if float(np.dot(gdir, h)) > math.cos(math.radians(50)):
                            continue
                        if time.monotonic() > deadline:
                            return None
                        P_ = _reorient_poses(ctx, m, gdir, sign, d, p, dest, lean)
                        try:
                            q = _solve_from(io, ra, P_['pre'], io.joints(ra))
                            q = _solve_from(io, ra, P_['grasp'], q)
                            q = _solve_from(io, ra, P_['lift'], q)
                            okc = True
                            for T in P_['turn'] + [P_['place'], P_['up']]:
                                q2 = _solve_from(io, ra, T, q)
                                if float(np.max(np.abs(q2 - q))) > 1.2:
                                    okc = False
                                    break
                                q = q2
                        except IKFailure:
                            okc = False
                        if okc:
                            return dict(kind='reorient', mug=m, arm=ra, gdir=np.round(gdir, 4).tolist(), sign=sign,
                                        delta=dd, dest=dest, lean=lean, key=f'reo:{np.round(m["center"], 2).tolist()}')
    return None


def _plan_prestage(ctx, m, mugs, pegs, rows, p, stage):
    """Front table spot (+ optional yaw) from which mug m has an upright (lean 0) hang, and a rim pick that carries
    it there (continuous IK chain), or None."""
    io = ctx.skills.io
    pst = ctx.facts.setdefault('prestage_stats', {})
    done = ctx.facts.setdefault('prestaged', [])
    c = np.asarray(m['center'], float)
    if len(done) >= int(p['prestage_max']):
        pst['max'] = pst.get('max', 0) + 1
        return None
    if ctx.remaining_actions() < int(p['prestage_min_actions']):
        pst['budget'] = pst.get('budget', 0) + 1
        return None
    if p['prestage_bad_max'] is not None and sum(np.linalg.norm(c - np.asarray(b)) < p['bad_loc_r']
                                                 for b in ctx.facts.get('bad_locs', [])) >= int(p['prestage_bad_max']):
        pst['bad_loc'] = pst.get('bad_loc', 0) + 1
        return None
    f24_nf = bool(p.get('_f24_nf_call') and p['f24_nf'] and m.get('method') != 'bbox'
                  and not (_f24_m14_on(p) and p['f24_m14_stage'] and _is_m14(m, p)))
    if not (f24_nf and p['f24_nf_again']) and any(np.linalg.norm(c - np.asarray(q)) < 0.05 for q in done):
        pst['again'] = pst.get('again', 0) + 1
        return None
    deadline = time.monotonic() + float(p['f24_nf_dl'] if (f24_nf and p['f24_nf_dl']) else p['prestage_deadline_s'])
    pole = np.asarray(ctx.facts['rack']['pole'], float)
    dests = []
    for x in p['prestage_grid_x']:
        for y in p['prestage_grid_y']:
            q = np.array([x, y])
            if np.linalg.norm(q - pole) < p['restage_pole_clear'] or np.linalg.norm(q - c) < p['prestage_min_move']:
                continue
            if any(np.linalg.norm(q - np.asarray(o['center'])) < m['radius'] + o['radius'] + p['restage_clear'] + 0.03
                   for o in mugs if o is not m):
                continue
            t = float(np.clip(np.dot(pole - c, q - c) / max(np.dot(q - c, q - c), 1e-9), 0.0, 1.0))
            if np.linalg.norm(c + t * (q - c) - pole) < m['radius'] + p['restage_pole_pass']:
                continue
            dests.append(q)
    dests.sort(key=lambda q: float(np.linalg.norm(q - c)))
    f24_all = list(dests)
    f24_st = bool(_f24_m14_on(p) and p['f24_m14_stage'] and _is_m14(m, p))
    if f24_st:
        dests = _f24_m14_dests(ctx, m, dests, pole, p)
    elif f24_nf and p['f24_nf_side']:
        dests = _f24_nf_dests(ctx, m, mugs, dests, pole, pegs, rows, p)
    else:
        dests = dests[:int(p['prestage_max_dests'])]
    clear = p['plate_clear_strict'] if stage in ('strict', 'strict0') else p['plate_clear']
    h = _handle_dir(m)
    m_i = next(i for i, o in enumerate(mugs) if o is m)
    f24_hs = {}
    f24_far = None
    f24_xr = _f24_nf_xr(ctx, pegs) if f24_nf else None
    f24_sd = {int(r[4][0]) for r in rows if r[3] == m_i} if f24_nf else set()
    f24_nd = _f24_nf_deltas(ctx, h, pegs, p) if (f24_nf and p['f24_nf_yaw']) else p['prestage_deltas']
    for dest in dests:
        f24_ds = (1 if float((dest - pole) @ f24_xr) > 0.0 else -1) if (f24_nf and p['f24_nf_side']) else None
        if f24_ds not in f24_sd:
            f24_ds = None
        for dd in (_f24_m14_deltas(p) if f24_st else f24_nd):
            d = math.radians(dd)
            m2 = dict(m, handle_dir=(_Rz(d)[:2, :2] @ h).tolist(), center=dest.round(4).tolist(), f24_pad=bool(f24_st))
            ok = None
            for _, _, _, m_j, key2, a2 in rows:
                if m_j != m_i:
                    continue
                if f24_ds is not None and int(key2[0]) in (1, -1) and int(key2[0]) != f24_ds:
                    continue
                if time.monotonic() > deadline:
                    pst['deadline'] = pst.get('deadline', 0) + 1
                    return _f24_nf_end(ctx, m, p, pst, done, f24_nf, f24_far, f24_all, c, h)
                pg = next(g for g in pegs if g['key'] == key2)
                if not _plate_ok(ctx, m2, pg, p, clear):
                    continue
                if p['tovl_last'] and stage != 'tovl' and _tovl(ctx, pg):
                    continue
                ok = _hang_option(ctx, m2, pg, a2, p, _gangs(p, a2, _low(ctx, pg)), [0], p['signs_by_arm'].get(a2, (1, -1)),
                                  float(p['insert_dz']), deadline, f24_hs)
                if ok:
                    break
            if not ok:
                pst['no_hang'] = pst.get('no_hang', 0) + 1
                continue
            for ra in io.arms:
                b = io.base_transform(ra)[:3, 3][:2]
                v = b - c
                v = v / max(np.linalg.norm(v), 1e-9)
                for lean, ga, sign in [(ln, ga, sg) for ln in p['prestage_leans']
                                       for ga in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0) for sg in (1, -1)]:
                    gdir = _Rz(math.radians(ga))[:2, :2] @ v
                    if float(np.dot(gdir, h)) > math.cos(math.radians(50)):
                        continue
                    if time.monotonic() > deadline:
                        pst['deadline'] = pst.get('deadline', 0) + 1
                        return _f24_nf_end(ctx, m, p, pst, done, f24_nf, f24_far, f24_all, c, h)
                    P_ = _restage_poses(ctx, m, gdir, sign, d, p, dest, lean)
                    try:
                        q = _solve_from(io, ra, P_['pre'], io.joints(ra))
                        q = _solve_from(io, ra, P_['grasp'], q)
                        q = _solve_from(io, ra, P_['lift'], q)
                        okc = True
                        for T in P_['turn'] + [P_['place'], P_['up']]:
                            q2 = _solve_from(io, ra, T, q)
                            if float(np.max(np.abs(q2 - q))) > 1.2:
                                okc = False
                                break
                            q = q2
                    except IKFailure:
                        okc = False
                    if okc:
                        pst['ok'] = pst.get('ok', 0) + 1
                        done.append(dest.round(4).tolist())
                        hang = dict(arm=ok[0]['arm'], peg=ok[0]['peg']['key'], gang=ok[0]['gang'])
                        if f24_nf:
                            ctx.log('f24_nf', act='reloc', dest=dest.round(4).tolist(), delta=dd, arm=ra, hang=hang, pre=dict(pst))
                        return dict(kind='reorient', mug=m, arm=ra, gdir=np.round(gdir, 4).tolist(), sign=sign, delta=dd,
                                    dest=dest.round(4).tolist(), lean=lean, key=f'pre:{np.round(c, 2).tolist()}', hang=hang)
            pst['no_pick'] = pst.get('no_pick', 0) + 1
            if f24_nf and f24_far is None:
                f24_far = [dest.round(4).tolist(), float(dd), ok[0]['arm'], ok[0]['peg']['key'], ok[0]['gang']]
    if f24_st:
        ctx.log('f24_m14_stage', act='none', hang=f24_hs, pre=dict(pst))
    return _f24_nf_end(ctx, m, p, pst, done, f24_nf, f24_far, f24_all, c, h)


def _plan_hdprobe(ctx, mugs, p):
    """hd_probe target: a table mug not probed / fixed yet and an arm whose open hand can hover over it top-down."""
    io = ctx.skills.io
    done = ctx.facts.setdefault('hd_probed', [])
    if len(done) >= int(p['hdp_max']) or ctx.remaining_actions() < int(p['hdp_min_actions']):
        return None
    fixed = [c for c, _ in ctx.facts.get('hd_fix', [])]
    weak = lambda m: 0 if (m.get('method') == 'bbox' or m.get('handle_src')) else 1
    for m in sorted(mugs, key=weak):
        c = np.asarray(m['center'], float)
        if any(np.linalg.norm(c - np.asarray(q)) < 0.04 for q in done + fixed):
            continue
        for ra in sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:3, 3][:2] - c)):
            b = io.base_transform(ra)[:3, 3][:2]
            v = (b - c) / max(np.linalg.norm(b - c), 1e-9)
            for ga, sign in [(ga, sg) for ga in (0.0, 30.0, -30.0, 60.0, -60.0) for sg in (1, -1)]:
                gdir = _Rz(math.radians(ga))[:2, :2] @ v
                P_ = _reorient_poses(ctx, m, gdir, sign, 0.0, dict(p, pre_height=float(p['hdp_up']) + 0.02), None, 0)
                if _ik_ok(io, ra, P_['pre']):
                    done.append(c.round(4).tolist())
                    return dict(kind='hdprobe', mug=m, arm=ra, gdir=np.round(gdir, 4).tolist(), sign=sign,
                                key=f'hdp:{np.round(c, 2).tolist()}')
        done.append(c.round(4).tolist())
    return None


def execute_hdprobe(ctx):
    p, sk = P(ctx), ctx.skills
    io = sk.io
    mv = ctx.facts['next']
    arm, mug = mv['arm'], mv['mug']
    P_ = _reorient_poses(ctx, mug, np.asarray(mv['gdir'], float), mv['sign'], 0.0, dict(p, pre_height=float(p['hdp_up']) + 0.02),
                         None, 0)
    count0 = io.action_count
    ev = dict(arm=arm, kind='hdprobe', mug=mug['center'])
    try:
        if p['approach_joint']:
            try:
                _joint_turn(ctx, arm, P_['pre'], dict(p, turn_max_dq=p['approach_max_dq'],
                            turn_joint_step=p['approach_joint_step'] or p['turn_joint_step']), grip=1.0)
            except IKFailure as exc:
                if not (isinstance(exc.diagnostics, dict) and exc.diagnostics.get('reason') == 'turn_joint_jump'):
                    raise
                _slerp_path(ctx, arm, P_['pre'], 1.0)
        else:
            _slerp_path(ctx, arm, P_['pre'], 1.0)
        reached = True
    except IKFailure as exc:
        reached = False
        ev['error'] = f'{type(exc).__name__}: {exc}'[:160]
        ctx.log('hd_probe', error=ev['error'])
    if reached:
        try:
            o = _hd_meas(ctx, arm, mug, p)
        except Exception as exc:
            o = dict(fail=f'{type(exc).__name__}: {exc}'[:100])
        s_, w_ = o.get('s'), o.get('w')
        h0 = _handle_dir(mug)
        rec = dict(frame=o.get('frame'), plan=np.round(h0, 3).tolist(), fail=o.get('fail'))
        if s_ is not None:
            rec.update(s=np.round(s_, 3).tolist(), d_plan=round(_ang(s_, h0), 1))
        if w_ is not None and s_ is not None:
            rec.update(w=np.round(w_, 3).tolist(), d_sw=round(_ang(s_, w_), 1))
        ok = s_ is not None and w_ is not None and _ang(s_, w_) < float(p['hdl_agree']) and (o.get('refit_s') or not p['hdl_need_refit'])
        if ok:
            hd = np.asarray(s_) + np.asarray(w_)
            ctx.facts.setdefault('hd_fix', []).append((list(mug['center']), (hd / np.linalg.norm(hd)).tolist()))
        rec['fix'] = bool(ok)
        ctx.log('hd_probe', **rec)
        ev['hdp'] = rec
    sk.home(arm)
    ev.update(actions=io.action_count - count0)
    return NodeResult(PASS, None, ev, io.action_count - count0)


def execute_reorient(ctx):
    p, sk = P(ctx), ctx.skills
    io = sk.io
    mv = ctx.facts['next']
    arm = mv['arm']
    P_ = _reorient_poses(ctx, mv['mug'], np.asarray(mv['gdir'], float), mv['sign'], math.radians(mv['delta']), p,
                         mv.get('dest'), mv.get('lean', 0))
    ctx.facts['reoriented'] = ctx.facts.get('reoriented', 0) + 1
    ctx.facts['attempts'] = ctx.facts.get('attempts', 0) + 1
    count0, phase = io.action_count, 'approach'
    fine = (sk.p['final_pos_tol'], sk.p['rot_tol'])
    ev = dict(arm=arm, kind='reorient', delta=mv['delta'], dest=mv.get('dest'))
    try:
        if p['tl'] and p['tl_reo']:
            res = _tl_look(ctx, arm, mv['mug'], P_['pre'], p, 1.0)
            ev['tl'] = {k: res.get(k) for k in ('ok', 'why', 'd_ang', 'dc', 'pose')}
            if res.get('ok') and res.get('d_ang') is not None and res['d_ang'] >= float(p['tl_reo_fire']):
                ctx.facts['reoriented'] -= 1
                ctx.facts['attempts'] -= 1
                sk.home(arm)
                ev.update(actions=io.action_count - count0, phase='tl')
                ctx.log('reorient_done', **ev)
                return NodeResult(FAIL, 'tl_replan', ev, io.action_count - count0)
        if p['approach_joint']:
            try:
                _joint_turn(ctx, arm, P_['pre'], dict(p, turn_max_dq=p['approach_max_dq'],
                            turn_joint_step=p['approach_joint_step'] or p['turn_joint_step']), grip=1.0)
            except IKFailure as exc:
                if not (isinstance(exc.diagnostics, dict) and exc.diagnostics.get('reason') == 'turn_joint_jump'):
                    raise
                _slerp_path(ctx, arm, P_['pre'], 1.0)
        else:
            _slerp_path(ctx, arm, P_['pre'], 1.0)
        phase = 'descend'
        sk._path(arm, [P_['grasp']], 1.0, final_tol=fine)
        phase = 'close'
        sk._hold(arm, 0, p['close_settle'])
        if p['tl']:
            _tl_forget(ctx, mv['mug'], p)
        phase = 'turn'
        sk._path(arm, [P_['lift']] + P_['turn'], 0)
        phase = 'place'
        sk._path(arm, [P_['place']], 0)
        sk._hold(arm, 1, p['open_settle'])
        phase = 'up'
        sk._path(arm, [P_['up']], 1)
    except IKFailure as exc:
        ev.update(phase=phase, diagnostics=str(exc.diagnostics)[:300])
        if p['reo_bad_loc'] and phase in ('approach', 'descend'):
            ctx.facts.setdefault('bad_locs', []).append(list(mv['mug']['center']))
        if io.g[arm] == 0:
            sk._hold(arm, 1, p['open_settle'])
        _lift_clear(ctx, arm)
    _f24_m14_moved(ctx, mv, p, phase)
    if mv.get('dest') is not None and ctx.facts.get('_home_locs') is not None and phase in ('up', 'place'):
        ctx.facts['_home_locs'].append(list(mv['dest']))
    sk.home(arm)
    ev.update(actions=io.action_count - count0)
    ctx.log('reorient_done', **ev)
    return NodeResult(PASS, None, ev, io.action_count - count0)


def _slerp_path(ctx, arm, goal, grip, max_deg=20.0, final_tol=None):
    """Cartesian move with the hand rotation interpolated (slerp) in <= max_deg steps, so the native IK follows
    a continuous branch through large wrist turns."""
    from scipy.spatial.transform import Rotation, Slerp
    sk, io = ctx.skills, ctx.skills.io
    cur = io.tcp(arm)
    rots = Rotation.from_matrix(np.stack([cur[:3, :3], goal[:3, :3]]))
    ang = math.degrees((rots[1] * rots[0].inv()).magnitude())
    n = max(1, int(math.ceil(ang / max_deg)))
    sl = Slerp([0, 1], rots)
    wps = []
    for k in range(1, n + 1):
        t = k / n
        wps.append(_T(sl([t]).as_matrix()[0], cur[:3, 3] + t * (goal[:3, 3] - cur[:3, 3])))
    used = 0
    for i, W in enumerate(wps):
        used += sk._path(arm, [W], grip, final_tol=final_tol if i == len(wps) - 1 else None)
    return used


def _solve_from(io, arm, T, q_seed):
    from agraph.vendor.robot_io import mat2quat
    from scipy.spatial.transform import Rotation
    robot = io.arms[arm]
    pose = np.r_[T[:3, 3] - T[:3, 0] * float(robot.gripper_bias), mat2quat(T[:3, :3])]
    res = io.rm.solve_ik(pose.tolist(), 0, robot, trans='world', now_qpos=np.asarray(q_seed, float))
    if res['status'] != 'Success':
        raise IKFailure(dict(reason='kinematic_ik_failed', arm=arm))
    q = np.asarray(res['joint_value'], float)
    act = io.tcp(arm, q=q)
    if np.linalg.norm(act[:3, 3] - T[:3, 3]) > .006 or Rotation.from_matrix(act[:3, :3] @ T[:3, :3].T).magnitude() > .06:
        raise IKFailure(dict(reason='fk_validation_failed', arm=arm))
    return q


def _joint_turn(ctx, arm, T, p, grip=0):
    """Wrist turn as a straight joint-space move to the IK solution of T seeded from the current joints (the
    Cartesian servo through a 90 deg wrist turn flips IK branches on the right arm), then a fine Cartesian settle."""
    sk, io = ctx.skills, ctx.skills.io
    goal = _solve_from(io, arm, T, io.joints(arm))
    if float(np.max(np.abs(goal - io.joints(arm)))) > float(p['turn_max_dq']):
        raise IKFailure(dict(reason='turn_joint_jump', arm=arm, dq=float(np.max(np.abs(goal - io.joints(arm))))))
    used = 0
    for _ in range(60):
        delta = goal - io.joints(arm)
        if float(np.max(np.abs(delta))) < 0.01:
            break
        sk._guard()
        io.q[arm] = io.joints(arm) + delta * min(1.0, float(p['turn_joint_step']) / max(float(np.max(np.abs(delta))), 1e-12))
        io.g[arm] = grip
        io.step()
        used += 1
    return used + sk._path(arm, [T], grip)


def _slow_path(ctx, arm, T, step):
    """One action per ``step`` metres of straight-line TCP travel (no tolerance wait), so a branch hitting the
    handle meets a slowly moving mug."""
    sk = ctx.skills
    a = sk.io.tcp(arm)[:3, 3]
    n = int(np.ceil(float(np.linalg.norm(T[:3, 3] - a)) / step))
    for k in range(1, n):
        W = T.copy()
        W[:3, 3] = a + (T[:3, 3] - a) * k / n
        sk._guard()
        sk.io.move(arm, W, 0)


def _soft_path(ctx, arm, T, tol, p, ev, tag):
    sk = ctx.skills
    try:
        sk._path(arm, [T], 0, final_tol=tol)
    except IKFailure as exc:
        d = exc.diagnostics if isinstance(exc.diagnostics, dict) else {}
        err = d.get('position_error')
        if p['prein_soft'] is None or d.get('reason') != 'servo_not_converged' or err is None or float(err) > float(p['prein_soft']):
            raise
        ev.setdefault('soft', []).append([tag, round(float(err), 4)])
        ctx.log('prein_soft', phase=tag, err=round(float(err), 4), rot=d.get('rotation_error'))


def _lift_clear(ctx, arm):
    sk, io = ctx.skills, ctx.skills.io
    cur = io.tcp(arm)
    for h in (0.08, 0.05, 0.03):
        try:
            sk._path(arm, [_T(cur[:3, :3], cur[:3, 3] + [0, 0, h])], io.g[arm])
            return h
        except IKFailure:
            continue
    return 0.0


def _tl_apply(ctx, mugs, p):
    """survey: a mug at a looked-at spot takes the wrist-measured handle direction (and rim circle)."""
    for m in mugs:
        c = np.asarray(m['center'], float)
        for fx in ctx.facts.get('tl_fix', []):
            if min(np.linalg.norm(c - np.asarray(fx['c'])), np.linalg.norm(c - np.asarray(fx['c2']))) < float(p['tl_fix_r']):
                _tl_set(m, fx, p)
                break


def _tl_set(m, fx, p):
    if p['f24_m14'] and p['f24_m14_keep'] and m.get('f24_is14') is None:
        m['f24_is14'] = bool(_is_m14(m, p))
    if p['tl_dir'] and fx.get('hd') is not None:
        m['handle_dir'], m['handle_src'] = list(fx['hd']), 'tl'
    if p['tl_center'] and fx.get('circle'):
        m['center'], m['radius'] = list(fx['c2']), float(fx['r'])
    if p['tl_reach'] and fx.get('reach') is not None:
        m['handle_out'] = float(fx['reach'])
    m['tl'] = True


def _tl_forget(ctx, mug, p):
    c = np.asarray(mug['center'], float)
    ctx.facts['tl_fix'] = [fx for fx in ctx.facts.get('tl_fix', [])
                           if min(np.linalg.norm(c - np.asarray(fx['c'])), np.linalg.norm(c - np.asarray(fx['c2']))) >= float(p['tl_fix_r'])]


def _tl_cam(ctx, arm):
    """own-wrist camera pose in the TCP frame (public calibration: one wrist frame + encoder FK), cached per arm"""
    tc = ctx.facts.setdefault('_tl_tc', {})
    if arm not in tc:
        f = ctx.perception._new_frame(f'tlc_{arm}', wrist=arm)
        tc[arm] = np.linalg.inv(ctx.skills.io.tcp(arm)) @ np.asarray(f['T_world_camera'], float)
    return tc[arm]


def _tl_poses(ctx, arm, mug, Rg, p):
    """TCP poses that put the wrist camera tl_height above the rim centre, optical axis straight down; yaw nearest
    to the planned hand frame first."""
    from scipy.spatial.transform import Rotation
    Ttc = _tl_cam(ctx, arm)
    Rtc, ptc = Ttc[:3, :3], Ttc[:3, 3]
    o = np.array([mug['center'][0], mug['center'][1], float(mug['top_z']) + float(p['tl_height'])])
    out = []
    n = max(1, int(round(360.0 / float(p['tl_yaw_step']))))
    for k in range(n):
        Rt = _Rz(2 * math.pi * k / n) @ Rtc.T
        out.append((float(Rotation.from_matrix(Rt @ Rg.T).magnitude()), _T(Rt, o - Rt @ ptc)))
    out.sort(key=lambda z: z[0])
    return [T for _, T in out]


def _tl_look(ctx, arm, mug, pre, p, grip):
    """Move the own wrist camera above ``mug`` (or to ``pre`` when no look pose is reachable), take one frame, measure.
    Stores the fix by mug spot. Returns the measurement dict (+ d_ang vs the planned handle, pose kind)."""
    from tasks.hang_mugs import toplook
    sk, io = ctx.skills, ctx.skills.io
    known = next((fx for fx in ctx.facts.get('tl_fix', [])
                  if min(np.linalg.norm(np.asarray(mug['center']) - np.asarray(fx['c'])),
                         np.linalg.norm(np.asarray(mug['center']) - np.asarray(fx['c2']))) < float(p['tl_fix_r'])), None)
    if known is not None:
        rec = dict(ok=False, why='known')
        ctx.log('tl_look', arm=arm, **rec)
        return rec
    n0 = io.action_count
    pose = None
    pole = np.asarray(ctx.facts['rack']['pole'], float)
    try:
        cands = _tl_poses(ctx, arm, mug, pre[:3, :3], p)
    except Exception as exc:
        cands = []
        ctx.log('tl_err', where='poses', err=f'{type(exc).__name__}: {exc}'[:120])
    for T in cands[:int(p['tl_yaw_tries'])]:
        if np.linalg.norm(T[:2, 3] - pole) < float(p['tl_rack_clear']):
            continue
        try:
            q = _solve_from(io, arm, T, io.joints(arm))
        except IKFailure:
            continue
        if float(np.max(np.abs(q - io.joints(arm)))) > float(p['tl_max_dq']):
            continue
        try:
            _joint_turn(ctx, arm, T, dict(p, turn_max_dq=p['tl_max_dq'],
                        turn_joint_step=p['approach_joint_step'] or p['turn_joint_step']), grip=grip)
            pose = 'top'
            break
        except IKFailure:
            continue
    if pose is None and p['tl_at_pre']:
        try:
            _joint_turn(ctx, arm, pre, dict(p, turn_max_dq=p['approach_max_dq'],
                        turn_joint_step=p['approach_joint_step'] or p['turn_joint_step']), grip=grip)
            pose = 'pre'
        except IKFailure:
            pose = None
    if pose is None:
        rec = dict(ok=False, why='no_pose', actions=io.action_count - n0)
        ctx.log('tl_look', arm=arm, **rec)
        return rec
    try:
        f = ctx.perception._new_frame(f'tl_{arm}', wrist=arm)
        res = toplook.measure(f['rgb'], f['K'], f['T_world_camera'], mug, float(ctx.facts['table_z']), _sam3(ctx), p)
        res['frame'] = f['frame']
    except Exception as exc:
        res = dict(ok=False, why=f'{type(exc).__name__}: {exc}'[:120])
    res.update(pose=pose, actions=io.action_count - n0, plan_hd=np.round(_handle_dir(mug), 3).tolist(),
               plan_src=mug.get('handle_src') or 'depth', mug_c=np.round(mug['center'], 4).tolist())
    if res.get('ok'):
        res['d_ang'] = round(_ang(res['handle_dir'], _handle_dir(mug)), 1)
        circle = bool(res.get('circle_ok') and float(res.get('arc') or 0) >= float(p['tl_min_arc_center']))
        ctx.facts.setdefault('tl_fix', []).append(dict(
            c=list(mug['center']), c2=list(res['center']) if circle else list(mug['center']), hd=list(res['handle_dir']),
            r=float(res['radius']) if circle else float(mug['radius']), circle=circle, reach=res.get('reach')))
    ctx.log('tl_look', arm=arm, **{k: v for k, v in res.items() if k not in ('center', 'radius')})
    return res


def _tl_step(ctx, arm, mv, p, poses, geo, ev, g0):
    """TL before a hang grasp: look, then (poses, geo, ev) to go on with (re-planned when the measurement moved the
    handle / rim), or None = no feasible grip with the measured mug (abort to the survey; the fix is remembered)."""
    io = ctx.skills.io
    mug = mv['mug']
    res = _tl_look(ctx, arm, mug, poses['pre'], p, g0)
    rec = {k: res.get(k) for k in ('ok', 'why', 'd_ang', 'dc', 'pose', 'actions')}
    ev['tl'] = rec
    if not res.get('ok'):
        return poses, geo, ev
    fx = ctx.facts['tl_fix'][-1]
    m2 = dict(mug)
    _tl_set(m2, fx, p)
    moved = (p['tl_dir'] and res['d_ang'] >= float(p['tl_fire'])) or \
        (p['tl_center'] and fx['circle'] and float(np.linalg.norm(np.asarray(m2['center']) - np.asarray(mug['center']))) >= float(p['tl_dc_fire'])) or \
        (p['tl_reach'] and fx.get('reach') is not None)
    rec['fire'] = bool(moved)
    if not moved:
        return poses, geo, ev
    pg = mv['peg']
    poses2, geo2 = _poses(ctx, m2, pg, arm, mv['lean'], mv['sign'], mv['gside'], mv['s_ins'], p, mv['gang'], mv['dz'])
    bad = next((k for k in ('pre', 'grasp', 'lift', 'turn', 'above', 'prein', 'insert', 'back', 'retreat') if not _ik_ok(io, arm, poses2[k])), None)
    if bad is None and poses2['insert'][1, 0] < float(p['app_min_y']):
        bad = 'app_y'
    if bad is None and geo2['grip_out'] <= 0.0:
        bad = 'grip_out'
    if bad is None and not all(_ik_ok(io, arm, T) for T in _interp(poses2['lift'], poses2['turn'], 3)):
        bad = 'turnpath'
    if bad is None and poses2['insert'][2, 3] < ctx.facts['table_z'] + p['hand_min_z']:
        bad = 'low'
    if bad is None and not _plate_ok(ctx, m2, pg, p, p['plate_clear']):
        bad = 'plate'
    bad = _f24_m14_tl(ctx, m2, pg, arm, mv, p, bad)
    rec['same'] = bad
    if bad is not None:
        zall = min(g['z_mid'] for g in ctx.facts['rack']['pegs'])
        top = pg['z_mid'] > zall + 0.05
        signs = ((p['signs_top_by_arm'] or {}).get(arm) if top else None) or p['signs_by_arm'].get(arm, (1, -1))
        stats = {}
        got = None
        if _plate_ok(ctx, m2, pg, p, p['plate_clear']):
            got = _demo_option(ctx, m2, pg, arm, _f24_m14_tlp(ctx, m2, pg, arm, p, mv), _gangs(p, arm, not top),
                               p['leans_top'] if top else p['leans'], signs, mv['dz'], time.monotonic() + 30.0, stats)
        rec['stats'] = stats
        if got is None:
            rec['apply'] = False
            ctx.log('tl_replan', arm=arm, **rec)
            return None
        nxt, _ = got
        for k in ('lean', 'sign', 'gside', 's_ins', 'gang'):
            mv[k] = nxt[k]
        mv['peg'] = pg = nxt['peg']
        poses2, geo2 = _poses(ctx, m2, pg, arm, mv['lean'], mv['sign'], mv['gside'], mv['s_ins'], p, mv['gang'], mv['dz'])
    mv['mug'] = m2
    rec.update(apply=True, gang=mv['gang'], lean=mv['lean'])
    ctx.log('tl_replan', arm=arm, **rec)
    ev = dict(ev, goals={k: v[:3, 3].round(4).tolist() for k, v in poses2.items()}, **geo2)
    return poses2, geo2, ev


def execute(ctx):
    p, sk = P(ctx), ctx.skills
    io = sk.io
    mv = ctx.facts['next']
    if mv.get('kind') == 'reorient':
        return execute_reorient(ctx)
    if mv.get('kind') == 'hdprobe':
        return execute_hdprobe(ctx)
    arm = mv['arm']
    if mv.get('under'):
        p = dict(p, pre_up=p['under_pre_up'] if p['under_pre_up'] is not None else p['pre_up'],
                 ins_slow=p['under_slow'] or p['ins_slow'])
    if mv.get('pinch'):
        poses, geo = _pinch_poses(ctx, mv['mug'], mv['peg'], mv['sign'], mv['vdir'], p, mv['dz'])
        p = dict(p, pregrasp_grip=p['pinch_open'], probe=False, push_d=p['push_d'] if p['pinch_push'] else 0.0)
    elif mv.get('up') is not None:
        p = dict(p, push_d=p['up_push_d'], probe=False, wrist_align=False, capture=False, ins_slow=0.0, api_tc=False)
        poses, geo = _poses_up(ctx, mv['mug'], mv['peg'], arm, mv['up'], mv['sign'], mv['gang'], mv['s_ins'], p, mv['dz'])
    else:
        poses, geo = _poses(ctx, mv['mug'], mv['peg'], arm, mv['lean'], mv['sign'], mv['gside'], mv['s_ins'], p, mv['gang'], mv['dz'])
    ctx.facts['attempts'] = ctx.facts.get('attempts', 0) + 1
    if not ctx.facts.get('_f24_logged'):
        ctx.facts['_f24_logged'] = True
        ctx.log('f24_opts', **_f24.active())
    if _f25.active() and not ctx.facts.get('_f25_logged'):
        ctx.facts['_f25_logged'] = True
        ctx.log('f25_opts', **_f25.active())
    count0, phase = io.action_count, 'approach'
    fine = (sk.p['final_pos_tol'], sk.p['rot_tol'])
    ev = dict(arm=arm, goals={k: v[:3, 3].round(4).tolist() for k, v in poses.items()}, **geo)
    step0 = sk.p['cart_step']
    try:
        g0 = float(p['pregrasp_grip'])
        if p['tl'] and mv.get('up') is None and not mv.get('pinch'):
            got = _tl_step(ctx, arm, mv, p, poses, geo, ev, g0)
            if got is None:
                sk.p['cart_step'] = step0
                sk.home(arm)
                ev.update(actions=io.action_count - count0)
                return NodeResult(FAIL, 'tl_replan', ev, io.action_count - count0)
            poses, geo, ev = got
        if p['approach_joint']:
            try:
                _joint_turn(ctx, arm, poses['pre'], dict(p, turn_max_dq=p['approach_max_dq'],
                            turn_joint_step=p['approach_joint_step'] or p['turn_joint_step']), grip=g0)
            except IKFailure as exc:
                if not (isinstance(exc.diagnostics, dict) and exc.diagnostics.get('reason') == 'turn_joint_jump'):
                    raise
                ctx.log('approach_joint_jump', dq=exc.diagnostics.get('dq'))
                _slerp_path(ctx, arm, poses['pre'], g0)
        else:
            _slerp_path(ctx, arm, poses['pre'], g0)
        if p['rim_look'] and mv.get('up') is None and not mv.get('pinch'):
            poses, geo, ev = _rim_replan(ctx, arm, mv, p, poses, geo, ev)
        if p['hd_look'] and mv.get('up') is None and not mv.get('pinch'):
            got = _hd_replan(ctx, arm, mv, p, poses, geo, ev)
            if got is None:
                sk.home(arm)
                ev.update(actions=io.action_count - count0)
                return NodeResult(FAIL, 'hd_fix', ev, io.action_count - count0)
            poses, geo, ev = got
            g0 = float(p['pregrasp_grip'])
        phase = 'descend'
        sk._path(arm, [poses['grasp']], g0, final_tol=fine)
        phase = 'close'
        if p['close_soft_g'] is not None:
            sk._hold(arm, float(p['close_soft_g']), int(p['close_soft_n']))
            ctx.log('close_soft', g=float(p['close_soft_g']), n=int(p['close_soft_n']))
        sk._hold(arm, 0, p['close_settle'] + (int(p['close_extra']) if p['close_extra'] is not None else 0))
        if p['gp_log']:
            _gp_probe(ctx, arm, 'closed')
        phase = 'lift'
        if p['lift_slow_d'] is not None:
            sk.p['cart_step'] = float(p['lift_slow_step'])
            zc = io.tcp(arm)[:3, 3]
            Ts = poses['lift'].copy()
            Ts[:3, 3] = [zc[0], zc[1], min(float(poses['lift'][2, 3]), float(zc[2]) + float(p['lift_slow_d']))]
            sk._path(arm, [Ts], 0)
        sk.p['cart_step'] = float(p['carry_cart_step'])
        sk._path(arm, [poses['lift']], 0)
        if p['gp_log']:
            _gp_probe(ctx, arm, 'lifted')
        if p['cap_lift']:
            _capture(ctx, arm, 'lifted', mv, head=False)
        contact = sk._jaw_contact(arm)
        ev['contact_after_lift'] = contact
        ctx.log('mug_lift', arm=arm, contact=contact)
        if p['tl']:
            _tl_forget(ctx, mv['mug'], p)
        if contact is False:
            sk._hold(arm, 1, p['open_settle'])
            sk.p['cart_step'] = step0
            sk.home(arm)
            _mark_failed(ctx, mv)
            ctx.facts.setdefault('bad_locs', []).append(list(mv['mug']['center']))
            ev.update(actions=io.action_count - count0)
            return NodeResult(FAIL, 'empty_after_lift', ev, io.action_count - count0)
        phase = 'turn'
        if p['ph_log']:
            ctx.log('ph', ph='turn0', arm=arm)
        pt = p
        if p['turn_step_left'] is not None and arm == 'left':
            pt = dict(p, turn_joint_step=float(p['turn_step_left']))
        if arm in p['turn_joint_arms']:
            _joint_turn(ctx, arm, poses['turn'], pt)
        else:
            _slerp_path(ctx, arm, poses['turn'], 0, max_deg=float(p['turn_step_deg']))
        phase = 'carry'
        if p['ph_log']:
            ctx.log('ph', ph='turn1', arm=arm)
        if p['carry_joint'] is not None:
            try:
                _joint_turn(ctx, arm, poses['above'], dict(p, turn_max_dq=float(p['carry_joint']),
                            turn_joint_step=float(p['carry_joint_step'])))
                ctx.log('carry_joint', ok=True)
            except IKFailure as exc:
                d = exc.diagnostics if isinstance(exc.diagnostics, dict) else {}
                ctx.log('carry_joint', ok=False, why=str(d.get('reason')))
                if d.get('reason') in ('turn_joint_jump', 'kinematic_ik_failed', 'fk_validation_failed'):
                    _soft_path(ctx, arm, poses['above'], None, p, ev, 'carry')
                else:
                    raise
        else:
            _soft_path(ctx, arm, poses['above'], None, p, ev, 'carry')
        if p['ph_log']:
            ctx.log('ph', ph='carry1', arm=arm)
        if p['gp_log2']:
            _gp_probe(ctx, arm, 'carry')
        phase = 'prein'
        _soft_path(ctx, arm, poses['prein'], fine, p, ev, 'prein')
        if p['gp_log2']:
            _gp_probe(ctx, arm, 'prein')
        if p['ph_log']:
            ctx.log('ph', ph='prein1', arm=arm)
        if geo.get('f25_tilt') or mv['peg'].get('f25_nt'):
            ctx.log('f25_tilt', deg=float(geo.get('f25_tilt') or 0.0), arm=arm, nt=bool(mv['peg'].get('f25_nt')), half=bool(mv['peg'].get('f25_hf')), key=list(mv['peg'].get('key') or []))
        if p['capture']:
            _capture(ctx, arm, 'prein', mv)
        if p['wrist_align']:
            phase = 'align'
            dl = _wrist_align(ctx, arm, mv, p, ev, 'prein')
            if dl is not None:
                for k in ('prein', 'insert', 'settle', 'back', 'retreat'):
                    poses[k][:3, 3] += dl
                sk._path(arm, [poses['prein']], 0, final_tol=fine)
            if p['wa_near']:
                near = poses['insert'].copy()
                pu = np.asarray(mv['peg']['u'], float)
                d3 = np.array([pu[0], pu[1], float(mv['peg']['slope'])])
                d3 /= np.linalg.norm(d3)
                ds = float(p['pre_out']) - float(p['wa_near_gap'])
                near[:3, 3] = poses['prein'][:3, 3] - d3 * ds * math.sqrt(1.0 + float(mv['peg']['slope']) ** 2)
                sk._path(arm, [near], 0, final_tol=fine)
                dl2 = _wrist_align(ctx, arm, mv, p, ev, 'near', use_stick=True)
                if dl2 is not None:
                    for k in ('prein', 'insert', 'settle', 'back', 'retreat'):
                        poses[k][:3, 3] += dl2
                    near[:3, 3] += dl2
                    sk._path(arm, [near], 0, final_tol=fine)
        phase = 'insert'
        seg0 = sk.p['segment_max_actions']
        sk.p['segment_max_actions'] = int(p['insert_max_actions'])
        zf = np.asarray(geo['zf'], float)
        captured, last_err = False, None
        try:
            for k, (odz, odl) in enumerate(p['search_offsets']):
                if k > 0 and ctx.remaining_actions() < p['search_min_actions']:
                    break
                off = np.array([0.0, 0.0, odz]) + odl * zf
                sh = lambda T, o=off: _T(T[:3, :3], T[:3, 3] + o)
                try:
                    if k > 0:
                        sk._path(arm, [sh(poses['prein'])], 0)
                    if p['ins_slow']:
                        _slow_path(ctx, arm, sh(poses['insert']), float(p['ins_slow']))
                    sk._path(arm, [sh(poses['insert'])], 0, final_tol=fine)
                except IKFailure as exc:
                    d = exc.diagnostics if isinstance(exc.diagnostics, dict) else {}
                    ctx.log('insert_blocked', off=[odz, odl], err=d.get('position_error'), reason=d.get('reason'))
                    ev.setdefault('blocked', []).append([odz, odl])
                    if d.get('reason') != 'servo_not_converged':
                        raise
                    if k == 0 and p['f24_gr'] and p['f24_gr_blk'] and not mv.get('pinch') and mv.get('up') is None:
                        can = _f24_can_pb(ctx, p)
                        ctx.log('f24_gr', why='blocked', act='putback' if can else 'none', err=d.get('position_error'),
                                left=ctx.remaining_actions())
                        if can:
                            ev['f24_gr'] = 'blocked'
                            sk._path(arm, [sh(poses['prein'])], 0)
                            raise IKFailure(dict(reason='f24_gr_blocked', blocked=ev.get('blocked')))
                    if k == 0 and p['ins_early_abort'] is not None and float(d.get('position_error') or 0.0) >= float(p['ins_early_abort']):
                        ctx.log('ins_early_abort', err=round(float(d.get('position_error') or 0.0), 4))
                        raise IKFailure(dict(reason='not_captured', probes=None, blocked=ev.get('blocked'), early=True))
                    sk._path(arm, [sh(poses['prein'])], 0)
                    continue
                if not p['probe']:
                    captured = True
                    break
                down = sh(poses['insert'])
                down[2, 3] -= p['probe_dz']
                sk.p['segment_max_actions'] = int(p['probe_max_actions'])
                try:
                    sk._path(arm, [down], 0, final_tol=fine)
                    err = 0.0
                except IKFailure as exc:
                    d = exc.diagnostics if isinstance(exc.diagnostics, dict) else {}
                    if d.get('reason') != 'servo_not_converged':
                        raise
                    err = float(d.get('position_error') or 0.0)
                finally:
                    sk.p['segment_max_actions'] = int(p['insert_max_actions'])
                cur_z = io.tcp(arm)[2, 3]
                stop = (down[2, 3] + p['probe_dz']) - cur_z
                ctx.log('probe', off=[odz, odl], err=round(err, 4), lowered=round(float(stop), 4))
                ev.setdefault('probes', []).append([odz, odl, round(err, 4), round(float(stop), 4)])
                if err > p['probe_capture_err'] or stop < p['probe_dz'] - p['probe_capture_err']:
                    captured = True
                    ev['insert_off'] = [odz, odl]
                    break
                sk._path(arm, [sh(poses['insert'])], 0)
                sk._path(arm, [sh(poses['prein'])], 0)
        finally:
            sk.p['segment_max_actions'] = seg0
        ev['captured'] = captured
        if p['ph_log']:
            ctx.log('ph', ph='ins1', arm=arm, captured=bool(captured))
        if captured and p['gp_log3']:
            _gp_probe(ctx, arm, 'inserted')
        if not captured:
            phase = 'insert'
            raise IKFailure(dict(reason='not_captured', probes=ev.get('probes'), blocked=ev.get('blocked')))
        if p['capture']:
            _capture(ctx, arm, 'inserted', mv)
        phase = 'settle'
        poses['_back0'], poses['_retreat0'] = poses['back'].copy(), poses['retreat'].copy()
        sk.p['segment_max_actions'] = int(p['insert_max_actions'])
        try:
            sk._path(arm, [_T(poses['settle'][:3, :3], poses['settle'][:3, 3] + off)], 0)
        except IKFailure as exc:
            ev['settle_blocked'] = str(exc.diagnostics)[:120]
        finally:
            sk.p['segment_max_actions'] = seg0
        if p['push_d'] > 0:
            phase = 'push'
            pu = np.asarray(mv['peg']['u'], float)
            d3 = -np.array([pu[0], pu[1], float(mv['peg']['slope'])])
            d3 /= np.linalg.norm(d3)
            room = float(mv['s_ins']) - float(mv['mug']['radius']) - float(p['push_pole_clear'])
            pd = float(p['push_d'])
            if p['mid_push_d'] is not None and mv['peg'].get('side') in (2, 3):
                pd = float(p['mid_push_d'])
            elif p['lt_push_d'] is not None and arm == 'left' and _left_top(ctx, mv['peg']):
                pd = float(p['lt_push_d'])
            elif p['m11_low_push_d'] is not None and mv['mug'].get('m11_img') and mv['peg'].get('side') in (1, -1) and \
                    float(mv['peg']['z_mid']) <= min(g['z_mid'] for g in (ctx.facts.get('rack') or {}).get('pegs') or [mv['peg']]) + 0.05:
                pd = float(p['m11_low_push_d'])
            dpush = float(min(pd, max(room, 0.0)))
            ev['push'] = round(dpush, 4)
            if dpush > 0.003:
                s0 = poses['settle'][:3, 3] + off
                tgt = _T(poses['settle'][:3, :3], s0 + d3 * dpush)
                sk.p['segment_max_actions'] = int(p['push_max_actions'] or p['insert_max_actions'])
                try:
                    if p['ins_slow']:
                        _slow_path(ctx, arm, tgt, float(p['ins_slow']))
                    sk._path(arm, [tgt], 0)
                except IKFailure as exc:
                    ev['push_blocked'] = str(exc.diagnostics)[:80]
                finally:
                    sk.p['segment_max_actions'] = seg0
                dl = io.tcp(arm)[:3, 3] - s0
                ev['push_moved'] = round(float(dl @ d3), 4)
                if p['repush_short'] is not None and ev['push_moved'] < float(p['repush_short']):
                    up = np.array([0.0, 0.0, float(p['repush_dz'])])
                    cur = io.tcp(arm)[:3, 3]
                    sk.p['segment_max_actions'] = int(p['push_max_actions'] or p['insert_max_actions'])
                    try:
                        sk._path(arm, [_T(poses['settle'][:3, :3], cur - d3 * float(p['repush_back']) + up)], 0)
                        sk._path(arm, [_T(poses['settle'][:3, :3], s0 + d3 * dpush + up)], 0)
                    except IKFailure as exc:
                        ev['repush_blocked'] = str(exc.diagnostics)[:80]
                    finally:
                        sk.p['segment_max_actions'] = seg0
                    dl = io.tcp(arm)[:3, 3] - s0
                    ev['repush_moved'] = round(float(dl @ d3), 4)
                    ctx.log('hang_repush', first=ev['push_moved'], moved=ev['repush_moved'])
                for k in ('back', 'retreat'):
                    poses[k][:3, 3] += dl
                ctx.log('hang_push', d=ev['push'], moved=ev['push_moved'])
        if p['f24_cap']:
            _capture(ctx, arm, 'f24_prerel', mv)
            ev['f24_occ'] = _f24_occ(ctx, arm, 'prerel')
        if p['f24_gr'] and not mv.get('pinch') and mv.get('up') is None:
            why = _f24_flag(ctx, arm, p, ev)
            if ev.get('f24_probe'):
                poses['back'][2, 3] -= float(ev['f24_probe'][0])
                if p['f24_cap']:
                    _capture(ctx, arm, 'f24_probe', mv, head=False)
                    ev['f24_occ2'] = _f24_occ(ctx, arm, 'probe')
            if why is not None:
                can = _f24_can_pb(ctx, p) and not (why == 'probe_free' and int(p['f24_gr_probe']) == 2)
                ctx.log('f24_gr', why=why, act='putback' if can else 'release', push_moved=ev.get('push_moved'),
                        probe=ev.get('f24_probe'), left=ctx.remaining_actions())
                if can:
                    out_ok = True
                    sk.p['segment_max_actions'] = int(p['insert_max_actions'])
                    try:
                        sk._path(arm, [_T(poses['prein'][:3, :3], poses['prein'][:3, 3] + off)], 0)
                    except IKFailure as exc:
                        out_ok = False
                        ev['f24_out_blocked'] = str(exc.diagnostics)[:80]
                        ctx.log('f24_gr_out', ok=False)
                    finally:
                        sk.p['segment_max_actions'] = seg0
                    if out_ok:
                        ev['f24_gr'] = why
                        phase = 'insert'
                        raise IKFailure(dict(reason='f24_gr_' + why))
        if p['api_tc'] and not mv.get('pinch'):
            phase = 'tcheck'
            if _thread_check(ctx, arm, poses, mv, p, ev, off) == 'putback':
                seg0 = sk.p['segment_max_actions']
                sk.p['segment_max_actions'] = int(p['insert_max_actions'])
                try:
                    sk._path(arm, [_T(poses['prein'][:3, :3], poses['prein'][:3, 3] + off)], 0)
                    ev['put_back'] = _put_back(ctx, arm, poses, p)
                except IKFailure as exc:
                    ev['put_back'] = 'out_blocked'
                    ev['pb_diag'] = str(exc.diagnostics)[:80]
                    sk.p['segment_max_actions'] = seg0
                    phase = 'release'
                else:
                    sk.p['segment_max_actions'] = seg0
                    sk.p['cart_step'] = step0
                    _lift_clear(ctx, arm)
                    sk.home(arm)
                    ctx.log('api_tc_putback', arm=arm, res=ev['put_back'])
                    if p['tc_ban']:
                        ctx.facts.setdefault('tc_bans', []).append(dict(
                            c=list(mv['mug']['center']), key=tuple(mv['peg']['key']), arm=arm,
                            grip=(float(mv['gang']), mv['gside'], mv['lean'], mv['sign'])))
                    ev.update(actions=io.action_count - count0)
                    return NodeResult(FAIL, 'tc_putback', ev, io.action_count - count0)
        phase = 'release'
        if p['rel_soft_g'] is not None:
            sk._hold(arm, float(p['rel_soft_g']), int(p['rel_soft_n']))
            ctx.log('rel_soft', g=float(p['rel_soft_g']), n=int(p['rel_soft_n']))
        sk._hold(arm, 1, p['open_settle'])
        if p['rel_down'] > 0:
            dn = np.array([0.0, 0.0, -float(p['rel_down'])])
            T = io.tcp(arm).copy()
            T[:3, 3] += dn
            seg_r = sk.p['segment_max_actions']
            sk.p['segment_max_actions'] = 6
            try:
                sk._path(arm, [T], 1)
            except IKFailure as exc:
                ev['rel_down_blocked'] = str(exc.diagnostics)[:80]
            finally:
                sk.p['segment_max_actions'] = seg_r
            poses['back'][:3, 3] += dn
        if p['capture']:
            _capture(ctx, arm, 'released', mv, head=False)
        phase = 'retreat'
        sk.p['cart_step'] = step0
        try:
            sk._path(arm, [poses['back'], poses['retreat']], 1)
        except IKFailure:
            ev['retreat_lift'] = _lift_clear(ctx, arm)
    except IKFailure as exc:
        sk.p['cart_step'] = step0
        ev.update(phase=phase, diagnostics=str(exc.diagnostics)[:300])
        ctx.log('hang_ikfail', phase=phase, diag=str(exc.diagnostics)[:300])
        if p['f24_cap'] and phase in ('turn', 'carry'):
            _f24_stall_log(ctx, arm, poses, phase, mv)
        if phase in ('approach', 'descend'):
            ctx.facts.setdefault('bad_locs', []).append(list(mv['mug']['center']))
        if phase in ('turn', 'carry', 'prein', 'insert') and io.g[arm] == 0:
            ev['put_back'] = _put_back(ctx, arm, poses, p)
        elif io.g[arm] == 0 and phase not in ('approach', 'descend'):
            sk._hold(arm, 1, p['open_settle'])
        _lift_clear(ctx, arm)
        sk.home(arm)
        if ev.get('f24_gr'):
            ctx.facts['f24_pb'] = ctx.facts.get('f24_pb', 0) + 1
            ctx.log('f24_gr_pb', why=ev['f24_gr'], res=ev.get('put_back'), n=ctx.facts['f24_pb'])
        if not ev.get('f24_gr') or p['f24_gr_mark']:
            _mark_failed(ctx, mv)
        _f24_m14_fail(ctx, mv, p, phase)
        ev.update(actions=io.action_count - count0)
        return NodeResult(FAIL, 'motion_failed', ev, io.action_count - count0)
    sk.home(arm)
    ctx.facts['pending'] = dict(key=mv['peg']['key'], dz=mv.get('dz', 0.0))
    _f24_m14_drop(ctx, mv['mug']['center'], p)
    ctx.facts.setdefault('peg_mug', {})[str(tuple(mv['peg']['key']))] = (round(mv['mug']['radius'], 4), round(mv['mug']['height'], 4))
    ctx.facts.setdefault('f24_pm', []).append((tuple(mv['peg']['key']), float(mv['mug']['radius'])))
    ev.update(actions=io.action_count - count0)
    ctx.log('hang_done', arm=arm, actions=ev['actions'])
    return NodeResult(PASS, None, ev, io.action_count - count0)


def _f24_stall_log(ctx, arm, poses, phase, mv):
    io = ctx.skills.io
    try:
        q = np.asarray(io.joints(arm), float)
        T = np.asarray(poses['turn' if phase == 'turn' else 'above'], float)
        try:
            goal = np.asarray(_solve_from(io, arm, T, q), float).round(4).tolist()
        except Exception as exc:
            goal = f'{type(exc).__name__}: {exc}'[:100]
        other = [a for a in io.arms if a != arm]
        ctx.log('f24_stall', phase=phase, arm=arm, q=q.round(4).tolist(), goal=goal, tcp=io.tcp(arm).round(4).tolist(),
                target=T.round(4).tolist(), q_other=np.asarray(io.joints(other[0]), float).round(4).tolist() if other else None)
        _capture(ctx, arm, 'f24_stall', mv)
    except Exception as exc:
        ctx.log('f24_stall', err=f'{type(exc).__name__}: {exc}'[:120])


def _f24_hx(ctx, C, K, T, tz, p):
    if not (p['f24_hx'] or p['f24_ls']):
        return C
    try:
        from scipy.spatial import ConvexHull
        io = ctx.skills.io
        C = np.asarray(C, float)
        m3, m2 = np.zeros(len(C), bool), np.zeros(len(C), bool)
        pix = pc._project(C, K, T)
        dep = -((C - T[:3, 3]) @ T[:3, :3])[:, 2]
        mrg = float(p['f24_hx_m'])
        hulls = io.hand_collision_world_hulls()
        owner = [a for a in io.arms for _ in io.hand_meshes(a)]
        links, hit = [], {}
        for a, V in zip(owner, hulls):
            V = np.asarray(V, float)
            links.append([V.min(axis=0).round(3).tolist(), V.max(axis=0).round(3).tolist()])
            E = ConvexHull(V).equations
            m3 |= (C @ E[:, :3].T + E[:, 3]).max(axis=1) <= mrg
            vp = pc._project(V, K, T)
            vd = -((V - T[:3, 3]) @ T[:3, :3])[:, 2]
            E2 = ConvexHull(vp).equations
            ed = (pix @ E2[:, :2].T + E2[:, 2]).max(axis=1)
            behind = dep >= float(vd.min()) - mrg
            if p['f24_hx_px']:
                m2 |= (ed <= float(p['f24_hx_px'])) & behind
            hit[a] = hit.get(a, 0) + int(((ed <= float(p['f24_ls_px'])) & behind).sum())
        if p['f24_ls']:
            acc = ctx.facts.setdefault('_f24_hx_hit', {})
            cc = ctx.facts.setdefault('_f24_hx_c', {})
            for a, n in hit.items():
                if n > acc.get(a, 0):
                    acc[a] = n
                    cc[a] = np.median(C[:, :2], axis=0)
        rm = m3 | m2
        if not rm.any() and not any(hit.values()):
            return C
        n1 = int((~rm).sum())
        ok = n1 >= max(int(p['min_points']) // 3, 1)
        rec = dict(n=len(C), vol=int(m3.sum()), sil=int((m2 & ~m3).sum()), hit=hit, c=np.median(C[:, :2], axis=0).round(3).tolist(),
                   top0=round(float(np.quantile(C[:, 2], 0.98)) - tz, 4),
                   top1=round(float(np.quantile(C[~rm, 2], 0.98)) - tz, 4) if n1 else None,
                   applied=bool(ok and rm.any() and p['f24_hx'] == 1))
        if not ctx.facts.get('_f24_hx_links'):
            ctx.facts['_f24_hx_links'] = True
            rec['links'] = links
        ctx.log('f24_hx', **rec)
        if rec['applied']:
            return C[~rm]
    except Exception as exc:
        ctx.log('f24_hx', error=f'{type(exc).__name__}: {exc}'[:160])
    return C


def _f24_ls(ctx, rack, mugs, tz):
    p = P(ctx)
    hit = ctx.facts.pop('_f24_hx_hit', None) or {}
    hc = ctx.facts.pop('_f24_hx_c', None) or {}
    if not p['f24_ls'] or ctx.facts.get('f24_ls_seen'):
        return rack, mugs, tz
    ctx.facts['f24_ls_seen'] = True
    io, sk = ctx.skills.io, ctx.skills
    done = ctx.facts.setdefault('f24_ls_arms', [])
    lifted = []
    for arm in io.arms:
        n = int(hit.get(arm, 0))
        if n < int(p['f24_ls_n']) or arm in done:
            continue
        done.append(arm)
        rec = dict(act='lift', arm=arm, n=n)
        try:
            T0 = np.asarray(io.tcp(arm), float).copy()
            up = T0.copy()
            up[2, 3] += float(p['f24_ls_dz'])
            side = up.copy()
            side[0, 3] += math.copysign(float(p['f24_ls_dx']), T0[0, 3])
            if not _ik_ok(io, arm, up):
                ctx.log('f24_ls', why='ik_up', **rec)
                continue
            c0 = io.action_count
            sk._path(arm, [up], 1)
            if float(p['f24_ls_dx']) and _ik_ok(io, arm, side):
                sk._path(arm, [side], 1)
                rec['side'] = True
            sk._hold(arm, 1, int(p['f24_ls_settle']))
            rec.update(actions=io.action_count - c0, home=T0[:3, 3].round(4).tolist(), tcp=np.asarray(io.tcp(arm))[:3, 3].round(4).tolist())
            lifted.append((arm, np.asarray(hc.get(arm, T0[:2, 3]), float)[:2].copy()))
        except Exception as exc:
            rec['error'] = f'{type(exc).__name__}: {exc}'[:160]
        ctx.log('f24_ls', **rec)
    if not lifted:
        return rack, mugs, tz
    before = [[round(float(m['center'][0]), 3), round(float(m['center'][1]), 3), round(float(m['height']), 3), round(float(m['radius']), 3)] for m in mugs]
    try:
        rack2, mugs2, tz2 = sense(ctx, 'survey_ls')
    except Exception as exc:
        ctx.log('f24_ls', act='resense', error=f'{type(exc).__name__}: {exc}'[:160])
        return rack, mugs, tz
    ctx.facts.pop('_f24_hx_hit', None)
    ctx.facts.pop('_f24_hx_c', None)
    if rack2 is not None and rack2.get('pegs'):
        rack = rack2
    spots = ctx.facts.setdefault('f24_ls_spots', [])
    for m in mugs2:
        c = np.asarray(m['center'], float)[:2]
        if any(float(np.linalg.norm(c - h)) < float(p['f24_ls_r']) for _, h in lifted):
            spots.append(c.round(4).tolist())
    ctx.log('f24_ls', act='resense', before=before, spots=spots,
            after=[[round(float(m['center'][0]), 3), round(float(m['center'][1]), 3), round(float(m['height']), 3), round(float(m['radius']), 3),
                    m.get('method')] for m in mugs2])
    return rack, mugs2, tz2


def _f24_ls_rows(ctx, mugs, rows, p):
    if ctx.facts.get('_f24_rows') != 'ls':
        return rows
    sp = ctx.facts.get('f24_ls_spots') or []
    near = [any(math.hypot(m['center'][0] - s[0], m['center'][1] - s[1]) < 0.04 for s in sp) for m in mugs]
    return [r for r in rows if near[r[3]]]


def _f24_can_pb(ctx, p):
    return ctx.remaining_actions() >= int(p['f24_gr_min_actions']) and ctx.facts.get('f24_pb', 0) < int(p['f24_gr_max'])


def _f24_flag(ctx, arm, p, ev):
    sk = ctx.skills
    io = sk.io
    if p['f24_gr_blk'] and ev.get('blocked'):
        return 'blocked'
    pm = ev.get('push_moved')
    if p['f24_gr_push'] and pm is not None and float(ev.get('push') or 0.0) >= 0.04 and pm < float(p['f24_gr_push']):
        return 'push_short'
    if p['f24_gr_probe']:
        dz = float(p['f24_gr_probe_dz'])
        T0 = io.tcp(arm).copy()
        down = T0.copy()
        down[2, 3] -= dz
        seg = sk.p['segment_max_actions']
        sk.p['segment_max_actions'] = int(p['f24_gr_probe_n'])
        err = 0.0
        try:
            sk._path(arm, [down], 0)
        except IKFailure as exc:
            d = exc.diagnostics if isinstance(exc.diagnostics, dict) else {}
            if d.get('reason') != 'servo_not_converged':
                sk.p['segment_max_actions'] = seg
                raise
            err = float(d.get('position_error') or 0.0)
        finally:
            sk.p['segment_max_actions'] = seg
        moved = float(T0[2, 3] - io.tcp(arm)[2, 3])
        ev['f24_probe'] = [round(moved, 4), round(err, 4)]
        free = moved >= dz - float(p['f24_gr_probe_tol'])
        ctx.log('f24_probe', moved=round(moved, 4), err=round(err, 4), free=bool(free))
        if free:
            return 'probe_free'
    return None


def _f24_occ(ctx, arm, tag):
    try:
        sk = ctx.skills
        r = sk.grasp_verify.jaw_occupancy(sk.io, arm, ctx.perception.wrist_views.get(arm), sk._table_z(), purpose='f24_' + tag)
        ctx.log('f24_occ', tag=tag, arm=arm, n=r.get('points'), verdict=r.get('verdict'), c=r.get('centroid_ee'))
        return r.get('points')
    except Exception as exc:
        ctx.log('f24_occ', tag=tag, arm=arm, err=str(exc)[:120])
        return None


def _plan(ctx, ban_pass):
    p = P(ctx)
    if p['f24_ls'] and p['f24_ls_first'] and ctx.facts.get('f24_ls_spots') and ctx.facts.get('f24_ls_nfirst', 0) < int(p['f24_ls_tries']):
        ctx.facts['_f24_rows'] = 'ls'
        try:
            res = _plan0(ctx, ban_pass)
        finally:
            ctx.facts['_f24_rows'] = None
        if res.status == PASS:
            ctx.facts['f24_ls_nfirst'] = ctx.facts.get('f24_ls_nfirst', 0) + 1
            ctx.log('f24_ls', act='first', kind=(res.evidence or {}).get('kind') or 'hang')
            return res
        ctx.log('f24_ls', act='first_none', cause=res.cause)
        ctx.facts['f24_ls_spots'] = []
    n_tab = len(ctx.facts.get('mugs') or [])
    if _f24_m14_on(p) and p['f24_m14_first'] and ctx.facts.get('f24_m14_fails', 0) < int(p['f24_m14_tries']) \
            and ctx.facts.get('f24_m14_nop') != n_tab:
        for mode in ('m14', 'rest'):
            ctx.facts['_f24_rows'] = mode
            try:
                res = _plan0(ctx, ban_pass)
            finally:
                ctx.facts['_f24_rows'] = None
            _f24_m14_note(ctx, p, res)
            if res.status == PASS:
                if mode == 'm14':
                    ctx.log('f24_m14', act='first', kind=(res.evidence or {}).get('kind') or 'hang')
                return res
            if mode == 'm14' and res.cause == 'no_feasible_hang':
                ctx.facts['f24_m14_nop'] = n_tab
                ctx.log('f24_m14', act='noplan', n=n_tab, pre=(res.evidence or {}).get('prestage'))
            if res.cause != 'no_feasible_hang':
                break
    res = _plan0(ctx, ban_pass)
    if _f24_m14_on(p):
        _f24_m14_note(ctx, p, res)
        res = _f24_m14_winfb(ctx, p, res, ban_pass)
    if ctx.facts.pop('_f24_big_hit', None) and not (res.status == PASS and not (res.evidence or {}).get('kind')):
        ctx.facts['_f24_big_off'] = True
        try:
            res = _plan0(ctx, ban_pass)
        finally:
            ctx.facts['_f24_big_off'] = False
        ctx.log('f24_big', act='fallback', status=res.status, cause=res.cause)
    return res


def _f24_m14_on(p):
    return bool(p['f24_m14'] and p['m14_mid'])


def _f24_m14_z0(ctx, rack, pegs, lo, hi, z0, p):
    if not (_f24_m14_on(p) and p['f24_m14_peg']):
        return z0
    gap = float(p['f24_m14_gap'])
    if hi[0]['z0'] - lo[0]['z0'] >= 0.04 or rack.get('top_z') is None:
        return z0
    top = float(rack['top_z']) - float(np.mean([g['z_mid'] for g in pegs])) < 0.5 * gap
    z1 = float(np.mean([g['z0'] for g in pegs])) + (-0.5 if top else 0.5) * gap
    if not ctx.facts.get('_f24_m14_peg_logged'):
        ctx.facts['_f24_m14_peg_logged'] = True
        ctx.log('f24_m14_peg', act='one_level', top=bool(top), z0=round(z1, 4), was=round(float(z0), 4))
    return z1


def _f24_m14_note(ctx, p, res):
    st = (res.evidence or {}).get('stats') or {}
    hit = {k: v for k, v in st.items() if str(k).startswith(('jstop_', 'jik_', 'f24_win'))}
    ban = ctx.facts.pop('_f24_m14_banhit', None)
    if hit or ban:
        ctx.log('f24_m14_filter', stats=hit, ban=ban, status=res.status, cause=res.cause)


def _f24_m14_win(ctx, m, pg, gang, p, lean=0):
    if (lean != 0 and not p['f24_m14_wl']) or ctx.facts.get('_f24_win_off'):
        return None
    h = _handle_dir(m)
    ca, sa = math.cos(math.radians(gang)), math.sin(math.radians(gang))
    g = np.array([ca * h[0] - sa * h[1], sa * h[0] + ca * h[1]])
    xr, u = np.asarray(pg['xr'], float), np.asarray(pg['u'], float)
    rel = np.asarray(m['center'][:2], float) - np.asarray(ctx.facts['rack']['pole'], float)[:2]
    if float(rel @ xr) > float(p['f24_m14_xmax']):
        return 'f24_winx'
    ang = math.degrees(math.atan2(float(-(g @ u)), float(g @ xr)))
    pad = float(p['f24_m14_pad']) if (p['f24_m14_wl'] and m.get('f24_pad')) else 0.0
    return None if float(p['f24_m14_win_lo']) + pad <= ang <= float(p['f24_m14_win_hi']) - pad else 'f24_win'


def _f24_m14_drop(ctx, c, p):
    if p['f24_m14'] and p['f24_m14_reg']:
        c = np.asarray(c, float)[:2]
        ctx.facts['f24_cls'] = [e for e in ctx.facts.get('f24_cls', []) if np.linalg.norm(c - np.asarray(e[0])) >= float(p['f24_m14_reg_r'])]


def _f24_m14_cls(ctx, mugs, p):
    if not (p['f24_m14'] and p['f24_m14_reg']):
        return
    reg = ctx.facts.setdefault('f24_cls', [])
    v2 = int(p['f24_m14_reg']) >= 2
    if v2:
        rr = float(p['f24_m14_reg_r'])
        far = lambda a, b: np.linalg.norm(np.asarray(a, float)[:2] - np.asarray(b, float)[:2]) >= rr
        orph = [e for e in reg if e[1] and all(far(e[0], m['center']) for m in mugs)]
        free = [m for m in mugs if all(far(e[0], m['center']) for e in reg) and float(m['radius']) <= float(p['f24_m14_rmax'])]
        if len(orph) == 1 and len(free) == 1 and len(mugs) <= 3:
            ctx.log('f24_m14_cls', act='moved', was=list(orph[0][0]), c=np.asarray(free[0]['center'], float)[:2].round(3).tolist(),
                    method=free[0].get('method'))
            orph[0][0] = np.asarray(free[0]['center'], float)[:2].round(4).tolist()
    for m in mugs:
        c = np.asarray(m['center'], float)[:2]
        raw = bool(_is_m14(m, p))
        e = next((e for e in reversed(reg) if np.linalg.norm(c - np.asarray(e[0])) < float(p['f24_m14_reg_r'])), None)
        if e is None and v2 and m.get('method') != 'rim_circle':
            continue
        if e is None:
            reg.append([c.round(4).tolist(), raw])
            if _f24_m14_byh(m, p):
                ctx.log('f24_m14_cls', act='height', cls=True, c=c.round(3).tolist(), r=round(float(m['radius']), 4),
                        h=round(float(m['height']), 4))
            continue
        m['f24_is14'] = bool(e[1])
        if bool(e[1]) != raw:
            ctx.log('f24_m14_cls', act='kept', cls=bool(e[1]), c=c.round(3).tolist(), r=round(float(m['radius']), 4),
                    h=round(float(m['height']), 4))


def _f24_m14_moved(ctx, mv, p, phase):
    if not (p['f24_m14'] and p['f24_m14_reg']) or phase not in ('up', 'place'):
        return
    cls = bool(_is_m14(mv['mug'], p))
    _f24_m14_drop(ctx, mv['mug']['center'], p)
    q = mv.get('dest') if mv.get('dest') is not None else mv['mug']['center']
    _f24_m14_drop(ctx, q, p)
    ctx.facts['f24_cls'].append([[round(float(q[0]), 4), round(float(q[1]), 4)], cls])


def _f24_m14_tl(ctx, m2, pg, arm, mv, p, bad):
    if bad is not None or not _f24_m14_on(p) or pg['side'] not in (2, 3):
        return bad
    if p['f24_m14_win'] and not mv.get('f24_winoff'):
        bad = _f24_m14_win(ctx, m2, pg, mv['gang'], p, mv['lean'])
    if bad is None and (float(mv['gang']), mv['gside'], mv['lean'], mv['sign']) in (_f24_m14_bans(ctx, m2, pg, arm, p, None) or ()):
        bad = 'f24_ban'
    return bad


def _f24_m14_tlp(ctx, m2, pg, arm, p, mv):
    bn = _f24_m14_bans(ctx, m2, pg, arm, p, None)
    if mv.get('f24_winoff'):
        p = dict(p, f24_m14_win=0)
    return dict(p, _grip_skip=bn) if bn else p


def _f24_m14_winfb(ctx, p, res, ban_pass):
    st = (res.evidence or {}).get('stats') or {}
    if int(p['f24_m14_win']) != 2 or res.status == PASS or res.cause != 'no_feasible_hang':
        return res
    if not any(str(k).startswith('f24_win') for k in st):
        return res
    ctx.facts['_f24_win_off'] = True
    try:
        res2 = _plan0(ctx, ban_pass)
    finally:
        ctx.facts['_f24_win_off'] = False
    if res2.status == PASS and isinstance(ctx.facts.get('next'), dict):
        ctx.facts['next']['f24_winoff'] = True
    ctx.log('f24_m14', act='win_off', status=res2.status, cause=res2.cause, kind=(res2.evidence or {}).get('kind') or 'hang')
    return res2


def _f24_m14_bans(ctx, m, pg, a, p, bn):
    if not (_f24_m14_on(p) and p['f24_m14_ban'] and pg['side'] in (2, 3)):
        return bn
    c = np.asarray(m['center'][:2], float)
    grips = {tuple(b['grip']) for b in ctx.facts.get('f24_m14_bans', [])
             if b['arm'] == a and np.linalg.norm(c - np.asarray(b['c'], float)) < float(p['f24_m14_ban'])}
    if not grips:
        return bn
    ctx.facts['_f24_m14_banhit'] = [list(g) for g in sorted(grips)]
    return set(bn or ()) | grips


def _f24_m14_fail(ctx, mv, p, phase):
    if not _f24_m14_on(p) or (mv.get('peg') or {}).get('side') not in (2, 3) or mv.get('gang') is None:
        return
    ctx.facts['f24_m14_fails'] = ctx.facts.get('f24_m14_fails', 0) + 1
    grip = (float(mv['gang']), mv['gside'], mv['lean'], mv['sign'])
    if p['f24_m14_ban']:
        ctx.facts.setdefault('f24_m14_bans', []).append(
            dict(c=[float(v) for v in mv['mug']['center'][:2]], arm=mv['arm'], grip=grip))
    ctx.log('f24_m14', act='fail', phase=phase, n=ctx.facts['f24_m14_fails'], grip=list(grip))


def _f24_m14_rows(ctx, mugs, rows, p):
    mode = ctx.facts.get('_f24_rows')
    if mode not in ('m14', 'rest') or not _f24_m14_on(p):
        return rows
    is14 = [_is_m14(m, p) for m in mugs]
    return [r for r in rows if is14[r[3]] == (mode == 'm14')]


def _f24_m14_dests(ctx, m, dests, pole, p):
    psi = float(ctx.facts['rack'].get('yaw') or 0.0)
    if math.cos(psi) < 0:
        psi += math.pi
    xr = np.array([math.cos(psi), math.sin(psi)])
    out = sorted(dests, key=lambda q: bool(float((q - pole) @ xr) > float(p['f24_m14_xmax'])))
    ctx.log('f24_m14_stage', n=len(out), first=[np.round(q, 3).tolist() for q in out[:3]])
    return out


def _f24_nf_xr(ctx, pegs):
    for g in pegs:
        if int(g['side']) in (1, -1):
            u = np.asarray(g['u'], float)[:2] * float(g['side'])
            return u / max(float(np.linalg.norm(u)), 1e-9)
    psi = float(ctx.facts['rack'].get('yaw') or 0.0)
    if math.cos(psi) < 0:
        psi += math.pi
    return np.array([math.cos(psi), math.sin(psi)])


def _f24_nf_dests(ctx, m, mugs, dests, pole, pegs, rows, p):
    xr = _f24_nf_xr(ctx, pegs)
    m_i = next(i for i, o in enumerate(mugs) if o is m)
    sides = sorted({int(r[4][0]) for r in rows if r[3] == m_i and int(r[4][0]) in (1, -1)})
    on = lambda q: any(float((q - pole) @ xr) * s > 0.0 for s in sides)
    out = sorted(dests, key=lambda q: not on(q))
    ctx.log('f24_nf', act='dests', n=len(out), n_on=int(sum(on(q) for q in out)), sides=sides,
            mug=np.round(np.asarray(m['center'], float), 3).tolist(), first=[np.round(q, 3).tolist() for q in out[:3]])
    return out


def _f24_nf_deltas(ctx, h, pegs, p):
    xr = _f24_nf_xr(ctx, pegs)
    ha = math.degrees(math.atan2(xr[0] * h[1] - xr[1] * h[0], xr[0] * h[0] + xr[1] * h[1]))
    out = []
    for k in sorted(range(-5, 7), key=abs):
        a = (ha + 30.0 * k + 180.0) % 360.0 - 180.0
        if float(p['f24_nf_lo']) <= a <= float(p['f24_nf_hi']):
            out.append(30.0 * k)
    out = out[:int(p['f24_nf_nyaw'])] or list(p['prestage_deltas'])
    ctx.log('f24_nf', act='yaw', ha=round(ha, 1), deltas=out)
    return out


def _f24_nf_end(ctx, m, p, pst, done, on, far, spots, c, h):
    if not on:
        return None
    ho = None
    if (p['f24_nf_ho'] and far is not None and not ctx.facts.get('f24_nf_ho')
            and ctx.remaining_actions() >= int(p['f24_nf_ho_min'])):
        ho = _f24_nf_handover(ctx, m, p, far, spots, c, h)
    ctx.log('f24_nf', act='handover' if ho else 'none', far=far, dest=None if ho is None else ho['dest'],
            arm=None if ho is None else ho['arm'], left=ctx.remaining_actions(), pre=dict(pst))
    if ho is not None:
        ctx.facts['f24_nf_ho'] = 1
        done.append(ho['dest'])
    return ho


def _f24_nf_handover(ctx, m, p, far, spots, c, h):
    io = ctx.skills.io
    arms = list(io.arms)
    if len(arms) < 2:
        return None
    bs = [io.base_transform(a)[:3, 3][:2] for a in arms[:2]]
    mid = (bs[0] + bs[1]) / 2.0
    ax = (bs[1] - bs[0]) / max(float(np.linalg.norm(bs[1] - bs[0])), 1e-9)
    if abs(float((c - mid) @ ax)) <= float(p['f24_nf_ho_r']):
        return None
    cand = [q for q in spots if abs(float((q - mid) @ ax)) <= float(p['f24_nf_ho_r'])]
    cand.sort(key=lambda q: float(np.linalg.norm(q - np.asarray(far[0], float))))
    deadline = time.monotonic() + float(p['f24_nf_ho_dl'])
    for dest in cand:
        for dd in dict.fromkeys([float(far[1]), 0.0]):
            d = math.radians(dd)
            for ra in arms:
                b = io.base_transform(ra)[:3, 3][:2]
                v = b - c
                v = v / max(np.linalg.norm(v), 1e-9)
                for lean, ga, sign in [(ln, ga, sg) for ln in p['prestage_leans']
                                       for ga in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0) for sg in (1, -1)]:
                    gdir = _Rz(math.radians(ga))[:2, :2] @ v
                    if float(np.dot(gdir, h)) > math.cos(math.radians(50)):
                        continue
                    if time.monotonic() > deadline:
                        return None
                    P_ = _restage_poses(ctx, m, gdir, sign, d, p, dest, lean)
                    try:
                        q = _solve_from(io, ra, P_['pre'], io.joints(ra))
                        q = _solve_from(io, ra, P_['grasp'], q)
                        q = _solve_from(io, ra, P_['lift'], q)
                        okc = True
                        for T in P_['turn'] + [P_['place'], P_['up']]:
                            q2 = _solve_from(io, ra, T, q)
                            if float(np.max(np.abs(q2 - q))) > 1.2:
                                okc = False
                                break
                            q = q2
                    except IKFailure:
                        okc = False
                    if okc:
                        return dict(kind='reorient', mug=m, arm=ra, gdir=np.round(gdir, 4).tolist(), sign=sign, delta=dd,
                                    dest=dest.round(4).tolist(), lean=lean, key=f'pre:{np.round(c, 2).tolist()}',
                                    hang=dict(arm=far[2], peg=far[3], gang=far[4]), f24_handover=True)
    return None


def _f24_m14_deltas(p):
    st = float(p['f24_m14_dstep'])
    if st <= 0:
        return p['prestage_deltas']
    out, k = [0.0], 1
    while k * st <= 180.0 + 1e-6:
        out.append(k * st)
        if k * st < 180.0 - 1e-6:
            out.append(-k * st)
        k += 1
    return out


def _f24_big(ctx, mugs, rows, p, zall):
    if not (p['f24_s2'] and p['f24_big']) or ctx.facts.get('_f24_big_off'):
        return rows
    used = ctx.facts.get('used_pegs', [])
    low_r = [float(r) for key, r in ctx.facts.get('f24_pm', [])
             if float(key[1]) <= zall + 0.05 and any(_same_peg(key, u) for u in used)]
    out, cut = [], []
    for row in rows:
        r, key = float(mugs[row[3]]['radius']), row[4]
        low = int(key[0]) not in (2, 3) and float(key[1]) <= zall + 0.05
        bad = low and ((p['f24_big_r'] and r >= float(p['f24_big_r'])) or
                       (p['f24_big_sum'] and any(r + q >= float(p['f24_big_sum']) for q in low_r)))
        (cut if bad else out).append(row)
    if cut:
        ctx.facts['_f24_big_hit'] = True
        ctx.log('f24_big', act='exclude', n=len(cut), left=len(out), low_r=[round(q, 4) for q in low_r],
                mugs=sorted({round(float(mugs[r_[3]]['radius']), 4) for r_ in cut}))
    return out


def _f24_bk_note(ctx, pend, mugs):
    p = P(ctx)
    if not (p['f24_s2'] and p['f24_bk']):
        return
    n, n_prev, nexp = len(mugs), ctx.facts.get('f24_n_prev'), int(p['expected_mugs'])
    ver = ctx.facts.setdefault('f24_ver', [])
    ctx.facts['f24_last'] = None
    if pend is not None and n_prev is not None:
        drop = n == n_prev - 1
        if drop and not any(_same_peg(pend['key'], v) for v in ver):
            ver.append(tuple(pend['key']))
        if not drop:
            ctx.facts['f24_last'] = tuple(pend['key'])
        ctx.log('f24_bk', act='release', peg=list(pend['key']), n_prev=n_prev, n=n, drop=drop, ver=[list(v) for v in ver])
    if ver and n <= nexp and n > nexp - len(ver):
        ctx.log('f24_bk', act='reset', n=n, ver=[list(v) for v in ver])
        del ver[:]
    ctx.facts['f24_n_prev'] = n


def _f24_bk_order(ctx, unver, same):
    p = P(ctx)
    if not (p['f24_s2'] and p['f24_bk']):
        return unver
    ver, last = ctx.facts.get('f24_ver', []), ctx.facts.get('f24_last')
    out = [u for u in unver if not any(same(u, v) for v in ver)]
    if last is not None:
        out.sort(key=lambda u: not same(u, last))
    if [tuple(u) for u in out] != [tuple(u) for u in unver]:
        ctx.log('f24_bk', act='order', was=[list(u) for u in unver], now=[list(u) for u in out])
    return out


API_TC_PROMPT = (
    'Image: the wrist camera of a robot arm. The black gripper fingers hold a mug by its rim; the robot is hanging the '
    'mug by its handle on a wooden branch (a round wooden stick) of a mug tree. Look at the mug handle (the loop on the '
    'side of the mug) and the wooden branch next to it.\n'
    'Is the branch threaded THROUGH the handle loop, i.e. does the branch pass through the hole between the handle and '
    'the mug body, so that the mug would hang on the branch when released?\n'
    'Answer one of:\n'
    '- "through": the branch clearly passes through the handle hole;\n'
    '- "over": the branch passes above the top of the handle loop (the handle is below the branch, not hooked);\n'
    '- "under": the branch passes below the handle loop;\n'
    '- "beside": the branch is next to the handle or the mug body but not through the hole;\n'
    '- "not_visible": the handle or the branch cannot be seen well enough.\n'
    'Give "confidence": "high" only if you are sure.\n'
    'Return JSON: {"answer": "through" | "over" | "under" | "beside" | "not_visible", "confidence": "high" | "low", '
    '"reason": "<short>"}')


def _tc_ask(ctx, arm, p, ev, k):
    rec = dict(arm=arm, k=k)
    n = ctx.facts.get('_api_tc_calls', 0)
    t0 = ctx.facts.setdefault('_tc_t0', time.monotonic())
    if n >= int(p['api_tc_max_calls']) or time.monotonic() - t0 > float(p['api_tc_wall_s']):
        rec['skip'] = 'budget'
        ctx.log('api_tc', **rec)
        return None
    ans = None
    try:
        f = ctx.perception._new_frame(f'tcheck_{arm}_{k}', wrist=arm)
        path = f['directory'] / 'rgb.png'
        ctx.facts['_api_tc_calls'] = n + 1
        t1 = time.monotonic()
        a = ctx.agent.ask('hang_thread_check', API_TC_PROMPT, images=[str(path)], schema={'type': 'object', 'required': ['answer']})
        ans = str(a.get('answer', '')).strip().lower()
        conf = str(a.get('confidence', 'high')).strip().lower()
        rec.update(frame=f['frame'], dt=round(time.monotonic() - t1, 1), ans=ans, conf=conf, reason=str(a.get('reason', ''))[:120])
        if ans not in ('through', 'over', 'under', 'beside', 'not_visible'):
            ans = None
        elif ans != 'through' and conf != 'high' and not (p['api_tc_low'] and ans in ('over', 'under', 'beside')):
            ans = 'unsure_' + ans
    except Exception as exc:
        rec['fail'] = f'{type(exc).__name__}: {exc}'[:160]
        ans = None
    ctx.log('api_tc', **rec)
    ev.setdefault('tc', []).append(ans)
    return ans


def _thread_check(ctx, arm, poses, mv, p, ev, off):
    sk, io = ctx.skills, ctx.skills.io
    lat = list(p['api_tc_lat'] or [])
    for k in range(int(p['api_tc_retries']) + 1 + len(lat)):
        ans = _tc_ask(ctx, arm, p, ev, k)
        redo = ('over', 'under') + (('beside',) if p['api_tc_beside_dz'] is not None or p['api_tc_putback'] else ())
        lat_d = None
        if lat and ans in ('over', 'under', 'beside') and ctx.remaining_actions() >= 150:
            lat_d = float(lat.pop(0))
        if lat_d is not None:
            ans = 'lat'
            redo = redo + ('lat',)
        if p['api_tc_nv'] and p['api_tc_putback'] and ans in ('not_visible', 'unsure_not_visible'):
            ans = 'not_visible'
            redo = redo + ('not_visible',)
        if p['api_tc_putback'] and ans in redo and ans != 'lat' and ctx.facts.get('_tc_pb', 0) < int(p['api_tc_pb_max']) \
                and ctx.remaining_actions() >= 150:
            ctx.facts['_tc_pb'] = ctx.facts.get('_tc_pb', 0) + 1
            return 'putback'
        if ans == 'not_visible':
            return
        if ans not in redo or (k >= int(p['api_tc_retries']) and ans != 'lat'):
            return
        if ctx.remaining_actions() < 60:
            return
        if ans == 'lat':
            dz = 0.0
            off2 = off + lat_d * np.asarray(ev['zf'], float)
        else:
            dz = float(p['api_tc_beside_dz']) if ans == 'beside' else float(p['api_tc_dz']) * (1.0 if ans == 'over' else -1.0)
            off2 = off + np.array([0.0, 0.0, dz])
        sh = lambda T, o=off2: _T(T[:3, :3], T[:3, 3] + o)
        seg0 = sk.p['segment_max_actions']
        sk.p['segment_max_actions'] = int(p['insert_max_actions'])
        try:
            sk._path(arm, [_T(poses['prein'][:3, :3], poses['prein'][:3, 3] + off)], 0)
            sk._path(arm, [sh(poses['prein'])], 0)
            if p['ins_slow']:
                _slow_path(ctx, arm, sh(poses['insert']), float(p['ins_slow']))
            sk._path(arm, [sh(poses['insert'])], 0)
            try:
                sk._path(arm, [sh(poses['settle'])], 0)
            except IKFailure:
                pass
            pu = np.asarray(mv['peg']['u'], float)
            d3 = -np.array([pu[0], pu[1], float(mv['peg']['slope'])])
            d3 /= np.linalg.norm(d3)
            s0 = sh(poses['settle'])[:3, 3]
            dpush = float(ev.get('push') or 0.0)
            if dpush > 0.003:
                sk.p['segment_max_actions'] = int(p['push_max_actions'] or p['insert_max_actions'])
                try:
                    sk._path(arm, [_T(poses['settle'][:3, :3], s0 + d3 * dpush)], 0)
                except IKFailure:
                    pass
            dl = io.tcp(arm)[:3, 3] - s0 + np.array([0.0, 0.0, dz])
            if ans == 'lat':
                dl = io.tcp(arm)[:3, 3] - poses['settle'][:3, 3]
            for key in ('back', 'retreat'):
                poses[key] = poses['_' + key + '0'].copy()
                poses[key][:3, 3] += dl
            ev.setdefault('tc_redo', []).append(dict(ans=ans, dz=dz, moved=round(float((io.tcp(arm)[:3, 3] - s0) @ d3), 4)))
            ctx.log('api_tc_redo', ans=ans, dz=dz, moved=ev['tc_redo'][-1]['moved'])
            if ans == 'lat':
                ev['tc_redo'][-1]['lat'] = round(lat_d, 4)
                off = off2
        except IKFailure as exc:
            ev.setdefault('tc_redo', []).append(dict(ans=ans, fail=str(exc.diagnostics)[:80]))
            return
        finally:
            sk.p['segment_max_actions'] = seg0


def _peg_pts(mv, ctx, s0=0.03, n=24):
    peg, pole = mv['peg'], ctx.facts['rack']['pole']
    u = np.asarray(peg['u'], float)
    ss = np.linspace(s0, float(peg['tip_r']), n)
    return np.c_[pole[0] + ss * u[0], pole[1] + ss * u[1], peg['z0'] + peg['slope'] * ss]


def _proj(X, K, T):
    cam = ((np.asarray(X, float) - T[:3, 3]) @ T[:3, :3]) * np.array([1., -1., -1.])
    px = cam @ K.T
    return px[:, :2] / np.maximum(px[:, 2:], 1e-4)


def _line_off(c, a, b):
    """Signed perpendicular pixel distance of c from the image line a-b, and the along-line coordinate."""
    dv = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    nv = np.array([-dv[1], dv[0]])
    return float((c - a) @ nv), float((c - a) @ dv), nv


def _hull_hole(m, W, H, dil=2):
    from scipy.spatial import ConvexHull
    from PIL import Image, ImageDraw
    lab, n = ndimage.label(m)
    m = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
    ys, xs = np.nonzero(m)
    pts = np.c_[xs, ys].astype(float)
    im = Image.new('L', (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(pts[i]) for i in ConvexHull(pts).vertices], fill=1)
    hole = (np.asarray(im) > 0) & ~ndimage.binary_dilation(m, iterations=dil)
    return ndimage.binary_opening(hole, iterations=3), int(m.sum())


def _largest(mask, min_px):
    lab, n = ndimage.label(mask)
    if not n:
        return None
    sz = ndimage.sum(mask, lab, range(1, n + 1))
    j = int(np.argmax(sz))
    return (lab == j + 1) if sz[j] >= min_px else None


def _depth_opening(depth, hp, p, rec):
    """Handle opening from the ft7 wrist depth: the held mug + fingers are the near layer (< wa_near_m); the opening
    is background enclosed by it (fill holes), away from the image border; the component nearest the predicted
    opening pixel hp wins."""
    d = np.asarray(depth, float).squeeze()
    near = np.isfinite(d) & (d > 0.01) & (d < float(p['wa_near_m']))
    near = ndimage.binary_closing(near, iterations=1)
    hole = ndimage.binary_fill_holes(near) & ~near
    hole = ndimage.binary_opening(hole, iterations=3)
    lab, n = ndimage.label(hole)
    best = None
    for j in range(1, n + 1):
        m = lab == j
        px = int(m.sum())
        if px < p['wa_min_hole_px'] or px > p['wa_max_hole_px']:
            continue
        cy, cx = ndimage.center_of_mass(m)
        dist = float(np.hypot(cx - hp[0], cy - hp[1])) if np.all(np.isfinite(hp)) else 0.0
        if best is None or dist < best[0]:
            best = (dist, m, px)
    if best is None:
        raise ValueError(f'depth_no_opening(n={n})')
    rec.update(hole_px=best[2], depth_dist=round(best[0], 1))
    return best[1]


def _opening(ctx, rgb, p, rec, depth=None, hp=None):
    """Handle opening mask in the holding-wrist image."""
    H, W = rgb.shape[:2]
    if p['wa_depth_first'] and depth is not None and hp is not None:
        try:
            return _depth_opening(depth, hp, p, rec), 'depth'
        except ValueError as exc:
            rec['depth_fail'] = str(exc)
    sam = _sam3(ctx)
    hd = [d for d in sam.detect(rgb, list(p['wa_prompts']), min_score=float(p['wa_low_score'])) if d['px'] >= p['wa_min_handle_px']]
    tiers = []
    if hd and hd[0]['score'] >= p['wa_min_score']:
        tiers.append(('handle', hd[0]))
    if p['wa_mug_tier']:
        md = [d for d in sam.detect(rgb, ['mug'], min_score=0.1) if d['px'] >= 5000]
        if md:
            tiers.append(('mug', md[0]))
    if hd and hd[0]['score'] < p['wa_min_score'] and p['wa_low_tier']:
        tiers.append(('handle_low', hd[0]))
    tried = []
    for name, d in tiers:
        if name == 'mug':
            m = d['mask']
            hole = ndimage.binary_fill_holes(m) & ~m
            hole = ndimage.binary_opening(hole, iterations=3)
            hole[:3], hole[-3:], hole[:, :3], hole[:, -3:] = False, False, False, False
        else:
            hole, _ = _hull_hole(d['mask'], W, H)
        h = _largest(hole, p['wa_min_hole_px'])
        if h is not None and h.sum() > p['wa_max_hole_px']:
            h = None
        if h is None and p['wa_hull_centroid'] and name != 'mug':
            lab, n = ndimage.label(d['mask'])
            mm = lab == (1 + int(np.argmax(ndimage.sum(d['mask'], lab, range(1, n + 1)))))
            from scipy.spatial import ConvexHull
            from PIL import Image, ImageDraw
            ys, xs = np.nonzero(mm)
            pts = np.c_[xs, ys].astype(float)
            im = Image.new('L', (W, H), 0)
            ImageDraw.Draw(im).polygon([tuple(pts[i]) for i in ConvexHull(pts).vertices], fill=1)
            h = np.asarray(im) > 0
            name = name + '_hull'
        tried.append(f"{name}:{d['score']:.2f}")
        if h is not None:
            rec.update(score=round(float(d['score']), 3), hole_px=int(h.sum()))
            return h, name
    rec['tried'] = tried
    raise ValueError('no_handle' if not tiers else 'no_opening')


def _wrist_align(ctx, arm, mv, p, ev, stage, use_stick=False):
    """Own-wrist closed loop (pure image geometry + SAM3): the held mug is rigid in the holding wrist camera and the
    branch line is invariant under the slide along the branch, so the branch passes through the handle opening iff its
    image line passes through the opening. Opening = convex hull of the SAM3 handle mask minus the handle. Returns the
    world hand shift (perpendicular to the branch, minimum norm) that puts the projected branch line through the
    opening centroid, or None."""
    rec = dict(stage=stage)
    try:
        f = ctx.perception._new_frame(f'wa_{stage}_{arm}', wrist=arm)
        K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
        rgb = np.asarray(f['rgb'])
        H, W = rgb.shape[:2]
        P3 = _peg_pts(mv, ctx)
        uv = _proj(P3, K, T)
        hp = _proj((ctx.skills.io.tcp(arm)[:3, 3] - np.asarray(ev['rel'], float))[None], K, T)[0]
        a, b = uv[0], uv[-1]
        hole, rec['src'] = _opening(ctx, rgb, p, rec, depth=f.get('depth'), hp=hp)
        lab, n = ndimage.label(hole)
        j = 0
        cy, cx = ndimage.center_of_mass(lab == j + 1)
        c = np.array([cx, cy])
        if use_stick:
            sd = [d for d in _sam3(ctx).detect(rgb, ['wooden stick'], min_score=0.3) if d['px'] >= p['wa_stick_px']]
            for d in sd:
                ys2, xs2 = np.nonzero(d['mask'])
                q = np.c_[xs2, ys2].astype(float)
                off = np.array([_line_off(x, a, b)[0] for x in q[::7]])
                if np.median(np.abs(off)) < 40:
                    mu = q.mean(0)
                    w, V = np.linalg.eigh(np.cov((q - mu).T))
                    dv = V[:, -1] * np.sign(V[:, -1] @ (b - a))
                    rec['stick'] = dict(px=int(d['px']), med_off=round(float(np.median(off)), 1),
                                        ang=round(math.degrees(math.atan2(dv[1], dv[0]) - math.atan2(*(b - a)[::-1])), 1))
                    a, b = mu, mu + 100 * dv
                    break
        perp, along, _ = _line_off(c, a, b)
        rec.update(c=[round(cx, 1), round(cy, 1)], perp_px=round(perp, 1), along_px=round(along, 1))
        rec['pred'] = hp.round(1).tolist()
        if abs(perp) > p['wa_max_perp_px'] or (np.all(np.isfinite(hp)) and np.linalg.norm(c - hp) > p['wa_max_along_px']):
            raise ValueError('opening_far')
        pu = np.asarray(mv['peg']['u'], float)
        d3 = np.array([pu[0], pu[1], float(mv['peg']['slope'])])
        d3 /= np.linalg.norm(d3)
        e1 = np.cross(d3, [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(e1, d3)
        def g(dl):
            uv2 = _proj(P3 - dl, K, T)
            a2, b2 = a + (uv2[0] - uv[0]), b + (uv2[-1] - uv[-1])
            return _line_off(c, a2, b2)[0]
        h = 0.001
        J = np.array([(g(h * e) - perp) / h for e in (e1, e2)])
        if np.linalg.norm(J) < 1e3:
            raise ValueError('weak_jacobian')
        dl = -perp * float(p['wa_gain']) * (J[0] * e1 + J[1] * e2) / float(J @ J)
        nrm = float(np.linalg.norm(dl))
        rec.update(J=J.round(0).tolist(), dl=dl.round(4).tolist(), mm=round(1000 * nrm, 1))
        if nrm > p['wa_max']:
            dl *= p['wa_max'] / nrm
            rec['clipped'] = True
        if nrm < p['wa_min']:
            rec['skip'] = 'small'
            ctx.log('wrist_align', **rec)
            ev.setdefault('wa', []).append(rec)
            return None
        ctx.log('wrist_align', **rec)
        ev.setdefault('wa', []).append(rec)
        return dl
    except Exception as exc:
        rec['fail'] = f'{type(exc).__name__}: {exc}'[:120]
        ctx.log('wrist_align', **rec)
        ev.setdefault('wa', []).append(rec)
        return None


def _rim_meas(ctx, arm, mug, p):
    """Rim height of ``mug`` from one own-wrist frame at the pre-grasp hover (ft7 depth back-projected): q-rim_q of the
    cloud z in the rim band around the survey circle (handle sector excluded), optionally relative to the table ring
    median in the same frame. Returns (top_z, rec)."""
    f = ctx.perception._new_frame(f'rim_{arm}', wrist=arm)
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    d = np.asarray(f['depth'], float)[::2, ::2]
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]] * 2
    ok = np.isfinite(d) & (d > 0.03) & (d < 0.8)
    u, v, d = u[ok].astype(float), v[ok].astype(float), d[ok]
    cam = np.c_[(u - K[0, 2]) / K[0, 0] * d, -(v - K[1, 2]) / K[1, 1] * d, -d]
    X = cam @ T[:3, :3].T + T[:3, 3]
    c = np.asarray(mug['center'], float)
    r = float(mug['radius'])
    tz = float(ctx.facts['table_z'])
    dx, dy = X[:, 0] - c[0], X[:, 1] - c[1]
    rh = np.hypot(dx, dy)
    z0 = float(mug['top_z'])
    band = (rh > r + p['rl_band'][0]) & (rh < r + p['rl_band'][1]) & (X[:, 2] > z0 + p['rl_zwin'][0]) & (X[:, 2] < z0 + p['rl_zwin'][1])
    if mug.get('handle_dir') and p['rl_handle_excl']:
        h = np.asarray(mug['handle_dir'], float)
        cosang = (dx * h[0] + dy * h[1]) / np.maximum(rh, 1e-6)
        band &= cosang < math.cos(math.radians(float(p['rl_handle_excl'])))
    ring = (rh > r + p['rl_table_band'][0]) & (rh < r + p['rl_table_band'][1]) & (np.abs(X[:, 2] - tz) < 0.02)
    rec = dict(frame=f['frame'], n_band=int(band.sum()), n_ring=int(ring.sum()), head_top=round(z0, 4))
    if band.sum() < int(p['rl_min_pts']):
        raise ValueError(f'rim_pts {int(band.sum())}')
    rim = float(np.quantile(X[band, 2], float(p['rl_q'])))
    rec['rim_abs'] = round(rim, 4)
    top = rim
    if ring.sum() >= int(p['rl_min_pts']):
        tw = float(np.median(X[ring, 2]))
        rec['table_w'] = round(tw, 4)
        if p['rl_rel']:
            top = tz + (rim - tw)
    rec['top'] = round(top, 4)
    rec['d_mm'] = round(1000 * (top - z0), 1)
    return top, rec


def _rim_replan(ctx, arm, mv, p, poses, geo, ev):
    """rim_look: re-plan the demo-route poses of the current option with the wrist-measured rim; any failure (no
    measurement, small change, IK) keeps the planned poses."""
    io = ctx.skills.io
    try:
        top, rec = _rim_meas(ctx, arm, mv['mug'], p)
    except Exception as exc:
        rec = dict(fail=f'{type(exc).__name__}: {exc}'[:100])
        ctx.log('rim_look', **rec)
        ev['rim'] = rec
        return poses, geo, ev
    dz = top - float(mv['mug']['top_z'])
    if p['rim_look'] == 'log' or not (float(p['rl_thr']) <= abs(dz) <= float(p['rl_max'])):
        rec['apply'] = False
    else:
        m2 = dict(mv['mug'], top_z=top, height=top - float(ctx.facts['table_z']))
        poses2, geo2 = _poses(ctx, m2, mv['peg'], arm, mv['lean'], mv['sign'], mv['gside'], mv['s_ins'], p, mv['gang'], mv['dz'])
        bad = next((k for k in ('grasp', 'lift', 'turn', 'above', 'prein', 'insert', 'back') if not _ik_ok(io, arm, poses2[k])), None)
        if bad is None and not all(_ik_ok(io, arm, T) for T in _interp(poses2['lift'], poses2['turn'], 3)):
            bad = 'turnpath'
        if bad is None and poses2['insert'][2, 3] < ctx.facts['table_z'] + p['hand_min_z']:
            bad = 'low'
        if bad is not None:
            rec.update(apply=False, ik=bad)
        else:
            rec['apply'] = True
            mv['mug'] = m2
            poses, geo = poses2, geo2
            ev = dict(ev, goals={k: v[:3, 3].round(4).tolist() for k, v in poses.items()}, **geo)
    ctx.log('rim_look', **rec)
    ev['rim'] = rec
    return poses, geo, ev


def _hd_peak(dx, dy, sel, p):
    if int(sel.sum()) < int(p['hdl_minp']):
        return None
    a = np.degrees(np.arctan2(dy[sel], dx[sel]))
    H = np.histogram(a, bins=72, range=(-180, 180))[0].astype(float)
    Hs = sum(np.roll(H, k) for k in range(-2, 3))
    pk = int(np.argmax(Hs)) * 5 - 180 + 2.5
    k = np.abs((a - pk + 180) % 360 - 180) < 25
    v = np.array([np.cos(np.radians(a[k])).mean(), np.sin(np.radians(a[k])).mean()])
    return v / max(np.linalg.norm(v), 1e-9)


def _hd_refit(X, c, r, top, tol):
    rh = np.hypot(X[:, 0] - c[0], X[:, 1] - c[1])
    band = (np.abs(X[:, 2] - top) < tol) & (rh < r + 0.02)
    if band.sum() >= 80:
        P_ = X[band, :2]
        sol = np.linalg.lstsq(np.c_[2 * P_, np.ones(len(P_))], (P_ ** 2).sum(1), rcond=None)[0]
        c2 = sol[:2]
        r2 = math.sqrt(max(sol[2] + c2 @ c2, 1e-6))
        if np.linalg.norm(c2 - c) < 0.02 and abs(r2 - r) < 0.012:
            return c2, r2
    return c, r


def _hd_meas(ctx, arm, mug, p):
    """Handle direction of ``mug`` from one own-wrist frame at the pre-grasp hover: (around survey rim, around wrist rim)."""
    f = ctx.perception._new_frame(f'hdl_{arm}', wrist=arm)
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    d = np.asarray(f['depth'], float)[::2, ::2]
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]] * 2
    ok = np.isfinite(d) & (d > 0.03) & (d < 0.8)
    u, v, d = u[ok].astype(float), v[ok].astype(float), d[ok]
    X = np.c_[(u - K[0, 2]) / K[0, 0] * d, -(v - K[1, 2]) / K[1, 1] * d, -d] @ T[:3, :3].T + T[:3, 3]
    c, r, tz = np.asarray(mug['center'], float), float(mug['radius']), float(ctx.facts['table_z'])
    out = dict(frame=f['frame'])
    for name, top in (('s', float(mug['top_z'])), ('w', None)):
        if top is None:
            rh = np.hypot(X[:, 0] - c[0], X[:, 1] - c[1])
            near = (rh < r + 0.015) & (X[:, 2] > tz + 0.01) & (X[:, 2] < tz + 0.2)
            if near.sum() < 200:
                out[name] = None
                continue
            top = float(np.quantile(X[near, 2], 0.98))
            out['top_w'] = round(top, 4)
        c2, r2 = _hd_refit(X, c, r, top, 0.008 if name == 's' else 0.006)
        out['refit_' + name] = bool(c2 is not c)
        dx, dy = X[:, 0] - c2[0], X[:, 1] - c2[1]
        rh = np.hypot(dx, dy)
        sel = (rh > r2 + p['hdl_rin']) & (rh < r2 + p['hdl_rout']) & (X[:, 2] > tz + p['hdl_zlo'] * (top - tz)) & (X[:, 2] < top)
        out[name] = _hd_peak(dx, dy, sel, p)
    return out


def _ang(a, b):
    return abs((math.degrees(math.atan2(a[1], a[0]) - math.atan2(b[1], b[0])) + 180) % 360 - 180)


def _hd_replan(ctx, arm, mv, p, poses, geo, ev):
    """hd_look: (poses, geo, ev) to go on with (re-planned from the wrist handle when it fires), or None = abort."""
    io, sk = ctx.skills.io, ctx.skills
    mug = mv['mug']
    try:
        o = _hd_meas(ctx, arm, mug, p)
    except Exception as exc:
        o = dict(fail=f'{type(exc).__name__}: {exc}'[:100])
    h0 = _handle_dir(mug)
    rec = dict(frame=o.get('frame'), plan=np.round(h0, 3).tolist(), fail=o.get('fail'))
    s_, w_ = o.get('s'), o.get('w')
    if s_ is not None:
        rec.update(s=np.round(s_, 3).tolist(), d_plan=round(_ang(s_, h0), 1))
    if w_ is not None:
        rec.update(w=np.round(w_, 3).tolist(), d_sw=round(_ang(s_, w_), 1) if s_ is not None else None)
    fire = s_ is not None and w_ is not None and _ang(s_, w_) < float(p['hdl_agree']) and _ang(s_, h0) > float(p['hdl_fire']) \
        and (o.get('refit_s') or not p['hdl_need_refit'])
    rec['fire'] = bool(fire)
    if not fire:
        ctx.log('hd_look', **rec)
        ev['hdl'] = rec
        return poses, geo, ev
    hd = (np.asarray(s_) + np.asarray(w_))
    hd = (hd / np.linalg.norm(hd)).tolist()
    ctx.facts.setdefault('hd_fix', []).append((list(mug['center']), hd))
    m2 = dict(mug, handle_dir=hd, handle_src='wrist_fix')
    pg = mv['peg']
    zall = min(g['z_mid'] for g in ctx.facts['rack']['pegs'])
    top = pg['z_mid'] > zall + 0.05
    signs = ((p['signs_top_by_arm'] or {}).get(arm) if top else None) or p['signs_by_arm'].get(arm, (1, -1))
    stats = {}
    got = None
    if _plate_ok(ctx, m2, pg, p, p['plate_clear']):
        got = _demo_option(ctx, m2, pg, arm, p, _gangs(p, arm, not top), p['leans_top'] if top else p['leans'], signs, mv['dz'],
                           time.monotonic() + 30.0, stats)
    rec['stats'] = stats
    if got is None:
        rec['apply'] = False
        ctx.log('hd_look', **rec)
        ev['hdl'] = rec
        return None
    nxt, geo2 = got
    for k in ('mug', 'lean', 'sign', 'gside', 's_ins', 'gang'):
        mv[k] = nxt[k]
    mv['peg'] = pg = nxt['peg']
    poses2, geo2 = _poses(ctx, m2, pg, arm, mv['lean'], mv['sign'], mv['gside'], mv['s_ins'], p, mv['gang'], mv['dz'])
    rec.update(apply=True, gang=mv['gang'], lean=mv['lean'], sign=mv['sign'], gside=mv['gside'])
    ctx.log('hd_look', **rec)
    _slerp_path(ctx, arm, poses2['pre'], float(p['pregrasp_grip']))
    ev = dict(ev, goals={k: v[:3, 3].round(4).tolist() for k, v in poses2.items()}, hdl=rec, **geo2)
    return poses2, geo2, ev


def _gp_probe(ctx, arm, tag):
    try:
        sk = ctx.skills
        r = sk.grasp_verify.jaw_occupancy(sk.io, arm, ctx.perception.wrist_views.get(arm), sk._table_z(), purpose='gp_' + tag)
        ctx.log('gp_probe', tag=tag, arm=arm, n=r.get('points'), c=r.get('centroid_ee'), cw=r.get('centroid_world'), tcp_z=r.get('tcp_z'), verdict=r.get('verdict'))
    except Exception as exc:
        ctx.log('gp_probe_err', err=str(exc)[:120])


def _capture(ctx, arm, stage, mv, head=True):
    """Instrumentation only (no actions, not used for control): save holding-wrist (+ head) frames."""
    io = ctx.skills.io
    for w in ((arm, None) if head else (arm,)):
        try:
            f = ctx.perception._new_frame(f'cap_{stage}_{w or "head"}', wrist=w)
            ctx.log('capture', stage=stage, view=w or 'head', frame=f['frame'], tcp=io.tcp(arm).round(5).tolist(),
                    T_cam=np.asarray(f['T_world_camera']).round(5).tolist(), K=np.asarray(f['K']).round(3).tolist(),
                    **json.loads(json.dumps(dict(peg=mv['peg'], pole=ctx.facts['rack']['pole'], mug=mv['mug']), default=_plain)))
        except Exception as exc:
            ctx.log('capture', stage=stage, view=w or 'head', error=f'{type(exc).__name__}: {exc}'[:120])


def _put_back(ctx, arm, poses, p):
    """Holding the mug after a failed carry: undo the turn over the grasp spot, lower, open."""
    sk = ctx.skills
    try:
        _slerp_path(ctx, arm, poses['lift'], 0, max_deg=float(p['turn_step_deg']))
        down = poses['grasp'].copy()
        down[2, 3] += 0.012
        sk._path(arm, [down], 0)
        sk._hold(arm, 1, p['open_settle'])
        sk._path(arm, [poses['pre']], 1)
        return 'placed'
    except IKFailure:
        sk._hold(arm, 1, p['open_settle'])
        return 'dropped'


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
    return NodeResult(PASS if ctx.facts.get('next') else FAIL, None if ctx.facts.get('next') else 'no_move')


def build_graph(ctx):
    nodes = dict(
        survey=Node('survey', survey, postcondition='mug tree and table mugs observed by depth'),
        plan=Node('plan', plan, postcondition='IK-feasible grasp + branch insertion, or none'),
        dispatch=Node('dispatch', dispatch, postcondition='a move is pending'),
        execute=Node('execute', execute, postcondition='mug slid onto a branch and released; arm home'),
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
                 description='depth survey -> rim grasp opposite the handle -> yaw -> slide onto branch -> release')
