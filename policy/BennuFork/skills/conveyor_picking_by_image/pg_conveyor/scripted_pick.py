import math
import numpy as np
from .controller import ActionError, slerp
from .rigid import rotation
from . import scene as S

DEFAULTS = dict(
    theta=45.,
    theta_basket=20.,
    psi_basket=30.,
    roll_basket=90.,
    basket_overshoot=0.015,
    basket_standoff=0.06,
    theta_drop=15., psi_drop=-45.,
    park_height=0.08,
    hang_margin=0.03,
    hover=0.15,
    high=0.24,
    wait_back=0.06,
    pick_wrist_x=-0.36,
    pick_x_max=-0.24,
    catch_lead=0.18,
    catch_x_min=0.10, catch_x_max=0.42,
    basket_lift=0.03,
    park=(-0.10, -0.12),
    raise_=0.12, raise_min=0.08, raise_basket_step=0.004,
    drop_dy=0.08,
    drop_side=1,
    drop_clearance=0.03,
    pad_margin=0.008, psi_easy=50., min_tcp_above_belt=0.010, pad_cover=0.028,
    commit_window=60,
    empty_open=0.06,
    partial_lift_min=0.03,
    lift_steps_max=40,
    band_lo=0.55, band_hi=0.65, band_min_height=0.04,
    ring_engage=0.005,
    raise_step=0.006, raise_rot_step=3., lift_step=0.012,
    close_dz=0.012,
    min_top_gap=0.015,
    verify_hold=True,
    weak_close=1.01,
    verify_window=30,
    visual_margin=0.004,
    close_steps=10, lift=0.10, pose_tol=0.008, ang_tol=4., fast_step=0.012,
    descend_step=0.012, track_hold=4, catch_window=0.015, intercept_tol=0.012,
    reach_limit=0.52, reach_down=0.46, stage_limit=30, align_window=0.08, stall_n=3, stall_n_fast=2,
    grow_object=False, shadow_profile=True, complete_shape=True, robust_track=True, band_pref=0.5, close_blocked=False, band_tall_h=0., band_lo_short=0.40, flat_theta_h=0., raise_up_first=False, keep_grasp_q=False, diag_lo=20., diag_hi=55., park_accept=0., mirror_far=False, raise_chunk=0, basket_verify=0., basket_yield=0., yield_x=-0.30, shape_mode=0, flat_h=0.036, flat_z=0.012, flat_theta=60., flat_close_dz=0.006, flat_wrist_h=0.05, no_flat=False, flat_yaw=0, flat_elong=1.5, flat_yaw_span=30., flat_theta_drop=0., b2h=0, b2h_dx=0.06, b2h_in=0.04, b2h_x_min=-0.16, b2h_rel=0., b2h_wait=20, b2h_step=0.008, b2h_back=0, reach_soft=0., reach_soft_psi=55., sc=0, sc_hold=0, sc_block=0, sc_zone=0, sc_open=0.04, sc_max=3, sc_t_max=600, sc_fast=40, sc_block_n=3, sc_block_dz=0.045, sc_x_max=-0.14, sc_yield=0.10, rh=0., rh_th=1., ha=0, ha_dx=0.18, ha_dz=0.05, ha_park=0.13, ha_wait=20, ha_zone=0, ha_x_max=-0.18, sc_gate=0.08, sc_gentle=0, sc_gentle_open=0.75, sc_gentle_theta=45., sc_shake=0, sc_t_final=640, sc_chord=0., sc_chord_open=0.7, sc_chord_w=0.062, sc_chord_h=0.056, sc_chord_ext=0.07, dl=0, dl_accept=0., band_hi_short=0., eq_guard=0,
)

def _f(cfg, k, v):
    x = cfg.get(k, v)
    if isinstance(v, tuple): return tuple(float(t) for t in x)
    if isinstance(v, bool): return x.strip().lower() in ('1', 'true', 'yes', 'on') if isinstance(x, str) else bool(x)
    if isinstance(v, int) and not isinstance(v, bool): return int(x)
    return float(x)

class ScriptedPick:
    def __init__(self, cfg):
        self.p = {k: _f(cfg, k, v) for k, v in DEFAULTS.items()}
        self.h = 'h_go'; self.pk = 'p_wait'
        self.events = []; self.failure = None; self.released = False
        self.x_catch = None; self.q_h = S.grasp_quaternion(self.p['psi_basket'], self.p['theta_basket'], self.p['roll_basket'])
        self.a_h = S.approach_axis(self.q_h)
        self.g = None; self.q_p = None; self.q_drop = None; self.hover_tcp = None; self.h_target = None; self.p_target = None
        self.h_calls = 0; self.p_calls = 0; self.basket_z_close = None; self.target_z_close = None
        self.h_retries = 0; self.p_retries = 0; self.v = S.BELT_V; self._last = None; self.drop_tcp = None
        self.h_closed = False; self.p_closed = False; self.yielding = False; self.ha_stop = None; self.basket_home = True; self.park_err = None; self.carry_wait = 0
        self.stall = dict(left=[None, 0], right=[None, 0]); self.p_shrink = 0.; self.park_pose = None; self.park_rel = None; self.carry_xy = None
        self.g_quality = 0.; self.g_rest = None; self.reject_fit = None; self.theta_drop_now = float(self.p['theta_drop'])
        self.b2h_shift = None; self.b2h_arrived = False; self.b2h_pose = None; self.b2h_back_done = False
        self.sc_attempts = 0; self.sc_close_step = None; self.sc_block_closed = False; self.sc_zone_logged = False; self.sc_chord_done = False; self.sc_block_open = None; self.sc_shake_n = 0
        self.last_dz = None; self.no_descent = 0; self.raised = 0; self.lift_z0 = None; self.lift_start = None; self.empty_grasps = 0; self.close_opening = None; self.lift_try = 0; self.p_close_pose = None; self.track_restarts = 0; self.settled = 0; self.raise_up_done = False; self.raise_up_z = None; self.keep_grasp_q = None

    def context(self):
        return dict(holder=self.h, picker=self.pk, failure=self.failure, released=self.released, x_catch=self.x_catch,
                    grasp=None if not self.g else {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in self.g.items()},
                    events=self.events[-15:], belt_v=self.v)

    def _adv(self, which, stage, step):
        self.events.append(dict(step=step, **{which: getattr(self, 'h' if which == 'holder' else 'pk'), 'to': stage}))
        if which == 'holder': self.h = stage; self.h_calls = 0; self.h_target = None
        else: self.pk = stage; self.p_calls = 0; self.p_target = None

    @staticmethod
    def _move(arm, pose, target, phase, gripper=None, steps=10, step_size=None, rot_step=None):
        delta = np.asarray(target[:3], float) - pose[:3]; n = np.linalg.norm(delta)
        q1 = np.asarray(target[3:], float); ang = S.angle_between(pose[3:], q1)
        frac = min(1., .12 / n if n > 1e-9 else 1., math.radians(45) / ang if ang > 1e-9 else 1.)
        if frac < 1.: delta = delta * frac; q1 = slerp(pose[3:], q1, frac)
        out = dict(skill='move_delta', arm=arm, phase=phase, delta_xyz=delta.tolist(), target_quaternion=[float(x) for x in q1], steps=int(steps))
        if gripper is not None: out['gripper'] = float(gripper)
        if step_size is not None or rot_step is not None:
            out['executor'] = {}
            if step_size is not None: out['executor']['translation_step'] = float(step_size)
            if rot_step is not None: out['executor']['rotation_step_degrees'] = float(rot_step)
        return out

    @staticmethod
    def _hold(arm, phase, steps=4): return dict(skill='hold', arm=arm, phase=phase, steps=int(steps))

    @staticmethod
    def _chunk_steps(prop, state):
        """Steps the executor will actually use for a move (max of requested steps and the bounded increments)."""
        if prop.get('skill') != 'move_delta': return int(prop.get('steps', 4))
        ex = prop.get('executor', {}) or {}; ts = float(ex.get('translation_step', .006)); rs = float(ex.get('rotation_step_degrees', 3.))
        d = np.linalg.norm(np.asarray(prop.get('delta_xyz', [0, 0, 0]), float))
        q0 = np.asarray(state[prop['arm'] + '_ee_pose'], float)[3:]; ang = math.degrees(S.angle_between(q0, np.asarray(prop.get('target_quaternion', q0), float)))
        return max(int(prop.get('steps', 10)), int(math.ceil(d / ts)), int(math.ceil(ang / rs)))

    @staticmethod
    def _fit_chunk(prop, n, state):
        """Shrink a move so the executor runs it in exactly n steps (partial progress; the stage re-plans next decision)."""
        if prop.get('skill') != 'move_delta': prop['steps'] = min(int(prop.get('steps', n)), n); return
        ex = prop.get('executor', {}) or {}; ts = float(ex.get('translation_step', .006)); rs = float(ex.get('rotation_step_degrees', 3.))
        delta = np.asarray(prop.get('delta_xyz', [0, 0, 0]), float); d = np.linalg.norm(delta)
        if d > n * ts: prop['delta_xyz'] = (delta * (n * ts / d)).tolist()
        q0 = np.asarray(state[prop['arm'] + '_ee_pose'], float)[3:]; q1 = np.asarray(prop.get('target_quaternion', q0), float)
        ang = math.degrees(S.angle_between(q0, q1))
        if ang > n * rs: prop['target_quaternion'] = [float(x) for x in slerp(q0, q1, n * rs / ang)]
        if 'gripper' in prop:
            cur = float(state[prop['arm'] + '_ee_joint_state'][0]); want = float(prop['gripper']); full = int(prop.get('steps', n))
            if full > n: prop['gripper'] = cur + (want - cur) * n / full
        prop['steps'] = n

    def _stalled(self, arm, pose, moving, step, fast=False):
        """True when a move command produced no wrist motion for stall_n (or stall_n_fast) consecutive decisions (silent IK failure)."""
        last, n = self.stall[arm]; limit = int(self.p['stall_n_fast'] if fast else self.p['stall_n'])
        if not moving: self.stall[arm] = [pose.copy(), 0]; return False
        if last is not None and np.linalg.norm(pose[:3] - last[:3]) < 0.0015 and S.angle_between(pose[3:], last[3:]) < math.radians(1.):
            n += 1
        else: n = 0
        self.stall[arm] = [pose.copy(), n]
        if n >= limit:
            self.events.append(dict(step=step, stalled=arm, wrist=pose[:3].round(3).tolist(), reach=round(S.wrist_reach(arm, pose[:3]), 3))); self.stall[arm] = [pose.copy(), 0]; return True
        return False

    def _open(self):
        """Approach opening: fully open, except a ring grasp that must straddle the wall with a partial opening."""
        return float((self.g or {}).get('pre_open', 1.))

    def plan_target_grasp(self, tgt, p):
        """Grasp from the target estimate - supplied by the mode: AssetPick (mesh planner, asset modes) or ObsdPick (observed
        point cloud). The base state machine itself never reads object geometry."""
        raise NotImplementedError

    def basket_frame(self, basket):
        """World bar/rim/centre of the basket estimate - supplied by the mode (AssetPick: pose + mesh constants; ObsdPick:
        measured from the basket's pixels and depth)."""
        raise NotImplementedError

    def basket_dims(self, bk):
        """Basket sizes the state machine needs: handle-bar and rim height above the floor, half length along x. Asset modes:
        the mesh constants; obsd overrides with the live measurement."""
        raise NotImplementedError

    def can_commit(self, step):
        """May the picker close now? Observation-only overrides this to demand a recent confirmed detection."""
        return True

    def on_empty_grasp(self, step, tgt):
        """Hook for the observation-only subclass (blacklist the object that was not the target)."""

    def on_hold_lost(self, step, tgt):
        """Hook: the close missed but the target is still the right object on the belt (keep tracking it, do not blacklist)."""

    def on_grip_lost(self, step, tgt, early, hand_xy=None):
        """Hook (sc_hold): the closed gripper reads empty while lifting / raising / carrying. early = the object is still next to where
        it was pinched or just fell from the hand (hand_xy given: it is under the hand now); keep the hypothesis and the plan.
        Otherwise it fell somewhere else (forget the track, do not blacklist)."""

    def sc_wrist_extent(self):
        """Hook: (ex, ey) footprint of the target seen from above by the wrist camera, or None (observation-only subclass)."""
        return None

    def _sc_wide(self):
        """Is the blocked object wider than the pads can straddle in every direction (ring pastry / bun: 9.6 cm, opening 8.8)? Wrist
        footprint when there is one, else the head plan (blocked pastry plans: width 6.4-7.2 cm of the 7.6 allowed, height 3.8-5.0 cm)."""
        p = self.p; ext = self.sc_wrist_extent(); low = self.g.get('height', 1.) <= p['sc_chord_h']
        if ext is not None: return bool(low and min(ext) >= p['sc_chord_ext'] - 0.002 and max(ext) >= p['sc_chord_ext'] + 0.005), ext
        return bool(low and self.g.get('width', 0.) >= p['sc_chord_w']), None

    def _sc_weak(self):
        """sc_gentle (default 0 = off): the close reads >= sc_gentle_open - the pads are almost fully open on a body as wide as the
        opening (ring pastry / bun top pinch, 0.78-0.80). 14 such closes in d20 a / ac / x: 3 delivered, 6 lost in the raise or carry
        (28-70 steps after the close, during the pitch / yaw swing), 3 in the lift. Such holds are moved at half speed."""
        p = self.p
        return bool(p['sc'] > 0 and p['sc_gentle'] > 0 and self.sc_block_open is not None and self.sc_block_open >= p['sc_gentle_open'])

    def _sc_grip_lost(self, step, pose, tcp, opening, tgt, stage=None, bk=None):
        p = self.p; stage = stage or self.pk
        if stage == 'p_carry' and bk is not None and self.h in ('h_hold', 'h_raise', 'h_done') and float(np.hypot(*(np.asarray(tcp[:2]) - np.asarray(bk['centre'][:2])))) <= 0.16:
            self.events.append(dict(step=step, sc_drop_in=np.round(np.asarray(tcp[:2]) - np.asarray(bk['centre'][:2]), 3).tolist(), opening=round(float(opening), 3)))
            self.released = True; self._adv('picker', 'p_retreat', step); self.p_target = np.r_[pose[:3] + [0, 0, 0.06], pose[3:]]
            return self._move('left', pose, self.p_target, 'retreat', gripper=1., steps=8, step_size=0.010)
        self.sc_attempts += 1
        since = None if self.sc_close_step is None else int(step - self.sc_close_step)
        early = bool(tgt is not None and self.g is not None and self.g.get('ok')
                     and (stage in ('p_close', 'p_lift') or (since is not None and since <= p['sc_fast'])))
        if early and stage in ('p_raise', 'p_carry'):
            xl = max(p['pick_x_max'], p['sc_x_max']) if p['sc_zone'] > 0 else p['pick_x_max']
            if p['ha'] > 0: xl = min(xl, p['ha_x_max'])
            early = bool(tcp[1] > -0.02 and tcp[0] < xl)
        self.events.append(dict(step=step, sc_grip_lost=self.sc_attempts, stage=stage, opening=round(float(opening), 3), early=early, since_close=since,
                                tcp=np.round(tcp, 3).tolist(), blocked=bool(self.sc_block_closed)))
        self.p_closed = False; self.lift_z0 = None; self.lift_start = None; self.last_dz = None; self.no_descent = 0; self.settled = 0; self.lift_try = 0
        self.raise_up_done = False; self.raise_up_z = None; self.keep_grasp_q = None; self.sc_block_closed = False
        self.drop_tcp = None; self.q_drop = None; self.carry_xy = None; self.b2h_shift = None; self.b2h_pose = None; self.b2h_arrived = False; self.carry_wait = 0
        self.theta_drop_now = float(p['theta_drop']); self.stall['left'] = [None, 0]
        fell = stage in ('p_raise', 'p_carry')
        self.on_grip_lost(step, tgt, early, np.asarray(tcp[:2], float).copy() if (early and fell) else None)
        if (early and p['sc_chord'] > 0 and not self.sc_chord_done and stage in ('p_lift', 'p_raise') and self.sc_block_open is not None
                and self.sc_block_open >= p['sc_chord_open']):
            a = np.asarray(S.approach_axis(self.q_p)[:2], float); a /= max(1e-6, float(np.linalg.norm(a))); off = -float(p['sc_chord']) * a
            self.g['tcp_offset'] = (np.asarray(self.g.get('tcp_offset') or [0., 0.], float) + off).tolist(); self.sc_chord_done = True
            self.events.append(dict(step=step, sc_chord=np.round(off, 3).tolist(), block_open=round(self.sc_block_open, 3)))
        if early:
            self._adv('picker', 'p_track', step)
            centre, _, _ = S.obb_world(tgt['position'], tgt['quaternion_wxyz'], tgt['bbox'])
            if self.g.get('tcp_offset'): centre = centre + np.r_[self.g['tcp_offset'], 0.]
            if fell: centre = np.r_[tcp[:2], centre[2]]
            n = 8; z = max(float(tcp[2]), float(self.g['tcp_z']) + 0.06)
            return self._move('left', pose, self._wrist([centre[0] + self.v * n, centre[1], z], self.q_p), 'recover', gripper=1., steps=n,
                              step_size=p['fast_step'], rot_step=6.)
        self.g = None; self.raised = 0
        self._adv('picker', 'p_wait', step)
        return self._move('left', pose, np.r_[pose[:3] + [0, 0, 0.04], pose[3:]], 'recover', gripper=1., steps=6)

    def _hold_missed(self, step, tgt):
        p = self.p
        return (p.get('verify_hold', False) and self.close_opening is not None and self.close_opening < p['weak_close']
                and self.empty_grasps < 2 and step < 520 and self.hold_lost(step, tgt))

    def hold_lost(self, step, tgt):
        """Did the close leave the target behind? The observation-only subclass overrides this with a vision check."""
        return False

    def _reach_fit(self, step):
        p = self.p
        if p['rh'] <= 0 or not self.g or not self.g.get('flat') or self.g.get('ring'): return
        wr0 = S.wrist_reach('left', S.wrist_from_tcp(self.hover_tcp, self.q_p))
        if wr0 < p['rh']: return
        psi0, th0 = float(self.g['psi']), float(self.g['theta'])
        if p['rh_th'] > 0: self.g['theta'] = max(45., th0 - 15.)
        self.g['psi'] = float(np.sign(psi0) * max(0., abs(psi0) - 15.))
        self.q_p = S.grasp_quaternion(self.g['psi'], self.g['theta'], 0.)
        off = rotation(self.q_p) @ S.TCP_OFFSET
        self.hover_tcp = np.array([p['pick_wrist_x'] + off[0], float(self.hover_tcp[1]), max(self.g['tcp_z'] + 0.06, self.hover_tcp[2] - 0.03)])
        self.events.append(dict(step=step, rh=[round(wr0, 3), round(S.wrist_reach('left', S.wrist_from_tcp(self.hover_tcp, self.q_p)), 3)],
                                psi=[round(psi0, 1), round(self.g['psi'], 1)], theta=[th0, self.g['theta']], hover=self.hover_tcp.round(3).tolist()))

    def _easier_grasp(self, step):
        """Unreachable picker pose: shallower pitch, yaw toward 0, lower hover."""
        p = self.p
        if self.g.get('ring'):
            self.g['theta'] = max(45., self.g['theta'] - 15.)
        else:
            self.g['theta'] = max(45., self.g['theta'] - 15.)
            self.g['psi'] = float(np.sign(self.g['psi']) * max(0., abs(self.g['psi']) - 15.))
        self.q_p = S.grasp_quaternion(self.g['psi'], self.g['theta'], 0.)
        off = rotation(self.q_p) @ S.TCP_OFFSET
        oy = float((self.g.get('tcp_offset') or [0., 0.])[1])
        self.hover_tcp = np.array([p['pick_wrist_x'] + off[0], float(self.g['centre'][1]) + oy, max(self.g['tcp_z'] + 0.06, self.hover_tcp[2] - 0.03)])
        self.events.append(dict(step=step, easier_grasp=dict(psi=self.g['psi'], theta=self.g['theta'], hover=self.hover_tcp.round(3).tolist())))

    def _reached(self, pose, target, tol=None, ang=None):
        tol = self.p['pose_tol'] if tol is None else tol; ang = self.p['ang_tol'] if ang is None else ang
        return np.linalg.norm(pose[:3] - target[:3]) < tol and math.degrees(S.angle_between(pose[3:], target[3:])) < ang

    def _wrist(self, tcp, q): return S.wrist_pose_for_tcp(tcp, q)

    def _park_h(self):
        """Basket floor above the belt at the park / drop pose."""
        p = self.p
        return max(float(p['park_height']), float(p['ha_park'])) if p['ha'] > 0 else float(p['park_height'])

    def _yield_dx(self, state, step):
        p = self.p
        if p['ha'] > 0:
            on = self.h == 'h_hold' and not self.released and self.pk not in ('p_carry', 'p_release', 'p_retreat', 'p_done')
            if on and self.pk in ('p_lift', 'p_raise'):
                under = float(S.tcp_position(np.asarray(state['left_ee_pose'], float))[0]) > p['yield_x'] + 0.04
                on = (self.yielding and under) if self.pk == 'p_raise' else (self.yielding or under)
            if self.h == 'h_hold' and on != self.yielding: self.events.append(dict(step=step, ha=bool(on), picker=self.pk))
            if self.h == 'h_hold':
                if not on: self.ha_stop = None
                self.yielding = on
            return float(p['ha_dx']) if on else 0.
        if p['basket_yield'] <= 0 and p['sc'] > 0 and p['sc_zone'] > 0:
            tl = S.tcp_position(np.asarray(state['left_ee_pose'], float))
            on = self.sc_attempts >= 1 and self.pk in ('p_track', 'p_intercept', 'p_close', 'p_lift') and float(tl[0]) > p['yield_x']
            if on != self.yielding: self.events.append(dict(step=step, sc_yield=bool(on), picker=self.pk, tcp_x=round(float(tl[0]), 3)))
            self.yielding = on
            return float(p['sc_yield']) if on else 0.
        if p['basket_yield'] <= 0: return 0.
        tl = S.tcp_position(np.asarray(state['left_ee_pose'], float))
        on = self.pk in ('p_track', 'p_intercept', 'p_close', 'p_lift', 'p_raise') and float(tl[0]) > p['yield_x']
        if on != self.yielding:
            self.events.append(dict(step=step, basket_yield=bool(on), picker=self.pk, tcp_x=round(float(tl[0]), 3)))
        self.yielding = on
        return float(p['basket_yield']) if on else 0.

    def holder(self, step, state, snap):
        p = self.p
        arm = 'right'
        pose = np.asarray(state['right_ee_pose'], float)
        tcp = S.tcp_position(pose)
        opening = float(state['right_ee_joint_state'][0])
        bk = self.basket_frame(snap['objects']['basket'])
        bar = bk['bar']
        v = self.v
        self.h_calls += 1
        if self.h_calls > (300 if self.h in ('h_hold', 'h_done', 'h_track') else p['stage_limit']) and self.h not in ('h_done', 'h_failed'):
            self.failure = f'holder stage {self.h} did not converge'
            self._adv('holder', 'h_failed', step)
        hover_tcp = lambda x: np.array([x, bar[1], bar[2] + 0.005]) - p['basket_standoff'] * self.a_h
        if self.h == 'h_go':
            if self.x_catch is None:
                self.x_catch = float(np.clip(bar[0] + (p['catch_lead'] if self.h_retries == 0 else 0.1), p['catch_x_min'], p['catch_x_max']))
                self.events.append(dict(step=step, catch_x=self.x_catch, basket=bk['centre'].round(3).tolist(), bar=bar.round(3).tolist()))
            target = self._wrist(hover_tcp(self.x_catch), self.q_h)
            n_est = max(int(math.ceil(np.linalg.norm(target[:3] - pose[:3]) / p['fast_step'])), int(math.ceil(math.degrees(S.angle_between(pose[3:], target[3:])) / 6.0)))
            if n_est > 2 and bar[0] + v * (n_est + 2) > self.x_catch - p['catch_window']:
                needed = bar[0] + v * (n_est + 4) + 0.02
                if needed > p['catch_x_max'] + 0.03:
                    self.failure = f'basket uncatchable (needs x {needed:.2f})'
                    self._adv('holder', 'h_failed', step)
                    return self._hold(arm, 'recover', steps=10)
                self.x_catch = min(p['catch_x_max'], needed)
                self.events.append(dict(step=step, catch_x=round(self.x_catch, 3), n_est=n_est))
                target = self._wrist(hover_tcp(self.x_catch), self.q_h)
            if not self._reached(pose, target, tol=0.012):
                self._stalled(arm, pose, True, step)
                return self._move(arm, pose, target, 'basket', gripper=1.0, steps=8, step_size=p['fast_step'], rot_step=6.0)
            self._stalled(arm, pose, False, step)
            self._adv('holder', 'h_track', step)
        if self.h == 'h_track':
            n_app = max(4, int(math.ceil((p['basket_standoff'] + p['basket_overshoot']) / p['descend_step'])))
            x_future = bar[0] + v * n_app
            if bar[0] > tcp[0] + 0.06:
                if self.h_retries < 1 and bar[0] + 0.1 <= p['catch_x_max']:
                    self.h_retries += 1
                    self.x_catch = None
                    self.h_closed = False
                    self._adv('holder', 'h_go', step)
                    return self.holder(step, state, snap)
                self.failure = 'basket passed the catch point'
                self._adv('holder', 'h_failed', step)
            elif x_future >= tcp[0] - p['catch_window']:
                self._adv('holder', 'h_descend', step)
            else:
                return self._hold(arm, 'wait', steps=p['track_hold'])
        if self.h == 'h_descend':
            goal = np.array([0.0, bar[1], bar[2] + 0.005]) + p['basket_overshoot'] * np.array([0.0, self.a_h[1], self.a_h[2]])
            remaining = np.linalg.norm(goal[1:] - tcp[1:])
            n_app = max(2, int(math.ceil(remaining / p['descend_step'])))
            goal[0] = max(tcp[0], bar[0] + v * n_app) + p['basket_overshoot'] * self.a_h[0]
            target = self._wrist(goal, self.q_h)
            if not self._reached(pose, target, tol=0.01, ang=6.0):
                return self._move(arm, pose, target, 'basket', gripper=1.0, steps=n_app, step_size=p['descend_step'])
            self.basket_z_close = float(bk['centre'][2])
            self._adv('holder', 'h_close', step)
        if self.h == 'h_close':
            if not self.h_closed:
                self.h_closed = True
                n = int(p['close_steps'])
                target = np.r_[pose[:3] + [v * n, 0, 0], pose[3:]]
                return self._move(arm, pose, target, 'grasp', gripper=0.0, steps=n)
            self.events.append(dict(step=step, basket_closed_opening=round(opening, 3)))
            if p['basket_verify'] > 0 and opening < p['basket_verify'] and (self.h_retries < 1) and (bar[0] + 0.12 <= p['catch_x_max']):
                self.events.append(dict(step=step, basket_missed=round(opening, 3)))
                self.h_retries += 1
                self.x_catch = None
                self.h_closed = False
                self.park_rel = None
                self._adv('holder', 'h_go', step)
                return self._move(arm, pose, np.r_[pose[:3] + [0, 0, 0.06], pose[3:]], 'recover', gripper=1.0, steps=8)
            self._adv('holder', 'h_lift', step)
            self.h_target = np.r_[pose[:3] + [v * 5, 0, p['basket_lift']], pose[3:]]
        if self.h == 'h_lift':
            if not self._reached(pose, self.h_target, tol=0.006):
                return self._move(arm, pose, self.h_target, 'lift_basket', steps=6, step_size=p['descend_step'])
            rise = p['basket_lift']
            self.events.append(dict(step=step, basket_rise=round(rise, 4)))
            if rise < p['basket_lift'] * 0.5:
                if self.h_retries < 1 and bar[0] + 0.12 <= p['catch_x_max']:
                    self.h_retries += 1
                    self.x_catch = None
                    self.h_closed = False
                    self.park_rel = None
                    self._adv('holder', 'h_go', step)
                    return self._move(arm, pose, np.r_[pose[:3] + [0, 0, 0.06], pose[3:]], 'recover', gripper=1.0, steps=8)
                self.failure = f'basket not lifted (rise {rise:.3f})'
                self._adv('holder', 'h_failed', step)
            else:
                self._adv('holder', 'h_park', step)
                self.h_phase2 = False
        if self.h == 'h_park':
            if getattr(self, 'park_rel', None) is None:
                self.park_rel = tcp - bar
            rel = self.park_rel
            z_goal = S.BELT_Z + self._park_h() + self.basket_dims(bk)['bar_above_floor'] + rel[2]
            if not getattr(self, 'h_phase2', False):
                dz = z_goal - tcp[2]
                n = max(2, int(math.ceil(abs(dz) / 0.01)))
                target = self._wrist([tcp[0] + v * n, tcp[1], z_goal], self.q_h)
                if not self._reached(pose, target, tol=0.012):
                    return self._move(arm, pose, target, 'lift_basket', steps=n, step_size=0.01)
                self.h_phase2 = True
            dx_y = self._yield_dx(state, step)
            b2h_dx = float(p['b2h_dx']) if p['b2h'] > 0 else 0.0
            target = self._wrist([p['park'][0] + rel[0] + dx_y + b2h_dx, p['park'][1] + rel[1], z_goal], self.q_h)
            if dx_y > 0:
                self.h_calls = 0
                if not self._reached(pose, target, tol=0.012):
                    return self._move(arm, pose, target, 'carry', steps=12, step_size=0.01)
                return self._hold(arm, 'hold', steps=p['track_hold'])
            if not self._reached(pose, target, tol=0.012):
                if p['park_accept'] > 0 and np.linalg.norm(pose[:3] - target[:3]) < p['park_accept'] and self._stalled(arm, pose, True, step):
                    self.events.append(dict(step=step, park_accepted=round(float(np.linalg.norm(pose[:3] - target[:3])), 3)))
                else:
                    return self._move(arm, pose, target, 'carry', steps=12, step_size=0.01)
            self.events.append(dict(step=step, parked=bk['centre'].round(3).tolist(), wrist=pose[:3].round(3).tolist(), wrist_reach=round(S.wrist_reach('right', pose[:3]), 3)))
            self._adv('holder', 'h_hold', step)
            self.park_pose = target.copy()
        if self.h == 'h_hold':
            dx_y = self._yield_dx(state, step) if not self.released else 0.0
            if self.park_pose is not None and (p['basket_yield'] > 0 or p['ha'] > 0):
                if self.park_err is None:
                    self.park_err = float(np.linalg.norm(pose[:3] - self.park_pose[:3]))
                self.basket_home = dx_y == 0 and float(np.linalg.norm(pose[:3] - self.park_pose[:3])) <= self.park_err + 0.012
            if self.released:
                self._adv('holder', 'h_raise', step)
            elif p['b2h'] > 0 and self.b2h_shift is not None and (self.park_pose is not None):
                self.h_calls = 0
                if self.b2h_pose is None:
                    goal = self.park_pose.copy()
                    goal[0] += self.b2h_shift
                    if self._reached(pose, goal, tol=0.01) or self._stalled(arm, pose, True, step):
                        self.b2h_pose = pose.copy()
                        self.b2h_arrived = True
                        self.events.append(dict(step=step, b2h_arrived=round(float(np.linalg.norm(pose[:3] - goal[:3])), 3), wrist_reach=round(S.wrist_reach('right', pose[:3]), 3)))
                    else:
                        return self._move(arm, pose, goal, 'carry', steps=10, step_size=p['b2h_step'])
                if not self._reached(pose, self.b2h_pose, tol=0.006, ang=3.0):
                    return self._move(arm, pose, self.b2h_pose, 'hold', steps=p['track_hold'], step_size=0.004)
                return self._hold(arm, 'hold', steps=p['track_hold'])
            elif self.park_pose is not None and dx_y > 0:
                self.h_calls = 0
                goal = self.park_pose.copy()
                goal[0] += dx_y
                if p['ha'] > 0:
                    goal[2] += float(p['ha_dz'])
                    if pose[2] < goal[2] - 0.015:
                        goal = np.r_[pose[0], pose[1], goal[2], goal[3:]]
                if p['ha'] > 0 and self.ha_stop is not None:
                    return self._hold(arm, 'hold', steps=p['track_hold'])
                if not self._reached(pose, goal, tol=0.012):
                    if p['ha'] > 0 and self._stalled(arm, pose, True, step):
                        self.ha_stop = pose.copy()
                        self.events.append(dict(step=step, ha_stalled=[round(float(pose[0] - self.park_pose[0]), 3), round(float(pose[2] - self.park_pose[2]), 3)]))
                        return self._hold(arm, 'hold', steps=p['track_hold'])
                    return self._move(arm, pose, goal, 'carry', steps=12, step_size=0.01)
                if p['ha'] > 0:
                    self._stalled(arm, pose, False, step)
                return self._hold(arm, 'hold', steps=p['track_hold'])
            elif self.park_pose is not None and (p['basket_yield'] > 0 or p['ha'] > 0 or (p['sc'] > 0 and p['sc_zone'] > 0 and (self.sc_attempts >= 1))) and (np.linalg.norm(pose[:3] - self.park_pose[:3]) > 0.02):
                goal = self.park_pose
                if p['ha'] > 0 and pose[2] > self.park_pose[2] + 0.015:
                    goal = np.r_[pose[0], pose[1], self.park_pose[2], self.park_pose[3:]]
                return self._move(arm, pose, goal, 'carry', steps=12, step_size=0.01)
            elif self.park_pose is not None and (not self._reached(pose, self.park_pose, tol=0.006, ang=3.0)):
                return self._move(arm, pose, self.park_pose, 'hold', steps=p['track_hold'], step_size=0.004)
            else:
                return self._hold(arm, 'hold', steps=p['track_hold'])
        if self.h == 'h_raise':
            if p['b2h_back'] > 0 and self.b2h_pose is not None and (not self.b2h_back_done) and (self.park_pose is not None):
                self.h_calls = 0
                if self.pk == 'p_retreat':
                    return self._hold(arm, 'hold', steps=p['track_hold'])
                goal = np.r_[self.park_pose[:3], self.park_pose[3:]]
                if not self._reached(pose, goal, tol=0.012) and (not self._stalled(arm, pose, True, step)):
                    return self._move(arm, pose, goal, 'carry', steps=10, step_size=p['b2h_step'])
                self._stalled(arm, pose, False, step)
                self.b2h_back_done = True
                self.events.append(dict(step=step, b2h_back=round(float(np.linalg.norm(pose[:3] - goal[:3])), 3), wrist_reach=round(S.wrist_reach('right', pose[:3]), 3)))
            if self.h_target is None:
                dz = float(p['raise_'])
                rmin = max(0.02, float(p['raise_min']) - (self._park_h() - float(p['park_height'])))
                while dz > rmin and S.wrist_reach('right', pose[:3] + [0, 0, dz]) > p['reach_limit']:
                    dz -= 0.01
                self.h_target = np.r_[pose[:3] + [0, 0, max(dz, rmin)], pose[3:]]
                self.events.append(dict(step=step, final_raise=round(max(dz, rmin), 3)))
            if not self._reached(pose, self.h_target, tol=0.01):
                st = float(p['raise_basket_step'])
                d = self.h_target[:3] - pose[:3]
                n = float(np.linalg.norm(d))
                goal = self.h_target if n <= 12 * st else np.r_[pose[:3] + d * (12 * st / n), self.h_target[3:]]
                return self._move(arm, pose, goal, 'lift_basket', steps=12, step_size=st)
            self._adv('holder', 'h_done', step)
        return self._hold(arm, 'hold' if self.h == 'h_done' else 'recover', steps=10)

    def picker(self, step, state, snap):
        p = self.p
        arm = 'left'
        pose = np.asarray(state['left_ee_pose'], float)
        tcp = S.tcp_position(pose)
        opening = float(state['left_ee_joint_state'][0])
        tgt = snap['objects'].get('target')
        bk = self.basket_frame(snap['objects']['basket'])
        v = self.v
        self.p_calls += 1
        if p['sc'] > 0 and p['sc_hold'] > 0 and (self.pk in ('p_lift', 'p_raise', 'p_carry')) and self.p_closed and (opening < p['sc_open']) and (self.sc_attempts < p['sc_max']) and (step < p['sc_t_max']):
            return self._sc_grip_lost(step, pose, tcp, opening, tgt, bk=bk)
        if p['sc'] > 0 and p['sc_hold'] > 0 and (not self.released) and (step >= p['sc_t_final']) and (self.h == 'h_hold') and (self.pk in ('p_wait', 'p_hover', 'p_track', 'p_failed')):
            self.released = True
            self.events.append(dict(step=step, sc_final_raise=self.pk))
        if tgt is None:
            if self.pk != 'p_wait':
                return self._hold(arm, 'wait', steps=p['track_hold'])
            q_wait = S.grasp_quaternion(0.0, p['theta'], 0.0)
            off = rotation(q_wait) @ S.TCP_OFFSET
            target = self._wrist([p['pick_wrist_x'] + off[0], 0.04 - p['wait_back'], S.BELT_Z + p['high'] - self.p_shrink], q_wait)
            if not self._reached(pose, target, tol=0.02):
                if self._stalled(arm, pose, True, step):
                    self.p_shrink += 0.03
                return self._move(arm, pose, target, 'wait', gripper=1.0, steps=8, step_size=p['fast_step'], rot_step=6.0)
            self._stalled(arm, pose, False, step)
            return self._hold(arm, 'wait', steps=p['track_hold'])
        if self.p_calls > (500 if self.pk in ('p_wait', 'p_track', 'p_done') else p['stage_limit']) and self.pk not in ('p_done', 'p_failed'):
            self.failure = f'picker stage {self.pk} did not converge'
            self._adv('picker', 'p_failed', step)
        fit_q = float(tgt.get('iou', 1.0))
        replan = self.g is not None and self.g.get('ok') and (self.pk in ('p_wait', 'p_hover', 'p_track')) and (fit_q > self.g_quality + 0.12)
        if self.g is None or replan:
            g = self.plan_target_grasp(tgt, dict(p, pad_margin=p['pad_margin'] + p['visual_margin']))
            if self.g is None or g.get('ok'):
                self.g = g
                self.g_quality = fit_q
                self.g_rest = tgt.get('rest')
                if not self.g.get('ok'):
                    if step > 450:
                        self.failure = 'no grasp: ' + self.g.get('reason', '')
                        self._adv('picker', 'p_failed', step)
                    else:
                        self.events.append(dict(step=step, no_grasp=self.g.get('reason', ''), rest=tgt.get('rest'), iou=round(fit_q, 2)))
                        self.g = None
                        self.g_quality = 0.0
                        self.g_rest = None
                        self.reject_fit = (tgt.get('rest'), round(fit_q, 2))
                        return self._hold(arm, 'wait', steps=p['track_hold'])
                else:
                    self.q_p = S.grasp_quaternion(self.g['psi'], self.g['theta'], 0.0)
                    off = rotation(self.q_p) @ S.TCP_OFFSET
                    self.hover_tcp = np.array([p['pick_wrist_x'] + off[0], float(self.g['centre'][1]) + float((self.g.get('tcp_offset') or [0.0, 0.0])[1]), S.BELT_Z + p['hover']])
                    self.events.append(dict(step=step, replan=bool(replan), grasp={k: np.round(v_, 4).tolist() if hasattr(v_, 'tolist') else v_ for k, v_ in self.g.items() if k not in ('closing', 'alternatives')}, hover=self.hover_tcp.round(3).tolist(), wrist_reach=round(S.wrist_reach('left', S.wrist_from_tcp(self.hover_tcp, self.q_p)), 3)))
                    self._reach_fit(step)
        if self.pk == 'p_wait':
            basket_clear = self.h not in ('h_go', 'h_track', 'h_descend') or bk['centre'][0] - self.basket_dims(bk)['half_x'] - 0.08 > self.hover_tcp[0]
            q_wait = S.grasp_quaternion(0.0, p['theta'], 0.0)
            off = rotation(q_wait) @ S.TCP_OFFSET
            target = self._wrist([p['pick_wrist_x'] + off[0], self.hover_tcp[1] - p['wait_back'], S.BELT_Z + p['high'] - self.p_shrink], q_wait)
            if not self._reached(pose, target, tol=0.02):
                if self._stalled(arm, pose, True, step):
                    self.p_shrink += 0.03
                return self._move(arm, pose, target, 'wait', gripper=1.0, steps=8, step_size=p['fast_step'], rot_step=6.0)
            self._stalled(arm, pose, False, step)
            if not basket_clear:
                return self._hold(arm, 'wait', steps=p['track_hold'])
            self._adv('picker', 'p_hover', step)
        if self.pk == 'p_hover':
            target = self._wrist(self.hover_tcp, self.q_p)
            if not self._reached(pose, target, tol=0.01):
                if self._stalled(arm, pose, True, step, fast=True):
                    self._easier_grasp(step)
                return self._move(arm, pose, target, 'approach', gripper=self._open(), steps=8, step_size=p['fast_step'], rot_step=6.0)
            self._stalled(arm, pose, False, step)
            self._adv('picker', 'p_track', step)
        x_limit = p['pick_x_max']
        if p['sc'] > 0 and p['sc_zone'] > 0 and (self.sc_attempts >= 1):
            x_limit = max(x_limit, p['sc_x_max'])
        ha_far = p['ha'] > 0 and p['ha_zone'] > 0 and (self.h == 'h_hold') and self.yielding
        if ha_far:
            x_limit = max(x_limit, p['ha_x_max'])
        if p['ha'] > 0:
            x_limit = min(x_limit, p['ha_x_max'])
        if self.pk == 'p_track':
            centre, _, _ = S.obb_world(tgt['position'], tgt['quaternion_wxyz'], tgt['bbox'])
            if self.g.get('tcp_offset'):
                centre = centre + np.r_[self.g['tcp_offset'], 0.0]
            n_al = 6
            x_after = centre[0] + v * n_al
            if x_after < tcp[0] - p['align_window']:
                return self._hold(arm, 'track', steps=p['track_hold'])
            if centre[0] > x_limit and self.track_restarts < 3 and (step < 520):
                self.track_restarts += 1
                self.events.append(dict(step=step, track_restart=self.track_restarts, x=round(float(centre[0]), 3)))
                self.on_empty_grasp(step, tgt)
                self.g = None
                self._adv('picker', 'p_wait', step)
                return self._hold(arm, 'wait', steps=p['track_hold'])
            if centre[0] > x_limit:
                self.failure = f'target passed the pick zone (x {centre[0]:.3f})'
                self._adv('picker', 'p_failed', step)
            else:
                target = self._wrist([x_after, centre[1], tcp[2]], self.q_p)
                if abs(centre[0] - tcp[0]) > 0.012 or abs(centre[1] - tcp[1]) > 0.008 or math.degrees(S.angle_between(pose[3:], self.q_p)) > 6.0:
                    if self._stalled(arm, pose, True, step, fast=True):
                        self._easier_grasp(step)
                    return self._move(arm, pose, target, 'track', gripper=self._open(), steps=n_al, step_size=p['fast_step'], rot_step=6.0)
                self._stalled(arm, pose, False, step)
                if x_limit > p['pick_x_max'] and centre[0] > p['pick_x_max'] and (not self.sc_zone_logged):
                    self.sc_zone_logged = True
                    self.events.append(dict(step=step, x_limit=round(float(x_limit), 3), **{'ha_zone' if ha_far and (not (p['sc'] > 0 and p['sc_zone'] > 0 and (self.sc_attempts >= 1))) else 'sc_zone': round(float(centre[0]), 3)}))
                self.target_z_close = float(centre[2])
                self._adv('picker', 'p_intercept', step)
        if self.pk == 'p_intercept':
            centre, _, _ = S.obb_world(tgt['position'], tgt['quaternion_wxyz'], tgt['bbox'])
            if self.g.get('tcp_offset'):
                centre = centre + np.r_[self.g['tcp_offset'], 0.0]
            dz = max(0.0, tcp[2] - self.g['tcp_z'])
            dz_chunk = min(dz, 0.1)
            n_desc = max(2, int(math.ceil(dz_chunk / p['descend_step'])))
            for _ in range(3):
                dist = math.hypot(centre[0] + v * n_desc - tcp[0], dz_chunk) + abs(centre[1] - tcp[1])
                n_desc = max(n_desc, int(math.ceil(dist / p['descend_step'])))
            n_desc = min(n_desc, 25)
            x_target = centre[0] + v * n_desc
            if x_target > x_limit + 0.08:
                self.failure = f'target escaped during intercept (x {centre[0]:.3f})'
                self._adv('picker', 'p_failed', step)
            elif step < getattr(self, 'reseat_lift_until', -1):
                target = self._wrist([x_target, centre[1], max(tcp[2], self.g['tcp_z'] + 0.04)], self.q_p)
                return self._move(arm, pose, target, 'intercept', gripper=self._open(), steps=6, step_size=p['descend_step'])
            else:
                target = self._wrist([x_target, centre[1], tcp[2] - dz_chunk if dz > 0.004 else self.g['tcp_z']], self.q_p)
                if not self.can_commit(step):
                    target = self._wrist([x_target, centre[1], tcp[2] - dz_chunk if dz > 0.004 else tcp[2]], self.q_p)
                    return self._move(arm, pose, target, 'intercept', gripper=self._open(), steps=n_desc, step_size=p['descend_step'])
                if dz > 0.004 or abs(x_target - tcp[0]) > p['intercept_tol']:
                    if self.last_dz is not None and dz > 0.01 and (self.last_dz - dz < 0.004):
                        self.no_descent += 1
                    else:
                        self.no_descent = 0
                    if self.last_dz is not None and dz <= (p['flat_close_dz'] if self.g.get('flat') else p['close_dz']) and (abs(self.last_dz - dz) < 0.002) and (abs(x_target - tcp[0]) <= p['intercept_tol']):
                        self.settled += 1
                    else:
                        self.settled = 0
                    self.last_dz = dz
                    if self.settled >= 2 and self.can_commit(step):
                        self.events.append(dict(step=step, close_settled=round(float(dz), 4)))
                        self.last_dz = None
                        self.no_descent = 0
                        self.settled = 0
                        self._adv('picker', 'p_close', step)
                        self.p_closed = True
                        n = int(p['close_steps'])
                        return self._move(arm, pose, np.r_[pose[:3] + [v * n, 0, 0], pose[3:]], 'grasp', gripper=0.0, steps=n)
                    ceiling = self.g['top_z'] - min(p['min_top_gap'], 0.3 * self.g['height'])
                    if self.g['height'] >= p['band_min_height']:
                        ceiling = min(ceiling, self.g['bottom_z'] + p['band_hi'] * self.g['height'])
                    if self.g.get('ring') and self.no_descent >= 2 and (tcp[2] < self.g['top_z'] - p['ring_engage']):
                        self.events.append(dict(step=step, ring_engaged=round(float(self.g['top_z'] - tcp[2]), 3)))
                        self.last_dz = None
                        self.no_descent = 0
                        self._adv('picker', 'p_close', step)
                        return self._hold(arm, 'intercept', steps=1)
                    if p.get('close_blocked', False) and self.no_descent >= 3 and (dz <= 0.03) and (abs(x_target - tcp[0]) <= p['intercept_tol']) and (abs(centre[1] - tcp[1]) <= 0.015) and self.can_commit(step):
                        self.events.append(dict(step=step, close_blocked=round(float(dz), 4)))
                        self.last_dz = None
                        self.no_descent = 0
                        self._adv('picker', 'p_close', step)
                        self.p_closed = True
                        n = int(p['close_steps'])
                        return self._move(arm, pose, np.r_[pose[:3] + [v * n, 0, 0], pose[3:]], 'grasp', gripper=0.0, steps=n)
                    if p['sc'] > 0 and p['sc_block'] > 0 and (self.no_descent >= int(p['sc_block_n'])) and (dz <= p['sc_block_dz']) and (abs(centre[0] - tcp[0]) <= 0.015) and (abs(centre[1] - tcp[1]) <= 0.02) and self.can_commit(step):
                        self.events.append(dict(step=step, sc_block_close=round(float(dz), 4), n=self.sc_attempts, tcp_z=round(float(tcp[2] - S.BELT_Z), 3), x=round(float(tcp[0]), 3), ext=None if self.sc_wrist_extent() is None else np.round(self.sc_wrist_extent(), 3).tolist()))
                        self.sc_block_closed = True
                        self.last_dz = None
                        self.no_descent = 0
                        self._adv('picker', 'p_close', step)
                        self.p_closed = True
                        n = int(p['close_steps'])
                        return self._move(arm, pose, np.r_[pose[:3] + [v * n, 0, 0], pose[3:]], 'grasp', gripper=0.0, steps=n)
                    if self.no_descent >= 2 and self.raised < 3 and (self.g['tcp_z'] + 0.015 <= ceiling):
                        self.g['tcp_z'] += 0.015
                        self.raised += 1
                        self.no_descent = 0
                        self.events.append(dict(step=step, intercept_raised=round(float(self.g['tcp_z'] - S.BELT_Z), 3)))
                        target = self._wrist([x_target, centre[1], self.g['tcp_z']], self.q_p)
                    return self._move(arm, pose, target, 'intercept', gripper=self._open(), steps=n_desc, step_size=p['descend_step'])
                self.last_dz = None
                self.no_descent = 0
                self._adv('picker', 'p_close', step)
        if self.pk == 'p_close':
            if not self.p_closed:
                self.p_closed = True
                n = int(p['close_steps'])
                target = np.r_[pose[:3] + [v * n, 0, 0], pose[3:]]
                return self._move(arm, pose, target, 'grasp', gripper=0.0, steps=n)
            self.events.append(dict(step=step, target_closed_opening=round(opening, 3)))
            self.close_opening = float(opening)
            self.sc_close_step = step
            self.sc_block_open = float(opening) if float(tcp[2]) - S.BELT_Z <= p['sc_chord_h'] + 0.004 else None
            if opening < p['empty_open'] and self.sc_block_closed and (p['sc'] > 0) and (p['sc_hold'] > 0) and (self.sc_attempts < p['sc_max']) and (step < p['sc_t_max']):
                return self._sc_grip_lost(step, pose, tcp, opening, tgt, stage='p_close')
            self.sc_block_closed = False
            if opening < p['empty_open'] and self.empty_grasps < 2 and (step < 520):
                self.empty_grasps += 1
                self.events.append(dict(step=step, empty_grasp=self.empty_grasps))
                self.on_empty_grasp(step, tgt)
                self.g = None
                self.p_closed = False
                self.lift_z0 = None
                self.last_dz = None
                self.no_descent = 0
                self.raised = 0
                self.raise_up_done = False
                self.raise_up_z = None
                self.keep_grasp_q = None
                self._adv('picker', 'p_wait', step)
                return self._move(arm, pose, np.r_[pose[:3] + [0, 0, 0.08], pose[3:]], 'recover', gripper=1.0, steps=8)
            self._adv('picker', 'p_lift', step)
            self.p_target = np.r_[pose[:3] + [v * 3, 0, p['lift']], pose[3:]]
            self.p_close_pose = np.asarray(pose, float).copy()
            self.lift_try = 0
        if self.pk == 'p_lift':
            if self.lift_z0 is None:
                self.lift_z0 = float(pose[2])
                self.lift_start = step
            if self._hold_missed(step, tgt):
                self.empty_grasps += 1
                self.events.append(dict(step=step, hold_lost=self.empty_grasps))
                self.on_hold_lost(step, tgt)
                self.g = None
                self.p_closed = False
                self.lift_z0 = None
                self.last_dz = None
                self.no_descent = 0
                self.raised = 0
                self.raise_up_done = False
                self.raise_up_z = None
                self.keep_grasp_q = None
                self._adv('picker', 'p_wait', step)
                return self._move(arm, pose, np.r_[pose[:3] + [0, 0, 0.06], pose[3:]], 'recover', gripper=1.0, steps=6)
            if not self._reached(pose, self.p_target, tol=0.008):
                got = float(pose[2]) - self.lift_z0
                stalled = self._stalled(arm, pose, True, step, fast=True)
                long_lift = self.lift_start is not None and step - self.lift_start > p['lift_steps_max']
                if (stalled or long_lift) and got >= p['partial_lift_min']:
                    self.events.append(dict(step=step, partial_lift=round(got, 3), stalled=bool(stalled)))
                elif stalled and self.lift_try < 4:
                    base = np.asarray(S.BASE[arm], float)
                    toward = base[:2] - np.asarray(self.p_close_pose[:2])
                    toward /= max(1e-06, np.linalg.norm(toward))
                    offs = ([0.0, 0.0, 0.03], [toward[0] * 0.05, 0.0, 0.05], [0.0, toward[1] * 0.05, 0.05], [toward[0] * 0.04, toward[1] * 0.04, 0.05])
                    d = np.array(offs[self.lift_try])
                    self.lift_try += 1
                    self.p_target = np.r_[np.asarray(self.p_close_pose[:3]) + d, pose[3:]]
                    self.events.append(dict(step=step, lift_retry=self.lift_try, offset=np.round(d, 3).tolist()))
                    return self._move(arm, pose, self.p_target, 'lift', steps=8, step_size=p['lift_step'] * (0.5 if self._sc_weak() else 1.0))
                else:
                    return self._move(arm, pose, self.p_target, 'lift', steps=8, step_size=p['lift_step'] * (0.5 if self._sc_weak() else 1.0))
            self._stalled(arm, pose, False, step)
            rise = p['lift']
            self.events.append(dict(step=step, target_rise=round(rise, 4)))
            if rise < p['lift'] * 0.5:
                self.failure = f'target not lifted (rise {rise:.3f})'
                self._adv('picker', 'p_failed', step)
            else:
                self._adv('picker', 'p_raise', step)
        if self.pk == 'p_raise' and self._hold_missed(step, tgt):
            self.empty_grasps += 1
            self.events.append(dict(step=step, hold_lost=self.empty_grasps, stage='raise'))
            self.on_hold_lost(step, tgt)
            self.g = None
            self.p_closed = False
            self.lift_z0 = None
            self.last_dz = None
            self.no_descent = 0
            self.raised = 0
            self.raise_up_done = False
            self.raise_up_z = None
            self.keep_grasp_q = None
            self._adv('picker', 'p_wait', step)
            return self._move(arm, pose, np.r_[pose[:3] + [0, 0, 0.04], pose[3:]], 'recover', gripper=1.0, steps=6)
        if self.pk == 'p_raise':
            if self.h == 'h_failed' or abs(bk['centre'][0]) > 0.5:
                self.failure = self.failure or 'basket not held; nowhere to drop'
                self._adv('picker', 'p_failed', step)
                return self._hold(arm, 'recover', steps=10)
            if self.drop_tcp is None:
                hang = self.g['tcp_z'] - self.g['bottom_z'] + p['hang_margin']
                rim_z = S.BELT_Z + self._park_h() + self.basket_dims(bk)['rim_above_floor']
                carry_z = rim_z + p['drop_clearance'] + hang
                self.drop_tcp = np.array([tcp[0] + 0.03, p['park'][1] + p['drop_side'] * p['drop_dy'], carry_z])
                self.q_drop = S.grasp_quaternion(p['psi_drop'], p['theta_drop'], 0.0)
                if self._sc_weak() and p['sc_gentle_theta'] > p['theta_drop']:
                    self.theta_drop_now = float(p['sc_gentle_theta'])
                    self.q_drop = S.grasp_quaternion(p['psi_drop'], self.theta_drop_now, 0.0)
                if self.g.get('flat') and p['flat_theta_drop'] > 0:
                    self.theta_drop_now = float(p['flat_theta_drop'])
                    self.q_drop = S.grasp_quaternion(p['psi_drop'], self.theta_drop_now, 0.0)
                self.events.append(dict(step=step, raise_tcp=self.drop_tcp.round(3).tolist(), wrist_reach=round(S.wrist_reach('left', S.wrist_from_tcp(self.drop_tcp, self.q_drop)), 3)))
            if not self.raise_up_done and p.get('raise_up_first', False):
                if self.raise_up_z is None:
                    z_up = tcp[2]
                    for dz in np.arange(0.01, 0.26, 0.01):
                        zz = tcp[2] + dz
                        if zz > self.drop_tcp[2] - 0.02 or S.wrist_reach(arm, S.wrist_from_tcp([tcp[0], tcp[1], zz], pose[3:])) > p['reach_limit']:
                            break
                        z_up = zz
                    self.raise_up_z = float(z_up)
                up = np.array([tcp[0], tcp[1], self.raise_up_z])
                target_up = self._wrist(up, pose[3:])
                if not self._reached(pose, target_up, tol=0.012) and (not self._stalled(arm, pose, True, step)):
                    return self._move(arm, pose, target_up, 'lift', steps=10, step_size=p['raise_step'])
                self._stalled(arm, pose, False, step)
                self.raise_up_done = True
                self.events.append(dict(step=step, raise_up_done=round(float(tcp[2]), 3)))
            if self.keep_grasp_q is None:
                qg = pose[3:].copy()
                self.keep_grasp_q = bool(p.get('keep_grasp_q', False)) and bool(S.wrist_reach(arm, S.wrist_from_tcp(self.drop_tcp, qg)) <= p['reach_limit'])
                if self.keep_grasp_q:
                    self.q_drop = qg
                    self.events.append(dict(step=step, carry_grasp_orientation=True))
            target = self._wrist(self.drop_tcp, self.q_drop)
            if not self._reached(pose, target, tol=0.012, ang=6.0):
                if self._stalled(arm, pose, True, step):
                    self.drop_tcp[2] -= 0.02
                    if not self.keep_grasp_q:
                        self.theta_drop_now = max(15.0, self.theta_drop_now - 10.0)
                        self.q_drop = S.grasp_quaternion(p['psi_drop'], self.theta_drop_now, 0.0)
                    self.events.append(dict(step=step, easier_raise=dict(z=round(float(self.drop_tcp[2]), 3), theta=self.theta_drop_now)))
                    target = self._wrist(self.drop_tcp, self.q_drop)
                if self._sc_weak() and p['raise_chunk'] <= 0:
                    if not getattr(self, '_sc_gentle_logged', False):
                        self._sc_gentle_logged = True
                        self.events.append(dict(step=step, sc_gentle=round(float(self.close_opening), 3)))
                    rs, rr, ch = (0.5 * p['raise_step'], 0.5 * p['raise_rot_step'], 10)
                    d = target[:3] - pose[:3]
                    n = float(np.linalg.norm(d))
                    ang = S.angle_between(pose[3:], target[3:])
                    f = min(1.0, ch * rs / max(n, 1e-09), math.radians(ch * rr) / max(ang, 1e-09))
                    if f < 1.0:
                        target = np.r_[pose[:3] + d * f, slerp(pose[3:], target[3:], f)]
                    return self._move(arm, pose, target, 'lift', steps=ch, step_size=rs, rot_step=rr)
                if p['raise_chunk'] > 0:
                    d = target[:3] - pose[:3]
                    n = float(np.linalg.norm(d))
                    ang = S.angle_between(pose[3:], target[3:])
                    f = min(1.0, p['raise_chunk'] * p['raise_step'] / max(n, 1e-09), math.radians(p['raise_chunk'] * p['raise_rot_step']) / max(ang, 1e-09))
                    if f < 1.0:
                        target = np.r_[pose[:3] + d * f, slerp(pose[3:], target[3:], f)]
                    return self._move(arm, pose, target, 'lift', steps=int(p['raise_chunk']), step_size=p['raise_step'], rot_step=p['raise_rot_step'])
                return self._move(arm, pose, target, 'lift', steps=10, step_size=p['raise_step'], rot_step=p['raise_rot_step'])
            self._stalled(arm, pose, False, step)
            self._adv('picker', 'p_carry', step)
        if self.pk == 'p_carry':
            if self.h not in ('h_hold', 'h_done', 'h_raise'):
                if self.h == 'h_failed':
                    self.failure = self.failure or 'basket not held; nowhere to drop'
                    self._adv('picker', 'p_failed', step)
                    return self._hold(arm, 'recover', steps=10)
                return self._hold(arm, 'carry', steps=p['track_hold'])
            if (p['basket_yield'] > 0 or p['ha'] > 0) and self.carry_xy is None and (self.b2h_shift is None) and (not self.basket_home) and (self.carry_wait < (p['ha_wait'] if p['ha'] > 0 else 12)):
                self.carry_wait += 1
                return self._hold(arm, 'carry', steps=p['track_hold'])
            if p['b2h'] > 0 and self.carry_xy is None:
                if self.b2h_shift is None:
                    cx = float(bk['centre'][0])
                    bx = float(np.clip(tcp[0] + p['b2h_in'], p['b2h_x_min'], cx))
                    self.b2h_shift = bx - cx
                    self.carry_wait = 0
                    if (p['sc'] > 0 and p['sc_zone'] > 0 and (self.sc_attempts >= 1) or p['ha'] > 0) and self.park_pose is not None:
                        self.b2h_shift += float(state['right_ee_pose'][0]) - float(self.park_pose[0])
                    if p['b2h_rel'] > 0:
                        hz = float(S.tcp_position(np.asarray(state['right_ee_pose'], float))[2])
                        if p['ha'] > 0 and self.park_pose is not None:
                            hz = min(hz, float(S.tcp_position(np.asarray(self.park_pose, float))[2]) + 0.01)
                        self.drop_tcp[2] = max(float(self.drop_tcp[2]), hz + p['b2h_rel'])
                    self.events.append(dict(step=step, b2h_shift=round(self.b2h_shift, 3), hand_x=round(float(tcp[0]), 3), carry_z=round(float(self.drop_tcp[2]), 3)))
                if not self.b2h_arrived and self.carry_wait < p['b2h_wait']:
                    self.carry_wait += 1
                    if tcp[2] < self.drop_tcp[2] - 0.012:
                        up = self._wrist([tcp[0], tcp[1], self.drop_tcp[2]], self.q_drop)
                        if not self._stalled(arm, pose, True, step):
                            return self._move(arm, pose, up, 'carry', steps=8, step_size=0.01)
                        self.drop_tcp[2] = float(tcp[2])
                    self._stalled(arm, pose, False, step)
                    return self._hold(arm, 'carry', steps=p['track_hold'])
                long_dir = np.asarray(bk['long_dir'], float).copy()
                long_dir[2] = 0
                long_dir /= max(1e-09, np.linalg.norm(long_dir))
                side = p['drop_side'] * (1 if long_dir[1] >= 0 else -1)
                self.carry_xy = bk['centre'][:2] + side * p['drop_dy'] * long_dir[:2] - np.array([p['b2h_in'], 0.0])
            if self.carry_xy is None:
                long_dir = np.asarray(bk['long_dir'], float).copy()
                long_dir[2] = 0
                long_dir /= max(1e-09, np.linalg.norm(long_dir))
                side = p['drop_side'] * (1 if long_dir[1] >= 0 else -1)
                self.carry_xy = bk['centre'][:2] + side * p['drop_dy'] * long_dir[:2]
            self.drop_tcp = np.array([self.carry_xy[0], self.carry_xy[1], self.drop_tcp[2]])
            target = self._wrist(self.drop_tcp, self.q_drop)
            if self.p_target is None:
                self.events.append(dict(step=step, drop_tcp=self.drop_tcp.round(3).tolist(), wrist_reach=round(S.wrist_reach('left', target[:3]), 3)))
                self.p_target = target
            if not self._reached(pose, target, tol=0.012, ang=6.0):
                short = float(np.hypot(*self.drop_tcp[:2] - tcp[:2]))
                accept = False
                near = p['dl'] > 0 and p['dl_accept'] > 0 and (short <= p['dl_accept']) and (abs(float(self.drop_tcp[2] - tcp[2])) <= 0.02)
                if self._stalled(arm, pose, True, step, fast=bool(near)):
                    if near and S.wrist_reach('left', pose[:3]) < p['reach_down']:
                        self.events.append(dict(step=step, dl_accept=round(short, 3), tcp=np.round(tcp, 3).tolist(), wrist_reach=round(S.wrist_reach('left', pose[:3]), 3)))
                        accept = True
                    else:
                        self.drop_tcp[2] -= 0.02
                        if not self.keep_grasp_q:
                            self.theta_drop_now = max(15.0, self.theta_drop_now - 10.0)
                            self.q_drop = S.grasp_quaternion(p['psi_drop'], self.theta_drop_now, 0.0)
                        self.events.append(dict(step=step, easier_carry=dict(z=round(float(self.drop_tcp[2]), 3), theta=self.theta_drop_now)))
                if not accept:
                    return self._move(arm, pose, target, 'carry', steps=12, step_size=0.005 if self._sc_weak() else 0.01)
            self._stalled(arm, pose, False, step)
            self._adv('picker', 'p_release', step)
        if self.pk == 'p_release':
            if opening < 0.9:
                return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=8)
            if p['sc_shake'] > 0 and self._sc_weak() and (self.sc_shake_n < 7):
                if self.sc_shake_n == 0:
                    self.sc_shake_pose = np.asarray(pose, float).copy()
                    self.events.append(dict(step=step, sc_shake=round(float(self.sc_block_open), 3)))
                k = self.sc_shake_n
                self.sc_shake_n += 1
                base = self.sc_shake_pose
                tcp0 = S.tcp_position(base)
                if k in (0, 5):
                    tgt_pose = np.r_[base[:3] + [0, 0, -0.036], base[3:]]
                elif k in (1, 6, 4):
                    tgt_pose = base
                else:
                    tgt_pose = self._wrist(tcp0, S.grasp_quaternion(p['psi_drop'], self.theta_drop_now, 30.0 if k == 2 else -30.0))
                return self._move(arm, pose, tgt_pose, 'retreat', gripper=1.0, steps=3, step_size=0.012, rot_step=6.0)
            self.released = True
            self._adv('picker', 'p_retreat', step)
            self.p_target = np.r_[pose[:3] + [0, 0, 0.06], pose[3:]]
        if self.pk == 'p_retreat':
            if not self._reached(pose, self.p_target, tol=0.012):
                return self._move(arm, pose, self.p_target, 'retreat', steps=8, step_size=0.01)
            self._adv('picker', 'p_done', step)
        return self._hold(arm, 'done' if self.pk == 'p_done' else 'recover', steps=10)

    def proposal(self, obs, step, initial, snap):
        if snap is None:
            raise ActionError('Scripted picking needs an object estimate snapshot')
        state = obs['state']
        tgt = snap['objects'].get('target')
        h = self.holder(step, state, snap)
        pk = self.picker(step, state, snap)
        h_moving = h['skill'] != 'hold'
        p_moving = pk['skill'] != 'hold'
        if h_moving and p_moving:
            atomic = [x for x in (h, pk) if x.get('phase') in ('grasp', 'release')]
            if atomic:
                n = max((self._chunk_steps(x, state) for x in atomic))
            else:
                n = min(self._chunk_steps(h, state), self._chunk_steps(pk, state))
            for x in (h, pk):
                if x in atomic:
                    x['steps'] = n
                else:
                    self._fit_chunk(x, n, state)
            return dict(skill='parallel', phase=pk.get('phase', 'unknown'), arms=dict(left=pk, right=h), explanation='both arms')
        if h_moving:
            return h
        if p_moving:
            return pk
        return dict(skill='hold', arm='left', phase=pk.get('phase', 'hold'), steps=int(min(h.get('steps', 4), pk.get('steps', 4))))
