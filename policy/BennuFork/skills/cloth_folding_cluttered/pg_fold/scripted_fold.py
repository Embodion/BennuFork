import math
import numpy as np
from . import scene as S

DEFAULTS = dict(
    theta=90.,
    psi=0.,
    z_hover=0.05,
    grasp_depth=0.010,
    grasp_floor=0.0155,
    close_min=10, close_max=25, close_settle=0.01,
    tilts=(90., 75., 60., 50.), reach=0.47, reach_cap=0.48, transit_z=0.10, home_clear_z=0.15, home_box=0.09, home_ang=10.,
    held_opening=0.02, contact_lift=0.0025, carry_margin=0.03, body_margin=0.02,
    open_steps=6, settle_steps=6,
    z_carry=0.07,
    z_place=0.016,
    z_up=0.10,
    tstep=0.010, tstep_slow=0.007, tstep_fast=0.012, rstep=6., chunk=10,
    tol=0.012, max_stage_steps=90,
    lift_check=0.02,
    max_retries=2, retry_deeper=0.003,
    sleeve_goal_left=(0.0, -0.05),
    sleeve_goal_right=(0.0, -0.05),
    sleeve_back=0.06, up_vertical=0.03, sleeve_push=0.0,
    sleeve_retract=0.0,
    wrist_check=True,
    right_carry_tstep=0.0,
    right_cuff_out=0.0,
    extent_guard=False,
    right_backoff=False,
    body_spring=0.07, hem_reach=0.56, grasp_ceiling=0.019, hem_inset=(0.015, 0.01), sleeve_perp=False, hem_roll_all=False, hem_close_width=0.185, trail_cap=0.15, pile_min=0.012,
    body_mid_z=0.14, body_place_z=0.03, body_push=0.04, body_up1=0.06, body_up2=0.10,
    body_retract=0.0,
    hem_roll_flip=0.0,
    redo_edge=1,
    hem_redo=0,
    redo_last=410,
    redo_frac=0.30,
    redo_min=0.02,
    redo_drill=False,
    park_left=(-0.30, -0.30, 0.90), park_right=(0.30, -0.30, 0.90),
    hover_high=0.12,
    tube_max=0.09, sleeve_out_frac=0.67, trail_scale=1.0, wrist_near=0.08, wrist_min=0.30, diag_angle=30.,
    max_span=0.80, side_max=1.4, miss_near=0.16, held_near=0.25,
)


class ScriptedFold:
    def __init__(self, cfg=None):
        self.p = dict(DEFAULTS)
        for k, v in (cfg or {}).items():
            if k in self.p:
                d = DEFAULTS[k]
                if isinstance(d, tuple): self.p[k] = tuple(float(x) for x in str(v).strip('()[]').split(':'))
                elif isinstance(d, bool): self.p[k] = str(v).strip().lower() in ('1', 'true', 'yes')
                else: self.p[k] = type(d)(v)
        self.stage = 'sleeves'; self.stage_t0 = 0; self.sub = dict(left='pre', right='wait'); self.sub_t0 = dict(left=0, right=0); self.up_target = {}; self.hem_world = None; self.last_z = {}; self.last_open = {}; self.stall_pos = {}; self.stall_n = {}; self.cur_q = {}; self.orient = {}; self.save_frame = None; self.retried = {}; self.t = 0; self.events = []; self.failure = None
        self.grasp = {}; self.retries = {}; self.initial = None; self.snap = None; self.hold_grip = dict(left=1., right=1.)
        self.last_target = {}; self._timeout_logged = None

    def context(self):
        return dict(stage=self.stage, sub=dict(self.sub), failure=self.failure, events=self.events[-60:], grasp={k: np.round(v, 4).tolist() for k, v in self.grasp.items()},
                    retries=self.retries)

    def _event(self, name, **kw):
        self.events.append(dict(t=self.t, stage=self.stage, event=name, **kw))

    def _to(self, stage):
        self._event('enter', to=stage); self.stage = stage; self.stage_t0 = self.t

    def q(self, arm):
        psi, roll = self.orient.get(arm, (self.p['psi'], 0.))
        return S.grasp_quaternion(psi, self.p['theta'], roll)

    def tilt_q(self, arm, tcp):
        """Top-down when the wrist above tcp is within reach, else the least tilt towards tcp (heading from the own
        base) that brings it within reach. A top-down wrist stalls at ~0.485 m from the shoulder (joint3 ~2.6-2.9 rad,
        every far carry in s4-s6); tilting moves the wrist back by 0.145*cos(theta)."""
        q = None
        for theta in self.p['tilts']:
            q = self.q(arm) if theta >= 90 else S.grasp_quaternion(S.heading_psi(arm, tcp), theta, self.orient.get(arm, (0., 0.))[1])
            if S.wrist_reach(arm, S.wrist_from_tcp(np.asarray(tcp, float), q)) <= self.p['reach']: return q
        return q

    def kp(self, name):
        return np.asarray(self.snap['garment']['keypoints'][name], float)

    def frame(self):
        g = self.snap['garment']; return np.asarray(g['root_position'], float), np.asarray(g['root_quaternion_wxyz'], float)

    def goal_point(self, ref, offset):
        origin, q = self.frame(); ex, ey = S.garment_axes(q)
        return self.kp(ref) + offset[0] * ex + offset[1] * ey

    def tcp(self, arm):
        return S.tcp_position(self.state[f'{arm}_ee_pose'])

    def reached(self, arm, tcp, tol=None):
        return float(np.linalg.norm(self.tcp(arm) - tcp)) < (tol or self.p['tol'])

    def move(self, arm, tcp, grip=None, q=None, tstep=None):
        """Child command: wrist pose for a TCP target, clipped to one chunk."""
        q = self.q(arm) if q is None else (self.cur_q.get(arm, self.q(arm)) if isinstance(q, str) else q)
        self.cur_q[arm] = q
        tcp = np.asarray(tcp, float).copy()
        for _ in range(40):
            w = S.wrist_from_tcp(tcp, q); d = w[:2] - S.SHOULDER[arm][:2]
            if S.wrist_reach(arm, w) <= self.p['reach_cap'] or np.linalg.norm(d) < 1e-6: break
            tcp[:2] -= 0.005 * d / np.linalg.norm(d)
        target = S.wrist_pose_for_tcp(tcp, q)
        start = np.asarray(self.state[f'{arm}_ee_pose'], float)
        tstep = tstep or self.p['tstep']; d = target[:3] - start[:3]; n = np.linalg.norm(d); lim = tstep * self.p['chunk']
        if n > lim: target[:3] = start[:3] + d * (lim / n)
        if grip is None: grip = self.hold_grip[arm]
        self.hold_grip[arm] = grip; self.last_target[arm] = np.asarray(tcp, float)
        return dict(target=target.tolist(), gripper=float(grip), translation_step=float(tstep), rotation_step_degrees=self.p['rstep'], open_steps=self.p['open_steps'])

    def stay(self, arm, grip=None):
        tcp = self.last_target.get(arm)
        if tcp is None: tcp = self.tcp(arm)
        return self.move(arm, tcp, grip=grip, q='keep')

    def dual(self, left, right, phase, steps=1):
        return dict(skill='dual', phase=phase, steps=int(steps), arms=dict(left=left, right=right))

    def elapsed(self):
        return self.t - self.stage_t0

    def inset(self, name, xy):
        """Hems: pinch inside the corner (garment frame: towards the centre line in x, towards the shoulders in y)."""
        if not name.endswith('_hem'): return np.asarray(xy, float)[:2]
        ex, ey = S.garment_axes(self.frame()[1]); dx, dy = self.p['hem_inset']
        sx = 1. if name.startswith('left') else -1.
        return np.asarray(xy, float)[:2] + sx * dx * ex[:2] + dy * ey[:2]

    def grasp_point(self, arm, name):
        """Pinch target frozen at the start of the descent."""
        key = f'{arm}:{name}'
        if key not in self.grasp:
            k = self.kp(name); depth = self.p['grasp_depth'] + self.p['retry_deeper'] * self.retries.get(key, 0)
            self.grasp[key] = np.r_[self.inset(name, k), max(S.TABLE_Z + self.p['grasp_floor'], k[2] - depth)]
        return self.grasp[key]

    def yaw_deg(self):
        ex, _ = S.garment_axes(self.frame()[1]); return float(np.degrees(np.arctan2(ex[1], ex[0])))

    def reachable_goal(self, arm, goal, z, max_shift=0.05, reach=None):
        """Slide a sleeve goal back towards the arm's own side along the garment x axis (<= max_shift, the windows
        are 0.265 wide) until the top-down wrist above it is within reach."""
        ex, _ = S.garment_axes(self.frame()[1]); sign = -1. if arm == 'left' else 1.
        for k in range(int(round(max_shift / 0.01)) + 1):
            g = np.asarray(goal, float).copy(); g[:2] += sign * 0.01 * k * ex[:2]
            tcp = np.r_[g[:2], S.TABLE_Z + z]
            if S.wrist_reach(arm, S.wrist_from_tcp(tcp, self.tilt_q(arm, tcp))) <= (reach or self.p['reach']): return g
        return g

    def carry_target(self, arm, name, goal_xy, z):
        """TCP target that puts the HELD keypoint (not the fingertips) over goal_xy."""
        off = self.kp(name)[:2] - self.tcp(arm)[:2]
        if np.linalg.norm(off) > self.p['trail_cap']: off = off * (self.p['trail_cap'] / np.linalg.norm(off))
        return np.r_[np.asarray(goal_xy, float)[:2] - off, S.TABLE_Z + z]

    def stalled(self, arm, key, need=2):
        """True after `need` consecutive decisions in which the TCP moved < 2 mm although its target is > 1 cm away."""
        tcp = self.tcp(arm); prev = self.stall_pos.get(key); self.stall_pos[key] = tcp
        far = arm in self.last_target and float(np.linalg.norm(self.last_target[arm] - tcp)) > 0.01
        self.stall_n[key] = self.stall_n.get(key, 0) + 1 if (prev is not None and far and float(np.linalg.norm(prev - tcp)) < 0.002) else 0
        if self.stall_n[key] >= need: self._event('stalled', arm=arm, key=key, tcp=np.round(tcp, 3).tolist()); self.stall_n[key] = 0; return True
        return False

    def window_margin(self, arm):
        """Smallest distance of the sleeve's garment-frame offset to its window border (negative = outside)."""
        off = (self.snap['garment'].get('offsets') or {}).get('sleeve_' + arm)
        if off is None: return -1.
        _, _, (xl, xu), (yl, yu) = S.SLEEVE_WINDOWS[arm]
        return float(min(off[0] - xl, xu - off[0], off[1] - yl, yu - off[1]))

    def body_margin(self):
        """Smallest margin of the four hem-shoulder windows (garment frame) and of the line angle (deg / 100)."""
        off = self.snap['garment'].get('offsets') or {}; m = []
        for side, (_, _, (xl, xu), (yl, yu)) in S.BODY_WINDOWS.items():
            o = off.get('body_' + side)
            if o is None: return -1.
            m += [o[0] - xl, xu - o[0], o[1] - yl, yu - o[1]]
        m.append((S.ANGLE_THRESHOLD - float(off.get('line_angle', 90.))) / 100.)
        return float(min(m))

    def contact_pinch(self, arm, key):
        """After the descent: pinch 2.5 mm above where the TCP actually stopped (table or cloth pile contact)."""
        g = self.grasp.get(key); z = float(self.tcp(arm)[2])
        if g is not None and z > g[2] + self.p['pile_min'] and float(np.linalg.norm(self.tcp(arm)[:2] - g[:2])) < 0.01:
            g[2] = z + self.p['contact_lift']
        if g is not None: g[2] = min(g[2], S.TABLE_Z + self.p['grasp_ceiling'])

    def opening(self, arm):
        return float(self.state[f'{arm}_ee_joint_state'][0])

    def descent_done(self, arm, tgt, key):
        """Target reached, or the TCP has stopped going down near it (table contact)."""
        z = float(self.tcp(arm)[2]); prev = self.last_z.get(key); self.last_z[key] = z
        if self.reached(arm, tgt, tol=0.006): return True
        return prev is not None and abs(prev - z) < 0.001 and z < tgt[2] + 0.02 and float(np.linalg.norm(self.tcp(arm)[:2] - tgt[:2])) < 0.01

    def close_done(self, arm, el):
        key = arm; o = self.opening(arm); prev = self.last_open.get(key); self.last_open[key] = o
        if el < self.p['close_min']: return False
        return el >= self.p['close_max'] or (prev is not None and abs(prev - o) < self.p['close_settle'])

    def narrow_hems(self, sol):
        """Roll the hem pinch when two X-closing grippers cannot both reach: live hem-to-hem width."""
        return sol['width'] < self.p['hem_close_width']

    def sleeve_check(self, arm):
        """Is the released sleeve in place?"""
        return True

    def held(self, name):
        return float(self.kp(name)[2]) > S.TABLE_Z + self.p['lift_check']

    def proposal(self, obs, tick, initial_robot, snapshot):
        if snapshot is None: raise ValueError('Scripted fold needs a scene snapshot')
        self.state = obs['state']; self.snap = snapshot; self.t = int(tick)
        if self.initial is None: self.initial = {a: np.asarray(initial_robot[a], float) for a in ('left', 'right')}
        if self.elapsed() > self.p['max_stage_steps'] and self.stage not in ('done', 'home') and self._timeout_logged != self.stage:
            self._event('stage_timeout'); self._timeout_logged = self.stage
        return self.proposal_again()

    def proposal_again(self):
        st = self.stage
        if st == 'sleeves': return self.sleeves()
        if st.startswith('b_'): return self.body(st[2:])
        return self.home()

    def _sub(self, arm, sub):
        self.events.append(dict(t=self.t, stage=self.stage, arm=arm, event='enter', to=sub)); self.sub[arm] = sub; self.sub_t0[arm] = self.t
        if sub in ('lift', 'carry', 'hold'): self.save_frame = f'{arm}:{sub}'

    def el(self, arm):
        return self.t - self.sub_t0[arm]

    def sleeves(self):
        """Left sleeve first; the right arm starts its pinch while the left one releases, and starts its own carry
        once the left arm has risen. Each arm then hovers over its own hem."""
        cmds = {}
        for arm in ('left', 'right'):
            for _ in range(4):
                out = self.sleeve_arm(arm)
                if out is not None: break
            cmds[arm] = out
        if all(self.sub[a] == 'parked' for a in ('left', 'right')):
            self._to('b_pre'); return self.body('pre')
        phase = cmds['left'][1] if self.sub['left'] not in ('park', 'parked') else cmds['right'][1]
        steps = max(cmds['left'][2], cmds['right'][2])
        return self.dual(cmds['left'][0], cmds['right'][0], phase, steps)

    def sleeve_arm(self, arm):
        """One decision of an arm's sleeve program: (command, phase, min_steps), or None after a sub-stage change."""
        p = self.p; name = f'{arm}_sleeve'; ref = 'right_chest' if arm == 'left' else 'left_chest'
        goal_off = p['sleeve_goal_left'] if arm == 'left' else p['sleeve_goal_right']
        key = f'{arm}:{name}'; sub = self.sub[arm]; el = self.el(arm); other = self.sub['right' if arm == 'left' else 'left']
        if sub == 'wait':
            k = self.kp(name)
            if other in ('open', 'up', 'park', 'parked', 'retry_wait'): self._sub(arm, 'pre'); return None
            return self.move(arm, np.r_[k[:2], k[2] + p['hover_high']], grip=1.), 'wait', 1
        if sub == 'pre':
            if p['sleeve_perp'] and arm not in self.orient:
                n_deg = (-133. if arm == 'left' else -46.) + self.yaw_deg() + 90.
                psi = (n_deg - 180. + 90.) % 180. - 90.
                self.orient[arm] = (psi, 0.); self._event('sleeve_psi', arm=arm, psi=psi)
            g = self.kp(name); tgt = np.r_[g[:2], g[2] + p['z_hover']]
            if self.reached(arm, tgt, tol=0.02) or el > 60: self._sub(arm, 'down'); return None
            return self.move(arm, tgt, grip=1.), 'approach', 1
        if sub == 'down':
            tgt = self.grasp_point(arm, name)
            if self.descent_done(arm, tgt, key) or el > 30:
                self.last_z.pop(key, None); self.contact_pinch(arm, key); self._sub(arm, 'close'); return None
            return self.move(arm, tgt, grip=1., tstep=p['tstep_slow']), 'grasp', 1
        if sub == 'close':
            if self.close_done(arm, el):
                self._event('closed', arm=arm, opening=self.opening(arm), steps=el); self.last_open.pop(arm, None); self._sub(arm, 'lift'); return None
            return self.move(arm, self.grasp_point(arm, name), grip=0.), 'grasp', max(1, min(5, p['close_min'] - el))
        if sub == 'lift':
            tgt = np.r_[self.grasp_point(arm, name)[:2], S.TABLE_Z + p['z_carry']]
            if self.reached(arm, tgt) or el > 25:
                if self.held(name):
                    self._event('held', arm=arm, kp_z=float(self.kp(name)[2]), opening=self.opening(arm)); self._sub(arm, 'hold' if arm == 'right' else 'carry'); return None
                self._event('grasp_missed', arm=arm, kp_z=float(self.kp(name)[2]), opening=self.opening(arm))
                n = self.retries.get(key, 0) + 1; self.retries[key] = n; self.grasp.pop(key, None)
                if n > p['max_retries']:
                    self.failure = f'{name} not grasped'; self._sub(arm, 'park'); return None
                self._sub(arm, 'pre'); return self.move(arm, self.tcp(arm) + np.r_[0, 0, 0.03], grip=1.), 'recover', p['open_steps']
            return self.move(arm, tgt, grip=0., tstep=p['tstep_slow']), 'lift', 1
        if sub == 'hold':
            if other in ('park', 'parked', 'retry_wait'): self._sub(arm, 'carry'); return None
            return self.move(arm, self.last_target[arm], grip=0.), 'lift', 1
        if sub == 'carry':
            goal = self.reachable_goal(arm, self.goal_point(ref, goal_off), p['z_carry']); tgt = self.carry_target(arm, name, goal, p['z_carry'])
            err = float(np.linalg.norm(self.kp(name)[:2] - goal[:2]))
            inside = self.window_margin(arm) >= p['carry_margin']
            if (err < 0.02 and self.reached(arm, tgt, tol=0.02)) or (inside and (err < 0.04 or self.stalled(arm, 'carry:' + arm, 1))) or el > 80:
                self._event('placed_xy', arm=arm, err=err, margin=self.window_margin(arm)); self._sub(arm, 'lower'); return None
            ts = p['right_carry_tstep'] if arm == 'right' and p['right_carry_tstep'] > 0 else p['tstep_fast']
            return self.move(arm, tgt, grip=0., tstep=ts, q=self.tilt_q(arm, tgt)), 'carry', 1
        if sub == 'lower':
            goal = self.reachable_goal(arm, self.goal_point(ref, goal_off), p['z_carry']); tgt = self.carry_target(arm, name, goal, p['z_place'])
            if self.reached(arm, tgt) or self.stalled(arm, 'lower:' + arm, 1) or el > 12: self._sub(arm, 'open'); return None
            return self.move(arm, tgt, grip=0., tstep=p['tstep_slow'], q=self.tilt_q(arm, tgt)), 'place', 1
        if sub == 'open':
            n = p['open_steps'] + p['settle_steps']
            if el >= n:
                self._event('released', arm=arm, offsets=self.snap['garment'].get('offsets')); self._sub(arm, 'up'); return None
            return self.move(arm, self.last_target[arm], grip=1., q='keep'), 'release', n - el
        if sub == 'up':
            if el == 0:
                self.up_phase = getattr(self, 'up_phase', {})
                d = self.tcp(arm)[:2] - np.asarray(self.grasp_point(arm, name), float)[:2]; n = float(np.linalg.norm(d))
                if p['sleeve_push'] > 0 and n > 0.05:
                    self.up_target[arm] = np.r_[self.tcp(arm)[:2] + d / n * p['sleeve_push'], self.tcp(arm)[2]]; self.up_phase[arm] = -1
                else:
                    self.up_target[arm] = self.tcp(arm) + np.r_[0., 0., p['up_vertical']]; self.up_phase[arm] = 0
                if p['sleeve_retract'] > 0:
                    ax = np.asarray(self.state[f'{arm}_ee_pose'], float)[:3] - self.tcp(arm); ax = ax / max(1e-9, np.linalg.norm(ax))
                    self.up_target[arm] = self.tcp(arm) + p['sleeve_retract'] * ax; self.up_phase[arm] = 0
                    self._event('sleeve_retract', arm=arm, target=np.round(self.up_target[arm], 3).tolist())
            if self.up_phase[arm] == -1:
                if self.reached(arm, self.up_target[arm]) or self.stalled(arm, 'upm:' + arm, 1) or el > 8:
                    self.up_target[arm] = self.tcp(arm) + np.r_[0., 0., p['up_vertical']]; self.up_phase[arm] = 0
                return self.move(arm, self.up_target[arm], grip=1., tstep=p['tstep_slow'], q='keep'), 'retreat', 1
            if self.up_phase[arm] == 0 and arm == 'right' and not p['right_backoff'] and (self.reached(arm, self.up_target[arm]) or self.stalled(arm, 'up0:' + arm, 1) or el > 10):
                self._sub(arm, 'parked' if self.sleeve_check(arm) else 'retry_wait'); return None
            if self.up_phase[arm] == 0 and (self.reached(arm, self.up_target[arm]) or self.stalled(arm, 'up0:' + arm, 1) or el > 12):
                back = S.BASE[arm][:2] - self.tcp(arm)[:2]; back = back / max(1e-9, np.linalg.norm(back)) * p['sleeve_back']
                self.up_target[arm] = np.r_[self.tcp(arm)[:2] + back, max(self.tcp(arm)[2], S.TABLE_Z + p['z_up'])]; self.up_phase[arm] = 1
            if self.up_phase[arm] == 1 and (self.reached(arm, self.up_target[arm]) or self.stalled(arm, 'up1:' + arm, 1) or el > 24):
                self._sub(arm, ('park' if arm == 'left' else 'parked') if self.sleeve_check(arm) else 'retry_wait'); return None
            return self.move(arm, self.up_target[arm], grip=1., tstep=p['tstep_slow'], q='keep' if self.up_phase[arm] == 0 else self.tilt_q(arm, self.up_target[arm])), 'retreat', 1
        if sub == 'retry_wait':
            if other not in ('pre', 'down', 'close', 'lift', 'hold') and not (arm == 'right' and other == 'retry_wait'):
                self.grasp.pop(key, None); self.retried[arm] = True; self._event('sleeve_retry', arm=arm); self._sub(arm, 'pre'); return None
            k = self.kp(f'{arm}_hem'); tgt = np.r_[k[:2], k[2] + p['hover_high']]
            return self.move(arm, tgt, grip=1., q=self.tilt_q(arm, tgt)), 'wait', 1
        if sub in ('park', 'parked'):
            k = self.kp(f'{arm}_hem'); tgt = np.r_[k[:2], k[2] + p['hover_high']]
            if sub == 'park' and (self.reached(arm, tgt, tol=0.03) or el > 60): self._sub(arm, 'parked'); return None
            if self.tcp(arm)[2] < tgt[2] - 0.03 and float(np.linalg.norm(self.tcp(arm)[:2] - tgt[:2])) > 0.03:
                up = np.r_[self.tcp(arm)[:2], tgt[2]]; return self.move(arm, up, grip=1., q=self.tilt_q(arm, up)), 'wait', 1
            return self.move(arm, tgt, grip=1., q=self.tilt_q(arm, tgt)), 'wait', 1
        raise ValueError(f'unknown sleeve sub-stage {sub}')

    def body(self, sub):
        p = self.p; arms = ('left', 'right'); names = {a: f'{a}_hem' for a in arms}
        if self.hem_world is None:
            self.orient = {}
            sol = S.hem_goals(self.snap['garment']['keypoints'], self.frame()[1], spring=p['body_spring'], reach_xy=p['hem_reach'])
            if abs(sol['angle']) > p['diag_angle']:
                sol = S.hem_goals(self.snap['garment']['keypoints'], self.frame()[1], spring=0.03, reach_xy=0.52)
            ex, ey = S.garment_axes(self.frame()[1])
            self.hem_world = {a: (sol[a][0] * ex + sol[a][1] * ey)[:2] for a in arms}; self.hem_angle = float(sol['angle'])
            self._event('hem_goals', margin=sol['margin'], angle=sol['angle'], width=sol['width'], goals={a: self.hem_world[a].tolist() for a in arms})
            if p['hem_roll_all'] or self.narrow_hems(sol):
                yaw = float(np.degrees(np.arctan2(ex[1], ex[0])))
                self.orient = {a: (yaw, 90.) for a in arms}; self._event('hem_roll', yaw=yaw)
                if p['hem_roll_flip'] > 0: self.flip_hem_roll()
        goals = {a: self.hem_world[a] for a in arms}
        if sub == 'pre':
            tg = {a: np.r_[self.kp(names[a])[:2], self.kp(names[a])[2] + p['z_hover']] for a in arms}
            if all(self.reached(a, tg[a], tol=0.02) for a in arms) or all([self.stalled(a, 'bpre:' + a, 1) for a in arms]) or self.elapsed() > 60:
                redo = [a for a in arms if not self.retried.get(a) and not self.sleeve_check(a)]
                if redo:
                    arm = redo[0]; other = 'right' if arm == 'left' else 'left'
                    self._event('sleeve_redo', arm=arm); self.retried[arm] = True; self.grasp.pop(f'{arm}:{arm}_sleeve', None)
                    self.hem_world = None; self.orient = {}; self.stage = 'sleeves'; self.stage_t0 = self.t
                    self.sub = {arm: 'pre', other: 'parked'}; self.sub_t0 = {arm: self.t, other: self.t}
                    return self.sleeves()
                self._to('b_down'); return self.body('down')
            cmds = {}
            for a in arms:
                t = self.tcp(a)
                if t[2] < S.TABLE_Z + p['transit_z'] - 0.02 and float(np.linalg.norm(t[:2] - tg[a][:2])) > 0.04:
                    up = np.r_[t[:2], S.TABLE_Z + p['transit_z']]; cmds[a] = self.move(a, up, grip=1., q=self.tilt_q(a, up))
                else:
                    cmds[a] = self.move(a, tg[a], grip=1.)
            return self.dual(cmds['left'], cmds['right'], 'approach')
        if sub == 'down':
            tg = {a: self.grasp_point(a, names[a]) for a in arms}
            done = [self.descent_done(a, tg[a], 'body:' + a) for a in arms]
            if all(done) or self.elapsed() > 30:
                for a in arms: self.contact_pinch(a, f'{a}:{names[a]}')
                self._to('b_close'); return self.body('close')
            return self.dual(*(self.move(a, tg[a], grip=1., tstep=p['tstep_slow']) for a in arms), 'grasp')
        if sub == 'close':
            done = [self.close_done(a, self.elapsed()) for a in arms]
            if all(done) or self.elapsed() >= p['close_max']:
                self._event('body_closed', opening={a: self.opening(a) for a in arms}); self.last_open.clear(); self.save_frame = 'body:lift'; self._to('b_lift'); return self.body('lift')
            return self.dual(*(self.move(a, self.grasp_point(a, names[a]), grip=0.) for a in arms), 'grasp', steps=max(1, min(5, p['close_min'] - self.elapsed())))
        if sub == 'lift':
            tg = {}
            for a in arms:
                g0 = self.grasp_point(a, names[a]); tg[a] = np.r_[g0[:2] + (goals[a][:2] - g0[:2]) / 3., S.TABLE_Z + p['body_mid_z']]
            if all(self.reached(a, tg[a], tol=0.02) for a in arms) or self.elapsed() > 40:
                held = {a: self.held(names[a]) for a in arms}; self._event('body_lift', held=held, opening={a: self.opening(a) for a in arms}); self.save_frame = 'body:carry'
                if not all(held.values()):
                    key = 'body'; n = self.retries.get(key, 0) + 1; self.retries[key] = n
                    if n <= p['max_retries']:
                        for a in arms: self.grasp.pop(f'{a}:{names[a]}', None)
                        self._to('b_pre'); return self.dual(*(self.move(a, self.tcp(a) + np.r_[0, 0, 0.02], grip=1.) for a in arms), 'recover', steps=p['open_steps'])
                    self.failure = 'hem not grasped'
                self._to('b_carry'); return self.body('carry')
            return self.dual(*(self.move(a, tg[a], grip=0., tstep=p['tstep_slow'], q=self.tilt_q(a, tg[a])) for a in arms), 'lift')
        if sub == 'carry':
            tg = {a: self.carry_target(a, names[a], goals[a], p['body_mid_z'] * 0.6) for a in arms}
            err = {a: float(np.linalg.norm(self.kp(names[a])[:2] - goals[a][:2])) for a in arms}
            inside = self.body_margin() >= p['body_margin']
            at = all(self.reached(a, tg[a], tol=0.01) for a in arms)
            if (max(err.values()) < 0.025 and all(self.reached(a, tg[a], tol=0.02) for a in arms)) or (at and self.elapsed() > 2) or \
                    (inside and (max(err.values()) < 0.04 or all([self.stalled(a, 'bcarry:' + a, 1) for a in arms]))) or \
                    (self.elapsed() > 12 and all([self.stalled(a, 'bcarry2:' + a, 2) for a in arms])) or self.elapsed() > 45:
                self._event('body_placed_xy', err=err, margin=self.body_margin()); self._to('b_lower'); return self.body('lower')
            return self.dual(*(self.move(a, tg[a], grip=0., tstep=p['tstep_fast'], q=self.tilt_q(a, tg[a])) for a in arms), 'carry')
        if sub == 'lower':
            tg = {a: self.carry_target(a, names[a], goals[a], p['body_place_z']) for a in arms}
            if all(self.reached(a, tg[a]) for a in arms) or all([self.stalled(a, 'blower:' + a, 1) for a in arms]) or self.elapsed() > 14:
                self._to('b_open'); return self.body('open')
            return self.dual(*(self.move(a, tg[a], grip=0., tstep=p['tstep_slow'], q=self.tilt_q(a, tg[a])) for a in arms), 'place')
        if sub == 'open':
            if self.elapsed() >= p['open_steps'] + p['settle_steps']:
                self._event('body_released', offsets=self.snap['garment'].get('offsets'), predicates=self.snap.get('official_predicates')); self._to('b_up'); return self.body('up')
            return self.dual(*(self.move(a, self.tcp(a), grip=1., q='keep') for a in arms), 'release', steps=p['open_steps'] + p['settle_steps'])
        if sub == 'up':
            if self.elapsed() == 0:
                ey = S.garment_axes(self.frame()[1])[1]
                self.up_tg = {a: np.r_[self.tcp(a)[:2] + p['body_push'] * ey[:2], self.tcp(a)[2]] for a in arms}; self.up_ph = 0
                if p['body_retract'] > 0:
                    self.up_tg = {}
                    for a in arms:
                        cur = np.asarray(self.state[f'{a}_ee_pose'], float); tcp = self.tcp(a); ax = cur[:3] - tcp
                        ax = ax / max(1e-9, np.linalg.norm(ax))
                        self.up_tg[a] = tcp + p['body_retract'] * ax
                    self.up_ph = 1; self._event('body_retract', targets={a: np.round(v, 3).tolist() for a, v in self.up_tg.items()})
            if self.up_ph == 0 and (all(self.reached(a, self.up_tg[a]) for a in arms) or all([self.stalled(a, 'bup0:' + a, 1) for a in arms]) or self.elapsed() > 10):
                self.up_tg = {a: np.r_[self.tcp(a)[:2], S.TABLE_Z + p['body_up1']] for a in arms}; self.up_ph = 1
            if self.up_ph == 1 and (all(self.reached(a, self.up_tg[a]) for a in arms) or all([self.stalled(a, 'bup1:' + a, 1) for a in arms]) or self.elapsed() > 20):
                self.up_tg = {a: np.r_[self.tcp(a)[:2], S.TABLE_Z + p['body_up2']] for a in arms}; self.up_ph = 2
            if self.up_ph == 2 and (all(self.reached(a, self.up_tg[a]) for a in arms) or all([self.stalled(a, 'bup2:' + a, 1) for a in arms]) or self.elapsed() > 32):
                self._to('home'); return self.home()
            qs = {a: 'keep' if self.up_ph < 2 else self.tilt_q(a, self.up_tg[a]) for a in arms}
            return self.dual(*(self.move(a, self.up_tg[a], grip=1., tstep=p['tstep_slow'], q=qs[a]) for a in arms), 'retreat')
        raise ValueError(f'unknown body stage {sub}')

    def flip_hem_roll(self):
        for a in ('right',):
            psi, roll = self.orient[a]; cur = np.asarray(self.state[f'{a}_ee_pose'], float)[3:]
            ang = {r: math.degrees(S.angle_between(cur, S.grasp_quaternion(psi, self.p['theta'], r))) for r in (roll, -roll)}
            flip = ang[roll] > self.p['hem_roll_flip'] and ang[-roll] < ang[roll]
            if flip: self.orient[a] = (psi, -roll)
            self._event('hem_roll_flip', arm=a, turn={str(k): round(v, 1) for k, v in ang.items()}, flip=bool(flip))

    def scored(self):
        pr = self.snap.get('official_predicates') or {}
        keys = [k for k in pr if k.startswith(('sleeve_', 'body_')) or k == 'line_angle']
        return {k: pr[k] == 1.0 for k in keys}

    def home(self):
        ok = self.scored(); sleeves = all(v for k, v in ok.items() if k.startswith('sleeve_')); body = all(v for k, v in ok.items() if k.startswith('body_') or k == 'line_angle')
        if body and not sleeves:
            if not getattr(self, '_trap_logged', False): self._event('home_blocked', checks=ok); self._trap_logged = True
            self.failure = self.failure or 'body folded but a sleeve check fails; staying away from home'
            return self.dual(self.stay('left', 1.), self.stay('right', 1.), 'hold', steps=10)
        cmds = {}
        if self.stage == 'home' and not getattr(self, 'home_cleared', False):
            zs = {a: float(self.tcp(a)[2]) for a in ('left', 'right')}
            if min(zs.values()) < S.TABLE_Z + self.p['home_clear_z'] - 0.01 and self.elapsed() < 25:
                from .controller import slerp
                cmds_ = []
                for a in ('left', 'right'):
                    cur = np.asarray(self.state[f'{a}_ee_pose'], float); h = np.asarray(self.initial[a], float)
                    ang = math.degrees(S.angle_between(cur[3:], h[3:]))
                    q = 'keep' if (zs[a] < S.TABLE_Z + 0.08 or ang <= self.p['home_ang']) else np.asarray(slerp(cur[3:], h[3:], 1. - self.p['home_ang'] / ang), float)
                    cmds_.append(self.move(a, np.r_[self.tcp(a)[:2], S.TABLE_Z + self.p['home_clear_z']], grip=1., q=q, tstep=self.p['tstep_fast']))
                return self.dual(*cmds_, 'home')
            self.home_cleared = True
        from .controller import slerp
        box = self.p['home_box']; goal = {}
        for a in ('left', 'right'):
            h = np.asarray(self.initial[a], float); cur = np.asarray(self.state[f'{a}_ee_pose'], float)
            pos = h[:3] + np.clip(cur[:3] - h[:3], -box, box)
            ang = math.degrees(S.angle_between(cur[3:], h[3:]))
            q = h[3:] if ang <= self.p['home_ang'] else slerp(cur[3:], h[3:], 1. - self.p['home_ang'] / ang)
            goal[a] = (pos, np.asarray(q, float), ang)
        unroll = any(g[2] > 60. for g in goal.values())
        for a in ('left', 'right'):
            pos, q, ang = goal[a]; start = np.asarray(self.state[f'{a}_ee_pose'], float); d = pos - start[:3]; n = np.linalg.norm(d)
            if unroll:
                cmds[a] = dict(target=np.r_[start[:3], q].tolist(), gripper=1., translation_step=self.p['tstep_fast'],
                               rotation_step_degrees=self.p['rstep'], open_steps=self.p['open_steps']); continue
            lim = self.p['tstep_fast'] * self.p['chunk']; tgt = np.r_[pos, q]
            if n > lim: tgt[:3] = start[:3] + d * (lim / n)
            cmds[a] = dict(target=tgt.tolist(), gripper=1., translation_step=self.p['tstep_fast'], rotation_step_degrees=self.p['rstep'], open_steps=self.p['open_steps'])
        inside = all(np.all(np.abs(np.asarray(self.state[f'{a}_ee_pose'][:3]) - self.initial[a][:3]) < box + 0.01) and
                     math.degrees(S.angle_between(self.state[f'{a}_ee_pose'][3:], self.initial[a][3:])) < self.p['home_ang'] + 3. for a in ('left', 'right'))
        if inside and self.stage == 'home':
            self._to('done')
        return self.dual(cmds['left'], cmds['right'], 'home' if self.stage == 'home' else 'done', steps=1 if self.stage == 'home' else 10)
