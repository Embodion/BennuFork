"""Demo-style fast pour (pourx, opt-in with cfg unit=fast)."""
import math
import numpy as np
from pg_agent import robot as S
from pg_agent.rigid import rotation
from pg_agent.skills import _move
from . import geometry as G

FAST_DEFAULTS = dict(fast_grasp_z=-1., fast_pitch=0., fast_pre_back=0.07, fast_lift=0.08, fast_clear=0.03, fast_lip_inset=0.01,
                     fast_tilts='60/95/115/130/145/155', fast_steps='6/6/5/4/3/2', fast_hold=2, fast_back='110/60/0', fast_max_yaw=0., fast_reach=0.38, fast_retries=2, squeeze=0, fast_own_side=0, fast_squeeze_pour=0, fast_squeeze_hold_steps=0)


def _floats(v): return [float(x) for x in str(v).split('/') if x != '']


class FastPour:
    def __init__(self, cfg, arm, bottle, bowl, table_z):
        self.p = {k: cfg.get(k, v) for k, v in FAST_DEFAULTS.items()}
        self.arm = arm; self.inner = self; self.shape = bottle['shape']; self.table_z = float(table_z)
        self.bxy = np.asarray(bottle['centre'], float)[:2]; self.bowl = np.asarray(bowl['centre'], float)[:2]
        self.rim = float(bowl.get('top_z', table_z + bowl.get('height', 0.04)))
        self.stage = 'select'; self.failure = None; self.closed = False; self.events = []; self.way = []; self.best = None
        self.force_sign = None; self.park_wrist = None; self.pause_after_lift = False
        gz = float(self.p['fast_grasp_z'])
        self.grasp_local_z = float(self.shape['neck']) if gz <= 0 else gz; self.rel = None; self.tilt = 0.; self.calls = 0
        self.Rz = np.eye(3); self.frame_yaw = 0.
        self.estimate = dict(bottle=dict(position=[self.bxy[0], self.bxy[1], self.table_z], quaternion_wxyz=[1., 0, 0, 0]))
        d = self.bxy - S.SHOULDER[arm][:2]; yaw = math.degrees(math.atan2(-d[0], d[1]))
        yaw = float(np.clip(yaw, -float(self.p['fast_max_yaw']), float(self.p['fast_max_yaw'])))
        self.q = S.grasp_quaternion(yaw, float(self.p['fast_pitch'])); self.app = S.approach_axis(self.q); self.yaw = yaw
        self.hold_q = S.grasp_quaternion(0., 0.)

    def _to_task_xy(self, xy): return list(np.asarray(xy, float)[:2])
    def _pose_to_task(self, pose): return np.asarray(pose, float)

    def context(self):
        return dict(stage=self.stage, arm=self.arm, tilt=round(self.tilt, 1), failure=self.failure, events=self.events[-8:], unit='fast',
                    yaw=round(self.yaw, 1), sign=self.force_sign, grasp_local_z=self.grasp_local_z)

    def advance(self, st):
        self.events.append(dict(stage=self.stage, to=st)); self.stage = st; self.way = []; self.best = None; self.calls = 0

    def bottle_pose_for_tilt(self, theta):
        """Bottle pose tilted by theta about the hand's horizontal approach direction with the pouring lip over the bowl."""
        u = np.r_[self.app[0], self.app[1], 0.]; u /= np.linalg.norm(u)
        rq = G.axis_angle_quaternion(u, self.force_sign * math.radians(theta)); R = rotation(rq); ax = R[:, 2]
        H = float(self.shape['mouth']); lip = float(self.shape['lip'])
        down = np.array([0., 0., -1.]); perp = down - ax * float(ax @ down); n = np.linalg.norm(perp)
        lip_off = perp / n * lip if n > 1e-6 else np.zeros(3)
        side = np.r_[ax[:2], 0.]; side = side / max(np.linalg.norm(side), 1e-9)
        lip_t = np.r_[self.bowl - float(self.p['fast_lip_inset']) * side[:2], self.rim + float(self.p['fast_clear'])]
        mouth = lip_t - lip_off; pos = mouth - R @ np.array([0., 0., H])
        low = min((pos + R @ np.array([0., 0., z]))[2] - r * math.sqrt(max(0., 1 - ax[2] ** 2)) for z, r in self.shape['ring'])
        if low < self.rim + 0.02: pos = pos + np.array([0., 0., self.rim + 0.02 - low])
        return np.r_[pos, rq]

    def wrist_for(self, bottle_pose): return G.wrist_for_bottle(bottle_pose, self.rel)

    def choose_sign(self):
        """Mouth swings toward +s * (u x z): pick the side whose pouring wrist is comfortably reachable."""
        if int(float(self.p['fast_own_side'])):
            bx = float(self.bowl[0])
            same = (bx < -0.07) if self.arm == 'left' else (bx > 0.07)
            if not same:
                self.force_sign = +1 if self.arm == 'left' else -1; self.events.append(dict(sign=self.force_sign, rule='own_side')); return
        best = None
        for s in (+1, -1):
            self.force_sign = s; w = self.wrist_for(self.bottle_pose_for_tilt(145.))
            r = S.wrist_reach(self.arm, w[:3]); cost = abs(r - float(self.p['fast_reach']))
            if best is None or cost < best[0]: best = (cost, s)
        self.force_sign = best[1]; self.events.append(dict(sign=best[1], cost=round(best[0], 3)))

    def follow(self, pose, phase, gripper=None, tol=0.01, ang=5., patience=4):
        while self.way:
            w, step, rot = self.way[0]
            if np.linalg.norm(pose[:3] - w[:3]) < tol and math.degrees(S.angle_between(pose[3:], w[3:])) < ang:
                self.way.pop(0); self.best = None; continue
            d = float(np.linalg.norm(pose[:3] - w[:3])) + 0.05 * S.angle_between(pose[3:], w[3:])
            if self.best is None or self.best[0] is not w or d < self.best[1] - 0.003: self.best = (w, d, 0)
            else: self.best = (w, self.best[1], self.best[2] + 1)
            if self.best[2] >= patience:
                self.best = None; self.way.pop(0)
                if not self.way: return 'stuck'
                continue
            return _move(self.arm, pose, w, phase, gripper=gripper, step_size=step, rot_step=rot)
        return 'done'

    def proposal(self, obs, step):
        prop = self._proposal(obs, step)
        if self.closed and self.stage != 'done' and int(float(self.p.get('squeeze', 0))) and prop.get('skill') in ('move_delta', 'hold'):
            if prop.get('skill') == 'hold':
                prop = dict(skill='move_delta', arm=self.arm, phase=prop.get('phase', 'hold'), delta_xyz=[0., 0., 0.], steps=int(prop.get('steps', 10)))
            prop = dict(prop, gripper=0.)
        elif self.closed and self.stage in ('tilt', 'pour', 'right') and int(float(self.p.get('fast_squeeze_pour', 0))) and prop.get('skill') in ('move_delta', 'hold'):
            if prop.get('skill') == 'hold':
                hs = int(float(self.p.get('fast_squeeze_hold_steps', 0))) or int(prop.get('steps', 10))
                prop = dict(skill='move_delta', arm=self.arm, phase=prop.get('phase', 'hold'), delta_xyz=[0., 0., 0.], steps=hs)
            if not any(e.get('squeeze_pour') for e in self.events): self.events.append(dict(squeeze_pour=self.stage))
            prop = dict(prop, gripper=0.)
        return prop

    def _proposal(self, obs, step):
        self.calls += 1; arm = self.arm; pose = np.asarray(obs['state'][f'{arm}_ee_pose'], float)
        if self.closed and self.rel is not None:
            rw = rotation(pose[3:]); self.estimate['bottle']['position'] = (pose[:3] + rw @ self.rel[:3]).tolist()
        for _ in range(4):
            if self.stage == 'select':
                g = np.r_[self.bxy, self.table_z + self.grasp_local_z]
                pre = g - float(self.p['fast_pre_back']) * self.app
                top = self.table_z + float(self.shape['length'])
                hover = np.r_[pre[:2], max(top + 0.03, pre[2])]
                self.way = [(S.wrist_pose_for_tcp(hover, self.q), 0.012, 6.), (S.wrist_pose_for_tcp(pre, self.q), 0.010, 6.)] \
                    if S.tcp_position(pose)[2] < top + 0.02 or True else []
                self.g = g; self.stage = 'pregrasp'
            if self.stage == 'pregrasp':
                r = self.follow(pose, 'approach', gripper=1., patience=5)
                if r == 'stuck':
                    self.retries = getattr(self, 'retries', 0) + 1
                    if self.retries <= int(self.p['fast_retries']):
                        self.events.append(dict(pregrasp_retry=self.retries, step=int(step))); self.advance('select'); continue
                    self.failure = 'pregrasp stalled'; self.advance('failed'); continue
                if r != 'done': return r
                self.advance('approach'); self.way = [(S.wrist_pose_for_tcp(self.g, self.q), 0.005, 4.)]
            if self.stage == 'approach':
                r = self.follow(pose, 'approach', gripper=1., tol=0.006, patience=4)
                if r not in ('done', 'stuck'): return r
                self.advance('close'); return dict(skill='gripper', arm=arm, phase='grasp', gripper=0., steps=12)
            if self.stage == 'close':
                b = np.r_[self.bxy, self.table_z, 1., 0., 0., 0.]
                self.rel = G.bottle_in_wrist(pose, b); self.closed = True
                self.advance('lift'); self.way = [(np.r_[pose[:2], pose[2] + float(self.p['fast_lift']), pose[3:]], 0.008, 4.)]
            if self.stage == 'lift':
                r = self.follow(pose, 'lift', patience=3)
                if r not in ('done', 'stuck'): return r
                self.choose_sign(); self.advance('waitlift')
            if self.stage == 'waitlift':
                if self.pause_after_lift: return dict(skill='hold', arm=arm, phase='hold', steps=5)
                self.advance('tilt')
                tilts = _floats(self.p['fast_tilts']); steps = _floats(self.p['fast_steps'])
                w0 = self.wrist_for(self.bottle_pose_for_tilt(tilts[0]))
                up = self.wrist_for(np.r_[self.estimate['bottle']['position'][:2], self.estimate['bottle']['position'][2], 1., 0., 0., 0.])
                via = np.r_[w0[:2], max(pose[2], w0[2] + 0.04), up[3:]]
                self.way = [(via, 0.012, 6.)] + [(self.wrist_for(self.bottle_pose_for_tilt(t)), 0.010, s) for t, s in zip(tilts, steps)]
                self.tilts = tilts
            if self.stage == 'tilt':
                r = self.follow(pose, 'carry', tol=0.012, ang=6., patience=4)
                n_done = len(self.tilts) + 1 - len(self.way); self.tilt = self.tilts[max(0, min(len(self.tilts), n_done) - 1)] if n_done > 0 else 0.
                if r not in ('done', 'stuck'): return r
                self.advance('pour'); self.hold = 0
            if self.stage == 'pour':
                self.hold += 1
                if self.hold <= int(self.p['fast_hold']): return dict(skill='hold', arm=arm, phase='place', steps=10)
                self.advance('right')
                self.way = [(self.wrist_for(self.bottle_pose_for_tilt(t)) if t > 0 else None, 0.012, 6.) for t in _floats(self.p['fast_back'])]
                last = self.way[-1]
                if last[0] is None:
                    w_up = self.wrist_for(self.bottle_pose_for_tilt(1.)); w_up = np.r_[w_up[:2], w_up[2] + 0.03, w_up[3:]]
                    self.way[-1] = (w_up, 0.012, 6.)
            if self.stage == 'right':
                r = self.follow(pose, 'carry', tol=0.015, ang=6., patience=4)
                if r not in ('done', 'stuck'): return r
                self.tilt = 0.; self.advance('done')
            if self.stage in ('done', 'failed'):
                return dict(skill='hold', arm=arm, phase='done', steps=10)
        return dict(skill='hold', arm=arm, phase='hold', steps=4)
