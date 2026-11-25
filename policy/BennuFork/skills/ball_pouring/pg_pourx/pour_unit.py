"""One bottle -> one container pour with a FORCED arm (pourx)."""
import numpy as np
from pg_agent.controller import slerp
from pg_agent.rigid import rotation
from .scripted_pour import ScriptedPour
from . import geometry as G


PHASE_MAP = dict(transport='carry', tilt='carry', pour='place', right='carry', topark='carry')


class BottlePour:
    def __init__(self, cfg, arm, bottle, bowl, table_z, overrides=None, frame_yaw=0.):
        """bottle: measure_bottle() dict (centre, shape); bowl: measure_cup() dict (centre, top_z, height, radius)."""
        c = dict(cfg); c.update(overrides or {})
        self.inner = ScriptedPour(c); self.inner.force_arm = arm; self.arm = arm; self.cfg = c
        from .scripted_pour import DEFAULTS
        for k, v in DEFAULTS.items():
            if isinstance(v, int) and not isinstance(v, bool): self.inner.p[k] = int(float(self.inner.p[k]))
        if c.get('pour_schedule'): self.inner.p['pour_schedule'] = c['pour_schedule']
        mt = float(c.get('max_pour_tilt', 0) or 0)
        if mt > 0:
            self.inner.p['pin_tilt'] = min(float(self.inner.p['pin_tilt']), mt)
            sch = self.inner.p.get('pour_schedule') or []
            self.inner.p['pour_schedule'] = [(min(float(t), mt), int(n)) for t, n in sch]
        self.shape = bottle['shape']; self.inner.shape = self.shape; self.inner.table_z = table_z
        self.wrist_tracking = bool(int(float(c.get('wrist_tracking', 1))))
        self.bottle_in_wrist = None; self.closure_relation = None; self.closed = False; self.wrist_fit = None; self.wrist_fits = 0
        a_ = np.radians(float(frame_yaw)); self.Rz = np.array([[np.cos(a_), -np.sin(a_), 0.], [np.sin(a_), np.cos(a_), 0.], [0., 0., 1.]])
        self.frame_yaw = float(frame_yaw)
        if abs(self.frame_yaw) > 1e-6: self.wrist_tracking = False
        bottle = dict(bottle, centre=self._to_task_xy(bottle['centre'])); bowl = dict(bowl, centre=self._to_task_xy(bowl['centre']))
        r = float(bowl['radius']); h = float(bowl['height'])
        self.estimate = dict(table_z=table_z, bottle=dict(position=[bottle['centre'][0], bottle['centre'][1], table_z], quaternion_wxyz=[1., 0, 0, 0]),
                             cup=dict(position=[bowl['centre'][0], bowl['centre'][1], table_z + h / 2], quaternion_wxyz=[1., 0, 0, 0],
                                      bbox=[[-r, -r, -h / 2], [r, r, h / 2]], radius=r))

    @property
    def stage(self): return self.inner.stage

    def _to_task_xy(self, xy): return (self.Rz.T @ np.r_[np.asarray(xy, float)[:2], 0.])[:2].tolist()

    def _q_rz(self, sign):
        a_ = sign * np.radians(self.frame_yaw); return np.array([np.cos(a_ / 2), 0., 0., np.sin(a_ / 2)])

    def _pose_to_task(self, pose):
        pose = np.asarray(pose, float); return np.r_[self.Rz.T @ pose[:3], G.quat_multiply(self._q_rz(-1), pose[3:])]

    def _obs_to_task(self, obs):
        if abs(self.frame_yaw) < 1e-6: return obs
        st = dict(obs['state'])
        for s_ in ('left', 'right'):
            if f'{s_}_ee_pose' in st: st[f'{s_}_ee_pose'] = self._pose_to_task(st[f'{s_}_ee_pose']).tolist()
        return dict(obs, state=st)

    def _prop_to_world(self, prop):
        if abs(self.frame_yaw) < 1e-6 or prop.get('skill') != 'move_delta': return prop
        prop = dict(prop); prop['delta_xyz'] = (self.Rz @ np.asarray(prop['delta_xyz'], float)).tolist()
        if 'target_quaternion' in prop: prop['target_quaternion'] = [float(x) for x in G.quat_multiply(self._q_rz(+1), prop['target_quaternion'])]
        return prop

    def world_wrist(self, task_pose):
        task_pose = np.asarray(task_pose, float); return np.r_[self.Rz @ task_pose[:3], G.quat_multiply(self._q_rz(+1), task_pose[3:])]

    def context(self):
        ctx = self.inner.context()
        ctx.update(closed=self.closed, wrist_fit=self.wrist_fit, wrist_fits=self.wrist_fits)
        return ctx

    def _track_wrist(self, obs, arm):
        from . import wrist_track
        if 'cam_' + arm + '_wrist' not in obs.get('vision', {}): return
        try:
            out = wrist_track.fit_rotations(obs, arm, self.closure_relation, self.shape, None, lam=0.1, grid=5., span=30.)
            if out and out.get('ok'): out = wrist_track.fit_rotations(obs, arm, np.array(out['relation']), self.shape, None, lam=0.1, grid=1.25, span=5.) or out
        except Exception as exc:
            self.wrist_fit = dict(ok=False, reason=f'{type(exc).__name__}: {exc}'); return
        self.wrist_fit = {k: v for k, v in (out or {}).items() if k != 'relation'}; self.wrist_fit['stage'] = self.inner.stage
        if not out or not out.get('ok'): return
        rel = np.array(out['relation'], float)
        if self.inner.stage == 'pour' and self.inner.measured_relation and self.bottle_in_wrist is not None:
            prev = self.bottle_in_wrist; a = float(self.inner.p['relation_alpha'])
            ang = np.degrees(G.angle_between(prev[3:], rel[3:]))
            if ang * a > self.inner.p['relation_max_step']: a = self.inner.p['relation_max_step'] / ang
            rel = np.r_[prev[:3] + a * (rel[:3] - prev[:3]), slerp(prev[3:], rel[3:], a)]
            w = np.asarray(obs['state'][arm + '_ee_pose'], float)
            out['tilt_after'] = G.tilt_angle_degrees(G.quaternion(rotation(w[3:]) @ rotation(rel[3:])))
            self.wrist_fit['tilt_filtered'] = out['tilt_after']
        self.bottle_in_wrist = rel; self.inner.bottle_in_wrist = rel; self.inner.measured_relation = True; self.wrist_fits += 1
        if out.get('tilt_after') is not None:
            bias = float(self.cfg.get('tilt_bias_right', 0.)) if arm == 'right' else 0.
            self.inner.measured_tilt = float(out['tilt_after']) - bias

    def proposal(self, obs, step):
        snap = dict(mode='OBSERVATION_ESTIMATE', objects=self.estimate, measured_grippers={}, fluid={})
        wobs = obs; obs = self._obs_to_task(obs)
        arm = self.arm
        if self.closed and self.bottle_in_wrist is not None:
            if self.closure_relation is None and self.inner.closure_relation is not None: self.closure_relation = np.array(self.inner.closure_relation, float)
            if self.wrist_tracking and self.closure_relation is not None and self.inner.stage in ('tilt', 'pour', 'right'): self._track_wrist(wobs, arm)
            w = np.asarray(obs['state'][arm + '_ee_pose']); rw = rotation(w[3:])
            self.estimate['bottle']['position'] = (w[:3] + rw @ self.bottle_in_wrist[:3]).tolist()
            self.estimate['bottle']['quaternion_wxyz'] = G.quaternion(rw @ rotation(self.bottle_in_wrist[3:])).tolist()
        prop = self.inner.proposal(obs, step, None, snap)
        from pg_agent.observations import PHASES
        if prop.get('phase') not in PHASES: prop = dict(prop, phase=PHASE_MAP.get(prop.get('phase'), 'carry'))
        if prop.get('skill') == 'gripper' and float(prop.get('gripper', 1)) < 0.5 and not self.closed:
            w = np.asarray(obs['state'][arm + '_ee_pose']); b = self.estimate['bottle']
            self.bottle_in_wrist = G.bottle_in_wrist(w, np.r_[b['position'], b['quaternion_wxyz']]); self.closed = True
        if self.closed and int(float(self.cfg.get('squeeze', 0))) and prop.get('skill') in ('move_delta', 'hold'):
            if prop.get('skill') == 'hold':
                prop = dict(skill='move_delta', arm=prop.get('arm', self.arm), phase=prop.get('phase', 'hold'), delta_xyz=[0., 0., 0.], steps=int(prop.get('steps', 10)))
            prop = dict(prop, gripper=0.)
        return self._prop_to_world(prop)
