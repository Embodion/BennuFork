"""Shared pieces of the insertx controllers: event log, initial pose capture, a scripted op queue (motion.Script), hand frames and the both-arms Home."""
import math
import numpy as np
from pg_agent import skills as K, robot as S
from . import motion as M

DOWN = np.array([0., 0., -1.])
MEET = np.array([0., -0.17, 0.97])


def side(x): return 'left' if float(x) < 0 else 'right'
def other(arm): return 'right' if arm == 'left' else 'left'


HOME_Q = np.array([0.70710678, 0., 0., 0.70710678])


def hand(approach, closing):
    """Hand with this approach and closing LINE: of the two signs (both pinch the same), the one nearer the start hand."""
    qa = M.frame(approach, closing); qb = M.frame(approach, -np.asarray(closing, float))
    return qa if S.angle_between(HOME_Q, qa) <= S.angle_between(HOME_Q, qb) else qb


def near(q_ref, approach, closing):
    """Same, but the sign nearer q_ref: for turns of a hand that already holds something (its closing line must stay
    continuous; the other sign is a ~180 deg roll - official demos turn the held coin/charger by pitch alone)."""
    qa = M.frame(approach, closing); qb = M.frame(approach, -np.asarray(closing, float))
    return qa if S.angle_between(q_ref, qa) <= S.angle_between(q_ref, qb) else qb


class Base:
    _count = 0

    def __init__(self, cfg, perception):
        self.cfg = cfg; self.per = perception; self.events = []; self.initial = None; self.skill = None
        self.script = M.Script(self.log); self.stage = 'start'; self.started = False; self.home_skill = None; self.finished = False
        Base._count += 1; self.ep_i = Base._count

    def log(self, step, **kw):
        row = dict(step=step, stage=self.stage)
        for k, v in kw.items(): row[k] = v.round(4).tolist() if isinstance(v, np.ndarray) else v
        self.events.append(row)

    def pose(self, obs, arm): return np.asarray(obs['state'][f'{arm}_ee_pose'], float)
    def tcp(self, obs, arm): return S.tcp_position(self.pose(obs, arm))
    def opening(self, obs, arm): return float(obs['state'][f'{arm}_ee_joint_state'][0])

    def go(self, arm, tcp, q, step=0.012, rot=6., grip=None, tol=0.006, name='move', patience=4):
        return M.Move({arm: M.wrist(tcp, q)}, step=step, rot_step=rot, gripper={arm: grip} if grip is not None else None, tol=tol,
                      name=name, patience=patience, chunk=getattr(self, 'chunk', None))

    def go2(self, targets, step=0.012, rot=6., tol=0.008, name='move2'):
        return M.Move({a: M.wrist(t, q) for a, (t, q) in targets.items()}, step=step, rot_step=rot, tol=tol, name=name,
                      chunk=getattr(self, 'chunk', None))

    def home_op(self):
        ctl = self

        class _Home(M.Op):
            def __init__(self): self.sk = K.Home(ctl.initial)
            def step(self, obs):
                p = self.sk.step(obs)
                if p is None: self.done = True; self.ok = bool(self.sk.result and self.sk.result['ok'])
                return p
        return _Home()

    def fast_home(self, rise=0.04):
        """Both arms straight back to their start poses (rise a little first)."""
        def f(obs):
            ops = []
            lift = {a: (self.tcp(obs, a) + [0, 0, rise], self.pose(obs, a)[3:]) for a in ('left', 'right')}
            ops.append(self.go2(lift, step=0.012, rot=6., tol=0.01, name='rise'))
            ops.append(M.Move({a: self.initial[a] for a in ('left', 'right')}, step=0.012, rot_step=6., gripper={'left': 1., 'right': 1.},
                              tol=0.02, ang=6., patience=4, phase='home', name='home'))
            return ops
        return M.Call(f, name='fast home')

    def save_view(self, obs, name):
        import os
        from pg_agent.observations import save_observation
        d = os.environ.get('PG_AGENT_RUN_DIR')
        if d:
            self.n_saved = getattr(self, 'n_saved', 0) + 1
            try: save_observation(obs, f'{d}/frames/{name}_ep{self.ep_i:02d}_{self.n_saved:02d}_{self.step_now:03d}')
            except Exception: pass

    D7_STAGES = ('pick', 'take', 'handover', 'repinch', 'insert', 'align', 'turn', 'look slit', 'look', 'descend')

    def proposal(self, obs, step, initial=None):
        if initial and self.initial is None: self.initial = {k: np.asarray(v, float) for k, v in initial.items()}
        self.step_now = step
        if self.cfg.get('d7_frames'):
            self.d7_n = getattr(self, 'd7_n', -1) + 1
            if self.d7_n % 2 == 0 and self.stage in self.D7_STAGES:
                self.save_view(obs, 'd7')
        if not self.started:
            self.started = True
            try: self.plan(obs, step)
            except Exception as exc: self.log(step, plan_error=f'{type(exc).__name__}: {exc}'); self.script.push(self.home_op())
        p = self.script.step(obs, step)
        if p is None:
            if not self.finished: self.finished = True; self.log(step, done=True)
            return dict(skill='hold', arm='left', phase='done', steps=25)
        return p

    def context(self):
        return dict(stage=self.stage, events=self.events[-12:])

    def set_stage(self, name):
        def f(obs):
            self.stage = name; self.log(self.step_now, stage_start=name); return None
        return M.Call(f, name='stage:' + name)


CAM_POS = np.array([0.0848, 0., 0.0509])
CAM_AXIS = np.array([0.866, 0., -0.5])


def look_tcp(q, target, dist):
    """Fingertip centre that puts this hand's wrist camera `dist` from `target` along its optical axis."""
    from pg_agent.rigid import rotation
    R = rotation(q); wrist = np.asarray(target, float) - dist * (R @ CAM_AXIS) - R @ CAM_POS
    return S.tcp_position(np.r_[wrist, q])


def down_camera_hand(closing):
    """Hand (closing along `closing`, horizontal) pitched so its wrist camera looks straight down (the camera axis is 30 deg
    off the approach): a tilted view into a thick plate hides the near part of an opening and shifts its centre."""
    from pg_agent.rigid import rotation
    c = np.asarray(closing, float); c = c - c * 0. ; c[2] = 0.; c /= np.linalg.norm(c); h = np.cross(np.array([0., 0., 1.]), c)
    best = None
    for th in np.radians(np.arange(-45., 46., 1.)):
        for sg, sc in ((1., 1.), (-1., 1.), (1., -1.), (-1., -1.)):
            a = np.cos(th) * DOWN + np.sin(th) * sg * h; q = M.frame(a, sc * c); ax = rotation(q) @ CAM_AXIS
            d = 1. - (-ax[2]) + (0.01 if a[1] < 0 else 0.)
            if best is None or d < best[0]: best = (d, q)
    return best[1]


