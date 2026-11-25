"""Shared controller base for the wgx line: event log, initial pose capture, a scripted op queue (motion.Script) and the both-arms Home."""
import numpy as np
from pg_agent import skills as K, robot as S
from . import motion as M


class Base:
    _count = 0

    def __init__(self, cfg, perception):
        self.cfg = cfg; self.per = perception; self.events = []; self.initial = None; self.skill = None
        self.script = M.Script(self.log); self.stage = 'start'; self.started = False; self.finished = False
        Base._count += 1; self.ep_i = Base._count

    def log(self, step, **kw):
        row = dict(step=step, stage=self.stage)
        for k, v in kw.items(): row[k] = v.round(4).tolist() if isinstance(v, np.ndarray) else v
        self.events.append(row)

    def pose(self, obs, arm): return np.asarray(obs['state'][f'{arm}_ee_pose'], float)
    def tcp(self, obs, arm): return S.tcp_position(self.pose(obs, arm))
    def opening(self, obs, arm): return float(obs['state'][f'{arm}_ee_joint_state'][0])

    def go(self, arm, tcp, q, step=0.012, rot=6., grip=None, tol=0.006, name='move', patience=4, phase='approach', slow=None):
        return M.Move({arm: M.wrist(tcp, q)}, step=step, rot_step=rot, gripper={arm: grip} if grip is not None else None, tol=tol,
                      name=name, patience=patience, phase=phase, slow=slow)

    def go2(self, targets, step=0.012, rot=6., tol=0.008, name='move2', phase='approach', patience=4):
        return M.Move({a: M.wrist(t, q) for a, (t, q) in targets.items()}, step=step, rot_step=rot, tol=tol, name=name,
                      phase=phase, patience=patience)

    def home_op(self):
        ctl = self

        class _Home(M.Op):
            def __init__(self): self.sk = K.Home(ctl.initial)
            def step(self, obs):
                p = self.sk.step(obs)
                if p is None: self.done = True; self.ok = bool(self.sk.result and self.sk.result['ok'])
                return p
        return _Home()

    def fast_home(self, rise=0.03, name='fast home'):
        """Both arms back to their start poses the short way: rise `rise`, then straight to the recorded start pose. The
        checks that need it only ask for each hand within 15 cm per axis / 20 deg (all_robot_back_to_origin), and the step
        budgets are tight (play_Xylophone 500 steps), so pg_agent's careful Home (60-100 steps) does not fit."""
        def f(obs):
            ops = []
            lift = {a: (self.tcp(obs, a) + [0, 0, rise], self.pose(obs, a)[3:]) for a in ('left', 'right')}
            ops.append(self.go2(lift, step=0.012, rot=6., tol=0.01, name='rise', phase='home'))
            ops.append(M.Move({a: self.initial[a] for a in ('left', 'right')}, step=0.012, rot_step=6., gripper={'left': 1., 'right': 1.},
                              tol=0.02, ang=6., patience=4, phase='home', name='home'))
            return ops
        return M.Call(f, name=name)

    def save_view(self, obs, name):
        import os
        from pg_agent.observations import save_observation
        d = os.environ.get('PG_AGENT_RUN_DIR')
        if d:
            self.n_saved = getattr(self, 'n_saved', 0) + 1
            try: save_observation(obs, f'{d}/frames/{name}_ep{self.ep_i:02d}_{self.n_saved:02d}_{self.step_now:03d}')
            except Exception: pass

    def proposal(self, obs, step, initial=None):
        if initial and self.initial is None: self.initial = {k: np.asarray(v, float) for k, v in initial.items()}
        self.step_now = step
        if not self.started:
            self.started = True
            try: self.plan(obs, step)
            except Exception as exc:
                import traceback
                self.log(step, plan_error=f'{type(exc).__name__}: {exc}', tb=traceback.format_exc()[-800:])
                self.script.push(self.home_op())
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

    def rejected(self, reason):
        self.log(getattr(self, 'step_now', -1), rejected=reason)

    def plan(self, obs, step):
        raise NotImplementedError
