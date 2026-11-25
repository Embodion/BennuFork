"""Policy shell for the kong line (make_kong)."""
from pg_agent.policy import Policy as AgentPolicy

TASKS = ('make_kong', )
PACKAGE = 'pg_kong'


class _Hold:
    skill = None
    episodes = 0
    def __init__(self, cfg=None):
        self.events = []; self.snap = str((cfg or {}).get('snap', '0')) == '1'; self.n = 0
        self.ep = _Hold.episodes; _Hold.episodes += 1
    def proposal(self, obs, step, initial=None):
        if self.snap and (step == 0 or 50 <= step <= 130):
            import os
            from pathlib import Path
            from pg_agent.observations import save_observation
            save_observation(obs, Path(os.environ.get('PG_AGENT_RUN_DIR', '.')) / 'snap' / f'e{self.ep}_{step:04d}')
        self.n += 1
        return dict(skill='hold', arm='left', phase='hold', steps=10 if self.snap else 25)
    def context(self): return dict(stage='hold')
    def log(self, step, **kw): self.events.append(dict(step=step, **kw))


def make_controller(cfg, perception):
    if str(cfg.get('mode')) == 'hold': return _Hold(cfg)
    task = str(cfg.get('task_name') or '')
    if task not in TASKS: raise ValueError(f'pg_kong does not own task {task!r} (owns {TASKS})')
    from .controllers import build
    return build(task, cfg, perception)


class _Mixin:
    def reset(self):
        from pg_agent.perception import Perception
        self.episode += 1; self.tick = 0; self.calls = 0; self.obs = None; self.initial_robot = None; self.stop_reason = None
        if self.perception is None and str(self.cfg.get('mode')) != 'hold':
            self.perception = Perception(use_depth=True, depth_source=str(self.cfg.get('depth_source', 'sim')))
        self.agent = _Adapter(make_controller(self.cfg, self.perception)); self.planner = _NoPlanner()

    def update_obs(self, obs):
        super().update_obs(obs); self._raw = obs

    def get_action(self):
        if str(self.cfg.get('depth_source')) == 'model': self._model_depth()
        return super().get_action()

    def _model_depth(self):
        if getattr(self, '_dc', None) is None:
            import json, os, sys
            sys.path.insert(0, os.environ.get('RD_DEPTH_ROOT', (__import__('os').environ['RSI_RD_DEPTH_ROOT']+'')))
            from rd_depth.client import DepthClient
            port = self.cfg.get('rd_depth_port') or os.environ.get('RD_DEPTH_PORT')
            if port is None: raise RuntimeError('model depth needs rd_depth_port=<port> (overrides) or RD_DEPTH_PORT')
            self._dc = DepthClient(port=int(port))
            (self.run / 'depth_service.json').write_text(json.dumps(self._dc.info(), default=str))
        self._dc.inject(self.obs)



class _NoPlanner:
    calls = 0; tokens = 0


class _Adapter:
    """Gives the controller the interface pg_agent.policy.Policy expects (proposal/context/skill)."""
    def __init__(self, ctrl): self.ctrl = ctrl
    @property
    def skill(self): return self.ctrl.skill
    @skill.setter
    def skill(self, v): self.ctrl.skill = v
    @property
    def last_result(self): return None
    @last_result.setter
    def last_result(self, v):
        if v: self.ctrl.log(-1, aborted=v)
    def proposal(self, obs, step, initial=None): return self.ctrl.proposal(obs, step, initial)
    def context(self): return self.ctrl.context()


class Policy(_Mixin, AgentPolicy): pass
