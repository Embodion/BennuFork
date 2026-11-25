"""Policy shell for the stack line (play_stacking_toy sort_nesting_dolls_by_size arrange_largest_number)."""
from pg_agent.policy import Policy as AgentPolicy

TASKS = ('play_stacking_toy', 'sort_nesting_dolls_by_size', 'arrange_largest_number', )
PACKAGE = 'pg_stack'


class _Hold:
    skill = None
    def __init__(self): self.events = []
    def proposal(self, obs, step, initial=None): return dict(skill='hold', arm='left', phase='hold', steps=25)
    def context(self): return dict(stage='hold')
    def log(self, step, **kw): self.events.append(dict(step=step, **kw))


def make_controller(cfg, perception):
    if str(cfg.get('mode')) == 'hold': return _Hold()
    task = str(cfg.get('task_name') or '')
    if task.removesuffix('_random') not in TASKS: raise ValueError(f'pg_stack does not own task {task!r} (owns {TASKS})')
    from .controllers import build
    return build(task, cfg, perception)


class _Mixin:
    def reset(self):
        from pg_agent.perception import Perception
        self.episode += 1; self.tick = 0; self.calls = 0; self.obs = None; self.initial_robot = None; self.stop_reason = None
        if self.perception is None and str(self.cfg.get('mode')) != 'hold':
            src = str(self.cfg.get('depth_source', 'sim'))
            self.perception = Perception(use_depth=True, depth_source='sim' if src in ('sim', 'model') else src)
        self.agent = _Adapter(make_controller(self.cfg, self.perception)); self.planner = _NoPlanner()

    def get_action(self):
        if str(self.cfg.get('depth_source')) == 'model': self._model_depth()
        return super().get_action()

    def _model_depth(self):
        import numpy as np
        if getattr(self, '_dc', None) is None:
            import json, os, sys
            sys.path.insert(0, os.environ.get('RD_DEPTH_ROOT', (__import__('os').environ['RSI_RD_DEPTH_ROOT']+'')))
            from rd_depth.client import DepthClient
            port = self.cfg.get('rd_depth_port') or os.environ.get('RD_DEPTH_PORT')
            if port is None: raise RuntimeError('model depth needs rd_depth_port=<port> (overrides) or RD_DEPTH_PORT')
            self._dc = DepthClient(port=int(port))
            (self.run / 'depth_service.json').write_text(json.dumps(self._dc.info(), default=str))
        self._dc.inject(self.obs)
        for v in self.obs['vision'].values():
            if 'depth' in v:
                d = np.asarray(v['depth'], np.float32); v['depth'] = d[..., 0] if d.ndim == 3 else d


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
