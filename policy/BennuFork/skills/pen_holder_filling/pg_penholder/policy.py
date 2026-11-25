"""Policy shell for the fill_pen_holder controller."""
from pg_agent.policy import Policy as AgentPolicy


class _Hold:
    skill = None
    def __init__(self): self.events = []
    def proposal(self, obs, step, initial=None): return dict(skill='hold', arm='left', phase='hold', steps=25)
    def context(self): return dict(stage='hold')
    def log(self, step, **kw): self.events.append(dict(step=step, **kw))


def make_controller(cfg, perception):
    if str(cfg.get('mode')) == 'hold': return _Hold()
    task = str(cfg.get('task_name') or '')
    if task != 'fill_pen_holder': raise ValueError(f'pg_penholder only runs fill_pen_holder, not {task!r}')
    from .penholder import PenHolder
    return PenHolder(cfg, perception)


_DC = None


def _depth_client():
    global _DC
    if _DC is None:
        import os, sys
        sys.path.insert(0, (__import__('os').environ['RSI_RD_DEPTH_ROOT']+''))
        from rd_depth.client import DepthClient
        _DC = DepthClient(port=int(os.environ.get('RD_DEPTH_PORT', 18765)))
    return _DC


class _Mixin:
    def get_action(self):
        if str(self.cfg.get('depth_source', 'sim')) == 'model' and self.obs is not None and 'depth' not in self.obs['vision'].get('cam_head', {}):
            dc = _depth_client(); dc.inject(self.obs)
            if getattr(self, 'depth_info', None) is None:
                self.depth_info = dc.info()
                if hasattr(self, 'agent') and hasattr(self.agent, 'ctrl'): self.agent.ctrl.log(-1, depth_info=self.depth_info)
        if str(self.cfg.get('d7_frames', '0')).lower() in ('1', 'true', 'yes', 'on') and self.obs is not None and self.calls % 5 and self.calls % 2 == 0:
            st = getattr(getattr(self, 'agent', None), 'ctrl', None)
            if st is not None and getattr(st, 'stage', '') in ('holder', 'penseq'):
                from pg_agent.observations import save_observation
                save_observation(self.obs, self.run / 'frames' / f'{self.episode:03d}_{self.calls:04d}')
        return super().get_action()

    def reset(self):
        from pg_agent.perception import Perception
        self.episode += 1; self.tick = 0; self.calls = 0; self.obs = None; self.initial_robot = None; self.stop_reason = None
        if self.perception is None and str(self.cfg.get('mode')) != 'hold':
            self.perception = Perception(use_depth=True, depth_source='sim')
        self.agent = _Adapter(make_controller(self.cfg, self.perception)); self.planner = _NoPlanner()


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
