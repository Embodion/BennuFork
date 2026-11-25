from pg_agent.policy import Policy as AgentPolicy


class Hold:
    """Smoke-test controller: stand still for the whole episode."""
    skill = None
    def __init__(self, cfg, perception): self.events = []
    def proposal(self, obs, step, initial=None): return dict(skill='hold', arm='left', phase='hold', steps=25)
    def context(self): return dict(stage='hold')
    def log(self, step, **kw): self.events.append(dict(step=step, **kw))


def make_controller(cfg, perception):
    task = str(cfg.get('task_name') or ''); mode = str(cfg.get('mode') or 'obsd')
    if mode == 'hold': return Hold(cfg, perception)
    if str(cfg.get('depth_source', 'sim')) == 'model':
        from . import rgb_geom, scene
        rgb_geom.install(scene)
        if task == 'insert_key' and str(cfg.get('key_mode', 'direct')) == 'direct':
            return rgb_geom.key_class()(cfg, perception)
        if task == 'plug_in_charger':
            return rgb_geom.charger_class()(cfg, perception)
        if task == 'deposit_coin':
            return rgb_geom.coin_class()(cfg, perception)
    if task == 'insert_key':
        from .insert_key import InsertKey, InsertKeyPendulum, InsertKeySide, InsertKeyUpright, InsertKeyDroopTest, InsertKeyDirect, InsertKeyReachTest
        mode = str(cfg.get('key_mode', 'direct'))
        return dict(handover=InsertKey, pendulum=InsertKeyPendulum, side=InsertKeySide, drooptest=InsertKeyDroopTest, direct=InsertKeyDirect, reachtest=InsertKeyReachTest).get(mode, InsertKeyUpright)(cfg, perception)
    if task == 'plug_in_charger':
        from .plug_charger import PlugCharger
        return PlugCharger(cfg, perception)
    if task == 'deposit_coin':
        from .deposit_coin import DepositCoin
        return DepositCoin(cfg, perception)
    raise ValueError(f'no insertx controller for task {task!r}')


class _Mixin:
    def reset(self):
        from pg_agent.perception import Perception
        self.episode += 1; self.tick = 0; self.calls = 0; self.obs = None; self.initial_robot = None; self.stop_reason = None
        if self.perception is None and str(self.cfg.get('mode') or 'obsd') != 'hold':
            ds = str(self.cfg.get('depth_source', 'sim'))
            self.perception = Perception(use_depth=True, depth_source='sim' if ds == 'model' else ds)
        self.agent = _Adapter(make_controller(self.cfg, self.perception)); self.planner = _NoPlanner()

    def update_obs(self, obs):
        super().update_obs(obs)
        if str(self.cfg.get('depth_source', 'sim')) == 'model' and 'depth' not in self.obs['vision'].get('cam_head', {}):
            dc = _depth_client()
            if not getattr(self, '_rd_info_logged', False):
                self._rd_info_logged = True
                try:
                    import json
                    (self.run / 'rd_depth_info.json').write_text(json.dumps(dc.info() if hasattr(dc, 'info') else dc.ping(), default=str))
                except Exception as exc: (self.run / 'rd_depth_info.json').write_text(json.dumps(dict(error=str(exc))))
            dc.inject(self.obs)

    def get_action(self):
        if self.cfg.get('frames_dense') and self.obs is not None and self.calls % 2 == 0 and self.calls % 5 != 0:
            stage = str(getattr(self.agent.ctrl, 'stage', ''))
            if stage not in ('start', 'look', 'home', 'done', 'hold'):
                import json
                from pg_agent.observations import save_observation
                fr = save_observation(self.obs, self.run / 'frames' / f'{self.episode:03d}_{self.calls:04d}')
                with (self.run / 'decisions.jsonl').open('a') as f:
                    f.write(json.dumps(dict(episode=self.episode, decision=-1, frame_only=True, stage=stage, obs_step=self.tick - 1,
                                        observation=fr, state=self.obs['state']), default=float) + '\n')
        return super().get_action()


_DC = None


def _depth_client():
    global _DC
    if _DC is None:
        import os, sys
        sys.path.insert(0, (__import__('os').environ['RSI_RD_DEPTH_ROOT']+''))
        from rd_depth.client import DepthClient
        _DC = DepthClient(port=int(os.environ.get('RD_DEPTH_PORT', 18765)))
    return _DC


class _NoPlanner:
    calls = 0; tokens = 0


class _Adapter:
    """Gives a task controller the interface pg_agent.policy.Policy expects (proposal/context/skill)."""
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
