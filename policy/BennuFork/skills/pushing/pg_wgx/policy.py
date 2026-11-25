import json, os, time
from pathlib import Path
import numpy as np
from pg_agent.controller import execute, execute_parallel, project_motion, ActionError
from .observations import clean_observation, save_observation, inject_model_depth, depth_client
from .paths import DATA, initialize

MODES = ('hold', 'obsd')



def _jsonable(o):
    return o.tolist() if hasattr(o, 'tolist') else (float(o) if isinstance(o, (int, float)) else str(o))

class Hold:
    """Smoke-test controller: stand still for the whole episode."""
    skill = None
    def __init__(self, cfg, perception): self.events = []
    def proposal(self, obs, step, initial=None): return dict(skill='hold', arm='left', phase='hold', steps=25)
    def context(self): return dict(stage='hold')


def make_controller(cfg, perception):
    task = str(cfg.get('task_name') or ''); mode = str(cfg.get('mode') or 'obsd')
    if mode == 'hold': return Hold(cfg, perception)
    if task == 'play_Xylophone':
        from .xylophone import Xylophone
        return Xylophone(cfg, perception)
    if task == 'swap_blocks':
        from .swap import SwapBlocks
        return SwapBlocks(cfg, perception)
    if task in ('push_T', 'push_T_random'):
        from .push_t import PushT
        return PushT(cfg, perception)
    raise ValueError(f'no wgx controller for task {task!r}')


class Policy:
    def __init__(self, cfg):
        initialize(); self.cfg = cfg; self.mode = str(cfg.get('mode', 'obsd'))
        if self.mode not in MODES: raise ValueError(f'unknown mode {self.mode}')
        self.run = Path(os.environ.get('PG_AGENT_RUN_DIR', DATA / 'runs/manual')); self.run.mkdir(parents=True, exist_ok=True)
        self.episode = -1; self.perception = None; self.controller = None; self.reset()

    def reset(self):
        from pg_agent.perception import Perception
        self.episode += 1; self.tick = 0; self.calls = 0; self.obs = None; self.initial_robot = None; self.stop_reason = None
        if self.perception is None and self.mode != 'hold':
            ds = str(self.cfg.get('depth_source', 'sim'))
            self.perception = Perception(use_depth=True, depth_source='sim' if ds == 'model' else ds)
        self.controller = make_controller(self.cfg, self.perception) if self.mode != 'hold' else None
        if int(self.cfg.get('api_ground', 0)) and self.controller is not None:
            from pg_api import configure
            configure(self.run, f'{self.run.name}_ep{self.episode}')
            self.controller.api_run = str(self.run); self.controller.api_episode = f'ep{self.episode}'; self.controller.api_calls = 0

    def update_obs(self, obs):
        if str(self.cfg.get('depth_source', 'sim')) == 'model': inject_model_depth(obs)
        self.obs = clean_observation(obs); self.tick += 1
        if self.initial_robot is None: self.initial_robot = {s: self.obs['state'].get(s + '_ee_pose') for s in ('left', 'right')}

    def get_action(self):
        if self.obs is None: raise ValueError('Observation required')
        started = time.monotonic()
        every = int(self.cfg.get('frame_every', 5))
        frame = save_observation(self.obs, self.run / 'frames' / f'{self.episode:03d}_{self.calls:04d}') if every and self.calls % every == 0 else None
        feedback = []
        try:
            if self.controller is None or self.stop_reason: proposal = dict(skill='hold', arm='left', phase='observe', steps=25)
            else: proposal = self.controller.proposal(self.obs, self.tick - 1, self.initial_robot)
            requested = dict(proposal); exec_kw = proposal.pop('executor', {}) if isinstance(proposal, dict) else {}
            if proposal.get('skill') == 'parallel': actions, proposal, feedback = execute_parallel(proposal, self.obs['state'])
            else:
                proposal, feedback = project_motion(proposal, self.obs['state']); actions = execute(proposal, self.obs['state'], **exec_kw)
        except ActionError as exc:
            if self.controller is not None and hasattr(self.controller, 'rejected'): self.controller.rejected(str(exc))
            feedback = [f'Rejected: {exc}']; requested = None
            proposal = dict(skill='hold', arm='left', phase='recover', steps=2); actions = execute(proposal, self.obs['state'])
        except Exception as exc:
            import traceback
            self.stop_reason = f'{type(exc).__name__}: {exc}'; feedback = [traceback.format_exc()[-1500:]]
            requested = None; proposal = dict(skill='hold', arm='left', phase='recover', steps=25); actions = execute(proposal, self.obs['state'])
        row = dict(episode=self.episode, decision=self.calls, obs_step=self.tick - 1, mode=self.mode, observation=frame, state=self.obs['state'],
                   proposal=proposal, requested_proposal=requested, controller_feedback=feedback, n_actions=len(actions),
                   stop_reason=self.stop_reason, seconds=round(time.monotonic() - started, 3),
                   diagnostic=self.controller.context() if self.controller is not None else None)
        with (self.run / 'decisions.jsonl').open('a') as f: f.write(json.dumps(row, ensure_ascii=False, default=_jsonable) + '\n')
        self.calls += 1
        return actions

    def on_trial_end(self, result=None):
        depth = None
        if str(self.cfg.get('depth_source', 'sim')) == 'model':
            try: depth = depth_client().info()
            except Exception as exc: depth = dict(error=f'{type(exc).__name__}: {exc}')
        with (self.run / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(dict(episode=self.episode, result=result, stop_reason=self.stop_reason, depth_service=depth,
                                    diagnostic=self.controller.context() if self.controller is not None else None), default=_jsonable) + '\n')
