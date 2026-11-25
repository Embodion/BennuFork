"""XPolicyLab policy shell for the pourx line."""
import json, os, time
from pathlib import Path
import numpy as np
from pg_agent.controller import execute, execute_parallel, project_motion, ActionError
from .observations import clean_observation, save_observation, has_depth, inject_model_depth
from .paths import DATA, initialize

MODES = ('hold', 'obsd')


def make_controller(cfg):
    task = str(cfg.get('task_name') or '')
    if task == 'pour_balls_into_vase':
        from .vase import VasePour
        return VasePour(cfg)
    if task == 'pour_by_language':
        from .language import LanguagePour
        return LanguagePour(cfg)
    raise ValueError(f'no pourx controller for task {task!r}')


class Policy:
    def __init__(self, cfg):
        initialize(); self.cfg = cfg; self.mode = str(cfg.get('mode', 'hold'))
        if self.mode not in MODES: raise ValueError(f'unknown mode {self.mode}')
        self.run = Path(os.environ.get('PG_POURX_RUN_DIR', DATA / 'runs/manual')); self.run.mkdir(parents=True, exist_ok=True)
        self.episode = -1; self.reset()

    def reset(self):
        self.episode += 1; self.tick = 0; self.calls = 0; self.obs = None; self.initial_robot = None; self.stop_reason = None
        self.controller = make_controller(self.cfg) if self.mode == 'obsd' else None

    def update_obs(self, obs):
        self.raw_obs = obs; self.obs = clean_observation(obs); self.tick += 1
        if self.initial_robot is None: self.initial_robot = {s: self.obs['state'].get(s + '_ee_pose') for s in ('left', 'right')}

    def dense_frames(self):
        """Holding something (a gripper closed below 0.8) or the wrist closing in on it (last proposal phase approach/grasp)."""
        st = self.obs['state']
        held = any(float(np.ravel(st.get(f'{s}_ee_joint_state', [1.]))[0]) < 0.8 for s in ('left', 'right'))
        return held or getattr(self, 'last_phase', None) in ('approach', 'grasp')

    def get_action(self):
        if self.obs is None: raise ValueError('Observation required')
        started = time.monotonic()
        if str(self.cfg.get('depth_source', 'sim')) == 'model' and not has_depth(self.raw_obs):
            inject_model_depth(self.raw_obs); self.obs = clean_observation(self.raw_obs)
        every = int(self.cfg.get('frame_every', 5))
        if int(float(self.cfg.get('frame_dense', 0))) and self.dense_frames(): every = 2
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
        with (self.run / 'decisions.jsonl').open('a') as f: f.write(json.dumps(row, ensure_ascii=False, default=float) + '\n')
        self.last_phase = proposal.get('phase') if isinstance(proposal, dict) else None
        self.calls += 1
        return actions

    def on_trial_end(self, result=None):
        with (self.run / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(dict(episode=self.episode, result=result, stop_reason=self.stop_reason,
                                    diagnostic=self.controller.context() if self.controller is not None else None), default=float) + '\n')
