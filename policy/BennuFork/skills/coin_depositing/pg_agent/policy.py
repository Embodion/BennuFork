"""XPolicyLab policy shell for the general agent. Never imports the simulator. One fixed system for all tasks."""
import json, os, time
from pathlib import Path
import numpy as np
from .controller import execute, execute_parallel, project_motion, ActionError
from .observations import clean_observation, save_observation
from .paths import DATA, initialize


class Policy:
    def __init__(self, cfg):
        initialize(); self.cfg = cfg
        self.run = Path(os.environ.get('PG_AGENT_RUN_DIR', DATA / 'runs/manual')); self.run.mkdir(parents=True, exist_ok=True)
        self.episode = -1; self.perception = None; self.reset()

    def reset(self):
        raise NotImplementedError('subclasses provide reset')

    def update_obs(self, obs):
        self.obs = clean_observation(obs); self.tick += 1
        if self.initial_robot is None: self.initial_robot = {s: self.obs['state'].get(s + '_ee_pose') for s in ('left', 'right')}

    def get_action(self):
        if self.obs is None: raise ValueError('Observation required')
        started = time.monotonic()
        frame = save_observation(self.obs, self.run / 'frames' / f'{self.episode:03d}_{self.calls:04d}') if self.calls % 5 == 0 else None
        feedback = []
        try:
            if self.stop_reason: proposal = dict(skill='hold', arm='left', phase='observe', steps=25)
            else: proposal = self.agent.proposal(self.obs, self.tick - 1, self.initial_robot)
            requested = dict(proposal); exec_kw = proposal.pop('executor', {}) if isinstance(proposal, dict) else {}
            if proposal.get('skill') == 'parallel':
                actions, proposal, feedback = execute_parallel(proposal, self.obs['state'])
            else:
                proposal, feedback = project_motion(proposal, self.obs['state']); actions = execute(proposal, self.obs['state'], **exec_kw)
        except ActionError as exc:
            sk = self.agent.skill
            if sk is not None:
                self.agent.skill = None
                self.agent.last_result = dict(skill=sk.name, arm=sk.arm, ok=False, reason=f'motion rejected by the executor: {exc}')
            feedback = [f'Rejected: {exc}. Skill aborted.']; requested = None
            proposal = dict(skill='hold', arm='left', phase='recover', steps=2); actions = execute(proposal, self.obs['state'])
        except Exception as exc:
            self.stop_reason = f'{type(exc).__name__}: {exc}'; feedback = [f'Error: {exc}. Holding for the rest of the episode.']
            requested = None; proposal = dict(skill='hold', arm='left', phase='recover', steps=25); actions = execute(proposal, self.obs['state'])
        row = dict(episode=self.episode, decision=self.calls, obs_step=self.tick - 1, observation=frame, state=self.obs['state'],
                   proposal=proposal, requested_proposal=requested, controller_feedback=feedback, n_actions=len(actions),
                   stop_reason=self.stop_reason, seconds=time.monotonic() - started, diagnostic=self.agent.context())
        with (self.run / 'decisions.jsonl').open('a') as f: f.write(json.dumps(row, ensure_ascii=False, default=float) + '\n')
        self.calls += 1
        return actions

    def on_trial_end(self, result=None):
        with (self.run / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(dict(episode=self.episode, result=result, stop_reason=self.stop_reason, planner_calls=self.planner.calls,
                                    planner_tokens=self.planner.tokens, diagnostic=self.agent.context()), default=float) + '\n')
