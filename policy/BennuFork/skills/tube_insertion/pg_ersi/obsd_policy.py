import json
import os
import time
from pathlib import Path

import numpy as np

from .controller import execute, project_motion, ActionError
from .observations import clean_observation, save_observation
from .multi_insert import MultiInsertion


class ObsdPolicy:
    def __init__(self, cfg):
        self.cfg = cfg
        if str(cfg.get('mode', 'obsd')) != 'obsd':
            raise ValueError('ObsdPolicy runs only --mode obsd')
        if str(cfg.get('subtask', 'multi_insert')) != 'multi_insert':
            raise ValueError('obsd runs the multi_insert controller')
        if str(cfg.get('online_twin', 'none')) != 'none':
            raise ValueError('obsd never runs the online twin')
        self.params = str(cfg.get('obsd_params', 'default'))
        self.depth_source = str(cfg.get('depth_source', 'sim'))
        if self.depth_source not in ('sim', 'model'):
            raise ValueError(f'Unknown depth_source {self.depth_source!r}')
        self.depth_client = None
        self.depth_pending = False
        from .obsd_geometry import set_depth_source
        set_depth_source(self.depth_source)
        self.run = Path(os.environ.get('PG_ERSI_RUN_DIR', 'pg_ersi_data/runs/manual'))
        self.run.mkdir(parents=True, exist_ok=True)
        self.episode = -1
        self.reset()

    def reset(self):
        self.episode += 1
        if self.depth_client is not None:
            with (self.run / 'depth_service.jsonl').open('a') as f:
                f.write(json.dumps(dict(episode=self.episode, port=int(os.environ.get('RD_DEPTH_PORT', 18765)),
                                        **self.depth_client.info())) + '\n')
        self.tick = 0
        self.calls = 0
        self.phase = 'observe'
        self.obs = None
        self.last_qpos = None
        self.initial_robot = None
        self.multi = MultiInsertion(None, self.episode, obsd=True, obsd_params=self.params)
        if self.depth_source == 'model':
            from .obsd_geometry import reset_episode
            reset_episode()
        if os.environ.get('PG_ERSI_SAM2_PREWARM') == '1':
            from .sam2_cap import prewarm
            prewarm()

    def update_obs(self, obs):
        self.obs = clean_observation(obs, keep_depth=True)
        if self.depth_source == 'model' and not any('depth' in v for v in self.obs['vision'].values()):
            self.depth_pending = True
        elif not any('depth' in v for v in self.obs['vision'].values()):
            raise ValueError('obsd needs simulator depth: run with --env_cfg arx_x5_depth')
        self.tick += 1
        from .diagnostic_video import record_frame
        record_frame(self.run, self.episode, self.tick - 1, self.obs)
        if self.initial_robot is None:
            self.initial_robot = {s: self.obs['state'].get(s + '_ee_pose') for s in ('left', 'right')}

    def get_action(self):
        if self.obs is None:
            raise ValueError('Observation required')
        started = time.monotonic()
        if self.depth_pending:
            self.inject_model_depth()
        frame = save_observation(self.obs, self.run / 'frames' / f'{self.episode:03d}_{self.calls:04d}')
        feedback = []
        try:
            proposal = self.multi.proposal(self.obs, self.tick - 1, self.initial_robot)
            if isinstance(proposal, dict) and proposal.get('skill') == 'parallel':
                actions, proposal, feedback = self.multi.scheduler.execute(proposal, self.obs['state'])
            else:
                proposal, feedback = project_motion(proposal, self.obs['state'])
                actions = execute(proposal, self.obs['state'])
        except (ActionError, ValueError, TypeError, KeyError) as exc:
            feedback = [f'Rejected action: {exc}. Executed a one-step hold.']
            proposal = dict(skill='hold', arm='left', phase='recover', steps=1)
            actions = execute(proposal, self.obs['state'])
        self.phase = proposal.get('phase', 'unknown')
        qpos = np.concatenate([self.obs['state'][f'{side}_arm_joint_state'] for side in ('left', 'right')])
        row = dict(episode=self.episode, decision=self.calls, obs_step=self.tick, phase=self.phase, mode='obsd',
                   **({'depth_source': 'model'} if self.depth_source == 'model' else {}),
                   observation=frame, proposal=proposal, requested_proposal=proposal, controller_feedback=feedback,
                   retrieved=[], actions=[{k: v.tolist() for k, v in a.items()} for a in actions],
                   qpos_delta_l2=float(np.linalg.norm(qpos - self.last_qpos)) if self.last_qpos is not None else None,
                   api_request_id=None, seconds=time.monotonic() - started,
                   obsd_params=self.params, multi_insert_diagnostic=self.multi.context())
        with (self.run / 'decisions.jsonl').open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.last_qpos = qpos.copy()
        self.calls += 1
        return actions

    def inject_model_depth(self):
        if self.depth_client is None:
            import sys
            sys.path.insert(0, (__import__('os').environ['RSI_RD_DEPTH_ROOT']+''))
            from rd_depth.client import DepthClient
            self.depth_client = DepthClient(port=int(os.environ.get('RD_DEPTH_PORT', 18765)))
            with (self.run / 'depth_service.jsonl').open('a') as f:
                f.write(json.dumps(dict(episode=self.episode, port=int(os.environ.get('RD_DEPTH_PORT', 18765)),
                                        **self.depth_client.info())) + '\n')
        self.depth_client.inject(self.obs)
        for v in self.obs['vision'].values():
            if 'depth' in v:
                v['depth'] = np.asarray(v['depth'], dtype=np.float32)
        self.depth_pending = False

    def on_trial_end(self, result=None):
        with (self.run / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(dict(episode=self.episode, result=result)) + '\n')
