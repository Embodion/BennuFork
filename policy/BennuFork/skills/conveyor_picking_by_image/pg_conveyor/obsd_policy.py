import json
import os
import time
from pathlib import Path
import numpy as np
from .controller import execute, execute_parallel, project_motion, ActionError
from .observations import clean_observation, save_observation
from .paths import DATA, initialize


_DC = None


def _depth_client():
    global _DC
    if _DC is None:
        import sys
        sys.path.insert(0, (__import__('os').environ['RSI_RD_DEPTH_ROOT']+''))
        from rd_depth.client import DepthClient
        _DC = DepthClient(port=int(os.environ.get('RD_DEPTH_PORT', 18765)))
    return _DC


def _jsonable(o):
    if isinstance(o, np.generic): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


class ObsdPolicy:

    def __init__(self, cfg):
        from .f24_opts import apply_opts
        cfg, self.f24_opts = apply_opts(cfg)
        initialize(); self.cfg = cfg; self.mode = 'obsd'
        self.task = str(cfg.get('task_name', 'pick_from_conveyor_by_image'))
        self.run = Path(os.environ.get('PG_CONVEYOR_RUN_DIR', DATA / 'runs/manual')); self.run.mkdir(parents=True, exist_ok=True)
        self.depth_source = str(cfg.get('depth_source', 'sim')); self.depth_info = None
        self.force_model_depth = str(cfg.get('force_model_depth', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.d4_frames = str(cfg.get('d4_frames', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.grip_hold = str(cfg.get('grip_hold', 'false')).lower() in ('1', 'true', 'yes', 'on'); self._grip_logged = set()
        self.episode = -1; self.reset()

    def reset(self):
        from .obsd_pick import ObsdPick
        ctl = getattr(self, 'controller_cls', None) or ObsdPick
        self.episode += 1; self.tick = 0; self.calls = 0; self.obs = None; self.initial_robot = None; self.last_qpos = None
        self.stop_reason = None; self.phase = 'observe'; self.controller = ctl(self.cfg); self._grip_logged = set()
        self.controller.episode_tag = self.episode
        if getattr(self, 'f24_opts', ''): self.controller.events.append(dict(step=0, f24_opts=self.f24_opts))

    def update_obs(self, obs):
        self.obs = clean_observation(obs); self.tick += 1
        if self.initial_robot is None: self.initial_robot = {s: self.obs['state'].get(s + '_ee_pose') for s in ('left', 'right')}

    def context(self):
        return self.controller.context() if self.controller else None

    def get_action(self):
        if self.obs is None: raise ValueError('Observation required')
        started = time.monotonic()
        if self.depth_source == 'model' and self.force_model_depth:
            for v in self.obs['vision'].values(): v.pop('depth', None)
        if self.depth_source == 'model' and 'depth' not in self.obs['vision'].get('cam_head', {}):
            dc = _depth_client(); dc.inject(self.obs)
            if self.depth_info is None: self.depth_info = dc.info()
        every = 5
        if self.d4_frames and self.controller is not None and getattr(self.controller, 'pk', None) in (
                'p_intercept', 'p_close', 'p_lift', 'p_raise', 'p_carry', 'p_release'): every = 2
        frame = save_observation(self.obs, self.run / 'frames' / f'{self.episode:03d}_{self.calls:04d}') if self.calls % every == 0 else None
        feedback = []; requested = None
        try:
            if self.stop_reason: proposal = dict(skill='hold', arm='left', phase='observe', steps=25)
            else: proposal = self.controller.proposal(self.obs, self.tick - 1)
            requested = dict(proposal); exec_kw = proposal.pop('executor', {}) if isinstance(proposal, dict) else {}
            if proposal.get('skill') == 'parallel':
                actions, proposal, feedback = execute_parallel(proposal, self.obs['state'])
            else:
                proposal, feedback = project_motion(proposal, self.obs['state'])
                actions = execute(proposal, self.obs['state'], **exec_kw)
        except (ActionError, ValueError, TypeError, KeyError) as exc:
            self.stop_reason = f'{type(exc).__name__}: {exc}'
            feedback = [f'Rejected action: {exc}. Holding for the rest of the episode.']
            proposal = dict(skill='hold', arm='left', phase='recover', steps=25); actions = execute(proposal, self.obs['state'])
        if self.grip_hold and self.controller is not None and not self.stop_reason: self._grip_hold(actions)
        self.phase = proposal.get('phase', 'unknown')
        qpos = np.concatenate([self.obs['state'][f'{side}_arm_joint_state'] for side in ('left', 'right')])
        row = dict(episode=self.episode, decision=self.calls, obs_step=self.tick - 1, phase=self.phase, mode='obsd', observation=frame,
                   state=self.obs['state'], proposal=proposal, requested_proposal=requested, controller_feedback=feedback, n_actions=len(actions),
                   qpos_delta_l2=float(np.linalg.norm(qpos - self.last_qpos)) if self.last_qpos is not None else None,
                   stop_reason=self.stop_reason, seconds=time.monotonic() - started, diagnostic=self.context())
        with (self.run / 'decisions.jsonl').open('a') as f: f.write(json.dumps(row, ensure_ascii=False, default=_jsonable) + '\n')
        self.last_qpos = qpos.copy(); self.calls += 1
        return actions

    def _grip_hold(self, actions):
        c = self.controller; hold = []
        if getattr(c, 'p_closed', False) and getattr(c, 'pk', None) in ('p_lift', 'p_raise', 'p_carry'): hold.append('left')
        if getattr(c, 'h_closed', False) and getattr(c, 'h', None) in ('h_lift', 'h_park', 'h_hold', 'h_raise', 'h_done'): hold.append('right')
        for side in hold:
            for a in actions: a[side + '_ee_joint_state'] = np.zeros(1, dtype=np.float32)
            key = (side, c.pk if side == 'left' else c.h)
            if side not in self._grip_logged and hasattr(c, 'events'):
                self._grip_logged.add(side); c.events.append(dict(step=self.tick - 1, grip_hold=list(key)))

    def on_trial_end(self, result=None):
        with (self.run / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(dict(episode=self.episode, result=result, stop_reason=self.stop_reason, diagnostic=self.context(),
                                    depth_source=self.depth_source, depth_info=self.depth_info), default=_jsonable) + '\n')
