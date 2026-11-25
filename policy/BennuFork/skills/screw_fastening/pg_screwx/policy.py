import json, math, os, time
from pathlib import Path
import numpy as np
from pg_agent.controller import execute, execute_parallel, project_motion, ActionError
from .observations import clean_observation, save_observation
from .paths import DATA, initialize

MODES = ('hold', 'obsd')
SPIN_MAX_DEG = 12.
SPIN_MAX_M = 0.004


def spin_actions(proposal, state):
    """A wrist turn about the vertical (the ratchet stroke of fasten_screws), given as explicit per-step wrist poses for
    ONE arm; the other arm holds. Each step is bounded (SPIN_MAX_DEG / SPIN_MAX_M from the previous one, the first from
    the measured pose with 3x slack for tracking lag)."""
    from pg_agent.controller import ActionError, quat
    from pg_agent import robot as S
    arm = proposal.get('arm'); poses = proposal.get('poses') or []; g = float(proposal.get('gripper'))
    if arm not in ('left', 'right') or not 1 <= len(poses) <= 25 or not 0. <= g <= 1.: raise ActionError('bad spin')
    prev = np.asarray(state[f'{arm}_ee_pose'], float); acts = []; first = True
    for p in poses:
        p = np.asarray(p, float)
        if p.shape != (7,) or not np.isfinite(p).all(): raise ActionError('bad spin pose')
        p[3:] = quat(p[3:])
        if first:
            from pg_agent.controller import slerp
            d = float(np.linalg.norm(p[:3] - prev[:3])); ang = math.degrees(S.angle_between(prev[3:], p[3:]))
            m = int(math.ceil(max(d / SPIN_MAX_M, ang / SPIN_MAX_DEG, 1.)))
            if m > 12: raise ActionError('spin start too far from the hand')
            for j in range(1, m):
                q = np.r_[prev[:3] + (p[:3] - prev[:3]) * j / m, slerp(prev[3:], p[3:], j / m)]
                acts.append(_spin_frame(arm, q, g, state))
        elif np.linalg.norm(p[:3] - prev[:3]) > SPIN_MAX_M + 1e-6 or math.degrees(S.angle_between(prev[3:], p[3:])) > SPIN_MAX_DEG + 1e-6:
            raise ActionError('spin step too large')
        acts.append(_spin_frame(arm, p, g, state)); prev = p; first = False
    return acts[:25]


def _spin_frame(arm, p, g, state):
    a = {}
    for sd in ('left', 'right'):
        a[f'{sd}_ee_pose'] = (np.asarray(p, float) if sd == arm else np.asarray(state[f'{sd}_ee_pose'], float)).astype(np.float32)
        a[f'{sd}_ee_joint_state'] = np.array([g if sd == arm else float(state[f'{sd}_ee_joint_state'][0])], dtype=np.float32)
    return a


def parallel_with_spin(proposal, state):
    """Parallel proposal where at least one arm runs a 'spin' chunk: each arm's path is built on its own (spin_actions /
    the bounded executor), then merged per arm; the shorter path holds its last frame."""
    from pg_agent.controller import ActionError
    arms = proposal.get('arms')
    if not isinstance(arms, dict) or set(arms) != {'left', 'right'}: raise ActionError('Parallel requires exactly both arms')
    paths = {}; applied = {}
    for sd, child in arms.items():
        if child.get('arm') != sd: raise ActionError('Parallel arm mismatch')
        if child.get('skill') == 'spin':
            paths[sd] = spin_actions(child, state); applied[sd] = {k: v for k, v in child.items() if k != 'poses'}
        else:
            child = dict(child); kw = child.pop('executor', {}) or {}
            applied[sd], _ = project_motion(child, state); paths[sd] = execute(applied[sd], state, **kw)
    acts = []
    for i in range(max(map(len, paths.values()))):
        a = {}
        for sd, path in paths.items():
            fr = path[min(i, len(path) - 1)]
            for suf in ('ee_pose', 'ee_joint_state'): a[sd + '_' + suf] = fr[sd + '_' + suf]
        acts.append(a)
    return acts, {**proposal, 'arms': applied}


_DC = None


def _depth_client():
    global _DC
    if _DC is None:
        import sys
        sys.path.insert(0, (__import__('os').environ['RSI_RD_DEPTH_ROOT']+''))
        from rd_depth.client import DepthClient
        _DC = DepthClient(port=int(os.environ.get('RD_DEPTH_PORT', 18765)))
    return _DC


class Hold:
    """Smoke-test controller: stand still for the whole episode."""
    skill = None
    def __init__(self, cfg, perception): self.events = []
    def proposal(self, obs, step, initial=None): return dict(skill='hold', arm='left', phase='hold', steps=25)
    def context(self): return dict(stage='hold')


def make_controller(cfg, perception):
    task = str(cfg.get('task_name') or ''); mode = str(cfg.get('mode') or 'obsd')
    if mode == 'hold': return Hold(cfg, perception)
    if task == 'fasten_screws':
        from .obsd import FastenScrews
        return FastenScrews(cfg, perception)
    raise ValueError(f'no screwx controller for task {task!r}')


class Policy:
    def __init__(self, cfg):
        initialize(); self.cfg = cfg; self.mode = str(cfg.get('mode', 'obsd'))
        if self.mode not in MODES: raise ValueError(f'unknown mode {self.mode}')
        self.run = Path(os.environ.get('PG_AGENT_RUN_DIR', DATA / 'runs/manual')); self.run.mkdir(parents=True, exist_ok=True)
        self.episode = -1; self.perception = None; self.controller = None; self.reset()

    def _dense_phase(self):
        try:
            from pg_agent import robot as S
            for a in ('left', 'right'):
                g = float(self.obs['state'][f'{a}_ee_joint_state'][0]); z = float(S.tcp_position(self.obs['state'][f'{a}_ee_pose'])[2])
                if 0.15 < g < 0.6 or z < 0.88: return True
        except Exception: return False
        return False

    def reset(self):
        from pg_agent.perception import Perception
        self.episode += 1; self.tick = 0; self.calls = 0; self.obs = None; self.initial_robot = None; self.stop_reason = None
        self._dc_logged = False
        if self.perception is None and self.mode != 'hold':
            ds = str(self.cfg.get('depth_source', 'sim'))
            self.perception = Perception(use_depth=True, depth_source='sim' if ds == 'model' else ds)
        self.controller = make_controller(self.cfg, self.perception) if self.mode != 'hold' else None

    def update_obs(self, obs):
        self.obs = clean_observation(obs); self.tick += 1
        if self.initial_robot is None: self.initial_robot = {s: self.obs['state'].get(s + '_ee_pose') for s in ('left', 'right')}

    def _inject_model_depth(self):
        if str(self.cfg.get('depth_source', 'sim')) == 'model' and 'depth' not in self.obs['vision'].get('cam_head', {}):
            dc = _depth_client(); dc.inject(self.obs)
            if not getattr(self, '_dc_logged', False):
                self._dc_logged = True
                try: info = dc.info()
                except Exception as exc: info = dict(error=f'{type(exc).__name__}: {exc}')
                with (self.run / 'depth_service.jsonl').open('a') as f: f.write(json.dumps(dict(episode=self.episode, info=info), default=str) + '\n')

    def get_action(self):
        if self.obs is None: raise ValueError('Observation required')
        started = time.monotonic()
        self._inject_model_depth()
        every = int(self.cfg.get('frame_every', 5))
        if int(self.cfg.get('frame_dense', 0)) and self._dense_phase(): every = min(every, 2) if every else 2
        frame = save_observation(self.obs, self.run / 'frames' / f'{self.episode:03d}_{self.calls:04d}') if every and self.calls % every == 0 else None
        feedback = []
        try:
            if self.controller is None or self.stop_reason: proposal = dict(skill='hold', arm='left', phase='observe', steps=25)
            else: proposal = self.controller.proposal(self.obs, self.tick - 1, self.initial_robot)
            requested = dict(proposal); exec_kw = proposal.pop('executor', {}) if isinstance(proposal, dict) else {}
            if proposal.get('skill') == 'spin': actions = spin_actions(proposal, self.obs['state']); proposal = {k: v for k, v in proposal.items() if k != 'poses'}
            elif proposal.get('skill') == 'parallel' and any(c.get('skill') == 'spin' for c in proposal.get('arms', {}).values()):
                actions, proposal = parallel_with_spin(proposal, self.obs['state'])
            elif proposal.get('skill') == 'parallel': actions, proposal, feedback = execute_parallel(proposal, self.obs['state'])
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
        self.calls += 1
        return actions

    def on_trial_end(self, result=None):
        with (self.run / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(dict(episode=self.episode, result=result, stop_reason=self.stop_reason,
                                    diagnostic=self.controller.context() if self.controller is not None else None), default=float) + '\n')
