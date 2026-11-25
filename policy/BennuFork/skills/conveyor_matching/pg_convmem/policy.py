"""XPolicyLab policy shell for match_and_pick_from_conveyor."""
import json, os, time
from pathlib import Path
import numpy as np
from pg_agent.controller import execute, execute_parallel, project_motion, ActionError
from pg_agent.observations import clean_observation, save_observation

DATA = Path(__file__).resolve().parents[1] / 'pg_convmem_data'
_DC = None


def _edge_filter(d, thr, win=3):
    """Model depth smears object silhouettes onto the belt (boundary pixels get depths between object and belt). Drop
    (NaN) every pixel whose depth range over a win x win window exceeds thr metres; back-projection ignores NaN.
    Tuned on paired frames (same render, sim vs model depth, rdm_ vs rsync_ runs): 3x3 / 4 cm cut the low-slice width
    error 27.8 -> 11.4 mm (p90 75 -> 25 mm) and lost the fewest objects."""
    import cv2
    f = np.asarray(d, np.float32); k = np.ones((win, win), np.uint8)
    bad = (cv2.dilate(f, k) - cv2.erode(f, k)) > thr
    f = f.copy(); f[bad] = np.nan
    return f


_SERVED = None


def _served_weights():
    global _SERVED
    if _SERVED is None:
        try: _SERVED = dict(_DC.info())
        except Exception as exc: _SERVED = dict(weights=None, weights_sha256=None, error=f'{type(exc).__name__}: {exc}')
    return _SERVED


def _inject_model_depth(obs, edge_thr=0.04, port=None):
    global _DC
    if _DC is None:
        import sys; sys.path.insert(0, (__import__('os').environ['RSI_RD_DEPTH_ROOT']+''))
        from rd_depth.client import DepthClient
        _DC = DepthClient(port=int(port) if port else int(os.environ.get('RD_DEPTH_PORT', 18765)))
    _DC.inject(obs)
    _served_weights()
    if edge_thr > 0:
        obs['vision']['cam_head']['depth_raw'] = obs['vision']['cam_head']['depth']
        obs['vision']['cam_head']['depth'] = _edge_filter(obs['vision']['cam_head']['depth'], edge_thr)


def _jsonable(o):
    if isinstance(o, np.generic): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


class Policy:

    def __init__(self, cfg):
        self.cfg = cfg; self.mode = str(cfg.get('mode', 'obsd'))
        self.run = Path(os.environ.get('PG_AGENT_RUN_DIR', DATA / 'runs/manual')); self.run.mkdir(parents=True, exist_ok=True)
        self.episode = -1; self.reset()

    def reset(self):
        self.episode += 1; self.tick = 0; self.calls = 0; self.obs = None; self.stop_reason = None
        if self.mode == 'obsd':
            from .convmem import ConvMem
            from . import belt as _B; _B.SIG_RAW_SIZE = bool(int(self.cfg.get('sig_raw_size', 1)))
            self.controller = ConvMem(self.cfg)
        else: self.controller = None

    def update_obs(self, obs):
        self.obs = clean_observation(obs); self.tick += 1

    def context(self):
        return self.controller.context() if self.controller is not None else None

    _CLOSE_PHASES = ('descend', 'close', 'settle', 'lift', 'hold')

    def _save_frame(self):
        """Logging only (never feeds the controller). Every `frame_every` decisions (default 8); with `frame_close_every`
        set (d4_ batches use 2), every that many decisions while the controller is in a close/holding phase."""
        close_every = int(self.cfg.get('frame_close_every', 0))
        if close_every > 0 and self.controller is not None and getattr(self.controller, 'phase', None) in self._CLOSE_PHASES:
            return self.calls % close_every == 0
        return self.calls % int(self.cfg.get('frame_every', 8)) == 0

    def get_action(self):
        if self.obs is None: raise ValueError('Observation required')
        started = time.monotonic(); step = self.tick - 1
        if 'depth' not in self.obs['vision'].get('cam_head', {}):
            _inject_model_depth(self.obs, float(self.cfg.get('model_edge_thr', 0.04)), self.cfg.get('depth_port'))
        frame = save_observation(self.obs, self.run / 'frames' / f'{self.episode:03d}_{self.calls:04d}') if self._save_frame() else None
        feedback = []; requested = None
        try:
            if self.stop_reason or self.controller is None: proposal = dict(skill='hold', arm='left', phase='observe', steps=10)
            else: proposal = self.controller.proposal(self.obs, step)
            requested = dict(proposal); exec_kw = proposal.pop('executor', {}) if isinstance(proposal, dict) else {}
            if proposal.get('skill') == 'parallel': actions, proposal, feedback = execute_parallel(proposal, self.obs['state'])
            else:
                proposal, feedback = project_motion(proposal, self.obs['state']); actions = execute(proposal, self.obs['state'], **exec_kw)
        except Exception as exc:
            import traceback
            self.stop_reason = f'{type(exc).__name__}: {exc}'; feedback = [traceback.format_exc()[-1500:]]
            proposal = dict(skill='hold', arm='left', phase='recover', steps=10); actions = execute(proposal, self.obs['state'])
        row = dict(episode=self.episode, decision=self.calls, obs_step=step, mode=self.mode, observation=frame, state=self.obs['state'],
                   proposal=proposal, requested_proposal=requested, controller_feedback=feedback, n_actions=len(actions),
                   stop_reason=self.stop_reason, seconds=round(time.monotonic() - started, 3), diagnostic=self.context())
        with (self.run / 'decisions.jsonl').open('a') as f: f.write(json.dumps(row, ensure_ascii=False, default=_jsonable) + '\n')
        self.calls += 1
        return actions

    def on_trial_end(self, result=None):
        with (self.run / 'episodes.jsonl').open('a') as f:
            rec = dict(episode=self.episode, result=result, stop_reason=self.stop_reason, diagnostic=self.context())
            if _SERVED is not None:
                rec['rd_depth_served'] = _SERVED
                (self.run / 'rd_depth_served.json').write_text(json.dumps(_SERVED))
            f.write(json.dumps(rec,
                               default=_jsonable) + '\n')
