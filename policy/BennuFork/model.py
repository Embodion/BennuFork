"""BennuFork: one fixed policy for every RoboDojo task.

At the first observation of an episode the agent chooses one registered skill from the instruction and the head RGB
image (selector.py), then forwards the episode to that skill until reset. Skills are the task-specialized
closed-loop programs developed in our self-improvement loop; each runs in its own process with its own interpreter
(skill_proc.py), so the agent itself never imports skill code. The agent receives the evaluator's observation only:
benchmark identifiers in the deploy config (task_name, seed, case ids) are not used for selection and are not passed
to skills.

Shared services (depth model, segmentation) are started by services.py before the first episode and handed to
skills through environment variables.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent            # policy/BennuFork
CONFIGS = ROOT / 'configs'
from XPolicyLab.model_template import ModelTemplate  # noqa: E402
from .selector import Selector                    # noqa: E402
from .services import Services                    # noqa: E402
from .skill_proc import SkillProcess              # noqa: E402
from . import release_env                         # noqa: E402

# deploy-config keys that identify the benchmark case; never used for selection or forwarded to skills
BENCHMARK_KEYS = ('task_name', 'seed', 'bench_name', 'evaluation_id', 'trial_id', 'action_case_id', 'repeat_index',
                  'layout_id', 'env_idx')


def _load_json(path: Path):
    return json.loads(path.read_text())


class HoldSkill:
    """Fallback when no registered skill matches the instruction: command the current end-effector (or joint) state
    and gripper opening every step, so the episode runs to its step limit without moving."""

    def __init__(self, action_type='ee'):
        self.action_type, self.obs = action_type, None

    def has(self, op):
        return op in ('update_obs', 'get_action')

    def call(self, op, *args):
        if op == 'update_obs':
            self.obs = args[0]
            return None
        if op == 'get_action':
            st = (self.obs or {}).get('state', {})
            prefixes = [p for p in ('left_', 'right_') if p + 'ee_joint_state' in st] or ['']
            arm = 'arm_joint_state' if self.action_type == 'joint' else 'ee_pose'
            import numpy as np
            return [{p + k: np.asarray(st[p + k], dtype=np.float32) for p in prefixes for k in (arm, 'ee_joint_state')}]
        return None

    def close(self):
        pass

class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        release_env.apply()             # RSI_* locations (package-relative)
        self._SkillProcess = SkillProcess
        self.cfg = {k: v for k, v in dict(model_cfg or {}).items() if k not in BENCHMARK_KEYS}
        self.skills_root = Path(os.environ.get('RSI_SKILLS_ROOT') or self.cfg.get('skills_root') or ROOT / 'skills')
        caps = _load_json(Path(os.environ.get('RSI_CAPABILITIES') or CONFIGS / 'capability_memory.json'))
        self.capabilities = {c['id']: c for c in caps['capabilities']}
        self.selector = Selector(list(self.capabilities.values()))
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.run_dir = Path(os.environ.get('RSI_RUN_DIR') or self.cfg.get('run_dir') or f'/tmp/rsi_skill_agent/{stamp}_{os.getpid()}')
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.services = Services(self.cfg, self.run_dir)
        try:
            self.services.start()
        except BaseException:
            self.services.stop()              # never leave half-started services behind
            raise
        self.episode = -1
        self.active = None            # SkillProcess of the running episode
        self.selection = None
        self._pending_reset = True
        import atexit
        import signal
        atexit.register(self.close)
        if threading.current_thread() is threading.main_thread():
            def _on_term(signum, frame):        # eval.sh stops the server with SIGTERM: release services and skills
                self.close()
                raise SystemExit(0)
            signal.signal(signal.SIGTERM, _on_term)
        self._log('agent_start', cfg={k: v for k, v in self.cfg.items() if k != 'skills_root'}, n_capabilities=len(self.capabilities))

    # ------------------------------------------------------------------ helpers
    def _log(self, event, **kw):
        with (self.run_dir / 'agent.jsonl').open('a') as f:
            f.write(json.dumps(dict(t=time.time(), event=event, episode=self.episode, **kw), default=str) + '\n')

    @staticmethod
    def _head_rgb(obs):
        try:
            return obs['vision']['cam_head']['color']
        except Exception:
            return None

    def _start_skill(self, obs):
        self.selection = self.selector.select(obs.get('instruction', ''), self._head_rgb(obs))
        self._log('selection', **self.selection)
        sid = self.selection.get('skill')
        if sid is None:                                   # nothing registered matches: hold still, never guess
            self._log('no_skill_hold', rationale=self.selection.get('rationale'))
            self.active = HoldSkill(self.cfg.get('action_type', 'ee'))
            return
        cap = self.capabilities[sid]
        skill = dict(cap['runtime'], id=sid)
        env = dict(os.environ)
        env.update(self.services.env_for_skills())
        self.active = self._SkillProcess(skill, self.skills_root, self.run_dir / f'episode_{self.episode:03d}', env)
        self.active.start()
        self.active.call('reset')

    def _stop_skill(self):
        if self.active is not None:
            self.active.close()
            self.active = None

    # ------------------------------------------------------------------ XPolicyLab contract
    def reset(self):
        # the evaluator may call reset twice before the first observation of an episode; only the first one counts
        if self._pending_reset and self.active is None and self.episode >= 0:
            return None
        self._stop_skill()
        self.episode += 1
        self.selection = None
        self._pending_reset = True
        self._log('reset')
        return None

    def update_obs(self, obs):
        if self.episode < 0:
            self.episode = 0
        if self.active is None:
            self._start_skill(obs)
            self._pending_reset = False
        return self.active.call('update_obs', obs)

    def get_action(self):
        if self.active is None:
            raise RuntimeError('get_action before the first observation of the episode')
        return self.active.call('get_action')

    def update_obs_batch(self, obs_list):
        raise NotImplementedError('BennuFork evaluates one environment per server (eval_batch: false)')

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError('BennuFork evaluates one environment per server (eval_batch: false)')

    def on_trial_end(self, result=None):
        self._log('trial_end', result=result)
        if self.active is not None and self.active.has('on_trial_end'):
            try:
                return self.active.call('on_trial_end', result)
            except Exception as exc:
                self._log('skill_trial_end_error', error=repr(exc))
        return None

    def close(self):
        if getattr(self, '_closed', False):
            return
        self._closed = True
        try:
            self._stop_skill()
        finally:
            self.services.stop()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
