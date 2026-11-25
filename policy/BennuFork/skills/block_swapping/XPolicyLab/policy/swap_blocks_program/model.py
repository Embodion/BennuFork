"""Policy server entry point for swap_blocks_program."""

import os
import time

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .sb.tracker import EpisodeTracker, TelemetryWriter


def _telemetry_root():
    for key in ("SB_TELEMETRY_DIR", "NSA_TELEMETRY_DIR"):
        if os.environ.get(key):
            return os.environ[key]
    return os.path.join(os.getcwd(), "runs", "swap_blocks_telemetry")


class Model(ModelTemplate):
    def __init__(self, model_cfg=None):
        if not isinstance(model_cfg, dict):
            model_cfg = {"ckpt_name": str(model_cfg or "")}
        self.model_cfg = model_cfg
        self.action_type = model_cfg.get("action_type") or "ee"
        self.env_cfg_type = model_cfg.get("env_cfg_type") or "arx_x5"
        self.task_name = model_cfg.get("task_name") or os.environ.get("NSA_TASK_NAME", "")
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.num_arms = len(self.robot_action_dim_info["arm_dim"])
        if self.num_arms != 2:
            raise NotImplementedError(f"swap_blocks_program targets the dual-arm x5, got {self.num_arms} arm(s)")
        if self.action_type != "ee":
            raise NotImplementedError(f"swap_blocks_program emits ee-pose actions, got action_type={self.action_type!r}")
        if self.task_name and self.task_name != "swap_blocks":
            print(f"[swap_blocks_program] warning: task {self.task_name!r} is not swap_blocks; running the swap_blocks policy")

        self.policy = None
        self.tracker = None
        self.episode = 0
        self.telemetry_dir = _telemetry_root()
        self.telemetry = TelemetryWriter(os.path.join(self.telemetry_dir, "episodes.jsonl"))
        self._last_obs = None
        self._done_reported = False
        print(f"[swap_blocks_program] initialised: task={self.task_name or '<unset>'} telemetry={self.telemetry_dir}")

    def _new_policy(self, tracker):
        from .sb.policy import SwapBlocksPolicy

        tracker.episode_tag = f"ep{self.episode + 1:04d}"
        return SwapBlocksPolicy(tracker=tracker, debug=os.environ.get("SB_DEBUG", "0") not in ("0", ""))


    def reset(self):
        if self.policy is not None and self.tracker is not None:
            self._finish_episode(reason="reset")
        self.tracker = EpisodeTracker(self.task_name or "swap_blocks", env_idx=0)
        self.policy = self._new_policy(self.tracker)
        self.policy.reset()
        self._last_obs = None
        self._done_reported = False
        self.episode += 1
        print(f"[swap_blocks_program] episode {self.episode} start")

    def update_obs(self, obs):
        self._last_obs = obs
        if self.policy is None:
            self.reset()
        self.policy.update_obs(obs)

    def update_obs_batch(self, obs_list):
        if obs_list:
            self.update_obs(obs_list[0])

    def get_action(self):
        if self.policy is None or self._last_obs is None:
            return []
        t0 = time.time()
        try:
            action = self.policy.act()
        except Exception as exc:
            import traceback

            print(f"[swap_blocks_program] policy step failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            if self.tracker is not None:
                self.tracker.event("exception", kind=type(exc).__name__, msg=str(exc)[:300])
            self.policy.gen = self.policy._idle() if self.policy.home is not None else None
            action = None
        if action is None:
            action = self._safe_hold()
        dt = time.time() - t0
        if dt > 0.5:
            print(f"[swap_blocks_program] slow step: {dt:.2f}s at action {self.policy.actions_used}")
        return [action]

    def get_action_batch(self, env_idx_list=None):
        return [self.get_action()]

    def _safe_hold(self):
        """Never emit a malformed action: hold both arms where they are (or where last commanded)."""
        action = {}
        hold = getattr(self.policy, "hold", {}) or {}
        grip = getattr(self.policy, "grip", {}) or {}
        for side in ("left", "right"):
            pose = hold.get(side)
            if pose is None and self._last_obs is not None:
                pose = (self._last_obs.get("state", {}) or {}).get(f"{side}_ee_pose")
            if pose is None:
                pose = np.array([0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0])
            action[f"{side}_ee_pose"] = np.asarray(pose, dtype=np.float64)
            action[f"{side}_ee_joint_state"] = np.array([float(grip.get(side, 1.0))], dtype=np.float64)
        return action


    def _finish_episode(self, reason="end"):
        if self.tracker is None or self._done_reported:
            return
        self._done_reported = True
        try:
            record = self.tracker.summary()
            record["finish_reason"] = reason
            record["episode_index"] = self.episode
            record["presses"] = getattr(self.policy, "presses", None)
            record["final_state"] = getattr(self.policy, "state", None)
            path = self.tracker.dump(self.telemetry_dir, tag=f"ep{self.episode:04d}")
            self.telemetry.append(record)
            print(f"[swap_blocks_program] episode {self.episode} done: actions={record['total_actions']} "
                  f"presses={record['presses']} state={record['final_state']} -> {path}")
        except Exception as exc:
            print(f"[swap_blocks_program] telemetry failed: {exc}")

    def on_trial_end(self, result=None):
        self._finish_episode(reason="trial_end")
