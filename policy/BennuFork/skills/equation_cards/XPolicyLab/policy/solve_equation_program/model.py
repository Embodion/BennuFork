"""Policy server entry point for solve_equation_program."""

import os
import time

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .se.policy3 import SolveEquationV3 as SolveEquationPolicy
from .se.state_tracker import EpisodeTracker, TelemetryWriter

TAG = "[solve_equation_program]"


class Model(ModelTemplate):
    def __init__(self, model_cfg=None):
        if not isinstance(model_cfg, dict):
            model_cfg = {"ckpt_name": str(model_cfg or "")}
        self.model_cfg = model_cfg
        self.action_type = model_cfg.get("action_type") or "ee"
        self.env_cfg_type = model_cfg.get("env_cfg_type") or "arx_x5"
        self.task_name = model_cfg.get("task_name") or os.environ.get("NSA_TASK_NAME", "")
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        if len(self.robot_action_dim_info["arm_dim"]) != 2:
            raise NotImplementedError(f"{TAG} targets the dual-arm x5")
        if self.action_type != "ee":
            raise NotImplementedError(f"{TAG} emits ee-pose actions, got action_type={self.action_type!r}")
        if self.task_name and self.task_name != "solve_equation":
            raise ValueError(f"{TAG} is a solve_equation policy, got task {self.task_name!r}")

        self.policy = None
        self.tracker = None
        self.episode = 0
        root = os.environ.get("NSA_TELEMETRY_DIR", os.path.join(os.getcwd(), "runs", "solve_equation_telemetry"))
        self.telemetry_dir = root
        self.telemetry = TelemetryWriter(os.path.join(root, "episodes.jsonl"))
        self._last_obs = None
        self._done_reported = False
        print(f"{TAG} initialised: task={self.task_name or '<unset>'} action_type={self.action_type} telemetry={root}")

    def reset(self):
        if self.policy is not None and self.tracker is not None and self.tracker.action_count > 0:
            self._finish_episode(reason="reset")
        self.episode += 1
        self.tracker = EpisodeTracker(self.task_name or "solve_equation", env_idx=0)
        self.tracker.episode_tag = f"ep{self.episode:04d}"
        self.policy = SolveEquationPolicy(tracker=self.tracker, debug=False)
        self._last_obs = None
        self._done_reported = False
        print(f"{TAG} episode {self.episode} start")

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

            print(f"{TAG} policy step failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            action = None
        if action is None:
            action = self._safe_hold()
        dt = time.time() - t0
        if dt > 1.0:
            print(f"{TAG} slow step: {dt:.2f}s at action {self.policy.actions_used}")
        return [action]

    def get_action_batch(self, env_idx_list=None):
        return [self.get_action()]

    def _safe_hold(self):
        action = {}
        for side in ("left", "right"):
            pose = None
            if self._last_obs is not None:
                pose = (self._last_obs.get("state", {}) or {}).get(f"{side}_ee_pose")
            if pose is None and self.policy is not None and self.policy.home is not None:
                pose = self.policy.home[side]
            if pose is None:
                pose = np.array([0.0, 0.0, 0.765, 1.0, 0.0, 0.0, 0.0])
            action[f"{side}_ee_pose"] = np.asarray(pose, dtype=np.float64)
            action[f"{side}_ee_joint_state"] = np.array([1.0], dtype=np.float64)
        return action

    def _finish_episode(self, reason="end"):
        if self.tracker is None or self._done_reported:
            return
        self._done_reported = True
        try:
            record = self.tracker.summary()
            record["finish_reason"] = reason
            record["episode_index"] = self.episode
            path = self.tracker.dump(self.telemetry_dir, tag=f"ep{self.episode:04d}")
            self.telemetry.append(record)
            print(f"{TAG} episode {self.episode} done: actions={record['total_actions']} -> {path}")
        except Exception as exc:
            print(f"{TAG} telemetry failed: {exc}")

    def on_trial_end(self, result=None):
        self._finish_episode(reason="trial_end")
