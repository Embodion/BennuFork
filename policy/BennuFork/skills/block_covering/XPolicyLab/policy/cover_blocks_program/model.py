"""Policy server entry point for cover_blocks_program."""

import os
import time

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .cb.state_tracker import EpisodeTracker, TelemetryWriter


class Model(ModelTemplate):
    def __init__(self, model_cfg=None):
        if not isinstance(model_cfg, dict):
            model_cfg = {"ckpt_name": str(model_cfg or "")}
        self.model_cfg = model_cfg
        self.action_type = model_cfg.get("action_type") or "ee"
        self.env_cfg_type = model_cfg.get("env_cfg_type") or "arx_x5"
        self.task_name = model_cfg.get("task_name") or os.environ.get("NSA_TASK_NAME", "") or "cover_blocks"
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.num_arms = len(self.robot_action_dim_info["arm_dim"])
        if self.num_arms != 2:
            raise NotImplementedError(f"cover_blocks_program targets the dual-arm x5, got {self.num_arms} arm(s)")
        if self.action_type != "ee":
            raise NotImplementedError(f"cover_blocks_program emits ee-pose actions, got action_type={self.action_type!r}")
        if self.task_name != "cover_blocks":
            raise NotImplementedError(f"cover_blocks_program only implements cover_blocks, got {self.task_name!r}")

        self.policy = None
        self.tracker = None
        self.episode = 0
        root = (os.environ.get("WG_TELEMETRY_DIR") or os.environ.get("NSA_TELEMETRY_DIR")
                or os.path.join(os.getcwd(), "runs", "cover_blocks_telemetry"))
        self.telemetry_dir = root
        self.telemetry = TelemetryWriter(os.path.join(root, "episodes.jsonl"))
        self._last_obs = None
        self._done_reported = False
        print(f"[cover_blocks_program] initialised: task={self.task_name} arms={self.num_arms} telemetry={root}")

    @staticmethod
    def _debug():
        return os.environ.get("WG_DEBUG", "0") not in ("0", "", "false", "False")

    def _new_policy(self, tracker):
        from .cb.cover_blocks import CoverBlocksPolicy

        tracker.episode_tag = f"ep{self.episode + 1:04d}"
        return CoverBlocksPolicy(tracker=tracker, debug=self._debug())


    def reset(self):
        """Start a new episode.  The env may call this twice per episode; that is idempotent."""
        if self.policy is not None and self.tracker is not None:
            self._finish_episode(reason="reset")
        self.tracker = EpisodeTracker(self.task_name, env_idx=0)
        self.policy = self._new_policy(self.tracker)
        self._last_obs = None
        self._done_reported = False
        self.episode += 1
        print(f"[cover_blocks_program] episode {self.episode} start")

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

            print(f"[cover_blocks_program] policy step failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            if self.tracker is not None:
                self.tracker.event("policy_exception", error=f"{type(exc).__name__}: {exc}")
            self.policy.gen = self.policy._idle() if self.policy.home is not None else None
            action = None
        if action is None:
            action = self._safe_hold()
        dt = time.time() - t0
        if dt > 0.5:
            print(f"[cover_blocks_program] slow step: {dt:.2f}s at action {self.policy.actions_used}")
        return [action]

    def get_action_batch(self, env_idx_list=None):
        return [self.get_action()]

    def _safe_hold(self):
        """Never emit a malformed action: hold both arms where they are."""
        action = {}
        for side in ("left", "right"):
            pose = None
            if self.policy is not None and getattr(self.policy, "hold", None):
                pose = self.policy.hold.get(side)
            if pose is None and self._last_obs is not None:
                pose = (self._last_obs.get("state", {}) or {}).get(f"{side}_ee_pose")
            if pose is None:
                pose = np.array([0.0, 0.0, 0.765, 1.0, 0.0, 0.0, 0.0])
            action[f"{side}_ee_pose"] = np.asarray(pose, dtype=np.float64)
            g = 1.0 if self.policy is None else float(self.policy.grip.get(side, 1.0))
            action[f"{side}_ee_joint_state"] = np.array([g], dtype=np.float64)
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
            print(f"[cover_blocks_program] episode {self.episode} done: actions={record['total_actions']} -> {path}")
        except Exception as exc:
            print(f"[cover_blocks_program] telemetry failed: {exc}")

    def on_trial_end(self, result=None):
        self._finish_episode(reason="trial_end")
