"""Policy server entry for press_by_number_program."""

import os
import time

import cv2
import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .pbn.tracker import EpisodeTracker, TelemetryWriter


class Model(ModelTemplate):
    def __init__(self, model_cfg=None):
        if not isinstance(model_cfg, dict):
            model_cfg = {"ckpt_name": str(model_cfg or "")}
        self.model_cfg = model_cfg
        cv2.setNumThreads(1)
        self.action_type = model_cfg.get("action_type") or "ee"
        self.env_cfg_type = model_cfg.get("env_cfg_type") or "arx_x5"
        self.task_name = model_cfg.get("task_name") or os.environ.get("NSA_TASK_NAME", "press_by_number")
        info = get_robot_action_dim_info(self.env_cfg_type)
        if len(info["arm_dim"]) != 2:
            raise NotImplementedError("press_by_number_program targets the dual-arm x5")
        if self.action_type != "ee":
            raise NotImplementedError(f"press_by_number_program emits ee-pose actions, got {self.action_type!r}")
        if (self.task_name or "").lower() != "press_by_number":
            print(f"[pbn] warning: task {self.task_name!r} is not press_by_number; running the press policy anyway")
        root = (os.environ.get("PBN_TELEMETRY_DIR") or os.environ.get("NSA_TELEMETRY_DIR")
                or os.path.join(os.getcwd(), "runs", "press_by_number_telemetry"))
        os.environ.setdefault("PBN_TELEMETRY_DIR", root)
        self.telemetry_dir = root
        self.telemetry = TelemetryWriter(os.path.join(root, "episodes.jsonl"))
        self.policy = None
        self.tracker = None
        self.episode = 0
        self._last_obs = None
        self._done_reported = False
        print(f"[pbn] initialised: task={self.task_name} telemetry={root}")

    def _new_policy(self, tracker):
        from .pbn.policy import PressByNumberPolicy

        tracker.episode_tag = f"ep{self.episode + 1:04d}"
        return PressByNumberPolicy(tracker=tracker)

    def reset(self):
        if self.policy is not None and self.tracker is not None:
            self._finish_episode(reason="reset")
        self.tracker = EpisodeTracker(self.task_name or "press_by_number", env_idx=0)
        self.policy = self._new_policy(self.tracker)
        self.policy.reset()
        self._last_obs = None
        self._done_reported = False
        self.episode += 1
        print(f"[pbn] episode {self.episode} start")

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

            print(f"[pbn] policy step failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            if self.tracker is not None:
                self.tracker.event("exception", type=type(exc).__name__, msg=str(exc)[:300])
            action = None
            self.policy.gen = self.policy._idle() if self.policy.home is not None else None
        if action is None:
            action = self._safe_hold()
        dt = time.time() - t0
        if dt > 0.5:
            print(f"[pbn] slow step: {dt:.2f}s at action {self.policy.actions_used}")
        return [action]

    def get_action_batch(self, env_idx_list=None):
        return [self.get_action()]

    def _safe_hold(self):
        action = {}
        for side in ("left", "right"):
            pose = None
            if self.policy is not None and getattr(self.policy, "hold", None):
                pose = self.policy.hold.get(side)
            if pose is None and self._last_obs is not None:
                pose = (self._last_obs.get("state", {}) or {}).get(f"{side}_ee_pose")
            if pose is None:
                continue
            action[f"{side}_ee_pose"] = np.asarray(pose, dtype=np.float64).reshape(-1)[:7]
            g = 0.0
            if self.policy is not None and getattr(self.policy, "grip", None):
                g = float(self.policy.grip.get(side, 0.0))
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
            print(f"[pbn] episode {self.episode} done: actions={record['total_actions']} -> {path}")
        except Exception as exc:
            print(f"[pbn] telemetry failed: {exc}")

    def on_trial_end(self, result=None):
        self._finish_episode(reason="trial_end")
