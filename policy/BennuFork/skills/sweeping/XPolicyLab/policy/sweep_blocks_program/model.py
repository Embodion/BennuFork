"""Policy server entry point for sweep_blocks_program."""

import os
import time

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .wsb.telemetry import EpisodeTracker, TelemetryWriter

from .wsb.variant import V as _V

VERSION = "lean_" + _V["name"]


class Model(ModelTemplate):
    def __init__(self, model_cfg=None):
        if not isinstance(model_cfg, dict):
            model_cfg = {"ckpt_name": str(model_cfg or "")}
        self.model_cfg = model_cfg
        self.action_type = model_cfg.get("action_type") or "ee"
        self.env_cfg_type = model_cfg.get("env_cfg_type") or "arx_x5"
        self.task_name = model_cfg.get("task_name") or os.environ.get("WSB_TASK_NAME", "sweep_blocks")
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        if len(self.robot_action_dim_info["arm_dim"]) != 2:
            raise NotImplementedError("sweep_blocks_program targets the dual-arm robot")
        if self.action_type != "ee":
            raise NotImplementedError(f"sweep_blocks_program emits ee-pose actions, got {self.action_type!r}")
        if "sweep_blocks" not in str(self.task_name):
            print(f"[sweep_blocks_program] WARNING: task {self.task_name!r} is not sweep_blocks; running the sweep policy")
        self.policy = None
        self.tracker = None
        self.episode = 0
        root = (os.environ.get("WSB_TELEMETRY_DIR") or os.environ.get("NSA_TELEMETRY_DIR")
                or os.path.join(os.getcwd(), "runs", "sweep_blocks_telemetry"))
        os.environ.setdefault("WSB_TELEMETRY_DIR", root)
        self.telemetry_dir = root
        self.telemetry = TelemetryWriter(os.path.join(root, "episodes.jsonl"))
        self._last_obs = None
        self._done_reported = False
        print(f"[sweep_blocks_program] {VERSION} initialised: task={self.task_name} telemetry={root}")

    def _new_policy(self, tracker):
        from .wsb.lean import LeanPolicy
        from .wsb.lean2 import Lean2
        from .wsb.lean3 import Lean3
        from .wsb.lean4 import Lean4
        from .wsb.lean5 import Lean5, Lean5R
        from .wsb.lean6 import Lean6
        from .wsb.lean9 import Lean9
        from .wsb.air import AirLean
        from .wsb.panguard import GuardAirLean
        from .wsb.rgb_policy import RGBSecondLook
        from .wsb.sidepan import SidePanRGB

        tracker.episode_tag = f"ep{self.episode + 1:04d}"
        cls = {"lean2": Lean2, "lean3": Lean3, "lean4": Lean4, "lean5": Lean5, "lean5r": Lean5R, "lean6": Lean6, "lean9": Lean9, "air1": AirLean, "air1pg": GuardAirLean, "air1hf": RGBSecondLook, "air1sp": SidePanRGB}.get(_V.get("policy"), LeanPolicy)
        from .wsb import f21opts
        if f21opts.OPTS:
            from .wsb.f21wrist import make_policy
            cls = make_policy(cls)
            tracker.note("f21_opts", dict(f21opts.OPTS))
        return cls(tracker=tracker)

    def reset(self):
        if self.policy is not None and self.tracker is not None and self.tracker.action_count > 0:
            self._finish_episode(reason="reset")
        if self.policy is not None and self.tracker is not None and self.tracker.action_count == 0:
            return
        self.tracker = EpisodeTracker(self.task_name, env_idx=0)
        self.policy = self._new_policy(self.tracker)
        self._last_obs = None
        self._done_reported = False
        self.episode += 1
        self.tracker.note("version", VERSION)
        print(f"[sweep_blocks_program] episode {self.episode} start")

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

            print(f"[sweep_blocks_program] policy step failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            action = None
        if action is None:
            action = self._safe_hold()
        dt = time.time() - t0
        if dt > 1.0:
            print(f"[sweep_blocks_program] slow step: {dt:.2f}s at action {self.policy.actions_used}")
        return [action]

    def get_action_batch(self, env_idx_list=None):
        return [self.get_action()]

    def _safe_hold(self):
        action = {}
        state = (self._last_obs or {}).get("state", {}) or {}
        for side in ("left", "right"):
            pose = state.get(f"{side}_ee_pose")
            if pose is None:
                raise RuntimeError("no ee pose in observation; refusing to invent one")
            action[f"{side}_ee_pose"] = np.asarray(pose, dtype=np.float64).reshape(-1)[:7]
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
            print(f"[sweep_blocks_program] episode {self.episode} done: actions={record['total_actions']} "
                  f"placed={record['counters'].get('objects_placed')} -> {path}")
        except Exception as exc:
            print(f"[sweep_blocks_program] telemetry failed: {exc}")

    def on_trial_end(self, result=None):
        self._finish_episode(reason="trial_end")
