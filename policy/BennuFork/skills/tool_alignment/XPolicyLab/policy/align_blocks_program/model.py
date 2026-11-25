"""Policy server entry point for align_blocks_program."""

import os
import time

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .align.policy import AlignPolicy, Tracker


class Model(ModelTemplate):
    def __init__(self, model_cfg=None):
        if not isinstance(model_cfg, dict):
            model_cfg = {"ckpt_name": str(model_cfg or "")}
        self.model_cfg = model_cfg
        self.action_type = model_cfg.get("action_type") or os.environ.get("WG_ALIGN_ACTION_TYPE", "ee")
        self.env_cfg_type = model_cfg.get("env_cfg_type") or os.environ.get("WG_ALIGN_ENV_CFG", "arx_x5")
        self.task_name = model_cfg.get("task_name") or os.environ.get("WG_ALIGN_TASK_NAME", "")
        self.seed = model_cfg.get("seed")
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)

        num_arms = len(self.robot_action_dim_info["arm_dim"])
        if num_arms != 2:
            raise NotImplementedError(f"align_blocks_program targets the dual-arm x5, got {num_arms} arm(s)")
        if self.action_type != "ee":
            raise NotImplementedError(f"align_blocks_program emits ee-pose actions, got action_type={self.action_type!r}")

        root = os.environ.get("WG_ALIGN_TELEMETRY_DIR") or os.path.join(os.getcwd(), "runs", "align_blocks_program")
        self.telemetry_dir = root
        os.makedirs(root, exist_ok=True)
        self.episodes_log = os.path.join(root, "episodes.jsonl")

        self.policy = None
        self.tracker = None
        self.episode = 0
        self._last_obs = None
        self._obs_audit = []
        print(
            f"[align_blocks_program] initialised: task={self.task_name or '<unset>'} env={self.env_cfg_type} "
            f"action_type={self.action_type} telemetry={root}"
        )


    def reset(self):
        """Start a new episode (the eval loop calls this at episode reset)."""
        if self.policy is not None:
            self._finish_episode(reason="reset")
        self.episode += 1
        tag = f"ep{self.episode:04d}"
        self.tracker = Tracker(os.path.join(self.telemetry_dir, f"{tag}.json"))
        self.tracker.note("episode", self.episode)
        self.tracker.note("policy", "align_blocks_program")
        self.policy = AlignPolicy(tracker=self.tracker, debug=os.environ.get("WG_ALIGN_DEBUG", "0") != "0")
        self.policy.epoch_tag = tag
        self._last_obs = None
        self._obs_audit = []
        print(f"[align_blocks_program] episode {self.episode} start")

    def configure_episode(self, cfg=None, step_limit=None, instruction=None):
        """Called by the eval loop at trial start with the formal step budget."""
        if isinstance(cfg, dict):
            step_limit = cfg.get("step_limit", step_limit)
            instruction = cfg.get("instruction", instruction)
        if self.policy is None:
            self.reset()
        if step_limit:
            self.policy.step_limit = int(step_limit)
            self.tracker.note("step_limit", int(step_limit))
        if instruction is not None:
            self.tracker.note("instruction_arg", str(instruction))

    def update_obs(self, obs):
        self._last_obs = obs
        if self.policy is None:
            self.reset()
        self._audit_once(obs)
        self.policy.update_obs(obs)

    def update_obs_batch(self, obs_list):
        if obs_list:
            self.update_obs(obs_list[0])

    def get_action(self):
        if self.policy is None or self._last_obs is None:
            return []
        t0 = time.time()
        try:
            action = self.policy.get_action_now()
        except Exception as exc:
            import traceback

            print(f"[align_blocks_program] policy step failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            if self.tracker is not None:
                self.tracker.event("exception", kind=type(exc).__name__, msg=str(exc)[:200])
            action = None
        if action is None:
            action = self._safe_hold()
        dt = time.time() - t0
        if dt > 0.5:
            print(f"[align_blocks_program] slow step: {dt:.2f}s at action {self.policy.actions_used}")
        return [action]

    def get_action_batch(self, env_idx_list=None):
        return [self.get_action()]

    def _safe_hold(self):
        """Never emit a malformed action: hold both arms where they are."""
        action = {}
        for side in ("left", "right"):
            pose = None
            if self._last_obs is not None:
                state = self._last_obs.get("state", {}) or {}
                pose = state.get(f"{side}_ee_pose")
            if pose is None:
                pose = np.array([0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0])
            action[f"{side}_ee_pose"] = np.asarray(pose, dtype=np.float64)
            action[f"{side}_ee_joint_state"] = np.array([1.0], dtype=np.float64)
        return action


    def _audit_once(self, obs):
        """Record what this task's observation actually carries (RGB and RGB-D)."""
        if self._obs_audit:
            return
        vision = (obs or {}).get("vision", {}) or {}
        rec = {"episode": self.episode}
        for name, cam in vision.items():
            if not isinstance(cam, dict):
                continue
            entry = {}
            color = cam.get("color")
            if color is not None:
                arr = np.asarray(color)
                entry["color"] = {"shape": list(arr.shape), "dtype": str(arr.dtype),
                                  "min": int(arr.min()), "max": int(arr.max())}
            depth = cam.get("depth")
            if depth is not None:
                d = np.asarray(depth)
                fin = d[np.isfinite(d)] if d.dtype.kind in "fiu" else np.array([])
                entry["depth"] = {
                    "shape": list(d.shape),
                    "dtype": str(d.dtype),
                    "finite_frac": float(np.isfinite(d).mean()) if d.size else 0.0,
                    "positive_frac": float((fin > 0).mean()) if fin.size else 0.0,
                    "median": float(np.median(fin[fin > 0])) if (fin.size and (fin > 0).any()) else None,
                }
            else:
                entry["depth"] = {"present": False}
            rec[name] = entry
        rec["has_depth_any"] = any(isinstance(v, dict) and "depth" in v and v["depth"].get("shape")
                                   for k, v in rec.items() if k not in ("episode", "has_depth_any"))
        rec["state_keys"] = sorted((obs or {}).get("state", {}).keys())
        rec["instruction"] = str((obs or {}).get("instruction"))[:160]
        self._obs_audit.append(rec)
        if self.tracker is not None:
            self.tracker.note("obs_audit", rec)
            self.tracker.note("input_mode", "rgbd" if rec["has_depth_any"] else "rgb")
        print(f"[align_blocks_program] obs audit: mode={'rgbd' if rec['has_depth_any'] else 'rgb'} "
              f"cameras={[k for k in rec if k not in ('episode', 'has_depth_any', 'state_keys', 'instruction')]}")


    def _finish_episode(self, reason="end"):
        if self.tracker is None:
            return
        try:
            record = self.tracker.summary(outcome={"finish_reason": reason,
                                                   "policy_finished": getattr(self.policy, "finished", None)})
            record["episode_index"] = self.episode
            path = self.tracker.dump(self.telemetry_dir, tag=f"ep{self.episode:04d}")
            with open(self.episodes_log, "a", encoding="utf-8") as fp:
                fp.write(__import__("json").dumps(record) + "\n")
            print(f"[align_blocks_program] episode {self.episode} done: actions={record['total_actions']} "
                  f"finish={reason} -> {path}")
        except Exception as exc:
            print(f"[align_blocks_program] telemetry failed: {exc}")

    def on_trial_end(self, result=None):
        self._finish_episode(reason="trial_end")
