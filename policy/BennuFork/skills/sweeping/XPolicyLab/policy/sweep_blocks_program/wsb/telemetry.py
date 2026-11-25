"""Per-episode bookkeeping and telemetry.

Every number the phase-1 report needs is recorded here as the policy runs:
actions spent per phase, the wrist-alignment residual before and after the
in-flight correction, grasp failures and retries, and the terminal outcome.
Nothing in this module reads simulator state; it only accumulates what the
policy itself observed.
"""

import json
import os
import time

import numpy as np


def _live(rec):
    """sw_f21: append one record to <telemetry dir>/events_live.jsonl as it happens (logging only; the per-episode skill
    process is stopped before the tracker's own dump, so without this no event survives the episode)."""
    try:
        d = os.environ.get("WSB_TELEMETRY_DIR") or os.environ.get("NSA_TELEMETRY_DIR")
        if not d:
            return
        with open(os.path.join(d, "events_live.jsonl"), "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, default=str) + "\n")
    except Exception:
        pass


class PhaseRecord:
    __slots__ = ("name", "start_action", "end_action", "notes")

    def __init__(self, name, start_action, notes=None):
        self.name = name
        self.start_action = int(start_action)
        self.end_action = None
        self.notes = notes or {}

    @property
    def actions(self):
        if self.end_action is None:
            return None
        return self.end_action - self.start_action

    def as_dict(self):
        return {
            "phase": self.name,
            "start_action": self.start_action,
            "end_action": self.end_action,
            "actions": self.actions,
            "notes": {k: _jsonable(v) for k, v in self.notes.items()},
        }


def _jsonable(v):
    if isinstance(v, (np.bool_, np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


class EpisodeTracker:

    def __init__(self, task_name, env_idx=0, enabled=True):
        self.task_name = task_name
        self.env_idx = int(env_idx)
        self.enabled = bool(enabled)
        self.t0 = time.time()
        self.action_count = 0
        self.phases = []
        self._open = None
        self.counters = {
            "grasp_attempts": 0,
            "grasp_failures": 0,
            "regrasp_retries": 0,
            "handover_relays": 0,
            "ik_suspect_misses": 0,
            "objects_placed": 0,
        }
        self.alignment = {"pre_correction_px": [], "post_correction_px": []}
        self.events = []
        self.debug_frames = 0
        self.notes = {}


    def begin(self, name, **notes):
        if not self.enabled:
            return
        self.end_phase()
        self._open = PhaseRecord(name, self.action_count, notes)
        _live({"action": self.action_count, "event": "phase", "name": name})

    def end_phase(self, **notes):
        if not self.enabled or self._open is None:
            return
        self._open.end_action = self.action_count
        if notes:
            self._open.notes.update(notes)
        self.phases.append(self._open)
        self._open = None

    def tick(self, n=1):
        self.action_count += int(n)

    def note(self, key, value):
        if self.enabled:
            self.notes[key] = value
            _live({"action": self.action_count, "event": "note", "key": key, "value": _jsonable(value)})

    def event(self, kind, **fields):
        if not self.enabled:
            return
        rec = {"action": self.action_count, "event": kind}
        rec.update({k: _jsonable(v) for k, v in fields.items()})
        self.events.append(rec)
        _live(rec)

    def bump(self, key, n=1):
        if self.enabled:
            self.counters[key] = self.counters.get(key, 0) + int(n)

    def record_alignment(self, pre_px, post_px=None):
        if not self.enabled:
            return
        if pre_px is not None:
            self.alignment["pre_correction_px"].append(np.abs(np.asarray(pre_px, float)).tolist())
        if post_px is not None:
            self.alignment["post_correction_px"].append(np.abs(np.asarray(post_px, float)).tolist())


    def summary(self):
        def _mean(vals):
            if not vals:
                return None
            arr = np.asarray(vals, dtype=float)
            return {"mean_px": float(arr.mean()), "median_px": float(np.median(arr)),
                    "max_px": float(arr.max()), "n": int(arr.shape[0])}

        return {
            "task": self.task_name,
            "env_idx": self.env_idx,
            "wall_clock_s": round(time.time() - self.t0, 2),
            "total_actions": self.action_count,
            "counters": dict(self.counters),
            "phases": [p.as_dict() for p in self.phases],
            "wrist_alignment": {
                "pre_correction": _mean(self.alignment["pre_correction_px"]),
                "post_correction": _mean(self.alignment["post_correction_px"]),
            },
            "events": self.events,
            "notes": {k: _jsonable(v) for k, v in self.notes.items()},
        }

    def dump(self, directory, tag="episode", extra=None):
        """Write this episode's record to ``directory`` (best-effort)."""
        if not self.enabled:
            return None
        try:
            os.makedirs(directory, exist_ok=True)
            payload = self.summary()
            if extra:
                payload["result"] = {k: _jsonable(v) for k, v in extra.items()}
            path = os.path.join(directory, f"{tag}_env{self.env_idx}.json")
            with open(path, "w", encoding="utf-8") as fp:
                json.dump(payload, fp, indent=2)
            return path
        except Exception as exc:
            print(f"[nsa] failed to dump tracker: {exc}")
            return None


class TelemetryWriter:
    """Appends one JSON line per episode so partial runs still yield data."""

    def __init__(self, path):
        self.path = path

    def append(self, record):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(record) + "\n")
            return True
        except Exception as exc:
            print(f"[nsa] telemetry append failed: {exc}")
            return False
