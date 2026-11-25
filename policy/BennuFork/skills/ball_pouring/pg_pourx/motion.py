"""Small waypoint follower for one arm (pourx). Proposals use pg_agent.skills._move (bounded chunks, requested speed honoured)."""
import math
import numpy as np
from pg_agent import robot as S
from pg_agent.skills import _move

HOME_TOL_POS = 0.15; HOME_TOL_ROT = 20.


def in_home_box(pose, home, margin=0.03, rot_margin=6.):
    pose = np.asarray(pose, float); home = np.asarray(home, float)
    return bool(np.all(np.abs(pose[:3] - home[:3]) < HOME_TOL_POS - margin) and
                math.degrees(S.angle_between(pose[3:], home[3:])) < HOME_TOL_ROT - rot_margin)


class Path:
    """Follow wrist waypoints [(pose7, step, tol)]; gripper held at `gripper` (None = unchanged). step() -> proposal or a str
    'done' / 'stuck'."""

    def __init__(self, arm, way, phase='carry', gripper=None, ang_tol=5., patience=5, stall_ends=False):
        self.arm = arm; self.way = [(np.asarray(w, float), s, t) for w, s, t in way]; self.phase = phase; self.gripper = gripper
        self.ang_tol = ang_tol; self.patience = patience; self.best = None
        self.stall_ends = stall_ends

    def step(self, obs):
        pose = np.asarray(obs['state'][f'{self.arm}_ee_pose'], float)
        while self.way:
            w, s, t = self.way[0]
            if np.linalg.norm(pose[:3] - w[:3]) < t and math.degrees(S.angle_between(pose[3:], w[3:])) < self.ang_tol:
                self.way.pop(0); self.best = None; continue
            d = float(np.linalg.norm(pose[:3] - w[:3])) + 0.05 * S.angle_between(pose[3:], w[3:])
            if self.best is None or self.best[0] is not w or d < self.best[1] - 0.003: self.best = (w, d, 0)
            else: self.best = (w, self.best[1], self.best[2] + 1)
            lp = getattr(self, '_last', None); self._last = pose.copy()
            self._still = (getattr(self, '_still', 0) + 1) if lp is not None and np.linalg.norm(pose[:3] - lp[:3]) < 0.002 and math.degrees(S.angle_between(pose[3:], lp[3:])) < 1. else 0
            if self._still >= 2:
                self._still = 0; self.best = None
                if len(self.way) > 1 and not self.stall_ends: self.way.pop(0); continue
                return 'stuck'
            if self.best[2] >= self.patience:
                self.best = None
                if len(self.way) > 1: self.way.pop(0); continue
                return 'stuck'
            return _move(self.arm, pose, w, self.phase, gripper=self.gripper, step_size=s)
        return 'done'


def hold(arm, phase='hold', steps=6): return dict(skill='hold', arm=arm, phase=phase, steps=steps)


def grip(arm, value, phase, steps=10): return dict(skill='gripper', arm=arm, phase=phase, gripper=float(value), steps=int(steps))


def combine(props, phase='carry'):
    """Both arms' proposals -> one parallel proposal (or the single moving arm's)."""
    moving = {a: p for a, p in props.items() if p is not None and p.get('skill') != 'hold'}
    if not moving:
        p = props.get('left') or props.get('right') or hold('left'); return p
    if len(moving) == 1 and all(p is None or p.get('skill') == 'hold' for a, p in props.items() if a not in moving):
        return next(iter(moving.values()))
    arms = {a: (props.get(a) or hold(a)) for a in ('left', 'right')}
    return dict(skill='parallel', phase=phase, arms=arms)
