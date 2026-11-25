"""Small scripted-motion runner for the insertx controllers: a queue of ops (move one/both wrists to absolute poses, gripper,
hold, or a callback that plans the next ops from a fresh observation). Each decision emits ONE bounded proposal in the
pg_agent executor format (move_delta / gripper / hold / parallel). No simulator state is read."""
import math
import numpy as np
from pg_agent import robot as S
from pg_agent.rigid import rotation, quaternion
from pg_agent.skills import _move, _reached


def frame(approach, closing):
    """Hand quaternion with the given approach (local X) and closing (local Y) directions (closing is orthogonalised)."""
    a = np.asarray(approach, float); a = a / np.linalg.norm(a)
    c = np.asarray(closing, float); c = c - a * (c @ a); c = c / np.linalg.norm(c)
    return quaternion(np.c_[a, c, np.cross(a, c)])


def frame_c(closing, approach_hint):
    """Hand quaternion with exactly this closing direction and the approach nearest the hint (orthogonalised against it)."""
    c = np.asarray(closing, float); c = c / np.linalg.norm(c)
    a = np.asarray(approach_hint, float); a = a - c * (a @ c); a = a / np.linalg.norm(a)
    return quaternion(np.c_[a, c, np.cross(a, c)])


def rot_z(q, deg):
    """q turned about the WORLD vertical by deg."""
    return S.quat_multiply(S.axis_angle_quaternion([0, 0, 1], math.radians(deg)), q)


def axes(q):
    R = rotation(q); return R[:, 0], R[:, 1], R[:, 2]


def wrist(tcp, q): return S.wrist_pose_for_tcp(tcp, q)


class Op:
    ok = True; reason = None; done = False
    def step(self, obs): raise NotImplementedError


class Move(Op):
    default_chunk = None
    """Move one or both wrists to absolute wrist poses (dict arm -> 7-vector). Finishes when reached or when the hand stops
    making progress for `patience` decisions (then ok=False, stuck=True)."""
    def __init__(self, targets, step=0.012, rot_step=6., gripper=None, tol=0.006, ang=4., patience=4, phase='approach', name='move',
                 primary=None, chunk=None, slow=None):
        self.primary = set(primary) if primary else None
        chunk = chunk if chunk is not None else Move.default_chunk
        self.chunk = None if chunk is None else max(int(chunk), int(math.ceil(0.005 / step)))
        self.t = {a: np.asarray(v, float) for a, v in targets.items()}; self.stepsz = step; self.rot = rot_step
        self.grip = gripper or {}; self.tol = tol; self.ang = ang; self.patience = patience; self.phase = phase; self.name = name
        self.best = {}; self.n = 0; self.stuck = False
        self.slow = slow; self.last = {}; self.slow_n = {}

    def step(self, obs):
        self.n += 1; arms = {}
        for a, t in self.t.items():
            pose = np.asarray(obs['state'][f'{a}_ee_pose'], float)
            d = float(np.linalg.norm(pose[:3] - t[:3])) + 0.03 * S.angle_between(pose[3:], t[3:])
            b = self.best.get(a)
            if b is None or d < b[0] - 0.002: self.best[a] = (d, 0)
            else: self.best[a] = (b[0], b[1] + 1)
            if self.slow:
                l_ = self.last.get(a); self.last[a] = (d, pose[:3].copy())
                if l_ is not None:
                    cap = self.stepsz * (self.chunk or 8)
                    mv = float(np.linalg.norm(pose[:3] - l_[1]))
                    self.slow_n[a] = self.slow_n.get(a, 0) + 1 if mv < self.slow * min(l_[0], cap) else 0
                    if self.slow_n[a] >= 2: self.best[a] = (self.best[a][0], max(self.best[a][1], self.patience))
            if _reached(pose, t, self.tol, self.ang) or self.best[a][1] >= self.patience:
                if not _reached(pose, t, self.tol, self.ang) and (self.primary is None or a in self.primary): self.stuck = True
                continue
            arms[a] = _move(a, pose, t, self.phase, gripper=self.grip.get(a), step_size=self.stepsz, rot_step=self.rot,
                            **({} if self.chunk is None else dict(steps=self.chunk)))
        if self.primary is not None and not (set(arms) & self.primary):
            arms = {}
        if not arms:
            self.done = True; self.ok = not self.stuck; self.reason = 'stuck' if self.stuck else None; return None
        if len(arms) == 1: return next(iter(arms.values()))
        other = [a for a in ('left', 'right') if a not in arms]
        for a in other: arms[a] = dict(skill='hold', arm=a, phase=self.phase, steps=1)
        return dict(skill='parallel', phase=self.phase, arms=arms)


class GripMove(Op):
    """One decision: `arm` closes/opens its gripper while the other arms move toward their wrist targets (a grip that
    otherwise left the other arm standing for 10+ steps)."""
    def __init__(self, arm, value, targets, steps=10, step=0.012, rot_step=6., phase='grasp'):
        self.arm = arm; self.v = float(value); self.t = {a: np.asarray(v, float) for a, v in targets.items()}; self.steps = steps
        self.stepsz = step; self.rot = rot_step; self.phase = phase; self.sent = False

    def step(self, obs):
        if self.sent: self.done = True; return None
        self.sent = True
        arms = {self.arm: dict(skill='gripper', arm=self.arm, phase=self.phase, gripper=self.v, steps=self.steps)}
        for a, t in self.t.items():
            pose = np.asarray(obs['state'][f'{a}_ee_pose'], float)
            arms[a] = _move(a, pose, t, self.phase, step_size=self.stepsz, rot_step=self.rot, steps=self.steps) \
                if not _reached(pose, t, 0.003, 2.) else dict(skill='hold', arm=a, phase=self.phase, steps=1)
        for a in ('left', 'right'):
            if a not in arms: arms[a] = dict(skill='hold', arm=a, phase=self.phase, steps=1)
        return dict(skill='parallel', phase=self.phase, arms=arms)


class Grip(Op):
    def __init__(self, arms, value, steps=8, phase='grasp'):
        self.arms = arms if isinstance(arms, (list, tuple)) else [arms]; self.v = float(value); self.steps = steps; self.phase = phase; self.sent = False

    def step(self, obs):
        if self.sent: self.done = True; return None
        self.sent = True
        ps = {a: dict(skill='gripper', arm=a, phase=self.phase, gripper=self.v, steps=self.steps) for a in self.arms}
        if len(ps) == 1: return next(iter(ps.values()))
        return dict(skill='parallel', phase=self.phase, arms=ps)


class Hold(Op):
    def __init__(self, steps=6, phase='wait'): self.left = steps; self.phase = phase

    def step(self, obs):
        if self.left <= 0: self.done = True; return None
        n = min(25, self.left); self.left -= n
        return dict(skill='hold', arm='left', phase=self.phase, steps=n)


class Call(Op):
    """fn(obs) -> list of ops (inserted next) or None; runs once, emits no action itself."""
    def __init__(self, fn, name='call'): self.fn = fn; self.name = name


class Script:
    def __init__(self, log): self.ops = []; self.log = log; self.cur = None

    def push(self, *ops): self.ops.extend(ops)

    def step(self, obs, step):
        for _ in range(50):
            if self.cur is None:
                if not self.ops: return None
                self.cur = self.ops.pop(0)
            op = self.cur
            if isinstance(op, Call):
                self.cur = None
                new = op.fn(obs)
                if new: self.ops[0:0] = list(new)
                continue
            p = op.step(obs)
            if p is not None: return p
            if not op.ok: self.log(step, op=getattr(op, 'name', type(op).__name__), ok=False, reason=op.reason)
            self.cur = None
        return dict(skill='hold', arm='left', phase='hold', steps=1)
