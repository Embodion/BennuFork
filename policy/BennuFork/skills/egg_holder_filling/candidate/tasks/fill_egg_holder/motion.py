"""Motion primitives copied from pack_objects_into_box/r5F_wall lean.py (DLS IK on current branch, capped joint steps)."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp

from agraph.vendor.robot_io import IKFailure



class OutOfActions(RuntimeError):
    """Remaining native actions fell to the homing reserve."""


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(v):
    return math.atan2(float(v[1]), float(v[0]))


def unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def down_frame(closing_yaw):
    """TCP rotation: x (approach) straight down, y (closing axis) at ``closing_yaw`` in the table plane."""
    y = np.array([math.cos(closing_yaw), math.sin(closing_yaw), 0.])
    x = np.array([0., 0., -1.])
    return np.column_stack((x, y, np.cross(x, y)))


def pose(xyz, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(xyz, float)
    return T


def tilted(R, base_xy, at_xy, deg):
    """Rotate hand frame R about the horizontal axis perpendicular to the base->target direction so the
    approach (x) axis leans OUTWARD (away from the arm base) by ``deg``: the wrist sits lower and closer."""
    if abs(deg) < 1e-6:
        return R
    r = np.asarray(at_xy, float) - np.asarray(base_xy, float)
    r = np.r_[r / max(np.linalg.norm(r), 1e-9), 0.]
    k = np.cross(r, [0., 0., 1.])
    for sgn in (1., -1.):
        Q = Rotation.from_rotvec(k * math.radians(deg) * sgn).as_matrix() @ R
        if Q[:, 0] @ r > 0:
            return Q
    return R


def _origin(node):
    T = np.eye(4)
    if node is not None:
        T[:3, 3] = np.fromstring(node.get('xyz', '0 0 0'), sep=' ')
        T[:3, :3] = Rotation.from_euler('xyz', np.fromstring(node.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return T


def _rot(axis, a):
    x, y, z = axis
    c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class ArmChain:
    """Serial chain base -> ee link of one arm from its URDF (the same tree RobotIO uses for FK), plus the gripper bias along the approach axis."""

    def __init__(self, io, arm):
        robot, tree = io.arms[arm], io._trees[arm]
        by_child = {j.find('child').get('link'): j for j in tree.findall('joint')}
        chain, link = [], robot.ee_link_name
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.find('parent').get('link')
        chain.reverse()
        names = list(robot.arm_joints_name)
        self.items, self.links = [], []
        lo, hi = np.full(len(names), -math.pi), np.full(len(names), math.pi)
        for j in chain:
            ax = j.find('axis')
            axis = np.fromstring(ax.get('xyz', '1 0 0'), sep=' ') if ax is not None else np.array([1., 0, 0])
            idx = names.index(j.get('name')) if j.get('name') in names else None
            if idx is not None:
                lim = j.find('limit')
                if lim is not None:
                    lo[idx], hi[idx] = float(lim.get('lower')), float(lim.get('upper'))
            moving = j.get('type') in ('revolute', 'continuous') and idx is not None
            self.items.append((_origin(j.find('origin')), unit(axis), idx if moving else None))
            self.links.append(j.find('child').get('link'))
        self.lo, self.hi = lo, hi
        self.base = io.base_transform(arm)
        self.bias = float(robot.gripper_bias)
        self.n = len(names)

    def fk(self, q, jac=False):
        T = self.base.copy()
        cols = []
        for O, axis, idx in self.items:
            T = T @ O
            if idx is not None:
                if jac:
                    cols.append((idx, T[:3, :3] @ axis, T[:3, 3].copy()))
                M = np.eye(4)
                M[:3, :3] = _rot(axis, float(q[idx]))
                T = T @ M
        T = T.copy()
        T[:3, 3] += T[:3, 0] * self.bias
        if not jac:
            return T
        J = np.zeros((6, self.n))
        for idx, z, p in cols:
            J[:3, idx] += np.cross(z, T[:3, 3] - p)
            J[3:, idx] += z
        return T, J

    def frames(self, q):
        """World frames of every chain link (child link of each joint) at joints q; no gripper bias."""
        T = self.base.copy()
        out = {}
        for (O, axis, idx), name in zip(self.items, self.links):
            T = T @ O
            if idx is not None:
                M = np.eye(4)
                M[:3, :3] = _rot(axis, float(q[idx]))
                T = T @ M
            out[name] = T
        return out

    def dls(self, T_goal, q0, iters=60, lam=.03, pos_tol=8e-4, rot_tol=6e-3):
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        for _ in range(iters):
            T, J = self.fk(q, jac=True)
            ep = T_goal[:3, 3] - T[:3, 3]
            er = Rotation.from_matrix(T_goal[:3, :3] @ T[:3, :3].T).as_rotvec()
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
                return q
            e = np.r_[ep, er]
            dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
            m = float(np.max(np.abs(dq)))
            if m > .25:
                dq *= .25 / m
            q = np.clip(q + dq, self.lo, self.hi)
        return None


def _pieces(T0, T1, piece, rot_piece):
    """Intermediate poses from T0 to T1 (excluding T0): position lerp + rotation slerp."""
    p0, p1 = T0[:3, 3], T1[:3, 3]
    rots = Rotation.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]]))
    ang = float((rots[0].inv() * rots[1]).magnitude())
    n = max(1, int(math.ceil(float(np.linalg.norm(p1 - p0)) / piece)), int(math.ceil(ang / rot_piece)))
    slerp = Slerp([0., 1.], rots)
    out = []
    for k in range(1, n + 1):
        t = k / n
        R = T1[:3, :3] if k == n else slerp([t]).as_matrix()[0]
        out.append(pose(p0 + (p1 - p0) * t, R))
    return out


class Mover:
    def __init__(self, io, log, params):
        self.io, self.log, self.p = io, log, dict(params)
        self.home_q = {a: io.joints(a).copy() for a in io.arms}
        self.reserve = int(self.p.get('home_reserve_actions', 70))
        self.ik_calls = 0
        self.dls_calls = 0
        self.chain = {}
        self.dls_ok = {}
        for a in io.arms:
            try:
                ch = ArmChain(io, a)
                err = float(np.linalg.norm(ch.fk(self.home_q[a])[:3, 3] - io.tcp(a)[:3, 3]))
                rerr = float(Rotation.from_matrix(ch.fk(self.home_q[a])[:3, :3] @ io.tcp(a)[:3, :3].T).magnitude())
                self.chain[a] = ch
                self.dls_ok[a] = err < 2e-3 and rerr < 1e-2
                log('arm_chain', arm=a, fk_err=round(err, 5), rot_err=round(rerr, 5), ok=self.dls_ok[a],
                    lo=ch.lo.round(2).tolist(), hi=ch.hi.round(2).tolist())
            except Exception as exc:
                self.dls_ok[a] = False
                log('arm_chain_error', arm=a, error=f'{type(exc).__name__}: {exc}')

    def remaining(self):
        return int(self.io.action_limit) - int(self.io.action_count)

    def _act(self, homing=False):
        if self.io.stopped:
            raise OutOfActions('native episode ended')
        if not homing and self.remaining() <= self.reserve:
            raise OutOfActions('reserve reached')
        if homing and self.remaining() <= 0:
            raise OutOfActions('no actions left')
        self.io.step()

    def hold(self, arm, grip, n, homing=False):
        self.io.g[arm] = grip
        for _ in range(int(n)):
            self._act(homing)

    def unwrap(self, arm, q, ref):
        """2*pi-equivalent of q nearest ref (joint by joint, inside the URDF limits)."""
        q = np.asarray(q, float).copy()
        ref = np.asarray(ref, float)
        ch = self.chain.get(arm)
        for i in range(len(q)):
            k = round((ref[i] - q[i]) / (2 * math.pi))
            if k:
                v = q[i] + 2 * math.pi * k
                lo, hi = (ch.lo[i], ch.hi[i]) if ch is not None else (-10., 10.)
                if lo <= v <= hi:
                    q[i] = v
        return q

    def joints_to(self, goals, grips=None, cap=None, tol=.02, settle=6, homing=False, stall=0.):
        """Move several arms together in joint space; goals {arm: q}. Commanded targets advance by at most
        ``cap`` rad per action (largest joint), then wait up to ``settle`` actions for the encoders.
        Goals are first unwrapped by 2*pi toward the current command (same pose, no full-turn sweeps)."""
        cap = float(cap or self.p.get('joint_cap', .12))
        for arm, grip in (grips or {}).items():
            self.io.g[arm] = grip
        cmd = {a: np.asarray(self.io.q[a], float).copy() for a in goals}
        goals = {a: self.unwrap(a, g, cmd[a]) for a, g in goals.items()}
        used = 0
        while True:
            done = True
            for a, goal in goals.items():
                d = np.asarray(goal, float) - cmd[a]
                m = float(np.max(np.abs(d)))
                if m > 1e-6:
                    done = False
                    cmd[a] = cmd[a] + d * min(1., cap / m)
                self.io.q[a] = cmd[a]
            if done:
                break
            self._act(homing)
            used += 1
        prev = None
        for k in range(int(settle)):
            if all(float(np.max(np.abs(self.io.joints(a) - np.asarray(g)))) < tol for a, g in goals.items()):
                break
            now = {a: np.asarray(self.io.joints(a), float).copy() for a in goals}
            if stall and prev is not None and k >= 2 and \
                    all(float(np.max(np.abs(now[a] - prev[a]))) < stall for a in goals):
                break
            prev = now
            self._act(homing)
            used += 1
        return used

    def smooth_to(self, arm, qs, cap, tol=.012, settle=6, stall=0., ramp=0):
        """md34: walk the commanded joints along the piecewise-linear path qs at <= cap rad per action (max
        joint), without rounding up / settling at every piece; same peak joint speed as joints_to.
        f1026j: ramp > 0 -> trapezoid speed (accelerate over ramp actions, decelerate to the end)."""
        cmd = np.asarray(self.io.q[arm], float).copy()
        path = [cmd] + [self.unwrap(arm, q, cmd) for q in qs]
        acc = cap / (ramp + 1.) if ramp else 0.
        if acc:
            rem = sum(float(np.max(np.abs(path[i + 1] - path[i]))) for i in range(len(path) - 1))

        def vmax(k, rem):
            return min(cap, acc * (k + 1), max(acc, math.sqrt(2. * acc * max(rem, 0.)))) if acc else cap
        used, seg = 0, 0
        budget = vmax(0, rem) if acc else cap
        while seg < len(path) - 1:
            d = path[seg + 1] - cmd
            m = float(np.max(np.abs(d)))
            if m <= budget:
                cmd, budget, seg = path[seg + 1].copy(), budget - m, seg + 1
                if seg < len(path) - 1:
                    continue
            else:
                cmd = cmd + d * (budget / m)
                budget = 0.
            self.io.q[arm] = cmd
            self._act()
            used += 1
            if acc and seg < len(path) - 1:
                rem = float(np.max(np.abs(path[seg + 1] - cmd))) + sum(
                    float(np.max(np.abs(path[i + 1] - path[i]))) for i in range(seg + 1, len(path) - 1))
            budget = vmax(used, rem) if acc else cap
        self.io.q[arm] = path[-1]
        used += self.joints_to({arm: path[-1]}, cap=cap, tol=tol, settle=settle, stall=stall)
        return used

    def ik(self, arm, T):
        self.ik_calls += 1
        return np.asarray(self.io.solve(arm, T)['joint_value'], float)

    def feasible(self, arm, T):
        try:
            self.ik(arm, T)
            return True
        except IKFailure:
            return False

    def solve_near(self, arm, T, seed, allow_native=True, max_jump=None):
        T = np.asarray(T, float)
        if self.dls_ok.get(arm):
            self.dls_calls += 1
            q = self.chain[arm].dls(T, seed)
            if q is not None:
                return q
        if not allow_native:
            return None
        try:
            q = self.unwrap(arm, self.ik(arm, T), seed)
        except IKFailure:
            return None
        if max_jump is not None and float(np.max(np.abs(q - np.asarray(seed, float)))) > max_jump:
            return None
        return q

    def chain_ik(self, arm, T_list, seed, piece=.05, rot_piece=.45, first_native=False):
        """Solve a sequence of poses as Cartesian pieces, each seeded by the previous solution (what ``line``
        executes). Returns list of (q_pieces per pose) or None at the first unreachable piece."""
        q = np.asarray(seed, float)
        T_prev = self.chain[arm].fk(q) if self.dls_ok.get(arm) else self.io.tcp(arm, q=q)
        out = []
        for i, T in enumerate(T_list):
            qs = []
            for Tp in _pieces(T_prev, np.asarray(T, float), piece, rot_piece):
                qn = self.solve_near(arm, Tp, q, allow_native=(first_native and i == 0) or not self.dls_ok.get(arm),
                                     max_jump=1.5)
                if qn is None:
                    return None
                qs.append(qn)
                q = qn
            out.append(qs)
            T_prev = np.asarray(T, float)
        return out

    def run_pieces(self, arm, qs, grip, cap=None, final_tol=.012, settle=6):
        """Execute precomputed joint pieces (from chain_ik) as capped joint steps."""
        self.io.g[arm] = grip
        used = 0
        for k, q in enumerate(qs):
            last = k == len(qs) - 1
            used += self.joints_to({arm: q}, cap=cap, tol=final_tol if last else .06, settle=settle if last else 1)
        return used

    def line(self, arm, T_goal, grip, piece=None, yaw_piece=None, cap=None, final_tol=.012, settle=6, stall=0., smooth=False,
             ramp=0):
        """Cartesian motion in pieces (<= ``piece`` m, <= ``yaw_piece`` rad), each solved on the current
        branch (DLS seeded at the commanded joints; native IK unwrapped by 2*pi as fallback) and executed as
        capped joint steps. A piece that would jump branches raises IKFailure instead of sweeping the arm."""
        piece = float(piece or self.p.get('cart_piece', .05))
        yaw_piece = float(yaw_piece or math.radians(self.p.get('yaw_piece_deg', 25)))
        cap = float(cap or self.p.get('joint_cap', .12))
        self.io.g[arm] = grip
        used = 0
        poses = _pieces(self.io.tcp(arm), np.asarray(T_goal, float), piece, yaw_piece)
        if smooth and len(poses) > 1:
            qs, seed = [], np.asarray(self.io.q[arm], float)
            for k, Tp in enumerate(poses, 1):
                q = self.solve_near(arm, Tp, seed, allow_native=True, max_jump=float(self.p.get('max_piece_jump', 1.2)))
                if q is None:
                    raise IKFailure(dict(reason='no_ik_on_branch', arm=arm, piece=k, pieces=len(poses),
                                         requested_tcp=np.round(Tp, 4).tolist()))
                qs.append(q)
                seed = np.asarray(q, float)
            return self.smooth_to(arm, qs, cap, tol=final_tol, settle=settle, stall=stall, ramp=ramp)
        for k, Tp in enumerate(poses, 1):
            seed = np.asarray(self.io.q[arm], float)
            q = self.solve_near(arm, Tp, seed, allow_native=True, max_jump=float(self.p.get('max_piece_jump', 1.2)))
            if q is None:
                raise IKFailure(dict(reason='no_ik_on_branch', arm=arm, piece=k, pieces=len(poses),
                                     requested_tcp=np.round(Tp, 4).tolist()))
            used += self.joints_to({arm: q}, cap=cap, tol=final_tol if k == len(poses) else .06,
                                   settle=settle if k == len(poses) else 1, stall=stall if k == len(poses) else 0.)
        return used

    def home(self):
        return self.joints_to(self.home_q, grips={a: 1 for a in self.home_q}, cap=.15, tol=.02, settle=10,
                              homing=True)


