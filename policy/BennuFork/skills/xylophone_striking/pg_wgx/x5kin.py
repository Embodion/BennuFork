"""Joint-space kinematics of the ARX X5 arm (public robot description, embedded as constants - no file is read at run time)."""
import math
import numpy as np
from pg_agent import robot as S
from pg_agent.rigid import rotation

_CHAIN = [((0., 0., 0.0605), 0., 2),
          ((0.02, 0., 0.04), 0., 1),
          ((-0.264, 0., 0.), math.pi, 1),
          ((0.245, 0., -0.056), 0., 1),
          ((0.06775, 0.0005, -0.0865), 0., 2),
          ((0.02895, 0., 0.0865), -math.pi, 0)]
J6_LIM = 3.14
J3_STRAIGHT = 2.92
J24_MAX = 0.5153
_BASE_R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def _rot(axis, a):
    """(N,3,3) rotations about local axis 0/1/2 by angles a (N,)."""
    c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    if axis == 0: m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == 1: m = [[c, z, s], [z, o, z], [-s, z, c]]
    else: m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array(m), [0, 1], [-2, -1])


_ROLL = {0.: np.eye(3), math.pi: np.diag([1., -1., -1.]), -math.pi: np.diag([1., -1., -1.])}


def fk(arm, Q, upto=6):
    """World position (N,3) and rotation (N,3,3) of link `upto` (6 = link6 = ee_pose frame) for joints Q (N,6)."""
    Q = np.atleast_2d(np.asarray(Q, float)); n = len(Q)
    p = np.tile(np.asarray(S.BASE[arm], float), (n, 1)); R = np.tile(_BASE_R, (n, 1, 1))
    for j, (xyz, roll, ax) in enumerate(_CHAIN[:upto]):
        p = p + R @ np.array(xyz); R = R @ _ROLL[roll] @ _rot(ax, Q[:, j])
    return p, R


def elbow_reach(arm, Q):
    """Joint-2 -> joint-4 distance (N,): how far the shoulder-elbow-forearm chain is stretched (max J24_MAX)."""
    return np.linalg.norm(fk(arm, Q, 4)[0] - fk(arm, Q, 2)[0], axis=1)


def _err(arm, Q, P_t, R_t, w_rot):
    p, R = fk(arm, Q)
    dR = R_t @ np.swapaxes(R, 1, 2)
    ang = np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) * 0.5
    return np.concatenate([P_t - p, w_rot * ang], 1)


def _fk_jac(arm, Q, w_rot):
    """link6 pose and the (N,6,6) Jacobian [d position; w_rot * d rotation] of revolute joints (axis x (p_end - p_joint))."""
    n = len(Q); p = np.tile(np.asarray(S.BASE[arm], float), (n, 1)); R = np.tile(_BASE_R, (n, 1, 1))
    ps, zs = [], []
    for j, (xyz, roll, ax) in enumerate(_CHAIN):
        p = p + R @ np.array(xyz); R = R @ _ROLL[roll]
        ps.append(p); zs.append(R[:, :, ax])
        R = R @ _rot(ax, Q[:, j])
    J = np.empty((n, 6, 6))
    for j in range(6):
        J[:, :3, j] = np.cross(zs[j], p - ps[j]); J[:, 3:, j] = w_rot * zs[j]
    return p, R, J


def ik(arm, P_t, R_t, Q0, iters=40, w_rot=0.3):
    """Joints reaching link6 poses (P_t (N,3), R_t (N,3,3)), each started from its row of Q0 (N,6).
    Returns (Q, position error m (N,), rotation error rad (N,))."""
    P_t = np.atleast_2d(np.asarray(P_t, float)); R_t = np.asarray(R_t, float).reshape(-1, 3, 3)
    Q = np.array(np.atleast_2d(Q0), float); I = np.eye(6)
    for _ in range(iters):
        p, R, J = _fk_jac(arm, Q, w_rot)
        dR = R_t @ np.swapaxes(R, 1, 2)
        ang = np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) * 0.5
        e = np.concatenate([P_t - p, w_rot * ang], 1)
        if float(np.abs(e).max()) < 1e-5: break
        lam = 1e-4 + 0.02 * np.linalg.norm(e, axis=1)
        Jt = np.swapaxes(J, 1, 2)
        step = np.linalg.solve(Jt @ J + lam[:, None, None] * I, (Jt @ e[..., None]))[..., 0]
        nrm = np.linalg.norm(step, axis=1, keepdims=True)
        Q = Q + step * np.minimum(1., 0.3 / np.maximum(nrm, 1e-12))
        Q[:, 5] = np.clip(Q[:, 5], -J6_LIM, J6_LIM)
    e = _err(arm, Q, P_t, R_t, w_rot)
    return Q, np.linalg.norm(e[:, :3], axis=1), np.linalg.norm(e[:, 3:], axis=1) / w_rot


def ik_pose(arm, ee_pose, q0, **kw):
    """ik() for one 7-vector wrist pose (xyz + quaternion), as sent to the simulator."""
    ee_pose = np.asarray(ee_pose, float)
    Q, pe, re_ = ik(arm, ee_pose[None, :3], rotation(ee_pose[3:])[None], np.asarray(q0, float)[None], **kw)
    return Q[0], float(pe[0]), float(re_[0])


def ik_natural(arm, p_t, R_t):
    b = np.asarray(S.BASE[arm], float); j1 = math.atan2(-(p_t[0] - b[0]), p_t[1] - b[1])
    seeds = np.array([[j1, a2, a3, -1.2, 0., a6] for a2 in (1.0, 1.8) for a3 in (0.8, 1.6) for a6 in (-2.5, -1., 0.5, 2.)])
    n = len(seeds)
    Q, pe, re_ = ik(arm, np.tile(p_t, (n, 1)), np.tile(R_t, (n, 1, 1)), seeds, iters=60)
    ok = (pe < 1e-3) & (re_ < 0.01) & (Q[:, 3] < 0)
    cost = np.abs(Q[:, 4]) + np.where(ok, 0., 10.)
    i = int(np.argmin(cost)); return Q[i], float(pe[i]), float(re_[i])
