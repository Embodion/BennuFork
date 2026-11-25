import numpy as np

from pg_agent import robot as S

CHAIN = [((0., 0., 0.0605), (0., 0., 0.), (0., 0., 1.)),
         ((0.02, 0., 0.04), (0., 0., 0.), (0., 1., 0.)),
         ((-0.264, 0., 0.), (3.1416, 0., 0.), (0., 1., 0.)),
         ((0.245, 0., -0.056), (0., 0., 0.), (0., 1., 0.)),
         ((0.06775, 0.0005, -0.0865), (0., 0., 0.), (0., 0., 1.)),
         ((0.02895, 0., 0.0865), (-3.1416, 0., 0.), (1., 0., 0.))]


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axang(a, t):
    a = np.asarray(a, float); k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


_FIXED = [(_rpy(*r), np.asarray(xyz, float), np.asarray(ax, float)) for xyz, r, ax in CHAIN]
_MOUNT = _rpy(0., 0., np.pi / 2)


def fk(arm, q):
    """World pose of link6 as (position, rotation matrix)."""
    R = _MOUNT.copy(); p = np.asarray(S.BASE[arm], float).copy()
    for (Rf, t, ax), qi in zip(_FIXED, q):
        p = p + R @ t; R = R @ Rf @ _axang(ax, qi)
    return p, R


def _quat(R):
    t = np.trace(R)
    if t > 0:
        s = 2. * np.sqrt(t + 1.); q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = 2. * np.sqrt(1. + R[i, i] - R[j, j] - R[k, k]); q = [0.] * 4
        q[0] = (R[k, j] - R[j, k]) / s; q[i + 1] = 0.25 * s; q[j + 1] = (R[j, i] + R[i, j]) / s; q[k + 1] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q); return q / np.linalg.norm(q)


def pose(arm, q):
    p, R = fk(arm, q); return np.r_[p, _quat(R)]


def ik(arm, target, q0, iters=200, tol=1e-4):
    """Damped least squares from q0 (stays on q0's branch). target = wrist pose [x y z qw qx qy qz]. Returns (q, ok)."""
    q = np.asarray(q0, float).copy(); pt = np.asarray(target[:3], float); Rt = S.rotation(np.asarray(target[3:], float))
    for _ in range(iters):
        p, R = fk(arm, q)
        dR = Rt @ R.T; w = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        e = np.r_[pt - p, w]
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 1e-3: return q, True
        Jm = np.zeros((6, 6)); h = 1e-6
        for k in range(6):
            dq = q.copy(); dq[k] += h; p2, R2 = fk(arm, dq)
            d2 = R2 @ R.T; Jm[:3, k] = (p2 - p) / h
            Jm[3:, k] = 0.5 * np.array([d2[2, 1] - d2[1, 2], d2[0, 2] - d2[2, 0], d2[1, 0] - d2[0, 1]]) / h
        lam = 0.02
        q = q + Jm.T @ np.linalg.solve(Jm @ Jm.T + lam ** 2 * np.eye(6), e)
    p, R = fk(arm, q)
    return q, bool(np.linalg.norm(pt - p) < 3e-3)


def joint_path(arm, q0, target, step=0.03, jstep=0.15):
    """Wrist poses along a straight joint-space line from q0 to IK(target) (one branch, no Cartesian IK in between).
    Returns None if IK fails."""
    q1, ok = ik(arm, target, q0)
    if not ok: return None
    n = max(2, int(np.ceil(max(np.linalg.norm(pose(arm, q0)[:3] - target[:3]) / step, np.max(np.abs(q1 - q0)) / jstep))))
    return [pose(arm, q0 + (q1 - q0) * (k / n)) for k in range(1, n + 1)]
