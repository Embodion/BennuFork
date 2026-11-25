"""charger_f7b: forward kinematics of the ARX X5 arm (joint origins/axes copied from the robot's URDF, a robot description, not a task asset) and a small damped least-squares IK, used only to predict the wrist-roll joint (joint6, limit +-3.14) a hand pose needs."""
import numpy as np

BASE = dict(left=np.array([-0.3, -0.45, 0.765]), right=np.array([0.3, -0.45, 0.765]))
_FLIP = np.diag([1., -1., -1.])
_J = [(np.array([0., 0., 0.0605]), np.eye(3), np.array([0., 0., 1.])),
      (np.array([0.02, 0., 0.04]), np.eye(3), np.array([0., 1., 0.])),
      (np.array([-0.264, 0., 0.]), _FLIP, np.array([0., 1., 0.])),
      (np.array([0.245, 0., -0.056]), np.eye(3), np.array([0., 1., 0.])),
      (np.array([0.06775, 0.0005, -0.0865]), np.eye(3), np.array([0., 0., 1.])),
      (np.array([0.02895, 0., 0.0865]), _FLIP, np.array([1., 0., 0.]))]


def _rot(a, t):
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


_R0 = _rot(np.array([0., 0., 1.]), np.pi / 2)


def fk(arm, q):
    R = _R0; p = BASE[arm].copy()
    for (xyz, Ro, ax), qi in zip(_J, q):
        p = p + R @ xyz; R = R @ Ro @ _rot(ax, qi)
    return p, R


def _err(arm, q, p, R):
    pq, Rq = fk(arm, q)
    E = Rq.T @ R; w = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    return np.r_[p - pq, Rq @ w]


def ik(arm, p, R, q0, iters=200):
    """Damped least squares from q0 (unbounded joints). Returns (q, pos err, rot err) of the best result."""
    q = np.asarray(q0, float).copy()
    for _ in range(iters):
        e = _err(arm, q, p, R)
        if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-4: break
        Jm = np.zeros((6, 6)); h = 1e-6
        for i in range(6):
            dq = q.copy(); dq[i] += h; Jm[:, i] = -(_err(arm, dq, p, R) - e) / h
        q = q + np.linalg.solve(Jm.T @ Jm + 1e-4 * np.eye(6), Jm.T @ e)
    e = _err(arm, q, p, R)
    return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))


def ik_joint6(arm, wrist_xyz, R, q_now):
    """joint6 of the IK solution reached from the current joints (None if it did not converge)."""
    q, ep, er = ik(arm, np.asarray(wrist_xyz, float), np.asarray(R, float), q_now)
    return float(q[5]) if ep < 1e-3 and er < 1e-2 else None


def ik_joint6_path(arm, q_now, R_goal, wrist_goal, n=12):
    """joint6 at the goal, followed CONTINUOUSLY from the current joints along a straight/slerp path (the controller moves
    in small steps, so it stays on the branch it starts in; a goal past the joint6 limit on that branch is where it stalls)."""
    from pg_agent.controller import slerp
    from pg_agent.rigid import quaternion, rotation
    q = np.asarray(q_now, float).copy(); p0, R0 = fk(arm, q); qa, qb = quaternion(R0), quaternion(R_goal)
    for f in np.linspace(0., 1., n + 1)[1:]:
        q, ep, er = ik(arm, p0 + (np.asarray(wrist_goal, float) - p0) * f, rotation(slerp(qa, qb, f)), q, iters=60)
        if ep > 1e-3 or er > 1e-2: return None
    return float(q[5])
