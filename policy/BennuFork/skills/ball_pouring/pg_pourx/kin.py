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


J6_LIMIT = 3.14


def _ik_loose(arm, target, q0, iters, pos_tol=0.01, ang_tol=3.):
    q, ok = ik(arm, target, q0, iters=iters)
    if ok: return q, True
    p = pose(arm, q); t = np.asarray(target, float)
    ang = np.degrees(2 * np.arccos(min(1., abs(float(np.dot(p[3:], t[3:]))))))
    return q, bool(np.linalg.norm(p[:3] - t[:3]) < pos_tol and ang < ang_tol)


def to_joint_actions(actions, state, jump=0.25, dev=0.03, mode=1):
    """pourx joint_ik switch: replace each step's ee-pose target by joint positions solved with damped least squares seeded from the previous step (one IK branch, no flips)."""
    q = {a: np.asarray(state[f'{a}_arm_joint_state'], float) for a in ('left', 'right')}
    sols = {a: [] for a in ('left', 'right')}; info = dict(mode='joint', interp=[])
    solve = ik if mode < 2 else _ik_loose
    if mode >= 2: jump = 0.5
    def hold_all(reason):
        out = []
        for act in actions:
            new = {}
            for a in ('left', 'right'): new[f'{a}_arm_joint_state'] = q[a].astype(np.float32); new[f'{a}_ee_joint_state'] = act[f'{a}_ee_joint_state']
            out.append(new)
        return out, dict(mode='hold', reason=reason)
    for a in ('left', 'right'):
        qa = q[a].copy(); flip = False
        for act in actions:
            qn, ok = solve(a, np.asarray(act[f'{a}_ee_pose'], float), qa, iters=60)
            if not ok or np.max(np.abs(qn - qa)) > jump: flip = True; break
            sols[a].append(qn); qa = qn
        if flip:
            q1, ok = solve(a, np.asarray(actions[-1][f'{a}_ee_pose'], float), qa, iters=300)
            if not ok or abs(q1[5]) > J6_LIMIT:
                return hold_all(f'{a} ik miss') if mode >= 2 else (actions, dict(mode='ee', reason=f'{a} ik miss'))
            q0 = q[a]; n = len(actions); lin = []
            for k in range(1, n + 1):
                qk = q0 + (q1 - q0) * (k / n); p = pose(a, qk)
                tgt = np.asarray(actions[k - 1][f'{a}_ee_pose'], float)
                tcp = p[:3] + S.rotation(p[3:]) @ np.array([0.145, 0., 0.]); tt = tgt[:3] + S.rotation(tgt[3:]) @ np.array([0.145, 0., 0.])
                if np.linalg.norm(tcp - tt) > dev:
                    if mode >= 2 and np.linalg.norm(tcp - tt) < 2.5 * dev: pass
                    elif mode >= 2: return hold_all(f'{a} interp off path {np.linalg.norm(tcp - tt):.3f}')
                    else: return actions, dict(mode='ee', reason=f'{a} interp off path {np.linalg.norm(tcp - tt):.3f}')
                lin.append(qk)
            sols[a] = lin; info['interp'].append(a)
        elif any(abs(x[5]) > J6_LIMIT for x in sols[a]): return hold_all(f'{a} j6 limit') if mode >= 2 else (actions, dict(mode='ee', reason=f'{a} j6 limit'))
    out = []
    for i, act in enumerate(actions):
        new = {}
        for a in ('left', 'right'):
            new[f'{a}_arm_joint_state'] = sols[a][i].astype(np.float32); new[f'{a}_ee_joint_state'] = act[f'{a}_ee_joint_state']
        out.append(new)
    return out, info
