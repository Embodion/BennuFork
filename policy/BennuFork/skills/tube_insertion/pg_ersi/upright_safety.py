"""Planner self-collision model and the held-tube uprighting planner."""
import os

import numpy as np

from .arm_kinematics import BASE, CHAIN, chain_points, _T, _rot

FINGER_LINKS = ('link7', 'link8')
BASE_XY = {'left': np.array([-.3, -.45]), 'right': np.array([.3, -.45])}
TCP_LOCAL = np.array([.145, 0., 0.])
SPHERE_FLOOR_M = .010
STAGING_OUT_M = (0., .02, .04, .06, .08)
STAGING_UP_M = (0., .02, .04, .06, .08)

_CONFIG = None
_JOINTS = None


def _config():
    global _CONFIG
    if _CONFIG is None:
        from .robot_constants import SPHERES, IGNORE, BUFFER
        _CONFIG = dict(spheres=SPHERES, ignore=IGNORE, buffer=BUFFER)
    return _CONFIG


def _joints():
    global _JOINTS
    if _JOINTS is None:
        from .robot_constants import JOINTS
        _JOINTS = JOINTS
    return _JOINTS


_JOINT_ORDER = ('joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6')


def _link_pose(arm, q, link, grip=0.):
    """World pose of `link` at joint configuration q (fixed joints walked back to the base)."""
    joints = _joints()
    chain = []
    node = link
    while node in joints:
        chain.append(node)
        node = joints[node]['parent']
    M = _T(BASE[arm], (0, 0, np.pi / 2))
    for node in reversed(chain):
        j = joints[node]
        M = M @ _T(j['xyz'], j['rpy'])
        if j['type'] == 'revolute' and j['name'] in _JOINT_ORDER:
            M = M @ _T((0, 0, 0), R=_rot(j['axis'], np.asarray(q, float)[_JOINT_ORDER.index(j['name'])]))
        elif j['type'] == 'prismatic' and j['axis'] is not None:
            M = M @ _T(np.array(j['axis']) * grip, (0, 0, 0))
    return M


def _world_spheres(arm, q, grip=0.):
    cfg = _config()
    world = {}
    for link, spheres in cfg['spheres'].items():
        if link in FINGER_LINKS:
            continue
        M = _link_pose(arm, q, link, grip)
        radius = cfg['buffer'].get(link, 0.)
        world[link] = [(M[:3, :3] @ np.array(s['center'], float) + M[:3, 3], float(s['radius']) + float(radius))
                       for s in spheres]
    return world


def _pairs():
    cfg = _config()
    links = [l for l in cfg['spheres'] if l not in FINGER_LINKS]
    return tuple((a, b) for i, a in enumerate(links) for b in links[i + 1:]
                 if b not in (cfg['ignore'].get(a) or ()) and a not in (cfg['ignore'].get(b) or ()))


def self_collision_margin(arm, q, grip=0.):
    """Smallest signed gap (m) between the two closest non-ignored link spheres."""
    world = _world_spheres(arm, q, grip)
    best = (9., None)
    for a, b in _pairs():
        for c1, r1 in world[a]:
            for c2, r2 in world[b]:
                gap = float(np.linalg.norm(c1 - c2) - r1 - r2)
                if gap < best[0]:
                    best = (gap, (a, b))
    return best


def quat_matrix(quat):
    w, x, y, z = np.asarray(quat, float)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_of(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, .25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, .25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, .25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def solve_ik(arm, q0, pose, iters=100, lam=.05, tol_pos=2e-4, tol_ang=2e-3):
    """Continuation (damped least squares) IK from q0 toward a wrist pose [x,y,z,qw,qx,qy,qz]."""
    target = np.eye(4)
    target[:3, :3] = quat_matrix(pose[3:])
    target[:3, 3] = np.asarray(pose[:3], float)
    q = np.asarray(q0, float)[:6].copy()
    for _ in range(iters):
        _, M = chain_points(arm, q)
        dp = target[:3, 3] - M[:3, 3]
        err = target[:3, :3] @ M[:3, :3].T
        angle = np.arccos(np.clip((np.trace(err) - 1) / 2, -1, 1))
        if np.linalg.norm(dp) < tol_pos and angle < tol_ang:
            return q, True
        w = (np.zeros(3) if angle < 1e-9 else angle / (2 * np.sin(angle)) *
             np.array([err[2, 1] - err[1, 2], err[0, 2] - err[2, 0], err[1, 0] - err[0, 1]]))
        J = np.zeros((6, 6))
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = 1e-6
            _, M2 = chain_points(arm, q + dq)
            J[:3, i] = (M2[:3, 3] - M[:3, 3]) / 1e-6
            dR = M2[:3, :3] @ M[:3, :3].T
            a = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
            J[3:, i] = (0 if a < 1e-12 else a / (2 * np.sin(a))) * np.array(
                [dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 1e-6
        q = q + np.linalg.solve(J.T @ J + lam ** 2 * np.eye(6), J.T @ np.r_[dp, w])
    return q, False


def _slerp(R0, R1, t):
    rel = R1 @ R0.T
    angle = float(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1)))
    if angle < 1e-9:
        return R0
    n = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
    n = n / np.linalg.norm(n)
    return _rot(n, angle * t) @ R0


def swing_margin(arm, q, centre, rot, axis, outward=0., up=0., samples=8, goal=None):
    """Worst self-collision margin along the swing that uprights a held tube.

    Pure rotation about cross(axis, z) from `rot` to a vertical tube, with the
    grasp centre carried `outward` away from the arm base and raised `up`; every
    sample is reached by continuation IK from the previous one, the way the
    executor walks the target. Carrying the still-horizontal tube outward keeps
    the elbow away from the trunk as the tube comes up; carrying it inward folds
    link3 onto link5 and is what the failures do.
    """
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    tilt = float(np.arccos(np.clip(np.dot(axis, [0., 0., 1.]), -1, 1)))
    if goal is None and tilt < 1e-3:
        return 9., None, True
    if goal is not None:
        cross = None
    else:
        cross = np.cross(axis, [0., 0., 1.])
        cross = cross / np.linalg.norm(cross)
    centre = np.asarray(centre, float).copy()
    if outward or up:
        radial = centre[:2] - np.asarray(BASE[arm], float)[:2]
        norm = np.linalg.norm(radial)
        if norm > 1e-9:
            centre[:2] += radial / norm * outward
        centre[2] += up
    worst = 9.
    who = None
    q = np.asarray(q, float)[:6].copy()
    for t in np.linspace(0, 1, samples + 1)[1:]:
        Rt = _slerp(np.asarray(rot, float), np.asarray(goal, float), t) if goal is not None else _rot(cross, tilt * t) @ np.asarray(rot, float)
        q, ok = solve_ik(arm, q, np.r_[centre - Rt @ TCP_LOCAL, quat_of(Rt)])
        if not ok:
            return -9., ('unreachable',), False
        margin, pair = self_collision_margin(arm, q)
        if margin < worst:
            worst = margin
            who = pair
    return worst, who, True


def plan_upright_staging(arm, q, centre, rot, axis, floor=SPHERE_FLOOR_M,
                         outward=STAGING_OUT_M, up=STAGING_UP_M, goal=None):
    """Smallest (outward, up) carriage of the grasp centre whose uprighting swing is clear.

    Returns (outward_m, up_m, worst_margin, pair, feasible). Ties prefer the
    smaller total carriage, and nothing moves when the direct swing is already
    clear, so the archived successes keep their behaviour to the millimetre.
    """
    direct, pair, reachable = swing_margin(arm, q, centre, rot, axis, 0., 0., goal=goal)
    if reachable and direct >= floor:
        return 0., 0., direct, pair, True
    best = None
    for dn in outward:
        for dz in up:
            if dn == 0. and dz == 0.:
                continue
            margin, who, ok = swing_margin(arm, q, centre, rot, axis, dn, dz, goal=goal)
            if not ok:
                continue
            if best is None or (margin, dn + dz) > (best[2], best[0] + best[1]):
                best = (dn, dz, margin, who, margin >= floor)
            if margin >= floor:
                return dn, dz, margin, who, True
    if best is None:
        return 0., 0., direct, pair, False
    return best[0], best[1], best[2], best[3], best[4]
