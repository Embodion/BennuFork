"""Quaternion / rigid-body helpers (pure numpy).

Pose convention: ``[x, y, z, qw, qx, qy, qz]`` in the frame the observation
reports ``state["{arm}_ee_pose"]`` in, which is also the frame the ee action
expects.  Nothing here encodes robot, camera or asset geometry.
"""

import math

import numpy as np


def q_norm(q):
    q = np.asarray(q, float)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def q_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def q_axis_angle(axis, ang_rad):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[math.cos(ang_rad / 2)], math.sin(ang_rad / 2) * axis])


def q_to_mat(q):
    w, x, y, z = q_norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_q(m):
    m = np.asarray(m, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = q_norm(q)
    return q if q[0] >= 0 else -q


def q_angle_deg(a, b):
    d = abs(float(np.dot(q_norm(a), q_norm(b))))
    return math.degrees(2 * math.acos(min(1.0, d)))


def q_slerp(a, b, t):
    a = q_norm(a)
    b = q_norm(b)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        return q_norm(a + t * (b - a))
    th = math.acos(d)
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def down_quat(home_q, pitch_deg=90.0):
    """Pitch ``home_q`` so its approach (+x) axis points ``pitch_deg`` below horizontal.

    The rotation axis is horizontal and perpendicular to the home approach axis,
    so the finger closing axis keeps its horizontal direction.
    """
    x = q_to_mat(home_q)[:, 0]
    xh = np.array([x[0], x[1], 0.0])
    if np.linalg.norm(xh) < 1e-6:
        return q_norm(home_q)
    xh /= np.linalg.norm(xh)
    axis = np.cross(xh, [0.0, 0.0, -1.0])
    home_pitch = math.degrees(math.asin(max(-1.0, min(1.0, -x[2]))))
    return q_norm(q_mul(q_axis_angle(axis, math.radians(pitch_deg - home_pitch)), home_q))


def yawed(q, yaw_deg):
    """Rotate orientation ``q`` about the world vertical by ``yaw_deg``."""
    return q_norm(q_mul(q_axis_angle([0.0, 0.0, 1.0], math.radians(yaw_deg)), q))


def finger_axis_deg(q):
    """World-xy direction (deg) of the ee y axis -- the finger closing axis of a parallel gripper."""
    y = q_to_mat(q)[:, 1]
    return math.degrees(math.atan2(y[1], y[0]))


def best_yaw_for(q_down, target_axis_deg, period=90.0, limit=None):
    """Smallest yaw that aligns the finger axis with ``target_axis_deg`` modulo ``period``."""
    cur = finger_axis_deg(q_down)
    d = (target_axis_deg - cur) % period
    if d > period / 2:
        d -= period
    if limit is not None:
        d = float(np.clip(d, -limit, limit))
    return d
