import math
import numpy as np
from .controller import quat, vector
from .rigid import rotation, quaternion, TCP_OFFSET

TABLE_Z = 0.765
GRIPPER_OPEN = 0.088
BASE = dict(left=np.array([-0.3, -0.45, 0.765]), right=np.array([0.3, -0.45, 0.765]))
SHOULDER = {k: v + np.array([0., 0.02, 0.1005]) for k, v in BASE.items()}
REACH_WRIST = 0.56

def axis_angle_quaternion(axis, angle):
    axis = vector(axis, 3); n = np.linalg.norm(axis)
    if n < 1e-9: raise ValueError('Zero rotation axis')
    axis = axis / n; s = math.sin(angle / 2)
    return np.array([math.cos(angle / 2), *(axis * s)])

def quat_multiply(a, b):
    w1, x1, y1, z1 = quat(a); w2, x2, y2, z2 = quat(b)
    return quat([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])

def grasp_quaternion(psi_deg, theta_deg, roll_deg=0.):
    """Gripper orientation. theta: approach pitch, 0 = horizontal toward +Y (away from the robots), 90 = straight down.
    psi: yaw of the whole frame about world Z. roll: rotation about the approach axis (0: fingers close along
    world X when psi=0)."""
    q = quat_multiply(axis_angle_quaternion([0, 0, 1], math.radians(90 + psi_deg)), axis_angle_quaternion([0, 1, 0], math.radians(theta_deg)))
    if abs(roll_deg) > 1e-9: q = quat_multiply(q, axis_angle_quaternion([1, 0, 0], math.radians(roll_deg)))
    return q

def rotation_vector(q):
    """Rotate vector (axis*angle, radians) of a quaternion."""
    q = np.asarray(q, float); q = q / np.linalg.norm(q)
    if q[0] < 0: q = -q
    s = np.sqrt(max(0., 1. - q[0] ** 2))
    if s < 1e-9: return np.zeros(3)
    return (2. * np.arccos(np.clip(q[0], -1., 1.))) * q[1:] / s


def signed_tilt(q, axis):
    """Signed rotation of q about a world axis (radians)."""
    a = np.asarray(axis, float); return float(rotation_vector(q) @ (a / np.linalg.norm(a)))


def rotate_about_world(q, axis, angle):
    """Pre-multiply q by a rotation of `angle` rad about a world axis."""
    return quat_multiply(axis_angle_quaternion(axis, angle), q)


def approach_axis(q): return rotation(q)[:, 0]
def closing_axis(q): return rotation(q)[:, 1]
def tcp_position(ee_pose):
    pose = vector(ee_pose, 7); return pose[:3] + rotation(pose[3:]) @ TCP_OFFSET
def wrist_from_tcp(tcp, q): return np.asarray(tcp, float) - rotation(q) @ TCP_OFFSET
def wrist_pose_for_tcp(tcp, q): return np.r_[wrist_from_tcp(tcp, q), quat(q)]

def wrist_reach(arm, wrist_xyz):
    return float(np.linalg.norm(np.asarray(wrist_xyz, float) - SHOULDER[arm]))

def angle_between(q0, q1):
    return float(2 * math.acos(min(1., abs(float(np.dot(quat(q0), quat(q1)))))))

def obb_world(position, q, bbox):
    bb = np.asarray(bbox, float).reshape(-1, 3); lo = bb.min(0); hi = bb.max(0)
    r = rotation(q); centre = np.asarray(position, float) + r @ ((lo + hi) / 2)
    return centre, r, (hi - lo) / 2

def world_extent(axes, half):
    return np.abs(axes) @ np.asarray(half, float)

def yaw_of_axis(q, local_axis):
    """Yaw (deg) of a local axis projected on the world XY plane."""
    a = rotation(q) @ np.asarray(local_axis, float)
    return math.degrees(math.atan2(a[1], a[0]))

def axis_angle_to(q, local_axis, world_axis):
    a = rotation(q) @ np.asarray(local_axis, float); b = np.asarray(world_axis, float)
    c = float(np.dot(a, b) / max(1e-9, np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1., min(1., c))))
