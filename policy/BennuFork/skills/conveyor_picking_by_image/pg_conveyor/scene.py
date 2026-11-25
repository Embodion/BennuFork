"""Public scene/robot geometry for pick_from_conveyor_by_image."""
import math
import numpy as np
from .controller import quat, vector
from .rigid import rotation, quaternion, TCP_OFFSET

BELT_Z = 0.762
BELT_V = 0.004
BELT_DIR = np.array([1., 0., 0.])
LANE_Y = (-0.08, 0.16)
GRIPPER_OPEN = 0.088
BASKET_APEX_LOCAL = 0.109
BASKET_BAR_LOCAL = 0.100
BASKET_RIM_LOCAL = 0.036
BASKET_HALF = np.array([0.12, 0.18])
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
    """Gripper orientation. theta: approach pitch, 0 = horizontal toward +Y (robot side), 90 = straight down.
    psi: yaw of the whole frame about world Z. roll: rotation about the approach axis (0: fingers close along
    world X when psi=0; 90: fingers close along the axis perpendicular to both the approach and world X)."""
    q = quat_multiply(axis_angle_quaternion([0, 0, 1], math.radians(90 + psi_deg)), axis_angle_quaternion([0, 1, 0], math.radians(theta_deg)))
    if abs(roll_deg) > 1e-9: q = quat_multiply(q, axis_angle_quaternion([1, 0, 0], math.radians(roll_deg)))
    return q

def approach_axis(q): return rotation(q)[:, 0]
def closing_axis(q): return rotation(q)[:, 1]
def tcp_position(ee_pose):
    pose = vector(ee_pose, 7); return pose[:3] + rotation(pose[3:]) @ TCP_OFFSET
def wrist_from_tcp(tcp, q): return np.asarray(tcp, float) - rotation(q) @ TCP_OFFSET
def wrist_pose_for_tcp(tcp, q): return np.r_[wrist_from_tcp(tcp, q), quat(q)]

def wrist_reach(arm, wrist_xyz):
    """Distance shoulder->wrist; feasibility proxy (<= REACH_WRIST)."""
    return float(np.linalg.norm(np.asarray(wrist_xyz, float) - SHOULDER[arm]))

def angle_between(q0, q1):
    return float(2 * math.acos(min(1., abs(float(np.dot(quat(q0), quat(q1)))))))

def obb_world(position, q, bbox):
    """Oriented box of an object: world centre, unit axes (columns) and half extents from its local bbox vertices."""
    bb = np.asarray(bbox, float).reshape(-1, 3); lo = bb.min(0); hi = bb.max(0)
    r = rotation(q); centre = np.asarray(position, float) + r @ ((lo + hi) / 2)
    return centre, r, (hi - lo) / 2

def world_extent(axes, half):
    """Axis-aligned world extents (x, y, z half sizes) of an oriented box."""
    return np.abs(axes) @ np.asarray(half, float)

def basket_frame(basket):
    p = np.asarray(basket['position'], float); r = rotation(basket['quaternion_wxyz'])
    arch_dir = r[:, 1]; arch_dir = arch_dir / max(1e-9, np.linalg.norm(arch_dir[:2]))
    lx = r[:, 0].copy(); lx[2] = 0.
    return dict(centre=p, bar=p + r @ [0, 0, BASKET_BAR_LOCAL], apex=p + r @ [0, 0, BASKET_APEX_LOCAL], rim_z=float(p[2] + BASKET_RIM_LOCAL), long_dir=lx,
                arch_dir=np.array([arch_dir[0], arch_dir[1], 0.]), up=r[:, 2], bottom_z=float(p[2] - BASKET_APEX_LOCAL))
