"""Public scene/robot geometry for fold_clothes."""
import math
import numpy as np
from .controller import quat, vector
from .rigid import rotation, quaternion, TCP_OFFSET

TABLE_Z = 0.765
BASE = dict(left=np.array([-0.3, -0.45, 0.765]), right=np.array([0.3, -0.45, 0.765]))
SHOULDER = {k: v + np.array([0., 0.02, 0.1005]) for k, v in BASE.items()}
REACH_WRIST = 0.485
HOME_POS_TOL = 0.15; HOME_ANG_TOL = 20.
OPEN_THRESHOLD = 0.7
KEYPOINTS = ('left_sleeve', 'right_sleeve', 'left_chest', 'right_chest', 'left_hem', 'right_hem', 'left_shoulder', 'right_shoulder')
SLEEVE_WINDOWS = dict(left=('left_sleeve', 'right_chest', (-0.125, 0.14), (-0.125, 0.14)),
                      right=('right_sleeve', 'left_chest', (-0.14, 0.125), (-0.125, 0.14)))
BODY_WINDOWS = dict(left=('left_hem', 'left_shoulder', (-0.12, 0.12), (-0.095, 0.17)),
                    right=('right_hem', 'right_shoulder', (-0.12, 0.12), (-0.095, 0.17)))
ANGLE_THRESHOLD = 45.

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
    psi: yaw of the whole frame about world Z (approach heading = 90 + psi deg from +X). roll: rotation about the
    approach axis (0: fingers close along world X when psi=0)."""
    q = quat_multiply(axis_angle_quaternion([0, 0, 1], math.radians(90 + psi_deg)), axis_angle_quaternion([0, 1, 0], math.radians(theta_deg)))
    if abs(roll_deg) > 1e-9: q = quat_multiply(q, axis_angle_quaternion([1, 0, 0], math.radians(roll_deg)))
    return q

def heading_psi(arm, xy):
    """psi (deg) that points the approach heading from the arm's base towards xy."""
    d = np.asarray(xy, float)[:2] - BASE[arm][:2]
    return math.degrees(math.atan2(d[1], d[0])) - 90.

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

def garment_axes(q):
    w, x, y, z = quat(q)
    ex = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    ey = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    return ex / np.linalg.norm(ex), ey / np.linalg.norm(ey)

def window_offsets(kp, q):
    ex, ey = garment_axes(q); out = {}
    for side, (a, b, _, _) in {**{'sleeve_' + k: v for k, v in SLEEVE_WINDOWS.items()}, **{'body_' + k: v for k, v in BODY_WINDOWS.items()}}.items():
        d = np.asarray(kp[a], float) - np.asarray(kp[b], float); out[side] = (float(d @ ex), float(d @ ey))
    la = np.asarray(kp['right_hem'], float) - np.asarray(kp['left_hem'], float)
    lb = np.asarray(kp['right_shoulder'], float) - np.asarray(kp['left_shoulder'], float)
    la[2] = lb[2] = 0.
    c = float(la @ lb) / max(1e-9, np.linalg.norm(la) * np.linalg.norm(lb))
    out['line_angle'] = math.degrees(math.acos(max(-1., min(1., c))))
    return out

def checks_from_keypoints(kp, q):
    off = window_offsets(kp, q); res = {}
    for side, (_, _, (xl, xu), (yl, yu)) in SLEEVE_WINDOWS.items():
        dx, dy = off['sleeve_' + side]; res[f'sleeve_{side}_x'] = xl < dx < xu; res[f'sleeve_{side}_y'] = yl < dy < yu
    for side, (_, _, (xl, xu), (yl, yu)) in BODY_WINDOWS.items():
        dx, dy = off['body_' + side]; res[f'body_{side}_y'] = yl < dy < yu; res[f'body_{side}_x'] = xl < dx < xu
    res['line_angle'] = off['line_angle'] < ANGLE_THRESHOLD
    return res

def to_garment(points, origin, q):
    ex, ey = garment_axes(q); p = np.atleast_2d(points) - np.asarray(origin, float)[:3]
    return np.c_[p @ ex, p @ ey]

def from_garment(uv, origin, q, z):
    ex, ey = garment_axes(q); uv = np.asarray(uv, float)
    p = np.asarray(origin, float)[:3] + uv[0] * ex + uv[1] * ey; p[2] = z
    return p


def hem_goals(kp, q, spring=0.03, travel_weight=0.05, angle_weight=0.002, reach_xy=0.52):
    """Garment-frame targets (left, right) for the two hem keypoints that satisfy both hem-shoulder windows and the hem/shoulder line angle with the largest margin, keeping the current hem-to-hem distance (cloth does not stretch)."""
    g = {k: np.asarray(kp[k], float) for k in ('left_hem', 'right_hem', 'left_shoulder', 'right_shoulder')}
    ex, ey = garment_axes(q)
    uv = {k: np.array([v @ ex, v @ ey]) for k, v in g.items()}
    w = float(np.linalg.norm(uv['right_hem'] - uv['left_hem']))
    sl, sr = uv['left_shoulder'], uv['right_shoulder']; sd = (sr - sl) / max(1e-9, np.linalg.norm(sr - sl))
    mid = (sl + sr) / 2
    phi = np.radians(np.arange(-90., 181., 2.))
    gx, gy = np.meshgrid(np.arange(-0.12, 0.121, 0.01), np.arange(-0.12, 0.121, 0.01))
    m = np.stack([gx.ravel(), gy.ravel()], 1) + mid
    u = np.stack([np.cos(phi), np.sin(phi)], 1)
    hl = m[:, None, :] - 0.5 * w * u[None]; hr = m[:, None, :] + 0.5 * w * u[None]
    margins = []
    for h, s_, (_, _, (xl, xu), (yl, yu)) in ((hl, sl, BODY_WINDOWS['left']), (hr, sr, BODY_WINDOWS['right'])):
        d = h - s_
        margins += [d[..., 0] - xl, xu - d[..., 0], d[..., 1] - (yl + spring), yu - d[..., 1]]
    for h, arm in ((hl, 'left'), (hr, 'right')):
        world = h[..., :1] * ex[:2] + h[..., 1:] * ey[:2]
        margins.append(reach_xy - np.linalg.norm(world - SHOULDER[arm][:2], axis=-1))
    ang = np.degrees(np.arccos(np.clip(u @ sd, -1, 1)))[None, :].repeat(len(m), 0)
    margins.append((ANGLE_THRESHOLD - 10. - ang) * angle_weight)
    margin = np.min(np.stack(margins), 0)
    travel = np.linalg.norm(hl - uv['left_hem'], axis=-1) + np.linalg.norm(hr - uv['right_hem'], axis=-1)
    score = margin - travel_weight * travel
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    return dict(left=hl[i, j], right=hr[i, j], margin=float(margin[i, j]), angle=float(np.degrees(phi[j])), width=w)
