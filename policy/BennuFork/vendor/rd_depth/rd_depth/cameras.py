"""Nominal ARX X5 cameras for RoboDojo from public sensor constants + the robot's end-effector poses (numpy only)."""
import numpy as np

CAMS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
W, H = 640, 480


def _euler(angles, intrinsic=False):
    x, y, z = np.asarray(angles, float); cx, cy, cz = np.cos([x, y, z]); sx, sy, sz = np.sin([x, y, z])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz if intrinsic else rz @ ry @ rx


def _tf(p, R):
    t = np.eye(4); t[:3, :3] = R; t[:3, 3] = p
    return t


def _quat_rot(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def nominal_cameras(state):
    """state: dict with 'left_ee_pose' and 'right_ee_pose' (7 floats each). Returns {cam: dict(K=3x3, camera_to_world=4x4)}."""
    head = _tf([0, -.41, 1.308], _euler(np.deg2rad([30, 0, 0]), True))
    mount = _tf([.057, 0, 0], _euler([0, 0, -3.1416]))
    mount = mount @ _tf([-.0275, 0, .05], _euler([0, .3491, np.pi]))
    mount = mount @ _tf([0, 0, .001], _euler(np.deg2rad([0, -80, -90]), True))
    usd_to_cv = np.diag([1., -1., -1., 1.]); out = {}
    for name, world, focal, ha in [('cam_head', head, 10., 22.212),
                                   ('cam_left_wrist', _tf(state['left_ee_pose'][:3], _quat_rot(state['left_ee_pose'][3:])) @ mount, 13., 20.955),
                                   ('cam_right_wrist', _tf(state['right_ee_pose'][:3], _quat_rot(state['right_ee_pose'][3:])) @ mount, 13., 20.955)]:
        fx = W * focal / ha
        out[name] = dict(K=np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1.]]), camera_to_world=world @ usd_to_cv)
    return out


def backproject(cam, depth, mask=None):
    """World points (N,3) for pixels (optionally inside mask) of a depth map (metres, distance to image plane)."""
    h, w = depth.shape; v, u = np.mgrid[0:h, 0:w]
    sel = np.isfinite(depth) & (depth > 0)
    if mask is not None: sel &= mask
    z = depth[sel]; K = cam['K']; T = cam['camera_to_world']
    p = np.stack([(u[sel] - K[0, 2]) / K[0, 0] * z, (v[sel] - K[1, 2]) / K[1, 1] * z, z], -1)
    return p @ T[:3, :3].T + T[:3, 3]
