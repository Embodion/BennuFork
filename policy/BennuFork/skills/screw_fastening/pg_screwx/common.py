"""Hand frames and orientation helpers shared by the screwx controllers (public robot constants only)."""
import math
import numpy as np
from pg_agent import robot as S
from pg_agent.rigid import rotation
from . import motion as M

DOWN = np.array([0., 0., -1.])
X = np.array([1., 0., 0.]); Y = np.array([0., 1., 0.]); Z = np.array([0., 0., 1.])
HOME_Q = np.array([0.70710678, 0., 0., 0.70710678])
CAM_AXIS = np.array([0.866, 0., -0.5])


def side(x): return 'left' if float(x) < 0 else 'right'
def other(arm): return 'right' if arm == 'left' else 'left'


def hand(approach, closing, ref=HOME_Q):
    """Hand with this approach and closing LINE: of the two signs (both pinch the same way) the one nearer `ref` - the other
    puts the wrist roll near its +-180 deg limit, where the IK turns the long way."""
    qa = M.frame(approach, closing); qb = M.frame(approach, -np.asarray(closing, float))
    return qa if S.angle_between(ref, qa) <= S.angle_between(ref, qb) else qb


def approach(q): return rotation(q)[:, 0]
def closing(q): return rotation(q)[:, 1]
def yaw_of(q): return S.yaw_of_axis(q, X)


def look_tcp(q, target, dist):
    """Fingertip centre that puts this hand's wrist camera `dist` from `target` along its optical axis."""
    R = rotation(q); wrist = np.asarray(target, float) - dist * (R @ CAM_AXIS) - R @ S.TCP_OFFSET
    return S.tcp_position(np.r_[wrist, q])


def level_view_hand(closing, ref=HOME_Q):
    """Hand (closing along `closing`, horizontal) pitched so its wrist camera looks straight down."""
    c = np.asarray(closing, float); c = np.r_[c[0], c[1], 0.]; c /= max(np.linalg.norm(c), 1e-9)
    h = np.cross(Z, c); best = None
    for th in np.radians(np.arange(-45., 46., 1.)):
        for sg, sc in ((1., 1.), (-1., 1.), (1., -1.), (-1., -1.)):
            a = math.cos(th) * DOWN + math.sin(th) * sg * h; q = M.frame(a, sc * c); ax = rotation(q) @ CAM_AXIS
            d = 1. + ax[2] + (0.01 if a[1] < 0 else 0.)
            if best is None or d < best[0]: best = (d, q)
    return best[1]


def rot_z(q, deg):
    """q turned about the WORLD vertical by deg."""
    return S.quat_multiply(S.axis_angle_quaternion([0, 0, 1], math.radians(deg)), q)
