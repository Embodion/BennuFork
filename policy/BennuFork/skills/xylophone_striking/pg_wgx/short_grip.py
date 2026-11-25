"""xy_short_grip (default 0): plan a SHORT, PITCHED grip (about 5 cm behind the ball centre, hand pitched below horizontal, pointing along the shaft toward the ball) and choose the hand pitch and yaw PER KEY with our own joint IK (x5kin)."""
import math
import numpy as np
from pg_agent import robot as S
from pg_agent.rigid import rotation
from . import x5kin as K5, motion as M

SG_D = 0.05
SG_PITCHES = (60, 55, 50, 45)
SG_YAWS = np.arange(-90., 91., 5.)
SG_SLACK = 0.01
SG_J6 = 0.25
SG_ERR = 0.002
SG_ENTRY = 0.034
SG_GATE = 0.03
SG_HOVER = 0.063
SG_FINGER = 0.012


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def grasp_rot(u, pitch):
    '''Hand rotation: approach points along the shaft toward the ball and `pitch` deg below horizontal; the jaws close across the shaft.'''
    u3 = np.r_[np.asarray(u, float)[:2], 0.]
    u3 = u3 / np.linalg.norm(u3)
    a = math.cos(math.radians(pitch)) * u3 - math.sin(math.radians(pitch)) * np.array([0., 0., 1.])
    return rotation(M.frame(a, np.cross([0., 0., 1.], u3)))


def plan_keys(arm, fest, mal, axis_clear, g_tcp, pitches=SG_PITCHES):
    '''Per key (pitch, yaw offset, hand rotation, ball-minus-fingertip vector) for a rigid in-hand ball. g_tcp = the fingertip centre at the grasp.
    Legs checked per key: hover over the key, window entry, lift gate (no gate after the last key). Order of preference: the steepest pitch, then the smallest yaw change.'''
    off = np.asarray(S.TCP_OFFSET, float)
    u = np.asarray(mal['u'], float)
    ball = np.asarray(mal['ball'], float)
    Rg = grasp_rot(u, pitches[0])
    h = Rg.T @ (ball - np.asarray(g_tcp, float))
    q_prev = K5.ik_natural(arm, np.asarray(g_tcp, float) - Rg @ off, Rg)[0]
    n = len(SG_YAWS)
    out = []
    last = len(fest['keys']) - 1
    for i, k in enumerate(fest['keys']):
        best = None
        for pitch in pitches:
            R = np.array([_rz(y) @ grasp_rot(u, pitch) for y in SG_YAWS])
            V = np.einsum('nij,j->ni', R, h)
            Q = np.tile(q_prev, (n, 1))
            ok = np.ones(n, bool)
            legs = (SG_HOVER, SG_ENTRY - axis_clear, SG_ENTRY - axis_clear + SG_GATE)[:2 if i == last else 3]
            for dz in legs:
                tcp = np.c_[k['centre'][:2] - V[:, :2], np.full(n, k['top'] + axis_clear + dz) - V[:, 2]]
                wr = tcp - np.einsum('nij,j->ni', R, off)
                Q, pe, re_ = K5.ik(arm, wr, R, Q, iters=60)
                ok &= (pe <= SG_ERR) & (re_ <= 0.02) & (K5.J24_MAX - K5.elbow_reach(arm, Q) >= SG_SLACK) & \
                      (K5.J6_LIM - np.abs(Q[:, 5]) >= SG_J6) & (tcp[:, 2] >= k['top'] + SG_FINGER)
            if ok.any():
                cost = np.where(ok, np.abs(SG_YAWS), 1e9)
                j = int(np.argmin(cost))
                best = dict(key=i, pitch=pitch, yaw=float(SG_YAWS[j]), R=R[j], v=V[j], q=Q[j])
                break
        if best is None:
            return None
        q_prev = best['q']
        out.append(best)
    return out
