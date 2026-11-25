import math
import numpy as np
from pg_agent import robot as S
from . import motion as M, scene as SC
from .base import Base
from .common import hand, DOWN

TABLE = S.TABLE_Z
TCP_Z = TABLE + 0.0055
GRIP_AHEAD = 0.020
POS_TOL, ANG_TOL = 0.0025, 2.5
HOME_BY = 455
LATE_POS, LATE_ANG = 0.0045, 3.0
LATE_STEP = 420


def _wrap(d): return (d + 180.) % 360. - 180.
def _rz(deg): c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); return np.array([[c, -s], [s, c]])


def nn_dist(a, b):
    """Mean distance from each point of a to its nearest point of b (2-D, small sets)."""
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(d.min(1)).mean())


def sub(pts, n=350):
    return pts if len(pts) <= n else pts[np.linspace(0, len(pts) - 1, n).astype(int)]


def mirror_pose(xy):
    """(centroid, yaw of the stem direction) of a T-shaped planar point set."""
    xy = sub(np.asarray(xy, float)); c = xy.mean(0); r = xy - c
    best = None
    for phi in np.arange(0., 180., 1.):
        u = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])
        refl = 2 * np.outer(r @ u, u) - r
        sc = nn_dist(refl, r)
        if best is None or sc < best[0]: best = (sc, u)
    u = best[1]; s = r @ u; w = r @ np.array([-u[1], u[0]])
    lo, hi = np.percentile(s, [5, 95]); third = (hi - lo) / 3.
    def width(m): return float(np.percentile(w[m], 95) - np.percentile(w[m], 5)) if m.sum() >= 5 else 0.
    if width(s < lo + third) < width(s > hi - third): u = -u
    return c, math.degrees(math.atan2(u[1], u[0])), best[0]


def _register1(src, dst, yaws, iters):
    src = sub(np.asarray(src, float), 250); dst = sub(np.asarray(dst, float), 300)
    cs, cd = src.mean(0), dst.mean(0); best = None
    for y0 in yaws:
        R = _rz(y0); t = cd - R @ cs
        for _ in range(iters):
            x = src @ R.T + t
            d = ((x[:, None, :] - dst[None, :, :]) ** 2).sum(-1); j = d.argmin(1)
            a = src; b = dst[j]; ma, mb = a.mean(0), b.mean(0)
            H = (a - ma).T @ (b - mb); U, _, Vt = np.linalg.svd(H); Rn = Vt.T @ U.T
            if np.linalg.det(Rn) < 0: Vt[1] *= -1; Rn = Vt.T @ U.T
            R, t = Rn, mb - Rn @ ma
        x = src @ R.T + t
        sc = float(np.sqrt(((x[:, None, :] - dst[None, :, :]) ** 2).sum(-1).min(1)).mean())
        if best is None or sc < best[0]: best = (sc, R, t)
    return best[1], best[2], best[0]


def plan_area(xy, cell=0.005):
    """Plan-view area (m^2) covered by a point set, on a 5 mm grid (independent of the camera's sampling density)."""
    g = np.unique(np.floor(np.asarray(xy, float) / cell).astype(int), axis=0)
    return len(g) * cell * cell


def register(t_xy, pad_xy, yaws=np.arange(0., 360., 4.), iters=6):
    """Rigid 2-D transform (R, t) taking the observed T points onto the observed pad (x -> R x + t)."""
    if plan_area(pad_xy) >= plan_area(t_xy):
        return _register1(t_xy, pad_xy, yaws, iters)
    R, t, sc = _register1(pad_xy, t_xy, yaws, iters)
    Ri = R.T; return Ri, -Ri @ t, sc


class PushT(Base):
    @property
    def model(self): return str(self.cfg.get('depth_source', 'sim')) == 'model'

    def plan(self, obs, step):
        self.save_view(obs, 'start'); self.tries = 0; self.parked = False
        self.script.push(M.Call(self.look, name='look'))

    def look(self, obs):
        pad = self.find_pad(obs); t = self.find_t(obs)
        if pad is None or t is None:
            if not self.parked: return self.park_ops(obs, None)
            self.log(self.step_now, abort=f'pad {pad is not None} T {t is not None}'); return [self.fast_home(rise=0.03)]
        if (pad['occluded'] > 0.04 or plan_area(pad['xy']) < 0.00295) and not self.parked: return self.park_ops(obs, pad['c'])
        self.pad = pad; self.t_guess = t['c']
        self.log(self.step_now, pad=pad['c'].round(4), pad_yaw=round(pad['yaw'], 1), pad_occluded=round(pad['occluded'], 3),
                 pad_area_cm2=round(plan_area(pad['xy']) * 1e4, 1), t=t['c'].round(4), t_yaw=round(t['yaw'], 1))
        return [self.set_stage('slide'), M.Call(self.chunk, name='chunk')]

    def park_ops(self, obs, near):
        self.parked = True
        arms = ('left', 'right') if near is None else (min(('left', 'right'), key=lambda a: float(np.linalg.norm(self.tcp(obs, a)[:2] - near[:2]))),)
        self.log(self.step_now, park=list(arms))
        tg = {a: (self.tcp(obs, a) + np.array([-0.09 if a == 'left' else 0.09, -0.09, 0.]), self.pose(obs, a)[3:]) for a in arms}
        return [self.go2({a: (t_, q_) for a, (t_, q_) in tg.items()}, step=0.010, tol=0.015, name='park', phase='retreat'),
                M.Hold(1), M.Call(self.look, name='look again')]

    def grasp_and_slide(self, obs, arm, q0, p, end_xy, yaw, turn, n, fast, G, g0, g1):
        j6 = float(obs['state'][f'{arm}_arm_joint_state'][5]); pred = j6 - math.radians(turn)
        ops = []; q = q0
        if abs(pred) > 2.0:
            d = -90. if j6 < 0 else 90.
            q_mid = M.rot_z(q0, d); q = M.rot_z(q0, 2 * d)
            ops += [M.Move({arm: M.wrist(np.r_[g0, TCP_Z + 0.06], q_mid)}, step=0.012, rot_step=6., tol=0.02, ang=12., patience=3, name='reroll1'),
                    M.Move({arm: M.wrist(np.r_[g0, TCP_Z + 0.06], q)}, step=0.012, rot_step=6., tol=0.008, ang=5., patience=4, name='reroll2')]
        self.log(self.step_now, j6=round(j6, 2), j6_pred=round(pred, 2), reroll=bool(abs(pred) > 2.0))
        ops += [self.go(arm, np.r_[g0, TCP_Z], q, grip=1., step=0.006, tol=0.005, name='descend', patience=2),
                M.Grip(arm, 0., steps=10, phase='grasp'), M.Hold(1)]
        for k in range(1, n + 1):
            if k > 1:
                ops.append(M.Grip(arm, 0., steps=3, phase='grasp'))
                ops.append(M.Call(lambda obs, arm=arm, tl=abs(turn) / n: self.grip_check(obs, arm, tl), name='wrist check'))
            a_ = k / n; gk = (p + a_ * (end_xy - p)) + _rz(yaw + a_ * turn) @ G
            ops.append(self.go(arm, np.r_[gk, TCP_Z], M.rot_z(q, a_ * turn), grip=0., step=0.010 if fast else 0.008, rot=4.,
                               tol=0.006 if k < n else 0.003, name=f'slide{k}', patience=1 if k < n else 2, phase='push'))
        q1 = M.rot_z(q, turn)
        back = np.r_[g1[0] + (-0.14 if arm == 'left' else 0.14), g1[1] - 0.10]
        ops += [M.Grip(arm, 1., steps=8, phase='release'), M.Hold(1),
                self.go(arm, np.r_[g1, TCP_Z + 0.05], q1, grip=1., step=0.008, name='rise', patience=4),
                self.go(arm, np.r_[back, TCP_Z + 0.12], q1, grip=1., step=0.012, name='clear view', patience=3),
                M.Hold(1), M.Call(self.chunk, name='chunk')]
        return ops

    def grip_check(self, obs, arm, turn_leg=0.):
        """Between slide legs."""
        j6 = float(obs['state'][f'{arm}_arm_joint_state'][5])
        if not (abs(j6) > 2.1 and turn_leg > 5.): return None
        self.log(self.step_now, wrist_limit=round(j6, 2))
        g = self.tcp(obs, arm); q = self.pose(obs, arm)[3:]
        while self.script.ops and getattr(self.script.ops[0], 'name', '') != 'chunk': self.script.ops.pop(0)
        if self.script.ops: self.script.ops.pop(0)
        back = np.r_[g[0] + (-0.14 if arm == 'left' else 0.14), g[1] - 0.10]
        return [M.Grip(arm, 1., steps=8, phase='release'),
                self.go(arm, np.r_[g[:2], TCP_Z + 0.05], q, grip=1., step=0.008, name='rise', patience=4),
                self.go(arm, np.r_[back, TCP_Z + 0.12], q, grip=1., step=0.012, name='clear view', patience=3),
                M.Hold(1), M.Call(self.chunk, name='chunk')]

    def find_pad(self, obs):
        P = SC.cloud(obs, 'cam_head'); h, s, v = SC.hsv_of(obs['vision']['cam_head']['color']); z = P[..., 2] - TABLE
        m = (np.abs(z) < 0.004) & (s < 0.18) & (v > 0.25) & (v < 0.75) & (P[..., 1] > -0.34) & (P[..., 1] < 0.02) & \
            (np.abs(P[..., 0]) < 0.52) & ~SC.robot_mask(obs, P, pad=0.02)
        if self.model:
            G = SC.ray_plane(obs, 'cam_head', np.ones(z.shape, bool), TABLE).reshape(*z.shape, 3)
            m = (np.abs(z) < 0.030) & (s < 0.18) & (v > 0.25) & (v < 0.75) & (G[..., 1] > -0.34) & (G[..., 1] < 0.02) & \
                (np.abs(G[..., 0]) < 0.52) & ~SC.robot_mask(obs, P, pad=0.02)
            P = G
        lab, n = SC.label(m); best = None
        for i in range(1, n + 1):
            sel = lab == i
            if sel.sum() < 150: continue
            xy = P[sel][:, :2]; ext = np.percentile(xy, 97, 0) - np.percentile(xy, 3, 0)
            if not (0.04 < max(ext) < 0.12): continue
            if best is None or sel.sum() > best[0]: best = (int(sel.sum()), xy, sel)
        if best is None: return None
        c, yaw, sc = mirror_pose(best[1])
        ring = SC.dilate(best[2], 3) & ~best[2]
        occ = float((ring & ((z > 0.03) | SC.robot_mask(obs, P, pad=0.02))).sum()) / max(int(ring.sum()), 1)
        return dict(c=c, yaw=yaw, score=sc, xy=best[1], occluded=occ)

    def find_t(self, obs, near=None):
        if self.model: return self.find_t_rgb(obs, near)
        P = SC.cloud(obs, 'cam_head'); z = P[..., 2] - TABLE
        m = (z > 0.010) & (z < 0.030) & (P[..., 1] > -0.36) & (P[..., 1] < 0.05) & ~SC.robot_mask(obs, P, pad=0.015)
        lab, n = SC.label(m); best = None
        for i in range(1, n + 1):
            sel = lab == i
            if sel.sum() < 80: continue
            pts = P[sel]; xy = pts[:, :2]; ext = np.percentile(xy, 97, 0) - np.percentile(xy, 3, 0)
            if not (0.04 < max(ext) < 0.11): continue
            xy = pts[pts[:, 2] > np.percentile(pts[:, 2], 90) - 0.003][:, :2]
            if len(xy) < 40: xy = pts[:, :2]
            refs = [] if near is None else [np.asarray(r_, float)[:2] for r_ in (near if isinstance(near, list) else [near])]
            d = 0. if not refs else min(float(np.linalg.norm(xy.mean(0) - r_)) for r_ in refs)
            if refs and d > 0.25: continue
            key = d if near is not None else -sel.sum()
            if best is None or key < best[0]: best = (key, xy)
        if best is None: return None
        xy = best[1]
        c, yaw, sc = mirror_pose(xy)
        return dict(c=c, yaw=yaw, score=sc, xy=xy)

    def find_t_rgb(self, obs, near=None):
        """MODEL DEPTH ONLY - the T without depth: its lit TOP face by colour (deep red, hue 340-3 deg, sat > 0.40, value > 0.90; the table is hue 13-20 at value 0.45-0.68, the side walls are darker), eroded 1 px, each pixel ray-cast onto the top-face plane 1.5 cm above the table."""
        from pg_agent.perception import erode
        P = SC.cloud(obs, 'cam_head'); h, s, v = SC.hsv_of(obs['vision']['cam_head']['color'])
        m = ((h > 340) | (h < 3)) & (s > 0.40) & (v > 0.90) & ~SC.robot_mask(obs, P, pad=0.015)
        G = SC.ray_plane(obs, 'cam_head', np.ones(m.shape, bool), TABLE + 0.015).reshape(*m.shape, 3)
        m &= (G[..., 1] > -0.36) & (G[..., 1] < 0.05)
        refs = [] if near is None else [np.asarray(r_, float)[:2] for r_ in (near if isinstance(near, list) else [near])]
        lab, n = SC.label(m); best = None
        for i in range(1, n + 1):
            sel = lab == i
            if sel.sum() < 60: continue
            xy = G[erode(sel, 1)][:, :2]
            if len(xy) < 30: continue
            ext = np.percentile(xy, 97, 0) - np.percentile(xy, 3, 0)
            if not (0.04 < max(ext) < 0.11): continue
            d = 0. if not refs else min(float(np.linalg.norm(xy.mean(0) - r_)) for r_ in refs)
            if refs and d > 0.25: continue
            key = d if refs else -int(sel.sum())
            if best is None or key < best[0]: best = (key, xy)
        if best is None: return None
        c, yaw, sc = mirror_pose(best[1])
        return dict(c=c, yaw=yaw, score=sc, xy=best[1])

    def chunk(self, obs):
        t = self.find_t(obs, near=[self.t_guess] + ([self.t_pred] if getattr(self, 't_pred', None) is not None else []))
        if t is None and getattr(self, 'relooks', 0) < 2:
            self.relooks = getattr(self, 'relooks', 0) + 1; a = getattr(self, 'last_arm', 'left')
            out = np.array([-0.47 if a == 'left' else 0.47, -0.33, 0.93]) if self.relooks > 1 else \
                self.tcp(obs, a) + np.array([-0.12 if a == 'left' else 0.12, -0.08, 0.06])
            self.log(self.step_now, relook=self.relooks, arm=a)
            return [self.go(a, out, self.pose(obs, a)[3:], grip=1., step=0.012, tol=0.015, name='relook', patience=3, phase='retreat'),
                    M.Hold(1), M.Call(self.chunk, name='chunk')]
        self.relooks = 0
        if t is None:
            self.log(self.step_now, abort='T not seen'); return [self.set_stage('home'), self.fast_home(rise=0.05)]
        self.t_guess = t['c']
        R, tr, fit = register(t['xy'], self.pad['xy'])
        p = t['c']
        pt = R @ p + tr; e_ang = _wrap(math.degrees(math.atan2(R[1, 0], R[0, 0]))); e_pos = float(np.linalg.norm(pt - p))
        yaw = _wrap(self.pad['yaw'] - e_ang)
        self.log(self.step_now, fit_mm=round(fit * 1000, 2))
        self.log(self.step_now, t=p.round(4), t_yaw=round(yaw, 1), err_mm=round(e_pos * 1000, 1), err_deg=round(e_ang, 1),
                 tries=self.tries)
        late = self.step_now >= LATE_STEP and e_pos < LATE_POS and abs(e_ang) < LATE_ANG
        if (e_pos < POS_TOL and abs(e_ang) < ANG_TOL) or late or self.tries >= 8 or self.step_now >= HOME_BY:
            return [self.set_stage('home'), self.fast_home(rise=0.05)]
        self.tries += 1
        turn = float(np.clip(e_ang, -90., 90.))
        frac = 1. if abs(turn - e_ang) < 1e-6 else abs(turn / e_ang)
        step_ = frac * (pt - p); n_ = float(np.linalg.norm(step_))
        if e_pos < 0.025 and n_ > 1e-6: step_ = step_ * (1.25 * n_ + 0.004) / n_
        elif n_ > 0.10 and abs(turn - e_ang) < 1e-6:
            step_ = step_ * 1.05
        end_xy = p + step_; end_yaw = yaw + turn
        G = np.array([GRIP_AHEAD, 0.])
        g0 = p + _rz(yaw) @ G; g1 = end_xy + _rz(end_yaw) @ G
        def reach(arm, xy): return float(np.linalg.norm(np.r_[xy, TCP_Z + 0.145] - S.SHOULDER[arm]))
        arm = min(('left', 'right'), key=lambda a: max(reach(a, g0), reach(a, g1)))
        if max(reach(arm, g0), reach(arm, g1)) > 0.53:
            s = float(np.clip((0. - g0[0]) / (g1[0] - g0[0]), 0.2, 0.8)) if abs(g1[0] - g0[0]) > 1e-6 else 0.5
            end_xy = p + s * (end_xy - p); end_yaw = yaw + s * turn; turn = s * turn
            g1 = end_xy + _rz(end_yaw) @ G
            arm = min(('left', 'right'), key=lambda a: max(reach(a, g0), reach(a, g1)))
        across = np.r_[_rz(yaw) @ np.array([0., 1.]), 0.]
        q0 = hand(DOWN, across)
        dist = float(np.linalg.norm(end_xy - p)); fast = dist > 0.10
        n = max(1, int(math.ceil(max(abs(turn) / 30., dist / (0.12 if fast else 0.08)))))
        self.last_arm = arm
        ops = [self.go(arm, np.r_[g0, TCP_Z + 0.06], q0, grip=1., rot=6., name='pre', patience=6),
               M.Call(lambda obs, a=dict(arm=arm, q0=q0, p=p, end_xy=end_xy, yaw=yaw, turn=turn, n=n, fast=fast, G=G, g0=g0, g1=g1):
                      self.grasp_and_slide(obs, **a), name='grasp+slide')]
        self.t_pred = end_xy
        self.log(self.step_now, chunk=self.tries, arm=arm, turn=round(turn, 1), g0=g0.round(3), g1=g1.round(3))
        return ops
