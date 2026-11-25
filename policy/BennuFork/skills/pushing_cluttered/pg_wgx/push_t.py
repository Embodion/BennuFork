import math
import os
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


def _t_template():
    global _TT
    try: return _TT
    except NameError: pass
    import os
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 't_template.npy')
    _TT = np.load(f) if os.path.exists(f) else None
    return _TT


def _t_iou(xy, c, yaw):
    """Intersection over union of a blob (xy, in its own mirror_pose frame) with the T footprint; 0 if no template."""
    tm = _t_template()
    if tm is None: return 0.
    u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))]); v = np.array([-u[1], u[0]])
    r = np.asarray(xy, float) - c; ix = ((r @ u + 0.06) / 0.002).astype(int); iy = ((r @ v + 0.06) / 0.002).astype(int)
    ok = (ix >= 0) & (ix < 60) & (iy >= 0) & (iy < 60); h = np.zeros((60, 60), bool); h[ix[ok], iy[ok]] = True
    import cv2
    h = cv2.morphologyEx(h.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    return float((h & tm).sum()) / max(float((h | tm).sum()), 1.)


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


def register(t_xy, pad_xy, yaws=np.arange(0., 360., 4.), iters=6, seeded=False):
    """Rigid 2-D transform (R, t) taking the observed T points onto the observed pad (x -> R x + t)."""
    if plan_area(pad_xy) >= plan_area(t_xy):
        return _register1(t_xy, pad_xy, yaws, iters)
    R, t, sc = _register1(pad_xy, t_xy, -np.asarray(yaws) if seeded else yaws, iters)
    Ri = R.T; return Ri, -Ri @ t, sc


class PushT(Base):
    @property
    def model(self): return str(self.cfg.get('depth_source', 'sim')) == 'model'

    def plan(self, obs, step):
        self.save_view(obs, 'start'); self.tries = 0; self.parked = False
        self.script.push(M.Call(self.look, name='look'))

    def look(self, obs):
        pad = self.find_pad(obs)
        tpad = float(self.cfg.get('pt_sv_tpad', 0) or 0)
        if tpad and pad is not None:
            t = self.find_t(obs, excl=(pad['c'], tpad))
        else:
            t = self.find_t(obs)
        if int(self.cfg.get('api_ground', 0)): pad, t = self.api_survey(obs, pad, t)
        if pad is None or t is None:
            if not self.parked: return self.park_ops(obs, None)
            nr = int(self.cfg.get('pt_sv_relook', 0) or 0); self._svr = getattr(self, '_svr', 0)
            if self._svr < nr:
                self._svr += 1; self.log(self.step_now, sv_relook=self._svr, sv_missing=f'pad {pad is not None} T {t is not None}')
                return [M.Hold(2), M.Call(self.look, name='look again')]
            self.log(self.step_now, abort=f'pad {pad is not None} T {t is not None}'); return [self.fast_home(rise=0.03)]
        sv = int(self.cfg.get('pt_survey', 0))
        if sv and not self.parked and pad['occluded'] <= 0.04:
            self._sv = getattr(self, '_sv', []) + [(pad, t)]
            if len(self._sv) < sv: return [M.Hold(2), M.Call(self.look, name='look')]
            cs = np.array([a[0]['c'] for a in self._sv]); med = np.median(cs, 0)
            k = int(np.argmin(np.linalg.norm(cs - med, axis=1))); pad = self._sv[k][0]; t = self._sv[-1][1]
            self.log(self.step_now, survey_pads=[np.round(c_, 4).tolist() for c_ in cs], survey_pick=k)
        elif (pad['occluded'] > 0.04 or plan_area(pad['xy']) < 0.00295) and not self.parked: return self.park_ops(obs, pad['c'])
        self.pad = pad; self.t_guess = t['c']
        self.log(self.step_now, pad=pad['c'].round(4), pad_yaw=round(pad['yaw'], 1), pad_occluded=round(pad['occluded'], 3),
                 pad_area_cm2=round(plan_area(pad['xy']) * 1e4, 1), t=t['c'].round(4), t_yaw=round(t['yaw'], 1))
        return [self.set_stage('slide'), M.Call(self.chunk, name='chunk')]

    def api_survey(self, obs, pad, t):
        """api_ground=1 (default OFF): at the survey, ask once for the boxes (again on the second look only if something is still missing)."""
        if self.parked and pad is not None and t is not None: return pad, t
        at, ap = self.api_ground(obs, 'survey' if not self.parked else 'survey again')
        sw = float(self.cfg.get('pt_api_swap', 0.030)); used = []
        if at is not None and (t is None or np.linalg.norm(at['c'] - t['c']) > sw): used.append('t' if t is None else 't swap'); t = at
        if ap is not None and (pad is None or np.linalg.norm(ap['c'] - pad['c']) > sw): used.append('pad' if pad is None else 'pad swap'); pad = ap
        if used: self.log(self.step_now, api_used=used)
        return pad, t

    def park_ops(self, obs, near):
        self.parked = True
        arms = ('left', 'right') if near is None else (min(('left', 'right'), key=lambda a: float(np.linalg.norm(self.tcp(obs, a)[:2] - near[:2]))),)
        self.log(self.step_now, park=list(arms))
        tg = {a: (self.tcp(obs, a) + np.array([-0.09 if a == 'left' else 0.09, -0.09, 0.]), self.pose(obs, a)[3:]) for a in arms}
        return [self.go2({a: (t_, q_) for a, (t_, q_) in tg.items()}, step=0.010, tol=0.015, name='park', phase='retreat'),
                M.Hold(1), M.Call(self.look, name='look again')]

    def grasp_and_slide(self, obs, arm, q0, p, end_xy, yaw, turn, n, fast, G, g0, g1, z_slide=TCP_Z, fine=False):
        j6 = float(obs['state'][f'{arm}_arm_joint_state'][5]); pred = j6 - math.radians(turn)
        ops = []; q = q0
        if abs(pred) > 2.0:
            d = -90. if j6 < 0 else 90.
            q_mid = M.rot_z(q0, d); q = M.rot_z(q0, 2 * d)
            ops += [M.Move({arm: M.wrist(np.r_[g0, TCP_Z + 0.06], q_mid)}, step=0.012, rot_step=6., tol=0.02, ang=12., patience=3, name='reroll1'),
                    M.Move({arm: M.wrist(np.r_[g0, TCP_Z + 0.06], q)}, step=0.012, rot_step=6., tol=0.008, ang=5., patience=4, name='reroll2')]
        self.log(self.step_now, j6=round(j6, 2), j6_pred=round(pred, 2), reroll=bool(abs(pred) > 2.0))
        dz = self.cfg.get('pt_descend_z', None); z_desc = TCP_Z if dz is None else TABLE + float(dz)
        ops += [self.go(arm, np.r_[g0, z_desc], q, grip=1., step=0.006, tol=0.005, name='descend', patience=2)]
        cz = self.cfg.get('pt_cz', None)
        if str(cz) not in ('None', '') and (str(self.cfg.get('pt_cz_scope', 'all')) == 'all' or fine):
            ops += [M.Call(lambda obs, arm=arm, q=q, h=float(cz): self._contact_lift(obs, arm, q, g0, h), name='contact lift')]
        ops += [M.Grip(arm, 0., steps=10, phase='grasp'), M.Hold(1)]
        if str(cz) not in ('None', '') and (str(self.cfg.get('pt_cz_scope', 'all')) == 'all' or fine):
            ops += [M.Call(lambda obs, a=dict(arm=arm, q=q, p=p, end_xy=end_xy, yaw=yaw, turn=turn, n=n, fast=fast, G=G, g1=g1):
                           self._legs(obs, z_slide=self._zc, **a), name='legs')]
            return ops
        return ops + self._legs(None, arm, q, p, end_xy, yaw, turn, n, fast, G, g1, z_slide)

    def _contact_lift(self, obs, arm, q, g0, h):
        zc = float(self.tcp(obs, arm)[2]); self._zc = zc + h
        self.log(self.step_now, contact_z_mm=round((zc - TABLE) * 1000, 1), slide_z_mm=round((self._zc - TABLE) * 1000, 1))
        xy = self.tcp(obs, arm)[:2]
        return [self.go(arm, np.r_[xy, self._zc], q, grip=1., step=0.004, tol=0.0006, name='contact lift', patience=2)]

    def _legs(self, obs, arm, q, p, end_xy, yaw, turn, n, fast, G, g1, z_slide):
        ops = []
        for k in range(1, n + 1):
            if k > 1:
                ops.append(M.Grip(arm, 0., steps=3, phase='grasp'))
                ops.append(M.Call(lambda obs, arm=arm, tl=abs(turn) / n: self.grip_check(obs, arm, tl), name='wrist check'))
            a_ = k / n; gk = (p + a_ * (end_xy - p)) + _rz(yaw + a_ * turn) @ G
            ops.append(self.go(arm, np.r_[gk, z_slide], M.rot_z(q, a_ * turn), grip=0., step=0.010 if fast else 0.008, rot=4.,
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
        tilted = False
        if int(self.cfg.get('pt_tilt_guard', 0)):
            R = M.rotation(self.pose(obs, arm)[3:]); tilt = float(np.degrees(np.arccos(min(1., abs(R[2, 0])))))
            tilted = tilt > float(self.cfg.get('pt_tilt_max', 4.0))
            if tilted: self.log(self.step_now, tilt_guard=round(tilt, 1)); self.avoid_arm = arm
        if not tilted:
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

    def find_pad_flat(self, obs):
        P = SC.cloud(obs, 'cam_head'); rgb = np.asarray(obs['vision']['cam_head']['color'], np.uint8); z = P[..., 2] - TABLE
        import cv2
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        mu = np.stack([cv2.blur(lab[..., i], (3, 3)) for i in range(3)], -1)
        mu2 = np.stack([cv2.blur(lab[..., i] ** 2, (3, 3)) for i in range(3)], -1)
        spread = np.sqrt(np.maximum(mu2 - mu ** 2, 0).sum(-1))
        G0 = SC.ray_plane(obs, 'cam_head', np.ones(z.shape, bool), TABLE).reshape(*z.shape, 3)
        wa = (G0[..., 1] > -0.34) & (G0[..., 1] < 0.02) & (np.abs(G0[..., 0]) < 0.52) & np.isfinite(spread)
        thr = max(float(np.percentile(spread[wa], float(self.cfg.get('pt_pad_q', 5.)))), float(self.cfg.get('pt_pad_floor', 1.5))) \
            if wa.sum() > 500 else 2.0
        if self.model:
            G = SC.ray_plane(obs, 'cam_head', np.ones(z.shape, bool), TABLE).reshape(*z.shape, 3)
            flat = np.isfinite(P).all(-1) & (np.abs(z) < 0.008); P = G
        else:
            flat = np.isfinite(P).all(-1) & (np.abs(z) < 0.004)
        m = flat & (spread <= thr) & \
            (P[..., 1] > -0.34) & (P[..., 1] < 0.02) & (np.abs(P[..., 0]) < 0.52) & ~SC.robot_mask(obs, P, pad=0.02)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        lab_, n = SC.label(m); m2 = np.zeros_like(m)
        for i in range(1, n + 1):
            sel = lab_ == i
            if sel.sum() < 4000: m2 |= sel; continue
            med = np.median(lab[sel], 0); far = sel & (np.linalg.norm(lab - med, axis=-1) > float(self.cfg.get('pt_pad_dlab', 10.)))
            m2 |= cv2.morphologyEx(far.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        m = m2
        lab_, n = SC.label(m); cands = []
        ring_min = float(self.cfg.get('pt_pad_ring', 0) or 0); pieces = []
        for i in range(1, n + 1):
            sel = lab_ == i
            if ring_min and sel.sum() >= 40: pieces.append(sel)
            if sel.sum() < 150: continue
            xy = P[sel][:, :2]; ext = np.percentile(xy, 97, 0) - np.percentile(xy, 3, 0)
            if not (0.04 < max(ext) < 0.12): continue
            c, yaw, sc = mirror_pose(xy)
            iou = _t_iou(xy, c, yaw)
            cands.append((iou, int(sel.sum()), xy, sel, c, yaw, sc))
        if ring_min: return self._pad_ring_pick(obs, cands, pieces, ring_min, lab, P, z, flat)
        if not cands: return None
        iou, npx, xy, sel, c, yaw, sc = max(cands, key=lambda k: k[0])
        if iou < float(self.cfg.get('pt_pad_iou', 0.45)): return None
        ring = SC.dilate(sel, 3) & ~sel
        occ = float((ring & ((z > 0.03) | SC.robot_mask(obs, P, pad=0.02))).sum()) / max(int(ring.sum()), 1)
        return dict(c=c, yaw=yaw, score=sc, xy=xy, occluded=occ, n_cands=len(cands), iou=round(iou, 3))

    def _pad_ring_pick(self, obs, cands, pieces, ring_min, lab, P, z, flat):
        """pt_pad_ring=D (default 0 = off; pt_pad=flat): a pad candidate must CONTRAST with its own surroundings - the CIELAB distance between its median colour and the median of a ring 2-6 px outside it must be >= D (20)."""
        import cv2
        thr = float(self.cfg.get('pt_pad_iou', 0.45))
        def ring_de(sel):
            ring = SC.dilate(sel, 6) & ~SC.dilate(sel, 2)
            return float(np.linalg.norm(np.median(lab[sel], 0) - np.median(lab[ring], 0))) if ring.any() else 0.
        keep = [k for k in cands if k[0] >= thr and ring_de(k[3]) >= ring_min]; src = 'cand'
        if not keep:
            src = 'grow'; dl = float(self.cfg.get('pt_pad_grow_dlab', 12.)); rob = SC.robot_mask(obs, P, pad=0.02)
            base = flat & ~rob & (P[..., 1] > -0.34) & (P[..., 1] < 0.02) & (np.abs(P[..., 0]) < 0.52); seen = []
            for pc in pieces:
                c0 = P[pc][:, :2].mean(0)
                g = base & (np.linalg.norm(lab - np.median(lab[pc], 0), axis=-1) < dl) & (np.linalg.norm(P[..., :2] - c0, axis=-1) < 0.07)
                g = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
                l2, n2 = SC.label(g); ids = set(np.unique(l2[pc & g]).tolist()) - {0}
                if not ids: continue
                sel = np.isin(l2, list(ids))
                if sel.sum() < 100 or any((sel & s_).sum() > 0.8 * sel.sum() for s_ in seen): continue
                seen.append(sel); xy = P[sel][:, :2]; ext = np.percentile(xy, 97, 0) - np.percentile(xy, 3, 0)
                if not (0.04 < max(ext) < 0.12): continue
                c, yaw, sc = mirror_pose(xy); iou = _t_iou(xy, c, yaw)
                if iou >= thr and ring_de(sel) >= ring_min: keep.append((iou, int(sel.sum()), xy, sel, c, yaw, sc))
        self.log(getattr(self, 'step_now', -1), pad_ring=src, pad_ring_n=[len(cands), len(keep)],
                 pad_ring_de=[round(ring_de(k[3]), 1) for k in cands][:6], pad_ring_iou=[round(float(k[0]), 2) for k in cands][:6])
        if not keep: return None
        iou, npx, xy, sel, c, yaw, sc = max(keep, key=lambda k: k[0])
        ring = SC.dilate(sel, 3) & ~sel
        occ = float((ring & ((z > 0.03) | SC.robot_mask(obs, P, pad=0.02))).sum()) / max(int(ring.sum()), 1)
        return dict(c=c, yaw=yaw, score=sc, xy=xy, occluded=occ, n_cands=len(cands), iou=round(float(iou), 3))

    def find_pad(self, obs):
        if str(self.cfg.get('pt_pad', 'gray')) == 'flat': return self.find_pad_flat(obs)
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

    def find_t(self, obs, near=None, excl=None):
        if self.model and str(self.cfg.get('pt_pad', 'gray')) == 'flat':
            return self.find_t_model_flat(obs, near) if excl is None else self.find_t_model_flat(obs, near, excl=excl)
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
            if str(self.cfg.get('pt_pad', 'gray')) == 'flat':
                c_, yaw_, _ = mirror_pose(xy); iou = _t_iou(xy, c_, yaw_)
                if iou < float(self.cfg.get('pt_t_iou', 0.40)): continue
                key = d - iou if near is not None else -iou
            else:
                key = d if near is not None else -sel.sum()
            if best is None or key < best[0]: best = (key, xy)
        if best is None: return None
        xy = best[1]
        c, yaw, sc = mirror_pose(xy)
        return dict(c=c, yaw=yaw, score=sc, xy=xy)

    def find_t_model_flat(self, obs, near=None, iou_min=None, dmax=0.25, excl=None, zmax=0.030):
        """pt_pad=flat + MODEL DEPTH (push_T_random): find_t_rgb keys on the T's deep-red top face, which the random variant re-colours."""
        import cv2
        P = SC.cloud(obs, 'cam_head'); z = P[..., 2] - TABLE; rgb = np.asarray(obs['vision']['cam_head']['color'], np.uint8)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        G = SC.ray_plane(obs, 'cam_head', np.ones(z.shape, bool), TABLE + 0.015).reshape(*z.shape, 3)
        m = np.isfinite(P).all(-1) & (z > 0.005) & (z < zmax) & (G[..., 1] > -0.36) & (G[..., 1] < 0.05) & \
            ~SC.robot_mask(obs, P, pad=0.015)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        refs = [] if near is None else [np.asarray(r_, float)[:2] for r_ in (near if isinstance(near, list) else [near])]
        lab_, n = SC.label(m); best = None
        sels = [lab_ == i for i in range(1, n + 1)]
        split = int(self.cfg.get('pt_t_split', 0))
        if split: self._split_ids = set(); sels = self._split_oversize(sels, G, lab)
        for sel in sels:
            if sel.sum() < 60: continue
            med = np.median(lab[sel], 0); top = sel & (np.linalg.norm(lab - med, axis=-1) < float(self.cfg.get('pt_t_dlab', 12.)))
            if top.sum() < 40: continue
            xy = G[top][:, :2]; ext = np.percentile(xy, 97, 0) - np.percentile(xy, 3, 0)
            if not (0.04 < max(ext) < 0.11): continue
            c_, yaw_, _ = mirror_pose(xy); iou = _t_iou(xy, c_, yaw_)
            if iou < (float(self.cfg.get('pt_t_iou', 0.40)) if iou_min is None else iou_min): continue
            if excl is not None and float(np.linalg.norm(c_ - np.asarray(excl[0], float)[:2])) < excl[1]: continue
            d = 0. if not refs else min(float(np.linalg.norm(xy.mean(0) - r_)) for r_ in refs)
            if refs and d > dmax: continue
            key = d - iou if refs else -iou
            if best is None or key < best[0]: best = (key, xy, iou, split and id(sel) in self._split_ids)
        if best is None: return None
        c, yaw, sc = mirror_pose(best[1])
        if split: self.log(getattr(self, 'step_now', -1), t_from_split=bool(best[3]), t_iou=round(float(best[2]), 2))
        return dict(c=c, yaw=yaw, score=sc, xy=best[1])

    def _split_oversize(self, sels, G, lab):
        import cv2
        mu = np.stack([cv2.blur(lab[..., i], (3, 3)) for i in range(3)], -1)
        mu2 = np.stack([cv2.blur(lab[..., i] ** 2, (3, 3)) for i in range(3)], -1)
        spread = np.sqrt(np.maximum(mu2 - mu ** 2, 0).sum(-1)); thr = float(self.cfg.get('pt_t_split_thr', 4.0)); out = []
        for sel in sels:
            if sel.sum() < 60: continue
            xy = G[sel][:, :2]
            if max(np.percentile(xy, 97, 0) - np.percentile(xy, 3, 0)) < 0.11: out.append(sel); continue
            cut = cv2.morphologyEx((sel & (spread <= thr)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
            med = np.median(lab[sel], 0); l2, n2 = SC.label(cut)
            out += [s_ for s_ in (l2 == j for j in range(1, n2 + 1))
                    if s_.sum() >= 60 and np.linalg.norm(np.median(lab[s_], 0) - med) > float(self.cfg.get('pt_t_dlab', 12.))]
            self._split_ids.update(id(o) for o in out)
        return out

    def t_from_mask(self, obs, mask):
        """The T measured inside a SAM 3 mask: its dominant-colour pixels (the top face; CIELAB within pt_t_dlab of the
        mask's median), robot pixels removed, ray-cast onto the top-face plane 1.5 cm above the table (as
        find_t_model_flat). None unless T-sized and T-shaped (template IoU >= pt_t_iou)."""
        import cv2
        rgb = np.asarray(obs['vision']['cam_head']['color'], np.uint8); lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        P = SC.cloud(obs, 'cam_head'); m = mask & ~SC.robot_mask(obs, P, pad=0.015)
        if m.sum() < 40: return None
        med = np.median(lab[m], 0); top = m & (np.linalg.norm(lab - med, axis=-1) < float(self.cfg.get('pt_t_dlab', 12.)))
        if top.sum() < 40: return None
        xy = SC.ray_plane(obs, 'cam_head', top, TABLE + 0.015)[:, :2]; ext = np.percentile(xy, 97, 0) - np.percentile(xy, 3, 0)
        if not (0.04 < max(ext) < 0.11): return None
        c, yaw, sc = mirror_pose(xy); iou = _t_iou(xy, c, yaw)
        if iou < float(self.cfg.get('pt_t_iou', 0.40)): return None
        return dict(c=c, yaw=yaw, score=sc, xy=xy, iou=round(float(iou), 3), src='api')

    def pad_from_mask(self, obs, mask):
        """The flat target measured inside a SAM 3 mask: robot pixels removed, ray-cast onto the table plane; occlusion =
        share of the mask's border ring on a gripper or on something raised (as find_pad_flat). None unless T-sized and
        T-shaped (template IoU >= pt_pad_iou)."""
        P = SC.cloud(obs, 'cam_head'); z = P[..., 2] - TABLE; rob = SC.robot_mask(obs, P, pad=0.02); m = mask & ~rob
        if m.sum() < 150: return None
        xy = SC.ray_plane(obs, 'cam_head', m, TABLE)[:, :2]; ext = np.percentile(xy, 97, 0) - np.percentile(xy, 3, 0)
        if not (0.04 < max(ext) < 0.12): return None
        c, yaw, sc = mirror_pose(xy); iou = _t_iou(xy, c, yaw)
        if iou < float(self.cfg.get('pt_pad_iou', 0.45)): return None
        ring = SC.dilate(m, 3) & ~m
        occ = float((ring & (rob | (z > 0.03))).sum()) / max(int(ring.sum()), 1)
        return dict(c=c, yaw=yaw, score=sc, xy=xy, occluded=occ, n_cands=1, iou=round(float(iou), 3), src='api')

    def api_ground(self, obs, why):
        self.api_calls = getattr(self, 'api_calls', 0)
        if self.api_calls >= int(self.cfg.get('pt_api_max', 4)): return None, None
        from . import api_ground as AG
        self.api_calls += 1
        rgb = np.asarray(obs['vision']['cam_head']['color'], np.uint8)
        img = os.path.join(getattr(self, 'api_run', '/tmp'), 'api_imgs', f'{getattr(self, "api_episode", "ep")}_{self.api_calls}_{self.step_now}.png')
        b = AG.ask_boxes(rgb, img)
        if b is None:
            self.log(self.step_now, api=why, api_call=self.api_calls, api_ok=False); return None, None
        out = []
        for key, fn in (('t_box', self.t_from_mask), ('pad_box', self.pad_from_mask)):
            r = None
            if b[key] is not None:
                m, sc = AG.segment_box(rgb, b[key])
                r = fn(obs, m) if m is not None else None
            out.append(r)
        self.log(self.step_now, api=why, api_call=self.api_calls, api_ok=True, t_box=b['t_box'], pad_box=b['pad_box'],
                 api_t=None if out[0] is None else out[0]['c'].round(4), api_pad=None if out[1] is None else out[1]['c'].round(4))
        return out[0], out[1]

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

    def _zfb(self):
        zf = self.cfg.get('pt_t_zfb', None)
        return None if str(zf) in ('None', '', '0') or not self.model or str(self.cfg.get('pt_pad', 'gray')) != 'flat' else float(zf)

    def chunk(self, obs):
        t = self.find_t(obs, near=[self.t_guess] + ([self.t_pred] if getattr(self, 't_pred', None) is not None else []))
        if t is None and self._zfb() is not None:
            t = self.find_t_model_flat(obs, near=[self.t_guess] + ([self.t_pred] if getattr(self, 't_pred', None) is not None else []),
                                       zmax=self._zfb())
            self.log(self.step_now, t_zfb=None if t is None else t['c'].round(4), relooks=getattr(self, 'relooks', 0))
        if t is None and getattr(self, 'relooks', 0) < 2:
            self.relooks = getattr(self, 'relooks', 0) + 1; a = getattr(self, 'last_arm', 'left')
            out = np.array([-0.47 if a == 'left' else 0.47, -0.33, 0.93]) if self.relooks > 1 else \
                self.tcp(obs, a) + np.array([-0.12 if a == 'left' else 0.12, -0.08, 0.06])
            self.log(self.step_now, relook=self.relooks, arm=a)
            return [self.go(a, out, self.pose(obs, a)[3:], grip=1., step=0.012, tol=0.015, name='relook', patience=3, phase='retreat'),
                    M.Hold(1), M.Call(self.chunk, name='chunk')]
        tp_ = getattr(self, 't_pred', None)
        if t is not None and int(self.cfg.get('pt_pos_prior', 0)) and tp_ is not None:
            gate = float(self.cfg.get('pt_pos_gate', 0.050))
            path = [self.t_guess + u_ * (tp_ - self.t_guess) for u_ in np.linspace(0., 1., 9)]
            dpath = min(float(np.linalg.norm(t['c'] - q_)) for q_ in path)
            if dpath > gate:
                t2 = self.find_t_model_flat(obs, near=path, iou_min=float(self.cfg.get('pt_pos_iou', 0.25)), dmax=gate)
                if t2 is None and self._zfb() is not None:
                    t2 = self.find_t_model_flat(obs, near=path, iou_min=float(self.cfg.get('pt_pos_iou', 0.25)), dmax=gate, zmax=self._zfb())
                    self.log(self.step_now, t_zfb_path=None if t2 is None else t2['c'].round(4))
                self.log(self.step_now, pos_prior=dict(d_mm=round(dpath * 1000), alt=None if t2 is None else t2['c'].round(4), relooks=getattr(self, 'relooks', 0)))
                if t2 is not None: t = t2
                elif getattr(self, 'relooks', 0) < 2:
                    self.relooks = getattr(self, 'relooks', 0) + 1; a = getattr(self, 'last_arm', 'left')
                    out = np.array([-0.47 if a == 'left' else 0.47, -0.33, 0.93]) if self.relooks > 1 else \
                        self.tcp(obs, a) + np.array([-0.12 if a == 'left' else 0.12, -0.08, 0.06])
                    return [self.go(a, out, self.pose(obs, a)[3:], grip=1., step=0.012, tol=0.015, name='relook', patience=3, phase='retreat'),
                            M.Hold(1), M.Call(self.chunk, name='chunk')]
        self.relooks = 0
        if t is None and int(self.cfg.get('api_ground', 0)):
            at, _ = self.api_ground(obs, 'T not seen')
            if at is not None: self.log(self.step_now, api_used=['t lost']); t = at
        if t is None:
            self.log(self.step_now, abort='T not seen'); return [self.set_stage('home'), self.fast_home(rise=0.05)]
        self.t_guess = t['c']
        R, tr, fit = register(t['xy'], self.pad['xy'])
        p = t['c']
        pt = R @ p + tr; e_ang = _wrap(math.degrees(math.atan2(R[1, 0], R[0, 0]))); e_pos = float(np.linalg.norm(pt - p))
        prev = getattr(self, 'prev_plan', None)
        if int(self.cfg.get('pt_yaw_prior', 0)) and prev is not None:
            exp_ = [_wrap(prev[0] - prev[1]), _wrap(prev[0])]
            off = min(abs(_wrap(e_ang - c_)) for c_ in exp_)
            if off > float(self.cfg.get('pt_yaw_gate', 60.)):
                seeds = np.array([c_ + d_ for c_ in exp_ for d_ in (-20., -10., 0., 10., 20.)])
                R2, tr2, fit2 = register(t['xy'], self.pad['xy'], yaws=seeds, seeded=True)
                pt2 = R2 @ p + tr2; e2 = _wrap(math.degrees(math.atan2(R2[1, 0], R2[0, 0])))
                off2 = min(abs(_wrap(e2 - c_)) for c_ in exp_)
                take = off2 <= float(self.cfg.get('pt_yaw_gate', 60.)) and fit2 <= 1.5 * fit + 0.001
                self.log(self.step_now, yaw_prior=dict(meas_deg=round(e_ang, 1), exp_deg=[round(c_, 1) for c_ in exp_], refit_deg=round(e2, 1),
                                                         fit_mm=round(fit * 1000, 2), refit_mm=round(fit2 * 1000, 2), taken=bool(take)))
                if take: R, tr, fit, pt, e_ang = R2, tr2, fit2, pt2, e2; e_pos = float(np.linalg.norm(pt - p))
        am = str(self.cfg.get('pt_ang', 'icp'))
        if am != 'icp' and e_pos < 0.025 and abs(e_ang) < 20.:
            my = _wrap(self.pad['yaw'] - t['yaw'])
            if abs(_wrap(my - e_ang)) < float(self.cfg.get('pt_ang_gate', 15.)):
                e_new = my if am == 'mirror' else _wrap(e_ang + 0.5 * _wrap(my - e_ang))
                self.log(self.step_now, ang_icp=round(e_ang, 1), ang_mirror=round(my, 1)); e_ang = e_new
            else:
                self.log(self.step_now, ang_icp=round(e_ang, 1), ang_mirror=round(my, 1), ang_gate=True)
        navg = int(self.cfg.get('pt_avg', 1))
        if navg > 1 and e_pos < float(self.cfg.get('pt_avg_mm', 25.)) / 1000 and abs(e_ang) < 20.:
            self._avg = getattr(self, '_avg', []) + [(p.copy(), pt.copy(), e_ang)]
            if len(self._avg) < navg:
                self.log(self.step_now, avg_sample=[round(e_pos * 1000, 1), round(e_ang, 1)])
                return [M.Hold(int(self.cfg.get('pt_avg_hold', 2))), M.Call(self.chunk, name='chunk')]
            A_ = self._avg; self._avg = []
            p = np.median([a[0] for a in A_], 0); pt = np.median([a[1] for a in A_], 0); e_ang = float(np.median([a[2] for a in A_]))
            e_pos = float(np.linalg.norm(pt - p))
            self.log(self.step_now, avg_of=len(A_), avg=[round(e_pos * 1000, 1), round(e_ang, 1)])
        else:
            self._avg = []
        yaw = _wrap(self.pad['yaw'] - e_ang)
        self.log(self.step_now, fit_mm=round(fit * 1000, 2))
        self.log(self.step_now, t=p.round(4), t_yaw=round(yaw, 1), err_mm=round(e_pos * 1000, 1), err_deg=round(e_ang, 1),
                 tries=self.tries)
        late = self.step_now >= LATE_STEP and e_pos < LATE_POS and abs(e_ang) < LATE_ANG
        fin = int(self.cfg.get('pt_finish', 0))
        if fin:
            safe = e_pos < float(self.cfg.get('pt_safe_mm', 4.0)) / 1000 and abs(e_ang) < float(self.cfg.get('pt_safe_deg', 3.0))
            if safe or self.tries >= 8 or self.step_now >= int(self.cfg.get('pt_fin_last', 440)):
                self.log(self.step_now, finish='safe band' if safe else 'budget', err_mm=round(e_pos * 1000, 1), err_deg=round(e_ang, 1))
                return [self.set_stage('home'), self.fast_home(rise=0.05)]
        tol_p = POS_TOL if self.cfg.get('pt_tol_mm', None) is None else float(self.cfg['pt_tol_mm']) / 1000
        tol_a = ANG_TOL if self.cfg.get('pt_tol_deg', None) is None else float(self.cfg['pt_tol_deg'])
        if (tol_p, tol_a) != (POS_TOL, ANG_TOL) and e_pos < tol_p and abs(e_ang) < tol_a:
            self.log(self.step_now, tol_stop=[round(e_pos * 1000, 1), round(e_ang, 1)])
            return [self.set_stage('home'), self.fast_home(rise=0.05)]
        elif (e_pos < POS_TOL and abs(e_ang) < ANG_TOL) or late or self.tries >= 8 or self.step_now >= HOME_BY:
            return [self.set_stage('home'), self.fast_home(rise=0.05)]
        self.tries += 1
        if fin and e_pos < 0.025:
            ang_out = abs(e_ang) >= float(self.cfg.get('pt_safe_deg', 3.0))
            pos_out = e_pos >= float(self.cfg.get('pt_safe_mm', 4.0)) / 1000
            if ang_out and not pos_out:
                pt = p.copy(); self.log(self.step_now, finish_mode='angle-only')
            elif pos_out and not ang_out:
                e_ang = 0.; self.log(self.step_now, finish_mode='position-only')
            else:
                self.log(self.step_now, finish_mode='both')
        turn = float(np.clip(e_ang, -90., 90.))
        frac = 1. if abs(turn - e_ang) < 1e-6 else abs(turn / e_ang)
        step_ = frac * (pt - p); n_ = float(np.linalg.norm(step_))
        if e_pos < 0.025 and n_ > 1e-6:
            if int(self.cfg.get('pt_small_gain', 0)):
                step_ = step_ * (n_ + float(self.cfg.get('pt_sg_b', 0.0033))) / float(self.cfg.get('pt_sg_a', 0.934)) / n_
                tip = float(self.cfg.get('pt_sg_tip', 0.))
                if tip:
                    ty = math.radians(_wrap(self.pad['yaw'] - e_ang))
                    step_ = step_ + tip * np.array([math.cos(ty), math.sin(ty)])
            else:
                step_ = step_ * (1.25 * n_ + 0.004) / n_
        elif n_ > 0.10 and abs(turn - e_ang) < 1e-6:
            step_ = step_ * 1.05
        end_xy = p + step_; end_yaw = yaw + turn
        G = np.array([GRIP_AHEAD, 0.]); z_slide = TCP_Z
        if e_pos < float(self.cfg.get('pt_fine_mm', 25.)) / 1000:
            if str(self.cfg.get('pt_fine_ga', None)) not in ('None', ''): G = np.array([float(self.cfg['pt_fine_ga']), 0.])
            if str(self.cfg.get('pt_fine_slz', None)) not in ('None', ''): z_slide = TABLE + float(self.cfg['pt_fine_slz'])
            if (G[0], z_slide) != (GRIP_AHEAD, TCP_Z): self.log(self.step_now, fine_contact=[round(float(G[0]), 4), round(float(z_slide - TABLE), 4)])
        g0 = p + _rz(yaw) @ G; g1 = end_xy + _rz(end_yaw) @ G
        def reach(arm, xy): return float(np.linalg.norm(np.r_[xy, TCP_Z + 0.145] - S.SHOULDER[arm]))
        avoid = getattr(self, 'avoid_arm', None); self.avoid_arm = None
        arms = ('left', 'right') if avoid is None else tuple(a for a in ('left', 'right') if a != avoid)
        if avoid is not None: self.log(self.step_now, tilt_replan_arm=arms[0])
        arm = min(arms, key=lambda a: max(reach(a, g0), reach(a, g1)))
        rmax = float(self.cfg.get('pt_reach_max', 0.53))
        if max(reach(arm, g0), reach(arm, g1)) > rmax:
            s = float(np.clip((0. - g0[0]) / (g1[0] - g0[0]), 0.2, 0.8)) if abs(g1[0] - g0[0]) > 1e-6 else 0.5
            if self.cfg.get('pt_reach_max', None) is not None: self.log(self.step_now, reach_split=round(s, 2), reach=round(max(reach(arm, g0), reach(arm, g1)), 3))
            end_xy = p + s * (end_xy - p); end_yaw = yaw + s * turn; turn = s * turn
            g1 = end_xy + _rz(end_yaw) @ G
            arm = min(arms, key=lambda a: max(reach(a, g0), reach(a, g1)))
        across = np.r_[_rz(yaw) @ np.array([0., 1.]), 0.]
        q0 = hand(DOWN, across)
        dist = float(np.linalg.norm(end_xy - p)); fast = dist > 0.10
        n = max(1, int(math.ceil(max(abs(turn) / float(self.cfg.get('pt_leg_deg', 30.)), dist / (0.12 if fast else 0.08)))))
        self.last_arm = arm
        ops = [self.go(arm, np.r_[g0, TCP_Z + 0.06], q0, grip=1., rot=6., name='pre', patience=6),
               M.Call(lambda obs, a=dict(arm=arm, q0=q0, p=p, end_xy=end_xy, yaw=yaw, turn=turn, n=n, fast=fast, G=G, g0=g0, g1=g1, z_slide=z_slide,
                                         fine=bool(e_pos < float(self.cfg.get('pt_fine_mm', 25.)) / 1000)):
                      self.grasp_and_slide(obs, **a), name='grasp+slide')]
        self.t_pred = end_xy
        self.prev_plan = (e_ang, turn)
        self.log(self.step_now, chunk=self.tries, arm=arm, turn=round(turn, 1), g0=g0.round(3), g1=g1.round(3))
        return ops
