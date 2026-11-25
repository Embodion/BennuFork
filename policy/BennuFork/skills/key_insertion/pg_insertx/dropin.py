"""key_f20 (round 20) S2 "drop-in": let gravity and the keyhole do the last alignment (switch `key_drop`, DEFAULT 0)."""
import math
import numpy as np
from . import motion as M
from .common import DOWN, near

HELD = (0.035, 0.090)
EMPTY = 0.030


class DropIn:
    def drop_on(self):
        return str(self.cfg.get('key_drop', 0)) not in ('0', '0.0', 'False', '')

    def drop_start(self, obs):
        B = self.B; op = float(self.opening(obs, B)); late = int(self.cfg.get('key_drop_late', 262))
        if self.step_now > late or not (HELD[0] <= op <= HELD[1]) or getattr(self, 'drop_n', 0) >= int(self.cfg.get('key_drop_max', 1)):
            self.log(self.step_now, drop='skip', B_opening=round(op, 4), late=bool(self.step_now > late), n=getattr(self, 'drop_n', 0))
            return [M.Call(self.probe, name='probe')]
        self.drop_n = getattr(self, 'drop_n', 0) + 1
        gap = float(self.cfg.get('key_drop_gap', 0.06)); n = max(2, int(self.cfg.get('key_drop_steps', 4)))
        self.drop_z = float(self.tcp(obs, B)[2])
        self.log(self.step_now, drop='release', n=self.drop_n, B_opening=round(op, 4), gap=gap, steps=n,
                 tcp_above_top=round(self.drop_z - float(self.slot['top']), 4))
        return [M.Grip(B, min(1., op + gap), steps=1, phase='release'), M.Hold(n - 1),
                M.Grip(B, 0., steps=3), M.Hold(1), M.Call(self.drop_check, name='drop check')]

    def drop_check(self, obs):
        B = self.B; op = float(self.opening(obs, B)); hit = op < EMPTY
        self.log(self.step_now, drop='hit' if hit else 'miss', B_opening=round(op, 4))
        if hit:
            return self.regrip_ops(obs)
        t = self.tcp(obs, B); self.drop = float(t[2] - float(self.slot['top']))
        return [M.Call(self.probe, name='probe')]

    def regrip_ops(self, obs):
        B = self.B; self.stage = 'regrip'; top = float(self.slot['top'])
        k = np.r_[np.asarray(self.kh['k'], float)[:2], 0.]
        p = self.pose(obs, B); t = self.tcp(obs, B)
        q = near(p[3:], DOWN, np.cross(self.tau * k, DOWN))
        xy = np.asarray(self.hole[:2], float)
        zg = top + float(self.cfg.get('key_drop_grip_z', 0.020))
        ops = [M.Grip(B, float(self.cfg.get('key_drop_open', 0.45)), steps=2, phase='release')]
        j6 = float(obs['state'][f'{B}_arm_joint_state'][5]); lim = float(self.cfg.get('key_drop_j6', 0) or 0)
        flip = bool(lim > 0 and j6 > lim)
        self.log(self.step_now, regrip='start', j6=round(j6, 3), flip=flip, grip_z_above_top=round(zg - top, 4))
        c = getattr(self, 'chunk', None)
        if flip:
            for i, deg in enumerate((90., 180.)):
                ops.append(M.Move({B: M.wrist(np.r_[xy, t[2]], M.rot_z(q, deg))}, step=0.006, rot_step=6., tol=0.004, ang=3., patience=3,
                                  phase='approach', name=f'regrip flip {i + 1}', chunk=c))
            q = M.rot_z(q, 180.)
        ops += [M.Move({B: M.wrist(np.r_[xy, zg + 0.010], q)}, step=0.008, rot_step=4., tol=0.003, ang=2., patience=3, phase='approach',
                       name='regrip down', chunk=c),
                M.Move({B: M.wrist(np.r_[xy, zg], q)}, step=0.004, rot_step=3., tol=0.002, ang=1.5, patience=3, phase='approach',
                       name='regrip in', chunk=c),
                M.Grip(B, 0., steps=6), M.Hold(1), M.Call(self.regrip_check, name='regrip check')]
        return ops

    def regrip_check(self, obs):
        B = self.B; op = float(self.opening(obs, B)); t = self.tcp(obs, B)
        self.log(self.step_now, regrip='held' if HELD[0] <= op <= HELD[1] else 'not held', B_opening=round(op, 4),
                 tcp_above_top=round(float(t[2] - float(self.slot['top'])), 4), j6=round(float(obs['state'][f'{B}_arm_joint_state'][5]), 3))
        return [M.Call(self.turn, name='turn')]


class _Once(M.Op):
    """Emit ONE bounded move of `arm` toward an absolute wrist pose (n env steps), then finish - reached or not."""
    def __init__(self, arm, target, n=1, name='once', phase='approach'):
        self.arm = arm; self.t = np.asarray(target, float); self.n = int(n); self.name = name; self.phase = phase; self.sent = False

    def step(self, obs):
        if self.sent: self.done = True; return None
        self.sent = True
        from pg_agent.skills import _move
        pose = np.asarray(obs['state'][f'{self.arm}_ee_pose'], float)
        return _move(self.arm, pose, self.t, self.phase, step_size=0.006, rot_step=2., steps=self.n)


class RingWalk:
    """key_f20 `key_rwalk` (DEFAULT 0, needs key_firm): find the keyhole by touch when the first descent does not go in."""
    PX_PER_MM = 3.0

    def walk_on(self):
        return str(self.cfg.get('key_rwalk', 0)) not in ('0', '0.0', 'False', '')

    def walk_start(self, obs):
        B = self.B; k = np.asarray(self.kh['k'], float)[:2]; k = k / max(np.linalg.norm(k), 1e-9); n = np.array([-k[1], k[0]])
        s_ = float(self.cfg.get('key_rwalk_step', 0.0015)); a_ = float(self.cfg.get('key_rwalk_across', 0.002) or 0)
        self.w_s, self.w_a = s_, a_; self.w_offs = [(0., 0.)]; self.w_class = None
        self.w_k, self.w_nrm = k, n; self.w_i = 0; self.w_zf = None; self.w_slid = 0.; self.w_ref = None
        self.w_lagthr = float(self.cfg.get('key_rwalk_lag', 0.0006) or 0)
        self.w_adapt = str(self.cfg.get('key_rwalk_adapt', 0)) not in ('0', '0.0', 'False', ''); self.w_zfe = None; self.w_hist = []
        self.w_z0 = float(self.slot['top']) + float(self.drop)
        self.w_xy_est = np.asarray(self.xy0, float); self.w_xy = self.w_xy_est.copy()
        if self.step_now > int(self.cfg.get('key_rwalk_late', 262)):
            self.log(self.step_now, walk='skip: late'); return [M.Call(self.probe, name='probe')]
        self.log(self.step_now, walk='start', step_mm=round(s_ * 1e3, 2), across_mm=round(a_ * 1e3, 2), z_touch_est=round(self.w_z0, 4))
        return [M.Call(self.walk_begin, name='walk begin')]

    def seat_check(self, obs, xy, z_goal):
        """key_f20 `key_seat` (DEFAULT 0): press until the cavity floor is FELT instead of to an estimated depth."""
        from .slide_sense import ring_shift
        B = self.B; t = self.tcp(obs, B)
        r = ring_shift(self.s_ref, np.asarray(obs['vision'][f'cam_{B}_wrist']['color'])); dy, ncc = r['dy'], r['ncc']
        gap = float(t[2] - z_goal)
        felt = dy is None or dy >= int(self.cfg.get('key_seat_px', 4)) or ncc < 0.6
        more = bool(not felt and gap < 0.002 and self.s_n < int(self.cfg.get('key_seat_n', 5)) and self.step_now < 284)
        self.log(self.step_now, seat=self.s_n, dy=dy, ncc=ncc, gap_mm=round(gap * 1e3, 2), floor_felt=bool(felt), more=more)
        if not more:
            return self.check_deep(obs, xy, z_goal)
        self.s_n += 1; z2 = float(z_goal) - 0.003
        return [self.go(B, np.r_[np.asarray(xy, float), z2], self.q_low, step=0.003, tol=0.0015, name='B seat', patience=2),
                M.Call(lambda o, xy_=xy, zz=z2: self.seat_check(o, xy_, zz), name='seat check')]

    def walk_adapt(self, tz, x, slide_now, cap):
        """key_f20 `key_rwalk_adapt` (DEFAULT 0): choose every next spot from the touch just made, not from a plan fixed at the first touch, and keep the face height honest while the key slides."""
        s_ = self.w_s; d = float(self.w_zfe - tz); cls = 'deep' if d >= float(self.cfg.get('key_rwalk_split2', 0.003)) else 'face'
        if cls == 'face': self.w_zfe = tz
        else: self.w_zfe = float(self.w_zfe) - slide_now
        self.w_hist.append((x, cls)); sg = 1. if cls == 'face' else -1.
        seen = lambda c: sum(1 for h in self.w_hist if abs(h[0] - c) < 1e-4)
        cand = x + sg * s_
        if seen(cand) >= 2:
            cand = x + sg * 0.5 * s_
            if seen(cand) >= 1: cand = None
        if cand is not None and abs(cand) > 5 * s_ + 1e-6: cand = None
        if cand is not None and len(self.w_offs) < cap and self.w_i + 1 == len(self.w_offs): self.w_offs = list(self.w_offs) + [(cand, 0.)]
        self.log(self.step_now, walk='adapt', cls=cls, below_face_mm=round(d * 1e3, 1), slide_mm=round(slide_now * 1e3, 1),
                 face_z=round(float(self.w_zfe), 4), next_mm=None if cand is None else round(cand * 1e3, 2))

    def _wmove(self, xyz, name, n=1):
        """one short hand move, exactly one decision of n env steps (a blocked press must not be repeated)"""
        return _Once(self.B, M.wrist(np.asarray(xyz, float), self.q_low), n, name)

    def walk_begin(self, obs):
        """start one guarded descent at the current spot (the hand is above it)"""
        from .slide_sense import ring_patch
        B = self.B; r = ring_patch(np.asarray(obs['vision'][f'cam_{B}_wrist']['color']))
        if r is not None: self.w_ref = r; self.w_base = 0
        elif self.w_ref is None:
            self.log(self.step_now, walk='no ring patch'); return [M.Call(self.probe, name='probe')]
        else: self.w_base = getattr(self, 'w_last_dy', 0) or 0
        self.w_cmd = float(self.tcp(obs, B)[2]); self.w_lagprev = 0.
        if self.w_i == 0: self.w_zstop = self.w_z0 - float(self.cfg.get('key_rwalk_first', 0.009))
        elif self.w_zf is None: self.w_zstop = self.w_z1 - 0.007
        elif self.w_adapt: self.w_zstop = self.w_zfe - float(self.cfg.get('key_rwalk_later', 0.009))
        else: self.w_zstop = self.w_zf - 0.007
        return self.walk_down(obs)

    def walk_down(self, obs):
        self.w_cmd = max(self.w_zstop, self.w_cmd - float(self.cfg.get('key_rwalk_inc', 0.002)))
        return [self._wmove(np.r_[self.w_xy, self.w_cmd], 'walk down'), M.Call(self.walk_read, name='walk read')]

    def walk_read(self, obs):
        from .slide_sense import ring_shift
        B = self.B; t = self.tcp(obs, B); first = self.w_i == 0
        r = ring_shift(self.w_ref, np.asarray(obs['vision'][f'cam_{B}_wrist']['color'])); dy, ncc = r['dy'], r['ncc']; self.w_last_dy = dy
        px = int(self.cfg.get('key_rwalk_px', 4)); lag = float(t[2]) - float(self.w_cmd)
        slid = dy is None or (dy - self.w_base) >= px or ncc < float(self.cfg.get('key_rwalk_ncc', 0.6))
        felt = bool(not first and self.w_lagthr > 0 and (lag >= 0.001 or (lag >= self.w_lagthr and self.w_lagprev >= self.w_lagthr)))
        self.w_lagprev = lag; touch = bool(slid or felt)
        off = self.w_offs[self.w_i]
        zref = self.w_zfe if (self.w_adapt and self.w_zfe is not None) else self.w_zf
        depth = None if zref is None else float(zref - t[2])
        self.log(self.step_now, walk=self.w_i, off_mm=[round(off[0] * 1e3, 1), round(off[1] * 1e3, 1)], dy=dy, ncc=ncc, base=self.w_base,
                 tcp_z=round(float(t[2]), 4), lag_mm=round(lag * 1e3, 2), depth_mm=None if depth is None else round(depth * 1e3, 1),
                 blocked=touch, slid=bool(slid), felt=felt)
        if not touch:
            if self.w_cmd > self.w_zstop + 1e-6:
                return self.walk_down(obs)
            zc = zref if zref is not None else (self.w_z0 if first else self.w_z1 + 0.004)
            self.xy0 = np.asarray(self.w_xy, float)
            self.log(self.step_now, walk='entered', tries=self.w_i + 1, off_mm=[round(off[0] * 1e3, 1), round(off[1] * 1e3, 1)],
                     contact_z=round(float(zc), 4), calibrated=bool(self.w_zf is not None), slid_mm=round(self.w_slid * 1e3, 1))
            if self.drop_on():
                return [M.Call(self.drop_start, name='drop')]
            z = float(zc) - 0.035
            self.log(self.step_now, deep_press_z=round(z, 5), slot_top=round(float(self.slot['top']), 5))
            nxt = self.check_deep
            if str(self.cfg.get('key_seat', 0)) not in ('0', '0.0', 'False', ''):
                from .slide_sense import ring_patch
                r0 = ring_patch(np.asarray(obs['vision'][f'cam_{B}_wrist']['color']))
                if r0 is not None: self.s_ref = r0; self.s_n = 0; nxt = self.seat_check
                else: self.log(self.step_now, seat='no ring patch')
            return [self.go(B, np.r_[self.w_xy, z], self.q_low, step=0.003, tol=0.002, name='B insert', patience=3),
                    M.Call(lambda o, xy_=self.w_xy, zz=z: nxt(o, xy_, zz), name='check depth')]
        slide_now = 0. if dy is None else max(0., float(dy - self.w_base)) / (1000. * self.PX_PER_MM)
        self.w_slid += slide_now
        s_, a_ = self.w_s, self.w_a; plan = lambda L: [[round(o[0] * 1e3, 1), round(o[1] * 1e3, 1)] for o in L]
        cap = max(1, int(self.cfg.get('key_rwalk_n', 8)))
        if first:
            self.w_z1 = float(t[2]); self.w_offs = [(0., 0.), (-float(self.cfg.get('key_rwalk_ref', 0.008)), 0.)]
            self.log(self.step_now, walk='first touch', depth_past_est_mm=round(float(self.w_z0 - t[2]) * 1e3, 1))
        elif self.w_i == 1:
            self.w_zf = float(t[2]); d = float(self.w_zf - self.w_z1)
            if self.w_adapt:
                self.w_zfe = self.w_zf; c0 = 'face' if d < float(self.cfg.get('key_rwalk_split', 0.002)) else 'deep'
                self.w_class = 'face' if c0 == 'face' else 'in-then-stop'; self.w_hist = [(0., c0)]
                nxt = [((s_ if c0 == 'face' else -s_), 0.)]
            elif d < float(self.cfg.get('key_rwalk_split', 0.002)):
                self.w_class = 'face'; f_ = float(self.cfg.get('key_rwalk_fstep', 0.0015))
                nxt = [(f_, 0.), (2 * f_, 0.), (3 * f_, 0.), (4 * f_, 0.)] + ([(f_, a_), (f_, -a_)] if a_ > 0 else []) + [(5 * f_, 0.)]
            else:
                self.w_class = 'in-then-stop'; nxt = [(-s_, 0.)]
            self.w_offs = list(self.w_offs[:2]) + nxt[:max(0, cap - 2)]
            self.log(self.step_now, walk='face reference', first_below_face_mm=round(d * 1e3, 1), cls=self.w_class, plan_mm=plan(self.w_offs[2:]))
        elif self.w_adapt:
            self.walk_adapt(float(t[2]), float(off[0]), slide_now, cap)
        elif self.w_class == 'in-then-stop' and self.w_i == 2:
            high = bool(float(t[2]) >= self.w_zf - 0.0015)
            nxt = [(0.001, 0.), (0.002, 0.)] if high else [(-2 * s_, 0.), (-3 * s_, 0.), (-4 * s_, 0.)]
            self.w_offs = list(self.w_offs[:3]) + nxt[:max(0, cap - 3)]
            self.log(self.step_now, walk='second touch', high=high, plan_mm=plan(self.w_offs[3:]))
        self.w_i += 1
        spent = self.w_slid > float(self.cfg.get('key_rwalk_slide_max', 0.010))
        if self.w_i >= len(self.w_offs) or spent or self.step_now > int(self.cfg.get('key_rwalk_give', 268)):
            self.log(self.step_now, walk='give up', tries=self.w_i, slid_mm=round(self.w_slid * 1e3, 1), spent=bool(spent))
            return [M.Call(self.turn, name='turn')]
        o = self.w_offs[self.w_i]; self.w_xy = self.w_xy_est + o[0] * self.w_k + o[1] * self.w_nrm
        up = (self.w_z1 + 0.008) if self.w_zf is None else (self.w_zf + float(self.cfg.get('key_rwalk_lift', 0.003)))
        far = float(np.linalg.norm(self.w_xy - np.asarray(t[:2], float))) > 0.005 or self.w_zf is None
        return [self._wmove(np.r_[np.asarray(t[:2], float), max(up, float(t[2]))], 'walk lift', 2 if self.w_zf is None else 1),
                self._wmove(np.r_[self.w_xy, max(up, float(t[2]))], 'walk shift', 2 if far else 1), M.Call(self.walk_begin, name='walk begin')]
