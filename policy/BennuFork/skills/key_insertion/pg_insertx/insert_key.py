import math
import numpy as np
from pg_agent import robot as S
from . import motion as M, scene as SC
from .common import Base, DOWN, side, other, hand, near, look_tcp, down_camera_hand
from .dropin import DropIn, RingWalk

X = np.array([1., 0., 0.]); Z = np.array([0., 0., 1.])


def yaw_q(q, deg): return M.rot_z(q, deg)


class InsertKey(DropIn, RingWalk, Base):
    def plan(self, obs, step):
        self.stage = 'look'
        slot = SC.find_slot(obs); key = SC.find_key(obs, exclude_xy=None if slot is None else np.asarray(slot['centroid'][:2]))
        slot = self.slot_const(slot, step)
        if key is None and slot is not None:
            key = self.api_find_key(obs, slot, step)
        kh = SC.keyhole(obs, 'cam_head', slot['centroid'][:2], slot['top'], radius=0.03) if slot is not None else None
        self.log(step, key=None if key is None else np.asarray(key['centroid']), key_u=None if key is None else key['shape']['u'],
                 key_t=None if key is None else key['shape']['t'], key_len=None if key is None else key['shape']['length'],
                 slot=None if slot is None else np.asarray(slot['centroid']), slot_top=None if slot is None else slot['top'],
                 keyhole=None if kh is None else kh['centre'], keyway=None if kh is None else kh['k'])
        if key is None or slot is None:
            self.log(step, abort='key or slot not found'); self.script.push(self.fast_home()); return
        self.key, self.slot, self.kh = key, slot, kh
        sh = key['shape']; u = np.r_[sh['u'], 0.]; t = np.r_[sh['t'], 0.]
        A = side(key['centroid'][0]); B = other(A); self.A, self.B = A, B
        sB = 1. if B == 'right' else -1.
        self.ring_r = float(np.clip(0.5 * sh['width_bow'] + 0.001, 0.008, 0.011))
        pinch = np.asarray(sh['bow_tip']) + sh['u'] * 0.033
        qA = hand(DOWN, t)
        tcp = np.r_[pinch, sh['top'] + 0.001]
        yaw_now = math.degrees(math.atan2(u[1], u[0])); yaw_goal = math.degrees(math.atan2(0., -sB))
        dyaw = (yaw_goal - yaw_now + 180.) % 360. - 180.
        self.qA_meet = yaw_q(qA, dyaw)
        self.tA_meet = np.array([-sB * 0.095, -0.19, 0.93])
        qL = down_camera_hand(np.r_[kh['k'], 0.] if kh is not None else X); tL = look_tcp(qL, np.r_[kh['centre'] if kh is not None else slot['centroid'][:2], slot['top']], 0.11)
        self.script.push(self.set_stage('pick'),
                         self.go2({A: (tcp + [0, 0, 0.06], qA), B: (tL, qL)}, step=0.012, rot=5., name='A pregrasp + B look'),
                         M.Hold(1), M.Call(self.refine_hole, name='refine hole'),
                         self.go(A, tcp, qA, step=0.004, tol=0.003, name='A descend', patience=3),
                         M.Grip(A, 0., steps=10), M.Hold(6),
                         self.go(A, tcp + [0, 0, 0.02], qA, step=0.004, name='A lift slow'),
                         self.go(A, tcp + [0, 0, 0.07], qA, step=0.008, name='A lift'),
                         M.Call(self.to_meet, name='to meet'))

    def api_find_key(self, obs, slot, step):
        if str(self.cfg.get('api_findkey', 0)) in ('0', 'False', ''):
            return None
        try:
            import os
            from pg_api import configure
            from .api_insert import ask_key_box
            from .sam3ex import sam3_ex as X
            from .rgb_geom import KEY_REST_TOP
            rgb = np.asarray(obs['vision']['cam_head']['color'])
            d = os.environ.get('PG_AGENT_RUN_DIR') or '/tmp'
            configure(d, f'insertx_key_ep{self.ep_i:02d}')
            box = ask_key_box(rgb, f'{d}/api/findkey_ep{self.ep_i:02d}_{step:03d}.png',
                              purpose='insertx_api_findkey')
            if box is None:
                self.log(step, api_findkey='no box'); return None
            m = None
            for v in X.query(rgb, boxes=[box]).values():
                for det in v:
                    m = det['mask']; break
                if m is not None:
                    break
            if m is None or m.sum() < 20:
                self.log(step, api_findkey='no mask'); return None
            zt = SC.TABLE_Z + KEY_REST_TOP
            xy = SC.ray_plane(obs, 'cam_head', m, zt)[:, :2]
            if len(xy) < 20:
                self.log(step, api_findkey='too few projected points'); return None
            pts = np.c_[xy, np.full(len(xy), zt)]
            shape = SC.key_shape(pts)
            lo, hi = 0.055, 0.065
            if not (lo <= float(shape['length']) <= hi):
                self.log(step, api_findkey='length out of band', length=round(float(shape['length']), 4))
                return None
            if np.linalg.norm(np.median(xy, 0) - np.asarray(slot['centroid'][:2])) < 0.07:
                self.log(step, api_findkey='too close to the slot'); return None
            self.log(step, api_findkey='found', box=[round(b, 1) for b in box], px=int(m.sum()),
                     xy=[round(float(x), 4) for x in np.median(xy, 0)], length=round(float(shape['length']), 4))
            return dict(centroid=np.r_[np.median(xy, 0), zt], points=pts, shape=shape,
                        top=zt, n=int(len(xy)), half_lengths=[float(shape['length']) / 2])
        except Exception as exc:
            self.log(step, api_findkey_error=f'{type(exc).__name__}: {exc}'[:200])
            return None

    SLOT_TOP_CONST = 0.82049

    def slot_const(self, slot, step):
        """Replace the measured slot top with the observed constant (switch `slot_top_const`, default OFF)."""
        if slot is None or str(self.cfg.get('slot_top_const', 0)) in ('0', 'False', ''):
            return slot
        meas = float(slot['top'])
        slot = dict(slot); slot['top'] = float(self.SLOT_TOP_CONST)
        self.log(step, slot_top_measured=round(meas, 5), slot_top_used=self.SLOT_TOP_CONST,
                 slot_top_bias_mm=round((meas - self.SLOT_TOP_CONST) * 1000, 2))
        return slot

    def refine_hole(self, obs):
        B = self.B; self.save_view(obs, 'holelook')
        kh = SC.keyhole(obs, f'cam_{B}_wrist', self.kh['centre'] if self.kh is not None else self.slot['centroid'][:2], float(self.slot['top']),
                        radius=0.015, drop=0.004) if self.slot is not None else None
        ok = kh is not None and (self.kh is None or np.linalg.norm(kh['centre'] - self.kh['centre']) < 0.006)
        if ok and self.kh is not None and kh['k'] @ self.kh['k'] < 0.9: ok = False
        self.log(self.step_now, hole_close=None if kh is None else kh['centre'], k_close=None if kh is None else kh['k'],
                 r_close=None if kh is None else kh['radius'], n=None if kh is None else kh['n'], used=bool(ok))
        if ok: self.kh = kh
        self.k_close_ok = bool(ok)
        return None

    def to_meet(self, obs):
        A, B = self.A, self.B; sB = 1. if B == 'right' else -1.
        self.stage = 'meet'; self.log(self.step_now, A_opening=self.opening(obs, A))
        aB = -sB * X
        qB = hand(aB, Z); self.qB_h = qB
        stage_B = self.tA_meet + sB * np.array([0.10, 0., 0.]) - [0, 0, 0.01]
        return [self.go2({A: (self.tA_meet, self.qA_meet), B: (stage_B, qB)}, step=0.009, rot=3.5, name='A to meet, B stage'),
                M.Hold(2), M.Call(self.handover, name='measure + handover')]

    def handover(self, obs):
        A, B = self.A, self.B; sB = 1. if B == 'right' else -1.
        self.stage = 'handover'
        tA = self.tcp(obs, A); u0 = np.array([-sB, 0., 0.])
        Pc = SC.cloud(obs, 'cam_head'); P = Pc[~SC.robot_mask(obs, Pc)]; d = P - tA
        sel = (np.linalg.norm(d, axis=1) < 0.07) & (d[:, 2] > -0.045) & (d[:, 2] < 0.012) & (d @ u0 < 0.045)
        kp = P[sel]; w = u0; tip = None
        if len(kp) >= 15:
            c = kp.mean(0); ev, evec = np.linalg.eigh(np.cov((kp - c).T)); w = evec[:, 2]
            if w @ u0 < 0: w = -w
            if w @ u0 < 0.75 or abs(w[2]) > 0.57: w = u0
            s_ = (kp - c) @ w; tip = c + w * float(np.percentile(s_, 1))
        if tip is None:
            tip = tA - u0 * 0.035 - [0, 0, 0.002]
        kthick = float(np.clip(self.key['shape']['top'] - SC.TABLE_Z, 0.006, 0.012))
        up = np.array([0., 0., 1.]) - w * w[2]; up /= np.linalg.norm(up)
        bow = tip + w * 0.0065 - up * 0.5 * kthick
        qB = hand(w, up)
        self.log(self.step_now, key_pts=int(len(kp)), key_axis=w, bow_tip=tip, bow=bow, A_tcp=tA)
        self.bow0 = bow; self.qB_take = qB
        sh = self.key['shape']; tw = np.r_[sh['t'], 0.]
        sigma = 1. if np.dot(M.axes(hand(DOWN, tw))[1], tw) > 0 else -1.
        teeth = sigma * M.axes(self.qA_meet)[1]
        bB = np.cross(*M.axes(qB)[:2]); self.tau = 1. if np.dot(teeth, bB) > 0 else -1.
        self.log(self.step_now, teeth=teeth, tau=self.tau)
        return [self.go(B, bow - 0.06 * w, qB, step=0.010, tol=0.004, name='B pre'),
                self.go(B, bow - 0.02 * w, qB, step=0.006, tol=0.003, name='B in fast', patience=3),
                self.go(B, bow, qB, step=0.003, tol=0.002, name='B in', patience=3),
                M.Grip(B, 0., steps=10), M.Hold(4),
                M.Call(lambda o: self.log(self.step_now, B_opening=self.opening(o, B)), name='log'),
                M.Grip(A, 1., steps=6, phase='release'), M.Hold(3),
                self.go(A, tA + [0, 0, 0.06], self.pose(obs, A)[3:], step=0.010, name='A up', patience=3),
                M.Call(self.to_hole, name='to keyhole')]

    def to_hole(self, obs):
        B = self.B; self.stage = 'insert'
        self.log(self.step_now, B_opening=self.opening(obs, B))
        kh = self.kh
        if kh is None:
            c = np.asarray(self.slot['centroid'][:2]); kh = dict(centre=c, k=np.array([1., 0.])); self.log(self.step_now, keyhole='fallback: slot centre')
        k = np.r_[kh['k'], 0.]
        c = (self.tau * k)[:3]; c_fin = np.cross(c, DOWN); qB = M.frame(DOWN, c_fin)
        top = float(self.slot['top']); ctr = np.asarray(kh['centre'])
        tB = self.tcp(obs, B); qB0 = self.pose(obs, B)[3:]
        L = self.key['shape']['length']; drop_ = L - 0.008
        above = np.r_[ctr, top + drop_ + 0.025]; press = np.r_[ctr, top + drop_ - 0.040]
        from pg_agent.controller import slerp
        mids = [(tB + (above - tB) * f + np.array([0, 0, 0.04 * np.sin(np.pi * f)]), slerp(qB0, qB, f)) for f in (0.33, 0.66)]
        self.log(self.step_now, tau=self.tau, above=above, keyway=k)
        self.hole = np.r_[ctr, top]; self.n_corr = 0
        A = self.A; sB = 1. if B == 'right' else -1.
        aV = np.array([sB, 0., 0.]); qV = M.frame(aV, np.array([0., sB, 0.]))
        tV = look_tcp(qV, np.r_[ctr, top + 0.05], 0.20)
        self.log(self.step_now, A_view=tV)
        def both(t_, q_, tA, qA, **kw):
            return M.Move({B: M.wrist(t_, q_), A: M.wrist(tA, qA)}, chunk=getattr(self, 'chunk', None), **kw)
        tA0 = self.tcp(obs, A); qA0 = self.pose(obs, A)[3:]
        tA1 = np.r_[0.5 * (tA0[:2] + tV[:2]), max(tA0[2], tV[2]) + 0.03]
        from pg_agent.controller import slerp
        return [both(mids[0][0], mids[0][1], tA1, slerp(qA0, qV, 0.5), step=0.012, rot_step=4.5, tol=0.008, patience=5, phase='carry', name='B arc 1 + A'),
                both(mids[1][0], mids[1][1], tV, qV, step=0.012, rot_step=4.5, tol=0.008, patience=5, phase='carry', name='B arc 2 + A view'),
                self.go(B, above, qB, step=0.012, rot=4., name='B over hole', patience=5),
                M.Hold(2), M.Call(self.correct_key, name='correct')]

    def key_in_hand(self, obs, arm):
        """The hanging key (head depth, robot removed): axis w (bow -> blade) and blade tip, or None."""
        t = self.tcp(obs, arm); kp = []
        for cam in ('cam_head', f'cam_{self.A}_wrist'):
            Pc = SC.cloud(obs, cam); P = Pc[~SC.robot_mask(obs, Pc)]; d = P - t
            m = (np.linalg.norm(d[:, :2], axis=1) < 0.05) & (d[:, 2] < 0.0) & (d[:, 2] > -0.085) & (P[:, 2] > float(self.slot['top']) + 0.004)
            kp.append(P[m])
        kp = np.concatenate(kp)
        if len(kp) < 15: return None
        c = kp.mean(0); ev, evec = np.linalg.eigh(np.cov((kp - c).T)); w = evec[:, 2]
        if w[2] > 0: w = -w
        s_ = (kp - c) @ w; tip = c + w * float(np.percentile(s_, 99))
        lowest = kp[kp[:, 2] < np.percentile(kp[:, 2], 4)].mean(0)
        w2 = lowest - t; w2 /= np.linalg.norm(w2)
        thin = ev[2] > 6. * max(ev[1], 1e-12)
        return dict(w=w if thin else (w2 if w2[2] < -0.7 else w), tip=tip if thin else (lowest if w2[2] < -0.7 else tip), n=int(len(kp)), w_pca=w,
                    thin=bool(thin))

    def correct_key(self, obs):
        """The key slips in B's pads while the hand pitches down (ik6o: 30-40 deg off vertical over the hole). Rotate the
        hand about its closing axis until the measured key axis points down, then put the measured tip over the hole."""
        B = self.B; self.stage = 'align'; self.save_view(obs, 'align')
        k = self.key_in_hand(obs, B); pose = self.pose(obs, B); q = pose[3:]
        if k is None:
            self.log(self.step_now, align='key not seen'); return self.lower_ops(obs, q)
        w = k['w']; c = M.axes(q)[1]
        wp = w - c * (w @ c); wp /= max(np.linalg.norm(wp), 1e-9); dn = DOWN - c * (DOWN @ c); dn /= np.linalg.norm(dn)
        ang = math.degrees(math.atan2(np.cross(wp, dn) @ c, wp @ dn))
        tilt = math.degrees(math.acos(np.clip(-w[2], -1., 1.)))
        self.log(self.step_now, key_tilt=round(tilt, 1), turn_about_closing=round(ang, 1), tip=k['tip'], n=k['n'], corr=self.n_corr,
                 w=k['w'], w_pca=k['w_pca'])
        visible = abs(c[0]) > 0.7
        if abs(ang) > 3. and self.n_corr < 2 and visible:
            self.n_corr += 1
            R = S.axis_angle_quaternion(c, math.radians(ang)); q1 = S.quat_multiply(R, q)
            tcp = self.tcp(obs, B)
            return [M.Move({B: M.wrist(tcp, q1)}, step=0.004, rot_step=3., tol=0.003, ang=2., patience=4, phase='approach', name='align', chunk=getattr(self, 'chunk', None)),
                    M.Hold(2), M.Call(self.correct_key, name='correct')]
        err = self.hole[:2] - k['tip'][:2]
        t0 = self.tcp(obs, B); Lk = self.key['shape']['length'] - 0.004
        off = np.asarray(k['w'], float)[:2] * Lk
        if np.linalg.norm(off) > 0.006: off = off / np.linalg.norm(off) * 0.006
        tcp = np.r_[self.hole[:2] - off, t0[2]]
        self.log(self.step_now, tip_err=err, tip_shift=-off)
        return [M.Move({B: M.wrist(tcp, q)}, step=0.003, rot_step=2., tol=0.002, ang=2., patience=3, phase='approach', name='tip over hole', chunk=getattr(self, 'chunk', None))] + \
            self.lower_ops(obs, q, xy=tcp[:2], tip_drop=float(t0[2] - k['tip'][2]))

    def lower_ops(self, obs, q, xy=None, tip_drop=None):
        B = self.B; tcp = self.tcp(obs, B); xy = tcp[:2] if xy is None else np.asarray(xy, float)
        self.drop = tip_drop if tip_drop is not None else self.key['shape']['length'] - 0.002
        self.q_low = q; self.xy0 = xy; self.k_probe = 0
        z_above = float(self.slot['top']) + 0.003 + self.drop
        nxt = self.step_search if str(self.cfg.get('key_step_ins', 0)) not in ('0', 'False', '') else self.probe
        if self.drop_on(): nxt = self.drop_start
        if self.walk_on(): nxt = self.walk_start
        return [self.go(B, np.r_[xy, z_above], q, step=0.007, tol=0.002, name='B lower fast', patience=3),
                M.Call(nxt, name='probe')]

    SS_OFFS = ((0., 0.), (-0.0025, 0.), (0.0025, 0.), (-0.005, 0.), (0.005, 0.), (0., 0.003), (0., -0.003))
    SS_INC = 0.003

    def _bimg(self, obs):
        return np.asarray(obs['vision'][f'cam_{self.B}_wrist']['color'])

    def step_search(self, obs):
        from .slide_sense import ring_patch
        self.ss_ref = ring_patch(self._bimg(obs))
        if self.ss_ref is None:
            self.log(self.step_now, step_ins='no ring patch - original probe'); return self.probe(obs)
        self.ss_i = 0; self.ss_contact = None; self.ss_z0 = float(self.slot['top']) + self.drop
        self.log(self.step_now, step_ins='start', ring_rows=self.ss_ref['rows'], z_touch=round(self.ss_z0, 4))
        return self.ss_try(obs)

    def ss_try(self, obs):
        B = self.B; q = self.q_low; k = np.r_[self.kh['k'], 0.][:2]; n = np.array([-k[1], k[0]])
        if self.ss_i == 0 and self.step_now > 262:
            z = self.ss_z0 - 0.035; self.log(self.step_now, step_ins='late - one deep press', deep_press_z=round(z, 4))
            return [self.go(B, np.r_[self.xy0, z], q, step=0.003, tol=0.002, name='B insert', patience=3),
                    M.Call(lambda o, xy_=self.xy0, zz=z: self.check_deep(o, xy_, zz), name='check depth')]
        if self.ss_i >= len(self.SS_OFFS) or self.step_now > 262:
            self.log(self.step_now, step_ins='give up', tries=self.ss_i)
            return [M.Call(self.turn, name='turn')]
        da, dn = self.SS_OFFS[self.ss_i]; xy = self.xy0 + da * k + dn * n
        if self.ss_contact is None: zs = [self.ss_z0 + 0.002 - self.SS_INC * j for j in range(1, 7)]
        else: zs = [self.ss_contact - 0.0015 - self.SS_INC * j for j in range(0, 3)]
        z_hover = (self.ss_z0 if self.ss_contact is None else self.ss_contact) + 0.002
        self.ss_xy = xy; self.ss_zs = zs; self.ss_j = 0
        ops = [self.go(B, np.r_[xy, z_hover], q, step=0.003, tol=0.0015, name='ss hover', patience=2)]
        if self.ss_i > 0: ops.append(M.Call(self.ss_reref, name='ss reref'))
        return ops + [M.Call(self.ss_press, name='ss press')]

    def ss_reref(self, obs):
        from .slide_sense import ring_patch
        r = ring_patch(self._bimg(obs))
        if r is not None: self.ss_ref = r
        return None

    def ss_press(self, obs):
        z = self.ss_zs[self.ss_j]
        return [self.go(self.B, np.r_[self.ss_xy, z], self.q_low, step=0.002, tol=0.0012, name='ss inc', patience=2),
                M.Call(self.ss_check, name='ss check')]

    def ss_check(self, obs):
        from .slide_sense import ring_shift
        B = self.B; t = self.tcp(obs, B); r = ring_shift(self.ss_ref, self._bimg(obs))
        dy, ncc = r['dy'], r['ncc']
        blocked = dy is None or dy >= int(self.cfg.get('key_ss_px', 5)) or ncc < float(self.cfg.get('key_ss_ncc', 0.7))
        self.press_frame(obs, f'ss{self.ss_i}_{self.ss_j}')
        self.log(self.step_now, ss_try=self.ss_i, ss_inc=self.ss_j, ss_dy=dy, ss_ncc=ncc, ss_tcp_z=round(float(t[2]), 4), blocked=bool(blocked))
        if blocked:
            self.ss_contact = float(t[2]); self.ss_i += 1
            return [M.Call(self.ss_try, name='ss next')]
        self.ss_j += 1
        if self.ss_j < len(self.ss_zs):
            return [M.Call(self.ss_press, name='ss press')]
        zc = self.ss_contact if self.ss_contact is not None else self.ss_z0
        z = zc - 0.035
        self.log(self.step_now, step_ins='entered', ss_try=self.ss_i, deep_press_z=round(z, 4))
        return [self.go(B, np.r_[self.ss_xy, z], self.q_low, step=0.003, tol=0.002, name='B insert', patience=3),
                M.Call(lambda o, xy_=self.ss_xy, zz=z: self.check_deep(o, xy_, zz), name='check depth')]

    def probe(self, obs):
        B = self.B; q = self.q_low; k = np.r_[self.kh['k'], 0.][:2]; n = np.array([-k[1], k[0]])
        offs = [np.zeros(2), 0.0005 * k, -0.0005 * k, 0.0005 * n, -0.0005 * n, 0.001 * k, 0.001 * n, -0.001 * n]
        if self.cfg.get('key_fwalk'):
            s_ = float(self.cfg.get('key_fwalk_step', 0.0015)); o0 = float(self.cfg.get('key_fwalk_start', -0.003))
            offs = [(o0 + s_ * j) * k for j in range(int(self.cfg.get('key_fwalk_n', 6)))]
        i = self.k_probe
        if i >= len(offs) or self.step_now > (276 if self.cfg.get('key_late') else 262):
            self.log(self.step_now, probe='give up', tries=i)
            if self.cfg.get('key_gup_retry') and getattr(self, 'probe_retry', 0) == 0 and self.step_now < 268:
                self.probe_retry = 1
                return [M.Call(self.direct_align, name='re-align after give-up')]
            return [M.Call(self.turn, name='turn')]
        xy = self.xy0 + offs[i]; top = float(self.slot['top'])
        z_touch = top + self.drop
        return [self.go(B, np.r_[xy, z_touch + 0.002], q, step=0.003, tol=0.0015, name='probe xy', patience=2),
                self.go(B, np.r_[xy, z_touch - 0.004], q, step=0.002, tol=0.0015, name='probe press', patience=2),
                M.Call(lambda o, xy_=xy, zt=z_touch: self.probe_check(o, xy_, zt), name='probe check')]

    def check_deep(self, obs, xy, z_goal):
        """In = the hand got within 8 mm of the press goal (the tip ~1 cm above the cavity floor or lower)."""
        B = self.B; t = self.tcp(obs, B); gap = float(t[2] - z_goal); n = getattr(self, 'n_jam', 0)
        self.press_frame(obs, f'deep{n}')
        self.log(self.step_now, lowered_tcp=t, above_goal=round(gap, 4), jam=n)
        if gap < 0.008 or n >= 2 or self.step_now > (284 if self.cfg.get('key_late') else 268):
            sweep = self.api_resting(obs, xy, z_goal)
            return sweep if sweep else [M.Call(self.turn, name='turn')]
        self.n_jam = n + 1; k = np.r_[self.kh['k'], 0.][:2]
        xy2 = np.asarray(xy) - 0.0015 * (n + 1) * k
        return [self.go(B, np.r_[np.asarray(xy), t[2] + 0.003], self.q_low, step=0.003, tol=0.0015, name='back up', patience=2),
                self.go(B, np.r_[xy2, t[2] + 0.003], self.q_low, step=0.002, tol=0.0015, name='shift', patience=2),
                self.go(B, np.r_[xy2, z_goal], self.q_low, step=0.003, tol=0.002, name='B insert', patience=3),
                M.Call(lambda o, xy_=xy2, zz=z_goal: self.check_deep(o, xy_, zz), name='check depth')]

    def press_frame(self, obs, tag):
        if not self.cfg.get('press_frames'):
            return
        self.save_view(obs, f'press{tag}')
        self.log(self.step_now, press_frame=tag, press_arm=self.B,
                 press_tcp=[round(float(x), 4) for x in self.tcp(obs, self.B)])

    def probe_check(self, obs, xy, z_touch):
        B = self.B; t = self.tcp(obs, B); went = z_touch - float(t[2])
        self.press_frame(obs, f'probe{self.k_probe}')
        self.log(self.step_now, probe=self.k_probe, xy=xy, below_touch=round(went, 4))
        if went > 0.0036:
            if self.cfg.get('key_blind_search') and not getattr(self, 'blind_done', False):
                self.blind_done = True
                return self.blind_search(obs, xy, z_touch)
            z = float(self.slot['top']) - 0.035 + self.drop
            self.log(self.step_now, deep_press_z=round(z, 5), slot_top=round(float(self.slot['top']), 5))
            return [self.go(B, np.r_[xy, z], self.q_low, step=0.003, tol=0.002, name='B insert', patience=3),
                    M.Call(lambda o, xy_=xy, zz=z: self.check_deep(o, xy_, zz), name='check depth')]
        self.k_probe += 1
        return [M.Call(self.probe, name='probe')]

    def api_resting(self, obs, xy, z_goal):
        if str(self.cfg.get('api_insert', 0)) in ('0', 'False', ''):
            return None
        if getattr(self, 'api_asked', False) or getattr(self, 'blind_done', False):
            return None
        self.api_asked = True
        try:
            import os
            from pg_api import configure
            from .api_insert import ask_inserted, tip_view
            rgb = np.asarray(obs['vision'][f'cam_{self.B}_wrist']['color'])
            d = os.environ.get('PG_AGENT_RUN_DIR') or '/tmp'
            configure(d, f'insertx_key_ep{self.ep_i:02d}')
            png = f'{d}/api/insert_ep{self.ep_i:02d}_{self.step_now:03d}.png'
            ans = ask_inserted(tip_view(rgb), slot_depth_cm=11.0, out_png=png, purpose='insertx_api_insert')
        except Exception as exc:
            self.log(self.step_now, api_insert_error=f'{type(exc).__name__}: {exc}'[:200])
            return None
        state = (ans or {}).get('state')
        conf = (ans or {}).get('confidence')
        self.log(self.step_now, api_insert=state, api_conf=conf, api_reason=(ans or {}).get('reason', '')[:120])
        if state != 'resting' or conf != 'high':
            return None
        self.blind_done = True
        z_touch = float(self.slot['top']) + self.drop
        return self.blind_search(obs, xy, z_touch)

    def blind_search(self, obs, xy, z_touch):
        """BLIND along-keyway search (switch key_blind_search, default off)."""
        B = self.B; k = np.r_[self.kh['k'], 0.][:2]
        base = np.asarray(xy, float); z_deep = float(self.slot['top']) - 0.035 + self.drop
        left = 300 - int(self.step_now) - 25
        n_off = max(0, min(4, left // 15))
        order = (-0.002, 0.002, -0.004, 0.004)
        self.log(self.step_now, blind_budget_steps=left, blind_offsets=n_off)
        ops = []
        for dv in order[:n_off]:
            xy2 = base + dv * k
            ops += [self.go(B, np.r_[base, z_touch + 0.002], self.q_low, step=0.003, tol=0.002, name='blind lift', patience=2),
                    self.go(B, np.r_[xy2, z_touch + 0.002], self.q_low, step=0.002, tol=0.0015, name='blind shift', patience=2),
                    self.go(B, np.r_[xy2, z_deep], self.q_low, step=0.003, tol=0.002, name='blind insert', patience=2),
                    M.Call(lambda o, d=dv, xy_=xy2: self.blind_check(o, d, xy_), name='blind check')]
        ops += [self.go(B, np.r_[base, z_deep], self.q_low, step=0.003, tol=0.002, name='B insert', patience=3),
                M.Call(lambda o, xy_=base, zz=z_deep: self.check_deep(o, xy_, zz), name='check depth')]
        return ops

    def blind_check(self, obs, dv, xy):
        """Log how far the hand got at this offset. The deepest press wins by physics - no decision is taken here, so a wrong
        reading cannot send the controller down a wrong branch."""
        z_deep = float(self.slot['top']) - 0.035 + self.drop
        gap = float(self.tcp(obs, self.B)[2] - z_deep)
        self.log(self.step_now, blind_offset_mm=round(dv * 1000, 1), blind_gap=round(gap, 4), blind_step=self.step_now)
        return None

    def turn(self, obs):
        B = self.B; self.stage = 'turn'
        p = self.pose(obs, B); q1 = yaw_q(p[3:], -60.); t = S.tcp_position(p)
        lim = float(self.cfg.get('key_j6turn', 0) or 0); j6 = float(obs['state'][f'{B}_arm_joint_state'][5])
        if lim > 0 and not getattr(self, 'j6_regrip', False):
            self.log(self.step_now, turn_j6=round(j6, 3))
            if j6 > lim and self.step_now <= int(self.cfg.get('key_j6turn_late', 252)):
                self.j6_regrip = True; c = getattr(self, 'chunk', None); q = p[3:]
                self.log(self.step_now, j6_regrip='start', j6=round(j6, 3))
                return [M.Grip(B, float(self.cfg.get('key_drop_open', 0.45)), steps=2, phase='release'),
                        M.Move({B: M.wrist(t, M.rot_z(q, 90.))}, step=0.004, rot_step=6., tol=0.004, ang=3., patience=3, phase='approach', name='j6 flip 1', chunk=c),
                        M.Move({B: M.wrist(t, M.rot_z(q, 180.))}, step=0.004, rot_step=6., tol=0.003, ang=2., patience=3, phase='approach', name='j6 flip 2', chunk=c),
                        M.Grip(B, 0., steps=4), M.Hold(1),
                        M.Call(lambda o: self.log(self.step_now, j6_regrip='closed', B_opening=round(float(self.opening(o, B)), 4),
                                                  j6=round(float(o['state'][f'{B}_arm_joint_state'][5]), 3)), name='log'),
                        M.Call(self.turn, name='turn')]
        return [M.Move({B: M.wrist(t, q1)}, step=0.004, rot_step=6., tol=0.003, ang=3., patience=4, phase='push', name='B turn', chunk=getattr(self, 'chunk', None)),
                M.Call(lambda o: self.log(self.step_now, turned_tcp=self.tcp(o, B)), name='log'), M.Hold(25)]


class InsertKeyPendulum(InsertKey):
    """Single arm, no handover: pinch the bow ring at its centre across its width from above. The key's mass centre lies
    ~1.4 cm toward the blade, so once lifted it swings about the closing axis and hangs blade-down below the fingertips,
    teeth along the closing axis. Turn the hand about the vertical so the teeth point along the keyway, lower over the
    round hole until the tip stops on the cavity floor, turn -60 deg. (The two-arm handover dropped the key: pinched on
    the shaft it drooped about A's pads, pinched next to the ring the pads sat on the ring's curved edge, ik2/ik3.)"""

    def plan(self, obs, step):
        self.stage = 'look'
        slot = SC.find_slot(obs); key = SC.find_key(obs, exclude_xy=None if slot is None else np.asarray(slot['centroid'][:2]))
        kh = SC.keyhole(obs, 'cam_head', slot['centroid'][:2], slot['top'], radius=0.03) if slot is not None else None
        self.log(step, key=None if key is None else np.asarray(key['centroid']), key_u=None if key is None else key['shape']['u'],
                 key_t=None if key is None else key['shape']['t'], key_len=None if key is None else key['shape']['length'],
                 slot=None if slot is None else np.asarray(slot['centroid']), keyhole=None if kh is None else kh['centre'],
                 keyway=None if kh is None else kh['k'])
        if key is None or slot is None:
            self.log(step, abort='key or slot not found'); self.script.push(self.fast_home()); return
        if kh is None:
            kh = dict(centre=np.asarray(slot['centroid'][:2]), k=np.array([1., 0.])); self.log(step, keyhole='fallback: slot centre')
        self.key, self.slot, self.kh = key, slot, kh
        sh = key['shape']; t = np.r_[sh['t'], 0.]
        ring_r = float(np.clip(0.5 * sh['width_bow'] + 0.001, 0.008, 0.011))
        ring = np.asarray(sh['bow_tip']) + sh['u'] * (ring_r + 0.002)
        tcp_pick = np.r_[ring, sh['top'] + 0.001]
        top = float(slot['top']); hole = np.asarray(kh['centre'], float); k = np.r_[kh['k'], 0.]
        L = sh['length'] + 0.004
        drop = L - ring_r
        best = None
        for arm in ('left', 'right'):
            qp = hand(DOWN, t); qi = M.frame(DOWN, k)
            r = max(S.wrist_reach(arm, S.wrist_from_tcp(tcp_pick + [0, 0, 0.07], qp)),
                    S.wrist_reach(arm, S.wrist_from_tcp(np.r_[hole, top + drop + 0.015], qi)))
            if best is None or r < best[0]: best = (r, arm)
        A = best[1]; self.A = A
        qA = hand(DOWN, t); sigma = 1. if np.dot(M.axes(qA)[1], t) > 0 else -1.
        qI = M.frame(DOWN, sigma * k)
        self.log(step, arm=A, reach=round(best[0], 3), ring=ring, drop=drop, sigma=sigma)
        above = np.r_[hole, top + drop + 0.015]; press = np.r_[hole, top + drop - 0.012]
        self.script.push(self.set_stage('pick'),
                         self.go(A, tcp_pick + [0, 0, 0.06], qA, grip=1., rot=5., name='pregrasp'),
                         self.go(A, tcp_pick, qA, step=0.004, tol=0.003, name='descend', patience=3),
                         M.Grip(A, 0., steps=10), M.Hold(6),
                         self.go(A, tcp_pick + [0, 0, 0.02], qA, step=0.003, name='lift slow'),
                         self.go(A, tcp_pick + [0, 0, 0.08], qA, step=0.005, name='lift'),
                         M.Hold(8, phase='wait'),
                         M.Call(lambda o: self.log(self.step_now, hang=self.hanging(o, A), opening=self.opening(o, A)), name='check'),
                         self.set_stage('carry'),
                         self.go(A, np.r_[hole, max(tcp_pick[2] + 0.08, above[2] + 0.02)], qI, step=0.006, rot=3., name='carry', patience=5),
                         self.go(A, above, qI, step=0.004, tol=0.002, name='over hole', patience=4),
                         M.Hold(4, phase='wait'),
                         self.set_stage('insert'),
                         self.go(A, press, qI, step=0.002, tol=0.002, name='lower', patience=3),
                         M.Call(lambda o: self.log(self.step_now, lowered_tcp=self.tcp(o, A), hang=self.hanging(o, A)), name='log'),
                         M.Call(lambda o: self.turn_arm(o, A), name='turn'))

    def hanging(self, obs, arm):
        """Key points below the fingertips (head depth): count and vertical extent - a hanging key reaches ~4 cm below them."""
        t = self.tcp(obs, arm); P = SC.cloud(obs, 'cam_head').reshape(-1, 3); d = P - t
        m = (np.linalg.norm(d[:, :2], axis=1) < 0.03) & (d[:, 2] < -0.014) & (d[:, 2] > -0.08)
        return dict(n=int(m.sum()), low=round(float(d[m, 2].min()), 4) if m.any() else None)

    def turn_arm(self, obs, arm):
        self.stage = 'turn'; p = self.pose(obs, arm); q1 = yaw_q(p[3:], -60.)
        return [M.Move({arm: np.r_[p[:3], q1]}, step=0.004, rot_step=3., tol=0.003, ang=3., patience=4, phase='push', name='turn'),
                M.Call(lambda o: self.log(self.step_now, turned_tcp=self.tcp(o, arm)), name='log'), M.Hold(25)]


class InsertKeySide(InsertKey):
    """Handover v3 (no finger conflicts, no droop):
      A pinches the key END TO END (closing along its 6.3 cm length - the jaws open 8.8 cm), lifts it flat and turns it so
      the key lies along +-y at the meeting point; B comes in from its side horizontally (perpendicular to the key) with its
      jaws closing vertically through the bow ring's flat faces, its fingertip centre 5 mm past the ring centre; A opens;
      B rolls its wrist 90 deg about its approach so the key hangs blade-down (teeth stay along B's approach), turns the
      teeth onto the keyway, lowers the tip onto the round hole (close-look estimate), probes, turns -60 deg.
    (v2 - A on the shaft, B along the key - drooped about A's pads and B's fingertips caught A's finger bodies.)"""

    def plan(self, obs, step):
        self.stage = 'look'
        slot = SC.find_slot(obs); key = SC.find_key(obs, exclude_xy=None if slot is None else np.asarray(slot['centroid'][:2]))
        kh = SC.keyhole(obs, 'cam_head', slot['centroid'][:2], slot['top'], radius=0.03) if slot is not None else None
        self.log(step, key=None if key is None else np.asarray(key['centroid']), key_u=None if key is None else key['shape']['u'],
                 key_t=None if key is None else key['shape']['t'], key_len=None if key is None else key['shape']['length'],
                 slot=None if slot is None else np.asarray(slot['centroid']), keyhole=None if kh is None else kh['centre'],
                 keyway=None if kh is None else kh['k'])
        if key is None or slot is None:
            self.log(step, abort='key or slot not found'); self.script.push(self.fast_home()); return
        if kh is None: kh = dict(centre=np.asarray(slot['centroid'][:2]), k=np.array([1., 0.]))
        self.key, self.slot, self.kh = key, slot, kh
        sh = key['shape']; u = np.r_[sh['u'], 0.]
        A = side(key['centroid'][0]); B = other(A); self.A, self.B = A, B; sB = 1. if B == 'right' else -1.
        tipb = np.asarray(sh['bow_tip']) - sh['u'] * 0.002; tipl = np.asarray(sh['blade_tip']) + sh['u'] * 0.002
        self.L_true = float(np.linalg.norm(tipl - tipb)); mid = 0.5 * (tipb + tipl)
        mid = mid + (np.asarray(sh['bow_centre']) - mid) @ np.array([-sh['u'][1], sh['u'][0]]) * np.array([-sh['u'][1], sh['u'][0]])
        qA = hand(DOWN, u); tcp = np.r_[mid, sh['top'] + 0.003]
        self.tcpA0, self.qA0 = tcp, qA
        self.ring_s = float((np.asarray(sh['bow_tip']) - 0.002 * sh['u'] + sh['u'] * 0.0097 - mid) @ sh['u'])
        from .common import down_camera_hand
        qL = down_camera_hand(np.r_[kh['k'], 0.]); tL = look_tcp(qL, np.r_[kh['centre'], slot['top']], 0.11)
        self.log(step, A=A, pinch=mid, L_true=self.L_true, ring_s=self.ring_s)
        self.script.push(self.set_stage('pick'),
                         self.go2({A: (tcp + [0, 0, 0.06], qA), B: (tL, qL)}, step=0.012, rot=5., name='A pregrasp + B look'),
                         M.Hold(1), M.Call(self.refine_hole, name='refine hole'),
                         self.go(A, tcp + [0, 0, 0.015], qA, step=0.008, tol=0.004, name='A descend fast', patience=3),
                         self.go(A, tcp, qA, step=0.004, tol=0.003, name='A descend', patience=3),
                         M.Grip(A, 0., steps=10), M.Hold(4),
                         self.go(A, tcp + [0, 0, 0.02], qA, step=0.004, name='A lift slow'),
                         self.go(A, tcp + [0, 0, 0.07], qA, step=0.008, name='A lift'),
                         M.Call(self.side_meet, name='to meet'))

    def side_meet(self, obs):
        A, B = self.A, self.B; sB = 1. if B == 'right' else -1.; self.stage = 'meet'
        self.log(self.step_now, A_opening=self.opening(obs, A))
        sh = self.key['shape']; u0 = np.r_[sh['u'], 0.]; t0 = np.r_[sh['t'], 0.]
        aB = np.array([-sB, 0., 0.])
        k = np.r_[self.kh['k'], 0.]
        best = None
        for uy in (1., -1.):
            ugoal = np.array([0., uy, 0.]); dyaw = math.degrees(math.atan2(ugoal[1], ugoal[0]) - math.atan2(u0[1], u0[0]))
            dyaw = (dyaw + 180.) % 360. - 180.
            R = S.axis_angle_quaternion(Z, math.radians(dyaw)); from pg_agent.rigid import rotation as rot_
            t1 = rot_(R) @ t0; tau = 1. if t1 @ aB > 0 else -1.
            a_ins = tau * k
            score = (a_ins[0] * sB > 0.2, abs(dyaw))
            if best is None or score < best[0]: best = (score, dyaw, ugoal, tau, a_ins)
        _, dyaw, ugoal, self.tau, self.a_ins = best
        self.qA_meet = M.rot_z(self.pose(obs, A)[3:], dyaw)
        self.u_meet = ugoal
        tA = np.array([-sB * 0.03, -0.17, 0.95])
        self.tA_meet = tA
        kthick = float(np.clip(sh['top'] - SC.TABLE_Z, 0.006, 0.012))
        self.grab_off = 0.012
        ringc = tA + ugoal * (-0.5 * self.L_true + 0.0097); grab = ringc + ugoal * self.grab_off - np.array([0., 0., 0.003 + 0.5 * kthick])
        qB = hand(aB, Z); self.qB_take = qB; self.grab0 = grab
        self.log(self.step_now, dyaw=round(dyaw, 1), u_meet=ugoal, tau=self.tau, a_ins=self.a_ins, grab=grab)
        return [self.go2({A: (tA, self.qA_meet), B: (grab - 0.08 * aB, qB)}, step=0.010, rot=4., name='A to meet, B stage'),
                M.Hold(2), M.Call(self.side_take, name='take')]

    def side_take(self, obs):
        A, B = self.A, self.B; self.stage = 'take'
        tA = self.tcp(obs, A); u = self.u_meet; Ps = []
        for cam in ('cam_head', f'cam_{B}_wrist'):
            Pc = SC.cloud(obs, cam); P_ = Pc[~SC.robot_mask(obs, Pc)]; d_ = P_ - tA
            Ps.append(P_[(np.abs(d_ @ u) < 0.045) & (np.abs(d_[:, 0]) < 0.02) & (d_[:, 2] > -0.03) & (d_[:, 2] < 0.01)])
        P = np.concatenate(Ps); d = P - tA; sel = np.ones(len(P), bool)
        grab = self.grab0.copy()
        if sel.sum() >= 15:
            kp = P[sel]; ztop = float(np.percentile(kp[:, 2], 90))
            kthick = float(np.clip(self.key['shape']['top'] - SC.TABLE_Z, 0.006, 0.012))
            L = self.L_true; grab = tA + u * (-0.5 * L + 0.0097 + self.grab_off); grab[0] = float(np.median(kp[:, 0])); grab[2] = ztop - 0.5 * kthick
            self.log(self.step_now, key_pts=int(sel.sum()), grab=grab)
        else:
            self.log(self.step_now, key_pts=int(sel.sum()), grab='model', est=grab)
        qB = self.qB_take; aB = M.axes(qB)[0]
        return [self.go(B, grab - 0.06 * aB, qB, step=0.010, tol=0.004, name='B pre'),
                self.go(B, grab, qB, step=0.004, tol=0.002, name='B in', patience=3),
                M.Grip(B, 0., steps=10), M.Hold(4),
                M.Call(lambda o: self.log(self.step_now, B_opening=self.opening(o, B)), name='log'),
                M.Grip(A, 1., steps=6, phase='release'), M.Hold(2),
                self.go(A, tA + np.array([(1. if A == 'right' else -1.) * 0.08, -0.03, 0.04]), self.pose(obs, A)[3:], step=0.010, name='A back', patience=3),
                M.Call(self.side_insert, name='to keyhole')]

    def side_insert(self, obs):
        B = self.B; self.stage = 'insert'
        self.log(self.step_now, B_opening=self.opening(obs, B))
        pose = self.pose(obs, B); q0 = pose[3:]; aB, cB = M.axes(q0)[:2]; u = self.u_meet
        best = None
        for sg in (1., -1.):
            qr = S.quat_multiply(S.axis_angle_quaternion(aB, sg * math.pi / 2), q0)
            from pg_agent.rigid import rotation as rot_
            Rr = rot_(qr) @ rot_(q0).T; dn = Rr @ u
            if best is None or dn[2] < best[0]: best = (dn[2], qr, Rr)
        _, qr, Rr = best
        a_now = M.axes(qr)[0]; yaw = math.degrees(math.atan2(self.a_ins[1], self.a_ins[0]) - math.atan2(a_now[1], a_now[0]))
        yaw = (yaw + 180.) % 360. - 180.; qI = M.rot_z(qr, yaw)
        self.drop = self.L_true - 0.0097 - self.grab_off
        top = float(self.slot['top']); ctr = np.asarray(self.kh['centre'])
        above = np.r_[ctr, top + self.drop + 0.02]
        tB = self.tcp(obs, B)
        from pg_agent.controller import slerp
        mids = [(tB + (above - tB) * f + np.array([0, 0, 0.04 * np.sin(np.pi * f)]), slerp(q0, qI, f)) for f in (0.33, 0.66)]
        self.hole = np.r_[ctr, top]; self.n_corr = 0; self.q_low = qI
        self.log(self.step_now, roll_dn=round(float(best[0]), 3), yaw=round(yaw, 1), above=above, a_final=M.axes(qI)[0])
        return [self.go(B, mids[0][0], mids[0][1], step=0.010, rot=3., name='B arc 1', patience=5),
                self.go(B, mids[1][0], mids[1][1], step=0.010, rot=3., name='B arc 2', patience=5),
                self.go(B, above, qI, step=0.008, rot=3., name='B over hole', patience=5),
                M.Hold(3), M.Call(self.side_align, name='align')]

    def side_align(self, obs):
        """Measure the hanging key (head + B's wrist camera) and put its tip over the round hole (no tilt correction: B's
        jaws hold the ring's flat faces; the residual tilt is folded into the tip offset)."""
        B = self.B; self.stage = 'align'; self.save_view(obs, 'align')
        t = self.tcp(obs, B); pts = []
        for cam in ('cam_head', f'cam_{B}_wrist', f'cam_{self.A}_wrist'):
            Pc = SC.cloud(obs, cam); P = Pc[~SC.robot_mask(obs, Pc)]; d = P - t
            m = (np.linalg.norm(d[:, :2], axis=1) < 0.035) & (d[:, 2] < -0.008) & (d[:, 2] > -0.08) & (P[:, 2] > float(self.slot['top']) + 0.004)
            pts.append(P[m])
        kp = np.concatenate(pts); q = self.pose(obs, B)[3:]
        xy = self.hole[:2].copy(); drop = self.drop
        if len(kp) >= 20:
            low = kp[kp[:, 2] < np.percentile(kp[:, 2], 5)].mean(0)
            off = low[:2] - t[:2]
            if np.linalg.norm(off) < 0.012: xy = self.hole[:2] - off
            drop = float(t[2] - low[2]) if 0.03 < t[2] - low[2] < 0.07 else drop
            self.log(self.step_now, n=int(len(kp)), tip=low, tip_off=off, drop=round(drop, 4))
        else:
            self.log(self.step_now, n=int(len(kp)), align='key not seen')
        return self.lower_ops(obs, q, xy=xy, tip_drop=drop)


class InsertKeyUpright(InsertKeySide):
    """Handover v4: A (end-to-end pinch, which needs no friction once the key stands on its lower pad) pitches the key upright
    at the meeting point - its hand ends horizontal, pointing +y; B comes in from its side horizontally with its jaws closing
    through the ring's flat faces just below the bow, A opens and backs off; B carries the key hanging blade-down (held
    above its mass centre, gravity keeps it vertical - B never has to rotate it: in v3 the key turned ~140 deg in B's pads
    during B's roll, ik21o/ik22o), turns the teeth onto the keyway, lowers, probes, turns -60 deg."""

    def side_meet(self, obs):
        """Choose (key direction at the meeting, A's pitch sign, B's approach) so that A's hand ends forward/inward, B can grip
        the ring's faces from its side or from the front, and B's hand at the keyhole (teeth along the keyway) does not point
        back at the robot or out past its own shoulder."""
        A, B = self.A, self.B; sB = 1. if B == 'right' else -1.; sA = -sB; self.stage = 'meet'
        self.log(self.step_now, A_opening=self.opening(obs, A))
        sh = self.key['shape']; u0 = np.r_[sh['u'], 0.]; t0 = np.r_[sh['t'], 0.]; k = np.r_[self.kh['k'], 0.]
        from pg_agent.rigid import rotation as rot_
        q_now = self.pose(obs, A)[3:]; best = None
        for ugoal in (np.array([1., 0., 0.]), np.array([-1., 0., 0.]), np.array([0., 1., 0.]), np.array([0., -1., 0.])):
            dyaw = math.degrees(math.atan2(ugoal[1], ugoal[0]) - math.atan2(u0[1], u0[0])); dyaw = (dyaw + 180.) % 360. - 180.
            Ry = rot_(S.axis_angle_quaternion(Z, math.radians(dyaw))); q1 = M.rot_z(q_now, dyaw)
            b = np.cross(*M.axes(q1)[:2])
            for sg in (1., -1.):
                qp = S.quat_multiply(S.axis_angle_quaternion(b, sg * math.pi / 2), q1); Rr = rot_(qp) @ rot_(q1).T
                if (Rr @ ugoal)[2] > -0.9: continue
                aA = M.axes(qp)[0]; t_up = Rr @ (Ry @ t0); n_up = Rr @ Z
                for aB in (np.array([-sB, 0., 0.]), np.array([0., 1., 0.])):
                    if abs(aB @ n_up) > 0.3: continue
                    tau = 1. if t_up @ aB > 0 else -1.; a_ins = tau * k
                    cost = (2. if aA[1] < -0.5 else 0.) + (1. if aA @ np.array([sA, 0., 0.]) > 0.5 else 0.) \
                        + (2. if a_ins[1] < -0.5 else 0.) + (2. if a_ins[0] * sB > 0.5 else 0.) + 0.003 * abs(dyaw)
                    if best is None or cost < best[0]: best = (cost, dyaw, ugoal, q1, qp, t_up, n_up, aB, tau, a_ins)
        cost, dyaw, ugoal, q1, qp, t_up, n_up, aB, tau, a_ins = best
        self.q_up, self.t_up, self.tau, self.a_ins = qp, t_up, tau, a_ins
        tA = np.array([0., -0.17, 0.93]); self.tA_meet = tA
        L = self.L_true; ringc = tA + np.array([0., 0., 0.5 * L - 0.0097])
        grab = ringc - np.array([0., 0., 0.003]); qB = hand(aB, n_up); self.qB_take = qB; self.grab0 = grab
        self.drop = float((ringc[2] - 0.003) - (tA[2] - 0.5 * L))
        self.log(self.step_now, cost=round(cost, 2), dyaw=round(dyaw, 1), u_meet=ugoal, a_up=M.axes(qp)[0], aB=aB, tau=tau, a_ins=a_ins,
                 grab=grab, drop=round(self.drop, 4))
        return [self.go(A, tA, q1, step=0.010, rot=4., name='A to meet'),
                self.go2({A: (tA, qp), B: (grab - 0.08 * aB, qB)}, step=0.008, rot=3., name='A upright + B stage'),
                M.Hold(2), M.Call(self.up_take, name='take')]

    def up_take(self, obs):
        A, B = self.A, self.B; self.stage = 'take'
        tA = self.tcp(obs, A); Ps = []
        for cam in ('cam_head', f'cam_{B}_wrist'):
            Pc = SC.cloud(obs, cam); P_ = Pc[~SC.robot_mask(obs, Pc)]; d_ = P_ - tA
            Ps.append(P_[(np.linalg.norm(d_[:, :2], axis=1) < 0.02) & (np.abs(d_[:, 2]) < 0.04)])
        P = np.concatenate(Ps); grab = self.grab0.copy()
        if len(P) >= 15:
            grab[:2] = np.median(P[:, :2], 0); self.log(self.step_now, key_pts=int(len(P)), key_xy=grab[:2], key_top=float(np.percentile(P[:, 2], 98)))
        else:
            self.log(self.step_now, key_pts=int(len(P)), grab='model')
        qB = self.qB_take; aB = M.axes(qB)[0]; aA = M.axes(self.pose(obs, A)[3:])[0]
        return [self.go(B, grab - 0.06 * aB, qB, step=0.010, tol=0.004, name='B pre'),
                self.go(B, grab, qB, step=0.004, tol=0.002, name='B in', patience=3),
                M.Grip(B, 0., steps=10), M.Hold(4),
                M.Call(lambda o: self.log(self.step_now, B_opening=self.opening(o, B)), name='log'),
                M.Grip(A, 1., steps=6, phase='release'), M.Hold(2),
                self.go(A, tA - 0.08 * aA, self.pose(obs, A)[3:], step=0.010, name='A back', patience=3),
                M.Call(self.up_insert, name='to keyhole')]

    def up_insert(self, obs):
        B = self.B; self.stage = 'insert'
        self.log(self.step_now, B_opening=self.opening(obs, B))
        q0 = self.pose(obs, B)[3:]; a_now = M.axes(q0)[0]
        yaw = math.degrees(math.atan2(self.a_ins[1], self.a_ins[0]) - math.atan2(a_now[1], a_now[0])); yaw = (yaw + 180.) % 360. - 180.
        qI = M.rot_z(q0, yaw)
        top = float(self.slot['top']); ctr = np.asarray(self.kh['centre'])
        above = np.r_[ctr, top + self.drop + 0.02]; tB = self.tcp(obs, B)
        mid = np.r_[0.5 * (tB[:2] + above[:2]), max(tB[2], above[2]) + 0.02]
        from pg_agent.controller import slerp
        self.hole = np.r_[ctr, top]; self.q_low = qI
        self.log(self.step_now, yaw=round(yaw, 1), above=above, a_final=M.axes(qI)[0])
        return [self.go(B, mid, slerp(q0, qI, 0.5), step=0.008, rot=3., name='B carry', patience=5),
                self.go(B, above, qI, step=0.008, rot=3., name='B over hole', patience=5),
                M.Hold(3), M.Call(self.side_align, name='align')]


class InsertKeyDroopTest(InsertKey):

    def plan(self, obs, step):
        self.stage = 'look'
        slot = SC.find_slot(obs); key = SC.find_key(obs, exclude_xy=None if slot is None else np.asarray(slot['centroid'][:2]))
        if key is None: self.log(step, abort='key not found'); return
        sh = key['shape']; t = np.r_[sh['t'], 0.]; A = side(key['centroid'][0])
        d = float(self.cfg.get('key_pinch', 0.033)); dz = float(self.cfg.get('key_dz', 0.001))
        pinch = np.asarray(sh['bow_tip']) + sh['u'] * d; qA = hand(DOWN, t); tcp = np.r_[pinch, sh['top'] + dz]
        self.log(step, A=A, pinch=pinch, d=d, top=sh['top'], length=sh['length'])
        self.script.push(self.go(A, tcp + [0, 0, 0.06], qA, step=0.012, rot=5., name='pregrasp'),
                         self.go(A, tcp, qA, step=0.004, tol=0.003, name='descend', patience=3),
                         M.Grip(A, 0., steps=10), M.Hold(6),
                         self.go(A, tcp + [0, 0, 0.15], qA, step=0.010, name='lift'),
                         M.Hold(10), M.Call(lambda o: self.log(self.step_now, lifted=self.tcp(o, A), opening=self.opening(o, A)), name='log'),
                         M.Hold(40))


class InsertKeyDirect(InsertKey):
    """Handover v5 (key_mode=direct, demo-like and fast): A pinches the shaft next to the bow ring (as v2) and lifts the key only ~7 cm with NO turn; B, already waiting behind the bow, comes in along the key's own axis (bow -> blade points away from the robot on the table: B's hand points forward) and pinches the ring through its thickness; A lets go and rises; B pitches down + yaws the teeth onto the keyway on the way to the hole."""
    chunk = 2

    def plan(self, obs, step):
        self.stage = 'look'
        slot = SC.find_slot(obs); key = SC.find_key(obs, exclude_xy=None if slot is None else np.asarray(slot['centroid'][:2]))
        kh = SC.keyhole(obs, 'cam_head', slot['centroid'][:2], slot['top'], radius=0.03) if slot is not None else None
        self.log(step, key=None if key is None else np.asarray(key['centroid']), key_u=None if key is None else key['shape']['u'],
                 key_t=None if key is None else key['shape']['t'], key_len=None if key is None else key['shape']['length'],
                 slot=None if slot is None else np.asarray(slot['centroid']), slot_top=None if slot is None else slot['top'],
                 keyhole=None if kh is None else kh['centre'], keyway=None if kh is None else kh['k'])
        if key is None or slot is None:
            self.log(step, abort='key or slot not found'); self.script.push(self.fast_home()); return
        self.key, self.slot, self.kh = key, slot, kh
        sh = key['shape']; u = np.r_[sh['u'], 0.]; t = np.r_[sh['t'], 0.]
        A = side(key['centroid'][0]); B = other(A); self.A, self.B = A, B
        self.u0 = u
        dp = float(self.cfg.get('key_pinch', 0.033))
        pinch = np.asarray(sh['bow_tip']) + sh['u'] * dp
        qA = hand(DOWN, t); self.qA_meet = qA
        tcp = np.r_[pinch, sh['top'] + float(self.cfg.get('key_dz', 0.001))]
        self.z_pick = float(tcp[2])
        bow_xy = np.asarray(sh['bow_tip']) + sh['u'] * (dp - 0.0265)
        shift = np.array([-np.sign(bow_xy[0]) * max(0., abs(bow_xy[0]) - 0.10), max(0., -0.17 - bow_xy[1])])
        lift = np.r_[pinch + shift, sh['top'] + 0.15]; self.tA_lift = lift
        kthick = float(np.clip(sh['top'] - SC.TABLE_Z, 0.006, 0.012))
        sgB = 1. if B == 'right' else -1.; yaw = 0.
        if sgB * u[0] > -0.10:
            ux = -0.10 * sgB; ug = np.array([ux, math.sqrt(1. - ux * ux), 0.])
            yaw = math.degrees(math.atan2(ug[1], ug[0]) - math.atan2(u[1], u[0])); yaw = (yaw + 180.) % 360. - 180.
        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); Rz = np.array([[cy, -sy], [sy, cy]])
        u = np.r_[Rz @ u[:2], 0.]; self.u0 = u
        qA_l = M.rot_z(qA, yaw) if yaw else qA; self.qA_meet = qA_l
        bow = np.r_[lift[:2] + Rz @ (bow_xy - pinch), lift[2] - 0.001 - 0.5 * kthick]
        qB = hand(u, Z); self.qB_h = qB; self.bow_pred = bow
        stage = bow - 0.07 * u + [0, 0, 0.02]; pre = bow - 0.03 * u
        qL = down_camera_hand(np.r_[kh['k'], 0.] if kh is not None else X)
        tL = look_tcp(qL, np.r_[kh['centre'] if kh is not None else slot['centroid'][:2], slot['top']], 0.11)
        self.log(step, A=A, pinch=pinch, lift=lift, bow_pred=bow, yaw=round(yaw, 1))
        c = self.chunk
        self.script.push(self.set_stage('pick'),
                         self.go2({A: (tcp + [0, 0, 0.05], qA), B: (tL, qL)}, step=0.012, rot=6., name='A pregrasp + B look'),
                         M.Hold(1), M.Call(self.refine_hole, name='refine hole'),
                         M.Move({A: M.wrist(tcp + [0, 0, 0.012], qA), B: M.wrist(stage, qB)}, step=0.012, rot_step=6., tol=0.004,
                                patience=3, phase='approach', name='A descend fast + B stage', primary=(A,), chunk=c),
                         M.Move({A: M.wrist(tcp, qA), B: M.wrist(stage, qB)}, step=0.004, rot_step=6., tol=0.003, patience=3,
                                phase='approach', name='A descend + B stage', primary=(A,), chunk=c),
                         M.GripMove(A, 0., {B: M.wrist(stage, qB)}, steps=10),
                         M.Move({B: M.wrist(stage, qB)}, step=0.012, rot_step=6., tol=0.006, patience=2, phase='approach', name='B stage', chunk=c),
                         *self.lift_ops(tcp, qA, lift, qA_l, yaw, pre, qB),
                         M.Call(self.direct_take, name='take'))

    def lift_ops(self, tcp, qA, lift, qA_l, yaw, pre, qB):
        A, B = self.A, self.B; c = self.chunk
        big = bool(self.cfg.get('key_yaw2')) and abs(yaw) >= 20.
        if big: self.log(self.step_now, yaw2=round(yaw, 1))
        if not (self.cfg.get('key_lift2') or big) or (np.linalg.norm(lift[:2] - tcp[:2]) < 0.01 and abs(yaw) < 5.):
            return [M.Move({A: M.wrist(lift, qA_l), B: M.wrist(pre, qB)}, step=0.010, rot_step=6., tol=0.004, patience=2,
                           phase='lift', name='A lift + B pre', chunk=c)]
        up = np.r_[tcp[:2], lift[2]]
        if big:
            return [M.Move({A: M.wrist(tcp + [0, 0, 0.002], qA_l)}, step=0.004, rot_step=5., tol=0.003, ang=2., patience=2,
                           phase='lift', name='A turn on table', chunk=c),
                    M.Move({A: M.wrist(lift, qA_l), B: M.wrist(pre, qB)}, step=0.010, rot_step=6., tol=0.004, patience=2,
                           phase='lift', name='A lift + B pre', chunk=c)]
        return [M.Move({A: M.wrist(up, qA), B: M.wrist(pre, qB)}, step=0.010, rot_step=6., tol=0.005, patience=2,
                       phase='lift', name='A lift + B pre', primary=(A,), chunk=c),
                M.Move({A: M.wrist(lift, qA_l), B: M.wrist(pre, qB)}, step=0.005, rot_step=3., tol=0.004, patience=2,
                       phase='lift', name='A over + B pre', chunk=c)]

    def direct_take(self, obs):
        """B's grasp: the key droops about A's closing axis (5-15 deg by now), so fit its top surface along the key next to the
        bow (narrow corridor on the key's line, head + both wrist cameras): z_top(s) = z0 + m s, s = distance from A's
        fingertips toward the bow. B's fingertip centre goes on the ring's mid-plane 2.65 cm from A's fingertips, its approach
        along the drooped key axis, closing along the key's normal (ik28o: 3.4 mm above the mid-plane, B's lower finger
        pushed the ring up against A's pads and the key fell out of both)."""
        A, B = self.A, self.B; self.stage = 'handover'
        tA = self.tcp(obs, A); u0 = self.u0; n0 = np.array([-u0[1], u0[0], 0.])
        kthick = float(np.clip(self.key['shape']['top'] - SC.TABLE_Z, 0.006, 0.012))
        sB = 0.0265
        pts = []
        for cam in ('cam_head', f'cam_{B}_wrist', f'cam_{A}_wrist'):
            Pc = SC.cloud(obs, cam); P = Pc[~SC.robot_mask(obs, Pc)]; d = P - tA; sv = -(d @ u0)
            m = (np.abs(d @ n0) < 0.006) & (sv > 0.012) & (sv < 0.036) & (d[:, 2] < 0.0) & (d[:, 2] > -0.03)
            pts.append(np.c_[sv[m], P[m, 2]])
        kp = np.concatenate(pts); slope = 0.; fit = False
        tops = []
        for lo in np.arange(0.012, 0.036, 0.003):
            b = kp[(kp[:, 0] >= lo) & (kp[:, 0] < lo + 0.003)]
            if len(b) >= 3: tops.append((lo + 0.0015, float(np.percentile(b[:, 1], 90))))
        if len(tops) >= 4:
            T = np.array(tops); slope, z0 = np.polyfit(T[:, 0], T[:, 1], 1); fit = True
            slope = float(np.clip(slope, -0.45, 0.1)); ztop_B = float(z0 + slope * sB)
        else:
            ztop_B = float(tA[2] - 0.001 - 0.004 - 0.15 * sB)
            slope = -0.15
        w = u0 - slope * Z; w /= np.linalg.norm(w)
        droop = math.degrees(math.atan(-slope))
        if fit and droop > float(self.cfg.get('key_repinch', 15.)) and not getattr(self, 'repinched', False) and self.step_now < 140:
            return self.repinch(obs)
        if fit and droop > float(self.cfg.get('key_unsag', 90.)) and not getattr(self, 'unsagged', False):
            self.unsagged = True; qA = self.pose(obs, A)[3:]; cA = M.axes(qA)[1]
            best = None
            for sg in (1., -1.):
                Rq = S.axis_angle_quaternion(cA, sg * math.radians(droop)); from pg_agent.rigid import rotation as rot_
                w1 = rot_(Rq) @ w
                if best is None or abs(w1[2]) < best[0]: best = (abs(w1[2]), S.quat_multiply(Rq, qA))
            self.log(self.step_now, unsag=round(droop, 1))
            return [M.Move({A: M.wrist(tA, best[1])}, step=0.004, rot_step=4., tol=0.002, ang=1.5, patience=2, phase='lift', name='A unsag',
                           chunk=self.chunk), M.Call(self.direct_take, name='take')]
        nrm = Z - w * (w @ Z); nrm /= np.linalg.norm(nrm)
        xy = tA[:2] - u0[:2] * sB
        bow = np.r_[xy, ztop_B - 0.5 * kthick / max(nrm[2], 0.5)]
        qB = near(self.pose(obs, B)[3:], w, nrm)
        self.log(self.step_now, key_pts=int(len(kp)), n_bins=len(tops), droop=round(math.degrees(math.atan(-slope)), 1), fit=fit, bow=bow, A_tcp=tA)
        sh = self.key['shape']; tw = np.r_[sh['t'], 0.]
        tr = getattr(self, 'teeth_world', None)
        if tr is not None and abs(float(tw[:2] @ tr)) > 0.7 and float(tw[:2] @ tr) < 0:
            tw = -tw; self.log(self.step_now, teeth_flipped_by_rgb=True)
        sigma = 1. if np.dot(M.axes(hand(DOWN, tw))[1], tw) > 0 else -1.
        teeth = sigma * M.axes(self.qA_meet)[1]
        bB = np.cross(*M.axes(qB)[:2]); self.tau = 1. if np.dot(teeth, bB) > 0 else -1.
        if self.tau < 0 and self.cfg.get('key_tau_force'):
            qB = M.frame(w, -np.asarray(M.axes(qB)[1])); bB = np.cross(*M.axes(qB)[:2])
            self.tau = 1. if np.dot(teeth, bB) > 0 else -1.; self.log(self.step_now, tau_forced=self.tau)
        self.log(self.step_now, teeth=teeth, tau=self.tau)
        self.save_view(obs, 'take'); self.bow_goal = bow
        return [self.go(B, bow, qB, step=0.006, tol=0.002, name='B in', patience=2),
                M.Call(lambda o: (self.save_view(o, 'bin'), self.log(self.step_now, B_tcp=self.tcp(o, B), B_goal=self.bow_goal))[0] , name='log'),
                M.Grip(B, 0., steps=10), M.Hold(2),
                M.Call(lambda o: self.log(self.step_now, B_opening=self.opening(o, B)), name='log'),
                M.Grip(A, 1., steps=6, phase='release'), M.Hold(1),
                self.go(A, tA + [0, 0, 0.06], self.pose(obs, A)[3:], step=0.012, name='A up', patience=2),
                M.Call(self.to_hole, name='to keyhole')]


    def to_hole(self, obs):
        """B carries the key over the keyhole: pitch down + yaw (teeth along the keyway) on a short arc; A goes back toward its
        start pose meanwhile without holding B up (ik25o-ik29o: the carry with A's side-view move took 45-70 steps)."""
        B, A = self.B, self.A; self.stage = 'insert'
        self.log(self.step_now, B_opening=self.opening(obs, B))
        k = np.r_[self.kh['k'], 0.]
        c_fin = np.cross(self.tau * k, DOWN); qB = M.frame(DOWN, c_fin)
        top = float(self.slot['top']); ctr = np.asarray(self.kh['centre'])
        self.drop = float(self.key['shape']['length'] + 0.004 - 0.0065)
        above = np.r_[ctr, top + self.drop + 0.02]
        tB = self.tcp(obs, B); qB0 = self.pose(obs, B)[3:]
        from pg_agent.controller import slerp
        mids = [(tB + (above - tB) * f + np.array([0, 0, 0.03 * np.sin(np.pi * f)]), slerp(qB0, qB, f)) for f in (0.4, 0.75)]
        self.hole = np.r_[ctr, top]; self.q_low = qB; self.n_corr = 0
        hA = np.asarray(self.initial[A], float); pA = self.pose(obs, A)
        wA = np.r_[0.5 * (pA[:2] + hA[:2]), max(pA[2], hA[2]) + 0.03, pA[3:]]
        self.log(self.step_now, tau=self.tau, above=above, keyway=k, drop=round(self.drop, 4))
        c = self.chunk
        return [M.Move({B: M.wrist(*mids[0]), A: wA}, step=0.012, rot_step=4., tol=0.01, ang=6., patience=2, phase='carry',
                       name='B arc 1 + A away', primary=(B,), chunk=c),
                M.Move({B: M.wrist(*mids[1]), A: hA}, step=0.012, rot_step=4., tol=0.01, ang=6., patience=2, phase='carry',
                       name='B arc 2 + A home', primary=(B,), chunk=c),
                M.Move({B: M.wrist(above, qB)}, step=0.010, rot_step=5., tol=0.003, ang=2., patience=2, phase='approach',
                       name='B over hole', chunk=c),
                M.Hold(2), M.Call(self.direct_align, name='align')]

    def repinch(self, obs):
        A, B = self.A, self.B; self.repinched = True; self.stage = 'repinch'
        tA = self.tcp(obs, A); qA = self.pose(obs, A)[3:]; u0 = self.u0
        down = np.r_[tA[:2], self.z_pick]; new = np.r_[tA[:2] - u0[:2] * 0.004, self.z_pick]
        lift = np.r_[new[:2], self.tA_lift[2]]
        self.tA_lift = lift; self.bow_pred = self.bow_pred - u0 * 0.004
        pre = self.bow_pred - 0.03 * u0
        self.log(self.step_now, repinch_at=new)
        c = self.chunk
        return [M.Move({A: M.wrist(down + [0, 0, 0.004], qA)}, step=0.010, rot_step=6., tol=0.003, patience=2, phase='place', name='A put down', chunk=c),
                M.Move({A: M.wrist(down, qA)}, step=0.003, rot_step=6., tol=0.002, patience=2, phase='place', name='A put down slow', chunk=c),
                M.Grip(A, 1., steps=6, phase='release'),
                M.Move({A: M.wrist(new + [0, 0, 0.012], qA)}, step=0.006, rot_step=6., tol=0.003, patience=2, phase='approach', name='A re-aim', chunk=c),
                M.Move({A: M.wrist(new, qA)}, step=0.004, rot_step=6., tol=0.002, patience=2, phase='approach', name='A re-descend', chunk=c),
                M.Grip(A, 0., steps=10), M.Hold(2),
                M.Move({A: M.wrist(lift, qA), B: M.wrist(pre, self.pose(obs, B)[3:])}, step=0.010, rot_step=6., tol=0.004, patience=2,
                       phase='lift', name='A lift again', chunk=c),
                M.Call(self.direct_take, name='take')]

    def key_in_b(self, obs):
        """The hanging key in B's own wrist camera (5 cm to the side along B's third axis b, looking 30 deg off the approach at
        the space below the fingertips). B's yaw puts the bit (teeth) toward +b, i.e. toward this camera, so it sees the key
        edge-on: the shaft's +b edge from the ring down to the bit, then the bit (a ledge ~1 cm wide). The shaft edge per 3 mm
        band (narrow b spread) gives the lean about the closing axis; the key's axis lies one shaft half-width behind that
        edge. (ik31o: a fit over all bands mixed in the bit and got the lean's sign wrong.)"""
        B = self.B; p = self.pose(obs, B); t = S.tcp_position(p); a, c, b = M.axes(p[3:])
        Pc = SC.cloud(obs, f'cam_{B}_wrist'); P = Pc[~SC.robot_mask(obs, Pc)]; d = P - t
        sa, sb, sc = d @ a, d @ b, d @ c
        m = (sa > 0.010) & (sa < self.drop + 0.012) & (np.abs(sb) < 0.04) & (np.abs(sc) < 0.008) & (P[:, 2] > float(self.slot['top']) + 0.0025)
        if m.sum() < 20: return None
        sa, sb = sa[m], sb[m]
        shaft = []
        for lo in np.arange(0.010, float(sa.max()), 0.002):
            k = (sa >= lo) & (sa < lo + 0.002)
            if k.sum() < 4: continue
            lo_b, hi_b = np.percentile(sb[k], [10, 90])
            if hi_b - lo_b < 0.0020: shaft.append((lo + 0.001, float(np.median(sb[k]))))
            elif len(shaft) >= 2: break
        if not shaft: return None
        T = np.array(shaft)
        if len(T) >= 3 and T[-1, 0] - T[0, 0] >= 0.0035: slope, e0 = np.polyfit(T[:, 0], T[:, 1], 1)
        else: slope, e0 = 0., float(np.median(T[:, 1]))
        hw = float(np.clip(0.5 * self.key['shape'].get('width_mid', 0.004) + 0.0008, 0.0015, 0.0035))
        a_tip = float(np.percentile(sa, 99.5))
        b_ax = float(e0 + slope * a_tip - hw)
        tip = t + a * a_tip + b * b_ax
        return dict(tip=tip, tip_b=b_ax, tip_a=a_tip, tilt=math.degrees(math.atan(slope)), n=int(m.sum()), bands=len(T), hw=hw)

    def direct_align(self, obs):
        B = self.B; self.stage = 'align'; self.save_view(obs, 'align')
        k = self.key_in_b(obs); p = self.pose(obs, B); q = p[3:]; t = S.tcp_position(p)
        if k is None:
            self.log(self.step_now, align='key not seen'); return self.lower_ops(obs, q, xy=self.hole[:2], tip_drop=self.drop)
        self.log(self.step_now, tilt_c=round(k['tilt'], 1), tip=k['tip'], tip_b=round(k['tip_b'], 4), tip_a=round(k['tip_a'], 4), n=k['n'],
                 bands=k['bands'], corr=self.n_corr)
        a_, c, b_ = M.axes(q)
        w = a_ + math.tan(math.radians(k['tilt'])) * b_; w /= np.linalg.norm(w)
        dn = DOWN - c * (DOWN @ c); dn /= np.linalg.norm(dn); wp = w - c * (w @ c); wp /= np.linalg.norm(wp)
        lean = math.degrees(math.atan2(np.cross(wp, dn) @ c, wp @ dn))
        self.log(self.step_now, lean=round(lean, 1))
        if abs(lean) > 2.0 and self.n_corr < 3:
            self.n_corr += 1
            q1 = S.quat_multiply(S.axis_angle_quaternion(c, math.radians(lean)), q)
            return [M.Move({B: M.wrist(t, q1)}, step=0.004, rot_step=3., tol=0.002, ang=1., patience=2, phase='approach', name='untilt',
                           chunk=self.chunk), M.Hold(2), M.Call(self.direct_align, name='align')]
        err = self.hole[:2] - k['tip'][:2]
        xy = t[:2] + err; drop = float(t[2] - k['tip'][2]) if 0.03 < t[2] - k['tip'][2] < 0.075 else self.drop
        self.drop = drop; self.q_low = q
        self.log(self.step_now, tip_err=err, drop=round(drop, 4))
        z_hover = float(self.slot['top']) + 0.004 + drop
        return [M.Move({B: M.wrist(np.r_[xy, z_hover], q)}, step=0.006, rot_step=2., tol=0.0015, ang=1.5, patience=2, phase='approach',
                       name='tip over hole', chunk=self.chunk),
                M.Hold(1), M.Call(self.direct_fine, name='fine')]

    def direct_fine(self, obs):
        """Tip 4 mm above the slot top: measure tip vs hole again (same camera, ~1 cm apart) and probe."""
        B = self.B; k = self.key_in_b(obs); p = self.pose(obs, B); q = p[3:]; t = S.tcp_position(p)
        xy = t[:2]
        if k is not None:
            err = self.hole[:2] - k['tip'][:2]
            self.log(self.step_now, fine_err=err, tilt_c=round(k['tilt'], 1), n=k['n'], bands=k['bands'])
            a_, c_, b_ = M.axes(q)
            w = a_ + math.tan(math.radians(k['tilt'])) * b_; w /= np.linalg.norm(w)
            if math.degrees(math.acos(np.clip(-w[2], -1., 1.))) > 3. and self.n_corr < 3 and self.step_now < 230:
                return [M.Call(self.direct_align, name='align')]
            if np.linalg.norm(err) < 0.006: xy = t[:2] + err
        return self.lower_ops(obs, q, xy=xy, tip_drop=self.drop)

class InsertKeyReachTest(InsertKey):
    chunk = 2

    def plan(self, obs, step):
        self.stage = 'reach'; poses = []
        for z in (0.92, 0.86):
            for x in (0.0, 0.06, 0.12):
                for th in (0., 30., 60., 90.):
                    poses.append((x, z, th))
        self.poses = poses; self.i = 0
        self.script.push(M.Call(self.next_pose, name='next'))

    def next_pose(self, obs):
        if self.i > 0:
            x, z, th = self.poses[self.i - 1]; res = {}
            for arm, sg in ((self.cfg.get('reach_arm', 'left'), 1. if self.cfg.get('reach_arm', 'left') == 'left' else -1.),):
                t = np.array([sg * x, -0.17, z]); a = np.array([sg * math.cos(math.radians(th)), math.sin(math.radians(th)), 0.])
                q = hand(a, Z); p = self.pose(obs, arm)
                res[arm] = dict(err=round(float(np.linalg.norm(self.tcp(obs, arm) - t)), 4), ang=round(math.degrees(S.angle_between(p[3:], q)), 1),
                                j=np.round(np.asarray(obs['state'][f'{arm}_arm_joint_state']), 2).tolist())
            self.log(self.step_now, pose=[x, z, th], **res)
        if self.i >= len(self.poses): return None
        x, z, th = self.poses[self.i]; self.i += 1; tg = {}
        for arm, sg in ((self.cfg.get('reach_arm', 'left'), 1. if self.cfg.get('reach_arm', 'left') == 'left' else -1.),):
            t = np.array([sg * x, -0.17, z]); a = np.array([sg * math.cos(math.radians(th)), math.sin(math.radians(th)), 0.])
            tg[arm] = M.wrist(t, hand(a, Z))
        return [M.Move(tg, step=0.012, rot_step=6., tol=0.004, ang=3., patience=2, phase='approach', name='reach', chunk=2),
                M.Call(self.next_pose, name='next')]

