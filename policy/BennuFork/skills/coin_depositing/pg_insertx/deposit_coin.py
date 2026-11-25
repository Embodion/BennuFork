import math
import numpy as np
from pg_agent import robot as S
from . import motion as M, scene as SC
from .common import Base, DOWN, MEET, side, other, hand, near, look_tcp, down_camera_hand

X = np.array([1., 0., 0.]); Y = np.array([0., 1., 0.]); Z = np.array([0., 0., 1.])


class DepositCoin(Base):
    def plan(self, obs, step):
        self.stage = 'look'
        pig = SC.find_piggy(obs)
        coin = SC.find_coin(obs, exclude_xy=None if pig is None else np.asarray(pig['centroid'][:2]))
        slit = SC.find_slit(obs, pig) if pig is not None else None
        self.log(step, coin=None if coin is None else coin['centre'], coin_normal=None if coin is None else coin['normal'],
                 bank=None if pig is None else np.asarray(pig['centroid']), slit=None if slit is None else slit['centre'],
                 slit_axis=None if slit is None else slit['axis'], slit_len=None if slit is None else slit['length'],
                 slit_src=None if slit is None else f"{slit['source']}:{slit['camera']}")
        if coin is None or pig is None:
            self.log(step, abort='coin or bank not found'); self.script.push(self.home_op()); return
        if self.cfg.get('coin_n0_guard', 0) not in (0, '0') and abs(float(coin['normal'][0])) > 0.7:
            n0 = np.asarray(coin['normal'], float); coin = dict(coin, axis=n0, normal=np.array([-n0[1], n0[0]]), normal3=None)
            self.log(step, coin_n0_swapped=coin['normal'])
        self.coin, self.pig, self.slit = coin, pig, slit; self.coin0_xy = np.asarray(coin['centre'][:2], float)
        A = side(coin['centre'][0]); sA = 1. if A == 'right' else -1.
        self.single = side(pig['centroid'][0]) == A
        B = A if self.single else other(A); self.A, self.B = A, B
        self.qA_h = hand(-sA * X, Y) if not self.single else self.slit_hand()
        qA = near(self.qA_h, DOWN, coin['normal'].tolist() + [0.])
        if coin.get('normal3') is not None and abs(coin['normal3'][2]) > math.sin(math.radians(2.5)):
            n3 = np.asarray(coin['normal3'], float); c_lvl = M.axes(qA)[1]
            qA = M.frame_c(n3 if n3 @ c_lvl > 0 else -n3, DOWN)
        self.tcp0 = np.r_[coin['centre'][:2], coin['top'] + 0.001]; self.qA0 = qA; self.tries = 0
        self.n0 = self.coin_count(obs)
        sl0 = self.slit_frame()[0]; qL = down_camera_hand(np.r_[sl0['axis'], 0.]); tL = look_tcp(qL, np.asarray(sl0['centre'], float), 0.13)
        pre = self.go(A, self.tcp0 + [0, 0, 0.06], qA, grip=1., rot=5., name='A pregrasp')
        if self.single:
            look = [self.go(B, tL, qL, step=0.012, rot=6., name='look'), M.Hold(1), M.Call(self.refine_slit, name='refine slit')]
            self.script.push(self.set_stage('look slit'), *look, self.set_stage('pick'), *self.pick_ops(obs, A, qA, self.tcp0))
        else:
            both = self.go2({A: (self.tcp0 + [0, 0, 0.06], qA), B: (tL, qL)}, step=0.012, rot=5., name='A pregrasp + B look')
            self.script.push(self.set_stage('pick'), both, M.Hold(1), M.Call(self.refine_slit, name='refine slit'),
                             *self.pick_ops(obs, A, qA, self.tcp0)[1:])

    def refine_slit(self, obs):
        cam = f'cam_{self.B}_wrist'; self.save_view(obs, 'slitlook')
        sl = SC.find_slit(obs, self.pig, cams_=(cam,), around=None if self.slit is None else self.slit['centre'][:2])
        old = self.slit
        ok = sl is not None and sl['source'] == 'sam' and (old is None or np.linalg.norm(sl['centre'][:2] - old['centre'][:2]) < 0.02)
        self.log(self.step_now, slit_close=None if sl is None else sl['centre'], close_src=None if sl is None else sl['source'],
                 close_len=None if sl is None else sl['length'], used=bool(ok))
        if ok: self.slit = sl
        return None

    def pick_ops(self, obs, A, qA, tcp):
        if self.cfg.get('coin_knock') and not getattr(self, 'knocked', False):
            self.knocked = True; n = np.r_[np.asarray(self.coin['normal'], float)[:2], 0.]; n /= np.linalg.norm(n)
            sgn = float(self.cfg.get('coin_knock'))
            return [self.go(A, tcp + [0, 0, 0.06], qA, grip=0., rot=5., name='knock pregrasp'),
                    self.go(A, tcp - sgn * 0.012 * n + [0, 0, -0.004], qA, grip=0., step=0.004, tol=0.003, name='knock down', patience=2),
                    self.go(A, tcp + sgn * 0.02 * n + [0, 0, -0.004], qA, grip=0., step=0.006, tol=0.003, name='knock push', patience=2),
                    self.go(A, tcp + [0, 0, 0.09], qA, grip=1., step=0.010, name='knock up', patience=2),
                    M.Call(self.check_lift, name='check lift')]
        if self.cfg.get('coin_fast', 0) not in (0, '0'):
            self.log(self.step_now, coin_fast='pick')
            if self.late():
                self.log(self.step_now, coin_late='pick')
                return [self.go(A, tcp + [0, 0, 0.02], qA, grip=1., step=0.012, rot=5., tol=0.003, name='A descend fast', patience=3),
                        self.go(A, tcp, qA, step=0.004, tol=0.003, name='A descend', patience=3),
                        M.Grip(A, 0., steps=10), M.Hold(4),
                        self.go(A, tcp + [0, 0, 0.02], qA, step=0.004, name='A lift slow'),
                        self.go(A, tcp + [0, 0, 0.06], qA, step=0.012, name='A lift'),
                        M.Call(self.check_lift, name='check lift')]
            return [self.go(A, tcp + [0, 0, 0.06], qA, grip=1., rot=5., name='A pregrasp'),
                    self.go(A, tcp + [0, 0, 0.02], qA, grip=1., step=0.010, tol=0.003, name='A descend fast', patience=3),
                    self.go(A, tcp, qA, step=0.004, tol=0.003, name='A descend', patience=3),
                    M.Grip(A, 0., steps=10), M.Hold(6),
                    self.go(A, tcp + (0.02 * self.lift_dir if getattr(self, 'lift_dir', None) is not None else [0, 0, 0.02]), qA,
                            step=self.lift_step(), name='A lift slow'),
                    *self.press_ops(A, qA, tcp),
                    M.Call(self.check_lift, name='check lift')]
        return [self.go(A, tcp + [0, 0, 0.06], qA, grip=1., rot=5., name='A pregrasp'),
                self.go(A, tcp, qA, step=0.004, tol=0.003, name='A descend', patience=3),
                M.Grip(A, 0., steps=10), M.Hold(6),
                self.go(A, tcp + [0, 0, 0.02], qA, step=0.004, name='A lift slow'),
                self.go(A, tcp + [0, 0, 0.09], qA, step=0.008, name='A lift'),
                M.Call(self.check_lift, name='check lift')]

    def press_ops(self, A, qA, tcp):
        """The rest of the lift (from +2 cm)."""
        if self.cfg.get('coin_press', 0) in (0, '0') or self.coin.get('normal') is None:
            return [self.go(A, tcp + [0, 0, 0.09], qA, step=0.012, name='A lift')]
        n = np.r_[np.asarray(self.coin['normal'], float)[:2], 0.]; n /= max(np.linalg.norm(n), 1e-9); n = n if n[1] > 0 else -n
        side = tcp - 0.02 * n
        self.log(self.step_now, coin_press=side)
        if str(self.cfg.get('coin_press')) == '3':
            return [self.go(A, tcp + [0, 0, 0.035], qA, step=0.012, name='A lift'),
                    self.go(A, side + [0, 0, 0.012], qA, step=0.012, tol=0.004, name='A aside + down', patience=2),
                    self.go(A, side - [0, 0, 0.001], qA, step=0.004, tol=0.002, name='A press', patience=2),
                    self.go(A, side + [0, 0, 0.06], qA, step=0.012, name='A lift')]
        if str(self.cfg.get('coin_press')) == '2':
            return [self.go(A, tcp + [0, 0, 0.05], qA, step=0.012, name='A lift'),
                    self.go(A, side + [0, 0, 0.012], qA, step=0.010, tol=0.004, name='A aside + down', patience=2),
                    self.go(A, side - [0, 0, 0.001], qA, step=0.004, tol=0.002, name='A press', patience=2),
                    M.Hold(1),
                    self.go(A, side + [0, 0, 0.09], qA, step=0.012, name='A lift')]
        return [self.go(A, tcp + [0, 0, 0.035], qA, step=0.008, name='A lift clear'),
                self.go(A, side + [0, 0, 0.035], qA, step=0.006, tol=0.003, name='A aside', patience=2),
                self.go(A, side - [0, 0, 0.001], qA, step=0.004, tol=0.002, name='A press', patience=2),
                M.Hold(2),
                self.go(A, side + [0, 0, 0.09], qA, step=0.012, name='A lift')]

    def lift_step(self):
        """First 2 cm of the lift (the coin leaves its holder)."""
        v = float(self.cfg.get('coin_lift_step', 0) or 0)
        if v > 0: self.log(self.step_now, coin_lift_step=v)
        return v if v > 0 else 0.004

    def late_on(self):
        return self.cfg.get('coin_late', 0) not in (0, '0') and bool(getattr(self, 'is_late', False))

    def repick_ops(self, obs, A, qA, tcp):
        """Second pinch after an empty first one. Default: open, then the full pick. coin_late: open WHILE going straight down from
        the lift pose to 1.5 cm above the pinch, then the short slow descent; the close, the hold and the lift stay as in the
        first pick; and the late mode for the rest of the episode."""
        if self.cfg.get('coin_late', 0) in (0, '0'):
            return [M.Grip(A, 1., steps=6, phase='release')] + DepositCoin.pick_ops(self, obs, A, qA, tcp)
        self.is_late = True; self.chunk = 2; self.log(self.step_now, late_mode=True)
        fast = self.cfg.get('coin_fast', 0) not in (0, '0')
        return [M.Move({A: M.wrist(tcp + [0, 0, 0.015], qA)}, step=0.012, rot_step=5., gripper={A: 1.}, tol=0.004, patience=3,
                       name='A re-descend fast', chunk=2),
                M.Move({A: M.wrist(tcp, qA)}, step=0.004, rot_step=6., tol=0.003, patience=3, name='A descend', chunk=2),
                M.Grip(A, 0., steps=10), M.Hold(6),
                self.go(A, tcp + [0, 0, 0.02], qA, step=self.lift_step(), name='A lift slow'),
                self.go(A, tcp + [0, 0, 0.09], qA, step=0.012 if fast else 0.008, name='A lift'),
                M.Call(self.check_lift, name='check lift')]

    def coin_count(self, obs):
        """Points (all cameras) in a 2 cm column around the coin's place at the coin's upper-edge heights (above its holder)."""
        c = np.asarray(self.coin['centre'][:2]); n = 0
        for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            P = SC.cloud(obs, cam).reshape(-1, 3); P = P[np.linalg.norm(P[:, :2] - c, axis=1) < 0.02]
            n += int(((P[:, 2] > self.coin['top'] - 0.012) & (P[:, 2] < self.coin['top'] + 0.004)).sum())
        return n

    def in_hand(self, obs):
        """Coin points hanging below A's fingertips (1.4-3 cm below the fingertip centre, within 2.5 cm of it)."""
        t = self.tcp(obs, self.A); n = 0
        for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            P = SC.cloud(obs, cam).reshape(-1, 3); d = P - t
            n += int(((np.linalg.norm(d[:, :2], axis=1) < 0.025) & (d[:, 2] < -0.014) & (d[:, 2] > -0.032)).sum())
        return n

    def check_lift(self, obs):
        n = self.coin_count(obs); h = self.in_hand(obs); self.log(self.step_now, lift_check=n, before=self.n0, in_hand=h)
        if self.cfg.get('coin_flat') and h < 6 and not self.single and self.step_now < 120 and not getattr(self, 'flat_tried', False):
            fl = self.find_flat_coin(obs)
            if fl is not None: self.flat_tried = True; return self.flat_pick(obs, fl)
        if h < 6 and n <= 0.3 * self.n0:
            c = SC.find_coin(obs, exclude_xy=np.asarray(self.pig['centroid'][:2]))
            if c is not None and np.linalg.norm(np.asarray(c['centre'][:2]) - np.asarray(self.coin0_xy)) > 0.03: c = None
            self.log(self.step_now, coin_lost=True, coin_now=None if c is None else c['centre'])
            if c is not None and self.tries < 1 and c['top'] - SC.TABLE_Z > 0.012:
                self.tries += 1; self.coin = c; self.tcp0 = np.r_[c['centre'][:2], c['top'] + 0.001]
                self.qA0 = near(self.qA_h, DOWN, c['normal'].tolist() + [0.])
                if c.get('normal3') is not None and abs(c['normal3'][2]) > math.sin(math.radians(2.5)):
                    n3 = np.asarray(c['normal3'], float); c_lvl = M.axes(self.qA0)[1]; self.qA0 = M.frame_c(n3 if n3 @ c_lvl > 0 else -n3, DOWN)
                if self.cfg.get('coin_late', 0) not in (0, '0'): return self.repick_ops(obs, self.A, self.qA0, self.tcp0)
                return [M.Grip(self.A, 1., steps=6, phase='release')] + self.pick_ops(obs, self.A, self.qA0, self.tcp0)
            return [self.set_stage('home'), self.fast_home()]
        if n > 0.3 * self.n0 and h < 6 and (self.tries < 1 or (self.tries < 2 and self.step_now < 150)):
            self.tries += 1; tcp = self.tcp0
            if self.cfg.get('coin_late', 0) not in (0, '0'): return self.repick_ops(obs, self.A, self.qA0, tcp)
            return [M.Grip(self.A, 1., steps=6, phase='release')] + self.pick_ops(obs, self.A, self.qA0, tcp)[1:]
        if h < 6:
            self.log(self.step_now, give_up='coin not in hand'); return [self.set_stage('home'), self.fast_home()]
        return [M.Call(self.to_slit if self.single else self.handover, name='plan next')]

    def find_flat_coin(self, obs):
        """A coin knocked over by the first lift lies FLAT on the table next to its holder (knock test dck1: 2.3 cm away, 2.3 mm
        up; the 'coin' found at the holder was the holder itself). Height map (2 mm cells, head + wrist cameras, robot removed)
        within 7 cm of the coin's first place: connected low cells (1-8 mm above the table) whose blob is disc-sized and that
        do not touch anything taller."""
        c0 = np.asarray(self.coin0_xy, float); pts = []
        for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            Pc = SC.cloud(obs, cam); P = Pc[~SC.robot_mask(obs, Pc)]
            pts.append(P[(np.linalg.norm(P[:, :2] - c0, axis=1) < 0.07) & (P[:, 2] < SC.TABLE_Z + 0.05)])
        P = np.concatenate(pts)
        if len(P) < 50: return None
        cell = 0.002; ij = np.floor((P[:, :2] - c0 + 0.07) / cell).astype(int); n_ = int(0.14 / cell) + 1
        hmax = np.full((n_, n_), -1.)
        np.maximum.at(hmax, (np.clip(ij[:, 0], 0, n_ - 1), np.clip(ij[:, 1], 0, n_ - 1)), P[:, 2] - SC.TABLE_Z)
        low = (hmax > 0.001) & (hmax < 0.008); tall = hmax >= 0.008
        lab, k = SC.label(low)
        best = None
        for q in range(1, k + 1):
            m = lab == q; area = m.sum() * cell * cell; d = 2. * math.sqrt(area / math.pi)
            if not 0.016 < d < 0.035: continue
            ii, jj = np.nonzero(m)
            near_tall = tall[np.clip(ii + 1, 0, n_ - 1), jj].sum() + tall[np.clip(ii - 1, 0, n_ - 1), jj].sum() \
                + tall[ii, np.clip(jj + 1, 0, n_ - 1)].sum() + tall[ii, np.clip(jj - 1, 0, n_ - 1)].sum()
            ctr = c0 - 0.07 + cell * (np.c_[ii, jj].mean(0) + 0.5)
            score = near_tall / max(m.sum(), 1)
            if score < 0.25 and (best is None or score < best[0]): best = (score, ctr, d, float(hmax[m].max()))
        if best is None: return None
        self.log(self.step_now, flat_coin=best[1], flat_d=round(best[2], 4), flat_top=round(best[3], 4))
        return dict(centre=best[1], d=best[2], top=SC.TABLE_Z + best[3])

    def flat_pick(self, obs, fl):
        """Recovery for a flat coin: A pinches it across a diameter (hand down), lifts it flat to the meeting height; B comes in
        horizontally toward the coin's centre with its jaws closing vertically and pinches the faces at its rim (5 mm in); A
        lets go; then the usual insertion (B pitches down over the slit: the coin hangs below B's fingertips, B closing along
        its normal, as after the normal handover)."""
        A, B = self.A, self.B; sA = 1. if A == 'right' else -1.; self.stage = 'flat pick'
        aB = sA * X
        qA = near(self.pose(obs, A)[3:], DOWN, Y)
        c = np.asarray(fl['centre'], float); tcp = np.r_[c, fl['top'] + 0.001]
        tA = np.r_[sA * 0.07, -0.17, 0.92]
        r = 0.5 * fl['d']; zc = tA[2] - 0.001 - 0.5 * (fl['top'] - SC.TABLE_Z)
        grab = np.r_[tA[:2] - aB[:2] * (r - 0.005), zc]; qB = hand(aB, Z)
        self.log(self.step_now, flat_pinch=tcp, flat_meet=tA, flat_grab=grab)
        return [M.Grip(A, 1., steps=6, phase='release'),
                self.go2({A: (tcp + [0, 0, 0.04], qA), B: (grab - 0.07 * aB + [0, 0, 0.02], qB)}, step=0.012, rot=6., name='flat pregrasp + B stage'),
                self.go(A, tcp, qA, step=0.004, tol=0.003, name='flat descend', patience=2),
                M.Grip(A, 0., steps=10), M.Hold(3),
                self.go(A, tcp + [0, 0, 0.02], qA, step=0.004, name='flat lift slow', patience=2),
                M.Move({A: M.wrist(tA, qA), B: M.wrist(grab - 0.05 * aB, qB)}, step=0.010, rot_step=6., tol=0.005, patience=2,
                       phase='lift', name='flat to meet + B pre'),
                self.go(B, grab, qB, step=0.004, tol=0.002, name='B in', patience=2),
                M.Grip(B, 0., steps=10), M.Hold(3),
                M.Grip(A, 1., steps=6, phase='release'), M.Hold(2),
                self.go(A, tA + [0, 0, 0.06], qA, step=0.010, name='A up', patience=2),
                M.Call(self.to_slit, name='plan insert')]

    def slit_frame(self):
        slit = self.slit
        if slit is None:
            pig = self.pig; c = np.asarray(pig['centroid']); ya = np.radians(pig['yaw_deg'])
            slit = dict(centre=np.r_[c[:2], pig['top']], axis=np.array([np.cos(ya), np.sin(ya)]))
        ax = np.r_[slit['axis'], 0.]; return slit, np.array([-ax[1], ax[0], 0.])

    def slit_hand(self):
        return hand(DOWN, self.slit_frame()[1])

    def handover(self, obs):
        if self.cfg.get('coin_b_above', 0): return self.handover_above(obs)
        A, B, sA = self.A, self.B, (1. if self.A == 'right' else -1.)
        self.stage = 'handover'; self.log(self.step_now, A_opening=self.opening(obs, A))
        aA = -sA * X; qA = near(self.pose(obs, A)[3:], aA, Y)
        tA = MEET + sA * np.array([0.02, 0., 0.])
        tB = tA + 0.03 * aA; qB = hand(-aA, Y)
        self.qB0 = qB
        rot_m = float(self.cfg.get('coin_meet_rot', 3.)); st_m = 0.010 if rot_m >= 3. else 0.008
        if self.late_on():
            self.chunk = 2; self.log(self.step_now, coin_late='handover')
            self.a_back = (A, tA - 0.07 * aA, qA)
            if str(self.cfg.get('coin_late')) == '2' and self.cfg.get('coin_fast', 0) not in (0, '0'):
                return [self.go2({A: (tA, qA), B: (tB + 0.04 * aA, qB)}, step=0.012, rot=4.5, name='to meet'),
                        M.Move({B: M.wrist(tB, qB)}, step=0.004, rot_step=6., tol=0.0015, patience=3, phase='approach', name='B in', chunk=2),
                        M.Grip(B, 0., steps=10), M.Hold(3),
                        M.Grip(A, 1., steps=6, phase='release'), M.Hold(1),
                        M.Call(self.to_slit, name='plan insert')]
            return [self.go2({A: (tA, qA), B: (tB + 0.05 * aA, qB)}, step=st_m, rot=rot_m, name='to meet'),
                    M.Move({B: M.wrist(tB, qB)}, step=0.004, rot_step=6., tol=0.0015, patience=3, phase='approach', name='B in', chunk=2),
                    M.Grip(B, 0., steps=10), M.Hold(2),
                    M.Grip(A, 1., steps=6, phase='release'), M.Hold(1),
                    M.Call(self.to_slit, name='plan insert')]
        if self.cfg.get('coin_fast', 0) not in (0, '0'):
            self.log(self.step_now, coin_fast='handover')
            return [self.go2({A: (tA, qA), B: (tB + 0.04 * aA, qB)}, step=0.012, rot=4.5, name='to meet'),
                    M.Move({B: M.wrist(tB, qB)}, step=0.004, rot_step=6., tol=0.0015, patience=3, phase='approach', name='B in', chunk=2),
                    M.Grip(B, 0., steps=10), M.Hold(1 if self.late() else 3),
                    M.Grip(A, 1., steps=6, phase='release'), M.Hold(0 if self.late() else 1),
                    self.go(A, tA - 0.07 * aA, qA, step=0.012, name='A back', patience=3),
                    M.Call(self.to_slit, name='plan insert')]
        return [self.go2({A: (tA, qA), B: (tB + 0.07 * aA, qB)}, step=st_m, rot=rot_m, name='to meet'),
                M.Move({B: M.wrist(tB, qB)}, step=0.004, rot_step=6., tol=0.0015, patience=3, phase='approach', name='B in', chunk=2),
                M.Grip(B, 0., steps=10), M.Hold(4),
                M.Grip(A, 1., steps=6, phase='release'), M.Hold(2),
                self.go(A, tA - 0.07 * aA, qA, step=0.008, name='A back', patience=3),
                M.Call(self.to_slit, name='plan insert')]

    def handover_above(self, obs):
        A, B, sA = self.A, self.B, (1. if self.A == 'right' else -1.)
        self.stage = 'handover'; self.log(self.step_now, A_opening=self.opening(obs, A))
        aA = -sA * X; qA = near(self.pose(obs, A)[3:], aA, Y)
        tA = MEET + sA * np.array([0.02, 0., 0.]) - np.array([0., 0., 0.03])
        self.tA_meet, self.qA_meet = tA, qA
        qB = near(self.pose(obs, B)[3:], DOWN, Y)
        return [self.go2({A: (tA, qA), B: (tA + aA * 0.025 + np.array([0., 0., 0.08]), qB)}, step=0.010, rot=3., name='to meet (B above)'),
                M.Hold(1), M.Call(self.take_above, name='take from above')]

    def take_above(self, obs):
        A, B = self.A, self.B; tA = self.tcp(obs, A); aA = M.axes(self.pose(obs, A)[3:])[0]
        pts = []
        for cam in ('cam_head', f'cam_{B}_wrist'):
            Pc = SC.cloud(obs, cam); P = Pc[~SC.robot_mask(obs, Pc)]; d = P - tA
            m = (d @ aA > 0.004) & (d @ aA < 0.045) & (np.abs(d[:, 1]) < 0.006) & (np.abs(d[:, 2]) < 0.025)
            pts.append(P[m])
        P = np.concatenate(pts)
        if len(P) >= 20:
            top = float(np.percentile(P[:, 2], 97)); far = float(np.percentile((P - tA) @ aA, 97))
        else:
            top = float(tA[2] + 0.015); far = 0.032
        ctr = tA + aA * max(0.012, far - 0.015)
        grab = np.r_[(ctr + aA * 0.007)[:2], top - 0.006]
        grab[1] = tA[1]
        qB = near(self.pose(obs, B)[3:], DOWN, Y)
        self.log(self.step_now, coin_pts=int(len(P)), coin_top=round(top, 4), coin_far=round(far, 4), grab=grab)
        self.qB0 = qB
        return [self.go(B, grab + [0, 0, 0.03], qB, step=0.008, tol=0.003, name='B above coin', patience=2),
                M.Move({B: M.wrist(grab, qB)}, step=0.004, rot_step=6., tol=0.0015, patience=3, phase='approach', name='B down', chunk=2),
                M.Grip(B, 0., steps=10), M.Hold(4),
                M.Grip(A, 1., steps=6, phase='release'), M.Hold(2),
                self.go(A, tA - 0.07 * aA, self.pose(obs, A)[3:], step=0.008, name='A back', patience=3),
                M.Call(self.to_slit, name='plan insert')]

    def to_slit(self, obs):
        A, B = self.A, self.B; self.stage = 'insert'
        self.log(self.step_now, B_opening=self.opening(obs, B))
        slit, nrm = self.slit_frame()
        if self.slit is None: self.log(self.step_now, slit='fallback: bank centre, body axis')
        qB = near(self.pose(obs, B)[3:], DOWN, nrm)
        tB = self.tcp(obs, B); qB0 = self.pose(obs, B)[3:]
        above = np.r_[slit['centre'][:2], slit['centre'][2] + 0.04]
        from pg_agent.controller import slerp
        mids = [(tB + (above - tB) * f + np.array([0, 0, 0.03 * np.sin(np.pi * f)]), slerp(qB0, qB, f)) for f in (0.33, 0.66)]
        down = np.r_[slit['centre'][:2], slit['centre'][2] + 0.013]
        self.down, self.qB_ins, self.nrm = down, qB, nrm; self.retry_in = 0
        if self.late_on() and getattr(self, 'a_back', None) is not None:
            a_, tA_, qA_ = self.a_back; self.a_back = None; fs = self.cfg.get('coin_fast', 0) not in (0, '0')
            self.log(self.step_now, coin_late='insert')
            return [M.Move({B: M.wrist(mids[0][0], mids[0][1]), a_: M.wrist(tA_, qA_)}, step=0.013 if fs else 0.010,
                           rot_step=5. if fs else 4., tol=0.006, patience=5, name='B arc 1 + A back', primary={B}, chunk=self.chunk),
                    self.go(B, mids[1][0], mids[1][1], step=0.013 if fs else 0.010, rot=5. if fs else 4., name='B arc 2', patience=5),
                    self.go(B, above, qB, step=0.010 if fs else 0.008, rot=5. if fs else 4., name='B over slit', patience=5),
                    self.go(B, down, qB, step=0.003, tol=0.003, name='B lower', patience=3),
                    M.Call(self.check_down, name='check down')]
        if self.cfg.get('coin_fast', 0) not in (0, '0'):
            self.log(self.step_now, coin_fast='insert')
            return [self.go(B, mids[0][0], mids[0][1], step=0.013, rot=5., name='B arc 1', patience=5),
                    self.go(B, mids[1][0], mids[1][1], step=0.013, rot=5., name='B arc 2', patience=5),
                    self.go(B, above, qB, step=0.010, rot=5., name='B over slit', patience=5),
                    self.go(B, down, qB, step=0.003, tol=0.003, name='B lower', patience=3),
                    M.Call(self.check_down, name='check down')]
        return [self.go(B, mids[0][0], mids[0][1], step=0.010, rot=4., name='B arc 1', patience=5),
                self.go(B, mids[1][0], mids[1][1], step=0.010, rot=4., name='B arc 2', patience=5),
                self.go(B, above, qB, step=0.008, rot=4., name='B over slit', patience=5),
                self.go(B, down, qB, step=0.003, tol=0.003, name='B lower', patience=3),
                M.Call(self.check_down, name='check down')]

    def check_down(self, obs):
        """The coin's lower edge stops on the slit's lip when the hand is off across the slit by more than ~1 mm: the hand
        then stays above its goal. Lift, shift 1.2 mm across (the slit centre estimate is good to ~1-2 mm), lower again once."""
        B = self.B; t = self.tcp(obs, B); gap = float(t[2] - self.down[2])
        self.log(self.step_now, lowered_tcp=t, above_goal=round(gap, 4), retry=self.retry_in)
        if gap > 0.004 and self.retry_in < 2 and self.step_now < 245:
            self.retry_in += 1; sgn = 1. if self.retry_in == 1 else -1.
            d2 = self.down + sgn * 0.0012 * (2 if self.retry_in == 2 else 1) * self.nrm
            return [self.go(B, t + [0, 0, 0.008], self.qB_ins, step=0.004, tol=0.003, name='B up a bit', patience=3),
                    self.go(B, d2 + [0, 0, 0.008], self.qB_ins, step=0.003, tol=0.002, name='B shift', patience=3),
                    self.go(B, d2, self.qB_ins, step=0.003, tol=0.003, name='B lower', patience=3),
                    M.Call(self.check_down, name='check down')]
        return self.release_ops(obs)

    def late(self):
        return self.cfg.get('coin_late_trim', 0) not in (0, '0') and bool(getattr(self, 'repinched', False))

    def release_ops(self, obs):
        B = self.B; down = self.down; qB = self.qB_ins
        if self.late_on():
            self.log(self.step_now, late_release=True)
            return [M.Grip(B, 1., steps=6, phase='release'), M.Hold(2), self.set_stage('home'), self.fast_home()]
        if self.late():
            self.log(self.step_now, coin_late='release')
            return [M.Grip(B, 1., steps=6, phase='release'), M.Hold(1),
                    self.go(B, self.tcp(obs, B) + [0, 0, 0.05], qB, step=0.012, name='B up', patience=3),
                    self.set_stage('home'), self.fast_home(rise=0.)]
        return [M.Grip(B, 1., steps=6, phase='release'), M.Hold(4),
                self.go(B, self.tcp(obs, B) + [0, 0, 0.05], qB, step=0.010, name='B up', patience=3),
                M.Call(self.check_slit, name='check slit'),
                self.set_stage('home'), self.fast_home()]

    def check_slit(self, obs):
        """After the release: is the coin still standing in the slit (its upper part above the bank top)?"""
        B = self.B; slit, nrm = self.slit_frame(); c = np.asarray(slit['centre'], float); pts = []
        for cam in ('cam_head', f'cam_{B}_wrist'):
            Pc = SC.cloud(obs, cam); P = Pc[~SC.robot_mask(obs, Pc)]
            m = (np.linalg.norm(P[:, :2] - c[:2], axis=1) < 0.016) & (P[:, 2] > c[2] + 0.005) & (P[:, 2] < c[2] + 0.04)
            pts.append(P[m])
        P = np.concatenate(pts); n = int(len(P)); top = float(np.percentile(P[:, 2], 95)) if n else None
        self.log(self.step_now, slit_check_pts=n, above_top=None if top is None else round(top - c[2], 4))
        if n < 40 or self.step_now > 262: return None
        self.save_view(obs, 'stuck')
        q = self.qB_ins; xy = np.median(P[:, :2], 0)
        return [M.Grip(B, 0., steps=6), self.go(B, np.r_[xy, top + 0.012], q, step=0.008, tol=0.003, name='over coin', patience=2),
                self.go(B, np.r_[xy, c[2] + 0.002 + 0.0], q, step=0.004, tol=0.002, name='push coin', patience=2),
                self.go(B, np.r_[xy, c[2] + 0.04], q, step=0.012, name='up', patience=2)]
