import math
import numpy as np
from pg_agent import robot as S
from pg_agent.rigid import rotation, quaternion
from . import motion as M, scene as SC
from .common import Base, DOWN, side, other, hand, near, look_tcp, down_camera_hand

X = np.array([1., 0., 0.]); Z = np.array([0., 0., 1.])


def h3(v): return np.r_[np.asarray(v, float)[:2], 0.]


class PlugCharger(Base):
    BACK_TOL = 0.025

    def attach(self, arm, tcp, q, O, p, x):
        R = rotation(q); self.holder = arm
        self.obj = dict(O=R.T @ (np.asarray(O, float) - tcp), p=R.T @ np.asarray(p, float), x=R.T @ np.asarray(x, float))

    def obj_world(self, obs):
        pose = self.pose(obs, self.holder); R = rotation(pose[3:]); t = S.tcp_position(pose)
        return t + R @ self.obj['O'], R @ self.obj['p'], R @ self.obj['x']

    def hand_for(self, O_w, u, q_ref):
        """Hand pose (tcp, q) putting the prong-base centre at O_w with the prongs down and the width axis along +-u."""
        best = None; fixed = getattr(self, 'roll_sg', None)
        for sg in (1., -1.):
            W = np.c_[DOWN, sg * u, np.cross(DOWN, sg * u)]; L = np.c_[self.obj['p'], self.obj['x'], np.cross(self.obj['p'], self.obj['x'])]
            R = W @ L.T; q = quaternion(R); d = S.angle_between(q_ref, q)
            if fixed is not None: d = 0. if sg == fixed else 1e9
            if best is None or d < best[0]: best = (d, q, R, sg)
        _, q, R, self.last_sg = best
        return np.asarray(O_w, float) - R @ self.obj['O'], q

    def choose_roll(self, obs, O_w, u, q_ref):
        self.roll_sg = None
        if str(self.cfg.get('ch_roll_flip', 0)) in ('0', 'False'): return
        from .armik import ik_joint6_path
        arm = self.holder; qj = np.asarray(obs['state'][f'{arm}_arm_joint_state'], float)
        tcp0, q0 = self.hand_for(O_w, u, q_ref); sg0 = self.last_sg
        self.roll_sg = -sg0; tcp1, q1 = self.hand_for(O_w, u, q_ref); self.roll_sg = None
        j0 = ik_joint6_path(arm, qj, rotation(q0), S.wrist_from_tcp(tcp0, q0))
        j1 = ik_joint6_path(arm, qj, rotation(q1), S.wrist_from_tcp(tcp1, q1))
        lim = float(self.cfg.get('ch_roll_lim', 3.12))
        flip = j0 is not None and abs(j0) > lim and j1 is not None and abs(j1) < lim
        self.roll_sg = -sg0 if flip else None
        self.log(self.step_now, roll_j6_default=None if j0 is None else round(j0, 3), roll_j6_flip=None if j1 is None else round(j1, 3), roll_flip=bool(flip))

    def plan(self, obs, step):
        M.Move.default_chunk = int(self.cfg.get('ch_chunk', 2)) or None
        self.stage = 'look'
        st = SC.find_strip(obs)
        ch = SC.find_charger(obs, exclude_xy=None if st is None else np.asarray(st['centroid'][:2]))
        holes = SC.strip_holes(obs, st) if st is not None else None
        self.log(step, charger=None if ch is None else ch['centre'], prong=None if ch is None else ch['p'],
                 ch_len=None if ch is None else ch['length'], ch_w=None if ch is None else ch['width'], ch_top=None if ch is None else ch['top'],
                 n_prong=None if ch is None else ch['n_prong'], strip=None if st is None else np.asarray(st['centroid']),
                 strip_yaw=None if st is None else st['yaw_deg'], outlets=None if holes is None else [round(o['s'], 4) for o in holes['outlets']])
        if ch is None or st is None:
            self.log(step, abort='charger or strip not found'); self.script.push(self.fast_home()); return
        self.ch, self.st, self.holes = ch, st, holes
        self.u = h3(holes['u']); self.v = h3(holes['v']); self.top = float(holes['top'])
        o = min(holes['outlets'], key=lambda o_: abs(o_['s'])) if holes['outlets'] else dict(s=0., t_med=0.006)
        self.target = np.r_[holes['centre'] + holes['u'] * o['s'] + holes['v'] * o['t_med'], self.top]
        A = side(ch['centre'][0]); B = side(st['centroid'][0]); self.single = A == B
        if self.single: A = other(B)
        self.A, self.B = A, B
        p = h3(ch['p']); x = h3(ch['x']); H = ch['top'] - SC.TABLE_Z; L = ch['length']
        self.H, self.L = H, L
        O = np.r_[ch['centre'] + ch['p'] * 0.5 * L, SC.TABLE_Z + 0.5 * H]
        self.O0, self.p0, self.x0 = O, p, x
        qL = down_camera_hand(self.u); tL = look_tcp(qL, self.target, 0.13)
        if self.single:
            q = hand(DOWN, x); tcp = np.r_[ch['centre'], ch['top'] - 0.008]
            self.look_pose = (tL, qL)
            self.script.push(self.set_stage('relay pick'), *self.pick_ops(B, tcp, q), M.Call(self.relay, name='relay'))
        else:
            q = hand(DOWN, x); tcp = np.r_[ch['centre'] + ch['p'] * (0.5 * L - 0.009), ch['top'] - 0.008]
            self.grasp = (A, tcp, q)
            ops = self.pick_ops(A, tcp, q)
            both = self.go2({A: (tcp + [0, 0, 0.06], q), B: (tL, qL)}, step=0.012, rot=5., name='A pregrasp + B look')
            self.script.push(self.set_stage('pick'), both, M.Hold(1), M.Call(self.refine_target, name='refine'), *ops[1:],
                             M.Call(self.to_meet, name='to meet'))

    def relay(self, obs):
        A, B = self.A, self.B; sB = 1. if B == 'right' else -1.; self.stage = 'relay'
        D = np.array([0., -0.12])
        p_now = self.obj_world(obs)[1]; yaw_now = math.degrees(math.atan2(p_now[1], p_now[0])); yaw_goal = math.degrees(math.atan2(0., -sB))
        q = M.rot_z(self.pose(obs, B)[3:], (yaw_goal - yaw_now + 180.) % 360. - 180.)
        rest = SC.TABLE_Z + self.H - 0.008
        return [self.go(B, np.r_[D, rest + 0.05], q, step=0.012, rot=5., name='relay carry', patience=4),
                self.go(B, np.r_[D, rest + 0.008], q, step=0.006, tol=0.003, name='relay lower fast', patience=3),
                self.go(B, np.r_[D, rest - 0.004], q, step=0.003, tol=0.002, name='relay lower', patience=3),
                M.Grip(B, 1., steps=6, phase='release'), M.Hold(1),
                self.go(B, np.r_[D, rest + 0.03], q, step=0.012, name='relay up', patience=3),
                M.Call(self.relay_pick, name='A picks')]

    def relay_pick(self, obs):
        """A picks the charger B just set down. Its pose is known from B's hand (B's fingers right above it hide it from the
        head, pc9o: not found); it is re-measured once B has moved off to look at the strip, before A descends."""
        A = self.A; self.stage = 'pick'
        O, p, x = self.obj_world(obs); p = h3(p) / max(np.linalg.norm(h3(p)), 1e-9); x = np.cross(Z, p)
        centre = O[:2] - p[:2] * 0.5 * self.L; top = SC.TABLE_Z + self.H
        self.ch = dict(centre=centre, p=p[:2], x=x[:2], top=top, length=self.L)
        self.log(self.step_now, relay_model=centre, prong=p[:2])
        q = hand(DOWN, x); tcp = np.r_[centre + p[:2] * (0.5 * self.L - 0.009), top - 0.008]
        tL, qL = self.look_pose
        both = self.go2({A: (tcp + [0, 0, 0.06], q), self.B: (tL, qL)}, step=0.012, rot=6., name='A pregrasp + B look')
        return [both, M.Hold(1), M.Call(self.refine_target, name='refine'), M.Call(self.relay_grasp, name='relay grasp')]

    def relay_grasp(self, obs):
        A = self.A; sB = 1. if self.B == 'right' else -1.
        ch = SC.find_charger(obs, exclude_xy=np.asarray(self.st['centroid'][:2]))
        if ch is not None and np.linalg.norm(np.asarray(ch['centre']) - self.ch['centre']) < 0.03:
            if np.dot(ch['p'], self.ch['p']) < 0: ch['p'] = -np.asarray(ch['p']); ch['x'] = -np.asarray(ch['x'])
            self.ch = ch; self.H = ch['top'] - SC.TABLE_Z
        self.log(self.step_now, relay_charger=self.ch['centre'], measured=ch is not None)
        ch = self.ch; p = h3(ch['p']); x = h3(ch['x'])
        self.O0, self.p0, self.x0 = np.r_[np.asarray(ch['centre']) + np.asarray(ch['p']) * 0.5 * self.L, SC.TABLE_Z + 0.5 * self.H], p, x
        q = hand(DOWN, x); tcp = np.r_[np.asarray(ch['centre']) + np.asarray(ch['p']) * (0.5 * self.L - 0.009), ch['top'] - 0.008]
        ops = self.pick_ops(A, tcp, q)
        pB = -sB * X; qB = hand(pB, np.cross(Z, pB)); self.qB_take = qB
        stageB = np.r_[np.asarray(ch['centre']) - np.asarray(ch['p']) * (0.5 * self.L) - np.asarray(ch['p']) * 0.07, 0.915]
        ops[1] = M.Move({A: M.wrist(tcp + [0, 0, 0.015], q), self.B: M.wrist(stageB, qB)}, step=0.012, rot_step=6., tol=0.004,
                        patience=4, phase='approach', name='A descend + B stage', primary=(A,))
        ops[-1] = M.Move({A: M.wrist(np.r_[tcp[:2], 0.92], q), self.B: M.wrist(stageB, qB)}, step=0.012, rot_step=6., tol=0.006,
                         patience=4, phase='lift', name='lift to meet + B stage', primary=(A,))
        return [*ops[1:], M.Hold(1), M.Call(self.take, name='take')]

    def pick_ops(self, arm, tcp, q):
        return [self.go(arm, tcp + [0, 0, 0.06], q, grip=1., rot=5., name='pregrasp'),
                self.go(arm, tcp + [0, 0, 0.015], q, step=0.008, tol=0.004, name='descend fast', patience=3),
                self.go(arm, tcp, q, step=0.004, tol=0.003, name='descend', patience=3),
                M.Grip(arm, 0., steps=8), M.Hold(2),
                M.Call(lambda o, a=arm, t=tcp, q_=q: self.attach(a, t, q_, self.O0, self.p0, self.x0) or
                       self.log(self.step_now, grasp_opening=self.opening(o, a)), name='attach'),
                self.go(arm, tcp + [0, 0, 0.06], q, step=0.006, name='lift')]

    def refine_target(self, obs):
        self.save_view(obs, 'striplook')
        rows = SC.outlet_rows(obs, f'cam_{self.B}_wrist', self.st, self.top)
        vert = sorted([s_ for s_ in rows['slots'] if abs(s_['axis'][1]) > 0.8 and s_['elong'] > 1.8], key=lambda s_: s_['s'])
        trip = []
        for i in range(len(vert) - 2):
            a, b, c = vert[i], vert[i + 1], vert[i + 2]
            if 0.0045 < b['s'] - a['s'] < 0.0075 and 0.0045 < c['s'] - b['s'] < 0.0075 and max(abs(a['t'] - b['t']), abs(c['t'] - b['t'])) < 0.002:
                trip.append(dict(s=b['s'], t=(a['t'] + b['t'] + c['t']) / 3.))
        self.log(self.step_now, n_slots=len(rows['slots']), n_vert=len(vert), triplets=[(round(t_['s'], 4), round(t_['t'], 4)) for t_ in trip])
        if trip:
            s0 = (self.target[:2] - rows['centre']) @ rows['u']
            t_ = min(trip, key=lambda t__: abs(t__['s'] - s0))
            self.target = np.r_[rows['centre'] + rows['u'] * t_['s'] + rows['v'] * t_['t'], self.top]
            self.log(self.step_now, target=self.target, source='close look')
        return None

    def to_meet(self, obs):
        A, B = self.A, self.B; sB = 1. if B == 'right' else -1.
        self.stage = 'meet'
        p_now = self.obj_world(obs)[1]; yaw_now = math.degrees(math.atan2(p_now[1], p_now[0])); yaw_goal = math.degrees(math.atan2(0., -sB))
        dyaw = (yaw_goal - yaw_now + 180.) % 360. - 180.; qA = M.rot_z(self.pose(obs, A)[3:], dyaw)
        tcpA = np.array([-sB * (0.5 * self.L - 0.009), -0.12, 0.92])
        pB = -sB * X; qB = hand(pB, np.cross(Z, pB))
        self.qB_take = qB
        stageB = tcpA - pB * (self.L - 0.017) - pB * 0.08
        return [self.go2({A: (tcpA, qA), B: (stageB, qB)}, step=0.008, rot=3., name='A to meet, B stage'), M.Hold(2),
                M.Call(self.take, name='take')]

    def take(self, obs):
        A, B = self.A, self.B; self.stage = 'take'; sA = 1. if A == 'right' else -1.
        O_m, p_m, x_m = self.obj_world(obs)
        tA = self.tcp(obs, A); Pc = SC.cloud(obs, 'cam_head'); P = Pc[~SC.robot_mask(obs, Pc)]; d = P - tA
        sel = (np.linalg.norm(d[:, :2], axis=1) < 0.075) & (d[:, 2] > -0.045) & (d[:, 2] < 0.01)
        cp = P[sel]; p, back, ztop = p_m, None, None
        if len(cp) >= 25:
            ztop = float(np.percentile(cp[:, 2], 95)); tf = cp[cp[:, 2] > ztop - 0.006]
            if len(tf) >= 20:
                c2 = tf[:, :2].mean(0); a_ = SC.min_area_axis(tf[:, :2] - c2); cand = [a_, -a_, np.array([-a_[1], a_[0]]), np.array([a_[1], -a_[0]])]
                p2 = max(cand, key=lambda v_: v_ @ p_m[:2])
                if p2 @ p_m[:2] > 0.985: p = np.r_[p2, 0.]
            back = float(np.percentile(cp[:, :2] @ p[:2], 2))
        x = np.cross(Z, p); x = x / np.linalg.norm(x)
        if back is not None:
            mid_z = float(tA[2]) + 0.008 - 0.5 * self.H
            lat = float(tA[:2] @ x[:2])
            tfp = cp[cp[:, 2] > ztop - 0.006]
            if len(tfp) >= 10: back = float(np.percentile(tfp[:, :2] @ p[:2], 2))
            back_m = float((O_m[:2] - p_m[:2] * self.L) @ p[:2])
            if abs(back - back_m) > self.BACK_TOL:
                self.log(self.step_now, back_rejected=back, back_model=back_m); back = back_m
            base = p * (back + 0.008) + x * lat
            tcpB = np.r_[base[:2], mid_z]
            O = np.r_[(p * (back + self.L) + x * lat)[:2], mid_z]
            self.log(self.step_now, ch_pts=int(len(cp)), p_meas=p, p_model=p_m, back=back, back_model=back_m, top=ztop, tcpB=tcpB)
        else:
            tcpB = O_m - p_m * (self.L - 0.008); O = O_m; p = p_m; x = x_m
            self.log(self.step_now, ch_pts=int(len(cp)), tcpB='from the model', est=tcpB)
        qB = hand(p, x)
        aB = M.axes(qB)[0]
        self.meas = (O, p, x)
        back_q = self.pose(obs, A)[3:]; retreat = tA + np.array([sA * 0.08, -0.04, 0.03])
        return [self.go(B, tcpB - 0.06 * aB, qB, step=0.010, tol=0.004, name='B pre'),
                self.go(B, tcpB, qB, step=0.004, tol=0.003, name='B in', patience=3),
                M.Call(lambda o: self.save_view(o, 'take') or self.log(self.step_now, B_tcp_at_grasp=self.tcp(o, B)), name='save'),
                M.Grip(B, 0., steps=8), M.Hold(2),
                M.Call(lambda o: self.attach(B, self.tcp(o, B), self.pose(o, B)[3:], *self.meas) or
                       self.log(self.step_now, B_opening=self.opening(o, B)), name='attach B'),
                M.Grip(A, 1., steps=6, phase='release'), M.Hold(2),
                self.go(A, retreat, back_q, step=0.010, name='A back', patience=3),
                self.set_stage('insert'), M.Call(self.insert_ops, name='plan insert')]

    def a_home_way(self, obs):
        A = self.A; h = np.asarray(self.initial[A], float); q = self.pose(obs, A)[3:]
        mid = np.r_[h[0], h[1] + 0.20, h[2] + 0.10]
        return [np.r_[mid, q], np.r_[mid, h[3:]], h]

    def insert_ops(self, obs):
        arm = self.holder; q0 = self.pose(obs, arm)[3:]
        hover = self.target + [0, 0, 0.03]
        self.choose_roll(obs, hover, self.u, q0)
        tcp_h, q = self.hand_for(hover, self.u, q0)
        t0 = self.tcp(obs, arm)
        from pg_agent.controller import slerp
        mids = [(t0 + (tcp_h - t0) * f + np.array([0, 0, 0.05 * np.sin(np.pi * f)]), slerp(q0, q, f)) for f in (0.33, 0.66)]
        self.q_ins = q
        self.log(self.step_now, hover=hover, tcp_hover=tcp_h)
        other_ = self.A if arm == self.B else self.B; h = np.asarray(self.initial[other_], float); po = self.pose(obs, other_)
        ow = [np.r_[h[:2], max(po[2], h[2]) + 0.05, po[3:]], h]; self.other_home = True
        return [M.Move({arm: M.wrist(*mids[0]), other_: ow[0]}, step=0.012, rot_step=6., tol=0.01, ang=6., patience=5, phase='carry', name='arc 1 + home', primary=(arm,)),
                M.Move({arm: M.wrist(*mids[1]), other_: ow[1]}, step=0.012, rot_step=6., tol=0.01, ang=6., patience=5, phase='carry', name='arc 2 + home', primary=(arm,)),
                M.Move({arm: M.wrist(tcp_h, q)}, step=0.008, rot_step=4., tol=0.002, ang=2., patience=5, phase='approach', name='hover', chunk=2),
                M.Hold(1), M.Call(self.descend, name='descend')]

    def align(self, obs):
        arm = self.holder; self.stage = 'align'; self.save_view(obs, 'align')
        t = self.tcp(obs, arm); q = self.pose(obs, arm)[3:]; pts = []
        for cam in ('cam_head', f'cam_{arm}_wrist'):
            Pc = SC.cloud(obs, cam); P = Pc[~SC.robot_mask(obs, Pc)]; d = P - t
            m = (np.linalg.norm(d[:, :2], axis=1) < 0.06) & (d[:, 2] < -0.005) & (d[:, 2] > -0.09) & (P[:, 2] > self.top + 0.006)
            pts.append(P[m])
        P = np.concatenate(pts); n_corr = getattr(self, 'n_align', 0)
        if len(P) < 30 or n_corr >= 2:
            self.log(self.step_now, align='skip', n=int(len(P))); return [M.Call(self.descend, name='descend')]
        low = P[P[:, 2] < np.percentile(P[:, 2], 8)].mean(0); w = low - t; w /= np.linalg.norm(w)
        c = M.axes(q)[1]; wp = w - c * (w @ c); wp /= max(np.linalg.norm(wp), 1e-9); dn = DOWN - c * (DOWN @ c); dn /= np.linalg.norm(dn)
        ang = math.degrees(math.atan2(np.cross(wp, dn) @ c, wp @ dn)); tilt = math.degrees(math.acos(np.clip(-w[2], -1., 1.)))
        self.log(self.step_now, ch_tilt=round(tilt, 1), turn_about_closing=round(ang, 1), low=low, n=int(len(P)), corr=n_corr)
        if abs(ang) < 25.:
            return [M.Call(self.descend, name='descend')]
        self.n_align = n_corr + 1
        Rl = rotation(S.axis_angle_quaternion(rotation(q).T @ c, math.radians(-ang)))
        self.obj = dict(O=Rl @ self.obj['O'], p=Rl @ self.obj['p'], x=Rl @ self.obj['x'])
        tcp_h, q_h = self.hand_for(self.target + [0, 0, 0.03], self.u, q); self.q_ins = q_h
        return [M.Move({arm: M.wrist(tcp_h, q_h)}, step=0.006, rot_step=3., tol=0.002, ang=2., patience=4, phase='approach', name='re-hover'),
                M.Hold(1), M.Call(self.descend, name='descend')]

    def descend(self, obs):
        arm = self.holder; self.stage = 'descend'
        off = getattr(self, 'search', [np.zeros(2)]); k = getattr(self, 'k_search', 0)
        d = off[k] if k < len(off) else np.zeros(2)
        tgt = self.target + self.u * d[0] + self.v * d[1]
        tcp_top, q = self.hand_for(tgt + [0, 0, 0.004], self.u, self.q_ins)
        tcp_in, _ = self.hand_for(tgt - [0, 0, 0.002], self.u, self.q_ins)
        return [M.Move({arm: M.wrist(tcp_top, q)}, step=0.004, rot_step=2., tol=0.0015, ang=2., patience=3, phase='approach', name='to top'),
                M.Move({arm: M.wrist(tcp_in, q)}, step=0.002, rot_step=2., tol=0.0015, ang=2., patience=3, phase='push', name='press'),
                M.Call(self.check_in, name='check')]

    def b_home(self, obs):
        """Both arms home together: up and over a point 20 cm in front of / 10 cm above home with the current hand, turn to
        the home hand there, then straight back (the success check wants both within 15 cm / 20 deg)."""
        ways = {}
        for a in ('left', 'right'):
            h = np.asarray(self.initial[a], float); pz = self.pose(obs, a)
            ways[a] = [np.r_[pz[:2], max(pz[2], h[2]) + 0.05, h[3:]], h]
        return [M.Move({a: ways[a][i] for a in ways}, step=0.012, rot_step=6., tol=0.02 if i < 1 else 0.015, ang=8. if i < 1 else 6., patience=4,
                       phase='home', name=f'home {i}') for i in range(2)]

    def body_bottom(self, obs):
        """Lowest visible points of the charger body near the target (head + holder's wrist camera, robot removed)."""
        arm = self.holder; pts = []
        for cam in ('cam_head', f'cam_{arm}_wrist'):
            Pc = SC.cloud(obs, cam); P = Pc[~SC.robot_mask(obs, Pc)]
            m = (np.linalg.norm(P[:, :2] - self.target[:2], axis=1) < 0.03) & (P[:, 2] > self.top + 0.0015) & (P[:, 2] < self.top + 0.07)
            pts.append(P[m])
        P = np.concatenate(pts)
        return (float(np.percentile(P[:, 2], 3)), int(len(P))) if len(P) >= 20 else (None, int(len(P)))

    def check_in(self, obs):
        """Inserted = the body's prong face rests on the strip (its lowest visible points within 8.5 mm of the strip top)."""
        arm = self.holder
        O, p, _ = self.obj_world(obs); zb, nb = self.body_bottom(obs)
        k = getattr(self, 'k_search', 0)
        inserted = zb is None or zb < self.top + 0.0085
        self.log(self.step_now, try_=k, O_model=O, body_bottom=zb, n=nb, inserted=inserted)
        if not hasattr(self, 'search'):
            self.search = [np.zeros(2)] + [np.array(v_) for v_ in ((0.0005, 0), (-0.0005, 0), (0, 0.0012), (0, -0.0012))]
        if inserted or zb is None or k + 1 >= len(self.search) or self.step_now > 300:
            return [M.Grip(arm, 1., steps=6, phase='release'), M.Hold(3),
                    M.Call(lambda o: self.log(self.step_now, released_O=self.obj_world(o)[0]), name='log'),
                    self.go(arm, self.tcp(obs, arm) - 0.05 * M.axes(self.pose(obs, arm)[3:])[0] + [0, 0, 0.02], self.pose(obs, arm)[3:],
                            step=0.010, name='retreat', patience=3),
                    self.set_stage('home'), M.Call(self.b_home, name='B home')]
        slip = zb - float(O[2]); R = rotation(self.pose(obs, arm)[3:])
        self.obj['O'] = self.obj['O'] + R.T @ np.array([0., 0., slip]); self.log(self.step_now, slip=round(slip, 4))
        self.k_search = k + 1
        up, q = self.hand_for(self.target + [0, 0, 0.008], self.u, self.q_ins)
        return [M.Move({arm: M.wrist(up, q)}, step=0.004, rot_step=2., tol=0.002, ang=2., patience=3, phase='lift', name='up'),
                M.Call(self.descend, name='descend')]
