"""Lean v4: right hand takes the rolled broom from the side (approach -x, pinch vertical)."""

import numpy as np

from . import geom as G
from .lean import unit
from .lean3 import Lean3
from .variant import V


class Lean4(Lean3):
    def seg_go(self, s, w_tcp, R, e=0.0, seg=0.04, **kw):
        """Straight-line TCP path in <= seg pieces; stops (and backs off) at the first IK jump."""
        w_tcp = np.asarray(w_tcp, float)
        cur, Rc = self.tcp_of(s, e)
        n = int(np.linalg.norm(w_tcp - cur) / seg) + 1
        ang = G.q_angle_deg(G.mat_to_q(Rc), G.mat_to_q(R))
        n = max(n, int(ang / 10.0) + 1)
        st = "reached"
        for k in range(1, n + 1):
            p = cur + (w_tcp - cur) * k / n
            Rk = G.q_to_mat(G.q_slerp(G.mat_to_q(Rc), G.mat_to_q(R), k / n))
            kk = dict(kw)
            if k < n:
                kk["max_actions"] = min(kw.get("max_actions", 20), 6)
                kk["tol"] = max(kw.get("tol", 0.005), 0.015)
                kk["rot_tol"] = max(kw.get("rot_tol", 4.0), 8.0)
            st = yield from self.safe_go(s, p, Rk, e=e, **kk)
            if st == "jump":
                return st
        return st

    def rgo(self, w_tcp, R=None, **kw):
        kw.setdefault("max_step", 0.03)
        kw.setdefault("max_actions", 20)
        st = yield from self.seg_go("right", w_tcp, self.Rr if R is None else R, e=self.e_grip_r, **kw)
        return st

    def air_handover(self):
        self.phase("handover")
        bg = self.bg
        s = "right"
        e = V["e_side"]
        u = self.Rl @ self.u_g
        b_now = self.Rl @ self.b_g
        u_h = unit([u[0], u[1], 0.0])
        G_r = self.H + u * (bg["al_r"] - bg["al_l"])
        a0 = np.cross([0, 0, 1.0], u_h)
        a_r = a0 if a0[0] < 0 else -a0
        if V["ho_axial"]:
            a_r = -u_h
        cands = []
        for f in (np.array([0, 0, 1.0]), np.array([0, 0, -1.0])):
            R = self.R_ah(a_r, f)
            cands.append((G.q_angle_deg(G.mat_to_q(R), self.pose(s)[3:]), R))
        cands.sort(key=lambda c: c[0])
        self.event("ho_plan", G_r=np.round(G_r, 4), a_r=np.round(a_r, 3), u=np.round(u, 3), b=np.round(b_now, 3),
                   gap=round(bg["al_r"] - bg["al_l"], 3))
        Rr = None
        pre = G_r - a_r * V["right_pre"]
        for _, R in cands:
            self.grip[s] = 1.0
            cur, _ = self.tcp_of(s, e)
            yield from self.seg_go(s, np.array([cur[0], cur[1], max(cur[2], pre[2] + 0.04)]), R, e=e, max_actions=12)
            yield from self.seg_go(s, pre + np.array([0, 0, 0.04]), R, e=e, max_actions=20)
            st = yield from self.seg_go(s, pre, R, e=e, max_actions=12)
            err = float(np.linalg.norm(self.tcp_of(s, e)[0] - pre))
            rerr = G.q_angle_deg(self.pose(s)[3:], G.mat_to_q(R))
            self.event("right_pre", st=st, err=round(err, 4), rerr=round(rerr, 1))
            if err < 0.02 and rerr < 8.0:
                Rr = R
                break
        if Rr is None:
            return False
        self.save_frame("ho_pre")
        st = yield from self.go(s, G_r, Rr, e=e, max_step=0.015, tol=0.004, max_actions=12, settle=True)
        tcp, _ = self.tcp_of(s, e)
        self.event("right_at_grip", st=st, err=np.round(tcp - G_r, 4))
        self.save_wrist_frame(s, "rw_pre_close")
        yield from self.set_grip(s, 0.0, n=3)
        yield from self.wait(2)
        self.event("right_closed", grip=round(float(self.obs["grip"][s]), 4), held=self.held(s))
        if not self.held(s):
            self.grip[s] = 1.0
            yield from self.wait(1)
            yield from self.go(s, pre, Rr, e=e, max_actions=8)
            return False
        self.Rr = Rr
        self.e_grip_r = e
        self.u_gr = Rr.T @ u
        self.b_gr = Rr.T @ b_now
        yield from self.set_grip("left", 1.0, n=3)
        tl, Rl = self.tcp_of("left", self.e_grip)
        yield from self.go("left", tl - Rl[:, 0] * 0.07, Rl, e=self.e_grip, max_step=0.02, max_actions=6)
        tl, _ = self.tcp_of("left", self.e_grip)
        yield from self.go("left", tl + np.array([0, 0, 0.06]), Rl, e=self.e_grip, max_actions=6)
        yield from self.wait(1)
        self.event("handover_done", grip_right=round(float(self.obs["grip"][s]), 4), held=self.held(s),
                   u_now=np.round(self.u_now(), 3).tolist(), b_now=np.round(self.Rr @ self.b_gr, 3).tolist())
        self.save_wrist_frame(s, "rw_after")
        self.save_frame("ho_after")
        self.sweeper, self.steady = "right", "left"
        if self.held(s):
            lp = self.pose("left")
            yield from self.move("left", np.concatenate([lp[:3] + [0, -0.04, 0.04], self.qdown["left"]]),
                                 max_actions=12)
        return self.held(s)
