"""A1 (air_handover_sweep): one in-air hand-over, no table put-down / re-grip afterwards."""

import math

import numpy as np

from . import geom as G
from .lean import rotm, unit
from .lean5 import Lean5R
from .variant import V


class AirLean(Lean5R):
    def reset(self):
        super().reset()
        self.a1_hold_on = False
        self.a1_opens = []
        self.off_g = None
        self._head_pt = None


    def broom_geom(self, o, bm):
        bg = super().broom_geom(o, bm)
        u = unit(bm["axis"])
        hc = np.asarray(bm["head_xy"], float)
        along = (o.cells - hc) @ u
        cells = np.asarray(o.cells, float)
        axis_pt = bg["pt"]

        def head_pt(al, half=0.012):
            """Head footprint centre (across the bristles) at ``al``; the axis point without enough cells."""
            sel = np.abs(along - al) < half
            if sel.sum() >= 4:
                return cells[sel].mean(0)
            return np.asarray(axis_pt(al), float)

        self._head_pt = head_pt
        al_l = float(bg["hh"] - V["air_left_in"])
        al_r = al_l + V["air_gap"]
        bg.update(al_l=al_l, al_r=al_r, p_l=head_pt(al_l), p_r=np.asarray(axis_pt(al_r), float))
        return bg


    def pick_and_roll(self):
        self.phase("pick_broom")
        s = "left"
        bg = self.bg
        u2 = bg["u"]
        h_top = float(bg["h_head"])
        al0 = float(bg["al_l"])
        steps = list(V["air_left_steps"])
        als, pts = [], []
        for attempt in range(1 + (int(V["lift_retakes"]) if V.get("lift_check") else 0)):
            sh = -float(V["lift_retake_shift"]) * attempt
            als = [al0 + d + sh for d in steps]
            pts = [self._head_pt(a) for a in als]
            if attempt:
                self.event("broom_retake_shift", attempt=attempt, shift=round(sh, 4))
            self.event("a1_left_head_pts", attempt=attempt, al=[round(a, 4) for a in als],
                       pts=[np.round(p, 4).tolist() for p in pts], h_top=round(h_top, 4), hh=round(float(bg["hh"]), 4))
            got = yield from self.take_handle(s, pts, u2, h_top, V["pitches"], "broom")
            if got is None:
                self.event("a1_pick", ok=False, attempt=attempt, why="no_grasp")
                return False
            Rg, e, xy, pitch = got
            w0, _ = self.tcp_of(s, e)
            for k in range(1, 7):
                yield from self.go(s, w0 + np.array([0, 0, V["lift_h"] * k / 6]), Rg, e=e, max_step=0.03, tol=0.01,
                                   max_actions=3)
            g_lift = float(self.obs["grip"][s])
            self.event("broom_lift", grip=round(g_lift, 4), held=self.held(s), attempt=attempt, head=True)
            weak = g_lift < V["lift_min"]
            if not V.get("lift_check") or not weak or attempt == int(V["lift_retakes"]):
                break
            yield from self.go(s, w0 + np.array([0, 0, 0.004]), Rg, e=e, max_step=0.02, tol=0.006, max_actions=10)
            self.grip[s] = 1.0
            yield from self.wait(2)
            yield from self.go(s, w0 + np.array([0, 0, 0.06]), Rg, e=e, max_step=0.03, max_actions=6)
        self.e_grip = e
        i = int(np.argmin([float(np.linalg.norm(np.asarray(p) - np.asarray(xy))) for p in pts]))
        hc = np.asarray(bg["head"], float)
        al_g = float((w0[:2] - hc) @ u2)
        ax = np.asarray(bg["pt"](al_g), float)
        off_w0 = np.array([ax[0] - w0[0], ax[1] - w0[1], 0.0])
        self.off_g = Rg.T @ off_w0
        bg["al_l"] = al_g
        bg["al_r"] = al_g + V["air_gap"]
        u3 = np.array([u2[0], u2[1], 0.0])
        b3 = np.array([bg["b"][0], bg["b"][1], 0.0])
        self.u_g = Rg.T @ u3
        self.b_g = Rg.T @ b3
        self.save_wrist_frame(s, "lw_lifted")
        self.event("a1_pick", ok=self.held(s), grip=round(float(self.obs["grip"][s]), 4), pt=i, al_plan=round(als[i], 4),
                   al_g=round(al_g, 4), pitch=pitch, axis_off=np.round(off_w0, 4).tolist())
        if not self.held(s):
            return False
        rx, ry = V["roll_xy"]
        Hs = np.array([rx, ry, self.table_w((rx, ry)) + V["ho_h"]])
        cur, _ = self.tcp_of(s, e)
        n = int(np.linalg.norm(Hs - cur) / 0.03) + 1
        for k in range(1, n + 1):
            yield from self.go(s, cur + (Hs - cur) * k / n, Rg, e=e, max_step=0.04, tol=0.012, max_actions=3)
        th = 90.0 if np.linalg.norm(rotm(u3, 90.0) @ b3 + np.array([0, 0, 1.0])) < 0.3 else -90.0
        R1 = rotm(u3, th) @ Rg
        u_t = np.array(list(V["u_target"]) + [0.0])
        psi = math.degrees(math.atan2(u3[0] * u_t[1] - u3[1] * u_t[0], float(u3 @ u_t)))
        Rf = rotm([0, 0, 1], psi) @ R1
        nr = int(abs(th) / V["roll_step"]) + 1
        ny = int(abs(psi) / V["roll_step"]) + 1
        u3y = rotm([0, 0, 1], psi) @ u3
        Ry = rotm([0, 0, 1], psi) @ Rg
        seq = [rotm([0, 0, 1], psi * k / ny) @ Rg for k in range(1, ny + 1)]
        seq += [rotm(u3y, th * k / nr) @ Ry for k in range(1, nr + 1)]
        self.event("roll_plan", psi=round(psi, 1), th=th, approach_final=np.round(Rf[:, 0], 3).tolist(), yaw_first=True)
        ok = True
        for Rk in seq:
            st = yield from self.safe_go(s, Hs, Rk, e=e, max_step=0.03, tol=0.012, rot_tol=7.0, max_actions=4)
            if st == "jump":
                ok = False
                break
        if ok:
            yield from self.safe_go(s, Hs, Rf, e=e, max_step=0.02, tol=0.006, rot_tol=3.0, max_actions=8)
        yield from self.wait_until_still(n=2, max_actions=6)
        tcp, R = self.tcp_of(s, e)
        self.H = tcp
        self.Rl = R
        self.event("rolled", ok=ok, held=self.held(s), grip=round(float(self.obs["grip"][s]), 4),
                   rot_err=round(G.q_angle_deg(G.mat_to_q(R), G.mat_to_q(Rf)), 1),
                   u_now=np.round(R @ self.u_g, 3).tolist(), b_now=np.round(R @ self.b_g, 3).tolist(),
                   approach=np.round(R[:, 0], 3).tolist(), axis_off=np.round(R @ self.off_g, 4).tolist())
        self.save_frame("rolled")
        self.save_wrist_frame(s, "lw_rolled")
        return self.held(s) and ok


    def air_handover(self):
        self.phase("handover")
        bg = self.bg
        s = "right"
        u = self.Rl @ self.u_g
        b_now = self.Rl @ self.b_g
        u_h = unit([u[0], u[1], 0.0])
        off = self.Rl @ self.off_g
        al_r = float(bg["al_l"] + V["air_gap"])
        G_r = self.H + off + u * (al_r - bg["al_l"])
        Rr = self.grasp_R(s, u_h, 90.0, G.q_to_mat(self.qdown[s]))
        if V.get("ho_tilt"):
            f = Rr[:, 1]
            cands = [rotm(f, sg * V["ho_tilt"]) @ Rr for sg in (1.0, -1.0)]
            Rr = min(cands, key=lambda R: float(R[:, 0] @ np.array([u_h[0], u_h[1], 0.0])))
        e = V["e_right"]
        self.e_r = e
        self.event("ho_plan", G_r=np.round(G_r, 4), u=np.round(u, 3), b=np.round(b_now, 3), off=np.round(off, 4),
                   gap=round(al_r - bg["al_l"], 3), al_l=round(float(bg["al_l"]), 4), al_r=round(al_r, 4),
                   right_fingers=np.round(Rr[:, 1], 3).tolist(), air=True)
        self.grip[s] = 1.0
        pre = G_r + np.array([0, 0, V["right_pre"]])
        cur, _ = self.tcp_of(s, e)
        yield from self.safe_go(s, np.array([cur[0], cur[1], max(cur[2], pre[2])]), Rr, e=e, max_actions=10)
        st = yield from self.safe_go(s, pre, Rr, e=e, max_actions=30)
        err = float(np.linalg.norm(self.tcp_of(s, e)[0] - pre))
        self.event("right_pre", st=st, err=round(err, 4))
        if err > 0.02:
            self.event("a1_handover", ok=False, why="right_pre", err=round(err, 4))
            return False
        self.save_frame("ho_pre")
        st = yield from self.go(s, G_r, Rr, e=e, max_step=0.015, tol=0.004, max_actions=12, settle=True)
        tcp, _ = self.tcp_of(s, e)
        self.event("right_at_grip", st=st, err=np.round(tcp - G_r, 4))
        self.save_wrist_frame(s, "rw_pre_close")
        yield from self.set_grip(s, 0.0, n=3)
        yield from self.wait(2)
        g_close = float(self.obs["grip"][s])
        self.event("right_closed", grip=round(g_close, 4), held=self.held(s), left=round(float(self.obs["grip"]["left"]), 4))
        if not self.held(s):
            self.grip[s] = 1.0
            yield from self.wait(1)
            yield from self.go(s, pre, Rr, e=e, max_actions=8)
            self.event("a1_handover", ok=False, why="right_empty", grip=round(g_close, 4))
            return False
        self.Rr = Rr
        self.e_grip_r = e
        self.u_gr = Rr.T @ u
        self.b_gr = Rr.T @ b_now
        bg["al_r"] = al_r
        self.a1_hold_on = True
        yield from self.set_grip("left", 1.0, n=3)
        g_rel = float(self.obs["grip"][s])
        tl, Rl = self.tcp_of("left", self.e_grip)
        if V.get("air_withdraw_perp"):
            a = np.array([Rl[0, 0], Rl[1, 0], 0.0])
            uh3 = np.array([u_h[0], u_h[1], 0.0])
            d = -(a - (a @ uh3) * uh3)
            d = unit(d) if float(np.linalg.norm(d)) > 1e-6 else -unit(a)
            yield from self.go("left", tl + d * V["air_withdraw"], Rl, e=self.e_grip, max_step=0.02, max_actions=8)
            self.event("a1_left_out", dir=np.round(d, 3).tolist(), approach=np.round(Rl[:, 0], 3).tolist(),
                       grip=round(float(self.obs["grip"][s]), 4))
        else:
            yield from self.go("left", tl - Rl[:, 0] * 0.07, Rl, e=self.e_grip, max_step=0.02, max_actions=6)
        tl, _ = self.tcp_of("left", self.e_grip)
        yield from self.go("left", tl + np.array([0, 0, 0.06]), Rl, e=self.e_grip, max_actions=6)
        g_out = float(self.obs["grip"][s])
        tcp, _ = self.tcp_of(s, e)
        yield from self.rgo(tcp + np.array([0, 0, 0.04]), max_actions=6)
        yield from self.wait(1)
        g_lift = float(self.obs["grip"][s])
        self.event("handover_done", grip_right=round(g_lift, 4), held=self.held(s),
                   u_now=np.round(self.u_now(), 3).tolist(), b_now=np.round(self.Rr @ self.b_gr, 3).tolist(), air=True)
        self.save_wrist_frame(s, "rw_after")
        self.save_frame("ho_after")
        self.sweeper, self.steady = "right", "left"
        if self.held(s):
            lp = self.pose("left")
            far = lp[:3] + np.array([-V["hlc_dx"], -0.04, V["hlc_dz"]])
            yield from self.move("left", np.concatenate([far, lp[3:]]), max_actions=10)
            yield from self.move("left", np.concatenate([far, self.qdown["left"]]), max_actions=12)
            self.event("left_cleared", right_tcp=np.round(self.tcp_of(s, e)[0], 4),
                       grip=round(float(self.obs["grip"][s]), 4))
        held = self.held(s)
        self.event("a1_handover", ok=held, grip_close=round(g_close, 4), grip_left_open=round(g_rel, 4),
                   grip_left_out=round(g_out, 4), grip_lift=round(g_lift, 4),
                   grip_cleared=round(float(self.obs["grip"][s]), 4), al_r=round(al_r, 4))
        if not held:
            self.a1_hold_on = False
        return held


    def a1_hold(self, where):
        s = "right"
        tcp, _ = self.tcp_of(s, self.e_grip_r)
        self.event("a1_hold", where=where, grip=round(float(self.obs["grip"][s]), 4), held=self.held(s),
                   tcp=np.round(tcp, 4).tolist(), opens=len(self.a1_opens))

    def set_grip(self, s, v, n=2):
        if s == "right" and v >= 0.5 and self.a1_hold_on:
            self.a1_opens.append({"phase": self.state, "action": self.actions_used})
            self.event("a1_right_open", phase=self.state)
        yield from super().set_grip(s, v, n)

    def park_right(self):
        yield from super().park_right()
        self.a1_hold("parked")

    def place_dustpan(self):
        yield from super().place_dustpan()
        self.a1_hold("after_dustpan")

    def lay_broom(self):
        self.a1_hold("before_lay")
        self.a1_hold_on = False
        self.note("a1_right_opens_while_holding", list(self.a1_opens))
        yield from super().lay_broom()
