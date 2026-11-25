"""Lean v3: natural right-hand hold (approach ~+y, pinch vertical, handle along x, head to the left)."""

import math

import numpy as np

from . import geom as G, scene as SC
from .lean import LeanPolicy, rotm, unit
from .variant import V


class Lean2(LeanPolicy):

    def pick_and_roll(self):
        if V.get("drag_first"):
            yield from self.drag_broom_closer()
        self.phase("pick_broom")
        s = "left"
        bg = self.bg
        u2 = bg["u"]
        steps = list(V["neck_steps"])
        pts = [bg["pt"](bg["al_l"] + d) for d in steps]
        dirs = [bg["ldir"](bg["al_l"] + d) for d in steps]
        got = yield from self.take_handle(s, pts, u2, bg["h_handle"], V["pitches"], "broom", dirs=dirs)
        if got is None:
            return False
        Rg, e, xy, pitch = got
        self.e_grip = e
        self.bg["al_l"] = float(bg["al_l"] + (np.asarray(xy) - bg["p_l"]) @ u2)
        self.save_wrist_frame(s, "lw_grasp")
        u3 = np.array([u2[0], u2[1], 0.0])
        b3 = np.array([bg["b"][0], bg["b"][1], 0.0])
        self.u_g = Rg.T @ u3
        self.b_g = Rg.T @ b3
        w0, _ = self.tcp_of(s, e)
        for k in range(1, 7):
            yield from self.go(s, w0 + np.array([0, 0, V["lift_h"] * k / 6]), Rg, e=e, max_step=0.03, tol=0.01,
                               max_actions=3)
        self.event("broom_lift", grip=round(float(self.obs["grip"][s]), 4), held=self.held(s))
        self.save_wrist_frame(s, "lw_lifted")
        if not self.held(s):
            return False
        rx, ry = V["roll_xy"]
        Hs = np.array([rx, ry, self.table_w((rx, ry)) + V["ho_h"]])
        cur, _ = self.tcp_of(s, e)
        n = int(np.linalg.norm(Hs - cur) / 0.03) + 1
        for k in range(1, n + 1):
            yield from self.go(s, cur + (Hs - cur) * k / n, Rg, e=e, max_step=0.04, tol=0.012, max_actions=3)
        u_t = np.array([1.0, 0.0, 0.0])
        psi = math.degrees(math.atan2(u3[0] * u_t[1] - u3[1] * u_t[0], float(u3 @ u_t)))
        Ryaw = rotm([0, 0, 1], psi)
        b1 = Ryaw @ b3
        th = 90.0 if np.linalg.norm(rotm(u_t, 90.0) @ b1 + np.array([0, 0, 1.0])) < 0.3 else -90.0
        Rf = rotm(u_t, th) @ Ryaw @ Rg
        nr = int(abs(th) / V["roll_step"]) + 1
        ny = int(abs(psi) / V["roll_step"]) + 1
        seq = []
        if V["yaw_first"]:
            seq += [Ryaw_k @ Rg for Ryaw_k in (rotm([0, 0, 1], psi * k / ny) for k in range(1, ny + 1))]
            seq += [rotm(u_t, th * k / nr) @ Ryaw @ Rg for k in range(1, nr + 1)]
        else:
            seq += [rotm(u3, th * k / nr) @ Rg for k in range(1, nr + 1)]
            R1 = rotm(u3, th) @ Rg
            seq += [rotm([0, 0, 1], psi * k / ny) @ R1 for k in range(1, ny + 1)]
        self.event("roll_plan", psi=round(psi, 1), th=th, yaw_first=V["yaw_first"],
                   approach_final=np.round(Rf[:, 0], 3).tolist())
        ok = True
        for Rk in seq:
            st = yield from self.safe_go(s, Hs, Rk, e=e, max_step=0.03, tol=0.012, rot_tol=7.0, max_actions=4)
            if st == "jump":
                ok = False
                break
        if ok:
            st = yield from self.safe_go(s, Hs, Rf, e=e, max_step=0.02, tol=0.006, rot_tol=3.0, max_actions=8)
        yield from self.wait_until_still(n=2, max_actions=6)
        tcp, R = self.tcp_of(s, e)
        self.H = tcp
        self.Rl = R
        self.event("rolled", ok=ok, grip=round(float(self.obs["grip"][s]), 4), held=self.held(s),
                   rot_err=round(G.q_angle_deg(G.mat_to_q(R), G.mat_to_q(Rf)), 1),
                   u_now=np.round(R @ self.u_g, 3).tolist(), b_now=np.round(R @ self.b_g, 3).tolist(),
                   approach=np.round(R[:, 0], 3).tolist())
        self.save_frame("rolled")
        self.save_wrist_frame(s, "lw_rolled")
        return self.held(s) and ok


    def air_handover(self):
        self.phase("handover")
        bg = self.bg
        e = self.e_grip
        s = "right"
        u = self.Rl @ self.u_g
        b_now = self.Rl @ self.b_g
        G_r = self.H + u * (bg["al_r"] - bg["al_l"])
        a_l = self.Rl[:, 0]
        a_r = unit([a_l[0], a_l[1], 0.0])
        if V.get("right_ap") is not None:
            a_r = unit(list(V["right_ap"]) + [0.0])
        cands = []
        for f in (np.array([0, 0, 1.0]), np.array([0, 0, -1.0])):
            R = self.R_ah(a_r, f)
            cands.append((G.q_angle_deg(G.mat_to_q(R), self.pose(s)[3:]), R))
        cands.sort(key=lambda c: c[0])
        self.event("ho_plan", G_r=np.round(G_r, 4), a_r=np.round(a_r, 3), u=np.round(u, 3), b=np.round(b_now, 3),
                   gap=round(bg["al_r"] - bg["al_l"], 3))
        self.Rr = None
        for _, R in cands:
            pre = G_r - a_r * V["right_pre"] + np.array([0, 0, 0.02])
            self.grip[s] = 1.0
            cur, _ = self.tcp_of(s, e)
            mid = 0.5 * (cur + pre) + np.array([0, 0, 0.05])
            yield from self.safe_go(s, mid, R, e=e, max_actions=20)
            st = yield from self.safe_go(s, pre, R, e=e, max_actions=25)
            err = float(np.linalg.norm(self.tcp_of(s, e)[0] - pre))
            rerr = G.q_angle_deg(self.pose(s)[3:], G.mat_to_q(R))
            self.event("right_pre", st=st, err=round(err, 4), rerr=round(rerr, 1))
            if err < 0.02 and rerr < 8.0:
                self.Rr = R
                break
        if self.Rr is None:
            return False
        self.save_frame("ho_pre")
        yield from self.go(s, G_r - a_r * 0.02, self.Rr, e=e, max_step=0.02, tol=0.006, max_actions=10)
        st = yield from self.go(s, G_r, self.Rr, e=e, max_step=0.01, tol=0.004, max_actions=8, settle=True)
        tcp, _ = self.tcp_of(s, e)
        self.event("right_at_grip", st=st, err=np.round(tcp - G_r, 4))
        self.save_wrist_frame(s, "rw_pre_close")
        yield from self.set_grip(s, 0.0, n=3)
        yield from self.wait(1)
        self.event("right_closed", grip=round(float(self.obs["grip"][s]), 4), held=self.held(s))
        if not self.held(s):
            self.grip[s] = 1.0
            yield from self.wait(1)
            yield from self.go(s, G_r - a_r * V["right_pre"], self.Rr, e=e, max_actions=8)
            return False
        self.u_gr = self.Rr.T @ u
        self.b_gr = self.Rr.T @ b_now
        yield from self.set_grip("left", 1.0, n=3)
        tl, Rl = self.tcp_of("left", e)
        yield from self.go("left", tl - Rl[:, 0] * 0.07, Rl, e=e, max_step=0.02, max_actions=6)
        tl, _ = self.tcp_of("left", e)
        yield from self.go("left", tl + np.array([-0.05, 0, 0.06]), Rl, e=e, max_actions=6)
        yield from self.wait(1)
        self.event("handover_done", grip_right=round(float(self.obs["grip"][s]), 4), held=self.held(s))
        self.save_wrist_frame(s, "rw_after")
        self.save_frame("ho_after")
        self.sweeper, self.steady = "right", "left"
        return self.held(s)


    def rgo(self, w_tcp, R=None, **kw):
        kw.setdefault("max_step", 0.03)
        kw.setdefault("max_actions", 20)
        st = yield from self.safe_go("right", np.asarray(w_tcp, float), self.Rr if R is None else R,
                                     e=self.e_grip, **kw)
        return st

    def u_now(self):
        return self.Rr @ self.u_gr

    def head_c(self, tcp_xy):
        """Head-centre xy for a right TCP xy (current hold)."""
        u = self.u_now()
        return np.asarray(tcp_xy, float)[:2] - u[:2] * self.bg["al_r"]

    def tcp_for_head(self, hc):
        u = self.u_now()
        return np.asarray(hc, float)[:2] + u[:2] * self.bg["al_r"]

    def tip_off(self):
        u = self.u_now()
        return -unit([u[0], u[1]]) * self.bg["hh"]

    def park_right(self):
        self.phase("park_right")
        px, py, ph = V["park"]
        tw = self.table_w((min(px, 0.3), py))
        tcp, _ = self.tcp_of("right", self.e_grip)
        yield from self.rgo(np.array([tcp[0], tcp[1], max(tcp[2], tw + ph)]), max_actions=8)
        st = yield from self.rgo(np.array([px, py, tw + ph]), max_actions=25)
        self.event("parked", st=st, grip=round(float(self.obs["grip"]["right"]), 4), held=self.held("right"))
        self.save_frame("parked")


    def place_dustpan(self):
        cubes = [SC.cube_grasp(o)[0] for o in self.scene0.of("cube")]
        for o in self.scene0.of("cubes_merged"):
            cubes.extend([c[0] for c in SC.split_cubes(o, getattr(o, "split", 2))])
        self.cubes0 = cubes
        if cubes:
            self.entry_x = float(min(V["pan_entry_x"], min(c[0] for c in cubes) - V["entry_gap"]))
        yield from super().place_dustpan()


    def touch_height(self, hc):
        """Lower the held broom at head-centre ``hc`` until the bristles stop it -> TCP height above table."""
        tcp_xy = self.tcp_for_head(hc)
        tw = self.table_w(tcp_xy)
        yield from self.rgo(np.array([tcp_xy[0], tcp_xy[1], tw + 0.10]), max_actions=20)
        for _ in range(16):
            cur, _ = self.tcp_of("right", self.e_grip)
            cmd = np.array([tcp_xy[0], tcp_xy[1], cur[2] - 0.008])
            self.hold["right"] = self.ee_for("right", cmd, self.Rr, self.e_grip)
            yield self._action({"right": self.hold["right"]})
            new, _ = self.tcp_of("right", self.e_grip)
            if cur[2] - new[2] < 0.004:
                h = float(new[2] - tw)
                self.event("touch", h=round(h, 4), at=np.round(new, 3).tolist())
                return h
        self.event("touch_none")
        return None

    def stroke(self, hc0, hc1, z_h, tag, lip_x=None):
        """Head centre from hc0 to hc1 at TCP height ``z_h`` above the table."""
        t0 = self.tcp_for_head(hc0)
        t1 = self.tcp_for_head(hc1)
        cur, _ = self.tcp_of("right", self.e_grip)
        up = max(cur[2], self.table_w(t0) + z_h + V["clear_h"])
        yield from self.rgo(np.array([cur[0], cur[1], up]), max_actions=6)
        yield from self.rgo(np.array([t0[0], t0[1], up]), max_actions=20)
        st0 = yield from self.rgo(np.array([t0[0], t0[1], self.table_w(t0) + z_h]), max_step=0.02, max_actions=8)
        n = int(np.linalg.norm(t1 - t0) / V["sweep_step"]) + 1
        for k in range(1, n + 1):
            t = t0 + (t1 - t0) * k / n
            lift = 0.0
            if lip_x is not None:
                hx = self.head_c(t)[0] + self.tip_off()[0]
                lift = V["lip_lift"] * float(np.clip((lip_x + 0.03 - hx) / 0.03, 0.0, 1.0))
            yield from self.rgo(np.array([t[0], t[1], self.table_w(t) + z_h + lift]), tol=0.008, max_actions=2)
        tcp, _ = self.tcp_of("right", self.e_grip)
        self.event("stroke", tag=tag, hc0=np.round(hc0, 3).tolist(), hc1=np.round(hc1, 3).tolist(), st0=st0,
                   end_err=round(float(np.linalg.norm(tcp[:2] - t1)), 4), held=self.held("right"))
        yield from self.rgo(tcp + np.array([0, 0, V["clear_h"]]), max_actions=5)

    def sweep_rounds(self):
        self.phase("sweep")
        pm = self.pan_now
        E = np.asarray(pm["entry"], float)
        C = np.asarray(pm["xy"], float)
        yc = float(E[1])
        half_open = 0.5 * pm["pan_width"] - V["open_margin"]
        cubes = self.scan_cubes("sweep_scan0")
        if not cubes:
            cubes = [c for c in getattr(self, "cubes0", [])]
        if self.sweep_z is None and cubes:
            c = max(cubes, key=lambda c: c[0])
            h = yield from self.touch_height(np.array([c[0] + 0.07 + self.bg["hh"], c[1] + 0.06]))
            self.sweep_z = (h if h is not None else self.bg["Db"]) - V["press"]
        tipo = self.tip_off()
        for it in range(V["sweep_iters"]):
            if not cubes or self.left_budget() < 120:
                break
            moved = []
            for c in sorted(cubes, key=lambda c: abs(c[1] - yc), reverse=True):
                if abs(c[1] - yc) <= half_open or self.left_budget() < 120:
                    moved.append(np.asarray(c, float))
                    continue
                sgn = 1.0 if yc > c[1] else -1.0
                hc0 = np.array([c[0], c[1] - sgn * (V["face_back"] + 0.015)])
                hc1 = np.array([c[0], yc - sgn * V["face_back"]])
                yield from self.stroke(hc0, hc1, self.sweep_z, f"gather{it}")
                moved.append(np.array([c[0], yc]))
            cubes = moved
            for c in sorted(cubes, key=lambda c: c[0]):
                if self.left_budget() < 110:
                    break
                cy = float(np.clip(c[1], yc - half_open, yc + half_open))
                tip0 = np.array([c[0] + V["tip_back"], cy])
                tip1 = np.array([C[0] + V["push_in"], cy])
                if tip0[0] <= tip1[0]:
                    continue
                yield from self.stroke(tip0 - tipo, tip1 - tipo, self.sweep_z, f"push{it}", lip_x=E[0])
            px, py, ph = V["park"]
            yield from self.rgo(np.array([px, py, self.table_w((min(px, 0.3), py)) + ph]), max_actions=20)
            yield from self.wait(1)
            cubes = self.scan_cubes(f"sweep_scan{it + 1}")
        self.note("sweep_left", len(cubes))

    def lay_broom(self):
        self.phase("lay_broom")
        pm = self.pan_now
        xmax = float(np.asarray(pm["hull"])[:, 0].max())
        hc = np.array([max(0.22, xmax + 0.16), -0.12])
        t = self.tcp_for_head(hc)
        tw = self.table_w(t)
        z = tw + (self.sweep_z if self.sweep_z is not None else self.bg["Db"]) + 0.015
        yield from self.rgo(np.array([t[0], t[1], z + 0.06]), max_actions=20, ignore_reserve=True)
        yield from self.rgo(np.array([t[0], t[1], z]), max_actions=8, ignore_reserve=True)
        yield from self.set_grip("right", 1.0, n=2)
        tcp, _ = self.tcp_of("right", self.e_grip)
        yield from self.go("right", tcp - self.Rr[:, 0] * 0.06 + np.array([0, 0, 0.04]), self.Rr, e=self.e_grip,
                           max_actions=6, ignore_reserve=True)
        self.event("broom_laid", hc=np.round(hc, 3).tolist(), pan_xmax=round(xmax, 3))
        self.save_frame("laid")
