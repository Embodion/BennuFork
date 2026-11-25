"""Lean v3: perpendicular hand-over, right hand holds the broom top-down (bristles down) for sweeping."""

import math

import cv2
import numpy as np

from . import geom as G
from .lean import rotm, unit
from .lean2 import Lean2
from .variant import V


def handle_end_row(rgb, depth=None, far=0.06):
    """Right-wrist view at the pre-close pose -> lowest image row of the broom handle (or None).

    Handle = the light yellow component that enters from the top edge inside the central band (the handle runs from
    the left hand into the view).  With wrist depth, pixels more than ``far`` deeper than the handle where it enters
    at the top are dropped: the dustpan has the same colour and can lie under the handle, but at the pre-close pose
    the handle end is at most ~4 cm deeper than its top (ft7 frames c4-c8) while table / dustpan rim are >= 7 cm
    deeper.  Nearer pixels are never dropped (an inclined handle gets nearer toward its end)."""
    img = np.asarray(rgb)[..., :3].astype(np.uint8)
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    yel = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 40) & (hsv[..., 1] >= 40) & (hsv[..., 1] <= 160) & (hsv[..., 2] >= 150)
    band = slice(w // 2 - (3 * w) // 16, w // 2 + (3 * w) // 16)
    top = max(3, h // 20)

    def components(mask):
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < max(200, h * w // 600):
                continue
            comp = lab == i
            if comp[:top, band].any():
                out.append((comp, int(st[i, cv2.CC_STAT_AREA])))
        return out

    cands = components(yel)
    if not cands:
        return None
    if depth is not None:
        d = np.asarray(depth, float).reshape(h, w)
        best = None
        for comp, area in cands:
            dt = d[:top][comp[:top] & np.isfinite(d[:top])]
            dt = dt[dt > 0]
            if dt.size < 10:
                continue
            ref = float(np.median(dt))
            if best is None or ref < best[0]:
                best = (ref, comp)
        if best is not None:
            near = best[1] & np.isfinite(d) & (d > 0) & (d < best[0] + far)
            cut = components(near)
            if cut:
                comp = max(cut, key=lambda c: c[1])[0]
                return int(np.nonzero(comp[:, band].any(axis=1))[0].max())
    comp = max(cands, key=lambda c: c[1])[0]
    return int(np.nonzero(comp[:, band].any(axis=1))[0].max())


def bristle_share(rgb):
    """ft7c39: share of the top half of a left-wrist RGB view that is saturated bristle yellow (H 15-35, S >= 150,
    V >= 120; the pale handle has S < 150).  None without an image."""
    if rgb is None:
        return None
    hsv = cv2.cvtColor(np.asarray(rgb)[..., :3].astype(np.uint8), cv2.COLOR_RGB2HSV)
    top = hsv[: hsv.shape[0] // 2]
    m = (top[..., 0] >= 15) & (top[..., 0] <= 35) & (top[..., 1] >= 150) & (top[..., 2] >= 120)
    return float(m.mean())


class Lean3(Lean2):
    def pick_and_roll(self):
        self.phase("pick_broom")
        s = "left"
        bg = self.bg
        u2 = bg["u"]
        steps = list(V["neck_steps"])
        pts = [bg["pt"](bg["al_l"] + d) for d in steps]
        dirs = [bg["ldir"](bg["al_l"] + d) for d in steps]
        for attempt in range(1 + (int(V["lift_retakes"]) if V.get("lift_check") else 0)):
            if attempt and V.get("lift_retake_shift"):
                sh = float(V["lift_retake_shift"]) * attempt
                pts = [bg["pt"](bg["al_l"] + d + sh) for d in steps]
                dirs = [bg["ldir"](bg["al_l"] + d + sh) for d in steps]
                self.event("broom_retake_shift", attempt=attempt, shift=round(sh, 4))
            got = yield from self.take_handle(s, pts, u2, bg["h_handle"], V["pitches"], "broom", dirs=dirs)
            if got is None:
                return False
            Rg, e, xy, pitch = got
            w0, _ = self.tcp_of(s, e)
            for k in range(1, 7):
                yield from self.go(s, w0 + np.array([0, 0, V["lift_h"] * k / 6]), Rg, e=e, max_step=0.03, tol=0.01,
                                   max_actions=3)
            g_lift = float(self.obs["grip"][s])
            share = None
            if V.get("lift_bristle_max"):
                cam = (self.obs.get("raw_vision") or {}).get(f"cam_{s}_wrist") or {}
                share = bristle_share(cam.get("color"))
            self.event("broom_lift", grip=round(g_lift, 4), held=self.held(s), attempt=attempt,
                       bristle=None if share is None else round(share, 4))
            weak = g_lift < V["lift_min"] or (share is not None and share >= V["lift_bristle_max"])
            if not V.get("lift_check") or not weak or attempt == int(V["lift_retakes"]):
                break
            yield from self.go(s, w0 + np.array([0, 0, 0.004]), Rg, e=e, max_step=0.02, tol=0.006, max_actions=10)
            self.grip[s] = 1.0
            yield from self.wait(2)
            yield from self.go(s, w0 + np.array([0, 0, 0.06]), Rg, e=e, max_step=0.03, max_actions=6)
        self.e_grip = e
        self.bg["al_l"] = float(bg["al_l"] + (np.asarray(xy) - bg["p_l"]) @ u2)
        u3 = np.array([u2[0], u2[1], 0.0])
        b3 = np.array([bg["b"][0], bg["b"][1], 0.0])
        self.u_g = Rg.T @ u3
        self.b_g = Rg.T @ b3
        self.save_wrist_frame(s, "lw_lifted")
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
        if V.get("roll_yaw_first"):
            u3y = rotm([0, 0, 1], psi) @ u3
            Ry = rotm([0, 0, 1], psi) @ Rg
            seq = [rotm([0, 0, 1], psi * k / ny) @ Rg for k in range(1, ny + 1)]
            seq += [rotm(u3y, th * k / nr) @ Ry for k in range(1, nr + 1)]
        else:
            seq = [rotm(u3, th * k / nr) @ Rg for k in range(1, nr + 1)]
            seq += [rotm([0, 0, 1], psi * k / ny) @ R1 for k in range(1, ny + 1)]
        self.event("roll_plan", psi=round(psi, 1), th=th, approach_final=np.round(Rf[:, 0], 3).tolist(),
                   yaw_first=bool(V.get("roll_yaw_first")))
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
                   approach=np.round(R[:, 0], 3).tolist())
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
        G_r = self.H + u * (bg["al_r"] - bg["al_l"])
        Rr = self.grasp_R(s, u_h, 90.0, G.q_to_mat(self.qdown[s]))
        if V.get("ho_tilt"):
            f = Rr[:, 1]
            cands = [rotm(f, sg * V["ho_tilt"]) @ Rr for sg in (1.0, -1.0)]
            Rr = min(cands, key=lambda R: float(R[:, 0] @ np.array([u_h[0], u_h[1], 0.0])))
        self.e_r = V["e_right"]
        self.event("ho_plan", G_r=np.round(G_r, 4), u=np.round(u, 3), b=np.round(b_now, 3),
                   gap=round(bg["al_r"] - bg["al_l"], 3), right_fingers=np.round(Rr[:, 1], 3).tolist())
        if V["ho_rest"]:
            yield from self.rest_on_table()
            u = self.Rl @ self.u_g
            G_r = self.H + u * (bg["al_r"] - bg["al_l"])
        self.grip[s] = 1.0
        pre = G_r + np.array([0, 0, V["right_pre"]])
        cur, _ = self.tcp_of(s, self.e_r)
        yield from self.safe_go(s, np.array([cur[0], cur[1], max(cur[2], pre[2])]), Rr, e=self.e_r, max_actions=10)
        st = yield from self.safe_go(s, pre, Rr, e=self.e_r, max_actions=30)
        err = float(np.linalg.norm(self.tcp_of(s, self.e_r)[0] - pre))
        self.event("right_pre", st=st, err=round(err, 4))
        if err > 0.02:
            return False
        st = yield from self.go(s, G_r, Rr, e=self.e_r, max_step=0.015, tol=0.004, max_actions=12, settle=True)
        tcp, _ = self.tcp_of(s, self.e_r)
        self.event("right_at_grip", st=st, err=np.round(tcp - G_r, 4))
        if V.get("ho_wrist_align"):
            moved = yield from self.wrist_align_right(Rr, u)
            self.bg["al_r"] = float(self.bg["al_r"] - moved)
        self.save_wrist_frame(s, "rw_pre_close")
        yield from self.set_grip(s, 0.0, n=3)
        yield from self.wait(2)
        self.event("right_closed", grip=round(float(self.obs["grip"][s]), 4), held=self.held(s))
        if not self.held(s):
            self.grip[s] = 1.0
            yield from self.wait(1)
            yield from self.go(s, pre, Rr, e=self.e_r, max_actions=8)
            return False
        self.Rr = Rr
        self.e_grip_r = self.e_r
        self.u_gr = Rr.T @ u
        self.b_gr = Rr.T @ b_now
        yield from self.set_grip("left", 1.0, n=3)
        tl, Rl = self.tcp_of("left", self.e_grip)
        yield from self.go("left", tl - Rl[:, 0] * 0.07, Rl, e=self.e_grip, max_step=0.02, max_actions=6)
        tl, _ = self.tcp_of("left", self.e_grip)
        yield from self.go("left", tl + np.array([0, 0, 0.06]), Rl, e=self.e_grip, max_actions=6)
        tcp, _ = self.tcp_of(s, self.e_r)
        yield from self.rgo(tcp + np.array([0, 0, 0.04]), max_actions=6)
        yield from self.wait(1)
        self.event("handover_done", grip_right=round(float(self.obs["grip"][s]), 4), held=self.held(s),
                   u_now=np.round(self.u_now(), 3).tolist(), b_now=np.round(self.Rr @ self.b_gr, 3).tolist())
        self.save_wrist_frame(s, "rw_after")
        self.save_frame("ho_after")
        self.sweeper, self.steady = "right", "left"
        if self.held(s):
            lp = self.pose("left")
            if V.get("ho_left_clear"):
                far = lp[:3] + np.array([-V["hlc_dx"], -0.04, V["hlc_dz"]])
                yield from self.move("left", np.concatenate([far, lp[3:]]), max_actions=10)
                yield from self.move("left", np.concatenate([far, self.qdown["left"]]), max_actions=12)
                self.event("left_cleared", right_tcp=np.round(self.tcp_of(s, self.e_r)[0], 4),
                           grip=round(float(self.obs["grip"][s]), 4))
            else:
                yield from self.move("left", np.concatenate([lp[:3] + [0, -0.04, 0.04], self.qdown["left"]]),
                                     max_actions=12)
        return self.held(s)

    def wrist_align_right(self, Rr, u):
        """ft7c9: before closing, slide the open right hand toward the head along the handle until the handle end sits at the pinch in its own wrist view."""
        s = "right"
        uh = unit([u[0], u[1], 0.0])
        t0, _ = self.tcp_of(s, self.e_r)
        rows, steps = [], 0
        for _ in range(V["ho_align_max"]):
            cam = (self.obs.get("raw_vision") or {}).get(f"cam_{s}_wrist") or {}
            rgb, dep = cam.get("color"), cam.get("depth")
            if rgb is None:
                break
            h = int(np.asarray(rgb).shape[0])
            row = handle_end_row(rgb, dep)
            rows.append(None if row is None else round(row / h, 3))
            if row is None or row >= V["ho_align_row"] * h or steps * V["ho_align_step"] >= V["ho_align_limit"] - 1e-6:
                break
            tcp, _ = self.tcp_of(s, self.e_r)
            yield from self.go(s, tcp - uh * V["ho_align_step"], Rr, e=self.e_r, max_step=0.01, tol=0.002,
                               max_actions=4, settle=True)
            steps += 1
        t1, _ = self.tcp_of(s, self.e_r)
        moved = max(0.0, float((t0 - t1)[:2] @ uh[:2]))
        self.event("ho_wrist_align", rows=rows, steps=steps, moved=round(moved, 4))
        return moved

    def rest_on_table(self):
        s = "left"
        e = self.e_grip
        tw = self.table_w(self.H[:2])
        for _ in range(18):
            cur, _ = self.tcp_of(s, e)
            cmd = np.array([self.H[0], self.H[1], cur[2] - 0.01])
            self.hold[s] = self.ee_for(s, cmd, self.Rl, e)
            yield self._action({s: self.hold[s]})
            new, _ = self.tcp_of(s, e)
            if cur[2] - new[2] < 0.004:
                self.H = np.array([self.H[0], self.H[1], float(new[2]) + 0.003])
                self.hold[s] = self.ee_for(s, self.H, self.Rl, e)
                yield self._action({s: self.hold[s]})
                self.event("rested", h=round(float(new[2] - tw), 4))
                return
        self.event("rest_none")


    def rgo(self, w_tcp, R=None, **kw):
        kw.setdefault("max_step", 0.03)
        kw.setdefault("max_actions", 20)
        st = yield from self.safe_go("right", np.asarray(w_tcp, float), self.Rr if R is None else R,
                                     e=self.e_grip_r, **kw)
        return st

    def to_park(self):
        px, py, ph = V["park"]
        tw = self.table_w((min(px, 0.3), py))
        tcp, _ = self.tcp_of("right", self.e_grip_r)
        yield from self.rgo(np.array([tcp[0], tcp[1], max(tcp[2], tw + ph)]), max_actions=8)
        st = yield from self.rgo(np.array([px, py, tw + ph]), max_actions=25)
        return st

    def park_right(self):
        self.phase("park_right")
        st = yield from self.to_park()
        self.event("parked", st=st, grip=round(float(self.obs["grip"]["right"]), 4), held=self.held("right"))
        self.save_frame("parked")

    def touch_height(self, hc):
        tcp_xy = self.tcp_for_head(hc)
        tw = self.table_w(tcp_xy)
        yield from self.rgo(np.array([tcp_xy[0], tcp_xy[1], tw + 0.10]), max_actions=20)
        for _ in range(16):
            cur, _ = self.tcp_of("right", self.e_grip_r)
            cmd = np.array([tcp_xy[0], tcp_xy[1], cur[2] - 0.008])
            self.hold["right"] = self.ee_for("right", cmd, self.Rr, self.e_grip_r)
            yield self._action({"right": self.hold["right"]})
            new, _ = self.tcp_of("right", self.e_grip_r)
            if cur[2] - new[2] < 0.004:
                h = float(new[2] - tw)
                self.event("touch", h=round(h, 4), at=np.round(new, 3).tolist())
                return h
        self.event("touch_none")
        return None

    def stroke(self, hc0, hc1, z_h, tag, lip_x=None, lead=None):
        t0 = self.tcp_for_head(hc0)
        t1 = self.tcp_for_head(hc1)
        cur, _ = self.tcp_of("right", self.e_grip_r)
        up = max(cur[2], self.table_w(t0) + z_h + V["clear_h"])
        yield from self.rgo(np.array([cur[0], cur[1], up]), max_actions=6)
        yield from self.rgo(np.array([t0[0], t0[1], up]), max_actions=20)
        st0 = yield from self.rgo(np.array([t0[0], t0[1], self.table_w(t0) + z_h]), max_step=0.02, max_actions=8)
        n = int(np.linalg.norm(t1 - t0) / V["sweep_step"]) + 1
        for k in range(1, n + 1):
            t = t0 + (t1 - t0) * k / n
            lift = 0.0
            if lip_x is not None and lead is not None:
                fx = self.head_c(t)[0] + lead
                lift = V["lip_lift"] * float(np.clip((lip_x + 0.03 - fx) / 0.03, 0.0, 1.0))
            yield from self.rgo(np.array([t[0], t[1], self.table_w(t) + z_h + lift]), tol=0.008, max_actions=2)
        tcp, _ = self.tcp_of("right", self.e_grip_r)
        self.event("stroke", tag=tag, hc0=np.round(hc0, 3).tolist(), hc1=np.round(hc1, 3).tolist(), st0=st0,
                   end_err=round(float(np.linalg.norm(tcp[:2] - t1)), 4), held=self.held("right"))
        yield from self.rgo(tcp + np.array([0, 0, V["clear_h"]]), max_actions=5)

    def sweep_rounds(self):
        """Push each block in -x with the head's long side (handle along -y)."""
        self.phase("sweep")
        pm = self.pan_now
        E = np.asarray(pm["entry"], float)
        C = np.asarray(pm["xy"], float)
        yc = float(E[1])
        half_open = max(0.0, 0.5 * pm["pan_width"] - V["open_margin"])
        u = self.u_now()
        face = abs(u[0]) * self.bg["hh"] + abs(u[1]) * 0.5 * self.bm["head_width"]
        cubes = self.scan_cubes("sweep_scan0")
        if not cubes:
            cubes = [c for c in getattr(self, "cubes0", [])]
        if self.sweep_z is None and cubes:
            c = max(cubes, key=lambda c: c[0])
            h = yield from self.touch_height(np.array([c[0] + 0.08, c[1] - 0.05]))
            self.sweep_z = (h if h is not None else 0.04) - V["press"]
        for it in range(V["sweep_iters"]):
            if not cubes or self.left_budget() < 120:
                break
            for c in sorted(cubes, key=lambda c: c[0]):
                if self.left_budget() < 110:
                    break
                cy = float(np.clip(c[1], yc - half_open, yc + half_open))
                hc0 = np.array([c[0] + face + V["tip_back"], cy])
                hc1 = np.array([C[0] + V["push_in"] + face, cy])
                if hc0[0] <= hc1[0]:
                    continue
                yield from self.stroke(hc0, hc1, self.sweep_z, f"push{it}", lip_x=E[0], lead=-face)
            yield from self.to_park()
            yield from self.wait(1)
            cubes = self.scan_cubes(f"sweep_scan{it + 1}")
        self.note("sweep_left", len(cubes))

    def lay_broom(self):
        self.phase("lay_broom")
        pm = self.pan_now
        xmax = float(np.asarray(pm["hull"])[:, 0].max())
        hc = np.array([max(V["lay_x"], xmax + V["lay_gap"]), V["lay_y"]])
        t = self.tcp_for_head(hc)
        tw = self.table_w(t)
        z = tw + (self.sweep_z if self.sweep_z is not None else 0.04) + 0.012
        yield from self.rgo(np.array([t[0], t[1], z + 0.06]), max_actions=20, ignore_reserve=True)
        yield from self.rgo(np.array([t[0], t[1], z]), max_actions=8, ignore_reserve=True)
        yield from self.set_grip("right", 1.0, n=2)
        tcp, _ = self.tcp_of("right", self.e_grip_r)
        yield from self.go("right", tcp + np.array([0, 0, 0.08]), self.Rr, e=self.e_grip_r, max_actions=6,
                           ignore_reserve=True)
        self.event("broom_laid", hc=np.round(hc, 3).tolist(), pan_xmax=round(xmax, 3))
        self.save_frame("laid")
