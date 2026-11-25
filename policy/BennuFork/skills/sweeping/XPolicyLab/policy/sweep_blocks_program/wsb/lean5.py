
import math

import cv2
import numpy as np

from . import geom as G, livepan as LP, scene as SC
from .lean import rotm, unit
from .lean3 import Lean3
from .lean4 import Lean4
from .variant import V


def lip_blocks(rgb, fit, coef, pm, s_lo=-0.04, s_hi=0.05, lat_pad=0.02, min_px=25, max_px=600, h_c=0.0125):
    """ft7c16: blocks at the dustpan opening (on its flat front / lip / front corners, or touching it from outside) -> list of world xy."""
    img = np.asarray(rgb)[..., :3].astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H, S, Vv = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    pan_c = (H >= 15) & (H <= 38) & (S < 170)
    wood = (H >= 4) & (H <= 17) & (Vv < 200)
    sat = (S >= 90) & (Vv >= 90) & ~pan_c & ~wood
    pink = ((H <= 6) | (H >= 160)) & (S >= 35) & (Vv >= 200)
    m = (sat | pink).astype(np.uint8)
    vv, uu = np.nonzero(m)
    if len(uu) < min_px:
        return []
    a, b, c = coef
    t = np.asarray(fit.t["left"], float)
    Mw = np.stack([uu + 0.5, vv + 0.5, np.ones(len(uu))], -1) @ np.asarray(fit.M, float).T
    den = Mw[:, 2] - a * Mw[:, 0] - b * Mw[:, 1]
    d = (h_c - (t[2] - a * t[0] - b * t[1] - c)) / np.where(np.abs(den) > 1e-9, den, 1e-9)
    P = Mw[:, :2] * d[:, None] + t[None, :2]
    E = np.asarray(pm["entry"], float)
    v = np.asarray(pm["out"], float)
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    n = np.array([-v[1], v[0]])
    s = (E[None, :] - P) @ v
    lat = (P - E[None, :]) @ n
    keep = (d > 0) & (s >= s_lo) & (s <= s_hi) & (np.abs(lat) <= 0.5 * float(pm["pan_width"]) + lat_pad)
    if keep.sum() < min_px:
        return []
    km = np.zeros(m.shape, np.uint8)
    km[vv[keep], uu[keep]] = 1
    km = cv2.morphologyEx(km, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    k, lab, st, cen = cv2.connectedComponentsWithStats(km)
    out = []
    for j in range(1, k):
        if not (min_px <= st[j, cv2.CC_STAT_AREA] <= max_px):
            continue
        sel = lab[vv, uu] == j
        if sel.sum() < min_px:
            continue
        out.append(P[sel].mean(0))
    return out


def handle_offset(rgb, min_px=300):
    if rgb is None:
        return None
    hsv = cv2.cvtColor(np.asarray(rgb)[..., :3].astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, w = hsv.shape[:2]
    b = hsv[int(0.4 * h):int(0.95 * h)]
    m = ((b[..., 0] >= 15) & (b[..., 0] <= 40) & (b[..., 1] >= 40) & (b[..., 1] <= 170) & (b[..., 2] >= 120)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = None
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_px:
            continue
        d = abs(cen[i][0] - w / 2)
        if best is None or d < best[0]:
            best = (d, i)
    if best is None:
        return None
    return float((cen[best[1]][0] - w / 2) / w)


def bristle_far(rgb, fit, coef, tcp_xy, uh, hh, h_b, cubes=(), across=0.04, cube_r=0.035, min_px=60):
    """ft7c14: far end of the held broom's bristle block in the head image -> (distance from the TCP toward the head
    along -uh, n pixels used); far = None when too few pixels.

    Bristles = saturated yellow-orange pixels (H 15-32, S >= 130, V >= 120; the light handle and the dustpan are
    S <= 110).  Each pixel's ray (camera fit, left ee-target space) is cut with the plane h_b above the measured table
    (no ft7 depth on the thin bristles).  Only points beside the believed head (|across| < ``across``, 0..2*hh+12 cm
    toward the head from the TCP) and away from detected blocks count.  The far (+head) end is never under the gripper,
    which holds the handle on the other side of the head."""
    img = np.asarray(rgb)[..., :3].astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 32) & (hsv[..., 1] >= 130) & (hsv[..., 2] >= 120)
    vv, uu = np.nonzero(m)
    if len(uu) < min_px:
        return None, int(len(uu))
    a, b, c = coef
    t = np.asarray(fit.t["left"], float)
    Mw = np.stack([uu + 0.5, vv + 0.5, np.ones(len(uu))], -1) @ np.asarray(fit.M, float).T
    den = Mw[:, 2] - a * Mw[:, 0] - b * Mw[:, 1]
    d = (h_b - (t[2] - a * t[0] - b * t[1] - c)) / np.where(np.abs(den) > 1e-9, den, 1e-9)
    P = Mw[:, :2] * d[:, None] + t[None, :2]
    rel = P - np.asarray(tcp_xy, float)[None, :2]
    uh = np.asarray(uh, float)[:2]
    along = rel @ (-uh)
    acr = rel @ np.array([-uh[1], uh[0]])
    sel = (d > 0) & (along > 0.0) & (along < 2.0 * hh + 0.12) & (np.abs(acr) < across)
    for cxy in cubes:
        sel &= np.linalg.norm(P - np.asarray(cxy, float)[None, :2], axis=1) > cube_r
    if sel.sum() < min_px:
        return None, int(sel.sum())
    return float(np.percentile(along[sel], 95)), int(sel.sum())


class Lean5(Lean4):
    def reset(self):
        super().reset()
        self.hr_al0 = None
        self.last_cubes = None
        self.Rr_base = None

    def air_handover(self):
        if V["ho_style"] == "top":
            ok = yield from Lean3.air_handover(self)
            return ok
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
        t = math.radians(V["pinch_tilt"])
        cands = []
        for sg in (1.0, -1.0):
            f = math.cos(t) * u_h * sg + math.sin(t) * np.array([0, 0, 1.0]) * sg
            for flip in (1.0, -1.0):
                ff = f * flip if V["pinch_tilt"] >= 89.0 else f
                R = self.R_ah(a_r, ff)
                cands.append((G.q_angle_deg(G.mat_to_q(R), self.pose(s)[3:]), R))
                if V["pinch_tilt"] >= 89.0:
                    break
        cands.sort(key=lambda c: c[0])
        self.event("ho_plan", G_r=np.round(G_r, 4), a_r=np.round(a_r, 3), u=np.round(u, 3), b=np.round(b_now, 3),
                   gap=round(bg["al_r"] - bg["al_l"], 3), n_cands=len(cands))
        Rr = None
        pre = G_r - a_r * V["right_pre"]
        for _, R in cands[:2]:
            self.grip[s] = 1.0
            cur, _ = self.tcp_of(s, e)
            yield from self.go(s, np.array([cur[0], cur[1], max(cur[2], pre[2] + 0.05)]), G.q_to_mat(self.pose(s)[3:]),
                               e=e, max_actions=8)
            st = yield from self.go(s, pre + np.array([0, 0, 0.05]), R, e=e, max_actions=40)
            st = yield from self.go(s, pre, R, e=e, max_actions=12)
            err = float(np.linalg.norm(self.tcp_of(s, e)[0] - pre))
            rerr = G.q_angle_deg(self.pose(s)[3:], G.mat_to_q(R))
            self.event("right_pre", st=st, err=round(err, 4), rerr=round(rerr, 1),
                       pinch=np.round(R[:, 1], 3).tolist())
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


    def gentle_touch(self, t_xy, z_from):
        """Lower the broom in V['touch_step'] steps at TCP xy until it stops following -> TCP height."""
        tw = self.table_w(t_xy)
        yield from self.rgo(np.array([t_xy[0], t_xy[1], tw + z_from]), max_step=0.02, max_actions=10)
        for _ in range(30):
            cur, _ = self.tcp_of("right", self.e_grip_r)
            cmd = np.array([t_xy[0], t_xy[1], cur[2] - V["touch_step"]])
            self.hold["right"] = self.ee_for("right", cmd, self.Rr, self.e_grip_r)
            yield self._action({"right": self.hold["right"]})
            new, _ = self.tcp_of("right", self.e_grip_r)
            if cur[2] - new[2] < 0.5 * V["touch_step"]:
                h = float(cur[2] - tw)
                self.event("touch", h=round(h, 4), at=np.round(new, 3).tolist())
                self.save_wrist_frame("right", "touch")
                self.save_frame("touch")
                return h
        self.event("touch_none")
        return None


    def lanes(self, cubes, yc, half_open, face_w):
        cs = sorted([np.asarray(c, float) for c in cubes], key=lambda c: c[1])
        out = []
        for c in cs:
            if out and abs(c[1] - out[-1][-1][1]) < 0.5 * face_w:
                out[-1].append(c)
            else:
                out.append([c])
        lanes = []
        for grp in out:
            y0 = float(np.mean([c[1] for c in grp]))
            y = float(np.clip(y0, yc - half_open, yc + half_open))
            lanes.append({"y": y, "y0": y0 if V["diag"] else y, "x_max": max(c[0] for c in grp), "n": len(grp)})
        lanes.sort(key=lambda L: -L["x_max"])
        return lanes

    def pass_left(self, lane, z_h, face, C, E, tag, evidence=False, hc1=None):
        """lift -> right -> down -> sweep left -> lift."""
        hc0 = np.array([lane["x_max"] + face + V["tip_back"], lane["y0"]])
        if hc1 is None:
            hc1 = np.array([C[0] + V["push_in"] + face, lane["y"]])
        if V.get("aligned_start") and lane.get("n", 1) == 1:
            b = np.array([lane["x_max"], lane["y0"]])
            dv = b - np.asarray(hc1, float)
            if float(np.linalg.norm(dv)) > 1e-6:
                hc0 = b + dv / float(np.linalg.norm(dv)) * (face + V["tip_back"])
        if hc0[0] <= hc1[0]:
            return
        alpha = 0.0
        if V.get("face_align"):
            if self.Rr_base is None:
                self.Rr_base = self.Rr.copy()
            dv = np.asarray(hc1, float) - np.asarray(hc0, float)
            alpha = float(np.clip(math.degrees(math.atan2(-dv[1], -dv[0])), -V["fa_max"], V["fa_max"]))
            self.Rr = rotm([0, 0, 1], alpha) @ self.Rr_base
        t0 = self.tcp_for_head(hc0)
        t1 = self.tcp_for_head(hc1)
        cur, _ = self.tcp_of("right", self.e_grip_r)
        up = self.table_w(t0) + z_h + V["clear_h"]
        yield from self.rgo(np.array([cur[0], cur[1], max(cur[2], up)]), max_actions=8)
        if evidence:
            self.save_frame(f"{tag}_1lift")
            self.save_wrist_frame("right", f"{tag}_1lift")
        yield from self.rgo(np.array([t0[0], t0[1], up]), max_actions=25)
        if evidence:
            self.save_frame(f"{tag}_2right")
            self.save_wrist_frame("right", f"{tag}_2right")
        st0 = yield from self.rgo(np.array([t0[0], t0[1], self.table_w(t0) + z_h]), max_step=0.01, max_actions=10)
        if evidence:
            self.save_frame(f"{tag}_3down")
            self.save_wrist_frame("right", f"{tag}_3down")
        if V.get("reseat") and self.n_pass > 0:
            ok = yield from self.reseat(t0, tag)
            if not ok:
                self.broom_lost = True
                if self.Rr_base is not None:
                    self.Rr = self.Rr_base
                return
        if V.get("head_reg"):
            yield from self.head_register(hc0, tag)
            t0 = self.tcp_for_head(hc0)
            t1 = self.tcp_for_head(hc1)
        self.n_pass += 1
        n = int(np.linalg.norm(t1 - t0) / V["sweep_step"]) + 1
        for k in range(1, n + 1):
            t = t0 + (t1 - t0) * k / n
            fx = self.head_c(t)[0] - face
            lift = V["lip_lift"] * float(np.clip((E[0] + 0.03 - fx) / 0.03, 0.0, 1.0))
            yield from self.rgo(np.array([t[0], t[1], self.table_w(t) + z_h + lift]), tol=0.008, max_actions=2)
            if evidence and k == n // 2:
                self.save_frame(f"{tag}_4sweep")
                self.save_wrist_frame("right", f"{tag}_4sweep")
        tcp, _ = self.tcp_of("right", self.e_grip_r)
        if evidence:
            self.save_frame(f"{tag}_4end")
        self.event("stroke", tag=tag, lane_y=round(lane["y"], 3), lane_y0=round(lane["y0"], 3), hc0=np.round(hc0, 3).tolist(),
                   hc1=np.round(hc1, 3).tolist(), st0=st0, z_h=round(z_h, 4),
                   end_err=round(float(np.linalg.norm(tcp[:2] - t1)), 4), held=self.held("right"), yaw=round(alpha, 1))
        yield from self.rgo(tcp + np.array([0, 0, 0.025]), max_step=0.008, max_actions=6)
        yield from self.rgo(tcp + np.array([0, 0, V["clear_h"]]), max_actions=6)
        if evidence:
            self.save_frame(f"{tag}_5lift")
        if V.get("face_align") and self.Rr_base is not None:
            self.Rr = self.Rr_base

    def head_register(self, hc, tag):
        """ft7c14: at the stroke start (bristles at the sweep height, after the re-seat) measure where the head really is along the handle and re-place the TCP so the head centre is at ``hc``."""
        s, e = "right", self.e_grip_r
        tcp, _ = self.tcp_of(s, e)
        u = self.u_now()
        uh = unit([u[0], u[1]])
        hh = float(self.bg["hh"])
        al = float(self.bg["al_r"])
        cubes = [np.asarray(c, float) for c in (getattr(self, "last_cubes", None) or [])]
        far, n = bristle_far(self.obs["rgb"], self.fit, self.scene0.coef, tcp[:2], uh, hh, V["hr_h"], cubes=cubes,
                             min_px=V["hr_min_px"])
        if far is None:
            self.event("head_reg", tag=tag, ok=False, n=n)
            return
        dal = float(far - hh - al)
        if getattr(self, "hr_al0", None) is None:
            self.hr_al0 = al
        ok = V["hr_lo"] <= far - hh - self.hr_al0 <= V["hr_hi"]
        moved = False
        if ok and abs(dal) >= V["hr_min"]:
            self.bg["al_r"] = al + dal
            new = self.tcp_for_head(hc)
            z = float(tcp[2])
            yield from self.rgo(np.array([tcp[0], tcp[1], z + V["hr_lift"]]), max_step=0.01, max_actions=3)
            yield from self.rgo(np.array([new[0], new[1], z + V["hr_lift"]]), max_step=0.015, max_actions=6)
            yield from self.rgo(np.array([new[0], new[1], z]), max_step=0.01, max_actions=3)
            moved = True
        cur, _ = self.tcp_of(s, e)
        self.event("head_reg", tag=tag, ok=ok, n=n, far=round(far, 4), dal=round(dal, 4), al_r=round(float(self.bg["al_r"]), 4),
                   moved=moved, err=round(float(np.linalg.norm(cur[:2] - self.tcp_for_head(hc))), 4))

    def reseat(self, t_xy, tag):
        s, e = "right", self.e_grip_r
        if not self.held(s):
            self.event("reseat", tag=tag, held=False, skipped="not_held")
            return False
        z = self.table_w(t_xy) + float(self.bg["Db"]) + V["rest_above"]
        g0 = round(float(self.obs["grip"][s]), 4)
        yield from self.rgo(np.array([t_xy[0], t_xy[1], z]), max_step=0.01, max_actions=4)
        tcp, _ = self.tcp_of(s, e)
        if float(np.linalg.norm(tcp - np.array([t_xy[0], t_xy[1], z]))) > 0.015:
            self.event("reseat", tag=tag, held=True, skipped="not_down", err=np.round(tcp - [t_xy[0], t_xy[1], z], 4))
            return True
        yield from self.set_grip(s, 1.0, n=2)
        yield from self.wait(1)
        tries = 0
        for dz in (0.0, -V["reseat_dz"]):
            tries += 1
            if dz:
                yield from self.set_grip(s, 1.0, n=2)
                yield from self.go(s, np.array([t_xy[0], t_xy[1], z + dz]), self.Rr, e=e, max_step=0.01,
                                   tol=0.004, max_actions=4)
            yield from self.set_grip(s, 0.0, n=3)
            yield from self.wait(2)
            if self.held(s) and not (V.get("reseat_min") and dz == 0.0
                                     and float(self.obs["grip"][s]) < V["reseat_min"]):
                break
        held = self.held(s)
        tcp, _ = self.tcp_of(s, e)
        self.event("reseat", tag=tag, grip_before=g0, grip=round(float(self.obs["grip"][s]), 4), held=held,
                   tries=tries, h=round(float(tcp[2] - self.table_w(t_xy)), 4))
        self.save_wrist_frame(s, f"{tag}_reseat")
        return held


    def live_pan(self, sc, tag):
        """Register the scene0 pan footprint in ``sc``.  Reliable -> self.pan_now follows it.  Returns reliable."""
        if getattr(self, "pf", None) is None:
            self.pf = LP.PanFrame(self.pan, self.pan_cells0)
        R0, t0 = self.pan_RT
        near = R0 @ np.asarray(self.pan["xy"], float) + t0
        self.pan_low = LP.low_cells(sc, near, radius=V["lp_radius"])
        res = LP.register(self.pf.ref, self.pan_low, (R0, t0), vis=LP.visible_fn(sc, self.fit))
        if res is None:
            self.event("live_pan", tag=tag, ok=False, n=len(self.pan_low))
            return False
        R, t, f1, f2 = res
        lv = self.pf.live(R, t)
        ok = f1 >= V["lp_f1"] and f2 >= V["lp_f2"]
        self.event("live_pan", tag=tag, ok=ok, f1=round(f1, 3), f2=round(f2, 3), n=len(self.pan_low),
                   C=np.round(lv["xy"], 4).tolist(), E=np.round(lv["entry"], 4).tolist(), yaw=round(lv["yaw"], 1),
                   moved=round(float(np.linalg.norm(lv["xy"] - self.pan_now["xy"])), 4))
        if ok:
            self.pan_now = lv
            self.pan_RT = (R, t)
            if lv["out"][0] >= 0.4:
                self.pan_fallback = lv
        return ok

    def park_checked(self):
        px, py, ph = V["park"]
        for _ in range(2):
            yield from self.to_park()
            yield from self.wait(1)
            tcp, _ = self.tcp_of("right", self.e_grip_r)
            if abs(tcp[0] - px) < V["park_tol"] and abs(tcp[1] - py) < V["park_tol"]:
                return True
        return False

    def scan_live(self, tag, parked=True):
        """-> (outside blocks, reliable).  Reliable = pan registered + right arm verified parked."""
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        if not sc.ok:
            self.event("cubes", tag=tag, ok=False)
            return [], False
        self.scene = sc
        found = [SC.cube_grasp(o)[0] for o in sc.of("cube")]
        for o in sc.of("cubes_merged"):
            found.extend([c[0] for c in SC.split_cubes(o, getattr(o, "split", 2))])
        self.last_cubes = [np.asarray(c, float) for c in found]
        reg = self.live_pan(sc, tag)
        pm = self.pan_now
        lipc = []
        if V.get("lip_colour") and parked and pm is not None:
            for c in lip_blocks(self.obs["rgb"], self.fit, self.scene0.coef, pm, s_lo=V["lip_s_lo"], s_hi=V["lip_s_hi"],
                                lat_pad=V["lip_lat_pad"]):
                if all(float(np.linalg.norm(c - np.asarray(f, float))) > V["lip_dedup"] for f in found):
                    lipc.append(np.asarray(c, float))
            found.extend(lipc)
            self.last_cubes = [np.asarray(c, float) for c in found]
        out, why, forced = [], [], []
        n_dep = len(found) - len(lipc)
        for i, c in enumerate(found):
            if reg:
                ins = LP.inside(pm, c, V["in_depth"], V["in_margin"])
                why.append(round(LP.depth_in(pm, c), 3))
            else:
                ring = LP.ring_share(self.pan_low, c)
                ins = ring >= V["ring_in"]
                why.append(round(ring, 2))
                if ins and i >= n_dep and V.get("lip_unreg_target"):
                    ins = False
                    forced.append(np.round(c, 3).tolist())
            if not ins:
                out.append(np.asarray(c, float))
        gated = []
        if V.get("scan_gate") and getattr(self, "cubes0", None):
            c0 = np.asarray(self.cubes0, float).reshape(-1, 2)
            xmax = float(c0[:, 0].max()) + V["gate_dx"]
            ylo, yhi = float(c0[:, 1].min()) - V["gate_dy"], float(c0[:, 1].max()) + V["gate_dy"]
            keep = []
            for c in out:
                (keep if (c[0] <= xmax and ylo <= c[1] <= yhi) else gated).append(c)
            out = keep
        n0 = len(getattr(self, "cubes0", []) or [])
        rel = bool(reg and parked)
        self.event("cubes", tag=tag, n_all=len(found), n0=n0, reg=reg, parked=parked, reliable=rel,
                   xy=[np.round(c, 3).tolist() for c in out], all=[np.round(c, 3).tolist() for c in found], why=why,
                   gated=[np.round(c, 3).tolist() for c in gated], lip=[np.round(c, 3).tolist() for c in lipc],
                   lip_forced=forced)
        self.save_frame(tag, scene=sc)
        return out, rel

    def stroke_end(self, lane, face, face_w):
        pm = self.pan_now
        r = LP.corridor(pm, self.pf, lane["y0"], face, face_w, V["front_in"], V["wall"], V["clear"])
        E = np.asarray(pm["entry"], float)
        v = np.asarray(pm["out"], float)
        if r is None:
            pb = self.pan_fallback
            Eb, Cb = np.asarray(pb["entry"], float), np.asarray(pb["xy"], float)
            half_open = max(0.0, 0.5 * pb["pan_width"] - V["open_margin"])
            y = float(np.clip(lane["y0"], Eb[1] - half_open, Eb[1] + half_open))
            self.event("corridor_none", y0=round(lane["y0"], 3), E=np.round(E, 3).tolist(), v=np.round(v, 3).tolist(),
                       fallback_E=np.round(Eb, 3).tolist())
            return np.array([Cb[0] + V["push_in"] + face, y]), Eb
        hc1 = r[0]
        y1 = float(hc1[1])
        E_l = np.array([E[0] + (E[1] - y1) * v[1] / max(float(v[0]), 1e-6), y1])
        return hc1, E_l

    def sweep_rounds_live(self):
        self.phase("sweep")
        u = self.u_now()
        half_w = V["head_thick"]
        face = abs(u[0]) * self.bg["hh"] + abs(u[1]) * half_w
        face_w = 2 * (abs(u[1]) * self.bg["hh"] + abs(u[0]) * half_w)
        self.pan_fallback = self.pan_now
        cubes, rel = self.scan_live("sweep_scan0")
        if not cubes and not rel:
            cubes = [np.asarray(c, float) for c in getattr(self, "cubes0", [])]
        if self.sweep_z is None:
            self.sweep_z = float(self.bg["Db"]) + V["hover"]
            self.event("sweep_height", mode="geom", Db=round(float(self.bg["Db"]), 4), sweep_z=round(self.sweep_z, 4))
        self.event("sweep_geom", face=round(face, 4), face_w=round(face_w, 4))
        self.n_pass, self.broom_lost = 0, False
        extra = V["reseat_cost"] if V.get("reseat") else 0
        last, regh = list(cubes), 0
        for it in range(V["sweep_iters"]):
            if not cubes or self.left_budget() < 120 + extra or self.broom_lost:
                break
            pm = self.pan_now
            E = np.asarray(pm["entry"], float)
            C = np.asarray(pm["xy"], float)
            n_done = 0
            for lane in self.lanes(cubes, float(E[1]), 1.0, face_w):
                if self.left_budget() < 110 + extra or self.broom_lost:
                    break
                hc1, E_l = self.stroke_end(lane, face, face_w)
                if hc1 is None:
                    continue
                n_done += 1
                yield from self.pass_left(lane, self.sweep_z, face, C, E_l, f"p{it}",
                                          evidence=(it == 0 and self.n_pass == 0), hc1=hc1)
            if n_done == 0:
                self.event("sweep_stop", why="no_corridor", it=it)
                break
            if self.broom_lost:
                self.event("sweep_stop", why="reseat_lost", it=it)
                break
            parked = yield from self.park_checked()
            found, rel = self.scan_live(f"sweep_scan{it + 1}", parked=parked)
            if found:
                cubes, last = found, list(found)
            elif not rel and regh < 1:
                regh += 1
                self.event("sweep_recheck", it=it, n=len(last))
                cubes = list(last)
            else:
                cubes = []
        self.note("sweep_left", len(cubes))

    def sweep_rounds(self):
        if V.get("live_pan") and getattr(self, "pan_cells0", None) is not None and getattr(self, "pan_RT", None) is not None:
            yield from self.sweep_rounds_live()
            return
        self.phase("sweep")
        pm = self.pan_now
        E = np.asarray(pm["entry"], float)
        C = np.asarray(pm["xy"], float)
        yc = float(E[1])
        half_open = max(0.0, 0.5 * pm["pan_width"] - V["open_margin"])
        u = self.u_now()
        half_w = 0.5 * float(self.bm["head_width"]) if V["face_meas"] else V["head_thick"]
        face = abs(u[0]) * self.bg["hh"] + abs(u[1]) * half_w
        face_w = 2 * (abs(u[1]) * self.bg["hh"] + abs(u[0]) * half_w)
        self.event("sweep_geom", face=round(face, 4), face_w=round(face_w, 4), half_open=round(half_open, 4),
                   yc=round(yc, 4), entry_x=round(float(E[0]), 4), centre_x=round(float(C[0]), 4))
        cubes = self.scan_cubes("sweep_scan0")
        if not cubes:
            cubes = [c for c in getattr(self, "cubes0", [])]
        if self.sweep_z is None and V["z_mode"] == "geom":
            self.sweep_z = float(self.bg["Db"]) + V["hover"]
            self.note("contact", {"mode": "geom", "Db": self.bg["Db"], "sweep_z": self.sweep_z})
            self.event("sweep_height", mode="geom", Db=round(float(self.bg["Db"]), 4), sweep_z=round(self.sweep_z, 4))
        if self.sweep_z is None and cubes:
            lane = self.lanes(cubes, yc, half_open, face_w)[0]
            hc = np.array([lane["x_max"] + face + V["tip_back"] + 0.02, lane["y"]])
            h = yield from self.gentle_touch(self.tcp_for_head(hc), V["touch_from"])
            self.contact_h = h
            self.sweep_z = (h if h is not None else 0.05) + V["hover"]
            self.note("contact", {"h": h, "sweep_z": self.sweep_z})
        first = True
        self.n_pass, self.broom_lost = 0, False
        extra = V["reseat_cost"] if V.get("reseat") else 0
        for it in range(V["sweep_iters"]):
            if not cubes or self.left_budget() < 120 + extra or self.broom_lost:
                break
            for lane in self.lanes(cubes, yc, half_open, face_w):
                if self.left_budget() < 110 + extra or self.broom_lost:
                    break
                yield from self.pass_left(lane, self.sweep_z, face, C, E, f"p{it}", evidence=first)
                first = False
            if self.broom_lost:
                self.event("sweep_stop", why="reseat_lost", it=it)
                break
            yield from self.to_park()
            yield from self.wait(1)
            cubes = self.scan_cubes(f"sweep_scan{it + 1}")
        self.note("sweep_left", len(cubes))


class Lean5R(Lean5):
    """Top hand-over with the bristles resting on the table, then the right re-grasps at the neck
    (next to the head-heavy centre of mass) so the top-down pinch carries almost no torque."""

    def rest_on_table(self):
        s = "left"
        e = self.e_grip
        tw = self.table_w(self.H[:2])
        z = tw + float(self.bg["Db"]) + V["rest_above"]
        cur, _ = self.tcp_of(s, e)
        n = int(max(0.0, cur[2] - z) / 0.01) + 1
        for k in range(1, n + 1):
            p = np.array([self.H[0], self.H[1], cur[2] + (z - cur[2]) * k / n])
            yield from self.go(s, p, self.Rl, e=e, max_step=0.012, tol=0.004, max_actions=2)
        yield from self.wait(1)
        self.H, _ = self.tcp_of(s, e)
        self.event("rested", h=round(float(self.H[2] - tw), 4), Db=round(float(self.bg["Db"]), 4))
        self.save_frame("rested")

    def table_handover_neck(self):
        """ft7c11: hand-over on the table."""
        self.phase("handover")
        bg = self.bg
        u = self.Rl @ self.u_g
        b_now = self.Rl @ self.b_g
        uh = unit([u[0], u[1], 0.0])
        yield from self.rest_on_table()
        el = self.e_grip
        yield from self.set_grip("left", 1.0, n=3)
        yield from self.wait(1)
        tl, Rl = self.tcp_of("left", el)
        yield from self.go("left", tl - Rl[:, 0] * 0.07, Rl, e=el, max_step=0.02, max_actions=6)
        tl, _ = self.tcp_of("left", el)
        yield from self.go("left", tl + np.array([0, 0, 0.08]), Rl, e=el, max_actions=8)
        yield from self.wait(1)
        H = self.H
        s = "right"
        self.e_r = V["e_right"]
        e = self.e_r
        al_new = float(bg["hh"] + V["neck_r"])
        Gn = H + u * (al_new - bg["al_l"])
        tw = self.table_w(Gn[:2])
        Gn[2] = tw + float(bg["Db"]) + V["rest_above"]
        Rn = self.grasp_R(s, uh, 90.0, G.q_to_mat(self.qdown[s]))
        self.event("table_ho_plan", Gn=np.round(Gn, 4), al_new=round(al_new, 4), al_l=round(float(bg["al_l"]), 4),
                   u=np.round(u, 3))
        self.grip[s] = 1.0
        cur, _ = self.tcp_of(s, e)
        yield from self.safe_go(s, np.array([cur[0], cur[1], max(cur[2], Gn[2] + 0.08)]), Rn, e=e, max_actions=10)
        st = yield from self.safe_go(s, Gn + np.array([0, 0, 0.06]), Rn, e=e, max_actions=30)
        self.save_frame("neck_pre")
        self.save_wrist_frame(s, "neck_pre")
        st = yield from self.go(s, Gn, Rn, e=e, max_step=0.012, tol=0.004, max_actions=10, settle=True)
        yield from self.set_grip(s, 0.0, n=3)
        yield from self.wait(2)
        held = self.held(s)
        self.event("neck_grasp", st=st, grip=round(float(self.obs["grip"][s]), 4), held=held, al_new=round(al_new, 4),
                   al_old=round(float(bg["al_l"]), 4), table_ho=True)
        if not held:
            self.grip[s] = 1.0
            yield from self.wait(1)
            yield from self.go(s, Gn + np.array([0, 0, 0.06]), Rn, e=e, max_actions=8)
            return False
        self.Rr = Rn
        self.e_grip_r = e
        self.u_gr = Rn.T @ u
        self.b_gr = Rn.T @ b_now
        bg["al_r"] = al_new
        yield from self.rgo(Gn + np.array([0, 0, 0.06]), max_step=0.015, max_actions=8)
        yield from self.wait(1)
        self.save_wrist_frame(s, "neck_lifted")
        self.save_frame("neck_lifted")
        self.event("neck_lifted", grip=round(float(self.obs["grip"][s]), 4), held=self.held(s))
        self.event("handover_done", grip_right=round(float(self.obs["grip"][s]), 4), held=self.held(s),
                   u_now=np.round(self.u_now(), 3).tolist(), b_now=np.round(self.Rr @ self.b_gr, 3).tolist(), table_ho=True)
        self.sweeper, self.steady = "right", "left"
        if self.held(s):
            lp = self.pose("left")
            yield from self.move("left", np.concatenate([lp[:3] + [0, -0.04, 0.0], self.qdown["left"]]), max_actions=12)
        return self.held(s)

    def air_handover(self):
        if V.get("table_ho"):
            ok = yield from self.table_handover_neck()
            return ok
        ok = yield from Lean3.air_handover(self)
        if not ok or not V["regrasp_neck"]:
            return ok
        self.phase("regrasp_neck")
        if V.get("neck_capture"):
            ok = yield from self.neck_capture()
            return ok
        s = "right"
        e = self.e_grip_r
        u = self.u_now()
        tcp, _ = self.tcp_of(s, e)
        tw = self.table_w(tcp[:2])
        z_rest = tw + float(self.bg["Db"]) + V["rest_above"]
        yield from self.rgo(np.array([tcp[0], tcp[1], z_rest]), max_step=0.01, max_actions=8)
        yield from self.set_grip(s, 1.0, n=2)
        yield from self.wait(1)
        tcp, _ = self.tcp_of(s, e)
        yield from self.go(s, tcp + np.array([0, 0, 0.05]), self.Rr, e=e, max_actions=6)
        al_new = float(self.bg["hh"] + V["neck_r"])
        Gn = tcp + u * (al_new - self.bg["al_r"])
        Gn[2] = z_rest
        Rn = self.grasp_R(s, unit([u[0], u[1], 0.0]), 90.0, G.q_to_mat(self.qdown[s]))
        yield from self.go(s, Gn + np.array([0, 0, 0.05]), Rn, e=e, max_actions=12)
        self.save_frame("neck_pre")
        self.save_wrist_frame(s, "neck_pre")
        if V.get("neck_center"):
            Gn = yield from self.neck_center(Gn, Rn, e)
        st = yield from self.go(s, Gn, Rn, e=e, max_step=0.012, tol=0.004, max_actions=10, settle=True)
        yield from self.set_grip(s, 0.0, n=3)
        yield from self.wait(2)
        held = self.held(s)
        self.event("neck_grasp", st=st, grip=round(float(self.obs["grip"][s]), 4), held=held,
                   al_new=round(al_new, 4), al_old=round(float(self.bg["al_r"]), 4))
        if not held:
            return False
        self.Rr = Rn
        self.bg["al_r"] = al_new
        self.u_gr = Rn.T @ u
        yield from self.rgo(Gn + np.array([0, 0, 0.06]), max_step=0.015, max_actions=8)
        yield from self.wait(1)
        self.save_wrist_frame(s, "neck_lifted")
        self.save_frame("neck_lifted")
        self.event("neck_lifted", grip=round(float(self.obs["grip"][s]), 4), held=self.held(s))
        return self.held(s)

    def neck_center(self, Gn, Rn, e):
        """ft7c30: after the full release the broom moves while free, and the dead-reckoned neck close misses it.  In
        the right-wrist neck_pre view (5 cm above the planned grasp) the handle's column offset from the image centre
        (handle_offset) lay in [-0.25, 0.09] W for 66/71 held neck re-grasps and outside for 7/8 empty ones (c12-c28,
        analysis/neck_center_unit.log).  Outside that band the open hand is moved sideways (along the finger axis; image
        +x = -R[:, 1] by the URDF camera mount) toward the handle and the view is read again (<= ncen_iters reads); a
        step that makes the offset larger flips the direction."""
        s = "right"
        fdir = -np.asarray(Rn[:, 1], float)
        fdir[2] = 0.0
        fdir = unit(fdir)
        offs, sign, moved = [], 1.0, 0.0
        for k in range(int(V["ncen_iters"])):
            cam = (self.obs.get("raw_vision") or {}).get(f"cam_{s}_wrist") or {}
            off = handle_offset(cam.get("color"))
            offs.append(None if off is None else round(off, 3))
            if off is None or V["ncen_lo"] <= off <= V["ncen_hi"] or k == int(V["ncen_iters"]) - 1:
                break
            if k and offs[-2] is not None and abs(off) > abs(offs[-2]):
                sign = -sign
            step = float(np.clip(sign * off * V["ncen_scale"], -V["ncen_step_max"], V["ncen_step_max"]))
            Gn = Gn + fdir * step
            moved += step
            yield from self.go(s, Gn + np.array([0, 0, 0.05]), Rn, e=e, max_step=0.01, tol=0.003, max_actions=6,
                               settle=True)
        self.event("neck_center", offs=offs, moved=round(moved, 4), sign=sign)
        if moved:
            self.save_wrist_frame(s, "neck_centred")
        return Gn

    def neck_capture(self):
        """ft7c19: neck re-grasp without letting go."""
        s = "right"
        e = self.e_grip_r
        u = self.u_now()
        tcp, _ = self.tcp_of(s, e)
        tw = self.table_w(tcp[:2])
        z_rest = tw + float(self.bg["Db"]) + V["rest_above"]
        yield from self.rgo(np.array([tcp[0], tcp[1], z_rest]), max_step=0.01, max_actions=8)
        z_floor = tw + e - V["nc_below"]
        for _ in range(12):
            cur, _ = self.tcp_of(s, e)
            if cur[2] <= z_floor + 0.001:
                break
            cmd = np.array([cur[0], cur[1], max(z_floor, cur[2] - V["nc_step"])])
            self.hold[s] = self.ee_for(s, cmd, self.Rr, e)
            yield self._action({s: self.hold[s]})
            new, _ = self.tcp_of(s, e)
            if cur[2] - new[2] < 0.002:
                break
        self.hold[s] = self.pose(s).copy()
        t_low, _ = self.tcp_of(s, e)
        g_end = float(self.obs["grip"][s])
        g_loose = float(np.clip(g_end + V["nc_loose"], V["nc_loose_min"], V["nc_loose_max"]))
        yield from self.set_grip(s, g_loose, n=2)
        yield from self.wait(1)
        self.save_wrist_frame(s, "neck_loose")
        yield from self.go(s, t_low + np.array([0, 0, V["nc_lift"]]), self.Rr, e=e, max_step=0.01, max_actions=2)
        al_old = float(self.bg["al_r"])
        al_new = float(self.bg["hh"] + V["neck_r"])
        Gn = t_low + u * (al_new - al_old)
        Gn[2] = t_low[2] + (z_rest - t_low[2]) * (al_old - al_new) / max(al_old, 1e-6)
        Rn = self.grasp_R(s, unit([u[0], u[1], 0.0]), 90.0, G.q_to_mat(self.qdown[s]))
        st = yield from self.rgo(Gn, R=Rn, max_step=0.01, tol=0.004, max_actions=16, settle=True)
        tcp, _ = self.tcp_of(s, e)
        g_slide = float(self.obs["grip"][s])
        uh = unit([u[0], u[1], 0.0])
        moved = float((t_low - tcp)[:2] @ uh[:2])
        al_at = float(np.clip(al_old - moved, self.bg["hh"] + 0.008, al_old))
        self.save_frame("neck_pre")
        self.save_wrist_frame(s, "neck_pre")
        yield from self.set_grip(s, 0.0, n=3)
        yield from self.wait(2)
        held = self.held(s)
        self.event("neck_grasp", st=st, grip=round(float(self.obs["grip"][s]), 4), held=held, al_new=round(al_at, 4),
                   al_plan=round(al_new, 4), al_old=round(al_old, 4), captured=True, h_low=round(float(t_low[2] - tw), 4),
                   g_end=round(g_end, 4), g_loose=round(g_loose, 3), g_slide=round(g_slide, 4),
                   err=np.round(tcp - Gn, 4))
        if not held:
            return False
        self.Rr = Rn
        self.bg["al_r"] = al_at
        self.u_gr = Rn.T @ u
        tcp, _ = self.tcp_of(s, e)
        yield from self.rgo(tcp + np.array([0, 0, 0.06]), max_step=0.015, max_actions=8)
        yield from self.wait(1)
        self.save_wrist_frame(s, "neck_lifted")
        self.save_frame("neck_lifted")
        self.event("neck_lifted", grip=round(float(self.obs["grip"][s]), 4), held=self.held(s))
        return self.held(s)
