"""Lean "roll" policy for sweep_blocks (independent rewrite of the task flow).

Reuses the observation-only measurement pieces of ``policy.SweepBlocksPolicy``
(camera fit from finger toggles, table plane, fingertip probe, scene
segmentation) and replaces the task flow:

1. TCP offset measured online: one finger toggle of both arms at the home pose
   (approach horizontal) compared with the camera fit learnt in the pitched-down
   pose gives the fingertip distance along the approach axis.
2. Left hand grasps the broom handle top-down just past the head (near the
   centre of mass), lifts it, then rolls it 90 deg about the handle so the
   bristles point down; the pinch is then vertical, which holds the broom's
   weight torque instead of letting it pivot between the pads.
3. In-air hand-over: the right hand takes the handle end with the same
   vertical-pinch grasp, the left lets go.
4. Left drags the dustpan by its handle into a standard pose: opening facing +x
   next to the blocks.
5. Right sweeps every block in -x through the opening into the pan, bristles
   down; rescans between rounds.
6. Broom laid down right of the dustpan, dustpan released, both arms home.

World frame = the frame of the reported ee poses.  Scene points come from the
camera fit in the left arm's pitched-down ee space ("LS"); world = LS - zoff*z.
"""

import math

import cv2
import numpy as np

from . import camfit as CF, geom as G, scene as SC
from .pantake import PanTakeMixin
from .policy import SIDES, SweepBlocksPolicy
from .variant import V


def rotm(axis, deg):
    return G.q_to_mat(G.q_axis_angle(np.asarray(axis, float), math.radians(deg)))


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


class LeanPolicy(PanTakeMixin, SweepBlocksPolicy):
    def held(self, s, margin=None):
        m = V["held_min"] if margin is None else margin
        return float(self.obs["grip"][s]) > m

    def reset(self):
        super().reset()
        self.g_empty = {}
        self.L = {}
        self.home_feat = {}
        self.home_pose_s = {}
        self.zoff = None
        self.bg = None
        self.Rr = None
        self.sweep_z = None
        self.pan_now = None


    def ls_to_w(self, P):
        P = np.array(P, float)
        P[..., 2] -= self.zoff
        return P

    def table_w(self, xy):
        return float(self.table_z("left", np.asarray(xy, float)[:2]) - self.zoff)

    def ee_for(self, s, w_tcp, R, e=0.0):
        p = np.asarray(w_tcp, float) - R @ np.array([self.L[s] - e, 0.0, 0.0])
        return np.concatenate([p, G.mat_to_q(R)])

    def tcp_of(self, s, e=0.0):
        p = self.pose(s)
        R = G.q_to_mat(p[3:])
        return p[:3] + R @ np.array([self.L[s] - e, 0.0, 0.0]), R

    def R_down(self, s, finger_deg):
        q = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], finger_deg, period=180.0))
        return G.q_to_mat(q)

    def go(self, s, w_tcp, R, e=0.0, **kw):
        kw.setdefault("max_actions", 25)
        st = yield from self.move(s, self.ee_for(s, w_tcp, R, e), **kw)
        return st


    def home_tcp_sample(self):
        self.phase("home_tcp")
        rgb0, d0 = self.obs["rgb"], self.obs["depth"]
        self.grip = {s: 0.0 for s in SIDES}
        yield from self.wait(3)
        if V.get("home_settle"):
            prev = {s: float(self.obs["grip"][s]) for s in SIDES}
            for _ in range(4):
                yield from self.wait(1)
                cur = {s: float(self.obs["grip"][s]) for s in SIDES}
                if all(abs(cur[s] - prev[s]) < 0.01 for s in SIDES):
                    break
                prev = cur
        rgb1, d1 = self.obs["rgb"], self.obs["depth"]
        self.g_empty = {s: float(self.obs["grip"][s]) for s in SIDES}
        self.note("g_empty", self.g_empty)
        W = d0.shape[1]
        for s in SIDES:
            other = slice(W // 2, W) if s == "left" else slice(0, W // 2)
            da, db = d0.copy(), d1.copy()
            ra, rb = rgb0.copy(), rgb1.copy()
            db[:, other] = da[:, other]
            rb[:, other] = ra[:, other]
            f = CF.toggle_feature(ra, da, rb, db, closed="b")
            self.home_feat[s] = None if f is None else f["gpix"]
            self.home_pose_s[s] = self.pose(s).copy()
            self.event("home_toggle", side=s, ok=f is not None, area=None if f is None else f["area"],
                       grip=round(float(self.obs["grip"][s]), 4))
            self._dump_toggle(s, 0.0, rgb0, d0, tag="home")
        self.grip = {s: 1.0 for s in SIDES}
        yield from self.wait(2)

    def compute_L(self):
        for s in SIDES:
            gp = self.home_feat.get(s)
            if gp is None or not self.fit.has(s):
                continue
            X = self.fit.to_ee(gp, s)
            thr = np.percentile(X[:, 1], 85)
            tip = X[X[:, 1] >= thr].mean(0)
            d = tip - self.home_pose_s[s][:3]
            Ly = float(d[1])
            Lz = float(d[2] + (self.d_ft or 0.0))
            self.event("tcp_offset", side=s, Ly=round(Ly, 4), Lz=round(Lz, 4), dx=round(float(d[0]), 4))
            if 0.06 < Ly < 0.30:
                self.L[s] = Ly
            elif 0.06 < Lz < 0.30:
                self.L[s] = Lz
        if len(self.L) == 1:
            only = list(self.L.values())[0]
            for s in SIDES:
                self.L.setdefault(s, only)
        self.note("L", {k: round(v, 4) for k, v in self.L.items()})
        if "left" in self.L:
            self.zoff = self.L["left"] - (self.d_ft or 0.0)
        return len(self.L) == 2


    def _run(self):
        self.audit_depth()
        self.save_frame("start")
        if self.obs.get("depth") is None:
            self.event("abort", why="no_depth")
            yield from self.go_home_all()
            return
        yield from self.home_tcp_sample()
        ok = yield from self.pitch_down()
        if ok:
            ok = yield from self.calibrate()
        if ok:
            ok = yield from self.perceive(first=True)
        if ok:
            ok = yield from self.probe_tip()
        if not ok:
            self.event("abort", why="setup")
            yield from self.go_home_all()
            return
        if not self.compute_L():
            self.event("abort", why="tcp_offset")
            yield from self.go_home_all()
            return
        b = self.scene0.first("broom")
        d = self.scene0.first("dustpan")
        if b is None or d is None:
            self.event("abort", why="tools_not_found", broom=b is not None, dustpan=d is not None)
            yield from self.go_home_all()
            return
        self.pan = SC.pan_model(d)
        self.pan_cells0 = np.asarray(d.cells, float).copy()
        self.bm = SC.broom_model(b)
        self.bg = self.broom_geom(b, self.bm)
        self.event("broom_geom", **{k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v)
                                    for k, v in self.bg.items() if k not in ("pt", "ldir")})
        self.event("pan_model", xy=np.round(self.pan["xy"], 4), entry=np.round(self.pan["entry"], 4),
                   out=np.round(self.pan["out"], 3), handle=None if self.pan["handle_xy"] is None
                   else np.round(self.pan["handle_xy"], 4), w=round(self.pan["pan_width"], 3),
                   half_len=round(self.pan["half_len"], 3), handle_h=self.pan.get("handle_h"))
        ok = yield from self.pick_and_roll()
        if ok:
            ok = yield from self.air_handover()
        if not ok:
            self.event("abort", why="broom")
            yield from self.drop_any()
            yield from self.go_home_all()
            self.save_frame("final")
            return
        yield from self.park_right()
        yield from self.place_dustpan()
        yield from self.sweep_rounds()
        yield from self.lay_broom()
        yield from self.release_dustpan()
        yield from self.go_home_all()
        self.save_frame("final")


    def broom_geom(self, o, bm):
        u = unit(bm["axis"])
        hc = np.asarray(bm["head_xy"], float)
        hh = float(bm["head_half"])
        along = (o.cells - hc) @ u
        end_al = float(along.max())
        hcells = o.cells[(along > hh + 0.015) & (along < end_al - 0.02)]
        if len(hcells) >= 6:
            m = hcells.mean(0)
            c = hcells - m
            w, v = np.linalg.eigh(c.T @ c)
            uu = v[:, 1]
            if uu @ u < 0:
                uu = -uu
        else:
            m, uu = hc + u * (hh + 0.05), u
        n_u = np.array([-uu[1], uu[0]])
        head = o.cells[along < hh + 0.005]
        t = (head - m) @ n_u
        side = 1.0 if float(np.median(t)) >= 0 else -1.0
        ts = t * side
        Db = float(np.percentile(ts[ts > 0], 95)) if (ts > 0).sum() > 3 else 0.04
        s0 = float((hc - m) @ uu)

        def pt(al, half=0.012):
            sel = np.abs(along - al) < half
            if al > hh + 0.004 and sel.sum() >= 4:
                c = o.cells[sel]
                return c.mean(0)
            return m + uu * (s0 + al)

        def ldir(al, half=0.025):
            sel = np.abs(along - al) < half
            if sel.sum() < 6:
                return uu
            c = o.cells[sel] - o.cells[sel].mean(0)
            _, v = np.linalg.eigh(c.T @ c)
            d = v[:, 1]
            return d if d @ uu >= 0 else -d

        al_l = hh + V["neck_off"]
        al_r = end_al - V["end_off"]
        if al_r - al_l < V["min_gap"]:
            al_r = min(end_al - 0.015, al_l + V["min_gap"])
        if al_r - al_l < V["min_gap"]:
            al_l = max(hh + 0.008, al_r - V["min_gap"])
        return {"u": uu, "b": n_u * side, "Db": Db, "al_l": al_l, "al_r": al_r, "end_al": end_al,
                "p_l": pt(al_l), "p_r": pt(al_r), "head": hc, "hh": hh, "pt": pt, "ldir": ldir,
                "h_handle": float(bm["h_handle"]), "h_head": float(bm["h_head"])}


    def R_ah(self, a, f):
        a = unit(a)
        f = unit(np.asarray(f, float) - (np.asarray(f, float) @ a) * a)
        return np.c_[a, f, np.cross(a, f)]

    def grasp_R(self, s, h, pitch, ref_R):
        """Approach pitched ``pitch`` deg below horizontal along horizontal ``h``; fingers horizontal ⟂ h."""
        h = unit([h[0], h[1], 0.0])
        a = math.cos(math.radians(pitch)) * h - math.sin(math.radians(pitch)) * np.array([0, 0, 1.0])
        f0 = np.cross([0, 0, 1.0], h)
        best = None
        for f in (f0, -f0):
            R = self.R_ah(a, f)
            ang = G.q_angle_deg(G.mat_to_q(R), G.mat_to_q(ref_R))
            if best is None or ang < best[0]:
                best = (ang, R)
        return best[1]

    def safe_go(self, s, w_tcp, R, e=0.0, **kw):
        """go() that undoes an IK branch jump: the hand ended farther from the goal than it started
        (position or orientation), i.e. it swung away instead of converging (slow convergence is fine)."""
        start = self.pose(s).copy()
        w_tcp = np.asarray(w_tcp, float)
        t0, R0 = self.tcp_of(s, e)
        e0 = float(np.linalg.norm(t0 - w_tcp))
        r0 = G.q_angle_deg(G.mat_to_q(R0), G.mat_to_q(R))
        st = yield from self.go(s, w_tcp, R, e=e, **kw)
        tcp, Rn = self.tcp_of(s, e)
        err = float(np.linalg.norm(tcp - w_tcp))
        rerr = G.q_angle_deg(G.mat_to_q(Rn), G.mat_to_q(R))
        if err > e0 + 0.04 or rerr > r0 + 30.0:
            self.event("ik_jump", side=s, err=round(err, 4), e0=round(e0, 4), rerr=round(rerr, 1), r0=round(r0, 1),
                       st=st)
            yield from self.move(s, start, max_step=0.03, max_actions=12)
            return "jump"
        return st

    def take_handle(self, s, pts, u, h_top, pitches, tag, dirs=None):
        """Grasp a handle lying on the table at one of ``pts`` (handle direction ``u`` or per-point ``dirs``)."""
        home_xy = self.home[s][:2]
        u0 = u
        for i, xy in enumerate(pts):
            xy = np.asarray(xy, float)
            u = u0 if dirs is None else unit(dirs[i])
            tw = self.table_w(xy)
            tip_h = V["grip_tip_h"]
            e = max(0.0, 0.5 * h_top - tip_h)
            hs = [u if u @ (xy - home_xy) > 0 else -u]
            for pitch in pitches:
                Rg = self.grasp_R(s, hs[0], pitch, G.q_to_mat(self.qdown[s]))
                a = Rg[:, 0]
                gp = np.array([xy[0], xy[1], tw + tip_h])
                pre = gp - a * 0.05 + np.array([0, 0, max(0.0, h_top + 0.03 - 0.05 * math.sin(math.radians(pitch)))])
                cur, _ = self.tcp_of(s)
                if cur[2] < pre[2] + 0.02:
                    yield from self.go(s, np.array([cur[0], cur[1], pre[2] + 0.03]), G.q_to_mat(self.pose(s)[3:]),
                                       max_actions=6)
                st = yield from self.safe_go(s, pre, Rg, max_actions=30)
                perr = float(np.linalg.norm(self.tcp_of(s)[0] - pre))
                if perr > 0.015:
                    self.event(f"{tag}_pre_fail", xy=np.round(xy, 4), pitch=pitch, st=st, err=round(perr, 4))
                    continue
                st = yield from self.go(s, gp, Rg, max_step=0.015, tol=0.004, max_actions=12, settle=True)
                gerr = float(np.linalg.norm(self.tcp_of(s)[0] - gp))
                if gerr > 0.012:
                    self.event(f"{tag}_down_fail", xy=np.round(xy, 4), pitch=pitch, st=st, err=round(gerr, 4))
                    yield from self.go(s, pre, Rg, max_actions=8)
                    continue
                yield from self.set_grip(s, 0.0, n=3)
                yield from self.wait(2)
                g = float(self.obs["grip"][s])
                ok = self.held(s)
                if ok:
                    yield from self.go(s, gp + np.array([0, 0, 0.025]), Rg, max_step=0.015, tol=0.006, max_actions=3)
                    yield from self.wait(1)
                    ok = self.held(s)
                self.event(f"{tag}_grasp", xy=np.round(xy, 4), pitch=pitch, grip=round(g, 4), err=round(gerr, 4),
                           after_lift=round(float(self.obs["grip"][s]), 4), ok=ok)
                if ok:
                    self.save_wrist_frame(s, f"{tag}_ok")
                    return Rg, e, xy, pitch
                self.save_wrist_frame(s, f"{tag}_miss")
                self.grip[s] = 1.0
                yield from self.wait(2)
                yield from self.go(s, pre, Rg, max_actions=8)
        return None

    def drag_broom_closer(self):
        """Pull the broom by its handle end so the neck lands at V['drag_to']; then re-measure it."""
        self.phase("drag_broom")
        s = "left"
        bg = self.bg
        u2 = bg["u"]
        end_pt = bg["pt"](bg["end_al"] - 0.02)
        tgt = np.asarray(V["drag_to"], float)
        if np.linalg.norm(bg["p_l"] - tgt) < 0.04:
            return
        got = yield from self.take_handle(s, [end_pt, bg["pt"](bg["end_al"] - 0.045)], u2, bg["h_handle"], (90.0, 70.0),
                                          "drag")
        if got is None:
            return
        Rg, e, xy, _ = got
        shift = tgt - bg["p_l"]
        w0, _ = self.tcp_of(s, e)
        w0[2] += 0.004
        n = int(np.linalg.norm(shift) / 0.02) + 1
        for k in range(1, n + 1):
            p = w0 + np.array([shift[0], shift[1], 0.0]) * k / n
            yield from self.go(s, p, Rg, e=e, max_step=0.03, tol=0.01, max_actions=3)
        yield from self.set_grip(s, 1.0, n=2)
        cur, _ = self.tcp_of(s)
        yield from self.go(s, cur + np.array([0, 0, 0.08]), Rg, max_actions=6)
        yield from self.perceive(first=False, tag="after_drag")
        b = self.scene.first("broom") if self.scene is not None and self.scene.ok else None
        if b is not None:
            self.bm = SC.broom_model(b)
            self.bg = self.broom_geom(b, self.bm)
            self.event("broom_geom_after_drag", p_l=np.round(self.bg["p_l"], 4), u=np.round(self.bg["u"], 3),
                       end_al=round(self.bg["end_al"], 3))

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
        self.event("broom_pts", pts=[np.round(p, 4).tolist() for p in pts], dirs=[np.round(d, 3).tolist() for d in dirs])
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
        g = float(self.obs["grip"][s])
        self.event("broom_lift", grip=round(g, 4), held=self.held(s))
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
        u_t = np.asarray(V["u_target"], float)
        psi = math.degrees(math.atan2(u3[0] * u_t[1] - u3[1] * u_t[0], float(u3[:2] @ u_t)))
        tries = [psi, 0.0] if abs(psi) > 1.0 else [0.0]
        Rf = None
        for ps in tries:
            nn = int(max(abs(th), abs(ps)) / V["roll_step"]) + 1
            self.event("roll_plan", th=th, psi=round(ps, 1), n=nn)
            ok = True
            for k in range(1, nn + 1):
                Rk = rotm([0, 0, 1], ps * k / nn) @ rotm(u3, th * k / nn) @ Rg
                st = yield from self.safe_go(s, Hs, Rk, e=e, max_step=0.03, tol=0.012, rot_tol=7.0, max_actions=4)
                if st in ("jump", "stalled"):
                    ok = False
                    break
            if ok:
                Rf = rotm([0, 0, 1], ps) @ R1
                st = yield from self.safe_go(s, Hs, Rf, e=e, max_step=0.02, tol=0.006, rot_tol=3.0, max_actions=8)
                break
            yield from self.safe_go(s, Hs, Rg, e=e, max_step=0.03, max_actions=10)
        yield from self.wait_until_still(n=2, max_actions=6)
        tcp, R = self.tcp_of(s, e)
        g = float(self.obs["grip"][s])
        self.H = tcp
        self.Rl = R
        self.event("rolled", ok=Rf is not None, grip=round(g, 4),
                   rot_err=None if Rf is None else round(G.q_angle_deg(G.mat_to_q(R), G.mat_to_q(Rf)), 1),
                   u_now=np.round(R @ self.u_g, 3).tolist(), b_now=np.round(R @ self.b_g, 3).tolist(),
                   approach=np.round(R[:, 0], 3).tolist())
        self.save_frame("rolled")
        self.save_wrist_frame(s, "lw_rolled")
        return self.held(s) and Rf is not None


    def air_handover(self):
        self.phase("handover")
        bg = self.bg
        e = self.e_grip
        s = "right"
        u = self.Rl @ self.u_g
        u_h = unit([u[0], u[1], 0.0])
        G_r = self.H + u * (bg["al_r"] - bg["al_l"])
        a0 = np.cross([0, 0, 1.0], u_h)
        a_r = a0 if a0[0] < 0 else -a0
        b_now = self.Rl @ self.b_g
        cands = []
        for f in (np.array([0, 0, 1.0]), np.array([0, 0, -1.0])):
            R = self.R_ah(a_r, f)
            cands.append((G.q_angle_deg(G.mat_to_q(R), self.pose(s)[3:]), R))
        cands.sort(key=lambda c: c[0])
        self.event("ho_plan", G_r=np.round(G_r, 4), a_r=np.round(a_r, 3), u=np.round(u, 3), b=np.round(b_now, 3))
        self.Rr = None
        for _, R in cands:
            pre = G_r - a_r * V["right_pre"]
            self.grip[s] = 1.0
            st = yield from self.safe_go(s, pre, R, e=e, max_actions=35)
            err = float(np.linalg.norm(self.tcp_of(s, e)[0] - pre))
            rerr = G.q_angle_deg(self.pose(s)[3:], G.mat_to_q(R))
            self.event("right_pre", st=st, err=round(err, 4), rerr=round(rerr, 1))
            if err < 0.02 and rerr < 8.0:
                self.Rr = R
                break
        if self.Rr is None:
            return False
        self.save_frame("ho_pre")
        st = yield from self.go(s, G_r, self.Rr, e=e, max_step=0.02, tol=0.004, max_actions=12, settle=True)
        tcp, _ = self.tcp_of(s, e)
        self.event("right_at_grip", st=st, err=np.round(tcp - G_r, 4))
        self.save_wrist_frame(s, "rw_pre_close")
        yield from self.set_grip(s, 0.0, n=3)
        yield from self.wait(1)
        gr = float(self.obs["grip"][s])
        self.event("right_closed", grip=round(gr, 4), held=self.held(s))
        if not self.held(s):
            self.grip[s] = 1.0
            yield from self.go(s, G_r - a_r * V["right_pre"], self.Rr, e=e, max_actions=8)
            return False
        self.u_gr = self.Rr.T @ u
        self.b_gr = self.Rr.T @ b_now
        yield from self.set_grip("left", 1.0, n=3)
        tl, Rl = self.tcp_of("left", e)
        yield from self.go("left", tl - Rl[:, 0] * 0.08 + np.array([0, 0, 0.03]), Rl, e=e, max_actions=8)
        yield from self.wait(2)
        gr = float(self.obs["grip"][s])
        self.event("handover_done", grip_right=round(gr, 4), held=self.held(s))
        self.save_wrist_frame(s, "rw_after")
        self.save_frame("ho_after")
        self.sweeper, self.steady = "right", "left"
        return self.held(s)

    def park_right(self):
        self.phase("park_right")
        px, py, ph = V["park"]
        tw = self.table_w((min(px, 0.3), py))
        tcp, _ = self.tcp_of("right", self.e_grip)
        yield from self.go("right", np.array([tcp[0], tcp[1], max(tcp[2], tw + ph)]), self.Rr, e=self.e_grip,
                           max_actions=8)
        st = yield from self.go("right", np.array([px, py, tw + ph]), self.Rr, e=self.e_grip, max_actions=20)
        lp = self.pose("left")
        yield from self.move("left", np.concatenate([lp[:3] + [0, 0, 0.05], lp[3:]]), max_actions=5)
        self.event("parked", st=st, grip=round(float(self.obs["grip"]["right"]), 4))


    def remeasure_pan(self, pm0):
        s = "left"
        yield from self.move(s, self.view_pose(s), max_actions=20)
        yield from self.wait(1)
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        c0 = np.asarray(pm0["xy"], float)
        cells0 = getattr(self, "pan_cells0", None)
        n0 = 0 if cells0 is None else len(cells0)
        dps = [o for o in (sc.of("dustpan") if sc.ok else []) if np.linalg.norm(o.centroid - c0) < V["pan_rm_near"]]
        if not dps:
            self.event("pan_remeasure", ok=False, why="no_dustpan", scene_ok=bool(sc.ok))
            return pm0
        dp = min(dps, key=lambda o: float(np.linalg.norm(o.centroid - c0)))
        try:
            pm1 = SC.pan_model(dp)
        except Exception as exc:
            self.event("pan_remeasure", ok=False, why=f"model:{type(exc).__name__}")
            return pm0
        hp1 = pm1.get("handle_xy")
        if hp1 is None:
            self.event("pan_remeasure", ok=False, why="no_handle", cells=len(dp.cells))
            return pm0
        v1 = unit(pm1["out"])
        v0 = unit(pm0["out"])
        flipped = bool(v1 @ v0 < 0.0)
        if flipped:
            cells = np.asarray(dp.cells, float)
            sv = (cells - cells.mean(0)) @ (-v1)
            smin = float(sv.min())
            sel = (sv >= smin + V["pan_tip_in"] - 0.01) & (sv <= smin + V["pan_tip_in"] + 0.01)
            if sel.sum() < 3:
                self.event("pan_remeasure", ok=False, why="flip_no_tip", cells=len(dp.cells))
                return pm0
            hp1 = cells[sel].mean(0)
            v1 = -v1
            ext = float(((cells - np.asarray(pm1["xy"], float)) @ v1).max())
            pm1 = dict(pm1)
            pm1["out"] = v1
            pm1["entry"] = np.asarray(pm1["xy"], float) + v1 * ext
            pm1["handle_xy"] = hp1
            pm1["handle_axis_deg"] = float(np.degrees(np.arctan2(v1[1], v1[0])))
        n = np.array([-v1[1], v1[0]])
        rel = np.asarray(dp.cells, float) - np.asarray(hp1, float)
        band = np.abs(rel @ v1) < 0.01
        width = float(np.percentile(rel[band] @ n, 95) - np.percentile(rel[band] @ n, 5)) if band.sum() >= 3 else None
        ok = (len(dp.cells) >= V["pan_rm_cells"] * n0 and width is not None and width < V["pan_rm_width"])
        hp0 = pm0.get("handle_xy")
        moved = None if hp0 is None else round(float(np.linalg.norm(np.asarray(hp1, float) - np.asarray(hp0, float))), 4)
        turn = float(np.degrees(np.arctan2(v0[0] * v1[1] - v0[1] * v1[0], float(v0 @ v1))))
        self.event("pan_remeasure", ok=ok, cells=len(dp.cells), cells0=n0, width=None if width is None else round(width, 3),
                   flipped=flipped, hp=np.round(hp1, 4), hp0=None if hp0 is None else np.round(hp0, 4), moved=moved,
                   turn=round(turn, 1))
        self.save_frame("pan_remeasure", scene=sc)
        if not ok:
            return pm0
        pm = dict(pm0)
        for k in ("xy", "entry", "out", "hull", "handle_xy", "handle_h", "handle_axis_deg"):
            if pm1.get(k) is not None:
                pm[k] = pm1[k]
        self.pan = pm
        self.pan_cells0 = np.asarray(dp.cells, float).copy()
        return pm

    def place_dustpan(self):
        self.phase("place_dustpan")
        s = "left"
        pm = self.pan
        if V.get("pan_remeasure") and pm is not None:
            pm = yield from self.remeasure_pan(pm)
        hp = pm.get("handle_xy")
        if hp is None:
            self.event("pan_no_handle")
            self.pan_now = pm
            return
        v = unit(pm["out"])
        E = np.asarray(pm["entry"], float)
        self.pan_RT = (np.eye(2), np.zeros(2))
        cy = [SC.cube_grasp(o)[0][1] for o in self.scene0.of("cube")]
        py = V["pan_y"] if not cy else float(np.clip(np.mean(cy), V["pan_y_lo"], V["pan_y_hi"]))
        Et = np.array([getattr(self, "entry_x", V["pan_entry_x"]), py])
        dang = -math.degrees(math.atan2(v[1], v[0]))
        c, sn = math.cos(math.radians(dang)), math.sin(math.radians(dang))
        Rz = np.array([[c, -sn], [sn, c]])
        hp_t = Et + Rz @ (hp - E)
        hh = pm.get("handle_h") or 0.01
        tip_h = max(0.004, 0.35 * hh)
        e = 0.0
        tw = self.table_w(hp)
        fdeg = math.degrees(math.atan2(v[1], v[0])) + 90.0
        q0 = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], fdeg, period=180.0))
        R0 = G.q_to_mat(q0)
        tilt = False
        if V.get("pan_reach"):
            plan = self.pt_plan(s, hp, v, R0, tip_h, hh, hp_t, dang)
            tilt = plan["kind"] == "tilt"
            if tilt:
                R0, take_tcp = plan["R0"], plan["take_tcp"]
        if tilt:
            yield from self.go(s, take_tcp(hp) - R0[:, 0] * V["pt_back"], R0, max_actions=25)
        else:
            yield from self.go(s, np.array([hp[0], hp[1], tw + 0.08]), R0, max_actions=25)
        hp0 = np.asarray(hp, float).copy()
        tries = 1 + (int(V["pan_retries"]) if V.get("pan_verify") else 0)
        for k in range(tries):
            hp = hp0 + v * (k * V["pan_retry_in"]) if k else hp0
            tw = self.table_w(hp)
            if tilt:
                if k:
                    yield from self.go(s, take_tcp(hp) - R0[:, 0] * V["pt_back"], R0, max_step=0.02, max_actions=8)
                st = yield from self.go(s, take_tcp(hp), R0, max_step=0.02, tol=0.004, max_actions=12, settle=True)
            else:
                if k:
                    yield from self.go(s, np.array([hp[0], hp[1], tw + 0.05]), R0, max_step=0.02, max_actions=8)
                st = yield from self.go(s, np.array([hp[0], hp[1], tw + tip_h]), R0, max_step=0.02, tol=0.004,
                                        max_actions=12, settle=True)
            yield from self.set_grip(s, 0.0, n=3)
            g = float(self.obs["grip"][s])
            if V.get("pan_verify"):
                prev = g
                for _ in range(6):
                    yield from self.wait(1)
                    cur = float(self.obs["grip"][s])
                    if abs(cur - prev) < 0.01:
                        break
                    prev = cur
            hp_t = Et + Rz @ (hp - E)
            self.event("pan_grasp", grip=round(g, 4), settled=round(float(self.obs["grip"][s]), 4), st=st,
                       tip_h=round(tip_h, 4), hp=np.round(hp, 4), hp_t=np.round(hp_t, 4), dang=round(dang, 1), k=k,
                       **({"tilt": True} if tilt else {}))
            self.dust_held = self.held(s)
            if tilt:
                self.save_wrist_frame(s, f"pan_tilt_k{k}")
            if self.dust_held and V.get("pan_view_check") and k < tries - 1:
                frac = self.left_handle_view()
                self.event("pan_take_view", k=k, frac=None if frac is None else round(frac, 3),
                           **({"applied": False} if tilt else {}))
                if frac is not None and frac < V["pan_view_min"] and not tilt:
                    self.dust_held = False
            if self.dust_held and V.get("pan_min_settle") and k < tries - 1:
                g_set = float(self.obs["grip"][s])
                if g_set < V["pan_min_settle"]:
                    self.event("pan_take_weak", k=k, settled=round(g_set, 4))
                    self.dust_held = False
            if self.dust_held or k == tries - 1:
                break
            yield from self.set_grip(s, 1.0, n=2)
            if tilt:
                yield from self.go(s, take_tcp(hp) - R0[:, 0] * 0.05, R0, max_step=0.02, max_actions=6)
            else:
                yield from self.go(s, np.array([hp[0], hp[1], tw + 0.05]), R0, max_step=0.02, max_actions=6)
        if not self.dust_held:
            self.grip[s] = 1.0
            if tilt:
                yield from self.go(s, take_tcp(hp) - R0[:, 0] * 0.06, R0, max_actions=6)
            else:
                yield from self.go(s, np.array([hp[0], hp[1], tw + 0.06]), R0, max_actions=6)
            self.pan_now = pm
            return
        dist = float(np.linalg.norm(hp_t - hp))
        n = int(max(dist / V["drag_step"], abs(dang) / V["drag_rot"])) + 1
        for k in range(1, n + 1):
            xy = hp + (hp_t - hp) * k / n
            Rk = rotm([0, 0, 1], dang * k / n) @ R0
            if tilt:
                tgt = take_tcp(xy, rotm([0, 0, 1], dang * k / n))
            else:
                tgt = np.array([xy[0], xy[1], self.table_w(xy) + tip_h])
            yield from self.go(s, tgt, Rk, max_step=0.03, tol=0.008, rot_tol=5.0, max_actions=3)
        yield from self.wait(1)
        if V.get("pan_verify"):
            self.event("pan_drag_held", grip=round(float(self.obs["grip"][s]), 4), held=self.held(s))
        self.pan_RT = (Rz.copy(), Et - Rz @ E)
        pred = dict(pm)
        pred["xy"] = Et + Rz @ (np.asarray(pm["xy"]) - E)
        pred["entry"] = Et.copy()
        pred["out"] = np.array([1.0, 0.0])
        pred["hull"] = np.array([Et + Rz @ (p - E) for p in np.asarray(pm["hull"])])
        pred["handle_xy"] = hp_t
        pred["extent_x"] = (float(pred["hull"][:, 0].min()) - 0.12, float(pred["hull"][:, 0].max()))
        self.pan_now = pred
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        if sc.ok:
            self.scene = sc
            dp = sc.first("dustpan")
            meas = None
            if dp is not None:
                try:
                    meas = SC.pan_model(dp)
                except Exception:
                    meas = None
            self.event("pan_after_drag", pred_xy=np.round(pred["xy"], 4),
                       meas_xy=None if meas is None else np.round(meas["xy"], 4),
                       meas_out=None if meas is None else np.round(meas["out"], 3),
                       meas_entry=None if meas is None else np.round(meas["entry"], 4))
            if meas is not None and np.linalg.norm(meas["xy"] - pred["xy"]) < 0.06 and meas["out"][0] > 0.85:
                self.pan_now = meas
            self.save_frame("pan_dragged", scene=sc)

    def left_handle_view(self):
        cam = (self.obs.get("raw_vision") or {}).get("cam_left_wrist") or {}
        rgb = cam.get("color")
        if rgb is None:
            return None
        img = np.asarray(rgb)[..., :3].astype(np.uint8)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        top = hsv[: int(0.6 * hsv.shape[0])]
        pale = ((top[..., 0] >= 15) & (top[..., 0] <= 40) & (top[..., 1] >= 30) & (top[..., 1] <= 200)
                & (top[..., 2] >= 110))
        return float(pale.mean())


    def head_off(self):
        """TCP minus broom-head-centre (xy) for the current right-hand grasp."""
        u = self.Rr @ self.u_gr
        return u[:2] * self.bg["al_r"]

    def scan_cubes(self, tag):
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        if not sc.ok:
            return []
        self.scene = sc
        out = []
        for o in sc.of("cube"):
            out.append(SC.cube_grasp(o)[0])
        for o in sc.of("cubes_merged"):
            out.extend([c[0] for c in SC.split_cubes(o, getattr(o, "split", 2))])
        pm = self.pan_now
        hull = np.asarray(pm["hull"], float)
        hulls = [hull]
        for dp in sc.of("dustpan"):
            if len(dp.cells) >= 3:
                hulls.append(self._hull(np.asarray(dp.cells, float)))
        res = [c for c in out if not any(SC.point_in_poly(c, h, margin=0.01) for h in hulls)]
        self.event("cubes", tag=tag, n_all=len(out), xy=[np.round(c, 3).tolist() for c in res])
        self.save_frame(tag, scene=sc)
        return res

    def touch_down(self, x, y):
        """Lower the held broom until the bristles stop it; returns TCP z at contact."""
        s = "right"
        e = self.e_grip
        tw = self.table_w((x, y))
        z = tw + self.bg["Db"] + 0.03
        yield from self.go(s, np.array([x, y, z]), self.Rr, e=e, max_actions=20)
        for _ in range(14):
            cur, _ = self.tcp_of(s, e)
            cmd = np.array([x, y, cur[2] - 0.008])
            self.hold[s] = self.ee_for(s, cmd, self.Rr, e)
            yield self._action({s: self.hold[s]})
            new, _ = self.tcp_of(s, e)
            if cur[2] - new[2] < 0.004:
                self.event("touch", z=round(float(new[2]), 4), above_table=round(float(new[2] - tw), 4))
                return float(new[2]) - tw
        self.event("touch_none")
        return self.bg["Db"]

    def sweep_rounds(self):
        self.phase("sweep")
        s = "right"
        e = self.e_grip
        pm = self.pan_now
        C = np.asarray(pm["xy"], float)
        E = np.asarray(pm["entry"], float)
        hh = self.bg["hh"]
        cubes = self.scan_cubes("sweep_scan0")
        for it in range(V["sweep_iters"]):
            if not cubes or self.left_budget() < 110:
                break
            cubes.sort(key=lambda c: -c[0])
            done_y = []
            for c in cubes:
                if self.left_budget() < 100:
                    break
                if any(abs(c[1] - y) < 0.025 for y in done_y):
                    continue
                y_lo = E[1] - pm["pan_width"] / 2 + hh * 0.8
                y_hi = E[1] + pm["pan_width"] / 2 - hh * 0.8
                ys = float(np.clip(c[1], min(y_lo, y_hi), max(y_lo, y_hi)))
                off = self.head_off()
                gy = ys + off[1]
                x0 = c[0] + 0.05 + off[0]
                x1 = C[0] + 0.03 + off[0]
                if c[0] < E[0] + 0.005:
                    self.event("cube_skip_left_of_entry", cube=np.round(c, 3).tolist(), entry_x=round(float(E[0]), 3))
                    continue
                if self.sweep_z is None:
                    dz = yield from self.touch_down(x0, gy)
                    self.sweep_z = dz - V["press"]
                tw0 = self.table_w((x0, gy))
                zt = tw0 + self.sweep_z + 0.06
                yield from self.go(s, np.array([x0, gy, zt]), self.Rr, e=e, max_actions=20)
                st0 = yield from self.go(s, np.array([x0, gy, tw0 + self.sweep_z]), self.Rr, e=e, max_step=0.02,
                                         max_actions=8)
                n = int(abs(x0 - x1) / V["sweep_step"]) + 1
                for k in range(1, n + 1):
                    x = x0 + (x1 - x0) * k / n
                    lift = V["lip_lift"] * float(np.clip((E[0] + off[0] + 0.03 - x) / 0.03, 0.0, 1.0))
                    yield from self.go(s, np.array([x, gy, self.table_w((x, gy)) + self.sweep_z + lift]), self.Rr,
                                       e=e, max_step=0.03, tol=0.008, max_actions=2)
                tcp, _ = self.tcp_of(s, e)
                self.event("stroke", it=it, cube=np.round(c, 3).tolist(), ys=round(ys, 3), x0=round(x0, 3),
                           x1=round(x1, 3), st0=st0, end=np.round(tcp, 3).tolist(),
                           grip=round(float(self.obs["grip"][s]), 4))
                yield from self.go(s, tcp + np.array([0, 0, 0.06]), self.Rr, e=e, max_actions=6)
                done_y.append(c[1])
            px, py, ph = V["park"]
            tw = self.table_w((min(px, 0.3), py))
            yield from self.go(s, np.array([px, py, tw + ph]), self.Rr, e=e, max_actions=15)
            yield from self.wait(1)
            cubes = self.scan_cubes(f"sweep_scan{it + 1}")
        self.note("sweep_left", len(cubes))


    def lay_broom(self):
        self.phase("lay_broom")
        s = "right"
        e = self.e_grip
        pm = self.pan_now
        xmax = float(np.asarray(pm["hull"])[:, 0].max())
        x = max(0.26, xmax + 0.2)
        y = -0.10 + self.head_off()[1]
        tw = self.table_w((x, y))
        z_low = tw + (self.sweep_z if self.sweep_z is not None else self.bg["Db"]) + 0.012
        yield from self.go(s, np.array([x, y, z_low + 0.06]), self.Rr, e=e, max_actions=20, ignore_reserve=True)
        yield from self.go(s, np.array([x, y, z_low]), self.Rr, e=e, max_actions=8, ignore_reserve=True)
        yield from self.set_grip(s, 1.0, n=2)
        tcp, _ = self.tcp_of(s, e)
        yield from self.go(s, tcp + np.array([0.06, 0, 0.03]), self.Rr, e=e, max_actions=6, ignore_reserve=True)
        self.event("broom_laid", x=round(x, 3), y=round(y, 3), pan_xmax=round(xmax, 3))
        self.save_frame("laid")
