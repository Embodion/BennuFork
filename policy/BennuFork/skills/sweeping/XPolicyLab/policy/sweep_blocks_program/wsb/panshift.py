
import math

import numpy as np

from . import geom as G, livepan as LP
from .edge_rgb import EdgeView, project_xy, review_block
from .hrfreeze import FreezeGuardAirLean
from .lean import rotm
from .lean5 import lip_blocks
from .pantake import x5_ik
from .variant import V


def unit2(v):
    v = np.asarray(v, float)[:2]
    return v / max(float(np.linalg.norm(v)), 1e-12)


def pan_axes(pm):
    """Live lip point, opening direction (out) and its left normal n."""
    E = np.asarray(pm["entry"], float)[:2]
    v = unit2(pm["out"])
    return E, v, np.array([-v[1], v[0]])


def pan_coords(pm, xy):
    """World xy -> (depth behind the live lip, + = into the pan; lateral offset along n)."""
    E, v, n = pan_axes(pm)
    p = np.asarray(xy, float)[:2]
    return float((E - p) @ v), float((p - E) @ n)


def side_extent(pf, s_lo, s_hi, side):
    """Outer extent (m) of the scene0 pan footprint on one side of its axis (side +1 = +n) over depths [s_lo, s_hi];
    None when that band holds fewer than 3 cells on that side (in front of the lip, behind the pan)."""
    sel = (pf.s >= s_lo) & (pf.s <= s_hi) & (side * pf.lat > 0.0)
    if int(sel.sum()) < 3:
        return None
    return float((side * pf.lat[sel]).max())


def block_path(pm, pf, b, d, hb, wall):
    """Where a block at b (half size hb) pushed along d meets the live pan -> dict(kind, s, lat, ...) (kinds: module
    docstring, step 1)."""
    s, lat = pan_coords(pm, b)
    _, v, n = pan_axes(pm)
    out = {"s": round(s, 4), "lat": round(lat, 4)}
    if s >= -hb:
        sg = 1.0 if lat >= 0.0 else -1.0
        ext = side_extent(pf, max(0.0, s - hb), max(0.02, s + hb), sg)
        if ext is None:
            return dict(out, kind="edge", why="unmeasured_side")
        out["ext"] = round(ext, 4)
        if sg * lat - hb >= ext:
            out["kind"] = "side"
        elif sg * lat + hb <= ext - wall:
            out["kind"] = "within" if s >= 0.0 else "pass"
        else:
            out["kind"] = "edge"
        return out
    d = unit2(d)
    ds = -float(d @ v)
    if ds <= 1e-6:
        out.update(kind="side", why="not_inward")
        return out
    lx = lat + float(d @ n) * (-s / ds)
    ext0 = side_extent(pf, 0.0, 0.02, 1.0 if lx >= 0.0 else -1.0)
    if ext0 is None:
        return dict(out, kind="edge", why="unmeasured_opening")
    out.update(lat_x=round(lx, 4), ext=round(ext0, 4))
    if abs(lx) + hb <= ext0 - wall:
        out["kind"] = "pass"
    elif abs(lx) - hb >= ext0:
        out["kind"] = "side"
    else:
        out["kind"] = "edge"
    return out


def shift_path(v, n, back, lat, step):
    """Cumulative pan translations (world xy): back along -v first, then sideways along n."""
    pts = []
    nb = int(math.ceil(back / step - 1e-9)) if back > 1e-6 else 0
    for k in range(1, nb + 1):
        pts.append(-v * back * k / nb)
    nl = int(math.ceil(abs(lat) / step - 1e-9)) if abs(lat) > 1e-6 else 0
    for k in range(1, nl + 1):
        pts.append(-v * back + n * lat * k / nl)
    return pts


def translate_pm(pm, delta):
    """Pan estimate moved by a world xy translation (no turn); the keys LP.PanFrame.live poses follow."""
    dl = np.asarray(delta, float)[:2]
    d = dict(pm)
    for k in ("xy", "entry", "t"):
        if d.get(k) is not None:
            d[k] = np.asarray(d[k], float)[:2] + dl
    for k in ("hull", "foot_hull"):
        if d.get(k) is not None:
            d[k] = np.asarray(d[k], float) + dl[None, :]
    return d


def lane_members(lanes, cubes, face_w):
    """Member blocks of each of Lean5.lanes' lanes (same grouping rule), aligned with ``lanes``."""
    cs = sorted([np.asarray(c, float)[:2] for c in cubes], key=lambda c: c[1])
    groups = []
    for c in cs:
        if groups and abs(c[1] - groups[-1][-1][1]) < 0.5 * face_w:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for L in lanes:
        m = None
        for g in groups:
            if (len(g) == L["n"] and abs(float(np.mean([c[1] for c in g])) - L["y0"]) < 1e-9
                    and abs(max(float(c[0]) for c in g) - L["x_max"]) < 1e-9):
                m = [c.copy() for c in g]
                break
        out.append(m if m is not None else [np.array([L["x_max"], L["y0"]])])
    return out


def r4(x):
    return np.round(np.asarray(x, float), 4).tolist()


class PanShiftMixin:
    """Move the held pan so a side block's push line passes the opening (see the module docstring)."""

    def reset(self):
        super().reset()
        self.ps_n = 0
        self.ps_stop = False
        self.ps_done = []
        self.ps_previous_head = None
        self.ps_blocked_y = []
        self.ps_scan = None

    def update_obs(self, obs):
        self.ps_previous_head = None
        if (self.obs is not None and getattr(self, "state", None) == "sweep"
                and getattr(self, "e_grip_r", None) is not None and self.ps_parked()):
            self.ps_previous_head = self.obs.get("rgb")
        super().update_obs(obs)

    def ps_edge_review(self, kinds, pm):
        edges = [b for lane in kinds for b in lane if b["kind"] == "edge"]
        if not edges:
            return
        views = []
        if self.ps_previous_head is not None and self.ps_parked() and self.fit.has("left"):
            projection = self.fit.M, self.fit.t["left"], self.scene0.coef
            pan_uv = project_xy(pm["xy"], .018, *projection)
            views = [EdgeView(img, pan_uv) for img in (self.ps_previous_head, self.obs["rgb"])]
        for b in edges:
            uv = project_xy(b["xy"], .0125, *projection) if views else None
            b["rgb_edge"] = review_block(b, views, uv)
            if b["rgb_edge"]["confirmed"]:
                b.update(kind="side", geometry="edge")

    def scan_live(self, tag, parked=True):
        """The parent's scan, recorded for the round-start check (results unchanged)."""
        out, rel = super().scan_live(tag, parked=parked)
        self.ps_scan = {"action": self.actions_used, "tag": tag, "rel": bool(rel), "parked": bool(parked),
                        "out": [np.asarray(c, float)[:2].copy() for c in out],
                        "all": [np.asarray(c, float)[:2].copy() for c in (getattr(self, "last_cubes", None) or [])
                                if self.ps_gate(c)]}
        return out, rel

    def ps_gate(self, c):
        """The parent's scan gate (ft7c12: phantoms next to the parked arm / held broom) applied to every detection."""
        if not V.get("scan_gate") or not getattr(self, "cubes0", None):
            return True
        c0 = np.asarray(self.cubes0, float).reshape(-1, 2)
        return (float(c[0]) <= float(c0[:, 0].max()) + V["gate_dx"]
                and float(c0[:, 1].min()) - V["gate_dy"] <= float(c[1]) <= float(c0[:, 1].max()) + V["gate_dy"])

    def sweep_rounds_live(self):
        """Lean5.sweep_rounds_live with the C66 lines marked: at the start of a round ps_round_start may move the pan
        for a side lane; the round then runs on the re-measured scan with that lane first ('wait': the scene after the
        move is uncertain, no stroke this round).  Without a shift every line is the parent's."""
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
            sh = None
            if V.get("pan_shift"):
                sh = yield from self.ps_round_start(cubes, face, face_w, f"p{it}")
                if sh is not None and sh != "wait":
                    cubes, last = list(sh[0]), list(sh[0])
            pm = self.pan_now
            E = np.asarray(pm["entry"], float)
            C = np.asarray(pm["xy"], float)
            n_done = 0
            lanes = [] if sh == "wait" else self.lanes(cubes, float(E[1]), 1.0, face_w)
            if sh is not None and sh != "wait":
                lanes = self.ps_first(lanes, cubes, face_w, sh[1], sh[2], f"p{it}")
            if sh is None and self.ps_blocked_y:
                lanes = [L for L in lanes if not any(abs(float(L["y0"]) - y) < 1e-6 for y in self.ps_blocked_y)]
                self.event("pan_shift_hold", tag=f"p{it}", blocked=self.ps_blocked_y, clear=len(lanes))
            for lane in lanes:
                if self.left_budget() < 110 + extra or self.broom_lost:
                    break
                hc1, E_l = self.stroke_end(lane, face, face_w)
                if hc1 is None:
                    continue
                n_done += 1
                yield from self.pass_left(lane, self.sweep_z, face, C, E_l, f"p{it}",
                                          evidence=(it == 0 and self.n_pass == 0), hc1=hc1)
            if n_done == 0 and sh is None and not self.ps_blocked_y:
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


    def ps_RT(self, pm):
        """Pose (R, t) of the scene0 footprint for a pan estimate (from its own R / t, else from its lip and out)."""
        if pm.get("R") is not None and pm.get("t") is not None:
            return np.asarray(pm["R"], float), np.asarray(pm["t"], float)[:2]
        v = unit2(pm["out"])
        R = LP.rot2(math.degrees(math.atan2(v[1], v[0]) - math.atan2(self.pf.v0[1], self.pf.v0[0])))
        return R, np.asarray(pm["entry"], float)[:2] - R @ self.pf.E0

    def ps_end(self, pm, lane, face, face_w, fb=None):
        """The parent's stroke_end for a lane on pan estimate pm (fallback estimate fb, default the parent's), without
        its event (pure)."""
        r = LP.corridor(pm, self.pf, lane["y0"], face, face_w, V["front_in"], V["wall"], V["clear"])
        if r is not None:
            hc1 = np.asarray(r[0], float)
            E = np.asarray(pm["entry"], float)
            v = np.asarray(pm["out"], float)
            y1 = float(hc1[1])
            return hc1, np.array([E[0] + (E[1] - y1) * v[1] / max(float(v[0]), 1e-6), y1])
        pb = self.pan_fallback if fb is None else fb
        Eb, Cb = np.asarray(pb["entry"], float), np.asarray(pb["xy"], float)
        half_open = max(0.0, 0.5 * pb["pan_width"] - V["open_margin"])
        y = float(np.clip(lane["y0"], Eb[1] - half_open, Eb[1] + half_open))
        return np.array([Cb[0] + V["push_in"] + face, y]), Eb

    def ps_hc0(self, lane, hc1, face):
        """The parent's stroke start for this lane (Lean5.pass_left)."""
        hc0 = np.array([lane["x_max"] + face + V["tip_back"], lane["y0"]])
        if V.get("aligned_start") and lane.get("n", 1) == 1:
            b = np.array([lane["x_max"], lane["y0"]])
            dv = b - np.asarray(hc1, float)
            if float(np.linalg.norm(dv)) > 1e-6:
                hc0 = b + dv / float(np.linalg.norm(dv)) * (face + V["tip_back"])
        return hc0

    def ps_kinds(self, pm, lane, members, hc1, face):
        """Each member block's path along the lane's parent stroke (hc0 -> hc1; no stroke: toward hc1)."""
        hb, wall = float(V["ps_hb"]), float(V["wall"])
        hc1 = np.asarray(hc1, float)
        hc0 = self.ps_hc0(lane, hc1, face)
        res = []
        for b in members:
            d = hc1 - hc0 if hc0[0] > hc1[0] else hc1 - np.asarray(b, float)[:2]
            r = block_path(pm, self.pf, b, d, hb, wall)
            r["xy"] = r4(b)
            res.append(r)
        return res

    def ps_stroke_poses(self, lane, hc1, E_l, face):
        """Right ee poses of the parent's pass_left for this lane from the current hand (no motion): lift where it is,
        above the start, down, every second sweep step (lip lift included), the two end lifts.
        -> [(ee xyz, R)] or None (the parent strokes nothing)."""
        hc1 = np.asarray(hc1, float)
        hc0 = self.ps_hc0(lane, hc1, face)
        if hc0[0] <= hc1[0]:
            return None
        Rb = self.Rr_base if self.Rr_base is not None else self.Rr
        Rs = Rb
        if V.get("face_align"):
            dv = hc1 - hc0
            Rs = rotm([0, 0, 1], float(np.clip(math.degrees(math.atan2(-dv[1], -dv[0])), -V["fa_max"], V["fa_max"]))) @ Rb
        u = Rs @ self.u_gr
        al = float(self.bg["al_r"])
        t0, t1 = hc0 + u[:2] * al, hc1 + u[:2] * al
        z_h = float(self.sweep_z)
        cur, _ = self.tcp_of("right", self.e_grip_r)
        up = self.table_w(t0) + z_h + V["clear_h"]
        poses = [(np.array([cur[0], cur[1], max(cur[2], up)]), Rs), (np.array([t0[0], t0[1], up]), Rs),
                 (np.array([t0[0], t0[1], self.table_w(t0) + z_h]), Rs)]
        n = int(np.linalg.norm(t1 - t0) / V["sweep_step"]) + 1
        last = None
        for k in range(1, n + 1):
            t = t0 + (t1 - t0) * k / n
            fx = (t - u[:2] * al)[0] - face
            lift = V["lip_lift"] * float(np.clip((E_l[0] + 0.03 - fx) / 0.03, 0.0, 1.0))
            last = np.array([t[0], t[1], self.table_w(t) + z_h + lift])
            if k % 2 == 0 or k == n:
                poses.append((last, Rs))
        poses += [(last + np.array([0, 0, 0.025]), Rs), (last + np.array([0, 0, V["clear_h"]]), Rs)]
        return [(self.ee_for("right", p, R, self.e_grip_r)[:3], R) for p, R in poses]

    def ps_chain(self, s, ee_poses):
        """IK through ee poses [(xyz, R)] from the observed joints of arm s (X5 model, the C49 take's criteria)
        -> (ok, worst [mm, deg, joint3]); None without joints."""
        base = self.pt_base(s)
        if base is None:
            return None
        q, Rb, pb = base
        worst = [0.0, 0.0, 0.0]
        for p, R in ee_poses:
            q, rp, rr = x5_ik(q, Rb.T @ R, Rb.T @ (np.asarray(p, float)[:3] - pb))
            worst = [max(worst[0], rp * 1000.0), max(worst[1], rr), max(worst[2], float(q[2]))]
        ok = worst[0] <= V["pt_res_mm"] and worst[1] <= V["pt_rres"] and worst[2] <= V["pt_j3_max"]
        return ok, [round(w, 2) for w in worst]

    def ps_s_back(self):
        """Depth of the pan's back: the last depth whose footprint half-width is >= half its maximum."""
        hw = []
        for s in np.arange(0.0, float(self.pf.s.max()) + 1e-6, 0.01):
            sel = np.abs(self.pf.s - s) < 0.005
            if sel.sum() >= 3:
                hw.append((float(s), min(float(self.pf.lat[sel].max()), float(-self.pf.lat[sel].min()))))
        if not hw:
            return 0.0
        m = max(h for _, h in hw)
        return max(s for s, h in hw if h >= 0.5 * m)

    def ps_inpan(self, pm):
        """Coloured blocks inside the pan walls (lip .. back) in the current head frame; None without an image."""
        if self.obs.get("rgb") is None:
            return None
        return [np.asarray(c, float) for c in lip_blocks(self.obs["rgb"], self.fit, self.scene0.coef, pm, s_lo=0.0,
                                                           s_hi=self.ps_s_back(), lat_pad=-float(V["ps_lat_in"]))]

    def ps_left_goals(self, offs):
        """Left ee goals: the standing command (self.hold) translated by each xy offset at the same height above the
        table, orientation kept."""
        h = np.asarray(self.hold["left"], float)
        tl, _ = self.tcp_of("left")
        z0 = self.table_w(tl[:2])
        return [np.concatenate([h[:3] + np.r_[o, self.table_w(tl[:2] + o) - z0], h[3:7]]) for o in offs]

    def ps_parked(self):
        px, py, _ = V["park"]
        tcp, _ = self.tcp_of("right", self.e_grip_r)
        return abs(tcp[0] - px) < V["park_tol"] and abs(tcp[1] - py) < V["park_tol"]

    def ps_swept(self, pm, c, path):
        """(distance from block c to the footprint now, smallest distance along the move)."""
        R, t = self.ps_RT(pm)
        foot = self.pf.ref @ R.T + t[None, :]
        d = np.linalg.norm(foot - np.asarray(c, float)[None, :2], axis=1)
        d0 = float(d.min())
        dm = min(float(np.linalg.norm(foot + o[None, :] - np.asarray(c, float)[None, :2], axis=1).min()) for o in path)
        return d0, dm


    def ps_plan(self, cubes, face, face_w):
        """Round-start plan on the current scan / pan estimate -> dict(trig, ok, why, ...)."""
        sc = self.ps_scan
        pm = self.pan_now
        P = {"scan": None if sc is None else sc["tag"], "budget": int(self.left_budget())}
        if sc is None or sc["action"] != self.actions_used or not (sc["rel"] and sc["parked"]):
            return dict(P, trig=None, ok=False, why="scan_unreliable")
        if getattr(self, "pf", None) is None or pm is None:
            return dict(P, trig=None, ok=False, why="no_pan")
        P.update(E=r4(pm["entry"]), yaw=round(math.degrees(math.atan2(pm["out"][1], pm["out"][0])), 1))
        E, v, n = pan_axes(pm)
        lanes = self.lanes(cubes, float(E[1]), 1.0, face_w)
        members = lane_members(lanes, cubes, face_w)
        ends, kinds, status = [], [], []
        for L, m in zip(lanes, members):
            hc1, E_l = self.ps_end(pm, L, face, face_w)
            k = self.ps_kinds(pm, L, m, hc1, face)
            ends.append((hc1, E_l))
            kinds.append(k)
        self.ps_edge_review(kinds, pm)
        for k in kinds:
            ks = [c["kind"] for c in k]
            status.append("edge" if "edge" in ks else ("side" if "side" in ks else "ok"))
        P["lanes"] = [{"y0": round(float(L["y0"]), 4), "x_max": round(float(L["x_max"]), 4), "status": st,
                       "hc1": r4(e[0]), "blocks": k} for L, st, e, k in zip(lanes, status, ends, kinds)]
        P["hold_lanes"] = [float(L["y0"]) for L, st in zip(lanes, status) if st in ("edge", "side")]
        if "side" not in status:
            return dict(P, trig=False, ok=False, why="edge_unconfirmed" if "edge" in status else "aligned")
        j = status.index("side")
        L, mem = lanes[j], members[j]
        P.update(trig=True, target=j)
        if self.ps_stop:
            return dict(P, ok=False, why="stopped")
        if self.ps_n >= int(V["ps_max"]):
            return dict(P, ok=False, why="bound")
        if any(float(np.linalg.norm(b - d)) < V["ps_match"] for b in mem for d in self.ps_done):
            return dict(P, ok=False, why="handled")
        if not getattr(self, "dust_held", False) or not self.held("left"):
            return dict(P, ok=False, why="no_pan_hold")
        if not self.ps_parked():
            return dict(P, ok=False, why="right_not_parked")
        if v[0] < 0.4:
            return dict(P, ok=False, why="pan_turned")
        hb, wall = float(V["ps_hb"]), float(V["wall"])
        S = [pan_coords(pm, b) for b in mem]
        back = max(0.0, max(s for s, _ in S) + hb + float(V["ps_front"]))
        lat_c = float(np.mean([l for _, l in S]))
        lat = lat_c - float(np.clip(lat_c, -V["ps_lat_keep"], V["ps_lat_keep"]))
        delta = -v * back + n * lat
        P.update(back=round(back, 4), lat=round(lat, 4), delta=r4(delta))
        if np.linalg.norm(delta) < .004:
            return dict(P, ok=False, why="no_meaningful_shift")
        if back > V["ps_back_max"] or abs(lat) > V["ps_lat_max"]:
            return dict(P, ok=False, why="too_far")
        inpan = self.ps_inpan(pm)
        if inpan is None:
            return dict(P, ok=False, why="no_rgb")
        P["inpan"] = [r4(c) for c in inpan]
        others = [b for b in sc["all"] if all(float(np.linalg.norm(b - m)) > 1e-6 for m in mem)]
        verified_outside = [np.array(b["xy"]) for lane in kinds for b in lane if b.get("geometry") == "edge"]
        potential_lip = [c for c in others if not any(np.linalg.norm(c - b) < .001 for b in verified_outside)]
        for c in potential_lip + inpan:
            r = block_path(pm, self.pf, c, -v, hb, wall)
            if r["kind"] in ("within", "edge") and -hb <= r["s"] < V["ps_keep_s"]:
                return dict(P, ok=False, why="block_on_lip", at=r4(c), s_at=r["s"], kind_at=r["kind"])
        path = shift_path(v, n, back, lat, 0.005)
        near = None
        for c in others + list(mem):
            if block_path(pm, self.pf, c, -v, hb, wall)["kind"] == "within":
                continue
            d0, dm = self.ps_swept(pm, c, path)
            near = dm if near is None else min(near, dm)
            if dm < hb + V["ps_clear"] and dm < d0 - 0.001:
                return dict(P, ok=False, why="swept_block", at=r4(c), d0=round(d0, 4), dmin=round(dm, 4))
        P["swept_min"] = None if near is None else round(near, 4)
        hcr = self.head_c(self.tcp_of("right", self.e_grip_r)[0][:2])
        dh = min(self.ps_swept(pm, hcr, path))
        P["head_clear"] = round(dh, 4)
        if dh < V["ps_head_clear"]:
            return dict(P, ok=False, why="right_in_path")
        pm2 = translate_pm(pm, delta)
        fb2 = translate_pm(self.pan_fallback, delta)
        after = []
        for i, (Li, m) in enumerate(zip(lanes, members)):
            hc1b, E_lb = self.ps_end(pm2, Li, face, face_w, fb=fb2)
            k2 = self.ps_kinds(pm2, Li, m, hc1b, face)
            after.append((hc1b, E_lb))
            if i == j and any(c["kind"] != "pass" for c in k2):
                return dict(P, ok=False, why="not_pass_after", after=k2, hc1_after=r4(hc1b))
            if i != j and status[i] == "ok" and any(c["kind"] in ("side", "edge") for c in k2):
                return dict(P, ok=False, why="strands_other", lane=i, after=k2)
            if i == j:
                P.update(after=k2, hc1_after=r4(hc1b))
        nwp = len(shift_path(v, n, back, lat, V["ps_step"]))
        extra = V["reseat_cost"] if V.get("reseat") else 0
        need = int(V["ps_wp_cost"] * nwp + V["ps_settle_cost"] + 110 + extra)
        P.update(nwp=nwp, need=need)
        if self.left_budget() < need:
            return dict(P, ok=False, why="budget")
        il = self.ps_chain("left", [(p[:3], G.q_to_mat(p[3:7])) for p in self.ps_left_goals(shift_path(v, n, back, lat, 0.01))])
        if il is None:
            return dict(P, ok=False, why="no_joints")
        P["left_ik"] = il[1]
        if not il[0]:
            return dict(P, ok=False, why="left_ik")
        rik = {}
        for i, (Li, (hc1, E_l), (hc1b, E_lb)) in enumerate(zip(lanes, ends, after)):
            sp2 = self.ps_stroke_poses(Li, hc1b, E_lb, face)
            sp1 = self.ps_stroke_poses(Li, hc1, E_l, face)
            ir2 = None if sp2 is None else self.ps_chain("right", sp2)
            ir1 = None if sp1 is None else self.ps_chain("right", sp1)
            if (sp2 is not None and ir2 is None) or (sp1 is not None and ir1 is None):
                return dict(P, ok=False, why="no_joints")
            rik[str(i)] = {"before": None if ir1 is None else ir1[1], "after": None if ir2 is None else ir2[1]}
            if i == j and (ir2 is None or not ir2[0]):
                return dict(P, ok=False, why="right_ik", right_ik=rik)
            if i != j and ir1 is not None and ir1[0] and (ir2 is None or not ir2[0]):
                return dict(P, ok=False, why="right_ik_other", lane=i, right_ik=rik)
        P["right_ik"] = rik
        return dict(P, ok=True, why="planned", _mem=[np.asarray(b, float) for b in mem], _back=back, _lat=lat)

    def ps_try_plan(self, cubes, face, face_w, tag):
        try:
            P = self.ps_plan(cubes, face, face_w)
        except Exception as exc:
            self.ps_stop = True
            P = {"trig": None, "ok": False, "why": f"error:{type(exc).__name__}: {exc}"[:200]}
        self.event("pan_shift_check", tag=tag, **{k: v for k, v in P.items() if not k.startswith("_")})
        return P

    def ps_first(self, lanes, cubes, face_w, target, aligned, tag):
        """Aligned: the lane holding the shifted target first, the others in the parent's order.  Not aligned: that
        lane is left out of this round."""
        members = lane_members(lanes, cubes, face_w)
        j = None
        for i, m in enumerate(members):
            if any(float(np.linalg.norm(b - target)) < 1e-9 for b in m):
                j = i
                break
        out = [lanes[j]] if j is not None and aligned else []
        self.event("pan_shift_order", tag=tag, target_lane=j, aligned=aligned,
                   order=[round(float(L["y0"]), 4) for L in out])
        return out


    def ps_round_start(self, cubes, face, face_w, tag):
        """-> None (no shift: the parent's round as planned), 'wait' (moved, scene uncertain: no stroke this round) or
        (outside blocks of the re-measured scan, the target's new xy)."""
        P = self.ps_try_plan(cubes, face, face_w, tag)
        if not P.get("ok"):
            if "hold_lanes" in P:
                self.ps_blocked_y = P["hold_lanes"]
            elif self.ps_blocked_y or P.get("why", "").startswith("error:"):
                return "wait"
            return None
        self.ps_blocked_y = []
        sc0 = self.ps_scan
        pm0 = self.pan_now
        E0, v, n = pan_axes(pm0)
        inpan0 = P.get("inpan", [])
        g0 = round(float(self.obs["grip"]["left"]), 4)
        tl0, _ = self.tcp_of("left")
        path = shift_path(v, n, P["_back"], P["_lat"], V["ps_step"])
        goals = self.ps_left_goals(path)
        self.ps_n += 1
        self.ps_done.extend([b.copy() for b in P["_mem"]])
        self.event("pan_shift_start", tag=tag, n_wp=len(path), delta=P["delta"], left_tcp=r4(tl0), grip=g0)
        self.save_wrist_frame("left", f"{tag}_ps_before")
        why, k_done, lag = None, 0, 0.0
        for k, (o, goal) in enumerate(zip(path, goals)):
            st = yield from self.move("left", goal, max_step=V["ps_step"], tol=0.004, rot_tol=3.0, max_actions=2)
            k_done = k + 1
            tcp, _ = self.tcp_of("left")
            lag = float(np.linalg.norm((tcp - tl0)[:2] - o))
            if not self.held("left"):
                why = "grip_lost"
            elif st == "budget":
                why = "budget"
            elif lag > V["ps_lag"]:
                why = "lag"
            if why:
                self.hold["left"] = np.asarray(self.pose("left"), float).copy()
                break
        yield from self.wait_until_still(n=3, max_actions=8)
        tl1, _ = self.tcp_of("left")
        moved = (tl1 - tl0)[:2]
        self.pan_RT = (self.pan_RT[0], np.asarray(self.pan_RT[1], float) + moved)
        self.pan_now = translate_pm(self.pan_now, moved)
        if getattr(self, "pan_fallback", None) is not None:
            self.pan_fallback = translate_pm(self.pan_fallback, moved)
        if why is not None:
            self.ps_stop = True
        self.save_wrist_frame("left", f"{tag}_ps_after")
        parked = self.ps_parked()
        out2, rel2 = self.scan_live(f"sweep_shift{self.ps_n}", parked=parked)
        try:
            return self.ps_after(P, sc0, pm0, inpan0, g0, path, k_done, why, lag, moved, parked, out2, rel2, face,
                                 face_w, tag)
        except Exception as exc:
            self.ps_stop = True
            self.event("pan_shift_done", stroke=False, why=f"error:{type(exc).__name__}: {exc}"[:200], tag=tag)
            return "wait"

    def ps_after(self, P, sc0, pm0, inpan0, g0, path, k_done, why, lag, moved, parked, out2, rel2, face, face_w, tag):
        """Judge the re-measured scan after the move (pure) -> 'wait' or (outside blocks, target xy, aligned)."""
        pm2 = self.pan_now
        inpan2 = (self.ps_inpan(pm2) or []) if rel2 else []
        all2 = self.ps_scan["all"]
        lost = [b for b in sc0["out"] if all(float(np.linalg.norm(b - c)) > V["ps_match"] for c in all2)]
        new = [c for c in self.ps_scan["out"] if all(float(np.linalg.norm(c - b)) > V["ps_match"] for b in sc0["out"])]
        info = dict(tag=tag, k=k_done, n_wp=len(path), abort=why, lag=round(lag, 4), cmd=P["delta"], moved=r4(moved),
                    grip=[g0, round(float(self.obs["grip"]["left"]), 4)], reliable=bool(rel2), parked=bool(parked),
                    E=[r4(pm0["entry"]), r4(pm2["entry"])],
                    yaw=[round(math.degrees(math.atan2(pm0["out"][1], pm0["out"][0])), 1),
                         round(math.degrees(math.atan2(pm2["out"][1], pm2["out"][0])), 1)],
                    inpan=[len(inpan0), len(inpan2)], inpan_after=[r4(c) for c in inpan2],
                    lost=[r4(b) for b in lost], new=[r4(c) for c in new])
        tgt = []
        for b in P["_mem"]:
            d = [float(np.linalg.norm(b - c)) for c in out2]
            if d and min(d) <= V["ps_match"]:
                tgt.append(np.asarray(out2[int(np.argmin(d))], float)[:2])
        if np.linalg.norm(moved) < .004:
            why = why or "no_measured_shift"
        if why is not None or not parked or not self.held("left") or len(inpan2) < len(inpan0) or new:
            self.ps_stop = True
            self.event("pan_shift_done", stroke=False, why=why or "post_pose_or_blocks_changed", **info)
            return "wait"
        if not rel2 or lost or len(tgt) < len(P["_mem"]):
            self.ps_stop = True
            why2 = "post_unreliable" if not rel2 else ("post_block_lost" if lost else "post_target_lost")
            self.event("pan_shift_done", stroke=False, why=why2, **info)
            return "wait"
        E2, _, _ = pan_axes(pm2)
        lanes2 = self.lanes(out2, float(E2[1]), 1.0, face_w)
        mem2 = lane_members(lanes2, out2, face_w)
        kt = None
        for L2, m2 in zip(lanes2, mem2):
            if any(float(np.linalg.norm(b - tgt[0])) < 1e-9 for b in m2):
                hc1t, _ = self.ps_end(pm2, L2, face, face_w)
                kt = self.ps_kinds(pm2, L2, m2, hc1t, face)
                info["hc1_target"] = r4(hc1t)
                break
        aligned = bool(kt) and all(c["kind"] == "pass" for c in kt)
        if not aligned:
            self.ps_stop = True
        self.event("pan_shift_done", stroke=aligned, aligned=aligned, target=kt, **info)
        return out2, tgt[0], aligned


class PanShiftFreezeGuardAirLean(PanShiftMixin, FreezeGuardAirLean):
    """C55 (FreezeGuardAirLean) + pan shift before a side push."""
