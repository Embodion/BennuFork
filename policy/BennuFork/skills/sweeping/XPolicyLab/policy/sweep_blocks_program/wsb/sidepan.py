
import numpy as np

from .empty_rgb import outside_marks, stable_marks
from .panshift import PanShiftMixin, lane_members, r4
from .rgb_policy import RGBSecondLook
from .variant import V


def near(a, b, r):
    return float(np.linalg.norm(np.asarray(a, float)[:2] - np.asarray(b, float)[:2])) <= r


class SideRealignMixin:
    """Side test / realign in front of RGB1's recovery stroke (see the module docstring)."""

    def reset(self):
        super().reset()
        self.sr_pending = None
        self.sr_target = None
        self.sr_plan = None
        self.sr_hold = []
        self.sr_face_w = None

    def sweep_rounds_live(self):
        u = self.u_now()
        self.sr_face_w = 2 * (abs(u[1]) * self.bg["hh"] + abs(u[0]) * V["head_thick"])
        yield from super(PanShiftMixin, self).sweep_rounds_live()

    def ps_try_plan(self, cubes, face, face_w, tag):
        self.sr_plan = super().ps_try_plan(cubes, face, face_w, tag)
        return self.sr_plan

    def scan_live(self, tag, parked=True):
        used = bool(getattr(self, "rgb_recovery_used", False))
        cubes, rel = super().scan_live(tag, parked)
        if not used and getattr(self, "rgb_recovery_used", False) and len(cubes) == 1:
            self.sr_pending = {"xy": np.asarray(cubes[0], float)[:2].copy(), "action": self.actions_used, "tag": tag}
        elif self.sr_target is not None and tag.startswith("sweep_shift"):
            cubes = self.sr_reobserve(tag, list(cubes), rel, parked)
        return cubes, rel

    def sr_reobserve(self, tag, cubes, rel, parked):
        """Post-move scan: a target the depth / lip-colour scan does not report is looked for with RGB1's two-frame
        detector at its last position (it is added to the scan record like RGB1's second look adds it)."""
        xy = self.sr_target
        info = {"tag": tag, "target": r4(xy), "scan": any(near(c, xy, V["ps_match"]) for c in cubes)}
        if (not info["scan"] and rel and parked and self.previous_head is not None and self.obs.get("rgb") is not None
                and self.pan_now is not None and self.fit.has("left")):
            projection = (self.fit.M, self.fit.t["left"], self.scene0.coef, self.pan_now)
            marks = stable_marks(outside_marks(self.previous_head, *projection), outside_marks(self.obs["rgb"], *projection))
            hits = [m for m in marks if near(m["xy"], xy, V["ps_match"])]
            info["marks"] = marks
            if len(hits) == 1:
                p = np.asarray(hits[0]["xy"], float)[:2]
                cubes.append(p)
                self.last_cubes = [*(self.last_cubes or []), p]
                if self.ps_scan is not None and self.ps_scan["tag"] == tag:
                    self.ps_scan["out"].append(p.copy())
                    if self.ps_gate(p):
                        self.ps_scan["all"].append(p.copy())
                info["rgb"] = r4(p)
        self.event("side_realign_reobserve", **info)
        return cubes

    def pass_left(self, lane, z_h, face, C, E, tag, evidence=False, hc1=None):
        pend, self.sr_pending = self.sr_pending, None
        b = np.array([lane["x_max"], lane["y0"]], float)
        if pend is not None and lane.get("n", 1) == 1 and near(b, pend["xy"], 1e-9):
            yield from self.sr_recover(pend, lane, z_h, face, C, E, tag, evidence, hc1)
            return
        if self.sr_hold and hc1 is not None:
            mem = lane_members([lane], (self.ps_scan or {}).get("out", []), self.sr_face_w)[0]
            held = [m for m in mem if any(near(m, h, V["ps_match"]) for h in self.sr_hold)]
            k = self.ps_kinds(self.pan_now, lane, held, hc1, face) if held else []
            if any(c["kind"] not in ("pass", "within") for c in k):
                self.event("side_realign_hold", tag=tag, lane_y0=round(float(lane["y0"]), 4), path=k)
                return
        yield from super().pass_left(lane, z_h, face, C, E, tag, evidence=evidence, hc1=hc1)

    def sr_recover(self, pend, lane, z_h, face, C, E, tag, evidence, hc1):
        """RGB1's recovery stroke with the C66E side test / realign in front of it (module docstring, 1-3)."""
        xy = pend["xy"]
        face_w = self.sr_face_w
        self.sr_target = xy
        try:
            res = yield from self.ps_round_start([xy], face, face_w, tag)
        finally:
            self.sr_target = None
        P = self.sr_plan or {}
        info = {"tag": tag, "target": r4(xy), "restored_at": pend["tag"], "check": P.get("why"), "trig": P.get("trig"),
                "status": [L.get("status") for L in P.get("lanes") or []]}
        if not P.get("ok"):
            if P.get("trig"):
                self.sr_hold.append(xy.copy())
                self.event("side_realign", decision="no_stroke", **info)
                return
            self.event("side_realign", decision="parent_stroke", **info)
            yield from super().pass_left(lane, z_h, face, C, E, tag, evidence=evidence, hc1=hc1)
            return
        if not isinstance(res, tuple) or not res[2]:
            self.sr_hold.append(np.asarray(res[1] if isinstance(res, tuple) else xy, float)[:2].copy())
            self.event("side_realign", decision="no_stroke_after_shift", **info)
            return
        out2, tgt, _ = res
        extra = V["reseat_cost"] if V.get("reseat") else 0
        if self.left_budget() < 110 + extra or self.broom_lost:
            self.event("side_realign", decision="no_stroke_budget", budget=int(self.left_budget()), **info)
            return
        E2 = np.asarray(self.pan_now["entry"], float)
        lanes2 = self.lanes(out2, float(E2[1]), 1.0, face_w)
        L2 = next((L for L, m in zip(lanes2, lane_members(lanes2, out2, face_w)) if any(near(c, tgt, 1e-9) for c in m)),
                  None)
        if L2 is None:
            self.sr_hold.append(np.asarray(tgt, float)[:2].copy())
            self.event("side_realign", decision="no_stroke_no_lane", **info)
            return
        hc1b, E_lb = self.stroke_end(L2, face, face_w)
        self.event("side_realign", decision="realigned_stroke", lane_y0=round(float(L2["y0"]), 4), block=r4(tgt),
                   hc1=r4(hc1b), E=r4(E2), **info)
        yield from super().pass_left(L2, z_h, face, np.asarray(self.pan_now["xy"], float), E_lb, tag,
                                     evidence=evidence, hc1=hc1b)


class SidePanRGB(SideRealignMixin, PanShiftMixin, RGBSecondLook):
    """RGB1 (RGBSecondLook) + one C66E pan realign before the recovery stroke of a restored side block."""
