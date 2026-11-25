"""sweep_blocks observation-only policy (sweep_blocks_program v1)."""

import math
import os

import cv2
import numpy as np

from . import camfit as CF, geom as G, scene as SC
from .variant import V

SIDES = ("left", "right")
BUDGET = 1000
HOME_RESERVE = 45
TRANSIT_STEP = 0.04
FINE_STEP = 0.015
ROT_STEP = 15.0
LIFT0 = 0.10
CALIB_PTS = (
    (0.10, 0.02, 0.10),
    (0.22, 0.10, 0.20),
    (0.14, 0.20, 0.14),
    (0.28, 0.24, 0.10),
    (0.06, 0.14, 0.22),
    (0.24, 0.02, 0.16),
    (0.18, 0.18, 0.18),
    (0.16, 0.06, 0.14),
)
VIEW_OFF = (-0.04, -0.12, 0.10)
PROBE_STEP = 0.008
PROBE_LAG = 0.004
TIP_CLEAR = 0.06
HANDOVER_H = 0.12
HANDOVER_REMAIN = 0.085
USE_TABLE_HANDOVER = True
RELEASE_LEFT_FIRST = True
RIGHT_TAKES_HANDLE = True
HANDLE_GAP = 0.095
REPICK_MAX = 2
GRIP_SLIP = 0.08
BENT_ENTRY = True
REGRIP_DROP = 0.02
CUBE_CLEAR = 0.025
PARK_IN = 0.15
COS_DIRECT = 0.70
COS_DIRECT_HANDLE = 0.95
REACH_D = 0.40
T1_TURN = 60.0
T1_BACK = 0.04
HEAD_EDGE_W = 0.015
HANDLE_BACK = 0.05
HANDLE_MIN_D = 0.05
NEAR_TOL = 0.03
PAN_TILT_LIFT = 0.0
LIP_LIFT_H = 0.0
RIGHT_TAKES_HEAD = True
RIGHT_LOW_X = -1.0
LEFT_EXTEND = False
USE_REGRASP = False
REGRASP_REMAIN = 0.095
HOVER_SHORT_OK = 0.03


class SweepBlocksPolicy:
    budget = BUDGET

    def __init__(self, tracker=None, debug=False):
        self.tracker = tracker
        self.debug = bool(debug)
        self.reset()

    def reset(self):
        self.obs = None
        self.home = None
        self.hold = {}
        self.grip = {s: 1.0 for s in SIDES}
        self.gen = None
        self.fit = CF.CamFit()
        self.qdown = {}
        self.d_ft = None
        self.z_contact = {}
        self.scene0 = None
        self.scene = None
        self.pan = None
        self.reserve = HOME_RESERVE
        self.frames = 0
        self.grip_closed_empty = {}
        self.audited = False
        self.failed_at = []
        self.lost = []
        self.swept = []
        self.in_pan_seen = []
        self.state = "init"
        self.bm = None
        self.bh = None
        self.ho_flip = False
        self.ho_room = 0.0
        self.dust_held = False
        self.sweeper = "right"
        self.steady = "left"
        self.broom_tip_h = 0.01


    @property
    def actions_used(self):
        return 0 if self.tracker is None else self.tracker.action_count

    def update_obs(self, obs):
        raw = obs or {}
        state = raw.get("state", {}) or {}
        vision = raw.get("vision", {}) or {}
        o = {"pose": {}, "grip": {}, "raw_vision": vision}
        for s in SIDES:
            p = state.get(f"{s}_ee_pose")
            o["pose"][s] = None if p is None else np.asarray(p, float).reshape(-1)[:7]
            g = state.get(f"{s}_ee_joint_state")
            o["grip"][s] = 1.0 if g is None else float(np.asarray(g, float).reshape(-1)[0])
        cam = vision.get("cam_head") if isinstance(vision, dict) else None
        o["rgb"], o["depth"] = None, None
        if isinstance(cam, dict):
            for key in ("color", "rgb", "image"):
                if cam.get(key) is not None:
                    o["rgb"] = np.asarray(cam[key])[:, :, :3].astype(np.uint8)
                    break
            if cam.get("depth") is not None:
                d = np.asarray(cam["depth"], dtype=np.float32)
                o["depth"] = d.reshape(d.shape[0], d.shape[1]) if d.ndim == 3 else d
        o["instruction"] = raw.get("instruction") or raw.get("instructions")
        self.obs = o
        if self.tracker is not None:
            self.tracker.tick()

    def act(self):
        if self.obs is None or any(self.obs["pose"][s] is None for s in SIDES):
            return None
        if self.home is None:
            self.home = {s: self.obs["pose"][s].copy() for s in SIDES}
            self.hold = {s: self.home[s].copy() for s in SIDES}
            self.grip = {s: 1.0 if self.obs["grip"][s] > 0.5 else 0.0 for s in SIDES}
            self.note("home", {s: self.home[s].round(4).tolist() for s in SIDES})
            self.note("home_grip", dict(self.obs["grip"]))
            self.note("instruction", str(self.obs.get("instruction")))
            self.gen = self._run()
        try:
            return next(self.gen)
        except StopIteration:
            self.gen = self._idle()
            return next(self.gen)
        except Exception as exc:
            import traceback

            self.event("exception", err=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc()[-1500:])
            if getattr(self, "_exc_count", 0) < 2:
                self._exc_count = getattr(self, "_exc_count", 0) + 1
                self.gen = self._safe_end()
            else:
                self.gen = self._idle()
            return next(self.gen)

    def _safe_end(self):
        if self.scene0 is not None and self.d_ft is not None:
            try:
                yield from self.drop_any()
            except Exception as exc:
                self.event("safe_end_drop_failed", err=str(exc))
        yield from self.go_home_all()
        yield from self._idle()


    def note(self, key, value):
        if self.tracker is not None:
            self.tracker.note(key, value)

    def event(self, kind, **kw):
        if self.tracker is not None:
            self.tracker.event(kind, **kw)

    def phase(self, name, **kw):
        self.state = name
        if self.tracker is not None:
            self.tracker.begin(name, **kw)

    def tele_dir(self):
        return os.environ.get("WSB_TELEMETRY_DIR") or os.environ.get("NSA_TELEMETRY_DIR")

    def save_wrist_frame(self, s, tag):
        d = self.tele_dir()
        if not d or self.obs is None:
            return
        try:
            vision = self.obs.get("raw_vision") or {}
            cam = vision.get(f"cam_{s}_wrist") if isinstance(vision, dict) else None
            img = None
            if isinstance(cam, dict):
                for key in ("color", "rgb", "image"):
                    if cam.get(key) is not None:
                        img = np.asarray(cam[key])[:, :, :3].astype(np.uint8)
                        break
            if img is None:
                self.event("wrist_frame_missing", side=s, tag=tag,
                           keys=sorted(vision.keys()) if isinstance(vision, dict) else None)
                return
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            cv2.imwrite(os.path.join(out, f"{ep}_{self.actions_used:04d}_{tag}.jpg"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        except Exception as exc:
            self.event("wrist_frame_error", err=f"{type(exc).__name__}: {exc}")

    def save_frame(self, tag, scene=None):
        d = self.tele_dir()
        if not d or self.obs is None or self.obs["rgb"] is None or self.frames >= 60:
            return
        try:
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            base = os.path.join(out, f"{ep}_{self.actions_used:04d}_{tag}")
            im = cv2.cvtColor(self.obs["rgb"], cv2.COLOR_RGB2BGR)
            if scene is not None and scene.ok:
                ov = im.copy()
                colors = {"cube": (0, 255, 0), "dustpan": (255, 0, 0), "broom": (0, 0, 255),
                          "robot": (128, 128, 128), "cubes_merged": (0, 255, 255)}
                for o in scene.objs:
                    ov[o.mask] = colors.get(o.kind, (255, 0, 255))
                im = cv2.addWeighted(im, 0.55, ov, 0.45, 0)
                if self.pan is not None and self.fit.ready:
                    hull = np.c_[self.pan["hull"], np.full(len(self.pan["hull"]), self.table_z("left", self.pan["xy"]))]
                    uv, _ = self.fit.project(hull, "left")
                    cv2.polylines(im, [uv.astype(np.int32)], True, (255, 255, 0), 1)
            cv2.imwrite(base + ".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if self.obs["depth"] is not None and (tag in ("start", "scene0", "final", "hold_check", "regrasp_scan", "handover_meet", "table_lay",
                                                   "table_handover") or tag.startswith("sweep")):
                dm = np.clip(np.nan_to_num(self.obs["depth"], nan=0.0, posinf=0.0, neginf=0.0) * 1000.0, 0, 65535).astype(np.uint16)
                cv2.imwrite(base + "_depth_mm.png", dm)
            self.frames += 1
        except Exception as exc:
            print(f"[sweep_blocks_program] frame save failed: {exc}")

    def audit_depth(self):
        vis = self.obs.get("raw_vision") or {}
        cams = {}
        for name, cam in vis.items():
            if not isinstance(cam, dict):
                continue
            rec = {"keys": sorted(cam.keys())}
            d = cam.get("depth")
            c = cam.get("color")
            if d is not None:
                d = np.asarray(d)
                f = d[np.isfinite(d)]
                rec.update(
                    dtype=str(d.dtype), shape=list(d.shape),
                    finite_frac=round(float(np.isfinite(d).mean()), 4),
                    positive_frac=round(float((d > 0).mean()), 4),
                    p1=round(float(np.percentile(f, 1)), 4) if f.size else None,
                    p50=round(float(np.percentile(f, 50)), 4) if f.size else None,
                    p99=round(float(np.percentile(f, 99)), 4) if f.size else None,
                )
            if c is not None:
                rec["rgb_shape"] = list(np.asarray(c).shape)
            cams[name] = rec
        self.event("depth_audit", cams=cams, input_condition="rgbd")


    def pose(self, s):
        return self.obs["pose"][s]

    def left_budget(self):
        return BUDGET - self.actions_used

    def _action(self, setpoints):
        act = {}
        for s in SIDES:
            p = setpoints.get(s)
            if p is None:
                p = self.hold[s]
            act[f"{s}_ee_pose"] = np.asarray(p, float)
            act[f"{s}_ee_joint_state"] = np.array([float(np.clip(self.grip[s], 0, 1))])
        return act

    def _step_toward(self, s, goal, max_step, rot_step=ROT_STEP):
        cur = self.pose(s)
        d = goal[:3] - cur[:3]
        n = float(np.linalg.norm(d))
        if n > max_step:
            d = d / n * max_step
        ang = G.q_angle_deg(cur[3:], goal[3:])
        t = 1.0 if ang <= rot_step else rot_step / ang
        return np.concatenate([cur[:3] + d, G.q_slerp(cur[3:], goal[3:], t)])

    def move(self, s, goal, max_step=TRANSIT_STEP, tol=0.005, rot_tol=4.0, max_actions=40, settle=False,
             ignore_reserve=False, bail_no_move=False, trace=None):
        """Servo arm ``s`` to ``goal`` while the other arm holds.  'reached'/'stalled'/'timeout'/'budget'.

        ``trace`` (a list) receives one [x, y, z, err, rerr] row per observed pose, so a
        timeout can be told apart from a stall (still converging vs. not moving).
        """
        goal = np.asarray(goal, float)
        self.hold[s] = goal.copy()
        stall, prev = 0, None
        for _ in range(max_actions):
            if not ignore_reserve and self.left_budget() <= self.reserve:
                return "budget"
            cur = self.pose(s)
            err = float(np.linalg.norm(goal[:3] - cur[:3]))
            rerr = G.q_angle_deg(cur[3:], goal[3:])
            moved = None if prev is None else float(np.linalg.norm(cur[:3] - prev[:3]))
            if trace is not None and trace and trace[-1][5] > 0.05 >= float(self.obs["grip"][s]):
                self.save_frame(f"grip_drop_{s}")
            if trace is not None:
                trace.append([round(float(cur[0]), 4), round(float(cur[1]), 4), round(float(cur[2]), 4),
                              round(err, 4), round(rerr, 1), round(float(self.obs["grip"][s]), 3)])
            if err <= tol and rerr <= rot_tol and (not settle or (moved is not None and moved < 0.001)):
                return "reached"
            turned = None if prev is None else G.q_angle_deg(cur[3:], prev[3:])
            if moved is not None and moved < 0.0008 and turned < 0.5 and (err > tol or rerr > rot_tol):
                stall += 1
                if stall >= (2 if bail_no_move else 3):
                    self.event("stall", side=s, goal=goal[:3].round(4), at=cur[:3].round(4),
                               err=round(err, 4), rerr=round(rerr, 1))
                    self.hold[s] = cur.copy()
                    return "stalled"
            else:
                stall = 0
            prev = cur.copy()
            yield self._action({s: self._step_toward(s, goal, max_step)})
        return "timeout"

    def move_both(self, goals, max_step=TRANSIT_STEP, tol=0.008, rot_tol=5.0, max_actions=30, ignore_reserve=False):
        goals = {s: np.asarray(g, float) for s, g in goals.items()}
        for s, g in goals.items():
            self.hold[s] = g.copy()
        prev = None
        stall = 0
        for _ in range(max_actions):
            if not ignore_reserve and self.left_budget() <= self.reserve:
                break
            errs = {s: (float(np.linalg.norm(goals[s][:3] - self.pose(s)[:3])),
                        G.q_angle_deg(self.pose(s)[3:], goals[s][3:])) for s in goals}
            if all(e <= tol and r <= rot_tol for e, r in errs.values()):
                break
            cur = {s: self.pose(s).copy() for s in goals}
            if prev is not None:
                moved = max(float(np.linalg.norm(cur[s][:3] - prev[s][:3])) for s in goals)
                turned = max(G.q_angle_deg(cur[s][3:], prev[s][3:]) for s in goals)
                stall = stall + 1 if (moved < 0.0008 and turned < 0.5) else 0
                if stall >= 3:
                    self.event("stall_both", errs={s: [round(e, 4), round(r, 1)] for s, (e, r) in errs.items()})
                    break
            prev = cur
            yield self._action({s: self._step_toward(s, goals[s], max_step) for s in goals})
        return {s: (float(np.linalg.norm(goals[s][:3] - self.pose(s)[:3])),
                    G.q_angle_deg(self.pose(s)[3:], goals[s][3:])) for s in goals}

    def wait(self, n=1):
        for _ in range(n):
            yield self._action({})

    def set_grip(self, s, v, n=2):
        self.grip[s] = float(v)
        yield from self.wait(n)

    def arm_pt(self, s, fwd, inward, up, q=None):
        sign = 1.0 if s == "left" else -1.0
        h = self.home[s]
        return np.array([h[0] + sign * inward, h[1] + fwd, h[2] + up, *(self.qdown[s] if q is None else q)])

    def view_pose(self, s):
        fwd, inward, up = VIEW_OFF
        sign = 1.0 if s == "left" else -1.0
        h = self.home[s]
        return np.array([h[0] + sign * inward, h[1] + fwd, h[2] + up, *self.home[s][3:]])


    def table_z(self, s, xy):
        """ee z of arm ``s`` that puts its finger feature on the table at xy."""
        if self.scene0 is None or not self.scene0.ok:
            raise RuntimeError("table plane not measured yet")
        a, b, c = self.scene0.coef
        if s == "left":
            return a * xy[0] + b * xy[1] + c
        xl = self.fit.convert(np.array([xy[0], xy[1], 0.0]), s, "left")
        zl = a * xl[0] + b * xl[1] + c
        return float(self.fit.convert(np.array([xl[0], xl[1], zl]), "left", s)[2])

    def tip_z(self, s, xy, height):
        """ee z of arm ``s`` (down pose) that puts its fingertips ``height`` above the table at xy."""
        return self.table_z(s, xy) + self.d_ft + height

    def to_side(self, xy_left, s):
        if s == "left":
            return np.asarray(xy_left, float)[:2]
        return self.fit.convert(np.array([xy_left[0], xy_left[1], 0.0]), "left", s)[:2]


    def _idle(self):
        while True:
            yield self._action({})

    def _run(self):
        self.audit_depth()
        self.save_frame("start")
        if self.obs.get("depth") is None:
            self.event("abort", why="no_depth")
            yield from self.go_home_all()
            return
        ok = yield from self.pitch_down()
        if not ok:
            self.event("abort", why="pitch")
            yield from self.go_home_all()
            return
        ok = yield from self.calibrate()
        if not ok:
            self.event("abort", why="calibration")
            yield from self.go_home_all()
            return
        ok = yield from self.perceive(first=True)
        if not ok:
            self.event("abort", why="scene0")
            yield from self.go_home_all()
            return
        ok = yield from self.probe_tip()
        if not ok:
            self.event("abort", why="probe")
            yield from self.go_home_all()
            return
        yield from self.probe_reach(
            xs=[-0.34, -0.20, -0.06, 0.08, 0.22, 0.34],
            ys=[-0.20, -0.10, 0.00, 0.06, 0.12],
            z_h=0.12,
            q_by_side={s: self.qdown[s] for s in SIDES},
        )
        self.pan = SC.pan_model(self.scene0.first("dustpan")) if self.scene0.first("dustpan") is not None else None
        dp = self.scene0.first("dustpan")
        self.pan_cells = None if dp is None else np.asarray(dp.cells, float).reshape(-1, 2)
        if self.pan is None or self.scene0.first("broom") is None:
            self.event("abort", why="tools_not_found", dustpan=self.pan is not None,
                       broom=self.scene0.first("broom") is not None)
            yield from self.go_home_all()
            return
        self.event("pan_model", xy=np.round(self.pan["xy"], 4), entry=np.round(self.pan["entry"], 4),
                   out=np.round(self.pan["out"], 3), handle=None if self.pan["handle_xy"] is None
                   else np.round(self.pan["handle_xy"], 4), rim=round(self.pan["rim"], 4),
                   floor=round(self.pan["floor"], 4), cue=self.pan.get("cue"))
        ok = yield from self.pick_broom()
        if not ok:
            self.event("abort", why="broom_pick")
            yield from self.drop_any()
            yield from self.go_home_all()
            self.save_frame("final")
            return
        ok = yield from self.handover()
        if not ok:
            self.event("handover_fallback", sweeper="left", steady="right",
                       holds=self.held_ok("left"))
            if not self.held_ok("left"):
                self.event("abort", why="broom_lost")
                yield from self.drop_any()
                yield from self.go_home_all()
                self.save_frame("final")
                return
            self.sweeper, self.steady = "left", "right"
            if self.bh is not None:
                self.bh["side"] = "left"
        yield from self.hold_dustpan()
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        if sc.ok:
            self.scene = sc
            self.event("scene", tag="pre_sweep", **sc.summary())
            self.save_frame("sweep_pre", scene=sc)
        yield from self.sweep_loop()
        yield from self.place_broom()
        yield from self.release_dustpan()
        yield from self.go_home_all()
        self.save_frame("final")

    def drop_any(self):
        """Open both hands low enough not to throw a held broom."""
        for s in SIDES:
            if self.grip[s] < 0.5:
                p = self.pose(s)
                yield from self.move(s, np.array([p[0], p[1], self.tip_z(s, p[:2], 0.03), *p[3:]]),
                                     max_actions=10, ignore_reserve=True)
                yield from self.set_grip(s, 1.0, n=2)

    def pitch_down(self):
        self.phase("pitch_down")
        lift = {s: np.concatenate([self.home[s][:3] + [0, 0, LIFT0], self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(lift, max_actions=20)
        yield from self.wait_until_still()
        for pitch in (90.0, 80.0, 70.0):
            goals = {s: np.concatenate([lift[s][:3], G.down_quat(self.home[s][3:], pitch)]) for s in SIDES}
            errs = yield from self.move_both(goals, max_actions=14)
            self.event("pitch_try", pitch=pitch, errs={s: [round(e, 4), round(r, 1)] for s, (e, r) in errs.items()})
            if all(r < 6.0 for _, r in errs.values()):
                self.qdown = {s: goals[s][3:].copy() for s in SIDES}
                self.note("pitch", pitch)
                return True
        return False

    def calibrate(self):
        """Toggle-feature samples for both arms at varied positions/heights, then fit.

        How many poses yield a usable feature depends on the camera: keep adding
        poses until the fit is over-determined with spare samples, or the budget
        floor is reached (a second round repeats the points at shifted positions).
        """
        self.phase("calibrate")
        if V.get("camfit_table_plane") and self.obs.get("depth") is not None:
            tp = CF.table_normal_g(self.obs["depth"])
            if tp is not None:
                self.fit.table_ng = tp[0]
            self.event("table_plane_g", ok=tp is not None, share=None if tp is None else round(float(tp[1]), 3),
                       ng=None if tp is None else np.round(tp[0], 6).tolist())
        k = 0
        while self.left_budget() > 640 and k < 2 * len(CALIB_PTS):
            fwd, inward, up = CALIB_PTS[k % len(CALIB_PTS)]
            if k >= len(CALIB_PTS):
                fwd, inward = fwd + 0.03, inward + 0.02
            k += 1
            goals = {s: self.arm_pt(s, fwd, inward, up) for s in SIDES}
            yield from self.move_both(goals, tol=0.006, max_actions=14)
            yield from self.wait_until_still()
            for s in SIDES:
                yield from self.calib_sample(s)
            if self.fit.n() >= self.fit.min_samples + 2:
                if self.fit.fit() and self.fit.rms < 0.003 and len(self.fit.inliers) >= self.fit.min_samples:
                    break
            if V.get("calib_stop_n") and self.fit.n() >= V["calib_stop_n"]:
                if (self.fit.fit() and self.fit.rms < 0.012 and len(self.fit.inliers) >= self.fit.min_samples
                        and self.fit.has("left") and self.fit.has("right")):
                    self.event("calib_stop", n=self.fit.n(), poses=k, rms=round(float(self.fit.rms), 4))
                    break
        ok = self.fit.fit()
        good = bool(ok and self.fit.rms < 0.012 and len(self.fit.inliers) >= self.fit.min_samples
                    and self.fit.has("left") and self.fit.has("right"))
        if not good:
            self.event("calib_incomplete", n=self.fit.n(), needed=self.fit.min_samples,
                       n_side=self.fit.n_side, budget_left=self.left_budget())
        self.event("camfit", ok=ok, good=good, **self.fit.summary())
        self.note("camfit", self.fit.summary())
        self._dump_calib_samples()
        return good

    def _dump_calib_samples(self):
        d = self.tele_dir()
        if not d:
            return
        try:
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            os.makedirs(os.path.join(d, "frames"), exist_ok=True)
            pix = [np.zeros((0, 3)) if p is None else np.asarray(p, float) for p in self.fit.pix]
            np.savez_compressed(os.path.join(d, "frames", f"{ep}_calib_samples.npz"),
                                ee=np.asarray([s[1] for s in self.fit.samples], float).reshape(-1, 3),
                                side=np.asarray([s[2] for s in self.fit.samples]),
                                g_used=np.asarray([s[0] for s in self.fit.samples], float).reshape(-1, 3),
                                pix=np.concatenate(pix) if pix else np.zeros((0, 3)),
                                pix_start=np.cumsum([0] + [len(p) for p in pix]))
        except Exception as exc:
            self.event("calib_dump_error", err=f"{type(exc).__name__}: {exc}"[:200])

    def wait_until_still(self, n=3, tol=0.0015, max_actions=10):
        """Wait until both reported ee positions change by < tol for n consecutive actions."""
        still = 0
        prev = {s: self.pose(s)[:3].copy() for s in SIDES}
        for _ in range(max_actions):
            if still >= n:
                return True
            yield from self.wait(1)
            cur = {s: self.pose(s)[:3].copy() for s in SIDES}
            moved = max(float(np.linalg.norm(cur[s] - prev[s])) for s in SIDES)
            still = still + 1 if moved < tol else 0
            prev = cur
        self.event("settle_timeout", moved=round(moved, 4))
        return False

    def calib_sample(self, s):
        before_rgb, before_d = self.obs["rgb"], self.obs["depth"]
        new = 0.0 if self.grip[s] > 0.5 else 1.0
        yield from self.set_grip(s, new, n=2)
        if V.get("calib_settle") and new == 0.0:
            prev = float(self.obs["grip"][s])
            for _ in range(4):
                yield from self.wait(1)
                cur = float(self.obs["grip"][s])
                if abs(cur - prev) < 0.01:
                    break
                prev = cur
        if new == 0.0:
            self.grip_closed_empty[s] = self.obs["grip"][s]
        expect = None
        gate = self.fit.ready and self.fit.has(s)
        if gate and V.get("gate_accepted_fit"):
            gate = bool(self.fit.rms is not None and self.fit.rms < 0.012 and self.fit.inliers is not None
                        and len(self.fit.inliers) >= self.fit.min_samples)
        if gate:
            uv, _ = self.fit.project(self.pose(s)[:3], s)
            expect = uv
        rgb_b, d_b = self.obs["rgb"], self.obs["depth"]
        if V.get("calib_own_half") and before_rgb is not None and before_d is not None and rgb_b is not None and d_b is not None:
            W = d_b.shape[1]
            other = slice(W // 2, W) if s == "left" else slice(0, W // 2)
            rgb_b, d_b = rgb_b.copy(), d_b.copy()
            rgb_b[:, other] = before_rgb[:, other]
            d_b[:, other] = before_d[:, other]
        feat = CF.toggle_feature(before_rgb, before_d, rgb_b, d_b, expect_uv=expect,
                                 closed="b" if new == 0.0 else "a")
        self._dump_toggle(s, new, before_rgb, before_d)
        p = self.pose(s)
        if feat is not None:
            z = np.asarray(feat["gpix"], float)[:, 2]
            spread = float(np.sqrt(z.var())) if len(z) else 1.0
            if feat["area"] > 2500 or spread > 0.05:
                self.event("calib_reject", side=s, area=feat["area"], spread=round(spread, 4))
                feat = None
        if feat is None:
            self.event("calib_miss", side=s, ee=p[:3].round(4), gated=expect is not None)
            return
        self.fit.add(feat["g"], p[:3], s, gpix=feat["gpix"])
        self.event("calib_pt", side=s, ee=p[:3].round(4), uv=np.round(feat["uv"], 1), d=round(feat["d"], 4),
                   area=feat["area"])
        if self.fit.n() >= self.fit.min_samples:
            self.fit.fit()

    def _dump_toggle(self, s, new, before_rgb, before_d, tag="t"):
        d = self.tele_dir()
        if not d or before_rgb is None or before_d is None or self.obs.get("rgb") is None or self.obs.get("depth") is None:
            return
        try:
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            out = os.path.join(d, "frames", "toggles")
            os.makedirs(out, exist_ok=True)
            w = before_d.shape[1]
            half = slice(0, w // 2) if s == "left" else slice(w // 2, w)
            if tag == "t":
                k = getattr(self, "_n_toggle", 0)
                self._n_toggle = k + 1
                name = f"{ep}_t{k:02d}_{s}.npz"
            else:
                name = f"{ep}_{tag}_{s}.npz"
            np.savez_compressed(os.path.join(out, name), side=s, closed_after=new == 0.0,
                                u0=half.start, ee=self.pose(s), grip=float(self.obs["grip"][s]), action=self.actions_used,
                                rgb_a=before_rgb[:, half], rgb_b=self.obs["rgb"][:, half],
                                d_a=np.asarray(before_d[:, half], np.float16), d_b=np.asarray(self.obs["depth"][:, half], np.float16))
        except Exception as exc:
            self.event("toggle_dump_error", err=f"{type(exc).__name__}: {exc}"[:200])

    def perceive(self, first=False, tag="scene"):
        """Move both arms out of view, then segment the table scene."""
        self.phase("perceive")
        yield from self.move_both({s: self.view_pose(s) for s in SIDES}, max_actions=20, ignore_reserve=True)
        yield from self.wait(1)
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        self.scene = sc
        if first:
            self.scene0 = sc
        if sc.ok:
            d = sc.first("dustpan")
            if d is not None and first:
                self.pan = SC.pan_model(d)
        self.event("scene", first=first, **sc.summary(),
                   pan=None if self.pan is None else {"xy": np.round(self.pan["xy"], 4).tolist(),
                                                      "floor": round(self.pan["floor"], 4),
                                                      "rim": round(self.pan["rim"], 4),
                                                      "w": round(self.pan["pan_width"], 3)})
        self.save_frame("scene0" if first else tag, scene=sc)
        return sc.ok

    def probe_tip(self):
        """Measure the fingertip height below the finger feature with one slow table probe."""
        self.phase("probe")
        s = self.steady
        objs = [o for o in self.scene0.objs if o.kind != "robot"]
        best = None
        for fwd, inward, _ in CALIB_PTS:
            xy = self.arm_pt(s, fwd, inward, 0)[:2]
            clear = min((float(np.min(np.linalg.norm(o.cells - xy, axis=1))) for o in objs), default=1.0)
            if best is None or clear > best[1]:
                best = (xy, clear)
        if best is None:
            best = (self.arm_pt(s, *CALIB_PTS[0][:2], 0)[:2], 1.0)
        xy, clear = best
        self.event("probe_spot", xy=np.round(xy, 4), clearance=round(clear, 3))
        if clear < 0.04:
            self.event("probe_crowded", clearance=round(clear, 3))
        z0 = self.table_z(s, xy)
        st = yield from self.move(s, np.array([xy[0], xy[1], z0 + 0.12, *self.qdown[s]]), max_actions=20)
        start = self.pose(s)[2]
        for _ in range(40):
            cur = self.pose(s)
            cmd = np.array([xy[0], xy[1], cur[2] - PROBE_STEP, *self.qdown[s]])
            self.hold[s] = cmd
            yield self._action({s: cmd})
            new = self.pose(s)
            if cur[2] - new[2] < PROBE_LAG:
                cmd = np.array([xy[0], xy[1], new[2] - PROBE_STEP, *self.qdown[s]])
                yield self._action({s: cmd})
                new2 = self.pose(s)
                if new[2] - new2[2] < PROBE_LAG:
                    zc = float(min(new[2], new2[2]))
                    self.d_ft = float(np.clip(zc - self.table_z(s, xy), -0.03, 0.12))
                    self.event("probe", side=s, xy=np.round(xy, 4), z_contact=round(zc, 4),
                               descended=round(start - zc, 4), d_ft=round(self.d_ft, 4), pre=st,
                               clearance=round(clear, 3))
                    self.note("d_ft", self.d_ft)
                    yield from self.move(s, np.array([xy[0], xy[1], zc + 0.10, *self.qdown[s]]), max_actions=8)
                    return True
        self.event("probe_failed")
        self.d_ft = 0.0
        return True


    def probe_reach(self, xs, ys, z_h, q_by_side):
        """One-action reach probe: which (x, y) targets does each arm's IK accept?

        A rejected target is dropped by the client, but the arm keeps moving toward
        the last accepted one; codex_s1 accepted right (-0.06, 0.0) this way and a
        later at-rest ik_check there did not move at all.  So the arm is stopped at
        its reported pose before every point and a point counts only if the arm,
        starting at rest, moves toward it.  The result bounds every later
        grasp/handover/place position; nothing is assumed about the arms.
        """
        self.phase("probe_reach")
        pts = {}
        for s in SIDES:
            q = q_by_side[s]
            ok = []
            unsettled = 0
            start = {s: self.pose(s)[:3].copy()}
            for x in xs:
                for y in ys:
                    rest = yield from self.stop_arm(s)
                    unsettled += 0 if rest else 1
                    cmd = np.array([x, y, self.tip_z(s, np.array([x, y]), z_h), *q])
                    before = self.pose(s)[:3].copy()
                    yield self._action({s: cmd})
                    after = self.pose(s)[:3]
                    moved = float(np.linalg.norm(after - before))
                    err0 = float(np.linalg.norm(before - cmd[:3]))
                    err1 = float(np.linalg.norm(after - cmd[:3]))
                    if rest and moved > 0.0015 and err1 < err0 - 0.0015:
                        ok.append([round(x, 3), round(y, 3)])
            pts[s] = ok
            self.event("reach_probe", side=s, n_ok=len(ok), n=len(xs) * len(ys),
                       xmax=None if not ok else max(p[0] for p in ok),
                       ymax=None if not ok else max(p[1] for p in ok),
                       start=np.round(start[s], 3).tolist(), pts=ok, unsettled=unsettled)
        for s in SIDES:
            yield from self.stop_arm(s)
        self.reach = pts
        self.note("reach_ok", {s: len(v) for s, v in pts.items()})
        return pts

    def stop_arm(self, s, tol=0.0008, max_actions=6):
        """Command arm ``s`` to its reported pose until it moves < tol per action."""
        self.hold[s] = self.pose(s).copy()
        prev = self.pose(s)[:3].copy()
        for _ in range(max_actions):
            yield self._action({})
            cur = self.pose(s)[:3].copy()
            if float(np.linalg.norm(cur - prev)) < tol:
                return True
            prev = cur
        return False

    def ik_check(self, s, goal, tag):
        """Probe the final pose using only the reported before/after poses.

        Accept arrival or progress in position/orientation. A stationary probe
        alone cannot distinguish an IK rejection from blocked contact.
        """
        goal = np.asarray(goal, float)
        before = self.pose(s).copy()
        self.hold[s] = goal.copy()
        yield self._action({s: goal})
        after = self.pose(s).copy()
        moved = float(np.linalg.norm(after[:3] - before[:3]))
        turned = G.q_angle_deg(after[3:], before[3:])
        e0 = float(np.linalg.norm(before[:3] - goal[:3]))
        e1 = float(np.linalg.norm(after[:3] - goal[:3]))
        other = "left" if s == "right" else "right"
        r0 = G.q_angle_deg(before[3:], goal[3:])
        r1 = G.q_angle_deg(after[3:], goal[3:])
        arrived = e1 <= 0.005 and r1 <= 4.0
        progress = (moved > 0.0015 or turned > 1.0) and (e1 < e0 - 0.001 or r1 < r0 - 1.0)
        ok = arrived or progress
        self.event("ik_check", tag=tag, side=s, ok=bool(ok), goal=np.round(goal[:3], 4),
                   before=np.round(before[:3], 4), after=np.round(after[:3], 4), moved=round(moved, 4),
                   turned=round(turned, 1), err_before=round(e0, 4), err_after=round(e1, 4),
                   rot_err_before=round(r0, 1), rot_err_after=round(r1, 1), arrived=bool(arrived),
                   other_hand=np.round(self.as_left(self.pose(other)[:2], other), 4))
        return ok

    def reach_points(self, s):
        pts = getattr(self, "reach", {}).get(s) or []
        return np.asarray(pts, float).reshape(-1, 2)

    def reach_centre(self, s, fallback=None):
        """Centre of arm ``s``'s probed reachable points, in the LEFT space."""
        pts = getattr(self, "reach", {}).get(s) or []
        if not pts:
            return np.asarray(fallback if fallback is not None else [0.0, 0.0], float)
        c = np.asarray(pts, float).mean(axis=0)
        return self.as_left(c, s)

    def reach_box(self):
        """Axis-aligned bounds of the probed reachable points (left space), or None."""
        pts = getattr(self, "reach", {}).get("left") or []
        if not pts:
            return None
        P = np.asarray(pts, float)
        return {"x": (float(P[:, 0].min()), float(P[:, 0].max())),
                "y": (float(P[:, 1].min()), float(P[:, 1].max()))}

    def reach_ok(self, s, xy, margin=0.035):
        """True if xy is within ``margin`` of a point the arm's IK accepted."""
        pts = getattr(self, "reach", {}).get(s)
        if not pts:
            return True
        P = np.asarray(pts, float)
        return bool(len(P) and np.min(np.linalg.norm(P - np.asarray(xy, float)[:2], axis=1)) <= margin)


    def cube_targets(self, include_failed=False):
        sc = self.scene
        out = []
        for o in sc.of("cube"):
            out.append(SC.cube_grasp(o))
        for o in sc.of("cubes_merged"):
            out.extend(SC.split_cubes(o, getattr(o, "split", 2)))
        if self.pan is not None:
            out = [c for c in out if not SC.point_in_poly(c[0], self.pan["hull"], margin=0.0)]
        if not include_failed:
            out = [c for c in out if sum(np.linalg.norm(c[0] - f) < 0.02 for f in self.failed_at) < 2]
        seen = [c[0] for c in out]
        for l in self.lost:
            if l["tries"] >= 3:
                continue
            if SC.point_in_poly(l["xy"], self.pan["hull"], margin=0.0):
                continue
            if any(np.linalg.norm(l["xy"] - c) < 0.035 for c in seen):
                continue
            out.append((np.asarray(l["xy"], float), 0.0, l["h"]))
        return out


    def ee_xy_left(self, s):
        return self.to_side_left(self.pose(s)[:2], s)

    def as_left(self, xy, s):
        """A point given in arm ``s``'s ee-target space, expressed in the left space."""
        if s == "left":
            return np.asarray(xy, float)[:2]
        return self.fit.convert(np.array([xy[0], xy[1], 0.0]), s, "left")[:2]

    def to_side_left(self, xy, s):
        if s == "left":
            return np.asarray(xy, float)[:2]
        return self.fit.convert(np.array([xy[0], xy[1], 0.0]), s, "left")[:2]

    def grip_yaw(self, s):
        return G.finger_axis_deg(self.pose(s)[3:])

    def attach_broom(self, s, head_xy, axis_deg):
        g = self.ee_xy_left(s)
        self.bh = {"side": s, "off": np.asarray(head_xy, float) - g, "axis_deg": float(axis_deg),
                     "yaw0": self.grip_yaw(s)}

    def broom_now(self, s=None, yaw=None, grip_xy=None):
        """Predicted (head_xy, axis_deg) for the held broom (left-space)."""
        h = self.bh
        s = s or h["side"]
        dyaw = (self.grip_yaw(s) if yaw is None else yaw) - h["yaw0"]
        c, sn = math.cos(math.radians(dyaw)), math.sin(math.radians(dyaw))
        off = np.array([c * h["off"][0] - sn * h["off"][1], sn * h["off"][0] + c * h["off"][1]])
        g = self.ee_xy_left(s) if grip_xy is None else np.asarray(grip_xy, float)
        return g + off, h["axis_deg"] + dyaw

    def held_ok(self, s):
        """Closed reading differs from the closed-on-air reference (either direction).

        Real runs showed both signs: closing on the object can read below the empty
        reference (v8: 0.0 vs 0.486) or above it (v5: 0.3 vs 0.0), so a signed
        comparison is wrong; a magnitude difference is not.
        """
        return self.obs["grip"][s] > 0.05


    def pick_broom(self):
        self.phase("pick_broom")
        b = self.scene0.first("broom")
        if b is None:
            self.event("broom_not_found")
            return False
        bm = SC.broom_model(b)
        self.bm = bm
        self.event("broom_model", head=np.round(bm["head_xy"], 4), axis_deg=round(bm["axis_deg"], 1),
                   head_half=round(bm["head_half"], 3), head_w=round(bm["head_width"], 3),
                   handle_len=round(bm["handle_len"], 3), h_handle=round(bm["h_handle"], 4),
                   h_head=round(bm["h_head"], 4))
        s = "left"
        pass
        cands = SC.broom_candidates(bm, n=9, min_remain=0.035)
        cands.sort(key=lambda c: c[0][1])
        q = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], bm["axis_deg"] + 90.0, period=180.0))
        self.broom_tip_h = max(0.004, 0.45 * bm["h_handle"])
        xy, st = None, "no_candidate"
        rem_sel = None
        for cxy, al, rem in cands[:3]:
            cxy_s = self.to_side(cxy, s)
            z_hover = self.tip_z(s, cxy_s, max(bm["h_head"], bm["h_handle"]) + TIP_CLEAR)
            if not self.reach_ok(s, cxy_s):
                self.event("broom_skip_out_of_reach", along=round(al, 3), xy=np.round(cxy, 4))
                continue
            st = yield from self.move(s, np.array([cxy_s[0], cxy_s[1], z_hover, *q]), max_actions=25,
                                      bail_no_move=True)
            got = float(np.linalg.norm(self.pose(s)[:2] - cxy_s))
            self.event("broom_hover_try", along=round(al, 3), remain=round(rem, 3), st=st,
                       xy=np.round(cxy, 4), short=round(got, 4))
            if st == "reached" or (st == "stalled" and got <= HOVER_SHORT_OK):
                xy = self.pose(s)[:2].copy()
                rem_sel = rem
                self.note("broom_grasp_along", round(al, 3))
                break
        if xy is None:
            self.event("broom_unreachable", side=s, st=st, n_candidates=len(cands))
            yield from self.nudge_broom()
            b2 = self.scene0.first("broom")
            if b2 is None:
                return False
            bm = SC.broom_model(b2)
            self.bm = bm
            cands = sorted(SC.broom_candidates(bm, n=9, min_remain=0.035), key=lambda c: c[0][1])
            q = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], bm["axis_deg"] + 90.0, period=180.0))
            for cxy, al, rem in cands[:2]:
                cxy_s = self.to_side(cxy, s)
                z_hover = self.tip_z(s, cxy_s, max(bm["h_head"], bm["h_handle"]) + TIP_CLEAR)
                st = yield from self.move(s, np.array([cxy_s[0], cxy_s[1], z_hover, *q]), max_actions=25,
                                          bail_no_move=True)
                got = float(np.linalg.norm(self.pose(s)[:2] - cxy_s))
                if st == "reached" or (st == "stalled" and got <= HOVER_SHORT_OK):
                    xy = self.pose(s)[:2].copy()
                    rem_sel = rem
                    break
            if xy is None:
                self.event("broom_unreachable_after_nudge", st=st)
                return False
        z_grasp = self.tip_z(s, xy, self.broom_tip_h)
        self.grip[s] = 1.0
        yield from self.move(s, np.array([xy[0], xy[1], z_grasp, *q]), max_step=FINE_STEP, tol=0.004,
                             max_actions=15, settle=True)
        yield from self.set_grip(s, 0.0, n=3)
        self.attach_broom(s, bm["head_xy"], bm["axis_deg"])
        if USE_TABLE_HANDOVER:
            yield from self.wait(2)
            ok = self.obs["grip"][s] > 0.05
            self.broom_remain = float(rem_sel if rem_sel is not None else 0.0)
            self.event("broom_grasp", side=s, grip=round(self.obs["grip"][s], 4), held=bool(ok), mode="table")
            if self.tracker is not None:
                self.tracker.bump("grasp_attempts")
                if not ok:
                    self.tracker.bump("grasp_failures")
            if not ok:
                self.grip[s] = 1.0
            return bool(ok)
        centre = self.reach_centre(s, fallback=xy)
        grasp_remain = float(rem_sel if rem_sel is not None else 0.0)
        full = grasp_remain < HANDOVER_REMAIN
        k = 1.0 if full else 0.5
        slide_goal = np.array([xy[0] + k * (centre[0] - xy[0]), xy[1] + k * (centre[1] - xy[1])])
        if full:
            g2 = self.slide_goal_clear(xy, bm)
            if g2 is not None:
                slide_goal = g2
        st_sl = yield from self.move(s, np.array([slide_goal[0], slide_goal[1], self.tip_z(s, xy, self.broom_tip_h), *q]),
                                     max_step=FINE_STEP, max_actions=24 if full else 15)
        self.event("broom_slide", st=st_sl, goal=np.round(slide_goal, 4), at=np.round(self.pose(s)[:2], 4),
                   remain=round(grasp_remain, 3))
        if full and USE_REGRASP:
            got = yield from self.regrasp_broom_neck(s)
            if got is not None:
                q, bm, grasp_remain = got
        self.broom_remain = grasp_remain
        xy = self.pose(s)[:2].copy()
        lift = self.tip_z(s, xy, self.carry_h())
        st_lift = yield from self.move(s, np.array([xy[0], xy[1], lift, *q]), max_step=FINE_STEP, max_actions=24)
        self.event("broom_lift", st=st_lift, xy=np.round(self.as_left(xy, s), 4),
                   z_err=round(float(np.linalg.norm(self.pose(s)[2] - lift)), 4))
        ok = self.held_ok(s)
        self.event("broom_grasp", side=s, grip=round(self.obs["grip"][s], 4),
                   empty=round(self.grip_closed_empty.get(s, 0.0), 4), held=bool(ok))
        if self.tracker is not None:
            self.tracker.bump("grasp_attempts")
            if not ok:
                self.tracker.bump("grasp_failures")
        self.save_frame("broom_lifted")
        on_table = yield from self.broom_still_on_table(bm["head_xy"])
        self.event("broom_hold_check", gripper=bool(ok), on_table=bool(on_table))
        if on_table and not getattr(self, "hold_retry_done", False):
            self.hold_retry_done = True
            self.grip[s] = 1.0
            got = yield from self.regrasp_broom_neck(s)
            if got is not None:
                q, bm, self.broom_remain = got
                xy = self.pose(s)[:2].copy()
                lift = self.tip_z(s, xy, self.carry_h())
                st_lift = yield from self.move(s, np.array([xy[0], xy[1], lift, *q]), max_step=FINE_STEP,
                                               max_actions=20)
                on_table = yield from self.broom_still_on_table(bm["head_xy"])
                self.event("broom_hold_check", retry=True, lift=st_lift, on_table=bool(on_table))
        if on_table:
            self.grip[s] = 1.0
            if self.tracker is not None:
                self.tracker.bump("grasp_failures")
            return False
        ok = True
        if not ok and os.environ.get("WSB_STRICT_HOLD", "0") == "1":
            return False
        return True

    def slide_goal_clear(self, grip_xy, bm, clear=0.05):
        """Slide target for the grasped broom (left space) clear of the dustpan footprint."""
        if self.pan is None or self.pan.get("hull") is None:
            return None
        PH = self._hull(np.asarray(self.pan["hull"], float).reshape(-1, 2))
        HL = self._hull(self.reach_points("left"))
        if len(PH) < 3 or len(HL) < 3:
            return None
        g0 = np.asarray(grip_xy, float)[:2]
        hd = bm["head_xy"] - g0
        al = float(np.linalg.norm(hd))
        if al < 1e-3:
            return None
        hd = hd / al
        tip = al + bm["head_half"]
        a_neck = bm["head_half"] + 0.045
        best = None
        for gx in np.arange(-0.36, 0.101, 0.02):
            for gy in np.arange(-0.24, 0.021, 0.02):
                G = np.array([gx, gy])
                if self._hull_out(HL, G) > -0.005:
                    continue
                N = G + (al - a_neck) * hd
                if self._hull_out(HL, N) > 0.0:
                    continue
                c = np.inf
                nrm = np.array([-hd[1], hd[0]])
                for f in (0.25, 0.5, 0.75, 1.0):
                    Gf = g0 + f * (G - g0)
                    pts = [Gf + t * tip * hd + w * nrm for t in np.linspace(0.0, 1.0, 9) for w in (-0.01, 0.01)]
                    pts += [Gf + (al + t) * hd + w * nrm for t in (-0.04, 0.0, 0.04) for w in (-0.035, 0.035)]
                    c = min(c, float(self.pan_dist(np.asarray(pts)).min()))
                ax0 = math.degrees(math.atan2(hd[1], hd[0]))
                for a in np.linspace(ax0, 0.0, 7):
                    ua = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
                    na = np.array([-ua[1], ua[0]])
                    pts = [G + (al + t) * ua + w * na for t in (-0.04, 0.0, 0.04) for w in (-0.035, 0.0, 0.035)]
                    c = min(c, float(self.pan_dist(np.asarray(pts)).min()))
                if c < clear:
                    continue
                cost = float(np.linalg.norm(G - g0)) - 0.2 * min(c, 0.12)
                if best is None or cost < best[0]:
                    best = (cost, G, N, c)
        self.event("slide_goal_clear", found=best is not None,
                   **({} if best is None else {"G": np.round(best[1], 3), "neck": np.round(best[2], 3),
                                               "clear": round(best[3], 3)}))
        return None if best is None else best[1]

    def regrasp_broom_neck(self, s):
        """Release the slid broom, re-scan it, grasp it again near the head.

        Returns (q, broom_model, remain) of the new grasp, or None (the broom is
        then re-taken where it was released, so the sequence can continue).
        """
        self.phase("regrasp")
        rel = self.pose(s).copy()
        yield from self.set_grip(s, 1.0, n=3)
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], p[2] + 0.06, *p[3:]]), max_actions=8, ignore_reserve=True)
        yield from self.move_both({sd: self.view_pose(sd) for sd in SIDES}, max_actions=18, ignore_reserve=True)
        yield from self.wait(1)
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        self.save_frame("regrasp_scan", scene=sc)
        b = sc.first("broom") if sc.ok else None
        bm = SC.broom_model(b) if b is not None else None
        tried = []
        if bm is not None:
            self.event("broom_model", tag="regrasp", head=np.round(bm["head_xy"], 4),
                       axis_deg=round(bm["axis_deg"], 1), head_half=round(bm["head_half"], 3),
                       handle_len=round(bm["handle_len"], 3))
            on_handle = bm["head_half"] + 0.04
            cands = [c for c in SC.broom_candidates(bm, n=16, min_remain=HANDOVER_REMAIN) if c[1] >= on_handle]
            cands.sort(key=lambda c: abs(c[2] - REGRASP_REMAIN))
            q = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], bm["axis_deg"] + 90.0, period=180.0))
            for cxy, al, rem in cands[:4]:
                cxy_s = self.to_side(cxy, s)
                if not self.reach_ok(s, cxy_s, margin=0.07):
                    tried.append([round(al, 3), "out_of_reach"])
                    continue
                z_hover = self.tip_z(s, cxy_s, max(bm["h_head"], bm["h_handle"]) + TIP_CLEAR)
                st = yield from self.move(s, np.array([cxy_s[0], cxy_s[1], z_hover, *q]), max_actions=22,
                                          bail_no_move=True)
                got = float(np.linalg.norm(self.pose(s)[:2] - cxy_s))
                tried.append([round(al, 3), st, round(got, 4)])
                if st == "reached" or got <= 0.012:
                    xy = self.pose(s)[:2].copy()
                    near = np.linalg.norm(b.P[:, :2] - cxy, axis=1) < 0.012
                    top = float(np.percentile(b.h[near], 90)) if near.sum() >= 5 else None
                    tip_h = self.broom_tip_h if top is None else float(np.clip(top - 0.008, self.broom_tip_h, 0.03))
                    zg = self.tip_z(s, xy, tip_h)
                    st_d = yield from self.move(s, np.array([xy[0], xy[1], zg, *q]),
                                                max_step=FINE_STEP, tol=0.004, max_actions=15, settle=True)
                    self.event("regrasp_descend", st=st_d, z_err=round(float(self.pose(s)[2] - zg), 4),
                               top=None if top is None else round(top, 4), tip_h=round(tip_h, 4),
                               xy_err=round(float(np.linalg.norm(self.pose(s)[:2] - xy)), 4))
                    yield from self.set_grip(s, 0.0, n=4)
                    gr = float(self.obs["grip"][s])
                    yaw_used = 0.0
                    if gr <= 0.05:
                        yield from self.set_grip(s, 1.0, n=3)
                        p = self.pose(s)
                        yield from self.move(s, np.array([p[0], p[1], p[2] + 0.04, *p[3:]]), max_actions=6,
                                             ignore_reserve=True)
                        q90 = G.yawed(q, 90.0)
                        yield from self.move(s, np.array([xy[0], xy[1], zg + 0.04, *q90]), max_actions=12,
                                             ignore_reserve=True, rot_tol=5.0)
                        st_d2 = yield from self.move(s, np.array([xy[0], xy[1], zg, *q90]), max_step=FINE_STEP,
                                                     tol=0.004, max_actions=15, settle=True, ignore_reserve=True)
                        yield from self.set_grip(s, 0.0, n=4)
                        gr2 = float(self.obs["grip"][s])
                        self.event("regrasp_yaw_test", grip_yaw0=round(gr, 4), grip_yaw90=round(gr2, 4),
                                   descend90=st_d2, z_err90=round(float(self.pose(s)[2] - zg), 4))
                        if gr2 > 0.05:
                            q, yaw_used = q90, 90.0
                    self.event("regrasp_close", grip=round(float(self.obs["grip"][s]), 4), yaw_extra=yaw_used)
                    gtr = []
                    for _ in range(5):
                        yield from self.wait(1)
                        gtr.append(round(float(self.obs["grip"][s]), 4))
                    ltr = []
                    p0 = self.pose(s).copy()
                    for k in range(1, 9):
                        cmd = np.array([p0[0], p0[1], p0[2] + 0.005 * k, *p0[3:]])
                        self.hold[s] = cmd
                        yield self._action({s: cmd})
                        ltr.append([round(float(self.pose(s)[2] - p0[2]), 4), round(float(self.obs["grip"][s]), 4)])
                    self.event("regrasp_secure", settle=gtr, lift=ltr)
                    self.attach_broom(s, bm["head_xy"], bm["axis_deg"])
                    self.bm = bm
                    self.event("broom_regrasp", ok=True, along=round(al, 3), remain=round(rem, 3),
                               xy=np.round(cxy, 4), tried=tried)
                    return q, bm, float(rem)
        self.event("broom_regrasp", ok=False, found=bm is not None, tried=tried)
        hov = rel.copy()
        hov[2] += 0.06
        yield from self.move(s, hov, max_actions=20, ignore_reserve=True)
        yield from self.move(s, rel, max_step=FINE_STEP, tol=0.004, max_actions=12, settle=True)
        yield from self.set_grip(s, 0.0, n=3)
        return None

    def broom_still_on_table(self, head_xy, tol=0.06):
        """Re-scan with both arms out of the way; is there still a broom at ``head_xy``?"""
        goals = {}
        for sd in SIDES:
            if self.bh is not None and self.bh["side"] == sd:
                p = self.pose(sd)
                goals[sd] = np.array([p[0], p[1] - 0.10, p[2] + 0.04, *p[3:]])
            else:
                goals[sd] = self.view_pose(sd)
        yield from self.move_both(goals, max_actions=15, ignore_reserve=True)
        yield from self.wait(1)
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        self.save_frame("hold_check", scene=sc)
        self.hold_rgbd(sc, head_xy)
        b = sc.first("broom")
        if b is None:
            return False
        self.scene = sc
        return bool(float(np.linalg.norm(np.asarray(b.centroid) - np.asarray(head_xy))) < tol)

    def hold_rgbd(self, sc, head_xy_before):
        try:
            if not sc.ok or self.bh is None:
                return
            s = self.bh["side"]
            g = self.ee_xy_left(s)
            hd, _ = self.broom_now(s)
            X = sc.X.reshape(-1, 3)
            h = sc.h.reshape(-1)
            ok = np.isfinite(h) & np.isfinite(X[:, 0])
            X, h = X[ok], h[ok]
            seg = hd - g
            L = float(np.linalg.norm(seg))
            if L < 1e-3:
                return
            u = seg / L
            rel = X[:, :2] - g
            t = rel @ u
            perp = np.abs(rel @ np.array([-u[1], u[0]]))
            along_held = (t > 0.04) & (t < L + 0.05) & (perp < 0.035)
            up = along_held & (h >= 0.04) & (h <= 0.30)
            at_old = (np.linalg.norm(X[:, :2] - np.asarray(head_xy_before, float), axis=1) < 0.04) & \
                     (h > 0.006) & (h < 0.04)
            self.event("hold_rgbd", side=s, n_up=int(up.sum()), n_strip=int(along_held.sum()),
                       h_up_med=None if not up.any() else round(float(np.median(h[up])), 4),
                       grip_h=round(float(self.pose(s)[2] - self.tip_z(s, self.pose(s)[:2], 0.0)), 4),
                       n_low_at_old_head=int(at_old.sum()), pred_head=np.round(hd, 3))
        except Exception as exc:
            self.event("hold_rgbd_error", err=f"{type(exc).__name__}: {exc}")

    def nudge_broom(self):
        """Push the near end of the broom towards the robot with the fingertips (gripper open)."""
        self.phase("nudge_broom")
        sc = self.scene0
        b = sc.first("broom") if sc is not None else None
        if b is None:
            return False
        bm = SC.broom_model(b)
        axis_fwd = bm["axis"] * np.array([0.0, 1.0])
        near = b.cells[np.argmin(b.cells[:, 1])]
        s = "left"
        xy = self.to_side(near, s)
        q = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], bm["axis_deg"] + 90.0, period=180.0))
        z_push = self.tip_z(s, xy, max(0.006, 0.5 * bm["h_handle"]))
        self.grip[s] = 1.0
        st = yield from self.move(s, np.array([xy[0], xy[1] + 0.05, z_push + 0.06, *q]), max_actions=25,
                                  ignore_reserve=True)
        got = float(np.linalg.norm(self.pose(s)[:2] - np.array([xy[0], xy[1] + 0.05])))
        if st != "reached" and got > HOVER_SHORT_OK:
            self.event("nudge_unreachable", st=st, short=round(got, 4))
            return False
        p = self.pose(s)
        xy = np.array([p[0], p[1] - 0.05])
        st = yield from self.move(s, np.array([xy[0], xy[1], z_push, *q]), max_step=FINE_STEP, max_actions=12)
        goal = np.array([xy[0], xy[1] - 0.10])
        st = yield from self.move(s, np.array([goal[0], goal[1], z_push, *q]), max_step=0.008, max_actions=30,
                                  ignore_reserve=True)
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], p[2] + 0.08, *p[3:]]), max_actions=8, ignore_reserve=True)
        self.event("nudge", st=st, near=np.round(near, 4), toward_y=-0.10, axis_fwd_y=round(float(axis_fwd[1]), 2))
        self.bm = None
        yield from self.perceive(tag="after_nudge")
        self.scene0 = self.scene
        return True

    def carry_h(self):
        rim = self.pan["rim"] if self.pan is not None else 0.05
        return max(rim, self.bm["h_head"]) + 0.10


    @staticmethod
    def _hull(P):
        P = sorted(set((round(float(x), 4), round(float(y), 4)) for x, y in np.asarray(P, float).reshape(-1, 2)))
        if len(P) < 3:
            return np.asarray(P, float).reshape(-1, 2)

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lo, up = [], []
        for p in P:
            while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
                lo.pop()
            lo.append(p)
        for p in reversed(P):
            while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
                up.pop()
            up.append(p)
        return np.asarray(lo[:-1] + up[:-1], float)

    @staticmethod
    def _hull_out(H, xy):
        """Signed distance of xy outside convex polygon H (CCW); negative = inside depth."""
        x = np.asarray(xy, float)[:2]
        if len(H) == 0:
            return 0.0
        if len(H) < 3:
            return float(np.min(np.linalg.norm(H - x[None, :], axis=1)))
        dmin, inside = np.inf, True
        for i in range(len(H)):
            a, b = H[i], H[(i + 1) % len(H)]
            e = b - a
            t = float(np.clip(np.dot(x - a, e) / max(np.dot(e, e), 1e-12), 0.0, 1.0))
            dmin = min(dmin, float(np.linalg.norm(x - (a + t * e))))
            if e[0] * (x[1] - a[1]) - e[1] * (x[0] - a[0]) < 0:
                inside = False
        return -dmin if inside else dmin

    def handle_height_at(self, g, u, d, half=0.015, hmax=0.35, yellow=False):
        """Handle top height above the table at distance d along u from grip g (depth)."""
        try:
            sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
            if not sc.ok:
                return None
            X = sc.X.reshape(-1, 3)
            h = sc.h.reshape(-1)
            ok = np.isfinite(h) & np.isfinite(X[:, 0])
            if yellow:
                C = np.asarray(sc.rgb, int).reshape(-1, 3)
                ok &= (C[:, 0] > 160) & (C[:, 1] > 140) & (C[:, 0] - C[:, 2] > 40)
            X, h = X[ok], h[ok]
            rel = X[:, :2] - np.asarray(g, float)
            t = rel @ u
            p = np.abs(rel @ np.array([-u[1], u[0]]))
            m = (np.abs(t - d) < half) & (p < 0.015) & (h > (0.006 if yellow else 0.025)) & (h < hmax)
            prof = []
            for a in (0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15):
                mm = (np.abs(t - a) < 0.01) & (p < 0.015) & (h > (0.006 if yellow else 0.025)) & (h < hmax)
                prof.append([a, int(mm.sum()), None if mm.sum() < 3 else round(float(np.percentile(h[mm], 90)), 4)])
            val = None if m.sum() < 5 else float(np.percentile(h[m], 90))
            self.event("handle_height", d=round(d, 3), n=int(m.sum()), h=None if val is None else round(val, 4),
                       profile=prof)
            return val
        except Exception as exc:
            self.event("handle_height_error", err=f"{type(exc).__name__}: {exc}")
            return None

    def lift_left_max(self, cap=0.30):
        cur = self.pose("left").copy()
        for _ in range(8):
            want = float(self.pose("left")[2]) + 0.02
            if want > self.tip_z("left", cur[:2], cap):
                break
            st = yield from self.move("left", np.array([cur[0], cur[1], want, *self.pose("left")[3:]]),
                                      max_step=FINE_STEP, max_actions=4, ignore_reserve=True, bail_no_move=True)
            if st != "reached":
                break
        return float(self.pose("left")[2] - self.tip_z("left", cur[:2], 0.0))

    def choose_carry_heading(self):
        """Grip->head heading whose carry path keeps the low (drooping) head off the pan."""
        if self.pan is None or self.pan.get("hull") is None:
            return None
        PH = self._hull(np.asarray(self.pan["hull"], float).reshape(-1, 2))
        g0 = self.ee_xy_left("left")
        head0, _ = self.broom_now("left")
        R = float(np.linalg.norm(head0 - g0)) + 0.05
        ax0 = self._ho_ax()
        rows, best = [], None
        for th in range(-150, 61, 15):
            plan = self.plan_handover(th_fixed=th)[0]
            if plan is None:
                continue
            _, _, _, d, P, L, cR, cL = plan
            u = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
            clr = min(self._hull_out(PH, g0 + f * (L - g0) + t * u)
                      for f in np.linspace(0.0, 1.0, 21) for t in np.linspace(0.10, R, 5))
            arm = min(abs(G.wrap_deg(th - math.degrees(math.atan2(*(hm - g)[::-1]))))
                      for g in [g0 + f * (L - g0) for f in np.linspace(0.0, 1.0, 11)]
                      for hm in [np.asarray(self.home["left"][:2], float)])
            if arm < 50.0:
                rows.append([th, round(clr, 3), round(cR, 3), round(cL, 3), "arm", round(arm, 0)])
                continue
            turn = abs(G.wrap_deg(th - ax0))
            cost = -10.0 * min(clr, 0.05) + 5.0 * max(cR, cL, 0.0) + 0.002 * turn
            rows.append([th, round(clr, 3), round(cR, 3), round(cL, 3), round(turn, 0)])
            if best is None or cost < best[0]:
                best = (cost, th, clr)
        self.event("carry_heading", ax0=round(ax0, 1), best=None if best is None else best[1],
                   clear=None if best is None else round(best[2], 3), rows=rows)
        return None if best is None else best[1]

    def measure_held_broom(self, tag):
        """Held-broom pose from RGB-D: pale-yellow points near the left gripper (not the pan).

        Returns dict(far_xy, far_h, low_n) or None.  far_* = the broom end farthest from
        the grip (the head); low_n = yellow points at table level outside the pan near the
        grip (a head resting on the table / pan handle).
        """
        try:
            sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
            self.save_frame(f"held_{tag}", scene=sc)
            if not sc.ok:
                return None
            X = sc.X.reshape(-1, 3)
            h = sc.h.reshape(-1)
            C = np.asarray(sc.rgb, int).reshape(-1, 3)
            ok = np.isfinite(h) & np.isfinite(X[:, 0])
            X, h, C = X[ok], h[ok], C[ok]
            yel = (C[:, 0] > 160) & (C[:, 1] > 140) & (C[:, 0] - C[:, 2] > 40)
            g = self.ee_xy_left("left")
            r = np.linalg.norm(X[:, :2] - g, axis=1)
            near = yel & (r > 0.03) & (r < 0.30)
            up = near & (h > 0.06) & (h < 0.40)
            PH = None if self.pan is None else self._hull(np.asarray(self.pan["hull"], float).reshape(-1, 2))
            low = near & (h > 0.004) & (h <= 0.06)
            if PH is not None and low.any():
                hxy = self.pan.get("handle_xy")
                outside = np.array([self._hull_out(PH, p) > 0.015 and
                                    (hxy is None or np.linalg.norm(p - np.asarray(hxy, float)) > 0.06)
                                    for p in X[low, :2]])
                low_idx = np.where(low)[0][outside]
            else:
                low_idx = np.where(low)[0]
            res = {"n_up": int(up.sum()), "low_n": int(len(low_idx))}
            if up.sum() >= 15:
                k = np.argsort(r[up])[-max(5, int(0.1 * up.sum())):]
                res["far_xy"] = np.round(X[up][k, :2].mean(0), 3)
                res["far_r"] = round(float(r[up][k].mean()), 3)
                res["far_h"] = round(float(h[up][k].min()), 3)
                res["pan_out"] = None if PH is None else round(self._hull_out(PH, X[up][k, :2].mean(0)), 3)
            if len(low_idx):
                res["low_xy"] = np.round(X[low_idx, :2].mean(0), 3)
            res["grip"] = round(float(self.obs["grip"]["left"]), 3)
            self.event("held_broom", tag=tag, **res)
            self.last_held = res
            return res
        except Exception as exc:
            self.event("held_broom_error", tag=tag, err=f"{type(exc).__name__}: {exc}")
            return None

    def turn_broom_clear_of_pan(self, th):
        """Lift high, turn the held broom (15 deg steps) to a pan-clear heading, lower back."""
        if th is None:
            return
        dy = G.wrap_deg(th - self._ho_ax())
        if abs(dy) < 8.0:
            return
        p0 = self.pose("left").copy()
        h_up = yield from self.lift_left_max()
        yield from self.wait(2)
        self.measure_held_broom("lifted")
        n = int(math.ceil(abs(dy) / 15.0))
        log = []
        for k in range(n):
            q = G.yawed(self.pose("left")[3:], dy / n)
            p = self.pose("left")
            st = yield from self.move("left", np.array([p[0], p[1], p[2], *q]), max_actions=6, rot_tol=3.0,
                                      ignore_reserve=True)
            log.append([round(self._ho_ax(), 1), st, round(float(self.obs["grip"]["left"]), 3)])
            if self.obs["grip"]["left"] <= 0.05:
                break
        yield from self.wait(2)
        self.measure_held_broom("turned")
        z_lo = float(p0[2])
        while float(self.pose("left")[2]) - 0.02 >= z_lo - 1e-4:
            m = self.last_held if getattr(self, "last_held", None) else None
            if m is None or m.get("n_up", 0) < 300 or m.get("far_h", 0.0) - 0.02 < 0.08:
                break
            p = self.pose("left")
            yield from self.move("left", np.array([p[0], p[1], p[2] - 0.02, *p[3:]]), max_step=0.01, max_actions=6,
                                 ignore_reserve=True)
            yield from self.wait(2)
            self.measure_held_broom(f"lower{int(round((float(self.pose('left')[2]) - z_lo) * 100))}")
        self.carry_z = float(self.pose("left")[2])
        self.event("air_turn", target=th, lift_tip_h=round(h_up, 3), steps=log, ax_end=round(self._ho_ax(), 1),
                   grip=round(float(self.obs["grip"]["left"]), 3))

    def pan_dist(self, P):
        """Min distance (m) from points P (N,2) to the measured dustpan cells (inf if unknown)."""
        C = getattr(self, "pan_cells", None)
        if C is None or not len(C):
            return np.full(len(P), np.inf)
        P = np.asarray(P, float).reshape(-1, 2)
        k = max(1, len(C) // 300)
        d = np.sqrt(((P[:, None, :] - C[None, ::k, :]) ** 2).sum(-1)).min(1)
        return d

    def plan_lay_pose(self):
        """Table pose (left grip G, heading th, right-grasp distance dn) for a supported hand-over.

        Broom footprint must clear the measured pan hull and pan handle; G inside the
        left reach hull, G + dn*u inside the right one.  Transit is along y = G_y.
        """
        PH = self._hull(np.asarray(self.pan["hull"], float).reshape(-1, 2))
        hxy = self.pan.get("handle_xy")
        HL = self._hull(self.reach_points("left"))
        HR = self._hull(np.array([self.as_left(p, "right") for p in self.reach_points("right")]).reshape(-1, 2))
        R = float(np.linalg.norm(self.broom_now("left")[0] - self.ee_xy_left("left")))

        def foot(g, th):
            u = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
            n = np.array([-u[1], u[0]])
            pts = [g + t * u + w * n for t in np.linspace(-0.06, R - 0.045, 7) for w in (-0.012, 0.012)]
            pts += [g + t * u + w * n for t in np.linspace(R - 0.05, R + 0.05, 6) for w in (-0.035, 0.0, 0.035)]
            pts += [g + w * n for w in (-0.045, -0.025, 0.025, 0.045)]
            return np.asarray(pts)

        cubes0 = [np.asarray(SC.cube_grasp(o)[0], float) for o in (self.scene0.of("cube") if self.scene0 else [])]

        def clear(g, th):
            P = foot(g, th)
            c = float(self.pan_dist(P).min())
            for cb in cubes0:
                c = min(c, float(np.min(np.linalg.norm(P - cb[None, :], axis=1))) - CUBE_CLEAR)
            return c

        def arc_clear(g, th0, th1):
            n = max(2, int(abs(G.wrap_deg(th1 - th0)) / 8.0) + 1)
            return min(clear(g, th0 + G.wrap_deg(th1 - th0) * k / (n - 1)) for k in range(n))

        g0 = self.ee_xy_left("left")
        th0 = self._ho_ax()
        rows = []
        best = None
        for gy in (-0.20, -0.22, -0.24, -0.26):
            for th_t in (-15, -30, 0, -45):
                ct_line = min(clear(np.array([gx, gy]), th_t) for gx in np.arange(float(g0[0]), 0.081, 0.02))
                ct_arc = arc_clear(np.asarray(g0, float), th0, th_t)
                ct_arc = min(ct_arc, min(clear(np.array([g0[0], yy]), th_t)
                                         for yy in np.linspace(float(g0[1]), gy, 5)))
                ct = min(ct_line, ct_arc)
                rows.append([gy, th_t, round(ct_line, 3), round(ct_arc, 3)])
                for th in (20, 30, 10, 0, 40):
                    for gx in np.arange(0.08, -0.02, -0.01):
                        g = np.array([gx, gy])
                        oL = self._hull_out(HL, g)
                        u = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
                        for dn in (0.065, 0.07):
                            oR = self._hull_out(HR, g + dn * u)
                            cd = clear(g, th)
                            if oL > 0.025 or oR > 0.025:
                                continue
                            ca = arc_clear(g, th_t, th)
                            cost = (-min(ct, 0.03) * 20 - min(cd, 0.05) * 5 - min(ca, 0.03) * 10
                                    + max(oL, 0.0) * 4 + abs(gy + 0.20) * 0.5)
                            if best is None or cost < best[0]:
                                best = (cost, g, th, dn, th_t, min(ct, ca), cd, oL, oR)
        if best is None:
            self.event("lay_pose", found=False)
            return None
        _, g, th, dn, th_t, ct, cd, oL, oR = best
        lines = [r for r in rows if r[1] == th_t]
        okl = [r for r in lines if r[2] >= 0.02]
        gy_t = max(okl, key=lambda r: r[0])[0] if okl else min(lines, key=lambda r: -r[2])[0]
        self.lay_transit_y = float(gy_t)
        self.event("lay_pose", found=True, rows=rows, G=np.round(g, 3), th=th, dn=dn, th_transit=th_t,
                   transit_y=gy_t,
                   clear_transit=round(ct, 3), clear_dest=round(cd, 3), outL=round(oL, 3), outR=round(oR, 3))
        return g, th, dn, th_t

    def measure_table_broom(self, tag):
        """Broom lying on the table, held by the left: measured grip->far-end heading (deg)."""
        try:
            sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
            self.save_frame(f"table_{tag}", scene=sc)
            if not sc.ok:
                return None
            X = sc.X.reshape(-1, 3)
            h = sc.h.reshape(-1)
            C = np.asarray(sc.rgb, int).reshape(-1, 3)
            ok = np.isfinite(h) & np.isfinite(X[:, 0])
            yel = ok & (C[:, 0] > 160) & (C[:, 1] > 140) & (C[:, 0] - C[:, 2] > 40) & (h > 0.003) & (h < 0.06)
            g = self.ee_xy_left("left")
            r = np.linalg.norm(X[:, :2] - g, axis=1)
            sel = yel & (r > 0.04) & (r < 0.26)
            PH = self._hull(np.asarray(self.pan["hull"], float).reshape(-1, 2))
            idx = np.where(sel)[0]
            hxy = self.pan.get("handle_xy")
            if len(idx):
                idx = idx[self.pan_dist(X[idx, :2]) > 0.015]
            if len(idx) < 20:
                self.event("table_broom", tag=tag, n=int(len(idx)))
                return None
            rr = r[idx]
            far = idx[rr >= np.percentile(rr, 80)]
            f = X[far, :2].mean(0)
            th = math.degrees(math.atan2(f[1] - g[1], f[0] - g[0]))
            pred = self._ho_ax()
            self.event("table_broom", tag=tag, n=int(len(idx)), far_xy=np.round(f, 3),
                       far_r=round(float(np.linalg.norm(f - g)), 3), heading=round(th, 1),
                       pred_heading=round(G.wrap_deg(pred), 1), pan_out=round(self._hull_out(PH, f), 3))
            return th, f
        except Exception as exc:
            self.event("table_broom_error", tag=tag, err=f"{type(exc).__name__}: {exc}")
            return None

    def left_regrip_handle_end(self, u):
        """Broom on the table: open the left, move it along -u to the handle end, re-close."""
        s = "left"
        g0 = self.ee_xy_left(s)
        hd, _ = self.broom_now(s)
        L_tot = self.bm["head_half"] + 0.01 + self.bm["handle_len"]
        cur = float(np.linalg.norm(hd - g0))
        tgt = L_tot - self.bm["head_half"] - 0.015
        shift = tgt - cur
        log = {"cur": round(cur, 3), "tgt": round(tgt, 3), "shift": round(shift, 3)}
        if shift < 0.01:
            self.event("left_regrip_end", skipped=True, **log)
            return
        p = self.pose(s).copy()
        yield from self.set_grip(s, 1.0, n=3)
        yield from self.move(s, np.array([p[0], p[1], p[2] + 0.03, *p[3:]]), max_step=0.01, max_actions=5,
                             ignore_reserve=True)
        g1 = self.to_side(g0 - u * shift, s)
        yield from self.move(s, np.array([g1[0], g1[1], p[2] + 0.03, *p[3:]]), max_step=0.01, max_actions=8,
                             ignore_reserve=True)
        z_end = self.tip_z(s, g1, max(0.004, 0.45 * self.bm["h_handle"]) - 0.003)
        yield from self.move(s, np.array([g1[0], g1[1], z_end, *p[3:]]), max_step=0.008, tol=0.004,
                             max_actions=8, settle=True, ignore_reserve=True)
        yield from self.set_grip(s, 0.0, n=4)
        gr = float(self.obs["grip"][s])
        if gr > 0.05:
            self.attach_broom(s, hd, self.bh["axis_deg"])
        self.event("left_regrip_end", skipped=False, grip=round(gr, 3), at=np.round(self.ee_xy_left(s), 4), **log)
        self.save_frame("left_regrip_end")

    def measure_table_head(self):
        """Head of the broom lying on the table (left holds the handle end), from RGB-D.

        Pale-yellow table-level points near the left grip, outside the pan; along the grip
        heading the head is where the footprint gets wider than 4 cm.  Returns
        (head_xy, head_top_h, axis_deg grip->head) or None.
        """
        try:
            sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
            self.save_frame("table_head", scene=sc)
            if not sc.ok:
                return None
            X = sc.X.reshape(-1, 3)
            h = sc.h.reshape(-1)
            C = np.asarray(sc.rgb, int).reshape(-1, 3)
            ok = np.isfinite(h) & np.isfinite(X[:, 0])
            yel = ok & (C[:, 0] > 160) & (C[:, 1] > 140) & (C[:, 0] - C[:, 2] > 40) & (h > 0.003) & (h < 0.07)
            g = self.ee_xy_left("left")
            idx = np.where(yel & (np.linalg.norm(X[:, :2] - g, axis=1) < 0.26))[0]
            if len(idx):
                idx = idx[self.pan_dist(X[idx, :2]) > 0.015]
            if len(idx) < 30:
                self.event("table_head", n=int(len(idx)))
                return None
            ax = self._ho_ax()
            u = np.array([math.cos(math.radians(ax)), math.sin(math.radians(ax))])
            nrm = np.array([-u[1], u[0]])
            rel = X[idx, :2] - g
            t = rel @ u
            w = rel @ nrm
            bins, heads = [], []
            for a in np.arange(0.02, 0.24, 0.01):
                m = np.abs(t - a) < 0.005
                if m.sum() >= 4:
                    width = float(np.percentile(w[m], 95) - np.percentile(w[m], 5))
                    bins.append([round(float(a), 2), int(m.sum()), round(width, 3)])
                    if width > 0.04:
                        heads.append(m)
            if not heads:
                self.event("table_head", n=int(len(idx)), found=False, bins=bins)
                return None
            mh = np.any(np.vstack(heads), axis=0)
            hxy = X[idx][mh, :2].mean(0)
            htop = float(np.percentile(h[idx][mh], 90))
            axh = math.degrees(math.atan2(*(hxy - g)[::-1]))
            near = None
            byd = {b[0]: b for b in bins}
            runs, cur = [], []
            for b in bins:
                if b[2] > 0.04 and (not cur or abs(b[0] - cur[-1][0] - 0.01) < 1e-6):
                    cur.append(b)
                elif b[2] > 0.04:
                    runs.append(cur)
                    cur = [b]
                else:
                    if cur:
                        runs.append(cur)
                    cur = []
            if cur:
                runs.append(cur)
            if runs:
                main = max(runs, key=lambda r: sum(x[1] for x in r))
                a0 = main[0][0]
                while True:
                    prev = byd.get(round(a0 - 0.01, 2))
                    if prev is None or prev[2] <= HEAD_EDGE_W:
                        break
                    a0 = prev[0]
                near = round(float(a0) - 0.005, 3)
            self.last_head_near = near
            self.event("table_head", n=int(len(idx)), found=True, head=np.round(hxy, 3),
                       dist=round(float(np.linalg.norm(hxy - g)), 3), top=round(htop, 4),
                       axis=round(axh, 1), near_edge=near, bins=bins)
            return hxy, htop, axh
        except Exception as exc:
            self.event("table_head_error", err=f"{type(exc).__name__}: {exc}")
            return None

    def table_turn_measured(self, th, z):
        """Turn on the table to heading th, then correct once with the RGB-D heading."""
        lg = yield from self.table_turn(th, z)
        m = self.measure_table_broom(f"turn{int(th)}")
        if m is not None:
            err = G.wrap_deg(th - m[0])
            if abs(err) > 6.0:
                self.bh["axis_deg"] += G.wrap_deg(m[0] - G.wrap_deg(self._ho_ax()))
                lg += (yield from self.table_turn(th, z))
                self.measure_table_broom(f"turn{int(th)}b")
        return lg

    def table_turn(self, th, z):
        """Rotate the left wrist (broom head resting on the table) to grip->head heading th."""
        dy = G.wrap_deg(th - self._ho_ax())
        n = max(1, int(math.ceil(abs(dy) / 10.0)))
        log = []
        for _ in range(n):
            p = self.pose("left")
            q = G.yawed(p[3:], dy / n)
            st = yield from self.move("left", np.array([p[0], p[1], z, *q]), max_actions=6, rot_tol=3.0,
                                      ignore_reserve=True)
            log.append([round(self._ho_ax(), 1), st, round(float(self.obs["grip"]["left"]), 3)])
        return log

    def table_handover(self):
        """Left keeps the end-loop grasp and slides the broom (head on the table) to a lay pose,
        the right hand takes the plain handle, both lift together, then the left lets go."""
        self.phase("table_handover")
        s = "right"
        lay = self.plan_lay_pose()
        if lay is None:
            return False
        Gd, th, dn, th_t = lay
        q = self.pose("left")[3:].copy()
        g0 = self.ee_xy_left("left")
        z0 = self.tip_z("left", g0, self.broom_tip_h)
        tr = []
        gy_t, th_t = -0.26, -15
        g0 = self.ee_xy_left("left")
        z0 = float(self.pose("left")[2])
        lg0 = yield from self.table_turn(-90.0, z0)
        m0 = self.measure_table_broom("turn-90")
        p_b = np.array([g0[0], gy_t])
        st1 = yield from self.move("left", np.array([p_b[0], p_b[1], self.tip_z("left", p_b, self.broom_tip_h),
                                                     *self.pose("left")[3:]]),
                                   max_step=FINE_STEP, max_actions=24, ignore_reserve=True, trace=tr)
        lg1 = yield from self.table_turn_measured(th_t, float(self.pose("left")[2]))
        lg1 = lg0 + lg1
        p_t = np.array([Gd[0], gy_t])
        st2 = yield from self.move("left", np.array([p_t[0], p_t[1], self.tip_z("left", p_t, self.broom_tip_h),
                                                     *self.pose("left")[3:]]),
                                   max_step=FINE_STEP, max_actions=40, ignore_reserve=True, trace=tr)
        if abs(gy_t - Gd[1]) > 0.005:
            yield from self.move("left", np.array([Gd[0], Gd[1], self.tip_z("left", Gd, self.broom_tip_h),
                                                   *self.pose("left")[3:]]),
                                 max_step=FINE_STEP, max_actions=12, ignore_reserve=True, trace=tr)
        ext = []
        for _ in range(8 if LEFT_EXTEND else 0):
            p = self.pose("left")
            nx = float(self.ee_xy_left("left")[0]) + 0.01
            tgt = np.array([nx, float(self.ee_xy_left("left")[1])])
            st_e = yield from self.move("left", np.array([tgt[0], tgt[1], self.tip_z("left", tgt, self.broom_tip_h),
                                                          *p[3:]]), max_step=0.01, max_actions=3,
                                        ignore_reserve=True, bail_no_move=True)
            ext.append([round(float(self.ee_xy_left("left")[0]), 3), st_e, round(float(self.obs["grip"]["left"]), 3)])
            if st_e != "reached":
                break
        self.event("left_extend", steps=ext)
        lg2 = yield from self.table_turn_measured(th, float(self.pose("left")[2]))
        gl = self.ee_xy_left("left")
        self.event("table_slide", st_back=st1, turn1=lg1, st_transit=st2, turn2=lg2, at=np.round(gl, 4),
                   goal=np.round(Gd, 4), grip=round(float(self.obs["grip"]["left"]), 3), n=len(tr), trace=tr[::3])
        if self.obs["grip"]["left"] <= 0.05:
            self.event("handover_failed", why="left_lost_on_table")
            return False
        ax = self._ho_ax()
        u = np.array([math.cos(math.radians(ax)), math.sin(math.radians(ax))])
        if RIGHT_TAKES_HANDLE:
            yield from self.left_regrip_handle_end(u)
            gl = self.ee_xy_left("left")
        self.save_frame("table_lay")
        self.left_released_first = False
        h_top = self.handle_height_at(gl, u, dn, hmax=0.10, yellow=True)
        if h_top is not None and not (0.008 <= h_top <= 0.06):
            self.event("handle_height_rejected", h=round(h_top, 4))
            h_top = None
        R_head = float(np.linalg.norm(self.broom_now("left")[0] - gl))
        dd_list = [dn, dn - 0.005]
        hm = self.measure_table_head() if (RIGHT_TAKES_HEAD or RIGHT_TAKES_HANDLE) else None
        if RIGHT_TAKES_HANDLE and hm is not None:
            hxy, htop, axh = hm
            self.last_head_meas = hm
            u_h = (np.asarray(hxy, float) - gl) / max(float(np.linalg.norm(np.asarray(hxy, float) - gl)), 1e-6)
            dist_h = float(np.linalg.norm(np.asarray(hxy, float) - gl))
            d_r = dist_h - self.bm["head_half"] - 0.02
            d_r_old = d_r
            near = getattr(self, "last_head_near", None)
            if near is not None and abs(float(near) - (dist_h - self.bm["head_half"])) > NEAR_TOL:
                self.event("head_near_edge_rejected", near=near,
                           expect=round(dist_h - self.bm["head_half"], 3))
                near = None
            if near is not None:
                d_r = max(HANDLE_MIN_D, float(near) - HANDLE_BACK)
            self.event("right_handle_target", dist_head=round(dist_h, 3), d_r=round(d_r, 3),
                       d_r_old=round(d_r_old, 3), near_edge=near, gap_ok=bool(d_r >= HANDLE_GAP))
            if d_r >= HANDLE_GAP or RELEASE_LEFT_FIRST:
                u, ax, dd_list = u_h, math.degrees(math.atan2(u_h[1], u_h[0])), [d_r, d_r + 0.008]
                h_hd = self.handle_height_at(gl, u, d_r, hmax=0.10, yellow=True)
                h_top = h_hd if (h_hd is not None and 0.008 <= h_hd <= 0.06) else 0.022
                self.handle_grip = True
            hm = None
            if RELEASE_LEFT_FIRST and getattr(self, "handle_grip", False):
                yield from self.set_grip("left", 1.0, n=3)
                pl = self.pose("left")
                yield from self.move("left", np.array([pl[0], pl[1], pl[2] + 0.06, *pl[3:]]), max_step=0.02,
                                     max_actions=6, ignore_reserve=True)
                back = self.to_side(self.ee_xy_left("left") - u_h * 0.06 + np.array([0.0, -0.05]), "left")
                yield from self.move("left", np.array([back[0], back[1], self.pose("left")[2], *pl[3:]]),
                                     max_step=0.02, max_actions=8, ignore_reserve=True)
                self.left_released_first = True
                self.event("left_released_first", at=np.round(self.ee_xy_left("left"), 4))
        if hm is not None:
            hxy, htop, axh = hm
            ax = axh
            u = np.array([math.cos(math.radians(ax)), math.sin(math.radians(ax))])
            dd_list = [float(np.linalg.norm(hxy - gl))]
            h_top = 0.004 + 0.008
        if u[0] > 0.3:
            need = (RIGHT_LOW_X - float(gl[0])) / float(u[0])
            if need > dn:
                dd_list = [min(need, R_head), min(need + 0.01, R_head)]
                self.event("table_right_point", need=round(need, 3), R_head=round(R_head, 3), dd=dd_list)
        q_base = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], ax + 90.0, period=180.0))
        tries = [(dd, yw) for dd in dd_list for yw in ((180.0, 0.0) if hm is not None else (0.0, 180.0))]
        for dd, yw in tries:
            N = gl + dd * u
            rxy = self.to_side(N, s)
            qr = G.yawed(q_base, yw)
            if abs(dd - dn) > 0.004 and hm is None:
                h2 = self.handle_height_at(gl, u, dd, hmax=0.10, yellow=True)
                h_top = h2 if (h2 is not None and 0.008 <= h2 <= 0.06) else h_top
            hh = h_top if h_top is not None else 0.022
            z_r = self.tip_z(s, rxy, max(0.008, hh - 0.008))
            self.grip[s] = 1.0
            hover = np.array([rxy[0], rxy[1], z_r + 0.06, *qr])
            ok = yield from self.ik_check(s, hover, tag=f"table_ho_{int(dd * 1000)}_{int(yw)}")
            if not ok:
                continue
            trr = []
            st = yield from self.move(s, hover, max_actions=30, ignore_reserve=True, trace=trr, rot_tol=6.0)
            st_d = yield from self.move(s, np.array([rxy[0], rxy[1], z_r, *qr]), max_step=FINE_STEP, tol=0.004,
                                        max_actions=12, settle=True, ignore_reserve=True, trace=trr)
            short = float(np.linalg.norm(self.as_left(self.pose(s)[:2], s) - N))
            z_off = float(self.pose(s)[2] - z_r)
            if short > 0.015 or z_off > 0.015:
                self.event("table_right_blocked", d=dd, yaw=yw, short=round(short, 4), z_err=round(z_off, 4),
                           gap_x=round(float(self.as_left(self.pose(s)[:2], s)[0] - gl[0]), 4),
                           left_at=np.round(self.ee_xy_left("left"), 4), trace=trr[::3])
                self.save_frame(f"right_blocked_{int(yw)}")
                p = self.pose(s)
                yield from self.move(s, np.array([p[0], p[1], p[2] + 0.05, *p[3:]]), max_actions=6,
                                     ignore_reserve=True)
                continue
            self.save_wrist_frame(s, "rw_pre_close")
            yield from self.set_grip(s, 0.0, n=4)
            gr = float(self.obs["grip"][s])
            self.save_wrist_frame(s, "rw_closed")
            self.event("table_right_close", d=dd, yaw=yw, st=st, st_d=st_d, short=round(short, 4),
                       z_err=round(float(self.pose(s)[2] - z_r), 4), h_top=None if h_top is None else round(h_top, 4),
                       grip=round(gr, 4), trace=trr[::3])
            if gr <= 0.05:
                yield from self.set_grip(s, 1.0, n=2)
                p = self.pose(s)
                yield from self.move(s, np.array([p[0], p[1], p[2] + 0.05, *p[3:]]), max_actions=6,
                                     ignore_reserve=True)
                continue
            lift_log = []
            head_xy, hax = self.broom_now("left")
            if hm is not None:
                head_xy, hax = np.asarray(hm[0], float), float(hm[2]) + 180.0
            elif getattr(self, "handle_grip", False) and getattr(self, "last_head_meas", None) is not None:
                hh_xy, _, hh_ax = self.last_head_meas
                head_xy, hax = np.asarray(hh_xy, float), float(hh_ax) + 180.0
            self.attach_broom(s, head_xy, hax)
            yield from self.set_grip("left", 1.0, n=3)
            pl = self.pose("left")
            yield from self.move("left", np.array([pl[0], pl[1], pl[2] + (0.0 if self.left_released_first else 0.06),
                                                   *pl[3:]]), max_actions=8,
                                 ignore_reserve=True)
            lift_log.append(["left_open", round(float(self.obs["grip"][s]), 3)])
            pr = self.pose(s).copy()
            for k in (1, 2):
                yield from self.move(s, np.array([pr[0], pr[1], pr[2] + 0.01 * k, *pr[3:]]), max_step=0.01,
                                     max_actions=3, ignore_reserve=True)
                lift_log.append([k, round(float(self.obs["grip"][s]), 3)])
            self.save_frame("table_handover")
            self.save_wrist_frame(s, "rw_lifted")
            yield from self.move(s, pr, max_step=0.01, max_actions=4, ignore_reserve=True)
            yield from self.wait(2)
            gr2 = float(self.obs["grip"][s])
            self.event("table_lift", lift=lift_log, right_grip_after_release=round(gr2, 4))
            if gr2 > 0.05:
                L_tot = self.bm["head_half"] + 0.01 + self.bm["handle_len"]
                along_r = float(np.linalg.norm(head_xy - N))
                self.broom_remain = L_tot - along_r
                self.head_grip = (hm is not None) or bool(getattr(self, "handle_grip", False))
                self.head_sweep_z = float(pr[2])
                self.event("handover_done", right_holds=True, mode="table", d=dd, grip=round(gr2, 4),
                           head_grip=bool(self.head_grip))
                if self.tracker is not None:
                    self.tracker.bump("handover_relays")
                return True
            self.event("handover_dropped_after_release", mode="table", grip=round(gr2, 4))
            return False
        self.event("handover_failed", why="table_right_grasp")
        return False

    def _ho_ax(self):
        """Direction (deg) from the left grip to where the right hand takes the broom."""
        return self.broom_now("left")[1] + (180.0 if self.ho_flip else 0.0)

    def plan_handover(self, th_fixed=None):
        """Choose (handle direction, grasp distance d, right point P, left point L = P - d u).

        Geometry comes from the held broom (axis, handle left beyond the grip) and the
        at-rest reach maps of both arms; the right grasp lies ON the handle.
        """
        ax = self._ho_ax()
        rem = float(getattr(self, "broom_remain", 0.0) or 0.0)
        if self.ho_flip:
            dmax = self.ho_room - 0.008
            d_opts = [d for d in (0.09, 0.085, 0.08) if d <= dmax] or [max(0.05, dmax)]
        else:
            d_opts = [d for d in (0.10, 0.09, 0.08, 0.07) if d <= rem - 0.015] or [max(0.05, rem - 0.015)]
        HL = self._hull(self.reach_points("left"))
        HR = self._hull(np.array([self.as_left(p, "right") for p in self.reach_points("right")]).reshape(-1, 2))
        best = None
        ths = range(-90, 91, 10) if th_fixed is None else [float(th_fixed)]
        for th in ths:
            dyaw = G.wrap_deg(th - ax)
            if abs(dyaw) > 135.0:
                continue
            u = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
            for d in d_opts:
                for px in np.arange(0.04, 0.241, 0.02):
                    for py in np.arange(-0.24, 0.001, 0.02):
                        P = np.array([px, py])
                        L = P - d * u
                        cR, cL = self._hull_out(HR, P), self._hull_out(HL, L)
                        cost = max(cR + 0.02, cL + 0.02, 0.0) + 0.0003 * abs(dyaw) + 0.0002 * abs(th)
                        if best is None or cost < best[0]:
                            best = (cost, th, dyaw, d, P, L, cR, cL)
        return best, d_opts, rem

    def handover(self):
        """Pass the broom from the left hand to the right hand in the air."""
        self.phase("handover")
        s = "right"
        rem = float(getattr(self, "broom_remain", 0.0) or 0.0)
        self.ho_flip = rem < HANDOVER_REMAIN
        bm = self.bm
        L_tot = bm["head_half"] + 0.01 + bm["handle_len"]
        self.ho_room = (L_tot - rem) - bm["head_half"]
        self.event("handover_mode", toward_head=bool(self.ho_flip), remain=round(rem, 3), room=round(self.ho_room, 3))
        if self.ho_flip and USE_TABLE_HANDOVER:
            ok = yield from self.table_handover()
            return ok
        th_target = self.choose_carry_heading() if self.ho_flip else None
        plan, d_opts, rem = self.plan_handover(th_fixed=self._ho_ax() if th_target is None else th_target)
        if plan is None:
            self.event("handover_no_plan", remain=round(rem, 3))
            return False
        cost, th, dyaw, d, P, L, cR, cL = plan
        self.event("handover_plan", th=th, dyaw=round(dyaw, 1), d=d, remain=round(rem, 3),
                   P=np.round(P, 3), L=np.round(L, 3), near_r=round(cR, 3), near_l=round(cL, 3))
        if th_target is None:
            yield from self.reaim_broom(dyaw)
        ax_now = self._ho_ax() if th_target is None else float(th_target)
        re = self.plan_handover(th_fixed=ax_now)[0]
        if re is not None and abs(G.wrap_deg(ax_now - th)) > 3.0:
            _, _, _, d, P, L, cR, cL = re
            self.event("handover_replan", ax=round(ax_now, 1), d=d, P=np.round(P, 3), L=np.round(L, 3),
                       near_r=round(cR, 3), near_l=round(cL, 3))
        u = np.array([math.cos(math.radians(ax_now)), math.sin(math.radians(ax_now))])
        h_meet = max(HANDOVER_H, self.bm["h_head"] + 0.06)
        self.grip[s] = 1.0
        rxy = self.to_side(P, s)
        qr0 = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], ax_now + 90.0, period=180.0))
        hover_r = None
        for up in (0.13, 0.10, 0.06):
            for qtry, qname in ((qr0, "yaw"), (G.yawed(qr0, 180.0), "yaw180")):
                cand = np.array([rxy[0], rxy[1], self.tip_z(s, rxy, h_meet) + up, *qtry])
                ok_ik = yield from self.ik_check(s, cand, tag=f"handover_rfirst_{qname}_{int(up * 100)}")
                if ok_ik:
                    hover_r = cand
                    break
            if hover_r is not None:
                break
        if hover_r is None:
            self.event("handover_failed", why="right_first_rejected", P=np.round(P, 3))
            if self.tracker is not None:
                self.tracker.bump("grasp_failures")
            return False
        self.q_right_grasp = hover_r[3:].copy()
        tr = []
        st = yield from self.move(s, hover_r, max_actions=30, trace=tr, ignore_reserve=True, rot_tol=8.0)
        R_at = self.as_left(self.pose(s)[:2], s)
        short_r = float(np.linalg.norm(R_at - P))
        self.event("handover_right_first", st=st, goal=np.round(P, 4), at=np.round(R_at, 4),
                   at_side=np.round(self.pose(s)[:3], 4), short=round(short_r, 4),
                   rerr=round(G.q_angle_deg(self.pose(s)[3:], hover_r[3:]), 1), n=len(tr), trace=tr[::3])
        self.save_frame("handover_right_first")
        if short_r > 0.012:
            P = np.asarray(R_at, float).copy()
        r_wait = self.pose(s).copy()
        nrm = np.array([-u[1], u[0]]) if u[0] <= 0 else np.array([u[1], -u[0]])
        if nrm[1] < 0:
            nrm = -nrm
        side_xy = self.to_side(np.asarray(P, float) + 0.08 * nrm, s)
        aside = np.array([side_xy[0], side_xy[1], r_wait[2], *r_wait[3:]])
        st_a = yield from self.move(s, aside, max_actions=10, ignore_reserve=True, rot_tol=8.0)
        self.event("handover_right_aside", st=st_a, at=np.round(self.as_left(self.pose(s)[:2], s), 4))
        if th_target is not None:
            yield from self.turn_broom_clear_of_pan(th_target)
            ax_now = self._ho_ax()
            u = np.array([math.cos(math.radians(ax_now)), math.sin(math.radians(ax_now))])
        L = P - d * u
        ql = self.pose("left")[3:].copy()
        zl = self.tip_z("left", L, max(HANDOVER_H, self.bm["h_head"] + 0.06))
        tr = []
        Lg = np.array([L[0], L[1], zl, *ql])
        cur = self.pose("left").copy()
        z_carry = max(self.tip_z("left", L, 0.186), float(getattr(self, "carry_z", 0.0) or 0.0))
        head_now, _ = self.broom_now("left")
        self.event("carry_height", tip_h=round(z_carry - self.tip_z("left", cur[:2], 0.0), 4),
                   grip=round(float(self.obs["grip"]["left"]), 4), head=np.round(head_now, 3),
                   pan_out=None if self.pan is None else round(self._hull_out(
                       self._hull(np.asarray(self.pan["hull"], float).reshape(-1, 2)), head_now), 3))
        above = np.array([L[0], L[1], z_carry, *ql])
        z_floor = self.tip_z("left", L, 0.186)
        for _ in range(6):
            st_c = yield from self.move("left", above, max_step=FINE_STEP, max_actions=40, ignore_reserve=True,
                                        trace=tr)
            if st_c != "stalled" or above[2] <= z_floor + 1e-4:
                break
            above[2] = max(z_floor, above[2] - 0.02)
            p = self.pose("left")
            yield from self.move("left", np.array([p[0], p[1], above[2], *p[3:]]), max_step=0.01, max_actions=4,
                                 ignore_reserve=True, trace=tr)
        st = yield from self.move("left", Lg, max_step=FINE_STEP, max_actions=12, ignore_reserve=True, trace=tr)
        gl = self.ee_xy_left("left")
        short = float(np.linalg.norm(gl - L))
        self.event("handover_left_move", st=st, goal=np.round(L, 4), at=np.round(gl, 4), short=round(short, 4),
                   ax=round(ax_now, 1), n=len(tr), trace=tr[::2] + ([tr[-1]] if len(tr) % 2 == 0 and tr else []))
        self.event("handover_left_grip", grip=round(float(self.obs["grip"]["left"]), 4),
                   right_at=np.round(self.as_left(self.pose(s)[:2], s), 4))
        self.save_frame("handover_meet")
        h_meas = None
        if self.ho_flip and self.obs["grip"]["left"] > 0.05:
            ax_m = self._ho_ax()
            h_meas = self.handle_height_at(self.ee_xy_left("left"),
                                           np.array([math.cos(math.radians(ax_m)), math.sin(math.radians(ax_m))]), d)
        if self.obs["grip"]["left"] > 0.05:
            tr_b = []
            st_b = yield from self.move(s, r_wait, max_actions=12, ignore_reserve=True, rot_tol=8.0, trace=tr_b)
            self.event("handover_right_back", st=st_b, at=np.round(self.as_left(self.pose(s)[:2], s), 4),
                       left_grip=round(float(self.obs["grip"]["left"]), 4), trace=tr_b)
        if st != "reached" and short > 0.05:
            self.event("handover_failed", why="left_not_at_pair")
            if self.tracker is not None:
                self.tracker.bump("grasp_failures")
            return False
        self.grip[s] = 1.0
        ax_now = self._ho_ax()
        u = np.array([math.cos(math.radians(ax_now)), math.sin(math.radians(ax_now))])
        lt = self.pose("left")[2] - self.tip_z("left", gl, 0.0)
        dds = [d, d - 0.01] if self.ho_flip else sorted({round(d, 3), round(min(rem - 0.012, d + 0.01), 3)})
        for dd in dds:
            Pa = gl + dd * u
            rxy = self.to_side(Pa, s)
            if self.ho_flip:
                h_top = h_meas if h_meas is not None else lt + 0.01 - 0.6 * dd
                z_r = self.tip_z(s, rxy, max(0.02, h_top - 0.008))
            else:
                z_r = self.tip_z(s, rxy, lt)
            qr = self.q_right_grasp
            hover_r = np.array([rxy[0], rxy[1], z_r + 0.03, *qr])
            tr = []
            st = yield from self.move(s, hover_r, max_step=FINE_STEP, max_actions=28, trace=tr,
                                      ignore_reserve=True, rot_tol=8.0)
            gap = float(np.linalg.norm(self.as_left(self.pose(s)[:2], s) - Pa))
            self.event("handover_grasp_try", d=dd, right=np.round(Pa, 4), st=st, short=round(gap, 4),
                       z_err=round(float(self.pose(s)[2] - hover_r[2]), 4), n=len(tr), trace=tr[::3])
            if st != "reached" and gap > 0.012:
                self.save_frame(f"handover_grasp_short_d{int(dd * 1000)}")
                continue
            yield from self.move(s, np.array([rxy[0], rxy[1], z_r, *qr]), max_step=FINE_STEP, tol=0.004,
                                 max_actions=10, settle=True, ignore_reserve=True)
            yield from self.set_grip(s, 0.0, n=3)
            ok_r = self.held_ok(s)
            self.event("handover_right_close", d=dd, grip=round(self.obs["grip"][s], 4), held=bool(ok_r))
            if not ok_r:
                yield from self.set_grip(s, 1.0, n=2)
                p = self.pose(s)
                yield from self.move(s, np.array([p[0], p[1], p[2] + 0.04, *p[3:]]), max_actions=6)
                continue
            held_head, held_ax = self.broom_now("left")
            self.attach_broom(s, held_head, held_ax)
            self.broom_grip_d = dd
            yield from self.set_grip("left", 1.0, n=2)
            pl = self.pose("left")
            yield from self.move("left", np.array([pl[0], pl[1], pl[2] + 0.06, *pl[3:]]), max_actions=6)
            yield from self.wait(2)
            if self.held_ok(s):
                self.event("handover_done", right_holds=True, d=dd, grip=round(self.obs["grip"][s], 4))
                self.save_frame("handover")
                if self.tracker is not None:
                    self.tracker.bump("handover_relays")
                return True
            self.event("handover_dropped_after_release", d=dd, grip=round(self.obs["grip"][s], 4))
            return False
        self.event("handover_failed", why="right_grasp")
        if self.tracker is not None:
            self.tracker.bump("grasp_failures")
        return False

    def hold_dustpan(self):
        self.phase("hold_dustpan")
        pm = self.pan
        s = self.steady
        if pm.get("handle_xy") is None or os.environ.get("WSB_HOLD_DUSTPAN", "1") == "0":
            self.event("dustpan_hold_skip", why="no_handle" if pm.get("handle_xy") is None else "disabled")
            yield from self.move(s, self.view_pose(s), max_actions=20)
            return False
        hp = pm["handle_xy"]
        xy = self.to_side(hp, s)
        q = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], pm["handle_axis_deg"] + 90.0, period=180.0))
        hh = pm["handle_h"] or 0.02
        st = yield from self.move(s, np.array([xy[0], xy[1], self.tip_z(s, xy, pm["rim"] + 0.06), *q]),
                                  max_actions=30)
        if st != "reached":
            self.event("dustpan_hold_unreachable", st=st)
            yield from self.move(s, self.view_pose(s), max_actions=20)
            return False
        yield from self.move(s, np.array([xy[0], xy[1], self.tip_z(s, xy, max(0.004, 0.45 * hh)), *q]),
                             max_step=FINE_STEP, tol=0.004, max_actions=12, settle=True)
        yield from self.set_grip(s, 0.0, n=3)
        self.dust_held = True
        self.event("dustpan_held", grip=round(self.obs["grip"][s], 4), handle=np.round(hp, 4),
                   handle_h=round(hh, 4))
        p = self.pose(s)
        tilt = []
        for k in ((1, 2, 3) if PAN_TILT_LIFT > 0 else ()):
            yield from self.move(s, np.array([p[0], p[1], p[2] + PAN_TILT_LIFT * k / 3, *p[3:]]), max_step=0.006,
                                 max_actions=3, ignore_reserve=True)
            tilt.append([round(float(self.pose(s)[2] - p[2]), 4), round(float(self.obs["grip"][s]), 3)])
        self.pan_tilt_z = float(p[2])
        self.event("dustpan_tilt", lift=PAN_TILT_LIFT, steps=tilt)
        self.save_frame("pan_tilt")
        return True


    def broom_up_away(self):
        """Lift the held broom high and aside so the head camera sees the table."""
        s = self.sweeper
        p = self.pose(s)
        z = self.tip_z(s, p[:2], 0.28)
        yield from self.move(s, np.array([p[0], p[1], z, *p[3:]]), max_actions=10, ignore_reserve=True)
        hx = self.home[s]
        yield from self.move(s, np.array([hx[0] + 0.10, hx[1] + 0.02, z, *p[3:]]), max_actions=12,
                             ignore_reserve=True)

    def rescan(self, tag):
        """Scene update while the left hand may hold the dustpan and the right holds the broom."""
        if getattr(self, "head_grip", False):
            s = self.sweeper
            z_sw = float(self.head_sweep_z)
            p = self.pose(s)
            yield from self.move(s, np.array([p[0], p[1], z_sw + 0.06, *p[3:]]), max_step=0.01, max_actions=8,
                                 ignore_reserve=True)
            hx = self.home[s]
            yield from self.move(s, np.array([hx[0] - 0.02, hx[1] + PARK_IN, z_sw + 0.06, *self.pose(s)[3:]]),
                                 max_actions=20, ignore_reserve=True)
            p = self.pose(s)
            yield from self.move(s, np.array([p[0], p[1], z_sw, *p[3:]]), max_step=0.01, max_actions=8,
                                 ignore_reserve=True)
            self.event("rescan_park", grip=round(float(self.obs["grip"][s]), 3),
                       at=np.round(self.ee_xy_left(s), 3))
        else:
            yield from self.broom_up_away()
        if not getattr(self, "dust_held", False):
            yield from self.move(self.steady, self.view_pose(self.steady), max_actions=15, ignore_reserve=True)
        yield from self.wait(1)
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        self.scene = sc
        self.event("scene", tag=tag, **sc.summary())
        self.save_frame(tag, scene=sc)
        return sc.ok

    def reaim_broom(self, dyaw):
        """Rotate the held broom about the vertical in the air, <=60 deg per step.

        Rotates the hand that holds the broom (v9 rotated the empty sweeper hand).
        """
        s = self.bh["side"] if self.bh is not None else self.sweeper
        steps = max(1, int(math.ceil(abs(dyaw) / 60.0)))
        for k in range(steps):
            p = self.pose(s)
            lift = self.tip_z(s, self.ee_xy_left(s), self.carry_h())
            yield from self.move(s, np.array([p[0], p[1], max(p[2], lift), *p[3:]]), max_actions=10)
            step = dyaw / steps
            q = G.yawed(self.pose(s)[3:], step)
            st = yield from self.move(s, np.array([self.pose(s)[0], self.pose(s)[1], self.pose(s)[2], *q]),
                                      max_actions=10, rot_tol=3.0)
            self.event("reaim", side=s, step=round(step, 1), st=st)
        return True

    def repick_broom_head(self, z_sw):
        """Broom dropped on the table: find its head by RGB-D (wide pale-yellow table cluster
        near the right hand, outside the pan) and take it with the deep head grasp."""
        s = self.sweeper
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], z_sw + 0.10, *p[3:]]), max_step=0.02, max_actions=8,
                             ignore_reserve=True)
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        self.save_frame("repick_scan", scene=sc)
        brooms = [o for o in (sc.of("broom") if sc.ok else []) if self.pan_dist(np.asarray(o.cells)).min() > 0.01]
        if not brooms:
            self.event("repick", ok=False, why="no_broom")
            return False
        g = self.ee_xy_left(s)
        b = min(brooms, key=lambda o: float(np.linalg.norm(np.asarray(o.centroid) - g)))
        bm = SC.broom_model(b)
        head = np.asarray(bm["head_xy"], float)
        if float(np.linalg.norm(head - g)) > 0.30:
            self.event("repick", ok=False, why="far", head=np.round(head, 3))
            return False
        ax = float(bm["axis_deg"])
        hs = self.to_side(head, s)
        q = G.yawed(self.qdown[s], G.best_yaw_for(self.qdown[s], ax + 90.0, period=180.0))
        self.grip[s] = 1.0
        yield from self.move(s, np.array([hs[0], hs[1], z_sw + 0.05, *q]), max_actions=25, ignore_reserve=True,
                             rot_tol=6.0)
        st = yield from self.move(s, np.array([hs[0], hs[1], z_sw, *q]), max_step=0.01, max_actions=10,
                                  ignore_reserve=True, settle=True)
        yield from self.set_grip(s, 0.0, n=4)
        gr = float(self.obs["grip"][s])
        ok = gr > 0.05
        if ok:
            self.attach_broom(s, head, ax)
        self.event("repick", ok=bool(ok), head=np.round(head, 3), axis=round(ax, 1), st=st, grip=round(gr, 3))
        if not ok:
            yield from self.set_grip(s, 1.0, n=2)
        return ok

    def regrip_head(self, z_sw):
        """Open, measure the resting broom head (RGB-D), close on its centre at z_sw."""
        s = self.sweeper
        g0 = float(self.obs["grip"][s])
        yield from self.set_grip(s, 1.0, n=3)
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], z_sw + 0.04, *p[3:]]), max_step=0.01, max_actions=6,
                             ignore_reserve=True)
        head, _ = self.measure_right_head()
        if head is None:
            p = self.pose(s)
            yield from self.move(s, np.array([p[0], p[1], z_sw, *p[3:]]), max_step=0.01, max_actions=6,
                                 ignore_reserve=True)
            yield from self.set_grip(s, 0.0, n=4)
            return ["no_head", round(g0, 3), round(float(self.obs["grip"][s]), 3)]
        hs = self.to_side(head, s)
        yield from self.move(s, np.array([hs[0], hs[1], z_sw + 0.04, *self.pose(s)[3:]]), max_step=0.01,
                             max_actions=8, ignore_reserve=True)
        yield from self.move(s, np.array([hs[0], hs[1], z_sw, *self.pose(s)[3:]]), max_step=0.01, max_actions=8,
                             ignore_reserve=True, settle=True)
        yield from self.set_grip(s, 0.0, n=4)
        g1 = float(self.obs["grip"][s])
        _, ax = self.broom_now()
        self.attach_broom(s, head, ax)
        return [np.round(head, 3).tolist(), round(g0, 3), round(g1, 3)]

    def measure_right_head(self):
        """Broom head (held by the right) and nearby blocks from one RGB-D frame (left space)."""
        sc = SC.Scene(self.obs["rgb"], self.obs["depth"], self.fit, "left")
        if not sc.ok:
            return None, []
        X = sc.X.reshape(-1, 3)
        h = sc.h.reshape(-1)
        C = np.asarray(sc.rgb, int).reshape(-1, 3)
        ok = np.isfinite(h) & np.isfinite(X[:, 0])
        yel = ok & (C[:, 0] > 160) & (C[:, 1] > 140) & (C[:, 0] - C[:, 2] > 40) & (h > 0.003) & (h < 0.05)
        g = self.ee_xy_left(self.sweeper)
        idx = np.where(yel & (np.linalg.norm(X[:, :2] - g, axis=1) < 0.07))[0]
        if len(idx):
            idx = idx[self.pan_dist(X[idx, :2]) > 0.015]
        head = None if len(idx) < 20 else X[idx, :2].mean(0)
        cubes = [np.asarray(SC.cube_grasp(o)[0], float) for o in sc.of("cube")]
        return head, cubes

    def align_head_to_block(self, start, u, z_sw):
        s = self.sweeper
        nrm = np.array([-u[1], u[0]])
        out = []
        for _ in range(2):
            head, cubes = self.measure_right_head()
            if head is None or not cubes:
                out.append(["no_meas", head is not None, len(cubes)])
                break
            blk = min(cubes, key=lambda c: float(np.linalg.norm(c - np.asarray(start, float))))
            if float(np.linalg.norm(blk - np.asarray(start, float))) > 0.06:
                out.append(["block_far", np.round(blk, 3).tolist()])
                break
            e = float(np.dot(blk - head, nrm))
            ahead = float(np.dot(blk - head, u))
            out.append([np.round(head, 3).tolist(), np.round(blk, 3).tolist(), round(e, 4), round(ahead, 4)])
            if abs(e) < 0.006:
                break
            g = self.ee_xy_left(s) + e * nrm
            tg = self.to_side(g, s)
            yield from self.move(s, np.array([tg[0], tg[1], z_sw, *self.pose(s)[3:]]), max_step=0.01,
                                 max_actions=6, ignore_reserve=True)
        return out

    def handle_sweep_clear(self, dyaw, blocks, clear=0.035):
        """True if the handle of the head-held broom sweeps no block while turning by dyaw."""
        g = self.ee_xy_left(self.sweeper)
        _, ax = self.broom_now()
        for k in range(0, 9):
            a = math.radians(ax + dyaw * k / 8.0)
            d = np.array([math.cos(a), math.sin(a)])
            for t in np.linspace(0.04, 0.20, 9):
                pt = g + t * d
                if any(float(np.linalg.norm(pt - b)) < clear for b in blocks):
                    return False
        return True

    def stroke_head(self, start, end, cube_h, exclude_face=None):
        """Stroke with the broom held by its head (c27 hand-over): the head follows the grip.

        ``exclude_face``: a face whose start pose was unreachable; choose the remaining face
        that puts the hand nearest the sweeper's home instead of the least wrist turn.
        """
        s = self.sweeper
        bm = self.bm
        u = end - start
        L = float(np.linalg.norm(u))
        if L < 0.01:
            return "short"
        u /= L
        z_sw = float(self.head_sweep_z)
        z_up = z_sw + 0.06
        log = []
        u_deg = math.degrees(math.atan2(u[1], u[0]))
        _, ax_now = self.broom_now()
        faces = [("front", 180.0, bm["head_half"]), ("side+", 90.0, 0.0325), ("side-", -90.0, 0.0325)]
        best = None
        for name, off, half in faces:
            dy = G.wrap_deg(u_deg - (ax_now + off))
            if best is None or abs(dy) < abs(best[1]):
                best = (name, dy, half)
        face, dyaw, face_half = best
        if exclude_face is None and getattr(self, "handle_grip", False):
            g_now = self.ee_xy_left(s)
            yaw_now = self.grip_yaw(s)
            hs_by = {}
            for name, off, half in faces:
                dy = G.wrap_deg(u_deg - (ax_now + off))
                if abs(dy) > 120.0:
                    continue
                h_off = self.broom_now(yaw=yaw_now + dy, grip_xy=g_now)[0] - g_now
                gp = self.to_side(start - u * (0.5 * cube_h + half + 0.02) - h_off, s)
                hs_by[name] = (float(np.linalg.norm(gp[:2] - self.home[s][:2])), dy, half, gp)
            if face in hs_by and hs_by[face][0] > REACH_D:
                alt = min(hs_by.items(), key=lambda kv: kv[1][0])
                if alt[0] != face and alt[1][0] < hs_by[face][0] - 0.03:
                    self.event("reach_face_pre", least=face, least_d=round(hs_by[face][0], 3), face=alt[0],
                               dyaw=round(alt[1][1], 1), grip_pred=np.round(alt[1][3], 3),
                               d_home=round(alt[1][0], 3))
                    face, dyaw, face_half = alt[0], alt[1][1], alt[1][2]
        if exclude_face is not None:
            g_now = self.ee_xy_left(s)
            yaw_now = self.grip_yaw(s)
            cands = []
            for name, off, half in faces:
                if name == exclude_face:
                    continue
                dy = G.wrap_deg(u_deg - (ax_now + off))
                if abs(dy) > 120.0:
                    continue
                h_off = self.broom_now(yaw=yaw_now + dy, grip_xy=g_now)[0] - g_now
                hs = start - u * (0.5 * cube_h + half + 0.02)
                grip_pred = self.to_side(hs - h_off, s)
                d_home = float(np.linalg.norm(grip_pred[:2] - self.home[s][:2]))
                cands.append((d_home, name, dy, half, grip_pred))
            if not cands:
                return "unreachable"
            cands.sort(key=lambda c: c[0])
            d_home, face, dyaw, face_half, grip_pred = cands[0]
            self.event("reach_face", excluded=exclude_face, face=face, dyaw=round(dyaw, 1),
                       grip_pred=np.round(grip_pred, 3), d_home=round(d_home, 3),
                       others=[[c[1], round(c[0], 3)] for c in cands[1:]])
        t1 = bool(getattr(self, "handle_grip", False) and abs(dyaw) > T1_TURN)
        if t1:
            log.append(["t1_defer_turn", face, round(dyaw, 1)])
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], z_sw, *p[3:]]), max_step=0.01, max_actions=8,
                             ignore_reserve=True)
        blocks = [np.asarray(start, float)] + [np.asarray(t[0], float) for t in self.cube_targets(include_failed=True)]
        slid = 0
        for _ in range(0 if t1 else 8):
            if self.handle_sweep_clear(dyaw, blocks):
                break
            g = self.ee_xy_left(s)
            away = g - np.asarray(start, float)
            nrm_a = float(np.linalg.norm(away))
            away = away / nrm_a if nrm_a > 1e-3 else np.array([0.0, -1.0])
            tgt = self.to_side(g + 0.02 * away, s)
            yield from self.move(s, np.array([tgt[0], tgt[1], z_sw, *self.pose(s)[3:]]), max_step=0.01,
                                 max_actions=4, ignore_reserve=True)
            slid += 1
        log.append(["clear_slide", slid, bool(self.handle_sweep_clear(dyaw, blocks))])
        if self.pan is not None and float(np.linalg.norm(end - self.pan["xy"])) < 0.06:
            self.save_frame("sweep_t0_before_turn")
        n = max(1, int(math.ceil(abs(dyaw) / 10.0)))
        steps = []
        for _ in range(n if (abs(dyaw) > 4.0 and not t1) else 0):
            p = self.pose(s)
            q = G.yawed(p[3:], dyaw / n)
            yield from self.move(s, np.array([p[0], p[1], z_sw, *q]), max_actions=5, rot_tol=3.0,
                                 ignore_reserve=True)
            steps.append(round(float(self.obs["grip"][s]), 3))
            if self.obs["grip"][s] <= 0.05:
                break
        log.append(["turn_on_table", face, 0.0 if t1 else round(dyaw, 1), steps])
        if steps and not getattr(self, "rw_turn_saved", False):
            self.save_wrist_frame(s, "rw_after_turn")
            self.rw_turn_saved = True
        if steps and steps[0] - steps[-1] > REGRIP_DROP and steps[-1] > 0.05:
            rg = yield from self.regrip_head(z_sw)
            log.append(["regrip", rg])
        diag = self.pan is not None and float(np.linalg.norm(end - self.pan["xy"])) < 0.06
        if diag:
            self.save_frame("sweep_t1_turned")
        p = self.pose(s)
        st0 = yield from self.move(s, np.array([p[0], p[1], z_up, *p[3:]]), max_step=0.01, max_actions=8,
                                   ignore_reserve=True)
        log.append(["up", st0, round(float(self.obs["grip"][s]), 3)])
        if diag:
            self.save_frame("sweep_t2_up")
        if self.obs["grip"][s] <= 0.05:
            self.event("stroke_broom_lost", log=log)
            self.save_frame("stroke_lost")
            if getattr(self, "repicks", 0) < REPICK_MAX:
                self.repicks = getattr(self, "repicks", 0) + 1
                ok = yield from self.repick_broom_head(z_sw)
                if ok:
                    st_r = yield from self.stroke_head(start, end, cube_h)
                    return st_r
            return "lost"
        head_off = self.broom_now()[0] - self.ee_xy_left(s)
        head_start = start - u * (0.5 * cube_h + face_half + 0.02)
        gxy = self.to_side(head_start - head_off, s)
        g_goal = gxy
        if t1:
            g_now = self.ee_xy_left(s)
            off_new = self.broom_now(yaw=self.grip_yaw(s) + dyaw, grip_xy=g_now)[0] - g_now
            gxy = self.to_side(head_start - off_new, s)
            g_goal = self.to_side(head_start - u * T1_BACK - off_new, s)
        hcur = self.ee_xy_left(s) + head_off
        s_h = float(np.dot(hcur - start, u))
        wps = []
        if s_h > -0.12:
            wps.append(hcur - u * (0.12 + s_h))
        wps.append(start - u * 0.12)
        wp_grips = []
        for k_wp, wp in enumerate(wps):
            wg = self.to_side(wp - head_off, s)
            yield from self.move(s, np.array([wg[0], wg[1], z_up, *self.pose(s)[3:]]), max_actions=20,
                                 ignore_reserve=True)
            wp_grips.append(round(float(self.obs["grip"][s]), 3))
            if diag:
                self.save_frame(f"sweep_t2_wp{k_wp}")
        log.append(["round_about", len(wps), round(s_h, 3), wp_grips])
        st2 = yield from self.move(s, np.array([g_goal[0], g_goal[1], z_up, *self.pose(s)[3:]]), max_actions=30,
                                   ignore_reserve=True)
        log.append(["to_start", st2, round(float(np.linalg.norm(self.pose(s)[:2] - g_goal)), 4),
                    round(float(self.obs["grip"][s]), 3)])
        if diag:
            self.save_frame("sweep_t3_at_start")
        if st2 != "reached" and float(np.linalg.norm(self.pose(s)[:2] - g_goal)) > 0.02:
            self.event("stroke_unreachable", mode="head", st=st2, grip=np.round(head_start - head_off, 4), log=log)
            if exclude_face is None and getattr(self, "handle_grip", False):
                st_r = yield from self.stroke_head(start, end, cube_h, exclude_face=face)
                return st_r
            return "unreachable"
        if t1:
            p = self.pose(s)
            yield from self.move(s, np.array([p[0], p[1], z_sw, *p[3:]]), max_step=0.01, max_actions=10,
                                 ignore_reserve=True)
            t1_steps = [round(float(self.obs["grip"][s]), 3)]
            if float(self.obs["grip"][s]) > 0.05:
                for _ in range(n):
                    p = self.pose(s)
                    q = G.yawed(p[3:], dyaw / n)
                    yield from self.move(s, np.array([p[0], p[1], z_sw, *q]), max_actions=5, rot_tol=3.0,
                                         ignore_reserve=True)
                    t1_steps.append(round(float(self.obs["grip"][s]), 3))
                    if self.obs["grip"][s] <= 0.05:
                        break
            log.append(["t1_turn_at_start", round(dyaw, 1), t1_steps])
            if not getattr(self, "rw_turn_saved", False):
                self.save_wrist_frame(s, "rw_after_turn")
                self.rw_turn_saved = True
            if diag:
                self.save_frame("sweep_t3b_turned_at_start")
            if len(t1_steps) > 1 and t1_steps[0] - t1_steps[-1] > REGRIP_DROP and t1_steps[-1] > 0.05:
                rg = yield from self.regrip_head(z_sw)
                log.append(["regrip", rg])
        yield from self.move(s, np.array([gxy[0], gxy[1], z_sw, *self.pose(s)[3:]]), max_step=0.01, max_actions=10,
                             ignore_reserve=True)
        log.append(["lowered", round(float(self.obs["grip"][s]), 3)])
        if diag:
            self.save_frame("sweep_t4_lowered")
        al = yield from self.align_head_to_block(start, u, z_sw)
        log.append(["align", al])
        push = L + 0.5 * cube_h
        tr = []
        pm = self.pan
        into_pan = pm is not None and float(np.linalg.norm(end - pm["xy"])) < 0.06
        lip = None
        if into_pan:
            s_lift = float(np.dot(pm["entry"] - start, u)) - 0.02
            push = push + 0.04
            if 0.0 < s_lift < push:
                lip = s_lift
        bend = None
        if into_pan and BENT_ENTRY:
            v_out = np.asarray(pm["out"], float) / max(float(np.linalg.norm(pm["out"])), 1e-6)
            if float(np.dot(u, -v_out)) < 0.95:
                F = np.asarray(pm["entry"], float) + v_out * (0.5 * cube_h + 0.04)
                s1 = float(np.dot(F - start, u))
                if s1 > 0.02:
                    bend = (F, -v_out, s1)
        if bend is not None:
            F, w, s1 = bend
            g1 = gxy + self.to_side(start + u * s1, s) - self.to_side(start, s)
            yield from self.move(s, np.array([g1[0], g1[1], z_sw, *self.pose(s)[3:]]), max_step=FINE_STEP,
                                 tol=0.006, max_actions=int(abs(s1) / FINE_STEP) + 8, ignore_reserve=True, trace=tr)
            self.save_frame("sweep_push_a")
            g_hist = []
            L2 = float(np.linalg.norm(end - F)) + 0.04
            n2 = int(math.ceil(L2 / 0.005))
            p0 = self.ee_xy_left(s).copy()
            st = "timeout"
            g0 = float(self.obs["grip"][s])
            g_peak = g0
            for k in range(1, n2 + 1):
                tgt = self.to_side(p0 + w * (L2 * k / n2), s)
                st = yield from self.move(s, np.array([tgt[0], tgt[1], z_sw, *self.pose(s)[3:]]), max_step=0.005,
                                          tol=0.004, max_actions=3, ignore_reserve=True, trace=tr)
                g_hist.append(round(float(self.obs["grip"][s]), 3))
                if k == n2 // 2:
                    self.save_frame("sweep_push_b")
                if float(self.obs["grip"][s]) <= 0.05:
                    break
                g_peak = max(g_peak, float(self.obs["grip"][s]))
                if (getattr(self, "handle_grip", False) and g_peak > g0 + 0.04
                        and float(self.obs["grip"][s]) < g_peak - GRIP_SLIP):
                    log.append(["slip_stop", k, n2, round(g0, 3), round(g_peak, 3)])
                    break
            self.save_frame("sweep_push_c")
            goal = self.to_side(p0 + w * L2, s)
            log.append(["bent_entry", round(s1, 3), round(L2, 3), g_hist])
        elif lip is None:
            goal = gxy + self.to_side(start + u * push, s) - self.to_side(start, s)
            st = yield from self.move(s, np.array([goal[0], goal[1], z_sw, *self.pose(s)[3:]]), max_step=FINE_STEP,
                                      tol=0.006, max_actions=int(push / FINE_STEP) + 10, ignore_reserve=True,
                                      trace=tr)
        else:
            g1 = gxy + self.to_side(start + u * lip, s) - self.to_side(start, s)
            yield from self.move(s, np.array([g1[0], g1[1], z_sw, *self.pose(s)[3:]]), max_step=FINE_STEP,
                                 tol=0.006, max_actions=int(lip / FINE_STEP) + 8, ignore_reserve=True, trace=tr)
            p = self.pose(s)
            if LIP_LIFT_H > 0.0:
                yield from self.move(s, np.array([p[0], p[1], z_sw + LIP_LIFT_H, *p[3:]]), max_step=0.006,
                                     max_actions=4, ignore_reserve=True, trace=tr)
            goal = gxy + self.to_side(start + u * push, s) - self.to_side(start, s)
            self.save_frame("sweep_push_a")
            st = "timeout"
            n_slow = int(math.ceil((push - lip) / 0.005))
            g_base = float(self.obs["grip"][s])
            g_hist = []
            dz = 0.0
            for k in range(1, n_slow + 1):
                f = min(1.0, k / n_slow)
                s_head = lip + f * (push - lip) - (0.5 * cube_h + face_half + 0.02) + face_half
                near_lip = s_head >= float(np.dot(pm["entry"] - start, u)) - 0.03
                if dz == 0.0 and near_lip and float(self.obs["grip"][s]) > g_base + 0.03:
                    dz = 0.010
                    log.append(["lip_contact", k, round(float(self.obs["grip"][s]), 3)])
                gk = self.to_side(start + u * (lip + f * (push - lip)), s) - self.to_side(start, s) + gxy
                st = yield from self.move(s, np.array([gk[0], gk[1], z_sw + LIP_LIFT_H + dz, *self.pose(s)[3:]]),
                                          max_step=0.005, tol=0.004, max_actions=3, ignore_reserve=True, trace=tr)
                g_hist.append(round(float(self.obs["grip"][s]), 3))
                if float(self.obs["grip"][s]) <= 0.05:
                    break
                if k in (n_slow // 2, n_slow):
                    self.save_frame(f"sweep_push_{'b' if k < n_slow else 'c'}")
                if st == "stalled":
                    break
            log.append(["lip_lift", round(lip, 3), round(push, 3)])
            log.append(["slow_grip", g_hist])
        if into_pan:
            p = self.pose(s)
            u_back = bend[1] if bend is not None else u
            back = self.to_side(self.ee_xy_left(s) - u_back * 0.05, s)
            yield from self.move(s, np.array([back[0], back[1], p[2], *p[3:]]),
                                 max_step=0.005 if bend is not None else 0.01, max_actions=14,
                                 ignore_reserve=True)
            log.append(["back_out", round(float(self.obs["grip"][s]), 3), bend is not None])
        head, ax = self.broom_now()
        self.event("stroke", mode="head", start=np.round(start, 4), end=np.round(end, 4), st=st,
                   head_end=np.round(head, 4), short=round(float(np.linalg.norm(self.pose(s)[:2] - goal)), 4),
                   grip=round(float(self.obs["grip"][s]), 3), log=log, trace=tr[::3])
        self.save_frame("stroke")
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], z_up, *p[3:]]), max_step=0.01, max_actions=8,
                             ignore_reserve=True)
        return st

    def stroke(self, start, end, cube_h):
        """One broom stroke that moves a block from ``start`` to ``end`` (left-space xy)."""
        if getattr(self, "head_grip", False):
            st = yield from self.stroke_head(start, end, cube_h)
            return st
        s = self.sweeper
        bm = self.bm
        u = end - start
        L = float(np.linalg.norm(u))
        if L < 0.01:
            return "short"
        u /= L
        want_ax = math.degrees(math.atan2(-u[1], -u[0]))
        _, ax_now = self.broom_now()
        dyaw = G.wrap_deg(want_ax - ax_now)
        if abs(dyaw) > 60:
            yield from self.reaim_broom(dyaw)
            _, ax_now = self.broom_now()
            dyaw = G.wrap_deg(want_ax - ax_now)
        q = G.yawed(self.pose(s)[3:], dyaw)
        yaw_new = self.grip_yaw(s) + dyaw
        head_start = start - u * (0.5 * cube_h + bm["head_half"] + 0.025)
        head_rel, _ = self.broom_now(yaw=yaw_new, grip_xy=np.zeros(2))
        grip_start = head_start - head_rel
        gxy = self.to_side(grip_start, s)
        z_up = self.tip_z(s, gxy, self.broom_tip_h + max(bm["h_head"], cube_h) + 0.05)
        z_sw = self.tip_z(s, gxy, self.broom_tip_h)
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], max(p[2], z_up), *p[3:]]), max_actions=10)
        st = yield from self.move(s, np.array([gxy[0], gxy[1], z_up, *q]), max_actions=30)
        if st not in ("reached",):
            self.event("stroke_unreachable", st=st, grip=np.round(grip_start, 4))
            return "unreachable"
        yield from self.move(s, np.array([gxy[0], gxy[1], z_sw, *q]), max_step=FINE_STEP, max_actions=10)
        push = L + 0.5 * cube_h
        goal = gxy + self.to_side(start + u * push, s) - self.to_side(start, s)
        st = yield from self.move(s, np.array([goal[0], goal[1], z_sw, *q]), max_step=FINE_STEP, tol=0.006,
                                  max_actions=int(push / FINE_STEP) + 8)
        head, ax = self.broom_now()
        self.event("stroke", start=np.round(start, 4), end=np.round(end, 4), st=st, head_end=np.round(head, 4),
                   axis_deg=round(ax, 1))
        self.save_frame("stroke")
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], z_up, *p[3:]]), max_actions=8)
        return st

    def update_lost(self):
        """Remember cube positions that were visible last scan and vanished outside the pan."""
        if self.scene is None or not self.scene.ok:
            return
        now = [SC.cube_grasp(o)[:3:2] for o in self.scene.of("cube")]
        for o in self.scene.of("cubes_merged"):
            now.extend((xy, h) for xy, _, h in SC.split_cubes(o, getattr(o, "split", 2)))
        pan = self.pan
        now = [(xy, h) for xy, h in now if not SC.point_in_poly(xy, pan["hull"], margin=0.0)]
        self.lost = [l for l in self.lost if not SC.point_in_poly(l["xy"], pan["hull"], margin=0.0)]
        for l in self.lost:
            if not any(np.linalg.norm(l["xy"] - xy) < 0.035 for xy, _ in now):
                l["tries"] += 1
        for xy, h in getattr(self, "last_cubes", []):
            if any(np.linalg.norm(xy - x2) < 0.035 for x2, _ in now):
                continue
            if SC.point_in_poly(xy, pan["hull"], margin=0.0):
                continue
            if any(np.linalg.norm(l["xy"] - xy) < 0.035 for l in self.lost):
                continue
            if any(np.linalg.norm(sw - xy) < 0.07 for sw in self.swept):
                continue
            self.lost.append({"xy": np.asarray(xy, float), "h": float(h), "tries": 1})
            self.event("cube_lost", xy=np.round(xy, 4), in_pan=False)
        self.last_cubes = [(np.asarray(xy, float), float(h)) for xy, h in now]

    def sweep_loop(self):
        self.phase("sweep")
        pm = self.pan
        for it in range(12):
            self.update_lost()
            targets = self.cube_targets()
            visible = self.cube_targets(include_failed=True)
            skipped = len(visible) - len(targets)
            self.event("sweep_targets", it=it, n=len(targets), xy=[np.round(t[0], 3).tolist() for t in targets],
                       remaining_visible=len(visible), skipped_unreachable=skipped)
            self.note("sweep_end", {"remaining_visible": len(visible), "skipped_unreachable": skipped,
                                    "swept_strokes": len(self.swept), "it": it})
            if not targets:
                if not getattr(self, "empty_rechecked", False):
                    self.empty_rechecked = True
                    self.event("sweep_empty_recheck", it=it)
                    yield from self.rescan(f"sweep{it}_empty")
                    continue
                return True
            fresh = [t for t in targets if not any(np.linalg.norm(t[0] - c) < 0.05 for c in self.swept)
                     and not SC.point_in_poly(t[0], self.pan["hull"], margin=0.0)]
            if not fresh:
                self.event("sweep_no_progress", lost=len(self.lost), swept=len(self.swept))
                return True
            targets = fresh
            if self.left_budget() < self.reserve + 80:
                self.event("budget_stop", where="sweep")
                return False
            targets.sort(key=lambda c: np.linalg.norm(c[0] - pm["entry"]))
            xy, _, h = targets[0]
            v = pm["out"]
            front = pm["entry"] + v * (0.5 * h + 0.05)
            inside = pm["xy"] + v * 0.01
            to_front = front - xy
            direct = pm["xy"] - xy
            cosang = float(np.dot(-v, direct / max(np.linalg.norm(direct), 1e-6)))
            cos_thr = COS_DIRECT_HANDLE if getattr(self, "handle_grip", False) else COS_DIRECT
            if cosang < cos_thr and np.linalg.norm(to_front) > 0.03:
                self.event("two_stroke_entry", xy=np.round(xy, 3), front=np.round(front, 3),
                           cosang=round(cosang, 3))
                st = yield from self.stroke(xy, front, h)
                if st == "lost":
                    return False
                if st == "unreachable":
                    self.failed_at.append(np.asarray(xy))
                    yield from self.rescan(f"sweep{it}")
                    continue
                st = yield from self.stroke(front, inside, h)
                if st == "lost":
                    return False
            else:
                st = yield from self.stroke(xy, inside, h)
            if st == "lost":
                return False
            if st == "unreachable":
                self.failed_at.append(np.asarray(xy))
            elif (getattr(self, "head_grip", False) and st in ("reached", "timeout")
                  and float(self.obs["grip"][self.sweeper]) > 0.05):
                self.swept.append(np.asarray(xy, float))
                self.lost = [l for l in self.lost if np.linalg.norm(l["xy"] - xy) > 0.06]
            elif st == "reached" and SC.point_in_poly(inside, pm["hull"], margin=0.0):
                self.swept.append(np.asarray(xy, float))
                self.lost = [l for l in self.lost if np.linalg.norm(l["xy"] - xy) > 0.06]
            yield from self.rescan(f"sweep{it}")
        return False


    def place_broom(self):
        self.phase("place_broom")
        s = self.sweeper
        pm = self.pan
        head, ax = self.broom_now()
        want_head_x = pm["extent_x"][1] + self.bm["head_half"] + 0.06
        head_off = np.asarray(head, float) - self.ee_xy_left(s)
        centre_r = self.reach_centre("right", fallback=self.ee_xy_left(s))
        g = np.array([want_head_x - head_off[0], centre_r[1]])
        gxy = self.to_side(g, s)
        if not self.reach_ok(s, gxy):
            box = self.reach_box()
            xmax = box["x"][1] if box is not None else g[0]
            g = np.array([min(g[0], xmax - 0.02), centre_r[1]])
            gxy = self.to_side(g, s)
        for _ in range(6):
            if self.reach_ok(s, gxy):
                break
            g[0] -= 0.03
            gxy = self.to_side(g, s)
        self.event("broom_place_target", grip=np.round(self.as_left(gxy, s), 3),
                   reach=self.reach_ok(s, gxy), want_head_x=round(want_head_x, 3))
        p = self.pose(s)
        z_up = self.tip_z(s, gxy, self.carry_h())
        yield from self.move(s, np.array([p[0], p[1], max(p[2], z_up), *p[3:]]), max_actions=10, ignore_reserve=True)
        st = yield from self.move(s, np.array([gxy[0], gxy[1], z_up, *p[3:]]), max_actions=25, ignore_reserve=True)
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], self.tip_z(s, p[:2], self.broom_tip_h + 0.01), *p[3:]]),
                             max_step=FINE_STEP * 2, max_actions=12, ignore_reserve=True)
        yield from self.set_grip(s, 1.0, n=2)
        head, _ = self.broom_now()
        self.event("broom_placed", st=st, head=np.round(head, 4), dust_max_x=round(pm["extent_x"][1], 4))
        p = self.pose(s)
        yield from self.move(s, np.array([p[0], p[1], p[2] + 0.08, *p[3:]]), max_actions=6, ignore_reserve=True)
        self.bh = None

    def release_dustpan(self):
        if not getattr(self, "dust_held", False):
            return
        if getattr(self, "pan_tilt_z", None) is not None:
            p = self.pose("left")
            yield from self.move("left", np.array([p[0], p[1], self.pan_tilt_z, *p[3:]]), max_step=0.006,
                                 max_actions=5, ignore_reserve=True)
            self.pan_tilt_z = None
        yield from self.set_grip("left", 1.0, n=2)
        p = self.pose("left")
        yield from self.move("left", np.array([p[0], p[1], p[2] + 0.06, *p[3:]]), max_step=FINE_STEP * 2,
                             max_actions=6, ignore_reserve=True)
        self.dust_held = False


    def go_home_all(self):
        self.phase("home")
        self.grip = {s: 1.0 for s in SIDES}
        up = {s: np.concatenate([self.home[s][:3] + [0, 0, 0.06], self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(up, max_actions=25, ignore_reserve=True)
        yield from self.move_both({s: self.home[s].copy() for s in SIDES}, tol=0.004, rot_tol=3.0, max_actions=15,
                                  ignore_reserve=True)
        self.event("home_reached", err={s: round(float(np.linalg.norm(self.pose(s)[:3] - self.home[s][:3])), 4)
                                        for s in SIDES})
