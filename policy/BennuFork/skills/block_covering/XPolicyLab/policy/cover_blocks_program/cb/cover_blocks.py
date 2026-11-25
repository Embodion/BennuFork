"""cover_blocks: cover the blocks left to right with the cups, then uncover red, green, blue."""

import itertools
import os

import cv2
import numpy as np

from . import geom as G
from . import vision as V

SIDES = ("left", "right")
COLOURS = ("red", "green", "blue")

BUDGET = 800
HOME_RESERVE = 25

TRANSIT_STEP = 0.035
SLOW_STEP = 0.018
ROT_STEP_DEG = 15.0
PITCHES = (90.0, 75.0, 60.0)

PARK = (0.10, -0.04, 0.12)
CALIB_SEED = (
    (0.04, 0.00, 0.12),
    (-0.06, 0.00, 0.12),
    (0.00, 0.06, 0.22),
    (-0.06, 0.06, 0.16),
    (-0.02, 0.10, 0.28),
)
CALIB_GRID_OUT = (0.04, -0.05, -0.14)
CALIB_GRID_FWD = (0.0, 0.09, 0.18, 0.27)
N_CALIB_B = 7
FEATURE_TIP_MAX = 0.12
CALIB_CLEAR_FREE = 0.06
CALIB_CLEAR_OCC = 0.08
MIN_CALIB = 6
CALIB_RMS_MAX = 0.010

PROBE_STEP = 0.008
PROBE_LAG = 0.004

HOVER_CLEAR = 0.045
LIFT_CLEAR = 0.035
PLACE_GAP = 0.004
MAX_GRASP_TRIES = 2
ARM_SPLIT_X = -0.05
AVERAGE_ARM_MAPS = False
BLOCK_CENTRING = True
HELD_DEPTH_TOL = 0.006
HELD_LIFT_TEST = True
HELD_AMBIG_MAX = 0.03
HELD_LIFT_DZ = 0.03
CENTRE_PROBE = 0.015
CENTRE_MAX_SHIFT = 0.03
CENTRE_CONVERGED_PX = 10.0
CENTRE_MAX_SHIFT_CONVERGED = 0.07
CENTRE_MAX_SHIFT_BLOCK = 0.10
CENTRE_ITERS = 4
TABLE_PLANE_MIN_FRAC = 0.3
TABLE_SLOPE_MAX = 0.5
CUP_PROBE = True
CUP_TOP_RANGE = (0.4, 1.15)
PROBE_BOTH_ARMS = False
SHARE_CONTACT_Z = True
WRIST_TARGET_PX = (313.0, 212.0)
PIN_HEAD = True
PIN_PP_SIGMA = 20.0
PIN_MAX_MED_PX = 15.0
FEATURE_TIP_H = 0.089
PIN_CORR_JUMP = 0.06
PIN_GROW_MAX = 2.0
PARK_WHEN_SEEN_ONLY = True
WRIST_COVER_MAX_PX = 400


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


class CoverBlocksPolicy:
    budget = BUDGET

    def __init__(self, tracker=None, debug=False):
        self.tracker = tracker
        self.debug = bool(debug)
        self.reset()

    def reset(self):
        self.obs = None
        self.home = None
        self.home_grip = {s: 1.0 for s in SIDES}
        self.hold = {}
        self.grip = {s: 0.0 for s in SIDES}
        self.qdown = {}
        self.gen = None
        self.M = None
        self.calib = []
        self.park_up = 0.0
        self.fingers_px = {}
        self.tip_px = {}
        self.wrist_J = {}
        self.cup_top_h = None
        self.last_pick_xy = None
        self.last_place_xy = None
        self.tip_arm = {}
        self.z_table = {}
        self.tip = None
        self.reserve = HOME_RESERVE
        self.frames = 0
        self.raw_saved = 0
        self.depth_audits = 0
        self.memory = {}
        self.cups = []
        self.blocks = {}
        self.pin = None
        self.use_pin = False
        self.pin_meas = {"block": [], "cup": []}
        self.last_centre = None
        self.last_held = None
        self.last_place_blocked = None
        self.state = "init"


    @property
    def actions_used(self):
        return 0 if self.tracker is None else self.tracker.action_count

    def update_obs(self, obs):
        raw = obs or {}
        state = raw.get("state", {}) or {}
        vision = raw.get("vision", {}) or {}
        o = {"pose": {}, "grip": {}, "rgb": None, "depth": None, "wrist_depth": {}, "wrist_rgb": {}}
        for s in SIDES:
            p = state.get(f"{s}_ee_pose")
            o["pose"][s] = None if p is None else np.asarray(p, float).reshape(-1)[:7]
            g = state.get(f"{s}_ee_joint_state")
            o["grip"][s] = 1.0 if g is None else float(np.asarray(g, float).reshape(-1)[0])
        cam = vision.get("cam_head") if isinstance(vision, dict) else None
        if isinstance(cam, dict):
            if cam.get("color") is not None:
                o["rgb"] = np.asarray(cam["color"])[:, :, :3].astype(np.uint8)
            if cam.get("depth") is not None:
                o["depth"] = np.asarray(cam["depth"], dtype=np.float32).reshape(o["rgb"].shape[:2]
                                                                                 if o["rgb"] is not None else -1)
        for s in SIDES:
            w = vision.get(f"cam_{s}_wrist") if isinstance(vision, dict) else None
            if isinstance(w, dict) and w.get("depth") is not None:
                o["wrist_depth"][s] = np.asarray(w["depth"], dtype=np.float32)
            if isinstance(w, dict) and w.get("color") is not None:
                o["wrist_rgb"][s] = np.asarray(w["color"])[:, :, :3].astype(np.uint8)
        o["instruction"] = raw.get("instruction")
        self.obs = o
        if self.tracker is not None:
            self.tracker.tick()
        if self.depth_audits < 2 or self.actions_used % 200 == 0:
            self._audit(vision)

    def _audit(self, vision):
        self.depth_audits += 1
        cams = {}
        for name, cam in (vision or {}).items():
            if not isinstance(cam, dict):
                continue
            rec = {"keys": sorted(cam.keys())}
            d = cam.get("depth")
            if d is not None:
                a = np.asarray(d)
                fin = np.isfinite(a)
                rec.update(dtype=str(a.dtype), shape=list(a.shape), finite_frac=round(float(fin.mean()), 4),
                           positive_frac=round(float((a[fin] > 0).mean()) if fin.any() else 0.0, 4))
                if fin.any():
                    p = np.percentile(a[fin], [1, 50, 99])
                    rec.update(p1=round(float(p[0]), 4), p50=round(float(p[1]), 4), p99=round(float(p[2]), 4))
            c = cam.get("color")
            if c is not None:
                rec["rgb_shape"] = list(np.asarray(c).shape)
                rec["rgb_dtype"] = str(np.asarray(c).dtype)
            cams[name] = rec
        self.event("depth_audit", cams=cams)

    def act(self):
        if self.obs is None or any(self.obs["pose"][s] is None for s in SIDES):
            return None
        if self.home is None:
            self.home = {s: self.obs["pose"][s].copy() for s in SIDES}
            self.hold = {s: self.home[s].copy() for s in SIDES}
            self.home_grip = dict(self.obs["grip"])
            self.grip = {s: 1.0 if self.home_grip[s] > 0.5 else 0.0 for s in SIDES}
            self.note("home", {s: self.home[s].round(4).tolist() for s in SIDES})
            self.note("instruction", self.obs.get("instruction"))
            self.note("input_condition", "rgbd" if self.obs["depth"] is not None else "rgb_only")
            self.gen = self._run()
        try:
            return next(self.gen)
        except StopIteration:
            self.gen = self._idle()
            return next(self.gen)


    def note(self, key, value):
        if self.tracker is not None:
            self.tracker.note(key, value)

    def event(self, kind, **kw):
        if self.tracker is not None:
            self.tracker.event(kind, **kw)
        if self.debug:
            print(f"[cover_blocks] {self.actions_used} {kind} {kw}")

    def phase(self, name, **kw):
        self.state = name
        if self.tracker is not None:
            self.tracker.begin(name, **kw)

    def _tele_dir(self):
        return os.environ.get("WG_TELEMETRY_DIR") or os.environ.get("NSA_TELEMETRY_DIR")

    def _ep(self):
        return getattr(self.tracker, "episode_tag", None) or "ep"

    def save_frame(self, tag, overlay=None):
        d = self._tele_dir()
        if not d or self.obs is None or self.obs["rgb"] is None or self.frames >= 60:
            return
        try:
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            im = cv2.cvtColor(self.obs["rgb"], cv2.COLOR_RGB2BGR)
            if overlay is not None:
                im = overlay(im)
            cv2.imwrite(os.path.join(out, f"{self._ep()}_{self.actions_used:04d}_{tag}.jpg"), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            self.frames += 1
        except Exception as exc:
            print(f"[cover_blocks] frame save failed: {exc}")

    def save_raw(self, tag):
        d = self._tele_dir()
        if not d or self.obs is None or self.obs["depth"] is None or self.raw_saved >= 48:
            return
        try:
            out = os.path.join(d, "raw")
            os.makedirs(out, exist_ok=True)
            extra = {}
            for s in SIDES:
                extra[f"pose_{s}"] = self.obs["pose"][s]
                if s in self.obs["wrist_depth"]:
                    extra[f"wrist_depth_{s}"] = self.obs["wrist_depth"][s].astype(np.float16)
            np.savez_compressed(os.path.join(out, f"{self._ep()}_{self.actions_used:04d}_{tag}.npz"),
                                rgb=self.obs["rgb"], depth=self.obs["depth"], **extra)
            self.raw_saved += 1
        except Exception as exc:
            print(f"[cover_blocks] raw save failed: {exc}")

    def _save_pair(self, rgb_a, dep_a, rgb_b, dep_b):
        d = self._tele_dir()
        if not d:
            return
        try:
            out = os.path.join(d, "raw")
            os.makedirs(out, exist_ok=True)
            np.savez_compressed(os.path.join(out, f"{self._ep()}_{self.actions_used:04d}_toggle.npz"),
                                rgb_a=rgb_a, depth_a=dep_a, rgb_b=rgb_b, depth_b=dep_b,
                                pose_left=self.pose("left"), pose_right=self.pose("right"),
                                grip_left=self.grip["left"], grip_right=self.grip["right"])
            self.raw_saved += 1
        except Exception as exc:
            print(f"[cover_blocks] toggle save failed: {exc}")


    def _action(self, setpoints):
        act = {}
        for s in SIDES:
            p = setpoints.get(s)
            if p is None:
                p = self.hold[s]
            act[f"{s}_ee_pose"] = np.asarray(p, float)
            act[f"{s}_ee_joint_state"] = np.array([float(np.clip(self.grip[s], 0, 1))])
        return act

    def pose(self, s):
        return self.obs["pose"][s]

    def left_budget(self):
        return BUDGET - self.actions_used

    def _step_toward(self, s, goal, max_step, rot_step=ROT_STEP_DEG):
        cur = self.pose(s)
        d = goal[:3] - cur[:3]
        n = float(np.linalg.norm(d))
        if n > max_step:
            d = d / n * max_step
        ang = G.q_angle_deg(cur[3:], goal[3:])
        t = 1.0 if ang <= rot_step else rot_step / ang
        q = G.q_slerp(cur[3:], goal[3:], t)
        return np.concatenate([cur[:3] + d, q])

    def move_reach(self, s, goal, max_step=TRANSIT_STEP, tol=0.006, max_actions=30, min_h=None):
        """Move to ``goal``; if the arm stalls short of it only in height (xy on target), accept the reached pose when its fingertip is still at least ``min_h`` above the table."""
        st = yield from self.move(s, goal, max_step=max_step, tol=tol, max_actions=max_actions)
        if st == "stalled" and min_h is not None:
            xy_err = float(np.linalg.norm(self.pose(s)[:2] - goal[:2]))
            if xy_err <= 0.006 and self.tip_h(s) >= min_h:
                self.hold[s] = self.pose(s).copy()
                self.event("reach_low", side=s, goal_h=round(float(goal[2] - self.z_contact(s)), 4),
                           at_h=round(self.tip_h(s), 4))
                return "reached_low"
        return st

    def move(self, s, goal, max_step=TRANSIT_STEP, tol=0.004, rot_tol=4.0, max_actions=40, settle=False):
        """Servo arm ``s`` to ``goal``; the other arm holds.  Returns 'reached'/'stalled'/'timeout'/'budget'."""
        goal = np.asarray(goal, float)
        self.hold[s] = goal.copy()
        stall = 0
        prev = None
        for _ in range(max_actions):
            if self.left_budget() <= self.reserve:
                return "budget"
            cur = self.pose(s)
            err = float(np.linalg.norm(goal[:3] - cur[:3]))
            rerr = G.q_angle_deg(cur[3:], goal[3:])
            moved = None if prev is None else float(np.linalg.norm(cur[:3] - prev[:3]))
            if err <= tol and rerr <= rot_tol and (not settle or (moved is not None and moved < 0.001)):
                return "reached"
            if moved is not None and moved < 0.0008 and (err > tol or rerr > rot_tol):
                stall += 1
                if stall >= 3:
                    self.event("stall", side=s, goal=goal[:3].round(4), at=cur[:3].round(4), err=round(err, 4),
                               rerr=round(rerr, 1))
                    return "stalled"
            else:
                stall = 0
            prev = cur.copy()
            yield self._action({s: self._step_toward(s, goal, max_step)})
        return "timeout"

    def move_both(self, goals, max_step=TRANSIT_STEP, tol=0.006, rot_tol=5.0, max_actions=25, settle=False):
        """Servo both arms at once.  Returns {side: reached?}."""
        goals = {s: np.asarray(g, float) for s, g in goals.items()}
        for s, g in goals.items():
            self.hold[s] = g.copy()
        prev = None
        stall = 0
        for _ in range(max_actions):
            if self.left_budget() <= self.reserve:
                break
            errs = {s: (float(np.linalg.norm(goals[s][:3] - self.pose(s)[:3])),
                        G.q_angle_deg(self.pose(s)[3:], goals[s][3:])) for s in goals}
            cur = {s: self.pose(s).copy() for s in goals}
            moved = None if prev is None else max(float(np.linalg.norm(cur[s][:3] - prev[s][:3])) for s in goals)
            if all(e <= tol and r <= rot_tol for e, r in errs.values()) and (not settle or (moved is not None
                                                                                          and moved < 0.001)):
                break
            if moved is not None and moved < 0.0008:
                stall += 1
                if stall >= 3:
                    break
            else:
                stall = 0
            prev = cur
            yield self._action({s: self._step_toward(s, goals[s], max_step) for s in goals})
        return {s: float(np.linalg.norm(goals[s][:3] - self.pose(s)[:3])) <= max(tol, 0.012)
                and G.q_angle_deg(self.pose(s)[3:], goals[s][3:]) <= max(rot_tol, 6.0) for s in goals}

    def wait(self, n=1):
        for _ in range(n):
            yield self._action({})

    def _idle(self):
        while True:
            yield self._action({})


    def out_sign(self, s):
        return -1.0 if s == "left" else 1.0

    def rel_pose(self, s, outward, forward, up):
        h = self.home[s]
        return np.array([h[0] + self.out_sign(s) * outward, h[1] + forward, h[2] + up, *self.qdown[s]])

    def park_pose(self, s):
        o, f, u = PARK
        return self.rel_pose(s, o, f, u + getattr(self, "park_up", 0.0))

    def ee_for(self, s, xy, tip_h):
        """ee pose putting arm ``s``'s fingertips at table-height ``tip_h`` above ``xy``."""
        return np.array([xy[0], xy[1], self.z_contact(s) + tip_h, *self.qdown[s]])

    def z_contact(self, s):
        return self.z_table[s] + self.tip_arm.get(s, self.tip)

    def tip_h(self, s):
        return float(self.pose(s)[2] - self.z_contact(s))


    def head(self):
        return self.obs["rgb"], self.obs["depth"]

    def ee_map(self, s="left"):
        return V.ee_space(self.M[s], self.obs["depth"])

    def robot_mask(self, E):
        """Pixels on the arms: within a capsule from behind home to the current ee (xy), above the table."""
        h = E[:, :, 2] - self.z_table["left"]
        m = np.zeros(h.shape, bool)
        for s in SIDES:
            off = self.M["left"][:, 3] - self.M[s][:, 3]
            a = self.home[s][:2] + off[:2] + np.array([0.0, -0.20])
            b = self.pose(s)[:2] + off[:2]
            p = E[:, :, :2]
            ab = b - a
            t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
            dist = np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)
            m |= np.isfinite(dist) & (dist < 0.075) & (h > 0.02)
        return m

    def perceive(self, tag):
        """Blocks and cups from the current head frame (arms should be parked)."""
        rgb, dep = self.head()
        if rgb is None or dep is None or self.M is None:
            return None
        E = self.ee_map("left")
        zt = self.z_table["left"]
        rmask = self.robot_mask(E)
        objs = V.find_objects(rgb, E, zt, robot_mask=rmask)
        blocks, cups = V.classify(objs)
        self.pin_locate(rgb, dep, objs)
        self.event("perceive", tag=tag, n_objs=len(objs), objs=[V.describe(o) for o in objs],
                   blocks={c: V.describe(o) for c, o in blocks.items()}, cups=[V.describe(o) for o in cups],
                   pin={"blocks": {c: self._pin_desc(o) for c, o in blocks.items()},
                        "cups": [self._pin_desc(o) for o in cups]} if self.pin is not None else None)
        self.save_frame(tag, self._overlay(objs))
        self.save_raw(tag)
        return {"objs": objs, "blocks": blocks, "cups": cups, "E": E, "rgb": rgb, "dep": dep}


    def fit_pin(self):
        """Pixel-only pinhole camera from this episode's toggle points (both arms, one ee frame)."""
        pts = list(self.calib)
        if pts:
            med = float(np.median([p["area"] for p in pts]))
            pts = [p for p in pts if p["area"] >= 0.3 * med]
        rgb = self.obs["rgb"]
        if not PIN_HEAD or rgb is None or len(pts) < 8:
            self.event("pin_fit", ok=False, n=len(pts))
            return
        fit = G.fit_pinhole([p["ee"] for p in pts], [p["px"] for p in pts], (rgb.shape[1], rgb.shape[0]),
                            pp_sigma=PIN_PP_SIGMA)
        ok = fit is not None and float(np.median(fit["res"])) <= PIN_MAX_MED_PX
        self.event("pin_fit", ok=bool(ok), n=len(pts),
                   f=None if fit is None else round(fit["f"], 1),
                   pp=None if fit is None else [round(x, 1) for x in fit["pp"]],
                   C=None if fit is None else np.round(fit["C"], 4),
                   res_med=None if fit is None else round(float(np.median(fit["res"])), 2),
                   res_max=None if fit is None else round(float(np.max(fit["res"])), 2))
        self.pin = fit if ok else None

    def pin_zt(self):
        """Table plane in the pinhole's ee-space: the fingertip contact height less the feature height."""
        if self.tip is None:
            return None
        return self.z_contact("left") - FEATURE_TIP_H

    def pin_locate(self, rgb, dep, objs):
        """Table-level xy ('pxy', shared ee frame) and top height ('ph') of each detection."""
        zt = self.pin_zt() if self.pin is not None else None
        if zt is None:
            return
        P = self.pin["P"]
        C, rays = G.pin_rays(P, rgb.shape)
        sils = [V.silhouette(rgb, o["mask"], o["colour"]) for o in objs]
        union = np.zeros(rgb.shape[:2], bool)
        for s in sils:
            if s is not None:
                union |= s
        for o, s in zip(objs, sils):
            o["pxy"] = o["ph"] = None
            if s is None:
                continue
            others = cv2.dilate((union & ~s).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            if o["colour"] is not None:
                r = V.table_xy_block(P, s, zt, C, others)
            else:
                r = V.table_xy_cup(P, s, zt, others) if s.sum() <= PIN_GROW_MAX * max(int(o["mask"].sum()), 1) else None
            h = V.heights_pin(C, rays, dep, s, union & ~s, zt)
            if r is not None:
                o["pxy"], o["psize"] = np.asarray(r[0], float), r[1]
            if h is not None:
                o["ph"] = h[0]

    @staticmethod
    def _pin_desc(o):
        p = o.get("pxy")
        return {"pxy": None if p is None else np.round(p, 4).tolist(),
                "ph": None if o.get("ph") is None else round(o["ph"], 4),
                "size": None if o.get("psize") is None else round(o["psize"], 4)}

    def pin_corr(self, kind):
        """Running translation from the pinhole positions to where the wrist servo / grasp found them."""
        ms = self.pin_meas[kind] or self.pin_meas["block"] or self.pin_meas["cup"]
        return np.mean(ms, axis=0) if ms else np.zeros(2)

    def pin_measure(self, kind, o, found_xy, tag):
        if not self.use_pin or o.get("pxy") is None or found_xy is None:
            return
        m = np.asarray(found_xy, float)[:2] - o["pxy"]
        cur = self.pin_corr(kind) if (self.pin_meas[kind] or self.pin_meas["block"] or self.pin_meas["cup"]) else None
        used = cur is None or float(np.linalg.norm(m - cur)) <= PIN_CORR_JUMP
        if used:
            self.pin_meas[kind].append(m)
        self.event("pin_corr", obj=kind, tag=tag, meas=np.round(m, 4), used=bool(used),
                   corr={k: np.round(self.pin_corr(k), 4) for k in ("block", "cup")})

    def loc(self, o, kind):
        """Manipulation xy of a detection in the (shared) ee frame: pinhole position + correction."""
        return o["pxy"] + self.pin_corr(kind)

    def hgt(self, o):
        return o["ph"] if self.use_pin and o.get("ph") is not None else o["h"]

    def _overlay(self, objs):
        def f(im):
            for o in objs:
                u, v = o["px"].astype(int)
                col = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0)}.get(o["colour"], (255, 255, 255))
                cv2.circle(im, (int(u), int(v)), 6, col, 2)
                cv2.putText(im, f"{o['h'] * 100:.1f}", (int(u) + 7, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
            return im
        return f

    def to_arm(self, s, xy, h=0.04):
        """A point measured in the left-arm map frame (``h`` above the table) -> arm ``s``'s ee frame.

        The point is projected back to its camera feature with the left map and re-mapped
        with arm ``s``'s map, so per-arm linear parts are handled, not only offsets.
        """
        xy = np.asarray(xy, float)
        if s == "left":
            return xy
        g = G.project(self.M["left"], [xy[0], xy[1], self.z_table["left"] + h])
        if g is None:
            off = self.M[s][:, 3] - self.M["left"][:, 3]
            return xy + off[:2]
        return G.apply_map(self.M[s], g[:2], g[2])[:2]

    def finger_mask(self, s):
        """Wrist-image pixels covered by the fingers, measured by toggling the gripper in place.

        Pixels whose depth changes by more than 1 cm between open and closed are finger
        pixels in one of the two states; dilated so finger edges are excluded too.  The
        gripper is left open.  Measured once per arm.
        """
        if s in self.fingers_px:
            return self.fingers_px[s]
        self.grip[s] = 0.0
        yield from self.wait(2)
        a = self.obs["wrist_depth"].get(s)
        self.grip[s] = 1.0
        yield from self.wait(2)
        b = self.obs["wrist_depth"].get(s)
        if a is None or b is None:
            return None
        ch = np.abs(a.astype(np.float64) - b.astype(np.float64)) > 0.01
        near = np.isfinite(b) & (b > 0.0) & (b < np.nanpercentile(b, 2) + 0.01)
        m = cv2.dilate((ch | near).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        self.fingers_px[s] = m
        self.event("finger_mask", side=s, frac=round(float(m.mean()), 3))
        self._save_wrist(s, "finger_open")
        return m

    def wrist_relief(self, s):
        """Wrist depth regions standing out from their surroundings: (labels, stats, centroids, relief mask)."""
        d = self.obs["wrist_depth"].get(s)
        if d is None:
            return None
        d = d.astype(np.float64)
        ok = np.isfinite(d) & (d > 0.02)
        if ok.sum() < 100:
            return None
        df = np.where(ok, d, float(np.median(d[ok]))).astype(np.float32)
        bg = cv2.blur(cv2.medianBlur(df, 5), (121, 121))
        m = ok & ((bg - df) > 0.02)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        return n, lab, st, cen

    def wrist_tips(self, s):
        """Image midpoint of the two open fingertips (top ends of the bottom-edge finger regions)."""
        r = self.wrist_relief(s)
        if r is None:
            return None
        n, lab, st, cen = r
        h, w = lab.shape
        tips = []
        for i in range(1, n):
            x0, y0, ww, hh, area = st[i]
            if area < 0.005 * h * w or y0 + hh < h - 1 or y0 < h * 0.3:
                continue
            vs, us = np.nonzero(lab == i)
            top = vs.min()
            sel = vs <= top + 6
            tips.append((float(us[sel].mean()), float(top)))
        if len(tips) < 2:
            return None
        tips.sort()
        a, b = tips[0], tips[-1]
        return np.array([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0])

    def wrist_cup(self, s):
        """Cup top in the wrist depth image: the largest raised region not touching the image border."""
        r = self.wrist_relief(s)
        if r is None:
            return None
        n, lab, st, cen = r
        h, w = lab.shape
        best = None
        for i in range(1, n):
            x0, y0, ww, hh, area = st[i]
            if area < 0.005 * h * w:
                continue
            if x0 <= 1 or y0 <= 1 or x0 + ww >= w - 1 or y0 + hh >= h - 1:
                continue
            if best is None or area > best[1]:
                best = (np.array(cen[i], float), int(area))
        return best

    def wrist_block(self, s, colour):
        """Block of ``colour`` in the wrist RGB image: largest colour region not touching the border."""
        im = self.obs["wrist_rgb"].get(s)
        if im is None:
            return None
        m = V.colour_mask(V.hsv(im), colour).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        h, w = m.shape
        best = None
        for i in range(1, n):
            x0, y0, ww, hh, area = st[i]
            if area < 150 or x0 <= 1 or y0 <= 1 or x0 + ww >= w - 1 or y0 + hh >= h - 1:
                continue
            if best is None or area > best[1]:
                best = (np.array(cen[i], float), int(area))
        return best

    def wrist_target(self, s):
        """Wrist-image pixel the target (cup or block top) should sit at, 4 cm below the hovering fingertips."""
        return np.array(WRIST_TARGET_PX, float)

    def probe_cup_top(self, s, xy, head_h):
        """Closed fingers descend on the centred cup until the reported pose stops following.

        Returns the cup-top height above the table (fingertip contact reference) or None.
        The cups are identical covers (public task description), so one probe per episode
        serves every later grasp; head-map heights stay in use for head-map checks.
        """
        q = self.qdown[s]
        self.grip[s] = 0.0
        yield from self.wait(3)
        start = self.tip_h(s)
        top = None
        for _ in range(30):
            cur = self.pose(s)
            cmd = np.array([xy[0], xy[1], cur[2] - PROBE_STEP, *q])
            self.hold[s] = cmd
            yield self._action({s: cmd})
            new = self.pose(s)
            if cur[2] - new[2] < PROBE_LAG and np.linalg.norm(new[:2] - xy) < 0.01:
                cmd = np.array([xy[0], xy[1], new[2] - PROBE_STEP, *q])
                self.hold[s] = cmd
                yield self._action({s: cmd})
                new2 = self.pose(s)
                if new[2] - new2[2] < PROBE_LAG:
                    top = float(min(new[2], new2[2]) - self.z_contact(s))
                    break
            if self.tip_h(s) < 0.01 or self.left_budget() <= self.reserve:
                break
        ok = top is not None and CUP_TOP_RANGE[0] * head_h < top < CUP_TOP_RANGE[1] * head_h
        self.event("cup_top_probe", side=s, top=None if top is None else round(top, 4), head_h=round(head_h, 4),
                   ok=bool(ok), start_h=round(start, 4), end_h=round(self.tip_h(s), 4))
        back = (top if ok else head_h) + 0.04
        yield from self.move(s, self.ee_for(s, xy, back), max_step=SLOW_STEP, tol=0.006, max_actions=10)
        self.grip[s] = 1.0
        yield from self.wait(2)
        return top if ok else None

    def centre_on_cup(self, s, xy, tip_h, tag="cup"):
        """Centre the cup top between the open fingers with the wrist camera; returns the corrected xy."""
        return (yield from self.centre_wrist(s, xy, tip_h, lambda: self.wrist_cup(s), tag))

    def centre_wrist(self, s, xy, tip_h, detect, tag, max_conv=CENTRE_MAX_SHIFT_CONVERGED):
        """Servo arm ``s`` at fingertip height ``tip_h`` until ``detect()`` sits at the fingertip midpoint.

        The pixel->ee Jacobian is measured once per arm by two 1.5 cm probe moves (the
        gripper orientation is fixed, and hovers keep the same height above the target
        surface) and kept only if both probes saw the target with a similar area and the
        Jacobian is well conditioned.  No camera intrinsics are used.
        """
        xy = np.asarray(xy, float).copy()
        start = xy.copy()
        actual = self.pose(s)[:2].copy()
        if float(np.linalg.norm(actual - xy)) > 0.003:
            self.event("centre_from_actual", side=s, tag=tag, commanded=np.round(xy, 4), actual=np.round(actual, 4))
            xy = actual
        base = xy.copy()
        if s not in self.tip_px:
            yield from self.finger_mask(s)
            t = self.wrist_tips(s)
            self.tip_px[s] = t
            self.event("wrist_tips", side=s, tip_mid=None if t is None else np.round(t, 1))
        self._save_wrist(s, f"hover_{tag}")
        self.last_centre = {"tag": tag, "status": "no_target", "converged": False}
        c0 = detect()
        if c0 is None:
            self.event("centre_no_target", side=s, tag=tag)
            return xy
        J = self.wrist_J.get(s)
        if J is None:
            J = np.zeros((2, 2))
            ok = True
            for k, dxy in enumerate((np.array([CENTRE_PROBE, 0.0]), np.array([0.0, CENTRE_PROBE]))):
                yield from self.move(s, self.ee_for(s, xy + dxy, tip_h), max_step=SLOW_STEP * 0.5, tol=0.002,
                                     max_actions=8, settle=True)
                c1 = detect()
                moved = self.pose(s)[:2] - (self.ee_for(s, xy, tip_h)[:2])
                if c1 is None or abs(float(moved[k])) < 0.5 * CENTRE_PROBE or not (0.6 < c1[1] / c0[1] < 1.6):
                    ok = False
                else:
                    J[:, k] = (c1[0] - c0[0]) / float(moved[k])
                yield from self.move(s, self.ee_for(s, xy, tip_h), max_step=SLOW_STEP * 0.5, tol=0.002,
                                     max_actions=8, settle=True)
            norms = np.linalg.norm(J, axis=0)
            cond = np.linalg.cond(J) if ok and np.all(norms > 0) else np.inf
            ok = ok and np.all((norms > 500) & (norms < 20000)) and cond < 4.0
            self.event("wrist_jacobian", side=s, ok=bool(ok), J=np.round(J, 1), cond=round(float(cond), 2))
            if not ok:
                self.last_centre["status"] = "no_jacobian"
                return xy
            self.wrist_J[s] = J
            c0 = detect()
            if c0 is None:
                return xy
        target = self.wrist_target(s)
        for it in range(CENTRE_ITERS):
            c = detect() if it else c0
            if c is None:
                break
            err_px = target - c[0]
            self.event("centre_iter", side=s, tag=tag, it=it, px=np.round(c[0], 1), err_px=np.round(err_px, 1))
            if np.linalg.norm(err_px) < 6.0:
                break
            step = np.linalg.solve(J, err_px)
            n = float(np.linalg.norm(step))
            if n > 0.02:
                step = step / n * 0.02
            xy = xy + step
            yield from self.move(s, self.ee_for(s, xy, tip_h), max_step=SLOW_STEP * 0.5, tol=0.002,
                                 max_actions=8, settle=True)
        shift = xy - start
        cf = detect()
        res_px = None if cf is None else float(np.linalg.norm(target - cf[0]))
        converged = (cf is not None and res_px < CENTRE_CONVERGED_PX and 0.5 < cf[1] / c0[1] < 2.0)
        cap = max_conv if converged else CENTRE_MAX_SHIFT
        self.event("centre_final", side=s, tag=tag, res_px=None if res_px is None else round(res_px, 1),
                   converged=bool(converged), shift=np.round(shift, 4), cap=cap)
        if float(np.linalg.norm(xy - base)) > cap:
            self.event("centre_rejected", side=s, tag=tag, shift=np.round(shift, 4))
            self.last_centre = {"tag": tag, "status": "rejected", "converged": bool(converged)}
            self._save_wrist(s, f"rejected_{tag}")
            yield from self.move(s, self.ee_for(s, start, tip_h), max_step=SLOW_STEP * 0.5, tol=0.002,
                                 max_actions=8, settle=True)
            return start
        self.event("centred", side=s, tag=tag, shift=np.round(shift, 4))
        self.last_centre = {"tag": tag, "status": "centred", "converged": bool(converged), "xy": xy.copy()}
        return xy

    def _save_wrist(self, s, tag):
        d = self._tele_dir()
        if not d or self.raw_saved >= 60:
            return
        try:
            out = os.path.join(d, "raw")
            os.makedirs(out, exist_ok=True)
            extra = {}
            if s in self.obs["wrist_rgb"]:
                extra["wrist_rgb"] = self.obs["wrist_rgb"][s]
            np.savez_compressed(os.path.join(out, f"{self._ep()}_{self.actions_used:04d}_wrist_{s}_{tag}.npz"),
                                wrist_depth=self.obs["wrist_depth"][s].astype(np.float16), pose=self.pose(s), **extra)
            self.raw_saved += 1
        except Exception as exc:
            print(f"[cover_blocks] wrist save failed: {exc}")

    def wrist_center_depth(self, s):
        d = self.obs["wrist_depth"].get(s)
        if d is None:
            return None
        h, w = d.shape[:2]
        c = d[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)]
        c = c[np.isfinite(c) & (c > 0)]
        return None if c.size < 20 else float(np.median(c))


    def start_view(self):
        """Lift both arms and pitch them down; the steepest followed pitch is kept."""
        self.phase("start_view")
        for s in SIDES:
            self.grip[s] = 0.0
        lift = {s: np.array([*(self.home[s][:3] + [0, 0, PARK[2]]), *self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(lift, max_actions=10)
        pending = list(SIDES)
        for pitch in PITCHES:
            goals = {s: np.array([*(self.home[s][:3] + [0, 0, PARK[2]]), *G.down_quat(self.home[s][3:], pitch)])
                     for s in pending}
            yield from self.move_both(goals, max_actions=14)
            yield self._action({})
            for s in list(pending):
                err = G.q_angle_deg(self.pose(s)[3:], goals[s][3:])
                self.event("pitch_try", side=s, pitch=pitch, rot_err=round(err, 1))
                if err <= 6.0:
                    self.qdown[s] = goals[s][3:]
                    self.note(f"pitch_{s}", pitch)
                    pending.remove(s)
            if not pending:
                break
        if pending:
            return False
        yield from self.move_both({s: self.park_pose(s) for s in SIDES}, max_actions=12)
        return True

    def toggle_both(self):
        """Toggle both grippers while the arms are still; returns {side: feature} for the arms seen."""
        rgb_a, dep_a = self.head()
        for s in SIDES:
            self.grip[s] = 1.0 - self.grip[s]
        yield self._action({})
        yield self._action({})
        rgb_b, dep_b = self.head()
        if dep_a is None or dep_b is None:
            return {}
        if self.raw_saved < 30:
            self._save_pair(rgb_a, dep_a, rgb_b, dep_b)
        blobs = V.changed_features(rgb_a, rgb_b, dep_a, dep_b)
        mid_u = rgb_a.shape[1] / 2.0
        pred = {}
        if self.M is not None:
            for s in SIDES:
                g = G.project(self.M[s], self.pose(s)[:3])
                if g is not None:
                    pred[s] = g[:2]
        groups = {s: [] for s in SIDES}
        for b in blobs:
            if len(pred) == 2:
                dist = {s: float(np.linalg.norm(b["px"] - pred[s])) for s in SIDES}
                s = min(dist, key=dist.get)
                if dist[s] < 90.0:
                    groups[s].append(b)
            else:
                groups["left" if b["px"][0] < mid_u else "right"].append(b)
        found = {}
        for s, bs in groups.items():
            if not bs:
                continue
            w = np.array([b["area"] for b in bs], float)
            f = (np.array([b["feat"] for b in bs]) * w[:, None]).sum(0) / w.sum()
            found[s] = {"px": f[:2] / f[2], "d": float(f[2]), "area": int(w.sum()), "feat": f, "n_blobs": len(bs)}
        return found

    def calibrate(self):
        self.phase("calibrate")
        pts = []
        poses = [(f"a{k}", {s: self.rel_pose(s, *p) for s in SIDES}) for k, p in enumerate(CALIB_SEED)]
        yield from self._collect(poses, pts)
        coarse = self._fit(pts, final=False, shared_only=True)
        if coarse is None:
            self.event("calib_coarse_failed", n=len(pts))
            self.calib = pts
            return self._fit(pts, final=True) is not None
        yield from self.move_both({s: self.park_pose(s) for s in SIDES}, tol=0.01, max_actions=12, settle=True)
        poses = self.plan_calib_poses(coarse, pts)
        yield from self._collect(poses, pts)
        self.calib = pts
        return self._fit(pts, final=True) is not None

    def _collect(self, poses, pts):
        for tag, goals in poses:
            if self.left_budget() < 450:
                break
            ok = yield from self.move_both(goals, tol=0.006, max_actions=14, settle=True)
            yield self._action({})
            at = {s: self.pose(s)[:3].copy() for s in SIDES}
            found = yield from self.toggle_both()
            for s, feat in found.items():
                moved = float(np.linalg.norm(self.pose(s)[:3] - at[s]))
                if moved > 0.002:
                    self.event("calib_moving", side=s, k=tag, moved=round(moved, 4))
                    continue
                pts.append({"side": s, "px": feat["px"], "d": feat["d"], "ee": at[s], "k": tag, "area": feat["area"]})
                self.event("calib_point", side=s, k=tag, px=np.round(feat["px"], 1), d=round(feat["d"], 4),
                           ee=np.round(at[s], 4), area=feat["area"], reached=bool(ok.get(s)))

    @staticmethod
    def bounded_calib_height(proposed, observed_points, index):
        """Use attained EE heights when the coarse map proposes an unsupported height.

        This is an episode-local fallback, not a camera/table-height prior.
        Keeping two observed levels preserves depth variation for the final fit.
        """
        heights = np.asarray([p["ee"][2] for p in observed_points], dtype=float)
        heights = heights[np.isfinite(heights)]
        if not len(heights):
            return proposed
        ceiling = float(np.max(heights))
        if np.isfinite(proposed) and proposed <= ceiling + 0.005:
            return proposed
        return float(np.percentile(heights, 100 if index % 2 == 0 else 75))

    def plan_calib_poses(self, Ms, observed_points=()):
        """Phase-B poses from the head RGB-D scene measured with the coarse map.

        For each grid cell (both arms, mirrored) the 95th-percentile height above the table
        within 8 cm of the cell is read from the depth image.  A free cell gets a low pose
        (feature-tip bound + 6 cm above the table), an occupied or unseen one a pose that
        clears the measured top by the same bound + 8 cm.  Cells are taken farthest-first
        for spread, alternating two heights for depth variety.
        """
        E = V.ee_space(Ms["left"], self.obs["depth"])
        zt = V.table_height(E)
        if zt is None:
            self.event("calib_plan_no_table")
            zt = float(np.nanmedian(E[:, :, 2]))
        off = {s: Ms[s][:2, 3] - Ms["left"][:2, 3] for s in SIDES}
        cells = []
        for o in CALIB_GRID_OUT:
            for f in CALIB_GRID_FWD:
                tops = []
                for s in SIDES:
                    xy = self.rel_pose(s, o, f, 0.0)[:2]
                    tops.append(V.column_profile(E, zt, xy - off[s], 0.08))
                seen = all(t is not None for t in tops)
                top = max([t for t in tops if t is not None], default=None)
                free = seen and top < 0.015
                if free:
                    ee_z = zt + FEATURE_TIP_MAX + CALIB_CLEAR_FREE
                else:
                    ee_z = zt + max(top if top is not None else 0.30, 0.0) + FEATURE_TIP_MAX + CALIB_CLEAR_OCC
                cells.append({"o": o, "f": f, "free": free, "top": top, "ee_z": ee_z})
        chosen = []
        pool = list(cells)
        while pool and len(chosen) < N_CALIB_B:
            if not chosen:
                c = max(pool, key=lambda c: (c["free"], c["f"]))
            else:
                c = max(pool, key=lambda c: min(np.hypot(c["o"] - d["o"], c["f"] - d["f"]) for d in chosen))
            pool.remove(c)
            chosen.append(c)
        poses = []
        for k, c in enumerate(chosen):
            proposed_z = c["ee_z"] + (0.06 if k % 2 else 0.0)
            z = self.bounded_calib_height(proposed_z, observed_points, k)
            if z != proposed_z:
                self.event("calib_height_fallback", k=f"b{k}",
                           proposed_z=float(proposed_z) if np.isfinite(proposed_z) else None,
                           attained_seed_z=float(z))
            goals = {}
            for s in SIDES:
                g = self.rel_pose(s, c["o"], c["f"], 0.0)
                g[2] = z
                goals[s] = g
            poses.append((f"b{k}", goals))
        self.event("calib_plan", z_table_coarse=round(zt, 4),
                   cells=[{"o": c["o"], "f": c["f"], "free": c["free"],
                           "top": None if c["top"] is None else round(c["top"], 4), "ee_z": round(c["ee_z"], 4)}
                          for c in cells],
                   chosen=[(c["o"], c["f"]) for c in chosen])
        return poses

    def _fit(self, pts, final=True, shared_only=False):
        """Fit the depth->ee maps."""
        if pts:
            med = float(np.median([p["area"] for p in pts]))
            small = [p for p in pts if p["area"] < 0.3 * med]
            if small:
                self.event("calib_small_blobs", dropped=[f"{p['side'][0]}{p['k']}" for p in small], median_area=med)
            pts = [p for p in pts if p["area"] >= 0.3 * med]
        sides = {p["side"] for p in pts}
        if len(pts) < MIN_CALIB or sides != set(SIDES):
            self.event("calib_insufficient", final=final, n=len(pts), sides=sorted(sides))
            return None

        def args(ps):
            return ([p["px"] for p in ps], [p["d"] for p in ps], [p["ee"] for p in ps], [p["side"] for p in ps])

        def fit_kind(kind, ps):
            if kind == "shared":
                return G.fit_depth_map_robust(*args(ps), min_keep=min(7, len(ps)))
            return G.fit_depth_map_per_group(*args(ps))

        kinds = ["shared"]
        if not shared_only and all(sum(p["side"] == s for p in pts) >= 7 for s in SIDES):
            kinds.append("per_arm")
        holdout = {}
        if len(kinds) > 1:
            train, test = [], []
            for s in SIDES:
                ps = sorted([p for p in pts if p["side"] == s], key=lambda p: -p["ee"][1])
                n_out = max(2, int(round(0.3 * len(ps))))
                test += ps[:n_out]
                train += ps[n_out:]
            for kind in kinds:
                Mt = fit_kind(kind, train)[0]
                if Mt is None or set(Mt) != set(SIDES):
                    continue
                err = [float(np.linalg.norm(G.apply_map(Mt[p["side"]], p["px"], p["d"]) - p["ee"])) for p in test]
                holdout[kind] = float(np.median(err))
        cands = []
        for kind in kinds:
            Ms, rms, keep = fit_kind(kind, pts)
            if Ms is not None and set(Ms) == set(SIDES):
                cands.append((kind, Ms, rms, keep))
        if not cands:
            return None
        if holdout:
            kind, Ms, rms, keep = min([c for c in cands if c[0] in holdout] or cands,
                                      key=lambda c: holdout.get(c[0], np.inf))
        else:
            kind, Ms, rms, keep = min(cands, key=lambda c: c[2])
        self.event("calib_fit", final=final, fit=kind, n=len(pts), kept=int(keep.sum()), rms=round(rms, 5),
                   cands={c[0]: round(c[2], 5) for c in cands},
                   holdout_med={k: round(v, 5) for k, v in holdout.items()},
                   dropped=[f"{pts[i]['side'][0]}{pts[i]['k']}" for i in np.nonzero(~keep)[0]],
                   M_left=np.round(Ms["left"], 5), M_right=np.round(Ms["right"], 5))
        if not final:
            return Ms
        if rms > CALIB_RMS_MAX:
            return None
        if kind == "per_arm" and AVERAGE_ARM_MAPS:
            A = 0.5 * (Ms["left"][:, :3] + Ms["right"][:, :3])
            for side in SIDES:
                ps = [p for p in pts if p["side"] == side]
                F = np.array([[p["px"][0] * p["d"], p["px"][1] * p["d"], p["d"]] for p in ps])
                t = np.median(np.array([p["ee"] for p in ps]) - F @ A.T, axis=0)
                Ms[side] = np.concatenate([A, t[:, None]], axis=1)
            res = [float(np.linalg.norm(G.apply_map(Ms[p["side"]], p["px"], p["d"]) - p["ee"])) for p in pts]
            self.event("calib_avg", rms=round(float(np.sqrt(np.mean(np.square(res)))), 5),
                       med=round(float(np.median(res)), 5))
        self.M = Ms
        return Ms

    def measure_table(self):
        """Table height per arm map; the map is levelled so the (flat) table reads one height."""
        for s in SIDES:
            E = V.ee_space(self.M[s], self.obs["depth"])
            zt = V.table_height(E)
            if zt is None:
                self.z_table[s] = None
                continue
            pr = V.table_plane_ransac(E)
            pl = pr if pr is not None and pr[5] > TABLE_PLANE_MIN_FRAC else V.table_plane(E, zt)
            if pl is not None and abs(pl[0]) < TABLE_SLOPE_MAX and abs(pl[1]) < TABLE_SLOPE_MAX:
                self.M[s] = V.level_map(self.M[s], pl)
                zt = V.table_height(V.ee_space(self.M[s], self.obs["depth"]))
                self.event("table_plane", side=s, a=round(pl[0], 4), b=round(pl[1], 4), c=round(pl[2], 4),
                           inliers=pl[3], resid_mm=round(pl[4] * 1000, 2), ransac=pl is pr,
                           frac=None if pr is None else round(pr[5], 3))
            else:
                self.event("table_plane_rejected", side=s, plane=None if pl is None else np.round(pl[:3], 4))
            self.z_table[s] = zt
        if any(v is None for v in self.z_table.values()):
            return False
        self.event("table", z_left=round(self.z_table["left"], 4), z_right=round(self.z_table["right"], 4))
        return True

    def probe_contact(self, s, xy):
        """Descend at ``xy`` until the reported pose stops following; returns contact z or None."""
        q = self.qdown[s]
        self.phase("probe", side=s, xy=np.round(xy, 4))
        hover = np.array([xy[0], xy[1], max(self.pose(s)[2], self.z_table[s] + 0.10), *q])
        yield from self.move(s, hover, max_actions=20)
        start_z = self.pose(s)[2]
        for _ in range(45):
            cur = self.pose(s)
            cmd = np.array([xy[0], xy[1], cur[2] - PROBE_STEP, *q])
            self.hold[s] = cmd
            yield self._action({s: cmd})
            new = self.pose(s)
            if cur[2] - new[2] < PROBE_LAG and np.linalg.norm(new[:2] - xy) < 0.01:
                cmd = np.array([xy[0], xy[1], new[2] - PROBE_STEP, *q])
                yield self._action({s: cmd})
                new2 = self.pose(s)
                if new[2] - new2[2] < PROBE_LAG:
                    z = float(min(new[2], new2[2]))
                    self.event("contact", side=s, z=round(z, 4), descended=round(start_z - z, 4))
                    up = np.array([xy[0], xy[1], z + 0.06, *q])
                    yield from self.move(s, up, max_step=SLOW_STEP, tol=0.01, max_actions=6)
                    return z
        self.event("contact_not_found", side=s)
        return None

    def free_spot(self, s, E):
        """A table spot in front of arm ``s``'s home with nothing above the table within 6 cm.

        The home xy itself can be off the table edge, so the search starts forward of it,
        and the spot must read as table height (not the floor beyond the edge).
        """
        zt = self.z_table["left"]
        base = self.home[s][:2]
        off = self.M[s][:2, 3] - self.M["left"][:2, 3]
        for fwd in (0.14, 0.10, 0.18, 0.22):
            for inward in (0.0, -0.05, 0.05, 0.10):
                xy = base + np.array([-self.out_sign(s) * inward, fwd])
                hmax = V.column_profile(E, zt, xy - off, 0.06)
                if hmax is not None and abs(hmax) < 0.015:
                    return xy
        best = None
        for fwd in (0.14, 0.10, 0.18, 0.22):
            for inward in (0.0, -0.05, 0.05, 0.10):
                xy = base + np.array([-self.out_sign(s) * inward, fwd])
                hmax = V.column_profile(E, zt, xy - off, 0.06)
                if hmax is not None and (best is None or hmax < best[0]):
                    best = (hmax, xy)
        self.event("free_spot_fallback", hmax=None if best is None else round(best[0], 4))
        return None if best is None else best[1]


    def transit_h(self):
        hs = [self.hgt(c) for c in self.cups] + [self.hgt(b) for b in self.blocks.values()]
        return (max(hs) if hs else 0.12) + HOVER_CLEAR

    def check_park(self, E):
        """Raise the park pose if a detected object (cup or block) is under it."""
        objs = list(self.cups) + list(self.blocks.values())
        for s in SIDES:
            xy = self.to_arm("left", self.park_pose(s)[:2])
            off = self.M[s][:2, 3] - self.M["left"][:2, 3]
            pxy = self.park_pose(s)[:2] - off
            near = [o for o in objs if float(np.linalg.norm(o["xy"] - pxy)) < 0.10]
            top = max([o["h"] for o in near], default=None)
            clear = None if top is None else float(self.park_pose(s)[2] - self.z_contact(s) - top)
            self.event("park_check", side=s, top=None if top is None else round(top, 4),
                       tip_clear=None if clear is None else round(clear, 4))
            if clear is not None and clear < HOVER_CLEAR:
                self.park_up = max(getattr(self, "park_up", 0.0), HOVER_CLEAR - clear)
        if getattr(self, "park_up", 0.0) > 0:
            self.event("park_raised", up=round(self.park_up, 4))

    def to_park(self, s):
        cur = self.pose(s)
        up_h = max(self.tip_h(s), self.transit_h())
        up = np.array([cur[0], cur[1], self.z_contact(s) + up_h, *self.qdown[s]])
        yield from self.move(s, up, max_step=SLOW_STEP, tol=0.01, max_actions=8)
        yield from self.move(s, self.park_pose(s), tol=0.01, rot_tol=6.0, max_actions=25)

    def centre_on_block(self, s, xy, colour, block_h, ee_frame=False):
        """Hover the empty open gripper over a block and correct its xy with the wrist camera.

        ``ee_frame``: ``xy`` is already in the shared ee frame (pinhole position), not the left map.
        """
        txy = np.asarray(xy, float).copy() if ee_frame else self.to_arm(s, xy, block_h)
        hov = block_h + 0.04
        yield from self.move_reach(s, self.ee_for(s, txy, self.transit_h()), tol=0.006, max_actions=30,
                                   min_h=self.transit_h() - HOVER_CLEAR + 0.015)
        self.grip[s] = 1.0
        yield from self.move(s, self.ee_for(s, txy, hov), max_step=SLOW_STEP, tol=0.004, max_actions=12, settle=True)
        new = yield from self.centre_wrist(s, txy, hov, lambda: self.wrist_block(s, colour), f"block_{colour}",
                                           max_conv=CENTRE_MAX_SHIFT_BLOCK)
        yield from self.move_reach(s, self.ee_for(s, new, self.transit_h()), max_step=SLOW_STEP, tol=0.01, max_actions=10,
                                   min_h=self.transit_h() - HOVER_CLEAR + 0.015)
        return np.asarray(new, float)

    def move_cup(self, s, cup, target_xy, clear_h, tag, cup_arm_xy=None, target_arm_xy=None):
        """Pick ``cup`` (left-map frame) with arm ``s`` and put it down centred on ``target_xy``.

        ``cup_arm_xy`` / ``target_arm_xy`` give the positions in arm ``s``'s own ee frame (from its
        wrist servo or its own earlier grasp/release poses) and then skip the head-map conversion.
        Returns 'placed', 'missed' (nothing in the gripper after the lift), 'blocked' or 'budget'.
        """
        self.phase(f"move_cup_{tag}", side=s)
        self.last_held = None
        self.last_place_blocked = None
        q = self.qdown[s]
        cxy = np.asarray(cup_arm_xy, float).copy() if cup_arm_xy is not None else self.to_arm(s, cup["xy"], cup["h"])
        txy = np.asarray(target_arm_xy, float).copy() if target_arm_xy is not None else self.to_arm(s, target_xy, cup["h"])
        ch = cup["h"]
        gh = self.cup_top_h if self.cup_top_h is not None else ch
        grasp_h = max(gh - min(0.025, 0.35 * gh), 0.012)
        th = self.transit_h()
        st = yield from self.move_reach(s, self.ee_for(s, cxy, th), tol=0.006, max_actions=30,
                                        min_h=self.transit_h() - HOVER_CLEAR + 0.015)
        if st == "budget":
            return "budget"
        self.grip[s] = 1.0
        st = yield from self.move(s, self.ee_for(s, cxy, gh + 0.04), max_step=SLOW_STEP, tol=0.004,
                                  max_actions=12, settle=True)
        cxy = yield from self.centre_on_cup(s, cxy, gh + 0.04)
        if CUP_PROBE and self.cup_top_h is None:
            top = yield from self.probe_cup_top(s, cxy, ch)
            if top is not None:
                self.cup_top_h = gh = top
                grasp_h = max(gh - min(0.025, 0.35 * gh), 0.012)
                cxy = yield from self.centre_on_cup(s, cxy, gh + 0.04, tag="cup_probed")
        st = yield from self.move(s, self.ee_for(s, cxy, gh + 0.02), max_step=SLOW_STEP * 0.7, tol=0.003,
                                  max_actions=10, settle=True)
        d_open = self.wrist_center_depth(s)
        st = yield from self.move(s, self.ee_for(s, cxy, grasp_h), max_step=SLOW_STEP * 0.7, tol=0.003,
                                  max_actions=12, settle=True)
        reached = self.tip_h(s)
        if reached > grasp_h + 0.012:
            self.event("grasp_blocked", side=s, tag=tag, tip_h=round(reached, 4), want=round(grasp_h, 4))
            yield from self.move(s, self.ee_for(s, cxy, th), max_step=SLOW_STEP, tol=0.01, max_actions=8)
            return "blocked"
        self.grip[s] = 0.0
        yield from self.wait(3)
        self.last_pick_xy = self.pose(s)[:2].copy()
        d0 = self.wrist_center_depth(s)
        lift_h = grasp_h + clear_h + LIFT_CLEAR
        yield from self.move(s, self.ee_for(s, cxy, lift_h), max_step=SLOW_STEP, tol=0.005, max_actions=12)
        d1 = self.wrist_center_depth(s)
        lifted = lift_h - grasp_h
        held = None if d0 is None or d1 is None else abs(d1 - d0) < HELD_DEPTH_TOL
        if HELD_LIFT_TEST and held is False and abs(d1 - d0) < HELD_AMBIG_MAX:
            yield from self.move(s, self.ee_for(s, cxy, lift_h + HELD_LIFT_DZ), max_step=SLOW_STEP, tol=0.005,
                                 max_actions=6)
            d2 = self.wrist_center_depth(s)
            held = d2 is not None and abs(d2 - d1) < HELD_DEPTH_TOL
            self.event("held_lift_test", side=s, tag=tag, dd1=round(abs(d1 - d0), 4),
                       dd2=None if d2 is None else round(abs(d2 - d1), 4), held=bool(held))
        self.last_held = held
        self.event("grasp", side=s, tag=tag, cup_h=round(ch, 4), top_h=round(gh, 4), grasp_h=round(grasp_h, 4),
                   wrist_d_open=None if d_open is None else round(d_open, 4),
                   wrist_d0=None if d0 is None else round(d0, 4), wrist_d1=None if d1 is None else round(d1, 4),
                   held=held)
        if held is False:
            yield from self.move(s, self.ee_for(s, cxy, grasp_h + PLACE_GAP), max_step=SLOW_STEP * 0.7, tol=0.004,
                                 max_actions=10, settle=True)
            self.grip[s] = 1.0
            yield from self.wait(2)
            yield from self.move(s, self.ee_for(s, cxy, gh + 0.04), max_step=SLOW_STEP, tol=0.006, max_actions=10)
            return "missed"
        carry_goal = self.ee_for(s, txy, lift_h)
        st = "timeout"
        for k in range(3):
            st = yield from self.move(s, carry_goal, max_step=SLOW_STEP * 1.5, tol=0.004, max_actions=30,
                                      settle=True)
            err = float(np.linalg.norm(self.pose(s)[:2] - carry_goal[:2]))
            self.event("carry", side=s, tag=tag, k=k, status=st, goal=np.round(carry_goal[:3], 4),
                       at=np.round(self.pose(s)[:3], 4), xy_err=round(err, 4))
            if err <= 0.006 or st == "budget":
                break
            if st == "stalled":
                carry_goal = carry_goal.copy()
                carry_goal[2] -= 0.02
        if float(np.linalg.norm(self.pose(s)[:2] - carry_goal[:2])) > 0.012:
            self.event("carry_failed", side=s, tag=tag, xy_err=round(float(np.linalg.norm(
                self.pose(s)[:2] - carry_goal[:2])), 4))
        st = yield from self.move(s, self.ee_for(s, txy, grasp_h + PLACE_GAP), max_step=SLOW_STEP * 0.7,
                                  tol=0.003, max_actions=24, settle=True)
        self.event("lower", side=s, tag=tag, status=st, at=np.round(self.pose(s)[:3], 4),
                   xy_err=round(float(np.linalg.norm(self.pose(s)[:2] - txy)), 4))
        landed = self.tip_h(s) - grasp_h
        self.last_place_blocked = landed > 0.012
        if landed > 0.012:
            self.event("place_blocked", side=s, tag=tag, rim_h=round(landed, 4))
        self.last_place_xy = self.pose(s)[:2].copy()
        self.grip[s] = 1.0
        yield from self.wait(2)
        yield from self.move(s, self.ee_for(s, txy, gh + 0.03), max_step=SLOW_STEP, tol=0.006, max_actions=10)
        self.event("placed", side=s, tag=tag, target=None if target_xy is None else np.round(target_xy, 4),
                   target_arm=np.round(txy, 4), released_at=np.round(self.last_place_xy, 4), rim_h=round(landed, 4))
        return "placed"

    def arm_for(self, xy):
        """Arm for a target at ``xy`` (left-map frame, or the shared ee frame with PIN_HEAD)."""
        mid = 0.5 * (self.home["left"][0] + self.home["right"][0])
        return "left" if xy[0] <= mid + (ARM_SPLIT_X if self.use_pin else 0.0) else "right"

    @staticmethod
    def from_memory(m):
        """Whether an uncover can be served from the covering arm's own release/pick poses."""
        return m.get("cup_arm_xy") is not None and m.get("home_arm_xy") is not None

    def wrist_cover_ok(self, s, colour):
        """Wrist view over the cup just released: the covered block's colour must be (nearly) absent.

        Largest region of the block's colour class in the wrist RGB (WRIST_COVER_MAX_PX); a cup set
        down beside the block leaves it in view next to the cup.
        """
        im = self.obs["wrist_rgb"].get(s)
        px = None
        if im is not None and float(np.std(im)) >= 5.0:
            m = V.colour_mask(V.hsv(im), colour).astype(np.uint8)
            n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            px = int(st[1:, 4].max()) if n > 1 else 0
        ok = px is not None and px < WRIST_COVER_MAX_PX
        self.event("wrist_cover", side=s, colour=colour, px=px, ok=bool(ok))
        self._save_wrist(s, f"cover_{colour}")
        return ok

    def find_cup_near(self, scene, xy, r=0.05):
        best = None
        for o in scene["objs"]:
            dd = float(np.linalg.norm(o["xy"] - xy))
            if dd < r and (best is None or o["h"] > best[1]["h"]):
                best = (dd, o)
        return None if best is None else best[1]

    def cover_ok(self, scene, block_xy, cup_h, colour):
        hmax = V.column_profile(scene["E"], self.z_table["left"], block_xy, 0.012)
        frac = V.colour_fraction(self.obs["rgb"], scene["E"], self.z_table["left"], block_xy, 0.02, colour)
        ok = hmax is not None and hmax > 0.7 * cup_h and (frac is None or frac < 0.2)
        return ok, hmax, frac


    def _run(self):
        self.save_raw("first")
        self.save_frame("first")
        if self.obs["depth"] is None:
            self.event("no_depth")
            yield from self.go_home_all()
            return
        self.qdown = {s: G.down_quat(self.home[s][3:]) for s in SIDES}
        ok = yield from self.start_view()
        if not ok:
            self.event("no_reachable_pitch")
            yield from self.go_home_all()
            return
        ok = yield from self.calibrate()
        self.fit_pin()
        yield from self.move_both({s: self.park_pose(s) for s in SIDES}, tol=0.008, max_actions=16, settle=True)
        if not ok:
            self.event("calibration_failed")
            self.save_raw("calib_failed")
            self.save_frame("calib_failed")
            yield from self.go_home_all()
            return
        if not self.measure_table():
            self.event("table_not_found")
            yield from self.go_home_all()
            return
        scene = self.perceive("scene")
        E = scene["E"]
        spot = self.free_spot("left", E)
        if spot is None:
            self.event("no_free_spot")
            yield from self.go_home_all()
            return
        z = yield from self.probe_contact("left", spot)
        if z is None:
            yield from self.go_home_all()
            return
        self.tip = z - self.z_table["left"]
        self.note("tip_offset", round(self.tip, 4))
        if not PARK_WHEN_SEEN_ONLY:
            yield from self.to_park("left")
        if PROBE_BOTH_ARMS:
            spot_r = self.free_spot("right", E)
            zr = None if spot_r is None else (yield from self.probe_contact("right", spot_r))
            if zr is not None:
                self.tip_arm["right"] = zr - self.z_table["right"]
                self.note("tip_offset_right", round(self.tip_arm["right"], 4))
            yield from self.to_park("right")
        elif SHARE_CONTACT_Z:
            self.tip_arm["right"] = z - self.z_table["right"]
            self.note("tip_offset_right", round(self.tip_arm["right"], 4))
            self.event("contact_shared", side="right", z=round(z, 4), tip=round(self.tip_arm["right"], 4))
        if PARK_WHEN_SEEN_ONLY:
            self.pin_locate(scene["rgb"], scene["dep"], scene["objs"])
            self.event("scene_reused", tag="scene", pin={"blocks": {c: self._pin_desc(o) for c, o in scene["blocks"].items()},
                                                         "cups": [self._pin_desc(o) for o in scene["cups"]]})
        else:
            scene = self.perceive("scene2")
        blocks, cups = scene["blocks"], scene["cups"]
        if len(blocks) < 3 or len(cups) < 3:
            self.event("scene_incomplete", blocks=sorted(blocks), n_cups=len(cups))
            if len(cups) < 3 or len(blocks) < 3:
                yield from self.go_home_all()
                return
        self.blocks = blocks
        self.cups = cups[:3]
        self.use_pin = self.pin is not None and all(o.get("pxy") is not None and o.get("ph") is not None
                                                    for o in list(blocks.values()) + self.cups)
        self.event("pin_use", use=bool(self.use_pin), fitted=self.pin is not None)
        self.check_park(scene["E"])

        def bxy(c):
            return self.loc(blocks[c], "block") if self.use_pin else blocks[c]["xy"]

        def cxy(o):
            return self.loc(o, "cup") if self.use_pin else o["xy"]
        order = sorted(COLOURS, key=lambda c: bxy(c)[0])
        self.note("left_to_right", order)
        best = None
        for perm in itertools.permutations(range(3)):
            cost = sum(np.linalg.norm(cxy(self.cups[perm[i]]) - bxy(order[i])) for i in range(3))
            if best is None or cost < best[0]:
                best = (cost, perm)
        plan = {order[i]: self.cups[best[1][i]] for i in range(3)}
        bh = max(self.hgt(b) for b in blocks.values())
        for colour in order:
            cup = plan[colour]
            target = blocks[colour]["xy"]
            head_xy = np.asarray(target, float).copy()
            s = self.arm_for(bxy(colour))
            home_xy = cup["xy"].copy()
            home_pxy = self.loc(cup, "cup") if self.use_pin else None
            if BLOCK_CENTRING:
                self.last_centre = None
                target_arm = yield from self.centre_on_block(s, bxy(colour), colour, self.hgt(blocks[colour]),
                                                             ee_frame=self.use_pin)
                lc = self.last_centre
                if lc is not None and lc["status"] == "centred" and lc["converged"]:
                    self.pin_measure("block", blocks[colour], lc["xy"], f"block_{colour}")
            else:
                target_arm = bxy(colour) if self.use_pin else self.to_arm(s, target, blocks[colour]["h"])
            self.event("cover_target", colour=colour, side=s, head=np.round(blocks[colour]["xy"], 4),
                       arm=np.round(target_arm, 4), block_centring=BLOCK_CENTRING, pin=bool(self.use_pin))
            done = False
            for attempt in range(MAX_GRASP_TRIES + 1):
                self.last_pick_xy = self.last_place_xy = None
                pin_cup = self.use_pin and cup.get("pxy") is not None
                res = yield from self.move_cup(s, {"xy": cup["xy"], "h": self.hgt(cup)}, None, bh, f"cover_{colour}",
                                               cup_arm_xy=self.loc(cup, "cup") if pin_cup else None,
                                               target_arm_xy=target_arm)
                if pin_cup and self.last_held and self.last_pick_xy is not None:
                    self.pin_measure("cup", cup, self.last_pick_xy, f"cup_{colour}")
                if (PARK_WHEN_SEEN_ONLY and res == "placed" and self.last_held is True
                        and self.last_place_blocked is False and self.wrist_cover_ok(s, colour)):
                    done = True
                    self.memory[colour] = {"cup_xy": head_xy.copy(), "home_xy": home_xy,
                                           "home_pxy": home_pxy, "cup_h": self.hgt(cup), "arm": s,
                                           "cup_arm_xy": None if self.last_place_xy is None else self.last_place_xy.copy(),
                                           "home_arm_xy": None if self.last_pick_xy is None else self.last_pick_xy.copy()}
                    break
                yield from self.to_park(s)
                if res == "budget":
                    break
                sc = self.perceive(f"after_cover_{colour}")
                ok, hmax, frac = self.cover_ok(sc, head_xy, cup["h"], colour)
                self.event("cover_check", colour=colour, ok=ok, attempt=attempt, res=res,
                           hmax=None if hmax is None else round(hmax, 4), colour_frac=frac)
                if ok:
                    done = True
                    moved = self.find_cup_near(sc, head_xy, 0.04)
                    self.memory[colour] = {"cup_xy": (moved or {"xy": head_xy})["xy"].copy(), "home_xy": home_xy,
                                           "home_pxy": home_pxy, "cup_h": self.hgt(cup), "arm": s,
                                           "cup_arm_xy": None if self.last_place_xy is None else self.last_place_xy.copy(),
                                           "home_arm_xy": None if self.last_pick_xy is None else self.last_pick_xy.copy()}
                    break
                c2 = self.find_cup_near(sc, cup["xy"], 0.06) or self.find_cup_near(sc, head_xy, 0.06)
                if c2 is None or c2["h"] < 0.7 * cup["h"]:
                    break
                cup = dict(c2)
            if not done:
                self.event("cover_failed", colour=colour)
                break
        self.note("memory", {c: {k: np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v
                                 for k, v in m.items()} for c, m in self.memory.items()})
        if len(self.memory) == 3:
            for colour in COLOURS:
                m = self.memory[colour]
                sc = self.perceive(f"before_uncover_{colour}")
                use_mem = self.from_memory(m)
                if use_mem:
                    s = m["arm"]
                    cup = {"xy": m["cup_xy"], "h": m["cup_h"]}
                    cup_arm, home_arm = m["cup_arm_xy"], m["home_arm_xy"]
                else:
                    cup = self.find_cup_near(sc, m["cup_xy"], 0.04) or {"xy": m["cup_xy"], "h": m["cup_h"]}
                    if self.use_pin and cup.get("pxy") is not None:
                        cup_arm, home_arm = self.loc(cup, "cup"), m.get("home_pxy")
                        s = self.arm_for(cup_arm)
                    else:
                        s = self.arm_for(cup["xy"])
                        cup_arm = home_arm = None
                self.event("uncover_from", colour=colour, side=s, memory=bool(use_mem),
                           cup_arm=None if cup_arm is None else np.round(cup_arm, 4),
                           home_arm=None if home_arm is None else np.round(home_arm, 4))
                for attempt in range(MAX_GRASP_TRIES + 1):
                    res = yield from self.move_cup(s, cup, m["home_xy"], bh, f"uncover_{colour}",
                                                   cup_arm_xy=cup_arm, target_arm_xy=home_arm)
                    i = COLOURS.index(colour)
                    nxt = self.memory[COLOURS[i + 1]] if i + 1 < len(COLOURS) else None
                    if PARK_WHEN_SEEN_ONLY and res == "placed" and (nxt is None or self.from_memory(nxt)):
                        self.event("park_skipped", side=s, colour=colour, tip_h=round(self.tip_h(s), 4))
                        break
                    yield from self.to_park(s)
                    if res in ("placed", "budget"):
                        break
                    sc = self.perceive(f"retry_uncover_{colour}")
                    c2 = self.find_cup_near(sc, m["cup_xy"], 0.06) or self.find_cup_near(sc, cup["xy"], 0.06)
                    if c2 is not None:
                        cup = c2
                        cup_arm = self.loc(c2, "cup") if self.use_pin and c2.get("pxy") is not None else None
                self.event("uncovered", colour=colour, res=res)
        yield from self.go_home_all()

    def go_home_all(self):
        self.reserve = 0
        self.phase("home")
        if self.qdown:
            for s in SIDES:
                if self.z_table.get(s) is not None and self.tip is not None:
                    cur = self.pose(s)
                    if self.tip_h(s) < self.transit_h():
                        up = np.array([cur[0], cur[1], self.z_contact(s) + self.transit_h(), *self.qdown[s]])
                        yield from self.move(s, up, max_step=SLOW_STEP, tol=0.01, max_actions=8)
            yield from self.move_both({s: self.park_pose(s) for s in SIDES}, tol=0.02, rot_tol=8.0, max_actions=20)
        for s in SIDES:
            self.grip[s] = 1.0 if self.home_grip[s] > 0.5 else 0.0
        yield from self.move_both({s: self.home[s].copy() for s in SIDES}, tol=0.005, rot_tol=3.0, max_actions=20)
        self.save_frame("home")
        self.save_raw("home")
