"""swap_blocks: swap the two cubes through the empty mat, pressing the button after each move."""

import math
import os

import cv2
import numpy as np

from . import geom as G
from . import vision as V

SIDES = ("left", "right")
BUDGET = 700
HOME_RESERVE = 30

TRANSIT_STEP = 0.035
CARRY_STEP = 0.025
DESCEND_STEP = 0.015
ROT_STEP_DEG = 15.0
VIEW_UP = 0.12
CALIB_POSES = (
    (0.10, 0.04, 0.13, 0.0),
    (0.26, 0.08, 0.15, 0.0),
    (0.16, 0.20, 0.12, 0.0),
    (0.06, 0.16, 0.17, 0.0),
    (0.20, 0.10, 0.13, 30.0),
    (0.24, 0.18, 0.15, -30.0),
)
PITCHES = (90.0, 80.0, 70.0)
MAP_RMS_MAX = 0.025
PROBE_STEP = 0.008
PROBE_LAG = 0.004
GRASP_DEPTH = 0.55
PLACE_GAP = 0.004
CLEAR = 0.035
PLACE_TOL = 0.013
MAX_REGRASP = 2
PRESS_OVER = 0.045
PRESS_BELOW = 0.035
PRESS_STEP = 0.006
REACH_X = 0.36
PRESS_RAMP = (0.02, 0.035, 0.05, 0.065, 0.08)
PRESS_RAMP = PRESS_RAMP[:1]
PRESS_SLIP_XY = 0.004
PRESS_HOLD = 4
FAR_AIM_SHIFT = 0.010
CAP_DOWN = 0.004
CAP_UP = 0.0015
REBOUND_WAIT = 6
PLACE_SQUARE = True
PRESS_PUSH = 0.011
WORK_R = 0.25
RGB_MATCH_R = 0.025
ON_MAT_TOL = 0.022
REGRASP_COST = 85
MOVE_COST = 100
PRESS_COST = 55
PRESS_MIN_STALL_H = 0.010
FAR_CARRY_LOW = 0.04
FAR_CLEAR = 0.02
GRASP_Y_SHIFT_RIGHT = 0.005


def _depth_of(cam):
    if not isinstance(cam, dict):
        return None
    for key in ("depth", "distance_to_image_plane"):
        if cam.get(key) is not None:
            d = np.asarray(cam[key])
            if d.ndim == 3:
                d = d[..., 0]
            return d.astype(np.float32)
    return None


def _rgb_of(cam):
    if not isinstance(cam, dict):
        return None
    for key in ("color", "rgb", "image"):
        if cam.get(key) is not None:
            a = np.asarray(cam[key])
            if a.ndim == 3 and a.shape[2] >= 3:
                return a[:, :, :3].astype(np.uint8)
    return None


class SwapBlocksPolicy:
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
        self.qdown = {}
        self.gen = None
        self.samples = []
        self.toggle_xy = {s: [] for s in SIDES}
        self.cmap = None
        self.close_dir = {s: 0.0 for s in SIDES}
        self.tip_delta = None
        self.wrist_pairs = {s: [] for s in SIDES}
        self.fmask = {s: None for s in SIDES}
        self.corr = {s: np.zeros(2) for s in SIDES}
        self.corr_n = {s: 0 for s in SIDES}
        self.button_aligned = {}
        self.button_corr = {}
        self.stray_xy = None
        self.work_c = None
        self.moves_left = 0
        self.cube_hsv = None
        self.last_hm = None
        self.h_top = None
        self.button = None
        self.plane = None
        self.side = None
        self.frames = 0
        self.depth_audits = 0
        self.presses = 0
        self.cap_ref = None
        self.cap_trace = []
        self.cap_events = []
        self.cap_state = "up"
        self.state = "init"


    @property
    def actions_used(self):
        return 0 if self.tracker is None else self.tracker.action_count

    def update_obs(self, obs):
        raw = obs or {}
        state = raw.get("state", {}) or {}
        vision = raw.get("vision", {}) or {}
        o = {"pose": {}, "grip": {}}
        for s in SIDES:
            p = state.get(f"{s}_ee_pose")
            o["pose"][s] = None if p is None else np.asarray(p, float).reshape(-1)[:7]
            g = state.get(f"{s}_ee_joint_state")
            o["grip"][s] = None if g is None else float(np.asarray(g, float).reshape(-1)[0])
        cam = vision.get("cam_head") if isinstance(vision, dict) else None
        o["rgb"] = _rgb_of(cam)
        o["depth"] = _depth_of(cam)
        o["instruction"] = raw.get("instruction")
        o["wrist"] = {s: _depth_of(vision.get(f"cam_{s}_wrist")) if isinstance(vision, dict) else None for s in SIDES}
        o["wrist_rgb"] = {s: _rgb_of(vision.get(f"cam_{s}_wrist")) if isinstance(vision, dict) else None for s in SIDES}
        self.obs = o
        if self.tracker is not None:
            self.tracker.tick()
        self._audit_depth(vision)
        self._trace_cap()

    def _trace_cap(self):
        if self.cap_ref is None or self.cmap is None or self.plane is None:
            return
        try:
            r = self.cap_depression()
        except Exception as exc:
            r = {"dep": None, "n": 0, "occl": None, "err": str(exc)[:80]}
        dep = r["dep"]
        n = self.actions_used
        self.cap_trace.append([n, None if dep is None else round(dep * 1000, 1), r["n"], self.state])
        if dep is not None:
            if self.cap_state == "up" and dep > CAP_DOWN:
                self.cap_state = "down"
                self.cap_events.append([n, "down", self.state, round(dep * 1000, 1)])
            elif self.cap_state == "down" and dep < CAP_UP:
                self.cap_state = "up"
                self.cap_events.append([n, "up", self.state, round(dep * 1000, 1)])
        if n % 50 == 0 or self.state == "home":
            self.note("cap_trace", self.cap_trace)
            self.note("cap_events", {"own_press_count": sum(1 for e in self.cap_events if e[1] == "down"),
                                     "events": self.cap_events})

    def _audit_depth(self, vision):
        """Record what the policy actually receives on the depth channel (first frames and every 100)."""
        n = self.actions_used
        if not (n <= 2 or n % 100 == 0) or self.depth_audits > 12:
            return
        self.depth_audits += 1
        rec = {}
        for name, cam in (vision or {}).items():
            if not isinstance(cam, dict):
                continue
            d = cam.get("depth")
            c = cam.get("color")
            entry = {"keys": sorted(cam.keys())}
            if c is not None:
                c = np.asarray(c)
                entry["rgb"] = [list(c.shape), str(c.dtype)]
            if d is not None:
                d = np.asarray(d)
                f = d[np.isfinite(d)]
                entry["depth"] = {
                    "shape": list(d.shape),
                    "dtype": str(d.dtype),
                    "finite": round(float(np.isfinite(d).mean()), 4),
                    "positive": round(float((f > 0).mean()) if f.size else 0.0, 4),
                    "p1_p50_p99": [round(float(v), 4) for v in np.percentile(f, [1, 50, 99])] if f.size else None,
                }
            rec[name] = entry
        self.event("depth_audit", cams=rec)

    def act(self):
        if self.obs is None or any(self.obs["pose"][s] is None for s in SIDES):
            return None
        if self.home is None:
            self.home = {s: self.obs["pose"][s].copy() for s in SIDES}
            self.hold = {s: self.home[s].copy() for s in SIDES}
            self.home_grip = {s: self.obs["grip"][s] for s in SIDES}
            self.grip = {s: 1.0 if (self.home_grip[s] is None or self.home_grip[s] > 0.5) else 0.0 for s in SIDES}
            self.note("home", {s: self.home[s].round(4).tolist() for s in SIDES})
            self.note("home_grip", self.home_grip)
            self.note("instruction", self.obs.get("instruction"))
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

    def phase(self, name, **kw):
        self.state = name
        if self.tracker is not None:
            self.tracker.begin(name, **kw)

    def save_frame(self, tag, plats=None, tags=None, wrist=None):
        d = os.environ.get("SB_TELEMETRY_DIR") or os.environ.get("NSA_TELEMETRY_DIR")
        if not d or self.obs is None or self.obs["rgb"] is None or self.frames >= 40:
            return
        try:
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            im = cv2.cvtColor(self.obs["rgb"], cv2.COLOR_RGB2BGR)
            if plats is not None and self.cmap is not None:
                im = V.draw(im, self.cmap, plats, tags)
            stem = os.path.join(out, f"{ep}_{self.actions_used:04d}_{tag}")
            cv2.imwrite(f"{stem}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if self.obs["depth"] is not None and (tag in ("first", "scene") or tag.startswith("press")):
                dm = np.clip(np.nan_to_num(self.obs["depth"]) * 1000.0, 0, 65535).astype(np.uint16)
                cv2.imwrite(f"{stem}_depth_mm.png", dm)
            if wrist is not None:
                wd = self.obs["wrist"].get(wrist)
                wc = self.obs.get("wrist_rgb", {}).get(wrist)
                if wd is not None:
                    wm = np.clip(np.nan_to_num(wd) * 10000.0, 0, 65535).astype(np.uint16)
                    cv2.imwrite(f"{stem}_{wrist}_wrist_depth_0.1mm.png", wm)
                if wc is not None:
                    cv2.imwrite(f"{stem}_{wrist}_wrist.jpg", cv2.cvtColor(wc, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
            self.frames += 1
        except Exception as exc:
            print(f"[swap_blocks] frame save failed: {exc}")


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

    def move(self, s, goal, max_step=TRANSIT_STEP, tol=0.004, rot_tol=4.0, max_actions=40, settle=False, reserve=None):
        """Servo arm ``s`` to ``goal``; the other arm holds.  Returns 'reached' / 'stalled' / 'timeout' / 'budget'."""
        goal = np.asarray(goal, float)
        self.hold[s] = goal.copy()
        reserve = HOME_RESERVE if reserve is None else reserve
        dist = float(np.linalg.norm(goal[:3] - self.pose(s)[:3]))
        max_actions = max(max_actions, int(dist / max_step) + 8)
        stall = 0
        prev = None
        for _ in range(max_actions):
            if self.left_budget() <= reserve:
                return "budget"
            cur = self.pose(s)
            err = float(np.linalg.norm(goal[:3] - cur[:3]))
            rerr = G.q_angle_deg(cur[3:], goal[3:])
            moved = None if prev is None else float(np.linalg.norm(cur[:3] - prev[:3]))
            if err <= tol and rerr <= rot_tol and (not settle or (moved is not None and moved < 0.001)):
                return "reached"
            if moved is not None and moved < 0.0008 and (err > tol or rerr > rot_tol):
                stall += 1
                if stall >= 4:
                    self.event("stall", side=s, goal=goal[:3].round(4), err=round(err, 4), rerr=round(rerr, 1))
                    return "stalled"
            else:
                stall = 0
            prev = cur.copy()
            yield self._action({s: self._step_toward(s, goal, max_step)})
        return "timeout"

    def move_both(self, goals, max_step=TRANSIT_STEP, tol=0.006, rot_tol=5.0, max_actions=25, settle=False):
        goals = {s: np.asarray(g, float) for s, g in goals.items()}
        for s, g in goals.items():
            self.hold[s] = g.copy()
        prev = None
        for _ in range(max_actions):
            if self.left_budget() <= HOME_RESERVE:
                break
            cur = {s: self.pose(s).copy() for s in goals}
            done = all(
                float(np.linalg.norm(goals[s][:3] - cur[s][:3])) <= tol and G.q_angle_deg(cur[s][3:], goals[s][3:]) <= rot_tol
                for s in goals
            )
            still = prev is not None and all(
                np.linalg.norm(cur[s][:3] - prev[s][:3]) < 0.001 and G.q_angle_deg(cur[s][3:], prev[s][3:]) < 0.5 for s in goals
            )
            if done and (not settle or still):
                break
            if prev is not None and still and not done:
                break
            prev = cur
            yield self._action({s: self._step_toward(s, goals[s], max_step) for s in goals})
        return {s: float(np.linalg.norm(goals[s][:3] - self.pose(s)[:3])) for s in goals}

    def wait(self, n=1):
        for _ in range(n):
            yield self._action({})


    def arm_point(self, s, fwd, inward, up):
        sign = 1.0 if s == "left" else -1.0
        h = self.home[s]
        return np.array([h[0] + sign * inward, h[1] + fwd, h[2] + up])

    def view_pose(self, s):
        return np.array([*self.arm_point(s, -0.02, -0.04, VIEW_UP + 0.04), *self.qdown[s]])

    def q_yaw(self, s, yaw_deg):
        return G.yaw_quat(self.qdown[s], math.radians(yaw_deg))


    def start_view(self):
        """Lift both arms and pitch them down at home; keeps the steepest pitch the arms follow."""
        self.phase("start_view")
        lift = {s: np.array([*self.arm_point(s, 0, 0, VIEW_UP), *self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(lift, max_actions=8)
        pending = list(SIDES)
        for pitch in PITCHES:
            goals = {s: np.array([*self.arm_point(s, 0, 0, VIEW_UP), *G.down_quat(self.home[s][3:], pitch)]) for s in pending}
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
                return True
        return False

    def _frame_change(self, d_prev, d_now, thr=0.004):
        if d_prev is None or d_now is None:
            return 10**9
        ok = np.isfinite(d_prev) & np.isfinite(d_now)
        return int((ok & (np.abs(d_now - d_prev) > thr)).sum())

    def _still_change(self, prev, now):
        """Changed-pixel count between two observations: RGB motion if both frames have colour, else depth."""
        m = V.rgb_motion(prev["rgb"], now["rgb"])
        return int(m.sum()) if m is not None else self._frame_change(prev["depth"], now["depth"])

    def settle_frames(self, max_actions=6, still_px=40):
        """Hold until two consecutive head frames agree (grippers and arms have stopped moving)."""
        prev = self.obs
        for _ in range(max_actions):
            yield self._action({})
            now = self.obs
            if self._still_change(prev, now) < still_px:
                return True
            prev = now
        return False

    def toggle(self, s, center=None):
        """Toggle arm ``s``'s gripper while everything is still; returns the finger sample or None.

        The gripper takes several actions to finish moving (sb1_gpuv2: a two-action wait caught the
        other arm's fingers still closing), so the frames before and after are both taken only once
        the head depth image has stopped changing.
        """
        settled = yield from self.settle_frames()
        d0 = self.obs["depth"]
        rgb0 = self.obs["rgb"]
        w0 = self.obs["wrist"][s]
        p0 = self.pose(s).copy()
        self.grip[s] = 0.0 if self.grip[s] > 0.5 else 1.0
        yield self._action({})
        settled2 = yield from self.settle_frames(max_actions=8)
        d1 = self.obs["depth"]
        rgb1 = self.obs["rgb"]
        w1 = self.obs["wrist"][s]
        p1 = self.pose(s).copy()
        if w0 is not None and w1 is not None and len(self.wrist_pairs[s]) < 6:
            self.wrist_pairs[s].append((w0, w1))
        if not (settled and settled2):
            self.event("toggle_unsettled", side=s, before=settled, after=settled2)
        if np.linalg.norm(p1[:3] - p0[:3]) > 0.002:
            self.event("toggle_moved", side=s, moved=round(float(np.linalg.norm(p1[:3] - p0[:3])), 4))
            return None
        tp = V.toggle_points(d0, d1, center=center, motion=V.rgb_motion(rgb0, rgb1))
        if tp is None:
            self.event("toggle_no_change", side=s, ee=p1[:3].round(4))
            return None
        return {"q": tp["q"], "qs": tp["qs"], "ee": 0.5 * (p0[:3] + p1[:3]), "side": s, "px": tp["px"], "n": tp["n"]}

    def toggle_both(self):
        """Toggle both grippers at once while everything is still; returns {side: sample}.

        The two finger groups are told apart by image u (the left arm stays on the left half
        during calibration; inward offsets are <= 22 cm).
        """
        settled = yield from self.settle_frames(max_actions=4)
        d0 = self.obs["depth"]
        rgb0 = self.obs["rgb"]
        w0 = {s: self.obs["wrist"][s] for s in SIDES}
        p0 = {s: self.pose(s).copy() for s in SIDES}
        for s in SIDES:
            self.grip[s] = 0.0 if self.grip[s] > 0.5 else 1.0
        yield self._action({})
        settled2 = yield from self.settle_frames(max_actions=5)
        d1 = self.obs["depth"]
        rgb1 = self.obs["rgb"]
        out = {}
        for s in SIDES:
            w1 = self.obs["wrist"][s]
            if w0[s] is not None and w1 is not None and len(self.wrist_pairs[s]) < 6:
                self.wrist_pairs[s].append((w0[s], w1))
        moved = {s: float(np.linalg.norm(self.pose(s)[:3] - p0[s][:3])) for s in SIDES}
        if not (settled and settled2):
            self.event("toggle_unsettled", before=settled, after=settled2)
        g_left, g_right = V.toggle_groups(d0, d1, motion=V.rgb_motion(rgb0, rgb1))
        if isinstance(g_right, str):
            pairs = {}
            if g_left is not None and self.cmap is not None:
                dist = {}
                for s in SIDES:
                    u, v, _ = self.cmap.image(self.pose(s)[:3] - self.cmap.offset(s))
                    dist[s] = float(np.hypot(u - g_left["px"][0], v - g_left["px"][1]))
                s = min(dist, key=dist.get)
                if dist[s] < 60:
                    pairs = {s: g_left}
        else:
            pairs = {s: g for s, g in (("left", g_left), ("right", g_right)) if g is not None}
        for s, g in pairs.items():
            if moved[s] > 0.002:
                self.event("toggle_moved", side=s, moved=round(moved[s], 4))
                continue
            out[s] = {"q": g["q"], "qs": g["qs"], "ee": 0.5 * (p0[s][:3] + self.pose(s)[:3]), "side": s,
                      "px": g["px"], "n": g["n"]}
        if len(out) < 2:
            self.event("toggle_groups", used=sorted(out))
        return out

    def calibrate(self):
        self.phase("calibrate")
        for k, (fwd, inward, up, yaw) in enumerate(CALIB_POSES):
            if self.left_budget() < 470:
                break
            goals = {s: np.array([*self.arm_point(s, fwd, inward, up), *self.q_yaw(s, yaw)]) for s in SIDES}
            yield from self.move_both(goals, max_actions=14, settle=True)
            yield from self.move_both(goals, max_actions=4, tol=0.003, rot_tol=2.0, settle=True)
            got = yield from self.toggle_both()
            for s, smp in got.items():
                smp["yaw"] = math.radians(yaw)
                self.samples.append(smp)
                self.event("finger_sample", k=k, side=s, px=np.round(smp["px"], 1), n=smp["n"], ee=smp["ee"].round(4), yaw=yaw)
            if k >= 3:
                self._fit()
        self._fit()
        if self.cmap is None or self.cmap.rms > MAP_RMS_MAX:
            self.event("calibration_poor", n=len(self.samples), rms=None if self.cmap is None else self.cmap.rms)
            self._dump_samples()
            return False
        self.note("camera_map", self.cmap.summary())
        self._dump_samples()
        for s in SIDES:
            self.fmask[s] = V.finger_mask(self.wrist_pairs[s])
        self.note("wrist_finger_mask_px", {s: None if self.fmask[s] is None else int(self.fmask[s].sum()) for s in SIDES})
        self.wrist_pairs = {s: [] for s in SIDES}
        return True

    def _dump_samples(self):
        d = os.environ.get("SB_TELEMETRY_DIR") or os.environ.get("NSA_TELEMETRY_DIR")
        if not d or not self.samples:
            return
        try:
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            rng = np.random.default_rng(0)
            qs = [x["qs"][rng.choice(len(x["qs"]), min(400, len(x["qs"])), replace=False)] for x in self.samples]
            np.savez_compressed(
                os.path.join(d, f"{ep}_finger_samples.npz"),
                q=np.array([x["q"] for x in self.samples]),
                ee=np.array([x["ee"] for x in self.samples]),
                side=np.array([x["side"] for x in self.samples]),
                yaw=np.array([x["yaw"] for x in self.samples]),
                qs_len=np.array([len(a) for a in qs]),
                qs=np.concatenate(qs, axis=0),
            )
        except Exception as exc:
            print(f"[swap_blocks] sample dump failed: {exc}")

    def _fit(self):
        if len(self.samples) < 6:
            return
        cmap, dropped = V.fit_camera_map_tips(self.samples)
        if cmap is None:
            return
        self.cmap = cmap
        self.event("camera_map", n=cmap.n, rms=round(float(cmap.rms), 5), dropped=dropped, w_xy=np.round(cmap.w, 4))

    def ee_for(self, s, scene_xyz, yaw_deg=0.0):
        """End-effector position for arm ``s`` that puts its finger centroid on ``scene_xyz`` at yaw ``yaw_deg``."""
        e = V.ee_for_scene(self.cmap, s, scene_xyz, math.radians(yaw_deg))
        e[:2] += self.corr[s]
        return e

    def scene_of(self, s):
        """Scene point of arm ``s``'s finger centroid (yaw ignored)."""
        return self.pose(s)[:3] - self.cmap.offset(s)


    def look(self):
        hm = V.height_map(self.obs["depth"], self.cmap, plane=self.plane)
        if hm is None:
            return None, []
        if self.plane is None:
            raw = hm["plane"]
            slope = V.level_map(self.cmap, raw)
            if slope is not None:
                hm = V.height_map(self.obs["depth"], self.cmap)
            self.plane = hm["plane"]
            self.event("table_plane", raw=np.round(raw, 5), levelled=None if slope is None else np.round(slope, 4),
                       coef=np.round(hm["plane"], 5), inlier=round(float(hm["plane_inlier"]), 3))
        plats = V.plateaus(hm, avoid=[self.scene_of(s) for s in SIDES])
        self.last_hm = hm
        return hm, plats

    def table_scene_z(self, xy):
        return float(V.plane_z(self.plane, xy[0], xy[1]))

    def tip_ee_z(self, s, xy, h):
        """End-effector z for arm ``s`` that puts its fingertips ``h`` above the table at scene ``xy``."""
        return self.table_scene_z(xy) + h + self.tip_delta + self.cmap.offset(s)[2]

    def clear_point(self, hm, near_xy, avoid_xy, r=0.035, avoid_r=0.09, span=0.10):
        """A table point near ``near_xy`` with nothing on it within ``r`` and away from objects."""
        h, P, valid = hm["h"], hm["P"], hm["valid"]
        ok = valid & (np.abs(np.nan_to_num(h, nan=1.0)) < 0.003)
        xy = P[..., :2]
        best = None
        for dx in np.arange(-span, span + 1e-6, 0.025):
            for dy in np.arange(-span, span + 1e-6, 0.025):
                c = np.asarray(near_xy) + [dx, dy]
                if any(np.linalg.norm(c - a) < avoid_r for a in avoid_xy):
                    continue
                m = valid & (np.sum((np.nan_to_num(xy) - c) ** 2, axis=-1) < r * r)
                if m.sum() < 30 or ok[m].mean() < 0.97:
                    continue
                dist = float(np.hypot(dx, dy))
                if best is None or dist < best[0]:
                    best = (dist, c)
        return None if best is None else best[1]


    def probe_contact(self, s, xy):
        """Descend at scene ``xy`` until the arm stops following; sets ``tip_delta``.

        The descent starts at the arm's current (safe) height, not at a height predicted from the
        camera map (sb3: a tilted map put the start point below the table and the move stalled).
        Steps are 15 mm while the map says the fingertips are > 4 cm above the table, then 8 mm.
        """
        self.phase("probe", side=s)
        q = self.qdown[s]
        z_table = self.table_scene_z(xy)
        ee = self.ee_for(s, [xy[0], xy[1], z_table])
        cur = self.pose(s)
        start = np.array([ee[0], ee[1], max(cur[2], self.home[s][2] + 0.06), *q])
        st = yield from self.move(s, start, max_step=TRANSIT_STEP, tol=0.006, max_actions=25, settle=True)
        if st == "budget":
            return False
        if st != "reached":
            self.event("probe_start_not_reached", side=s, status=st)
        z_pred = z_table + self.cmap.offset(s)[2]
        for _ in range(60):
            cur = self.pose(s)
            step = 0.015 if cur[2] - z_pred > 0.04 else PROBE_STEP
            cmd = np.array([ee[0], ee[1], cur[2] - step, *q])
            self.hold[s] = cmd
            yield self._action({s: cmd})
            new = self.pose(s)
            if cur[2] - new[2] < PROBE_LAG:
                cmd = np.array([ee[0], ee[1], new[2] - PROBE_STEP, *q])
                yield self._action({s: cmd})
                new2 = self.pose(s)
                if new[2] - new2[2] < PROBE_LAG:
                    z = float(min(new[2], new2[2]))
                    self.tip_delta = z - self.cmap.offset(s)[2] - z_table
                    self.event("contact", side=s, ee_z=round(z, 4), tip_delta=round(self.tip_delta, 4),
                               map_pred_ee_z=round(float(z_pred), 4))
                    up = np.array([ee[0], ee[1], z + 0.05, *q])
                    yield from self.move(s, up, max_step=DESCEND_STEP, tol=0.008, max_actions=6)
                    return True
        self.event("contact_not_found", side=s)
        return False


    def grasp_yaw(self, s, cube_yaw):
        return G.wrap90(cube_yaw - self.close_dir[s])

    def align_over(self, s, xy, yaw, tip_h, q):
        """Hover arm ``s`` with fingertips ``tip_h`` above scene ``xy``, see the fingers by a gripper toggle,
        and correct the arm so their image position matches ``xy``.  The correction is kept per arm:
        it absorbs the camera-map bias near the work area."""
        for it in range(3):
            e = self.ee_for(s, [xy[0], xy[1], 0.0], yaw)
            goal = np.array([e[0], e[1], self.tip_ee_z(s, xy, tip_h), *q])
            st = yield from self.move(s, goal, max_step=TRANSIT_STEP, tol=0.004, max_actions=30, settle=True)
            if st != "reached":
                self.event("align_not_reached", side=s, status=st)
                return st
            u, v, _ = self.cmap.image(np.array([xy[0], xy[1], self.table_scene_z(xy) + tip_h]))
            smp = yield from self.toggle(s, center=(float(u), float(v)))
            if self.grip[s] < 0.5:
                self.grip[s] = 1.0
                yield from self.wait(2)
            if smp is None:
                self.event("align_no_fingers", side=s, it=it)
                return "no_fingers"
            tip = V.finger_point(self.cmap, smp)
            d = np.asarray(xy, float) - tip[:2]
            n = float(np.linalg.norm(d))
            self.event("align", side=s, it=it, err=np.round(d, 4), tip_h=round(float(tip[2] - self.table_scene_z(xy)), 4))
            if n > 0.10:
                return "implausible"
            self.corr[s] = self.corr[s] + d
            self.corr_n[s] += 1
            if n < 0.004:
                break
        e = self.ee_for(s, [xy[0], xy[1], 0.0], yaw)
        goal = np.array([e[0], e[1], self.tip_ee_z(s, xy, tip_h), *q])
        yield from self.move(s, goal, max_step=TRANSIT_STEP, tol=0.003, max_actions=8, settle=True)
        return "aligned"

    def pick(self, s, cube):
        """Grasp ``cube`` (a plateau) with arm ``s``; returns True if the gripper holds something."""
        self.phase("pick", side=s, xy=np.round(cube["xy"], 4))
        yaw = self.grasp_yaw(s, cube["yaw"])
        q = self.q_yaw(s, yaw)
        xy = cube["xy"]
        h_top = cube["h"]
        sup = cube["sup"]
        side = cube["side"]
        tip_h = max(sup + 0.006, min(h_top - GRASP_DEPTH * side, sup + 0.5 * (h_top - sup)))
        self.grasp_above_bottom = tip_h - sup
        e = self.ee_for(s, [xy[0], xy[1], 0.0], yaw)
        self.grip[s] = 1.0
        above = np.array([e[0], e[1], self.tip_ee_z(s, xy, self.transit_h), *q])
        st = yield from self.move(s, above, max_step=TRANSIT_STEP, tol=0.006, max_actions=30)
        if st in ("stalled", "budget"):
            return False
        st = yield from self.align_over(s, xy, yaw, h_top + 0.035, q)
        if st == "budget":
            return False
        e = self.ee_for(s, [xy[0], xy[1], 0.0], yaw)
        if st != "aligned":
            pre = np.array([e[0], e[1], self.tip_ee_z(s, xy, h_top + 0.035), *q])
            st = yield from self.move(s, pre, max_step=TRANSIT_STEP, tol=0.004, max_actions=20, settle=True)
            if st != "reached":
                self.event("pregrasp_not_reached", side=s, status=st)
                return False
        if s == "right":
            yh = G.q_to_mat(q)[:, 1][:2]
            yh = yh / max(float(np.linalg.norm(yh)), 1e-9)
            e = np.array(e, float)
            e[:2] -= GRASP_Y_SHIFT_RIGHT * yh
        low = np.array([e[0], e[1], self.tip_ee_z(s, xy, tip_h), *q])
        st = yield from self.move(s, low, max_step=DESCEND_STEP, tol=0.004, max_actions=12, settle=True)
        self.event("grasp_descend", side=s, status=st, err=np.round(self.pose(s)[:3] - low[:3], 4), yaw=round(yaw, 1))
        if st == "budget":
            return False
        self.grip[s] = 0.0
        yield from self.wait(3)
        lift = np.array([e[0], e[1], self.tip_ee_z(s, xy, self.transit_h), *q])
        yield from self.move(s, lift, max_step=CARRY_STEP, tol=0.008, max_actions=8)
        return True

    def far_path_clear(self, s, xy, carry_h, other_xy):
        """ft7i C2: does the straight carry from arm ``s``'s fingertips now to ``carry_h`` over scene ``xy`` keep the
        held block's bottom FAR_CLEAR above the other cube's top where it passes that cube?"""
        a = self.scene_of(s)
        a_xy = a[:2]
        a_h = float(a[2] - self.table_scene_z(a_xy) - self.tip_delta)
        d = np.asarray(xy, float) - a_xy
        L2 = float(d @ d)
        o = np.asarray(other_xy, float)
        t = 0.0 if L2 < 1e-9 else float(np.clip((o - a_xy) @ d / L2, 0.0, 1.0))
        dist = float(np.linalg.norm(a_xy + t * d - o))
        bottom = a_h + t * (carry_h - a_h) - self.grasp_above_bottom
        need = float(self.h_top) + FAR_CLEAR
        ok = dist > float(self.side) + 0.01 or bottom >= need
        return ok, {"start_h": round(a_h, 4), "pass_t": round(t, 3), "pass_d": round(dist, 4),
                    "bottom_at_pass": round(bottom, 4), "need": round(need, 4)}

    def place(self, s, xy, surface_h, other_xy, far=False, release_xy=None):
        """Carry the held cube over scene ``xy`` and release it just above ``surface_h``.

        Above the destination the arm no longer hides the source, so the head image tells whether
        the cube came along: any cube top other than the other cube means it stayed on the table
        (sb2: a cube knocked 3 cm off its spot was taken for "held").  A far carry with ``release_xy``
        descends over that point instead of ``xy``.  Returns 'placed', 'not_held' or 'budget'.
        """
        self.phase("place", side=s, xy=np.round(xy, 4))
        square = PLACE_SQUARE and not far
        yaw = 0.0 if square else self.hold_yaw
        q = self.q_yaw(s, yaw) if square else self.pose(s)[3:].copy()
        e = self.ee_for(s, [xy[0], xy[1], 0.0], yaw)
        carry_h = self.transit_h
        if far:
            low_h = self.transit_h - FAR_CARRY_LOW
            ok, at = self.far_path_clear(s, xy, low_h, other_xy)
            self.event("far_low_carry", side=s, carry_h=round(low_h, 4), clear=ok, **at)
            if ok:
                carry_h = low_h
        above = np.array([e[0], e[1], self.tip_ee_z(s, xy, carry_h), *q])
        st = yield from self.move(s, above, max_step=CARRY_STEP, tol=0.005, max_actions=30, settle=True)
        if st == "budget":
            return "budget"
        if st != "reached" and carry_h < self.transit_h:
            self.event("far_low_short", side=s, short=round(float(np.linalg.norm(self.pose(s)[:3] - above[:3])), 4),
                       status=st)
        elif st != "reached":
            short = float(np.linalg.norm(self.pose(s)[:3] - above[:3]))
            above[2] -= 0.04
            st = yield from self.move(s, above, max_step=CARRY_STEP, tol=0.005, max_actions=20, settle=True)
            self.event("carry_lowered", side=s, short=round(short, 4), status=st)
            if st == "budget":
                return "budget"
        _, plats = self.look()
        stray = [p for p in plats if V.cube_like(p, side=self.side, h_top=self.h_top) and self.in_work_area(p["xy"])
                 and np.linalg.norm(p["xy"] - other_xy) > 0.03
                 and np.linalg.norm(p["xy"] - self.button["xy"]) > 0.05]
        if stray:
            self.stray_xy = stray[0]["xy"]
            self.event("not_held", side=s, stray=[np.round(p["xy"], 4).tolist() for p in stray])
            self.grip[s] = 1.0
            yield from self.wait(1)
            return "not_held"
        self.event("held", side=s)
        if far and release_xy is not None:
            xy = np.asarray(release_xy, float)
            e = self.ee_for(s, [xy[0], xy[1], 0.0], yaw)
            self.event("far_release", side=s, xy=np.round(xy, 4))
        low = np.array([e[0], e[1], self.tip_ee_z(s, xy, surface_h + self.grasp_above_bottom + PLACE_GAP), *q])
        st = yield from self.move(s, low, max_step=DESCEND_STEP, tol=0.004, max_actions=14, settle=True)
        self.event("place_descend", side=s, status=st, err=np.round(self.pose(s)[:3] - low[:3], 4))
        self.grip[s] = 1.0
        yield from self.wait(2)
        up = np.array([e[0], e[1], self.tip_ee_z(s, xy, self.transit_h), *q])
        yield from self.move(s, up, max_step=TRANSIT_STEP, tol=0.01, max_actions=8)
        return "placed"

    def cap_reference(self, hm):
        b = self.button
        self.cap_ref = None
        if hm is None or b is None:
            return
        P, h, valid = hm["P"], hm["h"], hm["valid"]
        r = 0.4 * float(b.get("side", 0.05))
        dxy = np.linalg.norm(np.nan_to_num(P[..., :2], nan=9.0) - np.asarray(b["xy"])[None, None, :], axis=2)
        m = valid & (dxy < r) & (np.nan_to_num(h, nan=-1.0) > 0.5 * float(b["h"]))
        n = int(m.sum())
        self.event("cap_ref", n=n, r=round(r, 4), h_med=round(float(np.median(h[m])), 4) if n else None)
        if n >= 20:
            vs, us = np.nonzero(m)
            self.cap_ref = (us, vs, h[m].copy())

    def cap_depression(self):
        """Median drop (m) of the unoccluded cap pixels in the current head depth vs the scene view.

        Pixels covered by the arm read higher than the reference and are skipped.  Returns a dict
        with the drop ('dep', None if fewer than 12 usable pixels), usable pixel count and the
        occluded fraction."""
        if self.cap_ref is None or self.obs.get("depth") is None:
            return {"dep": None, "n": 0, "occl": None}
        us, vs, href = self.cap_ref
        d = np.asarray(self.obs["depth"], float)
        if d.ndim == 3:
            d = d[..., 0]
        dv = d[vs, us]
        hn = np.full(len(href), np.nan)
        ok0 = np.isfinite(dv) & (dv > 0)
        if ok0.any():
            P = self.cmap.world(us[ok0], vs[ok0], dv[ok0])
            hn[ok0] = P[:, 2] - V.plane_z(self.plane, P[:, 0], P[:, 1])
        ok = np.isfinite(hn) & (hn <= href + 0.003)
        n = int(ok.sum())
        occl = round(1.0 - n / max(len(href), 1), 3)
        if n < 12:
            return {"dep": None, "n": n, "occl": occl}
        return {"dep": round(float(np.median(href[ok] - hn[ok])), 4), "n": n, "occl": occl}

    def press(self, s):
        """Press the button once: descend on its top until the arm stops following, then lift."""
        b = self.button
        self.phase("press", side=s, n=self.presses + 1)
        q = self.qdown[s]
        self.grip[s] = 0.0
        if self.corr_n[s] == 0 or not self.button_aligned.get(s):
            self.grip[s] = 1.0
            st = yield from self.align_over(s, b["xy"], 0.0, b["h"] + PRESS_OVER, q)
            if st == "budget":
                return False
            self.button_aligned[s] = st == "aligned"
            if self.button_aligned[s]:
                self.button_corr[s] = self.corr[s].copy()
            self.grip[s] = 0.0
            yield from self.wait(1)
        e = self.ee_for(s, [b["xy"][0], b["xy"][1], 0.0], 0.0)
        bc = self.button_corr.get(s) if self.button_aligned.get(s) else None
        if bc is not None:
            drift = self.corr[s] - bc
            e = V.ee_for_scene(self.cmap, s, [b["xy"][0], b["xy"][1], 0.0], 0.0)
            e[:2] += bc
            self.event("press_button_corr", side=s, drift=np.round(drift, 4))
        above = np.array([e[0], e[1], self.tip_ee_z(s, b["xy"], b["h"] + PRESS_OVER), *q])
        st = yield from self.move(s, above, max_step=TRANSIT_STEP, tol=0.004, max_actions=30, settle=True)
        near = np.array([e[0], e[1], self.tip_ee_z(s, b["xy"], b["h"] + 0.015), *q])
        yield from self.move(s, near, max_step=DESCEND_STEP, tol=0.003, max_actions=4)
        if st == "budget":
            return False
        dep_near = self.cap_depression()
        top = self.tip_ee_z(s, b["xy"], b["h"])
        z_lim = self.tip_ee_z(s, b["xy"], b["h"] - PRESS_BELOW)
        table = self.tip_ee_z(s, b["xy"], 0.0)
        lowest = self.pose(s)[2]
        prof = []
        still = 0
        stalled = False
        for _ in range(26):
            cur = self.pose(s)
            if cur[2] <= z_lim + 0.002:
                break
            cmd = np.array([e[0], e[1], max(z_lim, cur[2] - PRESS_STEP), *q])
            self.hold[s] = cmd
            yield self._action({s: cmd})
            new = self.pose(s)
            lowest = min(lowest, new[2])
            prof.append(round(float(top - new[2]), 4))
            if cur[2] - new[2] < 0.0015:
                still += 1
                if still >= 2:
                    stalled = True
                    break
            else:
                still = 0
        stall_h = lowest - table
        z_stall = max(z_lim, lowest - PRESS_PUSH)
        xy0 = self.pose(s)[:2].copy()
        dep_contact = self.cap_depression()
        ramp = []
        best_dep, flat, prev_dep, prev_cmd, stop = None, 0, None, None, "ramp_end"
        cmd = None
        for lvl in PRESS_RAMP:
            cmd = np.array([e[0], e[1], z_stall - (lvl - PRESS_RAMP[0]), *q])
            self.hold[s] = cmd
            yield self._action({s: cmd})
            cur = self.pose(s)
            lowest = min(lowest, cur[2])
            prof.append(round(float(top - cur[2]), 4))
            drift = float(np.linalg.norm(cur[:2] - xy0))
            dep = self.cap_depression()
            ramp.append({"lvl": lvl, "ee": round(float(top - cur[2]), 4), "drift": round(drift, 4),
                         "dep": dep["dep"], "n": dep["n"], "occl": dep["occl"]})
            if dep["dep"] is not None:
                best_dep = dep["dep"] if best_dep is None else max(best_dep, dep["dep"])
            if drift > PRESS_SLIP_XY:
                stop = "slip"
                if prev_cmd is not None:
                    self.hold[s] = prev_cmd
                    yield self._action({s: prev_cmd})
                break
            d_now = dep["dep"]
            if d_now is not None and prev_dep is not None and d_now - prev_dep < 0.001 and d_now >= 0.003:
                flat += 1
                if flat >= 2:
                    stop = "bottomed"
                    break
            else:
                flat = 0
            if dep["dep"] is not None:
                prev_dep = dep["dep"]
            prev_cmd = cmd
        for _ in range(PRESS_HOLD):
            yield self._action({})
            lowest = min(lowest, self.pose(s)[2])
            prof.append(round(float(top - self.pose(s)[2]), 4))
        dep_end = self.cap_depression()
        self.save_frame(f"press{self.presses + 1}", wrist=s)
        travel = top - lowest
        self.presses += 1
        self.event("press", side=s, n=self.presses, travel=round(float(travel), 4), profile=prof, stop=stop,
                   push_below_top=round(float(top - z_stall), 4),
                   cap_dep_near=dep_near, cap_dep_contact=dep_contact, cap_dep_max=best_dep, cap_dep_end=dep_end, ramp=ramp)

        up = np.array([e[0], e[1], self.tip_ee_z(s, b["xy"], b["h"] + PRESS_OVER + 0.02), *q])
        yield from self.move(s, up, max_step=DESCEND_STEP * 2, tol=0.008, max_actions=8)
        rebound = None
        for k in range(REBOUND_WAIT):
            yield from self.wait(1)
            r = self.cap_depression()
            if r["dep"] is not None and r["dep"] < CAP_UP:
                rebound = k + 1
                break
        seen_down = None if best_dep is None else bool(best_dep > CAP_DOWN)
        on_cap = bool(stalled and stall_h > PRESS_MIN_STALL_H)
        self.event("press_check", n=self.presses, seen_down=seen_down, rebound_actions=rebound,
                   cap_dep_max=best_dep, stalled=stalled, stall_h=round(float(stall_h), 4), on_cap=on_cap)
        return on_cap


    def in_work_area(self, xy):
        return self.work_c is None or float(np.linalg.norm(np.asarray(xy)[:2] - self.work_c)) <= WORK_R

    def _cube_ok(self, p, xy, r, exclude):
        if not self.in_work_area(p["xy"]):
            return None
        if getattr(self, "button", None) is not None and np.linalg.norm(p["xy"] - self.button["xy"]) < 0.05:
            return None
        if any(np.linalg.norm(p["xy"] - e) < 0.02 for e in exclude):
            return None
        d = float(np.linalg.norm(p["xy"] - xy))
        return d if d < r else None

    def find_cube_near(self, plats, xy, r=0.05, exclude=()):
        """d3: a depth cube patch takes its yaw from the matching RGB top face; if model depth shows no
        cube patch, a blob of the initial cubes' colour stands in (both from ``V.rgb_cubes``)."""
        best = None
        for p in plats:
            if not V.cube_like(p, side=self.side, h_top=None):
                continue
            d = self._cube_ok(p, xy, r, exclude)
            if d is not None and (best is None or d < best[0]):
                best = (d, p)
        blobs = []
        if self.cube_hsv is not None and self.last_hm is not None:
            blobs = [b for b in V.rgb_cubes(self.obs["rgb"], self.last_hm, self.cmap, self.cube_hsv)
                     if self.side is None or b["dims"][1] <= 2.5 * self.side]
        if best is not None:
            p = best[1]
            near = [b for b in blobs if np.linalg.norm(b["xy"] - p["xy"]) < RGB_MATCH_R]
            if near:
                b = min(near, key=lambda b: float(np.linalg.norm(b["xy"] - p["xy"])))
                self.event("rgb_yaw", xy=np.round(p["xy"], 4), depth_yaw=round(p["yaw"], 1), rgb_yaw=round(b["yaw"], 1),
                           off=round(float(np.linalg.norm(b["xy"] - p["xy"])), 4))
                p = dict(p, yaw=b["yaw"], depth_yaw=p["yaw"])
            return p
        for b in blobs:
            d = self._cube_ok(b, xy, r, exclude)
            if d is not None and (best is None or d < best[0]):
                best = (d, b)
        if best is None:
            return None
        b = best[1]
        if self.h_top is not None:
            b = dict(b, h=self.h_top)
        if self.side is not None:
            b = dict(b, side=self.side)
        self.event("rgb_cube", xy=np.round(b["xy"], 4), d=round(best[0], 4), yaw=round(b["yaw"], 1),
                   px=b["px"], h=round(b["h"], 4))
        return b

    def clear_arms(self, active=None):
        """Both arms to their view poses (out of the scene's way)."""
        goals = {s: self.view_pose(s) for s in SIDES}
        for s in SIDES:
            if s != active:
                continue
            cur = self.pose(s)
            up = np.array([cur[0], cur[1], max(cur[2], goals[s][2]), *cur[3:]])
            yield from self.move(s, up, max_step=TRANSIT_STEP, tol=0.01, max_actions=6)
        yield from self.move_both(goals, max_actions=14, settle=True)

    def home_x(self, s):
        return float((self.home[s][:3] - self.cmap.offset(s))[0])

    def reaches(self, s, xy):
        """Lateral reach test from the arm's home x (sb5/sb6: 0.38 m reached only after lowering, 0.41 m never)."""
        return abs(float(xy[0]) - self.home_x(s)) <= REACH_X

    def nearest_arm(self, xy):
        return min(SIDES, key=lambda s: abs(self.home_x(s) - float(xy[0])))

    def relay_point(self, hm, avoid):
        """A clear table spot near the centre line, behind the mat row (both arms reach it)."""
        row_y = float(np.mean([a[1] for a in avoid[:3]]))
        for dy in (0.075, 0.09, 0.06, 0.105):
            pt = self.clear_point(hm, np.array([0.0, row_y + dy]), avoid, r=0.03, avoid_r=0.06, span=0.05)
            if pt is not None:
                return pt
        return None

    def plan_arm(self, src_xy, dst_xy):
        """ft7c C12: (arm, far) that transfer() picks for a carry from ``src_xy`` to ``dst_xy`` (same rule)."""
        s = self.nearest_arm(src_xy)
        if self.reaches(s, dst_xy):
            return s, False
        o = "right" if s == "left" else "left"
        if self.reaches(o, src_xy):
            return o, False
        return s, True

    def arm_for(self, a_xy, b_xy=None):
        mid = np.asarray(a_xy) if b_xy is None else 0.5 * (np.asarray(a_xy) + np.asarray(b_xy))
        hx = {s: float((self.home[s][:3] - self.cmap.offset(s))[0]) for s in SIDES}
        return min(SIDES, key=lambda s: abs(hx[s] - mid[0]))

    def transfer(self, name, src_xy, dst_xy, dst_h):
        """Move the cube now at ``src_xy`` onto ``dst_xy``; verify in the head image and correct."""
        cube_xy = np.asarray(src_xy, float)
        got, err = None, None
        for attempt in range(MAX_REGRASP + 1):
            if self.left_budget() < HOME_RESERVE + 60:
                self.event("transfer_budget", name=name)
                return False
            hm, plats = self.look()
            cube = self.find_cube_near(plats, cube_xy, r=0.06)
            if cube is None:
                cube = self.find_cube_near(plats, cube_xy, r=0.15, exclude=self.other_cube_xy(name))
            if cube is None:
                self.event("cube_lost", name=name, near=np.round(cube_xy, 4))
                self.save_frame(f"lost_{name}", plats)
                return False
            s = self.nearest_arm(cube["xy"])
            relay = None
            aim = np.asarray(dst_xy, float)
            far = False
            if not self.reaches(s, dst_xy):
                o = "right" if s == "left" else "left"
                if self.reaches(o, cube["xy"]):
                    s = o
                else:
                    toward = np.sign(self.home_x(s) - aim[0])
                    aim = aim + np.array([toward * FAR_AIM_SHIFT, 0.0])
                    far = True
                    self.event("far_carry_plan", name=name, side=s, aim=np.round(aim, 4))
            ok = yield from self.pick(s, cube)
            self.hold_yaw = self.grasp_yaw(s, cube["yaw"])
            if ok and relay is not None:
                res = yield from self.place(s, relay, 0.0, self.other_xy(name))
                yield from self.clear_arms(active=s)
                if res == "placed":
                    _, plats = self.look()
                    mid = self.find_cube_near(plats, relay, r=0.05)
                    self.event("relayed", name=name, got=None if mid is None else np.round(mid["xy"], 4))
                    if mid is None:
                        cube_xy = relay
                        continue
                    s = "right" if s == "left" else "left"
                    ok = yield from self.pick(s, mid)
                    self.hold_yaw = self.grasp_yaw(s, mid["yaw"])
                else:
                    ok = False
            res = (yield from self.place(s, aim, dst_h, self.other_xy(name), far=far,
                                         release_xy=dst_xy if far else None)) if ok else "pick_failed"
            if res != "placed":
                self.event("grasp_failed", name=name, attempt=attempt, why=res)
                yield from self.clear_arms(active=s)
                cube_xy = self.stray_xy if (res == "not_held" and self.stray_xy is not None) else cube["xy"]
                self.stray_xy = None
                continue
            yield from self.clear_arms(active=s)
            hm, plats = self.look()
            got = self.find_cube_near(plats, dst_xy, r=0.06)
            err = None if got is None else float(np.linalg.norm(got["xy"] - dst_xy))
            self.event("placed", name=name, attempt=attempt, err=None if err is None else round(err, 4),
                       got=None if got is None else np.round(got["xy"], 4), h=None if got is None else round(got["h"], 4))
            self.save_frame(f"placed_{name}", plats, {got["id"]: "cube"} if got is not None else None)
            if got is not None and err <= PLACE_TOL:
                self.cube_pos[name] = got["xy"]
                return True
            need = REGRASP_COST + self.moves_left * MOVE_COST + (self.moves_left + 1) * PRESS_COST + HOME_RESERVE
            if got is not None and err <= ON_MAT_TOL and self.left_budget() < need:
                self.event("placed_on_mat_budget", name=name, err=round(err, 4), left=self.left_budget(), need=need)
                self.cube_pos[name] = got["xy"]
                return True
            if got is not None:
                cube_xy = got["xy"]
            else:
                self.event("placed_cube_not_seen", name=name)
                cube_xy = np.asarray(dst_xy, float)
            if got is not None and err <= 0.022 and attempt == MAX_REGRASP:
                self.cube_pos[name] = got["xy"]
                return True
        return got is not None and err is not None and err < 0.025

    def other_cube_xy(self, name):
        return [v for k, v in self.cube_pos.items() if k != name]

    def other_xy(self, name):
        o = self.other_cube_xy(name)
        return o[0] if o else np.array([9.0, 9.0])


    def _idle(self):
        while True:
            yield self._action({})

    def go_home_all(self):
        self.phase("home")
        for s in SIDES:
            self.grip[s] = 1.0 if (self.home_grip[s] is None or self.home_grip[s] > 0.5) else 0.0
            cur = self.pose(s)
            up = np.array([cur[0], cur[1], max(cur[2], self.home[s][2] + VIEW_UP), *cur[3:]])
            self.hold[s] = up
        lift = {s: self.hold[s] for s in SIDES}
        yield from self.move_both(lift, max_actions=4)
        over = {s: np.array([*self.arm_point(s, 0, 0, VIEW_UP), *self.pose(s)[3:]]) for s in SIDES}
        yield from self.move_both(over, max_actions=10)
        rot = {s: np.array([*self.arm_point(s, 0, 0, VIEW_UP), *self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(rot, max_actions=10)
        err = yield from self.move_both({s: self.home[s] for s in SIDES}, max_actions=10, tol=0.004, rot_tol=3.0)
        self.event("home", err={s: round(v, 4) for s, v in err.items()})

    def _abort(self, why, **kw):
        self.event("abort", why=why, **kw)
        yield from self.go_home_all()
        yield from self._idle()

    def _run(self):
        if self.obs["depth"] is None:
            self.event("depth_missing")
            yield from self._idle()
            return
        self.qdown = {s: G.down_quat(self.home[s][3:]) for s in SIDES}
        self.save_frame("first")
        ok = yield from self.start_view()
        if not ok:
            yield from self._abort("no_reachable_pitch")
            return
        ok = yield from self.calibrate()
        if not ok:
            yield from self._abort("calibration")
            return
        self._closing_dirs()
        self.phase("scene")
        yield from self.move_both({s: self.view_pose(s) for s in SIDES}, max_actions=14, settle=True)
        hm, plats = self.look()
        sc = V.classify_initial(plats, hm=hm, rgb=self.obs["rgb"])
        if len(sc["cubes"]) != 2 or sc["empty_mat"] is None or sc["button"] is None:
            for s in SIDES:
                self.hold[s] = np.array([*self.arm_point(s, -0.05, -0.08, VIEW_UP + 0.10), *self.qdown[s]])
            yield from self.move_both(dict(self.hold), max_actions=10, settle=True)
            hm, plats = self.look()
            sc = V.classify_initial(plats, hm=hm, rgb=self.obs["rgb"])
        tags = {}
        for c in sc["cubes"]:
            tags[c["id"]] = "cube"
        for m in sc.get("occupied_mats", []):
            tags[m["id"]] = "mat"
        if sc["empty_mat"] is not None:
            tags[sc["empty_mat"]["id"]] = "empty"
        if sc["button"] is not None:
            tags[sc["button"]["id"]] = "button"
        self.event("scene", cubes=[V.brief(c) for c in sc["cubes"]], empty_mat=V.brief(sc["empty_mat"]),
                   button=V.brief(sc["button"]), side=sc["side"], notes=sc["notes"], n_plateaus=len(plats),
                   others=[V.brief(p) for p in plats if p["id"] not in tags][:12])
        self.save_frame("scene", plats, tags)
        self.cube_hsv = sc.get("cube_hsv")
        self.note("cube_hsv", self.cube_hsv)
        if len(sc["cubes"]) != 2 or sc["empty_mat"] is None or sc["button"] is None:
            yield from self._abort("scene_parse", notes=sc["notes"])
            return
        a, b = sc["cubes"]
        E = sc["empty_mat"]
        occ_d = [m["dims"][1] for m in sc.get("occupied_mats", [])]
        disc, why = V.rgb_mat_centre(self.obs["rgb"], hm, self.cmap, E, ref_d=float(np.mean(occ_d)) if occ_d else None)
        if disc is not None:
            self.event("empty_mat_rgb", depth_xy=np.round(E["xy"], 4), rgb_xy=np.round(disc["xy"], 4),
                       shift=np.round(disc["xy"] - E["xy"], 4), diam=round(disc["diam"], 4), rms=round(disc["rms"], 5),
                       px=disc["px"], plateau_px=disc["plateau_px"])
            E = {**E, "xy": disc["xy"]}
        else:
            self.event("empty_mat_rgb_rejected", why=why)
        self.side = sc["side"]
        self.h_top = sc["h_top"]
        self.button = sc["button"]
        self.work_c = np.mean([a["xy"], b["xy"], E["xy"], self.button["xy"]], axis=0)
        self.cap_reference(hm)
        self.transit_h = max(a["h"], b["h"], self.button["h"]) + CLEAR + self.side
        mat_a = a["sup"] if a["sup"] > 0.002 else E["h"]
        mat_b = b["sup"] if b["sup"] > 0.002 else E["h"]
        s0 = self.arm_for(E["xy"])
        hs = self.scene_of(s0)
        near = 0.5 * (hs[:2] + E["xy"])
        pt = self.clear_point(hm, near, [a["xy"], b["xy"], E["xy"], self.button["xy"]])
        if pt is None:
            pt = self.clear_point(hm, hs[:2], [a["xy"], b["xy"], E["xy"], self.button["xy"]])
        if pt is None:
            self.event("no_clear_probe_point")
            ok = False
        else:
            ok = yield from self.probe_contact(s0, pt)
        if not ok:
            yield from self._abort("probe")
            return
        yield from self.clear_arms(active=s0)
        if np.linalg.norm(a["xy"] - E["xy"]) <= np.linalg.norm(b["xy"] - E["xy"]):
            X, Y, mx, my = a, b, mat_a, mat_b
        else:
            X, Y, mx, my = b, a, mat_b, mat_a
        def right_far(x, y):
            legs = ((x["xy"], E["xy"]), (y["xy"], x["xy"]), (E["xy"], y["xy"]))
            return sum(self.plan_arm(p, q) == ("right", True) for p, q in legs)

        n_keep, n_swap = right_far(X, Y), right_far(Y, X)
        self.event("move_order", right_far_kept=n_keep, right_far_swapped=n_swap, swapped=n_swap < n_keep)
        if n_swap < n_keep:
            X, Y, mx, my = Y, X, my, mx
        x0, y0 = X["xy"].copy(), Y["xy"].copy()
        self.cube_pos = {"X": x0, "Y": y0}
        self.note("plan", {"X": np.round(x0, 4).tolist(), "Y": np.round(y0, 4).tolist(), "E": np.round(E["xy"], 4).tolist(),
                           "button": np.round(self.button["xy"], 4).tolist(), "transit_h": round(self.transit_h, 4),
                           "side": round(self.side, 4), "mat_h": [round(mx, 4), round(my, 4), round(E["h"], 4)]})
        steps = (("X", x0, E["xy"], E["h"]), ("Y", y0, x0, mx), ("X", None, y0, my))
        for k, (name, src, dst, dst_h) in enumerate(steps):
            self.phase(f"move{k + 1}", cube=name)
            self.moves_left = len(steps) - k - 1
            src = self.cube_pos[name] if src is None else src
            ok = yield from self.transfer(name, src, dst, dst_h)
            if not ok:
                yield from self._abort(f"move{k + 1}")
                return
            if self.left_budget() < HOME_RESERVE + 25:
                yield from self._abort("budget_before_press")
                return
            s = self.arm_for(self.button["xy"])
            ok = yield from self.press(s)
            if ok is False and self.presses < 3 and self.left_budget() > HOME_RESERVE + 40:
                self.presses -= 1
                self.button_aligned[s] = False
                yield from self.press(s)
            yield from self.clear_arms(active=s)
        yield from self.go_home_all()
        self.save_frame("end")
        yield from self._idle()

    def _closing_dirs(self):
        """Finger closing direction per arm (deg, mod 180, scene xy) at yaw 0, from the spread of its finger points."""
        out = {}
        for s in SIDES:
            angs = []
            for x in self.samples:
                if x["side"] != s or abs(x["yaw"]) > 1e-6:
                    continue
                ang, elong = V.spread_angle(self.cmap, x["qs"])
                if ang is not None and elong > 1.8:
                    angs.append(ang)
            if angs:
                c = np.mean([math.cos(math.radians(2 * a)) for a in angs])
                sn = np.mean([math.sin(math.radians(2 * a)) for a in angs])
                self.close_dir[s] = math.degrees(math.atan2(sn, c)) / 2.0
            out[s] = {"deg": round(self.close_dir[s], 1), "n": len(angs)}
        self.note("close_dir", out)
