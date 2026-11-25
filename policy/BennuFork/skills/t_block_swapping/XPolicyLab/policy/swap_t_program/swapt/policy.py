"""swap_T: swap the two T blocks (each to the other's initial pose), then both arms home.

Online inputs: head-camera RGB + depth (distance to image plane), the reported
end-effector poses and gripper readings.  No camera intrinsics/extrinsics, table
height, block size or asset constant is used; everything is measured in the
episode and written to telemetry:

* home poses -- the first observation;
* camera map -- an affine map from (u*d, v*d, d) to the arm frame, fitted to the
  fingertip feature (pixels that change when a still gripper opens/closes) at
  end-effector positions the robot reports, taken at several heights;
* fingertip clearance -- lowest toggled finger pixel vs the mapped table height;
* blocks -- connected regions standing above the mapped table plane; their
  top-face samples give each T's outline in the arm frame; the rotation that
  takes one outline onto the other is the yaw each block must turn.

Plan: left arm picks the left T and lifts it out of the way; right arm picks the
right T, turns it and puts it where the left T was; then the left arm puts its
T where the right T was; both arms return home.  A final look re-measures both
blocks against the remembered initial outlines and corrects by re-grasping
while the budget lasts.
"""

import math
import os

import cv2
import numpy as np

from . import geom as G, perceive as P

SIDES = ("left", "right")
BUDGET = 400

TRANSIT_STEP = 0.035
DESCEND_STEP = 0.02
ROT_STEP_DEG = 18.0
SAFE_LIFT = 0.10
PITCHES = (90.0, 80.0, 70.0)
CALIB_POINTS = (
    (0.04, 0.04, 0.10), (0.12, 0.10, 0.05), (0.20, 0.04, 0.15), (0.10, 0.18, 0.15),
    (0.22, 0.16, 0.06), (0.03, 0.14, 0.06), (0.16, 0.22, 0.10),
)
CARRY_DZ = 0.075
HOVER_DZ = 0.06
PLACE_DZ = 0.004
HOME_RESERVE = 30
LIFT_STEP = 0.01
HELD_MIN = 0.06
GRIP_M_PER_UNIT = 0.115
WIDE_RATIO = 1.8
WIDE_MIN = 0.28
SLIP_RATIO = 0.7
BLOCKED_DZ = 0.004
MAX_OFFSET = 0.02
PROBE_SPOTS = ((0.14, 0.06), (0.10, 0.02), (0.20, 0.0), (0.06, 0.10))
PROBE_STEP = 0.008
PROBE_LAG = 0.004
MEAS_POS_P90 = 0.0052
MEAS_ANG_P90 = 1.9
FIX_POS = 1.75 * MEAS_POS_P90
FIX_ANG = 1.0 * MEAS_ANG_P90
WRIST_REACH_DEG = 120.0
WRIST_JOINT_DEG = 180.0
WRIST_EXT_DEG = 170.0
ROUTE_STEP_DEG = 90.0
TURN_RETRY_DEG = 5.0
ARM_MOUNT_DY = -0.098
CARRY_REACH = 0.47
CARRY_WAYPOINT_R = 0.45
RELEASE_CLEAR = 0.01
GRASP_TWIST_PRIOR = -2.8
SCENE_FRAMES = 3
CHECK_FRAMES = 3
COMPLETE_Q = 0.85
COMPLETE_SCORE = 0.3


def _pct(a, q):
    return float(np.percentile(a, q)) if a.size else None


class SwapTPolicy:
    def __init__(self, tracker=None):
        self.tracker = tracker
        self.reset()

    def reset(self):
        self.obs = None
        self.raw = None
        self.home = None
        self.home_grip = {s: 1.0 for s in SIDES}
        self.hold = {}
        self.grip = {s: 1.0 for s in SIDES}
        self.qdown = {}
        self.gen = None
        self.reserve = 0
        self.calib = []
        self.calib_parity = []
        self.stem_shift = {s: 0.0 for s in SIDES}
        self.dmap = None
        self.tip_gap = None
        self.z_contact = {}
        self.table_zm = None
        self.region = None
        self.init = None
        self.frames = 0
        self.audits = 0
        self.yaw_off = {s: np.zeros(2) for s in SIDES}
        self.placed = {}
        self.grasp_rot_bias = GRASP_TWIST_PRIOR
        self.twist = {}
        self.corrected = {}
        self.first_pass = {}


    @property
    def actions_used(self):
        return 0 if self.tracker is None else self.tracker.action_count

    def update_obs(self, obs):
        self.raw = obs or {}
        state = self.raw.get("state", {}) or {}
        vision = self.raw.get("vision", {}) or {}
        o = {"pose": {}, "grip": {}, "joints": {}}
        for s in SIDES:
            p = state.get(f"{s}_ee_pose")
            o["pose"][s] = None if p is None else np.asarray(p, float).reshape(-1)[:7]
            try:
                j = state.get(f"{s}_arm_joint_state")
                o["joints"][s] = None if j is None else np.asarray(j, float).reshape(-1)
            except (TypeError, ValueError):
                o["joints"][s] = None
            g = state.get(f"{s}_ee_joint_state")
            o["grip"][s] = 1.0 if g is None else float(np.asarray(g, float).reshape(-1)[0])
        cam = vision.get("cam_head") if isinstance(vision, dict) else None
        img, dep = None, None
        if isinstance(cam, dict):
            if cam.get("color") is not None:
                img = np.asarray(cam["color"])[:, :, :3].astype(np.uint8)
            if cam.get("depth") is not None:
                dep = np.asarray(cam["depth"], dtype=np.float32)
                if dep.ndim == 3:
                    dep = dep[..., 0]
        o["img"], o["depth"] = img, dep
        self.obs = o
        if self.tracker is not None:
            self.tracker.tick()
        if self.audits < 2 or self.actions_used in (150, 300, 399):
            self.audits += 1
            self.depth_audit(vision)

    def act(self):
        if self.obs is None or any(self.obs["pose"][s] is None for s in SIDES):
            return None
        if self.home is None:
            self.home = {s: self.obs["pose"][s].copy() for s in SIDES}
            self.hold = {s: self.home[s].copy() for s in SIDES}
            self.home_grip = dict(self.obs["grip"])
            self.grip = {s: 1.0 if self.home_grip[s] > 0.5 else 0.0 for s in SIDES}
            self.note("home", {s: self.home[s].round(4).tolist() for s in SIDES})
            self.note("instruction", str(self.raw.get("instruction"))[:400])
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
        if self.tracker is not None:
            self.tracker.begin(name, **kw)

    def depth_audit(self, vision):
        cams = {}
        for name, cam in (vision or {}).items():
            if not isinstance(cam, dict):
                continue
            rec = {"keys": sorted(cam.keys())}
            d = cam.get("depth")
            if d is not None:
                d = np.asarray(d)
                f = d[np.isfinite(d)]
                rec.update(dtype=str(d.dtype), shape=list(d.shape), finite_frac=round(f.size / max(d.size, 1), 4),
                           positive_frac=round(float((f > 0).sum()) / max(d.size, 1), 4),
                           p1=_pct(f, 1), p50=_pct(f, 50), p99=_pct(f, 99))
            c = cam.get("color")
            if c is not None:
                rec["rgb_shape"] = list(np.asarray(c).shape)
            cams[name] = rec
        self.event("depth_audit", cams=cams)

    def save_frame(self, tag, draw=None, depth=False):
        d = os.environ.get("NSA_TELEMETRY_DIR")
        if not d or self.obs is None or self.obs["img"] is None or self.frames >= 40:
            return
        try:
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            im = cv2.cvtColor(self.obs["img"], cv2.COLOR_RGB2BGR)
            if draw is not None:
                draw(im)
            base = os.path.join(out, f"{ep}_{self.actions_used:04d}_{tag}")
            cv2.imwrite(base + ".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if depth and self.obs["depth"] is not None:
                mm = np.clip(np.nan_to_num(self.obs["depth"]) * 1000.0, 0, 65535).astype(np.uint16)
                cv2.imwrite(base + "_depth_mm.png", mm)
            self.frames += 1
        except Exception as exc:
            print(f"[swap_t_program] frame save failed: {exc}")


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

    def move_both(self, goals, max_step=TRANSIT_STEP, tol=0.006, rot_tol=4.0, max_actions=25, settle=False):
        """Servo the given arms to their goals together (others hold).  Returns per-arm status."""
        goals = {s: np.asarray(g, float) for s, g in goals.items()}
        for s, g in goals.items():
            self.hold[s] = g.copy()
        prev = None
        stall = {s: 0 for s in goals}
        status = {s: "timeout" for s in goals}
        for _ in range(max_actions):
            if self.left_budget() <= self.reserve:
                return {s: "budget" for s in goals}
            pending = []
            for s in goals:
                if status[s] in ("reached", "stalled"):
                    continue
                cur = self.pose(s)
                err = float(np.linalg.norm(goals[s][:3] - cur[:3]))
                rerr = G.q_angle_deg(cur[3:], goals[s][3:])
                moved = None if prev is None else float(np.linalg.norm(cur[:3] - prev[s][:3]))
                rmoved = None if prev is None else G.q_angle_deg(cur[3:], prev[s][3:])
                if err <= tol and rerr <= rot_tol and (not settle or (moved is not None and moved < 0.0015)):
                    status[s] = "reached"
                    continue
                if moved is not None and moved < 0.0008 and rmoved < 0.3:
                    stall[s] += 1
                    if stall[s] >= 4:
                        status[s] = "stalled"
                        self.event("stall", side=s, goal=goals[s][:3].round(4), err=round(err, 4), rerr=round(rerr, 1))
                        continue
                else:
                    stall[s] = 0
                pending.append(s)
            if not pending:
                break
            prev = {s: self.pose(s).copy() for s in goals}
            yield self._action({s: self._step_toward(s, goals[s], max_step) for s in pending})
        return status

    def move(self, s, goal, **kw):
        st = yield from self.move_both({s: goal}, **kw)
        return st[s]

    def wait(self, n=1):
        for _ in range(n):
            yield self._action({})

    def _idle(self):
        while True:
            yield self._action({})

    def pose_at(self, s, xyz, yaw=0.0):
        return np.array([*xyz, *G.yaw_quat(self.qdown[s], yaw)])

    def link_xy(self, s, tip_xy, yaw):
        """link6 xy that puts arm s's fingertip centre at ``tip_xy`` with the wrist at ``yaw``."""
        o = self.yaw_off[s]
        return np.asarray(tip_xy, float)[:2] - (G.rot2(yaw) - np.eye(2)) @ o

    def yaw_of(self, s):
        """Current yaw of arm s about the vertical, relative to its pitched-down pose."""
        f0 = G.q_to_mat(self.qdown[s])[:, 1]
        f = G.q_to_mat(self.pose(s)[3:])[:, 1]
        return math.degrees(math.atan2(f0[0] * f[1] - f0[1] * f[0], f0[0] * f[0] + f0[1] * f[1]))

    def joints_deg(self, s):
        """Arm joint readings in degrees (telemetry only: checks the wrist-joint model u in real runs)."""
        j = (self.obs or {}).get("joints", {}).get(s)
        try:
            return None if j is None else [round(math.degrees(float(v)), 1) for v in j]
        except (TypeError, ValueError):
            return None

    def azimuth(self, s, xy):
        """Direction of link6 xy seen from arm s's mount, atan2(dx, dy) in deg (see WRIST_JOINT_DEG)."""
        d = np.asarray(xy, float)[:2] - (np.asarray(self.home[s][:2], float) + np.array([0.0, ARM_MOUNT_DY]))
        return math.degrees(math.atan2(d[0], d[1]))

    def wrist_turn(self, s, xy, yaw):
        """Wrist joint turn after moving arm s from where it is now to link6 xy at ``yaw``, the short way round.

        A change within 10 deg of a half turn may go either way: the worse end is returned.
        """
        cur = self.pose(s)[:2]
        y0 = self.yaw_of(s)
        a0 = self.azimuth(s, cur)
        u0 = G.wrap_deg(y0 + a0)
        d = G.wrap_deg(yaw - y0)
        da = self.azimuth(s, xy) - a0
        ends = [u0 + d + da]
        if abs(d) > 170.0:
            ends.append(u0 + d - math.copysign(360.0, d) + da)
        return max(ends, key=abs)


    def _run(self):
        self.phase("start_view")
        self.save_frame("first", depth=True)
        ok = yield from self.start_view()
        if not ok:
            self.event("no_reachable_pitch")
            yield from self.go_home()
            return
        scenes = []
        for i in range(SCENE_FRAMES):
            yield from self.wait(1)
            if self.obs["img"] is None or self.obs["depth"] is None:
                continue
            scenes.append({"img": self.obs["img"].copy(), "depth": self.obs["depth"].copy()})
            if i == 0:
                self.save_frame("scene", depth=True)
        if not scenes:
            self.event("no_depth_or_rgb")
            yield from self.go_home()
            return

        ok = yield from self.calibrate()
        if not ok:
            yield from self.go_home()
            return
        blocks, scene, q = None, scenes[0], -1.0
        for i, sc in enumerate(scenes):
            m = self.measure(sc["depth"], tag="initial", img=sc["img"])
            qi = self.completeness(m)
            if qi > q:
                blocks, scene, q = m, sc, qi
        self.event("scene_pick", frames=len(scenes), q=round(q, 3), complete=bool(q >= COMPLETE_Q))
        if blocks is None:
            yield from self.go_home()
            return
        self.init = blocks
        ok = yield from self.probe_contact(scene["depth"])
        if not ok:
            yield from self.go_home()
            return
        A, B = blocks
        rel, iou, pinfo = P.plan_rotation(A, B, trust_axes=q >= COMPLETE_Q)
        self.rel_AB = rel
        self.event("plan_swap", rel_AB=round(rel, 2), iou=round(iou, 3), src=pinfo["src"],
                   rel_iou=round(pinfo["rel_iou"], 2), iou_global=round(pinfo["iou_global"], 3),
                   rel_edge=round(pinfo["rel_edge"], 2), iou_edge=round(pinfo["iou_edge"], 3),
                   A=np.round(A["c"], 4), B=np.round(B["c"], 4), thA=round(A["t"]["theta"], 1),
                   thB=round(B["t"]["theta"], 1))
        self.save_frame("plan", self._draw_blocks(blocks, scene=True))

        jobA = self.make_job("left", A, B["c"], rel, target_poly=B["poly"])
        jobB = self.make_job("right", B, A["c"], -rel, target_poly=A["poly"])
        self.reserve = HOME_RESERVE
        okA = yield from self.pick_retry("left", jobA)
        park_l = self.park_pose("left", jobA)
        yield from self.move_both({"left": park_l}, max_actions=12, tol=0.02, rot_tol=8.0)
        okB = yield from self.pick_retry("right", jobB)
        if okB:
            yield from self.place("right", jobB)
            self.first_pass["left"] = jobB
            if jobB.get("clean"):
                self.placed["right"] = jobB["rot"]
        yield from self.move_both({"right": self.park_pose("right", jobB, up=not okB)}, max_actions=12, tol=0.02,
                                  rot_tol=8.0)
        if okA:
            yield from self.place("left", jobA)
            self.first_pass["right"] = jobA
            if jobA.get("clean"):
                self.placed["left"] = jobA["rot"]
        yield from self.move_both({"left": self.park_pose("left", jobA, up=False)}, max_actions=10, tol=0.03,
                                  rot_tol=10.0)

        for k in range(2):
            if self.left_budget() < HOME_RESERVE + 60:
                break
            fixed = yield from self.correction_pass(k)
            if not fixed:
                break
        yield from self.go_home()
        self.final_look()

    def final_look(self):
        """Measure both blocks once more at the end (telemetry only)."""
        if self.init is None or self.obs is None or self.obs["depth"] is None:
            return
        try:
            now = self.measure(self.obs["depth"], tag="final", img=self.obs["img"])
            self.save_frame("final", None, depth=True)
            if now is None:
                return
            for cur, tgt, s in ((now[0], self.init[0], "left"), (now[1], self.init[1], "right")):
                rot, iou, src = P.check_rotation(cur["poly"], tgt["poly"])
                rgb = bool(cur["t"]["rgb"] and tgt["t"]["rgb"])
                if rgb:
                    rot = P.refine_rotation(rot, cur["t"]["theta"], tgt["t"]["theta"])
                self.event("final", side=s, dpos=round(float(np.linalg.norm(cur["c"] - tgt["c"])), 4),
                           dang=round(rot, 2), iou=round(iou, 3), src=src, rgb=rgb)
        except Exception as exc:
            self.event("final_failed", msg=str(exc)[:200])


    def start_view(self):
        for s in SIDES:
            self.grip[s] = 0.0
        lift = {s: np.array([*(self.home[s][:3] + [0, 0, SAFE_LIFT]), *self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(lift, max_actions=8, tol=0.01)
        pending = list(SIDES)
        for pitch in PITCHES:
            goals = {s: np.array([*(self.home[s][:3] + [0, 0, SAFE_LIFT]), *G.down_quat(self.home[s][3:], pitch)])
                     for s in pending}
            yield from self.move_both(goals, max_actions=12, tol=0.01, rot_tol=3.0)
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

    def calib_xyz(self, s, fwd, inward, up):
        sign = 1.0 if s == "left" else -1.0
        h = self.home[s]
        return np.array([h[0] + sign * inward, h[1] + fwd, h[2] + up])

    def wait_still(self, max_n=3, thr=30, min_px=300):
        """Hold until two consecutive head frames agree (fingers/arms finished moving)."""
        prev = self.obs["img"]
        n = None
        for k in range(max_n):
            yield self._action({})
            cur = self.obs["img"]
            if prev is not None and cur is not None:
                n = int((np.abs(cur.astype(np.int16) - prev.astype(np.int16)).max(axis=2) > thr).sum())
                if n < min_px:
                    return k + 1
            prev = cur
        self.event("not_still", n=max_n, changed_px=n if prev is not None and cur is not None else None)
        return max_n

    def toggle(self, s):
        """Flip the gripper of still arm s (other arm holds); returns the finger feature or None."""
        yield from self.wait_still()
        before_img, before_d = self.obs["img"], self.obs["depth"]
        self.grip[s] = 1.0 - round(self.grip[s])
        yield self._action({})
        yield from self.wait_still(max_n=8)
        after_img, after_d = self.obs["img"], self.obs["depth"]
        if before_img is None or after_img is None or before_d is None or after_d is None:
            return None
        blobs = P.toggle_blobs(before_img, after_img)
        if not blobs:
            return None
        feat = P.finger_feature(blobs[0], before_d, after_d)
        if feat is None:
            return None
        (u, v, d), n = feat
        mask = blobs[0]["mask"]
        return {"u": u, "v": v, "d": d, "n": n, "mask": mask, "d_img": np.minimum(before_d, after_d)}

    def toggle_both(self):
        """Flip both grippers together; returns {side: feature}.  Saves one wait per pose."""
        yield from self.wait_still(max_n=2)
        before_img, before_d = self.obs["img"], self.obs["depth"]
        for s in SIDES:
            self.grip[s] = 1.0 - round(self.grip[s])
        yield self._action({})
        yield from self.wait_still(max_n=3)
        after_img, after_d = self.obs["img"], self.obs["depth"]
        if before_img is None or after_img is None or before_d is None or after_d is None:
            return {}
        blobs = P.toggle_blobs(before_img, after_img)[:2]
        if len(blobs) < 2:
            return {}
        blobs.sort(key=lambda b: b["centroid"][0])
        out = {}
        for s, b in zip(SIDES, blobs):
            feat = P.finger_feature(b, before_d, after_d)
            if feat is None:
                continue
            (u, v, d), n = feat
            out[s] = {"u": u, "v": v, "d": d, "n": n, "mask": b["mask"], "d_img": np.minimum(before_d, after_d)}
        return out

    def calib_points_at(self, order, tips):
        """Visit CALIB_POINTS[k] for k in order, toggle both grippers, record features."""
        for k in order:
            f, i, up = CALIB_POINTS[k]
            if self.left_budget() < 250:
                break
            goals = {s: np.array([*self.calib_xyz(s, f, i, up), *self.qdown[s]]) for s in SIDES}
            st = yield from self.move_both(goals, max_actions=12, tol=0.004, rot_tol=3.0, settle=True)
            feats = yield from self.toggle_both()
            for s in SIDES:
                if st[s] not in ("reached", "timeout") and st[s] != "stalled":
                    continue
                if G.q_angle_deg(self.pose(s)[3:], self.qdown[s]) > 4.0:
                    self.event("calib_pose_skipped", side=s, k=k, status=st[s])
                    continue
                feat = feats.get(s)
                actual = self.pose(s)
                if feat is None:
                    self.event("tip_not_found", side=s, k=k)
                    continue
                tips.append((len(self.calib), s, feat, actual[:3].copy()))
                self.calib.append((s, feat["u"], feat["v"], feat["d"], actual[:3].copy()))
                self.calib_parity.append(0 if self.grip[s] >= 0.5 else 1)
                self.event("calib_point", side=s, k=k, px=[round(feat["u"], 1), round(feat["v"], 1)],
                           d=round(feat["d"], 4), n=feat["n"], ee=np.round(actual[:3], 4))

    def fit_calib(self):
        d1, k1 = P.fit_depth_map(self.calib)
        d2, k2 = P.fit_depth_map_parity(self.calib, self.calib_parity)
        cands = [(d, k) for d, k in ((d2, k2), (d1, k1)) if d is not None and d.rms <= 0.006]
        self.event("calib_models", single=None if d1 is None else [d1.n, round(d1.rms, 5)],
                   parity=None if d2 is None else [d2.n, round(d2.rms, 5)])
        if cands:
            return max(cands, key=lambda c: (c[0].n, -c[0].rms))
        return d1, k1

    def calibrate(self):
        self.phase("calibrate")
        tips = []
        yield from self.calib_points_at(range(len(CALIB_POINTS)), tips)
        dmap, keep = self.fit_calib()
        if dmap is None or dmap.rms > 0.006:
            self.event("calibration_failed", n=len(self.calib), rms=None if dmap is None else dmap.rms)
            return False
        self.dmap = dmap
        self.note("calib", {"n": dmap.n, "of": len(self.calib), "rms": dmap.rms, "kind": dmap.kind,
                            "M": dmap.M.round(6).tolist(), "t": {s: v.round(4).tolist() for s, v in dmap.t.items()}})
        po = getattr(dmap, "parity_offsets", None)
        self.event("calibrated", n=dmap.n, of=len(self.calib), rms=round(dmap.rms, 5), fit=dmap.kind,
                   parity_offsets=None if po is None else {k: np.round(v, 4) for k, v in po.items()})
        hl, hr = self.home["left"], self.home["right"]
        y0 = min(hl[1], hr[1])
        self.region = (hl[0] + 0.04, hr[0] - 0.04, y0 + 0.04, y0 + 0.50)
        gaps = []
        for i, s, feat, ee in tips:
            if keep is not None and not keep[i]:
                continue
            vs, us = np.nonzero(feat["mask"])
            d = feat["d_img"][vs, us]
            ok = np.isfinite(d) & (d > 0)
            if ok.sum() < 5:
                continue
            Wp = dmap.world(us[ok], vs[ok], d[ok].astype(float), s)
            gaps.append((s, float(ee[2] - np.percentile(Wp[:, 2], 3))))
        self.tip_gaps = gaps
        return True

    def probe_contact(self, depth):
        """Lower both arms over clear table until the reported pose stops following; per-arm link6 z."""
        self.phase("probe")
        P3 = self.dmap.world_image(depth)
        X, Y, Z = P3[..., 0], P3[..., 1], P3[..., 2]
        x0, x1, y0, y1 = self.region
        reg = np.isfinite(Z) & (depth > 0) & (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        coef = P.table_plane(X, Y, Z, reg)
        if coef is None:
            coef = np.array([0.0, 0.0, P.table_height(Z, reg)])
        Hp = Z - (coef[0] * X + coef[1] * Y + coef[2])
        spots = {}
        for s in SIDES:
            for f, i in PROBE_SPOTS:
                xy = self.calib_xyz(s, f, i, 0.0)[:2]
                ok, info = self.is_clear_table(X, Y, Hp, xy)
                self.event("probe_spot", side=s, xy=np.round(xy, 3), clear=ok, **info)
                if ok:
                    spots[s] = xy
                    break
        if len(spots) < 2:
            self.event("probe_no_clear_spot", found=list(spots))
        start = {s: self.pose(s)[2] for s in spots}
        goals = {s: np.array([*spots[s], self.pose(s)[2], *self.qdown[s]]) for s in spots}
        yield from self.move_both(goals, max_actions=10, tol=0.006, rot_tol=3.0)
        z = {}
        live = set(spots)
        for _ in range(45):
            if not live:
                break
            cur = {s: self.pose(s).copy() for s in live}
            cmd = {s: np.array([*spots[s], cur[s][2] - PROBE_STEP, *self.qdown[s]]) for s in live}
            for s in live:
                self.hold[s] = cmd[s]
            yield self._action(cmd)
            for s in list(live):
                new = self.pose(s)
                if cur[s][2] - new[2] < PROBE_LAG and np.linalg.norm(new[:2] - spots[s]) < 0.01:
                    z[s] = float(new[2])
                    live.discard(s)
        for s in SIDES:
            if s in z:
                self.event("contact", side=s, z=round(z[s], 4), descended=round(start[s] - z[s], 4))
                up = np.array([*spots[s], z[s] + 0.05, *self.qdown[s]])
                self.hold[s] = up
            else:
                self.event("contact_not_found", side=s)
        yield from self.move_both({s: self.hold[s] for s in z}, max_step=DESCEND_STEP, max_actions=5, tol=0.01)
        if not z:
            return False
        for s in SIDES:
            self.z_contact[s] = z.get(s, z.get("left", z.get("right")))
        self.note("z_contact", {s: round(v, 4) for s, v in self.z_contact.items()})
        return True

    def is_clear_table(self, X, Y, Hp, xy, r=0.035):
        """Clear table at xy: no block-height pixels, enough table visible, away from the blocks.

        Pixels far above the table (> 8 cm) are the arms occluding the view, not
        obstacles at table level, so they only count as unseen.
        """
        sel = np.isfinite(Hp) & ((X - xy[0]) ** 2 + (Y - xy[1]) ** 2 < r * r)
        n = int(sel.sum())
        info = {"npx": n}
        if n < 30:
            return False, info
        h = Hp[sel]
        table = np.abs(h) < 0.003
        obstacle = (h > 0.004) & (h < 0.08)
        info.update(table_frac=round(float(table.mean()), 3), obstacle_frac=round(float(obstacle.mean()), 3))
        if self.init is not None:
            dmin = min(float(np.min(np.linalg.norm(b["poly"] - xy, axis=1))) for b in self.init)
            info["block_dist"] = round(dmin, 3)
            if dmin < r + 0.015:
                return False, info
        return bool(table.mean() >= 0.4 and obstacle.mean() < 0.02), info


    def measure(self, depth, tag="", img=None):
        tz, blocks = P.find_blocks(depth, self.dmap, self.region)
        if tz is None:
            self.event("table_not_found", tag=tag)
            return None
        if self.table_zm is None:
            self.table_zm = tz
            self.note("depth_tip_gap_xcheck", {"table_zm": tz, "gaps": [(s, round(x, 4)) for s, x in
                                                                        getattr(self, "tip_gaps", [])]})
        self.event("blocks", tag=tag, table_zm=round(tz, 4), n=len(blocks),
                   items=[{"c": np.round(G.polygon_centroid(b["poly"]), 4), "area_cm2": round(b["area"] * 1e4, 2),
                           "top_h": round(b["top_h"], 4)} for b in blocks[:4]])
        if len(blocks) < 2:
            self.event("blocks_missing", tag=tag, n=len(blocks))
            return None
        best = None
        for i in range(min(len(blocks), 5)):
            for j in range(i + 1, min(len(blocks), 5)):
                bi, bj = blocks[i], blocks[j]
                d = abs(math.log(bi["area"] / bj["area"])) + 3.0 * abs(math.log(bi["top_h"] / bj["top_h"]))
                if best is None or d < best[0]:
                    best = (d, [bi, bj])
        two = best[1]
        if best[0] > 0.5:
            self.event("blocks_unequal", tag=tag, mismatch=round(best[0], 3))
        two.sort(key=lambda b: G.polygon_centroid(b["poly"])[0])
        out = []
        for b in two:
            t = P.analyse_t(b["poly"])
            if t is None:
                self.event("t_analysis_failed", tag=tag, c=np.round(G.polygon_centroid(b["poly"]), 4))
                return None
            self.rgb_refine(img, b, t, tz, tag)
            out.append({"poly": b["poly"], "c": t["centroid"], "t": t, "top_h": b["top_h"], "area": b["area"],
                        "px": b["px"]})
        return out

    def completeness(self, m, ref=None):
        """How whole the two T outlines of measurement ``m`` are: shortest T length over the
        longest (of ``m`` and the reference measurement); 0 if either barely looks like a T."""
        if m is None:
            return -1.0
        lengths = [b["t"]["length"] for b in m] + ([b["t"]["length"] for b in ref] if ref else [])
        q = min(b["t"]["length"] for b in m) / max(max(lengths), 1e-6)
        return q if min(b["t"]["score"] for b in m) >= COMPLETE_SCORE else 0.0

    def measure_best(self, tag, n=CHECK_FRAMES):
        """Measure the still scene in up to n fresh frames; keep the most complete."""
        best, q, used = None, -1.0, 0
        for i in range(n):
            if i:
                yield from self.wait(1)
            used += 1
            m = self.measure(self.obs["depth"], tag=tag, img=self.obs["img"])
            qi = self.completeness(m, self.init)
            if qi > q:
                best, q = m, qi
            if q >= COMPLETE_Q:
                break
        self.event("measure_pick", tag=tag, frames=used, q=round(q, 3))
        return best

    def rgb_refine(self, img, b, t, tz, tag):
        """Fine yaw of a T from the head RGB edges (perceive.rgb_edge_yaw).

        The depth outline keeps the T's direction (stem -> crossbar); only the angle within
        +-45 deg of it is taken from the RGB.  t["rgb"] tells whether that was possible.
        """
        t["theta_depth"] = t["theta"]
        t["rgb"] = False
        if img is None:
            return
        try:
            dom, coh, n = P.rgb_edge_yaw(img, self.dmap, b["mask"], tz + b["top_h"])
        except Exception as exc:
            self.event("rgb_yaw_failed", tag=tag, msg=str(exc)[:200])
            return
        ok = coh >= P.RGB_MIN_COH and n >= P.RGB_MIN_N
        th = G.wrap_deg(t["theta"] + P.wrap45(dom - t["theta"]))
        self.event("rgb_yaw", tag=tag, c=np.round(t["centroid"], 4), theta_depth=round(t["theta"], 2),
                   theta_rgb=round(th, 2), coh=round(coh, 3), n=n, used=bool(ok))
        if ok:
            t["theta"] = th
            t["rgb"] = True

    def _draw_blocks(self, blocks, scene=False):
        dmap = self.dmap

        def f(im):
            for b, col in zip(blocks, ((0, 255, 0), (255, 255, 0))):
                z = self.table_zm + b["top_h"]
                pix = [dmap.pixel([x, y, z])[:2] for x, y in b["poly"][:: max(1, len(b["poly"]) // 80)]]
                cv2.polylines(im, [np.round(pix).astype(np.int32).reshape(-1, 1, 2)], True, col, 1)
                g = dmap.pixel([*b["t"]["grasp"], z])[:2]
                cv2.circle(im, (int(g[0]), int(g[1])), 3, (0, 0, 255), -1)
            return im

        return f


    def make_job(self, s, blk, target_c, rot, target_poly=None, bias=None):
        """Grasp yaw, grasp point and the placing link6 xy for moving blk to (target_c, +rot)."""
        t = blk["t"]
        g = np.asarray(t["grasp"], float)
        learned = max(self.stem_shift.values())
        if learned > 0.0:
            room = float(np.linalg.norm(g - np.asarray(t["centroid"]))) + learned + 0.004
            shift = min(learned, max(0.0, t["stem_len"] - room))
            if shift > 0.001:
                ax = np.array([math.cos(math.radians(t["theta"])), math.sin(math.radians(t["theta"]))])
                g = g - ax * shift
                self.event("grasp_shift_applied", side=s, shift=round(shift, 4), grasp=np.round(g, 4))
        psi = G.wrap_deg(t["theta"] + 90.0) % 180.0
        cands = [psi, psi - 180.0]
        bias = self.grasp_rot_bias if bias is None else bias
        wrist_rot = rot - bias
        best = min(cands, key=lambda p: max(abs(p), abs(p + wrist_rot)))
        place_g = np.asarray(target_c) + G.rot2(rot) @ (g - blk["c"])
        job = {"side": s, "grasp": g, "yaw": best, "rot": rot, "wrist_rot": wrist_rot, "bias": bias, "place": place_g,
               "top_h": blk["top_h"], "theta": t["theta"], "c0": t["centroid"].copy(), "stem_len": t["stem_len"],
               "x_j": t["x_j"], "w_stem": t["w_stem"],
               "target_c": np.asarray(target_c), "target_poly": target_poly}
        self.event("job", side=s, grasp=np.round(g, 4), yaw=round(best, 1), rot=round(rot, 2),
                   wrist_rot=round(wrist_rot, 2),
                   place=np.round(place_g, 4), stem_w=round(t["w_stem"], 4), bar_w=round(t["w_bar"], 4),
                   length=round(t["length"], 4), top_h=round(blk["top_h"], 4))
        return job

    def zl(self, s, tip_h):
        """link6 z that puts arm s's fingertips ``tip_h`` above the table."""
        return self.z_contact[s] + tip_h

    def grasp_tip_h(self, job):
        top = job["top_h"]
        if self.init is not None:
            top = min(top, min(b["top_h"] for b in self.init))
        return max(0.004, 0.45 * top)

    def pick(self, s, job):
        self.phase("pick", side=s)
        g, yaw = job["grasp"], job["yaw"]
        top = job["top_h"]
        gx = self.link_xy(s, g, yaw)
        turn = self.wrist_turn(s, gx, yaw)
        if abs(turn) > WRIST_JOINT_DEG:
            alt = G.wrap_deg(yaw + 180.0)
            gx2 = self.link_xy(s, g, alt)
            turn2 = self.wrist_turn(s, gx2, alt)
            self.event("pick_yaw_planned", side=s, yaw=round(yaw, 1), turn=round(turn, 1), alt=round(alt, 1),
                       alt_turn=round(turn2, 1))
            if abs(turn2) < abs(turn):
                yaw, gx = alt, gx2
                job["yaw"] = alt
        hover = self.pose_at(s, [gx[0], gx[1], self.zl(s, top + HOVER_DZ)], yaw)
        self.grip[s] = 1.0
        st = yield from self.move(s, hover, max_actions=25, tol=0.006, rot_tol=3.0)
        if st != "reached":
            self.event("pick_unreachable", side=s, yaw=round(yaw, 1), status=st,
                       rot_err=round(G.q_angle_deg(self.pose(s)[3:], hover[3:]), 1))
            alt = G.wrap_deg(yaw + 180.0)
            gx2 = self.link_xy(s, g, alt)
            hover2 = self.pose_at(s, [gx2[0], gx2[1], self.zl(s, top + HOVER_DZ)], alt)
            st2 = yield from self.move(s, hover2, max_actions=20, tol=0.006, rot_tol=3.0)
            if st2 == "reached" or G.q_angle_deg(self.pose(s)[3:], hover2[3:]) < G.q_angle_deg(self.pose(s)[3:],
                                                                                                hover[3:]):
                yaw = alt
                job["yaw"] = alt
                hover = hover2
                gx = gx2
            self.event("pick_yaw_retry", side=s, yaw=round(yaw, 1), status=st2)
        low = self.pose_at(s, [gx[0], gx[1], self.zl(s, self.grasp_tip_h(job))], yaw)
        st = yield from self.move(s, low, max_step=DESCEND_STEP, max_actions=12, tol=0.003, rot_tol=2.0, settle=True)
        z_low = float(self.pose(s)[2])
        if z_low > low[2] + BLOCKED_DZ:
            self.event("grasp_blocked", side=s, z=round(z_low, 4), target=round(float(low[2]), 4),
                       yaw=round(yaw, 1))
            yield from self.move(s, hover, max_step=DESCEND_STEP, max_actions=6, tol=0.008, rot_tol=4.0)
            yaw = G.wrap_deg(yaw + 180.0)
            job["yaw"] = yaw
            gx = self.link_xy(s, g, yaw)
            hover = self.pose_at(s, [gx[0], gx[1], self.zl(s, top + HOVER_DZ)], yaw)
            yield from self.move(s, hover, max_actions=20, tol=0.006, rot_tol=3.0)
            low = self.pose_at(s, [gx[0], gx[1], self.zl(s, self.grasp_tip_h(job))], yaw)
            st = yield from self.move(s, low, max_step=DESCEND_STEP, max_actions=12, tol=0.003, rot_tol=2.0,
                                      settle=True)
            z_low = float(self.pose(s)[2])
            if z_low > low[2] + BLOCKED_DZ:
                self.event("grasp_blocked_again", side=s, z=round(z_low, 4), yaw=round(yaw, 1))
                yield from self.move(s, hover, max_step=DESCEND_STEP, max_actions=6, tol=0.01, rot_tol=5.0)
                return False
        self.event("grasp_descend", side=s, status=st, z=round(z_low, 4), target=round(float(low[2]), 4),
                   yaw_err=round(self.yaw_of(s) - yaw, 2), xy_err=np.round(self.pose(s)[:2] - gx, 4),
                   link_shift=np.round(gx - g, 4))
        self.save_frame(f"grasp_{s}")
        self.grip[s] = 0.0
        yield from self.wait(4)
        gr = self.obs["grip"][s]
        held = gr > HELD_MIN
        job["grip_first"] = gr
        self.event("grasp", side=s, grip=round(gr, 3), held=bool(held))
        wide = gr > max(WIDE_MIN, WIDE_RATIO * job["w_stem"] / GRIP_M_PER_UNIT)
        if held and wide and self.left_budget() > 90:
            ax = np.array([math.cos(math.radians(job["theta"])), math.sin(math.radians(job["theta"]))])
            room = float(np.linalg.norm(np.asarray(job["grasp"]) - job["c0"])) + 0.012
            shift = min(0.012, max(0.0, job["stem_len"] - room - 0.004))
            if shift >= 0.004:
                dxy = -ax * shift
                yield from self.close_regrasp(s, job, gx, yaw, z_low, dxy)
                gx = gx + dxy
                job["grasp"] = np.asarray(job["grasp"], float) + dxy
                gr = self.obs["grip"][s]
                held = gr > HELD_MIN
                self.event("wide_regrasp", side=s, grip=round(gr, 3), shifted=round(shift, 4),
                           held=bool(held), before=round(job.get("grip_first", gr), 3))
                if held:
                    for k in SIDES:
                        self.stem_shift[k] = min(max(self.stem_shift[k], shift), 0.020)
                    self.note("stem_shift", {k: round(v, 4) for k, v in self.stem_shift.items()})
        job["z_grasp"] = z_low
        gr_closed = gr
        lift = self.pose_at(s, [gx[0], gx[1], z_low + CARRY_DZ + 0.01], yaw)
        yield from self.move(s, lift, max_step=LIFT_STEP, max_actions=14, tol=0.008, rot_tol=4.0)
        gr = self.obs["grip"][s]
        slipping = held and gr < SLIP_RATIO * gr_closed
        held = held and gr > HELD_MIN and not slipping
        self.event("lifted", side=s, grip=round(gr, 3), closed=round(gr_closed, 3), slipping=bool(slipping),
                   held=bool(held))
        if slipping:
            down = self.pose_at(s, [gx[0], gx[1], z_low + PLACE_DZ], yaw)
            yield from self.move(s, down, max_step=LIFT_STEP, max_actions=8, tol=0.004, rot_tol=3.0)
            self.grip[s] = 1.0
            yield from self.wait(2)
            up = self.pose_at(s, [gx[0], gx[1], z_low + HOVER_DZ], yaw)
            yield from self.move(s, up, max_step=DESCEND_STEP, max_actions=5, tol=0.01, rot_tol=5.0)
            self.grip[s] = 0.0
        return held

    def close_regrasp(self, s, job, gx, yaw, z_low, dxy):
        """Open, move the fingertip centre by dxy, close again; leaves the block grasped."""
        self.grip[s] = 1.0
        yield from self.wait(2)
        up = self.pose_at(s, [gx[0], gx[1], z_low + HOVER_DZ], yaw)
        yield from self.move(s, up, max_step=DESCEND_STEP, max_actions=5, tol=0.008, rot_tol=4.0)
        gx = gx + np.asarray(dxy, float)
        low = self.pose_at(s, [gx[0], gx[1], z_low], yaw)
        yield from self.move(s, low, max_step=DESCEND_STEP, max_actions=8, tol=0.003, rot_tol=2.0, settle=True)
        self.grip[s] = 0.0
        yield from self.wait(4)

    def pick_retry(self, s, job):
        """pick(), and after an empty gripper re-measure that block and try once more."""
        held = yield from self.pick(s, job)
        if held or self.left_budget() < HOME_RESERVE + 90:
            return held
        self.grip[s] = 1.0
        yield from self.move_both({s: self.park_pose(s, job, up=False)}, max_actions=10, tol=0.03, rot_tol=10.0)
        self.grip[s] = 0.0
        yield from self.wait(1)
        tz, blocks = P.find_blocks(self.obs["depth"], self.dmap, self.region)
        near = [b for b in blocks if np.linalg.norm(G.polygon_centroid(b["poly"]) - job["c0"]) < 0.06]
        if not near:
            self.event("retry_block_lost", side=s, n=len(blocks))
            return False
        cur = min(near, key=lambda b: np.linalg.norm(G.polygon_centroid(b["poly"]) - job["c0"]))
        t = P.analyse_t(cur["poly"])
        if t is None:
            self.event("retry_t_analysis_failed", side=s)
            return False
        rot, iou = P.relative_rotation(cur["poly"], job["target_poly"], None)
        blk = {"poly": cur["poly"], "c": t["centroid"], "t": t, "top_h": cur["top_h"]}
        new = self.make_job(s, blk, job["target_c"], rot, target_poly=job["target_poly"], bias=job.get("bias"))
        self.event("regrasp", side=s, rot=round(rot, 2), iou=round(iou, 3),
                   moved=round(float(np.linalg.norm(t["centroid"] - job["c0"])), 4))
        job.clear()
        job.update(new)
        held = yield from self.pick(s, job)
        return held

    def park_pose(self, s, job, up=True):
        h = self.home[s]
        z = job.get("z_grasp", self.zl(s, job["top_h"])) + (CARRY_DZ + 0.06 if up else 0.08)
        xy = [h[0], h[1] + 0.12]
        yaw = job["yaw"] if up else job["yaw"] + job.get("wrist_rot", job["rot"])
        if not up and job.get("routed"):
            yaw = G.wrap_deg(self.yaw_of(s) + self.azimuth(s, self.pose(s)[:2])) - self.azimuth(s, xy)
        return self.pose_at(s, [xy[0], xy[1], z], yaw)

    def carry_xy(self, s, p):
        """Carry-height link6 xy for link6 target p (p, or the in-reach waypoint), and p's mount distance."""
        m = np.asarray(self.home[s][:2], float) + np.array([0.0, ARM_MOUNT_DY])
        d = np.asarray(p, float)[:2] - m
        r = float(np.linalg.norm(d))
        if r <= CARRY_REACH:
            return np.asarray(p, float)[:2].copy(), r
        return m + d * (CARRY_WAYPOINT_R / r), r

    def carry_turn_ok(self, s, p, yaw):
        """A carry beyond |yaw| WRIST_REACH_DEG is kept when the wrist joint stays within WRIST_EXT_DEG of home.

        Checked wherever the turn may finish: at the carry start (a turn done before the translation), at the
        carry point and at the place point.
        """
        cxy, _ = self.carry_xy(s, p)
        turn = max((self.wrist_turn(s, q, yaw) for q in (self.pose(s)[:2], cxy, p)), key=abs)
        ok = bool(abs(turn) <= WRIST_EXT_DEG)
        self.event("carry_joint", side=s, planned=round(G.wrap_deg(yaw), 1), turn=round(turn, 1), ok=ok)
        return ok

    def carry_route(self, s, p, yaw):
        """Yaw goals for a carry the short-way check rejected, turning at the carry point; or None."""
        cur = self.pose(s)[:2]
        y0 = self.yaw_of(s)
        a0 = self.azimuth(s, cur)
        u0 = G.wrap_deg(y0 + a0)
        cxy, _ = self.carry_xy(s, p)
        u_mid = u0 + self.azimuth(s, cxy) - a0
        d = G.wrap_deg(yaw - y0)
        best = None
        for turn in (d, d - math.copysign(360.0, d)):
            u_end = u_mid + turn
            u_place = u_end + self.azimuth(s, p) - self.azimuth(s, cxy)
            worst = max(abs(u_mid), abs(u_end), abs(u_place))
            if worst <= WRIST_EXT_DEG and (best is None or worst < best[0]):
                best = (worst, turn, u_end, u_place)
        if best is None:
            self.event("carry_route", side=s, planned=round(G.wrap_deg(yaw), 1), start_yaw=round(y0, 1),
                       joint=[round(u0, 1), round(u_mid, 1)], ok=False, joints=self.joints_deg(s))
            return None
        _, turn, u_end, u_place = best
        n = int(math.ceil(abs(turn) / ROUTE_STEP_DEG))
        goals = [y0 + turn * k / n for k in range(1, n + 1)]
        self.event("carry_route", side=s, planned=round(G.wrap_deg(yaw), 1), start_yaw=round(y0, 1),
                   turn=round(turn, 1), joint=[round(u0, 1), round(u_mid, 1), round(u_end, 1), round(u_place, 1)],
                   goals=[round(g, 1) for g in goals], ok=True, joints=self.joints_deg(s))
        return goals

    def carry_routed(self, s, cxy, z, goals):
        """Carry along carry_route's goals: translate at the current yaw, then turn through the goals there."""
        y0 = self.yaw_of(s)
        st = yield from self.move(s, self.pose_at(s, [cxy[0], cxy[1], z], y0), max_actions=20, tol=0.006, rot_tol=3.0)
        self.event("carry_route_moved", side=s, status=st, xy_err=np.round(self.pose(s)[:2] - cxy, 4),
                   joints=self.joints_deg(s))
        for k, g in enumerate(goals):
            last = k == len(goals) - 1
            st = yield from self.move(s, self.pose_at(s, [cxy[0], cxy[1], z], g), max_actions=25 if last else 10,
                                      tol=0.004 if last else 0.01, rot_tol=1.5 if last else 6.0, settle=last)
            if not last and st != "reached" and abs(G.wrap_deg(self.yaw_of(s) - g)) > 6.0:
                self.event("carry_route_stopped", side=s, goal=round(g, 1), yaw=round(self.yaw_of(s), 1), status=st,
                           joints=self.joints_deg(s))
                return st
        return st

    def place(self, s, job):
        self.phase("place", side=s)
        yaw = job["yaw"] + job.get("wrist_rot", job["rot"])
        p = self.link_xy(s, job["place"], yaw)
        zg = job.get("z_grasp", self.zl(s, self.grasp_tip_h(job)))
        route = None
        if abs(G.wrap_deg(yaw)) > WRIST_REACH_DEG and not self.carry_turn_ok(s, p, yaw):
            route = self.carry_route(s, p, yaw)
            if route is None:
                lim = math.copysign(WRIST_REACH_DEG - 2.0, G.wrap_deg(yaw))
                wrist_done = G.wrap_deg(lim - job["yaw"])
                blk_done = wrist_done + job.get("bias", self.grasp_rot_bias)
                tgt = np.asarray(job["target_c"]) + G.rot2(blk_done) @ (np.asarray(job["grasp"]) - np.asarray(job["c0"]))
                self.event("carry_reach_limited", side=s, planned=round(G.wrap_deg(yaw), 1), used=round(lim, 1),
                           left_for_correction=round(G.wrap_deg(yaw) - lim, 1))
                yaw = lim
                p = self.link_xy(s, tgt, yaw)
                job["reach_limited"] = True
        start = self.pose(s)[:2].copy()
        cxy, r = self.carry_xy(s, p)
        far = r > CARRY_REACH
        if far:
            self.event("carry_waypoint", side=s, r=round(r, 4), waypoint=np.round(cxy, 4),
                       gap=round(float(np.linalg.norm(p[:2] - cxy)), 4))
        carry = self.pose_at(s, [cxy[0], cxy[1], zg + CARRY_DZ], yaw)
        if route is None:
            st = yield from self.move(s, carry, max_actions=30, tol=0.004, rot_tol=1.5, settle=True)
        else:
            job["routed"] = True
            st = yield from self.carry_routed(s, cxy, zg + CARRY_DZ, route)
        yerr = G.wrap_deg(self.yaw_of(s) - yaw)
        self.event("carry", side=s, status=st, yaw_err=round(yerr, 2),
                   xy_err=np.round(self.pose(s)[:2] - cxy, 4), joints=self.joints_deg(s))
        if st == "stalled" and abs(yerr) > TURN_RETRY_DEG and route is None:
            stage = self.pose_at(s, [start[0], start[1], zg + CARRY_DZ], yaw)
            st0 = yield from self.move(s, stage, max_actions=22, tol=0.012, rot_tol=3.0)
            self.event("carry_turn_retry", side=s, status=st0, start=np.round(start, 4),
                       yaw_err=round(G.wrap_deg(self.yaw_of(s) - yaw), 2))
            st = yield from self.move(s, carry, max_actions=25, tol=0.004, rot_tol=1.5, settle=True)
            yerr = G.wrap_deg(self.yaw_of(s) - yaw)
            self.event("carry", side=s, status=st, yaw_err=round(yerr, 2),
                       xy_err=np.round(self.pose(s)[:2] - cxy, 4), retry=True)
        job["clean"] = bool(st == "reached" and abs(yerr) < 3.0 and not job.get("reach_limited") and not far)
        job["turned"] = bool(abs(yerr) < 3.0 and not job.get("reach_limited"))
        if st != "reached" and abs(yerr) > 5.0:
            yaw = self.yaw_of(s)
            wrist_done = G.wrap_deg(yaw - job["yaw"])
            blk_done = wrist_done + job.get("bias", self.grasp_rot_bias)
            tgt = np.asarray(job["target_c"]) + G.rot2(blk_done) @ (np.asarray(job["grasp"]) - np.asarray(job["c0"]))
            p = self.link_xy(s, tgt, yaw)
            cxy, _ = self.carry_xy(s, p)
            carry = self.pose_at(s, [cxy[0], cxy[1], zg + CARRY_DZ], yaw)
            st = yield from self.move(s, carry, max_actions=20, tol=0.004, rot_tol=2.0, settle=True)
            self.event("carry_partial_turn", side=s, wrist_done=round(wrist_done, 1), status=st,
                       xy_err=np.round(self.pose(s)[:2] - cxy, 4))
        low = self.pose_at(s, [p[0], p[1], zg + PLACE_DZ], yaw)
        st = yield from self.move(s, low, max_step=DESCEND_STEP, max_actions=10, tol=0.003, rot_tol=1.5, settle=True)
        self.event("place_descend", side=s, status=st, z=round(float(self.pose(s)[2]), 4))
        self.grip[s] = 1.0
        yield from self.wait(2)
        cxy, r = self.carry_xy(s, p)
        if r > CARRY_REACH:
            clear = self.pose_at(s, [p[0], p[1], zg + job["top_h"] - self.grasp_tip_h(job) + RELEASE_CLEAR], yaw)
            yield from self.move(s, clear, max_step=0.01, max_actions=4, tol=0.003, rot_tol=3.0)
            z_clear = float(self.pose(s)[2])
            back = self.pose_at(s, [cxy[0], cxy[1], float(clear[2])], yaw)
            yield from self.move(s, back, max_step=DESCEND_STEP, max_actions=6, tol=0.005, rot_tol=3.0)
            self.event("release_backoff", side=s, r=round(r, 4), clear_z=round(float(clear[2]), 4),
                       z=round(z_clear, 4), xy_err=np.round(self.pose(s)[:2] - cxy, 4))
            up = self.pose_at(s, [cxy[0], cxy[1], zg + HOVER_DZ + job["top_h"]], yaw)
        else:
            up = self.pose_at(s, [p[0], p[1], zg + HOVER_DZ + job["top_h"]], yaw)
        yield from self.move(s, up, max_step=DESCEND_STEP, max_actions=6, tol=0.01, rot_tol=5.0)
        self.grip[s] = 0.0
        self.save_frame(f"placed_{s}")


    def correction_pass(self, k):
        self.phase("check", k=k)
        yield from self.wait(1)
        now = yield from self.measure_best(f"check{k}")
        self.save_frame(f"check{k}", None if now is None else self._draw_blocks(now), depth=True)
        if now is None:
            return False
        A0, B0 = self.init
        errs = []
        for cur, tgt, s in ((now[0], A0, "left"), (now[1], B0, "right")):
            rot, iou, src = P.check_rotation(cur["poly"], tgt["poly"])
            rot_depth = rot
            rgb = bool(cur["t"]["rgb"] and tgt["t"]["rgb"])
            if rgb:
                rot = P.refine_rotation(rot, cur["t"]["theta"], tgt["t"]["theta"])
            dpos = float(np.linalg.norm(cur["c"] - tgt["c"]))
            errs.append((cur, tgt, s, rot, dpos, iou, rgb))
            self.event("check", k=k, side=s, dpos=round(dpos, 4), dang=round(rot, 2), iou=round(iou, 3), src=src,
                       rgb=rgb, dang_depth=round(rot_depth, 2))
        if k == 0:
            self.estimate_yaw_offset(((errs[0], "right"), (errs[1], "left")))
            self.estimate_twists(errs)
        else:
            self.observe_twists(errs, k)
        fix, weak = [], []
        for e in errs:
            _, _, _, rot, dpos, iou, rgb = e
            if iou >= P.CHECK_MIN_IOU:
                if dpos > FIX_POS or abs(rot) > FIX_ANG:
                    fix.append((e, False))
            elif rgb and abs(rot) > FIX_ANG:
                fix.append((e, True))
            elif dpos > FIX_POS or abs(rot) > FIX_ANG:
                weak.append(e)
        if weak or any(f[1] for f in fix):
            self.event("check_unreliable", k=k, sides=[e[2] for e in weak], iou=[round(e[5], 3) for e in weak],
                       dang=[round(e[3], 2) for e in weak], dpos=[round(e[4], 4) for e in weak],
                       turn_in_place=[f[0][2] for f in fix if f[1]])
        if not fix:
            return False
        fix.sort(key=lambda f: -max(0.0 if f[1] else f[0][4] / MEAS_POS_P90, abs(f[0][3]) / MEAS_ANG_P90))
        did = False
        for (cur, tgt, s, rot, dpos, _, _), in_place in fix:
            if self.left_budget() < HOME_RESERVE + 45:
                break
            job = self.make_job(s, cur, cur["c"] if in_place else tgt["c"], rot, target_poly=tgt["poly"],
                                bias=self.twist.get(s))
            held = yield from self.pick_retry(s, job)
            if held:
                yield from self.place(s, job)
                self.corrected[s] = job["bias"]
            yield from self.move_both({s: self.park_pose(s, job, up=False)}, max_actions=8, tol=0.03, rot_tol=10.0)
            did = True
        return did

    def estimate_twists(self, errs):
        """Each block's own twist from its first pass, and the episode's twist, at check0."""
        tws = []
        for cur, tgt, s, rot, dpos, iou, rgb in errs:
            j = self.first_pass.get(s)
            if j is None or not j.get("turned"):
                self.event("grasp_twist", k=0, side=s, src="first", ok=False)
                continue
            tw = j["bias"] - rot
            ok = bool(rgb and iou >= P.CHECK_MIN_IOU and abs(tw) <= 10.0)
            self.event("grasp_twist", k=0, side=s, src="first", used=round(j["bias"], 2), dang=round(rot, 2),
                       twist=round(tw, 2), ok=ok)
            if ok:
                self.twist[s] = tw
                tws.append(tw)
        if tws:
            b = float(np.mean(tws))
            self.event("rot_bias", dang=[round(e[3], 2) for e in errs], prior=round(self.grasp_rot_bias, 2),
                       bias=round(b, 2), applied=True, n=len(tws))
            self.grasp_rot_bias = b
        else:
            self.event("rot_bias_skip", dang=[round(e[3], 2) for e in errs])
        self.note("grasp_rot_bias", round(self.grasp_rot_bias, 2))

    def observe_twists(self, errs, k):
        """Turn the last correction of each block added to it (the block's twist), from this check.

        A correction turned the wrist by rot - used; the look shows the turn still needed, so
        the grasp added used - dang.  Only reliable looks (RGB yaws, outline IoU at the
        correction limit, |twist| <= 10 deg as for the first-pass estimate) count.
        """
        for cur, tgt, s, rot, dpos, iou, rgb in errs:
            used = self.corrected.pop(s, None)
            if used is None:
                continue
            tw = used - rot
            ok = bool(rgb and iou >= P.CHECK_MIN_IOU and abs(tw) <= 10.0)
            self.event("grasp_twist", k=k, side=s, src="correction", used=round(used, 2), dang=round(rot, 2),
                       twist=round(tw, 2), ok=ok)
            if ok:
                self.twist[s] = tw
        self.corrected.clear()

    def estimate_yaw_offset(self, pairs):
        """Fingertip offset o from link6's vertical axis, per arm, from the swap's errors.

        A block carried with a wrist turn ``rot`` lands off by e = (R(rot) - I) o,
        whatever the grasp yaw (the grasp and place terms cancel).  Only turns large
        enough to make the solve well conditioned are used.
        """
        for (cur, tgt, _, _, _, iou, _), arm in pairs:
            rot = self.placed.get(arm)
            if rot is None or abs(G.wrap_deg(rot)) < 40.0:
                self.event("yaw_offset_skip", side=arm, rot=None if rot is None else round(rot, 1))
                continue
            if iou < P.CHECK_MIN_IOU:
                self.event("yaw_offset_skip", side=arm, rot=round(rot, 1), iou=round(iou, 3))
                continue
            e = np.asarray(cur["c"]) - np.asarray(tgt["c"])
            o = self.yaw_off[arm] + np.linalg.solve(G.rot2(rot) - np.eye(2), e)
            ok = bool(np.linalg.norm(o) < MAX_OFFSET)
            self.event("yaw_offset", side=arm, rot=round(rot, 1), e=np.round(e, 4),
                       prior=np.round(self.yaw_off[arm], 4), o=np.round(o, 4), ok=ok)
            if ok:
                self.yaw_off[arm] = o
        self.note("yaw_off", {s: np.round(v, 4).tolist() for s, v in self.yaw_off.items()})


    def go_home(self):
        self.reserve = 0
        self.phase("home")
        for s in SIDES:
            self.grip[s] = 0.0
        if self.qdown:
            up = {}
            for s in SIDES:
                cur = self.pose(s)
                z = max(cur[2], self.home[s][2] + SAFE_LIFT * 0.6)
                up[s] = np.array([cur[0], cur[1], z, *cur[3:]])
            yield from self.move_both(up, max_actions=4, tol=0.02, rot_tol=20.0)
            above = {s: np.array([*(self.home[s][:3] + [0, 0, SAFE_LIFT]), *self.qdown[s]]) for s in SIDES}
            yield from self.move_both(above, max_actions=14, tol=0.02, rot_tol=8.0)
        for s in SIDES:
            self.grip[s] = 1.0 if self.home_grip[s] > 0.5 else 0.0
        yield from self.move_both({s: self.home[s].copy() for s in SIDES}, tol=0.005, rot_tol=2.0, max_actions=16)
        self.save_frame("home")
