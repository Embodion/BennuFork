"""Observation-only policy for align_blocks."""

import json
import math
import os
import time

import cv2
import numpy as np

from . import geom, perception as P, ruler as R, ruler_control

SIDES = ("left", "right")

TRANSIT_STEP = 0.040
DESCEND_STEP = 0.020
PUSH_STEP = 0.012
ROT_STEP_DEG = 15.0
PITCHES = (90.0, 75.0, 60.0, 45.0)

PUSH_DZ = 0.007
HOVER_DZ = 0.060
SAFE_LIFT = 0.10
VIEW_UP = 0.06

PROBE_STEP = 0.020
PROBE_LAG = 0.006
PROBE_MIN_DROP = 0.05
PROBE_MAX_ACTIONS = 30

SEED_OFFSETS = ((0.14, 0.0), (0.24, 0.02), (0.08, 0.08), (0.30, 0.06), (0.08, 0.20),
                (0.38, 0.0), (0.14, 0.24), (0.04, 0.0))
N_SEED = 2
FIRST_ARM_STOP_RUNWAY = 140
PUSH_MIN_RUNWAY = 75
N_SEED_OTHER = 2
HOP_DZ = 0.045
STANDOFF = 0.030
REFINE_TOL = 0.006
CORRECT_MAX = 0.05
LAND_SWEEP_PX = 50
LAND_SWEEP_FIRST_PX = 90
LAND_CLEAR_PX = 14
OPEN_LAND_PX = (33.0, 8.0)
WRIST_LAND_PX = (320, 144)
WRIST_LAND_R = 14
WRIST_LAND_FRAC = 0.40
TOP_MIN_FRAC = 0.35
TOP_MIN_CONTRAST = 15.0
MAX_RULER_MOVE = 0.13
PUSH_MAX_LEN = 0.06
HOME_RESERVE = 26



class Tracker:
    """Per-episode telemetry; never reads simulator state."""

    def __init__(self, path, task="align_blocks"):
        self.path = path
        self.task = task
        self.t0 = time.time()
        self.actions = 0
        self.events = []
        self.notes = {}
        self.frames = 0

    def tick(self, n=1):
        self.actions += int(n)

    def event(self, kind, **kw):
        rec = {"action": self.actions, "event": kind}
        for k, v in kw.items():
            rec[k] = _jsonable(v)
        self.events.append(rec)

    def note(self, key, value):
        self.notes[key] = _jsonable(value)

    def summary(self, outcome=None):
        return {
            "task": self.task,
            "wall_clock_s": round(time.time() - self.t0, 2),
            "total_actions": self.actions,
            "outcome": _jsonable(outcome),
            "notes": self.notes,
            "events": self.events[-400:],
        }

    def dump(self, directory, tag="episode", outcome=None):
        try:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"{tag}.json")
            with open(path, "w", encoding="utf-8") as fp:
                json.dump(self.summary(outcome), fp, indent=1)
            return path
        except Exception as exc:
            print(f"[align] telemetry dump failed: {exc}")
            return None


def _jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return np.round(v, 6).tolist()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


class AlignPolicy:
    budget = 1000

    def __init__(self, tracker=None, debug=False):
        self.tracker = tracker or Tracker(os.path.join(os.getcwd(), "runs", "align_blocks_program"))
        self.debug = bool(debug)
        self.reset()


    def reset(self):
        self.obs = None
        self.home = {}
        self.home_grip = {s: 1.0 for s in SIDES}
        self.hold = {}
        self.grip = {s: 1.0 for s in SIDES}
        self.qdown = {}
        self.gen = None
        self.audit = P.DepthAudit()
        self.plane = None
        self.H = {}
        self.calib_pts = {s: [] for s in SIDES}
        self.calib_pts["both"] = []
        self.z_contact = {}
        self.tool = None
        self.cubes = []
        self.step_count = 0
        self.finished = False
        self._audit_step = 0
        self.reserve = 0
        self._line_phi = None
        self.colour = None
        self.cubes_px = []
        self.calib_areas = {}
        self.ruler_px = None
        self.ruler_fixed = None
        self.n_refine = 0
        self.active_arm = None
        self.ruler_w = None
        self.frame_dumped = False
        self.n_debug_frames = 0
        self.table_first = None
        self.calib_tried = {}

    @property
    def actions_used(self):
        return self.tracker.actions


    def update_obs(self, obs):
        self.obs = obs or {}
        self.tracker.tick()
        self.step_count += 1
        vision = self.obs.get("vision", {}) or {}
        cam = vision.get("cam_head", {}) if isinstance(vision, dict) else {}
        depth = cam.get("depth") if isinstance(cam, dict) else None
        if self._audit_step < 8 or self.step_count % 40 == 0:
            self.audit.add(depth, "cam_head", self.step_count)
            self._audit_step += 1

    def get_action_now(self):
        """One action for the current observation (the eval loop calls this each step)."""
        if self.obs is None:
            return None
        if self.gen is None:
            self.gen = self._run()
        try:
            return next(self.gen)
        except StopIteration:
            self.finished = True
            self.gen = self._idle()
            return next(self.gen)


    def pose(self, side):
        state = self.obs.get("state", {}) or {}
        p = state.get(f"{side}_ee_pose")
        return None if p is None else np.asarray(p, dtype=np.float64).reshape(-1)[:7]

    def joint_grip(self, side):
        state = self.obs.get("state", {}) or {}
        g = state.get(f"{side}_ee_joint_state")
        return 1.0 if g is None else float(np.asarray(g, dtype=np.float64).reshape(-1)[0])

    def head_rgb(self):
        v = self.obs.get("vision", {}) or {}
        cam = v.get("cam_head") if isinstance(v, dict) else None
        if isinstance(cam, dict):
            for key in ("color", "rgb", "image"):
                if cam.get(key) is not None:
                    arr = np.asarray(cam[key])
                    if arr.ndim == 3 and arr.shape[2] >= 3:
                        return arr[:, :, :3].astype(np.uint8)
        return None

    def wrist_rgb(self, side):
        v = self.obs.get("vision", {}) or {}
        cam = v.get(f"cam_{side}_wrist") if isinstance(v, dict) else None
        if isinstance(cam, dict):
            for key in ("color", "rgb", "image"):
                if cam.get(key) is not None:
                    arr = np.asarray(cam[key])
                    if arr.ndim == 3 and arr.shape[2] >= 3:
                        return arr[:, :, :3].astype(np.uint8)
        return None

    def wrist_landing_light(self, side):
        """Light, unsaturated (set-square) fraction at the first probe's wrist landing pixel; None without an image."""
        img = self.wrist_rgb(side)
        if img is None:
            return None
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        h, w = hsv.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        disc = (xx - WRIST_LAND_PX[0]) ** 2 + (yy - WRIST_LAND_PX[1]) ** 2 <= WRIST_LAND_R ** 2
        light = (hsv[..., 1] < 60) & (hsv[..., 2] > 150)
        return float(light[disc].mean()) if disc.any() else None

    def head_depth(self):
        v = self.obs.get("vision", {}) or {}
        cam = v.get("cam_head") if isinstance(v, dict) else None
        if isinstance(cam, dict) and cam.get("depth") is not None:
            d = np.asarray(cam["depth"])
            if d.ndim >= 2:
                return d.reshape(d.shape[0], d.shape[1]).astype(np.float32)
        return None

    def dump_first_frame(self, img, depth):
        if self.frame_dumped or img is None or depth is None:
            return
        try:
            d = os.path.join(os.path.dirname(getattr(self.tracker, "path", ".") or "."), "frames")
            os.makedirs(d, exist_ok=True)
            tag = getattr(self, "epoch_tag", "ep")
            cv2.imwrite(os.path.join(d, f"{tag}_first_rgb.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            np.save(os.path.join(d, f"{tag}_first_depth.npy"), depth.astype(np.float32))
            self.frame_dumped = True
        except Exception as exc:
            self.tracker.event("frame_dump_failed", msg=str(exc)[:120])

    def save_debug_frame(self, label):
        """Persist the current head RGB-D observation under ``frames/`` (bounded count)."""
        img, depth = self.head_rgb(), self.head_depth()
        if img is None or depth is None or getattr(self, "n_debug_frames", 0) >= 12:
            return
        self.n_debug_frames = getattr(self, "n_debug_frames", 0) + 1
        try:
            d = os.path.join(os.path.dirname(getattr(self.tracker, "path", ".") or "."), "frames")
            os.makedirs(d, exist_ok=True)
            stem = f"{getattr(self, 'epoch_tag', 'ep')}_{self.actions_used:03d}_{label}"
            cv2.imwrite(os.path.join(d, stem + "_rgb.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            np.save(os.path.join(d, stem + "_depth.npy"), depth.astype(np.float32))
        except Exception as exc:
            self.tracker.event("frame_dump_failed", msg=str(exc)[:120])

    def instruction(self):
        inst = self.obs.get("instruction")
        if isinstance(inst, (list, tuple)):
            return " ".join(str(x) for x in inst)
        return str(inst or "")


    def _action(self, setpoints):
        act = {}
        for s in SIDES:
            p = setpoints.get(s)
            if p is None:
                p = self.hold.get(s)
            if p is None:
                p = self.pose(s)
            if p is None:
                p = np.array([0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0])
            act[f"{s}_ee_pose"] = np.asarray(p, dtype=np.float64)
            act[f"{s}_ee_joint_state"] = np.array([float(np.clip(self.grip.get(s, 1.0), 0.0, 1.0))])
        return act

    def _step_toward(self, side, goal, max_step, rot_step=ROT_STEP_DEG):
        cur = self.pose(side)
        if cur is None:
            return np.asarray(goal, dtype=np.float64)
        d = goal[:3] - cur[:3]
        n = float(np.linalg.norm(d))
        if n > max_step:
            d = d / n * max_step
        ang = geom.q_angle_deg(cur[3:], goal[3:])
        t = 1.0 if ang <= rot_step else rot_step / max(ang, 1e-9)
        q = geom.q_slerp(cur[3:], goal[3:], t)
        return np.concatenate([cur[:3] + d, q])

    def move(self, side, goal, max_step=TRANSIT_STEP, tol=0.006, rot_tol=5.0, max_actions=30, settle=False):
        """Servo one arm to ``goal``.  Returns 'reached' | 'stalled' | 'timeout' | 'budget'."""
        goal = np.asarray(goal, dtype=np.float64)
        self.hold[side] = goal.copy()
        stall, prev = 0, None
        for _ in range(int(max_actions)):
            if self._runway() <= self.reserve:
                return "budget"
            cur = self.pose(side)
            if cur is None:
                yield self._action({})
                continue
            err = float(np.linalg.norm(goal[:3] - cur[:3]))
            rerr = geom.q_angle_deg(cur[3:], goal[3:])
            moved = None if prev is None else float(np.linalg.norm(cur[:3] - prev[:3]))
            if err <= tol and rerr <= rot_tol and (not settle or (moved is not None and moved < 0.0012)):
                return "reached"
            if moved is not None and moved < 0.0009 and (err > tol or rerr > rot_tol):
                stall += 1
                if stall >= 4:
                    self.tracker.event("stall", side=side, err=round(err, 4), rerr=round(rerr, 1))
                    return "stalled"
            else:
                stall = 0
            prev = None if cur is None else cur.copy()
            yield self._action({side: self._step_toward(side, goal, max_step)})
        return "timeout"

    def move_both(self, goals, max_step=TRANSIT_STEP, tol=0.012, rot_tol=7.0, max_actions=25):
        goals = {s: np.asarray(g, dtype=np.float64) for s, g in goals.items()}
        for s, g in goals.items():
            self.hold[s] = g.copy()
        for _ in range(int(max_actions)):
            done = True
            for s, g in goals.items():
                cur = self.pose(s)
                if (
                    cur is None
                    or float(np.linalg.norm(g[:3] - cur[:3])) > tol
                    or geom.q_angle_deg(cur[3:], g[3:]) > rot_tol
                ):
                    done = False
                    break
            if done:
                break
            yield self._action({s: self._step_toward(s, g, max_step) for s, g in goals.items()})
        out = {}
        for s, g in goals.items():
            cur = self.pose(s)
            out[s] = 180.0 if cur is None else geom.q_angle_deg(cur[3:], g[3:])
        return out

    def wait(self, n=1):
        for _ in range(int(n)):
            yield self._action({})

    def _runway(self):
        total = getattr(self, "step_limit", None)
        if not total:
            return 10**9
        return int(total) - self.actions_used


    def refresh_plane(self):
        depth = self.head_depth()
        if depth is None:
            return None
        plane = P.TablePlane.fit(depth)
        self.plane = plane
        if plane.ok:
            self.tracker.note(
                f"plane_{self.step_count}",
                {"inlier_frac": round(plane.inlier_frac, 3), "coef": np.round(plane.coef, 4).tolist()},
            )
        return plane

    def see_cubes(self, side=None, depth_fallback=False):
        """Detect the three blocks and express them in the push arm's xy frame."""
        img = self.head_rgb()
        depth = self.head_depth()
        if img is None or depth is None:
            return [], None
        plane = self.refresh_plane()
        if plane is None or not plane.ok:
            return [], plane
        cubes = self.detect_blocks(img, depth, plane)
        if depth_fallback and len(cubes) != 3:
            geo = P.select_cubes(P.protruding_blobs(plane, depth, min_area=60), n=3)
            self.tracker.event("cubes_depth_fallback", gated=len(cubes), depth_only=len(geo))
            if len(geo) == 3:
                cubes = geo
        H = self.H.get(side) if side is not None else None
        out = []
        for b in cubes:
            c = np.asarray(b["centroid"], dtype=np.float64)
            world = None if H is None else geom.map_points(H, c[None])[0]
            ang_world, ang_src = None, None
            if H is not None:
                for name, poly in (("top", self._top_face_poly(img, b.get("raw"))), ("outline", b["poly"])):
                    if poly is None or len(poly) < 3:
                        continue
                    poly_w = geom.map_points(H, poly)
                    (_, _), _, ang = cv2.minAreaRect(poly_w.astype(np.float32))
                    ang_world = math.radians(((float(ang) + 45.0) % 90.0) - 45.0)
                    ang_src = name
                    break
            out.append(
                {
                    "centroid_px": c,
                    "world_xy": world,
                    "angle_world": ang_world,
                    "angle_src": ang_src,
                    "poly_px": b["poly"],
                    "area": b["area"],
                    "bbox": b["bbox"],
                    "convexity": b["convexity"],
                    "mask": b["mask"],
                }
            )
        if depth_fallback:
            self.tracker.event("block_angles", src=[o["angle_src"] for o in out],
                               deg=[None if o["angle_world"] is None else round(math.degrees(o["angle_world"]), 1)
                                    for o in out])
        self.cubes = out
        return out, plane

    @staticmethod
    def _top_face_poly(img, raw):
        """Outline of a block's top face: the brighter class of its silhouette.

        The head camera sees one or two side faces of each cube as well; the
        silhouette's rectangle then snaps toward the viewing direction.  The
        top face is parallel to the table, so its mapped outline keeps the
        block's yaw.  None when the split is weak (the silhouette is used).
        """
        if img is None or raw is None:
            return None
        raw = np.asarray(raw, bool)
        v = img.max(axis=2)
        vals = v[raw]
        if vals.size < 30:
            return None
        thr, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        hi = vals > thr
        if hi.all() or not hi.any() or float(vals[hi].mean() - vals[~hi].mean()) < TOP_MIN_CONTRAST:
            return None
        n, lab, st, _ = cv2.connectedComponentsWithStats((raw & (v > thr)).astype(np.uint8), connectivity=8)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[i, cv2.CC_STAT_AREA] < TOP_MIN_FRAC * vals.size:
            return None
        return geom.mask_polygon(lab == i)

    def detect_blocks(self, img, depth, plane):
        """Blocks = protruding pixels with the blocks' learned appearance.

        The appearance model is learned on the first frame where three equal
        compact protrusions are visible (arms at home).  Until it exists only
        the geometric test is used, and merged silhouettes are not split.
        """
        if self.colour is None or not self.colour.ok:
            blobs = P.protruding_blobs(plane, depth, min_area=60)
            cubes = P.select_cubes(blobs, n=3)
            if len(cubes) == 3:
                self.cubes_px = [np.asarray(b["centroid"], dtype=np.float64) for b in cubes]
                self.colour = P.ColourModel.learn(img, [b["raw"] for b in cubes])
                self.tracker.event("colour_learned", n_px=self.colour.n_px, ok=self.colour.ok)
            return cubes
        cmask = self.colour.mask(img)
        blobs = P.protruding_blobs(plane, depth, mask_extra=cmask, min_area=40)
        return P.select_cubes(blobs, n=3)

    def see_ruler(self, img, depth, plane):
        """The set square: long straight light edge standing on the table."""
        prot = plane.protrusion(depth) if (plane is not None and plane.ok) else None
        if prot is None:
            return None
        block_mask = None
        if self.colour is not None and self.colour.ok:
            block_mask = self.colour.mask(img)
        cand = R.candidate_mask(img, prot, block_mask, table_mask=self._table_img_mask(plane))
        line = R.fit_line(cand)
        if line is not None and self.ruler_px is not None:
            if line["length"] < 0.7 * self.ruler_px["length"]:
                line = self.ruler_px
        if line is None:
            line = self.ruler_px
        self.ruler_px = line
        return line

    def _table_img_mask(self, plane=None):
        """Tabletop region from the depth plane inliers; RGB fallback if no depth."""
        depth = self.head_depth()
        plane = plane if plane is not None else self.plane
        m = P.table_region_from_plane(plane, depth)
        if m is not None:
            return m
        img = self.head_rgb()
        return None if img is None else P.table_mask_rgb(img)

    def _push_map(self):
        """The push arm's image->table homography (or any fitted one)."""
        H = self.H.get(getattr(self, "push_side", None))
        if H is None:
            H = next(iter(self.H.values()), None)
        return H

    def ruler_world(self, line, cubes_world=None):
        """Ruler line in table coordinates, via the push arm's fitted map."""
        H = self._push_map()
        if line is None or H is None:
            return None
        p0 = geom.map_points(H, line["p0"][None])[0]
        p1 = geom.map_points(H, line["p1"][None])[0]
        d = p1 - p0
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return None
        d /= n
        nrm = np.array([-d[1], d[0]])
        pts = list(cubes_world) if cubes_world is not None else \
            [c["world_xy"] for c in self.cubes if c.get("world_xy") is not None]
        if not pts:
            return None
        side = 1.0 if float(np.mean([(p - p0) @ nrm for p in pts])) > 0 else -1.0
        return {"p0": p0, "p1": p1, "centre": 0.5 * (p0 + p1), "direction": d, "normal": nrm * side,
                "length": n, "band_px": float(line["band_px"])}

    def distance_to_ruler(self, cube, rw):
        """Gap between a block's near face and the ruler edge (metres).

        The block outline is mapped to the table with the push arm's fitted
        homography and projected onto the ruler normal; the smallest projected
        distance is the face facing the ruler, so the gap is that value.
        """
        if rw is None or cube.get("poly_px") is None or len(cube["poly_px"]) < 3:
            return None
        H = self._push_map()
        if H is None:
            return None
        poly_w = geom.map_points(H, np.asarray(cube["poly_px"], dtype=np.float64))
        proj = (poly_w - rw["p0"]) @ rw["normal"]
        return float(np.min(proj))

    def current_metrics(self, cubes=None):
        """Deviations from the best-fit row and each block's axis error (degrees)."""
        cubes = self.cubes if cubes is None else cubes
        pts = [c["world_xy"] for c in cubes if c.get("world_xy") is not None]
        if len(pts) < 2:
            return None
        c, d = geom.line_through(pts)
        devs = [geom.point_line_distance(p, c, d) for p in pts]
        line_ang = math.atan2(float(d[1]), float(d[0]))
        angs = []
        for cube in cubes:
            a = cube.get("angle_world")
            if a is None:
                angs.append(None)
                continue
            err = math.degrees(a - line_ang)
            err = ((err + 45.0) % 90.0) - 45.0
            angs.append(abs(err))
        return {
            "centroid": c,
            "direction": d,
            "line_angle_deg": math.degrees(line_ang),
            "devs_m": devs,
            "axis_err_deg": angs,
            "max_dev": float(max(devs)),
            "max_axis": float(max([a for a in angs if a is not None] or [0.0])),
        }


    def capture_tip(self, side, expect_px=None, gate_px=70.0):
        """Open a still arm's fingers; the changed pixels mark the fingertips."""
        before = self.head_rgb()
        self.grip[side] = 0.0 if self.grip.get(side, 1.0) > 0.5 else 1.0
        yield self._action({})
        yield self._action({})
        after = self.head_rgb()
        if before is None or after is None or before.shape != after.shape:
            return None
        blobs = geom.toggle_blobs(before, after)
        if expect_px is not None:
            blobs = [b for b in blobs if np.linalg.norm(b["centroid"] - expect_px) < gate_px]
        if not blobs:
            return None
        b = blobs[0]
        nearby = [v for v in blobs if v["area"] >= 0.15 * b["area"]
                  and np.linalg.norm(v["centroid"] - b["centroid"]) < 65.0]
        pixels = np.concatenate([v["pix"] for v in nearby])
        return {"px": geom.blob_tip(pixels), "centroid": pixels.mean(axis=0),
                "area": len(pixels)}

    def probe_contact(self, side, xy):
        """Descend until the reported pose stops following the command.

        A setpoint that is not followed at all (unreachable pose, IK failure)
        looks exactly like table contact from here, so a contact is only
        accepted after the arm has actually descended ``PROBE_MIN_DROP``; a pose
        that never moves means the point is out of reach, not that it is the
        table.  The first real episode calibrated against a false contact at the
        home height and every later action was 16 cm above the table.
        """
        q = self.qdown[side]
        start_z = float(self.pose(side)[2])
        self.tracker.event("probe_start", side=side, xy=np.round(xy, 4), z=round(start_z, 4))
        moved_once = False
        for _ in range(int(PROBE_MAX_ACTIONS)):
            cur = self.pose(side)
            cmd = np.array([xy[0], xy[1], cur[2] - PROBE_STEP, *q])
            self.hold[side] = cmd
            yield self._action({side: cmd})
            new = self.pose(side)
            if float(np.linalg.norm(new[:3] - cur[:3])) > PROBE_LAG:
                moved_once = True
            descended = start_z - float(new[2])
            if descended < PROBE_MIN_DROP:
                continue
            if cur[2] - new[2] < PROBE_LAG and np.linalg.norm(new[:2] - xy) < 0.012:
                cmd = np.array([xy[0], xy[1], new[2] - PROBE_STEP, *q])
                yield self._action({side: cmd})
                new2 = self.pose(side)
                if new[2] - new2[2] < PROBE_LAG:
                    z = float(min(new[2], new2[2]))
                    self.tracker.event("contact", side=side, z=round(z, 4), descended=round(start_z - z, 4))
                    return z
        self.tracker.event("contact_not_found" if moved_once else "point_unreachable",
                           side=side, xy=np.round(xy, 4))
        return None

    def around_blocks_px(self):
        """Image points beside the blocks (outside them), spread around the row."""
        if not self.cubes_px:
            return []
        cs = np.array(self.cubes_px, dtype=np.float64)
        c = cs.mean(axis=0)
        span = max(30.0, float(np.max(np.linalg.norm(cs - c, axis=1))))
        r = span + 40.0
        dirs = ((0.0, 1.0), (-1.0, 0.3), (1.0, 0.3), (0.0, -1.0))
        return [c + np.array(d) / np.linalg.norm(d) * (r if d[1] <= 0.5 else span * 0.6 + 40.0) for d in dirs]

    def calibrate_point(self, side, xy, hop=False):
        """Move to ``xy`` at push height and record the fingertip pixel.

        With ``hop`` the arm lifts over the scene first: the target is next to
        the blocks and a straight move at push height could sweep one of them.
        """
        zc = self.z_contact[side]
        q = self.qdown[side]
        if hop:
            cur = self.pose(side)
            if cur[2] < zc + HOP_DZ - 0.005:
                up = np.array([cur[0], cur[1], zc + HOP_DZ, *q])
                yield from self.move(side, up, max_step=TRANSIT_STEP, tol=0.008, max_actions=4)
            over = np.array([xy[0], xy[1], zc + HOP_DZ, *q])
            yield from self.move(side, over, max_step=TRANSIT_STEP, tol=0.008, max_actions=10)
        low = np.array([xy[0], xy[1], zc + PUSH_DZ, *q])
        st = yield from self.move(side, low, max_step=TRANSIT_STEP, tol=0.005, max_actions=18, settle=True)
        if st == "stalled" and float(self.pose(side)[2]) > zc + PUSH_DZ + 0.012:
            self.tracker.event("calib_move_stalled", side=side, xy=np.round(xy, 4))
            return False
        tip = yield from self.capture_tip(side)
        actual = self.pose(side)
        if tip is None:
            self.tracker.event("tip_not_found", side=side, xy=np.round(xy, 4))
            return False
        table = self.table_first
        u, v = (int(round(float(c))) for c in tip["px"])
        if table is not None and not (0 <= v < table.shape[0] and 0 <= u < table.shape[1] and table[v, u]):
            self.tracker.event("tip_off_table", side=side, px=np.round(tip["px"], 1), xy=np.round(xy, 4))
            return False
        if self._on_ruler_px(tip["px"]):
            self.tracker.event("tip_on_ruler", side=side, px=np.round(tip["px"], 1), xy=np.round(xy, 4))
            return False
        areas = self.calib_areas.setdefault(side, [])
        if len(areas) >= 2 and tip["area"] < 0.6 * float(np.median(areas)):
            self.tracker.event("tip_occluded", side=side, area=tip["area"], ref=float(np.median(areas)))
            return False
        areas.append(tip["area"])
        self.calib_pts[side].append((tip["px"], actual[:2].copy()))
        self.tracker.event(
            "calib_point", side=side, px=np.round(tip["px"], 1), xy=np.round(actual[:2], 4), area=tip["area"]
        )
        return True

    def fit_map(self, side, verbose=True):
        """Image -> table mapping, chosen by leave-one-out error, simplest first.

        Four calibration points that sit in a small cluster determine a
        homography *exactly* (rms 0) while extrapolating wildly outside the
        cluster -- in the v5 episode that mapped a 0.54 m set square as 3.8 m.
        Models are therefore compared by leave-one-out error and the simplest
        model that is not clearly worse wins.
        """
        pts = self.calib_pts[side]
        if len(pts) < 2:
            return None
        px = np.array([p for p, _ in pts], dtype=np.float64)
        xy = np.array([q for _, q in pts], dtype=np.float64)
        makers = []
        if len(pts) >= 5:
            makers.append(("homography", lambda a, b: geom.fit_homography(a, b)))
        if len(pts) >= 4:
            makers.append(("affine", geom.fit_affine))
        def _similarity(a, b):
            H = geom.fit_similarity(a, b)
            return H, None if H is None else geom.model_rms(H, a, b)

        makers.append(("similarity", _similarity))
        scored = []
        for name, make in makers:
            H, rms = make(px, xy)
            if H is None:
                continue
            if len(pts) >= 4:
                errs = []
                for k in range(len(pts)):
                    keep = np.arange(len(pts)) != k
                    Hk, _ = make(px[keep], xy[keep])
                    if Hk is not None:
                        errs.append(float(np.linalg.norm(geom.map_points(Hk, px[k][None])[0] - xy[k])))
                score = float(np.median(errs)) if errs else rms
                score = max(score, 0.0)
            else:
                score = rms if rms is not None else 0.0
            scored.append((name, H, rms, score))
        if not scored:
            return None
        scored.sort(key=lambda t: t[3])
        best = scored[0]
        order = {"similarity": 0, "affine": 1, "homography": 2}
        for cand in scored:
            if order[cand[0]] < order[best[0]] and cand[3] <= max(best[3] * 1.5, best[3] + 0.002):
                best = cand
        if verbose:
            self.tracker.event("map_fit", side=side, model=best[0],
                               loo=round(best[3], 5),
                               all={c[0]: round(c[3], 5) for c in scored})
        return best[1], best[2], best[0]

    def calibrate_arm(self, side, shared_zc=None, n_points=N_SEED, fit=True, stop_runway=None):
        """Pitch down, measure the table contact height, fit the image->xy map.

        Every calibration point lies in the empty strip in front of the arm,
        and each hover is checked against the blocks/set-square masks before
        the arm descends.  In the first real episode the "points around the
        blocks" swept the set square and pushed two blocks together, which then
        hid them from the camera -- the scene must not be touched here.
        """
        self.tracker.event("calibrate_start", side=side)
        target = self.qdown.get(side)
        for pitch in (() if target is not None else PITCHES):
            cand = geom.pitch_quat(self.home[side][3:], pitch)
            goal = np.array([*self.home[side][:3], *cand])
            yield from self.move(side, goal, max_step=TRANSIT_STEP, rot_tol=6.0, max_actions=10)
            err = geom.q_angle_deg((self.pose(side))[3:], cand)
            self.tracker.event("pitch_try", side=side, pitch=pitch, rot_err=round(err, 1))
            if err <= 7.0:
                target = cand
                break
        if target is None:
            self.tracker.event("no_reachable_pitch", side=side)
            return False
        self.qdown[side] = target
        sign = 1.0 if side == "left" else -1.0
        h = self.home[side]
        keepout = self.keepout_masks()
        zc = shared_zc
        if zc is not None:
            self.z_contact[side] = zc
        tried = self.calib_tried.setdefault(side, set())
        for k, (fwd, lat) in enumerate(SEED_OFFSETS):
            floor = self.reserve + 50 if stop_runway is None else max(stop_runway, self.reserve + 50)
            if len(self.calib_pts[side]) >= n_points or self._runway() <= floor:
                break
            if k in tried:
                continue
            tried.add(k)
            xy = np.array([h[0] + sign * lat, h[1] + fwd], dtype=np.float64)
            hover_z = (zc + HOP_DZ) if zc is not None else h[2] + SAFE_LIFT
            cur = self.pose(side)
            if cur is not None and cur[2] < hover_z - 0.005:
                st_up = yield from self.move(side, np.array([cur[0], cur[1], hover_z, *target]),
                                             max_step=TRANSIT_STEP, tol=0.008, max_actions=10)
                self.tracker.event("calib_lift", side=side, z=round(float(self.pose(side)[2]), 4), st=st_up)
            above = np.array([xy[0], xy[1], hover_z, *target])
            st = yield from self.move(side, above, max_step=TRANSIT_STEP, tol=0.008, max_actions=12)
            self.tracker.event("calib_goto", side=side, xy=np.round(xy, 4), z=round(float(self.pose(side)[2]), 4),
                               st=st)
            if st == "budget":
                break
            if st == "stalled":
                continue
            tip = yield from self.capture_tip(side)
            self.tracker.event("calib_hover", side=side, xy=np.round(xy, 4), first=zc is None,
                               px=None if tip is None else np.round(tip["px"], 1),
                               area=None if tip is None else int(tip["area"]))
            if not self._landing_clear(tip, xy, keepout, first=zc is None, side=side):
                self.tracker.event("calib_skip_occupied", side=side, xy=np.round(xy, 4),
                                   px=None if tip is None else np.round(tip["px"], 1))
                continue
            if zc is None:
                light = self.wrist_landing_light(side)
                if light is not None and light >= WRIST_LAND_FRAC:
                    self.tracker.event("probe_skip_wrist", side=side, xy=np.round(xy, 4), light=round(light, 3))
                    continue
                zc = yield from self.probe_contact(side, xy)
                if zc is None:
                    continue
                self.z_contact[side] = zc
            yield from self.calibrate_point(side, xy)
        if zc is None:
            return False
        if not fit:
            return len(self.calib_pts[side]) > 0
        fit = self.fit_map(side)
        if fit is None:
            self.tracker.event("calibration_failed", side=side, n=len(self.calib_pts[side]))
            return False
        H, rms, kind = fit
        self.H[side] = H
        self.tracker.note(f"calib_{side}", {"n": len(self.calib_pts[side]), "rms": rms, "fit": kind,
                                            "z_contact": self.z_contact[side]})
        self.tracker.event(
            "calibrated",
            side=side,
            n=len(self.calib_pts[side]),
            rms=None if rms is None else round(rms, 4),
            fit=kind,
        )
        return True

    def calibrate_both(self, side):
        """Calibrate ``side`` then the other arm; True when both arms have points."""
        ok = yield from self.calibrate_arm(side, fit=False, stop_runway=FIRST_ARM_STOP_RUNWAY)
        if not ok and self.z_contact.get(side) is None:
            self.tracker.event("abort_calibration")
            return False
        other = "right" if side == "left" else "left"
        yield from self.park_arm(side, max_actions=6)
        if self._runway() > self.reserve + 40:
            n_other = max(1, 3 - len(self.calib_pts[side])) if len(self.calib_pts[side]) >= 2 else N_SEED_OTHER
            self.tracker.event("calib_other_target", side=other, n=n_other)
            yield from self.calibrate_arm(other, shared_zc=self.z_contact[side], n_points=n_other, fit=False,
                                          stop_runway=PUSH_MIN_RUNWAY)
            yield from self.park_arm(other, max_actions=6)
        for arm in (side, other):
            if not self.calib_pts[arm] and self._runway() > self.reserve + 40:
                self.tracker.event("calib_coverage_retry", side=arm)
                yield from self.calibrate_arm(arm, shared_zc=self.z_contact.get(side), n_points=1, fit=False,
                                              stop_runway=PUSH_MIN_RUNWAY)
                yield from self.park_arm(arm, max_actions=6)
        if not all(self.calib_pts[arm] for arm in SIDES):
            self.tracker.event("abort_calibration", why="one_sided_map",
                               n={arm: len(self.calib_pts[arm]) for arm in SIDES})
            return False
        return True

    def refine_here(self, side, normal=None):
        """Capture the fingertip at the current pose and add it to the map.

        With ``normal`` (a unit push direction) the measurement is a local
        correction only: the gate and the returned error use the component
        along ``normal``; the map is not refitted.  Error along a straight
        edge does not change where the edge is pushed.

        Returns the old map's error vector ``pred - actual`` (metres), or None
        when no fingertip was found.  Blocks and fingertip are mapped by the
        same homography, so near the push site the block's mapped position
        carries the same error and the push line is corrected by ``-err``.
        """
        H_old = self.H.get(side)
        if H_old is None:
            return None
        for arm in SIDES:
            p = self.pose(arm)
            if p is not None:
                self.hold[arm] = p.copy()
        self.grip[side] = 0.0
        yield self._action({})
        actual = self.pose(side).copy()
        expected = geom.map_points(np.linalg.inv(H_old), actual[:2][None])[0]
        tip = yield from self.capture_tip(side, expect_px=expected, gate_px=45.0)
        self.grip[side] = 0.0
        yield self._action({})
        if tip is None or H_old is None or actual is None:
            self.tracker.event("refine_no_tip", side=side)
            return None
        pred = geom.map_points(H_old, np.asarray(tip["px"], dtype=np.float64)[None])[0]
        err_vec = pred - actual[:2]
        if normal is not None and np.all(np.isfinite(err_vec)):
            normal = np.asarray(normal, dtype=np.float64)
            along = float(err_vec @ normal)
            tangent = float(np.linalg.norm(err_vec - along * normal))
            ok = abs(along) <= CORRECT_MAX and tangent <= 2 * CORRECT_MAX
            self.tracker.event("refine_normal" if ok else "refine_rejected", side=side,
                               px=np.round(tip["px"], 1), expected=np.round(expected, 1),
                               along=round(along, 4), tangent=round(tangent, 4))
            return along * normal if ok else None
        if not np.all(np.isfinite(err_vec)) or np.linalg.norm(err_vec) > CORRECT_MAX:
            self.tracker.event("refine_rejected", side=side, px=np.round(tip["px"], 1),
                               expected=np.round(expected, 1), err=float(np.linalg.norm(err_vec)))
            return None
        self.calib_pts[side].append((tip["px"], actual[:2].copy()))
        self.fit_shared()
        self.n_refine += 1
        self.tracker.event("refine", side=side, px=np.round(tip["px"], 1), xy=np.round(actual[:2], 4),
                           err=round(float(np.linalg.norm(err_vec)), 4), err_vec=np.round(err_vec, 4),
                           n=len(self.calib_pts["both"]))
        return err_vec

    def fit_shared(self):
        """One image->table map from both arms' fingertip points.

        Both arms report end-effector poses in the same env frame, so their
        points belong to one map.  One arm alone only covers its own side of
        the scene (v6: the right-hand block mapped ~13 cm off).
        """
        self.calib_pts["both"] = list(self.calib_pts["left"]) + list(self.calib_pts["right"])
        fit = self.fit_map("both")
        if fit is None:
            return False
        H, rms, kind = fit
        for s in SIDES:
            self.H[s] = H
        self.tracker.note("calib_both", {"n": len(self.calib_pts["both"]), "rms": rms, "fit": kind,
                                         "n_left": len(self.calib_pts["left"]),
                                         "n_right": len(self.calib_pts["right"])})
        self.tracker.event("calibrated_shared", n=len(self.calib_pts["both"]), fit=kind,
                           rms=None if rms is None else round(rms, 4))
        return True

    def park_arm(self, side, max_actions=10):
        """Lift an arm out of the scene and back over its home position."""
        cur = self.pose(side)
        if cur is None:
            return
        zc = self.z_contact.get(side)
        q = self.qdown.get(side, self.home[side][3:])
        lift_z = (zc + HOVER_DZ) if zc is not None else cur[2]
        if cur[2] < lift_z - 0.008:
            yield from self.move(side, np.array([cur[0], cur[1], lift_z, *q]), max_step=TRANSIT_STEP,
                                 tol=0.010, max_actions=4)
        h = self.home[side]
        yield from self.move(side, np.array([h[0], h[1], max(lift_z, h[2] - 0.02), *q]), max_step=TRANSIT_STEP,
                             tol=0.015, rot_tol=8.0, max_actions=max_actions)

    def arm_for(self, xy):
        """Prefer the nearer calibrated arm; switching and parking cost motion.

        A left/right half-plane split repeatedly switched at the middle of the
        table into an unreachable right-arm hover. Reported poses provide a
        better local choice and retain the already-positioned arm when close.
        """
        active = getattr(self, "active_arm", None)
        candidates = []
        for arm in SIDES:
            if arm not in self.z_contact or arm not in self.qdown:
                continue
            pose = self.pose(arm)
            if pose is not None:
                distance = float(np.linalg.norm(np.asarray(xy) - pose[:2]))
                candidates.append((distance + (2 * TRANSIT_STEP if arm != active else 0.0), arm))
        if candidates:
            return min(candidates)[1]
        mid = 0.5 * (float(self.home["left"][0]) + float(self.home["right"][0]))
        pref = "left" if float(xy[0]) < mid else "right"
        if pref in self.z_contact and pref in self.qdown:
            return pref
        return self.push_side

    def keepout_masks(self):
        """Image-space keep-out: the blocks and the set square, dilated."""
        img, depth = self.head_rgb(), self.head_depth()
        out = {"blocks": None, "ruler": None}
        if img is None or depth is None:
            return out
        plane = self.plane if (self.plane is not None and self.plane.ok) else P.TablePlane.fit(depth)
        prot = plane.protrusion(depth) if plane is not None and plane.ok else None
        if prot is None:
            return out
        blk = None
        if self.colour is not None and self.colour.ok:
            blk = self.colour.mask(img)
        if blk is not None:
            out["blocks"] = cv2.dilate(blk.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        cand = R.candidate_mask(img, prot, blk, table_mask=self._table_img_mask(plane))
        line = R.fit_line(cand)
        if line is not None:
            m = np.zeros(prot.shape, np.uint8)
            cv2.line(m, tuple(np.int32(line["p0"])), tuple(np.int32(line["p1"])), 1,
                     int(max(8, line["band_px"] + 24)))
            out["ruler"] = m > 0
        return out

    def _landing_clear(self, tip, xy, keepout, first=False, side=None):
        """True when descending at ``xy`` cannot land on a block or the set square."""
        if tip is not None:
            sweep = LAND_SWEEP_FIRST_PX if first else LAND_SWEEP_PX
            for k in range(0, sweep + 1, 5):
                if self._in_keepout(np.asarray(tip["px"]) + np.array([0.0, float(k)]), keepout):
                    return False
            if side is not None and not first and self.grip.get(side, 0.0) > 0.5:
                inward = 1.0 if side == "left" else -1.0
                land = np.asarray(tip["px"], dtype=np.float64) + np.array([inward * OPEN_LAND_PX[0], OPEN_LAND_PX[1]])
                if self._on_ruler_px(land):
                    self.tracker.event("calib_open_landing_on_ruler", side=side, px=np.round(land, 1))
                    return False
        pts = list(self.calib_pts["left"]) + list(self.calib_pts["right"])
        if len(pts) >= 2:
            px = np.array([p for p, _ in pts], dtype=np.float64)
            wxy = np.array([q for _, q in pts], dtype=np.float64)
            inv = geom.fit_similarity(wxy * np.array([1.0, -1.0]), px * np.array([1.0, -1.0]))
            if inv is not None:
                land = geom.map_points(inv, (np.asarray(xy, dtype=np.float64) * np.array([1.0, -1.0]))[None])[0]
                land = land * np.array([1.0, -1.0])
                for du in range(-LAND_CLEAR_PX, LAND_CLEAR_PX + 1, 7):
                    for dv in range(-LAND_CLEAR_PX, LAND_CLEAR_PX + 1, 7):
                        if self._in_keepout(land + np.array([du, dv], dtype=np.float64), keepout):
                            return False
        return True

    def _on_ruler_px(self, px):
        """``px`` lies on the set square seen in the first view (capture rejection band)."""
        line = self.ruler_px
        if line is None:
            return False
        off = np.asarray(px, dtype=np.float64) - line["centre"]
        return abs(float(off @ line["normal"])) <= line["band_px"] + 12.0 and \
            abs(float(off @ line["direction"])) <= 0.5 * line["length"] + 10.0

    @staticmethod
    def _in_keepout(px, keepout):
        u, v = int(round(float(px[0]))), int(round(float(px[1])))
        for m in keepout.values():
            if m is None:
                continue
            h, w = m.shape
            if 0 <= v < h and 0 <= u < w and m[v, u]:
                return True
        return False


    def go_home(self):
        self.reserve = 0
        self.tracker.event("home_start")
        for s in SIDES:
            zc = self.z_contact.get(s)
            cur = self.pose(s)
            if cur is None:
                continue
            if zc is not None and cur[2] < zc + HOVER_DZ:
                up = np.array([cur[0], cur[1], zc + HOVER_DZ, *self.qdown.get(s, cur[3:])])
                yield from self.move(s, up, max_step=DESCEND_STEP, tol=0.012, max_actions=5)
            self.grip[s] = 1.0 if self.home_grip[s] > 0.5 else 0.0
        goals = {s: self.home[s].copy() for s in SIDES if s in self.home}
        if goals:
            yield from self.move_both(goals, max_step=TRANSIT_STEP, tol=0.008, rot_tol=5.0, max_actions=22)
        self.hold.update({s: self.home[s].copy() for s in SIDES if s in self.home})
        self.tracker.event("home_done")


    def _idle(self):
        while True:
            yield self._action({})

    def _run(self):
        for s in SIDES:
            p = self.pose(s)
            if p is None:
                self.tracker.event("missing_pose", side=s)
                yield from self._idle()
                return
            self.home[s] = p.copy()
            self.hold[s] = p.copy()
            self.home_grip[s] = self.joint_grip(s)
            self.grip[s] = 1.0 if self.home_grip[s] > 0.5 else 0.0
        self.tracker.note("home", {s: self.home[s].round(4).tolist() for s in SIDES})
        self.tracker.note("instruction", self.instruction())
        self.tracker.event("init", depth=self.audit.summary())
        img, depth = self.head_rgb(), self.head_depth()
        self.dump_first_frame(img, depth)

        side = self._pick_side()
        self.push_side = side
        self.tracker.note("push_side", side)
        if img is not None and depth is not None:
            plane = self.plane if (self.plane is not None and self.plane.ok) else P.TablePlane.fit(depth)
            line = self.see_ruler(img, depth, plane)
            self.table_first = P.table_region_from_plane(plane, depth)
            self.tracker.event("ruler_first", found=line is not None,
                               length=None if line is None else round(line["length"], 1),
                               centre=None if line is None else np.round(line["centre"], 1))
        for s in SIDES:
            if s != side:
                self.grip[s] = 0.0

        self.reserve = HOME_RESERVE
        for pitch in PITCHES:
            pending = [s for s in SIDES if s not in self.qdown]
            if not pending:
                break
            goals = {s: np.array([*self.home[s][:3], *geom.pitch_quat(self.home[s][3:], pitch)])
                     for s in pending}
            errors = yield from self.move_both(goals, max_actions=10, tol=0.008, rot_tol=6.0)
            for s in pending:
                self.tracker.event("pitch_parallel", side=s, pitch=pitch, rot_err=round(errors[s], 1))
                if errors[s] <= 7.0:
                    self.qdown[s] = goals[s][3:].copy()
        if not (yield from self.calibrate_both(side)):
            yield from self.go_home()
            yield from self._idle()
            return
        if not self.fit_shared():
            self.tracker.event("abort_calibration", why="shared_fit")
            yield from self.go_home()
            yield from self._idle()
            return
        self.active_arm = side
        first_line = self.ruler_px
        if first_line is not None and self.cubes_px:
            cw = [geom.map_points(self.H[side], np.asarray(c)[None])[0] for c in self.cubes_px]
            self.ruler_fixed = self.ruler_world(first_line, cubes_world=cw)
            if self.ruler_fixed is not None:
                self.tracker.event("ruler_fixed", length=round(self.ruler_fixed["length"], 3),
                                   p0=np.round(self.ruler_fixed["p0"], 4), p1=np.round(self.ruler_fixed["p1"], 4))
        aligned = yield from ruler_control.push_with_ruler(self)
        self.tracker.event("align_result", aligned=bool(aligned))
        yield from self.go_home()
        cubes, plane = self.see_cubes(side)
        line = self.see_ruler(self.head_rgb(), self.head_depth(), plane)
        rw = self.ruler_world(line)
        if len(cubes) == 3 and rw is not None:
            gaps = [self.distance_to_ruler(c, rw) for c in cubes]
            gaps = [g if g is not None else 1.0 for g in gaps]
            self.tracker.event("final_metrics", gaps=np.round(gaps, 4),
                               spread=round(float(np.max(gaps) - np.min(gaps)), 4))
        self.tracker.note("depth_audit", self.audit.summary())
        yield from self._idle()

    def _pick_side(self):
        """Push with the arm whose side of the image holds more of the scene."""
        img = self.head_rgb()
        if img is None:
            return "left"
        depth = self.head_depth()
        plane = P.TablePlane.fit(depth) if depth is not None else None
        cubes = self.detect_blocks(img, depth, plane) if (plane is not None and plane.ok) else []
        if not cubes:
            return "left"
        u = float(np.mean([b["centroid"][0] for b in cubes]))
        self.tracker.event("pick_side", mean_u=round(u, 1), width=int(img.shape[1]))
        return "left" if u < img.shape[1] / 2.0 else "right"
