"""solve_equation observation policy (solve_equation_program line)."""

import json
import math
import os

import cv2
import numpy as np

from . import calib as C
from . import geom as G
from . import vision as V

SIDES = ("left", "right")
BUDGET = 300
HOME_RESERVE = 22

TRANSIT_STEP = 0.04
DESCEND_STEP = 0.02
ROT_STEP_DEG = 18.0
VIEW_UP = 0.06
PITCHES = (90.0, 80.0, 70.0, 60.0)
CALIB_POSES = (
    (0.06, 0.10, 0.07),
    (0.18, 0.16, 0.12),
    (0.08, 0.28, 0.15),
    (0.20, 0.32, 0.07),
)
LOW_BOX = ((-0.06, 0.30), (0.02, 0.40))
LOW_UP = 0.02
N_LOW = 4
PROBE_STEP = 0.008
PROBE_LAG = 0.004
HOVER_DZ = 0.08
PLACE_GAP = 0.006
GRIP_EMPTY = 0.22


def _env_dir():
    return os.environ.get("NSA_TELEMETRY_DIR") or os.environ.get("WG_TELEMETRY_DIR")


class SolveEquationPolicy:
    budget = BUDGET

    def __init__(self, tracker=None, debug=False):
        self.tracker = tracker
        self.debug = bool(debug)
        self.reset()

    def reset(self):
        self.obs = None
        self.raw = None
        self.home = None
        self.home_grip = {s: 1.0 for s in SIDES}
        self.hold = {}
        self.grip = {s: 1.0 for s in SIDES}
        self.gen = None
        self.qdown = {}
        self.samples = []
        self.z_contact = {}
        self.model = None
        self.plane_img = None
        self.reserve = 0
        self.frames = 0
        self.audits = 0
        self.state = "init"


    @property
    def actions_used(self):
        return 0 if self.tracker is None else self.tracker.action_count

    def update_obs(self, obs):
        self.raw = obs or {}
        state = self.raw.get("state", {}) or {}
        vision = self.raw.get("vision", {}) or {}
        o = {"pose": {}, "grip": {}, "cams": {}}
        for s in SIDES:
            p = state.get(f"{s}_ee_pose")
            o["pose"][s] = None if p is None else np.asarray(p, float).reshape(-1)[:7]
            g = state.get(f"{s}_ee_joint_state")
            o["grip"][s] = 1.0 if g is None else float(np.asarray(g, float).reshape(-1)[0])
        if isinstance(vision, dict):
            for name, cam in vision.items():
                if not isinstance(cam, dict):
                    continue
                img = None
                for key in ("color", "rgb", "image"):
                    if cam.get(key) is not None:
                        img = np.asarray(cam[key])[:, :, :3].astype(np.uint8)
                        break
                dep = cam.get("depth")
                if dep is not None:
                    dep = np.asarray(dep, np.float32)
                    dep = dep.reshape(dep.shape[:2])
                o["cams"][name] = {"img": img, "depth": dep}
        head = o["cams"].get("cam_head", {})
        o["img"] = head.get("img")
        o["depth"] = head.get("depth")
        o["instruction"] = self.raw.get("instruction")
        self.obs = o
        if self.tracker is not None:
            self.tracker.tick()
        self.audit_obs(vision)

    def act(self):
        if self.obs is None or any(self.obs["pose"][s] is None for s in SIDES):
            return None
        if self.home is None:
            self.home = {s: self.obs["pose"][s].copy() for s in SIDES}
            self.hold = {s: self.home[s].copy() for s in SIDES}
            self.home_grip = dict(self.obs["grip"])
            self.grip = {s: 1.0 if self.home_grip[s] > 0.5 else 0.0 for s in SIDES}
            self.note("home", {s: self.home[s].round(4).tolist() for s in SIDES})
            self.note("home_grip", self.home_grip)
            self.note("instruction", str(self.obs.get("instruction"))[:300])
            self.gen = self._run()
        try:
            return next(self.gen)
        except StopIteration:
            self.gen = self._idle()
            return next(self.gen)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            self.event("exception", where=self.state, err=f"{type(exc).__name__}: {exc}"[:300])
            self.gen = self._after_error()
            return next(self.gen)

    def _after_error(self):
        try:
            yield from self.go_home_all()
        except Exception as exc:
            self.event("exception_home", err=f"{type(exc).__name__}: {exc}"[:300])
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

    def _tag(self):
        return getattr(self.tracker, "episode_tag", None) or "ep"

    def save_img(self, tag, img_rgb, limit=60):
        d = _env_dir()
        if not d or img_rgb is None or self.frames >= limit:
            return None
        try:
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            p = os.path.join(out, f"{self._tag()}_{self.actions_used:04d}_{tag}.png")
            cv2.imwrite(p, cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2BGR))
            self.frames += 1
            return p
        except Exception as exc:
            print(f"[solve_equation_program] frame save failed: {exc}")
            return None

    def save_npz(self, tag, **arrays):
        d = _env_dir()
        if not d:
            return
        try:
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            np.savez_compressed(os.path.join(out, f"{self._tag()}_{self.actions_used:04d}_{tag}.npz"), **arrays)
        except Exception as exc:
            print(f"[solve_equation_program] npz save failed: {exc}")

    def audit_obs(self, vision):
        """Record what the policy actually receives: RGB/depth dtype, shape, units, valid fraction."""
        n = self.actions_used
        if not (n <= 2 or n % 100 == 0) or not isinstance(vision, dict):
            return
        rec = {}
        for cam_name, cam in vision.items():
            if not isinstance(cam, dict):
                continue
            entry = {"keys": sorted(cam.keys())}
            d = cam.get("depth")
            if d is not None:
                a = np.asarray(d)
                fin = np.isfinite(a)
                pos = fin & (a > 0)
                entry.update(dtype=str(a.dtype), shape=list(a.shape), finite_frac=round(float(fin.mean()), 4),
                             positive_frac=round(float(pos.mean()), 4))
                if pos.any():
                    v = a[pos]
                    entry.update(p1=round(float(np.percentile(v, 1)), 4), p50=round(float(np.median(v)), 4),
                                 p99=round(float(np.percentile(v, 99)), 4), unit_guess="m" if v.max() < 50 else "mm")
            c = cam.get("color")
            if c is not None:
                c = np.asarray(c)
                entry.update(rgb_shape=list(c.shape), rgb_dtype=str(c.dtype))
            rec[cam_name] = entry
        state = self.raw.get("state", {}) or {}
        rec["_state_keys"] = sorted(state.keys()) if isinstance(state, dict) else str(type(state))
        rec["_obs_keys"] = sorted(self.raw.keys())
        self.event("obs_audit", cams=rec)
        if n <= 1 and self.obs.get("img") is not None:
            self.save_img("first_rgb", self.obs["img"])
            if self.obs.get("depth") is not None:
                self.save_npz("first_depth", depth=self.obs["depth"].astype(np.float32))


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

    def move(self, s, goal, max_step=TRANSIT_STEP, tol=0.004, rot_tol=4.0, max_actions=30, settle=False):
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
                if stall >= 4:
                    self.event("stall", side=s, goal=goal[:3].round(4), err=round(err, 4), rerr=round(rerr, 1))
                    return "stalled"
            else:
                stall = 0
            prev = cur.copy()
            yield self._action({s: self._step_toward(s, goal, max_step)})
        return "timeout"

    def move_both(self, goals, max_step=TRANSIT_STEP, tol=0.008, rot_tol=5.0, max_actions=25, settle=False):
        goals = {s: np.asarray(g, float) for s, g in goals.items()}
        for s, g in goals.items():
            self.hold[s] = g.copy()
        prev = None
        for _ in range(max_actions):
            if self.left_budget() <= self.reserve:
                break
            cur = {s: self.pose(s).copy() for s in goals}
            done = all(float(np.linalg.norm(goals[s][:3] - cur[s][:3])) <= tol
                       and G.q_angle_deg(cur[s][3:], goals[s][3:]) <= rot_tol for s in goals)
            still = prev is not None and all(np.linalg.norm(cur[s][:3] - prev[s][:3]) < 0.001 for s in goals)
            if done and (not settle or still):
                break
            prev = cur
            yield self._action({s: self._step_toward(s, goals[s], max_step) for s in goals})
        return {s: float(np.linalg.norm(goals[s][:3] - self.pose(s)[:3])) for s in goals}

    def wait(self, n=1):
        for _ in range(n):
            yield self._action({})

    def _idle(self):
        while True:
            yield self._action({})


    def arm_point(self, s, inward, fwd, up):
        sign = 1.0 if s == "left" else -1.0
        h = self.home[s]
        return np.array([h[0] + sign * inward, h[1] + fwd, h[2] + up])

    def arm_flag(self, s):
        return 1.0 if s == "right" else 0.0

    def to_arm(self, s, xyz_left):
        """Convert a point in the left-arm model frame to arm ``s``'s ee frame (constant offset column)."""
        if s == "right" and self.model is not None:
            return np.asarray(xyz_left, float) + self.model.W[:, 4]
        return np.asarray(xyz_left, float)


    def start_view(self):
        self.phase("start_view")
        lift = {s: np.array([*(self.home[s][:3] + [0, 0, VIEW_UP]), *self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(lift, max_actions=6, tol=0.015)
        pending = list(SIDES)
        for pitch in PITCHES:
            goals = {s: np.array([*(self.home[s][:3] + [0, 0, VIEW_UP]), *G.down_quat(self.home[s][3:], pitch)])
                     for s in pending}
            yield from self.move_both(goals, max_actions=10)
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

    def view_goals(self):
        return {s: np.array([*(self.home[s][:3] + [0, 0, VIEW_UP]), *self.qdown[s]]) for s in SIDES}


    def _table_plane_img(self):
        d = self.obs.get("depth")
        if d is None:
            return None
        abc, frac = C.table_plane_image(d)
        self.event("table_plane_img", ok=abc is not None, inlier_frac=round(frac, 3))
        return abc if (abc is not None and frac > 0.3) else None

    def _predict_px(self, s, xyz):
        if self.model is None:
            return None
        try:
            uvz = self.model.to_pixel(xyz, is_right=self.arm_flag(s))[0]
            return uvz[:2] if np.all(np.isfinite(uvz)) else None
        except Exception:
            return None

    def calibrate(self):
        """Both arms visit CALIB_POSES together; at each, toggle the grippers and record fingertips."""
        self.phase("calibrate")
        self.plane_img = self._table_plane_img()
        if self.obs.get("depth") is None:
            self.event("no_depth")
            return False
        for k, (inw, fwd, up) in enumerate(CALIB_POSES):
            goals = {s: np.array([*self.arm_point(s, inw, fwd, up), *self.qdown[s]]) for s in SIDES}
            yield from self.calib_at(goals, k)
        coarse = C.fit_head_model(self.samples) if len(self.samples) >= 6 else None
        if coarse is not None:
            self.model = coarse
            self.event("coarse_model", rms=round(coarse.rms, 5), n=coarse.n)
        if self.model is not None:
            lows = self.low_calib_goals()
            self.event("low_calib_goals", goals={s: [np.round(g[:3], 4) for g in v] for s, v in lows.items()})
            starts = {s: lows[s][0] for s in SIDES if lows.get(s)}
            if starts:
                zc = yield from self.probe_both(starts)
                for s in SIDES:
                    if zc.get(s) is not None:
                        self.z_contact[s] = zc[s]
                    elif zc:
                        self.z_contact[s] = next(iter(zc.values()))
                for s in list(lows):
                    if s in self.z_contact:
                        lows[s] = [np.array([g[0], g[1], self.z_contact[s] + LOW_UP, *g[3:]]) for g in lows[s]]
                    else:
                        lows[s] = []
            self.note("z_contact", dict(self.z_contact))
            for j in range(N_LOW):
                if self.left_budget() < 150:
                    break
                goals = {s: lows[s][j] for s in SIDES if len(lows.get(s, [])) > j}
                if not goals:
                    break
                yield from self.calib_at(goals, 100 + j, lift_after=True)
                m = C.fit_head_model(self.samples)
                if m is not None:
                    self.model = m
        m = C.fit_head_model(self.samples) if len(self.samples) >= 8 else None
        if m is None:
            self.event("calibration_failed", n=len(self.samples))
            return False
        self.model = m
        self.note("head_model", {"W": m.W.round(6).tolist(), "rms": m.rms, "n": m.n, "n_total": len(self.samples)})
        self.event("calibrated", rms=round(m.rms, 5), n=m.n, total=len(self.samples))
        for s in SIDES:
            self.grip[s] = 0.0
        return m.rms < 0.012

    def low_calib_goals(self):
        """Per arm, up to N_LOW xy over clear table (no object within 6 cm), spread out, at LOW_UP above it."""
        out = {}
        try:
            xyz = self.model.cloud(self.obs["depth"], is_right=0.0)
            valid = np.isfinite(xyz[..., 2])
            valid[: int(0.15 * valid.shape[0])] = False
            plane, frac, _ = V.fit_world_plane(xyz, valid)
            if plane is None:
                return out
            h = V.height_map(xyz, plane)
            r = V.raster(xyz, h, self.obs["img"], valid & (np.abs(h) < 0.25))
        except Exception as exc:
            self.event("low_calib_failed", err=str(exc)[:200])
            return out
        hm = np.nan_to_num(r["hmax"], nan=1.0)
        busy = (hm > 0.003).astype(np.uint8)
        rad = int(0.04 / r["res"])
        busy = cv2.dilate(busy, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) > 0
        for s in SIDES:
            off = self.model.W[:, 4] if s == "right" else np.zeros(3)
            cands = []
            for inw in np.linspace(LOW_BOX[0][0], LOW_BOX[0][1], 8):
                for fwd in np.linspace(LOW_BOX[1][0], LOW_BOX[1][1], 10):
                    p = self.arm_point(s, inw, fwd, 0.0)
                    xy_left = p[:2] - off[:2]
                    rc = V.xy_to_cell(r, xy_left)
                    if not (0 <= rc[0] < hm.shape[0] and 0 <= rc[1] < hm.shape[1]) or busy[rc[0], rc[1]]:
                        continue
                    if hm[rc[0], rc[1]] > 0.5:
                        continue
                    z = self.table_z(plane, xy_left) + off[2] + LOW_UP
                    cands.append(np.array([p[0], p[1], z]))
            chosen = []
            ctr = self.arm_point(s, 0.5 * sum(LOW_BOX[0]), 0.5 * sum(LOW_BOX[1]), 0.0)
            for c in sorted(cands, key=lambda c: np.linalg.norm(c[:2] - ctr[:2])):
                if all(np.linalg.norm(c[:2] - q[:2]) > 0.08 for q in chosen):
                    chosen.append(c)
                if len(chosen) >= N_LOW:
                    break
            out[s] = [np.array([*c, *self.qdown[s]]) for c in chosen]
        return out

    def probe_both(self, goals):
        """Descend the given arms at their xy until the reported pose stops following; returns {side: z}."""
        self.phase("probe")
        above = {s: np.array([g[0], g[1], max(self.pose(s)[2], g[2] + 0.03), *g[3:]]) for s, g in goals.items()}
        yield from self.move_both(above, tol=0.008, max_actions=12, settle=True)
        out = {}
        active = set(goals)
        start = {s: float(self.pose(s)[2]) for s in goals}
        for _ in range(40):
            if not active or self.left_budget() < 150:
                break
            cur = {s: self.pose(s).copy() for s in active}
            cmd = {s: np.array([goals[s][0], goals[s][1], cur[s][2] - PROBE_STEP, *goals[s][3:]]) for s in active}
            for s in cmd:
                self.hold[s] = cmd[s]
            yield self._action(cmd)
            for s in list(active):
                new = self.pose(s)
                if cur[s][2] - new[2] < PROBE_LAG and np.linalg.norm(new[:2] - goals[s][:2]) < 0.01:
                    out[s] = float(new[2])
                    active.discard(s)
                    self.event("contact", side=s, z=round(out[s], 4), descended=round(start[s] - out[s], 4))
        for s in active:
            self.event("contact_not_found", side=s)
        up = {s: np.array([goals[s][0], goals[s][1], self.pose(s)[2] + 0.04, *goals[s][3:]]) for s in goals}
        yield from self.move_both(up, tol=0.015, max_actions=3)
        return out

    def calib_at(self, goals, k, lift_after=False):
        """Move the given arms to their goals, toggle their grippers while still, record fingertips."""
        w = self.obs["depth"].shape[1]
        if True:
            yield from self.move_both(goals, tol=0.006, rot_tol=4.0, max_actions=12, settle=True)
            yield self._action({})
            first = {"depth": self.obs["depth"].copy(), "img": self.obs["img"].copy(),
                     "pose": {s: self.pose(s).copy() for s in SIDES}, "grip": dict(self.grip)}
            for s in goals:
                self.grip[s] = 0.0 if self.grip[s] > 0.5 else 1.0
            yield self._action({})
            yield self._action({})
            second = {"depth": self.obs["depth"].copy(), "pose": {s: self.pose(s).copy() for s in SIDES}}
            s_map = G.height_ratio(second["depth"], self.plane_img) if self.plane_img is not None else None
            for s in goals:
                moved = float(np.linalg.norm(first["pose"][s][:3] - second["pose"][s][:3]))
                if moved > 0.003:
                    self.event("calib_moved", side=s, k=k, moved=round(moved, 4))
                    continue
                opened_first = first["grip"][s] > 0.5
                d_open = first["depth"] if opened_first else second["depth"]
                d_closed = second["depth"] if opened_first else first["depth"]
                region = np.zeros_like(d_open, bool)
                if s == "left":
                    region[:, : w // 2 + 40] = True
                else:
                    region[:, w // 2 - 40:] = True
                xyz = second["pose"][s][:3].copy()
                near = self._predict_px(s, xyz) if (self.model is not None and self.model.n >= 10) else None
                tip = C.fingertip_from_toggle(d_open, d_closed, s_map, region=region, near_px=near,
                                              gate_px=60.0 if near is not None else 1e9, dz=0.01)
                if tip is None:
                    self.event("tip_not_found", side=s, k=k)
                    continue
                self.samples.append({"px": tip["px"], "z": tip["z"], "xyz": xyz.copy(), "right": s == "right"})
                self.event("calib_point", side=s, k=k, px=np.round(tip["px"], 1), z=round(tip["z"], 4),
                           ee=np.round(xyz, 4), n=tip["n"], area=tip["area"],
                           pred=None if near is None else np.round(near, 1))
            if lift_after:
                up = {s: np.array([*(goals[s][:3] + [0, 0, 0.05]), *goals[s][3:]]) for s in goals}
                yield from self.move_both(up, tol=0.015, max_actions=3)


    def look(self):
        """World raster, objects and equation parse from the current head frame."""
        img, dep = self.obs["img"], self.obs["depth"]
        xyz = self.model.cloud(dep, is_right=0.0)
        valid = np.isfinite(xyz[..., 2])
        valid[: int(0.15 * valid.shape[0])] = False
        plane, frac, res = V.fit_world_plane(xyz, valid)
        if plane is None:
            self.event("world_plane_failed")
            return None
        h = V.height_map(xyz, plane)
        r = V.raster(xyz, h, img, valid & (np.abs(h) < 0.25))
        objs = V.objects(r)
        parse = V.parse_scene(objs)
        info = {"plane": [round(float(x), 5) for x in plane], "plane_frac": round(frac, 3),
                "plane_res_mm": None if res is None else round(res * 1000, 2), "n_objs": len(objs)}
        self.event("look", **info, objs=[{"xy": np.round(o["xy"], 4), "area_cm2": round(o["area"] * 1e4, 1),
                                          "top_mm": round(o["top"] * 1000, 1), "step_mm": round(o["step"] * 1000, 1),
                                          "yaw": round(o["top_yaw"], 1), "arm": o["touches_arm"]} for o in objs])
        return {"xyz": xyz, "plane": plane, "h": h, "raster": r, "objs": objs, "parse": parse}

    def table_z(self, plane, xy):
        a, b, c = plane
        return float(a * xy[0] + b * xy[1] + c)

    def read_tiles(self, scene):
        """Classify the glyph of every tile (row stacks and loose) and solve the equation."""
        p = scene["parse"]
        img = self.obs["img"]
        templates = V.build_templates()
        crops = {}

        def crop_of(o):
            half = 0.5 * math.sqrt(max(o["top_area"], 1e-6))
            z = self.table_z(scene["plane"], o["top_xy"]) + o["top"]
            return V.tile_crop(self.model, img, o["top_xy"], z, o["top_yaw"], half, out=64, is_right=0.0, margin=0.85)

        row = p["row"]
        slot_obj = {}
        for i, sl in enumerate(row):
            if sl["kind"] == "stack":
                slot_obj[i] = sl["obj"]
        loose = p["loose"]
        all_tiles = [("slot", i, o) for i, o in slot_obj.items()] + [("loose", j, o) for j, o in enumerate(loose)]
        raw = {(kind, i): crop_of(o) for kind, i, o in all_tiles}
        votes = [V.glyph_mask(c)[1].get("dark_glyph") for c in raw.values()]
        votes = [v for v in votes if v is not None]
        polarity = "dark" if (not votes or sum(votes) >= len(votes) / 2) else "light"
        self.event("glyph_polarity", polarity=polarity, dark_votes=int(sum(votes)), n=len(votes))
        scores = {}
        for key, c in raw.items():
            m, ginfo = V.glyph_mask(c, polarity=polarity)
            crops[key] = (c, m, ginfo)
            scores[key] = V.class_scores(m, templates)
        rot_tot = {k: sum(max(sc[k].values()) for sc in scores.values()) for k in (0, 1, 2, 3)}
        rot = max(rot_tot, key=rot_tot.get)
        self.event("glyph_rotation", rot=rot, totals={k: round(v, 2) for k, v in rot_tot.items()})
        sc = {key: v[rot] for key, v in scores.items()}
        self._save_crops(crops, sc, rot)
        return row, slot_obj, loose, sc, crops, rot

    def _save_crops(self, crops, sc, rot):
        d = _env_dir()
        if not d:
            return
        tiles = []
        for key, (c, m, ginfo) in crops.items():
            t = cv2.resize(c, (96, 96), interpolation=cv2.INTER_NEAREST)
            if m is not None:
                mm = np.zeros((m.shape[0], m.shape[1]), np.uint8)
                mm[m] = 255
                mm = cv2.resize(mm, (96, 96), interpolation=cv2.INTER_NEAREST)
                t = np.concatenate([t, np.stack([mm] * 3, -1)], axis=1)
            else:
                t = np.concatenate([t, np.zeros_like(t)], axis=1)
            best = sorted(sc[key].items(), key=lambda kv: -kv[1])[:2]
            lab = f"{key[0][0]}{key[1]} {best[0][0][:4]}{best[0][1]:.2f}"
            t = np.ascontiguousarray(t)
            cv2.putText(t, lab, (2, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
            tiles.append(t)
        if not tiles:
            return
        cols = 6
        rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
        blank = np.zeros_like(tiles[0])
        grid = np.concatenate([np.concatenate(r + [blank] * (cols - len(r)), axis=1) for r in rows], axis=0)
        self.save_img(f"crops_rot{rot}", grid)
        self.save_npz("crops", **{f"{k[0]}{k[1]}": v[0] for k, v in crops.items()})

    def decide(self, row, slot_obj, loose, sc):
        """Missing slot, its value and the loose tile to bring."""
        kinds = [sl["kind"] for sl in row]
        if len(row) != 5:
            self.event("row_len", n=len(row), kinds=kinds)
        empties = [i for i, k in enumerate(kinds) if k in ("empty", "missing")]
        if len(empties) != 1 or len(row) != 5:
            self.event("missing_slot_ambiguous", kinds=kinds)
            return None
        miss = empties[0]
        if miss == 3:
            self.event("missing_slot_is_equal")
            return None
        digit_cls = V.DIGITS
        op_cls = V.OPS
        rows_sc = [sc[("loose", j)] for j in range(len(loose))]
        labels, margins = V.assign_loose(rows_sc, V.DIGITS + V.OPS)
        self.loose_labels = (labels, margins)
        self.event("loose_labels", labels=labels, margins=[round(m, 3) for m in margins],
                   xy=[np.round(o["xy"], 3) for o in loose])
        extra = {}
        for j, (lab, mg) in enumerate(zip(labels, margins)):
            m = self.crops.get(("loose", j), (None, None, None))[1]
            if lab is not None and mg > 0.03 and m is not None:
                g = V.normalize_glyph(np.rot90(m, self.glyph_rot))
                if g is not None:
                    extra.setdefault(lab, []).append(g)
        if extra:
            T2 = V.build_templates(extra)
            for i in (0, 1, 2, 4):
                m = self.crops.get(("slot", i), (None, None, None))[1]
                if i != miss and m is not None:
                    sc[("slot", i)] = V.class_scores(m, T2, rotations=(self.glyph_rot,))[self.glyph_rot]
            self.event("row_rescored", extra={k: len(v) for k, v in extra.items()})
        slot_probs = {}
        for i in (0, 1, 2, 4):
            if i == miss:
                continue
            cls = op_cls if i == 1 else digit_cls
            pr = V.softmax_scores(sc[("slot", i)], cls)
            slot_probs[i] = {(c if i == 1 else int(c)): v for c, v in pr.items()}
        sols = V.solve_soft(slot_probs, miss)
        self.event("solutions", miss=miss, sols=[(s[0], round(s[1], 4), s[2]) for s in sols[:5]],
                   readings={k: sorted(((str(a), round(b, 3)) for a, b in v.items()), key=lambda t: -t[1])[:3]
                             for k, v in slot_probs.items()})
        if not sols:
            return None
        labels, margins = self.loose_labels
        for val, prob, reading in sols:
            want = val if miss == 1 else str(val)
            idx = [j for j, lab in enumerate(labels) if lab == want]
            if idx:
                j = idx[0]
                return {"miss": miss, "value": val, "prob": prob, "tile": loose[j], "tile_idx": j,
                        "margin": margins[j], "mat": row[miss]}
        self.event("no_loose_tile_for_solution")
        return None


    def choose_arm(self, tile_xy, mat_xy):
        mid = 0.5 * (np.asarray(tile_xy) + np.asarray(mat_xy))
        d = {s: float(np.linalg.norm(mid - self.home[s][:2])) for s in SIDES}
        return min(d, key=d.get)

    def q_for_yaw(self, s, yaw_delta):
        return G.yaw_about_world_z(self.qdown[s], yaw_delta)

    def grip_holding(self, s):
        return self.obs["grip"][s] > GRIP_EMPTY

    def pick(self, s, tile, plane):
        """Top-down pinch of a tile lying on the table; returns (ok, grasp_info)."""
        self.phase("pick", side=s)
        txy = self.to_arm(s, np.r_[tile["top_xy"], 0.0])[:2]
        tz = self.table_z(plane, tile["top_xy"]) + self.to_arm(s, np.zeros(3))[2]
        f_ang = math.degrees(math.atan2(*G.finger_axis_xy(self.qdown[s])[::-1]))
        delta = G.wrap90(tile["top_yaw"] - f_ang)
        q = self.q_for_yaw(s, delta)
        thick = max(tile["top"], 0.004)
        self.grip[s] = 1.0
        hover = np.array([txy[0], txy[1], tz + HOVER_DZ + thick, *q])
        st = yield from self.move(s, hover, tol=0.006, rot_tol=4.0, max_actions=22)
        self.event("pick_hover", side=s, status=st, xy=np.round(txy, 4), delta=round(delta, 1), thick_mm=round(thick * 1e3, 1))
        self._save_wrist(s, "pick_hover")
        low = np.array([txy[0], txy[1], tz + max(0.0015, min(0.5 * thick, thick - 0.002)), *q])
        st = yield from self.move(s, low, max_step=DESCEND_STEP, tol=0.003, rot_tol=3.0, max_actions=12, settle=True)
        self.event("pick_low", side=s, status=st, z=round(float(self.pose(s)[2]), 4), target_z=round(float(low[2]), 4))
        self.grip[s] = 0.0
        yield from self.wait(3)
        reading = self.obs["grip"][s]
        up = np.array([txy[0], txy[1], tz + HOVER_DZ + thick, *q])
        yield from self.move(s, up, max_step=DESCEND_STEP * 1.5, tol=0.01, max_actions=8)
        held = self.grip_holding(s)
        self.event("pick_result", side=s, grip_closed=round(reading, 3), grip_lifted=round(self.obs["grip"][s], 3), held=held)
        return held, {"q": q, "delta": delta, "grasp_z": float(low[2]), "table_z": tz, "thick": thick}

    def place(self, s, g, tile, mat_obj, mat_xy, plane):
        self.phase("place", side=s)
        mxy = self.to_arm(s, np.r_[mat_xy, 0.0])[:2]
        mat_top = self.table_z(plane, mat_xy) + (mat_obj["top"] if mat_obj is not None else 0.0)
        mat_top += self.to_arm(s, np.zeros(3))[2]
        q = G.yaw_about_world_z(g["q"], -tile["top_yaw"])
        above = np.array([mxy[0], mxy[1], mat_top + HOVER_DZ * 0.7 + g["thick"], *q])
        st = yield from self.move(s, above, tol=0.005, rot_tol=3.0, max_actions=24, settle=True)
        self.event("place_above", side=s, status=st, xy=np.round(mxy, 4), yaw_fix=round(-tile["top_yaw"], 1))
        for it in range(2):
            corr = self.held_tile_offset(s, mat_xy, mat_obj, plane)
            if corr is None:
                break
            self.event("place_correct", side=s, it=it, dxy_mm=np.round(corr * 1e3, 1))
            if np.linalg.norm(corr) < 0.003 or np.linalg.norm(corr) > 0.05:
                break
            mxy = mxy - corr
            above = np.array([mxy[0], mxy[1], above[2], *q])
            yield from self.move(s, above, tol=0.003, rot_tol=3.0, max_actions=8, settle=True)
        z_rel = g["grasp_z"] - g["table_z"]
        low = np.array([mxy[0], mxy[1], mat_top + z_rel + PLACE_GAP, *q])
        st = yield from self.move(s, low, max_step=DESCEND_STEP, tol=0.003, rot_tol=3.0, max_actions=10, settle=True)
        self.event("place_low", side=s, status=st, z=round(float(self.pose(s)[2]), 4), target_z=round(float(low[2]), 4))
        self.grip[s] = 1.0
        yield from self.wait(2)
        up = np.array([mxy[0], mxy[1], mat_top + HOVER_DZ, *q])
        yield from self.move(s, up, max_step=DESCEND_STEP * 1.5, tol=0.01, max_actions=6)

    def held_tile_offset(self, s, mat_xy, mat_obj, plane):
        """xy offset (arm frame, m) of the held tile's top-face centre from the mat centre, from the head depth.

        The held tile is the tile-sized flat region near the mat's xy, above the mat top and below the
        gripper; returns None when it cannot be isolated.
        """
        try:
            xyz = self.model.cloud(self.obs["depth"], is_right=0.0)
            valid = np.isfinite(xyz[..., 2])
            h = V.height_map(xyz, plane)
            r = V.raster(xyz, h, self.obs["img"], valid & (np.abs(h) < 0.25))
        except Exception as exc:
            self.event("place_measure_failed", err=str(exc)[:200])
            return None
        hm = np.nan_to_num(r["hmax"], nan=0.0)
        mat_top = mat_obj["top"] if mat_obj is not None else 0.0
        c = V.xy_to_cell(r, mat_xy)
        rad = int(0.06 / r["res"])
        y0, y1, x0, x1 = max(c[0] - rad, 0), c[0] + rad + 1, max(c[1] - rad, 0), c[1] + rad + 1
        sub = hm[y0:y1, x0:x1]
        if sub.size == 0:
            return None
        above = sub > mat_top + 0.004
        if above.sum() < 20:
            return None
        vals = sub[above]
        lvl = np.percentile(vals, 20)
        face = above & (np.abs(sub - lvl) < 0.003)
        face = cv2.morphologyEx(face.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        if face.sum() < 0.3 * (self.tile_area / r["res"] ** 2 if getattr(self, "tile_area", None) else 50):
            return None
        rc = np.argwhere(face) + [y0, x0]
        txy = V.cell_to_xy(r, rc).mean(0)
        return (txy - np.asarray(mat_xy, float))

    def _save_wrist(self, s, tag):
        cam = self.obs["cams"].get(f"cam_{s}_wrist", {})
        if cam.get("img") is not None:
            self.save_img(f"{tag}_{s}_wrist", cam["img"])

    def go_home_all(self):
        self.reserve = 0
        self.phase("home")
        cur = {s: self.pose(s).copy() for s in SIDES}
        lift = {}
        for s in SIDES:
            z = max(cur[s][2], self.home[s][2] + VIEW_UP)
            lift[s] = np.array([cur[s][0], cur[s][1], z, *(self.qdown.get(s, self.home[s][3:]))])
        yield from self.move_both(lift, tol=0.02, rot_tol=8.0, max_actions=4)
        for s in SIDES:
            self.grip[s] = 1.0 if self.home_grip[s] > 0.5 else 0.0
        for _ in range(3):
            yield from self.move_both({s: self.home[s].copy() for s in SIDES}, tol=0.006, rot_tol=3.0, max_actions=18)
            if all(np.linalg.norm(self.pose(s)[:3] - self.home[s][:3]) < 0.02 for s in SIDES) or self.left_budget() <= 1:
                break
            up = {s: np.array([*(self.pose(s)[:2]), self.home[s][2] + 0.12, *self.home[s][3:]]) for s in SIDES}
            yield from self.move_both(up, tol=0.02, rot_tol=8.0, max_actions=5)
        if any(np.linalg.norm(self.pose(s)[:3] - self.home[s][:3]) > 0.02 for s in SIDES):
            yield from self.move_both({s: self.home[s].copy() for s in SIDES}, tol=0.006, rot_tol=3.0, max_actions=18)
        for s in SIDES:
            self.hold[s] = self.home[s].copy()
        self.event("home", err={s: round(float(np.linalg.norm(self.pose(s)[:3] - self.home[s][:3])), 4) for s in SIDES})


    def _abort(self, why, **kw):
        self.event("abort", why=why, **kw)
        yield from self.go_home_all()

    def _run(self):
        ok = yield from self.start_view()
        if not ok:
            yield from self._abort("no_reachable_pitch")
            return
        self.save_img("view_rgb", self.obs["img"])
        ok = yield from self.calibrate()
        yield from self.move_both(self.view_goals(), tol=0.012, max_actions=10, settle=True)
        if self.model is None:
            yield from self._abort("calibration_failed")
            return
        if not ok:
            self.event("calibration_poor", rms=self.model.rms)
        self.phase("perceive")
        scene = self.look()
        if scene is None or scene["parse"] is None:
            if scene is not None:
                self._save_scene(scene)
            yield from self._abort("scene_parse_failed")
            return
        self._save_scene(scene)
        self.event("parse", **scene["parse"]["info"], kinds=[sl["kind"] for sl in scene["parse"]["row"]],
                   slot_xy=[np.round(sl["xy"], 4) for sl in scene["parse"]["row"]])
        row, slot_obj, loose, sc, crops, rot = self.read_tiles(scene)
        self.crops, self.glyph_rot = crops, rot
        plan = self.decide(row, slot_obj, loose, sc)
        if plan is None:
            yield from self._abort("no_plan")
            return
        tile = plan["tile"]
        self.tile_area = tile["top_area"]
        mat = plan["mat"]
        mat_xy = mat["obj"]["top_xy"] if mat["obj"] is not None else mat["xy"]
        s = self.choose_arm(tile["top_xy"], mat_xy)
        self.event("plan", miss=plan["miss"], value=plan["value"], prob=round(plan["prob"], 4),
                   margin=round(plan["margin"], 3), tile_xy=np.round(tile["top_xy"], 4), tile_yaw=round(tile["top_yaw"], 1),
                   mat_xy=np.round(mat_xy, 4), arm=s)
        other = "right" if s == "left" else "left"
        self.hold[other] = self.view_goals()[other]
        self.reserve = HOME_RESERVE
        for attempt in range(2):
            held, g = yield from self.pick(s, tile, scene["plane"])
            if held:
                break
            self.event("pick_retry", attempt=attempt)
            if self.left_budget() < 90:
                break
            yield from self.move_both(self.view_goals(), tol=0.015, max_actions=10, settle=True)
            sc2 = self.look()
            if sc2 is None:
                break
            near = [o for o in sc2["objs"] if np.linalg.norm(o["top_xy"] - tile["top_xy"]) < 0.04 and not o["touches_arm"]]
            if not near:
                break
            tile = min(near, key=lambda o: np.linalg.norm(o["top_xy"] - tile["top_xy"]))
        if not held:
            yield from self._abort("pick_failed")
            return
        yield from self.place(s, g, tile, mat["obj"], mat_xy, scene["plane"])
        yield from self.move_both(self.view_goals(), tol=0.015, max_actions=10, settle=True)
        chk = self.look()
        if chk is not None:
            near = [o for o in chk["objs"] if np.linalg.norm(o["xy"] - mat_xy) < 0.05]
            if near:
                o = min(near, key=lambda o: np.linalg.norm(o["top_xy"] - mat_xy))
                self.event("place_check", top_xy=np.round(o["top_xy"], 4), err_mm=round(float(np.linalg.norm(o["top_xy"] - mat_xy)) * 1e3, 1),
                           yaw=round(o["top_yaw"], 1), step_mm=round(o["step"] * 1e3, 1))
            self.save_img("after_place", self.obs["img"])
        yield from self.go_home_all()
        self.save_img("home", self.obs["img"])

    def _save_scene(self, scene):
        r = scene["raster"]
        hm = np.nan_to_num(r["hmax"], nan=0.0)
        vis = np.clip(hm / 0.05 * 255, 0, 255).astype(np.uint8)
        vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)[:, :, ::-1].copy()
        p = scene["parse"]
        if p is not None:
            for i, sl in enumerate(p["row"]):
                rc = V.xy_to_cell(r, sl["xy"])
                cv2.circle(vis, (int(rc[1]), int(rc[0])), 6, (255, 255, 255), 1)
                cv2.putText(vis, f"{i}{sl['kind'][0]}", (int(rc[1]) + 6, int(rc[0])), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                            (255, 255, 255), 1)
        vis = np.ascontiguousarray(vis[::-1])
        self.save_img("raster", vis)
        self.save_img("scene_rgb", self.obs["img"])
        self.save_npz("scene", depth=self.obs["depth"].astype(np.float32), W=self.model.W)
