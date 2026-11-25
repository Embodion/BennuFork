"""press_by_number: press each red button as many times as its number card shows, confirming with blue."""

import math
import os

import cv2
import numpy as np

from . import geom as G
from . import vision as V

SIDES = ("left", "right")

TRANSIT_STEP = 0.035
DESCEND_STEP = 0.02
PROBE_STEP = 0.006
PROBE_LAG = 0.0025
CONFIRM_PUSH = 0.002
REF_CAP_DEPTH_TOL = 0.005
REF_SLOW_STEP = 0.002
ROT_STEP_DEG = 15.0
VIEW_UP = 0.06
CAL_UP = (0.12, 0.19)
SEEDS = ((0.12, 0.04), (0.22, 0.12), (0.30, 0.02), (0.18, 0.22))
SEEDS_EXTRA = ((0.26, 0.20), (0.16, 0.10), (0.28, 0.12), (0.20, 0.30))
GOOD_FIT_M = 0.030
MIN_DEPTH_PX = 150
MAX_RETARGET = 0.05
MAX_EXTRAPOLATE = 0.15
MAX_PRESS_DROP = 0.08
HOVER_ABOVE = 0.09
RELEASE_UP = 0.045
PRESS_INTO = 0.003
MAX_PROBE_DROP = 0.08
CAP_DOWN_M = 0.003
CAP_FRONT_TOL = 0.003
MAX_PRESS_TRIES_FACTOR = 2
CAP_UP_M = 0.002
RELEASE_WAIT_MAX = 4
REACH_TOL = 0.003
PROBE_OVERTRAVEL = 0.003
SLIP_DRIFT = 0.0006
SLIP_NUDGE = 0.004
SLIP_NUDGE_MAX = 2
HOVER_PAIR = True
ORDER_RULE = "far_from_blue_first"
ORDER_SOURCE = "exposed:internal_layout_config+scoring_code(2026-10-19)"
BUDGET = 700
HOME_RESERVE = 45


def _pitches():
    return (90.0, 75.0, 60.0)


class PressByNumberPolicy:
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
        self.grip = {s: 0.0 for s in SIDES}
        self.qdown = {}
        self.gen = None
        self.samples = []
        self.model = None
        self.layout = None
        self.digits = {}
        self.bottom = {}
        self.bottom_refs = []
        self.cap_ref_depth = None
        self.presses = {}
        self.last_slip = None
        self.slip_shift = {}
        self.reserve = 0
        self.frames = 0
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
                    dep = np.asarray(dep, dtype=np.float64)
                    dep = dep.reshape(dep.shape[:2])
                o["cams"][name] = {"img": img, "depth": dep}
        head = o["cams"].get("cam_head", {})
        o["img"] = head.get("img")
        o["depth"] = head.get("depth")
        self.obs = o
        if self.tracker is not None:
            self.tracker.tick()
        self.audit_depth(vision)

    def act(self):
        if self.obs is None or any(self.obs["pose"][s] is None for s in SIDES):
            return None
        if self.home is None:
            self.home = {s: self.obs["pose"][s].copy() for s in SIDES}
            self.hold = {s: self.home[s].copy() for s in SIDES}
            self.home_grip = dict(self.obs["grip"])
            self.grip = {s: 1.0 if self.home_grip[s] > 0.5 else 0.0 for s in SIDES}
            self.note("home", {s: self.home[s].round(4).tolist() for s in SIDES})
            inst = self.raw.get("instruction") or self.raw.get("instructions")
            self.note("instruction", inst if isinstance(inst, str) else str(inst))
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

    def _tele_dir(self):
        return os.environ.get("PBN_TELEMETRY_DIR") or os.environ.get("NSA_TELEMETRY_DIR")

    def save_frame(self, tag, overlay=None, cams=("cam_head",), depth=False):
        d = self._tele_dir()
        if not d or self.obs is None or self.frames >= 60:
            return
        try:
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            for cam in cams:
                c = self.obs["cams"].get(cam) or {}
                if c.get("img") is None:
                    continue
                im = cv2.cvtColor(c["img"], cv2.COLOR_RGB2BGR)
                if overlay is not None and cam == "cam_head":
                    im = overlay(im)
                base = os.path.join(out, f"{ep}_{self.actions_used:04d}_{tag}_{cam}")
                cv2.imwrite(base + ".png", im)
                if depth and c.get("depth") is not None:
                    dm = np.nan_to_num(c["depth"], nan=0.0, posinf=0.0, neginf=0.0)
                    cv2.imwrite(base + "_depth_mm.png", np.clip(dm * 1000.0, 0, 65535).astype(np.uint16))
            self.frames += 1
        except Exception as exc:
            print(f"[pbn] frame save failed: {exc}")

    def save_crop(self, tag, img):
        d = self._tele_dir()
        if not d or img is None:
            return
        try:
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            im = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            if im.dtype == bool:
                im = im.astype(np.uint8) * 255
            cv2.imwrite(os.path.join(out, f"{ep}_{tag}.png"), im)
        except Exception as exc:
            print(f"[pbn] crop save failed: {exc}")

    def audit_depth(self, vision):
        """Record the depth the policy actually receives: dtype/shape/units/valid fraction per camera."""
        n = self.actions_used
        if not (n <= 2 or n % 175 == 0) or not isinstance(vision, dict):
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
                                 p99=round(float(np.percentile(v, 99)), 4))
            c = cam.get("color")
            if c is not None:
                entry["rgb_shape"] = list(np.asarray(c).shape)
                entry["rgb_dtype"] = str(np.asarray(c).dtype)
            rec[cam_name] = entry
        self.event("depth_audit", cams=rec)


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

    def move(self, s, goal, max_step=TRANSIT_STEP, tol=0.004, rot_tol=4.0, max_actions=40, settle=False):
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
            yield self._action({s: G.step_toward(cur, goal, max_step, ROT_STEP_DEG)})
        return "timeout"

    def move_both(self, goals, max_step=TRANSIT_STEP, tol=0.01, rot_tol=6.0, max_actions=25, settle=False):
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
            yield self._action({s: G.step_toward(cur[s], goals[s], max_step, ROT_STEP_DEG) for s in goals})
        return {s: float(np.linalg.norm(goals[s][:3] - self.pose(s)[:3])) for s in goals}

    def wait(self, n=1):
        for _ in range(n):
            yield self._action({})

    def _idle(self):
        while True:
            yield self._action({})


    def detect_scene(self, tag):
        img, dep = self.obs["img"], self.obs["depth"]
        if img is None:
            return None
        btn = V.find_buttons(img, dep)
        lay = V.pick_layout(btn)
        self.event("buttons", tag=tag, red=[(np.round(c["center"], 1), c["area"], c["depth"]) for c in btn["red"][:4]],
                   blue=[(np.round(c["center"], 1), c["area"], c["depth"]) for c in btn["blue"][:3]],
                   ok=lay is not None)
        if lay is None:
            return None
        others = [lay["red_first"], lay["red_second"], lay["blue"]]
        for key in ("red_first", "red_second"):
            card = V.find_card(img, dep, lay[key], others=others)
            lay[key + "_card"] = card
            if card is None:
                self.event("card_not_found", tag=tag, button=key)
                continue
            r = V.read_card(img, card)
            lay[key + "_read"] = r
            info = r.pop("info", None) or {}
            self.event("card_read", tag=tag, button=key, card_center=np.round(card["center"], 1),
                       card_area=card["area"], card_bbox=list(card["bbox"]), card_depth=card.get("depth"),
                       **{k: v for k, v in r.items() if k != "info"})
            if info.get("crop") is not None:
                self.save_crop(f"{tag}_{key}_crop", info["crop"])
            if info.get("glyph") is not None:
                self.save_crop(f"{tag}_{key}_glyph", info["glyph"])
        return lay

    def _overlay(self, lay):
        def f(im):
            for key, col in (("red_first", (0, 255, 0)), ("red_second", (0, 255, 255)), ("blue", (255, 0, 255))):
                c = lay.get(key)
                if c is None:
                    continue
                x, y, w, h = c["bbox"]
                cv2.rectangle(im, (x, y), (x + w, y + h), col, 1)
                card = lay.get(key + "_card")
                if card is not None:
                    x, y, w, h = card["bbox"]
                    cv2.rectangle(im, (x, y), (x + w, y + h), col, 1)
                    r = lay.get(key + "_read") or {}
                    cv2.putText(im, str(r.get("digit")), (x, max(10, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            return im

        return f

    def merge_reads(self, lays):
        out = {}
        for key in ("red_first", "red_second"):
            best = None
            for lay in lays:
                if lay is None:
                    continue
                r = lay.get(key + "_read")
                if not r or r.get("digit") is None:
                    continue
                if best is None or r["score"] + r["margin"] > best["score"] + best["margin"]:
                    best = r
            out[key] = best
        return out


    def start_view(self):
        """Lift both arms and pitch the wrists down at home; this also clears the head view."""
        self.phase("start_view")
        for s in SIDES:
            self.grip[s] = 0.0
        lift = {s: np.array([*(self.home[s][:3] + [0, 0, VIEW_UP]), *self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(lift, max_actions=6)
        pending = list(SIDES)
        for pitch in _pitches():
            goals = {s: np.array([*(self.home[s][:3] + [0, 0, VIEW_UP]), *G.down_quat(self.home[s][3:], pitch)])
                     for s in pending}
            yield from self.move_both(goals, max_actions=12)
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

    def arm_point(self, s, fwd, inward, up):
        sign = 1.0 if s == "left" else -1.0
        h = self.home[s]
        other = self.home["right" if s == "left" else "left"]
        sign = 1.0 if other[0] > h[0] else -1.0
        return np.array([h[0] + sign * inward, h[1] + fwd, h[2] + up])

    def capture(self, s, expect=None, gate=90.0, pair=False):
        """Toggle arm ``s``'s fingers (open 2 actions) and return the finger feature, then close again.

        ``pair`` (hover samples): a toggle that split into two same-row finger blobs gives the finger-pair centre,
        not one finger (see V.toggle_feature / HOVER_PAIR).
        """
        before = self.obs["img"]
        dep_b = self.obs["depth"]
        self.grip[s] = 1.0
        yield self._action({})
        yield self._action({})
        after = self.obs["img"]
        dep_a = self.obs["depth"]
        self.grip[s] = 0.0
        yield self._action({})
        yield self._action({})
        if before is None or after is None:
            return None
        side_u = None
        if True:
            w = before.shape[1]
            hu = {a: self.home_px.get(a) for a in SIDES} if getattr(self, "home_px", None) else {}
            if hu.get("left") is not None and hu.get("right") is not None:
                mid = 0.5 * (hu["left"] + hu["right"])
                left_is_low = hu["left"] < hu["right"]
                if (s == "left") == left_is_low:
                    side_u = (-1.0, mid + 0.15 * w)
                else:
                    side_u = (mid - 0.15 * w, w + 1.0)
        f = V.toggle_feature(before, after, dep_b, dep_a, expect=expect, gate=gate, side_u=side_u, pair=pair)
        if f is not None and f.get("d") is not None and f.get("n_depth_px", 0) < MIN_DEPTH_PX:
            f = dict(f, d=None, why="few_depth_px")
        return f

    def cal_point(self, s, target_xyz, tag="seed"):
        """Move arm ``s`` (wrist down) to target_xyz, settle, toggle, record a sample."""
        goal = np.array([*target_xyz, *self.qdown[s]])
        st = yield from self.move(s, goal, max_step=TRANSIT_STEP, tol=0.006, max_actions=25, settle=True)
        if st in ("budget",):
            return None
        expect = None
        if self.model is not None and s in self.model.t:
            pr = self.model.project(s, self.pose(s)[:3])
            if pr is not None:
                expect = pr
        f = yield from self.capture(s, expect=expect, gate=60.0 if expect is not None else 120.0, pair=HOVER_PAIR)
        actual = self.pose(s)[:3].copy()
        if f is None or f.get("d") is None:
            self.event("cal_miss", side=s, tag=tag, target=np.round(target_xyz, 4), got=f)
            return None
        self.samples.append((s, (f["u"], f["v"], f["d"]), actual))
        self.event("cal_point", side=s, tag=tag, uvd=[round(f["u"], 1), round(f["v"], 1), round(f["d"], 4)],
                   ee=np.round(actual, 4), area=f["area"], n_blobs=f["n_blobs"], n_depth_px=f.get("n_depth_px"),
                   merged=f.get("merged"), pred=None if expect is None else np.round(expect, 3))
        return f

    def refit(self):
        m = G.DepthModel.fit(self.samples)
        if m is not None:
            self.model = m
            self.event("model_fit", n=m.n_used, of=len(self.samples), rms=round(m.rms, 4),
                       max_res=round(float(m.residuals.max()), 4), arms=list(m.arms),
                       dropped=[i for i in range(len(self.samples)) if i not in getattr(m, "kept", [])])
        return m

    def calibrate(self):
        self.phase("calibrate")
        self.home_px = {}
        for s in SIDES:
            f = yield from self.capture(s)
            if f is not None:
                self.home_px[s] = f["u"]
                if f.get("d") is not None:
                    self.samples.append((s, (f["u"], f["v"], f["d"]), self.pose(s)[:3].copy()))
            self.event("view_tip", side=s, feat=f)
        yield from self._seed_round(SEEDS, "seed")
        extra = 0
        while (self.model is None or self.model.rms > GOOD_FIT_M) and extra < len(SEEDS_EXTRA):
            yield from self._seed_round(SEEDS_EXTRA[extra:extra + 2], f"extra{extra}")
            extra += 2
        if self.model is not None:
            self.event("calibrated", rms=round(self.model.rms, 4), n=self.model.n_used, of=len(self.samples),
                       extra_rounds=extra // 2)
        return self.model is not None

    def _seed_round(self, seeds, tag):
        for k, (fwd, inward) in enumerate(seeds):
            up = CAL_UP[k % 2]
            goals = {s: np.array([*self.arm_point(s, fwd, inward, up), *self.qdown[s]]) for s in SIDES}
            yield from self.move_both(goals, tol=0.006, max_actions=14, settle=True)
            for s in SIDES:
                expect = None
                if self.model is not None and s in self.model.t:
                    expect = self.model.project(s, self.pose(s)[:3])
                f = yield from self.capture(s, expect=expect, gate=60.0 if expect is not None else 140.0)
                if f is None or f.get("d") is None:
                    self.event("cal_miss", side=s, tag=f"{tag}{k}", got=f)
                    continue
                actual = self.pose(s)[:3].copy()
                self.samples.append((s, (f["u"], f["v"], f["d"]), actual))
                self.event("cal_point", side=s, tag=f"{tag}{k}", uvd=[round(f["u"], 1), round(f["v"], 1),
                           round(f["d"], 4)], ee=np.round(actual, 4), area=f["area"], n_blobs=f["n_blobs"],
                           n_depth_px=f.get("n_depth_px"))
            self.refit()


    def button_world(self, s, cap):
        """End-effector position putting arm ``s``'s finger feature at the cap centre (cap top surface)."""
        if cap.get("depth") is None:
            return None
        return self.model.ee_for(s, (cap["center"][0], cap["center"][1], cap["depth"]))

    def choose_arm(self, cap):
        if self.model is None:
            return None
        best = None
        for s in SIDES:
            if s not in self.model.t:
                continue
            p = self.button_world(s, cap)
            if p is None:
                continue
            seen = [e for a, _, e in self.samples if a == s]
            if not seen or min(float(np.linalg.norm(np.asarray(e)[:2] - p[:2])) for e in seen) > MAX_EXTRAPOLATE:
                self.event("target_outside_calibration", side=s, xyz=np.round(p, 4))
                continue
            d = abs(p[0] - self.home[s][0])
            if best is None or d < best[0]:
                best = (d, s, p)
        return None if best is None else (best[1], best[2])

    def park(self, s):
        """Move an idle arm to its raised wrist-down view pose (out of the other arm's way)."""
        goal = np.array([*(self.home[s][:3] + [0, 0, VIEW_UP]), *self.qdown[s]])
        if np.linalg.norm(self.pose(s)[:3] - goal[:3]) > 0.02:
            yield from self.move(s, goal, max_step=TRANSIT_STEP, tol=0.015, max_actions=20)

    def approach(self, key, cap):
        """Hover above a button, refining the target with a fingertip sample there."""
        sel = self.choose_arm(cap)
        if sel is None:
            self.event("no_arm_for", button=key)
            for s in SIDES:
                yield from self.park(s)
            yield from self._seed_round(SEEDS_EXTRA, "recal_noarm")
            sel = self.choose_arm(cap)
            if sel is None:
                return None
        s, p = sel
        other = "right" if s == "left" else "left"
        yield from self.park(other)
        hover = p + [0, 0, HOVER_ABOVE]
        got_hover = False
        recal = False
        for it in range(4):
            f = yield from self.cal_point(s, hover, tag=f"hover_{key}_{it}")
            if f is None:
                if got_hover or recal:
                    break
                recal = True
                self.event("hover_no_sample", button=key, side=s)
                yield from self.park(s)
                yield from self._seed_round(SEEDS_EXTRA, "recal")
                sel = self.choose_arm(cap)
                if sel is None:
                    return None
                s, p = sel
                other = "right" if s == "left" else "left"
                yield from self.park(other)
                hover = p + [0, 0, HOVER_ABOVE]
                continue
            got_hover = True
            self.refit()
            p2 = self.button_world(s, cap)
            if p2 is None:
                break
            hs, huvd, hee = self.samples[-1]
            if hs == s and self.model is not None and s in self.model.t:
                res = np.asarray(hee, float) - self.model.ee_for(s, huvd)
                res[2] = 0.0
                if float(np.linalg.norm(res[:2])) < 0.03:
                    p2 = p2 + res
                    self.event("hover_residual", button=key, side=s, res_xy=np.round(res[:2], 4))
            shift = float(np.linalg.norm(p2[:2] - p[:2]))
            self.event("retarget", button=key, side=s, shift=round(shift, 4), xyz=np.round(p2, 4))
            if shift > MAX_RETARGET and not recal:
                recal = True
                self.event("retarget_too_far", button=key, side=s, shift=round(shift, 4))
                yield from self.park(s)
                yield from self._seed_round(SEEDS_EXTRA, "recal")
                sel = self.choose_arm(cap)
                if sel is None:
                    return None
                s, p = sel
                other = "right" if s == "left" else "left"
                yield from self.park(other)
                hover = p + [0, 0, HOVER_ABOVE]
                continue
            p = p2
            hover = p + [0, 0, HOVER_ABOVE]
            if shift < 0.004:
                break
        goal = np.array([*hover, *self.qdown[s]])
        yield from self.move(s, goal, max_step=TRANSIT_STEP, tol=0.004, max_actions=20, settle=True)
        if key not in self.bottom:
            self.save_frame(f"hover_{key}", cams=("cam_head", f"cam_{s}_wrist"), depth=True)
        return s, p

    def _pose_err(self, s, xy):
        cur = self.pose(s)
        return [round(1e3 * float(np.linalg.norm(cur[:2] - np.asarray(xy[:2], float))), 1),
                round(G.q_angle_deg(cur[3:], self.qdown[s]), 1)]

    def wrist_cap_top(self, s, key):
        """Distance (m) from arm ``s``'s wrist camera to the cap top (10th pct of eroded cap pixels), or None."""
        cam = self.obs["cams"].get(f"cam_{s}_wrist") or {}
        img, dep = cam.get("img"), cam.get("depth")
        if img is None or dep is None:
            return None
        H, S, Vv = (c for c in np.moveaxis(V.hsv(img), 2, 0))
        m = V.blue_mask(H, S, Vv) if key == "blue" else V.red_mask(H, S, Vv)
        m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        d = dep[m]
        d = d[np.isfinite(d) & (d > 0)]
        if d.size < 50:
            return None
        return float(np.percentile(d, 10))

    def cap_depression(self, cap):
        """How far the cap's head-camera depth moved away since the clear view (m), or None if unmeasurable."""
        d1 = self.obs.get("depth")
        if d1 is None or self.cap_ref_depth is None or cap.get("mask") is None:
            return None
        dd = (d1 - self.cap_ref_depth)[cap["mask"]]
        dd = dd[np.isfinite(dd) & (dd > -CAP_FRONT_TOL)]
        if dd.size < 20:
            return None
        return float(np.median(dd))

    def is_down(self, key, dep, frac=None):
        """Cap counted as pressed when its head depth moved at least CAP_DOWN_M (None: not measurable).

        A travel-relative threshold was tried and rejected: travel differs per
        button, and a reference from another cap caused false "not pressed"
        (and hence extra, task-failing presses) in CPU checks.
        """
        if dep is None:
            return None
        return dep >= CAP_DOWN_M

    def ref_bottom(self, cap):
        """Bottom height measured on an earlier button whose cap sits at the same camera depth, if any."""
        if cap.get("depth") is None:
            return None
        best = None
        for z, cd in self.bottom_refs:
            if cd is not None and abs(cd - cap["depth"]) <= REF_CAP_DEPTH_TOL:
                if best is None or z > best:
                    best = z
        return best

    def probe_press(self, s, key, xy, start_z, ref=None, cap=None):
        """Slow descent onto a cap; returns the bottom z (the first press)."""
        q = self.qdown[s]
        zs = []
        errs = []
        deps = []
        self.last_slip = None
        drift0 = None
        for _ in range(80):
            if self.left_budget() <= self.reserve:
                return None
            cur = self.pose(s)
            step = REF_SLOW_STEP
            if ref is not None and cur[2] - ref >= 0.012:
                step = PROBE_STEP
            cmd = np.array([xy[0], xy[1], cur[2] - step, *q])
            self.hold[s] = cmd
            yield self._action({s: cmd})
            new = self.pose(s)
            zs.append(round(float(new[2]), 4))
            errs.append(self._pose_err(s, xy))
            dep = None if cap is None else self.cap_depression(cap)
            deps.append(None if dep is None else round(1e3 * dep, 1))
            dvec = new[:2] - np.asarray(xy[:2], float)
            drift = float(np.linalg.norm(dvec))
            if drift0 is None:
                drift0 = drift
            if drift - drift0 >= SLIP_DRIFT:
                self.last_slip = dvec.copy()
                self.event("probe_slip", side=s, button=key, z=round(float(new[2]), 4), drift_mm=round(1e3 * drift, 1),
                           drift_xy_mm=np.round(1e3 * dvec, 1), trace=zs, drift_tilt=errs, cap_mm=deps,
                           ref=None if ref is None else round(ref, 4))
                self.save_frame(f"slip_{key}", cams=("cam_head", f"cam_{s}_wrist"), depth=True)
                return None
            if ref is not None and new[2] < ref - PROBE_OVERTRAVEL:
                self.event("bottom", side=s, button=key, z=round(ref, 4), drop=round(start_z - ref, 4), trace=zs,
                           drift_tilt=errs, cap_mm=deps, via="ref_overtravel", ref=round(ref, 4),
                           z_seen=round(float(new[2]), 4))
                self.save_frame(f"bottom_{key}", cams=("cam_head", f"cam_{s}_wrist"), depth=True)
                return ref
            lag = PROBE_LAG if step >= PROBE_STEP else 0.4 * step
            if cur[2] - new[2] < lag:
                cmd = np.array([xy[0], xy[1], new[2] - CONFIRM_PUSH, *q])
                yield self._action({s: cmd})
                new2 = self.pose(s)
                zs.append(round(float(new2[2]), 4))
                if new[2] - new2[2] < min(PROBE_LAG, 0.6 * CONFIRM_PUSH):
                    z = float(min(new[2], new2[2]))
                    self.event("bottom", side=s, button=key, z=round(z, 4), drop=round(start_z - z, 4), trace=zs,
                               drift_tilt=errs, cap_mm=deps, via="stall", ref=None if ref is None else round(ref, 4))
                    self.save_frame(f"bottom_{key}", cams=("cam_head", f"cam_{s}_wrist"), depth=True)
                    return z
            if start_z - new[2] > MAX_PROBE_DROP:
                break
        self.event("bottom_not_found", side=s, button=key, trace=zs, drift_tilt=errs, cap_mm=deps)
        return None

    def press_n(self, key, cap, n):
        """Press button ``key`` exactly ``n`` times (never more)."""
        self.phase(f"press_{key}", n=n)
        sel = yield from self.approach(key, cap)
        if sel is None:
            return False
        s, p = sel
        q = self.qdown[s]
        xy = p[:2]
        done = 0
        tries = 0
        max_tries = MAX_PRESS_TRIES_FACTOR * n + 3
        while done < n:
            if self.left_budget() <= self.reserve + 8 or tries >= max_tries:
                self.event("press_budget", button=key, done=done, n=n, tries=tries)
                return False
            tries += 1
            if key not in self.bottom:
                start = float(self.pose(s)[2])
                z = yield from self.probe_press(s, key, xy, start, ref=self.ref_bottom(cap), cap=cap)
                if z is None and self.last_slip is not None:
                    dep = self.cap_depression(cap)
                    ok_press = bool(self.is_down(key, dep))
                    reached = float(self.pose(s)[2])
                    self.event("slip_press", button=key, side=s, counted=ok_press,
                               cap_down_mm=None if dep is None else round(1e3 * dep, 1))
                    if ok_press:
                        done += 1
                        self.presses[key] = self.presses.get(key, 0) + 1
                    self.event("press", button=key, k=done, side=s, counted=ok_press, z=round(reached, 4),
                               dz_bottom=None, cap_down_mm=None if dep is None else round(1e3 * dep, 1),
                               drift_tilt=self._pose_err(s, xy), via="slip")
                    lift = np.array([xy[0], xy[1], float(self.pose(s)[2]) + RELEASE_UP, *q])
                    yield from self.move(s, lift, max_step=DESCEND_STEP, tol=0.005, max_actions=10)
                    if ok_press:
                        yield from self.confirm_release(key, cap, s, xy, q, done)
                    slip = self.last_slip
                    self.last_slip = None
                    if done >= n:
                        break
                    sel = yield from self.approach(key, cap)
                    if sel is None:
                        return False
                    s, p = sel
                    q = self.qdown[s]
                    k_shift = min(self.slip_shift.get(key, 0) + 1, SLIP_NUDGE_MAX)
                    self.slip_shift[key] = k_shift
                    nrm = float(np.linalg.norm(slip))
                    xy = p[:2] - (SLIP_NUDGE * k_shift / nrm) * np.asarray(slip, float) if nrm > 1e-6 else p[:2]
                    self.event("slip_retarget", button=key, side=s, k=k_shift,
                               shift_mm=np.round(1e3 * (xy - p[:2]), 1), xy=np.round(xy, 4))
                    cur = self.pose(s)
                    yield from self.move(s, np.array([xy[0], xy[1], float(cur[2]), *q]), max_step=DESCEND_STEP,
                                         tol=0.002, max_actions=10, settle=True)
                    continue
                if z is None or start - z > MAX_PRESS_DROP:
                    self.event("press_missed", button=key, side=s, drop=None if z is None else round(start - z, 4))
                    ok_press = False
                    reached = None
                else:
                    reached = z
                    dep = self.cap_depression(cap)
                    ok_press = True
                    wtop = self.wrist_cap_top(s, key)
                    self.event("probe_check", button=key, side=s, z=round(z, 4), depth_down=self.is_down(key, dep),
                               wrist_cap_top_mm=None if wtop is None else round(1e3 * wtop, 1))
                    self.bottom[key] = z
                    self.bottom_refs.append((z, cap.get("depth")))
                yield from self.wait(1)
            else:
                zb = self.bottom[key]
                down = np.array([xy[0], xy[1], zb - PRESS_INTO, *q])
                yield from self.move(s, down, max_step=DESCEND_STEP, tol=0.003, max_actions=5)
                reached = float(self.pose(s)[2])
                yield from self.wait(1)
                dep = self.cap_depression(cap)
                ok_press = reached <= zb + REACH_TOL
            if reached is None:
                dep = None
            zb = self.bottom.get(key)
            if ok_press:
                done += 1
                self.presses[key] = self.presses.get(key, 0) + 1
            self.event("press", button=key, k=done, side=s, counted=bool(ok_press),
                       z=None if reached is None else round(reached, 4),
                       dz_bottom=None if (reached is None or zb is None) else round(reached - zb, 4),
                       cap_down_mm=None if dep is None else round(1e3 * dep, 1),
                       drift_tilt=self._pose_err(s, xy))
            if not ok_press:
                self.save_frame(f"unconfirmed_{key}_t{tries}", cams=("cam_head", f"cam_{s}_wrist"), depth=True)
            rel_z = (self.bottom[key] if key in self.bottom else float(self.pose(s)[2])) + RELEASE_UP
            if not ok_press:
                lift = np.array([xy[0], xy[1], max(rel_z, float(self.pose(s)[2]) + 0.02), *q])
                yield from self.move(s, lift, max_step=DESCEND_STEP, tol=0.005, max_actions=10)
                sel = yield from self.approach(key, cap)
                if sel is None:
                    return False
                s, p = sel
                q = self.qdown[s]
                xy = p[:2]
                continue
            up = np.array([xy[0], xy[1], rel_z, *q])
            yield from self.move(s, up, max_step=DESCEND_STEP, tol=0.004, max_actions=6)
            yield from self.wait(1)
            yield from self.confirm_release(key, cap, s, xy, q, done)
        return True

    def confirm_release(self, key, cap, s, xy, q, k):
        """Before the next press, wait until the head-camera depth shows the cap back up."""
        dep = self.cap_depression(cap)
        waited = 0
        while dep is not None and dep > CAP_UP_M and waited < RELEASE_WAIT_MAX:
            cur = self.pose(s)
            lift = np.array([xy[0], xy[1], float(cur[2]) + 0.01, *q])
            self.hold[s] = lift
            yield self._action({s: lift})
            waited += 1
            dep = self.cap_depression(cap)
        self.event("release", button=key, k=k, side=s, waited=waited,
                   cap_down_mm=None if dep is None else round(1e3 * dep, 1),
                   z=round(float(self.pose(s)[2]), 4))


    def _run(self):
        self.phase("observe")
        lay0 = self.detect_scene("first")
        self.save_frame("first", self._overlay(lay0) if lay0 else None,
                        cams=("cam_head", "cam_left_wrist", "cam_right_wrist"), depth=True)
        ok = yield from self.start_view()
        lay1 = self.detect_scene("clear")
        self.save_frame("clear", self._overlay(lay1) if lay1 else None,
                        cams=("cam_head", "cam_left_wrist", "cam_right_wrist"), depth=True)
        lay = lay1 or lay0
        self.cap_ref_depth = self.obs["depth"].copy() if (lay1 is not None and self.obs["depth"] is not None) else None
        if not ok or lay is None:
            self.event("abort", why="no_pitch" if not ok else "no_layout")
            yield from self.go_home_all()
            return
        reads = self.merge_reads([lay1, lay0])
        self.layout = lay
        n1 = (reads.get("red_first") or {}).get("digit")
        n2 = (reads.get("red_second") or {}).get("digit")
        self.note("digits", {"red_first": n1, "red_second": n2,
                             "first_read": {k: (v or {}).get("score") for k, v in reads.items()}})
        self.note("order_rule", {"rule": ORDER_RULE, "source": ORDER_SOURCE})
        self.event("plan", red_first=n1, red_second=n2, order_rule=ORDER_RULE, order_source=ORDER_SOURCE,
                   red_first_px=np.round(lay["red_first"]["center"], 1),
                   red_second_px=np.round(lay["red_second"]["center"], 1),
                   blue_px=np.round(lay["blue"]["center"], 1))
        if n1 is None or n2 is None:
            self.event("abort", why="digit_unread")
            yield from self.go_home_all()
            return
        ok = yield from self.calibrate()
        if not ok:
            self.event("abort", why="calibration")
            yield from self.go_home_all()
            return
        self.reserve = HOME_RESERVE
        seq = [("red_first", lay["red_first"], n1), ("blue", lay["blue"], 1),
               ("red_second", lay["red_second"], n2), ("blue", lay["blue"], 1)]
        for key, cap, n in seq:
            done = yield from self.press_n(key, cap, n)
            if not done:
                self.event("abort", why=f"press_{key}")
                break
        self.reserve = 0
        yield from self.go_home_all()
        self.note("presses", dict(self.presses))

    def go_home_all(self):
        self.reserve = 0
        self.phase("home")
        for s in SIDES:
            cur = self.pose(s)
            if s in self.qdown:
                up = np.array([cur[0], cur[1], max(cur[2], self.home[s][2] + VIEW_UP), *self.qdown[s]])
                if up[2] - cur[2] > 0.005:
                    yield from self.move(s, up, max_step=DESCEND_STEP, tol=0.01, max_actions=8)
        if self.qdown:
            lift = {s: np.array([*(self.home[s][:3] + [0, 0, VIEW_UP]), *self.qdown.get(s, self.home[s][3:])])
                    for s in SIDES}
            yield from self.move_both(lift, tol=0.02, rot_tol=8.0, max_actions=16)
        for s in SIDES:
            self.grip[s] = 1.0 if self.home_grip[s] > 0.5 else 0.0
        yield from self.move_both({s: self.home[s].copy() for s in SIDES}, tol=0.006, rot_tol=4.0, max_actions=16)
        self.event("home_reached", err_mm={s: round(1e3 * float(np.linalg.norm(self.pose(s)[:3] - self.home[s][:3])), 1)
                                           for s in SIDES},
                   rot_deg={s: round(G.q_angle_deg(self.pose(s)[3:], self.home[s][3:]), 1) for s in SIDES})
        self.save_frame("home")
