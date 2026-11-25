"""solve_equation v3 policy: image-space scene parse + local table homography (solve_equation_program line)."""

import itertools
import math
import os

import cv2
import numpy as np

from . import geom as G
from . import scene as S
from . import wrist as W
from . import wrist_digit as WD
from .policy import SolveEquationPolicy as _Base, SIDES, VIEW_UP, PITCHES, TRANSIT_STEP, DESCEND_STEP

BUDGET = 300
HOME_RESERVE = 24
PROBE_STEP = 0.008
PROBE_LAG = 0.004
HOVER_DZ = 0.07
CAL_DZ = 0.006
SEED_POINTS = ((0.14, 0.0), (0.24, 0.02), (0.18, 0.14), (0.26, 0.16), (0.14, 0.24), (0.30, 0.06),
               (0.10, 0.12), (0.22, 0.30), (0.32, 0.24), (0.10, 0.34), (0.20, 0.42), (0.30, 0.36))
N_CALIB = 4
PLACE_PAD_FRAC = 0.5
PLACE_SIGMA_PX = 1.0
PLACE_NOISE_K = 2.0
MAX_REPLACE = 1
REPLACE_COST = 45
SERVO_DZ = 0.02
PIECE_SERVO_DZ = 0.045
OP_ALIGNED_ROW = 172.0
OP_ROW_LO = 130.0
OP_ROW_HI = 225.0
DIGIT_ALIGNED_ROW = 195.0
DIGIT_ALIGN_ITERS = 12
WRIST_RESPONSE_PRIOR = {"left": [[3017.0, 236.0], [31.0, -2968.0]], "right": [[3193.0, 354.0], [334.0, -2898.0]]}
DIGIT_ALIGN_TRAVEL = 0.12
PRESCREEN_R = 10
EXTRA_SEED_TRIES = 4
EXTRA_SEED_CLEAR = 16
RELAY_CLEAR_PX = 18
PLACE_CLEAR_DZ = 0.03
CARRY_STEP = 0.02
PAD_EASE = True
PAD_EASE_M = 0.05
PAD_EASE_STEP = 0.008
VP_MIN_DIST_PX = 300.0
ROT_AXIS_ELONG_MAX = 0.35
ROT_VISIBLE_FRAC = 0.7
ROT_CORRECT_MIN_DEG = 25.0
OP_GRASP_FRAC = 0.5
HOVER_BACKOFF = 0.01
HOVER_BACKOFF_STEPS = 3
DIGIT_HOVER_OFFSET = {"left": (-0.015, 0.047), "right": (0.022, 0.048)}
DIGIT_HOVER_PRIOR = True
SEED_HOVER_PX = {
    "left": [(208.5, 380.1), (297.8, 363.0), (245.3, 277.8), (295.0, 266.0), (231.3, 227.8), (309.8, 331.5),
             (208.6, 289.1), (278.3, 202.1), (331.7, 227.6), (221.1, 187.6), None, None],
    "right": [(433.2, 380.1), (366.9, 363.5), (385.5, 277.8), (345.0, 265.8), (409.2, 227.8), (309.4, 331.5),
              (432.2, 289.1), (366.3, 201.4), (309.8, 227.6), (420.2, 187.1), None, None],
}
SEED_PRIOR = True
SEED_PRIOR_R = 14
SEED_PRIOR_HOME = {"left": (-0.2995, -0.3523, 0.9215), "right": (0.3005, -0.3523, 0.9215)}
TILT_TRIGGER_PX = 4.0
TILT_PROBE_DEG = 6.0
TILT_MAX_DEG = 24.0
TILT_ITERS = 4
TILT_VIS_MIN = 0.7
TILT_PRIOR_RATE = -1.0
TILT_AIM = True
TILT_AIM_ROWS = {"left": 1.65, "right": 0.90}
TILT_SEAT = True
GRIPPER_BIAS_M = 0.145
TILT_SEAT_MIN_M = 0.001
TILT_SEAT_MAX_M = 0.013
PICK_RETRY_BUDGET = 85
NARROW_ELONG = 0.2
NARROW_ROW_MIN = -5.0
NARROW_ROW_MAX = 1.0
REPLACE_ACCEPT_M = 0.015
OP_ACCEPT_M = 0.010
YAW_FOLLOW_DIGITS = ("0", "1", "7")
GLYPH_YAW_BAND = {"2": (-5.0, 35.0, 10.0), "3": (-15.0, 10.0, -7.0), "5": (-25.0, 12.0, -15.0)}
GLYPH_YAW_MIN_IOU = 0.6
GLYPH_YAW_MAX = 45.0
GLYPH_YAW_ALIGNED_PX = 25.0
GLYPH_YAW_BUDGET = 70
UNYAW_BUDGET = 40
ONE_CARRY_TRIGGER = 32.0
ONE_CARRY_YAW = 30.0
LAT_TRIGGER_PX = 2.5
LAT_DONE_PX = 1.5
LAT_PRIOR = {"left": -440.0, "right": -515.0}
LAT_STEP_MAX = 0.012
LAT_TRAVEL_MAX = 0.018
LAT_ITERS = 3
LAT_INWARD = 0.0005
ROT_CORRECT_DIGITS = YAW_FOLLOW_DIGITS
COMPACT_ALIGNED_ROW = 176.0
CENTRE_PINCH_EXCLUDE = ("2",)
RIG_PRIOR = True
RIG_PRIOR_H = {
    ("left", "mat"): [[0.00936837, -0.000912858, -2.819120479], [-0.000183872, -0.012640138, 2.405795492],
                      [0.001560295, 0.015943403, 1.0]],
    ("left", "piece"): [[0.003733494, -9.9236e-05, -1.173396472], [-4.004e-06, -0.005090418, 0.912062309],
                        [-0.00012283, 0.004710238, 1.0]],
    ("right", "mat"): [[0.002227068, 2.7645e-05, -0.711781145], [4.3298e-05, -0.003013535, 0.539950451],
                       [-0.000805873, 0.00240942, 1.0]],
    ("right", "piece"): [[0.003567637, 5.535e-05, -1.155869857], [-2.835e-06, -0.004937761, 0.885749169],
                         [-2.6988e-05, 0.004302988, 1.0]],
}
RIG_PRIOR_BOX = {("left", "mat"): (211, 355, 173, 241), ("left", "piece"): (38, 467, 192, 339),
                 ("right", "mat"): (292, 474, 181, 240), ("right", "piece"): (284, 562, 192, 319)}
RIG_CHECK_PX = {"left": (238.6, 367.4), "right": (412.8, 370.0)}
RIG_CHECK_TOL_PX = 15.0
RIG_Z_CONTACT = 0.9226
RIG_Z_TOL = 0.003
LOST_GRIP = 0.05
RECOVER_BUDGET = 90
SEVEN_STEM_THETA = 40.0
SEVEN_STEM_BAND = (30.0, 50.0)
SEVEN_STEM_YAW_MAX = 60.0
SEVEN_STEM_STEP = 30.0
SEVEN_STEM_MIN_IOU = 0.75
SEVEN_STEM_ROW = 189.0
SEVEN_ROW_LO = -3.0
RING_UNYAW_DIGITS = ("0",)
RING_UNYAW_MIN_DEG = 10.0
TRANSIT_HOVER_REACH = {"left": 0.39, "right": 0.36}
TRANSIT_VIA_BEFORE_M = 0.03
REACH_HOVER_M = 0.43
REACH_OTHER_M = 0.39
HELD_TOL_PX = 0.8
HELD_ITERS = 6
STICK_YAW_MIN = 5.0
STICK_YAW_MAX = 35.0
HANDOFF_LEFT_X_MAX = 0.10
HANDOFF_LEFT_Y_MIN = -0.185
HANDOFF_STRIP = ((0.0, 0.1201, 0.02), (-0.32, -0.2999, 0.01), (0.06, -0.31))


def stick_lean(rgb, colour, centre, max_elong=0.35, min_px=150):
    """C40: major-axis angle (deg) of the coloured wrist blob at ``centre`` from the image vertical, or None if it is missing, small or
    not elongated."""
    if rgb is None or colour not in WD.DIGIT_HUES or centre is None:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    hue = np.zeros(h.shape, bool)
    for lo, hi in WD.DIGIT_HUES[colour]:
        hue |= (h >= lo) & (h <= hi)
    mask = (hue & (s >= 120) & (v >= 60)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmin([np.linalg.norm(cen[j] - np.asarray(centre, float)) for j in range(1, n)]))
    if st[k, cv2.CC_STAT_AREA] < min_px:
        return None
    ax = WD.mask_axis(lab == k)
    if ax is None or ax[1] > max_elong:
        return None
    return float(ax[0] - 90.0)


def digit_row(piece):
    """C25: wrist-image row of a digit's centre at the aligned pick hover (C28: the '2' at DIGIT_ALIGNED_ROW; C49: the '7' at SEVEN_STEM_ROW)."""
    label = str(piece.get("label"))
    if label == "7":
        return SEVEN_STEM_ROW
    return DIGIT_ALIGNED_ROW if label in YAW_FOLLOW_DIGITS or label in CENTRE_PINCH_EXCLUDE else COMPACT_ALIGNED_ROW


def glyph_theta(rgb, colour, label, near, rot_range=60, step=5):
    """C19: in-plane rotation (deg, + = counter-clockwise in the image) of a coloured digit glyph in a wrist frame: the rotation
    that best registers its hue blob (the blob nearest ``near``, as WD.measure_digit selects) on the upright templates of
    ``label``. Returns (theta, IoU) or None (no blob, blob cut by the image border)."""
    if rgb is None or colour not in WD.DIGIT_HUES or label not in S.DIGITS:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, sat, val = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    hue = np.zeros(h.shape, bool)
    for lo, hi in WD.DIGIT_HUES[colour]:
        hue |= (h >= lo) & (h <= hi)
    m = (hue & (sat >= 120) & (val >= 60)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    blobs = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > rgb.shape[0] * rgb.shape[1] * 0.005]
    if not blobs:
        return None
    k = min(blobs, key=lambda i: np.linalg.norm(cen[i] - np.asarray(near, float)))
    x0, y0, bw, bh = (int(v) for v in st[k, :4])
    if x0 <= 1 or y0 <= 1 or x0 + bw >= rgb.shape[1] - 1 or y0 + bh >= rgb.shape[0] - 1:
        return None
    pad = int(0.75 * max(bw, bh)) + 4
    crop = np.zeros((bh + 2 * pad, bw + 2 * pad), np.uint8)
    crop[pad:pad + bh, pad:pad + bw] = (lab[y0:y0 + bh, x0:x0 + bw] == k).astype(np.uint8) * 255
    c = (float(cen[k][0] - x0 + pad), float(cen[k][1] - y0 + pad))
    T = S.digit_templates2()[label]
    best = (-1.0, None)
    for a in range(-rot_range, rot_range + 1, step):
        R = cv2.getRotationMatrix2D(c, a, 1.0)
        g = S._fit40(cv2.warpAffine(crop, R, (crop.shape[1], crop.shape[0])) > 127)
        if g is None:
            continue
        sc = max(S._iou(g, t) for t in T)
        if sc > best[0]:
            best = (sc, a)
    if best[1] is None:
        return None
    return float(-best[1]), float(best[0])


class SolveEquationV3(_Base):
    """Reuses motion/telemetry primitives of the v1/v2 class; replaces perception and the sequence."""

    def reset(self):
        super().reset()
        self.z_contact = {}
        self.calib = {s: [] for s in SIDES}
        self._extra_tried = []
        self.H = {}
        self.parse_res = None
        self.keepout = None
        self.last_jitter_frac = 0.0
        self.vp = None
        self.vlines = []
        self.calib_pix = {}
        self.use_ring = False
        self.coarse_rms_max = 0.025
        self._last_servo_px = None
        self.servo_responses = {}
        self.mat_hover_ok = True
        self.cal_side = None
        self.rig_on = False
        self._lost_in_hand = None
        self.vdir = np.array([0.0, 1.0])


    def probe_contact(self, s, xy):
        q = self.qdown[s]
        start = float(self.pose(s)[2])
        for _ in range(30):
            cur = self.pose(s).copy()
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
                    self.event("contact", side=s, z=round(z, 4), descended=round(start - z, 4))
                    return z
        self.event("contact_not_found", side=s)
        return None

    def capture_tip(self, s, expect_px=None, gate_px=60.0):
        """Toggle the gripper of a still arm; the changed head-RGB pixels mark the fingertips."""
        base0 = self.obs["img"].copy()
        yield self._action({})
        before = self.obs["img"].copy()
        jit = np.abs(base0.astype(np.int16) - before.astype(np.int16)).max(axis=2) > 40
        jit = cv2.dilate(jit.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        g0 = self.grip[s]
        self.grip[s] = 1.0 - g0
        yield self._action({})
        yield self._action({})
        after = self.obs["img"].copy()
        self.grip[s] = 0.0
        a2 = after.copy()
        a2[jit] = before[jit]
        blobs = G.toggle_blobs(before, a2)
        self.last_jitter_frac = float(jit.mean())
        if expect_px is not None:
            blobs = [b for b in blobs if np.linalg.norm(b["centroid"] - expect_px) < gate_px]
        if not blobs:
            self._save_toggle(before, after, None)
            return None
        b0 = blobs[0]
        pix = np.concatenate([b["pix"] for b in blobs if np.linalg.norm(b["centroid"] - b0["centroid"]) < 50])
        cen = pix.mean(axis=0)
        tip = G.blob_tip(b0["pix"], self.down_at(cen))
        self._save_toggle(before, after, tip)
        return {"px": tip, "tip": cen, "area": int(len(pix)), "pix": b0["pix"]}

    def down_at(self, px):
        """Image direction of world 'down' at px: toward the vertical vanishing point once measured."""
        if self.vp is not None:
            d = self.vp - np.asarray(px, float)
            n = np.linalg.norm(d)
            if n > 1e-6:
                return d / n
        return self.vdir

    def fit_vertical(self):
        """Vertical vanishing point from (hover, contact) blob-centroid pairs at the same xy, if consistent."""
        segs = [(a, b) for a, b in self.vlines if np.linalg.norm(b - a) > 6.0]
        if len(segs) < 3:
            return
        A, rhs = [], []
        for a, b in segs:
            d = (b - a) / np.linalg.norm(b - a)
            n = np.array([-d[1], d[0]])
            A.append(n)
            rhs.append(float(n @ a))
        A, rhs = np.array(A), np.array(rhs)
        vp, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        res = float(np.abs(A @ vp - rhs).max())
        ok = all(np.dot(vp - a, b - a) > 0 for a, b in segs) and res < 4.0 and abs(vp[0]) < 3000 and abs(vp[1]) < 3000
        near = min(float(np.linalg.norm(vp - a)) for a, _ in segs)
        if near < VP_MIN_DIST_PX:
            ok = False
        self.event("vertical_vp", vp=np.round(vp, 1), n=len(segs), max_res_px=round(res, 2), ok=bool(ok),
                   nearest_px=round(near, 1))
        if ok:
            self.vp = vp
            new = []
            for (px, xy), pix in zip(self.calib[self.cal_side], self.calib_pix[self.cal_side]):
                if pix is None:
                    new.append((px, xy))
                else:
                    c = pix.mean(axis=0)
                    new.append((G.blob_tip(pix, self.down_at(c)), xy))
            self.calib[self.cal_side] = new

    def _save_toggle(self, before, after, cen):
        if getattr(self, "_n_toggle", 0) >= 12:
            return
        self._n_toggle = getattr(self, "_n_toggle", 0) + 1
        d = np.abs(before.astype(np.int16) - after.astype(np.int16)).max(axis=2).clip(0, 255).astype(np.uint8)
        vis = np.concatenate([after, np.stack([d] * 3, -1)], axis=1).copy()
        if cen is not None:
            cv2.circle(vis, (int(cen[0]), int(cen[1])), 6, (0, 255, 0), 2)
            cv2.circle(vis, (int(cen[0]) + after.shape[1], int(cen[1])), 6, (0, 255, 0), 2)
        self.save_img(f"toggle{self._n_toggle:02d}", vis, limit=80)

    def calib_point(self, s, xy):
        zc = self.z_contact[s]
        q = self.qdown[s]
        hover = np.array([xy[0], xy[1], zc + HOVER_DZ, *q])
        st = yield from self.move(s, hover, tol=0.006, max_actions=20, settle=True)
        if st == "stalled":
            return False
        hover_c, hover_xy = None, None
        pred = None
        f = self.robust_fit(s)
        if f is not None and f[1] < 0.012:
            pred = G.map_points(np.linalg.inv(f[0]), [xy])[0]
            u, v = int(round(pred[0])), int(round(pred[1]))
            busy = bool(self.keep_raw[max(v - 14, 0):v + 15, max(u - 14, 0):u + 15].any()) if self.keepout is not None else False
            self.event("predicted_check", side=s, xy=np.round(xy, 4), px=np.round(pred, 1), clear=not busy)
            if busy:
                return False
        elif self.keepout is not None:
            ht = yield from self.capture_tip(s)
            if ht is not None:
                hover_c, hover_xy = ht["tip"].copy(), self.pose(s)[:2].copy()
            if ht is None:
                self.event("hover_tip_not_found", side=s, xy=np.round(xy, 4))
                return False
            u, v = int(round(ht["px"][0])), int(round(ht["px"][1]))
            y0, y1, x0, x1 = max(v - 14, 0), v + 15, max(u - 14, 0), u + 15
            busy = bool(self.keep_raw[y0:y1, x0:x1].any())
            self.event("hover_check", side=s, xy=np.round(xy, 4), px=np.round(ht["px"], 1), clear=not busy,
                       jitter=round(self.last_jitter_frac, 4))
            if busy:
                return False
        low = np.array([xy[0], xy[1], zc + CAL_DZ, *q])
        yield from self.move(s, low, max_step=DESCEND_STEP, tol=0.003, max_actions=10, settle=True)
        expect = None
        if pred is not None:
            expect = G.map_points(np.linalg.inv(f[0]), [self.pose(s)[:2]])[0]
        tip = yield from self.capture_tip(s, expect_px=expect, gate_px=45.0)
        actual = self.pose(s).copy()
        up = np.array([actual[0], actual[1], zc + HOVER_DZ, *q])
        yield from self.move(s, up, max_step=DESCEND_STEP * 2, tol=0.01, max_actions=4)
        if tip is None:
            self.event("tip_not_found", side=s, xy=np.round(xy, 4))
            return False
        self.calib[s].append((tip["px"], actual[:2].copy()))
        self.calib_pix.setdefault(s, []).append(tip.get("pix"))
        self.cal_side = s
        if hover_c is not None and np.linalg.norm(hover_xy - actual[:2]) < 0.004:
            self.vlines.append((hover_c.copy(), tip["tip"].copy()))
            self.fit_vertical()
        self.event("calib_point", side=s, px=np.round(tip["px"], 1), tip=np.round(tip["tip"], 1), ee_xy=np.round(actual[:2], 4),
                   ee_z=round(float(actual[2]), 4), area=tip["area"], expect=None if expect is None else np.round(expect, 1))
        f = self.robust_fit(s)
        if f is not None:
            self.H[s] = f[0]
        return True

    def servo_over(self, s, target_px, name, dz=SERVO_DZ, iters=7, tol_px=4.0, gate_px=70.0):
        """Closed-loop: put the gripper (toggle-blob centroid) over ``target_px`` at contact + dz.

        The coarse fit only seeds the first move and supplies the local pixel->xy Jacobian; each step
        measures the gripper's pixel with a toggle and corrects the remaining image error.  Returns the
        ee xy that put the gripper over the target, or None.
        """
        H = self.H[s]
        box = RIG_PRIOR_BOX.get((s, name))
        if (getattr(self, "rig_on", False) and box is not None
                and box[0] <= target_px[0] <= box[1] and box[2] <= target_px[1] <= box[3]):
            H = np.asarray(RIG_PRIOR_H[(s, name)], float)
            self.event("servo_rig_prior", side=s, target=name)
        zc = self.z_contact[s]
        q = self.qdown[s]
        xy = G.map_points(H, [target_px])[0]
        h = self.home[s]
        best, best_err = None, float("inf")
        prev = None
        response = None
        stalled_at = None
        for it in range(iters):
            if self.left_budget() < HOME_RESERVE + 75:
                self.event("servo_budget", target=name, it=it)
                break
            xy = np.array([np.clip(xy[0], h[0] - 0.55, h[0] + 0.55), np.clip(xy[1], h[1] - 0.02, h[1] + 0.50)])
            goal = np.array([xy[0], xy[1], zc + dz, *q])
            if it == 0 and name == "mat":
                yield from self.transit_hover(s, xy, zc, q)
            st = yield from self.move(s, goal, tol=0.004, max_actions=14, settle=True)
            expect = G.map_points(np.linalg.inv(H), [self.pose(s)[:2]])[0]
            tip = yield from self.capture_tip(s, expect_px=expect if it == 0 else self._last_servo_px,
                                              gate_px=gate_px if it == 0 else 70.0)
            if tip is None:
                self.event("servo_tip_not_found", side=s, target=name, it=it, status=st)
                break
            c = tip["tip"]
            self._last_servo_px = c
            err = np.asarray(target_px, float) - c
            actual = self.pose(s)[:2].copy()
            if st == "stalled" and stalled_at is not None and np.linalg.norm(actual - stalled_at) < 0.002:
                self.event("servo_stalled_repeat", side=s, target=name, it=it, xy=np.round(actual, 4))
                if float(np.linalg.norm(err)) < best_err:
                    best, best_err = actual.copy(), float(np.linalg.norm(err))
                break
            stalled_at = actual.copy() if st == "stalled" else None
            self.event("servo", side=s, target=name, it=it, status=st, px=np.round(c, 1), err_px=np.round(err, 1),
                       ee_xy=np.round(actual, 4))
            residual = float(np.linalg.norm(err))
            if response is None:
                response = np.linalg.pinv(self.local_jacobian(H, c))
            if prev is not None:
                dx, dc = actual - prev[0], c - prev[1]
                predicted = response @ dx
                innovation = float(np.linalg.norm(dc - predicted))
                if (name == "piece" and it >= 2
                        and innovation > max(16.0, 1.5 * float(np.linalg.norm(predicted)))):
                    self.event("servo_feature_discontinuity", target=name, it=it,
                               innovation_px=round(innovation, 2), best_err_px=round(best_err, 2))
                    break
                min_pixel_motion = 1.5 if name == "mat" else 3.0
                if np.linalg.norm(dx) > 0.003 and np.linalg.norm(dc) > min_pixel_motion:
                    candidate = response + np.outer(dc - response @ dx, dx) / float(dx @ dx)
                    sv = np.linalg.svd(candidate, compute_uv=False)
                    if np.all(np.isfinite(sv)) and sv[-1] > 80.0 and sv[0] < 4000.0:
                        response = candidate
                        self.event("servo_response", target=name, it=it,
                                   moved_xy=np.round(dx, 4), moved_px=np.round(dc, 1),
                                   singular_values=np.round(sv, 1))
            if residual < best_err:
                best, best_err = actual.copy(), residual
            if residual < tol_px:
                break
            prev = (actual.copy(), c.copy())
            dxy = 0.8 * np.linalg.pinv(response) @ err
            n = np.linalg.norm(dxy)
            if n > 0.035:
                dxy *= 0.035 / n
            xy = actual + dxy
        self.event("servo_best", target=name, err_px=None if best is None else round(best_err, 2),
                   xy=None if best is None else np.round(best, 4))
        if response is not None:
            self.servo_responses[name] = response.copy()
        if best is not None:
            up = np.array([best[0], best[1], zc + HOVER_DZ, *q])
            yield from self.move(s, up, max_step=DESCEND_STEP * 2, tol=0.01, max_actions=4)
            if name == "mat":
                self.mat_hover_ok = float(self.pose(s)[2]) >= zc + HOVER_DZ - 0.012
                self.event("mat_hover_reach", side=s, ok=self.mat_hover_ok, z=round(float(self.pose(s)[2]), 4))
        return best

    def transit_hover(self, s, xy, zc, q):
        """C57: the empty arm's first move toward the mat servo point holds hover height until TRANSIT_VIA_BEFORE_M before it (or the nearest
        point of the line within this arm's hover reach, TRANSIT_HOVER_REACH from its home), so it passes over the loose pieces instead of
        descending through them; the servo's own move then descends from there along the same line."""
        cur = self.pose(s)
        d = np.asarray(xy, float) - cur[:2]
        n = float(np.linalg.norm(d))
        if n <= TRANSIT_VIA_BEFORE_M + 0.02:
            self.event("transit_hover_skipped", side=s, dist_m=round(n, 3))
            return
        u = d / n
        home = np.asarray(self.home[s][:2], float)
        t = None
        for tt in np.arange(TRANSIT_VIA_BEFORE_M, n - 0.02, 0.005):
            if float(np.linalg.norm(np.asarray(xy, float) - tt * u - home)) <= TRANSIT_HOVER_REACH[s]:
                t = float(tt)
                break
        if t is None:
            self.event("transit_hover_skipped", side=s, dist_m=round(n, 3))
            return
        via = np.asarray(xy, float) - u * t
        st = yield from self.move(s, np.array([*via, zc + HOVER_DZ, *q]), tol=0.006, max_actions=14, settle=True)
        self.event("transit_hover", side=s, status=st, via=np.round(via, 4), before_m=round(t, 3), z=round(float(self.pose(s)[2]), 4))

    @staticmethod
    def local_jacobian(H, px, d=6.0):
        p = np.asarray(px, float)
        a = G.map_points(H, [p, p + [d, 0.0], p + [0.0, d]])
        return np.stack([(a[1] - a[0]) / d, (a[2] - a[0]) / d], axis=1)

    def ring_spot(self, s, tpx):
        """Clear pixel 30-70 px from tpx, maximising the angle to existing calibration pixels seen from tpx."""
        have = np.array([p for p, _ in self.calib[s]], float)
        best, best_sc = None, -1e9
        for r in (34, 48, 62):
            for k in range(16):
                a = 2 * math.pi * k / 16
                p = tpx + r * np.array([math.cos(a), math.sin(a)])
                u, v = int(round(p[0])), int(round(p[1]))
                if not (16 <= u < 624 and 16 <= v < 464):
                    continue
                if self.keep_raw[v - 14:v + 15, u - 14:u + 15].any():
                    continue
                xy = G.map_points(self.H[s], [p])[0]
                h = self.home[s]
                if not (abs(xy[0] - h[0]) < 0.55 and 0.0 < xy[1] - h[1] < 0.5):
                    continue
                d = have - tpx
                ang = np.arctan2(d[:, 1], d[:, 0]) if len(d) else np.zeros(0)
                diff = np.abs((ang - a + np.pi) % (2 * np.pi) - np.pi)
                sc = float(diff.min()) if len(diff) else 0.0
                sc -= 0.002 * r
                if sc > best_sc:
                    best, best_sc = p, sc
        return best

    def robust_fit(self, s):
        """Fit only when over-determined: >= 4 points for an affine with residual check, >= 6 for RANSAC homography.

        Returns (H, rms, kind, n_inliers) or None; an exact fit (n == dof) is never trusted.
        """
        pts = self.calib[s]
        if len(pts) < 4:
            return None
        px = np.array([p for p, _ in pts], float)
        xy = np.array([x for _, x in pts], float)
        if len(pts) >= 8:
            H, inl = cv2.findHomography(px, xy, cv2.RANSAC, 0.008)
            if H is not None and int(inl.sum()) >= 5:
                k = inl.ravel() > 0
                H2, rms = G.fit_homography(px[k], xy[k])
                if H2 is not None and rms < 0.006:
                    return H2, rms, f"homography_ransac_{int(k.sum())}of{len(k)}", int(k.sum())
        if len(pts) >= 7:
            H, rms = G.fit_homography(px, xy)
            if H is not None and rms < 0.004:
                return H, rms, f"homography_ls_{len(pts)}", len(pts)
        A, inl = cv2.estimateAffine2D(px.astype(np.float32), xy.astype(np.float32), method=cv2.RANSAC,
                                       ransacReprojThreshold=0.010)
        if A is not None and inl is not None and int(inl.sum()) >= 4:
            H = np.vstack([A, [0, 0, 1]])
            k = inl.ravel() > 0
            err = G.map_points(H, px[k]) - xy[k]
            rms = float(np.sqrt((err ** 2).sum(1).mean()))
            if rms <= 0.008:
                return H, rms, f"affine_ransac_{int(k.sum())}of{len(k)}", int(k.sum())
        A_ = np.c_[px, np.ones(len(px))]
        sol, *_ = np.linalg.lstsq(A_, xy, rcond=None)
        Hc = np.vstack([sol.T, [0, 0, 1]])
        rms = float(np.sqrt(((A_ @ sol - xy) ** 2).sum(1).mean()))
        if len(pts) >= 4 and rms is not None and rms <= self.coarse_rms_max:
            return Hc, rms, f"affine_ls_coarse_{len(pts)}", len(pts)
        return None

    def prescreen_px(self, s, xy):
        pts = self.calib[s]
        if len(pts) < 2 or getattr(self, "keep_raw", None) is None:
            return None
        px = np.array([p for p, _ in pts], float)
        q = np.array([x for _, x in pts], float)
        if len(pts) >= 3:
            A = np.c_[q, np.ones(len(q))]
            sol, *_ = np.linalg.lstsq(A, px, rcond=None)
            if np.linalg.det(sol[:2, :2]) >= 0:
                self.event("prescreen_disabled_handedness", side=s)
                return None
        z = np.conj(q[:2, 0] + 1j * q[:2, 1])
        w = px[:2, 0] + 1j * px[:2, 1]
        if abs(z[1] - z[0]) < 1e-6:
            return None
        a = (w[1] - w[0]) / (z[1] - z[0])
        r = a * np.conj(xy[0] + 1j * xy[1]) + (w[0] - a * z[0])
        return np.array([r.real, r.imag])

    def extra_seed(self, s, sign):
        """A grid spot (4 cm pitch, inward 8-30 cm and forward 0-30 cm of home: the region where the arms
        actually reached calibration spots, forward >= 8 cm so the map is not built from one line) whose
        predicted head pixel has a clear EXTRA_SEED_CLEAR neighbourhood; spread from tried spots counts up
        to 8 cm, nearer spots mildly preferred. None if none."""
        if not hasattr(self, "_extra_tried"):
            self._extra_tried = []
        h = self.home[s]
        used = [np.asarray(x, float) for _, x in self.calib[s]] + list(self._extra_tried)
        best, best_d = None, -1e9
        for a in np.arange(0.08, 0.301, 0.04):
            for b in np.arange(0.08, 0.301, 0.04):
                xy = np.array([h[0] + sign * a, h[1] + b])
                pred = self.prescreen_px(s, xy)
                if pred is None:
                    return None
                u, v = int(round(pred[0])), int(round(pred[1]))
                r = EXTRA_SEED_CLEAR
                if not (r <= u < 640 - r and r <= v < 480 - r):
                    continue
                if self.keep_raw[v - r:v + r + 1, u - r:u + r + 1].any():
                    continue
                d = min(float(np.linalg.norm(xy - x)) for x in used) if used else 1.0
                if d < 0.035:
                    continue
                score = min(d, 0.08) - 0.05 * b
                if score > best_d:
                    best, best_d = xy, score
        return best

    def exact_affine3(self, s, min_area_px=1500.0):
        pts = self.calib[s]
        if len(pts) != 3:
            return None
        px = np.array([p for p, _ in pts], float)
        xy = np.array([x for _, x in pts], float)
        area = 0.5 * abs(np.cross(px[1] - px[0], px[2] - px[0]))
        if area < min_area_px:
            self.event("exact_affine3_refused", side=s, area_px=round(float(area), 1))
            return None
        A_ = np.c_[px, np.ones(3)]
        sol = np.linalg.solve(A_, xy)
        return np.vstack([sol.T, [0, 0, 1]]), 0.0, "affine_exact_3", 3

    def rig_check(self, s, xy):
        zc = self.z_contact[s]
        q = self.qdown[s]
        low = np.array([xy[0], xy[1], zc + CAL_DZ, *q])
        yield from self.move(s, low, max_step=DESCEND_STEP, tol=0.003, max_actions=10, settle=True)
        ref = np.asarray(RIG_CHECK_PX[s], float)
        tip = yield from self.capture_tip(s, expect_px=ref, gate_px=45.0)
        actual = self.pose(s).copy()
        up = np.array([actual[0], actual[1], zc + HOVER_DZ, *q])
        yield from self.move(s, up, max_step=DESCEND_STEP * 2, tol=0.01, max_actions=4)
        dev = None if tip is None else float(np.linalg.norm(np.asarray(tip["tip"], float) - ref))
        ok = (dev is not None and dev <= RIG_CHECK_TOL_PX and abs(zc - RIG_Z_CONTACT) <= RIG_Z_TOL
              and float(np.linalg.norm(actual[:2] - np.asarray(xy, float))) < 0.004)
        self.event("rig_check", side=s, ok=bool(ok), centroid=None if tip is None else np.round(tip["tip"], 1),
                   ref=np.round(ref, 1), dev_px=None if dev is None else round(dev, 1), z=round(float(zc), 4),
                   xy=np.round(actual[:2], 4))
        return ok

    def calibrate_arm(self, s, target_px):
        self.phase("calibrate", side=s)
        self.grip[s] = 0.0
        sign = 1.0 if s == "left" else -1.0
        h = self.home[s]
        seeds = [np.array([h[0] + sign * a, h[1] + b]) for a, b in SEED_POINTS]
        probed = False
        if s not in self.z_contact:
            above = np.array([seeds[0][0], seeds[0][1], h[2] + VIEW_UP, *self.qdown[s]])
            yield from self.move(s, above, tol=0.008, max_actions=14)
            zc = yield from self.probe_contact(s, seeds[0])
            if zc is None:
                return False
            self.z_contact[s] = zc
            probed = True
        if RIG_PRIOR and probed and float(np.linalg.norm(np.asarray(h[:3], float) - SEED_PRIOR_HOME[s])) < 0.005:
            ok_rig = yield from self.rig_check(s, seeds[0])
            if ok_rig:
                self.rig_on = True
                self.H[s] = np.asarray(RIG_PRIOR_H[(s, "piece")], float)
                self.note(f"calib_{s}", {"n": 0, "rms": None, "fit": "rig_prior", "z_contact": self.z_contact[s]})
                self.event("calibrated", side=s, n=0, rms=0.0, fit="rig_prior", left=self.left_budget())
                self.phase("servo", side=s)
                return True
        good = 0
        use_prior = SEED_PRIOR and float(np.linalg.norm(np.asarray(h[:3], float) - SEED_PRIOR_HOME[s])) < 0.005
        if SEED_PRIOR and not use_prior:
            self.event("seed_prior_off", side=s, home=np.round(h[:3], 4))
        for i, xy in enumerate(seeds):
            if self.left_budget() < 175 or good >= N_CALIB:
                break
            if use_prior:
                hp = SEED_HOVER_PX[s][i]
                if hp is None:
                    self.event("seed_prior_skip", side=s, seed=i, why="unreached")
                    continue
                u, v = int(round(hp[0])), int(round(hp[1]))
                r = SEED_PRIOR_R
                if self.keep_raw[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].any():
                    self.event("seed_prior_skip", side=s, seed=i, why="busy", px=hp)
                    continue
                ok = yield from self.calib_point(s, xy)
                good += int(bool(ok))
                continue
            pred = self.prescreen_px(s, xy)
            if pred is not None:
                u, v = int(round(pred[0])), int(round(pred[1]))
                r = PRESCREEN_R
                if self.keep_raw[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].any():
                    self.event("seed_prescreen_skip", side=s, xy=np.round(xy, 4), px=np.round(pred, 1))
                    continue
            ok = yield from self.calib_point(s, xy)
            good += int(bool(ok))
        tried = 0
        while good < N_CALIB and tried < EXTRA_SEED_TRIES and self.left_budget() >= 175:
            xy = self.extra_seed(s, sign)
            if xy is None:
                self.event("extra_seed_none", side=s)
                break
            tried += 1
            self._extra_tried.append(xy)
            self.event("extra_seed", side=s, xy=np.round(xy, 4))
            ok = yield from self.calib_point(s, xy)
            good += int(bool(ok))
        if s not in self.H:
            self.H.pop(s, None)
        for tpx in (target_px if self.use_ring else []):
            n_here = 0
            for _ in range(2):
                if s not in self.H or self.left_budget() < 125:
                    break
                p = self.ring_spot(s, np.asarray(tpx, float))
                if p is None:
                    self.event("ring_no_clear_spot", side=s, target=np.round(tpx, 1))
                    break
                xy = G.map_points(self.H[s], [p])[0]
                ok = yield from self.calib_point(s, xy)
                n_here += int(bool(ok))
            self.event("target_points", side=s, target=np.round(tpx, 1), n=n_here)
        f = self.robust_fit(s)
        if f is None:
            f = self.exact_affine3(s)
        if f is None:
            self.event("calibration_failed", side=s, n=len(self.calib[s]))
            return False
        self.H[s] = f[0]
        self.note(f"calib_{s}", {"n": len(self.calib[s]), "rms": f[1], "fit": f[2], "z_contact": self.z_contact[s]})
        self.event("calibrated", side=s, n=len(self.calib[s]), rms=f[1], fit=f[2], left=self.left_budget())
        self.phase("servo", side=s)
        return True


    def perceive(self):
        img, dep = self.obs["img"], self.obs["depth"]
        if img is None or dep is None:
            self.event("no_rgbd")
            return None
        res, info = S.parse(img, dep)
        self.event("parse3", **{k: v for k, v in info.items() if k != "mats"})
        if res is None:
            return None
        row_lab, loose_lab, diag = S.read_all_digits(img, res)
        slots = []
        for k, sl in enumerate(res["slots"]):
            p = sl["piece"]
            if p is None:
                slots.append(None)
            elif p["kind"] == "digit":
                lab, mg = row_lab.get(k, (None, 0.0))
                p["label"], p["conf"] = lab, mg
                slots.append(p)
            else:
                sc, f = S.classify_op(p)
                p["label"] = max(sc, key=sc.get)
                p["conf"] = sc[p["label"]]
                slots.append(p)
        for q, lab, mg in loose_lab:
            q["label"], q["conf"] = lab, mg
        for q in res["loose"]:
            if q["kind"] == "op":
                sc, f = S.classify_op(q)
                q["label"] = max(sc, key=sc.get)
                q["conf"] = sc[q["label"]]
        self.event("read3", row=[None if p is None else (p["kind"], p.get("label"), round(float(p.get("conf", 0)), 3)) for p in slots],
                   loose=[(q["kind"], q.get("label"), np.round(q["c"], 1), round(float(q.get("conf", 0)), 3)) for q in res["loose"]],
                   digit_diag=diag)
        res["read"] = slots
        res["digit_alts"] = diag
        return res

    def solve(self, res):
        slots = res["read"]
        empties = [k for k, p in enumerate(slots) if p is None]
        if len(empties) != 1:
            self.event("empty_slots", empties=empties)
            return None
        miss = empties[0]
        labels = [None if p is None else p.get("label") for p in slots]
        n = len(slots)
        if miss == 3 or labels[3] != "equal":
            self.event("row_roles_unexpected", labels=labels, miss=miss)
        vals = {}
        for k in range(n):
            if k == miss or k == 3:
                continue
            lab = labels[k]
            if k == 1:
                vals[k] = lab if lab in S.OPS else None
            else:
                vals[k] = int(lab) if lab is not None and lab.isdigit() else None
        sols = S_solve(vals, miss, n)
        self.event("solve3", miss=miss, n=n, vals={str(k): v for k, v in vals.items()}, sols=sols)
        if not sols:
            sols, vals = self.solve_alternatives(res, vals, miss)
            if not sols:
                return None
        want = [str(v) if miss != 1 else v for v in sols]
        cands = [q for q in res["loose"] if q.get("label") in want]
        if not cands:
            self.event("no_piece_for_solution", want=want)
            return None
        best_conf = max(q.get("conf", 0) for q in cands)
        mat_c = np.asarray(res["slots"][miss]["mat"]["c"], float)
        piece = min([q for q in cands if q.get("conf", 0) >= best_conf - 0.1],
                    key=lambda q: float(np.linalg.norm(np.asarray(q["c"], float) - mat_c)))
        return {"miss": miss, "value": piece["label"], "piece": piece, "mat": res["slots"][miss]["mat"]}

    @staticmethod
    def choose_arm(piece_px, mat_px, W):
        """Arm for a pick at piece_px and a place at mat_px (head pixels, image width W)."""
        s = "left" if max(piece_px[0], mat_px[0]) < 0.66 * W else "right"
        if mat_px[0] > 0.53 * W and piece_px[0] > 0.45 * W:
            s = "right"
        elif mat_px[0] < 0.47 * W and piece_px[0] < 0.55 * W:
            s = "left"
        elif 0.47 * W <= mat_px[0] <= 0.53 * W:
            s = "right" if piece_px[0] > 0.5 * W else "left"
        return s

    def solve_alternatives(self, res, vals, miss, max_loss=0.05):
        alts = res.get("digit_alts") or {}
        n = len(res["read"])
        options = []
        for k in [j for j in range(n) if j not in (1, 3)]:
            if k == miss or k not in vals:
                continue
            tpl = (alts.get(k) or alts.get(str(k)) or {}).get("tpl") or []
            top = tpl[0][1] if tpl else 0.0
            options.append((k, [(int(d), top - sc) for d, sc in tpl if str(d).isdigit() and top - sc <= max_loss]))
        best = None
        for combo in itertools.product(*[o[1] for o in options]):
            v = dict(vals)
            loss = 0.0
            for (k, _), (d, dl) in zip(options, combo):
                v[k] = d
                loss += dl
            if all(v[k] == vals.get(k) for k, _ in options):
                continue
            sols = S_solve(v, miss, n)
            want = [str(x) if miss != 1 else x for x in sols]
            if sols and any(q.get("label") in want for q in res["loose"]) and (best is None or loss < best[0]):
                best = (loss, sols, v)
        self.event("solve3_alt", miss=miss, found=best is not None,
                   vals=None if best is None else {str(k): x for k, x in best[2].items()},
                   loss=None if best is None else round(best[0], 3), sols=None if best is None else best[1])
        return (best[1], best[2]) if best is not None else ([], vals)

    def base_px(self, p, res):
        """Pixel of the piece's footprint centre on the table (top-face centroid minus parallax)."""
        sm = res["s_map"]
        m = p["full"]
        top = float(np.percentile(np.nan_to_num(sm[m], nan=0.0), 80))
        hi = m & (np.nan_to_num(sm, nan=0.0) > 0.7 * top)
        if hi.sum() < 5:
            hi = m
        ys, xs = np.nonzero(hi)
        c = np.array([xs.mean(), ys.mean()])
        ys2, xs2 = np.nonzero(m)
        c_full = np.array([xs2.mean(), ys2.mean()])
        return c, c_full, top


    def _run(self):
        ok = yield from self.start_view()
        if not ok:
            yield from self._abort("no_reachable_pitch")
            return
        yield self._action({})
        self.save_img("view_rgb", self.obs["img"])
        self.save_npz("view_depth", depth=self.obs["depth"].astype(np.float32) if self.obs["depth"] is not None else np.zeros(1))
        self.phase("perceive")
        res = self.perceive()
        if res is None:
            yield from self._abort("parse_failed")
            return
        self._overlay3(res, "parse3")
        plan = self.solve(res)
        if plan is None:
            yield from self._abort("no_plan")
            return
        piece, mat = plan["piece"], plan["mat"]
        p_top, p_full, p_s = self.base_px(piece, res)
        m_c = mat["c"]
        mid_u = 0.5 * (p_full[0] + m_c[0])
        s = self.choose_arm(p_full, m_c, self.obs["img"].shape[1])
        self.event("plan3", miss=plan["miss"], value=plan["value"], arm=s, mid_u=round(float(mid_u), 1), piece_px=np.round(p_full, 1),
                   piece_top_px=np.round(p_top, 1), piece_s=round(p_s, 4), mat_px=np.round(m_c, 1))
        keep = np.zeros(self.obs["img"].shape[:2], np.uint8)
        for sl in res["slots"]:
            keep |= sl["mat"]["full"].astype(np.uint8)
        for q in res["loose"]:
            keep |= q["full"].astype(np.uint8)
        self.keep_raw = keep > 0
        self.row_mat_px = [np.asarray(sl["mat"]["c"], float) for sl in res["slots"]]
        self.keepout = cv2.dilate(keep, np.ones((15, 15), np.uint8)) > 0
        other = "right" if s == "left" else "left"
        self.hold[other] = self.view_goals()[other]
        self.reserve = HOME_RESERVE
        s = self.reach_arm(s, piece, p_full)
        other = "right" if s == "left" else "left"
        self.hold[other] = self.view_goals()[other]
        relay = self.needs_relay(s, m_c, self.obs["img"].shape[1])
        if relay:
            self.event("relay_plan", pick_arm=s, place_arm=other)
        ok = yield from self.calibrate_arm(s, [] if relay else [p_full, m_c])
        if not ok:
            yield from self._abort("calibration_failed")
            return
        spot = self.relay_spot(s) if relay else None
        if relay and spot is None:
            self.event("relay_no_spot")
            relay = False
        if relay:
            done = yield from self.relay_episode(s, other, piece, p_full, p_s, m_c, spot)
            if not done:
                return
            s = other
            mat_xy = None
        else:
            mat_xy = yield from self.servo_over(s, m_c, "mat")
        if relay:
            place_xy = self.relay_place_xy
        else:
            piece_xy = yield from self.servo_over(s, p_full, "piece", dz=PIECE_SERVO_DZ)
            piece_xy = self.digit_prior(s, piece_xy, piece)
            self.event("servo_result", mat_xy=None if mat_xy is None else np.round(mat_xy, 4),
                       piece_xy=None if piece_xy is None else np.round(piece_xy, 4))
            if piece_xy is None:
                yield from self._abort("servo_piece_failed")
                return
            self.servo_xy = {"mat": mat_xy, "piece": piece_xy}
            held = yield from self.pick3(s, piece, p_full, p_s)
            if not held and self.left_budget() >= HOME_RESERVE + PICK_RETRY_BUDGET:
                self.event("pick_retry", side=s, left=self.left_budget())
                self.servo_xy["piece"] = self.pose(s)[:2].copy()
                held = yield from self.pick3(s, piece, p_full, p_s)
            if not held:
                yield from self._abort("pick_failed")
                return
            place_xy = yield from self.place3(s, m_c, piece)
        for k in range(MAX_REPLACE + 1):
            yield from self.move_both(self.view_goals(), tol=0.015, max_actions=10, settle=True)
            yield self._action({})
            self.save_img(f"after_place{k}", self.obs["img"])
            self.save_npz(f"after_place{k}_depth", depth=self.obs["depth"].astype(np.float32))
            lost = self._lost_in_hand
            if lost is not None and k < MAX_REPLACE and self.left_budget() >= HOME_RESERVE + RECOVER_BUDGET:
                self._lost_in_hand = None
                ok_r, new_place = yield from self.recover_dropped(s, piece, m_c, lost)
                if not ok_r:
                    break
                place_xy = new_place
                continue
            found, info2 = self.find_placed(m_c, piece)
            if found is None:
                self.event("place_check", k=k, found=False, info={kk: vv for kk, vv in info2.items() if kk != "mats"})
                break
            d_px = np.asarray(found["c"], float)
            e_px = d_px - np.asarray(m_c, float)
            response = self.servo_responses.get("mat")
            J = np.linalg.pinv(response) if response is not None else self.local_jacobian(self.H[s], m_c)
            e_w = J @ e_px
            on_mat = bool(found.get("on_mat"))
            self.event("place_check", k=k, found=True, piece_px=np.round(d_px, 1), mat_px=np.round(m_c, 1),
                       err_px=np.round(e_px, 1), err_xy_mm=np.round(e_w * 1e3, 1), on_mat=on_mat,
                       place_xy=np.round(place_xy, 4))
            tol = self.place_tolerance(mat, J)
            if k == 0:
                self.event("place_tolerance", tol_mm=round(tol * 1e3, 1))
            if np.linalg.norm(e_w) < tol or k == MAX_REPLACE:
                break
            accept_m = OP_ACCEPT_M if piece.get("kind") == "op" else REPLACE_ACCEPT_M
            if on_mat and np.linalg.norm(e_w) <= accept_m:
                self.event("place_accepted", k=k, err_mm=round(float(np.linalg.norm(e_w)) * 1e3, 1))
                break
            if piece.get("kind") != "op":
                self.event("replace_skipped_digit", k=k, err_mm=round(float(np.linalg.norm(e_w)) * 1e3, 1), on_mat=on_mat)
                break
            if self.left_budget() < HOME_RESERVE + REPLACE_COST:
                self.event("replace_skipped_budget", left=self.left_budget())
                break
            grasp_xy = place_xy.copy()
            new_place = place_xy - e_w
            self.event("replace", k=k, grasp_xy=np.round(grasp_xy, 4), place_xy=np.round(new_place, 4))
            self.servo_xy = {"piece": grasp_xy, "mat": new_place}
            held = yield from self.pick3(s, piece, d_px, p_s)
            if not held:
                self.event("replace_pick_failed", k=k)
                break
            place_xy = yield from self.place3(s, m_c, piece)
        yield from self.go_home_all()
        self.save_img("home", self.obs["img"])

    def reach_arm(self, s, piece, p_full):
        if not RIG_PRIOR:
            return s
        o = "right" if s == "left" else "left"
        d = {}
        for a in (s, o):
            xy = G.map_points(np.asarray(RIG_PRIOR_H[(a, "piece")], float), [np.asarray(p_full, float)])[0]
            if piece.get("kind") == "digit":
                xy = xy + np.asarray(DIGIT_HOVER_OFFSET[a], float)
            d[a] = float(np.linalg.norm(xy - np.asarray(SEED_PRIOR_HOME[a][:2], float)))
        if d[s] > REACH_HOVER_M and d[o] <= REACH_OTHER_M:
            self.event("reach_arm", from_arm=s, to_arm=o, dist={a: round(v, 3) for a, v in d.items()})
            return o
        return s

    @staticmethod
    def needs_relay(s, mat_px, W):
        return (s == "right" and mat_px[0] < 0.47 * W) or (s == "left" and mat_px[0] > 0.53 * W)

    def handoff_map(self, s):
        """C37: pixel <-> TCP xy of a piece lying on the table (hand-off coordinates)."""
        if getattr(self, "rig_on", False):
            o = np.asarray(DIGIT_HOVER_OFFSET[s], float)
            return np.array([[1, 0, o[0]], [0, 1, o[1]], [0, 0, 1.]]) @ np.asarray(RIG_PRIOR_H[(s, "piece")], float)
        return self.H[s]

    def relay_spot(self, s):
        H = self.handoff_map(s)

        def clear(x, y):
            px = G.map_points(np.linalg.inv(H), [np.array([x, y])])[0]
            u, v = int(round(px[0])), int(round(px[1]))
            r = RELAY_CLEAR_PX
            if not (r <= u < 640 - r and r <= v < 480 - r):
                return False
            return not self.keep_raw[v - r:v + r + 1, u - r:u + r + 1].any()
        best, best_d = None, 1e9
        for x in np.arange(0.04, 0.1201, 0.02):
            for y in np.arange(-0.24, -0.1699, 0.01):
                if x > HANDOFF_LEFT_X_MAX + 1e-9 and y > HANDOFF_LEFT_Y_MIN:
                    continue
                if not clear(x, y):
                    continue
                d = float(np.hypot(x - 0.08, y + 0.21))
                if d < best_d:
                    best, best_d = np.array([x, y]), d
        if best is None:
            (x0, x1, dx), (y0, y1, dy), (px_, py_) = HANDOFF_STRIP
            for x in np.arange(x0, x1, dx):
                for y in np.arange(y0, y1, dy):
                    if not clear(x, y):
                        continue
                    d = float(np.hypot(x - px_, y - py_))
                    if d < best_d:
                        best, best_d = np.array([x, y]), d
            if best is not None:
                self.event("relay_spot_strip", side=s, spot=np.round(best, 3))
        return best

    def relay_episode(self, a, b, piece, p_full, p_s, m_c, spot):
        """Arm a picks the piece and sets it down at a clear hand-off spot; arm b picks it up and places it.

        Arm b uses arm a's pixel->table map only as a starting point; its own offset (formal records show
        ~38 mm between the arms) is measured online by the wrist-camera alignment at the hand-off and by the
        head-image held-piece correction over the mat. Returns False if the episode was aborted."""
        piece_xy = yield from self.servo_over(a, p_full, "piece", dz=PIECE_SERVO_DZ)
        piece_xy = self.digit_prior(a, piece_xy, piece)
        self.event("servo_result", mat_xy=None, piece_xy=None if piece_xy is None else np.round(piece_xy, 4))
        if piece_xy is None:
            yield from self._abort("servo_piece_failed")
            return False
        self.servo_xy = {"mat": None, "piece": piece_xy}
        held = yield from self.pick3(a, piece, p_full, p_s)
        if not held:
            yield from self._abort("pick_failed")
            return False
        self.phase("relay", side=a)
        zc = self.z_contact[a]
        q = self.qcarry
        st = yield from self.move(a, np.array([*spot, zc + HOVER_DZ, *q]), max_step=CARRY_STEP, tol=0.005,
                                  rot_tol=3.0, max_actions=30, settle=True)
        spot_px = G.map_points(np.linalg.inv(self.handoff_map(a)), [spot])[0]
        self._last_held_px = None
        xy = spot
        if st == "reached" and piece.get("colour") in WD.DIGIT_HUES:
            xy = yield from self.held_correct_clear(a, spot_px, piece, zc, q)
        st2 = yield from self.move(a, np.array([*xy, zc + 0.012, *q]), max_step=DESCEND_STEP * 0.75, tol=0.003,
                                   rot_tol=3.0, max_actions=12, settle=True)
        self.event("relay_low", side=a, status=st2, grip=round(float(self.obs["grip"][a]), 3))
        if st2 == "reached":
            yield from self.align_held_operator(a, spot_px, piece)
        self.grip[a] = 1.0
        yield from self.wait(3)
        drop_xy = self.pose(a)[:2].copy()
        self.event("relay_drop", side=a, xy=np.round(drop_xy, 4), status=[st, st2])
        relay_px = self._last_held_px
        if relay_px is None:
            relay_px = G.map_points(np.linalg.inv(self.handoff_map(a)), [drop_xy])[0]
        self.event("relay_seen", source="held" if self._last_held_px is not None else "map", px=np.round(relay_px, 1))
        self.z_contact[b] = self.z_contact[a]
        self.H[b] = self.H[a].copy()
        b_xy = G.map_points(self.H[b], [relay_px])[0]
        b_mat = None
        if getattr(self, "rig_on", False):
            self.H[b] = np.asarray(RIG_PRIOR_H[(b, "piece")], float)
            b_xy = self.digit_prior(b, G.map_points(self.H[b], [relay_px])[0], piece)
        b_map = b_xy.copy()
        b_xy = drop_xy.copy()
        self.event("relay_start", side=b, drop_xy=np.round(drop_xy, 4), map_xy=np.round(b_map, 4),
                   gap_mm=round(float(np.linalg.norm(b_map - drop_xy)) * 1e3, 1))
        if getattr(self, "rig_on", False):
            box = RIG_PRIOR_BOX[(b, "mat")]
            if box[0] <= m_c[0] <= box[1] and box[2] <= m_c[1] <= box[3]:
                b_mat = G.map_points(np.asarray(RIG_PRIOR_H[(b, "mat")], float), [m_c])[0]
            self.event("relay_rig_prior", side=b, start_xy=np.round(b_xy, 4), mat_xy=None if b_mat is None else np.round(b_mat, 4))
        self.hold[a] = self.view_goals()[a]
        goals = {a: self.view_goals()[a], b: np.array([*b_xy, zc + HOVER_DZ, *self.qdown[b]])}
        yield from self.move_both(goals, tol=0.01, max_actions=12, settle=True)
        self.servo_xy = {"mat": None, "piece": b_xy.copy()}
        held = yield from self.pick3(b, piece, relay_px, p_s)
        if not held:
            yield from self._abort("relay_pick_failed")
            return False
        off = self.servo_xy["piece"] - b_map
        self.H[b] = np.array([[1, 0, off[0]], [0, 1, off[1]], [0, 0, 1.]]) @ self.H[b]
        self.event("relay_offset", side=b, offset_mm=np.round(off * 1e3, 1))
        if b_mat is not None:
            self.servo_xy["mat"] = b_mat
        self.relay_place_xy = yield from self.place3(b, m_c, piece)
        return True

    def digit_prior(self, s, xy, piece):
        if not DIGIT_HOVER_PRIOR or xy is None or piece.get("kind") != "digit":
            return xy
        out = np.asarray(xy, float) + np.asarray(DIGIT_HOVER_OFFSET[s], float)
        self.event("digit_hover_prior", side=s, xy=np.round(out, 4))
        return out

    @staticmethod
    def place_tolerance(mat, J):
        """Per-episode placement tolerance (m) from the measured target pad and measurement noise.

        mat: parsed target mat (``full`` head-image mask). J: 2x2 head-pixel -> table-metre map at the pad
        (pinv of this episode's measured pad-site response)."""
        ys, xs = np.nonzero(mat["full"])
        if len(xs) < 20:
            return 0.0
        hu = 0.5 * float(xs.max() - xs.min() + 1)
        hv = 0.5 * float(ys.max() - ys.min() + 1)
        sv = np.linalg.svd(J, compute_uv=False)
        radius = min(hu, hv) * float(sv[-1])
        sigma = PLACE_SIGMA_PX * float(sv[0])
        return max(PLACE_PAD_FRAC * radius - PLACE_NOISE_K * sigma, PLACE_NOISE_K * sigma)

    def find_placed(self, m_c, piece):
        """The moved piece near the target mat in the current head frame: piece dict (with 'c', 'on_mat') or None."""
        try:
            res, info = S.parse(self.obs["img"], self.obs["depth"])
        except Exception as exc:
            return None, {"why": f"parse_error {exc}"[:200]}
        if res is None:
            return None, info
        want_op = piece.get("kind") == "op"
        best = None
        cands = [(sl["piece"], True) for sl in res["slots"] if sl["piece"] is not None] + [(q, False) for q in res["loose"]]
        for q, on in cands:
            if (q["kind"] == "op") != want_op:
                continue
            dist = float(np.linalg.norm(np.asarray(q["c"], float) - np.asarray(m_c, float)))
            if dist > 70.0:
                continue
            if want_op:
                sc, _ = S.classify_op(q)
                if max(sc, key=sc.get) != piece.get("label"):
                    continue
            if best is None or dist < best[0]:
                best = (dist, q, on)
        if best is None:
            return None, info
        q = dict(best[1])
        q["on_mat"] = best[2]
        return q, info

    def wrist_align_operator(self, s, label, q):
        """Measure lateral alignment and learn its response to a short real move.

        The wrist camera and gripper move together. A static target's image
        displacement supplies the scale and sign; no camera calibration or
        successful-scene coordinates are used.
        """
        axis = G.finger_axis_xy(q)
        previous, last, response = None, None, None
        start = self.pose(s)[:2].copy()
        best_xy, best_error = start.copy(), float("inf")
        for it in range(4):
            cam = self.obs["cams"].get(f"cam_{s}_wrist", {})
            measurement = WD.measure_operator_split(cam.get("img"), label, previous)
            if measurement is None:
                measurement = W.measure_operator(cam.get("img"), label, previous)
            if measurement is None:
                self.event("wrist_alignment_unavailable", side=s, it=it)
                return None if last is not None else start
            previous = measurement["centre"]
            actual = self.pose(s)[:2].copy()
            error = measurement["error"]
            self.event("wrist_alignment", side=s, it=it, error_px=round(error, 2),
                       target_px=np.round(previous, 1), fingers_px=np.round(measurement["finger_centre"], 1),
                       gap_px=round(measurement["gap_px"], 1), xy=np.round(actual, 4))
            if abs(error) < best_error:
                best_xy, best_error = actual.copy(), abs(error)
            tolerance = max(5.0, 0.05 * measurement["gap_px"])
            if abs(error) <= tolerance:
                return actual
            if it == 3 or self.left_budget() < HOME_RESERVE + 55:
                break
            if last is not None:
                motion = float(np.dot(actual - last[0], axis))
                if abs(motion) > 0.002:
                    estimate = (error - last[1]) / motion
                    if 200.0 < abs(estimate) < 20000.0:
                        response = estimate
                        self.event("wrist_response", side=s, px_per_m=round(response, 1),
                                   actual_motion=round(motion, 4))
            delta = 0.006 if response is None else float(np.clip(-0.85 * error / response, -0.025, 0.025))
            xy = actual + axis * delta
            if np.linalg.norm(xy - start) > 0.06:
                break
            last = (actual.copy(), error)
            cur = self.pose(s)
            goal = np.array([*xy, cur[2], *q])
            status = yield from self.move(s, goal, tol=0.002, max_actions=5, settle=True)
            if status != "reached":
                self.event("wrist_move_status", side=s, status=status)
                if status == "budget":
                    break
        self.event("wrist_alignment_not_converged", side=s, best_error_px=round(best_error, 2))
        return None

    def hover_backoff(self, s, xy, zc, q):
        """Retreat in xy toward this arm's home until the hover height is actually reached."""
        d = np.asarray(self.home[s][:2], float) - np.asarray(xy, float)
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return None
        u = d / n
        for k in range(1, HOVER_BACKOFF_STEPS + 1):
            cand = np.asarray(xy, float) + u * HOVER_BACKOFF * k
            goal = np.array([cand[0], cand[1], zc + HOVER_DZ, *q])
            st = yield from self.move(s, goal, tol=0.005, rot_tol=4.0, max_actions=10, settle=True)
            self.event("pick_hover_backoff", side=s, k=k, status=st, xy=np.round(cand, 4),
                       z=round(float(self.pose(s)[2]), 4))
            if st == "reached":
                return cand
            if st == "budget":
                break
        return None

    def wrist_align_digit(self, s, colour, q, probe=0.006, narrow=False, row=DIGIT_ALIGNED_ROW, stroke=False, row_lo=None):
        """2-D wrist alignment of a coloured digit; ``row``: target row of its centre (digit_row, C25); ``stroke``: apply the
        NARROW_ROW_MAX upper bound (C27) to a stroke digit that is not narrow; ``row_lo``: lowest accepted row error (C49, '7')."""
        def measure(img, previous):
            return WD.measure_digit(img, colour, previous, target_row=row)

        def ok(err, m):
            if narrow and err[1] < NARROW_ROW_MIN:
                return False
            if (narrow or stroke) and err[1] > NARROW_ROW_MAX:
                return False
            if row_lo is not None and err[1] < row_lo:
                return False
            return float(np.linalg.norm(err)) <= max(6.0, 0.04 * m["gap_px"])
        best = yield from self.wrist_align_2d(s, q, measure, ok, "wrist_digit", probe=probe,
                                              iters=DIGIT_ALIGN_ITERS, max_travel=DIGIT_ALIGN_TRAVEL,
                                              prior_J=WRIST_RESPONSE_PRIOR[s])
        return best

    def wrist_align_operator_2d(self, s, label, q, probe=0.006):
        """2-D alignment of an operator disc."""
        def measure(img, previous):
            m = WD.measure_operator_split(img, label, previous)
            if m is None:
                m = W.measure_operator(img, label, previous)
            if m is None:
                return None
            m = dict(m)
            m["grasp_px"] = np.asarray(m["centre"], float)
            m["error"] = np.array([m["centre"][0] - m["finger_centre"][0], m["centre"][1] - OP_ALIGNED_ROW])
            return m

        def ok(err, m):
            return abs(err[0]) <= max(5.0, 0.05 * m["gap_px"]) and OP_ROW_LO <= m["centre"][1] <= OP_ROW_HI
        best = yield from self.wrist_align_2d(s, q, measure, ok, "wrist_op2d", probe=probe, blind_if_unseen=True)
        return best

    def wrist_align_2d(self, s, q, measure_fn, ok_fn, tag, probe=0.006, blind_if_unseen=False,
                       iters=7, max_travel=0.07, prior_J=None):
        """2-D wrist alignment with a response measured from this episode's own probe moves, or, when prior_J
        is given, starting from that response and refining it (Broyden) from this episode's real moves."""
        a1 = G.finger_axis_xy(q)
        basis = np.stack([a1, np.array([-a1[1], a1[0]])], axis=1)
        start = self.pose(s)[:2].copy()
        best_xy, best_err = start.copy(), float("inf")
        J, prev, previous = None, None, None
        if prior_J is not None:
            J = np.asarray(prior_J, float).copy()
        cols = []
        for it in range(iters):
            cam = self.obs["cams"].get(f"cam_{s}_wrist", {})
            m = measure_fn(cam.get("img"), previous)
            actual = self.pose(s)[:2].copy()
            if m is None:
                self.event(tag + "_unavailable", side=s, it=it)
                self._save_wrist(s, f"{tag}_unavailable{it}")
                if blind_if_unseen and it == 0:
                    return actual
                break
            previous = m["centre"]
            err = m["error"]
            en = float(np.linalg.norm(err))
            self.event(tag + "_alignment", side=s, it=it, error_px=np.round(err, 1),
                       grasp_px=np.round(m["grasp_px"], 1),
                       fingers_px=np.round(m["finger_centre"], 1), gap_px=round(m["gap_px"], 1), xy=np.round(actual, 4))
            if en < best_err:
                best_xy, best_err = actual.copy(), en
            if ok_fn(err, m):
                return actual
            if self.left_budget() < HOME_RESERVE + 60:
                break
            local = basis.T @ (actual - start)
            if prev is not None:
                dl, de = local - prev[0], err - prev[1]
                if J is None and len(cols) < 2:
                    k = len(cols)
                    if abs(dl[k]) > 0.002:
                        cols.append(de / dl[k])
                    if len(cols) == 2:
                        cand = np.stack(cols, axis=1)
                        if abs(np.linalg.det(cand)) > 1e5:
                            J = cand
                            self.event(tag + "_response", side=s, px_per_m=np.round(J, 1))
                        else:
                            self.event(tag + "_response_singular", side=s, px_per_m=np.round(cand, 1))
                            break
                elif J is not None and float(dl @ dl) > 1e-6:
                    J = J + np.outer(de - J @ dl, dl) / float(dl @ dl)
            if J is None:
                if len(cols) >= 2:
                    break
                step = np.zeros(2)
                step[len(cols)] = probe
            else:
                step = -0.85 * np.linalg.solve(J, err)
                n = float(np.linalg.norm(step))
                if n > 0.025:
                    step *= 0.025 / n
            prev = (local.copy(), err.copy())
            xy = actual + basis @ step
            if np.linalg.norm(xy - start) > max_travel:
                break
            goal = np.array([*xy, self.pose(s)[2], *q])
            st = yield from self.move(s, goal, tol=0.002, max_actions=5, settle=True)
            if st == "budget":
                break
        self.event(tag + "_best", side=s, best_error_px=None if best_err == float("inf") else round(best_err, 1),
                   xy=np.round(best_xy, 4))
        if np.linalg.norm(self.pose(s)[:2] - best_xy) > 0.002:
            goal = np.array([*best_xy, self.pose(s)[2], *q])
            yield from self.move(s, goal, tol=0.002, max_actions=6, settle=True)
        return best_xy

    def glyph_yaw(self, s, piece, qg):
        """C19: on the aligned wrist frame, measure the compact digit's glyph rotation; outside its GLYPH_YAW_BAND, yaw the
        gripper in place so that the rotation becomes the band's target. Returns (orientation, applied yaw in deg)."""
        label = str(piece.get("label"))
        band = GLYPH_YAW_BAND.get(label)
        if band is None or piece.get("kind") != "digit":
            return qg, 0.0
        if self.left_budget() < HOME_RESERVE + GLYPH_YAW_BUDGET:
            self.event("glyph_yaw_skipped_budget", side=s, left=self.left_budget())
            return qg, 0.0
        img = self.obs["cams"].get(f"cam_{s}_wrist", {}).get("img")
        m = WD.measure_digit(img, piece.get("colour"), None, target_row=digit_row(piece))
        if m is None or float(np.max(np.abs(m["error"]))) > GLYPH_YAW_ALIGNED_PX:
            self.event("glyph_yaw_unaligned", side=s, label=label, error_px=None if m is None else np.round(m["error"], 1))
            return qg, 0.0
        r = glyph_theta(img, piece.get("colour"), label, m["centre"])
        if r is None or r[1] < GLYPH_YAW_MIN_IOU:
            self.event("glyph_yaw_unmeasured", side=s, label=label, iou=None if r is None else round(r[1], 3))
            return qg, 0.0
        theta, iou = r
        lo, hi, target = band
        if lo <= theta <= hi:
            self.event("glyph_yaw", side=s, label=label, theta=round(theta, 1), iou=round(iou, 3), yaw=0.0)
            return qg, 0.0
        dyaw = float(np.clip(theta - target, -GLYPH_YAW_MAX, GLYPH_YAW_MAX))
        q2 = G.yaw_about_world_z(qg, dyaw)
        cur = self.pose(s)
        st = yield from self.move(s, np.array([*cur[:3], *q2]), tol=0.005, rot_tol=3.0, max_actions=6, settle=True)
        img2 = self.obs["cams"].get(f"cam_{s}_wrist", {}).get("img")
        m2 = WD.measure_digit(img2, piece.get("colour"), m["centre"], target_row=digit_row(piece))
        r2 = None if m2 is None else glyph_theta(img2, piece.get("colour"), label, m2["centre"])
        self.event("glyph_yaw", side=s, label=label, theta=round(theta, 1), iou=round(iou, 3), yaw=round(dyaw, 1), status=st,
                   theta_after=None if r2 is None else round(r2[0], 1))
        return q2, dyaw

    def stick_yaw(self, s, piece, qg):
        """C40: on the aligned wrist frame, measure the '1' stick's lean from the image vertical and yaw the gripper in place by minus that
        lean (the lean equals the grasp yaw error). Returns (orientation, applied yaw in deg)."""
        if self.left_budget() < HOME_RESERVE + GLYPH_YAW_BUDGET:
            self.event("stick_yaw_skipped_budget", side=s, left=self.left_budget())
            return qg, 0.0
        img = self.obs["cams"].get(f"cam_{s}_wrist", {}).get("img")
        m = WD.measure_digit(img, piece.get("colour"), None, target_row=digit_row(piece))
        if m is None or float(np.max(np.abs(m["error"]))) > GLYPH_YAW_ALIGNED_PX:
            self.event("stick_yaw_unaligned", side=s, error_px=None if m is None else np.round(m["error"], 1))
            return qg, 0.0
        lean = stick_lean(img, piece.get("colour"), m["centre"])
        if lean is None or abs(lean) >= STICK_YAW_MAX + 5.0:
            self.event("stick_yaw_unmeasured", side=s, lean=None if lean is None else round(lean, 1))
            return qg, 0.0
        if abs(lean) < STICK_YAW_MIN:
            self.event("stick_yaw", side=s, lean=round(lean, 1), yaw=0.0)
            return qg, 0.0
        dyaw = float(np.clip(-lean, -STICK_YAW_MAX, STICK_YAW_MAX))
        q2 = G.yaw_about_world_z(qg, dyaw)
        cur = self.pose(s)
        st = yield from self.move(s, np.array([*cur[:3], *q2]), tol=0.005, rot_tol=3.0, max_actions=6, settle=True)
        img2 = self.obs["cams"].get(f"cam_{s}_wrist", {}).get("img")
        m2 = WD.measure_digit(img2, piece.get("colour"), m["centre"], target_row=digit_row(piece))
        lean2 = None if m2 is None else stick_lean(img2, piece.get("colour"), m2["centre"])
        self.event("stick_yaw", side=s, lean=round(lean, 1), yaw=round(dyaw, 1), status=st, lean_after=None if lean2 is None else round(lean2, 1))
        return q2, dyaw

    def seven_stem(self, s, piece, qg, yaw_now):
        """C48: on the aligned wrist frame, register the '7' glyph (theta, + = counter-clockwise); outside SEVEN_STEM_BAND yaw the gripper in
        place so that theta becomes SEVEN_STEM_THETA (a gripper yaw changes the rotation to theta - yaw, C19), keeping the total grasp yaw
        yaw_now + turn within SEVEN_STEM_YAW_MAX. Returns (orientation, applied yaw in deg)."""
        if self.left_budget() < HOME_RESERVE + GLYPH_YAW_BUDGET:
            self.event("seven_stem_skipped_budget", side=s, left=self.left_budget())
            return qg, 0.0
        img = self.obs["cams"].get(f"cam_{s}_wrist", {}).get("img")
        m = WD.measure_digit(img, piece.get("colour"), None, target_row=digit_row(piece))
        if m is None or float(np.max(np.abs(m["error"]))) > GLYPH_YAW_ALIGNED_PX:
            self.event("seven_stem_unaligned", side=s, error_px=None if m is None else np.round(m["error"], 1))
            return qg, 0.0
        r = glyph_theta(img, piece.get("colour"), "7", m["centre"], rot_range=60, step=3)
        if r is None or r[1] < SEVEN_STEM_MIN_IOU:
            self.event("seven_stem_unmeasured", side=s, iou=None if r is None else round(r[1], 3))
            return qg, 0.0
        theta, iou = r
        lo, hi = SEVEN_STEM_BAND
        want = theta - SEVEN_STEM_THETA
        dyaw = float(np.clip(yaw_now + want, -SEVEN_STEM_YAW_MAX, SEVEN_STEM_YAW_MAX) - yaw_now)
        if lo <= theta <= hi or abs(dyaw) < 1.0:
            self.event("seven_stem", side=s, theta=round(theta, 1), iou=round(iou, 3), yaw=0.0, want=round(want, 1))
            return qg, 0.0
        q2, done, st = qg, 0.0, None
        while abs(dyaw - done) > 0.5:
            step = float(np.clip(dyaw - done, -SEVEN_STEM_STEP, SEVEN_STEM_STEP))
            q2 = G.yaw_about_world_z(q2, step)
            done += step
            cur = self.pose(s)
            st = yield from self.move(s, np.array([*cur[:3], *q2]), tol=0.005, rot_tol=3.0, max_actions=6, settle=True)
        img2 = self.obs["cams"].get(f"cam_{s}_wrist", {}).get("img")
        m2 = WD.measure_digit(img2, piece.get("colour"), m["centre"], target_row=digit_row(piece))
        r2 = None if m2 is None else glyph_theta(img2, piece.get("colour"), "7", m2["centre"], rot_range=60, step=3)
        self.event("seven_stem", side=s, theta=round(theta, 1), iou=round(iou, 3), yaw=round(dyaw, 1), want=round(want, 1), status=st,
                   theta_after=None if r2 is None else round(r2[0], 1), iou_after=None if r2 is None else round(r2[1], 3))
        return q2, dyaw

    def pick3(self, s, piece, px, p_s):
        self.phase("pick", side=s)
        H = self.H[s]
        xy = self.servo_xy.get("piece") if getattr(self, "servo_xy", None) else None
        if xy is None:
            xy = G.map_points(H, [px])[0]
        zc = self.z_contact[s]
        q = self.qdown[s]
        ys, xs = np.nonzero(piece["full"])
        yaw_delta = 0.0
        if piece["kind"] == "digit" and len(xs) >= 10 and str(piece.get("label")) in YAW_FOLLOW_DIGITS:
            pts = np.stack([xs, ys], 1).astype(np.float32)
            (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
            minor_img = ang if w < h else ang + 90.0
            minor_tab = G.image_angle_to_table(H, [cx, cy], minor_img)
            f_ang = math.degrees(math.atan2(*G.finger_axis_xy(q)[::-1]))
            yaw_delta = G.wrap180(minor_tab - f_ang)
            if yaw_delta > 90:
                yaw_delta -= 180
            if yaw_delta < -90:
                yaw_delta += 180
        qg = G.yaw_about_world_z(q, yaw_delta)
        self._pick_yaw = yaw_delta
        self._rot_intended = False
        q_unyawed = None
        self.grip[s] = 1.0
        hover = np.array([xy[0], xy[1], zc + HOVER_DZ, *qg])
        st = yield from self.move(s, hover, tol=0.005, rot_tol=4.0, max_actions=22, settle=True)
        self.event("pick_hover", side=s, status=st, xy=np.round(xy, 4), yaw_delta=round(yaw_delta, 1))
        if piece["kind"] == "op" and st in ("stalled", "timeout"):
            backed = yield from self.hover_backoff(s, xy, zc, qg)
            if backed is not None:
                xy = backed
        self._save_wrist(s, "pick_hover")
        if piece["kind"] == "op":
            aligned = yield from self.wrist_align_operator_2d(s, piece.get("label"), qg)
            self._save_wrist(s, "pick_aligned")
            if aligned is None:
                return False
            xy = aligned
            self.servo_xy["piece"] = xy.copy()
        elif piece.get("colour") in WD.DIGIT_HUES:
            ax = WD.mask_axis(piece["full"]) if piece.get("full") is not None else None
            narrow = ax is not None and ax[1] < NARROW_ELONG
            row = digit_row(piece)
            stroke = str(piece.get("label")) in YAW_FOLLOW_DIGITS
            row_lo = SEVEN_ROW_LO if str(piece.get("label")) == "7" else None
            xy = yield from self.wrist_align_digit(s, piece["colour"], qg, narrow=narrow, row=row, stroke=stroke, row_lo=row_lo)
            self._save_wrist(s, "pick_aligned")
            if str(piece.get("label")) == "1":
                qg2, dyaw = yield from self.stick_yaw(s, piece, qg)
                if dyaw != 0.0:
                    qg = qg2
                    yaw_delta += dyaw
                    self._pick_yaw = yaw_delta
                    self._save_wrist(s, "pick_stick_yaw")
                    xy = yield from self.wrist_align_digit(s, piece["colour"], qg, narrow=narrow, row=row, stroke=stroke)
                    self._save_wrist(s, "pick_realigned")
            if str(piece.get("label")) == "7":
                qg2, dyaw = yield from self.seven_stem(s, piece, qg, yaw_delta)
                if dyaw != 0.0:
                    qg = qg2
                    yaw_delta += dyaw
                    self._pick_yaw = yaw_delta
                    self._save_wrist(s, "pick_seven_stem")
                    xy = yield from self.wrist_align_digit(s, piece["colour"], qg, narrow=narrow, row=row, stroke=stroke, row_lo=row_lo)
                    self._save_wrist(s, "pick_realigned")
            if yaw_delta == 0.0:
                qg2, gyaw = yield from self.glyph_yaw(s, piece, qg)
                if gyaw != 0.0:
                    q_unyawed = qg
                    qg = qg2
                    self._save_wrist(s, "pick_glyph_yaw")
                    xy = yield from self.wrist_align_digit(s, piece["colour"], qg, narrow=narrow, row=row, stroke=stroke)
                    self._save_wrist(s, "pick_realigned")
            self.servo_xy["piece"] = xy.copy()
        low = np.array([xy[0], xy[1], zc + 0.004, *qg])
        st = yield from self.move(s, low, max_step=DESCEND_STEP * 0.75, tol=0.003, rot_tol=3.0, max_actions=14, settle=True)
        self.event("pick_low", side=s, status=st, z=round(float(self.pose(s)[2]), 4), zc=round(zc, 4))
        self.grip[s] = 0.0
        yield from self.wait(4)
        reading = self.obs["grip"][s]
        up = np.array([xy[0], xy[1], zc + HOVER_DZ, *qg])
        yield from self.move(s, up, max_step=DESCEND_STEP, tol=0.01, max_actions=8)
        held = self.obs["grip"][s] > 0.05 and reading > 0.05
        self.event("pick_result", side=s, grip_closed=round(reading, 3), grip_lifted=round(self.obs["grip"][s], 3), held=bool(held))
        self._save_wrist(s, "pick_lifted")
        self.save_img("pick_lifted", self.obs["img"])
        if held and q_unyawed is not None:
            if self.left_budget() >= HOME_RESERVE + UNYAW_BUDGET:
                cur = self.pose(s)
                st = yield from self.move(s, np.array([*cur[:3], *q_unyawed]), tol=0.01, rot_tol=3.0, max_actions=6, settle=True)
                qg = q_unyawed
                self.event("unyaw", side=s, status=st, yaw=round(float(G.q_angle_deg(q_unyawed, self.pose(s)[3:])), 1),
                           grip=round(float(self.obs["grip"][s]), 3))
                self._save_wrist(s, "pick_unyawed")
            else:
                self.event("unyaw_skipped_budget", side=s, left=self.left_budget())
        if (held and q_unyawed is None and piece.get("kind") == "digit" and str(piece.get("label")) in RING_UNYAW_DIGITS
                and abs(yaw_delta) >= RING_UNYAW_MIN_DEG and not getattr(self, "mat_hover_ok", True)):
            if self.left_budget() >= HOME_RESERVE + UNYAW_BUDGET:
                cur = self.pose(s)
                st = yield from self.move(s, np.array([*cur[:3], *q]), tol=0.01, rot_tol=3.0, max_actions=6, settle=True)
                qg = q
                self.event("ring_unyaw", side=s, status=st, from_yaw=round(float(yaw_delta), 1),
                           yaw=round(float(G.q_angle_deg(q, self.pose(s)[3:])), 1), grip=round(float(self.obs["grip"][s]), 3))
                self._save_wrist(s, "pick_ring_unyawed")
            else:
                self.event("ring_unyaw_skipped_budget", side=s, left=self.left_budget())
        self.qcarry = qg
        return held

    def align_held_operator(self, s, mat_px, piece):
        """Correct a visible held disc before opening, using this episode's RGB.

        The fingertip response is only the initial estimate. Actual disc and
        reported TCP displacements update it while the grasp is maintained.
        Missing/occluded observations leave the existing post-release check.
        """
        target = np.asarray(mat_px, float)
        response = self.servo_responses.get("mat")
        if response is None:
            response = np.linalg.pinv(self.local_jacobian(self.H[s], target))
        response = response.copy()
        previous = None
        origin = self.pose(s)[:2].copy()
        for it in range(HELD_ITERS):
            self.save_img(f"held_place{it}", self.obs["img"])
            if piece["kind"] == "op":
                found = W.measure_head_operator(
                    self.obs["img"], piece["label"], target, piece["area"])
            else:
                others = [m for m in getattr(self, "row_mat_px", []) if np.linalg.norm(m - target) > 5.0]
                found = WD.measure_head_digit(self.obs["img"], piece.get("colour"), target, piece["area"], others)
            if found is None:
                self.event("held_place_unavailable", side=s, it=it)
                break
            actual = self.pose(s).copy()
            centre = np.asarray(found["c"], float)
            self._last_held_px = centre.copy()
            error = centre - target
            if previous is not None:
                dx = actual[:2] - previous[0]
                dp = centre - previous[1]
                if np.linalg.norm(dx) > 0.002:
                    innovation = dp - response @ dx
                    if np.linalg.norm(innovation) > max(16., 1.5 * np.linalg.norm(response @ dx)):
                        self.event("held_place_discontinuity", side=s, it=it)
                        break
                    response += np.outer(innovation, dx) / float(dx @ dx)
            self.event("held_place_alignment", side=s, it=it,
                       error_px=np.round(error, 2), xy=np.round(actual[:2], 4))
            if np.linalg.norm(error) <= HELD_TOL_PX or it == HELD_ITERS - 1 or self.left_budget() < HOME_RESERVE + 20:
                break
            delta = -0.9 * np.linalg.pinv(response) @ error
            norm = float(np.linalg.norm(delta))
            if norm > 0.03:
                delta *= 0.03 / norm
            xy = actual[:2] + delta
            if np.linalg.norm(xy - origin) > 0.065:
                break
            previous = (actual[:2].copy(), centre.copy())
            status = yield from self.move(
                s, np.array([*xy, *actual[2:]]), tol=0.002,
                max_step=DESCEND_STEP, max_actions=5, settle=True,
            )
            if status != "reached":
                break
        return self.pose(s)[:2].copy()

    def _held_centre(self, target, piece, with_vis=False):
        """Head-image centre of the held piece near ``target`` (same detectors as align_held_operator), or None.
        with_vis: also the visible area as a fraction of the piece's table area (digits; None for discs)."""
        if piece["kind"] == "op":
            found = W.measure_head_operator(self.obs["img"], piece["label"], target, piece["area"])
        else:
            others = [m for m in getattr(self, "row_mat_px", []) if np.linalg.norm(m - target) > 5.0]
            found = WD.measure_head_digit(self.obs["img"], piece.get("colour"), target, piece["area"], others)
        c = None if found is None else np.asarray(found["c"], float)
        if not with_vis:
            return c
        vis = None
        if c is not None and piece["kind"] == "digit" and found.get("area") is not None and piece.get("area"):
            vis = float(found["area"]) / float(piece["area"])
        return c, vis

    def tilt_held_forward(self, s, mat_px, piece):
        """C2: the held piece is still short of the pad at the arm's reach. Pitch the gripper forward about the world
        x axis (wrist position kept), first by a probe angle, then by this episode's measured rows-per-degree response,
        until the piece is on the pad row in the head image. Returns True if the gripper was tilted.
        C16: a held-digit measurement that sees less than TILT_VIS_MIN of the piece is not steered on; the tilt is
        finished from the last well-visible measurement (event tilt_open_loop)."""
        target = np.asarray(mat_px, float)
        c, vis = self._held_centre(target, piece, with_vis=True)
        if c is None or c[1] - target[1] <= TILT_TRIGGER_PX:
            return False
        if TILT_AIM and piece["kind"] == "digit":
            target = target - np.array([0.0, float(TILT_AIM_ROWS.get(s, 0.0))])
            self.event("tilt_aim", side=s, rows=float(TILT_AIM_ROWS.get(s, 0.0)), start_err_px=np.round(c - np.asarray(mat_px, float), 2))
        cur = self.pose(s).copy()
        q0 = cur[3:].copy()
        tilt, rate, prev = 0.0, None, None
        gate = piece["kind"] == "digit"
        trusted = (0.0, c.copy(), None) if gate and vis is not None and vis >= TILT_VIS_MIN else None
        finish = None
        for it in range(TILT_ITERS):
            if finish is not None:
                nxt = finish
            else:
                if prev is not None:
                    dt, dv = tilt - prev[0], c[1] - prev[1]
                    if abs(dt) > 1.0 and dv / dt < -0.2:
                        rate = dv / dt
                step = TILT_PROBE_DEG if rate is None else -0.9 * (c[1] - target[1]) / rate
                nxt = float(np.clip(tilt + step, 0.0, TILT_MAX_DEG))
            if abs(nxt - tilt) < 0.5 or self.left_budget() < HOME_RESERVE + 12:
                break
            q = G.q_mul(G.q_axis_angle([1.0, 0.0, 0.0], math.radians(nxt)), q0)
            st = yield from self.move(s, np.array([*cur[:3], *q]), tol=0.004, rot_tol=2.0, max_actions=4, settle=True)
            prev = (tilt, float(c[1]))
            tilt = G.q_angle_deg(self.pose(s)[3:], q0)
            c2, vis2 = self._held_centre(target, piece, with_vis=True)
            self.event("tilt_place", side=s, it=it, cmd_deg=round(nxt, 1), tilt_deg=round(tilt, 1), status=st,
                       error_px=None if c2 is None else np.round(c2 - target, 2), rate=None if rate is None else round(rate, 2),
                       vis=None if vis2 is None else round(vis2, 2))
            if finish is not None or c2 is None:
                break
            if gate and trusted is not None and (vis2 is None or vis2 < TILT_VIS_MIN):
                t0, ct, r0 = trusted
                rr = r0 if r0 is not None else TILT_PRIOR_RATE
                finish = float(np.clip(t0 - 0.9 * (ct[1] - target[1]) / rr, 0.0, TILT_MAX_DEG))
                self.event("tilt_open_loop", side=s, it=it, vis=None if vis2 is None else round(vis2, 2), from_deg=round(t0, 1),
                           from_err=round(float(ct[1] - target[1]), 2), rate=round(rr, 2), goal_deg=round(finish, 1))
                continue
            if gate and vis2 is not None and vis2 >= TILT_VIS_MIN:
                r0 = None
                if trusted is not None:
                    dt, dv = tilt - trusted[0], c2[1] - trusted[1][1]
                    r0 = dv / dt if abs(dt) > 1.0 and dv / dt < -0.2 else trusted[2]
                trusted = (tilt, c2.copy(), r0)
            c = c2
            if abs(c[1] - target[1]) <= 2.0:
                break
        self._last_held_px = c.copy()
        self._tilt_deg = float(tilt)
        return tilt > 0.5

    def tilt_seat(self, s):
        """C58 (b): after tilt_held_forward pitched the gripper about the world x axis (wrist pose kept), lower it straight down by the pitch's
        fingertip rise GRIPPER_BIAS_M * (1 - cos tilt), i.e. back to place_low's fingertip height; xy and the tilted orientation are kept."""
        tilt = float(getattr(self, "_tilt_deg", 0.0))
        dz = GRIPPER_BIAS_M * (1.0 - math.cos(math.radians(tilt)))
        if dz < TILT_SEAT_MIN_M or self.left_budget() < HOME_RESERVE + 12:
            self.event("tilt_seat", side=s, tilt_deg=round(tilt, 1), dz_mm=round(dz * 1e3, 1), status="skipped",
                       left=self.left_budget())
            return
        dz = min(dz, TILT_SEAT_MAX_M)
        cur = self.pose(s).copy()
        goal = np.array([cur[0], cur[1], cur[2] - dz, *cur[3:]])
        st = yield from self.move(s, goal, max_step=DESCEND_STEP * 0.25, tol=0.0015, rot_tol=2.0, max_actions=5, settle=True)
        now = self.pose(s)
        self.event("tilt_seat", side=s, tilt_deg=round(tilt, 1), dz_mm=round(dz * 1e3, 1), status=st,
                   lowered_mm=round(float(cur[2] - now[2]) * 1e3, 1), xy_shift_mm=round(float(np.linalg.norm(now[:2] - cur[:2])) * 1e3, 1),
                   grip=round(float(self.obs["grip"][s]), 3))

    def lateral_tangent(self, s, mat_px, piece):
        """C20: at the reach-limited pad, move the held digit sideways along this arm's tangent (constant radius from its
        base; reachable where the combined x/y correction is not) until its head-image column matches the pad."""
        target = np.asarray(mat_px, float)
        c = self._held_centre(target, piece)
        if c is None or abs(c[0] - target[0]) <= LAT_TRIGGER_PX:
            return
        js = (self.raw or {}).get("state", {}).get(f"{s}_arm_joint_state")
        if js is None or self.left_budget() < HOME_RESERVE + 30:
            self.event("lateral_tangent_skipped", side=s, joints=js is not None, left=self.left_budget())
            return
        j1 = float(np.asarray(js, float).reshape(-1)[0])
        t = np.array([-math.cos(j1), -math.sin(j1)])
        u = np.array([-math.sin(j1), math.cos(j1)])
        rate, travel = LAT_PRIOR[s], 0.0
        for it in range(LAT_ITERS):
            err = float(c[0] - target[0])
            if abs(err) <= LAT_DONE_PX:
                break
            ds = float(np.clip(-err / rate, -LAT_STEP_MAX, LAT_STEP_MAX))
            ds = float(np.clip(ds, -LAT_TRAVEL_MAX - travel, LAT_TRAVEL_MAX - travel))
            if abs(ds) < 0.001 or self.left_budget() < HOME_RESERVE + 20:
                break
            cur = self.pose(s).copy()
            goal = cur.copy()
            goal[:2] = cur[:2] + ds * t - LAT_INWARD * u
            st = yield from self.move(s, goal, tol=0.002, max_step=DESCEND_STEP, max_actions=5, settle=True)
            moved = float((self.pose(s)[:2] - cur[:2]) @ t)
            travel += moved
            c2 = self._held_centre(target, piece)
            self.event("lateral_tangent", side=s, it=it, err_px=round(err, 2), step_mm=round(ds * 1e3, 1),
                       moved_mm=round(moved * 1e3, 1), status=st, rate=round(rate, 1),
                       err_after=None if c2 is None else round(float(c2[0] - target[0]), 2))
            if c2 is None or abs(moved) < 0.001:
                break
            r = float(c2[0] - c[0]) / moved
            if -1500.0 < r < -150.0:
                rate = r
            c = c2
        self._last_held_px = c.copy()

    def held_correct_clear(self, s, target_px, piece, zc, q):
        """Held-piece head-image correction at PLACE_CLEAR_DZ above the table, i.e."""
        cur = self.pose(s)
        mid = np.array([cur[0], cur[1], zc + PLACE_CLEAR_DZ, *q])
        st = yield from self.move(s, mid, max_step=DESCEND_STEP, tol=0.004, rot_tol=3.0, max_actions=8, settle=True)
        self.event("held_clear", side=s, status=st, grip=round(float(self.obs["grip"][s]), 3))
        if st != "reached":
            return self.pose(s)[:2].copy()
        xy = yield from self.align_held_operator(s, target_px, piece)
        return xy

    def correct_held_rotation(self, s, mat_px, piece):
        """Public rule: each digit must stay within a rotational tolerance of its initial pose."""
        if piece.get("full") is None or piece.get("c") is None:
            return
        init = WD.mask_axis(piece["full"])
        if init is None or init[1] > ROT_AXIS_ELONG_MAX:
            return
        others = [m for m in getattr(self, "row_mat_px", []) if np.linalg.norm(m - np.asarray(mat_px, float)) > 5.0]
        near = self._last_held_px if getattr(self, "_last_held_px", None) is not None else np.asarray(mat_px, float)
        found = WD.measure_head_digit(self.obs["img"], piece.get("colour"), near, piece["area"], others)
        if found is None or found.get("axis") is None or found["axis"][2] < ROT_VISIBLE_FRAC * piece["area"]:
            visible = None if found is None or found.get("axis") is None else found["axis"][2]
            self.event("held_rotation_unmeasured", side=s, visible=visible, area=int(piece["area"]))
            return
        H = self.H[s]
        t_init = G.image_angle_to_table(H, piece["c"], init[0])
        t_now = G.image_angle_to_table(H, found["c"], found["axis"][0])
        delta = (t_now - t_init + 90.0) % 180.0 - 90.0
        self.event("held_rotation", side=s, delta_deg=round(delta, 1), visible=found["axis"][2],
                   area=int(piece["area"]))
        if abs(delta) <= ROT_CORRECT_MIN_DEG:
            return
        if getattr(self, "_rot_intended", False):
            self.event("held_rotation_kept_c31", side=s, delta_deg=round(delta, 1))
            return
        if str(piece.get("label")) not in ROT_CORRECT_DIGITS:
            self.event("held_rotation_kept", side=s, label=str(piece.get("label")), delta_deg=round(delta, 1))
            return
        cur = self.pose(s)
        q = G.yaw_about_world_z(cur[3:], -delta)
        st = yield from self.move(s, np.array([*cur[:3], *q]), tol=0.004, rot_tol=3.0, max_actions=6, settle=True)
        self.event("held_rotation_corrected", side=s, status=st, yaw_deg=round(-delta, 1))

    def held_lost(self, s, piece, stage):
        """C41: a held digit is gone (grip reading below LOST_GRIP); remember where."""
        if piece.get("kind") == "op" or float(self.obs["grip"][s]) >= LOST_GRIP:
            return False
        self._lost_in_hand = (stage, self.pose(s)[:2].copy())
        self.event("held_lost", side=s, stage=stage, grip=round(float(self.obs["grip"][s]), 3), xy=np.round(self.pose(s)[:2], 4))
        return True

    def leave_lost(self, s, zc, q):
        """C41: stop the placement of a lost digit: lift to hover height where the arm is (no corrections over the dropped digit)."""
        self.grip[s] = 1.0
        cur = self.pose(s)
        yield from self.move(s, np.array([cur[0], cur[1], zc + HOVER_DZ, *q]), max_step=DESCEND_STEP, tol=0.01, max_actions=6)
        return cur[:2].copy()

    def recover_dropped(self, s, piece, m_c, lost):
        """C41: find the lost digit in a fresh parse (planned label and colour, nearest to where it was lost) and run the first-pick path on
        it. Returns (placed again, place_xy)."""
        res = self.perceive()
        if res is None:
            self.event("drop_recover_none", why="parse")
            return False, None
        want, col = str(piece.get("label")), piece.get("colour")
        cands = [q for q in res["loose"] if q.get("kind") == "digit" and str(q.get("label")) == want and q.get("colour") == col]
        if not cands:
            self.event("drop_recover_none", why="no_candidate", want=want, colour=col)
            return False, None
        lost_px = G.map_points(np.linalg.inv(self.handoff_map(s)), [lost[1]])[0]
        q = min(cands, key=lambda c: float(np.linalg.norm(np.asarray(c["c"], float) - lost_px)))
        _, p_full, p_s = self.base_px(q, res)
        self.event("drop_recover", side=s, stage=lost[0], px=np.round(p_full, 1), lost_px=np.round(lost_px, 1), n=len(cands),
                   left=self.left_budget())
        piece_xy = yield from self.servo_over(s, p_full, "piece", dz=PIECE_SERVO_DZ)
        piece_xy = self.digit_prior(s, piece_xy, q)
        if piece_xy is None:
            self.event("drop_recover_servo_failed", side=s)
            return False, None
        self.servo_xy = {"mat": (getattr(self, "servo_xy", None) or {}).get("mat"), "piece": piece_xy}
        held = yield from self.pick3(s, q, p_full, p_s)
        if not held:
            self.event("drop_recover_pick_failed", side=s)
            return False, None
        place_xy = yield from self.place3(s, m_c, q)
        return True, place_xy

    def place3(self, s, mat_px, piece):
        self.phase("place", side=s)
        xy = self.servo_xy.get("mat") if getattr(self, "servo_xy", None) else None
        if xy is None:
            xy = G.map_points(self.H[s], [mat_px])[0]
        zc = self.z_contact[s]
        y = float(getattr(self, "_pick_yaw", 0.0))
        if (piece.get("kind") == "digit" and str(piece.get("label")) == "1" and abs(y) > ONE_CARRY_TRIGGER
                and self.left_budget() >= HOME_RESERVE + UNYAW_BUDGET):
            turn = -math.copysign(abs(y) - ONE_CARRY_YAW, y)
            q1 = G.yaw_about_world_z(self.qcarry, turn)
            cur = self.pose(s)
            st1 = yield from self.move(s, np.array([*cur[:3], *q1]), tol=0.01, rot_tol=3.0, max_actions=6, settle=True)
            self.qcarry = q1
            self._rot_intended = True
            self.event("one_carry_turn", side=s, grasp_yaw=round(y, 1), turn=round(turn, 1), status=st1,
                       grip=round(float(self.obs["grip"][s]), 3))
        q = self.qcarry
        carry_dz = HOVER_DZ if getattr(self, "mat_hover_ok", True) else PLACE_CLEAR_DZ
        above = np.array([xy[0], xy[1], zc + carry_dz, *q])
        if (PAD_EASE and not getattr(self, "mat_hover_ok", True) and s == "left"
                and piece.get("kind") == "digit" and str(piece.get("label")) == "6"):
            cur = self.pose(s)
            d = above[:3] - cur[:3]
            n = float(np.linalg.norm(d))
            st0 = "short"
            if n > PAD_EASE_M + 0.005:
                mid = np.array([*(above[:3] - d / n * PAD_EASE_M), *q])
                st0 = yield from self.move(s, mid, max_step=CARRY_STEP, tol=0.006, rot_tol=3.0, max_actions=30, settle=False)
            g0 = round(float(self.obs["grip"][s]), 3)
            a0 = self.actions_used
            st = yield from self.move(s, above, max_step=PAD_EASE_STEP, tol=0.004, rot_tol=3.0, max_actions=36, settle=True)
            self.event("pad_ease", side=s, path=round(n, 4), status_fast=st0, status=st, grip_start=g0,
                       grip_end=round(float(self.obs["grip"][s]), 3), ease_actions=self.actions_used - a0)
        else:
            st = yield from self.move(s, above, max_step=CARRY_STEP, tol=0.004, rot_tol=3.0, max_actions=36, settle=True)
        self.event("place_above", side=s, carry_kind=piece.get("kind"), carry_label=piece.get("label"), status=st, xy=np.round(xy, 4), grip=round(float(self.obs["grip"][s]), 3),
                   carry_dz=carry_dz)
        if self.held_lost(s, piece, "place_above"):
            return (yield from self.leave_lost(s, zc, q))
        correctable = piece["kind"] == "op" or piece.get("colour") in WD.DIGIT_HUES
        if st == "reached" and piece.get("colour") in WD.DIGIT_HUES:
            xy = yield from self.held_correct_clear(s, mat_px, piece, zc, q)
            if self.held_lost(s, piece, "held_clear"):
                return (yield from self.leave_lost(s, zc, q))
        low = np.array([xy[0], xy[1], zc + 0.012, *q])
        st = yield from self.move(s, low, max_step=DESCEND_STEP * 0.75, tol=0.003, rot_tol=3.0, max_actions=12, settle=True)
        self.event("place_low", side=s, status=st, z=round(float(self.pose(s)[2]), 4),
                   grip=round(float(self.obs["grip"][s]), 3))
        if self.held_lost(s, piece, "place_low"):
            return (yield from self.leave_lost(s, zc, q))
        tilted = False
        if st == "reached" and correctable:
            xy = yield from self.align_held_operator(s, mat_px, piece)
            if piece.get("colour") in WD.DIGIT_HUES:
                yield from self.correct_held_rotation(s, mat_px, piece)
                if not getattr(self, "mat_hover_ok", True) and str(piece.get("label")) not in YAW_FOLLOW_DIGITS:
                    yield from self.lateral_tangent(s, mat_px, piece)
                    xy = self.pose(s)[:2].copy()
            tilted = yield from self.tilt_held_forward(s, mat_px, piece)
            if tilted and TILT_SEAT and piece.get("colour") in WD.DIGIT_HUES:
                yield from self.tilt_seat(s)
        released_at = self.pose(s)[:2].copy()
        self.grip[s] = 1.0
        yield from self.wait(3)
        up = np.array([xy[0], xy[1], zc + HOVER_DZ, *(self.pose(s)[3:] if tilted else q)])
        yield from self.move(s, up, max_step=DESCEND_STEP, tol=0.01, max_actions=6)
        return released_at

    def _overlay3(self, res, tag):
        im = self.obs["img"].copy()
        for k, sl in enumerate(res["slots"]):
            c = tuple(int(x) for x in sl["mat"]["c"])
            p = res["read"][k]
            cv2.circle(im, c, 14, (255, 255, 0) if p is None else (0, 255, 0), 1)
            cv2.putText(im, "_" if p is None else str(p.get("label"))[:4], (c[0] - 8, c[1] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        for qq in res["loose"]:
            c = tuple(int(x) for x in qq["c"])
            cv2.putText(im, str(qq.get("label"))[:4], (c[0] + 8, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        self.save_img(tag, im)


def S_solve(vals, miss, n=5):
    """Valid values for the missing slot under the public rule a op b = c; c fills slots 4..n-1."""
    space = S.OPS if miss == 1 else list(range(10))
    res_slots = list(range(4, n))
    out = []
    for cand in space:
        v = dict(vals)
        v[miss] = cand
        if any(v.get(k) is None for k in [0, 1, 2] + res_slots):
            continue
        if len(res_slots) > 1 and v[res_slots[0]] == 0:
            continue
        a, op, b = v[0], v[1], v[2]
        c = int("".join(str(v[k]) for k in res_slots))
        r = None
        if op == "plus":
            r = a + b
        elif op == "minus":
            r = a - b if a >= b else None
        elif op == "multiplication":
            r = a * b
        elif op == "division":
            r = a // b if b != 0 and a % b == 0 else None
        if r is not None and r == c:
            out.append(cand)
    return out
