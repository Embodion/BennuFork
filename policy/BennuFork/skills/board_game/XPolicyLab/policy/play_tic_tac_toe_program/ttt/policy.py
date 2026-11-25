"""play_tic_tac_toe: place the five player pieces on empty cells, one per turn, around the opponent's moves."""

import hashlib
import math
import os

import cv2
import numpy as np

from . import cand as C
from . import geom as G
from . import vision as V

SIDES = ("left", "right")

TRANSIT_STEP = 0.07
EMPTY_DESCEND_STEP = 0.035
CARRY_STEP = 0.015
DESCEND_STEP = 0.015
ROT_STEP_DEG = 15.0
BUDGET = 1100

CALIB_GRID_FULL = tuple((f, i) for f in (0.08, 0.16, 0.24, 0.32, 0.40) for i in (-0.04, 0.04, 0.12, 0.20, 0.28))
CALIB_MAX_REACH = C.CALIB_MAX_REACH
CALIB_GRID = tuple(p for p in CALIB_GRID_FULL if math.hypot(*p) <= CALIB_MAX_REACH)
if getattr(C, "CAL_CACHE", 0):
    raise RuntimeError("CAL_CACHE (cross-episode reuse of online calibration / live correction state) is not allowed: "
                       "every evaluation episode must start from a fresh policy state")
N_CALIB = 5
N_CALIB_MIN = 5
CALIB_ARM_ACTIONS = 230
HIGH_UP = 0.10
LOW_DZ = 0.006
PITCHES = (90.0, 75.0, 60.0)
VIEW_UP = 0.06
VIEW_OUT = 0.10
SAFE_ABOVE = 0.07
CARRY_ABOVE = 0.045
LOW_APPROACH = 0.006
FAR_SETTLE = 4
UNREACHABLE = {"left": {7, 8}, "right": {6, 7}}
HOVER_ABOVE = 0.035
DROP_GAP = 0.004
GRIP_OPEN = 1.0
GRIP_RELEASE = 0.6
GRIP_PREGRASP = 1.0
GRIP_CLOSED = 0.0
FIX_PLACEMENT = False
SEED_DX = 0.092
SEED_RES0 = -0.0338
SEED_RES_SLOPE = 0.139
SEED_PLACE_CORR = (-0.0092, 0.0080)
RING_AREA_CM2 = (6.0, 18.0)
OWN_TRACK_R = 0.03
OPP_WAIT_MAX = 160
WRIST_SERVO_ABOVE = 0.005
WRIST_PROBE = 0.010
WRIST_ITERS = 7
WRIST_TARGET = (0.0, 300.0)
WRIST_V_CLOSE = 318.0
JAW_U_DEFAULT = 319.6
JAW_U_GATE = getattr(C, "JAW_U_GATE", False)
JAW_U_GATE_PX = 15.0
RIGHT_TGT_OFF0 = (0.0, -9.8)
PLACE_MODEL = {
    "left": ((-10.7051, 5.7539), (-186.5528, 39.8026), (138.8248, -114.0136)),
    "right": ((3.2688, 10.8534), (-82.2338, 14.2975), (-38.8725, -103.5343)),
}
PLACE_D_RANGE = {"left": ((-0.013, 0.182), (0.080, 0.230)), "right": ((-0.170, -0.014), (0.084, 0.161))}
PLACE_CORR_MAX = 0.020
GRASP_DZ = 0.002
OPP_IDLE_START = 30
OPP_START_PX = 5000
OPP_STILL_PX = 1500
OPP_STILL_N = C.OPP_STILL_N
OPP_LAG = C.OPP_LAG
BOARD_ANISO = C.BOARD_ANISO
BOARD_SHIFT = C.BOARD_SHIFT
FID = C.FID
BOARD_LINES = C.BOARD_LINES
CELL_PRIO = tuple(C.CELL_PRIO)
CENTRE_ARM = C.CENTRE_ARM
CARRY_RAMP = C.CARRY_RAMP
CARRY_VMAX = C.CARRY_VMAX
CARRY_ACC = C.CARRY_ACC
AFF_W = C.AFF_W
SETTLE_CELLS = set(C.SETTLE_CELLS)
MISS_NOWAIT = C.MISS_NOWAIT
MISS_WATCH = 8
RECOVER = C.RECOVER
PLAN = C.PLAN
TILT_REGRASP = C.TILT_REGRASP
TILT_RATIO = C.TILT_RATIO
YAW_ALIGN = C.YAW_ALIGN
YAW_MIN_D = C.YAW_MIN_D
YAW_MAX = C.YAW_MAX
YAW_ROT_JO = C.YAW_ROT_JO
RELAY = C.RELAY
RELAY_GATE = C.RELAY_GATE
RELAY_INWARD = 0.12
RELAY_HOP = 0.02
RELAY_MIN_BUDGET = 250
RELAY_LATE = getattr(C, "RELAY_LATE", False)
RELAY_LATE_MIN = 230
RELAY_SLIP = getattr(C, "RELAY_SLIP", False)
RELAY_RHO_MIN = 0.03
RELAY_SLIP_MAX = 0.02
RELAY_ADOPT_R = 0.08
PLACE_SLIP = getattr(C, "PLACE_SLIP", False)
PLACE_SLIP_MIN = 0.003
HANDOVER = getattr(C, "HANDOVER", False)
HANDOVER_ERR = 0.06
HANDOVER_SIDE = 0.5
HANDOVER_MARGIN = 0.02
HANDOVER_MIN_BUDGET = 150
HOLD_GUARD = getattr(C, "HOLD_GUARD", False)
HOLD_GUARD_OV = 0.40
HOLD_GUARD_N = 2
HOLD_GUARD_RATIO = (0.88, 1.10)
HOLD_GUARD_MIN_BUDGET = 220
HOLD_GUARD_MAX = 2
HOLD_GUARD_WATCH = 12
TIP_RGB_MASK = getattr(C, "TIP_RGB_MASK", False)
RING_FOOTPRINT = getattr(C, "RING_FOOTPRINT", False)
CELL_GOLD = getattr(C, "CELL_GOLD", False)
CELL_GOLD_MIN = 15
CELL_GOLD_R = 0.30
TABLE_BUMP = getattr(C, "TABLE_BUMP", 0.004)
WJ_REPROBE = getattr(C, "WJ_REPROBE", False)
WJ_GUARD = getattr(C, "WJ_GUARD", False)
WJ_GUARD_LO = 0.6
WJ_GUARD_NOM = {"left": (0.2203, 0.2013), "right": (0.2028, 0.1886)}
WJ_GUARD_J = {"left": ((-21.97, -6.57), (1.64, 19.03)), "right": ((-20.21, 4.08), (-1.63, 18.41))}
TALL_SPLIT = getattr(C, "TALL_SPLIT", None)
CELL_YEL = getattr(C, "CELL_YEL", False)
CELL_YEL_MIN = 60
OCC_COLOUR = getattr(C, "OCC_COLOUR", False)
DSHIFT_GUARD = getattr(C, "DSHIFT_GUARD", False)
DSHIFT_E_MAX = 1.0
DSHIFT_SCALE = (0.5, 2.0)
V_TIGHT = getattr(C, "V_TIGHT", False)
V_TIGHT_FRAC = 0.006
V_TIGHT_ITERS = 3
V_TIGHT_STEP = 0.004
LIFT_THEN_RETRACT = getattr(C, "LIFT_THEN_RETRACT", False)
LIFT_WAIT = 2
LIFT_ABOVE = 0.020
RETRACT_DIST = 0.15
LAND_OFFSET = getattr(C, "LAND_OFFSET", False)
LAND_OFFSET_CELL_MM = {("left", 0): (-1.5, -7.0), ("left", 1): (0.5, -8.5), ("right", 2): (-2.0, -8.0),
                       ("right", 5): (-2.0, -8.2)}
LAND_OFFSET_ARM_MM = {"left": (-1.0, -7.8), "right": (-2.0, -8.0)}
LAND_FB = getattr(C, "LAND_FB", False)
LAND_FB_N = 4
LAND_FB_R = (0.009, 0.028)
LAND_FB_WIN = 0.022
LAND_FB_STEP = 0.0005
LAND_FB_SC_MIN = 60.0
LAND_FB_ACC = 0.025
RELAY_C3 = getattr(C, "RELAY_C3", False)
RELAY_C3_MM = (-8.8, 2.8)
SEED_JAW_OWN = getattr(C, "SEED_JAW_OWN", False)
C4_DIRECT = getattr(C, "C4_DIRECT", False)
C4_DIRECT_MM = (6.5, -4.2)
C4_DIRECT_DX = 0.15
OWN_DARK = getattr(C, "OWN_DARK", False)
OWN_DARK_MIN = 20.0
OWN_DARK_BLUE = 0.5
HF_MAXH = getattr(C, "HF_MAXH", False)
HF_MAXH_Z = 0.12
VP_GUARD = getattr(C, "VP_GUARD", False)
VP_GUARD_PX = 30.0
VP_GUARD_VP = (336.9, 417.4)
MAP_GUARD = getattr(C, "MAP_GUARD", False)
FAR_PATH = getattr(C, "FAR_PATH", False)
FAR_PAIRS = {("right", 8), ("left", 6)}
FAR_PRE = 0.035
FAR_STEP = 0.004
FAR_STEP_SLOW = 0.002
FAR_Q3_SLOW = 2.65
FAR_Q3_CAP = 2.76
FAR_DEPART_BACK = 0.5
FAR_DEPART_STEP = 0.006
FAR_LOW_ADVANCE = getattr(C, "FAR_LOW_ADVANCE", False)
FAR_ADV_MAX = 12
FAR_OUTER = getattr(C, "FAR_OUTER", False)
FAR_OUTER_CELLS = (4,)
FAR_OUTER_DX = 0.15
TILT_PLACE = getattr(C, "TILT_PLACE", False)
TILT_CELLS = {"right": {7: 50.0, 6: 50.0}, "left": {7: 50.0, 8: 50.0}}
TILT_L_NOM = 0.15
TILT_PRE = 0.075
TILT_REL_H = 0.006
TILT_SERVO_TOL = 0.002
TILT_SERVO_MAX = 3
TILT_SERVO_STEP = 0.010
TILT_WIN0 = 0.035
TILT_WIN = 0.015
TILT_SC_MIN = 60.0
TILT_SETTLE = 2
TILT_SOFT = getattr(C, "TILT_SOFT", False)
TILT_SOFT_STEPS = (1.5, 3.0, 4.5, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 4.5, 3.0, 1.5)
TILT_SOFT_SETTLE = 2
TILT_OVER_TOL = 0.006
TILT_FWD_H = 0.070
C7_RIGHT = getattr(C, "C7_RIGHT", False)
C7R_REACH = 0.32
PARK_KEEP = getattr(C, "PARK_KEEP", False)
PARK_KEEP_POS = 0.010
PARK_KEEP_ROT = 5.0
RIGHT_KEEP = getattr(C, "RIGHT_KEEP", False)
RIGHT_KEEP_MOVES = {("LC", 1), ("LC", 4), ("LM", 0), ("LM", 3), ("LO", 4)}
RIGHT_KEEP_SLOT_R = 0.03
CAL_REFIT = getattr(C, "CAL_REFIT", False)
CAL_REFIT_RMS = 0.0045
CAL_REFIT_DROPS = 1
CAL_REFIT_BOARD_C = (-0.034, -0.084)
CAL_REFIT_BOARD_TOL = 0.015
CAL_SUSPECT = getattr(C, "CAL_SUSPECT", False)
CAL_SUSPECT_RMS = 0.004
CAL_SUSPECT_MARGIN = 0.005
TIP_DARK = getattr(C, "TIP_DARK", False)
TIP_DARK_MAX = 50.0
TIP_DARK_MIN_FRAC = 0.4
YAW_STEP = 10.0
PLAN_P = {"left": {0: 0.96, 1: 0.96, 2: 0.6, 3: 0.25, 4: 0.5, 5: 0.35, 6: 0.15, 7: 0.03, 8: 0.03},
          "right": {0: 0.2, 1: 0.75, 2: 0.96, 3: 0.2, 4: 0.6, 5: 0.93, 6: 0.03, 7: 0.03, 8: 0.5}}
AFF_FAIL = {"left": {0: 0.05, 1: 0.05, 2: 0.2, 3: 0.6, 4: 0.6, 5: 0.7, 6: 0.9, 7: 1.0, 8: 1.0},
            "right": {0: 0.7, 1: 0.3, 2: 0.05, 3: 0.7, 4: 0.2, 5: 0.1, 6: 1.0, 7: 1.0, 8: 0.5}}
FID_SIG_M = 0.003
FID_SIG_C = 0.006
FID_SIG_P = 0.003
OPP_SETTLE = 4
OPP_END = getattr(C, "OPP_END", False)
OPP_TOP_ROWS = 150
OPP_TOP_START = 3000
OPP_TOP_DONE = 1000
OPP_END_N = 2
CAL_ORDER = getattr(C, "CAL_ORDER", False)
CALIB_PREFER = ((0.24, 0.12), (0.08, 0.28), (0.08, -0.04), (0.24, -0.04), (0.32, 0.04))
FRAME_LIMIT = 80


def _norm_tf(p):
    p = np.asarray(p, float)
    m = p.mean(axis=0)
    s = math.sqrt(2.0) / max(float(np.mean(np.linalg.norm(p - m, axis=1))), 1e-12)
    return np.array([[s, 0.0, -s * m[0]], [0.0, s, -s * m[1]], [0.0, 0.0, 1.0]])


def _dlt(src, dst):
    """Normalized-DLT homography src -> dst (any n >= 4)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    Ts, Td = _norm_tf(src), _norm_tf(dst)
    s = (np.c_[src, np.ones(len(src))] @ Ts.T)[:, :2]
    d = (np.c_[dst, np.ones(len(dst))] @ Td.T)[:, :2]
    A = []
    for (u, v), (x, y) in zip(s, d):
        A.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
        A.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def _apply_h(H, p):
    q = np.c_[np.asarray(p, float), np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


def _two_layer_fit(p_lo, x_lo, p_hi, x_hi, use_lo, use_hi, iters=60):
    """MAP_JOINT: one contact-layer homography H and the pinhole homothety (s, C) of the hover layer,
    x_lo = H(p_lo), x_hi = C + s (H(p_hi) - C), by alternating least squares.  Returns (H, s, C, res_lo, res_hi) (m).
    (Same function as ft7c56's MAP_TRUST refit.)"""
    p_lo, x_lo, p_hi, x_hi = (np.asarray(a, float) for a in (p_lo, x_lo, p_hi, x_hi))
    H = _dlt(p_lo[use_lo], x_lo[use_lo])
    s, C = 1.0, x_hi.mean(axis=0)
    for _ in range(iters):
        Z = _apply_h(H, p_hi[use_hi])
        A = np.zeros((2 * len(Z), 3))
        A[0::2, 0], A[1::2, 0] = Z[:, 0], Z[:, 1]
        A[0::2, 1], A[1::2, 2] = 1.0, 1.0
        sol, *_ = np.linalg.lstsq(A, x_hi[use_hi].reshape(-1), rcond=None)
        s, b = float(sol[0]), sol[1:]
        C = b / (1.0 - s) if abs(1.0 - s) > 1e-9 else x_hi.mean(axis=0)
        H = _dlt(np.r_[p_lo[use_lo], p_hi[use_hi]], np.r_[x_lo[use_lo], C + (x_hi[use_hi] - C) / s])
    res_lo = np.linalg.norm(_apply_h(H, p_lo) - x_lo, axis=1)
    res_hi = np.linalg.norm(C + s * (_apply_h(H, p_hi) - C) - x_hi, axis=1)
    return H, s, C, res_lo, res_hi


def _two_layer_robust(p_lo, x_lo, p_hi, x_hi, max_drop):
    """_two_layer_fit with fit_homography_robust's drop rule (worst tip while > max(3 x median, 4 mm)), <= max_drop tips,
    >= 4 kept per layer.  Returns (H, s, C, rms of the kept tips, dropped tip labels)."""
    nl, nh = len(p_lo), len(p_hi)
    ul, uh = np.ones(nl, bool), np.ones(nh, bool)
    dropped = []
    while True:
        H, s, C, rl, rh = _two_layer_fit(p_lo, x_lo, p_hi, x_hi, ul, uh)
        res = np.r_[np.where(ul, rl, -1.0), np.where(uh, rh, -1.0)]
        kept = res[res >= 0]
        med = float(np.median(kept))
        w = int(np.argmax(res))
        lo = w < nl
        if len(dropped) < max_drop and res[w] > max(3.0 * med, 0.004) and (ul.sum() if lo else uh.sum()) > 4:
            (ul if lo else uh)[w if lo else w - nl] = False
            dropped.append(f"{'lo' if lo else 'hi'}{w if lo else w - nl}:{res[w] * 1000:.1f}")
            continue
        return H, s, C, float(np.sqrt(np.mean(kept ** 2))), dropped


def _two_layer_best1(p_lo, x_lo, p_hi, x_hi):
    """_two_layer_fit without the ONE tip (of either layer) whose exclusion leaves the lowest rms over the kept tips (ft7c67
    CAL_REFIT).  Returns (H, s, C, rms of the kept tips, [dropped tip label]); subsets that fail to fit are skipped."""
    nl, nh = len(p_lo), len(p_hi)
    best = None
    for k in range(nl + nh):
        ul, uh = np.ones(nl, bool), np.ones(nh, bool)
        (ul if k < nl else uh)[k if k < nl else k - nl] = False
        try:
            H, s, C, rl, rh = _two_layer_fit(p_lo, x_lo, p_hi, x_hi, ul, uh)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        kept = np.r_[rl[ul], rh[uh]]
        rms = float(np.sqrt(np.mean(kept ** 2)))
        if np.isfinite(rms) and (best is None or rms < best[3]):
            res = (rl if k < nl else rh)[k if k < nl else k - nl]
            best = (H, s, C, rms, [f"{'lo' if k < nl else 'hi'}{k if k < nl else k - nl}:{res * 1000:.1f}"])
    if best is None:
        raise ValueError("no subset fits")
    return best


def _annulus_locate(img, img0, pm, h, seed, r_in, r_out, win, step):
    g0 = cv2.dilate(V.dark_yellow_mask(img0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    m = V.dark_yellow_mask(img) & ~g0
    vv, uu = np.nonzero(m)
    if len(uu) < 30:
        return None, 0.0
    xy = pm.xy(np.stack([uu, vv], 1).astype(float), np.full(len(uu), h))
    sel = (np.abs(xy[:, 0] - seed[0]) < win + r_out) & (np.abs(xy[:, 1] - seed[1]) < win + r_out)
    P = xy[sel]
    if len(P) < 30:
        return None, 0.0
    g = np.arange(-win, win + 1e-9, step)
    best, best_sc = None, -1e9
    for dx in g:
        d = P - (np.asarray(seed, float) + np.array([dx, 0.0]))
        r = np.hypot(d[:, 0][:, None], d[:, 1][:, None] - g[None, :])
        sc = np.count_nonzero((r >= r_in) & (r <= r_out), axis=0) - 2 * np.count_nonzero(r < r_in, axis=0)
        j = int(np.argmax(sc))
        if sc[j] > best_sc:
            best, best_sc = np.asarray(seed, float) + np.array([dx, g[j]]), float(sc[j])
    return best, best_sc


def state_digest(policy):
    h = hashlib.sha256()

    def put(v):
        if isinstance(v, np.ndarray):
            h.update(b"A" + str(v.dtype).encode() + str(v.shape).encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, dict):
            h.update(b"D%d" % len(v))
            for k in sorted(v, key=repr):
                put(k)
                put(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(b"L%d" % len(v))
            for x in v:
                put(x)
        elif isinstance(v, (set, frozenset)):
            h.update(b"S%d" % len(v))
            for x in sorted(v, key=repr):
                put(x)
        else:
            h.update(b"V" + repr(v).encode())
    put({k: v for k, v in vars(policy).items() if k not in ("tracker", "debug")})
    return h.hexdigest()


class TicTacToePolicy:
    budget = BUDGET

    def __init__(self, tracker=None, debug=False):
        self.tracker = tracker
        self.debug = bool(debug)
        self.reset()

    def reset(self):
        self.obs = None
        self.raw = None
        self.home = None
        self.hold = {}
        self.grip = {s: GRIP_OPEN for s in SIDES}
        self.gen = None
        self.qdown = {}
        self.samples = {s: {"high": [], "low": []} for s in SIDES}
        self.z_contact = {}
        self.plane = None
        self.keepout = None
        self.pm = None
        self.off = {}
        self.bias = {s: np.zeros(2) for s in SIDES}
        self.usable = set()
        self.last_side = None
        self.missed = []
        self.vlines = []
        self.board = None
        self.table_z = None
        self.own_home = None
        self.ring_r = None
        self.unreachable = []
        self.seeded = set()
        self.jaw_samples = {s: [] for s in SIDES}
        self.jaw_u = {s: [] for s in SIDES}
        self.tgt_off = {s: np.zeros(2) for s in SIDES}
        self.tgt_off["right"] = np.array(RIGHT_TGT_OFF0, float)
        self.land_fb = {s: [] for s in SIDES}
        self.placed = []
        self.my_cells = set()
        self.seen_xy = []
        self.relayed = []
        self.guard_trips = 0
        self.guard_mask = {}
        self.board_prior = None
        self.taken = 0
        self.turn = 0
        self.frames = 0
        self.audits = 0
        self.vdir = np.array([0.0, 1.0])
        self.vp = None
        self.notes_seen = set()
        self.wj = {}
        self.servo_stalled = False
        self.jaw_off = {s: None for s in SIDES}
        self.img0 = None
        self.img_turn = None
        self.board0 = None
        self.cal_refit = None
        self.cal_alt = None
        self._regrasping = False
        self._jaw_u_shadow = None
        self._jaw_u_gate_logged = None
        self.state = "init"
        self.note("init_state", {"sha256": state_digest(self)})


    @property
    def actions_used(self):
        return 0 if self.tracker is None else self.tracker.action_count

    def update_obs(self, obs):
        self.raw = obs or {}
        state = self.raw.get("state", {}) or {}
        vision = self.raw.get("vision", {}) or {}
        o = {"pose": {}, "grip": {}, "q": {}}
        for s in SIDES:
            p = state.get(f"{s}_ee_pose")
            o["pose"][s] = None if p is None else np.asarray(p, float).reshape(-1)[:7]
            g = state.get(f"{s}_ee_joint_state")
            o["grip"][s] = 1.0 if g is None else float(np.asarray(g, float).reshape(-1)[0])
            q = state.get(f"{s}_arm_joint_state")
            o["q"][s] = None if q is None else np.asarray(q, float).reshape(-1)
        cam = vision.get("cam_head") if isinstance(vision, dict) else None
        img, depth = None, None
        if isinstance(cam, dict):
            c = cam.get("color")
            if c is not None:
                img = np.asarray(c)[:, :, :3].astype(np.uint8)
            d = cam.get("depth")
            if d is not None:
                depth = np.asarray(d, dtype=np.float32)
                if depth.ndim == 3:
                    depth = depth[..., 0]
        o["img"] = img
        o["depth"] = depth
        o["wrist"] = {}
        for s in SIDES:
            wc = vision.get(f"cam_{s}_wrist") if isinstance(vision, dict) else None
            if isinstance(wc, dict) and wc.get("color") is not None:
                o["wrist"][s] = np.asarray(wc["color"])[:, :, :3].astype(np.uint8)
        self.obs = o
        if self.tracker is not None:
            self.tracker.tick()
        n = self.actions_used
        if "instruction" not in self.notes_seen:
            ins = self.raw.get("instruction")
            if ins is not None:
                self.notes_seen.add("instruction")
                self.note("instruction", str(ins if not isinstance(ins, (list, tuple)) else ins[0])[:500])
        if n in (1, 2, 100, 400, 800) or (self.audits == 0 and n > 0):
            self._audit(vision, n)

    def act(self):
        if self.obs is None or any(self.obs["pose"][s] is None for s in SIDES):
            return None
        if self.home is None:
            self.home = {s: self.obs["pose"][s].copy() for s in SIDES}
            self.hold = {s: self.home[s].copy() for s in SIDES}
            if self.obs["img"] is not None:
                self.img0 = self.obs["img"].copy()
            self.note("home", {s: self.home[s].round(4).tolist() for s in SIDES})
            self.note("cand", {"name": C.NAME, "reach": CALIB_MAX_REACH, "episode_isolated": True,
                               "opp_still_n": OPP_STILL_N, "opp_lag": OPP_LAG,
                               "aniso": BOARD_ANISO, "shift": BOARD_SHIFT, "fid": FID, "lines": BOARD_LINES, "prio": CELL_PRIO,
                               "ramp": [CARRY_RAMP, CARRY_VMAX, CARRY_ACC],
                               "aff": AFF_W, "settle": sorted(SETTLE_CELLS),
                               "nowait": MISS_NOWAIT, "recover": RECOVER, "plan": PLAN,
                               "tilt": [TILT_REGRASP, TILT_RATIO], "yaw": [YAW_ALIGN, YAW_MIN_D, YAW_MAX, YAW_ROT_JO], "relay": [RELAY, RELAY_GATE], "place_slip": [PLACE_SLIP, PLACE_SLIP_MIN], "handover": [HANDOVER, HANDOVER_ERR, HANDOVER_SIDE],
                               "hold_guard": [HOLD_GUARD, HOLD_GUARD_OV, HOLD_GUARD_N, list(HOLD_GUARD_RATIO),
                                              HOLD_GUARD_MIN_BUDGET, HOLD_GUARD_MAX]})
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

    def _audit(self, vision, n):
        """Record what the formal camera channels actually deliver to the policy."""
        self.audits += 1
        rec = {}
        for cam_name, cam in (vision or {}).items():
            if not isinstance(cam, dict):
                continue
            entry = {"keys": sorted(cam.keys())}
            d = cam.get("depth")
            if d is not None:
                d = np.asarray(d)
                v = d[np.isfinite(d)] if np.issubdtype(d.dtype, np.floating) else d.ravel()
                entry.update(dtype=str(d.dtype), shape=list(d.shape),
                             finite_frac=round(float(np.isfinite(d).mean()), 4) if d.size else 0.0,
                             positive_frac=round(float((d > 0).mean()), 4) if d.size else 0.0)
                if v.size:
                    entry.update(p1=round(float(np.percentile(v, 1)), 4), p50=round(float(np.percentile(v, 50)), 4),
                                 p99=round(float(np.percentile(v, 99)), 4))
            c = cam.get("color")
            if c is not None:
                c = np.asarray(c)
                entry["rgb_shape"] = list(c.shape)
                entry["rgb_dtype"] = str(c.dtype)
            rec[cam_name] = entry
        self.event("obs_audit", cams=rec, input_mode="rgbd" if self.obs.get("depth") is not None else "rgb")

    def save_frame(self, tag, overlay=None, depth=False):
        d = os.environ.get("NSA_TELEMETRY_DIR") or os.environ.get("WG_TELEMETRY_DIR")
        if not d or self.obs is None or self.obs["img"] is None or self.frames >= FRAME_LIMIT:
            return
        try:
            ep = getattr(self.tracker, "episode_tag", None) or "ep"
            out = os.path.join(d, "frames")
            os.makedirs(out, exist_ok=True)
            im = cv2.cvtColor(self.obs["img"], cv2.COLOR_RGB2BGR)
            if overlay is not None:
                im = overlay(im)
            cv2.imwrite(os.path.join(out, f"{ep}_{self.actions_used:04d}_{tag}.jpg"), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            if depth and self.obs["depth"] is not None:
                dm = np.nan_to_num(self.obs["depth"], nan=0.0, posinf=0.0, neginf=0.0)
                cv2.imwrite(os.path.join(out, f"{ep}_{self.actions_used:04d}_{tag}_depth_mm.png"),
                            np.clip(dm * 1000.0, 0, 65535).astype(np.uint16))
            self.frames += 1
        except Exception as exc:
            print(f"[ttt] frame save failed: {exc}")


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

    def elbow(self, s):
        """Joint 3 (elbow) of arm s from its joint-state observation (rad), or None."""
        q = (self.obs.get("q") or {}).get(s)
        return None if q is None or len(q) < 3 else float(q[2])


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
        return np.concatenate([cur[:3] + d, G.q_slerp(cur[3:], goal[3:], t)])

    def move(self, s, goal, max_step=TRANSIT_STEP, tol=0.004, rot_tol=4.0, max_actions=40, settle=False):
        """Servo arm ``s`` to ``goal``; the other arm holds.  Returns 'reached' / 'stalled' / 'timeout'."""
        goal = np.asarray(goal, float)
        self.hold[s] = goal.copy()
        stall, prev = 0, None
        for _ in range(max_actions):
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

    def move_ramped(self, s, goal, tol=0.006, max_actions=60, guard=None):
        """Carry with a trapezoidal step profile (step grows/shrinks by CARRY_ACC per action, <= CARRY_VMAX).

        A ring held at two points swings about the finger-contact line when the jaw is jerked; the
        constant-step carry starts and stops at full step.  Steps are commanded along the straight line
        from the current pose; stall/timeout handling as in ``move``.  ``guard`` (hold-check ring mask, see
        HOLD_GUARD): the carry stops where it is ("slipped") once the held ring has left its hold pose."""
        goal = np.asarray(goal, float)
        self.hold[s] = goal.copy()
        v, stall, prev = 0.0, 0, None
        low = 0
        for _ in range(max_actions):
            cur = self.pose(s)
            if guard is not None and self.obs["wrist"].get(s) is not None:
                ov = V.held_overlap(self.obs["wrist"][s], guard)
                low = low + 1 if ov < HOLD_GUARD_OV else 0
                if low >= HOLD_GUARD_N:
                    self.hold[s] = cur.copy()
                    self.event("guard_trip", side=s, where="carry", overlap=round(ov, 3),
                               err=round(float(np.linalg.norm(goal[:3] - cur[:3])), 4))
                    return "slipped"
            d = goal[:3] - cur[:3]
            err = float(np.linalg.norm(d))
            if err <= tol:
                return "reached"
            moved = None if prev is None else float(np.linalg.norm(cur[:3] - prev[:3]))
            if moved is not None and moved < 0.0008:
                stall += 1
                if stall >= 4:
                    self.event("stall", side=s, goal=goal[:3].round(4), err=round(err, 4), ramped=True)
                    return "stalled"
            else:
                stall = 0
            prev = cur.copy()
            v_brake = math.sqrt(2.0 * CARRY_ACC * err)
            v = min(CARRY_VMAX, v + CARRY_ACC, v_brake, err)
            v = max(v, 0.002)
            yield self._action({s: self._step_toward(s, goal, v)})
        return "timeout"

    def move_both(self, goals, max_step=TRANSIT_STEP, tol=0.008, rot_tol=5.0, max_actions=30):
        goals = {s: np.asarray(g, float) for s, g in goals.items()}
        for s, g in goals.items():
            self.hold[s] = g.copy()
        prev = None
        still = 0
        for _ in range(max_actions):
            errs = {s: (float(np.linalg.norm(goals[s][:3] - self.pose(s)[:3])),
                        G.q_angle_deg(self.pose(s)[3:], goals[s][3:])) for s in goals}
            if all(e <= tol and r <= rot_tol for e, r in errs.values()):
                return "reached"
            cur = {s: self.pose(s).copy() for s in goals}
            if prev is not None and all(np.linalg.norm(cur[s][:3] - prev[s][:3]) < 0.0008 for s in goals):
                still += 1
                if still >= 4:
                    self.event("stall_both", errs={s: [round(e, 4), round(r, 1)] for s, (e, r) in errs.items()})
                    return "stalled"
            else:
                still = 0
            prev = cur
            yield self._action({s: self._step_toward(s, goals[s], max_step) for s in goals})
        return "timeout"

    def wait(self, n=1):
        for _ in range(n):
            yield self._action({})

    def _idle(self):
        while True:
            yield self._action({})


    def inward(self, s):
        return 1.0 if s == "left" else -1.0

    def home_offset(self, s, fwd, inward, up):
        h = self.home[s]
        return np.array([h[0] + self.inward(s) * inward, h[1] + fwd, h[2] + up])

    def quat_for(self, s, pitch):
        return G.down_quat(self.home[s][3:], pitch)

    def ee_for_tip(self, s, tip_xyz):
        b = self.bias[s]
        ee = np.asarray(tip_xyz, float) + self.off[s] - np.array([b[0], b[1], 0.0])
        return np.concatenate([ee, self.qdown[s]])

    def tip_of(self, s, pose=None):
        if s not in self.off:
            return None
        p = self.pose(s) if pose is None else pose
        b = self.bias[s]
        return p[:3] - self.off[s] + np.array([b[0], b[1], 0.0])

    def view_pose(self, s, q=None):
        p = self.home_offset(s, 0.0, -VIEW_OUT, VIEW_UP)
        q = self.qdown.get(s, self.quat_for(s, 90.0)) if q is None else q
        return np.concatenate([p, q])


    def start_view(self):
        """Lift both arms, swing them outward and pitch them down: the steepest pitch the arms follow."""
        self.phase("start_view")
        for s in SIDES:
            self.grip[s] = GRIP_CLOSED
        lift = {s: np.concatenate([self.home[s][:3] + [0, 0, VIEW_UP], self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(lift, max_actions=8)
        pending = list(SIDES)
        for pitch in PITCHES:
            goals = {s: self.view_pose(s, self.quat_for(s, pitch)) for s in pending}
            yield from self.move_both(goals, max_actions=16)
            yield self._action({})
            for s in list(pending):
                err = G.q_angle_deg(self.pose(s)[3:], goals[s][3:])
                self.event("pitch_try", side=s, pitch=pitch, rot_err=round(err, 1))
                if err <= 6.0:
                    self.qdown[s] = goals[s][3:].copy()
                    self.note(f"pitch_{s}", pitch)
                    pending.remove(s)
            if not pending:
                return True
        return False

    def fit_table(self):
        """Table plane (lifted pixel coordinates) and the keep-out mask of things standing on it."""
        depth = self.obs["depth"]
        if depth is None:
            return False
        pl, inl, above = V.table_plane_mask(depth)
        if pl is None:
            return False
        self.plane = pl
        self.keepout = cv2.dilate(above.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        self.event("table_plane", inlier_frac=round(float(inl.mean()), 3), above_frac=round(float(above.mean()), 4))
        return True

    def ray_clear(self, px, length=None):
        """True if nothing stands below ``px`` along the image direction of 'down'."""
        if self.keepout is None:
            return True
        h, w = self.keepout.shape
        if length is None:
            drops = [float(np.linalg.norm(lo["px"] - hi["px"])) for s_ in SIDES
                     for hi, lo in self.pairs(s_)]
            length = int(1.3 * max(drops)) + 6 if drops else int(0.15 * h)
        for k in range(0, length, 3):
            q = np.asarray(px, float) + V.down_dir(px, self.vp, self.vdir) * k
            iy, ix = int(q[1]), int(q[0])
            if 0 <= iy < h and 0 <= ix < w and self.keepout[iy, ix]:
                return False
        return True

    def capture_tip(self, s, expect=None):
        """Open the fingers of a still arm; the changed pixels mark the fingers.

        Returns {"px", "d", "area"} for the fingertip end of the blob (along the
        image direction of 'down'), or None.  The gripper reading in the
        observation is the commanded value, so only the image tells.
        """
        img_a, dep_a = self.obs["img"], self.obs["depth"]
        self.grip[s] = GRIP_OPEN
        yield self._action({})
        yield self._action({})
        img_b, dep_b = self.obs["img"], self.obs["depth"]
        self.grip[s] = GRIP_CLOSED
        yield self._action({})
        if img_a is None or img_b is None:
            return None
        if TIP_RGB_MASK:
            blobs = V.toggle_blobs(img_a, img_b)
        else:
            blobs = V.toggle_blobs(img_a, img_b, dep_a, dep_b)
        if expect is not None:
            cands = [b for b in blobs if np.linalg.norm(b["centroid"] - expect) < 80.0]
        else:
            mid = img_a.shape[1] / 2.0
            cands = [b for b in blobs if (b["centroid"][0] < mid) == (s == "left")]
        if not cands:
            return None
        b = cands[0]
        pix = np.concatenate([c["pix"] for c in blobs
                              if c is b or np.linalg.norm(c["centroid"] - b["centroid"]) < 60.0])
        pix_all = None
        if TIP_DARK:
            g = np.minimum(img_a.astype(np.float32).mean(axis=2), img_b.astype(np.float32).mean(axis=2))
            keep = g[pix[:, 1].astype(int), pix[:, 0].astype(int)] < TIP_DARK_MAX
            if keep.sum() >= max(12, TIP_DARK_MIN_FRAC * len(pix)) and not keep.all():
                pix_all, pix = pix, pix[keep]
        rec = {"pix": pix, "area": int(len(pix)), "dcrop": None}
        if dep_a is not None and dep_b is not None:
            h, w = dep_a.shape
            x0, y0 = max(int(pix[:, 0].min()) - 6, 0), max(int(pix[:, 1].min()) - 6, 0)
            x1, y1 = min(int(pix[:, 0].max()) + 7, w), min(int(pix[:, 1].max()) + 7, h)
            rec["dcrop"] = (x0, y0, dep_a[y0:y1, x0:x1].copy(), dep_b[y0:y1, x0:x1].copy())
        self._tip_from(rec)
        if pix_all is not None:
            rec["px_all"] = np.array(self._tip_from({"pix": pix_all, "area": int(len(pix_all)), "dcrop": None})["px"], float)
            rec["area_all"] = int(len(pix_all))
        if VP_GUARD:
            rec["px_raw"] = np.array(rec["px"], float)
        return rec

    def _tip_from(self, rec):
        """Jaw-centre tip pixel, finger count and tip depth of a capture, with the local 'down' direction."""
        pix = rec["pix"]
        vd = V.down_dir(pix.mean(axis=0), self.vp, self.vdir)
        tip, nfing = V.jaw_tip(pix, vd)
        d = None
        if rec["dcrop"] is not None:
            x0, y0, da, db = rec["dcrop"]
            mask = np.zeros(da.shape, bool)
            mask[pix[:, 1].astype(int) - y0, pix[:, 0].astype(int) - x0] = True
            d = V.tip_depth(tip - [x0, y0], mask, da, db)
        rec.update(px=tip, d=d, fingers=nfing)
        return rec

    def pairs(self, s):
        """(hover, contact) samples taken at the same end-effector xy."""
        return [(h, h["pair"]) for h in self.samples[s]["high"] if "pair" in h]

    def update_vp(self):
        """Vanishing point of the measured hover->contact pixel lines (the image of 'down')."""
        p0, seg = [], []
        for s_ in SIDES:
            for hi, lo in self.pairs(s_):
                p0.append(hi["px"])
                seg.append(lo["px"] - hi["px"])
        if len(p0) < 3:
            return None
        vp, keep = V.vanishing_point(p0, seg)
        if vp is not None:
            self.vp = vp
        return vp, int(keep.sum()), len(p0)

    def refine_tips(self, rounds=2):
        """Re-extract every stored tip with the local 'down' direction, re-estimating the vanishing point."""
        for r in range(rounds):
            out = self.update_vp()
            if out is None or out[0] is None:
                self.event("vp_fit", round=r, vp=None)
                return
            vp, nk, n = out
            for s_ in SIDES:
                for lay in ("high", "low"):
                    for p in self.samples[s_][lay]:
                        self._tip_from(p["cap"])
                        p["px"], p["d"] = p["cap"]["px"], p["cap"]["d"]
            fing = [p["cap"]["fingers"] for s_ in SIDES for lay in ("high", "low") for p in self.samples[s_][lay]]
            self.event("vp_fit", round=r, vp=np.round(vp, 1), lines_kept=nk, lines=n,
                       two_finger=int(sum(f == 2 for f in fing)), captures=len(fing))
        if VP_GUARD:
            self._vp_guard()
        self.event("calib_refined", pts={s_: [{"xy": np.round(hi["xy"], 4), "px_hi": np.round(hi["px"], 1),
                                               "px_lo": np.round(lo["px"], 1)}
                                              for hi, lo in self.pairs(s_)]
                                         for s_ in SIDES})

    def _vp_guard(self):
        """VP_GUARD: refine_tips moved a tip more than VP_GUARD_PX from its capture (the vanishing point ran away): every
        tip is re-extracted once with VP_GUARD_VP, kept only if then no tip moves more than VP_GUARD_PX."""
        caps = [p["cap"] for s_ in SIDES for lay in ("high", "low") for p in self.samples[s_][lay] if "px_raw" in p["cap"]]
        if not caps:
            return
        moved = max(float(np.linalg.norm(c["px"] - c["px_raw"])) for c in caps)
        if moved <= VP_GUARD_PX:
            return
        vp_run = self.vp
        saved = [(c, c["px"], c["d"], c["fingers"]) for c in caps]
        self.vp = np.array(VP_GUARD_VP, float)
        for c in caps:
            self._tip_from(c)
        moved_nom = max(float(np.linalg.norm(c["px"] - c["px_raw"])) for c in caps)
        kept = moved_nom <= VP_GUARD_PX
        if kept:
            for s_ in SIDES:
                for lay in ("high", "low"):
                    for p in self.samples[s_][lay]:
                        p["px"], p["d"] = p["cap"]["px"], p["cap"]["d"]
        else:
            self.vp = vp_run
            for c, px, d, f in saved:
                c.update(px=px, d=d, fingers=f)
        self.event("vp_guard", vp_run=None if vp_run is None else np.round(vp_run, 1), moved_px=round(moved, 1),
                   moved_nominal_px=round(moved_nom, 1), kept=bool(kept))

    def probe_contact(self, s, xy):
        """Descend at xy until the reported pose stops following; returns the contact end-effector z or None."""
        q = self.qdown[s]
        self.phase("probe", side=s, xy=np.round(xy, 4))
        still = 0
        for _ in range(30):
            cur = self.pose(s)
            yield self._action({s: np.array([xy[0], xy[1], cur[2] - 0.015, *q])})
            still = still + 1 if cur[2] - self.pose(s)[2] < 0.004 else 0
            if still >= 2:
                break
        else:
            self.event("contact_not_found", side=s)
            return None
        z0 = float(self.pose(s)[2])
        yield from self.move(s, np.array([xy[0], xy[1], z0 + 0.012, *q]), max_step=0.012, tol=0.002, max_actions=4)
        still = 0
        for _ in range(12):
            cur = self.pose(s)
            yield self._action({s: np.array([xy[0], xy[1], cur[2] - 0.004, *q])})
            still = still + 1 if cur[2] - self.pose(s)[2] < 0.0015 else 0
            if still >= 2:
                break
        z = float(self.pose(s)[2])
        self.event("contact", side=s, z=round(z, 4), coarse=round(z0, 4))
        return z

    def calib_order(self):
        """Grid candidates, farthest-point order (spread first)."""
        pts = list(CALIB_GRID)
        out = [min(pts, key=lambda p: (p[0] - 0.24) ** 2 + (p[1] - 0.12) ** 2)]
        while len(out) < len(pts):
            rest = [p for p in pts if p not in out]
            out.append(max(rest, key=lambda p: min((p[0] - o[0]) ** 2 + (p[1] - o[1]) ** 2 for o in out)))
        return out

    def calib_points(self, s):
        """Calibration candidates for arm s: calib_order(); with CAL_ORDER the CALIB_PREFER points first while each one
        is accepted, and after the first one that is not, calib_order() itself (points already tried left out)."""
        base = self.calib_order()
        if not CAL_ORDER:
            yield from base
            return
        tried = []
        for p in CALIB_PREFER:
            if p not in base:
                continue
            n0 = len(self.samples[s]["low"])
            tried.append(p)
            yield p
            if len(self.samples[s]["low"]) == n0:
                self.event("cal_order_fallback", side=s, at=list(p), accepted=n0)
                break
        for p in base:
            if p not in tried:
                yield p

    def predict_px(self, s, xy):
        pts = self.samples[s]["high"]
        if len(pts) < 4:
            return None
        H, _ = G.fit_homography([p["xy"] for p in pts], [p["px"] for p in pts])
        return None if H is None else G.map_points(H, [xy])[0]

    def calibrate_arm(self, s):
        """Fingertip pixels at hover height and just above the table, at a few end-effector xy positions."""
        self.phase("calibrate", side=s)
        self.grip[s] = GRIP_CLOSED
        q = self.qdown[s]
        hz = self.home[s][2] + HIGH_UP
        done, tried = 0, 0
        start = self.actions_used
        stalled_reach = []
        for fwd, inw in self.calib_points(s):
            if done >= N_CALIB or tried >= N_CALIB + 7 or self.actions_used - start > CALIB_ARM_ACTIONS:
                break
            reach = float(np.linalg.norm(self.home_offset(s, fwd, inw, 0.0)[:2] - self.home[s][:2]))
            if stalled_reach and reach >= min(stalled_reach):
                self.event("calib_skip", side=s, xy=np.round(self.home_offset(s, fwd, inw, 0.0)[:2], 4),
                           why="beyond_stalled_reach", reach=round(reach, 3))
                continue
            xy = self.home_offset(s, fwd, inw, 0.0)[:2]
            pred = self.predict_px(s, xy)
            if pred is not None and not self.ray_clear(pred):
                self.event("calib_skip", side=s, xy=np.round(xy, 4), why="predicted_blocked")
                continue
            tried += 1
            st = yield from self.move(s, np.array([xy[0], xy[1], hz, *q]), tol=0.006, max_actions=25, settle=True)
            if st != "reached":
                self.event("calib_skip", side=s, xy=np.round(xy, 4), why=st)
                if st == "stalled":
                    stalled_reach.append(reach)
                continue
            hi = yield from self.capture_tip(s, expect=pred)
            ee_hi = self.pose(s).copy()
            if hi is None:
                self.event("calib_skip", side=s, xy=np.round(xy, 4), why="tip_not_found_high")
                continue
            if not self.ray_clear(hi["px"]):
                self.event("calib_skip", side=s, xy=np.round(xy, 4), why="blocked", px=np.round(hi["px"], 1))
                continue
            self.samples[s]["high"].append({"px": hi["px"], "xy": ee_hi[:2], "z": ee_hi[2], "d": hi["d"], "cap": hi})
            if s not in self.z_contact:
                zc = yield from self.probe_contact(s, xy)
                if zc is None:
                    yield from self.move(s, np.array([xy[0], xy[1], hz, *q]), max_actions=8)
                    continue
                self.z_contact[s] = zc
            low = np.array([xy[0], xy[1], self.z_contact[s] + LOW_DZ, *q])
            yield from self.move(s, low, max_step=DESCEND_STEP * 2, tol=0.003, max_actions=15, settle=True)
            lo = None
            if self.pose(s)[2] <= self.z_contact[s] + LOW_DZ + 0.006:
                lo = yield from self.capture_tip(s, expect=hi["px"])
            ee_lo = self.pose(s).copy()
            yield from self.move(s, np.array([xy[0], xy[1], hz, *q]), max_actions=10)
            if lo is None:
                self.event("calib_skip", side=s, xy=np.round(xy, 4), why="tip_not_found_low")
                continue
            self.samples[s]["low"].append({"px": lo["px"], "xy": ee_lo[:2], "z": ee_lo[2], "d": lo["d"], "cap": lo})
            self.samples[s]["high"][-1]["pair"] = self.samples[s]["low"][-1]
            seg = lo["px"] - hi["px"]
            if np.linalg.norm(seg) > 8.0:
                self.vlines.append(seg / np.linalg.norm(seg))
                self.vdir = np.mean(self.vlines, axis=0)
                self.vdir /= np.linalg.norm(self.vdir)
            self.update_vp()
            done += 1
            self.event("calib_point", side=s, xy=np.round(ee_lo[:2], 4), px_hi=np.round(hi["px"], 1),
                       px_lo=np.round(lo["px"], 1), d_hi=None if hi["d"] is None else round(hi["d"], 4),
                       area=[hi["area"], lo["area"]], fingers=[hi["fingers"], lo["fingers"]],
                       px_hi_all=None if "px_all" not in hi else np.round(hi["px_all"], 1),
                       px_lo_all=None if "px_all" not in lo else np.round(lo["px_all"], 1),
                       area_all=[hi.get("area_all"), lo.get("area_all")])
        return done

    def fit_maps(self):
        """Per-arm two-layer maps, shared depth->height gain, and the arm-to-arm offset."""
        maps, info = {}, {}
        self.refine_tips()
        for s in SIDES:
            if s not in self.z_contact:
                continue
            lo, hi = self.samples[s]["low"], self.samples[s]["high"]
            if len(lo) < N_CALIB_MIN or len(hi) < N_CALIB_MIN:
                info[s] = {"n_low": len(lo), "n_high": len(hi)}
                continue
            Hl, rl, kl = G.fit_homography_robust([p["px"] for p in lo], [p["xy"] for p in lo],
                                                 min_keep=N_CALIB_MIN, max_rms=0.006)
            Hh, rh, kh = G.fit_homography_robust([p["px"] for p in hi], [p["xy"] for p in hi],
                                                 min_keep=N_CALIB_MIN, max_rms=0.015)
            info[s] = {"n_low": len(lo), "n_high": len(hi), "rms_low_mm": None if rl is None else round(rl * 1000, 2),
                       "rms_high_mm": None if rh is None else round(rh * 1000, 2),
                       "z_contact": round(self.z_contact[s], 4)}
            if (Hl is None or Hh is None) and CAL_REFIT and self.cal_refit is None and \
                    [x for x in SIDES if x in self.z_contact] == [s]:
                Hl, Hh = self._cal_refit_fit(s, lo, hi, info[s])
            elif Hl is not None and Hh is not None and CAL_SUSPECT and self.cal_refit is None and rl >= CAL_SUSPECT_RMS \
                    and [x for x in SIDES if x in self.z_contact] == [s]:
                self._cal_suspect_fit(s, lo, hi, info[s])
            if Hl is None or Hh is None:
                continue
            h_lo = float(np.median([p["z"] for p in lo])) - self.z_contact[s]
            h_hi = float(np.median([p["z"] for p in hi])) - self.z_contact[s]
            maps[s] = (Hl, h_lo, Hh, h_hi)
        kpx, kval = [], []
        for s in maps:
            for p in self.samples[s]["high"]:
                if p["d"] is None:
                    continue
                dt = V.plane_depth(self.plane, p["px"][0], p["px"][1])
                if np.isfinite(dt) and dt - p["d"] > 0.01:
                    kpx.append(p["px"])
                    kval.append((p["z"] - self.z_contact[s]) / (dt - p["d"]))
        if kval:
            kval = np.array(kval)
            med = float(np.median(kval))
            ok = np.abs(kval - med) < 0.3 * abs(med)
            k_aff = G.fit_affine2(np.array(kpx)[ok], kval[ok][:, None])
        else:
            k_aff = None
        self.event("calib_fit", arms=info, k=None if not kval.__len__() else np.round(np.asarray(kval), 3),
                   k_aff=None if k_aff is None else np.round(k_aff, 6))
        self.note("calib", {"arms": info, "rms": max([v.get("rms_low_mm") or 0 for v in info.values()] + [0]) / 1000})
        if not maps or k_aff is None:
            return False
        pms = {s: G.PlaneMap(*maps[s], k_aff, self.plane, 0.0) for s in maps}
        base = "left" if "left" in pms else "right"
        self.pm = pms[base]
        self.off[base] = np.array([0.0, 0.0, self.z_contact[base]])
        self.usable = {base}
        for o in pms:
            if o == base:
                continue
            h, w = self.obs["depth"].shape
            vv, uu = np.mgrid[h // 4:h:12, 0:w:12]
            px = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
            keep = ~self.keepout[px[:, 1].astype(int), px[:, 0].astype(int)]
            px = px[keep]
            dxy = np.concatenate([pms[o].xy(px, hh) - pms[base].xy(px, hh) for hh in (0.0, 0.03)])
            d = np.median(dxy, axis=0)
            spread = float(np.percentile(np.linalg.norm(dxy - d, axis=1), 90))
            self.event("arm_offset", base=base, other=o, dxy=np.round(d, 4), p90_spread_mm=round(spread * 1000, 1))
            if spread < 0.01:
                self.off[o] = np.array([d[0], d[1], self.z_contact[o]])
                self.usable.add(o)
        self.note("calib_maps", {"base": base, "usable": sorted(self.usable),
                                 "off": {s: np.round(v, 4).tolist() for s, v in self.off.items()}})
        return True

    def _cal_refit_fit(self, side, lo, hi, info):
        """CAL_REFIT: the two-layer refit of the arm's own calibration tips without the best single excluded tip
        (_two_layer_best1; lo / hi: its low / hover samples).
        Returns (H_low, H_high) when the fit is finite, has 0 < s < 1 and its kept-tip rms is <= CAL_REFIT_RMS, else
        (None, None); sets self.cal_refit to 'used' / 'rejected' and logs the event cal_refit."""
        why = None
        try:
            H, sc, cg, rms, dropped = _two_layer_best1([p["px"] for p in lo], [p["xy"] for p in lo],
                                                       [p["px"] for p in hi], [p["xy"] for p in hi])
            ok = bool(np.all(np.isfinite(H)) and np.isfinite(sc) and np.all(np.isfinite(cg)) and np.isfinite(rms))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            ok, why = False, f"fit: {str(exc)[:80]}"
        use = ok and rms <= CAL_REFIT_RMS and 0.0 < sc < 1.0
        self.cal_refit = "used" if use else "rejected"
        self.event("cal_refit", side=side, used=bool(use), why=why, rms_mm=round(rms * 1000, 2) if ok else None,
                   dropped=dropped if ok else None, s=round(sc, 4) if ok else None, c=np.round(cg, 4) if ok else None,
                   first_fit_mm=[info.get("rms_low_mm"), info.get("rms_high_mm")])
        if not use:
            return None, None
        return H, np.array([[sc, 0.0, (1.0 - sc) * cg[0]], [0.0, sc, (1.0 - sc) * cg[1]], [0.0, 0.0, 1.0]]) @ H

    def _cal_suspect_fit(self, side, lo, hi, info):
        """CAL_SUSPECT: the best-single-exclusion refit of a passing but suspect fit as a second candidate map (self.cal_alt),
        under CAL_REFIT's fit gates; sets self.cal_refit to 'suspect' (candidate kept) or 'suspect_none' and logs
        cal_suspect_fit."""
        why = None
        try:
            H, sc, cg, rms, dropped = _two_layer_best1([p["px"] for p in lo], [p["xy"] for p in lo],
                                                       [p["px"] for p in hi], [p["xy"] for p in hi])
            ok = bool(np.all(np.isfinite(H)) and np.isfinite(sc) and np.all(np.isfinite(cg)) and np.isfinite(rms))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            ok, why = False, f"fit: {str(exc)[:80]}"
        use = ok and rms <= CAL_REFIT_RMS and 0.0 < sc < 1.0
        self.cal_refit = "suspect" if use else "suspect_none"
        if use:
            self.cal_alt = (H, np.array([[sc, 0.0, (1.0 - sc) * cg[0]], [0.0, sc, (1.0 - sc) * cg[1]], [0.0, 0.0, 1.0]]) @ H)
        self.event("cal_suspect_fit", side=side, candidate=bool(use), why=why, rms_mm=round(rms * 1000, 2) if ok else None,
                   dropped=dropped if ok else None, s=round(sc, 4) if ok else None, first_fit_mm=[info.get("rms_low_mm"),
                                                                                   info.get("rms_high_mm")])

    def _board_offset(self, tag):
        """CAL_SUSPECT: distance (m) of the current map's grid-line board centre from CAL_REFIT_BOARD_C on the current frame, or
        None when no grid-line board is parsed; everything observe() wrote is restored.  Returns (distance, board dict)."""
        keep = {k: getattr(self, k) for k in ("board", "board0", "board_prior", "own_home", "ring_r", "table_z",
                                              "seen_xy", "frames")}
        sc = self.observe(tag)
        b = self.board
        off = None
        if sc is not None and b is not None and b.pitch_source == "lines":
            off = float(np.linalg.norm(np.asarray(b.center, float)[:2] - np.asarray(CAL_REFIT_BOARD_C)))
        bd = None if b is None else b.as_dict()
        for k, v in keep.items():
            setattr(self, k, v)
        return off, bd

    def _cal_suspect_select(self):
        """CAL_SUSPECT: keep the per-layer map or switch to the refit candidate (see CAL_SUSPECT_MARGIN); zero actions."""
        pm_pl = self.pm
        off_pl, b_pl = self._board_offset("cal_suspect_pl")
        self.pm = G.PlaneMap(self.cal_alt[0], pm_pl.h_low, self.cal_alt[1], pm_pl.h_high, pm_pl.k_aff, pm_pl.plane,
                             pm_pl.z_table)
        off_rf, b_rf = self._board_offset("cal_suspect_rf")
        use = off_rf is not None and off_rf <= CAL_REFIT_BOARD_TOL and (off_pl is None or off_rf <= off_pl - CAL_SUSPECT_MARGIN)
        if not use:
            self.pm = pm_pl
        self.cal_refit = "suspect_used" if use else "suspect_kept"
        self.event("cal_suspect", used=bool(use), off_per_layer_mm=None if off_pl is None else round(off_pl * 1000, 1),
                   off_refit_mm=None if off_rf is None else round(off_rf * 1000, 1), board_per_layer=b_pl, board_refit=b_rf)

    def _cal_refit_check(self):
        """CAL_REFIT: zero-action check of a refit map on the current head frame (the calibrated arm at its view pose):
        the frame must parse a board from the gold grid lines (pitch_source 'lines') whose centre lies within
        CAL_REFIT_BOARD_TOL of CAL_REFIT_BOARD_C.  Everything observe() wrote is
        restored, so scene0 parses as in any episode; a failed check also undoes fit_maps (pm / off / usable), so the
        ft7c61 fallback runs from the same state as after a failed first fit.  Returns True when the map is kept."""
        keep = {k: getattr(self, k) for k in ("board", "board0", "board_prior", "own_home", "ring_r", "table_z",
                                              "seen_xy", "frames")}
        sc = self.observe("cal_refit_check")
        b = self.board
        off = None if b is None else float(np.linalg.norm(np.asarray(b.center, float)[:2] - np.asarray(CAL_REFIT_BOARD_C)))
        ok = bool(sc is not None and b is not None and b.pitch_source == "lines" and off <= CAL_REFIT_BOARD_TOL)
        self.event("cal_refit_check", ok=ok, board=None if b is None else b.as_dict(),
                   board_off_mm=None if off is None else round(off * 1000, 1))
        for k, v in keep.items():
            setattr(self, k, v)
        if not ok:
            self.pm, self.off, self.usable = None, {}, set()
            self.cal_refit = "rejected"
        return ok


    def observe(self, tag):
        """Parse the current head frame in the working frame.  Returns the scene dict or None."""
        img, depth = self.obs["img"], self.obs["depth"]
        if depth is None or self.pm is None:
            return None
        P, valid = self.pm.points(depth)
        if HF_MAXH:
            valid = valid & (P[..., 2] < HF_MAXH_Z)
        tab = valid & (np.abs(P[..., 2]) < 0.004)
        xy = P[..., :2][tab]
        if len(xy) < 500:
            self.event("no_table", tag=tag, n=int(len(xy)))
            return None
        lo = np.percentile(xy, 1, axis=0)
        hi = np.percentile(xy, 99, axis=0)
        hf = V.Heightfield(P, valid, img, (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])))
        excl = [t for t in (self.tip_of(s) for s in SIDES) if t is not None]
        sc = V.parse_scene(hf, exclude_xy=excl, footprint_centre=RING_FOOTPRINT, table_bump=TABLE_BUMP,
                           tall_split=TALL_SPLIT)
        if self.board is None and sc["board"] is not None:
            self.board = sc["board"]
            self._board_prior()
        elif sc["board"] is not None and self.board is not None:
            if np.linalg.norm(sc["board"].center - self.board.center) > 0.03:
                self.event("board_moved", old=self.board.as_dict(), new=sc["board"].as_dict())
        if sc["table_z"] is not None:
            self.table_z = sc["table_z"]
        self._classify(sc)
        if FID and self._fid_refine(sc, tag):
            self._classify(sc)
        if "placed" not in tag:
            self.seen_xy = [np.asarray(p["xy"], float).copy() for p in sc["pieces"]]
        self.event("scene", tag=tag, table_z=None if sc["table_z"] is None else round(sc["table_z"], 4),
                   tilt_mrad=sc.get("table_tilt_mrad"),
                   board=None if self.board is None else self.board.as_dict(),
                   pieces=[{"xy": np.round(p["xy"], 4).tolist(), "h": round(p["height"], 4),
                            "a": round(p["area_cm2"], 2), "on": p["on_board"], "own": p.get("own"),
                            "cell": p.get("cell"), "rgb": None if p["rgb"] is None else np.round(p["rgb"]).tolist()}
                           for p in sc["pieces"]])
        self.save_frame(tag, overlay=self._overlay(sc), depth=tag in ("scene0", "final"))
        return sc

    def _board_prior(self):
        b = self.board
        self.board0 = {"center": b.center.copy(), "pitch": b.pitch, "size": np.asarray(b.size, float).copy()}
        if BOARD_ANISO:
            b.pitch_x, b.pitch_y = float(b.size[0]) / 3.0, float(b.size[1]) / 3.0
            if not (0.87 < b.pitch_y / b.pitch_x < 1.15):
                b.pitch_x = b.pitch_y = None
        ax, ay = b.axes
        lines = None
        try:
            h_top = float(b.top_z - (self.table_z or 0.0))
            lines, npx = V.grid_lines(self.obs["img"], self.pm, b, h_top) if self.pm is not None else (None, 0)
            self.event("grid_lines", ok=lines is not None, n_px=npx,
                       a_mm=None if lines is None else [round(v * 1000, 1) for v in lines["a"]],
                       b_mm=None if lines is None else [round(v * 1000, 1) for v in lines["b"]])
        except Exception as exc:
            self.event("grid_lines", ok=False, err=str(exc)[:200])
        if BOARD_LINES and lines is not None:
            (a0, a1), (b0, b1) = lines["a"], lines["b"]
            pa, pb = a1 - a0, b1 - b0
            fp = np.asarray(b.size, float) / 3.0
            if 0.85 * fp[0] < pa < 1.15 * fp[0] and 0.85 * fp[1] < pb < 1.15 * fp[1]:
                b.center = b.center + 0.5 * (a0 + a1) * ax + 0.5 * (b0 + b1) * ay
                b.pitch_x, b.pitch_y = float(pa), float(pb)
                b.pitch_source = "lines"
            else:
                self.event("grid_lines_reject", pa=round(pa, 4), pb=round(pb, 4), fp=np.round(fp, 4))
                b.center = b.center + BOARD_SHIFT[0] * ax + BOARD_SHIFT[1] * ay
        else:
            b.center = b.center + BOARD_SHIFT[0] * ax + BOARD_SHIFT[1] * ay
        self.board_prior = {"center": b.center.copy(), "pxy": np.array(b.pitches(), float)}
        self.event("board_prior", board=b.as_dict(), shift_mm=[round(v * 1000, 1) for v in BOARD_SHIFT])

    def _fid_refine(self, sc, tag):
        """Refit board centre and per-axis pitch to the opponent's pieces (they sit on true cell centres).

        Opponent pieces: on-board pieces nearest to a cell we did not release into.  Per board axis a
        regularised least-squares fit of (offset, pitch) to their grid coordinates, prior = footprint
        model (offset sigma FID_SIG_C, pitch sigma FID_SIG_P), measurement sigma FID_SIG_M."""
        b = self.board
        if b is None or getattr(self, "board_prior", None) is None:
            return False
        ax, ay = b.axes
        fids = {}
        for p in sc["pieces"]:
            if not p["on_board"]:
                continue
            k, dist = b.nearest_cell(p["xy"])
            if k in self.my_cells or dist > 0.4 * b.pitch:
                continue
            if k not in fids or dist < fids[k][1]:
                fids[k] = (np.asarray(p["xy"], float), dist)
        if not fids:
            return False
        c0, (px0, py0) = self.board_prior["center"], self.board_prior["pxy"]
        new = []
        for axis, p0, idx in ((ax, px0, lambda k: k % 3 - 1), (ay, py0, lambda k: k // 3 - 1)):
            o0 = float(c0 @ axis)
            A, y = [], []
            for k, (xy, _) in fids.items():
                A.append([1.0, idx(k)])
                y.append(float(xy @ axis))
            A = np.array(A) / FID_SIG_M
            y = np.array(y) / FID_SIG_M
            A = np.vstack([A, [1.0 / FID_SIG_C, 0.0], [0.0, 1.0 / FID_SIG_P]])
            y = np.concatenate([y, [o0 / FID_SIG_C, p0 / FID_SIG_P]])
            sol, *_ = np.linalg.lstsq(A, y, rcond=None)
            new.append(sol)
        (oa, pa), (ob, pb) = new
        if not (0.8 * px0 < pa < 1.2 * px0 and 0.8 * py0 < pb < 1.2 * py0):
            self.event("fid_reject", pa=round(pa, 4), pb=round(pb, 4))
            return False
        old = b.cells()
        b.center = oa * ax + ob * ay
        b.pitch_x, b.pitch_y = float(pa), float(pb)
        b.pitch_source = f"fid{len(fids)}"
        shift = np.linalg.norm(b.cells() - old, axis=1)
        self.event("fid_refine", tag=tag, n=len(fids), cells=sorted(fids), center=np.round(b.center, 4),
                   pxy=[round(pa, 4), round(pb, 4)], max_shift_mm=round(float(shift.max()) * 1000, 1))
        return True

    def _classify(self, sc):
        b = self.board
        for p in sc["pieces"]:
            p["cell"] = None
            if b is not None and p["on_board"]:
                k, dist = b.nearest_cell(p["xy"])
                if dist < 0.45 * b.pitch:
                    p["cell"] = k
                    p["cell_err"] = dist
        table = [p for p in sc["pieces"] if not p["on_board"]]
        if self.own_home is None and b is not None and table and self.home is not None:
            a_, b_ = self.home["left"][:2], self.home["right"][:2]

            def d_arms(xy):
                t = float(np.clip(np.dot(xy - a_, b_ - a_) / max(np.dot(b_ - a_, b_ - a_), 1e-9), 0.0, 1.0))
                return float(np.linalg.norm(xy - (a_ + t * (b_ - a_))))

            rings = sorted((p for p in table if self._ring_like(p)), key=lambda p: d_arms(p["xy"]))
            home = [np.asarray(p["xy"], float).copy() for p in rings[:5]]
            self.note("own_home", [np.round(x, 4).tolist() for x in home])
            self.note("own_home_dist", [round(d_arms(p["xy"]), 3) for p in rings[:6]])
            self.own_home = home
            if rings:
                self.ring_r = float(np.median([math.sqrt(p["area_cm2"] * 1e-4 / math.pi) for p in rings[:5]]))
                self.note("ring_r", round(self.ring_r, 4))
        for p in sc["pieces"]:
            p["own"] = None
            if not p["on_board"] and self.own_home is not None:
                p["own"] = bool(self._ring_like(p) and any(np.linalg.norm(p["xy"] - h) < OWN_TRACK_R
                                                          for h in self.own_home))

    @staticmethod
    def _ring_like(p):
        rgb = p.get("rgb")
        if not (p["height"] < 0.02 and RING_AREA_CM2[0] <= p["area_cm2"] <= RING_AREA_CM2[1] and rgb is not None):
            return False
        if max(rgb) > 40:
            return True
        return bool(OWN_DARK and max(rgb) > OWN_DARK_MIN and rgb[2] <= OWN_DARK_BLUE * min(rgb[0], rgb[1]))

    def _gold_cells(self):
        """Board cells whose head-RGB gold gain over the episode's empty-board frame exceeds CELL_GOLD_MIN (CELL_GOLD).

        Only with both arms away from the board (validated on arms-home frames; the head camera is fixed); None when
        the test cannot run."""
        img = self.obs["img"]
        if self.img0 is None or img is None or self.board is None or self.pm is None:
            return None
        for s in SIDES:
            t = self.tip_of(s)
            if t is not None and self.board.inside(t[:2], margin=0.05):
                self.event("cell_gold_skip", why=f"{s}_over_board")
                return None
        gain = V.cell_gold_gain(img, self.img0, self.pm, self.board, CELL_GOLD_R)
        cells = {k for k, g in gain.items() if g > CELL_GOLD_MIN}
        self.event("cell_gold", gain=gain, cells=sorted(cells))
        if CELL_YEL:
            yel = V.cell_gold_gain(img, self.img0, self.pm, self.board, CELL_GOLD_R, mask=V.dark_yellow_mask)
            ycells = {k for k, g in yel.items() if g > CELL_YEL_MIN}
            self.event("cell_yel", gain=yel, cells=sorted(ycells), added=sorted(ycells - cells))
            cells |= ycells
        return cells

    def _occupied(self, sc):
        """Cells the turn treats as occupied: the depth parse's on-board piece cells plus the colour cells (CELL_GOLD);
        with OCC_COLOUR the colour cells alone whenever the colour test ran."""
        occupied = {p["cell"] for p in sc["pieces"] if p.get("cell") is not None}
        if CELL_GOLD:
            col = self._gold_cells()
            if OCC_COLOUR and col is not None:
                if occupied - col:
                    self.event("occ_colour_drop", cells=sorted(occupied - col))
                return set(col)
            if col:
                occupied |= col
        return occupied

    def _overlay(self, sc):
        pm = self.pm
        cells = None if self.board is None else self.board.cells()

        def f(im):
            try:
                if cells is not None:
                    for k, (u, v) in enumerate(pm.pixel(cells)):
                        cv2.circle(im, (int(u), int(v)), 4, (255, 0, 255), 1)
                        cv2.putText(im, str(k), (int(u) + 4, int(v) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                    (255, 0, 255), 1)
                for p in sc["pieces"]:
                    u, v = pm.pixel(p["xy"])[0]
                    col = (0, 255, 0) if p.get("own") else (0, 128, 255) if p.get("own") is False else (200, 200, 200)
                    cv2.circle(im, (int(u), int(v)), 6, col, 2)
            except Exception:
                pass
            return im

        return f


    def seed_other_arm(self):
        if len(self.usable) != 1 or self.home is None:
            return
        base = next(iter(self.usable))
        for o in SIDES:
            if o == base or o not in self.qdown:
                continue
            sx = 1.0 if o == "right" else -1.0
            self.off[o] = np.array([sx * SEED_DX, 0.0, self.off[base][2]])
            self.seeded.add(o)
            self.usable.add(o)
            self.event("arm_seeded", side=o, base=base, off=np.round(self.off[o], 4))

    def seed_residual(self, s, xy):
        """Expected wrist-measured offset of the seeded arm at working-frame xy (see SEED_RES0)."""
        sx = 1.0 if s == "right" else -1.0
        return np.array([sx * (SEED_RES0 + SEED_RES_SLOPE * (sx * xy[0] - 0.045)), 0.0])

    def pick_side(self, piece):
        """The arm whose home is nearer in x (right arm when usable), else the base arm."""
        mid_x = 0.5 * (self.home["left"][0] + self.home["right"][0])
        if "right" in self.usable and piece["xy"][0] > mid_x:
            return "right"
        if "left" in self.usable:
            return "left"
        return next(iter(self.usable))

    def choose_side(self, xy):
        """Arm for a target: the one on that side of the board centre line, if its map is usable."""
        if len(self.usable) == 1:
            return next(iter(self.usable))
        cx = self.board.center[0] if self.board is not None else 0.5 * (self.home["left"][0] + self.home["right"][0])
        return "left" if xy[0] < cx else "right"

    def go_tip(self, s, tip_xyz, step=TRANSIT_STEP, tol=0.004, max_actions=30, settle=False):
        goal = self.ee_for_tip(s, tip_xyz)
        return (yield from self.move(s, goal, max_step=step, tol=tol, rot_tol=6.0, max_actions=max_actions,
                                     settle=settle))

    def lift_clear(self, s, z):
        t = self.tip_of(s)
        if t is not None and t[2] < z - 0.01:
            yield from self.go_tip(s, [t[0], t[1], z], step=EMPTY_DESCEND_STEP * 2, tol=0.008, max_actions=8)

    def pick(self, s, piece):
        """Grasp ``piece`` from above; returns the grasp record, or None when the wrist image shows no hold.

        With a wrist image the ring is centred between the open fingers first
        (``wrist_centre``) and checked at grasp height; without one the head
        map target is used blind.
        """
        self.phase("pick", side=s, xy=np.round(piece["xy"], 4))
        xy = np.asarray(piece["xy"], float).copy()
        base = float(piece.get("base_z", piece["top_z"] - piece["height"]))
        top_ref = self.board.top_z if self.board is not None else 0.0
        safe_z = max(top_ref, base) + SAFE_ABOVE
        grasp_dz = float(np.clip(GRASP_DZ, 0.0015, 0.5 * piece["height"]))
        gz = base + grasp_dz
        self.grip[s] = GRIP_PREGRASP
        yield from self.lift_clear(s, safe_z)
        st = yield from self.go_tip(s, [xy[0], xy[1], safe_z], tol=0.006, max_actions=30)
        if st not in ("reached",):
            self.event("pick_unreached", side=s, status=st)
            if st == "stalled":
                self.unreachable.append(np.asarray(piece["xy"], float).copy())
                self.event("pick_skipped", side=s, why="unreachable")
                yield from self.lift_clear(s, safe_z)
                return None
        wrist = self.obs["wrist"].get(s) is not None
        d_grasp = d_coarse = None
        slip = 0.0
        if wrist and s in self.seeded:
            if self.jaw_samples[s]:
                xy = xy + min(self.jaw_samples[s], key=lambda t: float(np.linalg.norm(t[0] - xy)))[1]
            else:
                xy = xy + self.seed_residual(s, piece["xy"])
        elif wrist and self.jaw_off[s] is not None:
            xy = xy + self.jaw_off[s]
        if wrist:
            sz = piece["top_z"] + WRIST_SERVO_ABOVE
            yield from self.go_tip(s, [xy[0], xy[1], piece["top_z"] + HOVER_ABOVE], step=EMPTY_DESCEND_STEP,
                                   max_actions=10)
            yield from self.go_tip(s, [xy[0], xy[1], sz], step=DESCEND_STEP, tol=0.003, max_actions=10, settle=True)
            ok = False
            reprobed = False
            for k in range(3):
                self.servo_stalled = False
                cxy = yield from self.wrist_centre(s, xy, sz)
                if cxy is None and WJ_REPROBE and self.servo_stalled and not reprobed and s in self.wj:
                    reprobed = True
                    old = self.wj.pop(s)
                    self.event("wj_reprobe", side=s, old_col_per_d=np.round(np.linalg.norm(old[0], axis=0) * 0.01 / old[1], 3))
                    cxy = yield from self.wrist_centre(s, xy, sz)
                    if s not in self.wj:
                        self.wj[s] = old
                if cxy is None:
                    break
                xy = cxy
                rc = self.wrist_ring(s, near=self.wrist_target(s, record=False))
                d_coarse = None if rc is None else rc["d"]
                st = yield from self.go_tip(s, [xy[0], xy[1], gz], step=DESCEND_STEP / 2, tol=0.003, max_actions=10,
                                            settle=True)
                yield self._action({})
                e0, r0 = self.wrist_err(s, v=WRIST_V_CLOSE)
                cxy = yield from self.wrist_centre(s, xy, gz, v=WRIST_V_CLOSE, tol=(0.04, 0.025), iters=4)
                if cxy is not None:
                    xy = cxy
                yield self._action({})
                e, r = self.wrist_err(s, v=WRIST_V_CLOSE)
                good = cxy is not None and r is not None and abs(e[0]) <= 0.06 * r["d"] and abs(e[1]) <= 0.03 * r["d"]
                self.event("grasp_check", side=s, k=k, status=st, ok=bool(good),
                           err_px=None if r is None else np.round(e, 1), d_px=None if r is None else round(r["d"], 1),
                           ring_px=None if r is None else np.round(r["c"], 1),
                           **self._jaw_u_cols(s))
                if good:
                    d_grasp = r["d"]
                    ok = True
                    break
                if r0 is not None and k < 2:
                    e, r = e0, r0
                    hi = self.wrist_ring(s)
                    scale = (hi["d"] / r["d"]) if hi is not None else 0.9
                    if DSHIFT_GUARD and not self._dshift_ok(e, scale, d_coarse):
                        self.event("descent_shift_reject", side=s, k=k, err_px=np.round(e, 1), scale=round(float(scale), 3),
                                   d_coarse_px=None if d_coarse is None else round(float(d_coarse), 1),
                                   tgt_off=np.round(self.tgt_off[s], 1))
                    else:
                        self.tgt_off[s] = self.tgt_off[s] - e * scale
                        self.event("descent_shift", side=s, k=k, err_px=np.round(e, 1), tgt_off=np.round(self.tgt_off[s], 1))
                yield from self.go_tip(s, [xy[0], xy[1], sz], step=DESCEND_STEP, max_actions=6, settle=True)
            if ok and V_TIGHT:
                xy = yield from self.v_tighten(s, xy, gz)
            off = xy - np.asarray(piece["xy"], float)
            self.event("wrist_offset", side=s, dxy_mm=np.round(off * 1000, 1), used=ok)
            if ok and float(np.linalg.norm(off)) < 0.08:
                self.jaw_off[s] = off
                self.jaw_samples[s].append((np.asarray(piece["xy"], float).copy(), off.copy()))
            if not ok:
                self.event("pick_aborted", side=s, why="not_centred")
                self.save_frame("pick_not_centred")
                yield from self.go_tip(s, [xy[0], xy[1], safe_z], step=DESCEND_STEP, max_actions=10)
                return None
        else:
            yield from self.go_tip(s, [xy[0], xy[1], piece["top_z"] + HOVER_ABOVE], step=DESCEND_STEP,
                                   max_actions=10)
            st = yield from self.go_tip(s, [xy[0], xy[1], gz], step=DESCEND_STEP, tol=0.003, max_actions=12,
                                        settle=True)
        t = self.tip_of(s)
        self.event("grasp", side=s, tip=np.round(t, 4), target=np.round([xy[0], xy[1], gz], 4), status=st)
        self.grip[s] = GRIP_CLOSED
        yield from self.wait(3)
        yield from self.go_tip(s, [xy[0], xy[1], safe_z], step=DESCEND_STEP, max_actions=10)
        if wrist:
            yield self._action({})
            e, r = self.wrist_err(s, v=WRIST_V_CLOSE)
            held = r is not None and r["d"] >= 0.75 * d_grasp and float(np.linalg.norm(e)) < 0.35 * d_grasp
            self.event("hold_check", side=s, held=bool(held), d_px=None if r is None else round(r["d"], 1),
                       d_grasp_px=round(d_grasp, 1), c=None if r is None else np.round(r["c"], 1))
            self.save_frame(f"hold_{'ok' if held else 'fail'}")
            if not held:
                self.grip[s] = GRIP_OPEN
                yield from self.wait(1)
                return None
            ratio = r["d"] / d_grasp
            slip = self._hold_slip(s, ratio, d_grasp, d_coarse, sz - gz)
            if HOLD_GUARD:
                hm = V.held_mask(self.obs["wrist"][s], r["c"])
                self.guard_mask[s] = (hm, float(ratio))
                self.event("guard_arm", side=s, ratio=round(float(ratio), 3), mask_px=None if hm is None else hm[1])
            if TILT_REGRASP and ratio < TILT_RATIO and not getattr(self, "_regrasping", False) \
                    and self.left_budget() > 260:
                self.event("tilt_regrasp", side=s, ratio=round(ratio, 3))
                yield from self.go_tip(s, [xy[0], xy[1], gz + 0.004], step=DESCEND_STEP, tol=0.003, max_actions=10)
                self.grip[s] = GRIP_OPEN
                yield from self.wait(2)
                yield from self.go_tip(s, [xy[0], xy[1], safe_z], step=DESCEND_STEP, max_actions=10)
                self._regrasping = True
                try:
                    res = yield from self.pick(s, piece)
                finally:
                    self._regrasping = False
                return res
        return {"grasp_dz": grasp_dz, "height": piece["height"], "from_xy": np.asarray(piece["xy"], float).copy(),
                "jaw_off": None if not wrist else self.jaw_off[s], "slip": slip, "base_z": base,
                "pick_xy": np.asarray(xy, float).copy(), "safe_z": safe_z}

    def v_tighten(self, s, xy, z):
        """At grasp height, move arm s across the jaw until the ring centre is on the closing line (V_TIGHT).

        Only the v (across-jaw) error is corrected, through the arm's wrist Jacobian, with moves of at most
        V_TIGHT_STEP; u is left as the fine centring set it.  Returns the tip xy to close at: the visited position with
        the smallest |v| (the start if no move helped)."""
        xy = np.asarray(xy, float).copy()
        a0 = self.actions_used
        e, r = self.wrist_err(s, v=WRIST_V_CLOSE)
        v0 = None if r is None else round(float(e[1]), 1)
        best = (abs(float(e[1])), xy.copy()) if r is not None else None
        it = 0
        while r is not None and s in self.wj and abs(e[1]) > V_TIGHT_FRAC * r["d"] and it < V_TIGHT_ITERS:
            it += 1
            J0, d0 = self.wj[s]
            dxy = -0.85 * np.linalg.solve(J0 * (r["d"] / d0), np.array([0.0, float(e[1])]))
            n = float(np.linalg.norm(dxy))
            if n > V_TIGHT_STEP:
                dxy *= V_TIGHT_STEP / n
            xy = xy + dxy
            yield from self.go_tip(s, [xy[0], xy[1], z], step=V_TIGHT_STEP, tol=0.0005, max_actions=4, settle=True)
            yield self._action({})
            e, r = self.wrist_err(s, v=WRIST_V_CLOSE)
            if r is not None and abs(float(e[1])) < best[0]:
                best = (abs(float(e[1])), xy.copy())
        back = False
        if best is not None and it > 0 and float(np.linalg.norm(best[1] - xy)) > 1e-6:
            xy = best[1].copy()
            yield from self.go_tip(s, [xy[0], xy[1], z], step=V_TIGHT_STEP, tol=0.0005, max_actions=4, settle=True)
            yield self._action({})
            e, r = self.wrist_err(s, v=WRIST_V_CLOSE)
            back = True
        self.event("v_tighten", side=s, v0=v0, v1=None if r is None else round(float(e[1]), 1),
                   u1=None if r is None else round(float(e[0]), 1), d_px=None if r is None else round(float(r["d"]), 1),
                   iters=it, back=back, actions=self.actions_used - a0)
        return xy

    @staticmethod
    def _dshift_ok(e, scale, d_coarse):
        """Descent-shift measurement plausible enough to move the coarse target (DSHIFT_GUARD): a known coarse ring
        size, |e0| <= DSHIFT_E_MAX coarse sizes and a size ratio within DSHIFT_SCALE."""
        return d_coarse is not None and d_coarse > 0 and float(np.linalg.norm(e)) <= DSHIFT_E_MAX * float(d_coarse) \
            and DSHIFT_SCALE[0] <= float(scale) <= DSHIFT_SCALE[1]

    def _hold_slip(self, s, ratio, d_grasp, d_coarse, dz):
        """How far (m) the ring slid down in the jaw between the grasp and the hold check, from wrist sizes.

        The wrist camera moves with the jaw: the ring's size d scales as 1 / its distance Z from the camera.
        Centring at ``dz`` above the grasp height and the grasp itself give Z_grasp = dz / (d_grasp / d_coarse
        - 1); a held ring of size ratio d / d_grasp is then Z_grasp (1 / ratio - 1) farther away.  0 without
        the two sizes."""
        if d_grasp is None or d_coarse is None or d_coarse <= 0 or d_grasp / d_coarse < 1.0 + RELAY_RHO_MIN:
            return 0.0
        z_grasp = dz / (d_grasp / d_coarse - 1.0)
        slip = float(np.clip(z_grasp * (1.0 / max(ratio, 1e-3) - 1.0), 0.0, RELAY_SLIP_MAX))
        self.event("hold_slip", side=s, ratio=round(float(ratio), 3), d_coarse_px=round(float(d_coarse), 1),
                   z_grasp_mm=round(z_grasp * 1000, 1), slip_mm=round(slip * 1000, 1))
        return slip


    def wrist_target(self, s, v=None, record=True):
        """Wrist pixel where a ring centred in arm s's open jaw appears (row ``v``, default the coarse row)."""
        img = self.obs["wrist"].get(s)
        uj = V.jaw_centre_u(img) if img is not None and record else None
        if uj is not None and JAW_U_GATE:
            uj = self._jaw_u_gate(s, uj)
        if uj is not None:
            self.jaw_u[s].append(uj)
            self.jaw_u[s] = self.jaw_u[s][-60:]
        col = float(np.median(self.jaw_u[s])) if len(self.jaw_u[s]) >= 5 else JAW_U_DEFAULT
        if v is None:
            return np.array([col + WRIST_TARGET[0], WRIST_TARGET[1]]) + self.tgt_off[s]
        return np.array([col + WRIST_TARGET[0], v])

    def _jaw_u_gate(self, s, uj):
        """JAW_U_GATE: a jaw-centre detection > JAW_U_GATE_PX from JAW_U_DEFAULT is not recorded (returns None).
        Telemetry only: an ungated shadow history of this policy instance shows whether the gate changed the target
        column; event jaw_u_gate once per arm when the ungated median would be > 10 px off the gated one."""
        sh = getattr(self, "_jaw_u_shadow", None)
        if sh is None:
            sh = self._jaw_u_shadow = {k: list(self.jaw_u[k]) for k in SIDES}
        sh[s].append(uj)
        sh[s] = sh[s][-60:]
        keep = abs(uj - JAW_U_DEFAULT) <= JAW_U_GATE_PX
        if len(sh[s]) >= 5:
            gated = list(self.jaw_u[s]) + ([uj] if keep else [])
            col_g = float(np.median(gated[-60:])) if len(gated) >= 5 else JAW_U_DEFAULT
            col_u = float(np.median(sh[s]))
            logged = getattr(self, "_jaw_u_gate_logged", None)
            if logged is None:
                logged = self._jaw_u_gate_logged = set()
            if abs(col_u - col_g) > 10.0 and s not in logged:
                logged.add(s)
                self.event("jaw_u_gate", side=s, col_ungated=round(col_u, 1), col_gated=round(col_g, 1), u=round(float(uj), 1))
        return uj if keep else None

    def _jaw_u_cols(self, s):
        """JAW_U_GATE telemetry for a grasp check: the gated column in use and the ungated shadow column ({} when off)."""
        if not JAW_U_GATE:
            return {}
        sh = getattr(self, "_jaw_u_shadow", None) or {}
        h = sh.get(s) or []
        g = self.jaw_u[s]
        return {"jaw_col": round(float(np.median(g)), 1) if len(g) >= 5 else JAW_U_DEFAULT,
                "jaw_col_ungated": round(float(np.median(h)), 1) if len(h) >= 5 else JAW_U_DEFAULT}

    def wrist_ring(self, s, near=None, v=None):
        """Ring in arm s's wrist image nearest to ``near`` (default: the jaw target), with its size ``d`` in px."""
        img = self.obs["wrist"].get(s)
        if img is None:
            return None
        rings = V.wrist_rings(img)
        if not rings:
            return None
        near = self.wrist_target(s, v) if near is None else np.asarray(near, float)
        r = min(rings, key=lambda q: np.linalg.norm(q["c"] - near))
        r["d"] = float(max(r["bbox"][2], r["bbox"][3]))
        return r

    def wrist_err(self, s, near=None, v=None):
        """(ring pixel - jaw target, ring) in arm s's wrist image; (None, None) without a ring."""
        r = self.wrist_ring(s, near, v)
        if r is None:
            return None, None
        return r["c"] - self.wrist_target(s, v), r

    def wrist_centre(self, s, xy, z, v=None, tol=(0.05, 0.08), iters=WRIST_ITERS):
        """Servo arm s horizontally at tip height z until the ring sits at the jaw target in its wrist image.

        The image Jacobian is measured once per arm with two probe moves and
        rescaled by the ring's apparent size.  Returns the centred tip xy or None.
        """
        xy = np.asarray(xy, float).copy()
        prev = None
        e, r = None, None
        prev_err = np.inf
        for it in range(iters):
            yield self._action({})
            e, r = self.wrist_err(s, None if prev is None else prev["c"], v)
            if r is None:
                self.event("wrist_lost", side=s, it=it)
                self.save_frame("wrist_lost")
                return None
            if s not in self.wj:
                ok = yield from self.wrist_jacobian(s, xy, z, r)
                if not ok:
                    return None
                xy = np.asarray(self.tip_of(s)[:2], float).copy()
                prev = None
                continue
            if abs(e[0]) <= tol[0] * r["d"] and abs(e[1]) <= tol[1] * r["d"]:
                self.event("wrist_servo", side=s, it=it, z=round(float(z), 4), err_px=np.round(e, 1),
                           d_px=round(r["d"], 1))
                return xy
            if prev is not None and it >= 3 and np.linalg.norm(e) > 0.8 * prev_err:
                self.event("wrist_servo", side=s, it=it, z=round(float(z), 4), err_px=np.round(e, 1),
                           d_px=round(r["d"], 1), converged=False, why="no_progress")
                self.servo_stalled = True
                return None
            prev_err = float(np.linalg.norm(e))
            J0, d0 = self.wj[s]
            dxy = -0.85 * np.linalg.solve(J0 * (r["d"] / d0), e)
            n = float(np.linalg.norm(dxy))
            if n > 0.02:
                dxy *= 0.02 / n
            xy = xy + dxy
            prev = r
            yield from self.go_tip(s, [xy[0], xy[1], z], step=0.02, tol=0.0015, max_actions=8, settle=True)
        self.event("wrist_servo", side=s, it=iters, z=round(float(z), 4), err_px=np.round(e, 1), d_px=round(r["d"], 1),
                   converged=False)
        return xy if abs(e[0]) <= 2 * tol[0] * r["d"] and abs(e[1]) <= 2 * tol[1] * r["d"] else None

    def wrist_jacobian(self, s, xy, z, r0, tries=2):
        """Two probe moves (x, then y) -> 2x2 wrist pixel / metre Jacobian for arm s at the ring's apparent size."""
        for t in range(tries):
            p = np.asarray(xy, float).copy()
            if t > 0:
                yield from self.go_tip(s, [p[0], p[1], z], step=0.02, tol=0.0015, max_actions=8, settle=True)
                yield self._action({})
                r0 = self.wrist_ring(s, r0["c"])
                if r0 is None:
                    self.event("wrist_jacobian", side=s, ok=False, why="ring_lost", attempt=t)
                    return False
            c, ee = [r0["c"]], [self.pose(s)[:2].copy()]
            lost = False
            for k in range(2):
                p[k] += WRIST_PROBE
                yield from self.go_tip(s, [p[0], p[1], z], step=0.02, tol=0.0015, max_actions=8, settle=True)
                yield self._action({})
                r = self.wrist_ring(s, c[-1])
                if r is None:
                    lost = True
                    break
                c.append(r["c"])
                ee.append(self.pose(s)[:2].copy())
            if lost:
                self.event("wrist_jacobian", side=s, ok=False, why="ring_lost", attempt=t)
                continue
            dP = np.stack([c[1] - c[0], c[2] - c[1]], 1)
            dE = np.stack([ee[1] - ee[0], ee[2] - ee[1]], 1)
            cn = np.linalg.norm(dP, axis=0) / r0["d"]
            ok = abs(np.linalg.det(dE)) > 1e-5 and cn.min() >= 0.08 and cn.max() <= 0.35 \
                and cn.max() / max(cn.min(), 1e-9) <= 1.8
            J = dP @ np.linalg.inv(dE) if ok else None
            ok = ok and abs(np.linalg.det(J)) > 1.0
            self.event("wrist_jacobian", side=s, ok=bool(ok), attempt=t, J=None if J is None else np.round(J, 1),
                       d_px=round(r0["d"], 1), dP=np.round(dP, 1), dE_mm=np.round(dE * 1000, 1),
                       col_per_d=np.round(cn, 3))
            if ok and WJ_GUARD and s in WJ_GUARD_NOM:
                rmin = min(float(cn[k]) / WJ_GUARD_NOM[s][k] for k in range(2))
                if rmin < WJ_GUARD_LO:
                    Jn = np.asarray(WJ_GUARD_J[s], float) * float(r0["d"])
                    self.event("wj_guard", side=s, ratio=round(rmin, 2), d_px=round(r0["d"], 1), J=np.round(Jn, 1))
                    self.wj[s] = (Jn, r0["d"])
                    return True
            if ok:
                self.wj[s] = (J, r0["d"])
                return True
        return False

    def place(self, s, cell, held):
        self.phase("place", side=s, cell=cell)
        b = self.board
        xy = b.cell_xy(cell)
        jo = held.get("jaw_off")
        if s in self.seeded and len(self.jaw_samples[s]) == 1 and \
                np.linalg.norm(self.jaw_samples[s][0][0] - xy) > 0.06:
            if SEED_JAW_OWN and jo is not None:
                self.event("jaw_off_own", side=s, cell=cell, off_mm=np.round(jo * 1000, 1),
                           model_mm=np.round(self.seed_residual(s, xy) * 1000, 1))
            else:
                jo = self.seed_residual(s, xy)
                self.event("jaw_off_model", side=s, cell=cell, off_mm=np.round(jo * 1000, 1))
        elif s in self.seeded and len(self.jaw_samples[s]) > 1:
            src, jo = min(self.jaw_samples[s], key=lambda t: float(np.linalg.norm(t[0] - xy)))
            self.event("jaw_off_nearest", side=s, cell=cell, src_xy=np.round(src, 4), off_mm=np.round(jo * 1000, 1))
        if jo is not None:
            xy = xy + jo
        if s in PLACE_MODEL and held.get("from_xy") is not None:
            d = b.cell_xy(cell) - np.asarray(held["from_xy"], float)
            (x0, x1), (y0, y1) = PLACE_D_RANGE[s]
            dc = np.array([np.clip(d[0], x0, x1), np.clip(d[1], y0, y1)])
            bm, ax, ay = (np.asarray(v, float) for v in PLACE_MODEL[s])
            e = (bm + dc[0] * ax + dc[1] * ay) / 1000.0
            n = float(np.linalg.norm(e))
            if n > PLACE_CORR_MAX:
                e *= PLACE_CORR_MAX / n
            xy = xy - e
            self.event("place_model", side=s, cell=cell, d=np.round(d, 4), d_clamped=np.round(dc, 4),
                       corr_mm=np.round(-e * 1000, 1))
        if s in self.seeded:
            corr = np.array([SEED_PLACE_CORR[0] * (1.0 if s == "right" else -1.0), SEED_PLACE_CORR[1]])
            xy = xy + corr
            self.event("seed_place_corr", side=s, cell=cell, corr_mm=np.round(corr * 1000, 1))
        if LAND_OFFSET:
            off_mm = LAND_OFFSET_CELL_MM.get((s, cell), LAND_OFFSET_ARM_MM.get(s, (0.0, 0.0)))
            xy = xy - np.asarray(off_mm, float) / 1000.0
            self.event("land_offset", side=s, cell=cell, offset_mm=list(off_mm),
                       source="cell" if (s, cell) in LAND_OFFSET_CELL_MM else "arm")
        if RELAY_C3 and s == "left" and cell == 3 and held.get("from_xy") is not None and \
                any(np.linalg.norm(np.asarray(held["from_xy"], float) - r) < 0.02 for r in self.relayed):
            xy = xy - np.asarray(RELAY_C3_MM, float) / 1000.0
            self.event("relay_c3", side=s, cell=cell, offset_mm=list(RELAY_C3_MM))
        if C4_DIRECT and s == "left" and cell == 4 and held.get("from_xy") is not None:
            src = np.asarray(held["from_xy"], float)
            dx4 = float(b.cell_xy(cell)[0] - src[0])
            if dx4 >= C4_DIRECT_DX and not any(np.linalg.norm(src - r) < 0.02 for r in self.relayed):
                xy = xy - np.asarray(C4_DIRECT_MM, float) / 1000.0
                self.event("c4_direct", side=s, cell=cell, dx=round(dx4, 4), offset_mm=list(C4_DIRECT_MM))
        corr_fb = np.zeros(2)
        if LAND_FB:
            hs = self.land_fb.get(s, [])[-LAND_FB_N:]
            if hs:
                corr_fb = np.mean(hs, axis=0)
                xy = xy - corr_fb
            self.event("land_fb", side=s, cell=cell, n=len(hs), corr_mm=np.round(corr_fb * 1000, 1))
        held["land_fb_corr"] = corr_fb
        safe_z = b.top_z + SAFE_ABOVE
        q_saved = self.qdown[s].copy()
        if YAW_ALIGN:
            t0 = self.tip_of(s)
            dv = np.asarray(xy, float) - t0[:2]
            if float(np.linalg.norm(dv)) >= YAW_MIN_D:
                R = G.q_to_mat(q_saved)
                close = R[:2, 1] / max(np.linalg.norm(R[:2, 1]), 1e-9)
                ang = math.atan2(close[0] * dv[1] - close[1] * dv[0], close @ dv)
                ang = (ang + math.pi / 2) % math.pi - math.pi / 2
                ang = float(np.clip(ang, -math.radians(YAW_MAX), math.radians(YAW_MAX)))
                q_yaw = G.q_mul(G.q_axis_angle([0.0, 0.0, 1.0], ang), q_saved)
                if jo is not None and YAW_ROT_JO:
                    c_, s_ = math.cos(ang), math.sin(ang)
                    Rz = np.array([[c_, -s_], [s_, c_]])
                    xy = xy + (Rz - np.eye(2)) @ np.asarray(jo, float)
                    self.event("yaw_jo", side=s, cell=cell, shift_mm=np.round((Rz - np.eye(2)) @ jo * 1000, 1))
                self.qdown[s] = q_yaw
                goal = self.ee_for_tip(s, [t0[0], t0[1], t0[2]])
                self.hold[s] = goal.copy()
                for _ in range(10):
                    if G.q_angle_deg(self.pose(s)[3:], q_yaw) <= 3.0:
                        break
                    yield self._action({s: self._step_toward(s, goal, 0.01, rot_step=YAW_STEP)})
                err_rot = G.q_angle_deg(self.pose(s)[3:], q_yaw)
                self.event("yaw_align", side=s, cell=cell, yaw_deg=round(math.degrees(ang), 1),
                           rot_err=round(err_rot, 1))
                if err_rot > 8.0:
                    self.qdown[s] = q_saved
                    goal = self.ee_for_tip(s, [t0[0], t0[1], t0[2]])
                    self.hold[s] = goal.copy()
                    for _ in range(10):
                        if G.q_angle_deg(self.pose(s)[3:], q_saved) <= 3.0:
                            break
                        yield self._action({s: self._step_toward(s, goal, 0.01, rot_step=YAW_STEP)})
        try:
            res = yield from self._place_rest(s, cell, held, xy, b, safe_z, jo)
        finally:
            yawed = G.q_angle_deg(self.qdown[s], q_saved) > 1.0
            self.qdown[s] = q_saved
        if yawed:
            t1 = self.tip_of(s)
            goal = self.ee_for_tip(s, [t1[0], t1[1], t1[2]])
            self.hold[s] = goal.copy()
            for _ in range(10):
                if G.q_angle_deg(self.pose(s)[3:], q_saved) <= 3.0:
                    break
                yield self._action({s: self._step_toward(s, goal, 0.01, rot_step=15.0)})
            self.event("yaw_back", side=s, rot_err=round(G.q_angle_deg(self.pose(s)[3:], q_saved), 1))
        return res

    def _place_rest(self, s, cell, held, xy, b, safe_z, jo):
        up = float(held.get("slip", 0.0)) if PLACE_SLIP else 0.0
        if up < PLACE_SLIP_MIN:
            up = 0.0
        if up > 0.0:
            self.event("place_slip", side=s, cell=cell, up_mm=round(up * 1000, 1))
        guard = self._guard_for(s, held, cell)
        if guard == "tilted":
            yield from self._guard_putback(s, held, "lift")
            return "guard_putback"
        if TILT_PLACE and cell in TILT_CELLS.get(s, {}):
            res = yield from self._tilt_place(s, cell, held, xy, b, up, guard, jo)
            if res != "fallback":
                return res
        if FAR_PATH and ((s, cell) in FAR_PAIRS or (FAR_OUTER and self._outer_reach(s, cell, held))):
            res = yield from self._far_place(s, cell, held, xy, b, up, guard, jo)
            return res
        if CARRY_RAMP:
            st = yield from self.move_ramped(s, self.ee_for_tip(s, [xy[0], xy[1], b.top_z + CARRY_ABOVE]), guard=guard)
            if st == "slipped":
                yield from self._guard_putback(s, held, "carry")
                return "guard_putback"
        else:
            st = yield from self.go_tip(s, [xy[0], xy[1], b.top_z + CARRY_ABOVE], step=CARRY_STEP, tol=0.006,
                                        max_actions=40)
        if st != "reached":
            self.event("place_unreached", side=s, status=st)
            if HANDOVER:
                slot = self._handover_slot(s, cell, xy)
                if slot is not None:
                    yield from self._handover(s, held, slot)
                    return "handed_over"
            t = self.tip_of(s)
            yield from self.go_tip(s, [t[0], t[1], b.top_z + held["height"] + LOW_APPROACH + up], step=DESCEND_STEP,
                                   max_actions=8)
            st = yield from self.go_tip(s, [xy[0], xy[1], b.top_z + held["height"] + LOW_APPROACH + up],
                                        step=CARRY_STEP, tol=0.006, max_actions=20)
            self.event("low_approach", side=s, cell=cell, status=st,
                       err_mm=round(float(np.linalg.norm(self.tip_of(s)[:2] - xy)) * 1000, 1))
        if self.obs["wrist"].get(s) is not None:
            e, r = self.wrist_err(s, v=WRIST_V_CLOSE)
            self.event("carry_check", side=s, cell=cell, held=bool(r is not None and np.linalg.norm(e) < 0.35 * r["d"]),
                       err_px=None if r is None else np.round(e, 1), d_px=None if r is None else round(r["d"], 1))
        yield from self.go_tip(s, [xy[0], xy[1], b.top_z + held["height"] + HOVER_ABOVE + up], step=DESCEND_STEP,
                               max_actions=10)
        st = yield from self.go_tip(s, [xy[0], xy[1], b.top_z + held["grasp_dz"] + DROP_GAP + up], step=DESCEND_STEP,
                                    tol=0.003, max_actions=12, settle=True)
        if cell // 3 == 2 or cell in SETTLE_CELLS:
            yield from self.wait(FAR_SETTLE)
            self.event("far_settle", side=s, cell=cell, n=FAR_SETTLE)
        self.event("release", side=s, cell=cell, tip=np.round(self.tip_of(s), 4), target=np.round(xy, 4), status=st,
                   jaw_off_mm=None if jo is None else np.round(jo * 1000, 1))
        self.grip[s] = GRIP_RELEASE
        self.my_cells.add(cell)
        yield from self.wait(2)
        self.grip[s] = GRIP_OPEN
        if LIFT_THEN_RETRACT:
            yield from self._lift_then_retract(s, xy, b)
        else:
            yield from self.go_tip(s, [xy[0], xy[1], safe_z], step=EMPTY_DESCEND_STEP, max_actions=10)
        return True

    def _lift_then_retract(self, s, xy, b):
        """After a release: let the gripper finish opening, lift straight up clear of the ring, then retract low toward arm
        s's home before the normal go_home lift (LIFT_THEN_RETRACT)."""
        a0 = self.actions_used
        yield from self.wait(LIFT_WAIT)
        z = b.top_z + LIFT_ABOVE
        st1 = yield from self.go_tip(s, [xy[0], xy[1], z], step=EMPTY_DESCEND_STEP, tol=0.004, max_actions=6)
        t1 = np.asarray(self.tip_of(s), float)
        h = np.asarray(self.tip_of(s, self.home[s]), float)
        d = h[:2] - t1[:2]
        n = float(np.linalg.norm(d))
        p2 = t1[:2] + (d / n) * min(RETRACT_DIST, max(n - 0.05, 0.0)) if n > 1e-6 else t1[:2]
        st2 = yield from self.go_tip(s, [p2[0], p2[1], z], step=EMPTY_DESCEND_STEP, tol=0.008, max_actions=10)
        self.event("lift_retract", side=s, status=[st1, st2], lift_tip=np.round(t1, 4), to=np.round(self.tip_of(s), 4),
                   actions=self.actions_used - a0)

    def _tilt_quat(self, s, deg):
        """Pointing-down orientation of arm s rotated ``deg`` about the EE local z axis (perpendicular to the jaw line),
        with the sign that swings the fingertips toward the board centre in x."""
        q0 = np.asarray(self.qdown[s], float)
        best = None
        for sg in (1.0, -1.0):
            q = G.q_mul(q0, G.q_axis_angle([0.0, 0.0, 1.0], sg * math.radians(deg)))
            ax = float(G.q_to_mat(q)[0, 0]) * self.inward(s)
            if best is None or ax > best[0]:
                best = (ax, q)
        return best[1]

    def _rotate_to(self, s, q, max_actions=8, held=False):
        """Rotate arm s to orientation q at its current EE position (explicit loop: move() treats a pure rotation as a
        stall).  With ``held`` and TILT_SOFT the rotation is ramped like a carry (TILT_SOFT_STEPS)."""
        goal = np.concatenate([self.pose(s)[:3].copy(), q])
        self.hold[s] = goal.copy()
        if held and TILT_SOFT:
            for k, step in enumerate(TILT_SOFT_STEPS):
                if G.q_angle_deg(self.pose(s)[3:], q) <= 3.0:
                    break
                yield self._action({s: self._step_toward(s, goal, 0.01, rot_step=step)})
            for _ in range(4):
                if G.q_angle_deg(self.pose(s)[3:], q) <= 3.0:
                    break
                yield self._action({s: self._step_toward(s, goal, 0.01, rot_step=TILT_SOFT_STEPS[-1])})
            yield from self.wait(TILT_SOFT_SETTLE)
            return G.q_angle_deg(self.pose(s)[3:], q)
        for _ in range(max_actions):
            if G.q_angle_deg(self.pose(s)[3:], q) <= 3.0:
                break
            yield self._action({s: self._step_toward(s, goal, 0.01, rot_step=15.0)})
        return G.q_angle_deg(self.pose(s)[3:], q)

    def _held_ring(self, h, seed, win):
        img = self.obs["img"]
        ref = self.img_turn if self.img_turn is not None else self.img0
        if img is None or ref is None or self.pm is None:
            return None, 0.0
        seed = np.asarray(seed, float)
        found, sc = _annulus_locate(img, ref, self.pm, h, seed, LAND_FB_R[0], LAND_FB_R[1], win, LAND_FB_STEP)
        if found is None or sc < TILT_SC_MIN or float(np.max(np.abs(found - seed))) >= win - 0.001:
            return None, float(sc)
        return found, float(sc)

    def _tilt_servo(self, s, q, c, r, h, n_max, step):
        """Move arm s (orientation q kept) so the held ring at r (measured on plane h) lands over c; returns the last
        measured ring xy (or None) and the iterations."""
        it = 0
        for it in range(1, n_max + 1):
            e = c - r
            if float(np.linalg.norm(e)) <= TILT_SERVO_TOL:
                return r, it - 1
            ee = self.pose(s)[:3] + np.array([e[0], e[1], 0.0])
            yield from self.move(s, np.concatenate([ee, q]), max_step=step, tol=0.0015, rot_tol=3.0, max_actions=6)
            yield from self.wait(1)
            r2, _ = self._held_ring(h, r + e, TILT_WIN)
            if r2 is None:
                return None, it
            r = r2
        return r, it

    def _tilt_place(self, s, cell, held, xy, b, up, guard, jo):
        """TILT_PLACE: pointing-down carry to a pre-point, tilt sideways, servo the held ring (head RGB) onto the own cell
        model shifted TILT_PRE toward our side, move forward at carry height, servo, descend, servo, release, lift,
        retract, untilt."""
        a0 = self.actions_used
        deg = float(TILT_CELLS[s][cell])
        th = math.radians(deg)
        c = np.asarray(b.cell_xy(cell), float)
        pre = np.array([0.0, TILT_PRE])
        swing0 = TILT_L_NOM * math.sin(th)
        p1 = np.asarray(xy, float) - pre + np.array([-self.inward(s) * swing0, 0.0])
        st0 = yield from self.move_ramped(s, self.ee_for_tip(s, [p1[0], p1[1], b.top_z + CARRY_ABOVE]), guard=guard)
        if st0 == "slipped":
            yield from self._guard_putback(s, held, "carry")
            return "guard_putback"
        yield from self.wait(TILT_SETTLE)
        t = np.asarray(self.tip_of(s), float)
        h0 = float(t[2]) - float(held["grasp_dz"]) + float(held["height"]) - up
        jo_ = np.zeros(2) if jo is None else np.asarray(jo, float)
        r_lvl = t[:2] - jo_
        r0, sc0 = self._held_ring(h0, r_lvl, TILT_WIN0)
        q0 = np.asarray(self.qdown[s], float).copy()
        qt = self._tilt_quat(s, deg)
        rot_err = yield from self._rotate_to(s, qt, held=True)
        yield from self.wait(TILT_SETTLE)
        k = math.tan(th / 2.0)
        rise, r1, sc1, swing = swing0 * k, None, 0.0, None
        seed = r_lvl + np.array([self.inward(s) * swing0, 0.0])
        tdh0 = 0.5 * float(held["height"]) * math.cos(th) + (2.0 / math.pi) * LAND_FB_R[1] * math.sin(th)
        for _ in range(2):
            r1, sc1 = self._held_ring(h0 + rise - tdh0, seed, TILT_WIN0)
            if r1 is None:
                break
            swing = float(np.linalg.norm(r1 - r_lvl))
            rise, seed = swing * k, r1
        if r1 is not None:
            dsw = float((r1 - r_lvl)[0]) * self.inward(s)
            if not (0.5 * swing0 <= dsw <= 1.5 * swing0):
                self.event("tilt_swing_implausible", side=s, cell=cell, swing_x_mm=round(dsw * 1000, 1),
                           nominal_mm=round(swing0 * 1000, 1))
                r1 = None
        if r1 is None:
            yield from self._rotate_to(s, q0, held=True)
            self.event("tilt_place", side=s, cell=cell, ok=False, why="ring_not_seen", sc0=round(sc0), sc1=round(sc1),
                       rot_err=round(rot_err, 1), actions=self.actions_used - a0)
            return "fallback"
        h1 = h0 + rise
        tdh = 0.5 * float(held["height"]) * math.cos(th) + (2.0 / math.pi) * LAND_FB_R[1] * math.sin(th)
        c = c - np.array([self.inward(s) * LAND_FB_R[1] * (1.0 - math.cos(th)), 0.0])
        ring_dz = h1 - float(self.pose(s)[2])
        z_fwd = b.top_z + TILT_FWD_H - ring_dz
        if float(self.pose(s)[2]) > z_fwd + 0.003:
            ee = np.array([self.pose(s)[0], self.pose(s)[1], z_fwd])
            yield from self.move(s, np.concatenate([ee, qt]), max_step=DESCEND_STEP, tol=0.003, rot_tol=3.0, max_actions=8,
                                 settle=True)
            h1 = float(self.pose(s)[2]) + ring_dz
            r1b, _ = self._held_ring(h1 - tdh, r1, TILT_WIN)
            if r1b is not None:
                r1 = r1b
        r1, n1 = yield from self._tilt_servo(s, qt, c - pre, r1, h1 - tdh, TILT_SERVO_MAX, TILT_SERVO_STEP)
        ee = self.pose(s)[:3] + np.array([pre[0], pre[1], 0.0])
        stf = yield from self.move(s, np.concatenate([ee, qt]), max_step=CARRY_STEP, tol=0.003, rot_tol=3.0, max_actions=12,
                                   settle=True)
        yield from self.wait(1)
        h1 = float(self.pose(s)[2]) + ring_dz
        r2, _ = self._held_ring(h1 - tdh, (c if r1 is None else r1 + pre), TILT_WIN)
        n2, err2 = 0, None
        if r2 is not None:
            r2, n2 = yield from self._tilt_servo(s, qt, c, r2, h1 - tdh, TILT_SERVO_MAX, TILT_SERVO_STEP)
            err2 = None if r2 is None else float(np.linalg.norm(c - r2))
        h1 = float(self.pose(s)[2]) + ring_dz
        if err2 is None or err2 > TILT_OVER_TOL:
            ee = self.pose(s)[:3] - np.array([pre[0], pre[1], 0.0])
            yield from self.move(s, np.concatenate([ee, qt]), max_step=CARRY_STEP, tol=0.006, rot_tol=3.0, max_actions=10)
            yield from self._rotate_to(s, q0, held=True)
            self.event("tilt_place", side=s, cell=cell, ok=False, why="not_over_cell", fwd=stf,
                       err_mm=None if err2 is None else round(err2 * 1000, 1), q3=None if self.elbow(s) is None else round(self.elbow(s), 3),
                       actions=self.actions_used - a0)
            return "fallback"
        rr = LAND_FB_R[1]
        ring_c_rel = b.top_z + DROP_GAP + TILT_REL_H + rr * math.sin(th) + 0.5 * float(held["height"]) * math.cos(th)
        z_goal = ring_c_rel + 0.5 * float(held["height"]) * math.cos(th) - ring_dz
        if float(self.pose(s)[2]) > z_goal:
            ee = np.array([self.pose(s)[0], self.pose(s)[1], z_goal])
            yield from self.move(s, np.concatenate([ee, qt]), max_step=DESCEND_STEP, tol=0.003, rot_tol=3.0, max_actions=12,
                                 settle=True)
        h2 = float(self.pose(s)[2]) + ring_dz
        n3, err3 = 0, None
        yield from self.wait(1)
        r3, _ = self._held_ring(h2 - tdh, (c if r2 is None else r2), TILT_WIN)
        if r3 is not None:
            r3, n3 = yield from self._tilt_servo(s, qt, c, r3, h2 - tdh, TILT_SERVO_MAX, 0.006)
            err3 = None if r3 is None else float(np.linalg.norm(c - r3))
        yield from self.wait(FAR_SETTLE)
        tip = np.asarray(self.tip_of(s), float)
        self.event("tilt_place", side=s, cell=cell, ok=True, deg=deg, carry=st0, fwd=stf, sc0=round(sc0), sc1=round(sc1),
                   swing_mm=None if swing is None else round(swing * 1000, 1), rise_mm=round(rise * 1000, 1),
                   servo=[n1, n2, n3], err_mm=[None if err2 is None else round(err2 * 1000, 1),
                                               None if err3 is None else round(err3 * 1000, 1)],
                   ring_h_mm=round(h2 * 1000, 1), q3=None if self.elbow(s) is None else round(self.elbow(s), 3),
                   rot_err=round(rot_err, 1), actions=self.actions_used - a0)
        self.event("release", side=s, cell=cell, tip=np.round(tip, 4), target=np.round(c, 4), status="tilted",
                   jaw_off_mm=None if jo is None else np.round(jo * 1000, 1))
        self.grip[s] = GRIP_RELEASE
        self.my_cells.add(cell)
        yield from self.wait(2)
        self.grip[s] = GRIP_OPEN
        yield from self.wait(LIFT_WAIT)
        z_safe = max(float(self.pose(s)[2]) + 0.025, float(self.off[s][2]) + float(b.top_z) + SAFE_ABOVE)
        ee = np.array([self.pose(s)[0], self.pose(s)[1], z_safe])
        st1 = yield from self.move(s, np.concatenate([ee, qt]), max_step=EMPTY_DESCEND_STEP, tol=0.006, rot_tol=3.0,
                                   max_actions=10)
        cur = self.pose(s)[:3]
        d = self.home[s][:2] - cur[:2]
        n = float(np.linalg.norm(d))
        ee = cur + (np.array([d[0], d[1], 0.0]) / n * min(RETRACT_DIST, max(n - 0.05, 0.0)) if n > 1e-6 else np.zeros(3))
        st2 = yield from self.move(s, np.concatenate([ee, qt]), max_step=EMPTY_DESCEND_STEP, tol=0.008, rot_tol=3.0,
                                   max_actions=10)
        rot_back = yield from self._rotate_to(s, q0)
        self.event("tilt_depart", side=s, status=[st1, st2], rot_err=round(rot_back, 1),
                   q3=None if self.elbow(s) is None else round(self.elbow(s), 3), actions=self.actions_used - a0)
        return True

    def _outer_reach(self, s, cell, held):
        """FAR_OUTER: the held ring was picked from the arm's outer own slot and goes to a centre cell (reach-limit carry)."""
        if cell not in FAR_OUTER_CELLS or held.get("from_xy") is None or self.board is None:
            return False
        out = (float(self.board.center[0]) - float(held["from_xy"][0])) * self.inward(s)
        return out >= FAR_OUTER_DX

    def _far_place(self, s, cell, held, xy, b, up, guard, jo):
        """FAR_PATH placement of the held ring at an at-limit (arm, cell) pair: pre-point carry, elbow-capped descent,
        release, rising departure (see FAR_PATH)."""
        a0 = self.actions_used
        xy = np.asarray(xy, float)
        t0 = np.asarray(self.tip_of(s), float)
        d = xy - t0[:2]
        n = float(np.linalg.norm(d))
        u = d / n if n > 1e-6 else np.array([0.0, 1.0])
        p1 = xy - FAR_PRE * u
        st0 = yield from self.move_ramped(s, self.ee_for_tip(s, [p1[0], p1[1], b.top_z + CARRY_ABOVE]), guard=guard)
        if st0 == "slipped":
            yield from self._guard_putback(s, held, "carry")
            return "guard_putback"
        q3_p1 = self.elbow(s)
        if self.obs["wrist"].get(s) is not None:
            e, r = self.wrist_err(s, v=WRIST_V_CLOSE)
            self.event("carry_check", side=s, cell=cell, held=bool(r is not None and np.linalg.norm(e) < 0.35 * r["d"]),
                       err_px=None if r is None else np.round(e, 1), d_px=None if r is None else round(r["d"], 1))
        drop_z = b.top_z + held["grasp_dz"] + DROP_GAP + up
        st1, q3max = yield from self._far_descend(s, [xy[0], xy[1], drop_z])
        adv = None
        if st1 != "reached":
            t = np.asarray(self.tip_of(s), float)
            if t[2] > drop_z + 0.002:
                yield from self.go_tip(s, [t[0], t[1], drop_z], step=FAR_STEP, tol=0.003, max_actions=12, settle=True)
            if FAR_LOW_ADVANCE:
                t1 = np.asarray(self.tip_of(s), float)
                adv, q3a = yield from self._far_descend(s, [xy[0], xy[1], drop_z], max_actions=FAR_ADV_MAX)
                q3max = q3a if q3max is None else (q3max if q3a is None else max(q3max, q3a))
                t2 = np.asarray(self.tip_of(s), float)
                self.event("far_advance", side=s, cell=cell, status=adv,
                           moved_mm=round(float(np.linalg.norm(t2[:2] - t1[:2])) * 1000, 1),
                           short_mm=round(float(np.linalg.norm(xy - t2[:2])) * 1000, 1),
                           q3=None if self.elbow(s) is None else round(self.elbow(s), 3))
        yield from self.wait(FAR_SETTLE)
        self.event("far_settle", side=s, cell=cell, n=FAR_SETTLE)
        tip = np.asarray(self.tip_of(s), float)
        q3r = self.elbow(s)
        self.event("far_path", side=s, cell=cell, carry=st0, descend=st1, advance=adv, p1=np.round(p1, 4),
                   q3_p1=None if q3_p1 is None else round(q3_p1, 3), q3_max=None if q3max is None else round(q3max, 3),
                   q3_release=None if q3r is None else round(q3r, 3),
                   short_mm=round(float(np.linalg.norm(xy - tip[:2])) * 1000, 1), actions=self.actions_used - a0)
        self.event("release", side=s, cell=cell, tip=np.round(tip, 4), target=np.round(xy, 4), status=st1,
                   jaw_off_mm=None if jo is None else np.round(jo * 1000, 1))
        self.grip[s] = GRIP_RELEASE
        self.my_cells.add(cell)
        yield from self.wait(2)
        self.grip[s] = GRIP_OPEN
        yield from self._far_depart(s, u, b)
        return True

    def _far_descend(self, s, tip_goal, tol=0.003, max_actions=40):
        """Straight slow descent of arm s to ``tip_goal``; stops advancing once the elbow reaches FAR_Q3_CAP.
        Returns (status, max elbow seen): 'reached' / 'capped' / 'stalled' / 'timeout'."""
        goal = self.ee_for_tip(s, tip_goal)
        self.hold[s] = goal.copy()
        stall, prev, q3max, q3_prev = 0, None, None, None
        for _ in range(max_actions):
            cur = self.pose(s)
            q3 = self.elbow(s)
            if q3 is not None:
                q3max = q3 if q3max is None else max(q3max, q3)
                rise = 0.0 if (q3_prev is None or not FAR_LOW_ADVANCE) else max(q3 - q3_prev, 0.0)
                if q3 + rise >= FAR_Q3_CAP:
                    self.hold[s] = cur.copy()
                    return "capped", q3max
                q3_prev = q3
            err = float(np.linalg.norm(goal[:3] - cur[:3]))
            if err <= tol:
                self.hold[s] = cur.copy()
                return "reached", q3max
            moved = None if prev is None else float(np.linalg.norm(cur[:3] - prev[:3]))
            if moved is not None and moved < 0.0008:
                stall += 1
                if stall >= 4:
                    self.hold[s] = cur.copy()
                    self.event("stall", side=s, goal=goal[:3].round(4), err=round(err, 4), far=True)
                    return "stalled", q3max
            else:
                stall = 0
            prev = cur.copy()
            step = FAR_STEP_SLOW if q3 is not None and q3 >= FAR_Q3_SLOW else FAR_STEP
            yield self._action({s: self._step_toward(s, goal, step)})
        self.hold[s] = self.pose(s).copy()
        return "timeout", q3max

    def _far_depart(self, s, u, b):
        """Leave a FAR_PATH release: LIFT_WAIT with the gripper open, rise to board top + LIFT_ABOVE while moving
        FAR_DEPART_BACK per unit rise back along -u, then RETRACT_DIST toward home at that height."""
        a0 = self.actions_used
        yield from self.wait(LIFT_WAIT)
        t0 = np.asarray(self.tip_of(s), float)
        z = b.top_z + LIFT_ABOVE
        rise = max(z - float(t0[2]), 0.0)
        p = t0[:2] - u * (FAR_DEPART_BACK * rise)
        q3a = self.elbow(s)
        st1 = yield from self.go_tip(s, [p[0], p[1], z], step=FAR_DEPART_STEP, tol=0.004, max_actions=8)
        q3b = self.elbow(s)
        t1 = np.asarray(self.tip_of(s), float)
        h = np.asarray(self.tip_of(s, self.home[s]), float)
        d = h[:2] - t1[:2]
        n = float(np.linalg.norm(d))
        p2 = t1[:2] + (d / n) * min(RETRACT_DIST, max(n - 0.05, 0.0)) if n > 1e-6 else t1[:2]
        st2 = yield from self.go_tip(s, [p2[0], p2[1], z], step=EMPTY_DESCEND_STEP, tol=0.008, max_actions=10)
        self.event("far_depart", side=s, status=[st1, st2], rise_mm=round(rise * 1000, 1),
                   back_mm=round(FAR_DEPART_BACK * rise * 1000, 1), q3=[None if q3a is None else round(q3a, 3),
                                                                        None if q3b is None else round(q3b, 3)],
                   to=np.round(self.tip_of(s), 4), actions=self.actions_used - a0)

    def to_view(self, sides=SIDES):
        for s in sides:
            if self.board is not None:
                yield from self.lift_clear(s, self.board.top_z + SAFE_ABOVE)
        st = yield from self.move_both({s: self.view_pose(s) for s in sides}, tol=0.012, rot_tol=6.0, max_actions=25)
        yield from self.wait(1)
        return st

    def _parked(self, s):
        """PARK_KEEP: arm s is at its home pose (within PARK_KEEP_POS and PARK_KEEP_ROT)."""
        p = self.pose(s)
        return (p is not None and float(np.linalg.norm(p[:3] - self.home[s][:3])) <= PARK_KEEP_POS
                and G.q_angle_deg(p[3:], self.home[s][3:]) <= PARK_KEEP_ROT)

    def go_home(self):
        """Park both arms at their home poses, grippers open (public: gripper open; parking is our choice)."""
        self.phase("home")
        for s in SIDES:
            self.grip[s] = GRIP_OPEN
            if PARK_KEEP and self._parked(s):
                self.event("park_keep", side=s)
                continue
            if self.board is not None and s in self.off:
                yield from self.lift_clear(s, self.board.top_z + SAFE_ABOVE)
        mid = {s: np.concatenate([self.home[s][:3] + [0, 0, VIEW_UP], self.home[s][3:]]) for s in SIDES}
        yield from self.move_both(mid, tol=0.02, rot_tol=8.0, max_actions=20)
        st = yield from self.move_both({s: self.home[s] for s in SIDES}, tol=0.006, rot_tol=3.0, max_actions=15)
        self.event("home", status=st, err={s: round(float(np.linalg.norm(self.pose(s)[:3] - self.home[s][:3])), 4)
                                           for s in SIDES})
        return st

    def _handover_slot(self, s, cell, xy):
        """After arm ``s``'s carry stalled: the table spot to leave the ring at for the other arm, or None.

        Only when the stall is HANDOVER_ERR or more from the target, the cell lies on the other arm's side of the
        measured board centre and the budget allows.  Slot: a start position of one of the other arm's rings with
        nothing seen there now, nearer to arm ``s``'s home (end-effector xy) than where it stalled; the one nearest
        the cell."""
        o = "right" if s == "left" else "left"
        if o not in self.usable or self.own_home is None or self.board is None:
            return None
        err = float(np.linalg.norm(self.tip_of(s)[:2] - np.asarray(xy, float)[:2]))
        c = self.board.cell_xy(cell)
        side = float((c[0] - self.board.center[0]) * self.inward(s)) / float(self.board.pitch)
        if err < HANDOVER_ERR or side < HANDOVER_SIDE or self.left_budget() < HANDOVER_MIN_BUDGET:
            self.event("handover_skip", side=s, cell=cell, err_mm=round(err * 1000, 1), side_pitch=round(side, 2),
                       left=self.left_budget())
            return None
        reach = float(np.linalg.norm(self.pose(s)[:2] - self.home[s][:2]))
        slots = []
        for h in self.own_home:
            h = np.asarray(h, float)
            if self.pick_side({"xy": h}) != o or any(np.linalg.norm(h - q) < 0.045 for q in self.seen_xy):
                continue
            if float(np.linalg.norm(self.ee_for_tip(s, [h[0], h[1], 0.0])[:2] - self.home[s][:2])) > reach - HANDOVER_MARGIN:
                continue
            slots.append(h)
        if not slots:
            self.event("handover_no_slot", side=s, cell=cell, err_mm=round(err * 1000, 1), reach=round(reach, 3))
            return None
        slot = min(slots, key=lambda h: float(np.linalg.norm(h - c)))
        self.event("handover_plan", side=s, cell=cell, slot=np.round(slot, 4), err_mm=round(err * 1000, 1),
                   reach=round(reach, 3))
        return slot

    def _handover(self, s, held, slot):
        """Carry the held ring over to ``slot`` at the carry height, set it down there (as a relay does) and park."""
        self.phase("handover", side=s, slot=np.round(slot, 4))
        base = float(held.get("base_z", 0.0))
        tgt = np.asarray(slot, float)
        jo = held.get("jaw_off")
        if jo is not None:
            tgt = tgt + jo
        up = float(held.get("slip", 0.0)) if RELAY_SLIP else 0.0
        t = self.tip_of(s)
        carry_z = self.board.top_z + CARRY_ABOVE
        yield from self.go_tip(s, [t[0], t[1], carry_z], step=DESCEND_STEP, max_actions=8)
        st = yield from self.move_ramped(s, self.ee_for_tip(s, [tgt[0], tgt[1], carry_z]))
        before_xy = list(self.seen_xy)
        yield from self.go_tip(s, [tgt[0], tgt[1], base + held["height"] + RELAY_HOP + up], step=DESCEND_STEP,
                               max_actions=10)
        yield from self.go_tip(s, [tgt[0], tgt[1], base + held["grasp_dz"] + DROP_GAP + up], step=DESCEND_STEP,
                               tol=0.003, max_actions=12, settle=True)
        self.grip[s] = GRIP_RELEASE
        yield from self.wait(2)
        self.grip[s] = GRIP_OPEN
        yield from self.go_tip(s, [tgt[0], tgt[1], base + SAFE_ABOVE], step=EMPTY_DESCEND_STEP, max_actions=10)
        old = np.asarray(held["from_xy"], float)
        k = int(np.argmin([np.linalg.norm(np.asarray(h, float) - old) for h in self.own_home]))
        self.own_home[k] = np.asarray(slot, float).copy()
        self.relayed.append(np.asarray(slot, float).copy())
        self.event("handover_done", side=s, status=st, slot=np.round(slot, 4), up_mm=round(up * 1000, 1))
        yield from self.go_home()
        self._confirm_relay(self.observe("handover_confirm"), slot, before_xy)

    def _guard_budget(self):
        """Actions a put-back and redone pick need before this turn can still be finished (and waited for)."""
        return HOLD_GUARD_MIN_BUDGET - (115 if self.turn >= 4 else 0)

    def _guard_for(self, s, held, cell):
        """Hold-guard state for this carry: the hold-check ring mask, "tilted" (ring already turned after the lift), or
        None (guard off / no usable mask / ratio out of the validated range / no trips or budget left)."""
        if not HOLD_GUARD:
            return None
        hm, ratio = self.guard_mask.pop(s, (None, None))
        if hm is None or ratio is None:
            return None
        if self.guard_trips >= HOLD_GUARD_MAX or self.left_budget() < self._guard_budget():
            self.event("guard_skip", side=s, cell=cell, why="trips" if self.guard_trips >= HOLD_GUARD_MAX else "budget",
                       left=self.left_budget())
            return None
        if ratio < HOLD_GUARD_RATIO[0]:
            self.event("guard_trip", side=s, where="lift", ratio=round(ratio, 3), cell=cell)
            return "tilted"
        if ratio > HOLD_GUARD_RATIO[1]:
            self.event("guard_skip", side=s, cell=cell, why="ratio", ratio=round(ratio, 3))
            return None
        return hm

    def _guard_putback(self, s, held, where):
        """The held ring left its hold pose: set it back down where it was picked (slowly, at the carry height, then
        down to the release height over its own start, slip-raised), open, park.  The ring keeps its tracked start
        position; the turn is redone from a fresh head view (a ring that fell elsewhere is not tracked as ours)."""
        self.guard_trips += 1
        self.phase("guard_putback", side=s, where=where)
        t0 = self.tip_of(s)
        a0 = self.actions_used
        base = float(held.get("base_z", 0.0))
        tgt = np.asarray(held["pick_xy"], float)
        up = float(held.get("slip", 0.0)) if RELAY_SLIP else 0.0
        carry_z = max(float(t0[2]), base + held["height"] + RELAY_HOP + up)
        if where == "carry":
            st = yield from self.move_ramped(s, self.ee_for_tip(s, [tgt[0], tgt[1], carry_z]))
        else:
            st = "at_pick"
        yield from self.go_tip(s, [tgt[0], tgt[1], base + held["grasp_dz"] + DROP_GAP + up], step=DESCEND_STEP,
                               tol=0.003, max_actions=14, settle=True)
        self.grip[s] = GRIP_RELEASE
        yield from self.wait(2)
        self.grip[s] = GRIP_OPEN
        yield from self.go_tip(s, [tgt[0], tgt[1], held["safe_z"]], step=EMPTY_DESCEND_STEP, max_actions=10)
        self.event("guard_putback", side=s, where=where, status=st, trips=self.guard_trips,
                   from_tip=np.round(t0, 4), to=np.round(tgt, 4), actions=self.actions_used - a0)

    def _relay_slot(self, s, piece, cell, sc):
        """Table spot to move a badly placed ring to before its real pick, or None."""
        floor = RELAY_LATE_MIN if RELAY_LATE else RELAY_MIN_BUDGET
        if self.own_home is None or self.left_budget() < floor:
            return None
        if RELAY_GATE:
            need = 90 + 85 + (4 - self.turn) * 200 + 25
            if self.left_budget() < need:
                self.event("relay_skip_budget", left=self.left_budget(), need=need)
                return None
        xy = np.asarray(piece["xy"], float)
        inward = (xy[0] - self.home[s][0]) * self.inward(s)
        if inward > RELAY_INWARD or any(np.linalg.norm(xy - r) < 0.02 for r in self.relayed):
            return None
        occupied = [np.asarray(p["xy"], float) for p in sc["pieces"]]
        slots = []
        for h in self.own_home:
            h = np.asarray(h, float)
            if (h[0] - self.home[s][0]) * self.inward(s) <= RELAY_INWARD + 0.03:
                continue
            if any(np.linalg.norm(h - o) < 0.045 for o in occupied):
                continue
            if self.pick_side({"xy": h}) != s:
                continue
            slots.append(h)
        if not slots:
            self.event("relay_no_slot", side=s, xy=np.round(xy, 4))
            return None
        c = self.board.cell_xy(cell)
        slot = min(slots, key=lambda h: float(np.linalg.norm(h - c)))
        if RELAY_LATE and self.left_budget() < RELAY_MIN_BUDGET:
            self.event("relay_late", side=s, left=self.left_budget(), floor=RELAY_LATE_MIN, cell=cell)
        self.event("relay_plan", side=s, xy=np.round(xy, 4), slot=np.round(slot, 4), cell=cell,
                   inward=round(inward, 3))
        return slot

    def _relay(self, s, piece, slot):
        """Pick ``piece`` and set it down on the table at ``slot`` (low, slow hop), then park at home."""
        self.phase("relay", side=s, slot=np.round(slot, 4))
        self.relayed.append(np.asarray(slot, float).copy())
        held = yield from self.pick(s, piece)
        if held is None:
            self.event("relay_pick_failed", side=s)
            self.relayed.append(np.asarray(piece["xy"], float).copy())
            yield from self.go_home()
            return False
        base = float(piece.get("base_z", piece["top_z"] - piece["height"]))
        tgt = np.asarray(slot, float)
        jo = held.get("jaw_off")
        if jo is not None:
            tgt = tgt + jo
        up = float(held.get("slip", 0.0)) if RELAY_SLIP else 0.0
        hop_z = base + held["height"] + RELAY_HOP + up
        t = self.tip_of(s)
        yield from self.go_tip(s, [t[0], t[1], hop_z], step=DESCEND_STEP, max_actions=10)
        st = yield from self.move_ramped(s, self.ee_for_tip(s, [tgt[0], tgt[1], hop_z]))
        before_xy = self.seen_xy.copy()
        yield from self.go_tip(s, [tgt[0], tgt[1], base + held["grasp_dz"] + DROP_GAP + up], step=DESCEND_STEP,
                               tol=0.003, max_actions=12, settle=True)
        self.grip[s] = GRIP_RELEASE
        yield from self.wait(2)
        self.grip[s] = GRIP_OPEN
        yield from self.go_tip(s, [tgt[0], tgt[1], base + SAFE_ABOVE], step=EMPTY_DESCEND_STEP, max_actions=10)
        old = np.asarray(piece["xy"], float)
        k = int(np.argmin([np.linalg.norm(np.asarray(h, float) - old) for h in self.own_home]))
        self.own_home[k] = np.asarray(slot, float).copy()
        self.taken = max(self.taken, 0)
        self.event("relay_done", side=s, status=st, slot=np.round(slot, 4), up_mm=round(up * 1000, 1))
        yield from self.go_home()
        if RELAY_SLIP:
            self._confirm_relay(self.observe("relay_confirm"), slot, before_xy)
        return True

    def _confirm_relay(self, sc, slot, before):
        """After a relay: is the ring at the slot still tracked as ours?  If not, adopt the one new flat ring
        that appeared near the slot (positions seen before the relay are not it).  Returns the outcome."""
        if sc is None or self.own_home is None:
            return "no_scene"
        slot = np.asarray(slot, float)
        k = int(np.argmin([np.linalg.norm(np.asarray(h, float) - slot) for h in self.own_home]))
        if any(p.get("own") and np.linalg.norm(p["xy"] - self.own_home[k]) < OWN_TRACK_R for p in sc["pieces"]):
            self.event("relay_confirm", outcome="tracked")
            return "tracked"
        cands = [p for p in sc["pieces"] if not p["on_board"] and self._ring_like(p)
                 and np.linalg.norm(p["xy"] - slot) < RELAY_ADOPT_R
                 and not any(np.linalg.norm(p["xy"] - b) < 0.02 for b in before)]
        near = [p for p in sc["pieces"] if not p["on_board"] and np.linalg.norm(p["xy"] - slot) < RELAY_ADOPT_R]
        if not cands:
            self.event("relay_confirm", outcome="lost",
                       near=[{"xy": np.round(p["xy"], 4), "h_mm": round(p["height"] * 1000, 1),
                              "a": round(p["area_cm2"], 2)} for p in near])
            return "lost"
        p = min(cands, key=lambda q: float(np.linalg.norm(q["xy"] - slot)))
        self.own_home[k] = np.asarray(p["xy"], float).copy()
        self._classify(sc)
        self.event("relay_confirm", outcome="adopted", xy=np.round(p["xy"], 4),
                   dist_mm=round(float(np.linalg.norm(p["xy"] - slot)) * 1000, 1))
        return "adopted"

    def _adopt_dropped(self, sc, cell):
        """A ring that fell short of the board shows up as a new ring-like piece off the board: track it
        as ours (it is the only new object; positions of everything seen before are remembered)."""
        if self.board is None or self.own_home is None:
            return
        c = self.board.cell_xy(cell)
        known = list(self.seen_xy)
        cands = [p for p in sc["pieces"] if not p["on_board"] and self._ring_like(p)
                 and not any(np.linalg.norm(p["xy"] - k) < 0.02 for k in known)
                 and np.linalg.norm(p["xy"] - c) < 0.25]
        if not cands:
            self.event("recover_none", cell=cell)
            return
        p = min(cands, key=lambda q: float(np.linalg.norm(q["xy"] - c)))
        self.own_home.append(np.asarray(p["xy"], float).copy())
        self.event("recover_adopt", cell=cell, xy=np.round(p["xy"], 4), dist=round(float(np.linalg.norm(p["xy"] - c)), 3))
        self._classify(sc)

    def wait_opponent(self, expect_on_board, idle_start=None):
        """Hold both arms at home until the opponent's move is over."""
        self.phase("wait_opponent", expect=expect_on_board)
        yield from self.wait(OPP_SETTLE)
        ref = V.gray_smooth(self.obs["img"])
        hist = [ref]
        started, still, peak = None, 0, 0
        ref_top = V.gray_smooth(self.img_turn)[:OPP_TOP_ROWS] if OPP_END and self.img_turn is not None else None
        top_left, end_n, prev = False, 0, ref
        for i in range(OPP_WAIT_MAX):
            yield self._action({s: self.home[s] for s in SIDES})
            g = V.gray_smooth(self.obs["img"])
            hist.append(g)
            dr = V.smooth_change(g, ref)
            if ref_top is not None:
                top = V.smooth_change(g[:OPP_TOP_ROWS], ref_top)
                d1 = V.smooth_change(g, prev)
                prev = g
                if top > OPP_TOP_START:
                    top_left = True
                end_n = end_n + 1 if (top_left and top < OPP_TOP_DONE and d1 < OPP_STILL_PX) else 0
            if started is None:
                if dr > OPP_START_PX:
                    started = i + 1
                    self.event("opponent_started", after=i + 1, changed=dr)
                elif i + 1 >= (OPP_IDLE_START if idle_start is None else idle_start):
                    self.event("opponent_not_started", waited=i + 1)
                    return "not_started"
                continue
            peak = max(peak, dr)
            d = V.smooth_change(g, hist[max(len(hist) - 1 - OPP_LAG, 0)])
            still = still + 1 if d < OPP_STILL_PX else 0
            if ref_top is not None and end_n >= OPP_END_N:
                self.event("opponent_still", after=i + 1, peak=peak, departure=dr, by="top_band", top=top, still=still)
                return "done"
            if still >= OPP_STILL_N and (dr < 0.8 * peak or still >= 3 * OPP_STILL_N):
                self.event("opponent_still", after=i + 1, peak=peak, departure=dr)
                return "done"
            hist = hist[-(OPP_LAG + 1):]
        self.event("opponent_timeout", peak=peak)
        return "timeout"


    def _abort(self, reason):
        self.event("abort", reason=reason)
        self.save_frame(f"abort_{reason}", depth=True)
        yield from self.go_home()
        self.event("finished", turns=self.turn, actions=self.actions_used)
        yield from self._idle()

    def _run(self):
        """One evaluation episode from a fresh state: calibrate, then play (no state from earlier episodes)."""
        self.phase("observe")
        self.save_frame("first", depth=True)
        yield from self._full_run()

    def _full_run(self):
        ok = yield from self.start_view()
        if not ok:
            yield from self._abort("no_reachable_pitch")
            return
        self.save_frame("start_view", depth=True)
        if not self.fit_table():
            yield from self._abort("no_table_plane")
            return
        for s in SIDES:
            if s != SIDES[0] and len(self.pairs(SIDES[0])) >= N_CALIB_MIN:
                self.event("arm_calibration_skipped", side=s, base=SIDES[0], base_points=len(self.pairs(SIDES[0])))
                continue
            n = yield from self.calibrate_arm(s)
            self.event("arm_calibrated", side=s, points=n)
            yield from self.move(s, self.view_pose(s), tol=0.012, rot_tol=6.0, max_actions=20)
        ok = self.fit_maps()
        if CAL_REFIT and ok and self.cal_refit == "used":
            ok = self._cal_refit_check()
        if CAL_SUSPECT and ok and self.cal_refit == "suspect":
            self._cal_suspect_select()
        skipped = [s for s in SIDES if s not in self.z_contact]
        if not ok and skipped:
            for s in skipped:
                n = yield from self.calibrate_arm(s)
                self.event("arm_calibrated", side=s, points=n, fallback=True)
                yield from self.move(s, self.view_pose(s), tol=0.012, rot_tol=6.0, max_actions=20)
            ok = self.fit_maps()
        if not ok:
            yield from self._abort("calibration")
            return
        self.seed_other_arm()
        yield from self.to_view()
        sc = self.observe("scene0")
        if sc is None or self.board is None:
            yield from self._abort("no_board")
            return
        yield from self._turns(sc)

    def _turns(self, sc):
        attempts = 0
        while self.turn < 5 and self.left_budget() > 70 and attempts < 9:
            attempts += 1
            if sc is None:
                yield from self.to_view()
                sc = self.observe(f"turn{self.turn}_retry")
                if sc is None:
                    break
            occupied = self._occupied(sc)
            mine = [p for p in sc["pieces"] if not p["on_board"] and p.get("own")
                    and sum(np.linalg.norm(p["xy"] - m_) < 0.01 for m_ in self.missed) < 2
                    and not any(np.linalg.norm(p["xy"] - u_) < 0.015 for u_ in self.unreachable)]
            empty = [k for k in range(9) if k not in occupied]
            self.event("turn", turn=self.turn, occupied=sorted(occupied), empty=empty, own_free=len(mine))
            self.img_turn = None if self.obs["img"] is None else self.obs["img"].copy()
            if not mine or not empty:
                self.event("nothing_to_play", own_free=len(mine), empty=len(empty))
                break
            if PLAN:
                piece, cell = self.choose_move_plan(mine, empty)
            elif CELL_PRIO:
                piece, cell = self.choose_move_prio(mine, empty)
            else:
                piece, cell = self.choose_move(mine, empty)
            if self.turn == 3 and not CELL_PRIO and not PLAN:
                piece, cell = self.lookahead_move(mine, empty, piece, cell)
            s = self.pick_side(piece)
            if C7_RIGHT:
                s = self._c7_right_side(s, piece, cell)
            self.last_side = s
            if RELAY:
                slot = self._relay_slot(s, piece, cell, sc)
                if slot is not None:
                    done = yield from self._relay(s, piece, slot)
                    sc = self.observe_home(f"turn{self.turn}_relayed")
                    if sc is None:
                        yield from self.to_view()
                        sc = self.observe(f"turn{self.turn}_relayed_view")
                    continue
            held = yield from self.pick(s, piece)
            if held is not None:
                self.taken += 1
            if held is None:
                self.event("pick_failed", side=s, xy=np.round(piece["xy"], 4), why="no_hold")
                self.missed.append(np.asarray(piece["xy"], float).copy())
                sc = None
                continue
            pres = yield from self.place(s, cell, held)
            if pres == "guard_putback":
                self.taken -= 1
                yield from self.go_home()
                r = yield from self.wait_opponent(expect_on_board=2 * self.turn + 1, idle_start=HOLD_GUARD_WATCH)
                self.event("guard_watch", opp=r)
                if r != "not_started":
                    self.turn += 1
                    if self.turn >= 5:
                        break
                    sc = yield from self.observe_after_wait(f"turn{self.turn}_putback_opp")
                    continue
                sc = self.observe_home(f"turn{self.turn}_putback")
                if sc is None:
                    yield from self.to_view()
                    sc = self.observe(f"turn{self.turn}_putback_view")
                continue
            if pres == "handed_over":
                self.taken -= 1
                sc = self.observe_home(f"turn{self.turn}_handover")
                if sc is None:
                    yield from self.to_view()
                    sc = self.observe(f"turn{self.turn}_handover_view")
                continue
            yield from self.go_home()
            sc = self.observe_home(f"turn{self.turn}_placed")
            if LAND_FB:
                self._land_fb_measure(s, cell, held)
            res = self.check_placement(sc, cell, s, held) if sc is not None else "unchecked"
            if res == "missed_pick":
                self.event("pick_failed", side=s, xy=np.round(piece["xy"], 4))
                self.missed.append(np.asarray(piece["xy"], float).copy())
                continue
            if res != "ok" and sc is not None and FIX_PLACEMENT:
                fixed = yield from self.fix_placement(sc, cell)
                if fixed:
                    sc = self.observe(f"turn{self.turn}_fixed")
                    res = self.check_placement(sc, cell, s, None)
            if MISS_NOWAIT and res == "missing" and sc is not None:
                if RECOVER:
                    self._adopt_dropped(sc, cell)
                r = yield from self.wait_opponent(expect_on_board=2 * self.turn + 1, idle_start=MISS_WATCH)
                self.event("miss_nowait", cell=cell, opp=r)
                if r == "not_started":
                    sc = self.observe_home(f"turn{self.turn}_after_miss")
                    continue
                sc = yield from self.observe_after_wait(f"turn{self.turn}_after_miss_opp")
                self.turn += 1
                continue
            self.turn += 1
            if self.turn >= 5:
                break
            r = yield from self.wait_opponent(expect_on_board=2 * self.turn)
            if r == "not_started":
                sc = yield from self.observe_after_wait(f"turn{self.turn}_no_opponent")
                if sc is not None and FIX_PLACEMENT:
                    fixed = yield from self.fix_placement(sc, cell)
                    if fixed:
                        yield from self.go_home()
                        yield from self.wait_opponent(expect_on_board=2 * self.turn)
            sc = yield from self.observe_after_wait(f"turn{self.turn}_start")
        yield from self.go_home()
        self.save_frame("final", depth=True)
        self.event("finished", turns=self.turn, actions=self.actions_used,
                   bias_mm={k: np.round(v * 1000, 1) for k, v in self.bias.items()})
        yield from self._idle()

    def observe_home(self, tag):
        """Parse the head frame with both arms parked at home; None if it does not look complete.

        Complete: board found where it was, and every own ring not yet taken is seen off the
        board (the arms at home stand beside the board and the ring row, not over them)."""
        sc = self.observe(f"{tag}_home")
        ok = sc is not None and sc.get("board") is not None and self.board is not None \
            and np.linalg.norm(sc["board"].center - self.board.center) < 0.03
        if ok and self.own_home is not None:
            free = sum(1 for p in sc["pieces"] if not p["on_board"] and p.get("own"))
            ok = free >= len(self.own_home) - self.taken - 1
        self.event("scene_at_home", tag=tag, ok=bool(ok))
        return sc if ok else None

    def observe_after_wait(self, tag):
        """After the opponent's move: look from home; if that view is incomplete, from the view pose."""
        yield self._action({s: self.home[s] for s in SIDES})
        sc = self.observe_home(tag)
        if sc is None:
            yield from self.to_view()
            sc = self.observe(tag)
        return sc

    def choose_move(self, mine, empty):
        """Closest (piece, empty cell) pair; ties broken toward the far row first."""
        best, best_cost = None, 1e9
        for p in mine:
            side = self.pick_side(p)
            for k in empty:
                c = self.board.cell_xy(k)
                cost = float(np.linalg.norm(p["xy"] - c)) - 0.002 * (k // 3)
                if AFF_W:
                    cost += AFF_W * AFF_FAIL.get(side, {}).get(k, 0.5)
                if cost < best_cost:
                    best, best_cost = (p, k), cost
        return best

    def choose_move_plan(self, mine, empty):
        rings = {s: [p for p in mine if self.pick_side(p) == s] for s in SIDES}
        n0 = {s: len(v) for s, v in rings.items()}
        placed0 = self.turn
        table = (0, 10, 30, 50, 75, 100)
        memo = {}

        def val(E, nl, nr, placed):
            if placed >= 5:
                return 100.0
            if not E or nl + nr == 0:
                return float(table[placed])
            key = (E, nl, nr, placed)
            if key in memo:
                return memo[key]
            best = float(table[placed])
            for s, n in (("left", nl), ("right", nr)):
                if n == 0:
                    continue
                for c in E:
                    p = PLAN_P[s][c]
                    nl2, nr2 = (nl - 1, nr) if s == "left" else (nl, nr - 1)
                    E1 = E - {c}
                    if placed + 1 >= 5 or not E1:
                        win = val(E1, nl2, nr2, placed + 1)
                    else:
                        win = sum(val(E1 - {o}, nl2, nr2, placed + 1) for o in E1) / len(E1)
                    v = p * win + (1 - p) * val(E, nl2, nr2, placed)
                    if v > best + 1e-9:
                        best = v
            memo[key] = best
            return best

        E0 = frozenset(empty)
        cands = []
        for s in SIDES:
            if n0[s] == 0:
                continue
            nl2, nr2 = (n0["left"] - 1, n0["right"]) if s == "left" else (n0["left"], n0["right"] - 1)
            for c in E0:
                p = PLAN_P[s][c]
                E1 = E0 - {c}
                if placed0 + 1 >= 5 or not E1:
                    win = val(E1, nl2, nr2, placed0 + 1)
                else:
                    win = sum(val(E1 - {o}, nl2, nr2, placed0 + 1) for o in E1) / len(E1)
                cands.append((p * win + (1 - p) * val(E0, nl2, nr2, placed0), s, c))
        cands.sort(key=lambda t: -t[0])
        v, s, cell = cands[0]
        c_xy = self.board.cell_xy(cell)
        piece = min(rings[s], key=lambda p: float(np.linalg.norm(p["xy"] - c_xy)))
        self.event("plan_move", side=s, cell=cell, value=round(v, 2), rings=n0,
                   top=[(round(a, 1), b, c) for a, b, c in cands[:4]])
        return piece, cell

    def choose_move_prio(self, mine, empty):
        """Most reliable empty cell first; the far row is left to the opponent when possible."""
        cell = min(empty, key=lambda k: CELL_PRIO.index(k) if k in CELL_PRIO else 99)
        want = "left" if cell % 3 == 0 or (cell % 3 == 1 and CENTRE_ARM == "left") else "right"
        c = self.board.cell_xy(cell)
        own = [p for p in mine if self.pick_side(p) == want]
        if not own:
            own = [p for p in mine if cell not in self._unreachable(self.pick_side(p))] or list(mine)
        piece = min(own, key=lambda p: float(np.linalg.norm(p["xy"] - c)))
        if RIGHT_KEEP:
            piece, cell, want = self._right_keep(mine, empty, piece, cell, want)
        self.event("prio_move", cell=cell, want=want, side=self.pick_side(piece), xy=np.round(piece["xy"], 4))
        return piece, cell

    def _ring_slot(self, xy):
        """RIGHT_KEEP: the start slot (LO / LM / LC / RI / RO: x rank of the episode's five own_home positions) of a ring
        lying within RIGHT_KEEP_SLOT_R of its start position, else None."""
        if self.own_home is None or len(self.own_home) != 5:
            return None
        hs = sorted(self.own_home, key=lambda h: float(h[0]))
        d = [float(np.linalg.norm(np.asarray(xy, float)[:2] - np.asarray(h, float)[:2])) for h in hs]
        i = int(np.argmin(d))
        return ("LO", "LM", "LC", "RI", "RO")[i] if d[i] <= RIGHT_KEEP_SLOT_R else None

    def _right_keep(self, mine, empty, piece, cell, want):
        """RIGHT_KEEP: (piece, cell, want) for this turn."""
        tilt_l = set(TILT_CELLS.get("left", {}))
        if self.pick_side(piece) != "right" or not tilt_l or not tilt_l <= set(empty):
            return piece, cell, want
        right = [p for p in mine if self.pick_side(p) == "right"]
        left = [p for p in mine if self.pick_side(p) == "left"]
        alt = [k for k in empty if (k % 3 == 0 or (k % 3 == 1 and CENTRE_ARM == "left")) and k not in tilt_l
               and k not in self._unreachable("left")]
        moves = [(k, p) for k in alt for p in left if (self._ring_slot(p["xy"]), k) in RIGHT_KEEP_MOVES]
        use = len(right) == 1 and bool(moves)
        self.event("right_keep", used=use, cell=cell, right_rings=len(right), left_rings=len(left), alt=sorted(alt),
                   moves=sorted([k, self._ring_slot(p["xy"])] for k, p in moves), left=self.left_budget())
        if not use:
            return piece, cell, want
        k = min((k_ for k_, _ in moves), key=lambda k_: CELL_PRIO.index(k_) if k_ in CELL_PRIO else 99)
        c = self.board.cell_xy(k)
        return min((p for k_, p in moves if k_ == k), key=lambda p: float(np.linalg.norm(p["xy"] - c))), k, "left"

    def _c7_right_side(self, s, piece, cell):
        """C7_RIGHT: the arm for this pick."""
        if not (TILT_PLACE and cell == 7 and s == "left" and "right" in self.usable and 7 in TILT_CELLS.get("right", {})):
            return s
        xy = np.asarray(piece["xy"], float)
        reach = float(np.linalg.norm(self.ee_for_tip("right", [xy[0], xy[1], 0.0])[:2] - self.home["right"][:2]))
        use = reach <= C7R_REACH
        self.event("c7_right", used=bool(use), reach=round(reach, 3), xy=np.round(xy, 4), left=self.left_budget())
        return "right" if use else s

    def _unreachable(self, s):
        """Cells arm s cannot place on (TILT_PLACE adds cell 7 for both arms)."""
        u = set(UNREACHABLE.get(s, set()))
        if TILT_PLACE:
            u -= set(TILT_CELLS.get(s, {}))
        return u

    def lookahead_move(self, mine, empty, piece, cell):
        """Before the 4th placement: do not leave a cell the arm holding the last ring cannot reach."""
        rest = [p for p in mine if p is not piece]
        if not rest:
            return piece, cell
        s_now = self.pick_side(piece)
        s_last = self.pick_side(min(rest, key=lambda p: float(np.linalg.norm(p["xy"] - self.board.center))))
        left_after = [k for k in empty if k != cell]
        bad = [k for k in left_after if k in UNREACHABLE.get(s_last, set()) and k not in UNREACHABLE.get(s_now, set())]
        self.event("lookahead", s_now=s_now, s_last=s_last, chosen=cell, bad=bad)
        if not bad:
            return piece, cell
        k = min(bad, key=lambda k_: float(np.linalg.norm(piece["xy"] - self.board.cell_xy(k_))))
        self.event("lookahead_switch", side=s_now, cell_from=cell, cell_to=k)
        return piece, k

    def _land_fb_measure(self, s, cell, held):
        """LAND_FB: locate the ring just released into ``cell`` in the current head RGB (arms at home) and store the raw
        landing error of arm ``s`` (ring centre - own cell model + correction that was in force)."""
        img = self.obs["img"]
        if img is None or self.img0 is None or self.pm is None or self.board is None:
            self.event("land_fb_meas", side=s, cell=cell, ok=False, why="inputs")
            return
        b = self.board
        c = np.asarray(b.cell_xy(cell), float)
        h = float(b.top_z - (self.table_z or 0.0)) + 0.010
        found, sc = _annulus_locate(img, self.img0, self.pm, h, c, LAND_FB_R[0], LAND_FB_R[1], LAND_FB_WIN, LAND_FB_STEP)
        if found is None:
            self.event("land_fb_meas", side=s, cell=cell, ok=False, why="no_pixels")
            return
        err = found - c
        edge = float(np.max(np.abs(err))) >= LAND_FB_WIN - 0.001
        ok = (sc >= LAND_FB_SC_MIN) and not edge and float(np.linalg.norm(err)) <= LAND_FB_ACC
        corr = np.asarray(held.get("land_fb_corr", np.zeros(2)), float)
        raw = err + corr
        use = ok and cell not in (6, 7, 8)
        if use:
            self.land_fb[s].append(raw)
        self.event("land_fb_meas", side=s, cell=cell, ok=bool(ok), used=bool(use), err_mm=np.round(err * 1000, 1),
                   raw_mm=np.round(raw * 1000, 1), score=round(float(sc)), edge=bool(edge), n=len(self.land_fb[s]))

    def check_placement(self, sc, cell, s=None, held=None):
        """'ok' / 'off' / 'missing' / 'missed_pick'; updates arm ``s``'s xy bias from the measured landing point."""
        if sc is None:
            return "missing"
        b = self.board
        c = b.cell_xy(cell)
        near = [p for p in sc["pieces"] if np.linalg.norm(p["xy"] - c) < 0.6 * b.pitch]
        if not near:
            if held is not None and any(np.linalg.norm(p["xy"] - held["from_xy"]) < 0.012 and not p["on_board"]
                                        for p in sc["pieces"]):
                return "missed_pick"
            self.event("placement_missing", cell=cell)
            return "missing"
        p = min(near, key=lambda q: np.linalg.norm(q["xy"] - c))
        err_v = p["xy"] - c
        err = float(np.linalg.norm(err_v))
        self.event("placement", cell=cell, err=round(err, 4), dxy=np.round(err_v, 4), on_board=p["on_board"],
                   side=s)
        if s is not None and p["on_board"] and err < 0.03:
            self.bias[s] = self.bias[s] + 0.7 * err_v
            self.event("bias_update", side=s, bias_mm=np.round(self.bias[s] * 1000, 1))
        if p["on_board"]:
            self.placed.append({"cell": cell, "xy": p["xy"].copy()})
        return "ok" if err <= self.place_tol() and p["on_board"] else "off"

    def place_tol(self):
        """Centre error that keeps the whole ring inside the measured cell (half pitch - ring radius)."""
        r = self.ring_r if self.ring_r is not None else 0.25 * self.board.pitch
        return max(0.5 * self.board.pitch - r, 0.003)

    def fix_placement(self, sc, cell):
        """Re-grasp the piece nearest ``cell`` and set it down on the cell centre once."""
        c = self.board.cell_xy(cell)
        near = [p for p in sc["pieces"] if np.linalg.norm(p["xy"] - c) < 0.8 * self.board.pitch]
        if not near:
            return False
        p = min(near, key=lambda q: np.linalg.norm(q["xy"] - c))
        if np.linalg.norm(p["xy"] - c) <= self.place_tol() or self.left_budget() < 150:
            return False
        self.phase("fix", cell=cell)
        s = self.choose_side(c)
        held = yield from self.pick(s, p)
        if held is None:
            return False
        yield from self.place(s, cell, held)
        yield from self.to_view([s])
        return True
