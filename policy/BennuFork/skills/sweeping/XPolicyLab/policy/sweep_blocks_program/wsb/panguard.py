
import cv2
import numpy as np

from . import livepan as LP
from .air import AirLean
from .variant import V


def change_region(rgb0, rgb1, uv, half_w, half_h, dthr):
    """Largest connected region (px) whose blurred grey level changed by more than ``dthr`` inside the window centred on
    ``uv``; None when the window is mostly outside the image."""
    if rgb0 is None or rgb1 is None or rgb0.shape != rgb1.shape:
        return None
    H, W = rgb1.shape[:2]
    cx, cy = float(uv[0]), float(uv[1])
    x0, x1 = int(max(0, cx - half_w)), int(min(W, cx + half_w))
    y0, y1 = int(max(0, cy - half_h)), int(min(H, cy + half_h))
    if x1 - x0 < half_w * 0.7 or y1 - y0 < half_h * 0.7:
        return None
    ga = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(rgb0[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY), (5, 5), 0)
    gb = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(rgb1[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY), (5, 5), 0)
    ch = (np.abs(gb.astype(np.int16) - ga.astype(np.int16)) > dthr).astype(np.uint8)
    ch = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(ch)
    return int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0


class PanGuardMixin:
    """Image-checked live-pan updates (see the module docstring)."""

    def reset(self):
        super().reset()
        self.pg_ref = None
        self.pg_n = 0

    def live_pan(self, sc, tag):
        if not V.get("pan_guard") or self.pan_now is None:
            return super().live_pan(sc, tag)
        prev_now, prev_RT, prev_fb = self.pan_now, self.pan_RT, getattr(self, "pan_fallback", None)
        rgb = None if sc.rgb is None else np.asarray(sc.rgb)[..., :3]
        ok = super().live_pan(sc, tag)
        if not ok or rgb is None:
            return ok
        lv = self.pan_now
        moved = float(np.linalg.norm(np.asarray(lv["entry"], float) - np.asarray(prev_now["entry"], float)))
        v0 = np.asarray(prev_now["out"], float)
        yaw0 = float(np.degrees(np.arctan2(v0[1], v0[0])))
        turn = abs((float(lv["yaw"]) - yaw0 + 180.0) % 360.0 - 180.0)
        if not (moved > V["pg_move"] or turn > V["pg_turn"]) or self.pg_ref is None:
            self.pg_ref = rgb.copy()
            return ok
        C = np.asarray(prev_now["xy"], float)
        a, b, c = sc.coef
        uv, _ = self.fit.project(np.array([[C[0], C[1], a * C[0] + b * C[1] + c + 0.02]]), "left")
        reg = change_region(self.pg_ref, rgb, uv[0], V["pg_half_w"], V["pg_half_h"], V["pg_dthr"])
        held = reg is not None and reg < V["pg_px"]
        self.event("pan_guard", tag=tag, moved=round(moved, 4), turn=round(turn, 1), region=reg, held=held,
                   uv=np.round(uv[0], 1).tolist(), reg_E=np.round(lv["entry"], 4).tolist(), reg_yaw=round(float(lv["yaw"]), 1),
                   kept_E=np.round(np.asarray(prev_now["entry"], float), 4).tolist(), kept_yaw=round(yaw0, 1))
        if held:
            self.pg_n += 1
            self.pan_now, self.pan_RT = prev_now, prev_RT
            if prev_fb is not None:
                self.pan_fallback = prev_fb
        else:
            self.pg_ref = rgb.copy()
        return ok


class GuardAirLean(PanGuardMixin, AirLean):
    """C52 (AirLean on the C49 parent) + live-pan jump guard."""
