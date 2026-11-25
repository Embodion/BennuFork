"""Round-21 fork (sw_f21): WRIST - the broom that has been pushed up in the right hand is brought back to the table by the wrist."""

import math

import cv2
import numpy as np

from . import f21opts as F
from .lean import rotm, unit


def handle_width(rgb, row=0.30):
    """Width (px) of the held handle in the right-wrist image at image row ``row`` (fraction of the height), or None.
    Handle = the bright yellowish run through the image centre; a run that reaches the image border is the dustpan's
    yellow merged with it and is not used."""
    if rgb is None:
        return None
    img = np.asarray(rgb)[..., :3].astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H, W = hsv.shape[:2]
    r = int(row * H)
    band = hsv[max(0, r - 4):r + 5].astype(np.float32).mean(0)
    ok = (band[:, 0] >= 14) & (band[:, 0] <= 45) & (band[:, 2] > 85) & (band[:, 1] > 30)
    c = W // 2
    if not ok[c - 5:c + 6].any():
        return None
    c = c - 5 + int(np.argmax(ok[c - 5:c + 6]))
    lo = c
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = c
    while hi < W - 1 and ok[hi + 1]:
        hi += 1
    if lo <= 1 or hi >= W - 2:
        return None
    return int(hi - lo + 1)


class WristMixin:

    def f21_wrist_w(self):
        try:
            cam = (self.obs.get("raw_vision") or {}).get("cam_right_wrist") or {}
            ws = [handle_width(cam.get("color"), r) for r in (0.22, 0.30, 0.38)]
        except Exception:
            return None
        ws = [w for w in ws if w]
        return float(np.median(ws)) if len(ws) >= 2 else None

    def head_register(self, hc, tag):
        self.f21_stroke_on = False
        if not F.on("f21_wrist"):
            yield from super().head_register(hc, tag)
            return
        first = getattr(self, "n_pass", 0) == 0
        yield from super().head_register(hc, tag)
        if first:
            self.f21_tilt, self.f21_rise, self.f21_wk = 0.0, 0.0, 1.0
            self.f21_w0 = self.f21_wrist_w()
            if self.f21_w0 is not None and not F.num("wl_w0_lo", 120.0) <= self.f21_w0 <= F.num("wl_w0_hi", 185.0):
                self.f21_w0 = None
            self.event("f21_wrist", tag=tag, ref=True, w0=self.f21_w0)
            return
        yield from self.f21_wrist_fix(hc, tag)
        self.f21_stroke_on = float(getattr(self, "f21_tilt", 0.0)) > 0.0

    def f21_wrist_fix(self, hc, tag):
        w0 = getattr(self, "f21_w0", None)
        if w0 is None:
            return
        w = self.f21_wrist_w()
        wk = float(getattr(self, "f21_wk", 1.0))
        info = {"tag": tag, "w0": w0, "w": w}
        if w is None or not 0.85 * w0 <= w <= 2.6 * w0:
            rise = float(getattr(self, "f21_rise", 0.0))
            info["kept"] = True
        else:
            rise = F.num("wl_d0", 0.08) * max(0.0, 1.0 - w0 / w)
        self.f21_rise = rise
        L = float(self.bg["al_r"]) + float(self.bg["hh"])
        on = rise >= F.num("wl_min", 0.005)
        use = max(0.0, wk * min(rise, F.num("wl_cap", 0.045)) - F.num("wl_margin", 0.002))
        th_t = math.degrees(math.asin(min(use / L, math.sin(math.radians(F.num("wl_max", 25.0)))))) if on else 0.0
        d_th = th_t - float(getattr(self, "f21_tilt", 0.0))
        st = None
        if abs(d_th) >= F.num("wl_dth", 1.5):
            tcp, _ = self.tcp_of("right", self.e_grip_r)
            st = yield from self.f21_tilt_by(d_th, n=4 + int(abs(d_th) / 4.0))
            new = self.tcp_for_head(hc)
            yield from self.rgo(np.array([new[0], new[1], float(tcp[2])]), max_step=0.01, max_actions=3)
            yield from self.wait(1)
            w_b = self.f21_wrist_w()
            if d_th > 0 and w is not None and w_b is not None and w_b - w >= F.num("wl_push", 3.0):
                yield from self.f21_tilt_by(-min(F.num("wl_back", 1.5), d_th))
                self.f21_wk = max(0.5, wk * F.num("wl_kdown", 0.85))
                info.update(pushed=round(w_b - w, 1), wk=round(self.f21_wk, 2))
        info.update(rise=round(rise, 4), th=round(th_t, 1), d_th=round(d_th, 1), st=st,
                    tilt=round(float(self.f21_tilt), 1), w_after=self.f21_wrist_w(), held=self.held("right"),
                    grip=round(float(self.obs["grip"]["right"]), 4))
        self.event("f21_wrist", ok=True, turned=st is not None, **info)

    def f21_tilt_by(self, th, n=4):
        """Right gripper rotated ``th`` deg about its closing axis through the grasp point, head side down."""
        c_g = unit(np.cross([1.0, 0.0, 0.0], self.u_gr))
        sg = 1.0 if float((self.Rr @ rotm(c_g, 5.0) @ self.u_gr)[2]) < float((self.Rr @ self.u_gr)[2]) else -1.0
        Q = rotm(c_g, -sg * th)
        tcp, _ = self.tcp_of("right", self.e_grip_r)
        R_new = self.Rr @ Q
        st = yield from self.rgo(tcp, R=R_new, max_step=0.01, max_actions=n)
        self.Rr = R_new
        if self.Rr_base is not None:
            self.Rr_base = self.Rr_base @ Q
        self.u_gr = Q.T @ self.u_gr
        self.b_gr = Q.T @ self.b_gr
        self.f21_tilt = float(getattr(self, "f21_tilt", 0.0)) + th
        return st

    def event(self, kind, **kw):
        if kind == "stroke" and getattr(self, "f21_stroke_on", False):
            self.f21_stroke_on = False
            kw["tilt"] = round(float(getattr(self, "f21_tilt", 0.0)), 1)
        return super().event(kind, **kw)

    def rgo(self, w_tcp, R=None, **kw):
        if getattr(self, "f21_stroke_on", False):
            w = np.asarray(w_tcp, float).copy()
            tilt = float(getattr(self, "f21_tilt", 0.0))
            if tilt > 0.0 and getattr(self, "sweep_z", None) is not None:
                z0 = float(self.table_w(w[:2])) + float(self.sweep_z)
                extra = float(w[2]) - z0
                if extra > 1e-4:
                    comp = F.num("wl_lipc", 1.0) * float(self.bg["hh"]) * math.sin(math.radians(tilt))
                    w[2] = z0 + max(extra - comp, min(extra, F.num("wl_lipmin", 0.006)))
            w_tcp = w
        st = yield from super().rgo(w_tcp, R=R, **kw)
        return st


def make_policy(parent):
    """The fork's policy class on top of the release class (only built when F21_OPTS is not empty)."""
    return type("F21Policy", (WristMixin, parent), {})
