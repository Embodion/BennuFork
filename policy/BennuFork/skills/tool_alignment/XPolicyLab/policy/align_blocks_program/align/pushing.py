"""Planar quasi-static pushing: model and single-push planner.

Pure mechanics (Lynch/Mason ellipsoidal limit surface) plus polygon utilities.
It takes an object outline in the object frame, a pose and a goal -- nothing
about any particular task, asset or scene constant.  The outline itself is
measured from the observation at run time by the caller.

Policy hyper-parameters (pusher radius, friction) are nominal values for a
parallel-jaw fingertip on a wooden tabletop; they are not asset dimensions.
"""

import math

import cv2
import numpy as np

TOOL_R = 0.012
MU = 0.35


class PushModel:
    """Quasi-static pushing of a body given by its (counter-clockwise) outline."""

    def __init__(self, body_poly, mu=MU):
        self.poly = np.asarray(body_poly, dtype=np.float64)
        self.mu = float(mu)
        pts = _interior_samples(self.poly)
        self.c2 = float(np.mean(np.sum(pts**2, axis=1))) if len(pts) else 1e-4

    def _nearest(self, p):
        a = self.poly
        b = np.roll(a, -1, axis=0)
        ab = b - a
        t = np.clip(np.sum((p - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0.0, 1.0)
        q = a + t[:, None] * ab
        d = np.linalg.norm(q - p, axis=1)
        i = int(np.argmin(d))
        e = ab[i] / max(np.linalg.norm(ab[i]), 1e-12)
        n = np.array([-e[1], e[0]])
        return q[i], n, float(d[i])

    def twist(self, r, n, v):
        """Object twist (vx, vy, w) for unit pusher velocity ``v`` at contact ``r``."""
        c2 = self.c2
        rx, ry = float(r[0]), float(r[1])
        M = np.array([[1 + ry * ry / c2, -rx * ry / c2], [-rx * ry / c2, 1 + rx * rx / c2]])
        f = np.linalg.solve(M, v)
        if np.dot(f, n) <= 1e-9:
            return np.zeros(3)
        ang = math.atan2(n[0] * f[1] - n[1] * f[0], np.dot(f, n))
        lim = math.atan(self.mu)
        if abs(ang) > lim:
            a = math.copysign(lim, ang)
            ca, sa = math.cos(a), math.sin(a)
            f = np.array([ca * n[0] - sa * n[1], sa * n[0] + ca * n[1]])
            vc = M @ f
            k = np.dot(v, n) / max(np.dot(vc, n), 1e-9)
            f = f * k
        tau = rx * f[1] - ry * f[0]
        return np.array([f[0], f[1], tau / c2])

    def simulate(self, pose, p0, d, length, ds=0.002):
        """Push from ``p0`` along unit ``d`` for ``length``; returns the pose after each ds."""
        x, y, th = pose
        p = np.array(p0, dtype=np.float64)
        out = []
        n_steps = max(1, int(math.ceil(length / ds)))
        ds = length / n_steps
        for _ in range(n_steps):
            c, s = math.cos(th), math.sin(th)
            Rt = np.array([[c, s], [-s, c]])
            pb = Rt @ (p - [x, y])
            q, nrm, dist = self._nearest(pb)
            if _inside(self.poly, pb) or dist < 1e-4:
                vb = Rt @ d
                tw = self.twist(q, nrm, vb)
                dv = Rt.T @ tw[:2]
                x += dv[0] * ds
                y += dv[1] * ds
                th += tw[2] * ds
            p = p + d * ds
            out.append((x, y, th))
        return out


def _inside(poly, p):
    return cv2.pointPolygonTest(poly.astype(np.float32).reshape(-1, 1, 2), (float(p[0]), float(p[1])), False) > 0


def _interior_samples(poly, n=300):
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    if np.any(hi - lo <= 0):
        return np.zeros((0, 2))
    rng = np.random.default_rng(0)
    pts = lo + rng.random((n * 3, 2)) * (hi - lo)
    keep = np.array([_inside(poly, p) for p in pts])
    return pts[keep][:n]


def inflate(poly, r):
    """Offset a simple polygon outward by ``r`` (approximate, via a raster mask)."""
    res = r / 6.0
    lo = poly.min(axis=0) - 2 * r - 5 * res
    size = np.ceil((poly.max(axis=0) + 2 * r + 5 * res - lo) / res).astype(int) + 1
    img = np.zeros((size[1], size[0]), np.uint8)
    pts = np.round((poly - lo) / res).astype(np.int32)
    cv2.fillPoly(img, [pts.reshape(-1, 1, 2)], 1)
    k = max(1, int(round(r / res)))
    img = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    return c * res + lo


def ccw(poly):
    poly = np.asarray(poly, dtype=np.float64)
    x, y = poly[:, 0], poly[:, 1]
    a = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return poly if a > 0 else poly[::-1].copy()


def wrap_rad(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def plan_push(body, pose, goal, model, bad=(), obstacles=(), tool_r=TOOL_R, max_len=0.09, sym_deg=360.0):
    """Best single straight push toward ``goal``.

    Returns a dict with the world contact point, unit direction, length,
    predicted pose, and costs, or None when no push improves the current pose.
    """
    infl = ccw(inflate(body, tool_r))
    infl_s = cv2.approxPolyDP(infl.astype(np.float32).reshape(-1, 1, 2), 0.0015, True)[:, 0, :].astype(np.float64)
    infl_s = ccw(infl_s)
    pm = PushModel(infl_s, mu=model.mu)
    pm.c2 = model.c2

    per = np.concatenate([infl_s, infl_s[:1]])
    seg = np.diff(per, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cands = []
    for i in range(len(infl_s)):
        k = max(1, int(L[i] / 0.006))
        e = seg[i] / max(L[i], 1e-9)
        n_in = np.array([-e[1], e[0]])
        for j in range(k):
            pt = infl_s[i] + seg[i] * (j + 0.5) / k
            cands.append((pt, n_in))
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s], [s, c]])

    def cost(p):
        dp = math.hypot(p[0] - goal[0], p[1] - goal[1])
        da = math.degrees(p[2] - goal[2])
        da = abs(((da + sym_deg / 2.0) % sym_deg) - sym_deg / 2.0)
        return (dp / 0.005) ** 2 + (da / 4.0) ** 2

    base = cost(pose)
    remaining = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
    lim = max(0.012, min(max_len, 1.3 * remaining + 0.01))
    lengths = tuple(ln for ln in (0.004, 0.008, 0.014, 0.022, 0.035, 0.05, 0.07) if ln <= lim)
    best = None
    for pt_b, n_b in cands:
        if any(np.linalg.norm(pt_b - b) < 0.010 for b in bad):
            continue
        pt = R @ pt_b + [x, y]
        n_w = R @ n_b
        if any(_inside(o, pt) for o in obstacles):
            continue
        for dang in (-35, -20, -10, 0, 10, 20, 35):
            a = math.radians(dang)
            d = np.array([math.cos(a) * n_w[0] - math.sin(a) * n_w[1], math.sin(a) * n_w[0] + math.cos(a) * n_w[1]])
            start = pt - d * 0.001
            if any(_inside(o, start) or _inside(o, start - d * 0.02) for o in obstacles):
                continue
            traj = pm.simulate(pose, start, d, lengths[-1] + 0.001)
            for ln in lengths:
                k = min(len(traj) - 1, int(round((ln + 0.001) / 0.002)) - 1)
                pr = traj[k]
                cst = cost(pr) + 0.05 * (ln / 0.01)
                if best is None or cst < best[4]:
                    best = (pt, d, ln, pr, cst)
    if best is None:
        return None
    return {
        "contact": best[0],
        "dir": best[1],
        "length": best[2],
        "pred": best[3],
        "cost": best[4],
        "base": base,
    }
