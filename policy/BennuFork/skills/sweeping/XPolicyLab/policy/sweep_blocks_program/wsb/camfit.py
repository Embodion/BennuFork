"""In-episode head-camera model from RGB-D observations and reported ee poses.

The head camera is a fixed pinhole whose depth channel is distance to the image
plane.  For a pixel (u, v) with depth d the 3-D point is linear in
``g = [u*d, v*d, d]``:  X = M g + t  (M folds the unknown intrinsics and
rotation, t the unknown camera position).  Nothing about the camera is read
from configuration; M and t are fitted inside the episode.

Calibration samples are a visible gripper feature (pixels that change when the
fingers of a still arm open or close) paired with the ee position the robot
reports at that moment.  The feature sits at a fixed offset from the ee frame
when the orientation is fixed, so the fit maps a scene point straight to "the
ee position that brings this arm's finger feature onto that point" -- the
quantity the policy commands.  One shared M, one translation per arm (each arm
has its own feature offset).
"""

import cv2
import numpy as np

from .variant import V

SIDES = ("left", "right")


def g_of(u, v, d):
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    d = np.asarray(d, float)
    return np.stack([u * d, v * d, d], axis=-1)


def depth_ok(d, lo=0.05, hi=5.0):
    return np.isfinite(d) & (d > lo) & (d < hi)


def toggle_feature(rgb_a, dep_a, rgb_b, dep_b, expect_uv=None, gate_px=90.0, dz=0.004, min_area=12, closed=None):
    """Pixels that changed depth between two frames of a still arm whose fingers moved.

    Returns ``{"g", "uv", "area", "d"}`` or None.  The depth change is the primary
    cue (shadows change colour but not depth).  For every changed pixel the finger
    is wherever the depth is smaller, so the feature is the mean of
    ``g(u, v, min(d_a, d_b))`` over the chosen blob group -- symmetric about the
    gripper's mid-plane because both finger positions are included.
    """
    if dep_a is None or dep_b is None:
        return None
    da = np.asarray(dep_a, float)
    db = np.asarray(dep_b, float)
    ok = depth_ok(da) & depth_ok(db)
    ch = ok & (np.abs(da - db) > dz)
    if rgb_a is not None and rgb_b is not None:
        cdiff = np.abs(np.asarray(rgb_a, np.int16)[..., :3] - np.asarray(rgb_b, np.int16)[..., :3]).max(axis=2)
        if V.get("toggle_rgb_gate"):
            moved = cv2.dilate((cdiff > 40).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            ch &= moved
        near = cv2.dilate(ch.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ch |= ok & near & (cdiff > 40)
    m = cv2.morphologyEx(ch.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    blobs = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not blobs:
        return None
    if expect_uv is not None:
        e = np.asarray(expect_uv, float)
        blobs = [i for i in blobs if np.linalg.norm(cents[i] - e) < gate_px]
        if not blobs:
            return None
    main = max(blobs, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    group = [i for i in blobs if np.linalg.norm(cents[i] - cents[main]) < 70.0]
    sel = np.isin(lab, group)
    if closed in ("a", "b"):
        dc, do = (da, db) if closed == "a" else (db, da)
        only = sel & (dc < do - dz)
        if only.sum() < max(8, min_area // 2 + 2):
            return None
        sel = only
        da = db = dc
    vs, us = np.nonzero(sel)
    d = np.minimum(da[vs, us], db[vs, us])
    med = float(np.median(d))
    keep = np.abs(d - med) < 0.06
    if keep.sum() < min_area:
        return None
    us, vs, d = us[keep], vs[keep], d[keep]
    gp = g_of(us + 0.5, vs + 0.5, d)
    return {"g": gp.mean(axis=0), "gpix": gp, "uv": np.array([us.mean() + 0.5, vs.mean() + 0.5]),
            "area": int(keep.sum()), "d": med}


def table_normal_g(depth, stride=4, thr=0.004, iters=300, seed=0, dmax=2.0):
    """ft7c4: normal of the dominant (table) plane in g-space -> (unit n_g, inlier share) or None.

    A camera-space plane is a plane in g (camera point = K^-1 g), so the table satisfies n_g . g = const.  RANSAC runs
    in g rescaled by the image size only (u, v about the image centre over the image width), which keeps the 4 mm
    threshold roughly metric without any camera parameter."""
    d = np.asarray(depth, float)
    h, w = d.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    dd = d[vs, us]
    ok = depth_ok(dd, hi=dmax)
    if ok.sum() < 500:
        return None
    A = np.array([[1.0 / w, 0.0, -0.5], [0.0, 1.0 / w, -0.5 * h / w], [0.0, 0.0, 1.0]])
    P = g_of(us[ok] + 0.5, vs[ok] + 0.5, dd[ok]) @ A.T
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        p = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn
        k = int((np.abs((P - p[0]) @ n) < thr).sum())
        if best is None or k > best[0]:
            best = (k, n, p[0])
    if best is None:
        return None
    k, n, p0 = best
    inl = P[np.abs((P - p0) @ n) < thr]
    _, _, vt = np.linalg.svd(inl - inl.mean(0))
    ng = vt[2] @ A
    return ng / np.linalg.norm(ng), k / len(P)


class CamFit:
    """X_s = M g + t_s  (s = arm whose ee-target space X is expressed in)."""

    def __init__(self):
        self.samples = []
        self.pix = []
        self.M = None
        self.t = {}
        self.rms = None
        self.inliers = None
        self.cond = None
        self.table_ng = None

    def add(self, g, ee_xyz, side, gpix=None):
        self.samples.append((np.asarray(g, float).copy(), np.asarray(ee_xyz, float)[:3].copy(), side))
        self.pix.append(None if gpix is None else np.asarray(gpix, float))

    def _tip_features(self, band=0.012):
        """Re-define each sample's feature as the lowest visible finger points under the current fit.

        The mean of all visible finger pixels shifts with the viewing angle (the
        palm hides a varying part of the fingers); the lowest visible edge -- the
        fingertips -- does not, to first order.
        """
        for i, (g, ee, s) in enumerate(self.samples):
            gp = self.pix[i]
            if gp is None or len(gp) < 8 or s not in self.t:
                continue
            z = (gp @ self.M.T + self.t[s])[:, 2]
            lo = float(np.percentile(z, 3))
            sel = z < lo + band
            if sel.sum() >= 4:
                self.samples[i] = (gp[sel].mean(axis=0), ee, s)

    def n(self, side=None):
        return sum(1 for s in self.samples if side is None or s[2] == side)

    def _design(self, idx, sides=None):
        sides = sides or sorted({sd for _, _, sd in self.samples})
        A = []
        for i in idx:
            g, _, sd = self.samples[i]
            A.append(list(g) + [1.0 if sd == s2 else 0.0 for s2 in sides])
        if not A:
            return None, sides
        return np.asarray(A, float), sides

    def _solve(self, idx):
        """Least squares on ``idx``; None unless the system is over-determined."""
        sides = sorted({sd for _, _, sd in self.samples})
        if not idx or len({self.samples[i][2] for i in idx}) < len(sides):
            return None
        shared = bool(V.get("camfit_shared_t"))
        if shared:
            A = np.asarray([list(self.samples[i][0]) + [1.0] for i in idx], float)
        else:
            A, sides = self._design(idx, sides)
        if A is None or A.ndim != 2 or A.shape[0] < A.shape[1] + 2:
            return None
        Y = np.asarray([self.samples[i][1] for i in idx], float)
        if shared and V.get("camfit_table_plane") and self.table_ng is not None:
            sxy, *_ = np.linalg.lstsq(A, Y[:, :2], rcond=None)
            B = np.c_[A[:, :3] @ self.table_ng, np.ones(len(idx))]
            sz, *_ = np.linalg.lstsq(B, Y[:, 2], rcond=None)
            M = np.vstack([sxy[:3, 0], sxy[:3, 1], sz[0] * self.table_ng])
            tv = np.array([sxy[3, 0], sxy[3, 1], sz[1]])
            res = Y - (A[:, :3] @ M.T + tv)
            return M, {sd: tv for sd in sides}, np.linalg.norm(res, axis=1)
        sol, *_ = np.linalg.lstsq(A, Y, rcond=None)
        M = sol[:3].T
        t = {sd: sol[3] for sd in sides} if shared else {sd: sol[3 + k] for k, sd in enumerate(sides)}
        res = Y - A @ sol
        return M, t, np.linalg.norm(res, axis=1)

    def fit(self, max_iter=4, outlier_m=0.004, tip_iters=2):
        if V.get("camfit_table_plane") and self.table_ng is not None:
            tip_iters = 0
        self.samples = [(self.pix[i].mean(axis=0) if self.pix[i] is not None else g, ee, s)
                        for i, (g, ee, s) in enumerate(self.samples)]
        ok = self._fit_once(max_iter, outlier_m)
        for _ in range(tip_iters if ok else 0):
            self._tip_features()
            ok = self._fit_once(max_iter, outlier_m)
        return ok

    def _residuals(self, M, t):
        return np.asarray([np.linalg.norm(M @ g + t[sd] - ee) if sd in t else np.inf
                           for g, ee, sd in self.samples])

    @property
    def min_samples(self):
        """9 parameters of M + one translation per arm, +2 for an over-determined fit."""
        return 9 + len({sd for _, _, sd in self.samples}) + 2

    def _fit_once(self, max_iter=4, outlier_m=0.004, ransac_iters=400, seed=0):
        """RANSAC (one bad feature detection is expected) + iteratively reweighted LS.

        The model has 9 + one-per-arm unknowns, so it needs well-spread samples;
        with fewer the fit is rejected rather than overfitted.
        """
        n = len(self.samples)
        sides = sorted({sd for _, _, sd in self.samples})
        if len(sides) < 2:
            return False
        k = self.min_samples
        if n < k:
            return False
        ks = 6 if V.get("camfit_shared_t") else k
        rng = np.random.default_rng(seed)
        thr = 0.02
        best = None
        for _ in range(ransac_iters if n > ks else 1):
            idx = list(range(n)) if n <= ks else list(rng.choice(n, ks, replace=False))
            if len({self.samples[i][2] for i in idx}) < len(sides):
                continue
            out = self._solve(idx)
            if out is None:
                continue
            r = self._residuals(out[0], out[1])
            inl = int((r < thr).sum())
            if best is None or inl > best[0]:
                best = (inl, out[0], out[1])
        if best is None:
            return False
        idx = [i for i, ri in enumerate(self._residuals(best[1], best[2])) if ri < thr]
        if len(idx) < k:
            idx = list(range(n))
        out = None
        for _ in range(max_iter):
            out = self._solve(idx)
            if out is None:
                return False
            M, t, r = out
            keep = [i for i, ri in zip(idx, r) if ri <= max(outlier_m, 2.5 * float(np.median(r)))]
            if len(keep) == len(idx) or len(keep) < max(k, 8):
                break
            idx = keep
        out = self._solve(idx)
        if out is None:
            return False
        self.M, self.t, r = out
        self.rms = float(np.sqrt((r ** 2).mean()))
        self.inliers = idx
        G = np.asarray([self.samples[i][0] for i in idx])
        sv = np.linalg.svd(G - G.mean(0), compute_uv=False)
        self.cond = float(sv[0] / max(sv[-1], 1e-12))
        return True

    @property
    def n_side(self):
        return {sd: sum(1 for _, _, s2 in self.samples if s2 == sd)
                for sd in sorted({sd for _, _, sd in self.samples})}

    @property
    def ready(self):
        return self.M is not None

    def has(self, side):
        return self.M is not None and side in self.t

    def to_ee(self, g, side):
        return np.asarray(g, float) @ self.M.T + self.t[side]

    def convert(self, X, src, dst):
        """Re-express points from ``src`` arm's ee-target space in ``dst``'s."""
        return np.asarray(X, float) - self.t[src] + self.t[dst]

    def cloud(self, depth, side, stride=1):
        d = np.asarray(depth, float)[::stride, ::stride]
        h, w = d.shape
        vs, us = np.mgrid[0:h, 0:w]
        us = us * stride + 0.5
        vs = vs * stride + 0.5
        X = self.to_ee(g_of(us, vs, d), side)
        X[~depth_ok(d)] = np.nan
        return X

    def project(self, X, side):
        """ee-target-space points -> pixel (u, v) and depth."""
        Minv = np.linalg.inv(self.M)
        g = (np.asarray(X, float) - self.t[side]) @ Minv.T
        d = g[..., 2]
        return np.stack([g[..., 0] / d, g[..., 1] / d], axis=-1), d

    def summary(self):
        if not self.ready:
            return {"n": len(self.samples), "ready": False}
        return {
            "n": len(self.samples),
            "n_side": self.n_side,
            "needed": self.min_samples,
            "inliers": len(self.inliers),
            "rms_m": round(self.rms, 5),
            "cond": round(self.cond, 1),
            "t": {k: np.round(v, 4).tolist() for k, v in self.t.items()},
            "M_rows": np.round(self.M, 5).tolist(),
        }
