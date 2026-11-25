"""In-episode head-camera calibration from the robot's own fingertips (RGB-D, no intrinsics).

For a pinhole camera a pixel (u, v) with distance-to-image-plane Z back-projects
to Xc = Z K^-1 [u, v, 1], and the world point is affine in Xc.  Hence

    X_world = W @ [Z u, Z v, Z, 1]

for an unknown 3x4 W.  The policy never reads K or the camera pose: it fits W
from fingertip pixels whose depth it measures and whose positions the robot
reports (ee pose).  A constant offset between the visible fingertip point and the
reported ee point (fixed orientation) is absorbed in W's last column; the right
arm gets its own offset column (feature ``is_right``).

Fingertip pixels: with an arm still, the gripper is toggled between open and
closed.  Pixels that are nearer to the camera when closed than when open are the
closing fingers (they converge on the grasp centre); the lowest of them above the
table (smallest height ratio) are the fingertips.
"""

import numpy as np

from . import geom as G


def features(u, v, z, is_right):
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    z = np.asarray(z, float)
    r = np.broadcast_to(np.asarray(is_right, float), z.shape)
    return np.stack([z * u, z * v, z, np.ones_like(z), r], axis=-1)


class HeadModel:
    """X_world = W @ [Zu, Zv, Z, 1, is_right]; maps a head pixel + depth to ee coordinates."""

    def __init__(self, W, rms=None, n=0, inliers=None):
        self.W = np.asarray(W, float)
        self.rms = rms
        self.n = n
        self.inliers = inliers

    def to_world(self, u, v, z, is_right=0.0):
        return features(u, v, z, is_right) @ self.W.T

    def to_pixel(self, xyz, is_right=0.0):
        """Inverse map: world point(s) -> (u, v, Z)."""
        xyz = np.atleast_2d(np.asarray(xyz, float))
        A3 = self.W[:, :3]
        rhs = xyz - self.W[:, 3] - float(is_right) * self.W[:, 4]
        q = np.linalg.solve(A3, rhs.T).T
        z = q[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack([q[:, 0] / z, q[:, 1] / z, z], axis=1)

    def cloud(self, depth, is_right=0.0, mask=None):
        """World xyz for every valid pixel; returns (xyz[H,W,3] with NaN where invalid)."""
        d = np.asarray(depth, float)
        h, w = d.shape
        vv, uu = np.mgrid[0:h, 0:w]
        ok = np.isfinite(d) & (d > 0.05)
        if mask is not None:
            ok &= mask
        out = np.full((h, w, 3), np.nan)
        out[ok] = self.to_world(uu[ok], vv[ok], d[ok], is_right)
        return out


def fit_head_model(samples, max_iter=12, outlier_m=0.008):
    """Least squares with iterative outlier rejection.

    ``samples``: list of dicts with px (u, v), z (depth at that pixel), xyz (reported ee), right (bool).
    Returns HeadModel or None when the points do not constrain the model.
    """
    if len(samples) < 5:
        return None
    F = np.array([features(s["px"][0], s["px"][1], s["z"], 1.0 if s["right"] else 0.0) for s in samples])
    X = np.array([s["xyz"] for s in samples], float)
    has_right = F[:, 4].any() and not F[:, 4].all()
    cols = [0, 1, 2, 3, 4] if has_right else [0, 1, 2, 3]
    keep = np.ones(len(samples), bool)
    W = None
    for _ in range(max_iter):
        Fk = F[keep][:, cols]
        if Fk.shape[0] < len(cols) + 1:
            return None
        sv = np.linalg.svd(Fk - Fk.mean(0), compute_uv=False)
        if sv[min(2, len(sv) - 1)] < 1e-6 * max(sv[0], 1e-12):
            return None
        Wc, *_ = np.linalg.lstsq(Fk, X[keep], rcond=None)
        W = np.zeros((3, 5))
        W[:, cols] = Wc.T
        res = np.linalg.norm(F @ W.T - X, axis=1)
        worst = int(np.argmax(np.where(keep, res, -1)))
        if res[worst] > outlier_m and keep.sum() > len(cols) + 2:
            keep[worst] = False
            continue
        break
    res = np.linalg.norm(F @ W.T - X, axis=1)
    rms = float(np.sqrt((res[keep] ** 2).mean()))
    m = HeadModel(W, rms=rms, n=int(keep.sum()), inliers=keep.tolist())
    try:
        np.linalg.inv(W[:, :3])
    except np.linalg.LinAlgError:
        return None
    return m


def table_plane_image(depth, region=None, seed=0):
    """Dominant plane of the head depth (the table), in image space: (abc, inlier_frac)."""
    d = np.asarray(depth, float)
    h, w = d.shape
    m = np.zeros((h, w), bool)
    m[int(0.2 * h):, :] = True
    if region is not None:
        m &= region
    return G.fit_table_plane(d, m, iters=120, tol=0.003, seed=seed)


def fingertip_from_toggle(depth_open, depth_closed, s_map, region=None, near_px=None, gate_px=80.0,
                          min_px=8, dz=0.004, low_frac=0.03):
    """Fingertip pixel and depth of an arm toggled open -> closed (or closed -> open) while still.

    Returns dict(px, z, n, area) or None.  ``region``: boolean mask of where this arm can be;
    ``near_px``: predicted pixel (only components within ``gate_px`` are accepted).
    """
    do = np.asarray(depth_open, float)
    dc = np.asarray(depth_closed, float)
    ok = np.isfinite(do) & np.isfinite(dc) & (dc > 0.05)
    fing = ok & (dc < do - dz)
    if region is not None:
        fing &= region
    import cv2

    fing = cv2.morphologyEx(fing.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(fing.astype(np.uint8), np.ones((9, 9), np.uint8)),
                                                       connectivity=8)
    comps = []
    for i in range(1, n):
        sel = fing & (lab == i)
        a = int(sel.sum())
        if a < min_px:
            continue
        c = np.argwhere(sel).mean(0)[::-1]
        if near_px is not None and np.linalg.norm(c - np.asarray(near_px, float)) > gate_px:
            continue
        comps.append((a, sel, c))
    if not comps:
        return None
    comps.sort(key=lambda t: -t[0])
    base = comps[0][2]
    sel = np.zeros_like(fing)
    for a, m, c in comps:
        if np.linalg.norm(c - base) < 45.0:
            sel |= m
    vs, us = np.nonzero(sel)
    dsel = dc[vs, us]
    med = float(np.median(dsel))
    cons = np.abs(dsel - med) < 0.05
    if cons.sum() >= 6:
        vs, us = vs[cons], us[cons]
    if s_map is not None:
        sv = np.asarray(s_map, float)[vs, us]
        good = np.isfinite(sv) & (sv > -0.002)
        if good.sum() >= 4:
            k = int(min(good.sum(), max(12, low_frac * good.sum())))
            thr = np.sort(sv[good])[k - 1]
            pick = good & (sv <= thr)
        else:
            pick = np.ones_like(vs, bool)
    else:
        thr = np.quantile(vs, 1 - low_frac)
        pick = vs >= thr
    u = float(us[pick].mean())
    v = float(vs[pick].mean())
    z = float(np.median(dc[vs[pick], us[pick]]))
    return {"px": np.array([u, v]), "z": z, "n": int(pick.sum()), "area": int(sel.sum())}
