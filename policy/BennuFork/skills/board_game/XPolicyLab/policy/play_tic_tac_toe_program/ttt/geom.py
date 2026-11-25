"""Quaternion helpers and the image -> end-effector calibration model.

Poses are ``[x, y, z, qw, qx, qy, qz]`` in the env-local frame the observation
reports ``state["{side}_ee_pose"]`` in.

The calibration model needs no camera intrinsics or extrinsics.  For a pinhole
camera whose depth channel is the distance to the image plane ``d``, the camera
frame point of pixel ``(u, v)`` is linear in ``(u d, v d, d)``, so any rigid
transform of it -- plus a constant offset -- is an affine function of
``[u d, v d, d, 1]``.  Fitting that 3x4 matrix to fingertip pixels whose
end-effector poses the robot reports (all taken with one fixed orientation)
gives a map from any pixel with depth to "the end-effector position that puts
the finger at that surface point".
"""

import math

import numpy as np



def q_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def q_axis_angle(axis, ang_rad):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[math.cos(ang_rad / 2)], math.sin(ang_rad / 2) * axis])


def q_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def q_angle_deg(a, b):
    d = abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def q_slerp(a, b, t):
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        r = a + t * (b - a)
        return r / np.linalg.norm(r)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def down_quat(home_q, pitch_deg=90.0):
    """Pitch the home orientation so the approach (+x) axis points ``pitch_deg`` below horizontal.

    The rotation axis is horizontal and perpendicular to the home approach axis,
    so the fingers keep closing along the same horizontal line.
    """
    x = q_to_mat(home_q)[:, 0]
    xh = np.array([x[0], x[1], 0.0])
    if np.linalg.norm(xh) < 1e-6:
        return np.asarray(home_q, float)
    xh /= np.linalg.norm(xh)
    axis = np.cross(xh, [0.0, 0.0, -1.0])
    home_pitch = math.degrees(math.asin(max(-1.0, min(1.0, -x[2]))))
    return q_mul(q_axis_angle(axis, math.radians(pitch_deg - home_pitch)), home_q)




def lift_features(u, v, d):
    """Rows ``[u d, v d, d, 1]`` for pixel coordinates and image-plane depth (any shapes)."""
    u = np.asarray(u, float).ravel()
    v = np.asarray(v, float).ravel()
    d = np.asarray(d, float).ravel()
    return np.stack([u * d, v * d, d, np.ones_like(d)], axis=1)


def fit_affine3d(feats, xyz, drop_outliers=True):
    """Least-squares 3x4 map ``xyz ~ M @ feat``.

    Returns ``(M, rms_m, residuals_m, kept_mask)`` or ``(None, None, None, None)``
    when the points do not span 3-D (coplanar sets leave the map undetermined).
    """
    F = np.asarray(feats, float)
    X = np.asarray(xyz, float)
    n = len(F)
    keep = np.ones(n, bool)
    if n < 5:
        return None, None, None, None
    for _ in range(3):
        Fk, Xk = F[keep], X[keep]
        if len(Fk) < 5:
            return None, None, None, None
        sv = np.linalg.svd(Fk[:, :3] - Fk[:, :3].mean(0), compute_uv=False)
        if sv[-1] < 1e-3 * max(sv[0], 1e-12):
            return None, None, None, None
        Mt, *_ = np.linalg.lstsq(Fk, Xk, rcond=None)
        M = Mt.T
        res = np.linalg.norm(F @ Mt - X, axis=1)
        if not drop_outliers or len(Fk) <= 6:
            break
        med = float(np.median(res[keep]))
        worst = int(np.argmax(np.where(keep, res, -1)))
        if res[worst] > max(3.0 * med, 0.006):
            keep[worst] = False
            continue
        break
    rms = float(np.sqrt(np.mean(res[keep] ** 2)))
    return M, rms, res, keep


def apply_affine3d(M, u, v, d):
    return lift_features(u, v, d) @ np.asarray(M, float).T


def image_points(M, depth, offset_z=0.0):
    """Per-pixel end-effector-space points (H, W, 3) for a whole depth image."""
    h, w = depth.shape
    vv, uu = np.mgrid[0:h, 0:w]
    d = depth.astype(np.float64)
    P = (
        M[None, None, :, 0] * (uu * d)[..., None]
        + M[None, None, :, 1] * (vv * d)[..., None]
        + M[None, None, :, 2] * d[..., None]
        + M[None, None, :, 3]
    )
    P[..., 2] += offset_z
    return P




def map_points(H, pts):
    import cv2

    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def fit_homography(px, xy):
    """Least-squares image->plane homography; returns (H, rms_error_m) or (None, None)."""
    import cv2

    px = np.asarray(px, np.float64)
    xy = np.asarray(xy, np.float64)
    if len(px) < 4:
        return None, None
    q = xy - xy.mean(axis=0)
    sv = np.linalg.svd(q, compute_uv=False)
    if sv[-1] < 0.02 * max(sv[0], 1e-9):
        return None, None
    H, _ = cv2.findHomography(px, xy, 0)
    if H is None:
        return None, None
    err = map_points(H, px) - xy
    return H, float(np.sqrt((err ** 2).sum(axis=1).mean()))


def fit_affine2(px, vec):
    """Least-squares ``vec ~ A @ [u, v, 1]`` (2x3); a constant when there are fewer than 4 samples."""
    px = np.asarray(px, float)
    vec = np.asarray(vec, float)
    if len(px) < 4:
        A = np.zeros((2, 3))
        A[:, 2] = vec.mean(axis=0)
        return A
    X = np.column_stack([px, np.ones(len(px))])
    At, *_ = np.linalg.lstsq(X, vec, rcond=None)
    return At.T


def apply_affine2(A, px):
    px = np.atleast_2d(np.asarray(px, float))
    return px @ A[:, :2].T + A[:, 2]


def fit_homography_robust(px, xy, min_keep=6, max_rms=0.006):
    """Over-determined least-squares homography with the worst sample dropped while it is an outlier.

    Never fits an exactly-determined set (4 points give rms 0 whatever the
    data): needs ``min_keep`` (>= 6) samples after dropping.  Returns
    ``(H, rms, kept)``; H is None when the fit is not trustworthy.
    """
    px = np.asarray(px, np.float64)
    xy = np.asarray(xy, np.float64)
    keep = np.ones(len(px), bool)
    if len(px) < min_keep:
        return None, None, keep
    while True:
        H, rms = fit_homography(px[keep], xy[keep])
        if H is None:
            return None, rms, keep
        res = np.linalg.norm(map_points(H, px) - xy, axis=1)
        med = float(np.median(res[keep]))
        worst = int(np.argmax(np.where(keep, res, -1.0)))
        if keep.sum() > min_keep and res[worst] > max(3.0 * med, 0.004):
            keep[worst] = False
            continue
        break
    if rms > max_rms:
        return None, rms, keep
    return H, rms, keep


class PlaneMap:
    """Head pixel (+ height above the table) -> end-effector xy for the pointing-down gripper.

    Two homographies are fitted from fingertip pixels at end-effector positions
    the robot reports: one with the fingertip just above the table (height
    ``h_low``) and one at hover height ``h_high``.  For a pinhole camera the
    world point on a pixel's ray moves linearly with height, so interpolating
    between the layers maps a pixel seen at any height.  Heights come from the
    depth image: ``h = k(u, v) * (d_table(u, v) - d)`` with the table plane
    fitted in lifted pixel coordinates and the gain ``k`` measured at the hover
    samples.  No camera parameters are used.
    """

    def __init__(self, H_low, h_low, H_high, h_high, k_aff, plane, z_table):
        self.H_low, self.h_low = H_low, float(h_low)
        self.H_high, self.h_high = H_high, float(h_high)
        self.k_aff = np.asarray(k_aff, float)
        self.plane = np.asarray(plane, float)
        self.z_table = float(z_table)
        self.H_low_inv = np.linalg.inv(H_low)

    def xy(self, px, h):
        px = np.atleast_2d(np.asarray(px, float))
        lo = map_points(self.H_low, px)
        hi = map_points(self.H_high, px)
        a = (np.broadcast_to(np.asarray(h, float).reshape(-1), (len(px),)) - self.h_low) / (self.h_high - self.h_low)
        return lo + a[:, None] * (hi - lo)

    def table_depth(self, px):
        px = np.atleast_2d(np.asarray(px, float))
        pl = self.plane
        den = pl[0] * px[:, 0] + pl[1] * px[:, 1] + pl[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            d = -pl[3] / den
        return np.where(np.isfinite(d) & (d > 0), d, np.nan)

    def height(self, px, d):
        px = np.atleast_2d(np.asarray(px, float))
        k = apply_affine2(self.k_aff, px)[:, 0]
        return k * (self.table_depth(px) - np.asarray(d, float).reshape(-1))

    def pixel(self, xy):
        """Approximate inverse at table height (for overlays only)."""
        return map_points(self.H_low_inv, np.atleast_2d(xy))

    def points(self, depth):
        """Whole-image cloud (H, W, 3) in end-effector space, and its validity mask."""
        hh, ww = depth.shape
        vv, uu = np.mgrid[0:hh, 0:ww]
        px = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64)
        d = depth.ravel().astype(np.float64)
        valid = np.isfinite(d) & (d > 0.05)
        hgt = self.height(px, np.where(valid, d, np.nan))
        valid &= np.isfinite(hgt)
        hgt = np.where(valid, hgt, 0.0)
        xy = self.xy(px, hgt)
        P = np.column_stack([xy, self.z_table + hgt]).reshape(hh, ww, 3)
        return P, valid.reshape(hh, ww)
