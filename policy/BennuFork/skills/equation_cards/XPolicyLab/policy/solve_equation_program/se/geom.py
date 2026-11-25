"""Pure geometry helpers: quaternions ([w, x, y, z]), image->table mappings, depth plane.

Copied as pure functions from the push_T observation policy (push_t line,
nsa_v1/nsa/tasks/push_t.py and push_t_vision.py); none of them encodes a camera
model, table height or object dimension.
"""

import math

import cv2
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
    """Pitch the home orientation so its approach (+x) axis points ``pitch_deg`` below horizontal."""
    x = q_to_mat(home_q)[:, 0]
    xh = np.array([x[0], x[1], 0.0])
    if np.linalg.norm(xh) < 1e-6:
        return np.asarray(home_q, float)
    xh /= np.linalg.norm(xh)
    axis = np.cross(xh, [0.0, 0.0, -1.0])
    home_pitch = math.degrees(math.asin(max(-1.0, min(1.0, -x[2]))))
    return q_mul(q_axis_angle(axis, math.radians(pitch_deg - home_pitch)), home_q)


def yaw_about_world_z(q, yaw_deg):
    """Rotate orientation ``q`` by ``yaw_deg`` about the world vertical."""
    return q_mul(q_axis_angle([0.0, 0.0, 1.0], math.radians(yaw_deg)), q)


def finger_axis_xy(q):
    """Horizontal direction (unit 2-vector) of the gripper's closing axis (+y of the ee frame)."""
    y = q_to_mat(q)[:, 1]
    v = np.array([y[0], y[1]])
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([1.0, 0.0])


def wrap90(a):
    """Wrap an angle in degrees to (-45, 45]: a square tile looks the same every 90 degrees."""
    return (a + 45.0) % 90.0 - 45.0


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0




def map_points(H, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def fit_homography(px, xy):
    """Least-squares image->plane homography; returns (H, rms_error_m) or (None, None)."""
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


def fit_affine(px, xy):
    A = cv2.estimateAffine2D(np.asarray(px, np.float32), np.asarray(xy, np.float32), method=cv2.LMEDS)[0]
    if A is None:
        return None, None
    H = np.vstack([A, [0, 0, 1]])
    err = map_points(H, px) - np.asarray(xy, float)
    return H, float(np.sqrt((err ** 2).sum(1).mean()))


def fit_similarity(px, xy):
    """Image->plane similarity with the image v axis flipped (v grows toward the camera)."""
    w = np.asarray(px, np.float64)[:, 0] - 1j * np.asarray(px, np.float64)[:, 1]
    z = np.asarray(xy, np.float64)[:, 0] + 1j * np.asarray(xy, np.float64)[:, 1]
    if len(w) < 2:
        return None
    A = np.stack([w, np.ones_like(w)], axis=1)
    sol, *_ = np.linalg.lstsq(A, z, rcond=None)
    a, b = sol
    return np.array([[a.real, a.imag, b.real], [a.imag, -a.real, b.imag], [0.0, 0.0, 1.0]], dtype=np.float64)


def fit_best(px, xy):
    """Best available image->plane map for the given correspondences: (H, rms, kind) or None."""
    px = np.asarray(px, float)
    xy = np.asarray(xy, float)
    n = len(px)
    if n < 2:
        return None
    if n >= 6:
        H, inl = cv2.findHomography(px, xy, cv2.RANSAC, 0.006)
        if H is not None and int(inl.sum()) >= 5:
            keep = inl.ravel() > 0
            H2, rms = fit_homography(px[keep], xy[keep])
            if H2 is not None and rms < 0.005:
                return H2, rms, f"homography_ransac_{int(keep.sum())}of{n}"
    if n >= 4:
        H, rms = fit_homography(px, xy)
        if H is not None and rms < 0.005:
            return H, rms, "homography"
    if n >= 3:
        H, rms = fit_affine(px, xy)
        if H is not None:
            return H, rms, "affine"
    return fit_similarity(px, xy), None, "similarity"


def image_angle_to_table(H, px, ang_img_deg, length=12.0):
    """Table-frame angle (deg) of an image direction ``ang_img_deg`` at pixel ``px`` through map H."""
    px = np.asarray(px, float)
    d = np.array([math.cos(math.radians(ang_img_deg)), math.sin(math.radians(ang_img_deg))])
    a, b = map_points(H, [px, px + d * length])
    v = b - a
    return math.degrees(math.atan2(v[1], v[0]))




def toggle_blobs(img_a, img_b, thr=40, min_area=12):
    """Pixels that changed between two frames, grouped into blobs (largest first)."""
    d = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16)).max(axis=2) > thr
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    dd = cv2.dilate(d.astype(np.uint8), np.ones((11, 11), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dd, connectivity=8)
    blobs = []
    for i in range(1, n):
        sel = d & (lab == i)
        area = int(sel.sum())
        if area < min_area:
            continue
        vs, us = np.nonzero(sel)
        pix = np.stack([us, vs], axis=1).astype(np.float64)
        blobs.append({"area": area, "pix": pix, "centroid": pix.mean(axis=0)})
    blobs.sort(key=lambda b: -b["area"])
    return blobs


def blob_tip(pix, vdir, frac=0.12):
    """Mean of the blob pixels furthest along ``vdir`` (the image direction of 'down')."""
    vdir = np.asarray(vdir, np.float64)
    vdir = vdir / max(np.linalg.norm(vdir), 1e-9)
    proj = pix @ vdir
    thr = np.quantile(proj, 1.0 - frac)
    return pix[proj >= thr].mean(axis=0)




def fit_table_plane(depth, mask, iters=80, tol=0.004, seed=0):
    """Robust fit of 1/Z = a u + b v + c over ``mask`` pixels; returns (abc, inlier_frac) or (None, 0)."""
    d = np.asarray(depth, np.float64)
    ok = mask & np.isfinite(d) & (d > 0.05)
    vs, us = np.nonzero(ok)
    if us.size < 500:
        return None, 0.0
    rng = np.random.default_rng(seed)
    if us.size > 20000:
        sel = rng.choice(us.size, 20000, replace=False)
        us, vs = us[sel], vs[sel]
    w = 1.0 / d[vs, us]
    A = np.stack([us, vs, np.ones_like(us)], axis=1).astype(np.float64)
    best, best_n = None, 0
    for _ in range(iters):
        idx = rng.choice(us.size, 3, replace=False)
        try:
            abc = np.linalg.solve(A[idx], w[idx])
        except np.linalg.LinAlgError:
            continue
        r = np.abs(1.0 - (A @ abc) / w)
        n = int((r < tol).sum())
        if n > best_n:
            best, best_n = abc, n
    if best is None:
        return None, 0.0
    r = np.abs(1.0 - (A @ best) / w)
    inl = r < tol
    abc, *_ = np.linalg.lstsq(A[inl], w[inl], rcond=None)
    return abc, float(inl.mean())


def height_ratio(depth, abc):
    """h / H per pixel (0 on the table, positive above it); NaN where depth is invalid."""
    d = np.asarray(depth, np.float64)
    hgt, wid = d.shape[:2]
    vv, uu = np.mgrid[0:hgt, 0:wid]
    wt = abc[0] * uu + abc[1] * vv + abc[2]
    s = 1.0 - d * wt
    s[~(np.isfinite(d) & (d > 0.05))] = np.nan
    return s
