"""Pure geometry helpers for swap_t_program (quaternions, polygons, plane mappings)."""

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


def yaw_quat(q_down, psi_deg):
    """``q_down`` turned by ``psi_deg`` about the world vertical."""
    return q_mul(q_axis_angle([0.0, 0.0, 1.0], math.radians(psi_deg)), q_down)


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def wrap90(a):
    """Wrap an undirected-line angle to [-90, 90)."""
    return (a + 90.0) % 180.0 - 90.0




def mask_polygon(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2))
    c = max(cnts, key=cv2.contourArea)
    return c[:, 0, :].astype(np.float64)


def polygon_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_centroid(poly):
    x, y = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    a = cr.sum() / 2.0
    if abs(a) < 1e-12:
        return poly.mean(axis=0)
    return np.array([((x + xn) * cr).sum() / (6 * a), ((y + yn) * cr).sum() / (6 * a)])


def rot2(theta_deg):
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s], [s, c]])


def _raster(poly, origin, res, size, shift=3):
    img = np.zeros((size, size), np.uint8)
    pts = np.round((poly - origin) / res * (1 << shift)).astype(np.int32)
    cv2.fillPoly(img, [pts.reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8, shift=shift)
    return img > 0


def best_rotation(tmpl, target, step=3.0, res=0.001, fine=0.1, around=None, span=None):
    """Rotation of ``tmpl`` about its centroid that best overlays ``target`` (centroids aligned).

    Returns (theta_deg, iou); theta is counter-clockwise.  With ``around``/``span``
    only angles within ``span`` degrees of ``around`` are searched.
    """
    a = tmpl - polygon_centroid(tmpl)
    b = target - polygon_centroid(target)
    R = max(np.abs(a).max(), np.abs(b).max()) * 1.25 + 3 * res
    size = int(math.ceil(2 * R / res)) + 1
    origin = np.array([-R, -R])
    B = _raster(b, origin, res, size)
    nb = int(B.sum())

    def iou(th):
        A = _raster(a @ rot2(th).T, origin, res, size)
        inter = int((A & B).sum())
        return inter / float(int(A.sum()) + nb - inter)

    if around is None:
        angles = np.arange(0.0, 360.0, step)
    else:
        angles = np.arange(around - span, around + span + 1e-9, step)
    scores = [iou(t) for t in angles]
    th = float(angles[int(np.argmax(scores))])
    lo = step
    while lo > fine:
        lo = lo / 3.0
        cands = [th - lo * k for k in (2, 1)] + [th] + [th + lo * k for k in (1, 2)]
        sc = [iou(t) for t in cands]
        th = float(cands[int(np.argmax(sc))])
    return wrap_deg(th), iou(th)


def rasterize(polys, origin, res, shape):
    img = np.zeros(shape, np.uint8)
    for p in polys:
        pts = np.round((np.asarray(p) - origin) / res).astype(np.int32)
        cv2.fillPoly(img, [pts.reshape(-1, 1, 2)], 1)
    return img > 0


def dominant_axis_deg(poly):
    """Dominant edge direction (mod 90 deg) of a rectilinear-ish polygon, in [-45, 45)."""
    p = cv2.approxPolyDP(np.asarray(poly, np.float32).reshape(-1, 1, 2),
                         0.01 * max(1e-9, cv2.arcLength(np.asarray(poly, np.float32).reshape(-1, 1, 2), True)),
                         True)[:, 0, :].astype(float)
    if len(p) < 3:
        p = np.asarray(poly, float)
    e = np.roll(p, -1, axis=0) - p
    L = np.linalg.norm(e, axis=1)
    ang = np.arctan2(e[:, 1], e[:, 0])
    z = np.sum(L * np.exp(4j * ang))
    if abs(z) < 1e-12:
        return 0.0
    return ((math.degrees(np.angle(z)) / 4.0) + 45.0) % 90.0 - 45.0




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


def fit_robust(px, xy):
    """Homography with RANSAC outlier rejection when enough points, else affine; (H, rms, kind, keep)."""
    px = np.asarray(px, np.float64)
    xy = np.asarray(xy, np.float64)
    n = len(px)
    if n >= 6:
        H, inl = cv2.findHomography(px, xy, cv2.RANSAC, 0.006)
        if H is not None and int(inl.sum()) >= 5:
            keep = inl.ravel() > 0
            H2, rms = fit_homography(px[keep], xy[keep])
            if H2 is not None:
                return H2, rms, f"homography_ransac_{int(keep.sum())}of{n}", keep
    if n >= 4:
        H, rms = fit_homography(px, xy)
        if H is not None:
            return H, rms, "homography", np.ones(n, bool)
    if n >= 3:
        A = cv2.estimateAffine2D(px.astype(np.float32), xy.astype(np.float32), method=cv2.LMEDS)[0]
        if A is not None:
            H = np.vstack([A, [0, 0, 1]])
            err = map_points(H, px) - xy
            return H, float(np.sqrt((err ** 2).sum(1).mean())), "affine", np.ones(n, bool)
    return None, None, "none", np.ones(n, bool)
