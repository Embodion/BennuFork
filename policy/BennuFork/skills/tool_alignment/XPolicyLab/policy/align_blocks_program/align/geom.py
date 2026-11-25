"""Pure geometry helpers for the align_blocks observation policy.

Everything here is plain mathematics (quaternions, planar homographies,
polygon utilities).  It contains no task scene constants, no asset dimensions
and no camera calibration: every geometric quantity that describes the scene
is measured online from the policy-visible observation.
"""

import math

import cv2
import numpy as np



def q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def q_conj(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def q_norm(q):
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def q_to_mat(q):
    w, x, y, z = q_norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_q(m):
    """3x3 rotation -> wxyz quaternion (Shepperd), canonical sign w >= 0."""
    m = np.asarray(m, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q = q_norm(q)
    return -q if q[0] < 0 else q


def q_angle_deg(a, b):
    d = abs(float(np.dot(q_norm(a), q_norm(b))))
    return math.degrees(2.0 * math.acos(min(1.0, d)))


def q_slerp(a, b, t):
    a = q_norm(a)
    b = q_norm(b)
    d = float(np.dot(a, b))
    if d < 0.0:
        b, d = -b, -d
    if d > 0.9995:
        return q_norm(a + t * (b - a))
    th = math.acos(min(1.0, d))
    return q_norm((math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th))


def q_axis_angle(axis, ang_rad):
    axis = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(axis))
    axis = np.array([0.0, 0.0, 1.0]) if n < 1e-12 else axis / n
    h = 0.5 * float(ang_rad)
    return np.concatenate([[math.cos(h)], math.sin(h) * axis])


def pitch_quat(home_q, pitch_deg):
    """Rotate the home orientation so the approach (+X) axis points down by ``pitch_deg``.

    The rotation axis is horizontal and perpendicular to the approach axis, so
    the finger closing direction stays horizontal.  Only the observed home
    orientation is used -- no robot dimension is assumed.
    """
    q = np.asarray(home_q, dtype=np.float64)
    q = q[3:] if q.size == 7 else q
    x = q_to_mat(q)[:, 0]
    xh = np.array([x[0], x[1], 0.0])
    if np.linalg.norm(xh) < 1e-6:
        return q
    xh /= np.linalg.norm(xh)
    axis = np.cross(xh, [0.0, 0.0, -1.0])
    home_pitch = math.degrees(math.asin(max(-1.0, min(1.0, -x[2]))))
    return q_mul(q_axis_angle(axis, math.radians(pitch_deg - home_pitch)), q)


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0




def map_points(H, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def fit_homography(px, xy):
    """Least-squares image -> plane homography; returns (H, rms_m) or (None, None)."""
    px = np.asarray(px, dtype=np.float64)
    xy = np.asarray(xy, dtype=np.float64)
    if len(px) < 4:
        return None, None
    q = xy - xy.mean(axis=0)
    sv = np.linalg.svd(q, compute_uv=False)
    if sv[-1] < 0.02 * max(sv[0], 1e-9):
        return None, None
    H, _ = cv2.findHomography(px.reshape(-1, 1, 2), xy.reshape(-1, 1, 2), 0)
    if H is None:
        return None, None
    err = map_points(H, px) - xy
    return H, float(np.sqrt((err**2).sum(axis=1).mean()))


def fit_affine(px, xy):
    """Least-squares image -> plane affine map (stable with few, clustered points)."""
    px = np.asarray(px, dtype=np.float64)
    xy = np.asarray(xy, dtype=np.float64)
    if len(px) < 3:
        return None, None
    A = np.hstack([px, np.ones((len(px), 1))])
    sol, *_ = np.linalg.lstsq(A, xy, rcond=None)
    M = np.vstack([sol.T, [0.0, 0.0, 1.0]])
    err = (A @ sol) - xy
    return M, float(np.sqrt((err ** 2).sum(axis=1).mean()))


def fit_similarity(px, xy):
    """Image -> plane similarity; used only when too few points exist for a homography."""
    w = np.asarray(px, dtype=np.float64)
    z = np.asarray(xy, dtype=np.float64)
    if len(w) < 2:
        return None
    wc = w[:, 0] - 1j * w[:, 1]
    zc = z[:, 0] + 1j * z[:, 1]
    A = np.stack([wc, np.ones_like(wc)], axis=1)
    sol, *_ = np.linalg.lstsq(A, zc, rcond=None)
    a, b = sol
    return np.array(
        [
            [a.real, a.imag, b.real],
            [a.imag, -a.real, b.imag],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def model_rms(H, px, xy):
    err = map_points(H, np.asarray(px, dtype=np.float64)) - np.asarray(xy, dtype=np.float64)
    return float(np.sqrt((err ** 2).sum(axis=1).mean()))


def local_jacobian(H, uv, eps=1.5):
    """Image (u,v) -> world xy Jacobian of ``H`` at ``uv`` (2x2, metres per pixel)."""
    uv = np.asarray(uv, dtype=np.float64).reshape(2)
    p0 = map_points(H, uv[None])[0]
    pu = map_points(H, (uv + [eps, 0.0])[None])[0]
    pv = map_points(H, (uv + [0.0, eps])[None])[0]
    return np.stack([(pu - p0) / eps, (pv - p0) / eps], axis=1)




def mask_polygon(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2), dtype=np.float64)
    c = max(cnts, key=cv2.contourArea)
    return c[:, 0, :].astype(np.float64)


def polygon_area(poly):
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_centroid(poly):
    poly = np.asarray(poly, dtype=np.float64)
    x, y = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    a = cr.sum() / 2.0
    if abs(a) < 1e-12:
        return poly.mean(axis=0)
    return np.array([((x + xn) * cr).sum() / (6 * a), ((y + yn) * cr).sum() / (6 * a)])


def simplify(poly, eps):
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 3:
        return poly.copy()
    ap = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), float(eps), True)
    return ap[:, 0, :].astype(np.float64)


def convexity(poly):
    """Area / convex-hull area (1.0 for a convex polygon)."""
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 3:
        return 0.0
    hull = cv2.convexHull(poly.astype(np.float32))
    ha = cv2.contourArea(hull)
    return 0.0 if ha <= 0 else float(polygon_area(poly) / ha)


def principal_axis(poly_or_points):
    """Angle (radians, in [-pi/2, pi/2]) of the longest axis and the two extents."""
    pts = np.asarray(poly_or_points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0, (0.0, 0.0)
    c = pts.mean(axis=0)
    cov = np.cov((pts - c).T)
    w, v = np.linalg.eigh(cov)
    major = v[:, int(np.argmax(w))]
    angle = math.atan2(float(major[1]), float(major[0]))
    if angle > math.pi / 2:
        angle -= math.pi
    if angle < -math.pi / 2:
        angle += math.pi
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return angle, (float(hi[0] - lo[0]), float(hi[1] - lo[1]))


def rot2(theta_rad):
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s], [s, c]])


def point_polygon_distance(poly, pts):
    c = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(c, (float(p[0]), float(p[1])), True) for p in np.atleast_2d(pts)])


def inside(poly, p):
    return point_polygon_distance(poly, [p])[0] > 0


def line_through(points):
    """Total-least-squares 2D line through points: returns (centroid, unit direction)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    c = pts.mean(axis=0)
    if len(pts) < 2:
        return c, np.array([1.0, 0.0])
    _, _, vh = np.linalg.svd(pts - c)
    return c, vh[0] / max(np.linalg.norm(vh[0]), 1e-12)


def point_line_distance(p, c, d):
    p = np.asarray(p, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    return abs(float((p[0] - c[0]) * d[1] - (p[1] - c[1]) * d[0]))




def toggle_blobs(img_a, img_b, thr=40, min_area=12):
    """Pixels that changed between two frames, grouped into blobs (largest first)."""
    d = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16)).max(axis=2) > thr
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    dd = cv2.dilate(d.astype(np.uint8), np.ones((11, 11), np.uint8))
    n, lab, _, _ = cv2.connectedComponentsWithStats(dd, connectivity=8)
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


def blob_tip(pix, vdir=(0.0, 1.0), frac=0.12):
    """Mean of the blob pixels furthest along ``vdir`` (image direction of "down").

    A finger is a vertical bar; its table-contact end is the extreme of the
    changed pixels along the image projection of the vertical.
    """
    vdir = np.asarray(vdir, dtype=np.float64)
    vdir = vdir / max(float(np.linalg.norm(vdir)), 1e-9)
    proj = np.asarray(pix, dtype=np.float64) @ vdir
    thr = np.quantile(proj, 1.0 - frac)
    return np.asarray(pix, dtype=np.float64)[proj >= thr].mean(axis=0)
