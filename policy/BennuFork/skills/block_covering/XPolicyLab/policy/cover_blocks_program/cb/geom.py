"""Quaternion helpers and the online head-camera -> end-effector calibration.

Pure numpy.  Pose convention ``[x, y, z, qw, qx, qy, qz]`` in the env-local
frame the observation reports ``state["{arm}_ee_pose"]`` in.

Depth calibration
-----------------
The head camera reports ``depth`` = distance to the image plane (z-depth).  For a
pinhole camera a pixel ``(u, v)`` with z-depth ``d`` is the camera-frame point
``d * K^-1 [u, v, 1]``, so its world position is ``R K^-1 (d [u, v, 1]) + c`` --
*linear* in the feature ``f = [d*u, d*v, d, 1]``.  The policy never learns K, R or
c: it fits the 3x4 map ``E = M f`` from correspondences between the fingertip's
pixel/depth and the end-effector position the robot reports, all taken with the
same pointing-down orientation.  ``E`` is then "the ee position that puts the
fingertip on this surface point", which is exactly what grasping needs.  The
fingertip-to-ee offset is absorbed into the translation column.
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




def features(u, v, d):
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    d = np.asarray(d, float)
    return np.stack([d * u, d * v, d, np.ones_like(d)], axis=-1)


def fit_depth_map(px, depth, ee, offsets=None):
    """Least-squares ``ee = A [d u, d v, d] + t_k`` with an optional per-group translation.

    ``offsets`` is a list of group ids (e.g. arm side); each group gets its own
    translation (the fingertip feature can sit differently on each arm).
    Returns ``(M_by_group, rms)``: each M is 3x4 ``[A | t_k]``.
    """
    px = np.asarray(px, float).reshape(-1, 2)
    depth = np.asarray(depth, float).reshape(-1)
    ee = np.asarray(ee, float).reshape(-1, 3)
    n = len(px)
    groups = list(offsets) if offsets is not None else [0] * n
    names = sorted(set(groups), key=str)
    g_idx = np.array([names.index(g) for g in groups])
    f = features(px[:, 0], px[:, 1], depth)[:, :3]
    ng = len(names)
    X = np.zeros((n, 3 + ng))
    X[:, :3] = f
    X[np.arange(n), 3 + g_idx] = 1.0
    if n < 3 + ng + 1:
        return None, None
    sol, *_ = np.linalg.lstsq(X, ee, rcond=None)
    pred = X @ sol
    rms = float(np.sqrt(((pred - ee) ** 2).sum(1).mean()))
    out = {}
    for k, name in enumerate(names):
        M = np.zeros((3, 4))
        M[:, :3] = sol[:3].T
        M[:, 3] = sol[3 + k]
        out[name] = M
    return out, rms


def fit_depth_map_robust(px, depth, ee, groups, thr=0.008, min_keep=7):
    """Fit, then drop the worst correspondences (beyond ``thr``) one at a time."""
    px = np.asarray(px, float).reshape(-1, 2)
    depth = np.asarray(depth, float).reshape(-1)
    ee = np.asarray(ee, float).reshape(-1, 3)
    groups = list(groups)
    keep = np.ones(len(px), bool)
    while True:
        idx = np.nonzero(keep)[0]
        Ms, rms = fit_depth_map(px[idx], depth[idx], ee[idx], [groups[i] for i in idx])
        if Ms is None:
            return None, None, keep
        err = np.array([np.linalg.norm(apply_map(Ms[groups[i]], px[i], depth[i]) - ee[i]) for i in idx])
        worst = int(np.argmax(err))
        if err[worst] <= thr or keep.sum() <= min_keep:
            return Ms, rms, keep
        keep[idx[worst]] = False


def fit_depth_map_per_group(px, depth, ee, groups, thr=0.008, min_keep=6):
    """Separate full 3x4 fit for each group (arm), each made robust by dropping the worst points.

    The seen finger surfaces shift with the viewing angle differently on each arm, so a
    per-arm linear part absorbs more of that bias than a shared one.  Returns
    ``(M_by_group, rms, keep)`` or ``(None, None, keep)`` when a group has too few points.
    """
    px = np.asarray(px, float).reshape(-1, 2)
    depth = np.asarray(depth, float).reshape(-1)
    ee = np.asarray(ee, float).reshape(-1, 3)
    groups = list(groups)
    keep = np.zeros(len(px), bool)
    out, sq = {}, []
    for g in sorted(set(groups), key=str):
        idx = [i for i, x in enumerate(groups) if x == g]
        Ms, _, k = fit_depth_map_robust(px[idx], depth[idx], ee[idx], [g] * len(idx), thr=thr, min_keep=min_keep)
        if Ms is None:
            return None, None, keep
        out[g] = Ms[g]
        for j, i in enumerate(idx):
            keep[i] = k[j]
            if k[j]:
                sq.append(float(np.sum((apply_map(Ms[g], px[i], depth[i]) - ee[i]) ** 2)))
    return out, float(np.sqrt(np.mean(sq))), keep


def apply_map(M, px, depth):
    px = np.asarray(px, float)
    f = features(px[..., 0], px[..., 1], depth)
    return f @ M.T


def map_image(M, depth):
    """Per-pixel ee-coordinates (H, W, 3) for a whole depth image."""
    h, w = depth.shape
    vv, uu = np.mgrid[0:h, 0:w]
    f = features(uu, vv, depth)
    return f @ M.T


def project(M, xyz):
    """Inverse of ``apply_map``: ee-coordinates -> (u, v, d).  None when degenerate."""
    A = M[:, :3]
    t = M[:, 3]
    try:
        g = np.linalg.solve(A, np.asarray(xyz, float) - t)
    except np.linalg.LinAlgError:
        return None
    d = g[2]
    if abs(d) < 1e-9:
        return None
    return np.array([g[0] / d, g[1] / d, d])




def _rodrigues(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(w, float) / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def _log_rot(R):
    c = (np.trace(R) - 1) / 2
    th = math.acos(max(-1.0, min(1.0, c)))
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def decompose_P(P):
    """P = K [R | -R C] -> (K with K[2,2]=1, proper R, camera centre C)."""
    M = np.asarray(P, float)[:, :3]
    if np.linalg.det(M) < 0:
        P = -np.asarray(P, float)
        M = P[:, :3]
    F = np.flipud(np.eye(3))
    Q, Rt = np.linalg.qr((F @ M).T)
    Kq = F @ Rt.T @ F
    Rq = F @ Q.T
    S = np.diag(np.sign(np.diag(Kq)))
    Kq, Rq = Kq @ S, S @ Rq
    if np.linalg.det(Rq) < 0:
        Rq = -Rq
    C = -np.linalg.solve(np.asarray(P, float)[:, :3], np.asarray(P, float)[:, 3])
    return Kq / Kq[2, 2], Rq, C


def _dlt(X, uv):
    """Normalized direct linear transform (11 dof) for the initial camera."""
    X = np.asarray(X, float)
    uv = np.asarray(uv, float)
    n = len(X)
    mx, sx = X.mean(0), float(X.std(0).mean()) or 1.0
    mu, su = uv.mean(0), float(uv.std(0).mean()) or 1.0
    T3 = np.diag([1 / sx] * 3 + [1.0])
    T3[:3, 3] = -mx / sx
    T2 = np.diag([1 / su] * 2 + [1.0])
    T2[:2, 2] = -mu / su
    Xn = np.c_[X, np.ones(n)] @ T3.T
    un = (np.c_[uv, np.ones(n)] @ T2.T)[:, :2]
    A = []
    for (x, y, z, w), (u, v) in zip(Xn, un):
        A.append([x, y, z, w, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u * w])
        A.append([0, 0, 0, 0, x, y, z, w, -v * x, -v * y, -v * z, -v * w])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    return np.linalg.inv(T2) @ Vt[-1].reshape(3, 4) @ T3


def pin_P(p):
    f, cx, cy = p[:3]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    return K @ np.c_[_rodrigues(p[3:6]), p[6:9]]


def pin_project(P, X):
    X = np.atleast_2d(np.asarray(X, float))
    q = np.c_[X, np.ones(len(X))] @ np.asarray(P, float).T
    return q[:, :2] / q[:, 2:3]


def fit_pinhole(X, uv, size, pp_sigma=20.0, huber=3.0, iters=80):
    """Pinhole camera from >= 8 correspondences.  ``size`` = (width, height) of the image.

    DLT start, then Levenberg-Marquardt on Huber-weighted pixel residuals plus the weak
    principal-point prior.  Returns a dict (P, f, pp, C, res) or None when degenerate.
    """
    X = np.asarray(X, float)
    uv = np.asarray(uv, float)
    if len(X) < 8:
        return None
    W, H = float(size[0]), float(size[1])
    try:
        K0, R0, C0 = decompose_P(_dlt(X, uv))
    except np.linalg.LinAlgError:
        return None
    f0 = 0.5 * (abs(K0[0, 0]) + abs(K0[1, 1]))
    p = np.r_[f0, K0[0, 2], K0[1, 2], _log_rot(R0), -R0 @ C0]
    prior_w = huber / max(pp_sigma, 1e-6)

    def resid(q):
        r = (pin_project(pin_P(q), X) - uv).ravel()
        return np.r_[r, prior_w * (q[1] - W / 2), prior_w * (q[2] - H / 2)]

    def cost(r):
        a = np.abs(r)
        return float(np.sum(np.where(a <= huber, 0.5 * r ** 2, huber * a - 0.5 * huber ** 2)))

    lam = 1e-3
    r = resid(p)
    for _ in range(iters):
        a = np.abs(r)
        w = np.sqrt(np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-12)))
        J = np.zeros((len(r), 9))
        for k in range(9):
            dp = np.zeros(9)
            dp[k] = 1e-6 * max(1.0, abs(p[k]))
            J[:, k] = (resid(p + dp) - r) / dp[k]
        A = J * w[:, None]
        b = r * w
        Hm = A.T @ A
        step = -np.linalg.solve(Hm + lam * np.diag(np.diag(Hm) + 1e-9), A.T @ b)
        pn = p + step
        rn = resid(pn)
        if cost(rn) < cost(r):
            p, r = pn, rn
            lam = max(lam / 3, 1e-7)
            if np.linalg.norm(step) < 1e-10:
                break
        else:
            lam *= 5
            if lam > 1e8:
                break
    P = pin_P(p)
    cam = (np.c_[X, np.ones(len(X))] @ np.c_[_rodrigues(p[3:6]), p[6:9]].T)[:, 2]
    if not np.all(np.isfinite(P)) or p[0] <= 0 or np.any(cam <= 0):
        return None
    _, _, C = decompose_P(P)
    res = np.linalg.norm(pin_project(P, X) - uv, axis=1)
    return {"P": P, "f": float(p[0]), "pp": (float(p[1]), float(p[2])), "C": C, "res": res}


def pin_backproject(P, uv, z):
    """Point (x, y, z) on the horizontal plane Z = z whose projection is ``uv``."""
    u, v = float(uv[0]), float(uv[1])
    A = np.array([[P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]],
                  [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]]])
    b = -np.array([P[0, 2] * z + P[0, 3] - u * (P[2, 2] * z + P[2, 3]),
                   P[1, 2] * z + P[1, 3] - v * (P[2, 2] * z + P[2, 3])])
    xy = np.linalg.solve(A, b)
    return np.array([xy[0], xy[1], z])


def pin_rays(P, shape):
    """Camera centre and per-pixel world ray scaled to unit camera z-depth: X = C + d * ray."""
    K, R, C = decompose_P(P)
    h, w = shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    rc = np.stack([uu, vv, np.ones_like(uu)], -1).astype(np.float64) @ np.linalg.inv(K).T
    return C, rc @ R
