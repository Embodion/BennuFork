"""Live dustpan pose from the current head frame (it24_c1)."""

import math

import numpy as np

from . import scene as SC

LOW = (0.007, 0.055)


def low_cells(sc, near, radius=0.30):
    """Footprint cells (4 mm grid) of everything in the pan's height band within ``radius`` of ``near``
    (blocks and objects cut by the image / table border excluded)."""
    pts = []
    for o in sc.objs:
        if o.touches_edge or o.kind in ("cube", "cubes_merged") or len(o.P) == 0:
            continue
        sel = (o.h > LOW[0]) & (o.h < LOW[1])
        if sel.sum():
            pts.append(o.P[sel, :2])
    if not pts:
        return np.zeros((0, 2))
    c = SC._cells(np.concatenate(pts, 0))
    return c[np.linalg.norm(c - np.asarray(near, float)[None, :2], axis=1) < radius]


def rot2(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _procrustes(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, mb - R @ ma


def _nn(P, dst):
    d2 = ((P[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
    j = d2.argmin(1)
    return j, np.sqrt(d2[np.arange(len(P)), j])


def icp(src, dst, R, t, iters=30, keep=0.85):
    """Pose of ``src`` (reference) in ``dst`` (measured).  Correspondences from every measured cell to its nearest
    posed reference cell (the reference may be partly hidden by an arm), trimmed (clutter)."""
    for _ in range(iters):
        P = src @ R.T + t
        j, d = _nn(dst, P)
        thr = max(float(np.quantile(d, keep)), 0.006)
        sel = d <= thr
        if sel.sum() < 10:
            break
        Rn, tn = _procrustes(src[j[sel]], dst[sel])
        done = float(np.abs(tn - t).max()) < 2e-4 and float(np.abs(Rn - R).max()) < 2e-4
        R, t = Rn, tn
        if done:
            break
    return R, t, 0.0


def _fit(ref, dst, R, t, vis=None, tol=0.008):
    """(share of visible posed reference cells explained, share of measured cells explained)."""
    P = ref @ R.T + t
    _, d1 = _nn(P, dst)
    _, d2 = _nn(dst, P)
    ok1 = d1 < tol
    if vis is not None:
        m = vis(P)
        ok1 = ok1[m] if m.sum() >= 20 else ok1
    return float(ok1.mean()), float((d2 < tol).mean())


def register(ref, dst, prev=None, n_rot=12, vis=None):
    """Rigid 2-D pose of the reference footprint in the current cells: every rotation start (strokes turn the pan
    by tens of degrees), centroid-aligned, plus the previous estimate; best by explained cells both ways."""
    if len(dst) < 40 or len(ref) < 40:
        return None
    mr, md = ref.mean(0), dst.mean(0)
    starts = []
    for k in range(n_rot):
        R = rot2(360.0 * k / n_rot)
        starts.append((R, md - R @ mr))
    if prev is not None:
        starts.append(prev)
    sub = ref[::2]
    dsub = dst[::2] if len(dst) > 1200 else dst
    best = None
    for R, t in starts:
        R1, t1, _ = icp(sub, dsub, R, t, iters=15)
        f1, f2 = _fit(sub, dsub, R1, t1, vis)
        if best is None or f1 + f2 > best[2]:
            best = (R1, t1, f1 + f2)
    R, t, _ = icp(ref, dst, best[0], best[1], iters=15)
    f1, f2 = _fit(ref, dst, R, t, vis)
    return R, t, f1, f2


def visible_fn(sc, fit, z_up=0.02, high=LOW[1]):
    """Cell xy -> True where the head camera sees the table-level point (not covered by something higher)."""
    a, b, c = sc.coef
    H, W = sc.h.shape

    def vis(P):
        z = a * P[:, 0] + b * P[:, 1] + c + z_up
        uv, _ = fit.project(np.c_[P, z], "left")
        u = np.round(uv[:, 0]).astype(int)
        v = np.round(uv[:, 1]).astype(int)
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        m = np.zeros(len(P), bool)
        hv = sc.h[v[inb], u[inb]]
        m[inb] = ~(np.isfinite(hv) & (hv > high))
        return m
    return vis


class PanFrame:
    """Scene0 pan model + its footprint cells, expressed in the scene0 frame (fixed while the pan is rigid)."""

    def __init__(self, pm0, cells0):
        self.pm0 = pm0
        self.ref = np.asarray(cells0, float)
        self.E0 = np.asarray(pm0["entry"], float)
        self.v0 = np.asarray(pm0["out"], float) / max(float(np.linalg.norm(pm0["out"])), 1e-9)
        self.n0 = np.array([-self.v0[1], self.v0[0]])
        self.s = (self.E0[None, :] - self.ref) @ self.v0
        self.lat = (self.ref - self.E0[None, :]) @ self.n0

    def half_width(self, s_lo, s_hi):
        """Smallest measured outer half-width (about the pan axis) over depths [s_lo, s_hi]."""
        out = []
        for s in np.arange(s_lo, s_hi + 1e-6, 0.005):
            sel = np.abs(self.s - s) < 0.004
            if sel.sum() >= 3:
                out.append(min(float(self.lat[sel].max()), float(-self.lat[sel].min())))
        return min(out) if out else 0.0

    def live(self, R, t):
        E = R @ self.E0 + t
        v = R @ self.v0
        foot = self.ref @ R.T + t
        hull = SC.cv2.convexHull((foot * 1000).astype(np.float32)).reshape(-1, 2) / 1000.0
        d = dict(self.pm0)
        wide = np.asarray(self.pm0["hull"], float) @ R.T + t
        d.update({"xy": R @ np.asarray(self.pm0["xy"], float) + t, "entry": E, "out": v,
                  "hull": wide, "foot_hull": hull,
                  "n": np.array([-v[1], v[0]]), "R": R, "t": t,
                  "yaw": math.degrees(math.atan2(v[1], v[0]))})
        return d


def depth_in(pm, xy):
    return float((np.asarray(pm["entry"], float) - np.asarray(xy, float)[:2]) @ np.asarray(pm["out"], float))


def inside(pm, xy, depth, margin):
    """Block centre at least ``depth`` behind the live lip and ``margin`` inside the live footprint."""
    return depth_in(pm, xy) >= depth and SC.point_in_poly(np.asarray(xy, float)[:2], pm["hull"], margin=-margin)


def corridor(pm, pf, y0, face, face_w, front_in, wall, clear, span=0.15, step=0.002):
    """End of a -x stroke for a lane at y0: head centre such that the head front is ``front_in`` behind the live lip
    and every head corner past the lip stays ``clear`` inside the measured pan outline (minus ``wall``).
    Returns (head centre, end y) closest to y0, or None."""
    E = np.asarray(pm["entry"], float)
    v = np.asarray(pm["out"], float)
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    n = np.array([-v[1], v[0]])
    if v[0] < 0.4:
        return None
    best = None
    for y1 in np.arange(E[1] - span, E[1] + span + 1e-9, step):
        xf = E[0] + ((E[1] - y1) * v[1] - front_in) / v[0]
        ok = True
        for sg in (-1.0, 1.0):
            for fx in (xf, xf + 2.0 * face):
                p = np.array([fx, y1 + sg * 0.5 * face_w])
                sd = float((E - p) @ v)
                if sd <= 0.0:
                    continue
                hw = pf.half_width(max(0.0, sd - 0.004), sd + 0.004) - wall
                if abs(float((p - E) @ n)) > hw - clear:
                    ok = False
        if ok and (best is None or abs(y1 - y0) < abs(best[1] - y0)):
            best = (np.array([xf + face, y1]), float(y1))
    return best


def ring_share(cells, xy, r0=0.022, r1=0.040):
    """Share of a ring around a block covered by pan-band cells (fallback in/out cue when registration is unreliable)."""
    a = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    hits, n = 0, 0
    if len(cells) == 0:
        return 0.0
    for r in (r0, 0.5 * (r0 + r1), r1):
        P = np.asarray(xy, float)[None, :2] + r * np.c_[np.cos(a), np.sin(a)]
        _, d = _nn(P, cells)
        hits += int((d < 0.006).sum())
        n += len(P)
    return hits / max(n, 1)
