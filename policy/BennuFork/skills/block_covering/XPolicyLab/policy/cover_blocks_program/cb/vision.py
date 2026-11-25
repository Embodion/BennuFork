"""Head-camera RGB-D perception for cover_blocks."""

import cv2
import numpy as np

from . import geom as G


def hsv(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]).astype(np.uint8), cv2.COLOR_RGB2HSV)




def changed_features(rgb_a, rgb_b, dep_a, dep_b, min_area=15, thr=0.008):
    """Pixels whose depth changed by toggling still grippers, grouped into blobs (largest first).

    Finger pixels are those where both model depth AND RGB changed: model depth alone includes
    thousands of static-region pixels with temporal noise; RGB alone includes edges and shading
    without the finger surface.  At a depth+RGB changed pixel the finger is the nearer surface
    in one frame, so per-pixel depth is ``min(dep_a, dep_b)``.  The blob mean of ``[d u, d v, d]``
    is the camera-frame centroid of the seen finger surfaces (linear in the 3-D point), a
    body-fixed point while orientation is fixed.
    """
    a = dep_a.astype(np.float64)
    b = dep_b.astype(np.float64)
    ok = np.isfinite(a) & np.isfinite(b) & (np.minimum(a, b) > 0.05)
    depth_ch = ok & (np.abs(a - b) > thr)
    rgb_motion = np.max(np.abs(rgb_a.astype(np.int16) - rgb_b.astype(np.int16)), axis=2) > 30
    rgb_motion = cv2.morphologyEx(rgb_motion.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    ch = depth_ch & rgb_motion
    grown = cv2.dilate(ch.astype(np.uint8), np.ones((15, 15), np.uint8))
    n, lab, _, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    out = []
    for i in range(1, n):
        sel = ch & (lab == i)
        if int(sel.sum()) < min_area:
            continue
        vs, us = np.nonzero(sel)
        d = np.minimum(a[vs, us], b[vs, us])
        f = np.array([(d * us).mean(), (d * vs).mean(), d.mean()])
        out.append({"px": np.array([f[0] / f[2], f[1] / f[2]]), "d": float(f[2]), "area": int(sel.sum()), "feat": f,
                    "pix": np.stack([us, vs], 1).astype(np.float64), "dep": d})
    out.sort(key=lambda b: -b["area"])
    return out




def ee_space(M, depth):
    d = np.asarray(depth, np.float64)
    E = G.map_image(M, d)
    bad = ~np.isfinite(d) | (d <= 0.05)
    E[bad] = np.nan
    return E


def table_height(E, valid=None):
    """Mode of the ee-space z over the image (the table dominates the head view)."""
    z = E[:, :, 2]
    m = np.isfinite(z)
    if valid is not None:
        m &= valid
    zz = z[m]
    if zz.size < 100:
        return None
    lo, hi = np.percentile(zz, [2, 98])
    bins = np.arange(lo, hi + 0.002, 0.002)
    if len(bins) < 3:
        return float(np.median(zz))
    h, edges = np.histogram(zz, bins=bins)
    k = int(np.argmax(h))
    sel = zz[(zz >= edges[k] - 0.002) & (zz <= edges[k + 1] + 0.002)]
    return float(np.median(sel))


def table_plane(E, z_table, band=0.03, tol=0.006, iters=5):
    """Robust plane ``z = a x + b y + c`` through the table pixels of an ee-space image.

    Starts from the pixels within ``band`` of the modal height and trims to ``tol``.
    Returns ``(a, b, c, n_inliers, resid_std)`` or None.
    """
    X, Y, Z = E[:, :, 0], E[:, :, 1], E[:, :, 2]
    m = np.isfinite(Z) & (np.abs(Z - z_table) < band)
    keep = m
    c = None
    for _ in range(iters):
        if keep.sum() < 500:
            return None
        A = np.stack([X[keep], Y[keep], np.ones(int(keep.sum()))], 1)
        c, *_ = np.linalg.lstsq(A, Z[keep], rcond=None)
        r = Z - (c[0] * X + c[1] * Y + c[2])
        keep = m & (np.abs(r) < tol)
    return float(c[0]), float(c[1]), float(c[2]), int(keep.sum()), float(np.std(r[keep]))


def table_plane_ransac(E, tol=0.006, iters=300, n_sample=20000, seed=0):
    """Dominant plane ``z = a x + b y + c`` of an ee-space image, found without a height prior."""
    X, Y, Z = E[:, :, 0], E[:, :, 1], E[:, :, 2]
    ok = np.isfinite(Z) & np.isfinite(X) & np.isfinite(Y)
    idx = np.flatnonzero(ok)
    if idx.size < 1000:
        return None
    rng = np.random.default_rng(seed)
    sub = rng.choice(idx, min(n_sample, idx.size), replace=False)
    xs, ys, zs = X.flat[sub], Y.flat[sub], Z.flat[sub]
    best = None
    for _ in range(iters):
        t = rng.choice(sub.size, 3, replace=False)
        A = np.stack([xs[t], ys[t], np.ones(3)], 1)
        if abs(np.linalg.det(A)) < 1e-9:
            continue
        c = np.linalg.solve(A, zs[t])
        n = int((np.abs(zs - (c[0] * xs + c[1] * ys + c[2])) < tol).sum())
        if best is None or n > best[0]:
            best = (n, c)
    if best is None:
        return None
    c = best[1]
    keep = None
    for _ in range(3):
        r = Z - (c[0] * X + c[1] * Y + c[2])
        keep = ok & (np.abs(r) < tol)
        if keep.sum() < 500:
            return None
        A = np.stack([X[keep], Y[keep], np.ones(int(keep.sum()))], 1)
        c, *_ = np.linalg.lstsq(A, Z[keep], rcond=None)
    r = Z - (c[0] * X + c[1] * Y + c[2])
    keep = ok & (np.abs(r) < tol)
    return (float(c[0]), float(c[1]), float(c[2]), int(keep.sum()), float(np.std(r[keep])),
            float(keep.sum()) / float(ok.sum()))


def level_map(M, plane):
    """Map whose z is measured from the table plane: ``z' = z - a x - b y`` (still linear in the feature)."""
    a, b = plane[0], plane[1]
    M2 = np.array(M, float).copy()
    M2[2] = M2[2] - a * M2[0] - b * M2[1]
    return M2


def colour_name(h, s, v):
    """Coarse colour of a mean OpenCV-HSV value (H in [0, 180))."""
    if s < 90 or v < 50:
        return None
    if (h < 6 or h >= 168) and s >= 120:
        return "red"
    if 35 <= h < 90:
        return "green"
    if 95 <= h < 135:
        return "blue"
    return None


def depth_edges(E, thr):
    """Pixels whose ee-space point is more than ``thr`` from a 4-neighbour's."""
    P = np.nan_to_num(E, nan=1e3)
    edge = np.zeros(E.shape[:2], bool)
    dx = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=-1) > thr
    dy = np.linalg.norm(P[1:] - P[:-1], axis=-1) > thr
    edge[:, 1:] |= dx
    edge[:, :-1] |= dx
    edge[1:] |= dy
    edge[:-1] |= dy
    return edge


def colour_mask(hs, name):
    """Pixels whose OpenCV-HSV value is the named colour (vectorised ``colour_name``)."""
    h, s, v = hs[:, :, 0].astype(np.int32), hs[:, :, 1].astype(np.int32), hs[:, :, 2].astype(np.int32)
    ok = (s >= 90) & (v >= 50)
    if name == "red":
        return ok & ((h < 6) | (h >= 168)) & (s >= 120)
    if name == "green":
        return ok & (h >= 35) & (h < 90)
    if name == "blue":
        return ok & (h >= 95) & (h < 135)
    return np.zeros(hs.shape[:2], bool)


def _region(E, z, z_table, sel, hs, area, px, name):
    pts = E[sel]
    zz = pts[:, 2] - z_table
    top_h = float(np.percentile(zz, 95))
    top = sel & (z > top_h - 0.005)
    tpts = E[top]
    if len(tpts) < 3:
        top = sel & (z > top_h - 0.012)
        tpts = E[top]
    if len(tpts) < 3:
        return None
    ext = np.percentile(pts[:, :2], 97, axis=0) - np.percentile(pts[:, :2], 3, axis=0)
    if max(ext) > 0.25:
        return None
    text = np.percentile(tpts[:, :2], 97, axis=0) - np.percentile(tpts[:, :2], 3, axis=0)
    hv = hs[top].astype(np.float64)
    ang = hv[:, 0] * (2 * np.pi / 180.0)
    hm = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0
    sm, vm = float(hv[:, 1].mean()), float(hv[:, 2].mean())
    return {
        "xy": np.median(tpts[:, :2], axis=0),
        "h": top_h,
        "ext": ext,
        "top_ext": text,
        "area": int(area),
        "hsv": (float(hm), sm, vm),
        "colour": name,
        "px": np.asarray(px, float),
        "mask": sel,
    }


def find_objects(rgb, E, z_table, min_h=0.012, max_h=0.30, min_area=8, cup_min_area=150, robot_mask=None):
    """Regions standing above the table, with ee-space geometry.

    Two passes.  Blocks: pixels of a named colour above the table, grouped by colour
    with no morphology -- a block behind a cup can show only a strip a few pixels
    high in the head view.  Other objects (cups): the above-table mask split at
    occlusion edges (neighbouring pixels jumping in ee-space) and opened, minus the
    block pixels, kept from ``cup_min_area``.  Regions touching the image border (the
    arms, the far table edge) or wider than 25 cm are dropped.  Each result: centre xy
    of the top face, height above table, footprint size, top-face colour, pixel
    centroid and mask.
    """
    H, W = E.shape[:2]
    z = E[:, :, 2] - z_table
    above = np.isfinite(z) & (z > min_h) & (z < max_h)
    if robot_mask is not None:
        above &= ~robot_mask
    hs = hsv(rgb)
    out = []
    claimed = np.zeros((H, W), bool)

    def border(x0, y0, w, h):
        return x0 <= 1 or y0 <= 1 or x0 + w >= W - 1 or y0 + h >= H - 1

    for name in ("red", "green", "blue"):
        cm = above & colour_mask(hs, name)
        claimed |= cm
        n, lab, st, cen = cv2.connectedComponentsWithStats(cm.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x0, y0, w, h, area = st[i]
            if area < min_area or border(x0, y0, w, h):
                continue
            o = _region(E, z, z_table, lab == i, hs, area, cen[i], name)
            if o is not None:
                out.append(o)

    rest = above & ~depth_edges(E, 0.015) & ~cv2.dilate(claimed.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    rest = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x0, y0, w, h, area = st[i]
        if area < cup_min_area or border(x0, y0, w, h):
            continue
        o = _region(E, z, z_table, lab == i, hs, area, cen[i], None)
        if o is not None:
            out.append(o)
    return out


def classify(objs, n_cups=3):
    """Split detections into coloured blocks and cups."""
    blocks = {}
    for o in sorted(objs, key=lambda o: o["h"]):
        c = o["colour"]
        if c is not None and c not in blocks:
            blocks[c] = o
    used = {id(o) for o in blocks.values()}
    hb = max([o["h"] for o in blocks.values()], default=0.0)
    cups = [o for o in objs if id(o) not in used and o["colour"] is None and o["h"] > hb + 0.01]
    if len(cups) > n_cups:
        import itertools

        best = min(itertools.combinations(cups, n_cups),
                   key=lambda g: (float(np.ptp([o["h"] for o in g])), -sum(o["area"] for o in g)))
        cups = list(best)
    cups.sort(key=lambda o: -o["area"])
    return blocks, cups


def describe(o):
    return {
        "xy": np.round(o["xy"], 4).tolist(),
        "h": round(o["h"], 4),
        "ext": np.round(o["ext"], 4).tolist(),
        "top_ext": np.round(o["top_ext"], 4).tolist(),
        "area": o["area"],
        "hsv": [round(x, 1) for x in o["hsv"]],
        "colour": o["colour"],
        "px": np.round(o["px"], 1).tolist(),
    }


def column_profile(E, z_table, xy, r):
    """Max height above table of points within ``r`` (xy) of ``xy``; None if nothing seen there."""
    z = E[:, :, 2] - z_table
    d = np.hypot(E[:, :, 0] - xy[0], E[:, :, 1] - xy[1])
    sel = np.isfinite(z) & (d < r)
    if sel.sum() < 5:
        return None
    return float(np.percentile(z[sel], 95))


def colour_fraction(rgb, E, z_table, xy, r, name):
    """Fraction of seen points within ``r`` of ``xy`` whose colour is ``name``."""
    d = np.hypot(E[:, :, 0] - xy[0], E[:, :, 1] - xy[1])
    sel = np.isfinite(d) & (d < r)
    if sel.sum() < 5:
        return None
    hs = hsv(rgb)[sel].astype(np.float64)
    names = [colour_name(*p) for p in hs]
    return float(np.mean([n == name for n in names]))




def silhouette(rgb, seed, colour=None, grow_px=15, hue_tol=10.0):
    hs = hsv(rgb)
    if colour is not None:
        m = colour_mask(hs, colour)
        n, lab, _, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        ids = np.unique(lab[seed & m])
        ids = ids[ids > 0]
        return np.isin(lab, ids) if len(ids) else None
    hs = hs.astype(np.float64)
    sp = hs[seed]
    if len(sp) < 10:
        return None
    ang = sp[:, 0] * (2 * np.pi / 180.0)
    h0 = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0
    s0, v0 = float(np.median(sp[:, 1])), float(np.median(sp[:, 2]))
    dh = np.abs((hs[..., 0] - h0 + 90.0) % 180.0 - 90.0)
    near = cv2.dilate(seed.astype(np.uint8), np.ones((2 * grow_px + 1, 2 * grow_px + 1), np.uint8)) > 0
    m = ((dh <= hue_tol) & (hs[..., 1] >= 0.5 * s0) & (hs[..., 2] >= 0.4 * v0) & near) | seed
    n, lab, _, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    ids = np.unique(lab[seed])
    ids = ids[ids > 0]
    return np.isin(lab, ids) if len(ids) else None


def table_xy_cup(P, sil, z_t, others=None):
    """Axis of a round object resting on its wide end: midpoint of the widest silhouette row of
    its lower half (the rim's horizontal diameter), back-projected to the table plane.

    None when that row touches ``others`` (another object's pixels, dilated): occluded.
    """
    vs, us = np.nonzero(sil)
    if len(vs) < 20:
        return None
    v0, v1 = int(vs.min()), int(vs.max())
    best = None
    for v in range(v0 + (v1 - v0) // 2, v1 + 1):
        u = us[vs == v]
        if len(u) < 3:
            continue
        if best is None or u.max() - u.min() > best[0]:
            best = (u.max() - u.min(), v, u.min(), u.max())
    if best is None:
        return None
    _, v, ul, ur = best
    if others is not None and others[v, ul:ur + 1].any():
        return None
    a = G.pin_backproject(P, (ul, v), z_t)
    b = G.pin_backproject(P, (ur, v), z_t)
    return 0.5 * (a[:2] + b[:2]), float(np.linalg.norm(a[:2] - b[:2]))


def table_xy_block(P, sil, z_t, cam_xy, others=None):
    """Centre of a block from its lowest silhouette edge (the near bottom edge, on the table):
    the edge midpoint on the table plane, moved half the edge length away from the camera.

    None when that edge touches ``others`` (another object's pixels, dilated): occluded.
    """
    vs, us = np.nonzero(sil)
    if len(vs) < 10:
        return None
    vmax = int(vs.max())
    sel = vs >= vmax - 2
    if others is not None and others[vs[sel], us[sel]].any():
        return None
    a = G.pin_backproject(P, (us[sel].min(), vmax), z_t)
    b = G.pin_backproject(P, (us[sel].max(), vmax), z_t)
    m = G.pin_backproject(P, (us[sel].mean(), vmax), z_t)
    s = float(np.linalg.norm(a[:2] - b[:2]))
    d = m[:2] - np.asarray(cam_xy, float)[:2]
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    return m[:2] + 0.5 * s * d, s


def heights_pin(C, rays, depth, sil, other, z_t, ring_px=(9, 31)):
    """Top height above the table plane of the object ``sil`` from the model depth along the
    camera rays, the depth rescaled so the table ring around the object lies on ``z_t``.

    The model depth is used only relative to the table next to the object (a local scale), the
    geometry comes from the pinhole rays.  Returns (height, scale) or None.
    """
    d = np.asarray(depth, np.float64)
    m8 = sil.astype(np.uint8)
    ring = ((cv2.dilate(m8, np.ones((ring_px[1], ring_px[1]), np.uint8)) > 0)
            & ~(cv2.dilate(m8, np.ones((ring_px[0], ring_px[0]), np.uint8)) > 0) & ~other)
    ring &= np.isfinite(d) & (d > 0.05) & (rays[..., 2] < 0)
    obj = sil & np.isfinite(d) & (d > 0.05)
    if ring.sum() < 50 or obj.sum() < 10:
        return None
    s_tab = (z_t - C[2]) / rays[..., 2]
    scale = float(np.median(s_tab[ring] / d[ring]))
    z = C[2] + d[obj] * scale * rays[..., 2][obj]
    return float(np.percentile(z - z_t, 95)), scale
