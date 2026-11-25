"""Find the straight edge (the "set square" of the instruction) in the head frame.

The instruction names a set square to push the blocks with.  In the head
frame it is the long, thin, light-coloured object standing on the table: the
policy finds it as the dominant straight line through the protruding,
low-saturation pixels that are not block-coloured.  No length, width, colour
value or position of the object is assumed; the line and its visible extent
are measured from the pixels.
"""

import cv2
import numpy as np


def candidate_mask(rgb, protrusion, block_mask=None, table_mask=None, s_max=90, v_min=110):
    """Protruding, light, unsaturated pixels that are not block-coloured.

    With ``table_mask`` the candidates are also restricted to (a dilation of)
    the tabletop region, so background structures -- the wall and window edge
    behind the table are long, light and straight too -- cannot win the line
    fit.
    """
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]).astype(np.uint8), cv2.COLOR_RGB2HSV)
    m = protrusion.astype(bool) & (hsv[..., 1] <= s_max) & (hsv[..., 2] >= v_min)
    if block_mask is not None:
        m &= ~cv2.dilate(block_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if table_mask is not None:
        m &= cv2.dilate(table_mask.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    return m


def fit_line(mask, iters=400, band=4.0, min_len=120.0, gap=22.0, seed=0):
    """RANSAC line through the mask's pixels; returns the longest well-supported segment.

    Returns dict(p0, p1, centre, direction, normal, length, n_inliers, band_px)
    in pixels, or None.
    """
    ys, xs = np.nonzero(mask)
    if xs.size < 40:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    if len(pts) > 6000:
        rng0 = np.random.default_rng(seed)
        pts = pts[rng0.choice(len(pts), 6000, replace=False)]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(int(iters)):
        i, j = rng.choice(len(pts), 2, replace=False)
        d = pts[j] - pts[i]
        n = float(np.linalg.norm(d))
        if n < 30.0:
            continue
        d /= n
        nrm = np.array([-d[1], d[0]])
        dist = np.abs((pts - pts[i]) @ nrm)
        inl = dist <= band
        seg = _longest_run((pts[inl] - pts[i]) @ d, gap)
        if seg is None:
            continue
        length = seg[1] - seg[0]
        if best is None or length > best[0]:
            best = (length, pts[i].copy(), d.copy(), seg)
    if best is None or best[0] < min_len:
        return None
    length, p, d, (t0, t1) = best
    nrm = np.array([-d[1], d[0]])
    t = (pts - p) @ d
    sel = (np.abs((pts - p) @ nrm) <= band) & (t >= t0) & (t <= t1)
    q = pts[sel]
    c = q.mean(axis=0)
    _, _, vh = np.linalg.svd(q - c)
    d = vh[0] / np.linalg.norm(vh[0])
    if d[0] < 0:
        d = -d
    nrm = np.array([-d[1], d[0]])
    t = (q - c) @ d
    width = float(np.percentile(np.abs((q - c) @ nrm), 90) * 2.0)
    return {
        "p0": c + d * float(t.min()),
        "p1": c + d * float(t.max()),
        "centre": c + d * float(0.5 * (t.min() + t.max())),
        "direction": d,
        "normal": nrm,
        "length": float(t.max() - t.min()),
        "n_inliers": int(sel.sum()),
        "band_px": width,
    }


def _longest_run(t, gap):
    if t.size == 0:
        return None
    t = np.sort(t)
    breaks = np.nonzero(np.diff(t) > gap)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(t) - 1]])
    k = int(np.argmax(t[ends] - t[starts]))
    return float(t[starts[k]]), float(t[ends[k]])


def side_of(line, px):
    """Signed pixel distance of ``px`` from the line (positive along ``normal``)."""
    return float((np.asarray(px, dtype=np.float64) - line["centre"]) @ line["normal"])
