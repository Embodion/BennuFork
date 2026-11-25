"""Coloured-digit alignment from the formal wrist RGB frame (kept apart from wrist.py)."""
import cv2
import numpy as np

from .wrist import finger_gap

ALIGNED_ROW = 172.7
DISC_SAT_MAX = 25
DIGIT_HUES = {"red": ((0, 12), (166, 180)), "yellow": ((18, 40),), "blue": ((95, 135),)}


def measure_digit(rgb, colour, previous=None, target_row=None):
    """Coloured digit in the wrist frame: 2-D error of its grasp pixel from the aligned finger point."""
    if rgb is None or colour not in DIGIT_HUES:
        return None
    gap = finger_gap(rgb)
    if gap is None:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    hue = np.zeros(h.shape, bool)
    for lo, hi in DIGIT_HUES[colour]:
        hue |= (h >= lo) & (h <= hi)
    mask = (hue & (s >= 120) & (v >= 60)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask, 8)
    ref = np.array([gap[0][0], ALIGNED_ROW if target_row is None else float(target_row)])
    near = np.asarray(previous, float) if previous is not None else ref
    blobs = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > rgb.shape[0] * rgb.shape[1] * 0.005]
    if previous is not None:
        blobs = [i for i in blobs if np.linalg.norm(centres[i] - near) < rgb.shape[1] * 0.25]
    if not blobs:
        return None
    k = min(blobs, key=lambda i: np.linalg.norm(centres[i] - near))
    ys, xs = np.nonzero(labels == k)
    j = int(np.argmin((xs - centres[k][0]) ** 2 + (ys - centres[k][1]) ** 2))
    grasp = np.array([float(xs[j]), float(ys[j])])
    ui, vi = int(round(centres[k][0])), int(round(centres[k][1]))
    blob = (labels == k).astype(np.uint8)
    if 0 <= vi < blob.shape[0] and 0 <= ui < blob.shape[1] and not blob[vi, ui]:
        outer, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(blob)
        cv2.drawContours(filled, outer, -1, 1, -1)
        if filled[vi, ui]:
            grasp = np.array([float(centres[k][0]), float(centres[k][1])])
    return {"centre": centres[k].copy(), "grasp_px": grasp, "finger_centre": gap[0], "gap_px": gap[1],
            "error": grasp - ref, "area": float(stats[k, cv2.CC_STAT_AREA])}


def measure_operator_split(rgb, wanted_label, previous=None, core_r=28, min_r=50.0):
    """Operator disc in the wrist frame, separating touching discs by their distance-transform cores."""
    if rgb is None:
        return None
    gap = finger_gap(rgb)
    if gap is None:
        return None
    from . import scene
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, w = rgb.shape[:2]
    gray = (hsv[:, :, 1] < DISC_SAT_MAX) & (hsv[:, :, 2] > 8) & (hsv[:, :, 2] < 200)
    white = (hsv[:, :, 1] < DISC_SAT_MAX) & (hsv[:, :, 2] > 175)
    disc = (gray | white).astype(np.uint8)
    disc[rgb.max(axis=2) < 35] = 0
    disc = cv2.morphologyEx(disc, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    dt = cv2.distanceTransform(disc, cv2.DIST_L2, 5)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((dt > core_r).astype(np.uint8), 8)
    k = int(2 * core_r + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cands = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 400:
            continue
        core = lab == i
        radius = float(dt[core].max())
        if radius < min_r:
            continue
        full = (cv2.dilate(core.astype(np.uint8), kernel) > 0) & (disc > 0)
        ys, xs = np.nonzero(full)
        if xs.min() <= 1 or xs.max() >= w - 2:
            continue
        sym = full & white
        if int(sym.sum()) < 30:
            continue
        scores, _ = scene.classify_op({"sym": sym})
        if max(scores, key=scores.get) != wanted_label or scores[wanted_label] < 0.45:
            continue
        centre = np.array([xs.mean(), ys.mean()])
        if previous is not None and np.linalg.norm(centre - previous) > w * 0.25:
            continue
        cands.append((centre, float(full.sum())))
    if not cands:
        return None
    reference = np.asarray(previous, float) if previous is not None else gap[0]
    centre, area = min(cands, key=lambda c: np.linalg.norm(c[0] - reference))
    return {"centre": centre, "finger_centre": gap[0], "gap_px": gap[1],
            "error": float(centre[0] - gap[0][0]), "area": area}


def mask_axis(mask):
    """(major-axis image angle in degrees [0, 180), minor/major variance ratio, pixel count) of a binary mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    pts = np.stack([xs, ys], 1).astype(float)
    pts -= pts.mean(0)
    w, V = np.linalg.eigh(pts.T @ pts / len(pts))
    v = V[:, 1]
    return float(np.degrees(np.arctan2(v[1], v[0])) % 180.0), float(w[0] / max(w[1], 1e-9)), int(len(xs))


def measure_head_digit(rgb, colour, near, expected_area, other_mats=(), gate_px=60.0):
    """Held/placed coloured digit near ``near`` in the formal head RGB frame.

    Blobs of the digit's hue whose area is 0.25-2x the area it had on the table; blobs centred on another
    mat of the row (the row's own digits) are excluded. Returns {"c", "area"} or None."""
    if rgb is None or colour not in DIGIT_HUES:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    hue = np.zeros(h.shape, bool)
    for lo, hi in DIGIT_HUES[colour]:
        hue |= (h >= lo) & (h <= hi)
    mask = (hue & (s >= 120) & (v >= 100) & ~((h >= 5) & (h <= 16) & (v < 190))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask, 8)
    near = np.asarray(near, float)
    others = [np.asarray(m, float) for m in other_mats]
    best = None
    for i in range(1, n):
        a = float(stats[i, cv2.CC_STAT_AREA])
        if not 0.25 * expected_area <= a <= 2.0 * expected_area:
            continue
        c = centres[i]
        d = float(np.linalg.norm(c - near))
        if d > gate_px or any(np.linalg.norm(c - m) < 8.0 for m in others):
            continue
        if best is None or d < best[0]:
            best = (d, c.copy(), a, i)
    if best is None:
        return None
    return {"c": best[1], "area": best[2], "axis": mask_axis(labels == best[3])}
