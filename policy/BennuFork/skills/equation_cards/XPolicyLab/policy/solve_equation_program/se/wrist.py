"""Operator-disc alignment from the formal wrist RGB frame, without a camera model."""
import cv2
import numpy as np

from . import scene


HELD_DISC_MIN_RATIO = 0.40


def measure_head_operator(rgb, wanted_label, near, expected_area):
    """Track the visible held disc locally without re-reading the mat row."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] >= 35)
            & (hsv[:, :, 2] <= 150)).astype(np.uint8)
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if len(contour) < 5 or not .3 * expected_area < area < 1.5 * expected_area:
            continue
        centre, axes, _ = cv2.fitEllipse(contour)
        centre = np.asarray(centre)
        if min(axes) / max(axes) < HELD_DISC_MIN_RATIO or np.linalg.norm(centre - near) > 70.:
            continue
        full = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(full, [contour], -1, 1, -1)
        symbol = (full > 0) & (hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 180)
        scores, _ = scene.classify_op({"sym": symbol})
        if max(scores, key=scores.get) != wanted_label or scores[wanted_label] < .55:
            continue
        candidates.append({"c": centre, "area": area, "confidence": scores[wanted_label]})
    return min(candidates, key=lambda c: np.linalg.norm(c["c"] - near)) if candidates else None


SIDE_FINGER_FALLBACK = True
SIDE_FINGER_MAX_DY = 30.0


def finger_gap(rgb):
    """Find the two dark fingers connected to the bottom edge of the image (or, as a fallback, its outer side)."""
    h, w = rgb.shape[:2]
    black = rgb.max(axis=2) < 35
    black[:int(0.4 * h)] = False
    tips = []
    side_used = False
    for half, (x0, x1) in enumerate(((0, w // 2), (w // 2, w))):
        part = black[:, x0:x1].astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(part, 8)
        big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > h * w * 0.015]
        candidates = [i for i in big if np.any(labels[-1] == i)]
        if not candidates and SIDE_FINGER_FALLBACK:
            col = 0 if half == 0 else part.shape[1] - 1
            candidates = [i for i in big if np.any(labels[:, col] == i)]
            side_used = bool(candidates)
        if not candidates:
            return None
        k = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        ys, xs = np.nonzero(labels == k)
        top = ys <= np.quantile(ys, 0.025)
        tips.append(np.array([float(np.mean(xs[top])) + x0, float(np.mean(ys[top]))]))
    if tips[1][0] - tips[0][0] < w * 0.12:
        return None
    if side_used and abs(tips[1][1] - tips[0][1]) > SIDE_FINGER_MAX_DY:
        return None
    return np.mean(tips, axis=0), float(tips[1][0] - tips[0][0])


def measure_operator(rgb, wanted_label, previous=None):
    """Semantic disc centre and lateral error relative to the visible finger gap."""
    if rgb is None:
        return None
    gap = finger_gap(rgb)
    if gap is None:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, w = rgb.shape[:2]
    gray = ((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 8) & (hsv[:, :, 2] < 200)).astype(np.uint8)
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    white = (hsv[:, :, 1] < 70) & (hsv[:, :, 2] > 175)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not h * w * 0.004 < area < h * w * 0.18 or len(contour) < 5:
            continue
        (_, _), axes, _ = cv2.fitEllipse(contour)
        if min(axes) / max(axes) < 0.65:
            continue
        full = np.zeros((h, w), np.uint8)
        cv2.drawContours(full, [contour], -1, 1, -1)
        sym = (full > 0) & white
        if int(sym.sum()) < 30:
            continue
        scores, _ = scene.classify_op({"sym": sym})
        if max(scores, key=scores.get) != wanted_label or scores[wanted_label] < 0.45:
            continue
        moments = cv2.moments(contour)
        centre = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
        if previous is not None and np.linalg.norm(centre - previous) > w * 0.25:
            continue
        candidates.append((scores[wanted_label], centre, area))
    if not candidates:
        return None
    reference = np.asarray(previous) if previous is not None else gap[0]
    _, centre, area = min(candidates, key=lambda v: np.linalg.norm(v[1] - reference))
    return {"centre": centre, "finger_centre": gap[0], "gap_px": gap[1],
            "error": float(centre[0] - gap[0][0]), "area": float(area)}
