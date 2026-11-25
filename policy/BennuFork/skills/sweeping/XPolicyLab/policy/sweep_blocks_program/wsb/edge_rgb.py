"""Resolve near-wall ft7 targets against two registered head RGB observations."""
import cv2
import numpy as np


def project_xy(xy, height, matrix, translation, plane):
    z = np.dot(xy, plane[:2]) + plane[2] + height
    ray = np.linalg.solve(matrix, np.r_[xy, z] - translation)
    if not np.isfinite(ray).all() or ray[2] <= 0:
        return None
    return ray[:2] / ray[2] - .5


class EdgeView:
    def __init__(self, rgb, pan_uv):
        self.contour = None
        if rgb is None or pan_uv is None:
            return
        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        pan = ((h >= 16) & (h <= 38) & (s >= 22) & (s < 170) & (v >= 160))
        contours, _ = cv2.findContours(pan.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        nearby = [c for c in contours if cv2.contourArea(c) > 500
                  and cv2.pointPolygonTest(c, tuple(map(float, pan_uv)), True) >= -6]
        if len(nearby) != 1:
            return
        self.contour = nearby[0]
        self.rect = cv2.boundingRect(self.contour)
        self.hue = h
        colored = (s > 110) & (v > 115) & (((h >= 35) & (h <= 110)) | ((h >= 130) & (h <= 175)))
        _, self.labels, self.stats, self.centers = cv2.connectedComponentsWithStats(colored.astype("uint8"))

    def observe(self, uv):
        if self.contour is None or uv is None:
            return None
        matches = [i for i in range(1, len(self.stats)) if 30 <= self.stats[i, -1] <= 450
                   and np.linalg.norm(self.centers[i] - uv) < 10]
        if len(matches) != 1:
            return None
        i = matches[0]
        ys, xs = np.nonzero(self.labels == i)
        distances = [cv2.pointPolygonTest(self.contour, (float(x), float(y)), True) for x, y in zip(xs, ys)]
        return dict(center=self.centers[i].round(2).tolist(), hue=round(float(np.median(self.hue[ys, xs])), 1),
                    outside=round(float(np.mean(np.asarray(distances) < 0)), 3), median=round(float(np.median(distances)), 2))


def review_block(block, views, uv):
    if block.get("ext") is None:
        return dict(confirmed=False, reason="wall_unmeasured")
    states = [v.observe(uv) for v in views]
    if len(states) != 2 or not all(states):
        return dict(confirmed=False, reason="missing_or_ambiguous", frames=states)
    a, b = states
    stable = (max(abs(x-y) for x, y in zip(views[0].rect, views[1].rect)) <= 3
              and abs(a["hue"]-b["hue"]) <= 8 and np.linalg.norm(np.subtract(a["center"], b["center"])) <= 3)
    outside = all(f["outside"] >= .95 and f["median"] <= -3 for f in states)
    confirmed = bool(stable and outside)
    return dict(confirmed=confirmed, reason="outside_two_frames" if confirmed else "unstable_or_inside", frames=states)
