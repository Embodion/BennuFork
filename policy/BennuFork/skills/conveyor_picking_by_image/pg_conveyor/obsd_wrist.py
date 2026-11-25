import cv2
import numpy as np
from .obsd_perception import backproject


def wrist_object(depth, cam, belt_z, pred_xy, r=0.08, min_h=0.008, near_cut=0.10, cell=0.01, min_pts=60, belt_ref=False):
    """-> dict(xy, top_z, n, ext, belt_off) of the above-belt blob nearest pred_xy in the wrist depth, or None."""
    d = np.asarray(depth, float).copy()
    d[d < near_cut] = np.nan
    P = backproject(cam, d, None, stride=2)
    if len(P) == 0: return None
    pred = np.asarray(pred_xy, float)[:2]
    off = 0.
    if belt_ref:
        dz = P[:, 2] - belt_z; band = dz[np.abs(dz) < 0.03]
        if len(band) >= 200: off = float(np.clip(np.percentile(band, 30), -0.012, 0.012))
        belt_z = belt_z + off
    sel = (P[:, 2] > belt_z + min_h) & (P[:, 2] < belt_z + 0.25) & (np.hypot(P[:, 0] - pred[0], P[:, 1] - pred[1]) < r)
    P = P[sel]
    if len(P) < min_pts: return None
    n = int(np.ceil(2 * r / cell)) + 1; org = pred - r
    ij = np.clip(np.floor((P[:, :2] - org) / cell).astype(int), 0, n - 1)
    occ = np.zeros((n, n), np.int32); np.add.at(occ, (ij[:, 0], ij[:, 1]), 1)
    k, lbl = cv2.connectedComponents((occ >= 3).astype(np.uint8), connectivity=8)
    best = None
    for c in range(1, k):
        m = lbl[ij[:, 0], ij[:, 1]] == c
        if m.sum() < min_pts: continue
        Q = P[m]; xy = np.median(Q[:, :2], 0); dist = float(np.hypot(*(xy - pred)))
        if best is None or dist < best[0]: best = (dist, Q)
    if best is None: return None
    Q = best[1]; lo, hi = np.percentile(Q[:, :2], 3, 0), np.percentile(Q[:, :2], 97, 0)
    return dict(xy=0.5 * (lo + hi), med_xy=np.median(Q[:, :2], 0), top_z=float(np.percentile(Q[:, 2], 97)), n=int(len(Q)), ext=(hi - lo), points=Q, belt_off=off)
