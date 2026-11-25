"""Depth-only block localisation for stack_blocks (no semantic call, no SAM).

Input: one head RGB-D frame (depth, K, T_world_camera) plus the robot's own hand exclusion.
Output: table height and a list of block estimates (top-face centre, top z, height, yaw).
Nothing here reads simulator state; all numbers are measured from the depth image.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from agraph.vendor.perception_geometry import backproject


def table_height(points, lo=.68, hi=.84, bin_m=.002):
    z = points[:, 2]
    z = z[(z > lo) & (z < hi)]
    if len(z) < 500:
        raise ValueError(f'too few table candidate points ({len(z)})')
    hist, edges = np.histogram(z, bins=np.arange(lo, hi + bin_m, bin_m))
    mode = edges[int(np.argmax(hist))] + bin_m / 2
    near = z[np.abs(z - mode) < .004]
    return float(np.median(near))


def min_area_rect(xy, step_deg=1.0):
    """Minimum-area bounding rectangle of 2-D points: (centre_xy, (len_a, len_b), yaw_rad in [0, pi/2))."""
    best = None
    for deg in np.arange(0., 90., step_deg):
        t = np.radians(deg)
        Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        local = xy @ Rm
        lo, hi = np.quantile(local, [.03, .97], axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            centre = ((lo + hi) / 2) @ Rm.T
            best = (area, centre, hi - lo, t)
    return best[1], tuple(float(v) for v in best[2]), float(best[3])


def _describe(pts, table_z, top_band):
    top = float(np.quantile(pts[:, 2], .95))
    face = pts[pts[:, 2] > top - top_band]
    if len(face) < 12:
        face = pts
    centre, sides, yaw = min_area_rect(face[:, :2])
    return dict(center=[float(centre[0]), float(centre[1])], top_z=top, height=float(top - table_z),
                sides=list(sides), yaw=yaw, points=int(len(pts)), face_points=int(len(face)),
                centroid=pts.mean(axis=0).tolist())


def find_blocks(depth, K, T, p, exclude=None, robot_front_y=None, max_above=None):
    pts = backproject(depth, np.asarray(K, float), np.asarray(T, float), stride=int(p.get('stride', 1)))
    x0, x1, y0, y1 = p.get('workspace_xy', [-.62, .62, -.45, .16])
    pts = pts[(pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)]
    table_z = table_height(pts)
    if robot_front_y is not None:
        pts = pts[pts[:, 1] > float(robot_front_y)]
    hi_m = float(p.get('max_above_table', .075)) if max_above is None else float(max_above)
    lo, hi = table_z + float(p.get('min_above_table', .007)), table_z + hi_m
    obj = pts[(pts[:, 2] > lo) & (pts[:, 2] < hi)]
    n_raw = len(obj)
    if exclude is not None and len(obj):
        obj = exclude(obj)
    diag = dict(table_z=table_z, window_m=hi_m, robot_front_y=robot_front_y, workspace_points=int(len(pts)), raised_points=n_raw, after_hand_exclusion=int(len(obj)))
    if len(obj) < 20:
        return table_z, [], diag
    cell = float(p.get('grid_m', .004))
    ij = np.floor(obj[:, :2] / cell).astype(int)
    ij0 = ij.min(axis=0)
    ij -= ij0
    grid = np.zeros(ij.max(axis=0) + 1, dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_closing(grid, iterations=1) | grid
    labels, n = ndimage.label(grid, structure=np.ones((3, 3)))
    pt_label = labels[ij[:, 0], ij[:, 1]]
    blocks, rejected = [], []
    min_pts, min_side, max_side = int(p.get('min_points', 40)), float(p.get('min_side', .015)), float(p.get('max_side', .075))
    top_band = float(p.get('top_band', .006))
    for k in range(1, n + 1):
        cpts = obj[pt_label == k]
        if len(cpts) < min_pts:
            continue
        d = _describe(cpts, table_z, top_band)
        long_side = max(d['sides'])
        if long_side > max_side and long_side < 3.2 * max_side:
            parts = _split2(cpts)
            for part in parts:
                if len(part) >= min_pts:
                    dd = _describe(part, table_z, top_band)
                    dd['split'] = True
                    (blocks if min_side <= max(dd['sides']) <= max_side else rejected).append(dd)
            continue
        if min_side <= long_side <= max_side and d['height'] > .012:
            blocks.append(d)
        else:
            rejected.append(d)
    diag.update(clusters=int(n), rejected=[dict(center=r['center'], sides=r['sides'], height=r['height'],
                                                points=r['points']) for r in rejected])
    blocks.sort(key=lambda b: -b['points'])
    return table_z, blocks, diag


def _split2(pts, iters=20):
    xy = pts[:, :2]
    c = xy.mean(axis=0)
    _, vec = np.linalg.eigh(np.cov((xy - c).T))
    s = (xy - c) @ vec[:, -1]
    centres = np.array([np.quantile(s, .25), np.quantile(s, .75)])
    for _ in range(iters):
        lab = np.abs(s[:, None] - centres[None]).argmin(axis=1)
        new = np.array([s[lab == j].mean() if np.any(lab == j) else centres[j] for j in range(2)])
        if np.allclose(new, centres):
            break
        centres = new
    return [pts[lab == j] for j in range(2)]


def cube_penalty(b, p, window=None):
    """psrnd: how far a cluster is from 'one loose 3-4 cm cube on the table' (0 = nominal)."""
    q = p.get('cube', {})
    h, s = float(b['height']), sorted(b['sides'])
    h_lo, h_hi = q.get('h', [.024, .05])
    pen = max(0., h_lo - h) / .005 + max(0., h - h_hi) / .005
    pen += max(0., float(q.get('min_side', .019)) - s[0]) / .003
    pen += max(0., s[1] - float(q.get('max_side', .045))) / .005
    pen += max(0., s[1] / max(s[0], 1e-3) - float(q.get('max_ratio', 1.6))) / .3
    pen += max(0., float(q.get('min_points', 150)) - float(b['points'])) / 15.
    x_hi = float(q.get('x_abs', .48))
    y_lo, y_hi = q.get('y', [-.30, .03])
    x, y = abs(float(b['center'][0])), float(b['center'][1])
    pen += max(0., x - x_hi) / .01 + max(0., y_lo - y) / .01 + max(0., y - y_hi) / .01
    if window is not None and h > window - .006:
        pen += 5.
    return float(pen)


def pick_targets(blocks, p, n=3, window=None):
    """psrnd: up to n clusters most likely to be the task blocks (penalty below cube.max_penalty). All task
    blocks share one size, so among zero-penalty clusters prefer the n with the smallest height spread.
    Keeps the input (points) order."""
    from itertools import combinations
    if len(blocks) <= n:
        return list(blocks)
    pens = [cube_penalty(b, p, window) for b in blocks]
    cap = float(p.get('cube', {}).get('max_penalty', 4.))
    idx = sorted((i for i in range(len(blocks)) if pens[i] < cap), key=lambda i: (pens[i], -blocks[i]['points']))
    good = [i for i in idx if pens[i] == 0.]
    if len(good) > n:
        good = good[:8]
        best = min(combinations(good, n), key=lambda c: (max(blocks[i]['height'] for i in c) -
                                                          min(blocks[i]['height'] for i in c),
                                                          -sum(blocks[i]['points'] for i in c)))
        chosen = set(best)
    else:
        chosen = set(idx[:n])
    return [b for i, b in enumerate(blocks) if i in chosen]
