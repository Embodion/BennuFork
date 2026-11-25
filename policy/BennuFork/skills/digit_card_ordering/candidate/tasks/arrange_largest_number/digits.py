from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from agraph.vendor.perception_geometry import backproject

_TEMPLATES = None


REAL = False


def _templates():
    global _TEMPLATES
    if _TEMPLATES is None or _TEMPLATES[0] != REAL:
        names = ['digit_templates.npz']
        t = []
        for nm in names:
            z = np.load(Path(__file__).with_name(nm))
            t += [(int(k.split('_d')[1]), k, z[k]) for k in z.files]
        _TEMPLATES = (REAL, t)
    return _TEMPLATES[1]


def table_height(z, lo=.68, hi=.84, bin_m=.002):
    z = z[(z > lo) & (z < hi)]
    if len(z) < 500:
        raise ValueError(f'too few table candidate points ({len(z)})')
    hist, edges = np.histogram(z, bins=np.arange(lo, hi + bin_m, bin_m))
    mode = edges[int(np.argmax(hist))] + bin_m / 2
    return float(np.median(z[np.abs(z - mode) < .004]))


def min_area_rect(xy, step_deg=1.0):
    best = None
    for deg in np.arange(0., 90., step_deg):
        t = np.radians(deg)
        Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        local = xy @ Rm
        lo, hi = np.quantile(local, [.03, .97], axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, ((lo + hi) / 2) @ Rm.T, hi - lo, t)
    return best[1], tuple(float(v) for v in best[2]), float(best[3])


def upright_yaw(sides, t):
    """Digit yaw (rotation of its x axis from world x) from a min-area rectangle (axes t, t+90 deg with lengths sides)."""
    a, b = sides
    cands = []
    for k in range(-2, 3):
        yaw = t + k * np.pi / 2
        if -np.pi / 2 <= yaw <= np.pi / 2:
            w = a if k % 2 == 0 else b
            h = b if k % 2 == 0 else a
            cands.append((abs(yaw) > np.pi / 4 + 1e-6, (w > h * 1.15), abs(yaw), yaw, w, h))
    elongated = max(a, b) > 1.3 * min(a, b)
    cands.sort(key=lambda c: ((c[1], c[0]) if elongated else (c[0], c[1]), c[2]))
    return float(cands[0][3]), float(cands[0][4]), float(cands[0][5])


def world_grid(frame):
    d = np.asarray(frame['depth'], float)
    H, W = d.shape
    P = backproject(d, np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float))
    good = np.isfinite(d) & (d > .015) & (d < 20)
    G = np.full((H, W, 3), np.nan)
    G[good] = P
    return G


def find_digits(frame, p, exclude=None):
    """Return (table_z, digits, diag). Digit = connected region 1-3.5 cm above the table inside the workspace."""
    G = world_grid(frame)
    x0, x1, y0, y1 = p['workspace_xy']
    ws = np.isfinite(G[..., 0]) & (G[..., 0] > x0) & (G[..., 0] < x1) & (G[..., 1] > y0) & (G[..., 1] < y1)
    table_z = table_height(G[..., 2][ws])
    h = G[..., 2] - table_z
    m = ws & (h > float(p['min_above_table'])) & (h < float(p['max_above_table']))
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    rgb = np.asarray(frame['rgb'])
    out, rejected = [], []
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < int(p['min_pixels']):
            continue
        pts = G[sel]
        if exclude is not None:
            pts = exclude(pts)
            if len(pts) < int(p['min_pixels']):
                rejected.append(dict(reason='hand', px=int(sel.sum())))
                continue
        top = float(np.quantile(pts[:, 2], .9))
        centre, sides, t = min_area_rect(pts[:, :2])
        yaw, w, hh = upright_yaw(sides, t)
        row = dict(center=[float(centre[0]), float(centre[1])], top_z=top, height=top - table_z, sides=list(sides),
                   yaw=yaw, w=w, h=hh, px=int(sel.sum()), color=np.median(rgb[sel], axis=0).tolist(),
                   bbox=[int(v) for v in (np.nonzero(sel)[1].min(), np.nonzero(sel)[0].min(),
                                          np.nonzero(sel)[1].max(), np.nonzero(sel)[0].max())])
        big = max(sides)
        if big < float(p['min_side']) or big > float(p['max_side']) or row['height'] < float(p['min_height']):
            row['reason'] = 'size'
            rejected.append(row)
            continue
        out.append(row)
    occ = ws & (h > .004) & (h < .4)
    return table_z, out, dict(components=int(n), rejected=rejected,
                              occ_xy=np.column_stack([G[occ][::3, :2], h[occ][::3]]))


def find_mats(frame, sam3, p, table_z):
    """Round pads: SAM3 masks (phrase list in params) -> centres from the model-depth cloud (median xy)."""
    dets = sam3.detect(frame['rgb'], list(p['mat_phrases']), keep=12, min_score=float(p['mat_min_score']))
    G = world_grid(frame)
    mats = []
    for d in dets:
        pts = G[d['mask']]
        pts = pts[np.isfinite(pts[:, 0])]
        if len(pts) < 50:
            continue
        pts = pts[np.abs(pts[:, 2] - table_z) < .02]
        if len(pts) < 50:
            continue
        lo, hi = np.quantile(pts[:, :2], [.03, .97], axis=0)
        diam = float(np.mean(hi - lo))
        if not (float(p['mat_min_diam']) < diam < float(p['mat_max_diam'])):
            continue
        mats.append(dict(center=((lo + hi) / 2).tolist(), diam=diam, score=float(d['score']),
                         top_z=float(np.quantile(pts[:, 2], .8))))
    return pad_row(mats, p)


def pad_row(mats, p):
    """The pads lie in one row (same y, same size, even spacing): keep the largest such group, sorted by x."""
    best = []
    for m in mats:
        grp = [o for o in mats if abs(o['center'][1] - m['center'][1]) < float(p['row_dy'])
               and abs(o['diam'] - m['diam']) < float(p['row_ddiam'])]
        grp.sort(key=lambda o: o['center'][0])
        runs, cur = [], [grp[0]]
        for a, b in zip(grp, grp[1:]):
            gap = b['center'][0] - a['center'][0]
            if float(p['row_gap'][0]) <= gap <= float(p['row_gap'][1]):
                cur.append(b)
            elif gap < float(p['row_gap'][0]):
                continue
            else:
                runs.append(cur)
                cur = [b]
        runs.append(cur)
        run = max(runs, key=len)
        if len(run) > len(best) or (len(run) == len(best) and
                                    sum(o['score'] for o in run) > sum(o['score'] for o in best)):
            best = run
    return best


def top_view(frame, center_xy, plane_z, half=.045, res=.0005):
    """Rectified top-down RGB of the square [centre +- half] on the plane z = plane_z. Image rows go from +y
    (top) to -y (bottom), columns from -x to +x, so an upright digit (y up) reads normally."""
    n = int(round(2 * half / res))
    xs = center_xy[0] - half + (np.arange(n) + .5) * res
    ys = center_xy[1] + half - (np.arange(n) + .5) * res
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, plane_z)], 1)
    K, T = np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
    cam = (P - T[:3, 3]) @ T[:3, :3] * np.array([1., -1., -1.])
    uv = cam @ K.T
    u = (uv[:, 0] / uv[:, 2]).reshape(n, n).astype(np.float32)
    v = (uv[:, 1] / uv[:, 2]).reshape(n, n).astype(np.float32)
    rgb = np.asarray(frame['rgb'])
    img = cv2.remap(rgb, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    H, W = rgb.shape[:2]
    valid = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1) & (cam[:, 2].reshape(n, n) > .02)
    return img, valid


SEG_MODE = 'otsu'


def segment(img, valid, color, mode=None):
    """Digit pixels in a top view: Lab distance to the head-view digit colour (chroma weighted 2x over
    lightness), Otsu threshold; keep the component nearest the centre. mode 'bg': pixels nearer the digit colour
    than the window-border (table) colour, on a blurred image (speckled random tables); 'auto': 'bg' when the
    Otsu mask is missing or fills most of the window."""
    mode = mode or SEG_MODE
    if mode == 'auto':
        m = segment(img, valid, color, 'otsu')
        if m is not None and m.mean() < .65:
            return m
        return segment(img, valid, color, 'bg')
    if valid.sum() < 100:
        return None
    w = np.array([0. if mode == 'chroma' else .25, 1., 1.], np.float32)
    ref = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    if mode == 'bg':
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 2), cv2.COLOR_RGB2LAB).astype(np.float32)
        dist = np.sqrt(((lab - ref) ** 2 * w).sum(-1))
        k = 8
        rim = np.zeros(valid.shape, bool)
        rim[:k], rim[-k:], rim[:, :k], rim[:, -k:] = True, True, True, True
        rim &= valid
        if rim.sum() < 50:
            return None
        bg = np.median(lab[rim], 0)
        db = np.sqrt(((lab - bg) ** 2 * w).sum(-1))
        m = valid & (dist < db) & (dist < 60.)
    else:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        dist = np.sqrt(((lab - ref) ** 2 * w).sum(-1))
        dv = np.clip(dist, 0, 255).astype(np.uint8)
        thr, _ = cv2.threshold(dv[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = valid & (dist < max(8. if mode == 'chroma' else 12., min(float(thr), 60.)))
        if mode == 'chroma' and m.mean() > .65:
            return None
    m = ndimage.binary_opening(m, iterations=1)
    lab_, n = ndimage.label(m)
    if n == 0:
        return None
    c = np.array(m.shape) / 2
    best, bd = None, 1e9
    sizes = ndimage.sum(m, lab_, range(1, n + 1))
    for i in range(1, n + 1):
        if sizes[i - 1] < 100:
            continue
        ys, xs = np.nonzero(lab_ == i)
        d = np.min(np.hypot(ys - c[0], xs - c[1]))
        if d < bd:
            best, bd = i, d
    if best is None:
        return None
    return lab_ == best


def _norm(mask, size=(32, 48)):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None, 1.
    a = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA) > 0, a.shape[1] / a.shape[0]


def _holes(mask):
    lab, n = ndimage.label(~mask)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return sum(1 for i in range(1, n + 1) if i not in border and (lab == i).sum() > 12)


def bays(n):
    """Side-bay profile of a normalised upright mask: for 4 height bands, how deep the background reaches in
    from the left and from the right (fraction of the width). Separates digits by where they open (3 vs 5)."""
    H, W = n.shape
    f = []
    for a, b in ((.1, .3), (.3, .5), (.5, .7), (.7, .9)):
        rows = n[int(a * H):int(b * H)]
        left, right = [], []
        for r in rows:
            xs = np.nonzero(r)[0]
            left.append(xs[0] / W if len(xs) else .5)
            right.append((W - 1 - xs[-1]) / W if len(xs) else .5)
        f += [float(np.mean(left)), float(np.mean(right))]
    return np.array(f)


TIE35 = False


def bay_side(mask, yaw):
    n, _ = _norm(upright(mask, yaw))
    if n is None:
        return 0.
    H, W = n.shape
    rows = [r for r in n[int(.3 * H):int(.5 * H)] if r.any()]
    if not rows:
        return 0.
    return float(np.mean([np.nonzero(r)[0][0] / W - (W - 1 - np.nonzero(r)[0][-1]) / W for r in rows]))


def classify(mask, yaw0=0., span_deg=50, step_deg=3, res=.0005, bay_weight=3., only=None):
    """Best (digit, yaw) for a top-view silhouette. yaw = rotation of the digit x axis from world x."""
    tmpl = []
    for d, k, t in _templates():
        if only is not None and d != only:
            continue
        tn, ta = _norm(t)
        tmpl.append((d, k, tn, ta, bays(tn)))
    best = {}
    pad = np.pad(mask.astype(np.uint8), 40)
    c = (pad.shape[1] / 2, pad.shape[0] / 2)
    for deg in np.arange(-span_deg, span_deg + 1e-6, step_deg):
        M = cv2.getRotationMatrix2D(c, -deg, 1.)
        r = cv2.warpAffine(pad, M, (pad.shape[1], pad.shape[0]), flags=cv2.INTER_NEAREST) > 0
        rn, ra = _norm(r)
        if rn is None:
            continue
        rb = bays(rn)
        for d, k, tn, ta, tb in tmpl:
            iou = float((rn & tn).sum() / max(1, (rn | tn).sum()))
            biou = float((~rn & ~tn).sum() / max(1, (~rn | ~tn).sum()))
            s = .5 * (iou + biou) - .5 * abs(np.log(ra / ta)) - bay_weight * float(np.abs(rb - tb).mean())
            if s > best.get(d, (-9,))[0]:
                best[d] = (s, float(np.radians(deg)), k)
    top2 = {d for d, _ in sorted(best.items(), key=lambda kv: -kv[1][0])[:2]}
    if TIE35 and top2 == {3, 5} and abs(best[3][0] - best[5][0]) < .06:
        lead = 3 if best[3][0] >= best[5][0] else 5
        f = bay_side(mask, best[lead][1])
        best[3] = (best[3][0] + .5 * f,) + best[3][1:]
        best[5] = (best[5][0] - .5 * f,) + best[5][1:]
    order = sorted(best.items(), key=lambda kv: -kv[1][0])
    d0, (s0, yaw, key) = order[0]
    return dict(digit=int(d0), yaw=yaw, score=s0, margin=s0 - order[1][1][0] if len(order) > 1 else 1.,
                holes=_holes(mask), area_m2=float(mask.sum() * res * res),
                table={int(d): round(v[0], 3) for d, v in order})


def color_group(digits, n, max_dist=40.):
    """The digits of one episode share a colour: keep the n candidates (n = pads seen) forming the largest
    group of mutually similar Lab colour; others (clutter) dropped. Returns (kept, dropped)."""
    if len(digits) <= n:
        return list(digits), []
    lab = cv2.cvtColor(np.uint8([[d['color'] for d in digits]]), cv2.COLOR_RGB2LAB).astype(float)[0]
    D = np.linalg.norm(lab[:, None] - lab[None], axis=2)
    best = None
    for i in range(len(digits)):
        idx = [j for j in np.argsort(D[i]) if D[i, j] < max_dist]
        key = (min(len(idx), n), -float(np.mean(D[i, idx[:n]])))
        if best is None or key > best[0]:
            best = (key, idx[:n])
    keep = set(best[1])
    return [d for j, d in enumerate(digits) if j in keep], [d for j, d in enumerate(digits) if j not in keep]


def upright(mask, yaw):
    """Mask rotated so the digit is upright (rows: +y at top), cropped to its bbox."""
    pad = np.pad(mask.astype(np.uint8), 40)
    c = (pad.shape[1] / 2, pad.shape[0] / 2)
    M = cv2.getRotationMatrix2D(c, -float(np.degrees(yaw)), 1.)
    r = cv2.warpAffine(pad, M, (pad.shape[1], pad.shape[0]), flags=cv2.INTER_NEAREST) > 0
    ys, xs = np.nonzero(r)
    return r[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def grasp_bands(up, res, finger_w=.016, flat_tol=.002, max_open=.075, w_perp=10., w_span=.3, x_bonus=.03,
                max_perp=None):
    """Antipodal grasp bands on an upright digit mask."""
    out = []
    H, W = up.shape
    ys, xs = np.nonzero(up)
    cen = ((xs.mean() + .5 - W / 2) * res, -(ys.mean() + .5 - H / 2) * res)
    fw = max(3, int(round(finger_w / res)))
    tol = flat_tol / res
    for axis, m in (('x', up), ('y', up.T)):
        n, L = m.shape
        first = np.where(m.any(1), m.argmax(1), np.nan)
        last = np.where(m.any(1), L - 1 - m[:, ::-1].argmax(1), np.nan)
        for s0 in range(0, n - fw + 1, 2):
            f, l = first[s0:s0 + fw], last[s0:s0 + fw]
            if np.isnan(f).mean() > .2:
                continue
            lo, hi = np.nanmin(f), np.nanmax(l)
            span = (hi - lo + 1) * res
            if span > max_open:
                continue
            fl = float(np.nanmean(f <= lo + tol))
            fr = float(np.nanmean(l >= hi - tol))
            mid_s = (s0 + fw / 2) - n / 2
            mid_l = (lo + hi + 1) / 2 - L / 2
            if axis == 'x':
                off = (mid_l * res, -mid_s * res)
            else:
                off = (mid_s * res, -mid_l * res)
            perp = abs(off[1] - cen[1]) if axis == 'x' else abs(off[0] - cen[0])
            if max_perp is not None and perp > max_perp:
                continue
            score = min(fl, fr) - w_perp * perp - w_span * span + (x_bonus if axis == 'x' else 0.)
            out.append((float(score), axis, [float(off[0]), float(off[1])], float(span)))
    out.sort(key=lambda r: -r[0])
    return out


def grasp_bands_angle(up, res, angles_deg, finger_w=.016, flat_tol=.002, max_open=.075, w_perp=10., w_span=.3,
                      max_perp=None, **_):
    """Bands for closing axes at angles (deg, from the digit x axis) on an upright mask, e.g."""
    H, W = up.shape
    ys, xs = np.nonzero(up)
    X, Y = (xs + .5 - W / 2) * res, -(ys + .5 - H / 2) * res
    cx, cy = X.mean(), Y.mean()
    fw = max(3, int(round(finger_w / res)))
    tol = flat_tol / res
    out = []
    for deg in angles_deg:
        t = np.radians(float(deg))
        ct, st = np.cos(t), np.sin(t)
        pu, pv = X * ct + Y * st, -X * st + Y * ct
        u0, v1 = pu.min(), pv.max()
        cols = np.floor((pu - u0) / res).astype(int)
        rows = np.floor((v1 - pv) / res).astype(int)
        m = np.zeros((rows.max() + 1, cols.max() + 1), bool)
        m[rows, cols] = True
        m = ndimage.binary_closing(m, iterations=1)
        n, L = m.shape
        first = np.where(m.any(1), m.argmax(1), np.nan)
        last = np.where(m.any(1), L - 1 - m[:, ::-1].argmax(1), np.nan)
        cen_v = cx * -st + cy * ct
        for s0 in range(0, n - fw + 1, 2):
            f, l = first[s0:s0 + fw], last[s0:s0 + fw]
            if np.isnan(f).mean() > .2:
                continue
            lo, hi = np.nanmin(f), np.nanmax(l)
            span = (hi - lo + 1) * res
            if span > max_open:
                continue
            fl = float(np.nanmean(f <= lo + tol))
            fr = float(np.nanmean(l >= hi - tol))
            mu = u0 + (lo + hi + 1) / 2 * res
            mv = v1 - (s0 + fw / 2) * res
            perp = abs(mv - cen_v)
            if max_perp is not None and perp > max_perp:
                continue
            off = (mu * ct - mv * st, mu * st + mv * ct)
            score = min(fl, fr) - w_perp * perp - w_span * span
            out.append((float(score), 'a', [float(off[0]), float(off[1])], float(span), float(t)))
    out.sort(key=lambda r: -r[0])
    return out
