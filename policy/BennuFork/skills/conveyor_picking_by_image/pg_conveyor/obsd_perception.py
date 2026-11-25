import math
import cv2
import numpy as np
from . import camera_geometry as CG

BOARD_SEARCH = (250, 230, 390, 420)
MIN_PTS = 40
BOARD_BG_SEG = True


def head_camera(obs):
    v = obs['vision'].get('cam_head', {})
    K = v.get('intrinsic_matrix'); E = v.get('extrinsic_matrix')
    if K is not None and E is not None:
        K = np.asarray(K, float).reshape(3, 3); E = np.asarray(E, float).reshape(4, 4)
        c2w = E if abs(np.linalg.det(E[:3, :3]) - 1) < 1e-3 and E[3, 3] == 1 and np.allclose(E[3, :3], 0) else np.linalg.inv(E)
        return dict(K=K, camera_to_world=c2w)
    return CG.nominal_cameras(obs['state'])['cam_head']


def backproject(cam, depth, mask=None, stride=1):
    H, W = depth.shape; ys, xs = np.mgrid[0:H:stride, 0:W:stride]
    sel = np.ones_like(xs, bool) if mask is None else mask[::stride, ::stride]
    z = depth[::stride, ::stride][sel].astype(float); ok = np.isfinite(z) & (z > 0.05) & (z < 5.)
    u = xs[sel][ok].astype(float); v = ys[sel][ok].astype(float); z = z[ok]
    K = cam['K']; x = (u - K[0, 2]) / K[0, 0] * z; y = (v - K[1, 2]) / K[1, 1] * z
    return (np.c_[x, y, z, np.ones_like(z)] @ cam['camera_to_world'].T)[:, :3]


def erode(mask, r=2):
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    m = cv2.erode(mask.astype(np.uint8), k).astype(bool)
    return m if m.sum() >= MIN_PTS else mask


def clean(pts, k=3.0):
    if len(pts) < 30: return pts
    med = np.median(pts, 0); mad = np.median(np.abs(pts - med), 0) * 1.4826 + 1e-4
    return pts[np.all(np.abs(pts - med) <= k * mad + 0.01, 1)]


def belt_plane_z(cam, depth, rgb):
    """Belt surface height from the dark, low-saturation pixels of the upper half of the head image."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    m = np.zeros(depth.shape, bool); m[60:240, :] = True
    m &= lab[..., 0] < 90
    pts = backproject(cam, depth, m, stride=4)
    if len(pts) < 50: return None
    z = pts[:, 2]; z = z[(z > 0.5) & (z < 1.0)]
    return float(np.median(z)) if len(z) >= 50 else None


def board_box(rgb):
    """The photo board: the brightest near-white rectangle in the lower-middle search region (the photo sits on a wooden
    frame). Returns (u0, v0, u1, v1) of the white photo area, or None."""
    u0, v0, u1, v1 = BOARD_SEARCH; roi = rgb[v0:v1, u0:u1]
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).astype(float)
    white = (lab[..., 0] > 200) & (np.abs(lab[..., 1] - 128) < 10) & (np.abs(lab[..., 2] - 128) < 12)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
    if n <= 1: return None
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 400 or not (1.2 < h / max(1, w) < 2.2) or a < 0.55 * w * h: continue
        if best is None or a > best[4]: best = (x, y, w, h, a)
    if best is None: return None
    x, y, w, h, a = best
    return (u0 + x, v0 + y, u0 + x + w, v0 + y + h)


def board_signature(rgb):
    """Appearance of the object pictured on the board: colour histogram (Lab a/b, 2D) and Lab mean of its non-white pixels,
    plus the aspect of their bounding box."""
    box = board_box(rgb)
    if box is None: return None
    u0, v0, u1, v1 = box; pad = 2
    roi = rgb[v0 + pad:v1 - pad, u0 + pad:u1 - pad]
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB)
    if BOARD_BG_SEG:
        lf = lab.astype(float)
        border = np.r_[lf[:2].reshape(-1, 3), lf[-2:].reshape(-1, 3), lf[:, :2].reshape(-1, 3), lf[:, -2:].reshape(-1, 3)]
        d = np.linalg.norm(lf - np.median(border, 0), axis=2)
        obj = cv2.morphologyEx((d > 6).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        obj = np.zeros_like(obj); cv2.drawContours(obj, [c for c in cs if cv2.contourArea(c) >= 15], -1, 1, -1); obj = obj.astype(bool)
    else:
        obj = ~((lab[..., 0] > 200) & (np.abs(lab[..., 1].astype(int) - 128) < 10) & (np.abs(lab[..., 2].astype(int) - 128) < 12))
        obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    if obj.sum() < 30: return None
    ys, xs = np.nonzero(obj)
    full = np.zeros(rgb.shape[:2], bool); full[v0 + pad:v1 - pad, u0 + pad:u1 - pad] = obj
    return dict(box=box, hist=_hist(lab, obj), lab=lab[obj].mean(0).astype(float), aspect=float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)),
                n=int(obj.sum()), app=appearance(rgb, full))


def appearance(rgb, mask):
    """Appearance descriptor of a masked region (works for the board photo and for belt objects alike): 3D Lab histogram,
    bounding-box aspect, share of dark pixels (prints, labels, caps), share of strongly chromatic pixels and their mean hue.
    On 21 o1/o2 frames the board picked the true target 19x with this descriptor vs 14x with an a/b histogram only."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20: return None
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)); m = mask[sl]
    lab = cv2.cvtColor(np.ascontiguousarray(rgb[sl]), cv2.COLOR_RGB2LAB)
    h3 = cv2.calcHist([lab], [0, 1, 2], m.astype(np.uint8), [6, 8, 8], [0, 256, 0, 256, 0, 256]).flatten(); h3 /= max(1e-9, h3.sum())
    L = lab[..., 0][m].astype(float); a = lab[..., 1][m].astype(float) - 128; b = lab[..., 2][m].astype(float) - 128; ch = np.hypot(a, b)
    strong = ch > 18
    hue = float(np.degrees(np.arctan2(b[strong].mean(), a[strong].mean()))) if strong.sum() > 5 else None
    return dict(hist3=h3.astype(np.float32), aspect=float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)),
                dark=float(np.mean(L < 80)), chrom=float(np.mean(strong)), hue=hue, abh=ab_hist(a, b))


MATCH_W = dict(hist=1., aspect=1., dark=1., chrom=1., hue=1.)


def appearance_distance(f, g, w=None):
    w = w or MATCH_W
    d = w['hist'] * cv2.compareHist(f['hist3'], g['hist3'], cv2.HISTCMP_BHATTACHARYYA) + w['aspect'] * 0.5 * abs(math.log(f['aspect'] / g['aspect']))
    d += w['dark'] * abs(f['dark'] - g['dark']) + w['chrom'] * abs(f['chrom'] - g['chrom'])
    if f['hue'] is not None and g['hue'] is not None: d += w['hue'] * min(abs(f['hue'] - g['hue']), 360 - abs(f['hue'] - g['hue'])) / 180.
    elif (f['hue'] is None) != (g['hue'] is None): d += w['hue'] * 0.5
    return float(d)


def _hist(lab, mask, bins=12):
    h = cv2.calcHist([lab], [1, 2], mask.astype(np.uint8), [bins, bins], [0, 256, 0, 256]).astype(np.float32)
    s = h.sum(); return h / s if s > 0 else h


def belt_objects(rgb, depth, cam, masks, belt_z, board=None):
    """Belt objects from SAM auto masks: points above the belt plane, inside the lane, not robot/board/basket.
    Each object: centre (x, y), top_z, height, footprint, n points, colour (Lab mean + a/b histogram), mask and bbox."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB); out = []
    bx = board['box'] if board else None
    for m in masks:
        mk = m['mask'] if isinstance(m, dict) else m
        area = int(mk.sum())
        if area < 80 or area > 12000: continue
        ys, xs = np.nonzero(mk)
        if bx and xs.min() >= bx[0] - 6 and xs.max() <= bx[2] + 6 and ys.min() >= bx[1] - 6 and ys.max() <= bx[3] + 6: continue
        c = lab[mk].mean(0).astype(float)
        if c[0] < 60: continue
        if c[1] < 124 and c[2] < 122 and c[0] > 170: continue
        pts = clean(backproject(cam, depth, erode(mk), stride=1))
        if len(pts) < MIN_PTS: continue
        above = pts[pts[:, 2] > belt_z + 0.004]
        if len(above) < MIN_PTS: continue
        top = float(np.percentile(above[:, 2], 97)); h = top - belt_z
        if h < 0.008 or h > 0.25: continue
        xy = above[:, :2]; cxy = np.median(xy, 0)
        if not (-1.2 < cxy[0] < 0.6 and -0.12 < cxy[1] < 0.24): continue
        mxy = 0.5 * (np.percentile(xy, 5, 0) + np.percentile(xy, 95, 0))
        out.append(dict(xy=cxy, mxy=mxy, top_z=top, height=h, n=len(above), points=above, lab=c, hist=_hist(lab, mk), mask=mk, app=appearance(rgb, mk),
                        bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                        aspect=float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))))
    return _dedup(out)


def _dedup(objs, d=0.03):
    objs = sorted(objs, key=lambda o: -o['n']); keep = []
    for o in objs:
        if all(np.linalg.norm(o['xy'] - k['xy']) > d for k in keep): keep.append(o)
    return keep


def match_score(obj, board, w=None):
    """Appearance distance of a belt object to the board photo (lower = more alike)."""
    if obj.get('app') is None or board.get('app') is None: return 9.
    return appearance_distance(obj['app'], board['app'], w)


def basket_points(rgb, depth, cam, belt_z=None):
    """Pale-blue basket pixels -> world points. Largest blob only (blue belt-frame edges also pass the colour gate), and
    points within 1 cm of the belt plane dropped: the basket is an open mesh, so many of its pixels see the belt through it
    (o1: without this the measured handle top was 0.84 instead of 0.97)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(int)
    m = (lab[..., 0] >= 170) & (lab[..., 1] <= 127) & (lab[..., 2] <= 124)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1: return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 300: return None
    pts = backproject(cam, depth, lbl == i, stride=2)
    if belt_z is not None: pts = pts[pts[:, 2] > belt_z + 0.01]
    return pts if len(pts) >= 200 else None


def basket_geometry(pts, belt_z):
    """Basket centre, floor, rim and handle bar from its observed points. The handle is the highest structure; the rim is
    the wall top (a high percentile of the non-handle points)."""
    if pts is None or len(pts) < 200: return None
    z = pts[:, 2]; top = float(np.percentile(z, 99.5))
    h, e = np.histogram(z, bins=np.arange(z.min(), top + 0.005, 0.005))
    band = np.median(h[:max(3, len(h) // 2)]); rim = float(np.percentile(z, 90))
    for i in range(2, len(h) - 3):
        if h[i] < 0.25 * band and h[i + 1] < 0.25 * band and h[i + 2] < 0.25 * band: rim = float(e[i]); break
    body = pts[z <= rim + 0.002]
    floor = float(np.percentile(body[:, 2], 3))
    cxy = np.median(body[:, :2], 0)
    hand = pts[z > top - 0.012]
    bar = np.r_[np.median(hand[:, :2], 0), np.median(hand[:, 2])] if len(hand) >= 10 else None
    w, v = np.linalg.eigh(np.cov((body[:, :2] - cxy).T)); long_dir = v[:, 1]
    s = (body[:, :2] - cxy) @ long_dir; t = (body[:, :2] - cxy) @ np.array([-long_dir[1], long_dir[0]])
    return dict(centre=np.r_[cxy, 0.5 * (rim + floor)], rim_z=rim, floor_z=floor, apex_z=top, bar=bar,
                long_dir=np.r_[long_dir, 0.], half=(float(np.percentile(np.abs(s), 95)), float(np.percentile(np.abs(t), 95))))


def grow_object(cam, depth, seed, belt_z, radius=0.09, cell=0.01, min_h=0.006, exclude=(), exclude_r=0.06):
    """Complete a belt object from depth alone: SAM often masks only one part of an object (o5: car seen 1.9 x 1.6 cm of 14 x 7, yogurt 2.8 x 6.1 of 10 x 10), and the grasp was planned on that sliver."""
    seed = np.asarray(seed, float)
    if len(seed) < MIN_PTS: return seed
    c = np.median(seed[:, :2], 0); ztop = float(np.percentile(seed[:, 2], 99)) + 0.02
    pts = backproject(cam, depth, None, stride=2)
    sel = (pts[:, 2] > belt_z + min_h) & (pts[:, 2] < ztop) & (np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) < radius)
    for e in exclude:
        sel &= np.linalg.norm(pts - np.asarray(e, float)[None], axis=1) > exclude_r
    pts = pts[sel]
    if len(pts) < MIN_PTS: return seed
    n = int(np.ceil(2 * radius / cell)) + 1; org = c - radius
    ij = np.clip(np.floor((pts[:, :2] - org) / cell).astype(int), 0, n - 1)
    occ = np.zeros((n, n), np.uint8); np.add.at(occ, (ij[:, 0], ij[:, 1]), 1); occ = (occ >= 2).astype(np.uint8)
    _, lbl = cv2.connectedComponents(occ, connectivity=8)
    sij = np.clip(np.floor((seed[:, :2] - org) / cell).astype(int), 0, n - 1)
    keep = set(int(v) for v in lbl[sij[:, 0], sij[:, 1]] if v > 0)
    if not keep: return seed
    m = np.isin(lbl[ij[:, 0], ij[:, 1]], list(keep))
    grown = pts[m]
    if len(grown) < MIN_PTS: return seed
    out = np.vstack([seed, grown])
    ext = np.percentile(out[:, :2], 98, 0) - np.percentile(out[:, :2], 2, 0)
    if np.linalg.norm(np.median(out[:, :2], 0) - c) > 0.025 or ext.max() > 0.15: return seed
    return out


def board_object_box(rgb, board, thr=12.):
    """Tight pixel box of the object pictured on the board (differs from the photo background), for the SAM3 exemplar."""
    u0, v0, u1, v1 = board['box']; roi = rgb[v0 + 2:v1 - 2, u0 + 2:u1 - 2].astype(float)
    b = np.r_[roi[:2].reshape(-1, 3), roi[-2:].reshape(-1, 3), roi[:, :2].reshape(-1, 3), roi[:, -2:].reshape(-1, 3)]
    ys, xs = np.nonzero(np.linalg.norm(roi - np.median(b, 0), axis=2) > thr)
    if len(xs) < 20: return [u0, v0, u1, v1]
    return [u0 + 2 + int(xs.min()), v0 + 2 + int(ys.min()), u0 + 2 + int(xs.max()), v0 + 2 + int(ys.max())]


def exemplar_score(obj, dets):
    m = obj['mask']; a = float(m.sum()); s = 0.
    if a <= 0: return 0.
    for d in dets:
        inter = float(np.logical_and(m, d['mask']).sum())
        if inter / a > 0.5 and inter / max(1., float(d['area'])) > 0.25: s = max(s, float(d['score']))
    return s


def ab_hist(a, b, bins=10, r=40.):
    """Chroma distribution (Lab a/b centred, +-40, 10x10 bins, lightly blurred); lightness left out (flat-lit photo vs shaded
    belt objects). Ported from fork conveyor_f1."""
    h, _, _ = np.histogram2d(np.clip(a, -r, r - 1e-3), np.clip(b, -r, r - 1e-3), bins=bins, range=[[-r, r], [-r, r]])
    h = cv2.GaussianBlur(h.astype(np.float32), (3, 3), 0); return h / max(1e-9, float(h.sum()))


def match_score_v2(obj, board, w_dark=0.5):
    f, g = obj.get('app'), board.get('app')
    if f is None or g is None or 'abh' not in f or 'abh' not in g: return 9.
    bc = float(np.sum(np.sqrt(f['abh'] * g['abh'])))
    return float(np.sqrt(max(0., 1. - bc)) + w_dark * abs(f['dark'] - g['dark']))


def wrist_bar(rgb, depth, cam, belt_z, band=0.012):
    """Top of the pale-blue points seen by a wrist camera (the basket handle arch): median of the points within `band` of the
    99.5th-percentile height, restricted to 3-40 cm above the belt. Used only with model depth (see ObsdPick.bar_fuse)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(int)
    m = (lab[..., 0] >= 170) & (lab[..., 1] <= 127) & (lab[..., 2] <= 124)
    if m.sum() < 200: return None
    P = backproject(cam, depth, m, stride=2); P = P[(P[:, 2] > belt_z + 0.03) & (P[:, 2] < belt_z + 0.40)]
    if len(P) < 30: return None
    top = np.percentile(P[:, 2], 99.5); h = P[P[:, 2] > top - band]
    return np.median(h, 0) if len(h) >= 10 else None
