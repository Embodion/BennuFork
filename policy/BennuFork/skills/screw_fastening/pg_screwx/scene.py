import math
import numpy as np
import cv2
from pg_agent.camera_geometry import nominal_cameras
from pg_agent.perception import backproject

TABLE_Z = 0.765
ZMIN, ZMAX = TABLE_Z + 0.007, TABLE_Z + 0.075
XLIM, YLIM = (-0.56, 0.56), (-0.33, 0.02)
TALL = 0.035


def cams(obs):
    return nominal_cameras({k: np.asarray(v, float) for k, v in obs['state'].items()})


def world_cloud(obs, cam='cam_head'):
    d = np.asarray(obs['vision'][cam]['depth'], np.float32)
    H, W = d.shape
    P = backproject(cams(obs)[cam], d).reshape(H, W, 3)
    return P, np.asarray(obs['vision'][cam]['color'])


def blobs(obs, cam='cam_head', min_px=25, xlim=XLIM, ylim=YLIM):
    """Connected raised regions -> list of dict(top, xy (top-band centroid), rgb (top-band median), n, pts_top)."""
    P, rgb = world_cloud(obs, cam)
    z = P[..., 2]
    m = (z > ZMIN) & (z < ZMAX) & (P[..., 0] > xlim[0]) & (P[..., 0] < xlim[1]) & (P[..., 1] > ylim[0]) & (P[..., 1] < ylim[1])
    m &= np.isfinite(z)
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        s = lab == k
        if s.sum() < min_px: continue
        pts = P[s]; col = rgb[s].astype(float)
        top = float(np.percentile(pts[:, 2], 95))
        band = pts[:, 2] > top - 0.003
        t = pts[band]
        if len(t) < 8: continue
        out.append(dict(top=top, xy=t[:, :2].mean(0), rgb=np.median(col[band], 0), n=int(s.sum()), pts_top=t,
                        height=top - TABLE_Z))
    return out


def hex_phase(pts_top, centre):
    """Closing yaw (deg, mod 60) that puts the fingers on two opposite flats, from the outline of the nut's top face:
    the 6th angular harmonic of the outermost points points at the corners; flats are 30 deg from the corners."""
    d = pts_top[:, :2] - centre; r = np.hypot(d[:, 0], d[:, 1]); th = np.arctan2(d[:, 1], d[:, 0])
    if len(r) < 20: return None, 0.
    outer = r > np.percentile(r, 70)
    z = np.sum(r[outer] * np.exp(6j * th[outer]))
    corner = math.degrees(np.angle(z)) / 6.
    strength = float(abs(z) / max(np.sum(r[outer]), 1e-9))
    return (corner + 30.) % 60., strength


def color_dist(a, b):
    """Distance between two median colours: chromaticity (brightness-normalised) plus a smaller brightness term, so the
    same paint seen on a lit top face and a shaded one still match."""
    a = np.asarray(a, float) + 1.; b = np.asarray(b, float) + 1.
    ca = a / a.sum(); cb = b / b.sum()
    return float(np.linalg.norm(ca - cb) * 3. + abs(a.sum() - b.sum()) / 765. * 0.5)


def pair_up(nuts, bolts):
    """Best one-to-one colour assignment (brute force, n <= 3). Returns list of (nut_idx, bolt_idx, cost)."""
    from itertools import permutations
    k = min(len(nuts), len(bolts)); best = None
    for ni in permutations(range(len(nuts)), k):
        for bj in permutations(range(len(bolts)), k):
            c = sum(color_dist(nuts[i]['rgb'], bolts[j]['rgb']) for i, j in zip(ni, bj))
            if best is None or c < best[0]: best = (c, list(zip(ni, bj)))
    if best is None: return []
    return [(i, j, color_dist(nuts[i]['rgb'], bolts[j]['rgb'])) for i, j in best[1]]


def measure(obs):
    """-> dict(nuts=[...], bolts=[...]) paired by index, each dict(xy, top, rgb, phase)."""
    bl = blobs(obs)
    nuts = [b for b in bl if b['height'] < TALL and 0.010 < b['height'] < 0.030]
    bolts = [b for b in bl if b['height'] >= TALL]
    pairs = pair_up(nuts, bolts)
    N, B = [], []
    for i, j, c in pairs:
        n = nuts[i]; ph, st = hex_phase(n['pts_top'], n['xy'])
        N.append(dict(xy=n['xy'], top=n['top'], rgb=n['rgb'], phase=ph if ph is not None else 0., phase_strength=st, cost=c))
        B.append(dict(xy=bolts[j]['xy'], top=bolts[j]['top'], rgb=bolts[j]['rgb'], n=len(bolts[j]['pts_top'])))
    return dict(nuts=N, bolts=B, n_blobs=len(bl), n_nuts=len(nuts), n_bolts=len(bolts))
