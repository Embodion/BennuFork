import math
import cv2
import numpy as np
from pg_agent.camera_geometry import nominal_cameras
from pg_agent import robot as R

ROI = (60, 340)
LANE_Y = (-0.22, 0.16)
MIN_PX = 60
SIG_RAW_SIZE = True


def head_points(obs):
    cam = nominal_cameras({k: np.asarray(v, float) for k, v in obs['state'].items()})['cam_head']
    d = np.asarray(obs['vision']['cam_head']['depth'], float); H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]; K = cam['K']
    P = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d, np.ones_like(d)], -1) @ cam['camera_to_world'].T
    return P[..., :3], cam


def belt_height(P):
    """Belt plane = the dominant flat height of the lane pixels (the belt fills most of the lane)."""
    sub = P[ROI[0]:ROI[1]:4, ::4].reshape(-1, 3)
    sub = sub[(sub[:, 1] > LANE_Y[0]) & (sub[:, 1] < LANE_Y[1]) & (sub[:, 2] > 0.6) & (sub[:, 2] < 0.9)]
    if len(sub) < 200: return None
    h, e = np.histogram(sub[:, 2], bins=np.arange(0.6, 0.9, 0.002)); i = int(np.argmax(h))
    sel = sub[(sub[:, 2] >= e[i] - 0.002) & (sub[:, 2] <= e[i + 1] + 0.002)]
    return float(np.median(sel[:, 2]))


def _seg_dist(p, a, b):
    ab = b - a; t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def arm_segments(state):
    """Line segments covering each arm (shoulder -> wrist -> fingertip) from proprioception."""
    segs = []
    for a in ('left', 'right'):
        pose = np.asarray(state[f'{a}_ee_pose'], float); tip = R.tcp_position(pose); w = pose[:3]
        segs += [(R.SHOULDER[a], w, 0.075), (w, tip, 0.06)]
    return segs


def objects(obs, belt_z):
    """Belt objects in the current head frame: list of dict(xy, top, height, points, px, ...)."""
    P, cam = head_points(obs); rgb = np.asarray(obs['vision']['cam_head']['color'])
    m = np.zeros(P.shape[:2], bool); r0, r1 = ROI
    sub = P[r0:r1]
    m[r0:r1] = (sub[..., 2] > belt_z + 0.006) & (sub[..., 2] < belt_z + 0.32) & (sub[..., 1] > LANE_Y[0]) & (sub[..., 1] < LANE_Y[1]) \
        & (np.abs(sub[..., 0]) < 1.2)
    idx = np.nonzero(m); pts = P[idx]
    bad = np.zeros(len(pts), bool)
    for a, b, r in arm_segments(obs['state']): bad |= _seg_dist(pts, a, b) < r
    m[idx[0][bad], idx[1][bad]] = False
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB); out = []
    app = _appearance_rim(obs, belt_z) if 'depth_raw' in obs['vision']['cam_head'] else None
    P_raw = head_points({'state': obs['state'], 'vision': {'cam_head': {'depth': obs['vision']['cam_head']['depth_raw']}}})[0] \
        if app is not None and SIG_RAW_SIZE else None
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < MIN_PX: continue
        mk = lbl == i; pts = P[mk]
        x0, y0, w, h = st[i, :4]
        mk_app = mk if app is None else (mk | (cv2.dilate(mk.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & app))
        out.append(dict(points=pts, mask_px=int(mk.sum()), box=[int(x0), int(y0), int(x0 + w), int(y0 + h)],
                        edge=bool(x0 <= 2 or x0 + w >= P.shape[1] - 2), lab_px=lab[mk_app]))
        if P_raw is not None: out[-1]['app_points'] = P_raw[mk_app]
    out = _merge(out)
    for o in out:
        pts = o['points']; z = pts[:, 2]
        o['top'] = float(np.percentile(z, 98)); o['height'] = o['top'] - belt_z
        lo, hi = np.percentile(pts[:, :2], 3, 0), np.percentile(pts[:, :2], 97, 0)
        o['xy'] = 0.5 * (lo + hi); o['ext'] = (hi - lo)
        xy = pts[:, :2] - pts[:, :2].mean(0)
        if len(xy) > 5:
            w_, v_ = np.linalg.eigh(np.cov(xy.T)); s = xy @ v_[:, 1]; t = xy @ v_[:, 0]
            o['long'] = float(np.percentile(s, 97) - np.percentile(s, 3)); o['short'] = float(np.percentile(t, 97) - np.percentile(t, 3))
        else: o['long'] = o['short'] = 0.
        if 'app_points' in o:
            ap = o['app_points']; ap = ap[np.isfinite(ap).all(1) & (ap[:, 2] > belt_z + 0.3 * o['height'])]
            if len(ap) > 20:
                xy = ap[:, :2] - ap[:, :2].mean(0); w_, v_ = np.linalg.eigh(np.cov(xy.T)); s_ = xy @ v_[:, 1]; t_ = xy @ v_[:, 0]
                o['sig_long'] = float(np.percentile(s_, 97) - np.percentile(s_, 3)); o['sig_short'] = float(np.percentile(t_, 97) - np.percentile(t_, 3))
    return [o for o in out if o['height'] > 0.008], P


def _appearance_rim(obs, belt_z):
    """Pixels the edge filter removed (NaN in 'depth', finite in 'depth_raw') that the unfiltered depth puts on an object:
    above the belt, in the lane, off the arms. Used for colour only."""
    d = np.asarray(obs['vision']['cam_head']['depth'], float); raw = np.asarray(obs['vision']['cam_head']['depth_raw'], float)
    cand = np.zeros(d.shape, bool); r0, r1 = ROI; cand[r0:r1] = np.isnan(d[r0:r1]) & np.isfinite(raw[r0:r1])
    if not cand.any(): return cand
    o2 = {'state': obs['state'], 'vision': {'cam_head': {'depth': raw}}}; P, _ = head_points(o2)
    idx = np.nonzero(cand); pts = P[idx]
    ok = (pts[:, 2] > belt_z + 0.006) & (pts[:, 2] < belt_z + 0.32) & (pts[:, 1] > LANE_Y[0]) & (pts[:, 1] < LANE_Y[1]) & (np.abs(pts[:, 0]) < 1.2)
    for a, b, r in arm_segments(obs['state']): ok &= _seg_dist(pts, a, b) >= r
    cand[:] = False; cand[idx[0][ok], idx[1][ok]] = True
    return cand


def _merge(objs, gap=0.025):
    """Components of one object split by a highlight or thin part: merge when their point sets come within `gap`."""
    objs = sorted(objs, key=lambda o: -o['mask_px']); out = []
    for o in objs:
        c = o['points'][:, :2]; cs = c[np.linspace(0, len(c) - 1, min(len(c), 150)).astype(int)]
        for k in out:
            ks = k['points'][:, :2]; ks = ks[np.linspace(0, len(ks) - 1, min(len(ks), 150)).astype(int)]
            if np.min(np.linalg.norm(cs[:, None] - ks[None], axis=2)) < gap:
                k['points'] = np.r_[k['points'], o['points']]; k['lab_px'] = np.r_[k['lab_px'], o['lab_px']]
                if 'app_points' in k and 'app_points' in o: k['app_points'] = np.r_[k['app_points'], o['app_points']]
                k['mask_px'] += o['mask_px']; k['edge'] |= o['edge']
                k['box'] = [min(k['box'][0], o['box'][0]), min(k['box'][1], o['box'][1]), max(k['box'][2], o['box'][2]), max(k['box'][3], o['box'][3])]
                break
        else: out.append(dict(o))
    return out


def hist_ab(lab_px, bins=10):
    h, _, _ = np.histogram2d(lab_px[:, 1], lab_px[:, 2], bins=bins, range=[[60, 200], [60, 200]])
    return h / max(h.sum(), 1)


def hist_l(lab_px, bins=8):
    h, _ = np.histogram(lab_px[:, 0], bins=bins, range=(0, 256)); return h / max(h.sum(), 1)


class Signature:
    """Running appearance of one object: summed colour histograms, median height and plan-view extents."""
    def __init__(self): self.ab = None; self.l = None; self.h = []; self.long = []; self.short = []; self.n = 0

    def add(self, o):
        ab = hist_ab(o['lab_px']); l = hist_l(o['lab_px'])
        self.ab = ab if self.ab is None else self.ab + ab; self.l = l if self.l is None else self.l + l
        self.h.append(o['height']); self.long.append(o.get('sig_long', o['long'])); self.short.append(o.get('sig_short', o['short'])); self.n += 1

    def summary(self):
        if not self.n: return None
        return dict(ab=self.ab / self.n, l=self.l / self.n, h=float(np.median(self.h)), long=float(np.median(self.long)),
                    short=float(np.median(self.short)), n=self.n)


def bhatt(p, q): return float(math.sqrt(max(0., 1. - float(np.sum(np.sqrt(p * q))))))


def distance(a, b):
    """0 = same appearance. Colour (chroma + lightness histograms) dominates; height and plan size break ties between
    similarly coloured objects (a grey phone vs a grey camera). h = largest dimension, size = middle one."""
    if a is None or b is None: return dict(total=9.)
    dc = bhatt(a['ab'], b['ab']); dl = bhatt(a['l'], b['l'])
    da = sorted([a['h'], a['long'], a['short']], reverse=True); db = sorted([b['h'], b['long'], b['short']], reverse=True)
    dh = abs(da[0] - db[0]) / max(da[0], db[0], 0.03)
    ds = abs(da[1] - db[1]) / max(da[1], db[1], 0.03)
    return dict(total=round(dc + 0.5 * dl + 0.6 * dh + 0.6 * ds, 3), color=round(dc, 3), light=round(dl, 3), h=round(dh, 3), size=round(ds, 3))
