import math
import numpy as np
from pg_agent.camera_geometry import nominal_cameras
from pg_agent.perception import footprint
from pg_agent import robot as S
from pg_agent.rigid import rotation

TABLE_Z = S.TABLE_Z


def cams(obs):
    return nominal_cameras({k: np.asarray(v, float) for k, v in obs['state'].items()})


def cloud(obs, cam):
    c = cams(obs)[cam]; d = np.asarray(obs['vision'][cam]['depth'], np.float32); H, W = d.shape
    ys, xs = np.mgrid[0:H, 0:W]; K = c['K']
    x = (xs - K[0, 2]) / K[0, 0] * d; y = (ys - K[1, 2]) / K[1, 1] * d
    p = np.stack([x, y, d, np.ones_like(d)], -1).reshape(-1, 4) @ c['camera_to_world'].T
    return p[:, :3].reshape(H, W, 3)


def robot_mask(obs, P, pad=0.006):
    """Pixels on either gripper, in the hand frame (x along the approach from the wrist, y along the closing axis): the palm (x < 0.09, |y| < 0.09) and the two fingers (x 0.07-0.16 at |y| between half the jaw gap and 2.6 cm beyond it)."""
    m = np.zeros(P.shape[:2], bool)
    for a in ('left', 'right'):
        pose = np.asarray(obs['state'][f'{a}_ee_pose'], float); R = rotation(pose[3:])
        loc = (P - pose[:3]) @ R
        gap = 0.088 * float(np.clip(obs['state'][f'{a}_ee_joint_state'][0], 0., 1.))
        x, y, z = loc[..., 0], np.abs(loc[..., 1]), np.abs(loc[..., 2])
        palm = (x > -0.12) & (x < 0.09 + pad) & (y < 0.09 + pad) & (z < 0.035 + pad)
        yy = (y > 0.5 * gap - 0.004) & (y < 0.5 * gap + 0.026 + pad)
        fing = yy & (((x > 0.06) & (x < 0.125) & (z < 0.032 + pad)) | ((x >= 0.125) & (x < 0.16 + pad) & (z < 0.011 + pad)))
        m |= palm | fing
    return m


def dilate(mask, r=5):
    m = mask.copy()
    for _ in range(r):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m


def label(mask):
    """4-connected components (numpy flood fill; the policy env has no scipy)."""
    lab = np.zeros(mask.shape, np.int32); n = 0; H, W = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if lab[y, x]: continue
        n += 1; st = [(y, x)]; lab[y, x] = n
        while st:
            a, b = st.pop()
            for u, v in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= u < H and 0 <= v < W and mask[u, v] and not lab[u, v]: lab[u, v] = n; st.append((u, v))
    return lab, n


def summary(pts):
    lo, hi = np.percentile(pts, 3, 0), np.percentile(pts, 97, 0)
    return dict(centroid=np.median(pts, 0), top=float(np.percentile(pts[:, 2], 98)), bottom=float(np.percentile(pts[:, 2], 2)),
                extent=hi - lo, n=len(pts), **footprint(pts[:, :2]))


def blobs(obs, cam='cam_head', zmin=0.004, zmax=0.30, min_px=6, region=(-0.6, 0.6, -0.34, 0.25)):
    """Objects standing on the table seen by one camera: connected pixels > zmin above the table (gripper removed)."""
    P = cloud(obs, cam); z = P[..., 2] - TABLE_Z
    m = (z > zmin) & (z < zmax) & (P[..., 0] > region[0]) & (P[..., 0] < region[1]) & (P[..., 1] > region[2]) & (P[..., 1] < region[3])
    m &= ~robot_mask(obs, P)
    lab, n = label(m); out = []
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < min_px: continue
        out.append(dict(camera=cam, mask=sel, points=P[sel], **summary(P[sel])))
    return sorted(out, key=lambda o: -o['n'])


def name_blobs(obs, found, queries, cam='cam_head', min_score=0.3):
    from pg_agent import segment
    res = segment.text_masks(np.asarray(obs['vision'][cam]['color']), list(queries), min_score=min_score)
    for o in found:
        best = (None, 0., 0)
        for q, lst in res.items():
            for r in lst:
                ov = int((r['mask'] & o['mask']).sum())
                if ov > max(2, 0.3 * o['mask'].sum()) and r['score'] > best[1]: best = (q, r['score'], ov)
        o['name'], o['name_score'] = best[0], round(best[1], 3)
    return res


def sam_points(obs, query, cam, min_score=0.3, res=None):
    """World points of the best SAM 3 mask for a query in one camera (gripper pixels removed), or None."""
    from pg_agent import segment
    if res is None: res = segment.text_masks(np.asarray(obs['vision'][cam]['color']), [query], min_score=min_score)
    lst = res.get(query) or []
    if not lst: return None
    P = cloud(obs, cam); m = lst[0]['mask'] & ~robot_mask(obs, P)
    if m.sum() < 3: return None
    return dict(points=P[m], score=lst[0]['score'], mask=m, **summary(P[m]))


def principal_yaw(xy):
    """Yaw (deg, in (-90, 90]) of the long axis of a planar point set."""
    c = xy - xy.mean(0); w, v = np.linalg.eigh(np.cov(c.T)); a = v[:, 1]
    return float((np.degrees(np.arctan2(a[1], a[0])) + 90.) % 180. - 90.)


def ray_plane(obs, cam, mask, z0):
    """World points where the rays of the mask's pixels meet the horizontal plane z = z0 (a dark slit's own depth is the
    hollow interior behind it, so its pixels are put back on the surface they cut)."""
    c = cams(obs)[cam]; ys, xs = np.nonzero(mask); K = c['K']; T = c['camera_to_world']
    d = np.c_[(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones(len(xs))] @ T[:3, :3].T
    t = (z0 - T[2, 3]) / d[:, 2]; return T[:3, 3] + t[:, None] * d




def hsv_of(rgb):
    a = np.asarray(rgb, np.float32) / 255.
    mx = a.max(-1); mn = a.min(-1); d = mx - mn
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.)
    h = np.zeros_like(mx)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = d > 1e-6
    idx = m & (mx == r); h[idx] = (60. * ((g[idx] - b[idx]) / d[idx])) % 360.
    idx = m & (mx == g) & (mx != r); h[idx] = 60. * ((b[idx] - r[idx]) / d[idx]) + 120.
    idx = m & (mx == b) & (mx != r) & (mx != g); h[idx] = 60. * ((r[idx] - g[idx]) / d[idx]) + 240.
    return h, s, mx


def pca_axis(xy):
    """Unit long axis of a planar point set and its yaw in degrees."""
    c = np.asarray(xy, float); c = c - c.mean(0); w, v = np.linalg.eigh(np.cov(c.T)); a = v[:, 1]
    if a[0] < 0: a = -a
    return a, float(np.degrees(np.arctan2(a[1], a[0])))


def cluster1d(v, k, iters=40):
    """1-D k-means with equal-count initialisation: returns (labels, centres)."""
    v = np.asarray(v, float); lo, hi = np.percentile(v, [1, 99]); grid = np.linspace(lo, hi, k)
    for _ in range(iters):
        lab = np.argmin(np.abs(v[:, None] - grid[None, :]), 1)
        new = np.array([np.median(v[lab == i]) if (lab == i).any() else grid[i] for i in range(k)])
        if np.allclose(new, grid): break
        grid = new
    return lab, grid


def merge_by(first, second, dx, dy):
    """Merge index pairs of two lists whose (x, y) are closer than (dx, dy)."""
    return [(a, b) for a, (x1, y1) in enumerate(first) for b, (x2, y2) in enumerate(second) if abs(x1 - x2) < dx and abs(y1 - y2) < dy]


class Union:
    """Parent-pointer union-find over integer ids."""
    def __init__(self): self.p = {}
    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a: self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def sam_mask(obs, query, cam, min_score=0.25):
    from pg_agent import segment
    res = segment.text_masks(np.asarray(obs['vision'][cam]['color']), [query], min_score=min_score)
    lst = res.get(query) or []
    return (lst[0]['mask'], float(lst[0]['score'])) if lst else (None, 0.)


def mask_points(obs, cam, mask):
    """World points of the mask's pixels (robot pixels removed), or an empty array."""
    if mask is None: return np.zeros((0, 3))
    P = cloud(obs, cam); m = mask & ~robot_mask(obs, P)
    return P[m] if m.sum() >= 3 else np.zeros((0, 3))


def hue_close(a, b, tol=25.):
    """Hue distance in degrees, circular over 360."""
    d = abs(float(a) - float(b)) % 360.
    return min(d, 360. - d) <= tol


def orthobasis(u):
    """Two unit vectors spanning the plane perpendicular to u."""
    u = np.asarray(u, float); u = u / np.linalg.norm(u)
    a = np.array([0., 0., 1.])
    e1 = np.cross(u, a)
    if np.linalg.norm(e1) < 1e-6: e1 = np.array([1., 0., 0.])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def _rot_about(axis, th):
    """Rodrigues rotation matrix about a unit axis."""
    k = np.asarray(axis, float); k = k / max(np.linalg.norm(k), 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def _quat_of(R):
    """Unit quaternion (wxyz) of a rotation matrix."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.) * 2; w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1. + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1. + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1. + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z]); return q / np.linalg.norm(q)


def _align(a, b):
    """Minimal rotation matrix taking unit vector a to unit vector b."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    axis = np.cross(a, b); sn = np.linalg.norm(axis); cs = float(np.dot(a, b))
    if sn < 1e-9: return np.eye(3) if cs > 0 else -np.eye(3)
    return _rot_about(axis / sn, math.atan2(sn, cs))


def hue_spread(hh):
    """Circular spread of a set of hues in degrees (0 = one colour)."""
    r = np.exp(1j * np.radians(np.asarray(hh, float)))
    return float(np.degrees(np.sqrt(max(0., -2. * np.log(max(abs(r.mean()), 1e-9))))))


def comb_fit(xy, hue, n=8, pitches=(0.036, 0.050), win=0.30, gap=0.0025):
    """Fit n equal-pitch windows to a row of coloured bars (see Xylophone.find_festival)."""
    ax0, _ = pca_axis(xy); best_ax = None
    for dth in np.radians(np.arange(-10., 10.01, 0.5)):
        c, s = math.cos(dth), math.sin(dth); ax = np.array([c * ax0[0] - s * ax0[1], s * ax0[0] + c * ax0[1]])
        ss = xy @ ax; lo, hi = np.percentile(ss, [0.5, 99.5]); cnt, _ = np.histogram(ss, np.arange(lo, hi, 0.002))
        k = float(np.std(cnt) / max(np.mean(cnt), 1e-6))
        if best_ax is None or k > best_ax[0]: best_ax = (k, ax)
    ax = best_ax[1]; ss = xy @ ax
    lo, hi = np.percentile(ss, [0.5, 99.5])
    e0 = lo - 0.06; edges = np.arange(e0, hi + 0.06, 0.001); nb = len(edges) - 1
    idx = np.clip(((ss - e0) / 0.001).astype(int), 0, nb - 1)
    cnt = np.bincount(idx, minlength=nb).astype(float)
    hr = np.radians(np.asarray(hue, float))
    cs_n = np.r_[0, np.cumsum(cnt)]
    cs_c = np.r_[0, np.cumsum(np.bincount(idx, np.cos(hr), nb))]; cs_s = np.r_[0, np.cumsum(np.bincount(idx, np.sin(hr), nb))]
    def win_sum(cs, a_, b_):
        ia = np.clip(((a_ - e0) / 0.001).astype(int), 0, nb); ib = np.clip(((b_ - e0) / 0.001).astype(int), 0, nb)
        return cs[ib] - cs[ia]
    rows = []
    for P in np.arange(pitches[0], pitches[1], 0.0005):
        ph = np.arange(lo - 0.01, hi - (n - 1) * P + 0.01, 0.001)
        if len(ph) == 0: continue
        cen = ph[:, None] + P * np.arange(n)[None, :]
        bars = win_sum(cs_n, cen - win * P, cen + win * P)
        gp = np.c_[cen[:, :1] - P / 2, cen + P / 2]
        g = win_sum(cs_n, gp - gap, gp + gap).sum(1)
        ok = bars.min(1) >= 0.25 * np.median(bars, 1)
        nh = win_sum(cs_n, cen - 0.5 * P, cen + 0.5 * P)
        Rc = win_sum(cs_c, cen - 0.5 * P, cen + 0.5 * P); Rs = win_sum(cs_s, cen - 0.5 * P, cen + 0.5 * P)
        Rbar = np.sqrt(Rc ** 2 + Rs ** 2) / np.maximum(nh, 1.)
        spread = np.degrees(np.sqrt(np.maximum(0., -2. * np.log(np.maximum(Rbar, 1e-9)))))
        spread = np.where(nh >= 10, spread, 90.).sum(1)
        gs = g / np.maximum(bars.mean(1), 1.)
        for j in np.nonzero(ok)[0]: rows.append((float(spread[j]), float(gs[j]), float(P), float(ph[j]), cen[j]))
    if not rows: return ax, None
    rows.sort(key=lambda r: (round(r[0], 0), r[1]))
    return ax, rows[0]


def rot_z_q(q, deg):
    """Quaternion q turned about the WORLD vertical by deg."""
    from pg_agent import robot as S_
    return S_.quat_multiply(S_.axis_angle_quaternion([0, 0, 1], math.radians(deg)), q)
