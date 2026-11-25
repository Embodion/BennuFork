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


def key_shape(pts):
    """A key lying flat, from its observed points: centre, unit long axis u pointing bow -> blade (the bow is the wide,
    symmetric ring end), unit t across it toward the teeth (one-sided bumps on the blade half), length, top z."""
    xy = pts[:, :2]; c = xy.mean(0); w, v = np.linalg.eigh(np.cov((xy - c).T)); u = v[:, 1]; t = np.array([-u[1], u[0]])
    s = (xy - c) @ u; r = (xy - c) @ t; lo, hi = np.percentile(s, [2, 98]); L = hi - lo
    def width(a, b):
        m = (s >= a) & (s <= b)
        return float(np.percentile(r[m], 95) - np.percentile(r[m], 5)) if m.sum() >= 4 else 0.
    w_lo, w_hi = width(lo, lo + 0.3 * L), width(hi - 0.3 * L, hi)
    if w_hi > w_lo: u, t, s, r = -u, -t, -s, -r; lo, hi = -hi, -lo
    mid = 0.5 * (lo + hi); bow_c = c + u * (lo + 0.18 * L)
    rb = r[(s < lo + 0.3 * L)]; axis_r = float(np.median(rb)) if len(rb) else 0.
    blade = r[s > mid] - axis_r
    if len(blade) and np.sum(blade > 0.002) > np.sum(blade < -0.002): t = -t
    m_ = (s >= lo + 0.42 * L) & (s <= lo + 0.58 * L)
    width_mid = float(np.percentile(r[m_], 90) - np.percentile(r[m_], 10)) if m_.sum() >= 4 else 0.
    return dict(centre=np.r_[c + u * (mid - 0.) * 0, 0.][:2], u=u, t=t, length=float(L), bow_centre=bow_c,
                blade_tip=c + u * hi, bow_tip=c + u * lo, top=float(np.percentile(pts[:, 2], 98)), width_bow=max(w_lo, w_hi),
                width_blade=min(w_lo, w_hi), width_mid=width_mid)


def ray_plane(obs, cam, mask, z0):
    """World points where the rays of the mask's pixels meet the horizontal plane z = z0 (a dark slit's own depth is the
    hollow interior behind it, so its pixels are put back on the surface they cut)."""
    c = cams(obs)[cam]; ys, xs = np.nonzero(mask); K = c['K']; T = c['camera_to_world']
    d = np.c_[(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones(len(xs))] @ T[:3, :3].T
    t = (z0 - T[2, 3]) / d[:, 2]; return T[:3, 3] + t[:, None] * d


def find_piggy(obs):
    """The coin bank: the biggest blob standing 8-16 cm tall on the table in the head view."""
    c = [o for o in blobs(obs, zmax=0.125) if 0.08 < o['top'] - TABLE_Z < 0.13 and o['n'] > 300]
    return c[0] if c else None


def _shift(a, dy, dx, fill=-1.):
    b = np.full_like(a, fill); H, W = a.shape
    b[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] = a[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
    return b


def groove_pixels(obs, cam, centre_xy, z_top, radius=0.06, drop=0.012):
    """Pixels looking INTO a narrow opening on a top surface: lower by > `drop` than the surface on BOTH sides along some
    image direction (an object's silhouette edge is lower on one side only). Robot pixels removed."""
    P = cloud(obs, cam); z = P[..., 2]
    rp = ray_plane(obs, cam, np.ones(z.shape, bool), z_top).reshape(*z.shape, 3)
    near = np.linalg.norm(rp[..., :2] - np.asarray(centre_xy)[:2], axis=-1) < radius
    groove = np.zeros(z.shape, bool)
    for d in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 4 if d[0] == 0 or d[1] == 0 else 3
        a = np.max([_shift(z, k * d[0], k * d[1]) for k in range(1, n + 1)], 0)
        b = np.max([_shift(z, -k * d[0], -k * d[1]) for k in range(1, n + 1)], 0)
        lo = np.minimum(a, b); groove |= (z < lo - drop) & (lo > z_top - 0.025)
    return near & groove & ~dilate(robot_mask(obs, P), 5), rp


def find_slit(obs, piggy, queries=('narrow black opening', 'black slot', 'coin slot'), cams_=None, around=None):
    cands = _slit_sam(obs, piggy, queries, cams_)
    full = [c for c in cands if c['length'] > 0.026]
    body_ax = np.array([np.cos(np.radians(piggy['yaw_deg'])), np.sin(np.radians(piggy['yaw_deg']))])
    ref = np.asarray(around if around is not None else piggy['centroid'][:2], float)
    if full:
        best = max(full, key=lambda f: (f['score'], f['length'])); best['source'] = 'sam'; return best
    for cam in (cams_ or ('cam_head',)):
        if cam not in obs['vision']: continue
        h, rp = groove_pixels(obs, cam, ref, float(piggy['top']), radius=0.06 if around is None else 0.03)
        if h.sum() < 6: continue
        lab, n = label(h)
        if n > 1: h = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        pts = rp[h][:, :2]; c = np.median(pts, 0)
        s_ = (pts - c) @ body_ax; lo, hi = np.percentile(s_, [10, 90])
        return dict(centre=np.r_[c + body_ax * 0.5 * (lo + hi), float(piggy['top'])], axis=body_ax, length=float(hi - lo), camera=cam,
                    query='depth groove', score=0., n=int(h.sum()), source='groove')
    if cands:
        best = max(cands, key=lambda f: (round(f['length'], 3), f['score'])); best['source'] = 'sam-partial'; return best
    return None


def _slit_sam(obs, piggy, queries, cams_=None):
    """Slit on the bank's top: SAM 3 mask (wrist camera on the bank's side first, then the head) whose pixels lie on the bank,
    put onto the bank's top surface; returns centre (x, y, z_top), unit long axis and length."""
    from pg_agent import segment
    side = 'cam_left_wrist' if piggy['centroid'][0] < 0 else 'cam_right_wrist'; found = []
    for cam in (cams_ or (side, 'cam_head')):
        if cam not in obs['vision']: continue
        res = segment.text_masks(np.asarray(obs['vision'][cam]['color']), list(queries), min_score=0.3)
        for q in queries:
            for r in res.get(q, []):
                m = r['mask']
                if m.sum() < 8: continue
                xy = np.median(ray_plane(obs, cam, m, float(piggy['top']))[:, :2], 0)
                if np.linalg.norm(xy - np.asarray(piggy['centroid'][:2])) > 0.09: continue
                ring = dilate(m, 3) & ~m & ~robot_mask(obs, P := cloud(obs, cam))
                lips = P[ring]; lips = lips[np.linalg.norm(lips[:, :2] - xy, axis=1) < 0.03]
                if len(lips) >= 10: z0 = float(np.median(lips[:, 2]))
                else:
                    bp = piggy['points']; near = bp[np.linalg.norm(bp[:, :2] - xy, axis=1) < 0.04]
                    z0 = float(np.percentile(near[:, 2], 90)) if len(near) >= 10 else float(piggy['top'])
                sp = ray_plane(obs, cam, m, z0); ctr = np.median(sp[:, :2], 0)
                yaw = principal_yaw(sp[:, :2]); ax = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
                s_ = (sp[:, :2] - ctr) @ ax; lo, hi = np.percentile(s_, [3, 97]); ctr = ctr + ax * 0.5 * (lo + hi)
                found.append(dict(centre=np.r_[ctr, z0], axis=ax, length=float(hi - lo), camera=cam, query=q, score=round(r['score'], 3), n=int(m.sum())))
    return found


def find_coin(obs, exclude_xy=None):
    """A coin standing on edge in a small holder: a short blob (top 1.5-4.5 cm above the table, plan size < 5 cm) in the head
    view, refined with every camera's points of its visible arc (above the holder). Returns centre, top, unit in-plane
    horizontal axis and the plane normal."""
    best = None
    for o in blobs(obs):
        h = o['top'] - TABLE_Z
        if not (0.012 < h < 0.045) or max(o['extent'][:2]) > 0.05 or o['n'] < 8: continue
        if exclude_xy is not None and np.linalg.norm(np.asarray(o['centroid'][:2]) - exclude_xy) < 0.12: continue
        if best is None or o['n'] > best['n']: best = o
    if best is None: return None
    c0 = np.asarray(best['centroid'][:2]); arcs = []
    for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        if cam not in obs['vision']: continue
        P = cloud(obs, cam).reshape(-1, 3); P = P[np.linalg.norm(P[:, :2] - c0, axis=1) < 0.03]
        arcs.append(P[(P[:, 2] > TABLE_Z + 0.004) & (P[:, 2] < TABLE_Z + 0.06)])
    pts = np.concatenate(arcs); top = float(np.percentile(pts[:, 2], 99))
    arc = pts[pts[:, 2] > top - 0.010]
    if len(arc) < 8: arc = pts
    yaw = principal_yaw(arc[:, :2]); ax = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
    s = (arc[:, :2] - arc[:, :2].mean(0)) @ ax
    ctr = arc[:, :2].mean(0) + ax * 0.5 * (np.percentile(s, 97) + np.percentile(s, 3))
    band = pts[(pts[:, 2] > top - 0.012) & (pts[:, 2] < top + 0.002)]
    n3 = None
    if len(band) >= 30:
        w3, v3 = np.linalg.eigh(np.cov((band - band.mean(0)).T)); n3 = v3[:, 0]
        n2 = np.array([-ax[1], ax[0]])
        if n3[:2] @ n2 < 0: n3 = -n3
        if abs(n3[2]) > 0.12: n3 = None
    return dict(centre=np.r_[ctr, top], top=top, axis=ax, normal=np.array([-ax[1], ax[0]]), normal3=n3, n_arc=len(arc), width=float(np.ptp(s)))


def find_strip(obs, max_top=0.035):
    """Power strip: the longest low blob (top < 3.5 cm above the table, long side > 10 cm) in the head view."""
    c = [o for o in blobs(obs, zmax=0.06) if o['top'] - TABLE_Z < max_top and o['half_lengths'] and 2 * o['half_lengths'][0] > 0.10]
    return max(c, key=lambda o: o['half_lengths'][0]) if c else None


def strip_holes(obs, strip, cams_=('cam_left_wrist', 'cam_right_wrist', 'cam_head'), depth_drop=0.002):
    """Outlet groups on the strip's top face, measured from depth: pixels inside the strip's footprint that look INTO the
    face (> 2 mm below its top) are the pin holes. Each outlet = a row of 3 slots (2-pin row, upper side) and a pair of
    angled slots (lower side). Returns the strip frame (centre, u = long axis, v), the top height, and the outlets as
    centres (s along u) with the side (sign of v) on which the 2-pin row lies."""
    c0 = np.asarray(strip['footprint_center'] if strip.get('footprint_center') else strip['centroid'][:2], float)
    yaw = np.radians(strip['yaw_deg']); u = np.array([np.cos(yaw), np.sin(yaw)]); v = np.array([-u[1], u[0]])
    hl, hw = strip['half_lengths']
    S_, T_, tops = [], [], []
    for cam in cams_:
        if cam not in obs['vision']: continue
        P = cloud(obs, cam); rel = P[..., :2] - c0; s = rel @ u; t = rel @ v
        inbox = (np.abs(s) < hl - 0.002) & (np.abs(t) < hw - 0.002) & (P[..., 2] > TABLE_Z)
        if inbox.sum() < 50: continue
        top = float(np.percentile(P[..., 2][inbox], 90)); tops.append(top)
        h = inbox & (P[..., 2] < top - depth_drop)
        S_.append(s[h]); T_.append(t[h])
    if not tops: return None
    s = np.concatenate(S_); t = np.concatenate(T_); top = float(np.median(tops))
    if len(s) < 10: return dict(centre=c0, u=u, v=v, top=top, outlets=[], n=len(s))
    bins = np.arange(-hl, hl + 0.004, 0.004); hist, edges = np.histogram(s, bins=bins)
    occ = hist > 2; groups = []; i = 0
    while i < len(occ):
        if occ[i]:
            j = i
            while j + 1 < len(occ) and (occ[j + 1] or (j + 2 < len(occ) and occ[j + 2])): j += 1
            groups.append((edges[i], edges[j + 1])); i = j + 1
        else: i += 1
    outlets = []
    for a, b in groups:
        m = (s >= a) & (s <= b)
        if m.sum() < 6 or b - a < 0.012: continue
        tt = t[m]; ss = s[m]
        side_ = 1. if np.median(tt) > 0 else -1.
        outlets.append(dict(s=float(0.5 * (a + b)), width=float(b - a), n=int(m.sum()), t_med=float(np.median(tt)),
                            t_lo=float(np.percentile(tt, 5)), t_hi=float(np.percentile(tt, 95))))
    return dict(centre=c0, u=u, v=v, top=top, half=[hl, hw], outlets=outlets, n=int(len(s)))


def find_slot(obs):
    """Key cylinder: a blob 4-7 cm tall, 8-12 cm across, in the head view."""
    c = [o for o in blobs(obs, zmax=0.09) if 0.04 < o['top'] - TABLE_Z < 0.07 and 0.07 < max(o['extent'][:2]) < 0.13 and o['n'] > 300]
    return c[0] if c else None


def find_key(obs, exclude_xy=None):
    """Key lying flat: a low blob (< 2 cm), 4-8 cm long."""
    c = [o for o in blobs(obs, zmax=0.04) if o['top'] - TABLE_Z < 0.02 and o['n'] >= 20 and o['half_lengths']
         and 0.02 < o['half_lengths'][0] < 0.045 and (exclude_xy is None or np.linalg.norm(np.asarray(o['centroid'][:2]) - exclude_xy) > 0.07)]
    if not c: return None
    k = max(c, key=lambda o: o['n']); k['shape'] = key_shape(k['points']); return k


def keyhole(obs, cam, centre_xy, z_top, radius=0.02, drop=0.006):
    """Keyhole on the slot's flat top: pixels within `radius` (plan) of the estimate that look > `drop` below the top face,
    put back onto the face. Shape = a round hole plus a keyway on one side: centre of the round part, unit keyway
    direction k (round -> keyway), from the hole outline's principal axis and its wide end."""
    P = cloud(obs, cam); rp = ray_plane(obs, cam, np.ones(P.shape[:2], bool), z_top).reshape(P.shape)
    m = (np.linalg.norm(rp[..., :2] - np.asarray(centre_xy)[:2], axis=-1) < radius) & (P[..., 2] < z_top - drop) & ~dilate(robot_mask(obs, P), 3)
    if m.sum() < 8: return None
    pts = rp[m][:, :2]; c = pts.mean(0); w, v = np.linalg.eigh(np.cov((pts - c).T)); a = v[:, 1]; b = np.array([-a[1], a[0]])
    s = (pts - c) @ a; r = (pts - c) @ b; lo, hi = np.percentile(s, [2, 98]); L = hi - lo
    def wid(x0, x1):
        q = (s >= x0) & (s <= x1)
        return float(np.percentile(r[q], 97) - np.percentile(r[q], 3)) if q.sum() >= 4 else 0.
    w_lo, w_hi = wid(lo, lo + 0.3 * L), wid(hi - 0.3 * L, hi)
    k = a if w_lo >= w_hi else -a
    tip = c + a * (lo if w_lo >= w_hi else hi)
    rad = 0.5 * max(w_lo, w_hi)
    q = (s - (lo if w_lo >= w_hi else hi)) * (1 if w_lo >= w_hi else -1)
    across = float(np.median(r[q < 2 * rad])) if np.sum(q < 2 * rad) >= 4 else 0.
    centre = tip + k * rad + b * across
    if m.sum() >= 200:
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        ep = rp[edge][:, :2]; qe = (ep - tip) @ k
        sel = qe < 1.5 * rad + 0.002
        if sel.sum() >= 12:
            x, y = ep[sel, 0], ep[sel, 1]; A_ = np.c_[2 * x, 2 * y, np.ones_like(x)]
            sol = np.linalg.lstsq(A_, x ** 2 + y ** 2, rcond=None)[0]; cc = sol[:2]; rr = float(np.sqrt(max(sol[2] + cc @ cc, 0.)))
            if 0.6 * rad < rr < 2.5 * rad and np.linalg.norm(cc - centre) < 0.004: centre, rad = cc, rr
    return dict(centre=centre, k=k, radius=rad, length=float(L), n=int(m.sum()), camera=cam, w_round=max(w_lo, w_hi), w_key=min(w_lo, w_hi))


def min_area_axis(xy, step=1.):
    best = None
    for deg in np.arange(0., 90., step):
        a = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))]); b = np.array([-a[1], a[0]])
        s, t = xy @ a, xy @ b
        area = float(np.ptp(np.percentile(s, [2, 98])) * np.ptp(np.percentile(t, [2, 98])))
        if best is None or area < best[0]: best = (area, a)
    return best[1]


def find_charger(obs, exclude_xy=None):
    """Charger lying on its side: a blob 2-4 cm tall, < 7 cm across. Frame from its top face (the cameras see the body's
    flat top): centre, width axis x (short side), prong direction p (the end where thin low points stick out past the top
    face - the two blades), body length along p, width, top height."""
    c = [o for o in blobs(obs, zmax=0.06) if 0.02 < o['top'] - TABLE_Z < 0.04 and max(o['extent'][:2]) < 0.075 and o['n'] > 100
         and (exclude_xy is None or np.linalg.norm(np.asarray(o['centroid'][:2]) - exclude_xy) > 0.09)]
    if not c: return None
    ch = c[0]; c0 = np.asarray(ch['centroid'][:2]); allp = []
    for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        if cam not in obs['vision']: continue
        P = cloud(obs, cam); m = (np.linalg.norm(P[..., :2] - c0, axis=-1) < 0.06) & (P[..., 2] > TABLE_Z + 0.004) & (P[..., 2] < TABLE_Z + 0.05)
        m &= ~robot_mask(obs, P); allp.append(P[m])
    P = np.concatenate(allp); top = float(np.percentile(P[:, 2], 98)); tf = P[P[:, 2] > top - 0.004]
    tc = tf[:, :2].mean(0); a = min_area_axis(tf[:, :2] - tc); b = np.array([-a[1], a[0]])
    best = None
    for ax in (a, b):
        for sg in (1., -1.):
            d = sg * ax; s_tf = (tf[:, :2] - tc) @ d; edge = float(np.percentile(s_tf, 99))
            s = (P[:, :2] - tc) @ d; r = (P[:, :2] - tc) @ np.array([-d[1], d[0]])
            n = int(((s > edge + 0.002) & (s < edge + 0.02) & (np.abs(r) < 0.012) & (P[:, 2] < top - 0.006)).sum())
            if best is None or n > best[0]: best = (n, d)
    p = best[1]; x = np.array([-p[1], p[0]])
    sp = (tf[:, :2] - tc) @ p; sx = (tf[:, :2] - tc) @ x
    lo_p, hi_p = np.percentile(sp, [1, 99]); lo_x, hi_x = np.percentile(sx, [1, 99])
    centre = tc + p * 0.5 * (lo_p + hi_p) + x * 0.5 * (lo_x + hi_x)
    return dict(centre=centre, p=p, x=x, length=float(hi_p - lo_p), width=float(hi_x - lo_x), top=top, n_prong=best[0], blob=ch)


def outlet_rows(obs, cam, strip, z_top, depth_drop=0.003):
    """Close view of the strip's top face: each slot opening is a connected set of pixels looking > 3 mm into the face, put
    back onto the face. Returns the slot list (centre in the strip frame s along u, t across; elongation axis) - the
    2-pin + ground row are the slots elongated ACROSS the strip (|axis . v| > 0.8)."""
    c0 = np.asarray(strip['footprint_center'] if strip.get('footprint_center') else strip['centroid'][:2], float)
    yaw = np.radians(strip['yaw_deg']); u = np.array([np.cos(yaw), np.sin(yaw)]); v = np.array([-u[1], u[0]])
    hl, hw = strip['half_lengths']
    P = cloud(obs, cam); rp = ray_plane(obs, cam, np.ones(P.shape[:2], bool), z_top).reshape(P.shape)
    rel = rp[..., :2] - c0; s = rel @ u; t = rel @ v
    m = (np.abs(s) < hl - 0.003) & (np.abs(t) < hw - 0.002) & (P[..., 2] < z_top - depth_drop) & ~dilate(robot_mask(obs, P), 3)
    lab, n = label(m); slots = []
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < 4: continue
        ss, tt = s[sel], t[sel]; cs, ct = float(ss.mean()), float(tt.mean())
        if sel.sum() >= 6:
            w_, v_ = np.linalg.eigh(np.cov(np.c_[ss - cs, tt - ct].T)); ax = v_[:, 1]; elong = float(np.sqrt(max(w_[1], 0) / max(w_[0], 1e-12)))
        else: ax, elong = np.array([1., 0.]), 1.
        slots.append(dict(s=cs, t=ct, n=int(sel.sum()), axis=ax, elong=elong))
    return dict(centre=c0, u=u, v=v, slots=slots)
