import math
import numpy as np
from .camera_geometry import nominal_cameras
from . import scene as S

CELL = 0.005
CHEST_FRACTION = 0.65
CHEST_INWARD = 0.6


def backproject(cam, depth, mask, stride=2):
    """World points for mask pixels; depth = distance along the camera's optical axis (OpenCV convention)."""
    H, W = depth.shape; ys, xs = np.mgrid[0:H:stride, 0:W:stride]; sel = mask[::stride, ::stride]
    u = xs[sel].astype(float); v = ys[sel].astype(float); z = depth[::stride, ::stride][sel].astype(float)
    ok = np.isfinite(z) & (z > 0.05)
    u, v, z = u[ok], v[ok], z[ok]
    K = cam['K']; x = (u - K[0, 2]) / K[0, 0] * z; y = (v - K[1, 2]) / K[1, 1] * z
    return (np.c_[x, y, z, np.ones_like(z)] @ cam['camera_to_world'].T)[:, :3]


def table_plane_points(cam, mask, z=S.TABLE_Z + 0.01, stride=2):
    vs, us = np.nonzero(mask[::stride, ::stride]); us = us * stride; vs = vs * stride
    rays = (cam['camera_to_world'][:3, :3] @ np.linalg.solve(cam['K'], np.stack([us, vs, np.ones_like(us)]).astype(float))).T
    o = cam['camera_to_world'][:3, 3]; t = (z - o[2]) / rays[:, 2]; keep = t > 0
    p = o[None, :] + t[keep, None] * rays[keep]
    return p


def erode(mask, k=5):
    import cv2
    return cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)


def pick_cloth(results, cam, depth=None, plausible=None):
    """The candidate whose table-level points are most plausibly the garment: enough points on the table, centroid
    nearest the table centre in front of the robots (clutter is scattered over the whole table). `plausible(pts)`
    (extent_guard) drops candidates that cannot be the shirt, e.g. a mask of the whole table top."""
    best = None
    for r in results:
        pts = backproject(cam, depth, erode(r['mask'])) if depth is not None else table_plane_points(cam, r['mask'])
        pts = pts[(pts[:, 2] > S.TABLE_Z - 0.01) & (pts[:, 2] < S.TABLE_Z + 0.08)] if depth is not None else pts
        if len(pts) < 100: continue
        if plausible is not None and not plausible(pts): continue
        c = pts[:, :2].mean(0); cost = float(np.hypot(c[0], c[1] + 0.15)) - 0.05 * float(r['score'])
        if best is None or cost < best[0]: best = (cost, r, pts)
    return (best[1], best[2]) if best else (None, None)


def _run_through(us, centre, gap=0.015):
    """[lo, hi] of the contiguous occupied stretch of sorted coordinates that contains `centre`."""
    us = np.sort(us)
    if len(us) == 0: return None
    i = int(np.clip(np.searchsorted(us, centre), 0, len(us) - 1))
    lo = hi = i
    while lo > 0 and us[lo] - us[lo - 1] < gap: lo -= 1
    while hi < len(us) - 1 and us[hi + 1] - us[hi] < gap: hi += 1
    return us[lo], us[hi]


def keypoints_from_points(pts):
    """pts: (N, 3) cloth points (world). Returns dict(keypoints, root_quaternion_wxyz, root_position, frame, profile)."""
    xy = pts[:, :2]; c0 = xy.mean(0)
    cov = np.cov((xy - c0).T); w, V = np.linalg.eigh(cov); ex = V[:, np.argmax(w)]
    if ex[0] < 0: ex = -ex
    ey = np.array([-ex[1], ex[0]])
    uv = np.c_[(xy - c0) @ ex, (xy - c0) @ ey]
    zs = pts[:, 2]
    u_lo, u_hi = np.percentile(uv[:, 0], 0.5), np.percentile(uv[:, 0], 99.5)
    v_lo, v_hi = np.percentile(uv[:, 1], 0.5), np.percentile(uv[:, 1], 99.5)
    u_mid = 0.5 * (u_lo + u_hi)
    centre = np.abs(uv[:, 0] - u_mid) < 0.03
    hem_v = float(np.percentile(uv[centre, 1], 1)) if centre.sum() > 10 else v_lo
    top_v = float(np.percentile(uv[centre, 1], 99)) if centre.sum() > 10 else v_hi
    band = uv[uv[:, 1] < hem_v + 0.02]
    hl, hr = _run_through(band[:, 0], u_mid) or (u_mid - 0.08, u_mid + 0.08)
    tband = uv[uv[:, 1] > max(top_v, v_hi - 0.02) - 0.03]
    sl, sr = _run_through(tband[:, 0], u_mid, gap=0.03) or (u_mid - 0.06, u_mid + 0.06)
    shoulder_v = float(np.median(tband[:, 1])) if len(tband) else top_v

    def at(u, v, r=0.02):
        """Keypoint at garment (u, v): xy from the frame, z from nearby cloth points."""
        near = np.hypot(uv[:, 0] - u, uv[:, 1] - v) < r
        z = float(np.median(zs[near])) if near.sum() >= 3 else float(np.median(zs))
        return np.r_[c0 + u * ex + v * ey, z]

    def cuff(sign):
        sel = (sign * uv[:, 0]) > (sign * (u_hi if sign > 0 else u_lo)) - 0.025
        m = uv[sel].mean(0) if sel.sum() else np.array([u_hi if sign > 0 else u_lo, 0.])
        return m

    lc, rc = cuff(-1), cuff(+1)
    chest_v = hem_v + CHEST_FRACTION * (shoulder_v - hem_v)
    kp = dict(left_sleeve=at(*lc), right_sleeve=at(*rc), left_hem=at(hl, hem_v), right_hem=at(hr, hem_v),
              left_shoulder=at(sl, shoulder_v), right_shoulder=at(sr, shoulder_v),
              left_chest=at(u_mid - CHEST_INWARD * 0.5 * (hr - hl), chest_v), right_chest=at(u_mid + CHEST_INWARD * 0.5 * (hr - hl), chest_v))
    yaw = math.atan2(ex[1], ex[0])
    q = S.axis_angle_quaternion([0, 0, 1], yaw)
    prof = dict(hem_width=float(hr - hl), span=float(u_hi - u_lo), height=float(shoulder_v - hem_v),
                sleeve_width={s: sleeve_width(uv, lc if s == 'left' else rc, np.array([sl if s == 'left' else sr, shoulder_v])) for s in ('left', 'right')})
    return dict(keypoints={k: v.tolist() for k, v in kp.items()}, root_quaternion_wxyz=q.tolist(),
                root_position=[float(c0[0]), float(c0[1]), S.TABLE_Z], frame=dict(origin=c0.tolist(), ex=ex.tolist(), ey=ey.tolist(), uv_centre=float(u_mid)),
                profile=prof)


def sleeve_width(uv, cuff_uv, shoulder_uv, back=(0.02, 0.04)):
    """Cloth width across the sleeve axis 2-4 cm in from the cuff (tube vs flat sleeve), metres."""
    a = shoulder_uv - cuff_uv; n = np.linalg.norm(a)
    if n < 1e-6: return None
    a = a / n; perp = np.array([-a[1], a[0]]); d = uv - cuff_uv
    al = d @ a; pe = d @ perp; sel = (al > back[0]) & (al < back[1])
    if sel.sum() < 5: return None
    return float(np.percentile(pe[sel], 97) - np.percentile(pe[sel], 3))


MAX_SPAN = 0.80
SIDE_MAX = 1.4



def flat_span(pts):
    xy = pts[:, :2] - pts[:, :2].mean(0); w, V = np.linalg.eigh(np.cov(xy.T)); u = xy @ V[:, np.argmax(w)]
    return float(np.percentile(u, 99.5) - np.percentile(u, 0.5))


def estimate(obs, prompts=('shirt', 'fabric'), guard=False, max_span=MAX_SPAN):
    from .segment import text_masks
    head = obs['vision']['cam_head']; rgb = head['color']; depth = head.get('depth')
    if depth is None: raise ValueError('obsd needs simulator depth (env_cfg arx_x5_depth)')
    cam = nominal_cameras(obs['state'])['cam_head']
    res = text_masks(rgb, prompts=prompts, min_score=0.2); cands = [r for p in prompts for r in (res.get(p) or [])]
    r, pts = pick_cloth(cands, cam, depth=depth, plausible=(lambda q: flat_span(q) < max_span) if guard else None)
    if r is None and guard: r, pts = pick_cloth(cands, cam, depth=depth)
    if r is None: raise ValueError('no cloth found in the head image')
    out = keypoints_from_points(pts); out['mask_score'] = float(r['score']); out['n_points'] = int(len(pts))
    return out


def side_extent(obs, frame, arm, prompts=('shirt', 'fabric'), half=None, side_max=SIDE_MAX):
    """Garment-frame extent of the cloth on one side of the body centre (for the sleeve-out check), metres."""
    from .segment import text_masks
    head = obs['vision']['cam_head']; depth = head.get('depth')
    if depth is None: return None, None
    cam = nominal_cameras(obs['state'])['cam_head']
    res = text_masks(head['color'], prompts=prompts, min_score=0.2); cands = [r for p in prompts for r in (res.get(p) or [])]
    ex = np.asarray(frame['ex']); ey = np.asarray(frame['ey']); c0 = np.asarray(frame['origin'])
    plausible = None
    if half is not None:
        plausible = lambda q: float(np.percentile(np.abs((q[:, :2] - c0) @ ex - frame['uv_centre']), 99)) < side_max * half
    r, pts = pick_cloth(cands, cam, depth=depth, plausible=plausible)
    if r is None: return None, None
    u = (pts[:, :2] - c0) @ ex - frame['uv_centre']; sgn = -1. if arm == 'left' else 1.
    su = sgn * u; ext = float(np.percentile(su, 99))
    far = pts[su > ext - 0.025, :2].mean(0)
    back = far - sgn * 0.035 * ex
    return ext, back.tolist()


def cloth_points(obs, prompts=('shirt', 'fabric'), guard=True, max_span=MAX_SPAN):
    from .segment import text_masks
    head = obs['vision']['cam_head']; depth = head.get('depth')
    if depth is None: return None
    cam = nominal_cameras(obs['state'])['cam_head']
    res = text_masks(head['color'], prompts=prompts, min_score=0.2); cands = [r for p in prompts for r in (res.get(p) or [])]
    r, pts = pick_cloth(cands, cam, depth=depth, plausible=(lambda q: flat_span(q) < max_span) if guard else None)
    return pts
