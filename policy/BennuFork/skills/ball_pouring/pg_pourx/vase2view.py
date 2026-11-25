"""vase_2view (switch, fork balls_f9b, default 0; MODEL-DEPTH PATH ONLY): the vase axis from silhouette bearings in the head view AND the wrist views of the plan frame (both hands at home look forward over the table, so the vase is often in one wrist camera for free)."""
import math
import numpy as np
import cv2
from pg_agent.camera_geometry import nominal_cameras
from . import obsd_perception as P

HEAD_SD = 0.0015
WRIST_SD = 0.0010
PRIOR_ALONG = 0.010
PRIOR_ACROSS = 0.003
MIN_ANGLE = 20.
MAX_RESID = 0.004
MAX_SHIFT = 0.025
MIN_PAIRS = 15
MAX_MID_SD = math.radians(2.0)


def _cloud(cam, depth):
    H, W = depth.shape; ys, xs = np.mgrid[0:H, 0:W]
    return P.pixel_points(cam, depth, ys.ravel(), xs.ravel()).reshape(H, W, 3)


def wrist_vase_mask(cam, depth, table_z, top_z, c0, rad=0.12):
    """Wrist pixels standing above the table within rad of the head estimate (largest connected part); fingers (< 12 cm) excluded."""
    Pw = _cloud(cam, depth); ok = np.isfinite(depth) & (depth > 0.12) & (depth < 1.5)
    m = ok & (Pw[..., 2] > table_z + 0.008) & (Pw[..., 2] < top_z + 0.03) & (np.hypot(Pw[..., 0] - c0[0], Pw[..., 1] - c0[1]) < rad)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n < 2: return None
    i = 1 + int(np.argmax(st[1:, 4]))
    return (lab == i) if st[i, 4] >= 400 else None


def head_vase_mask(cam, depth, table_z, c0, near=0.03):
    best = None
    for b in P.above_table_blobs(cam, depth, table_z):
        m = P.measure_vessel(cam, depth, b, table_z)
        if m and m.get('ok') and m['height'] > 0.10:
            d = float(np.linalg.norm(np.asarray(m['centre']) - c0))
            if best is None or d < best[0]: best = (d, b)
    return None if best is None or best[0] > near else best[1]


def _edges(mask, depth, margin=2, look=3):
    """Per row: left/right silhouette pixel (u +- 0.5, v), kept only where the pixel just outside is farther than the vase (true
    occluding contour) and not at the image border."""
    H, W = mask.shape; L = []; R = []
    for v in np.nonzero(mask.any(1))[0]:
        cols = np.nonzero(mask[v])[0]; a, b = int(cols[0]), int(cols[-1])
        if a > margin and a - look >= 0:
            out = depth[v, a - look]
            if not (np.isfinite(out) and out < depth[v, min(a + 1, W - 1)] + 0.01): L.append((a - 0.5, v))
        if b < W - 1 - margin and b + look < W:
            out = depth[v, b + look]
            if not (np.isfinite(out) and out < depth[v, max(b - 1, 0)] + 0.01): R.append((b + 0.5, v))
    return L, R


def view_bearing(cam, mask, depth):
    """(bearing rad, number of elevation pairs, sd of the per-pair bearings) or None."""
    L, R = _edges(mask, depth)
    if len(L) < MIN_PAIRS or len(R) < MIN_PAIRS: return None
    def ae(pts):
        pts = np.asarray(pts, float); _, d = P.pixel_rays(cam, pts[:, 0], pts[:, 1])
        return np.arctan2(d[:, 1], d[:, 0]), np.arcsin(np.clip(d[:, 2], -1., 1.))
    al, el = ae(L); ar, er = ae(R)
    o = np.argsort(er); er, ar = er[o], ar[o]
    sel = (el >= er[0]) & (el <= er[-1])
    if sel.sum() < MIN_PAIRS: return None
    a_r = np.interp(el[sel], er, np.unwrap(ar)); d = (al[sel] - a_r + np.pi) % (2 * np.pi) - np.pi
    mid = a_r + d / 2
    th = float(np.median(mid)); sd = float(np.std((mid - th + np.pi) % (2 * np.pi) - np.pi))
    return th, int(sel.sum()), sd


def view_lines(obs, cams, names, tz, top, c0, hd, info):
    lines = []
    for cn in names:
        if cn not in obs['vision'] or obs['vision'][cn].get('depth') is None: continue
        cam = cams[cn]; depth = P.depth_of(obs, cn)
        try:
            m = head_vase_mask(cam, depth, tz, c0) if cn == 'cam_head' else wrist_vase_mask(cam, depth, tz, top, c0)
            b = None if m is None else view_bearing(cam, m, depth)
        except Exception as exc:
            info['views'][cn] = dict(error=f'{type(exc).__name__}: {exc}'); continue
        if b is None: info['views'][cn] = dict(ok=False); continue
        th, n, sd = b; o = cam['camera_to_world'][:3, 3][:2]; nrm = np.array([-math.sin(th), math.cos(th)])
        ang = math.degrees(math.acos(min(1., abs(float(hd @ np.array([math.cos(th), math.sin(th)]))))))
        row = dict(ok=sd <= MAX_MID_SD, th=round(th, 5), pairs=n, sd_deg=round(math.degrees(sd), 3), off_mm=round(float((c0 - o) @ nrm) * 1000, 2),
                   ang=round(ang, 1))
        info['views'][cn] = row
        if row['ok'] and (cn == 'cam_head' or ang >= MIN_ANGLE): lines.append((cn, o, nrm, HEAD_SD if cn == 'cam_head' else WRIST_SD))
    return lines


def fuse(c0, hd, lines, info):
    """Least-squares axis from the bearing planes + the head estimate prior; None (reason in info) when a reject fires."""
    if not any(cn != 'cam_head' for cn, *_ in lines):
        info['reason'] = 'no clean wrist view'; return None
    hp = np.array([-hd[1], hd[0]])
    A = [hd / PRIOR_ALONG, hp / PRIOR_ACROSS]; y = [float(hd @ c0) / PRIOR_ALONG, float(hp @ c0) / PRIOR_ACROSS]
    for cn, o, nrm, s in lines: A.append(nrm / s); y.append(float(nrm @ o) / s)
    c = np.linalg.lstsq(np.array(A), np.array(y), rcond=None)[0]
    res = {cn: round(float((c - o) @ nrm) * 1000, 2) for cn, o, nrm, s in lines}
    shift = float(np.linalg.norm(c - c0))
    info.update(centre=[round(float(x), 4) for x in c], resid_mm=res, shift_mm=round(shift * 1000, 2))
    if max(abs(r) for r in res.values()) > MAX_RESID * 1000: info['reason'] = 'views disagree'; return None
    if shift > MAX_SHIFT: info['reason'] = 'shift too large'; return None
    return c


def head_dir(cams, c0):
    o = cams['cam_head']['camera_to_world'][:3, 3][:2]; return (c0 - o) / max(float(np.linalg.norm(c0 - o)), 1e-9)


def vase_centre_2view(obs, sc):
    v = sc.get('vase')
    if not v: return sc
    tz = float(sc['table_z']); c0 = np.asarray(v['centre'], float); top = float(v['top_z'])
    cams = nominal_cameras(obs['state']); info = dict(used=False, views={}); hd = head_dir(cams, c0)
    lines = view_lines(obs, cams, ('cam_head', 'cam_left_wrist', 'cam_right_wrist'), tz, top, c0, hd, info)
    info['head_line'] = [[round(float(x), 6) for x in np.r_[o, nrm, s]] for cn, o, nrm, s in lines if cn == 'cam_head']
    c = fuse(c0, hd, lines, info)
    if c is not None:
        info['used'] = True
        v = dict(v, centre=[float(c[0]), float(c[1])], head_centre=c0.tolist())
    return dict(sc, vase=dict(v, two_view=info))


LOOK_PHIS = tuple(range(10, 81, 5))
LOOK_MARGIN_PX = 70


def look_pose(arm, home, c0, tz, top, body_r, state):
    """Smallest base-axis turn phi of the idle arm (home pose rotated about its base's vertical axis) that puts the whole vase
    inside the wrist image with LOOK_MARGIN_PX to spare. Returns (pose7, phi_deg) or None."""
    from pg_agent import robot as S
    from pg_agent.rigid import rotation, quaternion
    home = np.asarray(home, float); b = S.BASE[arm][:2]
    pts = [np.r_[c0[0] + dx, c0[1] + dy, z] for z in (tz + 0.01, 0.5 * (tz + top), top) for dx, dy in ((body_r, 0), (-body_r, 0), (0, body_r), (0, -body_r))]
    for mag in LOOK_PHIS:
        for sgn in (1, -1):
            a = math.radians(sgn * mag); Rz = np.array([[math.cos(a), -math.sin(a), 0.], [math.sin(a), math.cos(a), 0.], [0., 0., 1.]])
            pos = np.r_[b + (Rz[:2, :2] @ (home[:2] - b)), home[2]]
            q = quaternion(Rz @ rotation(home[3:]))
            st = dict(state); st[f'{arm}_ee_pose'] = np.r_[pos, q].tolist()
            cam = nominal_cameras(st)[f'cam_{arm}_wrist']
            from pg_agent.camera_geometry import project
            uv, dz = project(cam, np.array(pts))
            if (dz > 0.15).all() and (uv[:, 0] > LOOK_MARGIN_PX).all() and (uv[:, 0] < 640 - LOOK_MARGIN_PX).all() and (uv[:, 1] > 10).all() and (uv[:, 1] < 470).all():
                return np.r_[pos, q], sgn * mag
    return None


class VaseLook:
    """Idle-arm look: 'go' (turn to the look pose) -> 'measure' (one frame) -> 'back' (home) -> 'done'."""

    def __init__(self, arm, home, pose, phi, c0, tz, top, head_line):
        from .motion import Path
        self.arm = arm; self.home = np.asarray(home, float); self.phi = phi; self.c0 = np.asarray(c0, float); self.tz = tz; self.top = top
        self.head_line = head_line; self.stage = 'go'; self.result = None; self.info = dict(phi=phi, views={})
        self.path = Path(arm, [(pose, 0.012, 0.01)], phase='observe', patience=3, ang_tol=3.)

    def step(self, obs):
        from .motion import Path
        if self.stage == 'go':
            r = self.path.step(obs)
            if isinstance(r, dict): return r
            self.info['reached'] = r; self.stage = 'measure'
        if self.stage == 'measure':
            cams = nominal_cameras(obs['state']); hd = head_dir(cams, self.c0)
            lines = [('cam_head', np.array(l[:2]), np.array(l[2:4]), l[4]) for l in self.head_line]
            lines += view_lines(obs, cams, (f'cam_{self.arm}_wrist',), self.tz, self.top, self.c0, hd, self.info)
            self.result = fuse(self.c0, hd, lines, self.info)
            self.info['used'] = self.result is not None
            self.path = Path(self.arm, [(self.home, 0.012, 0.01)], phase='home', patience=3, ang_tol=3.); self.stage = 'back'
        if self.stage == 'back':
            r = self.path.step(obs)
            if isinstance(r, dict): return r
            self.info['back'] = r; self.stage = 'done'
        return None


class VasePassive:
    def __init__(self, c0, tz, top, head_line):
        self.c0 = np.asarray(c0, float); self.tz = tz; self.top = top
        self.head = [('cam_head', np.array(l[:2]), np.array(l[2:4]), l[4]) for l in head_line]
        self.lines = []; self.info = dict(frames=0, lines=0, used=False); self.result = None

    def update(self, obs, arm, step):
        cams = nominal_cameras(obs['state']); hd = head_dir(cams, self.c0); info = dict(views={})
        new = view_lines(obs, cams, (f'cam_{arm}_wrist',), self.tz, self.top, self.c0, hd, info)
        self.info['frames'] += 1
        if not new: return None
        self.lines += [(f'{cn}@{step}', o, nrm, s) for cn, o, nrm, s in new]; self.info['lines'] = len(self.lines)
        finfo = dict(views={}); c = fuse(self.c0, hd, self.head + self.lines, finfo)
        self.info.update({k: finfo.get(k) for k in ('centre', 'shift_mm', 'reason')}, resid_mm=finfo.get('resid_mm'), last_view=info['views'])
        if c is None: return None
        self.result = c; self.info['used'] = True; return c
