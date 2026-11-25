import math
import time
import numpy as np
import cv2
from pg_agent.camera_geometry import nominal_cameras
from pg_agent.rigid import rotation
from pg_agent import robot as S

PINCH = np.array([0.0, 0.0095, -0.0248])
TPL = dict(ring_cx=0.00000, ring_cz=-0.00030, ring_r=0.01005, ring_top=0.00490, ring_bot=-0.00500, sh_x0=-0.00250, sh_x1=0.00250, tip_z=-0.05275, sh_z1=-0.00900, sh_top=0.00240, sh_bot=-0.00275, th_x1=0.01275, th1_z0=-0.03800, th1_z1=-0.03450, th2_z0=-0.04650, th2_z1=-0.04550, th_top=0.00220)


def _parts(tp):
    sh = dict(x=(tp['sh_x0'], tp['sh_x1']), z=(tp['tip_z'], tp['sh_z1']), y=(tp['sh_bot'], tp['sh_top']))
    th = [dict(x=(tp['sh_x1'], tp['th_x1']), z=(tp['th1_z0'], tp['th1_z1']), y=(tp['sh_bot'], tp['th_top'])),
          dict(x=(tp['sh_x1'], tp['th_x1']), z=(tp['th2_z0'], tp['th2_z1']), y=(tp['sh_bot'], tp['th_top']))]
    return (tp['ring_cx'], tp['ring_cz']), tp['ring_r'], (tp['ring_bot'], tp['ring_top']), sh, th


def _box(x, y, z):
    xs, ys, zs = np.meshgrid(x, y, z, indexing='ij')
    c = np.c_[xs.ravel(), ys.ravel(), zs.ravel()]
    faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [c[f] for f in faces]


def key_faces(mirror=False, parts=('ring', 'blade'), tpl=None):
    """Polygons (list of Nx3 arrays, key frame) whose union is the key's solid (or the chosen parts: 'ring', 'blade' =
    shaft + teeth, 'tip' = the shaft beyond A's fingertips (z < -36 mm) + teeth)."""
    RING_C, RING_R, RING_Y, SHAFT, TEETH = _parts(tpl or TPL)
    out = []
    if 'ring' not in parts: a = np.zeros(0)
    else: a = None
    a = np.linspace(0, 2 * np.pi, 49)[:-1] if a is None else a
    for y in (RING_Y if len(a) else ()):
        out.append(np.c_[RING_C[0] + RING_R * np.cos(a), np.full(len(a), y), RING_C[1] + RING_R * np.sin(a)])
    for i in range(len(a)):
        j = (i + 1) % len(a); p = [(a[i], RING_Y[0]), (a[j], RING_Y[0]), (a[j], RING_Y[1]), (a[i], RING_Y[1])]
        out.append(np.array([[RING_C[0] + RING_R * math.cos(t), y, RING_C[1] + RING_R * math.sin(t)] for t, y in p]))
    if 'blade' in parts:
        for b in [SHAFT] + TEETH: out += _box(b['x'], b['y'], b['z'])
    elif 'tip' in parts:
        for b in [dict(SHAFT, z=(SHAFT['z'][0], -0.036))] + TEETH: out += _box(b['x'], b['y'], b['z'])
    if mirror:
        out = [f * [-1, 1, 1] for f in out]
    return out


def hand_to_key_R(d):
    """Key axes (columns) in hand coordinates for droop d (rad)."""
    c, s = math.cos(d), math.sin(d)
    return np.array([[0., -c, s], [-1., 0., 0.], [0., -s, -c]])


def key_to_world(state, arm, d, slide=0.0):
    """4x4 key-frame -> world for droop d (rad) and a slide of the pinch along the key (m)."""
    p = np.asarray(state[f'{arm}_ee_pose'], float); RA = rotation(p[3:]); t = S.tcp_position(p)
    R = RA @ hand_to_key_R(d); pin = PINCH + [0, 0, slide]
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t - R @ pin
    return T


def _project(cam, P):
    W2C = np.linalg.inv(cam['camera_to_world']); pc = P @ W2C[:3, :3].T + W2C[:3, 3]
    z = pc[:, 2]; uv = (pc[:, :2] / np.maximum(z, 1e-6)[:, None]) * [cam['K'][0, 0], cam['K'][1, 1]] + [cam['K'][0, 2], cam['K'][1, 2]]
    return uv, z


def render(cam, T, faces, shape=(480, 640), scale=1):
    m = np.zeros((shape[0] * scale, shape[1] * scale), np.uint8)
    for f in faces:
        P = f @ T[:3, :3].T + T[:3, 3]; uv, z = _project(cam, P)
        if (z < 0.02).any(): continue
        cv2.fillPoly(m, [np.round((uv + 0.5) * scale * 4 - 2).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=2)
    return m.astype(bool)


def chamfer_map(rgb, scale=2, cap=6., drop=None):
    """Distance (in output pixels, capped) to the nearest Canny edge of the image upsampled `scale` times; edges inside
    the bool mask `drop` (native resolution) are removed first."""
    g = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC); g = cv2.GaussianBlur(g, (0, 0), 0.8 * scale)
    e = cv2.Canny(g, 20, 50)
    if drop is not None:
        e[cv2.resize(drop.astype(np.uint8), (e.shape[1], e.shape[0]), interpolation=cv2.INTER_NEAREST) > 0] = 0
    d = cv2.distanceTransform((e == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return np.minimum(d, cap * scale)


def score_chamfer(Dm, occ, cam, T, faces, scale=2, roi_faces=None):
    """Negative mean distance (px) from the rendered silhouette boundary to image edges (higher = better). With roi_faces
    only the part of the FULL silhouette's boundary inside the (dilated) render of roi_faces counts - no artificial cut
    edge where a partial model ends."""
    m = render(cam, T, faces, scale=scale)
    if m.sum() < 30 * scale * scale: return None
    bd = m & ~cv2.erode(m.astype(np.uint8), _K3).astype(bool)
    if roi_faces is not None:
        roi = cv2.dilate(render(cam, T, roi_faces, scale=scale).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        bd &= roi
    if occ is not None: bd &= ~occ
    if bd.sum() < 25 * scale: return None
    return -float(Dm[bd].mean()) / scale


def gripper_mask(state, cam, shape=(480, 640)):
    """Image region of both grippers' FINGERS (the finger boxes of pg_insertx scene.robot_mask in the wrist frame), filled
    convex hulls of the projected box samples in front of the camera. (The palm box contains the wrist camera itself and
    projects over the whole view.)"""
    m = np.zeros(shape, np.uint8)
    for a in ('left', 'right'):
        pose = np.asarray(state[f'{a}_ee_pose'], float); R = rotation(pose[3:])
        gap = 0.088 * float(np.clip(state[f'{a}_ee_joint_state'][0], 0., 1.))
        boxes = []
        for sg in (1., -1.):
            y0, y1 = 0.5 * gap - 0.004, 0.5 * gap + 0.030
            ys = (y0, y1) if sg > 0 else (-y1, -y0)
            boxes += [((0.06, 0.125), ys, (-0.036, 0.036)), ((0.125, 0.165), ys, (-0.015, 0.015))]
        for bx in boxes:
            g = np.stack(np.meshgrid(*[np.linspace(lo, hi, 7) for lo, hi in bx], indexing='ij'), -1).reshape(-1, 3)
            P = g @ R.T + pose[:3]; uv, z = _project(cam, P); ok = z > 0.015
            if ok.sum() < 4: continue
            hull = cv2.convexHull(np.clip(uv[ok], -4000, 4000).astype(np.float32))
            cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
    return m.astype(bool)


def edge_map(rgb):
    f = cv2.GaussianBlur(np.asarray(rgb, np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    g = np.sqrt((gx ** 2 + gy ** 2).sum(-1))
    return cv2.GaussianBlur(g, (0, 0), 1.0)


_K3 = np.ones((3, 3), np.uint8)


def score_cam(E, occ, cam, T, faces):
    m = render(cam, T, faces)
    if m.sum() < 30: return None
    bd = m & ~cv2.erode(m.astype(np.uint8), _K3).astype(bool)
    vis = bd & ~occ
    if vis.sum() < 25: return None
    return float(E[vis].mean())


def estimate_droop(obs, arm, cams=None, occlusion=True, d_range=(-10., 40., 0.5), slides=(-0.003, -0.0015, 0., 0.0015, 0.003), mirrors=(False, True)):
    """Droop (deg) of the key held by `arm` (A)."""
    st = {k: np.asarray(v, float) for k, v in obs['state'].items()}
    B = 'right' if arm == 'left' else 'left'
    cams = cams or (f'cam_{arm}_wrist', f'cam_{B}_wrist')
    C = nominal_cameras(st)
    ds = np.arange(d_range[0], d_range[1] + 1e-9, d_range[2])
    pre = {}
    for c in cams:
        if c not in obs['vision']: continue
        pre[c] = (edge_map(obs['vision'][c]['color']), gripper_mask(st, C[c]) if occlusion else np.zeros((480, 640), bool))
    if not pre: return None
    facesets = {mi: key_faces(mi) for mi in mirrors}
    table = {}
    for mi in mirrors:
        for sl in slides:
            for d in ds:
                T = key_to_world(st, arm, math.radians(d), sl)
                table[(mi, sl, d)] = {c: score_cam(E, occ, C[c], T, facesets[mi]) for c, (E, occ) in pre.items()}
    norm = {}
    for c in pre:
        v = [s[c] for s in table.values() if s[c] is not None]
        norm[c] = float(np.median(v)) if v else None
    best = None; curve = {}
    for k, s in table.items():
        vals = [s[c] / norm[c] for c in pre if s[c] is not None and norm[c]]
        if not vals: continue
        tot = float(np.mean(vals)); curve[k] = tot
        if best is None or tot > best[0]: best = (tot, k)
    if best is None: return None
    tot, (mi, sl, d) = best
    return dict(droop=float(d), slide=float(sl), mirror=bool(mi), score=tot,
                per_cam={c: table[(mi, sl, d)][c] for c in pre}, curve=curve)


def key_to_world3(state, arm, d, slide=0.0, shift=0.0):
    """As key_to_world plus `shift`: the key sits this much further from A's fingertips along its face normal (m)."""
    p = np.asarray(state[f'{arm}_ee_pose'], float); RA = rotation(p[3:]); t = S.tcp_position(p)
    R = RA @ hand_to_key_R(d); pin = PINCH + [0, shift, slide]
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t - R @ pin
    return T


def estimate_pose(obs, arm, cams=None, coarse=dict(d=(-10., 40., 2.), slide=(-0.006, 0.006, 0.0015), shift=(-0.001, 0.003, 0.001)),
                  n_seeds=3):
    """Droop (deg) + the key's slide / shift in A's pads, from the wrist cameras' RGB only."""
    st = {k: np.asarray(v, float) for k, v in obs['state'].items()}
    B = 'right' if arm == 'left' else 'left'
    cams = cams or (f'cam_{arm}_wrist', f'cam_{B}_wrist')
    C = nominal_cameras(st); fa = key_faces(); tip = key_faces(parts=('tip',))
    views = []
    for c in cams:
        if c not in obs['vision']: continue
        rgb = obs['vision'][c]['color']
        views.append((C[c], {1: chamfer_map(rgb, scale=1), 2: chamfer_map(rgb, scale=2)}, tip if c == f'cam_{arm}_wrist' else None))
    if not views: return None

    def J(d, sl, sh, scale):
        T = key_to_world3(st, arm, math.radians(d), sl, sh); v = []
        for cam, Dm, roi in views:
            s = score_chamfer(Dm[scale], None, cam, T, fa, scale=scale, roi_faces=roi)
            if s is None: return None
            v.append(s)
        return float(np.mean(v))
    grid = []
    rng = lambda a: np.arange(a[0], a[1] + 1e-9, a[2])
    for d in rng(coarse['d']):
        for sl in rng(coarse['slide']):
            for sh in rng(coarse['shift']):
                v = J(d, sl, sh, 1)
                if v is not None: grid.append((v, d, sl, sh))
    if not grid: return None
    grid.sort(reverse=True); best = None
    for v0, d, sl, sh in grid[:n_seeds]:
        x = [d, sl, sh]; fx = J(*x, 2)
        if fx is None: continue
        for steps in ((1.0, 0.00075, 0.0005), (0.5, 0.0004, 0.00025), (0.25, 0.0002, 0.00025)):
            moved = True
            while moved:
                moved = False
                for i in range(3):
                    for sg in (1, -1):
                        y = list(x); y[i] += sg * steps[i]
                        if not (-12 <= y[0] <= 45 and abs(y[1]) <= 0.008 and -0.002 <= y[2] <= 0.004): continue
                        fy = J(*y, 2)
                        if fy is not None and fy > fx + 1e-4: x, fx, moved = y, fy, True; break
                    if moved: break
        if best is None or fx > best[0]: best = (fx, x)
    if best is None: return None
    fx, (d, sl, sh) = best
    return dict(droop=float(d), slide=float(sl), shift=float(sh), score=fx, n_views=len(views))


class _View:
    """One wrist camera: chamfer maps of a crop around every key pose the search can reach (computed once per frame)."""

    def __init__(self, cam, rgb, roi, corners_w, drop=None):
        uv, z = _project(cam, corners_w); uv = uv[z > 0.02]
        H, W = np.asarray(rgb).shape[:2]
        self.ok = len(uv) > 0
        if not self.ok: return
        x0, y0 = np.floor(uv.min(0) - 10).astype(int); x1, y1 = np.ceil(uv.max(0) + 10).astype(int)
        self.x0, self.y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W), min(y1, H)
        self.ok = x1 - self.x0 > 20 and y1 - self.y0 > 20
        if not self.ok: return
        crop = np.asarray(rgb)[self.y0:y1, self.x0:x1]
        dc = None if drop is None else drop[self.y0:y1, self.x0:x1]
        self.Dm = {s: chamfer_map(crop, scale=s, drop=dc).astype(np.float32) for s in (1, 2)}
        self.shape = crop.shape[:2]; self.cam = cam; self.roi = roi
        W2C = np.linalg.inv(cam['camera_to_world']); self.R, self.t = W2C[:3, :3], W2C[:3, 3]
        self.K = cam['K']

    def _fill(self, parts_w, scale):
        """parts_w: list of (N, 3) world points, one CONVEX part each (ring cylinder, boxes): the silhouette of a convex
        solid is the convex hull of its projected vertices, so one fill per part."""
        m = np.zeros((self.shape[0] * scale, self.shape[1] * scale), np.uint8)
        P = np.concatenate(parts_w) @ self.R.T + self.t
        if (P[:, 2] < 0.02).any(): return None
        uv = P[:, :2] / P[:, 2:3] * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2] - self.x0, self.K[1, 2] - self.y0]
        q = np.round((uv + 0.5) * scale * 16 - 8).astype(np.int32); i = 0
        for p in parts_w:
            h = cv2.convexHull(q[i:i + len(p)]); i += len(p)
            cv2.fillConvexPoly(m, h, 1, lineType=cv2.LINE_8, shift=4)
        return m

    def score(self, faces_w, roi_w, scale):
        m = self._fill(faces_w, scale)
        if m is None: return None
        bd = m - cv2.erode(m, _K3)
        if roi_w is not None:
            r = self._fill(roi_w, scale)
            if r is None: return None
            bd &= cv2.dilate(r, _K5)
        n = cv2.countNonZero(bd)
        if n < 25 * scale: return None
        return -cv2.mean(self.Dm[scale], mask=bd)[0] / scale


_K5 = np.ones((5, 5), np.uint8)
KEY_IN_HAND_SCORE_A = -2.6
KEY_IN_HAND_SCORE = -2.4
AMBIG_DSCORE = 0.15
OPEN_A = (0.012, 0.035)
OPEN_B = (0.05, 0.14)
HEAD_W_B = float(__import__('os').environ.get('KG_HEAD_W_B', 1.0))
HEAD_DROP = False


def _score_blade_visible(view, full_w, ring_w, blade_w, scale, min_px=20):
    """Grasp B (key seen nearly end-on): the full-silhouette chamfer cannot tell a key whose shaft hides behind the ring
    from the true one (the missing shaft costs nothing). Second term: the blade's own boundary OUTSIDE the ring's
    silhouette must exist and lie on image edges; too few such pixels = maximum distance."""
    sfull = view.score(full_w, None, scale)
    b = view._fill(blade_w, scale); r = view._fill(ring_w, scale)
    if sfull is None or b is None or r is None: return None
    bd = (b - cv2.erode(b, _K3)) & (1 - cv2.dilate(r, _K3))
    n = cv2.countNonZero(bd)
    cap = float(view.Dm[scale].max()) / scale
    sb = -cap if n < min_px * scale else -cv2.mean(view.Dm[scale], mask=bd)[0] / scale
    return 0.5 * (sfull + sb)


def _convex_parts(parts=('ring', 'blade'), tpl=None):
    """The key as convex pieces (vertex sets, key frame): ring cylinder (two 48-gon caps), shaft box, two teeth boxes;
    'tip' = the shaft beyond A's fingertips (z < -36 mm) + teeth."""
    RING_C, RING_R, RING_Y, SHAFT, TEETH = _parts(tpl or TPL); out = []
    if 'ring' in parts:
        a = np.linspace(0, 2 * np.pi, 49)[:-1]
        out.append(np.concatenate([np.c_[RING_C[0] + RING_R * np.cos(a), np.full(48, y), RING_C[1] + RING_R * np.sin(a)] for y in RING_Y]))
    boxes = ([SHAFT] if 'blade' in parts else [dict(SHAFT, z=(SHAFT['z'][0], -0.036))] if 'tip' in parts else []) + \
        (TEETH if ('blade' in parts or 'tip' in parts) else [])
    for b in boxes:
        out.append(np.stack(np.meshgrid(b['x'], b['y'], b['z'], indexing='ij'), -1).reshape(-1, 3))
    return out


_FA = None


def key_to_world_B(state, arm, lean, slide=0.0055, shift=0.0, flip=False):
    p = np.asarray(state[f'{arm}_ee_pose'], float); RB = rotation(p[3:]); t = S.tcp_position(p)
    c, s = math.cos(lean), math.sin(lean)
    kz = np.array([-c, 0., s]); ky = np.array([0., 1., 0.]); kx = np.cross(ky, kz)
    R = np.c_[kx, ky, kz]
    if flip: R = R @ np.diag([-1., -1., 1.])
    R = RB @ R; pin = np.array([shift, 0.0002, slide])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t - R @ pin
    return T


def lean_of(state, arm, T):
    RB = rotation(np.asarray(state[f'{arm}_ee_pose'], float)[3:]); kz = RB.T @ T[:3, 2]
    return float(np.degrees(np.arctan2(kz[2], -kz[0])))


class KeyTracker:
    """Droop of the key in A's pads (+ its slide / shift), from the wrist cameras' RGB, one call per decision."""

    def __init__(self, arm, cams=None, grasp='A'):
        """grasp 'A': `arm` pinches the shaft (droop about its closing axis; parameters droop, slide, shift);
        grasp 'B': `arm` holds the ring after the handover (lean about its hand y axis; parameters lean, slide, shift; the
        flip from the teeth facing B's camera); views = B's wrist (full silhouette + the blade outside the ring) + head;
        successive calls are combined (see _update_b)."""
        global _FA
        if _FA is None: _FA = (_convex_parts(), _convex_parts(('tip',)), _convex_parts(('blade',)), _convex_parts(('ring',)))
        self.arm = arm; self.B = 'right' if arm == 'left' else 'left'; self.grasp = grasp
        if grasp == 'A':
            self.cams = cams or (f'cam_{arm}_wrist', f'cam_{self.B}_wrist')
            self.full_rng = ((-10., 40.), (-0.006, 0.006), (-0.001, 0.003)); self.trk = (5., 0.003, 0.0015)
            self.box = ((-12., 45.), (-0.008, 0.008), (-0.002, 0.004))
        else:
            self.cams = cams or (f'cam_{arm}_wrist', 'cam_head')
            self.full_rng = ((-40., 40.), (0.002, 0.010), (-0.003, 0.003)); self.trk = (6., 0.002, 0.0015)
            self.box = ((-50., 50.), (0.0, 0.012), (-0.004, 0.004))
        self.prev = None; self.flip = None; self.looks = []; self.max_looks = 3

    def _T(self, st, d, sl, sh, flip=False):
        if self.grasp == 'A': return key_to_world3(st, self.arm, math.radians(d), sl, sh)
        return key_to_world_B(st, self.arm, math.radians(d), sl, sh, flip)

    def _views(self, st, obs, rng):
        C = nominal_cameras(st)
        tp = TPL; xm = max(tp['th_x1'], tp['ring_r']) + 0.001; ym = max(-tp['ring_bot'], tp['ring_top'])
        bb = np.array([[x, y, z] for x in (-xm, xm) for y in (-ym, ym)
                                 for z in (tp['tip_z'] - 0.001, tp['ring_cz'] + tp['ring_r'] + 0.001)])
        cw = []
        for d in np.linspace(rng[0][0], rng[0][1], 5):
            for sl in rng[1]:
                for sh in rng[2]:
                    T = self._T(st, d, sl, sh); cw.append(bb @ T[:3, :3].T + T[:3, 3])
        cw = np.concatenate(cw); V = []
        for c in self.cams:
            if c not in obs['vision']: continue
            drop = cv2.dilate(gripper_mask(st, C[c]).astype(np.uint8), _K3).astype(bool) if HEAD_DROP and self.grasp == 'B' and c == 'cam_head' else None
            v = _View(C[c], obs['vision'][c]['color'], self.grasp == 'A' and c == f'cam_{self.arm}_wrist', cw, drop)
            if v.ok:
                v.own = c == f'cam_{self.arm}_wrist'
                V.append(v)
        return V

    def update(self, obs, coarse_step=(2.5, 0.002, 0.00134), n_seeds=4):

        t0 = time.time(); st = {k: np.asarray(v, float) for k, v in obs['state'].items()}
        full, tip, blade, ring = _FA; roi_parts = tip if self.grasp == 'A' else blade
        bx = self.box
        if self.prev is None:
            rng = self.full_rng
        else:
            d0, s0, h0 = self.prev; a, b, c = self.trk
            rng = ((d0 - a, d0 + a), (max(s0 - b, bx[1][0]), min(s0 + b, bx[1][1])), (max(h0 - c, bx[2][0]), min(h0 + c, bx[2][1])))
        if self.grasp == 'B':
            return self._update_b(st, obs, (2.5, 0.002, 0.00134), n_seeds, t0)
        V = self._views(st, obs, rng)
        if not V: return None
        r = self._search([(st, V, False)], rng, coarse_step, n_seeds, full, roi_parts)
        if r is None: self.prev = None; return None
        fx, x = r; self.prev = tuple(x)
        return dict(droop=float(x[0]), slide=float(x[1]), shift=float(x[2]), score=fx, n_views=len(V),
                    key_in_hand=bool(fx > KEY_IN_HAND_SCORE_A and OPEN_A[0] <= float(st[f'{self.arm}_ee_joint_state'][0]) <= OPEN_A[1]),
                    seconds=time.time() - t0)

    def _update_b(self, st, obs, coarse_step, n_seeds, t0):
        """B: the key's pose in B's hand stays put between looks while the hand turns (untilt) - one look leaves lean and
        slide nearly interchangeable (B's camera looks along the key), two looks from hand poses a few degrees apart pin
        them (8 align episodes: 1 look p90 5 deg, 2 looks p90 1.3, 3 looks p90 0.8). Every call adds this look; the
        estimate uses the last max_looks looks jointly (full search on each call: the first look may be in a wrong basin)."""
        full, tip, blade, ring = _FA
        V = self._views(st, obs, self.full_rng)
        if not V: return None
        cam = nominal_cameras(st)[f'cam_{self.arm}_wrist']; o = cam['camera_to_world'][:3, 3]
        T0 = self._T(st, 0., 0.0055, 0.); fl = bool(np.dot(T0[:3, 0], o - T0[:3, 3]) < 0)
        look = (st, V, fl); self.looks = (self.looks + [look])[-self.max_looks:]
        rng, cs = self.full_rng, coarse_step
        grid = [(d, sl, sh) for d in np.arange(rng[0][0], rng[0][1] + 1e-9, cs[0])
                for sl in np.arange(rng[1][0], rng[1][1] + 1e-9, cs[1]) for sh in np.arange(rng[2][0], rng[2][1] + 1e-9, cs[2])]
        J1 = self._J([look], full, blade, 1)
        self._coarse = getattr(self, '_coarse', {})
        self._coarse[id(V)] = np.array([np.nan if (v := J1(*g)) is None else v for g in grid])
        live = {id(lk[1]) for lk in self.looks}; self._coarse = {k: v for k, v in self._coarse.items() if k in live}
        tot = np.mean([self._coarse[id(lk[1])] for lk in self.looks], 0)
        order = [i for i in np.argsort(-np.nan_to_num(tot, nan=-1e9)) if np.isfinite(tot[i])][:n_seeds]
        if not order: return None
        J2 = self._J(self.looks, full, blade, 2)
        r = self._refine([list(grid[i]) for i in order], J2, rng)
        if r is None: return None
        fx, x = r; self.prev = tuple(x)
        far = [i for i in np.argsort(-np.nan_to_num(tot, nan=-1e9)) if np.isfinite(tot[i]) and abs(grid[i][0] - x[0]) >= 10.][:2]
        alt = self._refine([list(grid[i]) for i in far], J2, rng) if far else None
        ambiguous = bool(alt is not None and abs(alt[1][0] - x[0]) >= 8. and alt[0] > fx - AMBIG_DSCORE)
        return dict(lean=float(x[0]), slide=float(x[1]), shift=float(x[2]), flip=fl, score=fx, n_looks=len(self.looks),
                    key_in_hand=bool(fx > KEY_IN_HAND_SCORE and OPEN_B[0] <= float(st[f'{self.arm}_ee_joint_state'][0]) <= OPEN_B[1]), at_bound=bool(abs(x[0]) > self.full_rng[0][1] - 3.),
                    ambiguous=ambiguous, alt_lean=None if alt is None else float(alt[1][0]), alt_score=None if alt is None else alt[0],
                    seconds=time.time() - t0)

    def reset_looks(self):
        """Forget earlier looks (call when the key may have moved in B's pads, e.g. after a re-grasp or a hard contact)."""
        self.looks = []; self.prev = None

    def _J(self, looks, full, roi_parts, scale):
        ring = _FA[3]

        def J(d, sl, sh):
            v = []
            for st, V, flip in looks:
                T = self._T(st, d, sl, sh, flip); R, t = T[:3, :3], T[:3, 3]
                fw = [f @ R.T + t for f in full]; tw = [f @ R.T + t for f in roi_parts]
                for vw in V:
                    if self.grasp == 'B' and vw.own:
                        s = _score_blade_visible(vw, fw, [f @ R.T + t for f in ring], tw, scale)
                    else:
                        s = vw.score(fw, tw if vw.roi else None, scale)
                    if s is None: return None
                    w = (HEAD_W_B if not vw.own else 1. / len(looks)) if self.grasp == 'B' else 1.
                    v.append((s, w))
            return float(sum(s * w for s, w in v) / sum(w for _, w in v))
        return J

    def _refine(self, seeds, J, rng):
        best = None
        for x in seeds:
            fx = J(*x)
            if fx is None: continue
            for steps in ((1.0, 0.001, 0.0005), (0.5, 0.0005, 0.00025), (0.25, 0.00025, 0.00025)):
                moved = True
                while moved:
                    moved = False
                    for i in range(3):
                        for sg in (1, -1):
                            y = list(x); y[i] += sg * steps[i]
                            if not (rng[0][0] - 1 <= y[0] <= rng[0][1] + 1 and rng[1][0] <= y[1] <= rng[1][1] and rng[2][0] <= y[2] <= rng[2][1]):
                                continue
                            fy = J(*y)
                            if fy is not None and fy > fx + 1e-4: x, fx, moved = y, fy, True; break
                        if moved: break
            if best is None or fx > best[0]: best = (fx, x)
        return best

    def _search(self, looks, rng, coarse_step, n_seeds, full, roi_parts):
        """Coarse grid at native resolution (or the previous estimate when tracking), then _refine at 2x."""
        J1 = self._J(looks, full, roi_parts, 1)
        if self.prev is None:
            cand = []
            for d in np.arange(rng[0][0], rng[0][1] + 1e-9, coarse_step[0]):
                for sl in np.arange(rng[1][0], rng[1][1] + 1e-9, coarse_step[1]):
                    for sh in np.arange(rng[2][0], rng[2][1] + 1e-9, coarse_step[2]):
                        v = J1(d, sl, sh)
                        if v is not None: cand.append((v, [d, sl, sh]))
            cand.sort(key=lambda c: -c[0]); seeds = [c[1] for c in cand[:n_seeds]]
        else:
            seeds = [list(self.prev)]
        return self._refine(seeds, self._J(looks, full, roi_parts, 2), rng)



def key_pose(state, arm, res, grasp='A'):
    """4x4 key frame -> world for a KeyTracker result (grasp 'A': `arm` pinches the shaft; 'B': `arm` holds the ring)."""
    st = {k: np.asarray(v, float) for k, v in state.items()}
    if grasp == 'A': return key_to_world3(st, arm, math.radians(res['droop']), res['slide'], res['shift'])
    return key_to_world_B(st, arm, math.radians(res['lean']), res['slide'], res['shift'], res['flip'])
