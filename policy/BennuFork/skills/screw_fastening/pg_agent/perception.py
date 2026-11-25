"""Observation-only 3D perception for the general agent: SAM 3 text masks x estimated depth -> world-frame object point clouds."""
import base64, json, os, subprocess, threading, uuid
import numpy as np
from .paths import ROOT, DATA
from .camera_geometry import nominal_cameras
from . import segment

DEPTH_PY = str(ROOT / 'envs/da3s/bin/python')
CAMS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
_dproc = None; _dlock = threading.Lock()


def _start_depth():
    global _dproc
    if _dproc is not None and _dproc.poll() is None: return _dproc
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('PG_SAM_GPU', '0'), PYTHONNOUSERSITE='1',
               HF_ENDPOINT=os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com'))
    _dproc = subprocess.Popen([DEPTH_PY, '-I', str(ROOT / 'pg_agent/depth_worker.py')], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=open(DATA / 'reports/depth_worker.log', 'a'), text=True, bufsize=1, env=env)
    while True:
        line = _dproc.stdout.readline()
        if not line: raise RuntimeError('depth worker failed to start (see pg_agent_data/reports/depth_worker.log)')
        try: ready = json.loads(line)
        except ValueError: continue
        if ready.get('ready'): return _dproc


def depth_maps(images, cams, process_res=504):
    """Metric depth (m, along the optical axis) for each image, using the given nominal cameras as known poses."""
    K = np.stack([cams[n]['K'] for n in images]); w2c = np.stack([np.linalg.inv(cams[n]['camera_to_world']) for n in images])
    req = dict(request_id=uuid.uuid4().hex, process_res=process_res, intrinsics=K.tolist(), extrinsics=w2c.tolist() if len(images) >= 3 else None,
               images=[dict(rgb=base64.b64encode(np.ascontiguousarray(images[n], np.uint8).tobytes()).decode(), shape=list(images[n].shape)) for n in images])
    with _dlock:
        p = _start_depth(); p.stdin.write(json.dumps(req) + '\n'); p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line: raise RuntimeError('depth worker died')
            try: resp = json.loads(line)
            except ValueError: continue
            if resp.get('request_id') == req['request_id'] or resp.get('error'): break
    if resp.get('error'): raise RuntimeError(resp['error'])
    H, W = resp['shape']; dec = lambda s: np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32).reshape(H, W)
    return {n: dict(depth=dec(d), conf=dec(c)) for n, d, c in zip(images, resp['depth'], resp['conf'])}


def erode(mask, r=2):
    """Binary erosion by r px (depth at mask edges mixes object and background -> 'flying' points)."""
    m = mask.copy()
    for _ in range(r):
        m = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    return m if m.sum() >= 30 else mask


def clean_points(pts, k=3.0):
    """Drop statistical outliers per axis (median +- k * MAD)."""
    if len(pts) < 30: return pts
    med = np.median(pts, 0); mad = np.median(np.abs(pts - med), 0) * 1.4826 + 1e-4
    return pts[np.all(np.abs(pts - med) <= k * mad + 0.01, 1)]


def backproject(cam, depth, mask=None, stride=1):
    """World points for the pixels in mask (OpenCV convention, depth along +Z of the camera)."""
    H, W = depth.shape; ys, xs = np.mgrid[0:H:stride, 0:W:stride]
    if mask is not None: mask = erode(mask)
    sel = np.ones_like(xs, bool) if mask is None else mask[::stride, ::stride]
    u = xs[sel].astype(float); v = ys[sel].astype(float); z = depth[::stride, ::stride][sel].astype(float)
    K = cam['K']; x = (u - K[0, 2]) / K[0, 0] * z; y = (v - K[1, 2]) / K[1, 1] * z
    pc = np.c_[x, y, z, np.ones_like(z)] @ cam['camera_to_world'].T
    return pc[:, :3]


def fit_depth_scale(cam, depth, table_mask, table_z, stride=4):
    H, W = depth.shape; ys, xs = np.mgrid[0:H:stride, 0:W:stride]; sel = table_mask[::stride, ::stride]
    u = xs[sel].astype(float); v = ys[sel].astype(float); z = depth[::stride, ::stride][sel].astype(float)
    if len(z) < 50: return None
    K = cam['K']; T = cam['camera_to_world']
    ray_cam = np.c_[(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)]
    d = ray_cam @ T[:3, :3].T; t = (table_z - T[2, 3]) / d[:, 2]
    ok = (t > 0) & (z > 1e-4)
    if ok.sum() < 50: return None
    r = t[ok] / z[ok]; lo, hi = np.percentile(r, [10, 90]); keep = (r >= lo) & (r <= hi)
    A = np.c_[z[ok][keep], np.ones(keep.sum())]; a, b = np.linalg.lstsq(A, t[ok][keep], rcond=None)[0]
    return float(a), float(b)


def footprint(xy):
    if len(xy) < 4: return dict(yaw_deg=None, half_lengths=None, corners=None)
    c = xy.mean(0); w, v = np.linalg.eigh(np.cov((xy - c).T)); a = v[:, 1]
    if a[0] < 0: a = -a
    b = np.array([-a[1], a[0]]); s = (xy - c) @ a; t = (xy - c) @ b
    s0, s1 = np.percentile(s, [3, 97]); t0, t1 = np.percentile(t, [3, 97])
    mid = c + 0.5 * (s0 + s1) * a + 0.5 * (t0 + t1) * b; hs, ht = 0.5 * (s1 - s0), 0.5 * (t1 - t0)
    corners = [mid + sx * hs * a + sy * ht * b for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    yaw = float(np.degrees(np.arctan2(a[1], a[0]))); yaw = (yaw + 90.) % 180. - 90.
    return dict(yaw_deg=round(yaw, 1), half_lengths=[round(float(hs), 4), round(float(ht), 4)],
                footprint_center=[round(float(x), 4) for x in mid], corners=[[round(float(x), 4) for x in p] for p in corners])


def _summary(pts, min_points=5):
    pts = np.asarray(pts, float)
    if len(pts) < min_points: return None
    lo, hi = (np.percentile(pts, 3, 0), np.percentile(pts, 97, 0)) if len(pts) >= 30 else (pts.min(0), pts.max(0))
    core = pts[np.all((pts >= lo) & (pts <= hi), 1)]
    if len(core) < 4: core = pts
    c = core.mean(0); cov = np.cov((core - c).T) if len(core) > 3 else np.eye(3) * 1e-6; w, v = np.linalg.eigh(cov)
    fp = footprint(core[:, :2])
    return dict(centroid=c.round(4).tolist(), extent=(hi - lo).round(4).tolist(), bottom_z=round(float(lo[2]), 4),
                top_z=round(float(hi[2]), 4), axes=v[:, ::-1].round(3).tolist(), axis_spread=np.sqrt(np.maximum(w[::-1], 0)).round(4).tolist(),
                n=int(len(pts)), **fp)


def plane_points(cam, mask, table_z, stride=2, height_bins=8):
    """No-depth fallback (generic, no category priors): the mask's bottom contour touches the support plane, so its ray
    intersection with z=table_z gives the object's footprint; each image column's upper pixels are lifted to the height at
    which their ray passes over that footprint. Returns a coarse world point cloud of the visible surface."""
    ys, xs = np.nonzero(mask[::stride, ::stride]); ys = ys * stride; xs = xs * stride
    if len(xs) < 10: return np.zeros((0, 3))
    K = cam['K']; T = cam['camera_to_world']; o = T[:3, 3]
    def rays(u, v):
        d = np.c_[(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))] @ T[:3, :3].T
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    cols = {}
    for x, y in zip(xs, ys): cols[x] = max(cols.get(x, -1), y)
    bu = np.array(list(cols.keys()), float); bv = np.array(list(cols.values()), float)
    d = rays(bu, bv); t = (table_z - o[2]) / d[:, 2]; foot = o + t[:, None] * d
    foot_xy = foot[:, :2]; c = np.median(foot_xy, 0)
    dall = rays(xs.astype(float), ys.astype(float))
    w = o[:2] - c; a = dall[:, :2]
    s = -(a @ w) / np.maximum((a * a).sum(1), 1e-9)
    pts = o + s[:, None] * dall
    pts[:, 2] = np.maximum(pts[:, 2], table_z)
    return np.r_[foot, pts]


def warmup(use_depth=True):
    """Start (and load) the SAM 3 and depth workers ahead of the first perceive (model loading takes 30-60 s)."""
    dummy = np.zeros((480, 640, 3), np.uint8)
    try: segment.text_masks(dummy, ['object'], min_score=0.99)
    except Exception: pass
    if use_depth:
        try:
            from .camera_geometry import nominal_cameras
            st = dict(left_ee_pose=np.array([-0.3, -0.35, 0.92, 0.707, 0, 0, 0.707]), right_ee_pose=np.array([0.3, -0.35, 0.92, 0.707, 0, 0, 0.707]))
            depth_maps({'cam_head': dummy}, nominal_cameras(st))
        except Exception: pass


class Perception:
    """perceive(obs, queries) -> {query: [objects]} with world-frame point clouds and geometry summaries."""

    def __init__(self, use_depth=True, cams=CAMS, min_score=0.3, stride=2, table_z=0.765, background_warmup=True, depth_source='da3'):
        self.depth_source = depth_source
        if background_warmup: threading.Thread(target=warmup, args=(use_depth and depth_source != 'sim',), daemon=True).start()
        self.table_z = table_z; self.use_depth = use_depth; self.cams = cams; self.min_score = min_score; self.stride = stride; self.last = None

    def perceive(self, obs, queries, table_queries=('desk surface', 'wooden table', 'surface', 'table'), region=None):
        state = {k: np.asarray(v, float) for k, v in obs['state'].items()}
        cams = nominal_cameras(state); images = {n: np.asarray(obs['vision'][n]['color']) for n in self.cams if n in obs['vision']}
        sim = self.depth_source == 'sim' and all('depth' in obs['vision'][n] for n in images)
        if sim: depths = {n: dict(depth=np.asarray(obs['vision'][n]['depth'], np.float32)) for n in images}
        else: depths = depth_maps(images, cams) if self.use_depth else None
        prompts = list(dict.fromkeys(list(queries) + list(table_queries)))
        out = {q: [] for q in queries}; table_pts = []; diag = {}
        seg = {n: segment.text_masks(rgb, prompts, min_score=self.min_score) for n, rgb in images.items()}
        if region is not None and 'cam_head' in images:
            from PIL import Image
            H, W = images['cam_head'].shape[:2]; u0, v0, u1, v1 = [int(round(v)) for v in region]
            u0, u1 = max(0, min(u0, u1)), min(W, max(u0, u1)); v0, v1 = max(0, min(v0, v1)), min(H, max(v0, v1))
            if u1 - u0 >= 8 and v1 - v0 >= 8:
                crop = images['cam_head'][v0:v1, u0:u1]; k = min(4., 640. / (u1 - u0), 480. / (v1 - v0))
                big = np.asarray(Image.fromarray(crop).resize((int((u1 - u0) * k), int((v1 - v0) * k)), Image.BILINEAR))
                zres = segment.text_masks(big, list(queries), min_score=self.min_score)
                for qq, lst in zres.items():
                    for r in lst:
                        small = np.asarray(Image.fromarray(r['mask'].astype(np.uint8) * 255).resize((u1 - u0, v1 - v0), Image.NEAREST)) > 127
                        full = np.zeros((H, W), bool); full[v0:v1, u0:u1] = small
                        seg['cam_head'].setdefault(qq, []).append(dict(r, mask=full, area=int(full.sum()), zoomed=True))
                diag['zoom'] = [u0, v0, u1, v1]
        diag['depth_source'] = 'sim' if sim else ('da3' if depths is not None else 'none')
        if depths is not None and not sim:
            for n in images:
                cand = [r for q in table_queries for r in seg[n].get(q, []) if r['area'] > 20000]
                if not cand: diag[f'no_support_{n}'] = True; continue
                m = max(cand, key=lambda r: r['area'])['mask']
                ab = fit_depth_scale(cams[n], depths[n]['depth'], m, self.table_z)
                if ab is not None: depths[n]['depth'] = depths[n]['depth'] * ab[0] + ab[1]; diag[f'depth_affine_{n}'] = [round(v, 4) for v in ab]
        for n, rgb in images.items():
            res = seg[n]
            for q in prompts:
                for r in res.get(q, []):
                    if r['area'] < (8 if r.get('zoomed') else 60): continue
                    pts = clean_points(backproject(cams[n], depths[n]['depth'], r['mask'], self.stride)) if depths is not None else \
                        (plane_points(cams[n], r['mask'], self.table_z, self.stride) if n == 'cam_head' else None)
                    if q in table_queries:
                        if pts is not None: table_pts.append(pts)
                        continue
                    s = _summary(pts) if pts is not None else None
                    out[q].append(dict(camera=n, score=round(r['score'], 3), area=r['area'], box=r['box'], mask=r['mask'], points=pts, **(s or {})))
        if table_pts:
            tp = np.concatenate(table_pts); diag['table_z_median'] = float(np.median(tp[:, 2])); diag['table_z_iqr'] = float(np.subtract(*np.percentile(tp[:, 2], [75, 25])))
        from . import robot as R
        tips = [(R.tcp_position(state[f'{a}_ee_pose']), float(state[f'{a}_ee_joint_state'][0])) for a in ('left', 'right')]
        wrists = [state[f'{a}_ee_pose'][:3] for a in ('left', 'right')]
        for q_, lst in out.items():
            for o in lst:
                c = o.get('centroid')
                if c is None: continue
                c = np.asarray(c)
                o['on_robot'] = bool(any(np.linalg.norm(c - w) < 0.05 for w in wrists) or any(np.linalg.norm(c - t) < 0.035 and op < 0.5 for t, op in tips))
        self.last = dict(diag=diag)
        return out, diag


def fuse(objects, max_gap=0.06):
    """Merge per-camera detections of the same query into one object per physical instance (world-frame clustering)."""
    objs = [o for o in objects if o.get('centroid') is not None]
    objs.sort(key=lambda o: -o['score']); groups = []
    for o in objs:
        for g in groups:
            if np.linalg.norm(np.asarray(g[0]['centroid'][:2]) - np.asarray(o['centroid'][:2])) < max_gap: g.append(o); break
        else: groups.append([o])
    fused = []
    for g in groups:
        ref = max(g, key=lambda o: len(o['points']))
        if len(g) > 1 and 'wrist' in str(ref.get('camera')) and len(ref['points']) >= 3 * max(len(o['points']) for o in g if o is not ref):
            top = float(np.percentile(ref['points'][:, 2], 99)) + 0.01
            g = [o if o is ref else dict(o, points=o['points'][o['points'][:, 2] <= top]) for o in g]
            g = [o for o in g if len(o['points'])]
        pts = np.concatenate([o['points'] for o in g]); s = _summary(pts)
        if s is None: continue
        fused.append(dict(cameras=[o['camera'] for o in g], score=max(o['score'] for o in g), points=pts,
                          on_robot=all(o.get('on_robot', False) for o in g), **s))
    return fused
