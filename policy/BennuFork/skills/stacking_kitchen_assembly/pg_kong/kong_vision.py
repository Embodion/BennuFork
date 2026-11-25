import numpy as np
from pg_agent.camera_geometry import nominal_cameras, project
from pg_agent.perception import backproject

TABLE_Z = 0.765
CELL = 0.004


def head(obs):
    """World points (N,3) of every head-camera pixel plus the camera dict and RGB image."""
    state = {k: np.asarray(v, float) for k, v in obs['state'].items()}
    cams = nominal_cameras(state); cam = cams['cam_head']
    d = np.asarray(obs['vision']['cam_head']['depth'], np.float32)
    P = backproject(cam, d, None, 1).reshape(d.shape[0], d.shape[1], 3)
    return P, cam, np.asarray(obs['vision']['cam_head']['color'])


def cams_points(obs, names=('cam_head', 'cam_left_wrist', 'cam_right_wrist')):
    state = {k: np.asarray(v, float) for k, v in obs['state'].items()}
    cams = nominal_cameras(state); out = []
    for n in names:
        if n not in obs['vision'] or 'depth' not in obs['vision'][n]: continue
        d = np.asarray(obs['vision'][n]['depth'], np.float32)
        p = backproject(cams[n], d, None, 2); out.append(p[np.isfinite(p).all(1) & (d[::2, ::2].reshape(-1) < 1.6)])
    return np.concatenate(out) if out else np.zeros((0, 3))


def heightmap(P, box, cell=CELL):
    """Max z per xy cell inside box=(x0,x1,y0,y1). Returns (grid, x0, y0)."""
    x0, x1, y0, y1 = box
    m = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > TABLE_Z - 0.01) & (P[:, 2] < TABLE_Z + 0.3)
    Q = P[m]; nx = int(np.ceil((x1 - x0) / cell)); ny = int(np.ceil((y1 - y0) / cell))
    g = np.full((ny, nx), np.nan)
    ix = np.clip(((Q[:, 0] - x0) / cell).astype(int), 0, nx - 1); iy = np.clip(((Q[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    flat = np.full(nx * ny, -np.inf); np.maximum.at(flat, iy * nx + ix, Q[:, 2])
    g = flat.reshape(ny, nx); g[~np.isfinite(g)] = np.nan
    return g, x0, y0


def _components(mask):
    """4-connected components of a boolean grid -> list of (iy array, ix array)."""
    seen = np.zeros_like(mask, bool); out = []; H, W = mask.shape
    for sy, sx in zip(*np.nonzero(mask)):
        if seen[sy, sx]: continue
        stack = [(sy, sx)]; seen[sy, sx] = True; ys = []; xs = []
        while stack:
            y, x = stack.pop(); ys.append(y); xs.append(x)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v, u = y + dy, x + dx
                if 0 <= v < H and 0 <= u < W and mask[v, u] and not seen[v, u]: seen[v, u] = True; stack.append((v, u))
        out.append((np.array(ys), np.array(xs)))
    return out


def blobs(P, box, zlo, zhi, min_cells=20, cell=CELL):
    """Flat-topped objects whose top surface lies in (zlo, zhi): list of dict(cx, cy, x0, x1, y0, y1, top, n)."""
    g, gx, gy = heightmap(P, box, cell)
    m = np.nan_to_num(g, nan=0.) > zlo; m &= np.nan_to_num(g, nan=1e9) < zhi
    res = []
    for ys, xs in _components(m):
        if len(ys) < min_cells: continue
        X = gx + (xs + 0.5) * cell; Y = gy + (ys + 0.5) * cell
        res.append(dict(cx=float(np.mean([X.min(), X.max()])), cy=float(np.mean([Y.min(), Y.max()])), x0=float(X.min()), x1=float(X.max()),
                        y0=float(Y.min()), y1=float(Y.max()), top=float(np.median(g[ys, xs])), n=int(len(ys))))
    return res


def find_row(P):
    """The long line of standing tiles in front of the robot: the widest blob of standing-height tops near the robot."""
    Q = P.reshape(-1, 3); Q = Q[np.isfinite(Q).all(1)]
    cand = [b for b in blobs(Q, (-0.6, 0.6, -0.32, 0.0), TABLE_Z + 0.04, TABLE_Z + 0.12, 30) if b['x1'] - b['x0'] > 0.25]
    if not cand: return None
    b = max(cand, key=lambda b: b['x1'] - b['x0'])
    sel = Q[(Q[:, 0] > b['x0'] - 0.01) & (Q[:, 0] < b['x1'] + 0.01) & (Q[:, 1] > b['y0'] - 0.03) & (Q[:, 1] < b['y1'] + 0.03) & (Q[:, 2] > TABLE_Z + 0.008)]
    top = float(np.percentile(sel[:, 2], 90))
    topsurf = sel[np.abs(sel[:, 2] - top) < 0.004]
    mid = sel[(sel[:, 2] > TABLE_Z + 0.3 * (top - TABLE_Z)) & (sel[:, 2] < TABLE_Z + 0.8 * (top - TABLE_Z))]
    yfront = float(np.percentile(mid[:, 1], 3)) if len(mid) > 50 else float(np.percentile(topsurf[:, 1], 1))
    yback = float(np.percentile(topsurf[:, 1], 99))
    x0 = float(np.percentile(topsurf[:, 0], 0.3)); x1 = float(np.percentile(topsurf[:, 0], 99.7))
    return dict(x0=x0, x1=x1, top=top, yfront=yfront, yback=yback, y=0.5 * (yfront + yback), height=top - TABLE_Z)


def tile_centres(row, pitch):
    n = max(1, int(round((row['x1'] - row['x0']) / pitch))); w = (row['x1'] - row['x0']) / n
    return [row['x0'] + (i + 0.5) * w for i in range(n)], w


def find_discard(P, row):
    """A tile lying flat (top ~ one tile thickness above the table) behind the row, away from the wall at the far left."""
    Q = P.reshape(-1, 3); Q = Q[np.isfinite(Q).all(1)]
    ylo = row['yback'] + 0.04 if row else -0.10
    bl = [b for b in blobs(Q, (-0.30, 0.30, ylo, 0.20), TABLE_Z + 0.018, TABLE_Z + 0.045, 25)
          if 0.025 < b['x1'] - b['x0'] < 0.09 and 0.025 < b['y1'] - b['y0'] < 0.09]
    if not bl: return None
    return max(bl, key=lambda b: b['n'])


GU, GV = 20, 28
GU_HI, GV_HI = 40, 56


def _sample(img, cam, pts):
    import cv2
    uv, z = project(cam, pts.reshape(-1, 3)); uv = uv.reshape(pts.shape[0], pts.shape[1], 2).astype(np.float32)
    return cv2.remap(np.ascontiguousarray(img, np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)


def row_faces(img, cam, row, centres, w, inset=0.10, grid=None):
    """Front faces of the row tiles, resampled on a GU x GV metric grid (u across, v from the top edge down)."""
    gu, gv = grid or (GU, GV)
    u = np.linspace(inset, 1 - inset, gu) - 0.5; v = np.linspace(inset * 0.7, 1 - inset * 0.7, gv); H = row['height']
    out = []
    for c in centres:
        X = c + u * w; Z = row['top'] - v * H
        g = np.stack(np.meshgrid(X, Z), -1)
        out.append(_sample(img, cam, np.dstack([g[..., 0], np.full(g.shape[:2], row['yfront']), g[..., 1]])))
    return out


def best_view(obs, pts):
    """(image, camera) of the camera that sees world points `pts` (k,3) at the highest resolution and fully in frame."""
    state = {k: np.asarray(v, float) for k, v in obs['state'].items()}; cams = nominal_cameras(state); best = None
    for n in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        if n not in obs['vision']: continue
        uv, z = project(cams[n], np.asarray(pts, float))
        if (z <= 0.05).any() or (uv[:, 0] < 4).any() or (uv[:, 0] > 636).any() or (uv[:, 1] < 4).any() or (uv[:, 1] > 476).any(): continue
        if 'depth' in obs['vision'][n]:
            p0, p1, p2 = [np.asarray(x, float) for x in pts[:3]]; a = np.linspace(0.05, 0.95, 9)
            grid = np.array([p0 + i * (p1 - p0) + j * (p2 - p0) for i in a for j in a])
            if _visible(obs, cams[n], n, grid).mean() < 0.95: continue
        area = abs(np.cross(uv[1] - uv[0], uv[2] - uv[0]))
        if best is None or area > best[0]: best = (area, n)
    if best is None: return None, None, None
    return np.asarray(obs['vision'][best[1]]['color']), cams[best[1]], best[1]


def face_views(obs, pts):
    state = {k: np.asarray(v, float) for k, v in obs['state'].items()}; cams = nominal_cameras(state); out = []
    flat = pts.reshape(-1, 3)
    for n in ('cam_left_wrist', 'cam_right_wrist', 'cam_head'):
        if n not in obs['vision'] or 'depth' not in obs['vision'][n]: continue
        uv, z = project(cams[n], flat); dm = np.asarray(obs['vision'][n]['depth'])
        inb = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < dm.shape[1] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < dm.shape[0] - 1)
        if inb.mean() < 0.92: continue
        ui = uv[inb].astype(int); vis = np.abs(dm[ui[:, 1], ui[:, 0]] - z[inb]) < 0.01
        if vis.sum() < 0.92 * len(flat): continue
        span = np.linalg.norm(uv[-1] - uv[0])
        out.append((float(span), np.asarray(obs['vision'][n]['color']), cams[n], n))
    return sorted(out, key=lambda t: -t[0])


def _visible(obs, cam, name, flat):
    """Per point: projected pixel coords and whether the camera sees it (in frame, depth agrees within 1 cm)."""
    uv, z = project(cam, flat); dm = np.asarray(obs['vision'][name]['depth'])
    ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < dm.shape[1] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < dm.shape[0] - 1)
    ui = np.clip(uv.astype(int), 0, [dm.shape[1] - 1, dm.shape[0] - 1])
    ok &= np.abs(dm[ui[:, 1], ui[:, 0]] - z) < 0.01
    return ok


def row_faces_best(obs, row, centres, w, inset=0.10, grid=None, min_cover=0.92):
    gu, gv = grid or (GU_HI, GV_HI)
    u = np.linspace(inset, 1 - inset, gu) - 0.5; v = np.linspace(inset * 0.7, 1 - inset * 0.7, gv); H = row['height']
    state = {k: np.asarray(x, float) for k, x in obs['state'].items()}; cams = nominal_cameras(state)
    wrists = [n for n in ('cam_left_wrist', 'cam_right_wrist') if n in obs['vision'] and 'depth' in obs['vision'][n]]
    faces, names = [], []
    for c in centres:
        X = c + u * w; Z = row['top'] - v * H; g = np.stack(np.meshgrid(X, Z), -1)
        pts = np.dstack([g[..., 0], np.full(g.shape[:2], row['yfront']), g[..., 1]]); flat = pts.reshape(-1, 3)
        cand = []
        for n in wrists:
            vis = _visible(obs, cams[n], n, flat)
            uv, _ = project(cams[n], flat[[0, -1]]); cand.append((float(np.linalg.norm(uv[1] - uv[0])), n, vis))
        cand.sort(key=lambda t: -t[0])
        cover = np.zeros(len(flat), bool); out = np.zeros((len(flat), 3), np.float32); used = {}
        for span, n, vis in cand:
            take = vis & ~cover
            if take.any():
                out[take] = _sample(np.asarray(obs['vision'][n]['color']), cams[n], pts).reshape(-1, 3)[take]
                cover |= take; used[n] = int(take.sum())
        if cand and cover.mean() >= min_cover:
            if not cover.all():
                o = out.reshape(gv, gu, 3); cv_ = cover.reshape(gv, gu)
                for i in range(gv):
                    if cv_[i].any() and not cv_[i].all():
                        idx = np.nonzero(cv_[i])[0]; o[i] = o[i][idx[np.abs(np.arange(gu)[:, None] - idx[None]).argmin(1)]]
                out = o.reshape(-1, 3)
            faces.append(out.reshape(gv, gu, 3)); names.append(max(used, key=used.get))
        else:
            P, cam, img = head(obs); faces.append(_sample(img, cam, pts)); names.append('cam_head')
    return faces, names


def discard_grid(d, inset=0.10, grid=None):
    """World points of the lying discard's top face; the tile's long side runs along whichever plan axis is longer."""
    ex, ey = d['x1'] - d['x0'], d['y1'] - d['y0']
    gu, gv = grid or (GU, GV)
    u = np.linspace(inset, 1 - inset, gu); v = np.linspace(inset * 0.7, 1 - inset * 0.7, gv)
    if ey >= ex: X = d['x0'] + u * ex; Y = d['y0'] + v * ey; g = np.stack(np.meshgrid(X, Y), -1)
    else:
        X = d['x0'] + v * ex; Y = d['y1'] - u * ey; gx, gy = np.meshgrid(Y, X); g = np.stack([gy, gx], -1)
    return np.dstack([g[..., 0], g[..., 1], np.full(g.shape[:2], d['top'])])


def discard_face(img, cam, d, inset=0.10, grid=None):
    """Top face of the discard from one camera. Returns the two possible orientations (top edge toward -y/-x, or the
    opposite): the tile lies face up but either way round, and only the matcher can tell which."""
    f = _sample(img, cam, discard_grid(d, inset, grid))
    return [f, f[::-1, ::-1]]


def discard_face_best(obs, d, inset=0.10, grid=None, min_cover=0.92):
    """Top face of the discard composited per pixel from the wrist cameras, each grid point taken from the wrist that sees it largest and unoccluded, head camera as the fallback - the same treatment `row_faces_best` gives the row."""
    pts = discard_grid(d, inset, grid); gv, gu = pts.shape[:2]; flat = pts.reshape(-1, 3)
    state = {k: np.asarray(v, float) for k, v in obs['state'].items()}; cams = nominal_cameras(state)
    cand = []
    for n in ('cam_left_wrist', 'cam_right_wrist'):
        if n not in obs['vision'] or 'depth' not in obs['vision'][n]: continue
        uv, _ = project(cams[n], flat[[0, -1]])
        cand.append((float(np.linalg.norm(uv[1] - uv[0])), n, _visible(obs, cams[n], n, flat)))
    cand.sort(key=lambda t: -t[0])
    cover = np.zeros(len(flat), bool); out = np.zeros((len(flat), 3), np.float32); used = {}
    for span, n, vis in cand:
        take = vis & ~cover
        if take.any():
            out[take] = _sample(np.asarray(obs['vision'][n]['color']), cams[n], pts).reshape(-1, 3)[take]
            cover |= take; used[n] = int(take.sum())
    if not used or cover.mean() < min_cover:
        P, cam, img = head(obs)
        return discard_face(img, cam, d, inset, grid), 'cam_head'
    if not cover.all():
        o = out.reshape(gv, gu, 3); cv_ = cover.reshape(gv, gu)
        for i in range(gv):
            if cv_[i].any() and not cv_[i].all():
                idx = np.nonzero(cv_[i])[0]; o[i] = o[i][idx[np.abs(np.arange(gu)[:, None] - idx[None]).argmin(1)]]
        out = o.reshape(-1, 3)
    f = out.reshape(gv, gu, 3)
    return [f, f[::-1, ::-1]], max(used, key=used.get)


def _ink(f):
    """Per-pixel ink classes of a tile face (the face itself is white): red, green, blue, dark."""
    f = np.asarray(f, float); r, g, b = f[..., 0], f[..., 1], f[..., 2]; mx = f.max(-1); mn = f.min(-1)
    sat = mx - mn
    red = (r > g + 35) & (r > b + 35); green = (g > r + 25) & (g > b + 5); blue = (b > r + 25) & (b > g + 5)
    dark = (mx < 120) & (sat < 60)
    return np.stack([red, green, blue, dark], -1).astype(float)


def feature(f):
    import cv2
    f = np.asarray(f, np.float32)
    g = cv2.resize(f.mean(-1), (6, 9), interpolation=cv2.INTER_AREA).reshape(-1); g = g - g.mean(); g = g / (np.linalg.norm(g) + 1e-6)
    ink = _ink(f); cl = np.concatenate([cv2.resize(ink[..., k], (3, 4), interpolation=cv2.INTER_AREA).reshape(-1) for k in range(4)])
    tot = ink.reshape(-1, 4).mean(0)
    c = np.r_[cl, 3 * tot]; c = c / (np.linalg.norm(c) + 1e-6)
    return np.r_[g, 1.2 * c] / np.sqrt(1 + 1.44)


def _prep(f, size=(40, 56), blur=1.2):
    import cv2
    f = np.asarray(f, np.float32); g = cv2.GaussianBlur(f.mean(-1), (0, 0), blur); ink = _ink(f)
    return cv2.resize(255 - g, size, interpolation=cv2.INTER_AREA), [cv2.resize(ink[..., k], size, interpolation=cv2.INTER_AREA) for k in range(4)]


def _ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


INK_EPS, INK_BAND = 0.003, 0.01


def _chan(x, y):
    """Agreement of one ink channel."""
    pa, pb = float(np.asarray(x).mean()), float(np.asarray(y).mean()); hi, lo = max(pa, pb), min(pa, pb)
    if hi <= INK_EPS: return 1.
    if lo <= INK_EPS: return max(0., 1. - (hi - lo) / INK_BAND)
    return _ncc(x, y)


def face_similarity(fa, fb, wc=0.5, wd=0.):
    """Normalised cross-correlation of the darkness image + of the red/green/blue ink maps (20 x 28 grid); wd > 0 adds the
    black-ink map (only meaningful for sharp wrist-camera faces: at the head camera's ~20 px it is mostly blur)."""
    kw = dict(size=(40, 56), blur=1.2) if wd > 0 else dict(size=(20, 28), blur=0.8)
    ga, ia = _prep(fa, **kw); gb, ib = _prep(fb, **kw)
    c = np.mean([_chan(ia[k], ib[k]) for k in range(3)])
    d = _chan(ia[3], ib[3]) if wd > 0 else 0.
    return (_ncc(ga, gb) + wc * c + wd * d) / (1 + wc + wd)


def match_group(faces, dfaces, groups, sharp=None, wd=0.5, dfaces_hi=None):
    """Similarity of the discard (best of its two orientations) to each candidate group (list of tile indices).
    sharp[i] = True when face i was sampled from a wrist camera on the fine grid: it is compared with the discard sampled on
    the same fine grid (dfaces_hi) and the black-ink term is used; head faces use the coarse grid as before."""
    sharp = sharp or [False] * len(faces)
    sim = np.array([max(face_similarity(f, d, wd=wd) for d in (dfaces_hi or dfaces)) if sh else
                    max(face_similarity(f, d, wd=0.) for d in dfaces) for f, sh in zip(faces, sharp)])
    scores = []
    for g in groups:
        s = sorted(sim[i] for i in g)
        scores.append(float(0.75 * np.median(s) + 0.25 * max(s)) if len(s) >= 2 else float(s[0]))
    return scores, sim, None


def group_tiles(F, n_group=3):
    """Split the row into runs of identical faces. Adjacent similarity is high inside a run; when the split is ambiguous
    (an occluded face) fall back to fixed blocks of n_group from the left."""
    n = len(F); adj = [float(F[i] @ F[i + 1]) for i in range(n - 1)]
    blocks = [list(range(i, min(n, i + n_group))) for i in range(0, n, n_group)]
    ok = all(adj[i] > 0.6 for b in blocks for i in b[:-1] if i + 1 in b)
    return [b for b in blocks if len(b) == n_group], adj, ok


def find_wall_top(P, row):
    """Top tiles of the wall (face-down tiles stacked two high, beside the row's far end). Returns the front one (smaller
    y, nearest the robot) and all candidates."""
    Q = P.reshape(-1, 3); Q = Q[np.isfinite(Q).all(1)]
    xlim = (row['x0'] - 0.20, row['x0'] + 0.02) if row else (-0.6, -0.3)
    ylo = (row['yback'] + 0.01) if row else -0.13
    bl = [b for b in blobs(Q, (xlim[0], xlim[1], ylo, 0.12), TABLE_Z + 0.045, TABLE_Z + 0.09, 20)]
    bl = [b for b in bl if 0.02 < b['y1'] - b['y0'] < 0.13 and 0.03 < b['x1'] - b['x0'] < 0.10]
    if not bl: return None, []
    return min(bl, key=lambda b: b['cy']), bl


def find_standing(P, near, radius=0.06):
    """A standing tile (top 4-10 cm above the table) near xy `near`."""
    Q = P.reshape(-1, 3); Q = Q[np.isfinite(Q).all(1)]
    x, y = near
    bl = [b for b in blobs(Q, (x - radius, x + radius, y - radius, y + radius), TABLE_Z + 0.04, TABLE_Z + 0.12, 10)]
    if not bl: return None
    return min(bl, key=lambda b: (b['cx'] - x) ** 2 + (b['cy'] - y) ** 2)


def occupancy(P, box, zmin=TABLE_Z + 0.01):
    """Fraction of heightmap cells in box with something above zmin."""
    g, _, _ = heightmap(P.reshape(-1, 3)[np.isfinite(P.reshape(-1, 3)).all(1)], box)
    v = np.nan_to_num(g, nan=TABLE_Z) > zmin
    return float(v.mean()) if v.size else 0.


def held_bottom(P, tcp, zmin, half=0.035, band=0.008, floor=None):
    """The lowest band of whatever hangs below a hand at `tcp` (the held tile; the fingertips end at the TCP and the tile
    reaches several cm below them). Returns dict(bottom, x0, x1, y0, y1, n) or None.
    `floor`: an independent estimate of the same bottom from a closer camera. Model depth ramps the lower 1-2 cm of a hanging
    tile down toward the table far behind it (head view 16-35 mm low, left-wrist close look ~2 mm) and never up, so the
    higher estimate wins, and the band is then taken from at/above it so the ramp points below cannot shift the edges."""
    Q = P.reshape(-1, 3); Q = Q[np.isfinite(Q).all(1)]
    m = (np.abs(Q[:, 0] - tcp[0]) < half) & (np.abs(Q[:, 1] - tcp[1]) < half) & (Q[:, 2] > zmin) & (Q[:, 2] < tcp[2] - 0.012)
    S_ = Q[m]
    if len(S_) < 20: return None
    b = float(np.percentile(S_[:, 2], 2)); low = S_[S_[:, 2] < b + band]
    if floor is not None and floor > b:
        b = float(floor); low = S_[(S_[:, 2] >= b) & (S_[:, 2] < b + band)]
    if len(low) < 10: return None
    return dict(bottom=b, x0=float(np.percentile(low[:, 0], 3)), x1=float(np.percentile(low[:, 0], 97)),
                y0=float(np.percentile(low[:, 1], 3)), y1=float(np.percentile(low[:, 1], 97)), n=int(len(low)))
