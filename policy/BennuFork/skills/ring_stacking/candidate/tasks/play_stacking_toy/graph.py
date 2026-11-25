"""play_stacking_toy (r0B_lean): thread the stacking-toy pieces onto the four pegs of the base."""
from __future__ import annotations

import itertools

import numpy as np
from scipy import ndimage

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult
from agraph.vendor.robot_io import IKFailure

from . import motion as M

TASK_ID = 'play_stacking_toy'

CLASSES = dict(orange=((0, 30), (340, 360)), yellow=((40, 75),), blue=((200, 262),), purple=((265, 330),))
TYPICAL_AREA = dict(orange=16.5e-4, yellow=22e-4, blue=11e-4, purple=10.5e-4)


def capture(ctx, stage, wrist=None):
    rec = ctx.perception._new_frame(stage, wrist=wrist)
    d = np.asarray(rec['depth'], float)
    K, T = np.asarray(rec['K'], float), np.asarray(rec['T_world_camera'], float)
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))

    def cloud(d):
        x = (u - K[0, 2]) / K[0, 0] * d
        y = -(v - K[1, 2]) / K[1, 1] * d
        return np.stack([x, y, -d, np.ones_like(d)], -1) @ T.T
    P = cloud(d)
    dz = 0.
    tz_true = getattr(ctx, 'facts', {}).get('tz_touch')
    if wrist is None and tz_true is not None and ctx.params.get('depth_zshift', True):
        try:
            tz_f = find_table_z(dict(P=P[..., :3], valid=np.isfinite(d) & (d > .05)))
            if abs(tz_true - tz_f) < float(ctx.params.get('zshift_max', .012)):
                dz = float(tz_true - tz_f)
                P[..., 2] += dz
                ctx.facts.setdefault('zshift_log', []).append(round(dz * 1000, 2))
        except Exception:
            pass
    rgb = np.asarray(rec['rgb'], float)[..., :3] / 255.
    mx, mn = rgb.max(-1), rgb.min(-1)
    S = (mx - mn) / np.maximum(mx, 1e-6)
    D = np.stack([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones_like(d)], -1) @ T[:3, :3].T
    if wrist is None and 'table_z' in getattr(ctx, 'facts', {}):
        try:
            zz = P[..., 2][np.isfinite(d) & (d > .05)]
            near = np.abs(zz - ctx.facts['table_z']) < .004
            ctx.log('depth_check', stage=stage, table_frac=round(float(near.mean()), 3),
                    tz_mm=round((find_table_z(dict(P=P[..., :3], valid=np.isfinite(d) & (d > .05)))
                                 - ctx.facts['table_z']) * 1000, 1))
        except Exception:
            pass
    return dict(P=P[..., :3], rgb=rgb, S=S, V=mx, valid=np.isfinite(d) & (d > .05), frame=rec['frame'], K=K, T=T,
                D=D, o=T[:3, 3].copy(), d=d, dz=dz)


def ray_plane(F, sel, z):
    """md0: points of the pixels ``sel`` re-placed along their camera rays onto the plane z (model depth smears
    edges of small parts; a planar face is located exactly by its rays once its height is known)."""
    d = F['D'][sel]
    X = F['o'][None] + ((z - F.get('dz', 0.) - F['o'][2]) / d[:, 2])[:, None] * d
    X[:, 2] = z
    return X


def project(F, X):
    Xc = np.linalg.inv(F['T']) @ np.r_[np.asarray(X, float)[:3], 1.]
    K = F['K']
    return np.array([K[0, 0] * Xc[0] / -Xc[2] + K[0, 2], -K[1, 1] * Xc[1] / -Xc[2] + K[1, 2]])


def hue_map(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    c = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / c) % 6, np.where(mx == g, (b - r) / c + 2, (r - g) / c + 4)) * 60.
    return h


def class_mask(h, cls):
    m = np.zeros(h.shape, bool)
    for lo, hi in CLASSES[cls]:
        m |= (h >= lo) & (h < hi)
    return m


def top_rect(xy):
    best = None
    for deg in np.arange(0., 90., 1.):
        t = np.radians(deg)
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        loc = xy @ R.T
        lo, hi = np.quantile(loc, [.02, .98], axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, deg, ((lo + hi) / 2) @ R, hi - lo)
    _, deg, c, sides = best
    return float(deg), c, sides


def find_table_z(F):
    z = F['P'][..., 2][F['valid']]
    z = z[(z > .6) & (z < .9)]
    hist, edges = np.histogram(z, bins=np.arange(.6, .9, .002))
    k = int(np.argmax(hist))
    sel = z[(z >= edges[k] - .002) & (z < edges[k + 1] + .002)]
    return float(np.median(sel))


def find_base(ctx, F, table_z):
    """White board (largest low-saturation blob ~10 mm above the table) and the four pegs on it,
    ordered tallest first (pole 0 .. pole 3).
    md0: model depth flattens the thin pegs onto the board, so pegs come from the RGB image: grey shading
    inside the board silhouette (plus white above it, where a tip projects onto the table); per blob the
    image direction of world-up at that spot gives base (ray x board plane, + peg radius away from the
    camera) and tip (top ray x vertical line through the base). Four equally spaced collinear blobs are
    chosen; pegs stand in height order along the row, the direction is voted by the measured heights."""
    P, S, V = F['P'], F['S'], F['V']
    z = P[..., 2]
    white = F['valid'] & (S < .2) & (V > .6)
    bm = white & (z > table_z + .006) & (z < table_z + float(ctx.params.get('board_band_hi', .016)))
    lab, n = ndimage.label(bm)
    if n == 0:
        return None
    sizes = ndimage.sum(bm, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    board_m = lab == k
    board = P[board_m]
    board_z = float(np.median(board[:, 2]))
    lo, hi = board[:, :2].min(0) - .015, board[:, :2].max(0) + .015
    reg = ndimage.binary_fill_holes(ndimage.binary_closing(board_m, iterations=3))
    Vb, Sb = float(np.median(V[board_m])), float(np.median(S[board_m]))
    thr = float(ctx.params.get('peg_rgb_thr', .02))
    core = ndimage.binary_erosion(reg, iterations=3)
    odd = core & ((V < Vb - thr) | (S > Sb + thr)) & (S < .25) & (V > .55)
    D, o = F['D'], F['o']
    cen = np.r_[board[:, :2].mean(0), board_z - F.get('dz', 0.)]
    up = project(F, cen + [0, 0, .06]) - project(F, cen)
    upd = up / np.linalg.norm(up)
    ext = np.zeros_like(reg)
    for s_ in range(1, int(np.linalg.norm(up)) + 20):
        ext |= ndimage.shift(reg.astype(float), (upd[1] * s_, upd[0] * s_), order=0) > .5
    odd |= ext & ~reg & white
    odd = ndimage.binary_opening(odd, structure=np.ones((2, 2)))
    lab, n = ndimage.label(odd)
    rad = float(ctx.params.get('peg_radius', .0024))
    blobs = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 5 or m.sum() > float(F.get('peg_blob_max', 200)):
            continue
        yy, xx = np.nonzero(m)
        uv = np.stack([xx, yy], 1).astype(float)
        ci = np.round(uv.mean(0)).astype(int)
        dc = D[ci[1], ci[0]]
        bz_r = board_z - F.get('dz', 0.)
        Xc = o + (bz_r - o[2]) / dc[2] * dc
        upl = project(F, Xc + [0, 0, .06]) - project(F, Xc)
        ud = upl / np.linalg.norm(upl)
        perp = np.array([-ud[1], ud[0]])
        a = uv @ ud
        md = ndimage.binary_dilation(m, iterations=3) & (reg | ext)
        yy2, xx2 = np.nonzero(md)
        uv2 = np.stack([xx2, yy2], 1).astype(float)
        wgt = np.maximum(Vb - V[md], 0) + np.maximum(S[md] - Sb, 0)
        cross = float((uv2 @ perp * wgt).sum() / max(wgt.sum(), 1e-9))
        bpx = np.quantile(a, .03) * ud + cross * perp
        tpx = np.quantile(a, .97) * ud + cross * perp
        bi, ti = np.round(bpx).astype(int), np.round(tpx).astype(int)
        H, W = z.shape
        if not (0 <= bi[0] < W and 0 <= bi[1] < H and 0 <= ti[0] < W and 0 <= ti[1] < H) or not reg[bi[1], bi[0]]:
            continue
        d = D[bi[1], bi[0]]
        B = o + (bz_r - o[2]) / d[2] * d
        dt = D[ti[1], ti[0]]
        hor = dt[:2] / np.linalg.norm(dt[:2])
        top_z = float(o[2] + ((B[:2] - o[:2]) @ hor) / np.linalg.norm(dt[:2]) * dt[2]) + F.get('dz', 0.)
        vv = (B[:2] - o[:2]) / np.linalg.norm(B[:2] - o[:2])
        blobs.append(dict(xy=B[:2] + rad * vv, top_z=top_z, n=int(m.sum())))
    blobs = sorted(blobs, key=lambda b: -b['n'])[:9]
    kk = np.arange(4) - 1.5
    A = np.zeros((8, 4))
    A[0::2, 0] = 1
    A[1::2, 1] = 1
    A[0::2, 2] = kk
    A[1::2, 3] = kk
    best = None
    for c in itertools.combinations(range(len(blobs)), 4):
        xy = np.asarray([blobs[i]['xy'] for i in c])
        c0 = xy.mean(0)
        u = np.linalg.svd(xy - c0)[2][0]
        order = np.argsort((xy - c0) @ u)
        sol = np.linalg.lstsq(A, xy[order].ravel(), rcond=None)[0]
        fit = np.stack([sol[0] + kk * sol[2], sol[1] + kk * sol[3]], 1)
        resid = np.linalg.norm(fit - xy[order], axis=1)
        sp = float(np.hypot(sol[2], sol[3]))
        if resid.max() > float(ctx.params.get('peg_fit_tol', .004)) or not .03 < sp < .12:
            continue
        score = sum(blobs[i]['n'] for i in c)
        if best is None or score > best[0]:
            best = (score, [blobs[c[j]] for j in order], fit, resid, sol)
    if best is None and len(blobs) >= 3:
        for c in itertools.combinations(range(len(blobs)), 3):
            xy = np.asarray([blobs[i]['xy'] for i in c])
            c0 = xy.mean(0)
            u = np.linalg.svd(xy - c0)[2][0]
            order = np.argsort((xy - c0) @ u)
            q = xy[order]
            s1, s2 = q[1] - q[0], q[2] - q[1]
            if np.linalg.norm(s1 - s2) > .004 or not .03 < np.linalg.norm(s1) < .12:
                continue
            bl3 = [blobs[c[j]] for j in order]
            step = (s1 + s2) / 2
            short_first = bl3[0]['top_z'] + bl3[0]['n'] * 1e-4 < bl3[2]['top_z'] + bl3[2]['n'] * 1e-4
            ghost = dict(xy=(q[0] - step) if short_first else (q[2] + step), n=0,
                         top_z=min(b['top_z'] for b in bl3), ghost=True)
            bl4 = [ghost] + bl3 if short_first else bl3 + [ghost]
            xy4 = np.asarray([b['xy'] for b in bl4])
            sol = np.linalg.lstsq(A, xy4.ravel(), rcond=None)[0]
            fit = np.stack([sol[0] + kk * sol[2], sol[1] + kk * sol[3]], 1)
            score = sum(b['n'] for b in bl3)
            if best is None or score > best[0]:
                best = (score, bl4, fit, np.linalg.norm(fit - xy4, axis=1), sol)
    if best is None and len(blobs) >= 3 and ctx.params.get('peg_fill_middle', True):
        for c in itertools.combinations(range(len(blobs)), 3):
            xy = np.asarray([blobs[i]['xy'] for i in c])
            c0 = xy.mean(0)
            u = np.linalg.svd(xy - c0)[2][0]
            order = np.argsort((xy - c0) @ u)
            bl3 = [blobs[c[j]] for j in order]
            q = xy[order]
            for miss in (1, 2):
                ks = [k for k in range(4) if k != miss]
                Am = np.zeros((6, 4))
                Am[0::2, 0] = 1
                Am[1::2, 1] = 1
                Am[0::2, 2] = kk[ks]
                Am[1::2, 3] = kk[ks]
                sol = np.linalg.lstsq(Am, q.ravel(), rcond=None)[0]
                fit = np.stack([sol[0] + kk * sol[2], sol[1] + kk * sol[3]], 1)
                resid3 = np.linalg.norm(fit[ks] - q, axis=1)
                sp = float(np.hypot(sol[2], sol[3]))
                if resid3.max() > float(ctx.params.get('peg_fit_tol', .004)) or not .03 < sp < .12:
                    continue
                nb = [b for b in bl3]
                ghost = dict(xy=fit[miss], n=0, top_z=float(np.mean([nb[miss - 1]['top_z'], nb[miss]['top_z']])), ghost=True)
                bl4 = nb[:miss] + [ghost] + nb[miss:]
                score = sum(b['n'] for b in bl3)
                if best is None or score > best[0]:
                    best = (score, bl4, fit, np.linalg.norm(fit - np.asarray([b['xy'] for b in bl4]), axis=1), sol)
    if best is None:
        ctx.log('pegs_not_found', count=len(blobs), board_z=board_z,
                blobs=[(np.round(b['xy'], 4).tolist(), round((b['top_z'] - board_z) * 1000, 1), b['n']) for b in blobs])
        return None
    _, row, fit, resid, sol = best
    h = np.asarray([b['top_z'] for b in row])
    nn = np.asarray([b['n'] for b in row], float)
    vote = float(np.sum(np.sign(np.subtract.outer(h, h)) * np.sign(np.subtract.outer(np.arange(4), np.arange(4))))
                 + np.sum(np.sign(np.subtract.outer(nn, nn)) * np.sign(np.subtract.outer(np.arange(4), np.arange(4)))))
    idx = list(range(4)) if vote < 0 else list(range(3, -1, -1))
    margin = float(ctx.params.get('peg_top_margin', .008))
    hs = np.sort(h - board_z)[::-1]
    out = []
    for pole, j in enumerate(idx):
        top = board_z + float(hs[pole]) + margin
        out.append(dict(pole=pole, xy=[float(v) for v in fit[j]], top_z=top, top_meas=float(row[j]['top_z']),
                        xy_raw=[float(v) for v in row[j]['xy']], n=row[j]['n'], ghost=bool(row[j].get('ghost'))))
    u = np.asarray([sol[2], sol[3]]) / max(np.hypot(sol[2], sol[3]), 1e-9)
    return dict(board_z=board_z, pegs=out, line=[float(u[0]), float(u[1])], perp=[float(-u[1]), float(u[0])],
                spacing=float(np.hypot(sol[2], sol[3])), resid_mm=(resid * 1000).round(2).tolist(), fit_used=True,
                board_lo=lo.tolist(), board_hi=hi.tolist())


def find_pieces(ctx, F, table_z, zmax=.045):
    P = F['P']
    z = P[..., 2]
    h = hue_map(F['rgb'])
    base = F['valid'] & (F['S'] > .45) & (F['V'] > .25) & (z > table_z + .004) & (z < table_z + zmax)
    pieces = []
    found = []
    for cls in CLASSES:
        m = base & class_mask(h, cls)
        lab, n = ndimage.label(m)
        sizes = ndimage.sum(m, lab, range(1, n + 1)) if n else []
        blobs = [lab == i + 1 for i in range(n) if sizes[i] >= 25]
        merged = True
        while merged and len(blobs) > 1:
            merged = False
            for a in range(len(blobs)):
                for b in range(a + 1, len(blobs)):
                    d = np.min(np.linalg.norm(P[blobs[a]][::3, None, :2] - P[blobs[b]][None, ::3, :2], axis=2))
                    if d < .006:
                        blobs[a] = blobs[a] | blobs[b]
                        blobs.pop(b)
                        merged = True
                        break
                if merged:
                    break
        for msk in blobs:
            zt = float(np.quantile(z[msk], float(ctx.params.get('piece_z_quantile', .75))))
            if zt < table_z + float(ctx.params.get('piece_min_top', .007)):
                continue
            if cls in ctx.params.get('bright_classes', ()) and \
                    float(np.median(F['V'][msk])) < float(ctx.params.get('piece_min_v', .75)):
                continue
            found.append((cls, msk, zt))
    flat_h = [zt - table_z for _, _, zt in found if zt - table_z < float(ctx.params.get('flat_max_h', .018))]
    snap = ctx.params.get('flat_top_snap', True) and len(flat_h) >= 3
    h_med = float(np.median(flat_h)) if snap else None
    if snap:
        ctx.facts['flat_h_med'] = h_med
    h_mem = ctx.facts.get('flat_h_med') if ctx.params.get('flat_snap_offboard', False) and not snap else None
    for cls, msk, zt in found:
        if snap and zt - table_z < float(ctx.params.get('flat_max_h', .018)):
            zt = table_z + h_med
        elif h_mem is not None and zt - table_z < float(ctx.params.get('offboard_max_h', .024)) and \
                off_board(ctx, np.median(P[msk][:, :2], axis=0)):
            zt = table_z + h_mem
        X = ray_plane(F, msk, zt)
        rng = (X - F['o'][None]) @ -F['T'][:3, 2]
        if np.median(np.abs(rng - F['d'][msk])) > float(ctx.params.get('piece_range_tol', .02)):
            continue
        area = len(np.unique(np.floor(X[:, :2] / .002).astype(int), axis=0)) * 4e-6 \
            / float(ctx.params.get('side_area_factor', 1.2))
        if area < .25 * TYPICAL_AREA[cls]:
            continue
        count = int(max(1, round(area / TYPICAL_AREA[cls]))) if area > 1.6 * TYPICAL_AREA[cls] else 1
        groups = [(X, zt)]
        if count > 1:
            groups = [(g, zt) for g in split_kmeans(X, count)]
            if ctx.params.get('split_own_z', False):
                groups = split_own_z(ctx, F, msk, X, zt, table_z, count, h_med if snap else h_mem)
        for g, zg in groups:
            pieces.append(piece_record(cls, g, zg, table_z, area / count))
    for i, p in enumerate(pieces):
        p['id'] = f"{p['cls']}{i}"
    return pieces


def split_own_z(ctx, F, msk, X, zt, table_z, count, h_flat):
    z = F['P'][..., 2][msk]
    xy = X[:, :2]
    parts = split_kmeans(np.column_stack([xy, np.arange(len(X))]), count)
    q = float(ctx.params.get('piece_z_quantile', .75))
    idx = np.argwhere(msk)
    out = []
    for g in parts:
        ii = g[:, 2].astype(int)
        zg = float(np.quantile(z[ii], q))
        if zg < zt - float(ctx.params.get('split_z_min_drop', .004)):
            if h_flat is not None and zg - table_z < float(ctx.params.get('offboard_max_h', .024)):
                zg = table_z + h_flat
            zg = max(zg, table_z + float(ctx.params.get('piece_min_top', .007)))
            sub = np.zeros_like(msk)
            sub[idx[ii, 0], idx[ii, 1]] = True
            out.append((ray_plane(F, sub, zg), zg))
        else:
            out.append((X[ii], zt))
    return out


def off_board(ctx, xy):
    """Clear of the board (and of any piece resting on its edge): across the peg line beyond the board half width
    plus a piece radius, or beyond the line's end pegs."""
    base = ctx.facts.get('base')
    if not base:
        return False
    pegs = np.asarray([p['xy'] for p in base['pegs']], float)
    d = np.asarray(xy, float) - pegs.mean(0)
    lim = float(ctx.params.get('offboard_perp', .045))
    along = float(np.max(np.abs((pegs - pegs.mean(0)) @ np.asarray(base['line'], float)))) + lim
    return abs(float(d @ np.asarray(base['perp'], float))) > lim or abs(float(d @ np.asarray(base['line'], float))) > along


def split_kmeans(pts, k, iters=20):
    xy = pts[:, :2]
    cents = [xy[0]]
    for _ in range(1, k):
        d = np.min(np.linalg.norm(xy[:, None] - np.asarray(cents)[None], axis=2), axis=1)
        cents.append(xy[int(np.argmax(d))])
    cents = np.asarray(cents)
    lab = np.zeros(len(xy), int)
    for _ in range(iters):
        lab = np.argmin(np.linalg.norm(xy[:, None] - cents[None], axis=2), axis=1)
        cents = np.asarray([xy[lab == j].mean(0) if np.any(lab == j) else cents[j] for j in range(k)])
    return [pts[lab == j] for j in range(k) if np.sum(lab == j) > 10]


def piece_record(cls, top, top_z, table_z, area):
    xy = top[:, :2]
    deg, c_rect, sides = top_rect(xy)
    centre = xy.mean(0) if cls in ('orange', 'purple') else c_rect
    if cls == 'blue':
        short = deg if sides[0] < sides[1] else deg + 90.
        closings = [short, short + 180., short + 90., short + 270.]
    elif cls == 'yellow':
        closings = [deg + 90. * k for k in range(4)]
    else:
        closings = [30. * k for k in range(12)]
    sym = None
    star_r = None
    if cls == 'purple':
        d = xy - centre
        th, r = np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])
        w = r > np.quantile(r, .6)
        z = np.sum(r[w] * np.exp(5j * th[w]))
        strength = abs(z) / max(int(w.sum()), 1)
        if strength > .008:
            phi = float(np.degrees(np.angle(z)) / 5.) % 72.
            sym = phi
            closings = [phi + 36. * k for k in range(10)]
            star_r = float(np.quantile(r, .995))
    sub = xy[:: max(1, len(xy) // 400)]
    return dict(cls=cls, xy=[float(centre[0]), float(centre[1])], yaw=deg, sides=[float(s) for s in sides],
                top_z=float(top_z), bottom_z=float(table_z if top_z - table_z < .018 else top_z - .0129),
                height=float(min(top_z - table_z, .0129) if top_z - table_z > .018 else top_z - table_z), area=float(area),
                closings=[float(c % 360.) for c in closings], top_xy=sub.tolist(), sym=sym, star_r=star_r)


def survey(ctx, stage):
    F = capture(ctx, stage)
    table_z = find_table_z(F)
    base = find_base(ctx, F, table_z)
    pieces = find_pieces(ctx, F, table_z)
    return F, table_z, base, pieces


def dual_servo(ctx, goals, grip=1, max_actions=40, tol=.02):
    """Move both arms at once (each action steps every arm towards its joint goal)."""
    sk = ctx.skills
    io = sk.io
    step = float(ctx.params.get('joint_step', .10))
    used = 0
    for _ in range(int(max_actions)):
        done = True
        for arm, q in goals.items():
            cur = np.asarray(io.joints(arm), float)
            d = np.asarray(q, float) - cur
            e = float(np.max(np.abs(d)))
            if e > tol:
                done = False
            io.q[arm] = cur + d * min(1., step / max(e, 1e-12))
            io.g[arm] = grip
        if done:
            break
        sk._guard()
        io.step()
        used += 1
    return used


def cam_offset(ctx, arm):
    """Wrist camera pose in the TCP frame (rigid), from one rendered wrist frame; cached."""
    cache = ctx.facts.setdefault('cam_X', {})
    if arm not in cache:
        view = getattr(ctx.perception, 'wrist_views', {}).get(arm)
        try:
            Tc = np.asarray(view()['T_world_camera'], float)
            cache[arm] = np.linalg.inv(np.asarray(ctx.skills.io.tcp(arm), float)) @ Tc
        except Exception as exc:
            ctx.log('cam_offset_failed', arm=arm, error=str(exc)[:120])
            cache[arm] = None
    return cache[arm]


def table_look(ctx, arm, T, X):
    """md0: hand pointing down at the clear-view position, yaw chosen so the wrist camera looks at the table
    (rd_depth's joint three-view prediction degrades for all views, head included, when a wrist sees the wall:
    md0 egg). -> (T, q or None, info)."""
    io = ctx.skills.io
    tz = float(ctx.facts.get('table_z', ctx.params.get('table_z_prior', .74)))
    best = None
    for yd in range(0, 360, 30):
        Tc = M.down_pose(ctx, T[:3, 3], yd)
        C = Tc @ X
        dvec = -C[:3, 2]
        if dvec[2] > -.6:
            continue
        hit = C[:3, 3] + dvec * (C[2, 3] - tz) / -dvec[2]
        if not (abs(hit[0]) < .55 and -.4 < hit[1] < .3):
            continue
        q = M._dls(ctx, arm, Tc, io.joints(arm))
        if q is None:
            continue
        score = float(np.max(np.abs(np.asarray(q) - np.asarray(io.joints(arm))))) + abs(hit[1] + .1)
        if best is None or score < best[0]:
            best = (score, Tc, q, dict(yaw=yd, hit=np.round(hit, 3).tolist()))
    if best is None:
        return T, None, None
    ctx.log('table_look', arm=arm, **best[3])
    return best[1], best[2], best[3]


def clear_view(ctx):
    """Both hands out of the head camera's view of the table (outwards, slightly up), in parallel."""
    sk = ctx.skills
    io = sk.io
    p = ctx.params.get('clear_view', {})
    goals = {}
    for arm in io.arms:
        T0 = np.asarray(io.tcp(arm), float)
        sgn = 1. if np.asarray(io.base_transform(arm))[0, 3] > 0 else -1.
        X = cam_offset(ctx, arm) if ctx.params.get('park_table', True) else None
        for d in p.get('offsets', [[.2, -.04, .04], [.16, -.06, .02], [.12, -.08, .06], [.1, 0., .08]]):
            T = T0.copy()
            T[:3, 3] += [sgn * d[0], d[1], d[2]]
            q = None
            if X is not None:
                T, q, look = table_look(ctx, arm, T, X)
            if q is None:
                q = M._dls(ctx, arm, T, io.joints(arm))
            if q is not None:
                goals[arm] = q
                ctx.log('clear_view_goal', arm=arm, offset=d, base=np.asarray(io.base_transform(arm))[:3, 3].round(3).tolist(),
                        tcp0=T0[:3, 3].round(3).tolist())
                break
    return dual_servo(ctx, goals, 1, max_actions=int(p.get('max_actions', 30)))


def fine_servo(ctx, arm, T, grip, tol=.0008, max_actions=10):
    """Close the last millimetres on the encoder TCP: command DLS solutions of the goal shifted by the
    accumulated residual (integral correction of steady tracking error)."""
    io = ctx.skills.io
    T = np.asarray(T, float)
    cmd = T.copy()
    used, settle = 0, int(ctx.params.get('fine_settle', 2))
    q = M._dls(ctx, arm, cmd, io.joints(arm))
    if q is None:
        return used, None
    for _ in range(settle):
        ctx.skills._guard()
        io.q[arm] = q
        io.g[arm] = grip
        io.step()
        used += 1
    for _ in range(int(max_actions)):
        e = T[:3, 3] - np.asarray(io.tcp(arm), float)[:3, 3]
        if float(np.linalg.norm(e)) < tol:
            break
        cmd[:3, 3] += e
        q = M._dls(ctx, arm, cmd, io.joints(arm))
        if q is None:
            break
        ctx.skills._guard()
        io.q[arm] = q
        io.g[arm] = grip
        io.step()
        used += 1
    e = T[:3, 3] - np.asarray(io.tcp(arm), float)[:3, 3]
    return used, float(np.linalg.norm(e))


def obstacles(ctx, exclude_id=None):
    out = []
    for p in ctx.facts.get('pieces', []):
        if p['id'] == exclude_id or p.get('placed'):
            continue
        out.append(dict(xy=p['xy'], top_z=p['top_z'], half=.028, color=p['id']))
    base = ctx.facts['base']
    thick = float(ctx.facts.get('thick', .0129))
    for pg in base['pegs']:
        n = ctx.facts['on_peg'][pg['pole']]
        out.append(dict(xy=pg['xy'], top_z=pg['top_z'], half=.006, color=f"peg{pg['pole']}"))
        if n:
            out.append(dict(xy=pg['xy'], top_z=base['board_z'] + n * thick, half=.028, color=f"stack{pg['pole']}"))
    return out


def grasp_offset(piece, tcp, closing, star_scale=1.):
    """Piece centre minus TCP (world xy) after the jaws close: the jaws centre the piece's extent along
    the closing axis; the other component is unchanged by closing."""
    c = np.asarray(closing[:2], float)
    c /= max(np.linalg.norm(c), 1e-9)
    n = np.array([-c[1], c[0]])
    xy = np.asarray(piece['top_xy'], float)
    centre = np.asarray(piece['xy'], float)
    pc = xy @ c
    lo, hi = np.quantile(pc, [.01, .99])
    along = float(centre @ c - (lo + hi) / 2)
    if piece.get('sym') is not None:
        k = float(star_scale)
        a = np.degrees(np.arctan2(c[1], c[0]))
        m = (a - piece['sym']) % 72.
        if min(m, 72. - m) < 6.:
            along = -.0955 * piece['star_r'] * k
        elif abs(m - 36.) < 6.:
            along = .0955 * piece['star_r'] * k
    elif piece['cls'] == 'orange':
        along = 0.
    across = float((centre - tcp[:2]) @ n)
    return along * c + across * n


def mark_bad(ctx, piece, arm, tilt, glob):
    item = [arm, round(float(tilt))]
    if glob and ctx.params.get('bad_grasp_global', False):
        ctx.facts.setdefault('bad_grasps_glob', []).append(item)
    else:
        ctx.facts.setdefault('bad_by_id', {}).setdefault(piece['id'], []).append(item)


def pick_block(ctx, piece):
    blk = dict(piece, color=piece['id'])
    r = float(ctx.params.get('pole_perp_r', 0.))
    if r <= 0 or not piece.get('closings') or piece.get('restack'):
        return blk
    pegs = np.asarray([pg['xy'] for pg in ctx.facts['base']['pegs']], float)
    v = pegs - np.asarray(piece['xy'], float)
    k = int(np.argmin(np.linalg.norm(v, axis=1)))
    if not .012 <= np.linalg.norm(v[k]) < r:
        return blk
    a = np.degrees(np.arctan2(v[k][1], v[k][0]))

    def rel(c):
        return abs((c - a + 90.) % 180. - 90.)
    cl = sorted(piece['closings'], key=lambda c: -rel(c))
    if ctx.params.get('pole_perp', 'order') == 'strict':
        cl = [c for c in cl if rel(c) >= float(ctx.params.get('pole_perp_min', 45.))] or cl
    blk['closings'] = cl
    if ctx.params.get('pole_lean', False):
        blk['lean_to'] = (v[k] / max(np.linalg.norm(v[k]), 1e-9)).tolist()
    return blk


def place_piece(ctx, piece):
    sk = ctx.skills
    io = sk.io
    base = ctx.facts['base']
    pole = piece['pole']
    peg = base['pegs'][pole]
    count0 = io.action_count
    thick = float(ctx.facts.get('thick', .0129))
    stack_top = base['board_z'] + ctx.facts['on_peg'][pole] * thick
    above_gap = float(ctx.params.get('above_peg_gap', .008))
    target = dict(xy=peg['xy'], top_z=peg['top_z'] + above_gap, gap=0., perp=base['perp'])
    obstacles_top = max([pg['top_z'] for pg in base['pegs']] + [p['top_z'] for p in ctx.facts['pieces']]
                        + [stack_top + thick])
    ev = dict(piece=piece['id'], pole=pole, xy=piece['xy'])
    arm = plan = None
    ctx.facts['bad_grasps'] = list(ctx.facts.get('bad_grasps_glob', [])) + list(ctx.facts.get('bad_by_id', {}).get(piece['id'], []))
    flat_first = piece['cls'] in ctx.params.get('flat_only_classes', ['purple'])
    mild = ctx.params.get('mild_tilts', [0, 20, 35])
    tilt_sets = ([0], None) if flat_first else ((list(mild), None) if mild else (None,))
    last = ctx.facts.get('last_arm')
    pref = [a for a in ctx.params.get('star_arms', ['left']) if a in io.arms] if flat_first else []
    if pref and last not in pref:
        last = None
    if piece.get('force_flatten') and not piece.get('relayed') and ctx.params.get('relay_enabled', True):
        piece['force_flatten'] = False
        ctx.facts['collision_relaxed'] = False
        ev['flatten'] = True
        r = relay_piece(ctx, piece, target, obstacles_top, ev, tilts_b=[0], arms_b=pref or None)
        if r.status == PASS or r.actions > 0:
            return r
    if last is not None and ctx.params.get('prefer_last_arm', True):
        ctx.facts['collision_relaxed'] = False
        ctx.facts['scene_blocks'] = obstacles(ctx, piece['id'])
        arm, plan, _ = M.choose_arm(ctx, pick_block(ctx, piece), target, obstacles_top, tilts=[0], arms=[last])
        if arm is not None:
            ev['collision_relaxed'] = False
            ev['kept_arm'] = True
            tilt_sets = ()
    if pref and arm is None:
        for relaxed in (False, True):
            ctx.facts['collision_relaxed'] = relaxed
            ctx.facts['scene_blocks'] = obstacles(ctx, piece['id'])
            arm, plan, _ = M.choose_arm(ctx, pick_block(ctx, piece), target, obstacles_top, tilts=[0], arms=pref)
            if arm is not None:
                ev['collision_relaxed'] = relaxed
                ev['star_pref'] = True
                tilt_sets = ()
                break
        if arm is None and ctx.params.get('relay_enabled', True) and not piece.get('relayed'):
            ev['why_pref'] = ctx.facts.get('choose_arm_why')
            ctx.facts['collision_relaxed'] = False
            r = relay_piece(ctx, piece, target, obstacles_top, ev, tilts_b=[0], arms_b=pref)
            if r.status == PASS or r.actions > 0:
                return r
    for ti, tilts in enumerate(tilt_sets):
        if ti > 0 and ctx.params.get('relay_enabled', True) and not piece.get('relayed'):
            ev['why_flat'] = ctx.facts.get('choose_arm_why')
            ctx.facts['collision_relaxed'] = False
            r = relay_piece(ctx, piece, target, obstacles_top, ev, tilts_b=[0] if flat_first else list(mild))
            if r.status == PASS or r.actions > 0:
                return r
            dfr = ctx.facts.setdefault('deferred', [])
            if flat_first and ctx.params.get('defer_tilted', True) and piece['id'] not in dfr:
                dfr.append(piece['id'])
                return NodeResult(FAIL, 'deferred', ev, 0)
        relax_opts = (False,) if (ti == 0 and not flat_first and len(tilt_sets) > 1
                                  and ctx.params.get('relax_after_relay', True)) else (False, True)
        for relaxed in relax_opts:
            ctx.facts['collision_relaxed'] = relaxed
            ctx.facts['scene_blocks'] = obstacles(ctx, piece['id'])
            arm, plan, _ = M.choose_arm(ctx, pick_block(ctx, piece), target, obstacles_top, tilts=tilts)
            if arm is not None:
                ev['collision_relaxed'] = relaxed
                break
        if arm is not None:
            break
    if arm is None:
        ev['why'] = ctx.facts.get('choose_arm_why')
        if ctx.params.get('relay_enabled', True) and not flat_first and \
                int(piece.get('relays', 1 if piece.get('relayed') else 0)) < int(ctx.params.get('max_relays', 2)):
            return relay_piece(ctx, piece, target, obstacles_top, ev)
        ctx.facts['collision_relaxed'] = False
        return NodeResult(FAIL, 'no_feasible_arm', ev, 0)
    ev.update(arm=arm, closing=plan['closing'], tilt=plan.get('tilt'))
    ctx.log('piece_plan', **ev)
    try:
        ev['cleared_other'] = M.clear_other_arm(ctx, arm)
        ev['ph_clear'] = io.action_count - count0
        M.approach(ctx, arm, plan, obstacles_top)
        ev['ph_approach'] = io.action_count - count0
        pegs_xy = np.asarray([pg['xy'] for pg in base['pegs']], float)
        if ctx.params.get('prelook', 'off') != 'off' and is_refound(piece) and not piece.get('restack') and \
                float(np.min(np.linalg.norm(pegs_xy - np.asarray(piece['xy'], float), axis=1))) < \
                float(ctx.params.get('prelook_peg_r', .06)):
            try:
                ev['prelook'] = prelook(ctx, arm, piece)
            except Exception as exc:
                ev['prelook'] = dict(error=str(exc)[:160])
            pl = ev['prelook']
            if ctx.params.get('prelook') == 'act' and pl.get('threaded') and \
                    pl['dpeg_mm'] < float(ctx.params.get('prelook_thread_r', .03)) * 1000:
                ctx.facts['collision_relaxed'] = False
                return NodeResult(FAIL, 'prelook_threaded', ev, io.action_count - count0)
            h_mem = ctx.facts.get('flat_h_med')
            tall = piece['top_z'] - float(ctx.facts['table_z']) >= float(ctx.params.get('offboard_max_h', .024))
            pushed = ctx.facts.setdefault('pushout_spots', [])
            if ctx.params.get('prelook_pushout', False) and pl.get('hole_table') and tall and \
                    not any(np.linalg.norm(np.asarray(q, float) - np.asarray(piece['xy'], float)) < .02 for q in pushed):
                pushed.append([float(v) for v in piece['xy']])
                try:
                    pl['pushout'] = push_out(ctx, arm, piece)
                except Exception as exc:
                    pl['pushout'] = dict(status='error', error=str(exc)[:160])
                if pl['pushout'].get('status') in ('pushed', 'motion_failed'):
                    ctx.facts['collision_relaxed'] = False
                    return NodeResult(FAIL, 'pushed_out', ev, io.action_count - count0)
            if ctx.params.get('prelook_flat', False) and pl.get('hole_table') and h_mem is not None and \
                    piece['top_z'] - float(ctx.facts['table_z']) < float(ctx.params.get('offboard_max_h', .024)):
                dz = piece['top_z'] - (float(ctx.facts['table_z']) + float(h_mem))
                if dz > .002:
                    G2 = np.asarray(plan['grasp'], float).copy()
                    G2[2, 3] -= dz
                    floor = float(ctx.facts['table_z']) + float(ctx.params.get('grasp', {}).get('hand_floor_clearance', .004))
                    if M.hand_clear(ctx, arm, G2, floor):
                        try:
                            plan = dict(plan, grasp=G2, qs_down=M.cart_qs(ctx, arm, np.asarray(io.tcp(arm), float), G2,
                                                                         io.joints(arm)))
                            piece = dict(piece, top_z=piece['top_z'] - dz)
                            pl['flat_dz_mm'] = round(dz * 1000, 1)
                        except IKFailure:
                            pl['flat_ik'] = False
        ftol = (sk.p['final_pos_tol'], sk.p['rot_tol'])
        M.run_qs(ctx, arm, plan['qs_down'], 1, T_final=plan['grasp'], ttol=ftol)
    except IKFailure as exc:
        mark_bad(ctx, piece, arm, plan.get('tilt', 0.), glob=True)
        ev.update(phase='approach', diagnostics=exc.diagnostics)
        M.lift_away(ctx, arm)
        ctx.facts['collision_relaxed'] = False
        return NodeResult(FAIL, 'approach_failed', ev, io.action_count - count0)
    try:
        tcp_close = np.asarray(io.tcp(arm), float)
        M.grip_settle(ctx, arm, 0, int(ctx.params.get('close_settle_actions', 8)))
        if piece.get('restack') and ctx.params.get('restack_close_only', False):
            sk._hold(arm, 0, int(ctx.params.get('restack_close_hold', 2)))
            M.open_hand(ctx, arm, int(ctx.params.get('restack_open_actions', 3)))
            M.lift_away(ctx, arm, ctx.params.get('restack_lift', [.05, .03]))
            ctx.facts['collision_relaxed'] = False
            ev['actions'] = io.action_count - count0
            return NodeResult(FAIL, 'restack_closed', ev, ev['actions'])
        contact = sk._jaw_contact(arm)
        ev['jaw_contact'] = contact
        ev['fingers'] = np.asarray(io.fingers(arm), float).round(4).tolist()
        if contact is False:
            mark_bad(ctx, piece, arm, plan.get('tilt', 0.), glob=False)
            M.open_hand(ctx, arm)
            M.lift_away(ctx, arm)
            ctx.facts['collision_relaxed'] = False
            return NodeResult(FAIL, 'empty_grasp', ev, io.action_count - count0)
        tilt = abs(float(plan.get('tilt') or 0.))
        gref = (ctx.params.get('grip_gap_ref') or {}).get(piece['cls'])
        gref = gref and ((ctx.facts.get('gap_ref') or {}).get(piece['cls']) or gref)
        if ctx.params.get('shallow_check', True) and gref and tilt >= float(ctx.params.get('shallow_min_tilt', 20)) and \
                sum(ev['fingers']) < float(ctx.params.get('shallow_ratio', .7)) * float(gref):
            ev['gap_ref'] = round(float(gref), 4)
            mark_bad(ctx, piece, arm, plan.get('tilt', 0.), glob=False)
            M.open_hand(ctx, arm)
            M.lift_away(ctx, arm)
            ctx.facts['collision_relaxed'] = False
            return NodeResult(FAIL, 'shallow_grasp', ev, io.action_count - count0)
        off = grasp_offset(piece, tcp_close[:3, 3], tcp_close[:3, 1], float(ctx.params.get('star_along_scale', 2.)))
        info = dict(bottom_offset=float(tcp_close[2, 3] - piece['bottom_z']), xy_offset=(-off).tolist(),
                    top_offset=float(tcp_close[2, 3] - piece['top_z']))
        ev['grasp_offset_mm'] = (off * 1000).round(2).tolist()
        carry = M.carry_plan(ctx, arm, dict(piece, color=piece['id']), target, tcp_close[:3, :3], tcp_close, info,
                             obstacles_top, io.joints(arm))
        if carry is None:
            mark_bad(ctx, piece, arm, plan.get('tilt', 0.), glob=True)
            raise IKFailure(dict(reason='carry_plan_rejected_after_grasp', arm=arm))
        M.run_qs(ctx, arm, carry['qs_lift'], 0)
        ev['held_lift'] = sk._jaw_contact(arm)
        lift_empty = ctx.params.get('lift_abort', False) and ev['held_lift'] is False
        if ctx.params.get('lift_colour', False):
            try:
                ev['lift_px'] = lift_colour_px(ctx, arm, piece)
                lift_empty = ev['lift_px'] < int(ctx.params.get('lift_min_px', 8000))
            except Exception as exc:
                ev['lift_px_error'] = str(exc)[:160]
        if lift_empty:
            mark_bad(ctx, piece, arm, plan.get('tilt', 0.), glob=False)
            M.open_hand(ctx, arm)
            M.lift_away(ctx, arm)
            ctx.facts['collision_relaxed'] = False
            ev['ph_lift'] = io.action_count - count0
            return NodeResult(FAIL, 'lost_piece', ev, io.action_count - count0)
        if ctx.params.get('inhand_measure', True):
            ev['inhand'] = inhand_offset(ctx, arm, piece, off)
        ev['ph_lift'] = io.action_count - count0
        with M.with_params(ctx, {'joint_step': ctx.params.get('transit', {}).get('carry_joint_step')}):
            M.run_qs(ctx, arm, carry['qs_move'], 0, max_actions=int(ctx.params.get('transport_max_actions', 60)))
        ev['ph_move'] = io.action_count - count0
        M.run_qs(ctx, arm, carry['qs_down'], 0, T_final=carry['place'], ttol=(.003, sk.p['rot_tol']))
        T_above = carry['place']
        n_fine, err_above = fine_servo(ctx, arm, T_above, 0, tol=float(ctx.params.get('fine_tol', .0008)))
        ev.update(fine_above_actions=n_fine, err_above_mm=None if err_above is None else round(err_above * 1000, 2),
                  yaw_delta=carry['yaw_delta'])
        ev['held_above'] = sk._jaw_contact(arm)
        if ctx.params.get('wrist_align', True):
            T_above, ev['wrist'] = wrist_align(ctx, arm, piece, T_above, info, peg)
        elif flat_first and ctx.params.get('star_wrist_align', True):
            with M.with_params(ctx, {'wrist_max_corr': ctx.params.get('star_wrist_max_corr', .0045),
                                     'wrist_iters': ctx.params.get('star_wrist_iters', 3)}):
                T_above, ev['wrist'] = wrist_align(ctx, arm, piece, T_above, info, peg)
        elif flat_first and ctx.params.get('star_wrist_log', True):
            try:
                z_top = held_top(ctx, arm, info, thick)
                hxy, hinfo = hole_measure(ctx, arm, piece, z_top, np.asarray(peg['xy'], float), f"hole_{piece['id']}")
                if hxy is not None:
                    hinfo['corr_mm'] = ((np.asarray(peg['xy'], float) - hxy) * 1000).round(2).tolist()
                ev['wrist_log'] = hinfo
            except Exception as exc:
                ev['wrist_log'] = dict(error=str(exc)[:160])
        w_log = ev.get('wrist') if isinstance(ev.get('wrist'), list) else []
        if ctx.params.get('lost_abort', True) and ev['held_above'] is False and \
                not any('corr_mm' in x for x in w_log):
            mark_bad(ctx, piece, arm, plan.get('tilt', 0.), glob=False)
            M.open_hand(ctx, arm)
            M.lift_away(ctx, arm)
            ctx.facts['collision_relaxed'] = False
            return NodeResult(FAIL, 'lost_piece', ev, io.action_count - count0)
        bottom_offset = info['bottom_offset']
        T_down = T_above.copy()
        T_down[2, 3] = stack_top + float(ctx.params.get('thread_gap', .002)) + bottom_offset
        floor = base['board_z'] + float(ctx.params.get('board_clearance', .003))
        for _ in range(15):
            if M.hand_clear(ctx, arm, T_down, floor):
                break
            T_down[2, 3] += .002
        ev['thread_depth_mm'] = round((peg['top_z'] - (T_down[2, 3] - bottom_offset)) * 1000, 1)
        try:
            qs = M.cart_qs(ctx, arm, T_above, T_down, io.joints(arm))
            M.run_qs(ctx, arm, qs, 0, T_final=T_down, ttol=(.002, sk.p['rot_tol']), max_actions=20)
        except IKFailure as exc:
            ev['thread_ik'] = exc.diagnostics
        _, err_down = fine_servo(ctx, arm, T_down, 0, tol=.0012, max_actions=4)
        ev['err_down_mm'] = None if err_down is None else round(err_down * 1000, 2)
        ev['tcp_down_z_err_mm'] = round((float(io.tcp(arm)[2, 3]) - T_down[2, 3]) * 1000, 2)
        ev['ph_thread'] = io.action_count - count0
        M.open_hand(ctx, arm, int(ctx.params.get('release_settle_actions', 6)))
        M.lift_away(ctx, arm, ctx.params.get('retreat_heights', [.07, .05, .03]))
    except IKFailure as exc:
        ev.update(diagnostics=exc.diagnostics)
        if io.g[arm] == 0:
            M.open_hand(ctx, arm)
            M.lift_away(ctx, arm)
        ctx.facts['collision_relaxed'] = False
        return NodeResult(FAIL, 'motion_failed', ev, io.action_count - count0)
    ctx.facts['collision_relaxed'] = False
    ctx.facts['last_arm'] = arm
    if ev.get('held_above') and not plan.get('tilt'):
        ctx.facts.setdefault('gap_ref', {}).setdefault(piece['cls'], float(sum(ev['fingers'])))
    ev['actions'] = io.action_count - count0
    return NodeResult(PASS, None, ev, ev['actions'])


def is_refound(piece):
    """A piece record from a later resurvey / relay (id beyond '<cls><n>')."""
    return not piece['id'][len(piece['cls']):].isdigit()


def prelook(ctx, arm, piece):
    base = ctx.facts['base']
    tz = float(ctx.facts['table_z'])
    F = capture(ctx, f"pre_{piece['id']}", wrist=arm)
    m = F['valid'] & (F['S'] > .45) & (F['V'] > .25) & class_mask(hue_map(F['rgb']), piece['cls'])
    lab, n = ndimage.label(m)
    H, W = m.shape
    uv0 = project(F, [*piece['xy'], tz + .013])
    best = None
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < 200:
            continue
        vv, uu = np.nonzero(sel)
        dd = float(np.min(np.hypot(uu - uv0[0], vv - uv0[1])))
        if best is None or dd < best[0]:
            best = (dd, sel)
    out = dict(arm=arm, frame=F['frame'])
    if best is None or best[0] > float(ctx.params.get('prelook_match_px', 40)):
        out['found'] = False
        return out
    sel = best[1]
    hole = ndimage.binary_opening(ndimage.binary_fill_holes(sel) & ~sel, iterations=1)
    pg = base['pegs'][int(piece['pole'])]
    hits = 0
    for zz in np.linspace(base['board_z'], pg['top_z'], 12):
        u, v = (int(round(c)) for c in project(F, [*pg['xy'], zz]))
        hits += int(0 <= u < W and 0 <= v < H and bool(hole[v, u]))
    out.update(found=True, px=int(sel.sum()), match_px=round(best[0], 1), hole_px=int(hole.sum()), axis_hits=hits,
               dpeg_mm=round(float(np.linalg.norm(np.asarray(piece['xy'], float) - np.asarray(pg['xy'], float))) * 1000, 1))
    out['threaded'] = hits >= int(ctx.params.get('prelook_axis_hits', 3))
    if hole.sum() >= 80:
        hv, hs = float(np.median(F['V'][hole])), float(np.median(F['S'][hole]))
        out.update(hole_v=round(hv, 2), hole_s=round(hs, 2))
        out['hole_table'] = (not out['threaded']) and hv < float(ctx.params.get('prelook_wood_v', .7)) and \
            hs > float(ctx.params.get('prelook_wood_s', .3))
    return out


def push_out(ctx, arm, piece):
    sk = ctx.skills
    io = sk.io
    base = ctx.facts['base']
    tz = float(ctx.facts['table_z'])
    pegs = np.asarray([pg['xy'] for pg in base['pegs']], float)
    a, b = pegs[0], pegs[-1]
    xy = np.asarray(piece['xy'], float)
    ab = b - a
    t = float(np.clip((xy - a) @ ab / max(float(ab @ ab), 1e-12), 0., 1.))
    n = xy - (a + t * ab)
    if np.linalg.norm(n) < .01:
        return dict(status='on_line')
    n = n / np.linalg.norm(n)
    back, fwd = float(ctx.params.get('pushout_back', .025)), float(ctx.params.get('pushout_fwd', .05))
    z = max(tz + float(ctx.params.get('pushout_z', .022)), float(base['board_z']) + .008)
    start = xy - back * n
    occ = [pegs[q] for q in range(len(pegs)) if ctx.facts['on_peg'].get(q, 0) > 0]
    if occ and float(np.min(np.linalg.norm(np.asarray(occ) - start, axis=1))) < float(ctx.params.get('pushout_stack_r', .035)):
        return dict(status='near_stack')
    out = dict(dir=n.round(2).tolist(), z_mm=round((z - tz) * 1000, 1))
    c = float(np.degrees(np.arctan2(n[1], n[0])))
    for cc in (c, c + 90.):
        side = M.down_pose(ctx, [*start, z], cc)
        for _ in range(5):
            if M.hand_clear(ctx, arm, side, tz + .002):
                break
            side[2, 3] += .003
        end = side.copy()
        end[:2, 3] = xy + fwd * n
        pre = side.copy()
        pre[2, 3] += float(ctx.params.get('push_pre_h', .06))
        try:
            q0 = io.joints(arm)
            qs_pre = M.cart_qs(ctx, arm, np.asarray(io.tcp(arm), float), pre, q0)
            qs_side = M.cart_qs(ctx, arm, pre, side, qs_pre[-1])
            qs_end = M.cart_qs(ctx, arm, side, end, qs_side[-1])
        except IKFailure:
            continue
        count0 = io.action_count
        try:
            sk._hold(arm, 0, 4)
            M.run_qs(ctx, arm, qs_pre, 0, max_actions=20)
            M.run_qs(ctx, arm, qs_side, 0, max_actions=15)
            M.run_qs(ctx, arm, qs_end, 0, max_actions=15)
            out['status'] = 'pushed'
        except IKFailure as exc:
            out.update(status='motion_failed', diag=str(exc.diagnostics)[:120] if hasattr(exc, 'diagnostics') else str(exc)[:120])
        M.lift_away(ctx, arm, [.06, .04])
        M.open_hand(ctx, arm, 3)
        out['actions'] = io.action_count - count0
        return out
    out['status'] = 'no_ik'
    return out


def hole_measure(ctx, arm, piece, z_top, peg_xy, stage):
    """Wrist-camera view of the held piece above the peg: the hole is the region enclosed by the
    piece's top face (depth band at z_top); its pixels are projected onto the plane z = z_top and
    averaged. Returns (hole_xy, info) with hole_xy None when not measurable."""
    F = capture(ctx, stage, wrist=arm)
    P, K, T = F['P'], F['K'], F['T']
    z = P[..., 2]
    s_min, v_min = (.3, .1) if piece['cls'] == 'blue' else (.45, .25)
    colour = (F['S'] > s_min) & (F['V'] > v_min) & class_mask(hue_map(F['rgb']), piece['cls'])
    Xa = ray_plane(F, F['valid'], z_top)
    nr = np.zeros(z.shape, bool)
    nr[F['valid']] = np.linalg.norm(Xa[:, :2] - peg_xy, axis=-1) < .03
    z_ref = float(np.median(z[nr & colour])) if np.sum(nr & colour) > 100 else z_top
    band = F['valid'] & (np.abs(z - z_ref) < float(ctx.params.get('hole_band', .009)))
    Xp = np.full(P.shape, np.inf)
    Xp[band] = ray_plane(F, band, z_top)
    near = np.linalg.norm(Xp[..., :2] - peg_xy, axis=-1) < .045
    top = band & near & colour
    if top.sum() < 200:
        return None, dict(top_px=int(top.sum()))
    vr = float(ctx.params.get('hole_face_vratio', .9))
    if vr > 0:
        Vs = ndimage.median_filter(F['V'], size=int(ctx.params.get('hole_v_smooth', 3)))
        top = ndimage.binary_closing(ndimage.binary_opening(top & (Vs > vr * float(np.median(Vs[top])))), iterations=2)
        if top.sum() < 200:
            return None, dict(top_px=int(top.sum()), lit=True)
    if ctx.params.get('hole_rgb_face', True):
        Vs = ndimage.median_filter(F['V'], size=int(ctx.params.get('hole_v_smooth', 3)))
        lit = colour & F['valid']
        H0, W0 = z.shape
        uv = project(F, np.r_[peg_xy, z_top])
        yy, xx = np.mgrid[0:H0, 0:W0]
        disc = (xx - uv[0]) ** 2 + (yy - uv[1]) ** 2 < float(ctx.params.get('hole_disc_px', 90)) ** 2
        if np.sum(lit & disc) > 200:
            lit &= Vs > vr * float(np.median(Vs[lit & disc]))
            lit = ndimage.binary_closing(ndimage.binary_opening(lit), iterations=2)
            lab0, n0 = ndimage.label(lit)
            if n0:
                cnt = ndimage.sum(disc, lab0, range(1, n0 + 1))
                top2 = lab0 == int(np.argmax(cnt)) + 1
                if top2.sum() >= 200:
                    top = top2
    filled = ndimage.binary_fill_holes(top)
    hole = filled & ~top
    if not hole.any() and ctx.params.get('hole_hull', True):
        try:
            from scipy.spatial import Delaunay
            ys, xs = np.nonzero(top)
            pts = np.stack([xs, ys], 1)[:: max(1, int(top.sum()) // 3000)]
            tri = Delaunay(pts)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            gy, gx = np.mgrid[y0:y1, x0:x1]
            inside = np.zeros_like(top)
            inside[y0:y1, x0:x1] = (tri.find_simplex(np.stack([gx.ravel(), gy.ravel()], 1)) >= 0).reshape(gy.shape)
            dark = ndimage.median_filter(F['V'], size=3) < .6 * float(np.median(F['V'][top]))
            hole = ndimage.binary_opening(inside & ~top & dark)
        except Exception:
            pass
    lab, n = ndimage.label(hole)
    H, W = z.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dirs = np.stack([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones_like(u, float)], -1) @ T[:3, :3].T
    o = T[:3, 3]
    best = None
    for i in range(1, n + 1):
        sel = lab == i
        k = int(sel.sum())
        if k < 15:
            continue
        dd = dirs[sel]
        t = (z_top - o[2]) / dd[:, 2]
        X = o[None] + t[:, None] * dd
        c = X[:, :2].mean(0)
        rad = float(np.sqrt(np.mean(np.sum((X[:, :2] - c) ** 2, axis=1)) * 2))
        dist = float(np.linalg.norm(c - peg_xy))
        if rad > .009 or rad < float(ctx.params.get('hole_min_r', .0025)) \
                or dist > float(ctx.params.get('hole_max_dist', .008)):
            continue
        if best is None or k > best[2]:
            best = (dist, c, k, rad)
    if best is None:
        return None, dict(top_px=int(top.sum()), holes=int(n))
    return best[1], dict(top_px=int(top.sum()), hole_px=best[2], hole_r_mm=round(best[3] * 1000, 2),
                         frame=F['frame'], cam=o.tolist())


def wrist_seat(ctx, arm, piece):
    base = ctx.facts['base']
    peg = base['pegs'][piece['pole']]
    peg_xy = np.asarray(peg['xy'], float)
    thick = float(ctx.facts.get('thick', .0129))
    n = ctx.facts['on_peg'][piece['pole']]
    expect = base['board_z'] + (n + 1) * thick
    try:
        with M.with_params(ctx, {'hole_max_dist': float(ctx.params.get('wseat_max_dist', .03))}):
            hxy, hinfo = hole_measure(ctx, arm, piece, expect, peg_xy, f"wseat_{piece['id']}")
    except Exception as exc:
        return dict(error=str(exc)[:160], seated=None)
    out = dict(src='wrist', expect_mm=round((expect - base['board_z']) * 1000, 1), **{k: v for k, v in hinfo.items() if k != 'cam'})
    if hinfo.get('cam') is not None:
        out['cam'] = np.round(hinfo['cam'], 4).tolist()
    if hxy is None:
        out['seated'] = None
        return out
    o = np.asarray(hinfo['cam'], float)
    d = np.r_[hxy, expect] - o
    t = float((peg_xy - o[:2]) @ d[:2] / max(float(d[:2] @ d[:2]), 1e-12))
    X = o + t * d
    miss = X[:2] - peg_xy
    zt = float(X[2])
    centred = float(np.linalg.norm(miss)) < float(ctx.params.get('wseat_miss', .004))
    out.update(top_mm=round((zt - base['board_z']) * 1000, 1), miss_mm=(miss * 1000).round(1).tolist(),
               centre_off_mm=((hxy - peg_xy) * 1000).round(1).tolist(),
               seated=bool(centred and abs(zt - expect) < float(ctx.params.get('wseat_tol', .006))))
    n_cls = ctx.facts.get('n_by_cls', {}).get(piece['cls'], 0)
    if not out['seated'] and centred and ctx.params.get('wseat_levels', False):
        for k in range(n + 2, n_cls + 1):
            if abs(zt - (base['board_z'] + k * thick)) < float(ctx.params.get('level_tol', .005)):
                out.update(seated=True, level=k)
                break
    if not out['seated'] and centred and ctx.params.get('wseat_up1', True):
        k = n + 2
        rs = ctx.facts.get('resurvey_n', 0)
        k_max = n_cls - sum(1 for q in ctx.facts.get('pieces', []) if q['cls'] == piece['cls']
                            and q.get('seen_rs') == rs and not q.get('placed') and q['id'] != piece['id'])
        out['level_cap'] = k_max
        if k <= k_max and abs(zt - (base['board_z'] + k * thick)) < float(ctx.params.get('level_tol', .005)) \
                and zt < float(peg['top_z']) + float(ctx.params.get('wseat_up_tip', .004)):
            out.update(seated=True, level=k, up1=True)
    out['high'] = bool(not out['seated'] and centred and zt > expect + float(ctx.params.get('wseat_high', .009)))
    if centred and not str(piece['id']).startswith('audit'):
        ctx.facts.setdefault('wseat_pose', {})[piece['pole']] = dict(
            arm=arm, T=np.asarray(ctx.skills.io.tcp(arm), float).tolist(), q=np.asarray(ctx.skills.io.joints(arm), float).tolist(), k=n + 1)
    wc = ctx.params.get('wcal_table') or {}
    key = f"{piece['pole']},{n + 1}"
    if ctx.params.get('wcal', False) and centred and n + 1 >= 2 and key in wc:
        zr = (zt - base['board_z']) * 1000
        W = float(wc[key])
        lo, hi = float(ctx.params.get('wcal_lo', .004)) * 1000, float(ctx.params.get('wcal_hi', .006)) * 1000
        Wn = wc.get(f"{piece['pole']},{n + 2}")
        if zr < W - lo and not ctx.params.get('wcal_low_veto', True):
            out.update(wcal_mm=round(zr - W, 1), wcal_low_kept=True)
            return out
        if W - lo <= zr <= W + hi:
            out.update(seated=True, level=None, up1=False, high=False)
        elif Wn is not None and n + 2 <= out.get('level_cap', n_cls) and abs(zr - float(Wn)) <= lo and \
                zt < float(peg['top_z']) + float(ctx.params.get('wseat_up_tip', .004)):
            out.update(seated=True, level=n + 2, up1=True, high=False)
        else:
            out.update(seated=False, level=None, up1=False, high=bool(zr > W + hi), low=bool(zr < W - lo))
        out.update(calibrated=True, wcal_mm=round(zr - W, 1))
    return out


def wrist_seat2(ctx, arm, piece, w1):
    """md0 it23b: second seat view from the OTHER arm's wrist camera, from the other side of the peg (same distance and height as the placing arm's view, azimuth on the other arm's side)."""
    io = ctx.skills.io
    others = [a for a in io.arms if a != arm]
    if not others:
        return dict(skipped='no_other')
    B = others[0]
    if w1.get('cam') is None:
        XA = cam_offset(ctx, arm)
        if XA is None:
            return dict(skipped='no_cam')
        w1 = dict(w1, cam=(np.asarray(io.tcp(arm), float) @ XA)[:3, 3].tolist())
    base = ctx.facts['base']
    peg = base['pegs'][piece['pole']]
    peg_xy = np.asarray(peg['xy'], float)
    thick = float(ctx.facts.get('thick', .0129))
    expect = base['board_z'] + (ctx.facts['on_peg'][piece['pole']] + 1) * thick
    o1 = np.asarray(w1['cam'], float)
    target = np.r_[peg_xy, expect]
    L0 = float(np.linalg.norm(o1 - target))
    a1 = float(np.arctan2(o1[1] - peg_xy[1], o1[0] - peg_xy[0]))
    TA = np.asarray(io.tcp(arm), float)
    rej = dict(sep=0, cross=0, ik=0)

    def search(C_arm, q0, gap):
        Xc = cam_offset(ctx, C_arm)
        if Xc is None:
            return None
        sg = 1. if np.asarray(io.base_transform(C_arm))[0, 3] > 0 else -1.
        best = None
        for yd in range(0, 360, 15):
            T0 = M.down_pose(ctx, [0., 0., 0.], yd)
            C = T0 @ Xc
            ax = -C[:3, 2]
            if ax[2] > -.5:
                continue
            for L in (L0, .85 * L0, 1.2 * L0):
                cam = target - ax * L
                az = float(np.arctan2(cam[1] - peg_xy[1], cam[0] - peg_xy[0]))
                if abs(np.angle(np.exp(1j * (az - a1)))) < np.radians(float(ctx.params.get('wseat2_min_sep_deg', 60))):
                    rej['sep'] += 1
                    continue
                T = T0.copy()
                T[:3, 3] = cam - C[:3, 3]
                if gap and (sg * (T[0, 3] - TA[0, 3]) < float(ctx.params.get('wseat2_side_gap', .05)) or
                            float(np.linalg.norm(T[:3, 3] - TA[:3, 3])) < float(ctx.params.get('wseat2_arm_gap', .12))):
                    rej['cross'] += 1
                    continue
                q = M._dls(ctx, C_arm, T, q0)
                if q is None:
                    rej['ik'] += 1
                    continue
                cost = float(np.max(np.abs(np.asarray(q) - q0)))
                if best is None or cost < best[0]:
                    best = (cost, q, round(float(np.degrees(az))), yd)
                break
        return best

    best = search(B, np.asarray(io.joints(B), float), True)
    if best is None and ctx.params.get('wseat2_same_arm', True):
        best = search(arm, np.asarray(io.joints(arm), float), False)
        B = arm if best is not None else B
    if best is None:
        return dict(skipped='no_pose', rej=rej)
    M.bg_cancel(ctx, B)
    used = dual_servo(ctx, {B: best[1]}, 1, max_actions=int(ctx.params.get('wseat2_max_actions', 30)), tol=.03)
    out = dict(arm=B, same_arm=B == arm, az=best[2], yaw=best[3], move=used, rej=rej)
    try:
        with M.with_params(ctx, {'hole_max_dist': float(ctx.params.get('wseat_max_dist', .03))}):
            hxy, hinfo = hole_measure(ctx, B, piece, expect, peg_xy, f"wseat2_{piece['id']}")
    except Exception as exc:
        return dict(out, error=str(exc)[:160])
    out.update({k: v for k, v in hinfo.items() if k != 'cam'})
    if hxy is None:
        return out
    o = np.asarray(hinfo['cam'], float)
    d = np.r_[hxy, expect] - o
    t = float((peg_xy - o[:2]) @ d[:2] / max(float(d[:2] @ d[:2]), 1e-12))
    Xp = o + t * d
    miss = Xp[:2] - peg_xy
    out.update(top_mm=round((float(Xp[2]) - base['board_z']) * 1000, 1), miss_mm=(miss * 1000).round(1).tolist(),
               expect_mm=round((expect - base['board_z']) * 1000, 1),
               centred=bool(float(np.linalg.norm(miss)) < float(ctx.params.get('wseat_miss', .004))))
    return out


def second_view(ctx, arm, piece, w1):
    """md0 it23b: when the placing wrist is unsure -- a centred top >= wseat2_low levels below the expected one
    (level >= 2), a one-level-up reading (up1), or no hole at all -- the other wrist looks too. Returns
    (chk or None, log): both views low -> not seated; the second at the expected level -> seated; else None
    (the old head/wrist logic decides; an unconfirmed up1 is dropped)."""
    if not ctx.params.get('wseat2', False) or w1.get('error'):
        return None
    thick_mm = float(ctx.facts.get('thick', .0129)) * 1000
    exp = float(w1.get('expect_mm') or 0)
    lvl = round(exp / thick_mm)
    centred = w1.get('miss_mm') is not None and \
        float(np.linalg.norm(w1['miss_mm'])) < float(ctx.params.get('wseat_miss', .004)) * 1000
    low = centred and not w1.get('seated') and lvl >= 2 and \
        w1['top_mm'] < exp - float(ctx.params.get('wseat2_low', .6)) * thick_mm
    up = bool(w1.get('up1')) and ctx.params.get('wseat2_up1', True)
    none = w1.get('seated') is None and ctx.params.get('wseat2_none', True) and lvl >= 2
    if not (low or up or none):
        return None
    log = wrist_seat2(ctx, arm, piece, w1)
    log['why'] = 'low' if low else 'up1' if up else 'none'
    ctx.log('wseat2', piece=piece['id'], **{k: v for k, v in log.items() if k not in ('frame',)})
    if log.get('top_mm') is None or not log.get('centred'):
        if up:
            w1.update(seated=False, up1_unconfirmed=True, level=None)
        return None, log
    z2 = float(log['top_mm'])
    tol = float(ctx.params.get('wseat_tol', .006)) * 1000
    if up:
        if abs(z2 - (exp + thick_mm)) < float(ctx.params.get('level_tol', .005)) * 1000:
            return dict(w1, src='wrist', wrist2=z2), log
        w1.update(seated=False, up1_unconfirmed=True, level=None)
    if abs(z2 - exp) < tol:
        return dict(src='wrist', seated=True, wrist2=z2, top_mm=z2, expect_mm=exp, wrist1=w1.get('top_mm')), log
    if (low or up) and z2 < exp - float(ctx.params.get('wseat2_low', .6)) * thick_mm or \
            none and z2 < exp - float(ctx.params.get('wseat2_none_low', .8)) * thick_mm:
        top = z2 if w1.get('top_mm') is None or up else (z2 + float(w1['top_mm'])) / 2
        return dict(src='wrist2', seated=False, top_mm=round(top, 1), expect_mm=exp, wrist1=w1.get('top_mm'),
                    wrist2=z2, centre_off_mm=[0., 0.]), log
    return None, log


def held_top(ctx, arm, info, thick):
    """Top-face height of the held piece. md0: from the piece's measured top (model depth +-1 mm) rather than
    table_z + thickness (model table_z runs 3-4 mm low; the off-axis wrist ray turns that into 2-3 mm of xy)."""
    tcp_z = float(ctx.skills.io.tcp(arm)[2, 3])
    if info.get('top_offset') is not None and ctx.params.get('held_top_from_top', True):
        return tcp_z - info['top_offset']
    return tcp_z - info['bottom_offset'] + thick


def wrist_align(ctx, arm, piece, T_above, info, peg):
    """Closed-loop xy alignment of the held piece's hole over the peg from the wrist camera."""
    thick = float(ctx.facts.get('thick', .0129))
    peg_xy = np.asarray(peg['xy'], float)
    log = []
    T = np.asarray(T_above, float).copy()
    max_corr = float(ctx.params.get('wrist_max_corr', .004))
    for it in range(int(ctx.params.get('wrist_iters', 2))):
        z_top = held_top(ctx, arm, info, thick)
        try:
            hxy, hinfo = hole_measure(ctx, arm, piece, z_top, peg_xy, f"hole_{piece['id']}_{it}")
        except Exception as exc:
            log.append(dict(error=str(exc)[:160]))
            break
        if hxy is None:
            log.append(hinfo)
            break
        corr = peg_xy - hxy
        hinfo['corr_mm'] = (corr * 1000).round(2).tolist()
        log.append(hinfo)
        if float(np.linalg.norm(corr)) > max_corr:
            hinfo['rejected'] = True
            break
        if float(np.linalg.norm(corr)) < float(ctx.params.get('wrist_tol', .0005)):
            break
        T2 = T.copy()
        T2[:2, 3] += corr
        _, err = fine_servo(ctx, arm, T2, 0, tol=float(ctx.params.get('fine_tol', .0008)))
        if err is None:
            break
        T = T2
    return T, log


def inhand_offset(ctx, arm, piece, predicted):
    """Log-only: head-frame top-face centroid of the held piece minus TCP, vs the predicted offset."""
    try:
        F = capture(ctx, f"inhand_{piece['id']}")
        tcp = np.asarray(ctx.skills.io.tcp(arm), float)[:3, 3]
        P = F['P']
        m = F['valid'] & (F['S'] > .45) & (F['V'] > .3) & class_mask(hue_map(F['rgb']), piece['cls'])
        d = np.linalg.norm(P[..., :2] - tcp[:2], axis=-1)
        sel = m & (d < .05) & (np.abs(P[..., 2] - tcp[2]) < .03)
        if sel.sum() < 20:
            return dict(points=int(sel.sum()))
        pts = P[sel]
        zt = float(np.quantile(pts[:, 2], .98))
        top = pts[pts[:, 2] > zt - .002]
        meas = top[:, :2].mean(0) - tcp[:2]
        return dict(points=int(len(top)), measured_mm=(meas * 1000).round(2).tolist(),
                    predicted_mm=(np.asarray(predicted) * 1000).round(2).tolist(),
                    diff_mm=round(float(np.linalg.norm(meas - predicted)) * 1000, 2))
    except Exception as exc:
        return dict(error=str(exc)[:200])


def lift_colour_px(ctx, arm, piece):
    io = ctx.skills.io
    F = capture(ctx, f"lift_{piece['id']}", wrist=arm)
    m = F['valid'] & (F['S'] > .45) & (F['V'] > .3) & class_mask(hue_map(F['rgb']), piece['cls'])
    pts = F['P'][m]
    E = np.asarray(io.link_transforms(arm)[io.arms[arm].ee_link_name], float)
    ee = (np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(E).T)[:, :3]
    lo, hi = (np.asarray(ctx.params.get(k, d), float) for k, d in
              (('lift_box_lo', [.115, -.035, -.035]), ('lift_box_hi', [.172, .035, .04])))
    return int(np.all((ee >= lo) & (ee <= hi), axis=1).sum())


def side_clear(ctx, arm):
    io = ctx.skills.io
    T0 = np.asarray(io.tcp(arm), float)
    sgn = 1. if np.asarray(io.base_transform(arm))[0, 3] > 0 else -1.
    for d in ctx.params.get('relay_side_offsets', [[.14, -.04, .04], [.10, -.04, .04], [.08, 0., .06]]):
        T = T0.copy()
        T[:3, 3] += [sgn * d[0], d[1], d[2]]
        q = M._dls(ctx, arm, T, io.joints(arm))
        if q is not None:
            return dual_servo(ctx, {arm: q}, 1, max_actions=12, tol=.05)
    return M.home_arm(ctx, arm)


def relay_piece(ctx, piece, target, obstacles_top, ev, tilts_b=None, arms_b=None):
    """Neither arm can pick AND thread this piece: arm A puts it on a free table spot from which arm B
    can thread it (spot search from motion.relay_spot); the next work visit picks it up there."""
    base = ctx.facts['base']
    blocks = [dict(xy=p['xy']) for p in ctx.facts['pieces'] if not p.get('placed') and p['id'] != piece['id']]
    blocks += [dict(xy=pg['xy']) for pg in base['pegs']]
    mover = dict(piece, color=piece['id'])
    ctx.facts['collision_relaxed'] = False
    pegs = [pg['xy'] for pg in base['pegs']]
    low_top = max([p['top_z'] for p in ctx.facts['pieces'] if not p.get('placed')] + [piece['top_z']]) \
        if ctx.params.get('relay', {}).get('low_travel', True) else None
    rel = M.relay_spot(ctx, mover, target, blocks, obstacles_top, tilts_b=tilts_b, arms_b=arms_b, low_top=low_top, pegs=pegs)
    ctx.log('relay_plan', piece=piece['id'], relay=rel)
    if rel is None:
        return NodeResult(FAIL, 'no_feasible_arm_or_relay', ev, 0)
    A, B, xy = rel
    spot = dict(xy=xy, top_z=piece['bottom_z'])
    io = ctx.skills.io
    count0 = io.action_count
    sk = ctx.skills
    try:
        ctx.facts['scene_blocks'] = obstacles(ctx, piece['id'])
        plan = M.plan_pick(ctx, A, mover)
        if plan is None:
            return NodeResult(FAIL, 'relay_no_pick', ev, 0)
        M.clear_other_arm(ctx, A)
        M.approach(ctx, A, plan, obstacles_top)
        M.run_qs(ctx, A, plan['qs_down'], 1, T_final=plan['grasp'], ttol=(sk.p['final_pos_tol'], sk.p['rot_tol']))
        tcp_close = np.asarray(io.tcp(A), float)
        M.grip_settle(ctx, A, 0, int(ctx.params.get('close_settle_actions', 8)))
        if sk._jaw_contact(A) is False:
            M.open_hand(ctx, A)
            M.lift_away(ctx, A)
            return NodeResult(FAIL, 'relay_empty_grasp', ev, io.action_count - count0)
        info = dict(bottom_offset=float(tcp_close[2, 3] - piece['bottom_z']), xy_offset=[0., 0.],
                    top_offset=float(tcp_close[2, 3] - piece['top_z']))
        d0 = ctx.facts.pop('relay_delta', None)
        a_top = M.relay_top(ctx, mover, xy, obstacles_top, low_top, pegs)
        ev['relay_low'] = bool(a_top < obstacles_top)
        carry = None
        if d0 is not None:
            carry = M.carry_plan(ctx, A, mover, spot, tcp_close[:3, :3], tcp_close, info, a_top,
                                 io.joints(A), deltas=[d0])
        if carry is None:
            carry = M.carry_plan(ctx, A, mover, spot, tcp_close[:3, :3], tcp_close, info, a_top, io.joints(A))
        if carry is None:
            raise IKFailure(dict(reason='relay_carry_rejected', arm=A))
        M.run_qs(ctx, A, carry['qs_lift'], 0)
        with M.with_params(ctx, {'joint_step': ctx.params.get('transit', {}).get('carry_joint_step')}):
            M.run_qs(ctx, A, carry['qs_move'], 0, max_actions=60)
        M.run_qs(ctx, A, carry['qs_down'], 0, T_final=carry['place'])
        M.open_hand(ctx, A, 6)
        M.lift_away(ctx, A, [.06, .04])
        if ctx.params.get('relay_side_clear', True):
            ev['relay_side'] = side_clear(ctx, A)
        else:
            M.home_arm(ctx, A)
    except IKFailure as exc:
        ev.update(relay_diag=exc.diagnostics)
        if io.g[A] == 0:
            M.open_hand(ctx, A)
            M.lift_away(ctx, A)
        return NodeResult(FAIL, 'relay_motion_failed', ev, io.action_count - count0)
    ev.update(relay=dict(A=A, B=B, spot=xy), spot=xy, relay_delta=carry['yaw_delta'])
    return NodeResult(PASS, 'relayed', ev, io.action_count - count0)


def resurvey(ctx, stage, drop=None, near=None, track=None):
    """Fresh head frame: free pieces (not sitting on a peg) replace the remembered ones that a fresh
    observation matches; ``drop`` (the piece just moved) is forgotten; unmatched old pieces are kept
    (they may be hidden by an arm)."""
    try:
        F = capture(ctx, stage)
    except Exception as exc:
        ctx.log('resurvey_failed', error=str(exc)[:200])
        return None
    base = ctx.facts['base']
    fresh = find_pieces(ctx, F, ctx.facts['table_z'], zmax=float(ctx.params.get('resurvey_zmax', .095)))
    fresh = [p for p in fresh if not on_stack(ctx, p)]
    old = ctx.facts['pieces']
    keep = [p for p in old if p.get('placed')]
    k = ctx.facts.get('resurvey_n', 0) + 1
    ctx.facts['resurvey_n'] = k
    for q in fresh:
        q['seen_rs'] = k
    used_new = set()
    for p in old:
        if p.get('placed') or (drop is not None and p['id'] == drop['id']):
            continue
        best = None
        for j, q in enumerate(fresh):
            if j in used_new or q['cls'] != p['cls']:
                continue
            dd = float(np.linalg.norm(np.asarray(q['xy']) - np.asarray(p['xy'])))
            rad = float(ctx.params.get('track_radius', .08)) if track is not None and p['id'] == track['id'] else .03
            if dd < rad and (best is None or dd < best[0]):
                best = (dd, j)
        if best is None:
            keep.append(p)
        else:
            used_new.add(best[1])
            q = fresh[best[1]]
            q.update(id=p['id'], pole=p['pole'])
            keep.append(q)
    for j, q in enumerate(fresh):
        if j in used_new:
            continue
        q['pole'] = ctx.facts['pole_of'].get(q['cls'], 3)
        q['id'] = f"{q['cls']}r{k}_{j}"
        if drop is not None and q['cls'] == drop['cls']:
            q['relayed'] = bool(near is not None)
            q['relays'] = int(drop.get('relays', 1 if drop.get('relayed') else 0)) + (1 if near is not None else 0)
            ctx.facts['attempts'][q['id']] = ctx.facts['attempts'].get(drop['id'], 0) - (1 if near is not None else 0)
            if drop['id'] in ctx.facts.get('cheap_fails', {}):
                ctx.facts['cheap_fails'][q['id']] = ctx.facts['cheap_fails'][drop['id']]
            if near is None and drop['id'] in ctx.facts.get('bad_by_id', {}):
                ctx.facts['bad_by_id'][q['id']] = list(ctx.facts['bad_by_id'][drop['id']])
        keep.append(q)
    ctx.facts['pieces'] = keep
    ctx.log('resurvey', stage=stage, fresh=[(p['id'], np.round(p['xy'], 3).tolist()) for p in fresh],
            pieces=[(p['id'], p['pole'], bool(p.get('placed'))) for p in keep])
    new_ids = [fresh[j]['id'] for j in range(len(fresh)) if j not in used_new]
    tracked = track is not None and any(fresh[j]['id'] == track['id'] for j in used_new)
    return dict(tracked=tracked, new_ids=new_ids)


def on_stack(ctx, p):
    base = ctx.facts['base']
    thick = float(ctx.facts.get('thick', .0129))
    pegs = np.asarray([pg['xy'] for pg in base['pegs']])
    d = np.linalg.norm(pegs - np.asarray(p['xy']), axis=1)
    i = int(np.argmin(d))
    if d[i] > float(ctx.params.get('stack_radius', .03)):
        return False
    sweep = p['cls'] in ctx.facts.get('sweep_cls', [])
    if ctx.facts.get('sweeping') and not sweep and ctx.facts['pole_of'].get(p['cls']) == i and \
            d[i] < float(ctx.params.get('sweep_full_r', .025)):
        return True
    if not sweep and ctx.params.get('on_stack_centred', False) and d[i] < float(ctx.params.get('stack_centred_r', .010)) and \
            ctx.facts['pole_of'].get(p['cls']) == i and \
            p['top_z'] < float(base['pegs'][i]['top_z']) + float(ctx.params.get('stack_tip_margin', .005)):
        return True
    if p['top_z'] < base['board_z'] + .006:
        return False
    if any(c == p['cls'] and np.linalg.norm(np.asarray(xy, float) - np.asarray(p['xy'], float)) <
           float(ctx.params.get('threaded_spot_r', .012)) for c, xy in ctx.facts.get('threaded_spots', [])):
        return True
    n = ctx.facts['on_peg'][i]
    if ctx.params.get('on_stack_any_level', True) and not sweep:
        n = max(n, int(ctx.facts.get('n_by_cls', {}).get(p['cls'], 0)) if ctx.facts['pole_of'].get(p['cls']) == i else n)
    return any(abs(p['top_z'] - (base['board_z'] + k * thick)) < .005 for k in range(1, n + 1))


def refail_relocate(ctx, piece, info):
    """it6d: after a miss the piece was not re-seen near its old spot."""
    if info is None or info['tracked']:
        return
    def same_cls(ids):
        return [q for q in ctx.facts['pieces'] if q['id'] in ids and q['cls'] == piece['cls']]
    cands = same_cls(info['new_ids'])
    if not cands and ctx.params.get('refail_clear_view', True):
        clear_view(ctx)
        info = resurvey(ctx, f"refail2_{piece['id']}", track=piece)
        if info is None or info['tracked']:
            return
        cands = same_cls(info['new_ids'])
    ctx.facts['pieces'] = [q for q in ctx.facts['pieces'] if q['id'] != piece['id']]
    for q in cands:
        ctx.facts['attempts'][q['id']] = ctx.facts['attempts'].get(piece['id'], 0)
    ctx.log('refail_relocate', piece=piece['id'], replaced_by=[q['id'] for q in cands])


def hand_mask(ctx, F, grow_px):
    io = ctx.skills.io
    H, W = F['V'].shape
    m = np.zeros((H, W), bool)
    try:
        for arm in io.arms:
            pts = io.hand_points(arm, np.asarray(io.tcp(arm), float), io.fingers(arm))[::7]
            Xc = (np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(F['T']).T)[:, :3]
            ok = Xc[:, 2] < -.02
            K = F['K']
            uu = np.round(K[0, 0] * Xc[ok, 0] / -Xc[ok, 2] + K[0, 2]).astype(int)
            vv = np.round(-K[1, 1] * Xc[ok, 1] / -Xc[ok, 2] + K[1, 2]).astype(int)
            k = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            m[vv[k], uu[k]] = True
        if m.any():
            m = ndimage.binary_dilation(ndimage.binary_closing(m, iterations=3), iterations=int(grow_px))
    except Exception as exc:
        ctx.log('hand_mask_failed', error=str(exc)[:120])
    return m


def check_peg(ctx, piece):
    """Head-frame check after a release: highest point of the piece's colour near the peg."""
    try:
        F = capture(ctx, f"check_{piece['id']}")
    except Exception as exc:
        return dict(error=str(exc))
    base = ctx.facts['base']
    peg = base['pegs'][piece['pole']]
    P = F['P']
    m = F['valid'] & (F['S'] > .45) & class_mask(hue_map(F['rgb']), piece['cls'])
    d = np.linalg.norm(P[..., :2] - np.asarray(peg['xy']), axis=-1)
    z = P[..., 2]
    sel = m & (d < .035) & (F['V'] > .35) & (z > base['board_z'] + .003) & (z < peg['top_z'] + .03)
    sel &= ~hand_mask(ctx, F, float(ctx.params.get('hand_mask_px', 12)))
    if sel.sum() < 15:
        return dict(points=int(sel.sum()), seated=None)
    pts = P[sel]
    zt = float(np.quantile(pts[:, 2], float(ctx.params.get('check_q', .75))))
    top = pts[pts[:, 2] > zt - .0025]
    thick = float(ctx.facts.get('thick', .0129))
    expect = base['board_z'] + (ctx.facts['on_peg'][piece['pole']] + 1) * thick
    topm = sel & (z > zt - float(ctx.params.get('check_top_band', .005)))
    off = (ray_plane(F, topm, zt)[:, :2].mean(0) - np.asarray(peg['xy'])) * 1000
    out = dict(points=int(sel.sum()), top_mm=round((zt - base['board_z']) * 1000, 1),
               expect_mm=round((expect - base['board_z']) * 1000, 1), seated=bool(abs(zt - expect) < float(ctx.params.get('seat_tol', .006))),
               centre_off_mm=off.round(1).tolist())
    n_cls = ctx.facts.get('n_by_cls', {}).get(piece['cls'], 0)
    if not out['seated'] and float(np.linalg.norm(off)) < float(ctx.params.get('level_centre_mm', 8.)):
        for k in range(ctx.facts['on_peg'][piece['pole']] + 2, n_cls + 1):
            if abs(zt - (base['board_z'] + k * thick)) < float(ctx.params.get('level_tol', .005)):
                out.update(seated=True, level=k)
                break
    if not out['seated'] and expect - float(ctx.params.get('seat_low', .012)) < zt < expect + float(ctx.params.get('seat_high', .010)):
        out.update(seated=True, lenient=True)
    if not out['seated'] and zt > expect + float(ctx.params.get('jam_above', .012)):
        hi = pts[pts[:, 2] > max(expect + .004, zt - float(ctx.params.get('jam_grip_band', .015)))]
        if len(hi) >= 15:
            c = hi[:, :2].mean(0)
            X = hi[:, :2] - c
            _, V = np.linalg.eigh(X.T @ X / len(X))
            minor = V[:, 0]
            out['jam'] = dict(xy=c.tolist(), top_z=zt, minor_deg=float(np.degrees(np.arctan2(minor[1], minor[0]))),
                              minor_mm=round(float(np.ptp(X @ minor)) * 1000, 1),
                              major_mm=round(float(np.ptp(X @ V[:, 1])) * 1000, 1))
    return out


def recount_level(ctx, piece, chk):
    """Level k (1 <= k < counted) the measured top sits at, centred on the peg; None otherwise."""
    if not ctx.params.get('recount_lower', True) or chk.get('top_mm') is None or chk.get('jam') or chk.get('calibrated'):
        return None
    n = ctx.facts['on_peg'][piece['pole']]
    thick = float(ctx.facts.get('thick', .0129)) * 1000
    off = np.linalg.norm(chk.get('centre_off_mm') or [99, 99])
    if off > float(ctx.params.get('recount_centre_mm', 25.)):
        return None
    for k in range(1, n):
        if abs(chk['top_mm'] - k * thick) < float(ctx.params.get('level_tol', .005)) * 1000:
            return k
    return None


def jam_spots(ctx, xy):
    """Free table spots around ``xy`` (away from the board and from every loose piece), nearest first."""
    base = ctx.facts['base']
    pegs = np.asarray([pg['xy'] for pg in base['pegs']], float)
    a, b = pegs[0], pegs[-1]
    loose = [np.asarray(p['xy'], float) for p in ctx.facts['pieces'] if not p.get('placed')]
    out = []
    for r in ctx.params.get('jam_spot_radii', [.12, .16, .2]):
        for ang in range(0, 360, 30):
            q = np.asarray(xy, float) + r * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            if M.seg_dist(a, b, q) < float(ctx.params.get('jam_board_clear', .08)):
                continue
            if any(np.linalg.norm(q - l) < .07 for l in loose):
                continue
            out.append(q.tolist())
    return out


def topple(ctx, arm, T_rel):
    """Push a piece standing on edge (released at ``T_rel``, closing axis = its normal) over: hand up and
    closed, to one side of it, down to grip height, then a sweep through its plane."""
    io = ctx.skills.io
    n = np.asarray(T_rel[:3, 1], float)
    n[2] = 0.
    n /= max(np.linalg.norm(n), 1e-9)
    back, fwd = float(ctx.params.get('topple_back', .035)), float(ctx.params.get('topple_fwd', .035))
    up = T_rel.copy()
    up[2, 3] += float(ctx.params.get('topple_up', .05))
    side_up, side, end = up.copy(), T_rel.copy(), T_rel.copy()
    side_up[:3, 3] += -back * n
    side[:3, 3] += -back * n
    side[2, 3] += float(ctx.params.get('topple_dz', .0))
    end[:3, 3] = side[:3, 3] + (back + fwd) * n
    for sgn in (1., -1.):
        if sgn < 0:
            n = -n
            side_up[:3, 3] = up[:3, 3] - back * n
            side[:3, 3] = T_rel[:3, 3] - back * n
            side[2, 3] = T_rel[2, 3] + float(ctx.params.get('topple_dz', .0))
            end[:3, 3] = side[:3, 3] + (back + fwd) * n
        try:
            q = io.joints(arm)
            qs = []
            for T0, T1 in ((T_rel, up), (up, side_up), (side_up, side), (side, end)):
                seg = M.cart_qs(ctx, arm, T0, T1, q)
                qs.append(seg)
                q = seg[-1]
        except IKFailure:
            continue
        M.run_qs(ctx, arm, qs[0], 1, max_actions=10)
        ctx.skills._hold(arm, 0, 4)
        for seg in qs[1:]:
            M.run_qs(ctx, arm, seg, 0, max_actions=15)
        return dict(dir=n[:2].round(2).tolist())
    return None


def push_jam(ctx, piece, jam):
    sk = ctx.skills
    io = sk.io
    base = ctx.facts['base']
    peg = base['pegs'][piece['pole']]
    xy = np.asarray(jam['xy'], float)
    back, fwd = float(ctx.params.get('push_back', .05)), float(ctx.params.get('push_fwd', .05))
    z = max(float(peg['top_z']) + float(ctx.params.get('push_above_tip', .004)),
            float(jam['top_z']) - float(ctx.params.get('push_below_top', .008)))
    obstacles_top = max([pg['top_z'] for pg in base['pegs']] + [p['top_z'] for p in ctx.facts['pieces']
                                                               if not p.get('placed')] + [jam['top_z']])
    perp = np.asarray(base['perp'], float)
    out = dict(z_mm=round((z - base['board_z']) * 1000, 1))
    for arm in M.arms_by_distance(ctx, jam['xy']):
        for sgn in (1., -1.):
            n = sgn * perp
            c = float(np.degrees(np.arctan2(n[1], n[0])))
            side = M.down_pose(ctx, [*(xy - back * n), z], c)
            for _ in range(5):
                if M.hand_clear(ctx, arm, side, float(peg['top_z']) + .002):
                    break
                side[2, 3] += .003
            end = side.copy()
            end[:2, 3] = xy + fwd * n
            pre = side.copy()
            pre[2, 3] += float(ctx.params.get('push_pre_h', .06))
            try:
                q_pre = M.solve_q(ctx, arm, pre)
                q_side = M.cart_qs(ctx, arm, pre, side, q_pre)
                M.cart_qs(ctx, arm, side, end, q_side[-1])
            except IKFailure:
                continue
            out.update(arm=arm, dir=n.round(2).tolist())
            try:
                M.clear_other_arm(ctx, arm)
                M.approach(ctx, arm, dict(pre=pre, q_pre=q_pre, grasp=side, color=piece['id'] + '_jam'), obstacles_top)
                sk._hold(arm, 0, 4)
                M.run_qs(ctx, arm, M.cart_qs(ctx, arm, pre, side, io.joints(arm)), 0, max_actions=20)
                M.run_qs(ctx, arm, M.cart_qs(ctx, arm, side, end, io.joints(arm)), 0, max_actions=20)
                M.lift_away(ctx, arm, [.06, .04])
                M.home_arm(ctx, arm)
            except IKFailure as exc:
                out['diag'] = str(exc.diagnostics)[:160]
                M.lift_away(ctx, arm)
            return out
    return out


def clear_jam(ctx, piece, jam):
    """it13b: a piece standing on edge above its stack (not threaded): grip it across its thin side from
    above, set it down on a free table spot (it falls flat) so the next resurvey sees it as a loose piece."""
    sk = ctx.skills
    io = sk.io
    base = ctx.facts['base']
    count0 = io.action_count
    ev = dict(jam=jam)
    if jam['minor_mm'] > float(ctx.params.get('jam_max_minor_mm', 30.)):
        if piece['cls'] in ctx.params.get('jam_push_classes', []):
            ev['push'] = push_jam(ctx, piece, jam)
            ev['status'] = 'pushed' if (ev['push'] or {}).get('arm') else 'too_wide'
        else:
            ev['status'] = 'too_wide'
        ev['actions'] = io.action_count - count0
        return ev
    thick = float(ctx.facts.get('thick', .0129))
    rest = base['board_z'] + ctx.facts['on_peg'][piece['pole']] * thick
    c = jam['minor_deg']
    mover = dict(cls=piece['cls'], xy=jam['xy'], top_z=jam['top_z'], bottom_z=rest, height=jam['top_z'] - rest,
                 closings=[c % 360., (c + 180.) % 360.], color=piece['id'] + '_jam', yaw=c)
    ctx.facts['scene_blocks'] = obstacles(ctx, piece['id'])
    obstacles_top = max([pg['top_z'] for pg in base['pegs']] + [p['top_z'] for p in ctx.facts['pieces']
                                                               if not p.get('placed')] + [jam['top_z']])
    spots = jam_spots(ctx, jam['xy'])
    ev['n_spots'] = len(spots)
    A = plan = None
    ctx.facts['bad_grasps'] = list(ctx.facts.get('bad_grasps_glob', []))
    with M.with_params(ctx, {'grasp.max_depth_below_top': ctx.params.get('jam_grasp_depth', .012)}):
        for arm in M.arms_by_distance(ctx, jam['xy']):
            plan = next(M.plan_picks(ctx, arm, mover, tilts=[0]), None)
            if plan is not None:
                A = arm
                break
    if A is None or not spots:
        ev['status'] = 'no_pick' if A is None else 'no_spot'
        return ev
    ev['arm'] = A
    try:
        M.clear_other_arm(ctx, A)
        M.approach(ctx, A, plan, obstacles_top)
        M.run_qs(ctx, A, plan['qs_down'], 1, T_final=plan['grasp'], ttol=(sk.p['final_pos_tol'], sk.p['rot_tol']))
        tcp_close = np.asarray(io.tcp(A), float)
        M.grip_settle(ctx, A, 0, int(ctx.params.get('close_settle_actions', 8)))
        ev['fingers'] = np.asarray(io.fingers(A), float).round(4).tolist()
        if sk._jaw_contact(A) is False:
            M.open_hand(ctx, A)
            M.lift_away(ctx, A)
            ev['status'] = 'empty_grasp'
            return ev
        info = dict(bottom_offset=float(tcp_close[2, 3] - rest), xy_offset=[0., 0.])
        carry = None
        for xy in spots[:int(ctx.params.get('jam_max_spots', 12))]:
            carry = M.carry_plan(ctx, A, mover, dict(xy=xy, top_z=ctx.facts['table_z']), tcp_close[:3, :3],
                                 tcp_close, info, obstacles_top, io.joints(A))
            if carry is not None:
                ev['spot'] = [round(v, 3) for v in xy]
                break
        if carry is None:
            raise IKFailure(dict(reason='jam_carry_rejected', arm=A))
        M.run_qs(ctx, A, carry['qs_lift'], 0)
        with M.with_params(ctx, {'joint_step': ctx.params.get('transit', {}).get('carry_joint_step')}):
            M.run_qs(ctx, A, carry['qs_move'], 0, max_actions=60)
        M.run_qs(ctx, A, carry['qs_down'], 0, T_final=carry['place'])
        M.open_hand(ctx, A, 6)
        if ctx.params.get('jam_topple', True):
            ev['topple'] = topple(ctx, A, carry['place'])
        M.lift_away(ctx, A, [.06, .04])
        M.home_arm(ctx, A)
        ev['status'] = 'cleared'
    except IKFailure as exc:
        ev.update(status='motion_failed', diag=str(exc.diagnostics)[:200])
        if io.g[A] == 0:
            M.open_hand(ctx, A)
            M.lift_away(ctx, A)
    ev['actions'] = io.action_count - count0
    return ev


def touch_table(ctx, table_z, base, pieces):
    sk = ctx.skills
    io = sk.io
    p = ctx.params.get('touch', {})
    n0 = io.action_count
    occ = [np.asarray(q['xy'], float) for q in pieces]
    lo, hi = np.asarray(base['board_lo'], float), np.asarray(base['board_hi'], float)
    ev = dict(table_model=round(table_z, 4))
    best = None
    for arm in io.arms:
        t0 = np.asarray(io.tcp(arm), float)[:3, 3]
        for dx in np.arange(-.24, .25, .04):
            for dy in np.arange(-.24, .25, .04):
                xy = t0[:2] + [dx, dy]
                if not (abs(xy[0]) < .45 and -.35 < xy[1] < .2):
                    continue
                if occ and min(float(np.linalg.norm(xy - o)) for o in occ) < float(p.get('free_r', .06)):
                    continue
                if np.all(xy > lo - .04) and np.all(xy < hi + .04):
                    continue
                cost = float(np.hypot(dx, dy)) + .5 * abs(xy[1] + .1)
                if best is None or cost < best[0]:
                    best = (cost, arm, xy)
    if best is None:
        ctx.log('touch_table', **ev, error='no_free_spot')
        return io.action_count - n0
    _, arm, xy = best
    ev.update(arm=arm, xy=np.round(xy, 3).tolist())
    q_park = np.asarray(io.joints(arm), float).copy()
    try:
        T = M.down_pose(ctx, [xy[0], xy[1], 1.0], 0.)
        off = float(T[2, 3]) - io.hand_min_z(arm, T)
        hover = float(p.get('hover', .02))
        T[2, 3] = table_z + hover + off
        q = M.solve_q(ctx, arm, T)
        M.servo_q(ctx, arm, q, 0, T=T, max_actions=int(p.get('move_actions', 40)))
        step = float(p.get('step', .0025))
        zs = []
        cmd = T.copy()
        for _ in range(int(p.get('max_steps', 40))):
            cmd[2, 3] -= step
            if cmd[2, 3] - off < table_z - float(p.get('max_below', .02)):
                break
            qq = M._dls(ctx, arm, cmd, io.joints(arm))
            if qq is None:
                break
            sk._guard()
            io.q[arm] = qq
            io.g[arm] = 0
            io.step()
            zs.append(io.hand_min_z(arm, live=True))
            lag = float(io.tcp(arm)[2, 3]) - float(cmd[2, 3])
            if len(zs) >= 3 and zs[-3] - zs[-1] < float(p.get('stall_dz', .0010)) and lag > float(p.get('lag', .002)):
                tz = float(np.mean(zs[-2:]))
                if abs(tz - table_z) < float(p.get('max_corr', .012)):
                    ctx.facts['tz_touch'] = tz
                ev.update(tz_touch=round(tz, 4), corr_mm=round((tz - table_z) * 1000, 2), steps=len(zs),
                          lag_mm=round(lag * 1000, 2))
                break
        else:
            ev['no_stall'] = True
    except IKFailure as exc:
        ev['ik'] = str(exc.diagnostics)[:160]
    try:
        T_up = np.asarray(io.tcp(arm), float).copy()
        T_up[2, 3] += float(p.get('up', .05))
        qq = M._dls(ctx, arm, T_up, io.joints(arm))
        if qq is not None:
            M.servo_q(ctx, arm, qq, 1, max_actions=int(p.get('up_actions', 6)))
        if ctx.params.get('touch_park_back', True):
            M.servo_q(ctx, arm, q_park, 1, max_actions=40)
    except IKFailure as exc:
        ev['back'] = str(exc.diagnostics)[:120]
    ev['actions'] = io.action_count - n0
    ctx.log('touch_table', **ev)
    return ev['actions']


def peg_scan(ctx, table_z, base):
    sk = ctx.skills
    io = sk.io
    n0 = io.action_count
    lo, hi = np.asarray(base['board_lo'], float), np.asarray(base['board_hi'], float)
    bc = np.r_[(lo + hi) / 2, base['board_z']]
    ev = dict()
    arms = sorted(io.arms, key=lambda a: float(np.linalg.norm(np.asarray(io.tcp(a), float)[:2, 3] - bc[:2])))
    best = None
    for arm in arms:
        X = cam_offset(ctx, arm)
        if X is None:
            continue
        q0 = np.asarray(io.joints(arm), float)
        for hgt in ctx.params.get('peg_scan_heights', [.2, .24, .16]):
            for yd in range(0, 360, 30):
                T = M.down_pose(ctx, [0., 0., bc[2] + hgt], yd)
                C = T @ X
                dvec = -C[:3, 2]
                if dvec[2] > -.6:
                    continue
                hit = C[:3, 3] + dvec * (C[2, 3] - bc[2]) / -dvec[2]
                T[:2, 3] = bc[:2] - hit[:2]
                q = M._dls(ctx, arm, T, q0)
                if q is None:
                    continue
                cost = float(np.max(np.abs(q - q0)))
                if best is None or cost < best[0]:
                    best = (cost, arm, T, q, q0)
        if best is not None:
            break
    if best is None:
        ctx.log('peg_scan', error='no_pose')
        return io.action_count - n0
    _, arm, T, q, q_park = best
    ev.update(arm=arm, tcp=np.round(T[:3, 3], 3).tolist())
    try:
        M.servo_q(ctx, arm, q, 1, T=T, max_actions=40)
        for _ in range(int(ctx.params.get('peg_scan_settle', 3))):
            sk._guard()
            io.q[arm] = q
            io.g[arm] = 1
            io.step()
        F = capture(ctx, 'peg_scan', wrist=arm)
        P, S, V = F['P'], F['S'], F['V']
        z = P[..., 2]
        white = F['valid'] & (S < .2) & (V > .6)
        Xb = np.full(P.shape, np.inf)
        Xb[white] = ray_plane(F, white, base['board_z'])
        inb = white & np.all((Xb[..., :2] > lo + .01) & (Xb[..., :2] < hi - .01), axis=-1)
        if inb.sum() < 500:
            ev['board_px'] = int(inb.sum())
            raise ValueError('board not in view')
        zb = float(np.median(z[inb]))
        dz = float(base['board_z'] - zb)
        P[..., 2] += dz
        F['dz'] = dz
        F['peg_blob_max'] = float(ctx.params.get('peg_scan_blob_max', 5000))
        ev['dz_mm'] = round(dz * 1000, 1)
        b2 = find_base(ctx, F, table_z)
        if b2 is None:
            raise ValueError('pegs not found')
        tol = float(ctx.params.get('peg_scan_tol', .006))
        new = {}
        for pg in base['pegs']:
            c = min(b2['pegs'], key=lambda g: float(np.linalg.norm(np.asarray(g['xy']) - pg['xy'])))
            dd = float(np.linalg.norm(np.asarray(c['xy']) - pg['xy']))
            if dd > tol or c.get('ghost'):
                raise ValueError(f'peg {pg["pole"]} off by {dd * 1000:.1f} mm')
            new[pg['pole']] = c['xy']
        ev['shift_mm'] = {k: (np.subtract(new[k], base['pegs'][k]['xy']) * 1000).round(2).tolist() for k in new}
        ev['resid_mm'] = b2['resid_mm']
        for pg in base['pegs']:
            pg['xy_head'] = pg['xy']
            pg['xy'] = [float(v) for v in new[pg['pole']]]
        base['peg_scan'] = True
    except (IKFailure, ValueError) as exc:
        ev['error'] = str(exc)[:160]
    try:
        M.servo_q(ctx, arm, q_park, 1, max_actions=40)
    except IKFailure:
        pass
    ev['actions'] = io.action_count - n0
    ctx.log('peg_scan', **ev)
    return ev['actions']


def _survey(ctx):
    tries = ctx.facts.get('survey_tries', 0)
    ctx.facts['survey_tries'] = tries + 1
    used = 0
    if tries == 0:
        used = clear_view(ctx)
    F, table_z, base, pieces = survey(ctx, f'survey_{tries}')
    if base is not None and ctx.params.get('touch_table', True) and 'tz_touch' not in ctx.facts:
        if ctx.params.get('tz_offset') is not None:
            ctx.facts['tz_touch'] = float(table_z) + float(ctx.params['tz_offset'])
            ctx.log('touch_table', table_model=round(table_z, 4), offset_mm=round(float(ctx.params['tz_offset']) * 1000, 2), actions=0)
        else:
            used += touch_table(ctx, table_z, base, pieces)
        if 'tz_touch' in ctx.facts:
            rerender = ctx.params.get('touch_rerender', True)
            if rerender:
                F2, table_z2, base2, pieces2 = survey(ctx, f'survey_{tries}_rescaled')
            else:
                F2, table_z2, base2, pieces2 = F, table_z, None, pieces
            if base2 is None and (ctx.params.get('rescale_fallback', True) or not rerender):
                dz = float(ctx.facts['tz_touch'] - table_z)
                if abs(dz) < float(ctx.params.get('zshift_max', .012)):
                    F['P'][..., 2] += dz - F.get('dz', 0.)
                    F['dz'] = dz
                    table_z2 = find_table_z(F)
                    base2 = find_base(ctx, F, table_z2)
                    pieces2 = find_pieces(ctx, F, table_z2)
                    F2 = F
                    ctx.log('survey_fallback', dz_mm=round(dz * 1000, 2), found=base2 is not None, rerender=rerender)
                if base2 is None:
                    table_z2, base2, pieces2 = table_z, base, pieces
            F, table_z, base, pieces = F2, table_z2, base2, pieces2
        if base is not None and ctx.params.get('peg_scan', True):
            used += peg_scan(ctx, table_z, base)
    if base is None:
        return NodeResult(UNKNOWN if tries < 1 else FAIL, 'base_not_found', dict(table_z=table_z), used)
    counts = {}
    for p in pieces:
        counts[p['cls']] = counts.get(p['cls'], 0) + 1
    ranked = sorted(counts, key=lambda c: -counts[c])
    ctx.facts['n_by_cls'] = dict(counts)
    pole_of = {c: i for i, c in enumerate(ranked[:4])}
    for p in pieces:
        p['pole'] = pole_of.get(p['cls'], 3)
    thick = float(np.median([p['height'] for p in pieces])) if pieces else .0129
    for p in pieces:
        p['seen_rs'] = ctx.facts.get('resurvey_n', 0)
    ctx.facts.update(table_z=table_z, base=base, pieces=pieces, pole_of=pole_of, thick=thick,
                     on_peg={i: 0 for i in range(4)}, attempts={},
                     bg_floor_z=max(pg['top_z'] for pg in base['pegs']) + float(ctx.params.get('bg_floor_above_peg', .03)))
    ctx.log('survey', table_z=table_z, board_z=base['board_z'], pegs=base['pegs'], line=base['line'],
            spacing=base['spacing'], resid_mm=base['resid_mm'], counts=counts, pole_of=pole_of, thick=thick,
            pieces=[dict(id=p['id'], xy=np.round(p['xy'], 4).tolist(), area=round(p['area'] * 1e4, 1), pole=p['pole'])
                    for p in pieces])
    return NodeResult(PASS, None, dict(counts=counts, n=len(pieces)), used)


def relay_seen(ctx, piece, evd):
    spot = np.asarray(evd.get('spot'), float)
    rad = float(ctx.params.get('relay_seen_radius', .12))
    before = {p['id'] for p in ctx.facts['pieces']}

    def found():
        return any(p['cls'] == piece['cls'] and not p.get('placed') and p.get('relayed') and p['id'] not in before
                   and np.linalg.norm(np.asarray(p['xy']) - spot) < rad for p in ctx.facts['pieces'])
    resurvey(ctx, f"relay_{piece['id']}", drop=piece, near=spot.tolist())
    if found() or not ctx.params.get('relay_recheck', True):
        return
    clear_view(ctx)
    pid = piece['id']
    ctx.facts['pieces'].append(dict(piece, id=pid))
    resurvey(ctx, f"relay2_{pid}", drop=piece, near=spot.tolist())
    if found():
        return
    d = float(evd.get('relay_delta') or 0.)
    q = dict(piece, xy=spot.tolist(), id=f"{pid}_rs", relayed=True, yaw=float(piece.get('yaw', 0.)) + d,
             relays=int(piece.get('relays', 1 if piece.get('relayed') else 0)) + 1)
    if piece.get('closings'):
        q['closings'] = [float((c + d) % 360.) for c in piece['closings']]
    ctx.facts['attempts'][q['id']] = ctx.facts['attempts'].get(pid, 0) - 1
    ctx.facts['pieces'].append(q)
    ctx.log('relay_remembered', piece=q['id'], xy=q['xy'])


def _next_piece(ctx, skip=()):
    base = ctx.facts['base']
    max_att = int(ctx.params.get('max_attempts_per_piece', 2))
    order = list(ctx.params.get('pole_order', [3, 2, 1, 0]))
    if ctx.params.get('star_pole_last', True):
        sp = [q for q in order if ctx.facts['pole_of'].get('purple') == q]
        order = [q for q in order if q not in sp] + sp
    lv = ctx.params.get('level_order')
    if lv:
        open_poles = {p['pole'] for p in ctx.facts['pieces'] if not p.get('placed')
                      and ctx.facts['attempts'].get(p['id'], 0) < max_att and p['id'] not in skip}
        cnt = {q: sum(1 for p in ctx.facts['pieces'] if p['pole'] == q and p.get('placed')) for q in order}
        if lv == 'strict':
            order = sorted(order, key=lambda q: cnt[q])
        else:
            g = int(ctx.params.get('level_gap', 2))
            ahead = [q for q in order if any(n in open_poles and cnt[q] - cnt[n] >= g
                                             for n in (q - 1, q + 1) if n in cnt)]
            order = [q for q in order if q not in ahead] + ahead
    for pole in order:
        peg = np.asarray(base['pegs'][pole]['xy'])
        cands = [p for p in ctx.facts['pieces'] if p['pole'] == pole and not p.get('placed')
                 and ctx.facts['attempts'].get(p['id'], 0) < max_att and p['id'] not in skip]
        if cands:
            fr = float(ctx.params.get('far_first_r', 0.))
            pegs = np.asarray([pg['xy'] for pg in base['pegs']], float)
            def key(p):
                xy = np.asarray(p['xy'], float)
                near = fr > 0 and float(np.min(np.linalg.norm(pegs - xy, axis=1))) < fr
                return (near, float(np.linalg.norm(xy - peg)))
            return min(cands, key=key)
    return None


def hot_ids(ctx):
    k = int(ctx.params.get('lost_skip_k', 0))
    spots = ctx.facts.get('lost_spots', [])
    if k <= 0 or len(spots) < k:
        return []
    S = np.asarray(spots, float)
    r = float(ctx.params.get('lost_skip_r', .025))
    return [p['id'] for p in ctx.facts['pieces'] if not p.get('placed') and
            int(np.sum(np.linalg.norm(S - np.asarray(p['xy'], float), axis=1) < r)) >= k]


def next_piece(ctx):
    """it6c: deferred pieces (stars without a vertical plan) only after every other piece."""
    dfr = ctx.facts.get('deferred', [])
    hot = hot_ids(ctx)
    if hot:
        p = _next_piece(ctx, skip=list(dfr) + hot)
        if p is not None:
            return p
        ctx.log('hot_only', hot=hot)
    p = _next_piece(ctx, skip=dfr)
    return p if p is not None else _next_piece(ctx)


def nosym_resee(ctx, piece):
    if piece['cls'] not in ctx.params.get('flat_only_classes', ['purple']) or piece.get('sym') is not None \
            or not ctx.params.get('star_resee_nosym', True):
        return piece
    done = ctx.facts.setdefault('nosym_done', [])
    if piece['id'] in done:
        return piece
    done.append(piece['id'])
    clear_view(ctx)
    info = resurvey(ctx, f"nosym_{piece['id']}", track=piece)
    newp = next((q for q in ctx.facts['pieces'] if q['id'] == piece['id']), None)
    if newp is not None:
        for k in ('relayed', 'relays'):
            if k in piece:
                newp.setdefault(k, piece[k])
        piece = newp
    pegs = np.asarray([pg['xy'] for pg in ctx.facts['base']['pegs']], float)
    near_peg = float(np.min(np.linalg.norm(pegs - np.asarray(piece['xy'], float), axis=1))) < \
        float(ctx.params.get('flatten_peg_clear', .05))
    if piece.get('sym') is None and ctx.params.get('nosym_flatten', True) and not near_peg and not piece.get('relayed'):
        piece['force_flatten'] = True
    ctx.log('nosym_resee', piece=piece['id'], tracked=bool(info and info['tracked']), sym=piece.get('sym'),
            flatten=bool(piece.get('force_flatten')), near_peg=near_peg)
    return piece


def final_sweep(ctx):
    n = ctx.facts.get('final_sweeps', 0)
    if n >= int(ctx.params.get('final_sweeps', 2)) or \
            ctx.remaining_actions() < int(ctx.params.get('final_sweep_min', 150)):
        return None
    ctx.facts['final_sweeps'] = n + 1
    nb = ctx.facts.get('n_by_cls', {})
    short = [c for c, i in ctx.facts['pole_of'].items() if ctx.facts['on_peg'].get(i, 0) < nb.get(c, 0)]
    ctx.facts['sweep_cls'] = short
    ctx.facts['sweeping'] = True
    try:
        clear_view(ctx)
        with M.with_params(ctx, {'resurvey_zmax': ctx.params.get('reseat_zmax', .14)}):
            info = resurvey(ctx, f'final_sweep{n}')
    finally:
        ctx.facts['sweep_cls'] = []
        ctx.facts['sweeping'] = False
    piece = next_piece(ctx)
    ctx.log('final_sweep', k=n, short=short, new=info and info['new_ids'], piece=piece and piece['id'])
    return piece


def peg_audit(ctx):
    if ctx.facts.get('audited'):
        return
    ctx.facts['audited'] = True
    io = ctx.skills.io
    nb = ctx.facts.get('n_by_cls', {})
    thick = float(ctx.facts.get('thick', .0129))
    poses = ctx.facts.get('wseat_pose', {})
    res = []
    for cls, pole in sorted(ctx.facts['pole_of'].items(), key=lambda kv: kv[1]):
        n = int(nb.get(cls, 0))
        if n < int(ctx.params.get('audit_min_n', 3)) or ctx.facts['on_peg'].get(pole, 0) < n or pole not in poses:
            continue
        if ctx.remaining_actions() < int(ctx.params.get('final_sweep_min', 150)) + int(ctx.params.get('audit_reserve', 40)):
            break
        rec = poses[pole]
        arm = rec['arm']
        T = np.asarray(rec['T'], float)
        T[2, 3] += (n - int(rec['k'])) * thick
        ev = dict(pole=pole, cls=cls, n=n, arm=arm, k_rec=rec['k'])
        try:
            ev['clear'] = M.clear_other_arm(ctx, arm)
            q = M.solve_q(ctx, arm, T, ref=np.asarray(rec['q'], float), local=True)
            ev['actions'] = M.servo_q(ctx, arm, q, 1, tol=.012, max_actions=int(ctx.params.get('audit_max_actions', 30)))
        except IKFailure as exc:
            ev['ik'] = str(exc.diagnostics)[:120] if hasattr(exc, 'diagnostics') else str(exc)[:120]
            res.append(ev)
            continue
        saved = ctx.facts['on_peg'][pole]
        ctx.facts['on_peg'][pole] = n - 1
        try:
            with M.with_params(ctx, {'wcal': True, 'wcal_low_veto': True}):
                w = wrist_seat(ctx, arm, dict(cls=cls, pole=pole, id=f'audit{pole}'))
        finally:
            ctx.facts['on_peg'][pole] = saved
        ev.update({k: w.get(k) for k in ('seated', 'top_mm', 'miss_mm', 'wcal_mm', 'calibrated', 'high', 'low', 'top_px')})
        if w.get('calibrated') and w.get('seated') is False:
            ctx.facts['on_peg'][pole] = n - 1
            ev['uncounted'] = True
        res.append(ev)
    ctx.log('peg_audit', results=res)


def restack_pick(ctx):
    done = ctx.facts.setdefault('restacked', [])
    if ctx.remaining_actions() < int(ctx.params.get('restack_min_actions', 150)):
        return None
    if ctx.params.get('restack_home_first', False) and not ctx.facts.get('restack_homed'):
        ctx.facts['restack_homed'] = True
        M.go_home(ctx)
        for a in ctx.skills.io.arms:
            ctx.skills._hold(a, 1, int(ctx.params.get('restack_home_hold', 4)))
        if ctx.remaining_actions() < int(ctx.params.get('restack_min_actions', 150)):
            return None
    base = ctx.facts['base']
    nb = ctx.facts.get('n_by_cls', {})
    thick = float(ctx.facts.get('thick', .0129))
    def full():
        return sorted(((int(nb.get(c, 0)), q, c) for c, q in ctx.facts['pole_of'].items()
                       if q not in done and int(nb.get(c, 0)) >= int(ctx.params.get('restack_min_n', 2))
                       and ctx.facts['on_peg'].get(q, 0) >= int(nb.get(c, 0))), reverse=True)
    poles = full()
    rounds = ctx.params.get('restack_dz_rounds') or [ctx.params.get('restack_dz', .003)]
    rnd = int(ctx.facts.get('restack_round', 0))
    if not poles and ctx.params.get('restack_close_only', False) and rnd + 1 < len(rounds):
        rnd = ctx.facts['restack_round'] = rnd + 1
        done.clear()
        ctx.facts['restack_blobs'] = None
        poles = full()
    if not poles:
        return None
    if not (ctx.params.get('restack_skip_clear', False) and ctx.facts.get('restack_homed')):
        clear_view(ctx)
    blobs = ctx.facts.get('restack_blobs') if ctx.params.get('restack_close_only', False) else None
    if blobs is None:
        F = capture(ctx, 'restack')
        blobs = ctx.facts['restack_blobs'] = find_pieces(ctx, F, ctx.facts['table_z'],
                                                         zmax=float(ctx.params.get('reseat_zmax', .14)))
    for n, pole, cls in poles:
        done.append(pole)
        peg = np.asarray(base['pegs'][pole]['xy'], float)
        near = [(float(np.linalg.norm(np.asarray(p['xy'], float) - peg)), p) for p in blobs if p['cls'] == cls]
        near = [dp for dp in near if dp[0] < float(ctx.params.get('restack_r', .03))]
        if not near:
            ctx.log('restack_skip', pole=pole, cls=cls, why='no_blob')
            continue
        d, rec = min(near, key=lambda dp: dp[0])
        top = base['board_z'] + n * thick + float(rounds[min(rnd, len(rounds) - 1)])
        xy = np.asarray(rec['xy'], float)
        if d > float(ctx.params.get('restack_xy_r', .012)):
            xy = peg + (xy - peg) * float(ctx.params.get('restack_xy_r', .012)) / d
        piece = dict(rec, id=f"{cls}t{pole}", pole=pole, xy=[float(xy[0]), float(xy[1])], top_z=float(top),
                     bottom_z=float(top - thick), height=thick, restack=True, restack_n=n, head_top_mm=round((rec['top_z'] - base['board_z']) * 1000, 1))
        ctx.facts['on_peg'][pole] = n - 1
        if ctx.params.get('restack_close_only', False):
            piece.update(relayed=True, relays=99)
        ctx.facts['pieces'] = [p for p in ctx.facts['pieces'] if p['id'] != piece['id']] + [piece]
        ctx.facts['attempts'][piece['id']] = int(ctx.params.get('max_attempts_per_piece', 2)) - 1
        if ctx.params.get('restack_home_first', False):
            ctx.facts.setdefault('cheap_fails', {})[piece['id']] = 99
        ctx.log('restack', pole=pole, cls=cls, n=n, round=rnd, d_mm=round(d * 1000, 1), head_top_mm=piece['head_top_mm'])
        return piece
    return None


def press_grip(ctx, arm, T, half):
    """Grip command (fraction of gripper_scale) whose fingertip inner faces stand >= ``half`` from the TCP
    along the closing axis, and the fingertip min z offset from the TCP at that opening."""
    io = ctx.skills.io
    lo, hi = (float(v) for v in io.arms[arm].gripper_scale)
    y = np.asarray(T[:3, 1], float)
    for g in np.linspace(.2, 1., 17):
        v = lo + g * (hi - lo)
        pts = io.hand_points(arm, T, [v])
        tip = pts[pts[:, 2] < pts[:, 2].min() + .01]
        s = (tip - T[:3, 3]) @ y
        if s[s > 0].min(initial=1.) >= half and (-s[s < 0]).min(initial=1.) >= half:
            return float(g), float(pts[:, 2].min() - T[2, 3])
    return 1., float(io.hand_points(arm, T, [hi])[:, 2].min() - T[2, 3])


def press_stacks(ctx, poles=None):
    sk = ctx.skills
    io = sk.io
    base = ctx.facts['base']
    thick = float(ctx.facts.get('thick', .0129))
    perp = np.asarray(base['perp'], float)
    c0 = float(np.degrees(np.arctan2(perp[1], perp[0])))
    per_peg = int(ctx.params.get('press_actions_per_peg', 40))
    keep = int(ctx.params.get('home_reserve', 50))
    order = sorted((q for q in range(len(base['pegs'])) if ctx.facts['on_peg'].get(q, 0) > 0 and (poles is None or q in poles)),
                   key=lambda q: (ctx.facts['pole_of'].get('purple') != q, q))
    out = []
    for pole in order:
        if ctx.remaining_actions() < keep + per_peg:
            out.append(dict(pole=pole, status='budget'))
            break
        peg = base['pegs'][pole]
        xy = np.asarray(peg['xy'], float)
        n = ctx.facts['on_peg'][pole]
        z_tip = base['board_z'] + n * thick - float(ctx.params.get('press_depth', .003))
        ev = dict(pole=pole, n=n, status='no_ik')
        count0 = io.action_count
        done = False
        for arm in M.arms_by_distance(ctx, xy):
            for c in (c0, c0 + 180., c0 + 90., c0 - 90.):
                T = M.down_pose(ctx, [*xy, z_tip], c)
                g, dz = press_grip(ctx, arm, T, float(ctx.params.get('press_half', .012)))
                T[2, 3] = z_tip - dz
                lo, hi = (float(v) for v in io.arms[arm].gripper_scale)
                pts = io.hand_points(arm, T, [lo + g * (hi - lo)])
                near = pts[np.linalg.norm(pts[:, :2] - xy, axis=1) < .008]
                if len(near):
                    T[2, 3] += max(0., float(peg['top_z']) + .003 - float(near[:, 2].min()))
                pre = T.copy()
                pre[2, 3] += float(ctx.params.get('press_pre_h', .05))
                try:
                    q_pre = M.solve_q(ctx, arm, pre)
                    M.cart_qs(ctx, arm, pre, T, q_pre)
                except IKFailure:
                    continue
                ev.update(arm=arm, c=round(c % 360., 1), g=round(g, 2), z_mm=round((T[2, 3] + dz - base['board_z']) * 1000, 1))
                obstacles_top = max([pg['top_z'] for pg in base['pegs']] + [p['top_z'] for p in ctx.facts['pieces']
                                                                           if not p.get('placed')])
                try:
                    M.clear_other_arm(ctx, arm)
                    M.approach(ctx, arm, dict(pre=pre, q_pre=q_pre, grasp=T, color=f'press{pole}'), obstacles_top)
                    sk._hold(arm, g, 3)
                    M.run_qs(ctx, arm, M.cart_qs(ctx, arm, pre, T, io.joints(arm)), g,
                             max_actions=int(ctx.params.get('press_down_actions', 10)))
                    sk._hold(arm, g, 2)
                    ev['status'] = 'pressed'
                except IKFailure as exc:
                    ev.update(status='motion_failed', diag=str(exc.diagnostics)[:120])
                ev['reach_mm'] = round((float(io.tcp(arm)[2, 3]) - float(T[2, 3])) * 1000, 1)
                M.lift_away(ctx, arm, [.05, .03])
                M.open_hand(ctx, arm, 3)
                done = True
                break
            if done:
                break
        ev['actions'] = io.action_count - count0
        out.append(ev)
    ctx.log('press_stacks', pegs=out)
    return out


def ns_press(ctx, piece, wchk):
    if wchk.get('top_mm') is None or wchk.get('miss_mm') is None or \
            float(np.linalg.norm(wchk['miss_mm'])) >= float(ctx.params.get('wseat_miss', .004)) * 1000:
        return None
    d = float(wchk['top_mm']) - float(wchk['expect_mm'])
    if not float(ctx.params.get('ns_press_min', .008)) * 1000 <= d <= float(ctx.params.get('ns_press_max', .040)) * 1000:
        return None
    pole = piece['pole']
    done = ctx.facts.setdefault('ns_pressed', {})
    if done.get(piece['id'], 0) >= int(ctx.params.get('ns_press_max_per_piece', 1)):
        return None
    done[piece['id']] = done.get(piece['id'], 0) + 1
    n0 = ctx.facts['on_peg'][pole]
    ctx.facts['on_peg'][pole] = n0 + 1
    out = dict(d_mm=round(d, 1))
    try:
        with M.with_params(ctx, {'press_depth': ctx.params.get('ns_press_depth', .003)}):
            out['press'] = press_stacks(ctx, poles=[pole])
    except Exception as exc:
        out['error'] = repr(exc)[:160]
        return out
    finally:
        ctx.facts['on_peg'][pole] = n0
    ev = (out['press'] or [{}])[0]
    if ev.get('status') != 'pressed' or ev.get('arm') not in ctx.skills.io.arms:
        return out
    w = wrist_seat(ctx, ev['arm'], piece)
    out['check'] = {k: v for k, v in w.items() if k not in ('frame',)}
    ctx.log('ns_press', piece=piece['id'], pole=pole, d_mm=out['d_mm'], seated=w.get('seated'),
            top_mm=w.get('top_mm'), actions=ev.get('actions'))
    return out


def _work(ctx):
    reserve = int(ctx.params.get('min_actions_per_piece', 110)) + int(ctx.params.get('home_reserve', 50))
    if ctx.remaining_actions() < reserve:
        ev = dict(remaining=ctx.remaining_actions())
        if ctx.params.get('press_end', False) and not ctx.facts.get('pressed'):
            ctx.facts['pressed'] = True
            try:
                ev['press'] = press_stacks(ctx)
            except Exception as exc:
                ctx.log('press_error', error=repr(exc)[:200])
        return NodeResult(FAIL, 'budget_low', ev)
    piece = next_piece(ctx)
    if piece is None and ctx.params.get('peg_audit', False):
        try:
            peg_audit(ctx)
        except Exception as exc:
            ctx.log('peg_audit_error', error=repr(exc)[:200])
        piece = next_piece(ctx)
    if piece is None and not (ctx.params.get('restack_no_sweep', False) and ctx.facts.get('restack_homed')):
        piece = final_sweep(ctx)
    if piece is None and ctx.params.get('restack_end', False):
        try:
            piece = restack_pick(ctx)
        except Exception as exc:
            ctx.log('restack_error', error=repr(exc)[:200])
            piece = None
    if piece is None:
        ev = {}
        if ctx.params.get('press_end', False) and not ctx.facts.get('pressed'):
            ctx.facts['pressed'] = True
            try:
                ev['press'] = press_stacks(ctx)
            except Exception as exc:
                ctx.log('press_error', error=repr(exc)[:200])
        return NodeResult(FAIL, 'no_pieces_left', ev)
    piece = nosym_resee(ctx, piece)
    n_cls = ctx.facts.get('n_by_cls', {}).get(piece['cls'], 0)
    if ctx.params.get('count_cap', True) and n_cls and ctx.facts['pole_of'].get(piece['cls']) == piece['pole'] and \
            ctx.facts['on_peg'][piece['pole']] >= n_cls:
        ctx.log('count_cap', piece=piece['id'], counted=ctx.facts['on_peg'][piece['pole']], n=n_cls)
        ctx.facts['on_peg'][piece['pole']] = n_cls - 1
    ctx.facts['attempts'][piece['id']] = ctx.facts['attempts'].get(piece['id'], 0) + 1
    k_empty = sum(1 for q in ctx.facts.get('empty_spots', [])
                  if np.linalg.norm(np.asarray(q, float) - np.asarray(piece['xy'], float)) < .025)
    saved = {k: piece[k] for k in ('top_z', 'bottom_z', 'height')}
    if ctx.params.get('deep_retry', False) and k_empty:
        tz = float(ctx.facts.get('table_z', piece['bottom_z']))
        dz = min(k_empty * float(ctx.params.get('deep_retry_step', .005)), float(ctx.params.get('deep_retry_max', .010)))
        dz = max(0., min(dz, piece['bottom_z'] - tz + max(0., piece['top_z'] - piece['bottom_z'] - .011)))
        piece['top_z'] -= dz
        piece['bottom_z'] = max(tz, piece['bottom_z'] - dz)
        piece['height'] = piece['top_z'] - piece['bottom_z']
        ctx.log('deep_retry', piece=piece['id'], k=k_empty, dz_mm=round(dz * 1000, 1))
    try:
        r = place_piece(ctx, piece)
    finally:
        piece.update(saved)
    lp = (r.evidence or {}).get('lift_px')
    if r.cause == 'empty_grasp' or (r.cause == 'lost_piece' and lp is not None and lp < int(ctx.params.get('empty_px', 3000))):
        ctx.facts.setdefault('empty_spots', []).append([float(v) for v in piece['xy']])
    if r.cause in ('empty_grasp', 'lost_piece') and not piece.get('restack'):
        ctx.facts.setdefault('lost_spots', []).append([float(v) for v in piece['xy']])
    if piece.get('restack') and ctx.params.get('restack_close_only', False):
        piece['placed'] = True
        ctx.facts['on_peg'][piece['pole']] = max(ctx.facts['on_peg'][piece['pole']], int(piece.get('restack_n', 0)))
        if ctx.params.get('restack_close_rehome', False) and ctx.remaining_actions() > 0:
            try:
                M.go_home(ctx)
                for a in ctx.skills.io.arms:
                    ctx.skills._hold(a, 1, int(ctx.params.get('restack_home_hold', 4)))
            except IKFailure as exc:
                ctx.log('restack_rehome_failed', error=str(exc)[:120])
    elif r.status == PASS and r.cause == 'relayed':
        relay_seen(ctx, piece, r.evidence)
    elif r.cause == 'deferred':
        ctx.facts['attempts'][piece['id']] -= 1
    elif r.cause == 'prelook_threaded':
        piece['placed'] = True
        pole = piece['pole']
        n_cls = ctx.facts.get('n_by_cls', {}).get(piece['cls'], 0)
        if ctx.params.get('prelook_count', True):
            ctx.facts['on_peg'][pole] = min(ctx.facts['on_peg'][pole] + 1, n_cls) if n_cls else ctx.facts['on_peg'][pole] + 1
        ctx.facts.setdefault('threaded_spots', []).append([piece['cls'], [float(v) for v in piece['xy']]])
        r.evidence['on_peg'] = ctx.facts['on_peg'][pole]
        pressed = ctx.facts.setdefault('prelook_pressed', [])
        if ctx.params.get('prelook_press', False) and pole not in pressed:
            pressed.append(pole)
            try:
                r.evidence['press'] = press_stacks(ctx, poles=[pole])
            except Exception as exc:
                ctx.log('press_error', error=repr(exc)[:200])
    elif r.cause == 'motion_failed' and (r.evidence.get('diagnostics') or {}).get('reason') == 'carry_plan_rejected_after_grasp':
        cr = ctx.facts.setdefault('carry_refunds', {})
        cr[piece['id']] = cr.get(piece['id'], 0) + 1
        if cr[piece['id']] <= int(ctx.params.get('carry_reject_refunds', 1)):
            ctx.facts['attempts'][piece['id']] -= 1
    elif r.cause in ('empty_grasp', 'shallow_grasp', 'approach_failed', 'relay_empty_grasp', 'lost_piece', 'pushed_out') and \
            ctx.params.get('refail_resurvey', True):
        cheap = ctx.facts.setdefault('cheap_fails', {})
        cheap[piece['id']] = cheap.get(piece['id'], 0) + 1
        unreach = r.cause == 'approach_failed' and (r.evidence.get('diagnostics') or {}).get('reason') == 'servo_not_converged'
        near_r = float(ctx.params.get('near_norefund_r', 0.))
        if near_r > 0 and '_' in str(piece['id']) and float(np.min(np.linalg.norm(
                np.asarray([pg['xy'] for pg in ctx.facts['base']['pegs']], float) - np.asarray(piece['xy'], float), axis=1))) < near_r:
            unreach = True
        if not unreach and cheap[piece['id']] <= int(ctx.params.get('cheap_fail_refunds', 2)):
            ctx.facts['attempts'][piece['id']] -= 1
        arm_used = r.evidence.get('arm') or (r.evidence.get('relay') or {}).get('A')
        if arm_used in ctx.skills.io.arms:
            try:
                M.home_arm(ctx, arm_used)
            except IKFailure as exc:
                ctx.log('refail_home_failed', arm=arm_used, error=str(exc)[:120])
        info = resurvey(ctx, f"refail_{piece['id']}", track=piece)
        refail_relocate(ctx, piece, info)
    elif r.status == PASS:
        chk = wchk = None
        if ctx.params.get('wrist_seat', True) and r.evidence.get('arm') in ctx.skills.io.arms:
            wchk = r.evidence['wrist_seat'] = wrist_seat(ctx, r.evidence['arm'], piece)
            w2v = second_view(ctx, r.evidence['arm'], piece, wchk)
            if w2v is not None:
                r.evidence['wrist_seat2'] = w2v[1]
                if w2v[0] is not None:
                    chk = w2v[0]
            if chk is None and wchk.get('seated'):
                chk = wchk
            if chk is None and wchk.get('calibrated') and wchk.get('seated') is False:
                chk = dict(wchk)
        if chk is None:
            chk = check_peg(ctx, piece)
            if chk.get('seated') is None and ctx.params.get('recheck_unseen', True):
                clear_view(ctx)
                chk = dict(check_peg(ctx, piece), rechecked=chk.get('points'))
            elif chk.get('seated') is None and ctx.params.get('trust_unseen', False):
                hi = bool(wchk and wchk.get('high'))
                hu = ctx.params.get('wseat_high_unseen')
                if hi and hu is not None and wchk.get('top_mm') is not None and \
                        float(wchk['top_mm']) - float(wchk['expect_mm']) < float(hu) * 1000:
                    hi = False
                    chk = dict(chk, high_forgiven=round(float(wchk['top_mm']) - float(wchk['expect_mm']), 1))
                chk = dict(chk, seated=not hi, trusted_unseen=True, wrist_veto=hi)
            if chk.get('lenient') and wchk and wchk.get('high'):
                chk = dict(chk, seated=False, wrist_veto=True)
            wz = wchk.get('top_mm') if wchk and wchk.get('miss_mm') is not None and \
                float(np.linalg.norm(wchk['miss_mm'])) < float(ctx.params.get('wseat_miss', .004)) * 1000 else None
            if chk.get('level') and wz is not None and ctx.params.get('level_needs_wrist', True):
                thick_mm = float(ctx.facts.get('thick', .0129)) * 1000
                if abs(wz - chk['level'] * thick_mm) > float(ctx.params.get('level_wrist_tol', .009)) * 1000:
                    chk = dict(chk, level=None, level_vetoed=chk['level'])
        if chk.get('seated') is False and ctx.params.get('ns_press', False) and wchk:
            pr = ns_press(ctx, piece, wchk)
            if pr is not None:
                r.evidence['ns_press'] = pr
                if (pr.get('check') or {}).get('seated'):
                    chk = dict(pr['check'], pressed=True)
        r.evidence['check'] = chk
        if chk.get('seated') is False and ctx.params.get('verify_seat', True):
            r = NodeResult(UNKNOWN, 'not_seated', r.evidence, r.actions)
            lvl = recount_level(ctx, piece, chk)
            if lvl is not None:
                r.evidence['recount'] = [ctx.facts['on_peg'][piece['pole']], lvl]
                ctx.facts['on_peg'][piece['pole']] = lvl
            if chk.get('jam') and ctx.params.get('jam_clear', True):
                r.evidence['jam_clear'] = clear_jam(ctx, piece, chk['jam'])
                ctx.log('jam_clear', piece=piece['id'], **r.evidence['jam_clear'])
            info = resurvey(ctx, f"reseat_{piece['id']}", drop=piece)
            if info is not None and ctx.params.get('reseat_recheck', True) and \
                    not any(q.startswith(piece['cls']) for q in info['new_ids']):
                clear_view(ctx)
                with M.with_params(ctx, {'resurvey_zmax': ctx.params.get('reseat_zmax', .14)}):
                    info2 = resurvey(ctx, f"reseat2_{piece['id']}", drop=piece)
                r.evidence['reseat_recheck'] = bool(info2 and any(q.startswith(piece['cls']) for q in info2['new_ids']))
        else:
            piece['placed'] = True
            ctx.facts['on_peg'][piece['pole']] = max(ctx.facts['on_peg'][piece['pole']] + 1, int(chk.get('level') or 0))
            if ctx.params.get('recount_low', True) and chk.get('src') != 'wrist' and wchk and \
                    wchk.get('top_mm') is not None and wchk.get('miss_mm') is not None and \
                    float(np.linalg.norm(wchk['miss_mm'])) < float(ctx.params.get('wseat_miss', .004)) * 1000:
                thick_mm = float(ctx.facts.get('thick', .0129)) * 1000
                n_now = ctx.facts['on_peg'][piece['pole']]
                exp_mm = float(wchk['expect_mm'])
                hz = chk.get('top_mm')
                if wchk['top_mm'] < exp_mm - float(ctx.params.get('recount_low_levels', 1.4)) * thick_mm and \
                        wchk['top_mm'] > float(ctx.params.get('recount_low_min_levels', .6)) * thick_mm and \
                        (hz is None or hz < exp_mm - thick_mm):
                    lvl = int(min(max(round(wchk['top_mm'] / thick_mm), 1), n_now))
                    if lvl < n_now:
                        chk['recount_low'] = [n_now, lvl]
                        ctx.facts['on_peg'][piece['pole']] = lvl
            wt = ctx.params.get('wcal_recount_table') or {}
            if ctx.params.get('wcal_recount', False) and chk.get('src') != 'wrist' and wchk and \
                    wchk.get('top_mm') is not None and wchk.get('miss_mm') is not None and \
                    float(np.linalg.norm(wchk['miss_mm'])) < float(ctx.params.get('wseat_miss', .004)) * 1000:
                thick_mm = float(ctx.facts.get('thick', .0129)) * 1000
                k = int(round(float(wchk['expect_mm']) / thick_mm))
                n_now = ctx.facts['on_peg'][piece['pole']]
                n_c = ctx.facts.get('n_by_cls', {}).get(piece['cls'], 0)
                key = f"{piece['pole']},{k}"
                hz = chk.get('top_mm')
                if key in wt and k >= int(ctx.params.get('wcal_recount_min_k', 3)) and n_now >= k and \
                        (not ctx.params.get('wcal_recount_last', True) or k >= n_c) and \
                        float(wchk['top_mm']) < float(wt[key]) - float(ctx.params.get('wcal_recount_mm', 10.)) and \
                        (hz is None or hz < float(wchk['expect_mm']) - thick_mm):
                    chk['wcal_recount'] = [n_now, k - 1, round(float(wchk['top_mm']) - float(wt[key]), 1)]
                    ctx.facts['on_peg'][piece['pole']] = k - 1
                    ctx.log('wcal_recount', piece=piece['id'], pole=piece['pole'], k=k, dz=chk['wcal_recount'][2])
            nb = ctx.facts.get('n_by_cls', {})
            if sum(nb.values()) >= int(ctx.params.get('total_pieces', 10)) and \
                    ctx.facts['on_peg'][piece['pole']] >= nb.get(piece['cls'], 99):
                for q in ctx.facts['pieces']:
                    if q['cls'] == piece['cls'] and not q.get('placed'):
                        q['placed'] = True
                        ctx.log('stack_full_drop', piece=q['id'])
    ctx.log('piece_result', status=r.status, cause=r.cause, evidence=r.evidence, at_action=ctx.skills.io.action_count)
    if r.status == PASS:
        return NodeResult(PASS, None, r.evidence, r.actions)
    return NodeResult(UNKNOWN, r.cause, r.evidence, r.actions)


def _home(ctx):
    used = M.go_home(ctx)
    return NodeResult(PASS, None, dict(actions=used), used)


def build_graph(ctx):
    nodes = dict(
        survey=Node('survey', _survey, postcondition='pegs (tallest first) and pieces by colour located'),
        work=Node('work', _work, postcondition='one piece threaded onto its peg'),
        home=Node('home', _home, postcondition='both arms at start joints, grippers open'),
    )
    edges = dict(
        survey={PASS: 'work', UNKNOWN: 'survey', FAIL: 'home'},
        work={PASS: 'work', UNKNOWN: 'work', FAIL: 'home'},
        home={PASS: DONE, FAIL: DONE, UNKNOWN: DONE},
    )
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 5)),
                 max_transitions=int(ctx.params.get('max_transitions', 40)),
                 description='survey -> work (one piece per visit) -> home')
