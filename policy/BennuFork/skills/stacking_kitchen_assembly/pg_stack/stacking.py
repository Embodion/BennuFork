"""play_stacking_toy, obsd: put the toy pieces on their pegs (4 pegs; the tallest takes 4 pieces, then 3, 2, 1)."""
import numpy as np
from pg_agent import robot as S
from pg_agent.camera_geometry import nominal_cameras, project
from pg_agent.perception import fuse


from .common import Seq, Move, plan_arms

BOARD_Q = ['white wooden board with pegs', 'white board', 'white wooden base']
BLOCK_Q = ['small toy', 'toy block', 'colorful shape']
RELAY = (0.0, -0.10)
PIECE_H = 0.013
CROSS = 0.10


class Stacking(Seq):
    def __init__(self, cfg, perception):
        super().__init__(cfg, perception); self.budget = int(cfg.get('step_budget', 1200))

    def board(self, obs):
        cands, _ = self.perceive(obs, BOARD_Q, lambda o: 0.15 < max(o['extent'][:2]) < 0.40 and o['top_z'] < S.TABLE_Z + 0.12)
        if not cands: return None
        b = max(cands, key=lambda o: o['n'])
        return b

    def pegs(self, obs, b):
        """Peg tips [(xy, tip_z)] from the head camera's raw depth inside the board's image region."""
        st = {k: np.asarray(v, float) for k, v in obs['state'].items()}; cam = nominal_cameras(st)['cam_head']
        depth = np.asarray(obs['vision']['cam_head']['depth'], np.float32)
        pts_b = b['points']; deck = float(np.percentile(pts_b[:, 2], 50))
        uv, _ = project(cam, pts_b); H, W = depth.shape
        u0, v0 = np.clip(uv.min(0) - 25, 0, [W - 1, H - 1]).astype(int); u1, v1 = np.clip(uv.max(0) + 25, 0, [W - 1, H - 1]).astype(int)
        m = np.zeros((H, W), bool); m[v0:v1 + 1, u0:u1 + 1] = True
        H_, W_ = depth.shape; ys, xs = np.mgrid[0:H_, 0:W_]; sel = m
        z = depth[sel].astype(float); u = xs[sel].astype(float); v = ys[sel].astype(float); K = cam['K']
        pc = np.c_[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z, np.ones_like(z)] @ cam['camera_to_world'].T
        p = pc[:, :3]
        c = np.asarray(b.get('footprint_center') or b['centroid'][:2], float); yaw = np.radians(b.get('yaw_deg') or 0.)
        a = np.array([np.cos(yaw), np.sin(yaw)]); n = np.array([-a[1], a[0]])
        hl = b.get('half_lengths') or [0.13, 0.03]
        s = (p[:, :2] - c) @ a; t = (p[:, :2] - c) @ n
        inside = (np.abs(s) < hl[0] + 0.01) & (np.abs(t) < hl[1] + 0.01)
        up = p[inside & (p[:, 2] > deck + 0.008) & (p[:, 2] < deck + 0.09)]
        self.deck = deck; self.board_axes = (c, a, n)
        if len(up) < 6: return []
        su = (up[:, :2] - c) @ a; order = np.argsort(su); su = su[order]; up = up[order]
        groups = []; cur = [0]
        for i in range(1, len(su)):
            if su[i] - su[i - 1] > 0.012: groups.append(cur); cur = [i]
            else: cur.append(i)
        groups.append(cur)
        tips = []
        for g in groups:
            q = up[g]
            if len(q) < 3: continue
            ztop = float(np.percentile(q[:, 2], 95)); top = q[q[:, 2] > ztop - 0.003]
            tips.append(dict(xy=np.median(top[:, :2], 0), tip_z=ztop, n=len(q)))
        tips.sort(key=lambda d: -d['tip_z'])
        return self.regularise(tips[:4])

    def regularise(self, tips):
        """The pegs stand in one straight, evenly spaced row. Fitting that row through all four detected tips averages
        away the per-peg depth noise: each tip moves only a few tenths of a mm, which matters against the 1 mm
        threading tolerance. Both the line and the pitch come from this observation - nothing is assumed about the board."""
        if len(tips) < 4: return tips
        P = np.array([t['xy'] for t in tips], float); c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c); a = vt[0]; n = np.array([-a[1], a[0]])
        s = (P - c) @ a; t = (P - c) @ n
        order = np.argsort(s)
        A = np.c_[np.argsort(order).astype(float), np.ones(4)]
        coef, *_ = np.linalg.lstsq(A, s, rcond=None)
        fit = A @ coef
        if max(np.abs(s - fit).max(), np.abs(t - t.mean()).max()) > 0.004:
            self.log(self.step, peg_fit_skipped=[round(float(v), 4) for v in (s - fit)]); return tips
        self.peg_pitch = abs(float(coef[0]))
        for i, tp in enumerate(tips): tp['xy'] = c + fit[i] * a + t.mean() * n
        return tips

    def pieces(self, obs, b):
        def ok(o):
            return o['top_z'] < S.TABLE_Z + 0.04 and 0.015 < max(o['extent'][:2]) < 0.09 and o['n'] >= 25
        ps, _ = self.perceive(obs, BLOCK_Q[:1], ok, gap=0.03)
        more, _ = self.perceive(obs, BLOCK_Q[1:2], ok, gap=0.03)
        ps = ps + [m for m in more if all(np.linalg.norm(np.asarray(m['centroid'][:2]) - np.asarray(o['centroid'][:2])) > 0.025 for o in ps)]
        c, a, n = self.board_axes; hl = b.get('half_lengths') or [0.13, 0.03]
        ps = [o for o in ps if not (abs((np.asarray(o['centroid'][:2]) - c) @ a) < hl[0] + 0.01 and abs((np.asarray(o['centroid'][:2]) - c) @ n) < hl[1] + 0.01)]
        st = {k: np.asarray(v, float) for k, v in obs['state'].items()}; cam = nominal_cameras(st)['cam_head']
        rgb = np.asarray(obs['vision']['cam_head']['color']).astype(float); H, W = rgb.shape[:2]
        for o in ps:
            uv, _ = project(cam, o['points']); uv = np.round(uv).astype(int); k = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            col = rgb[uv[k, 1], uv[k, 0]] if k.any() else np.zeros((1, 3))
            o['rgb'] = np.median(col, 0)
        return ps

    def group(self, ps):
        """Colour groups: greedy agglomeration in normalised-chroma space."""
        if not ps: return []
        f = np.array([o['rgb'] / max(1., o['rgb'].sum()) for o in ps]); groups = [[i] for i in range(len(ps))]
        def dist(g, h): return float(np.linalg.norm(f[g].mean(0) - f[h].mean(0)))
        while len(groups) > 4:
            best = None
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    d = dist(groups[i], groups[j])
                    if best is None or d < best[0]: best = (d, i, j)
            _, i, j = best; groups[i] = groups[i] + groups[j]; groups.pop(j)
        return [[ps[i] for i in g] for g in groups]

    def plan(self, obs, step):
        b = self.board(obs)
        if b is None: self.log(step, plan='no board'); return
        tips = self.pegs(obs, b)
        self.log(step, board=b['centroid'], board_yaw=b.get('yaw_deg'), deck=round(self.deck, 4),
                 pegs=[dict(xy=t['xy'], tip=round(t['tip_z'] - S.TABLE_Z, 4), n=t['n']) for t in tips])
        ps = self.pieces(obs, b); gs = self.group(ps); self.all_pieces = ps
        self.log(step, pieces=len(ps), groups=[dict(n=len(g), rgb=np.mean([o['rgb'] for o in g], 0).round()) for g in gs])
        if len(tips) < 1 or not gs: return
        gs.sort(key=lambda g: -len(g))
        pairs = list(zip(tips, gs))
        h = float(np.median([o['top_z'] - S.TABLE_Z for o in ps])) if ps else PIECE_H
        h = h if 0.008 < h < 0.025 else PIECE_H
        self.min_clear = max(max(t['tip_z'] for t in tips) + 0.01, 0.900)
        moves = []
        for tip, g in sorted(pairs, key=lambda tg: len(tg[1])):
            for k, o in enumerate(sorted(g, key=lambda o: np.linalg.norm(np.asarray(o['centroid'][:2]) - tip['xy']))):
                src = np.asarray(o['centroid'][:2], float)
                arm, relay = plan_arms(src, tip['xy'], RELAY, S.TABLE_Z + 0.01, tip['tip_z'] + 0.01, slack=CROSS)
                moves.append(dict(o=o, tip=tip, k=k, arm=arm, relay=relay, h=h, group=len(g)))
        self.moves = moves
        for m in moves: self.jobs.append(lambda obs_, step_, m=m: self.make(m, obs_))
        self.log(step, plan=[dict(peg=m['tip']['xy'], k=m['k'], arm=m['arm'], relay=m['relay'] is not None) for m in moves])

    def held_xy(self, obs, arm):
        """Observed xy of the piece currently in `arm`'s jaws, from that arm's WRIST camera."""
        cam = f'cam_{arm}_wrist'
        if cam not in obs.get('vision', {}): return None
        tcp = S.tcp_position(np.asarray(obs['state'][f'{arm}_ee_pose'], float))
        keep = self.per.cams
        try:
            self.per.cams = (cam,)
            res, _ = self.per.perceive(obs, BLOCK_Q[:2])
        except Exception as exc:
            self.log(self.step, held_error=f'{type(exc).__name__}: {exc}'); return None
        finally:
            self.per.cams = keep
        best = None
        for q in BLOCK_Q[:2]:
            for o in fuse(res.get(q, []), max_gap=0.03):
                c = np.asarray(o['centroid'], float)
                d = float(np.linalg.norm(c[:2] - tcp[:2]))
                if not (c[2] > tcp[2] - 0.06 and d < 0.02): continue
                if not (12 <= len(o['points']) <= 4000): continue
                if max(o['extent'][:2]) > 0.09 or o['extent'][2] > 0.04: continue
                if best is None or d < best[0]: best = (d, o)
        if best is None: return None
        o = best[1]; xy = np.asarray(o.get('footprint_center') or o['centroid'][:2], float)
        self.log(self.step, held_seen=[round(float(v), 4) for v in xy], held_off=round(float(np.linalg.norm(xy - tcp[:2])), 4), n=o['n'])
        return xy

    def piece_on_peg(self, obs, tip):
        """Measured xy of the piece already threaded on this peg, or None if nothing is there."""
        def ok(o):
            return o['top_z'] < S.TABLE_Z + 0.09 and max(o['extent'][:2]) < 0.09
        try: ps, _ = self.perceive(obs, BLOCK_Q[:2], ok, gap=0.03)
        except Exception as exc:
            self.log(self.step, peg_probe_error=f'{type(exc).__name__}: {exc}'); return None
        if not ps: return None
        xys = [np.asarray(o.get('footprint_center') or o['centroid'][:2], float) for o in ps]
        d = [float(np.linalg.norm(xy - tip['xy'])) for xy in xys]
        i = int(np.argmin(d))
        return xys[i] if d[i] < 0.006 else None

    def make(self, m, obs=None):
        tip = m['tip']; aim = tip['xy']
        if m['k'] >= 1 and obs is not None:
            below = self.piece_on_peg(obs, tip)
            if below is None:
                self.log(self.step, skip_doomed_peg=[round(float(v), 3) for v in tip['xy']], k=m['k'])
                return None
            aim = below
            self.log(self.step, aim_below=[round(float(v), 4) for v in below], k=m['k'])
        sup = max(self.deck + m['k'] * m['h'], tip['tip_z'] - 0.050)
        return Move(self, f"piece{m['group']}.{m['k']}", BLOCK_Q[:2], m['o'], aim, sup, m['arm'], relay=m['relay'],
                    filt=lambda o: o['top_z'] < S.TABLE_Z + 0.08 and max(o['extent'][:2]) < 0.09,
                    place_kw=dict(press=0.012, settle=3, min_bottom_z=self.min_clear, pos_only_carry=True,
                                  correct_fn=lambda obs_: self.held_xy(obs_, m['arm'])),
                    flat=True, gap=0.03, obstacles_fn=lambda: self.all_pieces,
                    tip_above=float(np.clip(0.35 * m['h'], 0.004, 0.011)))


def build(cfg, perception): return Stacking(cfg, perception)
