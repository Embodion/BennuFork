"""sort_nesting_dolls_by_size (+ _random), obsd: five dolls in a row, smallest left -> largest right, upright, then home."""
import numpy as np
from pg_agent import robot as S, skills as K
from . import common as C
from .common import Seq, Move, plan_arms, other, FastPick

DOLL_Q = ['figurine', 'small toy', 'doll']
SLOTS_X = (-0.24, -0.12, 0.0, 0.12, 0.24)
ROW_Y = -0.10
RELAY = (0.0, -0.20)
HEAD_XY = np.array([0.0, -0.41])
DEFAULTS = dict(doll_idle_hold=3, doll_relay_noclear=1, doll_settle=1, doll_arc_step=0.012, doll_complete=1, doll_complete_hmax=0.10,
                doll_wide_refind=1, doll_blind_pinch=1, doll_psi=1, doll_ladder=1, doll_keep0=1, doll_axis_pinch=1, doll_small_head=1,
                doll_body_clear=1, doll_carry_margin=0.10, doll_band_strict=1, doll_find_ghost=1, doll_md_floor=1,
                doll_md_margin=0.020, doll_md_tie=1, doll_clutter=1, doll_occl_cap=1,
                doll_leg1_retry=1, doll_side_slack=0.08, doll_own_guard=1,
                doll_md_tie_gap=0.01, doll_fallback_dist=0.075, doll_bottom_hand=0.035)


def merge_overlaps(ds):
    """One doll seen as two pieces (head view of the top, a wrist view of a side): merge instances whose plan-view boxes
    overlap; the merged cloud's top/centre come from all points."""
    from pg_agent.perception import _summary
    ds = list(ds); merged = True
    def box(o): p = o['points'][:, :2]; return np.percentile(p, 3, 0), np.percentile(p, 97, 0)
    while merged:
        merged = False
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                (a0, a1), (b0, b1) = box(ds[i]), box(ds[j])
                if np.all(np.minimum(a1, b1) - np.maximum(a0, b0) > -0.004):
                    pts = np.concatenate([ds[i]['points'], ds[j]['points']]); sm = _summary(pts) or {}
                    sm = {k: v for k, v in sm.items() if k not in ('points', 'score', 'cameras')}
                    ds[i] = {**ds[i], **sm, 'points': pts, 'score': max(ds[i]['score'], ds[j]['score']), 'cameras': list(ds[i]['cameras']) + list(ds[j]['cameras'])}
                    ds.pop(j); merged = True; break
            if merged: break
    return ds


class Dolls(Seq):
    look_state = None

    def __init__(self, cfg, perception): super().__init__({**DEFAULTS, **cfg}, perception)

    def look(self, obs, step, initial):
        """doll_look=1: before the one-shot initial plan, move both arms out of the head camera's view when the start frame looks occluded."""
        if self.look_state is None:
            if initial and self.initial is None: self.initial = {k: np.asarray(v, float) for k, v in initial.items()}
            try: ds, _ = self.find(obs); ds = merge_overlaps(ds)
            except Exception as exc: self.log(step, look_error=str(exc)); self.look_state = 'done'; return None
            tips = [S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[:2] for a in ('left', 'right')]
            hs = sorted(float(d['top_z']) for d in ds)
            near = int(self.cfg.get('doll_look', 0)) < 2 and any(np.linalg.norm(np.asarray(d['centroid'][:2]) - t) < 0.12 for d in ds for t in tips)
            why = [w for w, c in (('near_arm', near),
                                  ('count', len(ds) < 5), ('ladder', any(b - a < 0.012 for a, b in zip(hs, hs[1:])))) if c]
            self.log(step, look=why)
            if not why: self.look_state = 'done'; return None
            self.look_state = 'go'; self.look_n = 0; self.look_to = {}
            for a, sgn in (('left', -1.), ('right', 1.)):
                pose = np.asarray(obs['state'][f'{a}_ee_pose'], float); tcp = S.tcp_position(pose)
                for x in (0.46, 0.42, 0.38):
                    w = S.wrist_pose_for_tcp([sgn * x, -0.30, tcp[2] + 0.03], pose[3:])
                    if S.wrist_reach(a, w[:3]) <= K.P['reach_limit'] - 0.03: break
                self.look_to[a] = w
            if int(self.cfg.get('doll_transit', 0)):
                self.look_way = {a: [w_ for w_ in (leave_home(a, np.asarray(obs['state'][f'{a}_ee_pose'], float), self.initial), self.look_to[a]) if w_ is not None] for a in ('left', 'right')}
        if self.look_state == 'go' and getattr(self, 'look_way', None):
            poses = {a: np.asarray(obs['state'][f'{a}_ee_pose'], float) for a in ('left', 'right')}
            for a in poses:
                while len(self.look_way[a]) > 1 and np.linalg.norm(poses[a][:3] - self.look_way[a][0][:3]) < 0.02: self.look_way[a].pop(0)
                self.look_to[a] = self.look_way[a][0]
        if self.look_state == 'go':
            self.look_n += 1
            poses = {a: np.asarray(obs['state'][f'{a}_ee_pose'], float) for a in ('left', 'right')}
            if self.look_n > 8 or all(np.linalg.norm(poses[a][:3] - self.look_to[a][:3]) < 0.02 for a in poses):
                self.log(step, look_done=self.look_n)
                if not int(self.cfg.get('doll_look_return', 0)) or self.initial is None: self.look_state = 'done'; return None
                self.planned = True
                try: self.plan(obs, step)
                except Exception as exc: self.log(step, plan_error=f'{type(exc).__name__}: {exc}'); self.jobs = []
                self.look_state = 'back'; self.look_n = 0; self.look_way = {}
                for a in poses:
                    t = np.asarray(self.initial[a], float); lh = leave_home(a, t, self.initial)
                    self.look_way[a] = ([lh] if lh is not None else []) + [t]
            else:
                return dict(skill='parallel', phase='observe', arms={a: K._move(a, poses[a], self.look_to[a], 'observe', steps=1, step_size=0.012) for a in poses})
        if self.look_state == 'back':
            self.look_n += 1; poses = {a: np.asarray(obs['state'][f'{a}_ee_pose'], float) for a in ('left', 'right')}
            for a in poses:
                while len(self.look_way[a]) > 1 and np.linalg.norm(poses[a][:3] - self.look_way[a][0][:3]) < 0.02: self.look_way[a].pop(0)
            if self.look_n > 10 or all(len(w) == 1 and np.linalg.norm(poses[a][:3] - w[0][:3]) < 0.01 for a, w in self.look_way.items()):
                self.look_state = 'done'; self.log(step, look_back=self.look_n); return None
            return dict(skill='parallel', phase='home', arms={a: K._move(a, poses[a], self.look_way[a][0], 'home', steps=1, step_size=0.012) for a in poses})
        return None

    def proposal(self, obs, step, initial=None):
        if str(self.cfg.get('depth_source')) == 'model' and int(self.cfg.get('doll_leg1_retry', 0)) and self.cfg.get('home_reserve') is None: self.home_reserve = 95
        if int(self.cfg.get('doll_look', 0)) and self.look_state != 'done':
            lp = self.look(obs, step, initial)
            if lp is not None: return lp
        p = super().proposal(obs, step, initial)
        floor = int(self.cfg.get('doll_min_steps', 4))
        if floor < 8 and isinstance(p, dict):
            for q in ([p] + list((p.get('arms') or {}).values())):
                if isinstance(q, dict) and q.get('skill') == 'move_delta' and q.get('steps') == 8: q['steps'] = floor
        if int(self.cfg.get('doll_idle_hold', 0)) and isinstance(p, dict): p = self.hold_idle(obs, p)
        return p

    def hold_idle(self, obs, p):
        """Command the idle arm to a FIXED anchor instead of letting the executor re-send its measured pose."""
        if not hasattr(self, 'idle_at'): self.idle_at = {'left': None, 'right': None}
        if self.k >= len(self.jobs) or p.get('skill') not in ('move_delta', 'gripper', 'hold') or p.get('phase') == 'done':
            self.idle_at = {'left': None, 'right': None}; return p
        act = p.get('arm', 'left'); idle = 'right' if act == 'left' else 'left'
        self.idle_at[act] = None
        pose = np.asarray(obs['state'][f'{idle}_ee_pose'], float)
        if self.idle_at[idle] is not None and self.relay_near() is not None and getattr(self, '_idle_k', {}).get(idle) != self.k:
            self.idle_at[idle] = None
        if not hasattr(self, '_idle_k'): self._idle_k = {}
        if self.idle_at[idle] is None and self.initial is not None and np.linalg.norm(pose[:3] - np.asarray(self.initial[idle], float)[:3]) < 0.03:
            self.idle_at[idle] = [np.asarray(self.initial[idle], float)]; self._idle_k[idle] = self.k; self.log(self.step, idle_anchor=idle, at_home=True)
        if self.idle_at[idle] is None:
            self._idle_k[idle] = self.k
            tcp = S.tcp_position(pose); a = pose.copy()
            near = [o for o in (self.obstacles() if getattr(self, 'moves', None) is not None else [])
                    if np.linalg.norm(np.asarray(o['centroid'][:2], float) - tcp[:2]) < 0.10]
            z = S.TABLE_Z + float(self.cfg.get('doll_idle_z', 0.20))
            if near and tcp[2] < z: a = S.wrist_pose_for_tcp([tcp[0], tcp[1], z], pose[3:])
            way = [a]
            sgn = -1. if idle == 'left' else 1.; xmin = float(self.cfg.get('doll_idle_xmin', 0.17))
            at = S.tcp_position(a)
            if sgn * at[0] < xmin: way.append(S.wrist_pose_for_tcp([sgn * xmin, at[1], at[2]], a[3:]))
            nxt = self.next_hover(idle) if int(self.cfg.get('doll_idle_hold', 0)) >= 3 else None
            if nxt is not None:
                up = S.wrist_pose_for_tcp([*S.tcp_position(a)[:2], max(float(S.tcp_position(a)[2]), nxt[2])], a[3:])
                hx = nxt[0] if getattr(self, '_hover_near', False) else sgn * max(sgn * nxt[0], xmin)
                way = [up, S.wrist_pose_for_tcp([hx, nxt[1], nxt[2]], a[3:])]
            elif int(self.cfg.get('doll_idle_hold', 0)) >= 2 and self.initial is not None:
                t = np.asarray(self.initial[idle], float)
                if np.linalg.norm(pose[:3] - t[:3]) > 0.03:
                    zt = max(float(a[2]), t[2] + 0.13); mid = np.r_[t[0], t[1] + 0.25, t[2] + 0.13]
                    way = [np.r_[a[:2], zt, a[3:]], np.r_[mid, a[3:]], np.r_[mid, t[3:]], np.r_[t[:2], t[2] + 0.13, t[3:]], t]
                else: way = [t]
            self.idle_at[idle] = way; self.log(self.step, idle_anchor=idle, raise_=round(float(S.tcp_position(a)[2] - tcp[2]), 3), n_way=len(way))
        way = self.idle_at[idle]
        while len(way) > 1 and np.linalg.norm(pose[:3] - way[0][:3]) < 0.02 and S.angle_between(pose[3:], way[0][3:]) < np.radians(8.): way.pop(0)
        cmd = K._move(idle, pose, way[0], 'hold', steps=1, step_size=0.012)
        return dict(skill='parallel', phase=p.get('phase', 'hold'), arms={act: p, idle: cmd})

    def relay_near(self):
        """doll_relay_near=<d>, model depth only: during a hand-over the RECEIVING arm waits d from the relay point (own side, TCP 22 cm up) instead of 20 cm away and pushed out to |x| >= doll_idle_xmin."""
        if str(self.cfg.get('depth_source')) != 'model' or self.cfg.get('doll_relay_near') is None: return None
        return float(self.cfg.get('doll_relay_near'))

    def next_hover(self, arm):
        """TCP xyz to wait at for `arm`'s next pick (None: nothing left for it). Hovers high (TCP 22 cm over the table,
        above every doll) and 8 cm back toward the robot from the doll, so it neither occludes the head camera's view of
        that doll from straight above nor meets the working arm; beside the relay point (20 cm to its own side) when
        its next pick is a hand-over. (x is then pushed to |x| >= doll_idle_xmin by the caller.)"""
        jobs = getattr(self, 'moves', None) or []
        cur = self.k; z = S.TABLE_Z + float(self.cfg.get('doll_hover_z', 0.22)); self._hover_near = False
        for i in range(cur, len(jobs)):
            m = jobs[i]; legs = [m['arm']] + ([other(m['arm'])] if m['relay'] is not None else [])
            j = m.get('job')
            for leg, a_ in enumerate(legs):
                if i == cur and j is not None and leg < j.leg: continue
                if i == cur and j is not None and leg == j.leg: continue
                if a_ != arm: continue
                if leg == 1:
                    d = self.relay_near()
                    if d is not None and i == cur: self._hover_near = True
                    else: d = 0.20
                    xy = np.asarray(m['relay'], float) + np.array([-d if arm == 'left' else d, 0.0])
                else:
                    xy = np.asarray(m['d']['centroid'][:2], float) + np.array([0.0, -0.08])
                return np.r_[xy, z]
        return None

    def h_floor(self):
        """Lowest top height (above the table) a doll detection may have."""
        if str(self.cfg.get('depth_source')) == 'model' and int(self.cfg.get('doll_md_floor', 0)): return 0.020
        return 0.035

    def find(self, obs):
        fl = self.h_floor()
        bh = float(self.cfg.get('doll_bottom_hand', 0)) if str(self.cfg.get('depth_source')) == 'model' else 0.0
        hands = [S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[:2] for a in ('left', 'right')] if bh > 0 else []
        def ok(o):
            h = o['top_z'] - S.TABLE_Z; e = o['extent']
            return fl < h < 0.18 and max(e[:2]) < 0.16 and o['n'] >= 30 and (o['bottom_z'] < S.TABLE_Z + 0.09 or (bh > 0 and any(np.linalg.norm(np.asarray(o['centroid'][:2]) - t) < bh for t in hands)))
        distinct = (lambda L: self.drop_ghosts(merge_overlaps(L))) if int(self.cfg.get('doll_find_ghost', 0)) else (lambda L: L)
        ds, info = self.perceive(obs, DOLL_Q[:1], ok, gap=0.04, cams=('cam_head',))
        ds = distinct(ds)
        if len(ds) < 5:
            more, _ = self.perceive(obs, DOLL_Q[1:2], ok, gap=0.04, cams=('cam_head',))
            ds = ds + [m for m in more if all(np.linalg.norm(np.asarray(m['centroid'][:2]) - np.asarray(d['centroid'][:2])) > 0.04 for d in ds)]
        ds = [d for d in ds if -0.33 < d['centroid'][1] < 0.10 and abs(d['centroid'][0]) < 0.55]
        ds = distinct(ds)
        if len(ds) < 5:
            ok2 = lambda o: ok(dict(o, n=max(o['n'], 30))) and o['n'] >= 15
            for cams in ((('cam_head',), None) if int(self.cfg.get('doll_small_head', 0)) else (None,)):
                more, _ = self.perceive(obs, ['small object'], ok2, gap=0.04, cams=cams)
                for o in more:
                    if -0.33 < o['centroid'][1] < 0.10 and all(np.linalg.norm(np.asarray(o['centroid'][:2]) - np.asarray(d['centroid'][:2])) > 0.04 for d in ds):
                        ds.append(o)
                ds = distinct(ds)
                if len(ds) >= 5: break
            info['fallback'] = len(ds)
        return ds, info

    def plan(self, obs, step):
        ds, info = self.find(obs)
        hs = [round(float(d['top_z'] - S.TABLE_Z), 3) for d in ds]
        self.log(step, dolls=[d['centroid'] for d in ds], heights=hs, query=info.get('query'))
        ds = merge_overlaps(ds)
        if int(self.cfg.get('doll_ladder', 0)): ds = self.drop_ghosts(ds)
        if len(ds) > 5 and str(self.cfg.get('depth_source')) == 'model' and int(self.cfg.get('doll_set_shape', 0)): ds = self.shape_ladder(ds, step)
        else:
            if len(ds) > 5 and str(self.cfg.get('depth_source')) == 'model' and int(self.cfg.get('doll_clutter', 0)): ds = self.drop_clutter(ds, step)
            if len(ds) > 5: ds = self.ladder(ds)
        if str(self.cfg.get('depth_source')) == 'model' and int(self.cfg.get('doll_occl_ceiling', 0)): ds = self.occl_ceiling(ds, obs, step)
        ds = sorted(ds, key=lambda d: d['top_z'])
        if len(ds) == 5 and str(self.cfg.get('depth_source')) == 'model' and int(self.cfg.get('doll_md_width', 0)): ds = self.md_size_order(ds, obs, step)
        elif int(self.cfg.get('doll_ladder', 0)) and len(ds) == 5: ds = self.occlusion_order(ds, obs, step)
        if str(self.cfg.get('depth_source')) == 'model' and int(self.cfg.get('doll_md_tie', 0)): ds = self.md_tie(ds, step)
        if len(ds) < 5: self.log(step, warn=f'only {len(ds)} dolls seen')
        slots = list(range(len(ds))) if len(ds) == 5 else self.rank_slots(ds)
        self.tallest = float(max(d['top_z'] for d in ds)) if ds else S.TABLE_Z + 0.15
        xs, row_y = self.row(ds, slots); self.log(step, row_x=[round(float(x), 3) for x in xs], row_y=round(row_y, 3))
        moves = []
        for d, s in zip(ds, slots):
            dst = np.array([xs[s], row_y]); src = np.asarray(d['centroid'][:2], float)
            if np.linalg.norm(src - dst) < 0.012: continue
            arm, relay = plan_arms(src, dst, RELAY, S.TABLE_Z + 0.05, S.TABLE_Z + 0.05, slack=self.side_slack())
            moves.append(dict(d=d, slot=s, dst=dst, arm=arm, relay=relay))
        self.all = ds
        self.moves = self.order(moves)
        if str(self.cfg.get('depth_source')) == 'model' and int(self.cfg.get('doll_own_guard', 0)): self.moves = self.own_guard(self.moves, step)
        for m in self.moves: self.jobs.append(lambda obs_, step_, m=m: self.make(m))
        self.log(step, plan=[dict(slot=m['slot'], h=round(m['d']['top_z'] - S.TABLE_Z, 3), arm=m['arm'], relay=m['relay'] is not None) for m in self.moves])

    def anchor(self, ds, slots, xs, row_y):
        n = len(ds)
        if n < 2: return xs, row_y, set()
        pos = {s: np.asarray(d['centroid'][:2], float) for d, s in zip(ds, slots)}
        order = sorted(pos)
        best = (0, None)
        for k in range(len(order), 1, -1):
            from itertools import combinations
            for comb in combinations(order, k):
                px = [pos[s][0] for s in comb]; py = [pos[s][1] for s in comb]
                if max(py) - min(py) > 0.028: continue
                if any(px[i + 1] - px[i] < 0.038 for i in range(len(px) - 1)): continue
                if any(abs(x) > 0.42 for x in px): continue
                best = (k, comb); break
            if best[0]: break
        keep = set(best[1] or ())
        if len(keep) < 2: return xs, row_y, set()
        ky = float(np.mean([pos[s][1] for s in keep]))
        nx = list(xs)
        for s in keep: nx[s] = float(pos[s][0])
        STEP = 0.045
        for i, s in enumerate(order):
            if s in keep: continue
            prev = nx[order[i - 1]] if i > 0 else None
            nxt = next((nx[order[j]] for j in range(i + 1, len(order)) if order[j] in keep), None)
            if prev is not None: nx[s] = prev + STEP
            elif nxt is not None: nx[s] = nxt - STEP
            else: return xs, row_y, set()
        for i in range(len(order) - 2, -1, -1):
            s, t = order[i], order[i + 1]
            if s in keep: continue
            if nx[t] - nx[s] < 0.034: nx[s] = nx[t] - STEP
        if any(v is None or abs(v) > 0.42 for v in nx): return xs, row_y, set()
        if any(nx[order[i + 1]] - nx[order[i]] < 0.034 for i in range(len(order) - 1)): return xs, row_y, set()
        keep = {s for s in keep if abs(nx[s] - pos[s][0]) < 1e-9}
        if len(keep) < 2: return xs, row_y, set()
        return np.array(nx), ky, keep

    def side_slack(self):
        """How far past the midline an arm may pick or place a doll without a relay hand-over (plan_arms' slack)."""
        if str(self.cfg.get('depth_source')) == 'model' and self.cfg.get('doll_side_slack') is not None: return float(self.cfg.get('doll_side_slack'))
        return 0.025

    def row(self, ds, slots):
        """Row x positions (left -> right = small -> large) and y."""
        n = len(ds); src = {s: np.asarray(d['centroid'][:2], float) for d, s in zip(ds, slots)}
        best = None
        rad = {}
        for d, sl in zip(ds, slots):
            h = float(d['top_z'] - S.TABLE_Z)
            rad[sl] = float(np.clip(0.475 * h, 0.022, 0.068))
        margin = [0.012] * 4
        if str(self.cfg.get('depth_source')) == 'model' and self.cfg.get('doll_md_margin') is not None: margin[3] = float(self.cfg.get('doll_md_margin'))
        need = [rad.get(k, 0.045) + rad.get(k + 1, 0.045) + margin[k] for k in range(4)]
        for scale in (1.0,):
            pitch = [max(0.055, n) for n in need]
            for shift in np.arange(-0.30, 0.3001, 0.01):
                xs = np.cumsum([0.] + pitch) + shift
                xs = np.asarray(xs, float)
                if xs.min() < -0.34 or xs.max() > 0.34: continue
                cost = 0.
                for s, p in src.items():
                    dst = np.array([xs[s], ROW_Y])
                    if np.linalg.norm(p - dst) < 0.012: continue
                    _, relay = plan_arms(p, dst, RELAY, S.TABLE_Z + 0.05, S.TABLE_Z + 0.05, slack=self.side_slack())
                    cost += 1.0 + (2.5 if relay is not None else 0.) + 0.5 * float(np.linalg.norm(p - dst))
                cost += 0.1 * abs(xs.mean()) + 0.3 * (1.0 - scale)
                if best is None or cost < best[0]: best = (cost, xs)
        return best[1], ROW_Y

    def drop_ghosts(self, ds):
        """doll_ladder=1: a detection whose centre lies inside a taller detection's footprint (radius 0.475 h, the model row() uses) is part of that doll."""
        ds = sorted(ds, key=lambda d: -d['top_z']); keep = []
        for d in ds:
            c = np.asarray(d['centroid'][:2], float)
            if any(np.linalg.norm(c - np.asarray(k['centroid'][:2], float)) < 0.475 * float(k['top_z'] - S.TABLE_Z) for k in keep): continue
            keep.append(d)
        return keep

    def occlusion_order(self, ds, obs, step):
        """doll_ladder=1: size order robust to a doll whose top is hidden (measured too short)."""
        tips = [S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[:2] for a in ('left', 'right')]
        occ = [any(np.linalg.norm(np.asarray(d['centroid'][:2], float) - t) < 0.12 for t in tips) for d in ds]
        clean = sorted((float(d['top_z']), i) for i, d in enumerate(ds) if not occ[i])
        if not any(occ) or len(clean) < 3: return ds
        hs = [h for h, _ in clean]; gaps = np.diff(hs)
        small = gaps[gaps < 1.5 * max(gaps.min(), 0.008)]
        stp = float(np.median(small)) if len(small) else 0.
        if not 0.010 < stp < 0.035: return ds
        ranks = [0]
        for g in gaps: ranks.append(ranks[-1] + max(1, int(round(g / stp))))
        n_occ = sum(occ); missing = [r for r in range(-n_occ, ranks[-1] + n_occ + 1) if r not in ranks]
        lad = {r: hs[0] + r * stp for r in missing}
        rank_of = {i: r for (_, i), r in zip(clean, ranks)}
        for i in sorted((i for i in range(len(ds)) if occ[i]), key=lambda i: -ds[i]['top_z']):
            h = float(ds[i]['top_z']); fit = [r for r in missing if lad[r] >= h - 0.006]
            if not fit: self.log(step, ladder='no fit', heights=[round(float(d['top_z'] - S.TABLE_Z), 3) for d in ds], occluded=occ); return ds
            r = min(fit, key=lambda r: lad[r] - h)
            if str(self.cfg.get('depth_source')) == 'model' and int(self.cfg.get('doll_occl_cap', 0)) and lad[r] - h > stp:
                self.log(step, ladder='capped', lift=round(lad[r] - h, 3), step_m=round(stp, 4), heights=[round(float(d['top_z'] - S.TABLE_Z), 3) for d in ds], occluded=occ)
                return ds
            rank_of[i] = r; missing.remove(r)
        if len(set(rank_of.values())) != len(ds) or max(rank_of.values()) - min(rank_of.values()) != len(ds) - 1:
            self.log(step, ladder='inconsistent', ranks=rank_of); return ds
        out = [ds[i] for i in sorted(rank_of, key=lambda i: rank_of[i])]
        if [id(d) for d in out] != [id(d) for d in ds]:
            self.log(step, ladder='reordered', heights=[round(float(d['top_z'] - S.TABLE_Z), 3) for d in ds], occluded=occ,
                     step_m=round(stp, 4), ranks=[rank_of[i] for i in range(len(ds))])
        return out

    @staticmethod
    def lat_width(d):
        """Width of a doll across the head camera's line of sight (p97-p3 of its points along lat, lat perpendicular to the
        look direction from HEAD_XY). Comes from the silhouette: under ft7 model depth it is the sim width +-0.5 mm
        (squash_probe.py, 104 dolls), while heights are off by up to 54 mm."""
        c = np.asarray(d['centroid'][:2], float); look = c - HEAD_XY; look = look / max(np.linalg.norm(look), 1e-6)
        s = np.asarray(d['points'], float)[:, :2] @ np.array([-look[1], look[0]])
        return float(np.percentile(s, 97) - np.percentile(s, 3))

    def md_tie(self, ds, step):
        """doll_md_tie=1, model depth only: break near-TIES of height with the lateral width."""
        ds = list(ds); w = {id(d): self.lat_width(d) for d in ds}; swapped = []
        for _ in range(10):
            changed = False
            for i in range(len(ds) - 1):
                a, b = ds[i], ds[i + 1]
                if abs(float(b['top_z'] - a['top_z'])) < float(self.cfg.get('doll_md_tie_gap', 0.006)) and w[id(a)] >= 1.15 * w[id(b)]:
                    ds[i], ds[i + 1] = b, a; changed = True
                    swapped.append([round(float(a['top_z'] - S.TABLE_Z), 3), round(w[id(a)], 3), round(float(b['top_z'] - S.TABLE_Z), 3), round(w[id(b)], 3)])
            if not changed: break
        if swapped: self.log(step, md_tie=swapped, heights=[round(float(d['top_z'] - S.TABLE_Z), 3) for d in ds], widths=[round(w[id(d)], 3) for d in ds])
        return ds

    def md_size_order(self, ds, obs, step):
        """doll_md_width=1, model depth only (replaces occlusion_order): size order from lateral width AND height."""
        tips = [S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[:2] for a in ('left', 'right')]
        f = []
        for d in ds:
            c = np.asarray(d['centroid'][:2], float); look = c - HEAD_XY; look = look / max(np.linalg.norm(look), 1e-6)
            s = np.asarray(d['points'], float)[:, :2] @ np.array([-look[1], look[0]])
            f.append((float(d['top_z'] - S.TABLE_Z), float(np.percentile(s, 97) - np.percentile(s, 3)), any(np.linalg.norm(c - t) < 0.12 for t in tips)))
        def bigger(i, j):
            (hi, wi, _), (hj, wj, _) = f[i], f[j]
            if abs(wi - wj) >= 0.15 * max(wi, wj): return wi > wj
            if abs(hi - hj) >= 0.008: return hi > hj
            if abs(wi - wj) >= 0.08 * max(wi, wj): return wi > wj
            return hi > hj
        n = len(ds); wins = [sum(bigger(i, j) for j in range(n) if j != i) for i in range(n)]
        idx = sorted(range(n), key=lambda i: (wins[i], f[i][0]))
        if idx != sorted(range(n), key=lambda i: f[i][0]):
            self.log(step, md_order=[int(i) for i in idx], heights=[round(h, 3) for h, _, _ in f], widths=[round(w, 3) for _, w, _ in f], occluded=[o for _, _, o in f])
        return [ds[i] for i in idx]

    def drop_clutter(self, ds, step):
        ds = list(ds); dropped = []
        def wh(d): return self.lat_width(d) / max(float(d['top_z'] - S.TABLE_Z), 1e-3)
        while len(ds) > 5:
            k = max(range(len(ds)), key=lambda i: float(ds[i]['centroid'][1]))
            if float(ds[k]['centroid'][1]) <= -0.03: break
            dropped.append(('y', ds.pop(k)))
        while len(ds) > 5:
            k = max(range(len(ds)), key=lambda i: wh(ds[i]))
            if wh(ds[k]) <= 0.70: break
            dropped.append(('w/h', ds.pop(k)))
        if dropped:
            self.log(step, clutter_dropped=[dict(why=k, xy=[round(float(v), 3) for v in d['centroid'][:2]], h=round(float(d['top_z'] - S.TABLE_Z), 3),
                                                 wh=round(wh(d), 2)) for k, d in dropped])
        return ds

    def ladder(self, ds):
        """Clutter makes extra hits: keep the 5 whose heights best form one evenly spaced ladder (the set is a nesting
        series, each about the same step taller than the last), preferring hits inside the doll spawn band."""
        from itertools import combinations
        best = None
        for c in combinations(range(len(ds)), 5):
            h = np.sort([ds[i]['top_z'] for i in c]); st = np.diff(h)
            if st.min() < 0.008: continue
            cost = float(np.std(st) / max(st.mean(), 1e-3)) + sum(0.3 for i in c if ds[i]['centroid'][1] > -0.02) \
                - 0.05 * sum(ds[i]['score'] for i in c)
            if best is None or cost < best[0]: best = (cost, c)
        return [ds[i] for i in best[1]] if best else sorted(ds, key=lambda d: -d['score'])[:5]

    def occl_ceiling(self, ds, obs, step):
        """doll_occl_ceiling=1, model depth only: a detection within 12 cm of a home TCP (occlusion_order's 'occluded') that measures taller than any doll can (> 0.135 m) is cut to 0.130 m - its cloud clipped there and its top set to it - so the grip band and the release height do not follow an over-reading."""
        tips = [S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[:2] for a in ('left', 'right')]
        out = []
        for d in ds:
            h = float(d['top_z'] - S.TABLE_Z)
            if h > 0.135 and any(np.linalg.norm(np.asarray(d['centroid'][:2], float) - t) < 0.12 for t in tips):
                pts = np.asarray(d['points'], float); keep = pts[pts[:, 2] <= S.TABLE_Z + 0.130]
                if len(keep) >= 30:
                    self.log(step, occl_ceiling=dict(xy=[round(float(v), 3) for v in d['centroid'][:2]], h=round(h, 3), cut=0.130, n_clip=int(len(pts) - len(keep))))
                    d = dict(d, points=keep, top_z=S.TABLE_Z + 0.130)
            out.append(d)
        return out

    def shape_ladder(self, ds, step):
        """doll_set_shape=1, model depth only, > 5 detections: pick the 5 dolls by what the DOLLS are, not where they stand."""
        from itertools import combinations
        cand = [d for d in ds if float(d['top_z'] - S.TABLE_Z) <= 0.145]
        if len(cand) < 5: cand = list(ds)
        def pen(d):
            h = max(float(d['top_z'] - S.TABLE_Z), 1e-3); wh = self.lat_width(d) / h; rres, roh = shape_feats(d['points'], h)
            p = max(0., wh - 0.62) / 0.05 + max(0., 0.30 - wh) / 0.05
            if roh is not None: p += max(0., roh - 0.38) / 0.05
            if rres is not None: p += max(0., rres - 0.08) / 0.05
            return 0.5 * p, wh
        pw = [pen(d) for d in cand]
        best = None
        if len(cand) > 5:
            for c in combinations(range(len(cand)), 5):
                st = np.diff(np.sort([cand[i]['top_z'] for i in c]))
                cost = float(np.std(st) / max(st.mean(), 1e-3)) - 0.05 * sum(cand[i]['score'] for i in c) + sum(pw[i][0] for i in c)
                if best is None or cost < best[0]: best = (cost, c)
            keep = list(best[1])
        else: keep = list(range(len(cand)))
        out = [cand[i] for i in keep]
        self.log(step, shape_set=[dict(xy=[round(float(v), 3) for v in d['centroid'][:2]], h=round(float(d['top_z'] - S.TABLE_Z), 3),
                                       wh=round(pw[i][1], 2), pen=round(pw[i][0], 2), kept=i in keep) for i, d in enumerate(cand)],
                 too_tall=[round(float(d['top_z'] - S.TABLE_Z), 3) for d in ds if all(d is not c for c in cand)])
        return out

    def rank_slots(self, ds):
        hs = [d['top_z'] - S.TABLE_Z for d in ds]
        lo = min(hs); out = [int(np.clip(round((h - lo) / 0.02), 0, 4)) for h in hs]
        return out if len(set(out)) == len(out) else list(range(len(ds)))

    def order(self, moves):
        left = list(moves); out = []
        while left:
            def blocked(m):
                return any(o is not m and np.linalg.norm(np.asarray(o['d']['centroid'][:2]) - m['dst']) < 0.075 for o in left)
            if int(self.cfg.get('doll_body_clear', 0)):
                slot_blocked = blocked
                def blocked(m, slot_blocked=slot_blocked):
                    if slot_blocked(m): return True
                    for o in left:
                        if o is m or float(o['d']['top_z']) <= float(m['d']['top_z']) + 0.005: continue
                        c = self.body_clearance(m, o['d'])
                        if c < 0.04:
                            if not m.get('_bd'): m['_bd'] = True; self.log(self.step, body_defer=f"slot{m['slot']} waits for slot{o['slot']}", clearance=round(c, 3))
                            return True
                    return False
            free = [m for m in left if not blocked(m)]
            def crowded(m):
                if not int(self.cfg.get('doll_crowd', 0)): return False
                c = np.asarray(m['d']['centroid'][:2], float); h = float(m['d']['top_z'] - S.TABLE_Z)
                return any(o is not m and float(o['d']['top_z']) > float(m['d']['top_z']) + 0.005 and
                           np.linalg.norm(np.asarray(o['d']['centroid'][:2], float) - c) < 0.24 * (h + float(o['d']['top_z'] - S.TABLE_Z)) + 0.02
                           for o in left)
            fd = float(self.cfg.get('doll_fallback_dist', 0)) if str(self.cfg.get('depth_source')) == 'model' else 0.0
            if fd > 0 and not free:
                near = lambda m: any(o is not m and np.linalg.norm(np.asarray(o['d']['centroid'][:2]) - m['dst']) < fd for o in left)
                pick = min(left, key=lambda m: (near(m), m['relay'] is not None, crowded(m), abs(m['dst'][0])))
                d3 = min(left, key=lambda m: (m['relay'] is not None, crowded(m), abs(m['dst'][0])))
                if pick is not d3: self.log(self.step, fallback_dist=dict(slot=int(pick['slot']), d3_slot=int(d3['slot']), pending=len(left)))
            else:
                pick = min(free or left, key=lambda m: (m['relay'] is not None, crowded(m), abs(m['dst'][0])))
            out.append(pick); left = [m for m in left if m is not pick]
        return out

    def own_guard(self, moves, step):
        """doll_own_guard=1, model depth only (D step 3, with doll_side_slack): no doll is set down with a TALLER doll already standing within 10 cm on the placing arm's OWN side - the side its wrist and forearm descend over."""
        def final_arm(m): return other(m['arm']) if m['relay'] is not None else m['arm']
        def slack_only(m):
            src = np.asarray(m['d']['centroid'][:2], float)
            return m['relay'] is None and not (C.side_ok(m['arm'], src[0], 0.025) and C.side_ok(m['arm'], m['dst'][0], 0.025))
        def hazard(ms, k):
            m = ms[k]; a = final_arm(m); x = float(m['dst'][0])
            for j, o in enumerate(ms[:k]):
                ox = float(o['dst'][0])
                if abs(ox - x) < 0.10 and ((ox > x) if a == 'right' else (ox < x)) and o['slot'] > m['slot']: return j
            return None
        def n_haz(ms): return sum(hazard(ms, k) is not None for k in range(len(ms)))
        def relay(m):
            src = np.asarray(m['d']['centroid'][:2], float)
            arm, rl = plan_arms(src, m['dst'], RELAY, S.TABLE_Z + 0.05, S.TABLE_Z + 0.05, slack=0.025)
            return dict(m, arm=arm, relay=rl)
        def free_at(m, later):
            if any(np.linalg.norm(np.asarray(o['d']['centroid'][:2]) - m['dst']) < 0.075 for o in later): return False
            if int(self.cfg.get('doll_body_clear', 0)):
                return not any(float(o['d']['top_z']) > float(m['d']['top_z']) + 0.005 and self.body_clearance(m, o['d']) < 0.04 for o in later)
            return True
        moves = list(moves)
        if moves:
            t = max(moves, key=lambda m: float(m['d']['top_z']))
            if slack_only(t):
                moves = self.order([relay(m) if m is t else m for m in moves]); self.log(step, own_guard=dict(slot=t['slot'], act='tallest relay'))
        skip = set()
        for _ in range(12):
            k = next((k for k in range(len(moves)) if id(moves[k]) not in skip and hazard(moves, k) is not None), None)
            if k is None: break
            j = hazard(moves, k); m = moves[k]
            cand = moves[:j] + [m] + moves[j:k] + moves[k + 1:]
            if free_at(m, cand[j + 1:]) and n_haz(cand) < n_haz(moves):
                moves = cand; self.log(step, own_guard=dict(slot=m['slot'], act='earlier', before=moves[j + 1]['slot'])); continue
            if slack_only(m):
                moves = self.order([relay(x) if x is m else x for x in moves]); self.log(step, own_guard=dict(slot=m['slot'], act='relay')); continue
            skip.add(id(m)); self.log(step, own_guard=dict(slot=m['slot'], act='kept'))
        return moves

    def body_clearance(self, m, nb):
        """Smallest horizontal gap (m) between the gripper body of move m's expected grasp and neighbour doll nb (cylinder
        r = 0.24 h), counted only where the body is below nb's top + 1 cm. Expected grasp: demo-like - TCP on the doll's
        axis estimate at the demo height for its size, theta 60, the arm's own psi (+-20), approach swept from the pregrasp
        7 cm back; the body is the segment TCP -> wrist (0.145 m back along the approach axis)."""
        d = m['d']; pts = np.asarray(d['points'], float); h = float(d['top_z'] - S.TABLE_Z)
        c = fit_axis(pts)
        if c is None: c = 0.5 * (np.percentile(pts[:, :2], 2, 0) + np.percentile(pts[:, :2], 98, 0))
        frac = 0.6 if h < 0.10 else float(np.clip(0.62 + 2.5 * (h - 0.09), 0.60, 0.74))
        tcp = np.array([c[0], c[1], S.TABLE_Z + frac * h]); q = S.grasp_quaternion(20. if m['arm'] == 'right' else -20., 60.)
        ax = S.approach_axis(q); cl = S.closing_axis(q); th3 = np.cross(ax, cl); pre = tcp - 0.07 * ax
        nc = np.asarray(nb['centroid'][:2], float); nr = 0.24 * float(nb['top_z'] - S.TABLE_Z); top = float(nb['top_z']) + 0.01
        best = 9.
        for u in np.linspace(0., 1., 8):
            t = pre + u * (tcp - pre)
            for v in np.linspace(0., 0.145, 7):
                for w in (-0.045, 0., 0.045):
                    for z3 in (-0.025, 0.025):
                        p = t - v * ax + w * cl + z3 * th3
                        if p[2] < top: best = min(best, float(np.linalg.norm(p[:2] - nc)) - nr)
        return best

    def make(self, m):
        m['job'] = self._make(m); return m['job']

    def _make(self, m):
        fl = self.h_floor()
        return DollMove(self, f"doll{m['slot']}", DOLL_Q[:2], m['d'], m['dst'], S.TABLE_Z, m['arm'], relay=m['relay'],
                    filt=lambda o: fl < o['top_z'] - S.TABLE_Z < 0.18 and max(o['extent'][:2]) < 0.16,
                    pick_kw=dict(thetas=(60., 45., 75., 90.), psis=(-20., 20., 0., -40., 40., -60., 60.),
                                 band=self.grip_band(m['d']), lift=0.04),
                    pick_budget=20,
                    place_kw=dict(press=0.004, settle=int(self.cfg.get('doll_settle', 3)), arc_step=float(self.cfg.get('doll_arc_step', 0.010)),
                                  descent_step=self.cfg.get('doll_descent_step')),
                    gap=0.04, fast=True, obstacles_fn=self.obstacles)

    def grip_band(self, d):
        """(lo, hi) fraction-of-height pinch band for THIS doll, from its own measured height."""
        h = float(d['top_z'] - S.TABLE_Z)
        if h >= 0.120: return (0.88, 1.00)
        if h >= 0.100: return (0.80, 0.98)
        if h >= 0.080: return (0.68, 0.96)
        return (0.40, 0.90)

    def obstacles(self):
        """Current best guess of every doll (moved ones at their slots)."""
        moved = {id(m['d']): m['job'].obj for m in self.moves if 'job' in m}
        return [moved.get(id(d), d) for d in self.all]


def shape_feats(pts, h):
    pts = np.asarray(pts, float); z0 = S.TABLE_Z; res = []; rads = []
    for lo in np.arange(z0 + 0.15 * h, z0 + 0.85 * h, 0.005):
        sl = pts[(pts[:, 2] >= lo) & (pts[:, 2] < lo + 0.005)]
        if len(sl) < 12: continue
        x, y = sl[:, 0], sl[:, 1]
        (cx, cy, c), *_ = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x * x + y * y, rcond=None)
        r = float(np.sqrt(max(c + cx * cx + cy * cy, 0.)))
        if not 0.005 < r < 0.15: continue
        res.append(float(np.median(np.abs(np.hypot(x - cx, y - cy) - r))) / r); rads.append(r)
    return (float(np.median(res)), float(np.median(rads)) / h) if res else (None, None)


def fit_axis(pts):
    pts = np.asarray(pts, float); z0 = S.TABLE_Z; h = float(np.percentile(pts[:, 2], 98) - z0); cs = []
    for lo in np.arange(z0 + 0.15 * h, z0 + 0.85 * h, 0.005):
        sl = pts[(pts[:, 2] >= lo) & (pts[:, 2] < lo + 0.005)]
        if len(sl) < 12: continue
        x, y = sl[:, 0], sl[:, 1]
        (cx, cy, c), *_ = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x * x + y * y, rcond=None)
        r = float(np.sqrt(max(c + cx * cx + cy * cy, 0.)))
        if 0.008 < r < 0.08: cs.append((cx, cy))
    return np.median(np.asarray(cs), 0) if len(cs) >= 3 else None


def leave_home(arm, pose, initial):
    """Wrist pose that pulls the open fingers 5 cm back along the approach axis and 4 cm up, or None when the arm is not at home."""
    if initial is None or np.linalg.norm(pose[:3] - np.asarray(initial[arm], float)[:3]) > 0.03: return None
    tcp = S.tcp_position(pose) - 0.05 * S.approach_axis(pose[3:]) + np.array([0., 0., 0.04])
    return S.wrist_pose_for_tcp(tcp, pose[3:])


class DollPick(FastPick):
    """doll_complete=1: plan the grasp on the cloud COMPLETED by mirroring it about the fitted axis (dolls are bodies of revolution), so plan_grasp sees the far side the camera cannot."""
    blind = False; complete = False; complete_hmax = 1.0; tall_complete = False; transit = False; initial = None; clear_psi = False; obstacles = None

    def finger_hits(self):
        """Number of finger sample points of the planned pregrasp -> grasp sweep that fall inside a NEIGHBOUR doll (vertical cylinder r = 0.24 h + 1.2 cm, up to its top + 1 cm)."""
        if self.obstacles is None or self.tcp is None: return 0
        me = 0.5 * (np.percentile(self.points[:, :2], 2, 0) + np.percentile(self.points[:, :2], 98, 0))
        nbrs = [(np.asarray(o['centroid'][:2], float), 0.24 * float(o['top_z'] - S.TABLE_Z) + 0.012, float(o['top_z']) + 0.01)
                for o in self.obstacles() if np.linalg.norm(np.asarray(o['centroid'][:2], float) - me) > 0.03]
        if not nbrs: return 0
        R = S.rotation(self.q); ax, cl = R[:, 0], R[:, 1]; hits = 0
        for u in np.linspace(0., 1., 8):
            t = self.pre + u * (self.tcp - self.pre)
            for p in (t + cl * S.GRIPPER_OPEN / 2, t - cl * S.GRIPPER_OPEN / 2, t + cl * S.GRIPPER_OPEN / 2 - 0.04 * ax, t - cl * S.GRIPPER_OPEN / 2 - 0.04 * ax):
                for c, r, top in nbrs:
                    if np.linalg.norm(p[:2] - c) < r and p[2] < top: hits += 1
        return hits

    small_h = None; small_log = []

    def plan(self):
        self.avoid_psi = getattr(self.retry_move, '_avoid_psi', None) if self._retrying() else None
        raw = self.points; err = self._plan_psi()
        if self.small_h is not None and err is None and self.tcp is not None: self._small_floor(raw)
        return err

    def _small_floor(self, raw):
        h = float(self.small_h); before = float(self.tcp[2] - S.TABLE_Z)
        if before >= 0.50 * h: return
        rec = dict(h=round(h, 3), before=round(before, 3), after=None)
        snap = dict(self.__dict__); self.points = raw
        e2 = self.blind_pinch(raw, fit_axis(raw), frac=0.60, tag='small pinch', h=h)
        z2 = None if e2 is not None or self.tcp is None else float(self.tcp[2] - S.TABLE_Z)
        if z2 is not None and z2 >= 0.48 * h: rec['after'] = round(z2, 3); rec['how'] = self.g.get('reason')
        else:
            self.__dict__.clear(); self.__dict__.update(snap)
            rec['fallback'] = e2 if e2 is not None else f'landed {z2 / h:.2f} h'
        DollPick.small_log.append(rec)

    def _plan_psi(self):
        if not self.clear_psi: return self._plan()
        tried = []; best = None; psis0 = tuple(self.psis); raw0 = self.points
        for _ in range(6):
            self.points = raw0; err = self._plan()
            if err: break
            h = self.finger_hits(); tried.append((round(float(self.g['psi'])), h))
            snap = (h, self.g, self.q, self.tcp, self.pre, self.points)
            if best is None or h < best[0]: best = snap
            if h == 0: break
            self.psis = tuple(p_ for p_ in self.psis if abs(p_ - float(self.g['psi'])) > 1e-6)
            if not self.psis: break
        self.psis = psis0; self.clear_log = tried
        if best is None: self.points = raw0; return err
        _, self.g, self.q, self.tcp, self.pre, self.points = best
        return None

    retry_move = None; avoid_psi = None

    def _retrying(self):
        mv = self.retry_move
        return mv is not None and getattr(mv, '_retry_mid', False) and getattr(mv, 'leg', 0) == 1

    def transit_to(self, pose, goal, extra_clear=0.):
        if self._retrying() and self.initial is not None:
            t = S.tcp_position(np.asarray(self.initial[self.arm], float)) + np.array([0., 0.20, 0.10])
            mid = S.wrist_pose_for_tcp(t, np.asarray(pose, float)[3:])
            self.retry_move.ctl.log(self.retry_move.ctl.step, item=self.retry_move.name, leg1_retry_mid=[round(float(v), 3) for v in t])
            return [mid] + list(self._transit_to(mid, goal, extra_clear))
        return self._transit_to(pose, goal, extra_clear)

    def _transit_to(self, pose, goal, extra_clear=0.):
        """doll_transit=1: (leave home,) rise and translate KEEPING the current hand orientation, turn to the grasp orientation in place above the target (3 cm over the transit height), then go down to the pregrasp."""
        if not self.transit or self.clear_z is None: return super().transit_to(pose, goal, extra_clear)
        way = []; lh = leave_home(self.arm, pose, self.initial)
        if lh is not None: way.append(lh); pose = lh
        tcp_now = S.tcp_position(pose); g = S.tcp_position(goal); q0 = pose[3:]
        z = max(float(self.clear_z), float(g[2]) + 0.02, float(tcp_now[2]))
        flat = float(S.approach_axis(q0)[2]) > -0.5
        if int(self.transit) >= 2 and self.initial is not None and flat and np.degrees(S.angle_between(q0, goal[3:])) > 20.:
            h = S.tcp_position(np.asarray(self.initial[self.arm], float)); tp = [h[0], h[1] + 0.20, max(h[2] + 0.10, z)]
            way += [S.wrist_pose_for_tcp([tcp_now[0], tcp_now[1], max(z, tp[2])], q0), S.wrist_pose_for_tcp(tp, q0),
                    S.wrist_pose_for_tcp(tp, goal[3:]), S.wrist_pose_for_tcp([g[0], g[1], max(z, tp[2])], goal[3:]), goal]
            return way
        way += [S.wrist_pose_for_tcp([tcp_now[0], tcp_now[1], z], q0), S.wrist_pose_for_tcp([g[0], g[1], z + 0.03], q0),
                S.wrist_pose_for_tcp([g[0], g[1], z + 0.03], goal[3:]), goal]
        return way

    psi_demo = False; axis_pinch = False

    def _plan(self):
        if not self.psi_demo: return self._plan1()
        full = tuple(self.psis); own = -1. if self.arm == 'left' else 1.
        sets = ((20. * own,), (0., 40. * own), full)
        if self.psi_target is not None:
            near = sorted((20. * own, 0., 40. * own), key=lambda p_: self.az_gap(p_)); sets = ((near[0],), tuple(near[1:]), full)
        if self.avoid_psi is not None:
            av = float(self.avoid_psi)
            sets = tuple(s_ for s_ in (tuple(p_ for p_ in s0 if abs(p_ - av) > 1e-6) for s0 in sets) if s_) + ((av,),)
        for k, psis in enumerate(sets):
            self.psis = psis; self._last = k == len(sets) - 1
            try: err = self._plan1()
            finally: self.psis = full; self._last = True
            if not err: return None
        return err

    psi_target = None

    def az_gap(self, psi):
        """Angle between this psi's closing axis and psi_target's (both mod 180), degrees."""
        d = (float(psi) - float(self.psi_target)) % 180.
        return min(d, 180. - d)

    def psi_order(self, psis):
        """doll_relay_axis: the band/axis pinch psi tuple with its OWN-side entries ordered nearest closing azimuth to
        psi_target first; off-side entries keep their last-resort place at the end (unchanged when off)."""
        if self.psi_target is None: return psis
        own = -1. if self.arm == 'left' else 1.
        return tuple(sorted((p_ for p_ in psis if p_ * own >= 0.), key=lambda p_: self.az_gap(p_))) + tuple(p_ for p_ in psis if p_ * own < 0.)

    band_strict = False; h_plan = None

    def _band_only(self, pts):
        from pg_agent.grasps import plan_grasp
        b0 = self._bottom(); hh = max(float(self.points[:, 2].max()) - b0, float(self.h_plan or 0.))
        kw = dict(min_z=b0 + self.band[0] * hh, max_z=b0 + self.band[1] * hh)
        if self.pad_margin is not None: kw['pad_margin'] = self.pad_margin
        own = -1. if self.arm == 'left' else 1.
        psis = tuple(p_ for p_ in self.psis if p_ * own >= 0.)
        if self.avoid_psi is not None: psis = tuple(p_ for p_ in psis if abs(p_ - self.avoid_psi) > 1e-6) + tuple(p_ for p_ in psis if abs(p_ - self.avoid_psi) <= 1e-6)
        if not psis: return 'band: no own-side psi in this set'
        g = plan_grasp(pts, K.P, self.arm, place=self.place, psis=psis, thetas=self.thetas, min_width=0.03, **kw)
        if not g['ok']: return g['reason']
        self.g = g; self.q = S.grasp_quaternion(g['psi'], g['theta']); self.tcp = np.asarray(g['tcp'], float)
        tall = hh > 0.12
        self.pre = self.tcp - (K.P['standoff'] + (0.04 if tall else 0.)) * S.approach_axis(self.q)
        return None

    def _plan1(self):
        raw = self.points; c = fit_axis(raw)
        if self.band_strict and self.band is not None and max(float(np.percentile(raw[:, 2], 98) - S.TABLE_Z), float(self.h_plan or 0.)) >= 0.08:
            h = max(float(np.percentile(raw[:, 2], 98) - S.TABLE_Z), float(self.h_plan or 0.))
            clouds = [raw]
            if c is not None and self.complete and (h < self.complete_hmax or self.tall_complete):
                m = raw.copy(); m[:, :2] = 2 * c - raw[:, :2]; clouds.append(np.concatenate([raw, m]))
            if c is not None and self.complete and h < self.complete_hmax: clouds = clouds[::-1]
            err = 'no band'
            for P_ in clouds:
                self.points = P_
                err = self._band_only(self._extruded())
                if not err:
                    if P_ is not raw: self.completed = [round(float(v), 4) for v in c]
                    return None
            self.points = raw
            if not getattr(self, '_last', True): return err
            e2 = self.blind_pinch(raw, c, frac=0.70 if h < 0.12 else 0.72, tag='band pinch', h=h)
            if e2 is None: return None
            return super().plan()
        return self._plan1_c2(raw, c)

    def _plan1_c2(self, raw, c):
        h = float(np.percentile(raw[:, 2], 98) - S.TABLE_Z)
        if c is not None and self.complete and h >= self.complete_hmax and self.tall_complete:
            err = super().plan()
            if not err: return None
            m = raw.copy(); m[:, :2] = 2 * c - raw[:, :2]; self.points = np.concatenate([raw, m])
            err2 = super().plan()
            if not err2: self.completed = [round(float(v), 4) for v in c]; return None
            self.points = raw; return err
        if c is not None and self.complete and h < self.complete_hmax:
            m = raw.copy(); m[:, :2] = 2 * c - raw[:, :2]; self.points = np.concatenate([raw, m])
            err = super().plan()
            if not err: self.completed = [round(float(v), 4) for v in c]; return None
            self.points = raw
        err = super().plan()
        if err and (self.blind or self.axis_pinch) and (h < 0.10 or getattr(self, '_last', True)):
            e2 = self.blind_pinch(raw, c)
            return None if e2 is None else f'{err}; {e2}'
        return err

    def blind_pinch(self, pts, c, frac=None, tag=None, h=None):
        top = float(np.percentile(pts[:, 2], 98)); h = max(top - S.TABLE_Z, float(h or 0.))
        xy = c if c is not None else 0.5 * (np.percentile(pts[:, :2], 2, 0) + np.percentile(pts[:, :2], 98, 0))
        if frac is not None:
            own = -1. if self.arm == 'left' else 1.; psis = (20. * own, 0., 40. * own, -20. * own); tag = tag or 'band pinch'
            if self.avoid_psi is not None: psis = tuple(p_ for p_ in psis if abs(p_ - self.avoid_psi) > 1e-6) + tuple(p_ for p_ in psis if abs(p_ - self.avoid_psi) <= 1e-6)
            if c is None:
                look = xy - HEAD_XY; look = look / max(np.linalg.norm(look), 1e-6); xy = xy + 0.5 * (0.24 * h) * look
            band_pinch = True
        else: frac, psis, tag, band_pinch = 0.6, (0., -20., 20., -40., 40., -60., 60.), 'blind pinch', False
        if not band_pinch and h >= 0.10:
            if not self.axis_pinch: return 'blind pinch: doll too tall'
            frac = float(np.clip(0.62 + 2.5 * (h - 0.09), 0.60, 0.74)); own = -1. if self.arm == 'left' else 1.
            psis, tag = (20. * own, 0., 40. * own, -20. * own), 'axis pinch'
            if c is None:
                look = xy - HEAD_XY; look = look / max(np.linalg.norm(look), 1e-6); xy = xy + 0.5 * (0.24 * h) * look
        tcp = np.array([xy[0], xy[1], S.TABLE_Z + max(frac * h, K.P['min_tcp_above_table'] + 0.01)])
        if band_pinch or tag == 'axis pinch': psis = self.psi_order(psis)
        for psi in psis:
            q = S.grasp_quaternion(psi, 60.)
            r = S.wrist_reach(self.arm, S.wrist_from_tcp(tcp, q))
            if self.place is not None: r = max(r, S.wrist_reach(self.arm, S.wrist_from_tcp(self.place['tcp'], q)))
            if r <= K.P['reach_limit']:
                self.g = dict(psi=psi, theta=60., reason=f'{tag} psi {psi:.0f} z {tcp[2] - S.TABLE_Z:.3f} reach {r:.2f}')
                self.q = q; self.tcp = tcp; self.pre = tcp - K.P['standoff'] * S.approach_axis(q); return None
        return f'{tag}: unreachable'


class DollMove(Move):
    def step(self, obs, step):
        noclear = int(self.ctl.cfg.get('doll_relay_noclear', 0)) and int(self.ctl.cfg.get('doll_idle_hold', 0)) >= 2
        complete = int(self.ctl.cfg.get('doll_complete', 0))
        keep = self.ctl.initial; fp = C.FastPick
        if noclear: self.ctl.initial = None
        DollPick.blind = bool(int(self.ctl.cfg.get('doll_blind_pinch', 0))); DollPick.complete = bool(complete); DollPick.complete_hmax = float(self.ctl.cfg.get('doll_complete_hmax', 1.0))
        DollPick.transit = int(self.ctl.cfg.get('doll_transit', 0)); DollPick.initial = keep
        DollPick.clear_psi = bool(int(self.ctl.cfg.get('doll_clear_psi', 0))); DollPick.obstacles = staticmethod(self.ctl.obstacles)
        DollPick.psi_demo = bool(int(self.ctl.cfg.get('doll_psi', 0))); DollPick.tall_complete = bool(int(self.ctl.cfg.get('doll_tall_complete', 0)))
        DollPick.axis_pinch = bool(int(self.ctl.cfg.get('doll_axis_pinch', 0))); DollPick.band_strict = bool(int(self.ctl.cfg.get('doll_band_strict', 0)))
        d0 = getattr(self, 'd0', None) or self.obj
        DollPick.h_plan = float(d0['top_z'] - S.TABLE_Z) if d0 is not None and 'top_z' in d0 else None
        DollPick.psi_target = None
        if (str(self.ctl.cfg.get('depth_source')) == 'model' and int(self.ctl.cfg.get('doll_relay_axis', 0)) and self.relay is not None
                and self.leg == 1 and self.name == 'doll4' and getattr(self, 'held', None) is not None and self.held.get('psi') is not None):
            DollPick.psi_target = float(self.held['psi']) % 180.
            if not getattr(self, '_axis_logged', False):
                self._axis_logged = True; self.ctl.log(step, item=self.name, relay_axis=round(DollPick.psi_target, 1), leg0_psi=round(float(self.held['psi']), 1))
        DollPick.small_h = None
        DollPick.retry_move = None
        if str(self.ctl.cfg.get('depth_source')) == 'model' and int(self.ctl.cfg.get('doll_leg1_retry', 0)) and self.relay is not None:
            DollPick.retry_move = self
        if (str(self.ctl.cfg.get('depth_source')) == 'model' and int(self.ctl.cfg.get('doll_small_floor', 0)) and self.name == 'doll0'
                and DollPick.h_plan):
            DollPick.small_h = float(DollPick.h_plan)
        if complete or DollPick.blind or DollPick.transit or DollPick.clear_psi or DollPick.psi_demo or DollPick.axis_pinch or DollPick.band_strict: C.FastPick = DollPick
        try: return super().step(obs, step)
        finally:
            self.ctl.initial = keep; C.FastPick = fp; DollPick.psi_target = None; DollPick.small_h = None; DollPick.retry_move = None
            for rec in DollPick.small_log: self.ctl.log(step, item=self.name, leg=self.leg, small_floor=rec)
            DollPick.small_log = []

    def fail(self, step, reason):
        if (str(self.ctl.cfg.get('depth_source')) == 'model' and int(self.ctl.cfg.get('doll_leg1_retry', 0)) and self.relay is not None
                and self.leg == 1 and 'pregrasp unreachable' in str(reason) and not getattr(self, '_retry_mid', False)):
            g = getattr(self.sk, 'g', None) or {}
            self._retry_mid = True; self._avoid_psi = float(g['psi']) if g.get('psi') is not None else None
            self.blind = False
            self.ctl.log(step, item=self.name, leg1_retry=dict(reason=str(reason)[:60], avoid_psi=self._avoid_psi))
        return super().fail(step, reason)

    def refind(self, obs):
        if not hasattr(self, 'd0'): self.d0 = self.obj
        super().refind(obs)
        self._wide_refind(obs)
        leg0 = self.relay is None or self.leg == 0
        if int(self.ctl.cfg.get('doll_keep0', 0)) and leg0 and self.tries == 0 and self.fresh and self.obj is not self.d0:
            a = np.asarray(self.obj['centroid'][:2], float); b = np.asarray(self.d0['centroid'][:2], float)
            dist = float(np.linalg.norm(a - b)); dtop = float(self.obj['top_z']) - float(self.d0['top_z'])
            trunc = int(self.ctl.cfg.get('doll_band_strict', 0)) and dist < 0.045 and dtop < -0.008
            if (dist < 0.025 and dtop < 0.015) or trunc:
                self.ctl.log(self.ctl.step, item=self.name, keep0=[round(float(v), 3) for v in b], refound=[round(float(v), 3) for v in a])
                self.obj = self.d0

    def clear_top(self, a, b, exclude=None, margin=0.07):
        return super().clear_top(a, b, exclude=exclude, margin=max(margin, float(self.ctl.cfg.get('doll_carry_margin', 0.07))))

    def _wide_refind(self, obs):
        if self.fresh or not int(self.ctl.cfg.get('doll_wide_refind', 0)) or (self.relay is not None and self.leg == 1): return
        near = np.asarray(self.obj['centroid'][:2], float); top = float(self.obj['top_z'])
        try: cands, _ = self.ctl.perceive(obs, self.queries, self.filt, gap=self.gap)
        except Exception: return
        others = [np.asarray(o['centroid'][:2], float) for o in self.ctl.obstacles() if np.linalg.norm(np.asarray(o['centroid'][:2], float) - near) > 0.02]
        cands = [c for c in cands if np.linalg.norm(np.asarray(c['centroid'][:2]) - near) < 0.15 and abs(float(c['top_z']) - top) < 0.012
                 and len(c['points']) >= 12 and all(np.linalg.norm(np.asarray(c['centroid'][:2]) - o) > 0.04 for o in others)]
        if cands:
            best = min(cands, key=lambda c: np.linalg.norm(np.asarray(c['centroid'][:2]) - near))
            self.ctl.log(self.ctl.step, item=self.name, wide_refind=[round(float(v), 3) for v in best['centroid'][:2]], was=[round(float(v), 3) for v in near])
            self.obj = best; self.fresh = True


def build(cfg, perception): return Dolls(cfg, perception)
