import math
import numpy as np
from pg_agent.rigid import rotation
from pg_agent import robot as S
from pg_agent.skills import _move, _reached
from . import kong_vision as V

TASKS = 'make_kong'

C = dict(wait_steps=62, fast=0.012, slow=0.005, push_len=0.05, push_pitch=45., push_yaw=20., push_in=0.021, push_down=0.018,
         wall_dx=0.001, wall_dy=-0.005, wall_dz=0.0045, place_clear=0.003, standoff=0.06, arm_split_x=0.02, slot_dx=0.0, slot_dy=0.0, place_gap=0.008, drop_step=0.009, wrist_faces=0, look=1, dark_w=1.0, slot_rule=1,
         wall_look=0)

C_MODEL = dict(place_gap=0.018, slot_dx=0.005, push_down=0.0215, push_in=0.0235, wall_look=1)

SLOT_GROUP = (3, 2, 0, 1)


class Kong:
    def __init__(self, cfg, perception):
        self.cfg = cfg; self.events = []; self.skill = None; self.obs = None; self.initial = None; self.stage = 'wait'
        if str(cfg.get('depth_source')) == 'model': C.update(C_MODEL)
        for k in list(C):
            if k in cfg:
                try: C[k] = type(C[k])(cfg[k])
                except Exception: pass
        self.gen = None; self.info = {}

    def log(self, step, **kw): self.events.append(dict(step=step, stage=self.stage, **kw))

    def context(self): return dict(stage=self.stage, info=self.info, events=self.events[-6:])

    def proposal(self, obs, step, initial=None):
        self.obs = obs; self.step = step
        if self.initial is None and initial is not None: self.initial = {k: np.asarray(v, float) for k, v in initial.items()}
        if self.gen is None: self.gen = self.run(); p = next(self.gen)
        else:
            try: p = self.gen.send(obs)
            except StopIteration: p = None
        if p is None: self.stage = 'done'; return dict(skill='hold', arm='left', phase='done', steps=10)
        return p

    def pose(self, arm): return np.asarray(self.obs['state'][f'{arm}_ee_pose'], float)
    def opening(self, arm): return float(self.obs['state'][f'{arm}_ee_joint_state'][0])
    def tcp(self, arm): return S.tcp_position(self.pose(arm))

    def hold(self, n=10, phase='wait'):
        yield dict(skill='hold', arm='left', phase=phase, steps=int(max(1, min(25, n))))

    def grip(self, arm, value, steps=10, phase='grasp'):
        yield dict(skill='gripper', arm=arm, phase=phase, gripper=float(value), steps=int(steps))

    def move(self, arm, tcp, q, step=None, tol=0.006, ang=4., patience=6, phase='approach', gripper=None, rot_step=6.):
        """Drive the arm's TCP to `tcp` with orientation q. Returns True when reached, False when it stops short."""
        target = S.wrist_pose_for_tcp(np.asarray(tcp, float), q); best = None; stall = 0; last = None
        for _ in range(60):
            pose = self.pose(arm)
            if _reached(pose, target, tol, ang): return True
            dist = float(np.linalg.norm(pose[:3] - target[:3])) + 0.05 * S.angle_between(pose[3:], target[3:])
            if best is None or dist < best[0] - 0.003: best = (dist, 0)
            else: best = (best[0], best[1] + 1)
            if last is not None and np.linalg.norm(pose[:3] - last[:3]) < 0.0012 and S.angle_between(pose[3:], last[3:]) < math.radians(0.8): stall += 1
            else: stall = 0
            last = pose
            if best[1] >= patience or stall >= 3: return False
            yield _move(arm, pose, target, phase, gripper=gripper, step_size=step or C['fast'], rot_step=rot_step, steps=1)
        return False

    def path(self, arm, pts, q, step=None, phase='approach', tol_mid=0.015, **kw):
        ok = True
        for i, p in enumerate(pts):
            last = i == len(pts) - 1
            ok = yield from self.move(arm, p, q, step=step, tol=kw.get('tol', 0.006) if last else tol_mid, phase=phase,
                                      **{k: v for k, v in kw.items() if k != 'tol'})
        return ok

    def rotate_in_place(self, arm, q0, q1, deg_step=15., phase='carry'):
        """Turn the hand from q0 to q1 keeping the TCP fixed (waypoints every deg_step)."""
        from pg_agent.controller import slerp
        c = self.tcp(arm); ang = math.degrees(S.angle_between(q0, q1)); n = max(1, int(math.ceil(ang / deg_step)))
        ok = True
        for k in range(1, n + 1):
            qk = slerp(q0, q1, k / n)
            ok = yield from self.move(arm, c, qk, step=C['slow'] * 1.6, tol=0.008 if k < n else 0.006, ang=5., phase=phase, rot_step=5.)
        return ok

    def go_home(self, arm, phase='home'):
        t = self.initial[arm]; tc = S.tcp_position(t); c = self.tcp(arm); q = self.pose(arm)[3:]
        up = max(c[2], tc[2]) + 0.03
        yield from self.move(arm, [c[0], c[1], up], q, phase=phase, tol=0.02)
        yield from self.move(arm, [tc[0], tc[1], up], t[3:], phase=phase, tol=0.02)
        yield from self.move(arm, tc, t[3:], phase=phase, tol=0.01)

    def park(self, arm):
        """Out of the head camera's view of the work area and of the other arm's path: high over the arm's own side."""
        t = self.initial[arm]; tc = S.tcp_position(t); c = self.tcp(arm)
        if np.linalg.norm(c[:2] - tc[:2]) < 0.06: return
        q = self.pose(arm)[3:]
        yield from self.move(arm, [c[0], c[1], max(c[2], tc[2])], q, phase='retreat', tol=0.02)
        yield from self.move(arm, [tc[0], tc[1], max(c[2], tc[2])], t[3:], phase='retreat', tol=0.025, ang=8.)

    def look(self):
        return V.head(self.obs)

    def run(self):
        self.stage = 'wait'
        self.look_faces = None
        while self.step < C['wait_steps']:
            yield from self.hold(min(25, C['wait_steps'] - self.step))
        if C['look']:
            yield from self.look_at_row()
        row = disc = None
        for _ in range(6):
            P, cam, img = self.look(); row = V.find_row(P); disc = V.find_discard(P, row) if row else None
            if row is not None and disc is not None: break
            yield from self.hold(10)
        if row is None or disc is None:
            self.log(self.step, failed='row or discard not found', row=row is not None, disc=disc is not None); return
        self.row = row
        self.wall_look = self.measure_wall(P, row) if C['wall_look'] else None
        self.stage = 'match'
        gi, scores = self.decide(self.obs, row, disc)
        cs, w = self.cs, self.w; groups = self.info['groups']
        self.log(self.step, matched=gi, scores=[round(s, 3) for s in scores])
        try:
            import os
            from pathlib import Path
            from pg_agent.observations import save_observation
            save_observation(self.obs, Path(os.environ.get('PG_AGENT_RUN_DIR', '.')) / 'match_frames' / f'{id(self):x}_{self.step:04d}')
        except Exception: pass
        targets = [cs[i] for i in groups[gi]]
        self.stage = 'knock'
        yield from self.knock(targets, row, w)
        self.stage = 'fetch'
        ok = yield from self.fetch_wall_tile(row, w)
        if not ok: return
        self.stage = 'stand'
        yield from self.stand_tile(w)
        self.stage = 'done'

    LOOK = dict(left=([-0.18, -0.29, 0.97], 22.), right=([0.18, -0.29, 0.97], 22.))

    def look_at_row(self):
        arms = {}
        for _ in range(30):
            arms = {}
            for a in ('left', 'right'):
                tcp, th = self.LOOK[a]; q = S.grasp_quaternion(0., th); tgt = S.wrist_pose_for_tcp(np.array(tcp), q); pose = self.pose(a)
                arms[a] = dict(skill='hold', arm=a, phase='observe', steps=2) if _reached(pose, tgt, 0.008, 3.) else \
                    _move(a, pose, tgt, 'observe', step_size=0.008, rot_step=3.)
            if all(v['skill'] == 'hold' for v in arms.values()): break
            yield dict(skill='parallel', phase='observe', arms=arms)
        yield from self.hold(4, 'observe')
        P, cam, img = self.look(); row = V.find_row(P)
        if row is None: return
        cs, w = V.tile_centres(row, 0.046)
        faces, names = V.row_faces_best(self.obs, row, cs, w)
        self.look_faces = (row, cs, w, faces); self.info['look_cams'] = ''.join(n[4] for n in names)

    def decide(self, obs, row=None, disc=None):
        """Which complete group of three matches the discard."""
        P, cam, img = V.head(obs)
        if row is None: row = V.find_row(P)
        if disc is None: disc = V.find_discard(P, row)
        cs, w = V.tile_centres(row, 0.046); self.cs, self.w = cs, w
        hfaces = V.row_faces(img, cam, row, cs, w)
        groups = self.groups([V.feature(f) for f in hfaces])
        faces = hfaces
        if C['wrist_faces']:
            faces, names = V.row_faces_best(obs, row, cs, w); self.info['face_cams'] = ''.join(n[4] for n in names)
        lf = getattr(self, 'look_faces', None)
        sharp = None
        if lf is not None and len(lf[1]) == len(cs) and abs(lf[0]['x0'] - row['x0']) < 0.01 and abs(lf[0]['x1'] - row['x1']) < 0.01:
            faces = [lf[3][i] if self.info['look_cams'][i] != 'h' else faces[i] for i in range(len(cs))]
            sharp = [c != 'h' for c in self.info['look_cams']]
        dfaces, dname = V.discard_face_best(obs, disc)
        dfaces_hi, _ = V.discard_face_best(obs, disc, grid=(V.GU_HI, V.GV_HI))
        scores, sim, _ = V.match_group(faces, dfaces, groups, sharp=sharp, wd=C['dark_w'], dfaces_hi=dfaces_hi)
        gi = int(np.argmax(scores)); order = sorted(scores, reverse=True)
        self.info.update(row=dict(x0=round(row['x0'], 4), x1=round(row['x1'], 4), top=round(row['top'], 4), yfront=round(row['yfront'], 4),
                                  n=len(cs), w=round(w, 4)), disc=dict(cx=round(disc['cx'], 4), cy=round(disc['cy'], 4), top=round(disc['top'], 4)),
                         groups=groups, scores=[round(s, 3) for s in scores], group_face=gi,
                         margin=round(order[0] - order[1], 3) if len(order) > 1 else None, view=dname)
        slot = self.discard_slot(cs, disc)
        self.info['slot'] = slot
        if C['slot_rule'] and slot is not None and SLOT_GROUP[slot] < len(groups):
            gi = SLOT_GROUP[slot]
        self.info['group'] = gi
        return gi, scores

    def discard_slot(self, cs, disc):
        """Which of the opponent's four tile positions the discard fell from, as an index 0-3 from its left.

        The four positions sit on the row's own pitch, over row tiles 5-8 (measured live: `cs` are the row's tile
        centres), and a tile falls in y only - its x does not move. Returns None if the discard is not on that grid."""
        if len(cs) != 14: return None
        j = int(np.argmin([abs(disc['cx'] - c) for c in cs]))
        if abs(disc['cx'] - cs[j]) > 0.015 or not 5 <= j <= 8: return None
        return j - 5

    def groups(self, F):
        """Consecutive blocks of three identical tiles: the block offset (0, 1 or 2 from the left end) that maximises the
        within-block face similarity; only complete blocks are candidates (a pair at an end is never a kong)."""
        n = len(F); adj = [float(F[i] @ F[i + 1]) for i in range(n - 1)]; self.info['adj'] = [round(a, 2) for a in adj]
        best = None
        for off in range(3):
            blocks = [list(range(i, i + 3)) for i in range(off, n - 2, 3)]
            if not blocks: continue
            inside = [adj[i] for b in blocks for i in b[:-1]]
            score = float(np.median(inside)) + 0.1 * len(blocks)
            if best is None or score > best[0]: best = (score, off, blocks)
        self.info['group_offset'] = best[1]
        return best[2]

    def stroke(self, arm, x, row):
        psi = -C['push_yaw'] if arm == 'left' else C['push_yaw']
        q = S.grasp_quaternion(psi, C['push_pitch']); a = S.approach_axis(q)
        E = np.array([x, row['yfront'] + C['push_in'], row['top'] - C['push_down']]); Sx = E - C['push_len'] * a
        return q, Sx, E

    def knock(self, xs, row, w):
        xs = sorted(xs)
        for arm in ('left', 'right'):
            mine = [x for x in xs if (x < C['arm_split_x']) == (arm == 'left')]
            if not mine: continue
            for i, x in enumerate(mine):
                q, Sx, E = self.stroke(arm, x, row)
                c = self.tcp(arm)
                if i == 0:
                    hover = Sx + [0, 0, 0.05]
                    yield from self.path(arm, [[c[0], c[1], max(c[2], hover[2])], hover], q, phase='push', gripper=0.)
                yield from self.move(arm, Sx, q, phase='push', tol=0.008)
                yield from self.move(arm, E, q, step=C['slow'], phase='push', tol=0.005, patience=4)
                yield from self.move(arm, Sx, q, step=C['fast'], phase='push', tol=0.012)
            c = self.tcp(arm); q = self.pose(arm)[3:]
            yield from self.move(arm, [c[0], c[1] - 0.03, c[2] + 0.06], q, phase='retreat', tol=0.02, gripper=1.)
            if arm == 'left' and any(x >= C['arm_split_x'] for x in xs):
                yield from self.move(arm, [-0.30, -0.20, 0.93], self.pose(arm)[3:], phase='retreat', tol=0.03, ang=10.)
        if any(x >= C['arm_split_x'] for x in xs):
            c = self.tcp('right')
            yield from self.move('right', [max(c[0], 0.15), -0.21, 0.96], self.pose('right')[3:], phase='retreat', tol=0.03, ang=10.)
        P, _, _ = self.look()
        st = {round(x, 3): self.column_top(P, x, row, w) for x in xs}
        self.info['knocked'] = st; self.log(self.step, knocked=st)

    def column_top(self, P, x, row, w):
        Q = P.reshape(-1, 3); Q = Q[np.isfinite(Q).all(1)]
        m = (np.abs(Q[:, 0] - x) < 0.3 * w) & (Q[:, 1] > row['yfront'] - 0.005) & (Q[:, 1] < row['yback'] + 0.003) & (Q[:, 2] > V.TABLE_Z)
        return round(float(np.percentile(Q[m, 2], 95)), 4) if m.sum() > 10 else None

    def fallen(self, x, row, w):
        P, _, _ = self.look(); t = self.column_top(P, x, row, w)
        return t is not None and t < V.TABLE_Z + 0.6 * row['height']

    QL_WALL = [0.647, -0.282, 0.289, 0.647]
    QL_MID = [[0.786, -0.212, 0.196, 0.547], [0.931, -0.11, 0.084, 0.338]]
    QL_HAND = [1., 0., 0., 0.]
    QR_TAKE = [0., -0.5, -0.707, 0.5]
    QR_MID = [[-0.134, -0.583, -0.56, 0.573], [-0.154, -0.515, -0.205, 0.818]]
    QR_PLACE = [0., -0.351, 0., 0.936]
    P_HAND = np.array([-0.007, -0.17, 0.93]); P_TAKE = np.array([0.007, -0.18, 0.934])
    PLACE_DX, PLACE_Z = 0.036, 0.815

    def measure_wall(self, P, row):
        """The front wall stack (its top tile is the one to fetch) and the lying-tile thickness from one head cloud, or None."""
        wall, allw = V.find_wall_top(P, row)
        if wall is None: return None
        ext = wall['y1'] - wall['y0']
        cy = wall['y0'] + 0.25 * ext if ext > 0.065 else wall['cy']
        disc = V.find_discard(P, row); thick = (disc['top'] - V.TABLE_Z) if disc else 0.0335
        return dict(cx=wall['cx'], cy=cy, top=wall['top'], ext_y=ext, thick=thick)

    def fetch_wall_tile(self, row, w):
        wm, src = getattr(self, 'wall_look', None), 'look'
        if wm is None:
            P, cam, img = self.look(); wm, src = self.measure_wall(P, row), 'fetch'
        if wm is None:
            self.log(self.step, failed='wall not found'); return False
        self.info['wall'] = dict({k: round(v, 4) for k, v in wm.items()}, src=src)
        arm = 'left'; q = np.array(self.QL_WALL)
        g = np.array([wm['cx'] + C['wall_dx'], wm['cy'] + C['wall_dy'], wm['top'] - 0.5 * wm['thick'] + C['wall_dz']])
        pre = g + [0, -0.028, 0.032]
        c = self.tcp(arm)
        yield from self.path(arm, [[c[0], c[1], max(c[2], pre[2] + 0.03)], pre + [0, 0, 0.03], pre], q, tol_mid=0.02, gripper=1.)
        yield from self.move(arm, g, q, step=C['slow'], tol=0.004)
        yield from self.grip(arm, 0., 8)
        yield from self.hold(2, 'grasp')
        op = self.opening(arm); self.info['wall_grip'] = round(op, 3)
        if op < 0.05:
            self.log(self.step, failed='wall grip empty', opening=op)
            yield from self.grip(arm, 1., 8, 'release'); yield from self.park(arm); return False
        yield from self.move(arm, g + [0, -0.028, 0.033], q, step=C['slow'], phase='lift', tol=0.008)
        mids = [np.array([-0.307, -0.039, 0.871]), np.array([-0.17, -0.048, 0.905])]
        for m, qm in zip(mids, self.QL_MID):
            yield from self.move(arm, m, np.array(qm), step=0.010, tol=0.02, ang=8., phase='carry')
        yield from self.move(arm, self.P_HAND + [-0.04, 0, 0], np.array(self.QL_HAND), step=0.010, tol=0.012, phase='carry')
        yield from self.move(arm, self.P_HAND, np.array(self.QL_HAND), step=0.006, tol=0.006, phase='carry')
        self.info['handover_left'] = self.tcp(arm).round(3).tolist(); self.info['wall_grip_carry'] = round(self.opening(arm), 3)
        if self.opening(arm) < 0.05:
            self.log(self.step, failed='wall tile dropped in carry'); return False
        return True

    def stand_tile(self, w):
        arm = 'right'; q = np.array(self.QR_TAKE)
        c = self.tcp(arm)
        yield from self.move(arm, [c[0], c[1], max(c[2], 0.955)], self.pose(arm)[3:], tol=0.02, phase='approach')
        yield from self.move(arm, [0.098, -0.191, 0.962], np.array([0.185, -0.494, -0.568, 0.632]), tol=0.02, ang=8., phase='approach')
        yield from self.move(arm, [0.028, -0.208, 0.954], q, step=0.008, tol=0.008, phase='approach')
        yield from self.move(arm, self.P_TAKE, q, step=0.004, tol=0.004, phase='approach')
        yield from self.grip(arm, 0., 10)
        yield from self.hold(2, 'grasp')
        self.info['take_grip'] = round(self.opening(arm), 3)
        yield from self.grip('left', 1., 8, 'release')
        yield from self.hold(2, 'release')
        cl = self.tcp('left')
        yield from self.move('left', cl + [-0.05, 0, 0], self.pose('left')[3:], step=0.006, tol=0.01, phase='retreat')
        if self.opening(arm) < 0.05:
            self.log(self.step, failed='hand-over: right hand empty', opening=self.opening(arm)); return
        P, _, _ = self.look(); row = V.find_row(P) or self.row
        if abs(row['x1'] - self.row['x1']) > 0.02: row = self.row
        xt = row['x1'] + self.PLACE_DX + C['slot_dx']; yt = row['y'] + C['slot_dy']
        self.info['target'] = [round(xt, 4), round(yt, 4)]
        c = self.tcp(arm)
        yield from self.move(arm, [0.032, -0.215, 0.959], q, step=0.006, tol=0.01, phase='carry')
        for m, qm in zip([[0.106, -0.159, 0.911], [0.246, -0.151, 0.901]], self.QR_MID):
            yield from self.move(arm, m, np.array(qm), step=0.010, tol=0.02, ang=8., phase='carry')
        qp = np.array(self.QR_PLACE)
        yield from self.move(arm, [xt, yt, 0.944], qp, step=0.008, tol=0.008, phase='carry')
        yield from self.hold(3, 'carry')
        P, _, _ = self.look(); tcp = self.tcp(arm)
        lw = V.held_bottom(V.cams_points(self.obs, ('cam_left_wrist',)), tcp, row['top'] + 0.01)
        hb = V.held_bottom(P, tcp, row['top'] + 0.01, floor=None if lw is None else lw['bottom'])
        self.info['held_lw'] = None if lw is None else round(lw['bottom'], 4)
        dx, dz = 0., tcp[2] - self.PLACE_Z
        if hb is not None and hb['x1'] - hb['x0'] < 0.07 and tcp[2] - 0.12 < hb['bottom'] < tcp[2] - 0.02:
            dx = (row['x1'] + C['place_gap']) - hb['x0']
            dx = float(np.clip(dx, -0.015, 0.02))
            dz = hb['bottom'] - (V.TABLE_Z + C['place_clear'])
        self.info['held'] = None if hb is None else {k: round(v, 4) for k, v in hb.items()}
        self.info['place_dx_dz'] = [round(dx, 4), round(dz, 4)]
        xt2 = tcp[0] + dx; zf = tcp[2] - dz
        yield from self.move(arm, [xt2, yt, tcp[2]], qp, step=0.004, tol=0.004, phase='place')
        yield from self.move(arm, [xt2, yt, zf + 0.012], qp, step=C['drop_step'], tol=0.006, phase='place')
        yield from self.move(arm, [xt2, yt, zf], qp, step=0.003, tol=0.003, patience=3, phase='place')
        yield from self.hold(2, 'place')
        yield from self.grip(arm, 1., 10, 'release')
        yield from self.hold(3, 'release')
        self.info['released_at'] = self.tcp(arm).round(3).tolist()
        c = self.tcp(arm)
        yield from self.move(arm, c + [0.01, 0, 0.05], qp, step=0.006, tol=0.015, phase='retreat')
        for _ in range(40):
            yield from self.hold(10, 'done')


def build(task, cfg, perception):
    if task != 'make_kong':
        raise NotImplementedError(f"line 'kong' owns make_kong only, not {task!r}")
    return Kong(cfg, perception)
