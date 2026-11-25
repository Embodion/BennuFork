import math
import numpy as np
from pg_agent import robot as S
from . import motion as M
from .base import Base
from .common import DOWN, side, other

HANDOVER = np.array([0.0, -0.150])
PITCH = 0.003
NUT_H = 0.019


def q_down(yaw_deg):
    """Hand pointing straight down, fingers closing along the world direction at yaw_deg."""
    y = math.radians(yaw_deg); return M.frame(DOWN, [math.cos(y), math.sin(y), 0.])


class Spin(M.Op):
    """Turn one hand about the vertical through its fingertip centre from yaw a to yaw b (deg, signed path, not wrapped)
    while the fingertip centre goes from z0 to z1, at `deg` per env step, gripper held at `grip`. Emitted as explicit
    per-step wrist poses (policy 'spin' proposals, <= 25 steps per decision)."""
    def __init__(self, arm, xy, z0, z1, a, b, deg=10., grip=0., phase='place', name='spin', settle=2):
        self.args = (np.asarray(xy, float), z0, z1, a, b, deg); self.poses = None
        self.arm = arm; self.grip = float(grip); self.phase = phase; self.name = name; self.settle = settle

    def _build(self, obs):
        """Path from the MEASURED hand (fingertip xyz and closing yaw, unwrapped next to `a`) to the requested end: a hand
        that stalled short of the planned start (stuck descend) no longer makes the whole chunk unexecutable."""
        xy, z0, z1, a, b, deg = self.args
        pose = np.asarray(obs['state'][f'{self.arm}_ee_pose'], float); tcp = S.tcp_position(pose)
        a0 = a + wrap(closing_yaw(pose[3:]) - a)
        p0 = np.r_[tcp[:2], tcp[2]]; p1 = np.r_[xy, z1]
        n = max(1, int(math.ceil(max(abs(b - a0) / deg, float(np.linalg.norm(p1 - p0)) / 0.004))))
        self.poses = [M.wrist(p0 + (p1 - p0) * k / n, q_down(a0 + (b - a0) * k / n)) for k in range(1, n + 1)]

    chunk = 11

    def step(self, obs):
        if self.poses is None: self._build(obs)
        if self.poses:
            chunk, self.poses = self.poses[:self.chunk], self.poses[self.chunk:]
            if not self.poses: chunk = chunk + [chunk[-1]] * self.settle
            return dict(skill="spin", arm=self.arm, phase=self.phase, gripper=self.grip, poses=[p.tolist() for p in chunk])
        self.done = True; return None


class AHold(M.Op):
    """Hold one arm for n steps."""
    def __init__(self, arm, steps=2, phase='wait'): self.arm = arm; self.left = steps; self.phase = phase

    def step(self, obs):
        if self.left <= 0: self.done = True; return None
        n = min(25, self.left); self.left -= n
        return dict(skill='hold', arm=self.arm, phase=self.phase, steps=n)


class Wait(M.Op):
    """Hold `arm` until cond(obs) is true (checked every decision) or `limit` decisions pass (then ok=False)."""
    def __init__(self, arm, cond, limit=400, name='wait'): self.arm = arm; self.cond = cond; self.limit = limit; self.name = name; self.n = 0

    def step(self, obs):
        if self.cond(obs): self.done = True; return None
        self.n += 1
        if self.n > self.limit: self.done = True; self.ok = False; self.reason = 'timeout'; return None
        return dict(skill='hold', arm=self.arm, phase='wait', steps=3)


def closing_yaw(q): return S.yaw_of_axis(q, [0., 1., 0.])


def wrap(d): return (d + 180.) % 360. - 180.


def snap(yaw, phase, period=60.):
    """The yaw congruent to `phase` (mod period) nearest `yaw`."""
    return phase + period * round((yaw - phase) / period)


class ScrewBase(Base):
    P = dict(grip_dz=0.002,
             twist=280.,
             j6_start=-2.45,
             back_dz=0.004,
             spin_deg=10.,
             close_steps=10, open_steps=8,
             max_strokes=8, depth_goal=0.0115, place_clear=0.003, home_by=1780,
             seat_depth=0.0026,
             first_gain=0.5,
             n_strokes=4,
             empty_open=0.12,
             dual=1,
             repick=2,
             double_pinch=1,
             wrist_look=1)

    def p(self, k):
        v = self.cfg.get(k)
        return type(self.P[k])(v) if v is not None else self.P[k]

    def locate(self, obs):
        """-> dict(nuts=[dict(xy, top, phase)], bolts=[dict(xy, top)]) with nuts[i] belonging to bolts[i]."""
        raise NotImplementedError

    def nut_now(self, obs, i):
        raise NotImplementedError

    def depth_done(self, obs, i):
        return None

    def recover(self, obs, arm, i):
        """Nut i is not on its bolt during screwing: ops to find it again and redo pick / onto / screw, or None."""
        return None

    def nut_lost(self, obs, arm, i):
        """Called when a close found nothing in the hand; returns ops (obsd: re-find and re-pick) or None."""
        return None

    def seated(self, i, arm, obs):
        bolt = self.scene['bolts'][i]
        self.est = getattr(self, 'est', {})
        self.est[i] = dict(xy=np.asarray(bolt['xy'], float), top=float(bolt['top']) + self.nut_h.get(i, NUT_H) - self.p('seat_depth'),
                           phase=closing_yaw(self.pose(obs, arm)[3:]) % 60., on_bolt=True)

    def plan(self, obs, step):
        sc = self.locate(obs); self.scene = sc
        n = len(sc['nuts']); self.spot = {}; self.ready = {}; self.locks = {}
        self.log(step, scene={k: [{kk: (np.round(vv, 4).tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in d.items()} for d in v]
                              for k, v in sc.items()})
        if not self.p('dual'):
            order = sorted(range(n), key=lambda i: (side(sc['nuts'][i]['xy'][0]) != side(sc['bolts'][i]['xy'][0]), i))
            for i in order: self.script.push(M.Call(self._pair(i), name=f'pair{i}'))
            self.script.push(self.set_stage('home'), self.fast_home(rise=0.04))
            return
        self.scripts = {a: M.Script(self.log) for a in ('left', 'right')}
        jobs = {a: dict(deliver=[], local=[], remote=[]) for a in ('left', 'right')}
        for i in range(n):
            a = side(sc['nuts'][i]['xy'][0]); b = side(sc['bolts'][i]['xy'][0])
            if a == b: jobs[b]['local'].append(i)
            else: jobs[a]['deliver'].append(i); jobs[b]['remote'].append(i)
        Ld, Rd = list(jobs['left']['deliver']), list(jobs['right']['deliver'])
        first, second = (Ld, Rd) if len(Ld) >= len(Rd) else (Rd, Ld)
        H = []
        while first or second:
            if first: H.append(first.pop(0))
            if second: H.append(second.pop(0))
        self.H = H; self.took = {}
        for arm in ('left', 'right'):
            j = jobs[arm]
            j['local'].sort(key=lambda i: -abs(sc['bolts'][i]['xy'][0]))
            items = [('deliver', i) if i in j['deliver'] else ('remote', i) for i in H if i in j['deliver'] or i in j['remote']]
            k = 0
            while k < len(items) and items[k][0] == 'deliver': k += 1
            items = items[:k] + [('local', i) for i in j['local']] + items[k:]
            out = []; later = []
            for idx, (kind, i) in enumerate(items):
                out.append((kind, i))
                if kind == 'remote':
                    if any(kk == 'deliver' for kk, _ in items[idx + 1:]): later.append(('screw', i)); out[-1] = ('receive', i)
            items = []
            for kind, i in out:
                items.append((kind, i))
            if later:
                last = max(n for n, (kind, _) in enumerate(items) if kind == 'deliver')
                items = items[:last + 1] + later + items[last + 1:]
            for kind, i in items:
                fn = dict(deliver=self._deliver, local=self._local, remote=self._remote,
                          receive=lambda a_, i_: self._remote(a_, i_, screw=False),
                          screw=lambda a_, i_: (lambda o: [M.Call(self.strokes(a_, i_, 0), name='screw')]))[kind]
                self.scripts[arm].push(M.Call(fn(arm, i), name=f'{kind}{i}'))
            self.scripts[arm].push(M.Call(self._park(arm), name='park'))
            j['order'] = [f'{kind}{i}' for kind, i in items]
        jobs['H'] = H
        self.log(step, jobs=jobs)
        self.script.push(self.set_stage('home'), self.fast_home(rise=0.04))

    def proposal(self, obs, step, initial=None):
        if not self.p('dual') or (self.started and not hasattr(self, 'scripts')):
            return super().proposal(obs, step, initial)
        if initial and self.initial is None: self.initial = {k: np.asarray(v, float) for k, v in initial.items()}
        self.step_now = step
        if not self.started:
            self.started = True
            try: self.plan(obs, step)
            except Exception as exc:
                import traceback
                self.log(step, plan_error=f'{type(exc).__name__}: {exc}', tb=traceback.format_exc()[-800:])
                self.script.push(self.home_op())
            if not hasattr(self, 'scripts'): return super().proposal(obs, step, initial)
        ps = {a: (self.scripts[a].step(obs, step) if self.scripts[a].ops or self.scripts[a].cur else None) for a in ('left', 'right')}
        for a, pr in ps.items():
            if pr is not None and pr.get('arm') != a and pr.get('skill') != 'parallel': ps[a] = dict(skill='hold', arm=a, phase='wait', steps=1)
        if all(pr is None for pr in ps.values()):
            p = self.script.step(obs, step)
            if p is None:
                if not self.finished: self.finished = True; self.log(step, done=True)
                return dict(skill='hold', arm='left', phase='done', steps=25)
            return p
        for a in ps:
            if ps[a] is None: ps[a] = dict(skill='hold', arm=a, phase='wait', steps=1)
        if all(pr['skill'] == 'hold' for pr in ps.values()):
            n = max(pr.get('steps', 1) for pr in ps.values()); return dict(skill='hold', arm='left', phase='wait', steps=n)
        return dict(skill='parallel', phase=ps['left'].get('phase', 'approach') if ps['left']['skill'] != 'hold' else ps['right'].get('phase', 'approach'),
                    arms=ps)

    def acquire(self, arm, name='centre'):
        def cond(obs):
            if self.locks.get(name) in (None, arm): self.locks[name] = arm; return True
            return False
        return Wait(arm, cond, name=f'acquire-{name}')

    def release(self, arm, name='centre'):
        def f(obs):
            if self.locks.get(name) == arm: self.locks[name] = None
            return None
        return M.Call(f, name=f'release-{name}')

    def free_spot(self, i, arm=None):
        taken = [np.asarray(v, float) for k, v in self.spot.items() if k != i and not self.picked_up(k)]
        objs = [np.asarray(n['xy'], float) for k, n in enumerate(self.scene['nuts']) if k != i and k not in self.spot] + \
               [np.asarray(b['xy'], float) for b in self.scene['bolts']]
        cands = [HANDOVER]
        for c in cands:
            if all(np.linalg.norm(c - t) > 0.06 for t in taken) and all(np.linalg.norm(c - o) > 0.06 for o in objs): return c
        return None

    def picked_up(self, k): return getattr(self, 'took', {}).get(k, False)

    def my_turn(self, i):
        """Hand-over i may start: every earlier hand-over in H has been picked up by its receiver (so the spot is empty)."""
        k = self.H.index(i)
        return all(self.took.get(h, False) for h in self.H[:k])

    def _deliver(self, arm, i):
        def f(obs):
            self.log(self.step_now, deliver=i, arm=arm)

            def go(o):
                nut = self.nut_now(o, i); near = abs(float(nut['xy'][0])) < 0.15
                self.cur_pair = i
                ops = [self.acquire(arm)] if near else []
                ops += self.pick(arm, nut, i)
                if not near: ops.append(self.acquire(arm))
                spot = np.array(HANDOVER); self.spot[i] = spot
                ops += self.put_down(arm, spot, nut, i) + [M.Call(lambda o2: self.ready.__setitem__(i, True), name='ready'), self.release(arm)]
                return ops
            return [Wait(arm, lambda o: self.my_turn(i), limit=700, name=f'turn{i}'), M.Call(go, name='deliver-go')]
        return f

    def _local(self, arm, i):
        def f(obs):
            if self.step_now > self.p('home_by'): return None
            nut = self.nut_now(obs, i); near = abs(float(nut['xy'][0])) < 0.15
            self.log(self.step_now, local=i, arm=arm, nut=np.round(nut['xy'], 4))
            ops = [self.acquire(arm)] if near else []
            ops += self.pick(arm, nut, i)
            if near: ops.append(self.release(arm))
            ops += [M.Call(lambda o: self.onto_bolt(arm, i), name='onto'), M.Call(self.strokes(arm, i, 0), name='screw')]
            return ops
        return f

    def _remote(self, arm, i, screw=True):
        def f(obs):
            if self.step_now > self.p('home_by'): return None
            self.log(self.step_now, remote=i, arm=arm)

            def go_pick(o):
                self.took = getattr(self, 'took', {})
                ops = self.pick(arm, self.nut_now(o, i), i)
                return ops + [M.Call(lambda o2: self.took.__setitem__(i, True), name='took')]
            return [Wait(arm, lambda o: self.ready.get(i, False), limit=600, name=f'wait-nut{i}'), self.acquire(arm),
                    M.Call(go_pick, name='pick-remote'), M.Call(lambda o: self.onto_bolt(arm, i), name='onto'),
                    self.release(arm)] + ([M.Call(self.strokes(arm, i, 0), name='screw')] if screw else
                                          [M.Call(self._park(arm), name='clear-after-seat')])
        return f

    def _park(self, arm):
        """Done: lift clear and wait (the final both-arms home runs when both queues are empty)."""
        def f(obs):
            return [self.go(arm, self.tcp(obs, arm) + [0, 0, 0.03], self.pose(obs, arm)[3:], grip=1., name='park', patience=2, phase='retreat')]
        return f

    def grip_hand(self, arm, phase, x=None):
        """Downward hand whose closing yaw is congruent to the nut's flat phase (mod 60) and nearest the arm's natural yaw
        (left ~150, right ~-120 in the demos)."""
        return q_down(snap(self.ref_yaw(arm, x), phase))

    @staticmethod
    def ref_yaw(arm, x=None):
        """Natural closing yaw of a downward hand at table x (official demos: left 120 at x -0.33, 150 near the centre;
        right -120 on its side, -150 near the centre)."""
        if x is None: return 150. if arm == 'left' else -120.
        f = float(np.clip(abs(float(x)) / 0.3, 0., 1.)) if (x < 0) == (arm == 'left') else 0.
        return (150. - 30. * f) if arm == 'left' else (-150. + 30. * f)

    def pick(self, arm, nut, i=None):
        q = self.grip_hand(arm, nut['phase'], float(nut['xy'][0]))
        xy = np.asarray(nut['xy'], float); top = float(nut['top'])
        self.carry_dz = self.p('grip_dz')
        self.nut_h = getattr(self, 'nut_h', {})
        if i is not None and nut.get('h') is not None: self.nut_h[i] = float(nut['h'])

        def check(obs):
            g = self.opening(obs, arm); self.log(self.step_now, picked=i, arm=arm, opening=round(g, 3))
            if g < self.p('empty_open'):
                ops = self.nut_lost(obs, arm, i)
                if ops is not None: return ops
            return None
        def rest(obs, xy=xy, top=top, q=q):
            n2 = self.refine_nut(obs, arm, dict(nut, xy=xy, top=top), i)
            if n2 is not None:
                xy = np.asarray(n2['xy'], float); top = float(n2.get('top', top))
                q = self.grip_hand(arm, n2.get('phase', nut['phase']), float(xy[0]))
            self._q_after_pinch = q; rp = self.repinch(arm, xy, top, q); ql = self._q_after_pinch
            return [self.go(arm, np.r_[xy, top + self.p('grip_dz')], q, grip=1., step=0.006, tol=0.004, name='descend', patience=3),
                    M.Grip(arm, 0., steps=10, phase='grasp'), AHold(arm, 2)] + rp + [
                    self.go(arm, np.r_[xy, top + 0.08], ql, grip=0., step=0.010, name='lift', patience=4, phase='lift'),
                    M.Call(check, name='check-pick')]
        return [self.go(arm, np.r_[xy, top + 0.07], q, grip=1., name='pre-pick', patience=5), M.Call(rest, name='close-look')]

    def refine_nut(self, obs, arm, nut, i):
        """Better nut estimate from close up (obsd: wrist camera); None = keep."""
        return None

    def repinch(self, arm, xy, top, q):
        if not self.p('double_pinch'): return []
        y0 = closing_yaw(q); ref = self.ref_yaw(arm, xy[0])
        y1 = y0 + 60. if abs(wrap(y0 + 60. - ref)) <= abs(wrap(y0 - 60. - ref)) else y0 - 60.
        z = top + self.p('grip_dz'); q1 = q_down(y1)
        self._q_after_pinch = q1
        return [M.Grip(arm, 1., steps=6, phase='release'),
                Spin(arm, xy, z, z, y0, y1, deg=10., grip=1., phase='grasp', name='repinch-turn'),
                M.Grip(arm, 0., steps=10, phase='grasp'), AHold(arm, 2)]

    def put_down(self, arm, xy, nut, i=None):
        if i is not None: self.spot[i] = np.asarray(xy, float)
        def f(obs):
            q = self.pose(obs, arm)[3:]
            z = S.TABLE_Z + self.nut_h.get(i if i is not None else self.cur_pair, NUT_H) + self.carry_dz + 0.004
            return [self.go(arm, np.r_[xy, z + 0.05], q, grip=0., name='to-handover', patience=5, phase='carry'),
                    self.go(arm, np.r_[xy, z], q, grip=0., step=0.005, tol=0.004, name='lower', patience=3, phase='place'),
                    M.Grip(arm, 1., steps=8, phase='release'), AHold(arm, 3),
                    self.go(arm, np.r_[xy, z + 0.06], q, grip=1., name='clear', patience=3, phase='retreat'),
                    self.go(arm, np.r_[xy[0] + (-0.15 if arm == 'left' else 0.15), xy[1] - 0.05, z + 0.10], q, grip=1., name='away', patience=3, phase='retreat')]
        return [M.Call(f, name='put_down')]

    def onto_bolt(self, arm, i):
        bolt = self.scene['bolts'][i]; xy = np.asarray(bolt['xy'], float); top = float(bolt['top'])
        def f(obs):
            q = self.pose(obs, arm)[3:]
            z = top + self.nut_h.get(i, NUT_H) + self.carry_dz + self.p('place_clear')
            return [self.go(arm, np.r_[xy, z + 0.04], q, grip=0., name='over-bolt', patience=5, phase='carry'),
                    self.go(arm, np.r_[xy, z], q, grip=0., step=0.004, tol=0.003, name='align', patience=3, phase='place'),
                    self.go(arm, np.r_[xy, z - 0.008], q, grip=0., step=0.002, tol=0.002, name='seat', patience=2, phase='place'),
                    M.Grip(arm, 1., steps=8, phase='release'), AHold(arm, 3),
                    M.Call(lambda o: self.seated(i, arm, o), name='seated')]
        return [M.Call(f, name='onto')]

    def strokes(self, arm, i, k):
        """One ratchet stroke: (open) turn to the start yaw, come down on the nut, grip, turn clockwise, open; repeat."""
        def f(obs):
            done = self.depth_done(obs, i)
            nut = self.nut_now(obs, i); bolt = self.scene['bolts'][i]
            self.log(self.step_now, stroke=k, depth_done=done, nut_top=round(float(nut['top']), 4))
            limit = self.p('max_strokes') if done is not None else self.p('n_strokes')
            if done or k >= limit or self.step_now > self.p('home_by'):
                pose = self.pose(obs, arm); tcp = self.tcp(obs, arm)
                return [self.go(arm, tcp + [0, 0, 0.06], pose[3:], grip=1., name='leave', patience=3, phase='retreat')]
            pose = self.pose(obs, arm); j6 = float(obs['state'][f'{arm}_arm_joint_state'][5])
            yaw_now = closing_yaw(pose[3:])
            want = yaw_now + math.degrees(j6 - self.p('j6_start'))
            y0 = snap(want, nut['phase'])
            xy = np.asarray(bolt['xy'], float); top = float(nut['top']); dz = self.p('grip_dz')
            T = self.p('twist'); drop = PITCH * T / 360.
            q0 = q_down(y0)
            zb = top + dz + self.p('back_dz'); sp = self.p('spin_deg')
            ops = [M.Grip(arm, 1., steps=1, phase='release'),
                   Spin(arm, xy, float(self.tcp(obs, arm)[2]), zb, yaw_now, y0, deg=sp, grip=1., phase='approach', name=f's{k}-back'),
                   self.go(arm, np.r_[xy, top + dz], q0, grip=1., step=0.004, tol=0.003, name=f's{k}-down', patience=2),
                   M.Grip(arm, 0., steps=self.p('close_steps'), phase='grasp'), AHold(arm, 1),
                   ]
            gain = self.p('first_gain') if k == 0 else 1.

            def book(o, y_end=y0 - T, d=drop * gain):
                g = self.opening(o, arm)
                if g < self.p('empty_open'):
                    self.log(self.step_now, stroke_empty=k, opening=round(g, 3))
                    rec = self.recover(o, arm, i)
                    if rec is not None: return [M.Grip(arm, 1., steps=8, phase='release'), AHold(arm, 1)] + rec
                if i in getattr(self, 'est', {}): self.est[i]['top'] -= d; self.est[i]['phase'] = y_end % 60.
                return [Spin(arm, xy, top + dz, top + dz - drop, y0, y0 - T, deg=sp, grip=0., phase='place', name=f's{k}-twist'),
                        M.Grip(arm, 1., steps=self.p('open_steps'), phase='release'), AHold(arm, 1),
                        M.Call(self.strokes(arm, i, k + 1), name=f'stroke{k + 1}')]
            ops.append(M.Call(book, name='book'))
            return ops
        return f
