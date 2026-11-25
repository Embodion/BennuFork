"""Shared sequencing for the stack line (obsd): perceive -> move jobs (pick, place, optional hand-over relay) -> home."""
import math
import numpy as np
from pg_agent import skills as K, robot as S
from pg_agent.perception import fuse

REACH_OK = 0.53


def reach(arm, xyz, thetas=(90., 75., 60., 45.)):
    """Smallest wrist reach over top-down-ish hand pitches for a TCP at xyz (psi 0)."""
    return min(S.wrist_reach(arm, S.wrist_from_tcp(np.asarray(xyz, float), S.grasp_quaternion(0., th))) for th in thetas)


def other(arm): return 'right' if arm == 'left' else 'left'


class FastPick(K.Pick):
    """Pick whose transit rises only to `clear_z` (TCP height that clears what is on the way) instead of the generic
    0.985 + 14.5 cm: the generic rise + descent cost ~60 of the ~300 steps of a doll move."""
    clear_z = None

    def transit_to(self, pose, goal, extra_clear=0.):
        if self.clear_z is None: return super().transit_to(pose, goal, extra_clear)
        tcp_now = S.tcp_position(pose); q_now = pose[3:]
        z = max(float(self.clear_z), float(S.tcp_position(goal)[2]) + 0.02, float(tcp_now[2]))
        up = S.wrist_pose_for_tcp([tcp_now[0], tcp_now[1], z], q_now)
        over = S.wrist_pose_for_tcp([*S.tcp_position(goal)[:2], z], goal[3:])
        return [up, over, goal]


class FlatPick(FastPick):
    """Top-down pinch of a flat object (1-2 cm tall: digits, stacking pieces) - the generic band search needs 8 mm under
    and 5 mm over the pads and finds nothing on a 1.5 cm piece. Official demos: pitch ~89 deg, fingertip 13 mm above the
    table, jaws across the piece. Jaws close across the footprint's SHORT axis (fallback: the long one if it fits)."""
    tip_above = 0.011

    def plan(self):
        from pg_agent.perception import footprint
        pts = self.points
        top_z = float(np.percentile(pts[:, 2], 95)); face = pts[pts[:, 2] > top_z - 0.003]
        if len(face) >= 12: pts = face
        xy = pts[:, :2]; fp = footprint(xy)
        if fp['yaw_deg'] is None: return 'too few points'
        c = np.asarray(fp['footprint_center'], float); hl = fp['half_lengths']; yaw = float(fp['yaw_deg'])
        top = float(np.percentile(pts[:, 2], 95))
        z = max(S.TABLE_Z + self.tip_above, min(top - 0.004, S.TABLE_Z + self.tip_above))
        best = None
        for across, width in ((yaw + 90., 2 * hl[1]), (yaw, 2 * hl[0])):
            if width > S.GRIPPER_OPEN - 0.012: continue
            psi = (across + 90.) % 180. - 90.
            for th in (90., 80., 70., 60.):
                q = S.grasp_quaternion(psi, th); tcp = np.array([c[0], c[1], z])
                r = max(S.wrist_reach(self.arm, S.wrist_from_tcp(tcp, q)), S.wrist_reach(self.arm, S.wrist_from_tcp(tcp + [0, 0, 0.10], q)))
                if self.place is not None: r = max(r, S.wrist_reach(self.arm, S.wrist_from_tcp(self.place['tcp'], q)))
                if r <= K.P['reach_limit']:
                    if best is None: best = (psi, th, tcp, width, r)
                    break
            if best is not None: break
        if best is None: return f'flat: no reachable top-down pinch (width {2 * hl[1]:.3f}/{2 * hl[0]:.3f})'
        psi, th, tcp, width, r = best
        self.g = dict(psi=psi, theta=th, reason=f'flat pinch psi {psi:.0f} theta {th:.0f} width {width:.3f} reach {r:.2f}')
        self.q = S.grasp_quaternion(psi, th); self.tcp = tcp
        self.pre = self.tcp + np.array([0, 0, 0.045]); return None

    def _bottom(self): return S.TABLE_Z if self.start_on_table else float(self.points[:, 2].min())

    def _footprint_centre(self):
        """Centre of the piece from its TOP FACE only, not the whole cloud."""
        pts = self.points
        top = float(np.percentile(pts[:, 2], 95))
        face = pts[pts[:, 2] > top - 0.003]
        if len(face) < 12: face = pts
        xy = face[:, :2]
        return 0.5 * (xy.min(0) + xy.max(0))


class ArmAside(K.Skill):
    """NOT USED - kept as a measured dead end. The idea was to replace the relay's full ArmHome with a short lift+pullback
    (the ArmHome costs 406 steps over 5 digit episodes, ~81/episode). It does save steps (clear 406 -> 238) but DOUBLES
    'object not seen at the relay point' (1 -> 2 in a21 vs a20) and digits fell 16.0 -> 9.0: a lift of 12 cm plus 10 cm
    back is not enough to clear the head camera's line to the relay point, and each miss costs a whole digit, which is
    worth far more than the steps saved. The receiving arm needs the real view, so the first arm must actually leave."""
    name = 'arm_aside'

    def __init__(self, arm, initial):
        super().__init__(arm); self.initial = initial

    def step(self, obs):
        self.calls += 1; pose = self.pose(obs)
        if self.calls > 12: return self.finish(True)
        if not self.way:
            self.way = [np.r_[pose[0], pose[1] + 0.10, pose[2] + 0.12, pose[3:]]]
        r = self.follow(obs, 'home', gripper=1., tol=0.03)
        if r in ('done', 'stuck'): return self.finish(True)
        return r


class ArmHome(K.Skill):
    """One arm back to its start pose (up, over, down), the other arm holds."""
    name = 'arm_home'

    def __init__(self, arm, initial):
        super().__init__(arm); self.initial = initial

    def step(self, obs):
        self.calls += 1; pose = self.pose(obs)
        if self.initial is None or self.calls > 40: return self.finish(True)
        t = np.asarray(self.initial[self.arm], float)
        if not self.way:
            if np.linalg.norm(pose[:3] - t[:3]) < 0.03: return self.finish(True)
            if self.calls > 1: return self.finish(True)
            zt = max(pose[2] + 0.02, t[2] + 0.05)
            self.way = [np.r_[pose[:2], zt, pose[3:]], np.r_[t[:2], zt, t[3:]], t]
        r = self.follow(obs, 'home', gripper=1., tol=0.02)
        if r in ('done', 'stuck'): return self.finish(True)
        return r


class QuickPlace(K.Place):
    pos_only_carry = False
    hold_grip = None
    descent_step = None

    def follow(self, obs, phase, gripper=None, step=None, tol=0.010, patience=6, rot_step=6.):
        if phase == 'carry' and self.descent_step and len(self.way) == 1: step = float(self.descent_step)
        if self.sub == 'carry' and len(self.way) == 2: tol = 0.0015; patience = max(patience, 10)
        if self.pos_only_carry and self.sub == 'carry' and self.way:
            pose = self.pose(obs)
            t = self.way[0]
            if float(np.linalg.norm(pose[:3] - t[:3])) < (tol if len(self.way) > 1 else min(tol, 0.008)):
                self.way.pop(0); self.stalled(pose, False); self._best = None
                if not self.way: return 'done'
        if self.sub == 'carry' and gripper is None and self.hold_grip is not None:
            gripper = float(self.hold_grip)
        p = super().follow(obs, phase, gripper=gripper, step=step, tol=tol, patience=patience, rot_step=rot_step)
        if self.pos_only_carry and self.sub == 'carry' and isinstance(p, dict) and 'target_quaternion' in p:
            q_plan = np.asarray(self.q, float) if self.q is not None else None
            if q_plan is not None:
                cosang = float(np.dot(S.approach_axis(self.pose(obs)[3:]), S.approach_axis(q_plan)))
                if math.degrees(math.acos(max(-1., min(1., cosang)))) < 20.: p.pop('target_quaternion')
            else: p.pop('target_quaternion')
        return p

    def step(self, obs):
        if self.sub == 'start' and self.arc is not None:
            self.calls += 1; pose = self.pose(obs)
            q = np.asarray(self.q if self.q is not None else pose[3:], float); tcp = S.tcp_position(pose)
            z_final = self.support_z + self.bb + self.clear - self.press
            peak = max(float(self.arc.get('peak', tcp[2])), z_final + 0.02, tcp[2])
            mid = 0.5 * (tcp[:2] + self.xy)
            self.way_tcp = [[*(tcp[:2] + 0.25 * (self.xy - tcp[:2])), peak], [*mid, peak],
                            [*self.xy, peak], [*self.xy, z_final]]
            self.way = [S.wrist_pose_for_tcp(t, q) for t in self.way_tcp]
            self.slow_from = 10 ** 6; self.n_way0 = len(self.way)
            if max(S.wrist_reach(self.arm, w[:3]) for w in self.way) > K.P['reach_limit'] + 0.02:
                self.way = []; return self.finish(False, reason='place target out of reach')
            self.sub = 'carry'
        if self.sub == 'carry' and getattr(self, 'correction', None) is not None and not getattr(self, '_rehover', False) and len(self.way) == 1:
            self._rehover = True
            pose = self.pose(obs); tcp = S.tcp_position(pose); goal = S.tcp_position(self.way[0])
            if np.linalg.norm(tcp[:2] - goal[:2]) > 0.0015:
                q = np.asarray(self.q if self.q is not None else pose[3:], float)
                self.way.insert(0, S.wrist_pose_for_tcp([goal[0], goal[1], tcp[2]], q))
                if getattr(self, 'way_tcp', None) is not None: self.way_tcp.insert(0, [goal[0], goal[1], tcp[2]])
        if self.sub == 'open' and self.pos_only_carry and getattr(self, '_retry_place', 0) < 2:
            pose = self.pose(obs); tcp = S.tcp_position(pose)
            ref = float(getattr(self, 'grasp_open', 0.) or 0.)
            held = float(self.opening(obs)) < (ref + 0.08 if ref else 0.6)
            if held and float(np.linalg.norm(tcp[:2] - self.xy)) > 0.008:
                self._retry_place = getattr(self, '_retry_place', 0) + 1
                q = np.asarray(self.q if self.q is not None else pose[3:], float)
                z_final = self.support_z + self.bb + self.clear - self.press
                peak = max(tcp[2], z_final + 0.04)
                self.way = [S.wrist_pose_for_tcp([self.xy[0], self.xy[1], peak], q),
                            S.wrist_pose_for_tcp([self.xy[0], self.xy[1], z_final], q)]
                self.way_tcp = [[self.xy[0], self.xy[1], peak], [self.xy[0], self.xy[1], z_final]]
                self.sub = 'carry'; self._best = None; self.settle = 0
                return dict(skill='hold', arm=self.arm, phase='place', steps=2)
        if self.sub == 'open' and self.open_half is None:
            self._opens = getattr(self, '_opens', 0)
            if self.opening(obs) < 0.9 * self.release_open and self._opens < 6:
                self._opens += 1
                return dict(skill='gripper', arm=self.arm, phase='release', gripper=float(self.release_open), steps=6)
            self.settle = K.P['settle'] + 2
        return super().step(obs)


def seg_dist(p, a, b):
    """Distance from point p to segment a-b (2D)."""
    p, a, b = (np.asarray(v, float)[:2] for v in (p, a, b)); d = b - a; L = float(d @ d)
    t = 0. if L < 1e-12 else float(np.clip((p - a) @ d / L, 0., 1.))
    return float(np.linalg.norm(p - (a + t * d)))


class Seq:
    """Base controller: subclasses fill self.jobs (callables returning a proposal or None when finished) in plan()."""
    skill = None

    def __init__(self, cfg, perception):
        self.cfg = cfg; self.per = perception; self.events = []; self.initial = None; self.planned = False
        self.jobs = []; self.k = 0; self.job = None; self.homed = False; self.step = 0
        self.budget = int(cfg.get('step_budget', 1050)); self.home_reserve = int(cfg.get('home_reserve', 110))

    def log(self, step, **kw):
        self.events.append(dict(step=step, **{k: _js(v) for k, v in kw.items()}))

    def context(self):
        j = self.job
        return dict(stage=f'job{self.k}:' + (j.describe() if j is not None else ('home' if self.k >= len(self.jobs) else 'plan')),
                    events=self.events[-12:])

    def perceive(self, obs, queries, filt=None, cams=None, gap=0.06):
        """Fused instances over the given queries (first query that yields candidates wins), robot hits and base area out.
        cams: restrict to these cameras (a wrist camera that sees only an object's edge drags the fused centre off)."""
        keep = self.per.cams
        if cams is not None: self.per.cams = tuple(cams)
        try: res, diag = self.per.perceive(obs, queries)
        finally: self.per.cams = keep
        for q in queries:
            c = [o for o in fuse(res.get(q, []), max_gap=gap) if not o.get('on_robot') and o['centroid'][1] > -0.36 and (filt is None or filt(o))]
            if c: return c, dict(query=q, table=diag.get('table_z_median'))
        return [], dict(query=None, table=diag.get('table_z_median'))

    def plan(self, obs, step):
        raise NotImplementedError

    def proposal(self, obs, step, initial=None):
        self.step = step
        if initial and self.initial is None: self.initial = {k: np.asarray(v, float) for k, v in initial.items()}
        if not self.planned:
            self.planned = True
            try: self.plan(obs, step)
            except Exception as exc: self.log(step, plan_error=f'{type(exc).__name__}: {exc}'); self.jobs = []
        for _ in range(8):
            if self.k < len(self.jobs) and step > self.budget - self.home_reserve and (self.job is None or not self.job.holding()):
                self.log(step, out_of_steps=True, skipped=len(self.jobs) - self.k); self.k = len(self.jobs); self.job = None
            if self.k < len(self.jobs):
                if self.job is None:
                    self.job = self.jobs[self.k](obs, step)
                    if self.job is None: self.k += 1; continue
                p = self.job.step(obs, step)
                if p is not None: return p
                self.log(step, job=self.k, done=self.job.describe(), ok=self.job.ok, info=self.job.info)
                self.k += 1; self.job = None; continue
            if not self.homed:
                if self.skill is None or self.skill.name != 'home': self.skill = K.Home(self.initial)
                p = self.skill.step(obs)
                if p is not None: return p
                self.homed = True; self.log(step, home=self.skill.result.get('ok'))
            return dict(skill='hold', arm='left', phase='done', steps=25)
        return dict(skill='hold', arm='left', phase='hold', steps=2)


class Move:
    """Carry one perceived object onto a target (xy on a support at height z). Re-finds the object near its last seen
    position before each pick. relay: optional xy where the first arm sets it down for the other arm."""

    def __init__(self, ctl, name, queries, obj, target_xy, support_z, arm, relay=None, filt=None, pick_kw=None, place_kw=None,
                 target_fn=None, turn_deg=0., gap=0.06, obstacles_fn=None, fast=False, flat=False, tip_above=None,
                 turn_to=None, pick_budget=None, clear_margin=None):
        self.turn = float(turn_deg); self.gap = gap; self.ctl = ctl; self.obstacles_fn = obstacles_fn; self.fast = fast; self.flat = flat; self.name = name; self.queries = queries; self.obj = obj; self.filt = filt
        self.tip_above = tip_above; self.turn_to = turn_to
        self.target = np.asarray(target_xy, float)[:2]; self.support_z = float(support_z); self.arm = arm
        self.relay = None if relay is None else np.asarray(relay, float)[:2]; self.leg = 0
        self.pick_kw = pick_kw or {}; self.place_kw = place_kw or {}; self.target_fn = target_fn
        self.sub = 'find'; self.sk = None; self.ok = False; self.info = {}; self.tries = 0; self.held = None; self.blind = False
        self.pick_budget = int(pick_budget or 0); self.pick_spent = 0
        self.clear_margin = float(0.06 if clear_margin is None else clear_margin)

    def describe(self): return f'{self.name}:{self.sub}' + (f':{self.sk.name}:{self.sk.sub}' if self.sk is not None else '')
    def holding(self): return self.sub == 'place'

    def leg_goal(self):
        """(arm, xy, support z) of the current leg."""
        if self.relay is not None and self.leg == 0: return self.arm, self.relay, S.TABLE_Z
        return (other(self.arm) if self.relay is not None else self.arm), self.target, self.support_z

    def clear_top(self, a, b, exclude=None, margin=0.07):
        """Highest top (z) of known objects within `margin` of the straight path a-b (table if none)."""
        top = S.TABLE_Z
        for o in (self.obstacles_fn() if self.obstacles_fn else []):
            if exclude is not None and np.linalg.norm(np.asarray(o['centroid'][:2]) - np.asarray(exclude['centroid'][:2])) < 0.02: continue
            if seg_dist(o['centroid'][:2], a, b) < margin: top = max(top, float(o['top_z']))
        return top

    def refind(self, obs):
        near = np.asarray(self.obj['centroid'][:2], float)
        try: cands, _ = self.ctl.perceive(obs, self.queries, self.filt, gap=self.gap)
        except Exception as exc: self.info['perceive_error'] = str(exc); cands = []
        radius = max(0.03, self.gap) if self.leg == 0 or self.relay is None else 0.07
        cands = [c for c in cands if np.linalg.norm(np.asarray(c['centroid'][:2]) - near) < radius]
        self.fresh = False
        if cands:
            best = min(cands, key=lambda c: np.linalg.norm(np.asarray(c['centroid'][:2]) - near))
            if len(best['points']) >= 12: self.obj = best; self.fresh = True

    def fail(self, step, reason):
        self.tries += 1; self.info.setdefault('fails', []).append(f'leg{self.leg}:{reason}')
        if self.tries >= 2: self.sub = 'done'; self.ok = False
        else: self.sub = 'find'; self.sk = None

    def step(self, obs, step):
        for _ in range(6):
            if self.sub == 'done': return None
            if self.sub == 'find':
                self.refind(obs)
                if not self.fresh and self.relay is not None and self.leg == 1 and not self.blind:
                    self.blind = True
                    pts = np.asarray(self.obj['points'], float)
                    shift = np.asarray(self.obj['centroid'][:2], float) - np.median(pts[:, :2], 0)
                    self.obj = dict(self.obj, points=pts + np.r_[shift, 0.])
                    self.ctl.log(step, item=self.name, relay_blind=[round(float(v), 3) for v in self.obj['centroid'][:2]])
                elif not self.fresh and self.relay is not None and self.leg == 1:
                    self.fail(step, 'object not seen at the relay point'); continue
                if self.target_fn is not None and self.leg == (1 if self.relay is not None else 0):
                    t = self.target_fn(obs, self)
                    if t is not None: self.target = np.asarray(t[:2], float); self.support_z = float(t[2])
                arm, xy, z = self.leg_goal()
                cls = FlatPick if self.flat else (FastPick if self.fast else K.Pick)
                self.sk = cls(arm, self.obj['points'], place_xyz=[xy[0], xy[1], z], **({} if self.flat else self.pick_kw))
                if self.flat and self.tip_above is not None:
                    self.sk.tip_above = max(float(self.tip_above), K.P['min_tcp_above_table'])
                if self.fast or self.flat:
                    tcp = S.tcp_position(np.asarray(obs['state'][f'{arm}_ee_pose'], float))
                    self.sk.clear_z = self.clear_top(tcp[:2], self.obj['centroid'][:2], exclude=self.obj) + self.clear_margin
                self.ctl.log(step, item=self.name, leg=self.leg, pick=self.obj['centroid'], arm=arm, to=[round(float(v), 3) for v in xy])
                self.sub = 'pick'
            if self.sub == 'pick':
                if self.pick_budget and self.sk is not None:
                    self.pick_spent = getattr(self, 'pick_spent', 0) + 1
                    if self.pick_spent > self.pick_budget:
                        self.ctl.log(step, item=self.name, pick_gave_up=self.pick_spent)
                        self.pick_spent = 0; self.fail(step, 'pick budget exhausted'); continue
                p = self.sk.step(obs)
                if p is not None: return p
                self.pick_spent = 0
                r = self.sk.result
                if not r['ok']: self.fail(step, r.get('reason')); continue
                arm, xy, z = self.leg_goal(); self.held = r; kw = dict(self.place_kw)
                if self.fast or self.flat:
                    src = S.tcp_position(np.asarray(obs['state'][f'{arm}_ee_pose'], float))[:2]
                    top = self.clear_top(src, xy, exclude=self.obj)
                    peak_floor = max(top, float(kw.get('min_bottom_z') or 0.))
                    kw.setdefault('arc', dict(peak=peak_floor + 0.025 + float(r['object_bottom_below_tcp']), step=kw.pop('arc_step', 0.012)))
                    above = float(r.get('object_height') or 0.) - float(r['object_bottom_below_tcp'])
                    kw.setdefault('retreat', max(0.03, above + 0.025)); r = dict(r, object_height=None)
                if self.turn_to is not None and abs(float(r['psi']) - self.turn_to) > 1.:
                    kw.update(carry_q=S.grasp_quaternion(float(self.turn_to), float(r['theta'])), rot_step=kw.get('rot_step', 4.))
                elif abs(self.turn) > 1. and (self.relay is None or self.leg == 1):
                    kw.update(carry_q=S.grasp_quaternion(float(r['psi']) + self.turn, float(r['theta'])), rot_step=kw.get('rot_step', 4.))
                pos_only = bool(kw.pop('pos_only_carry', False)); hold_grip = kw.pop('hold_grip', None); descent = kw.pop('descent_step', None)
                self.sk = (QuickPlace if (self.fast or self.flat) else K.Place)(arm, xy, z, r['object_bottom_below_tcp'], q=r['grasp_q'], object_offset_xy=r.get('object_offset_xy'),
                                  object_height=r.get('object_height'), **kw)
                if pos_only: self.sk.pos_only_carry = True
                if descent and isinstance(self.sk, QuickPlace): self.sk.descent_step = float(descent)
                self.sk.grasp_open = float(np.asarray(obs['state'][f'{arm}_ee_joint_state'], float).reshape(-1)[0])
                if hold_grip is not None:
                    got = float(np.asarray(obs['state'][f'{arm}_ee_joint_state'], float).reshape(-1)[0])
                    self.sk.hold_grip = max(float(hold_grip), got)
                self.sub = 'place'
            if self.sub == 'place':
                p = self.sk.step(obs)
                if p is not None: return p
                r = self.sk.result
                if not r['ok']:
                    self.info['place_fail'] = r.get('reason'); self.sk = K.Place(self.sk.arm, S.tcp_position(np.asarray(obs['state'][f'{self.sk.arm}_ee_pose'], float))[:2],
                                                                                 S.TABLE_Z, self.held['object_bottom_below_tcp'], q=self.held['grasp_q'])
                    self.sub = 'drop'; continue
                arm, xy, z = self.leg_goal()
                self.info[f'released{self.leg}'] = r.get('released_at')
                self.obj = dict(self.obj, centroid=[float(xy[0]), float(xy[1]), z + 0.02])
                if self.relay is not None and self.leg == 0:
                    self.leg = 1; self.tries = 0; self.sub = 'clear'; self.sk = ArmHome(arm, self.ctl.initial); continue
                self.ok = True; self.sub = 'done'; return None
            if self.sub == 'clear':
                p = self.sk.step(obs)
                if p is not None: return p
                self.sub = 'find'; self.fresh = False; continue
            if self.sub == 'drop':
                p = self.sk.step(obs)
                if p is not None: return p
                self.ok = False; self.sub = 'done'; return None
        return dict(skill='hold', arm='left', phase='hold', steps=2)


def _js(v):
    if isinstance(v, np.ndarray): return v.round(4).tolist()
    if isinstance(v, (np.floating, np.integer)): return v.item()
    if isinstance(v, (list, tuple)): return [_js(x) for x in v]
    if isinstance(v, dict): return {k: _js(x) for k, x in v.items()}
    return v


def side_ok(arm, x, slack=0.025):
    return x <= slack if arm == 'left' else x >= -slack


def plan_arms(src_xy, dst_xy, relay_xy, z_src, z_dst, slack=0.025, cross_reach=None):
    """(arm, relay or None): one arm if source and destination are both on its side and within reach, else the source-side arm sets it down at the relay point and the destination-side arm takes it from there."""
    a = 'left' if src_xy[0] < 0 else 'right'
    for arm in (a, other(a)):
        if not (side_ok(arm, src_xy[0], slack) and side_ok(arm, dst_xy[0], slack)): continue
        r_src = reach(arm, [*src_xy, z_src]); r_dst = reach(arm, [*dst_xy, z_dst])
        if r_src > REACH_OK or r_dst > REACH_OK: continue
        if cross_reach is not None and not (side_ok(arm, src_xy[0], 0.025) and side_ok(arm, dst_xy[0], 0.025)):
            if max(reach(arm, [*src_xy, z_src], (90.,)), reach(arm, [*dst_xy, z_dst], (90.,))) > cross_reach: continue
        return arm, None
    return a, relay_xy
