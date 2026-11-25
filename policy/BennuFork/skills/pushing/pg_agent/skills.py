"""Task-agnostic manipulation skills for the general agent. Each skill is a small state machine that emits one bounded action
proposal per decision (same proposal format as pg_organize: move_delta / gripper / hold / parallel) and finishes with a
VERIFIED result dict that goes back to the planner. Skills never read simulator state: object geometry comes only from the
perception module's observed point clouds, gripper state from proprioception.

Motion patterns are the ones validated in the organize line (pg_organize/scripted_organize.py): rise straight up to a
transit height before crossing, come down over the pregrasp, slow final approach, close, lift, carry at a clearance height,
lower slowly, settle, open, rise straight up off the object."""
import math
import numpy as np
from . import robot as S
from .grasps import plan_grasp

P = dict(standoff=0.07, hover=0.10, lift=0.06, close_steps=10, open_steps=8, pose_tol=0.008, ang_tol=4.,
         fast_step=0.012, slow_step=0.006, reach_limit=0.55, pad_margin=0.008, pad_cover=0.035, min_tcp_above_table=0.008,
         psi_easy=50., transit_z=0.985, carry_clear=0.04, settle=2, retreat_up=0.05, stage_limit=45,
         empty_opening=0.02, place_press=0.02, push_reach_min=0.42, carry_step=0.0035, push_z=0.008, push_theta=60., push_step=0.04, push_back=0.02)


def _move(arm, pose, target, phase, gripper=None, steps=8, step_size=None, rot_step=6.):
    delta = np.asarray(target[:3], float) - pose[:3]; n = np.linalg.norm(delta)
    q1 = np.asarray(target[3:], float); ang = S.angle_between(pose[3:], q1)
    max_d = .12 if step_size is None else min(.12, 23 * step_size)
    max_a = math.radians(45) if rot_step is None else min(math.radians(45), math.radians(23 * rot_step))
    frac = min(1., max_d / n if n > 1e-9 else 1., max_a / ang if ang > 1e-9 else 1.)
    if frac < 1.:
        from .controller import slerp
        delta = delta * frac; q1 = slerp(pose[3:], q1, frac)
    out = dict(skill='move_delta', arm=arm, phase=phase, delta_xyz=delta.tolist(), target_quaternion=[float(x) for x in q1], steps=int(steps))
    if gripper is not None: out['gripper'] = float(gripper)
    ex = {}
    if step_size is not None: ex['translation_step'] = float(min(0.012, max(step_size, float(np.linalg.norm(delta)) / 23.)))
    if rot_step is not None:
        ex['rotation_step_degrees'] = float(min(6., max(rot_step, math.degrees(S.angle_between(pose[3:], q1)) / 23.)))
    if ex: out['executor'] = ex
    return out


def _reached(pose, target, tol, ang=None):
    ang = P['ang_tol'] if ang is None else ang
    return np.linalg.norm(pose[:3] - target[:3]) < tol and math.degrees(S.angle_between(pose[3:], target[3:])) < ang


def choose_arm(xy):
    """Arm on the object's side (left arm for x < 0), the simple rule both bases are symmetric about."""
    return 'left' if float(xy[0]) < 0 else 'right'


class Skill:
    """Base: step(obs) -> proposal dict, or None when finished (then .result holds the verified outcome)."""
    name = 'skill'

    def __init__(self, arm):
        self.arm = arm; self.sub = 'start'; self.calls = 0; self.result = None; self.way = []; self.stall = [None, 0]

    def finish(self, ok, **info):
        self.result = dict(skill=self.name, arm=self.arm, ok=bool(ok), **info); return None

    def pose(self, obs): return np.asarray(obs['state'][f'{self.arm}_ee_pose'], float)
    def opening(self, obs): return float(obs['state'][f'{self.arm}_ee_joint_state'][0])

    def stalled(self, pose, moving):
        last, n = self.stall
        if not moving: self.stall = [pose.copy(), 0]; return False
        n = n + 1 if (last is not None and np.linalg.norm(pose[:3] - last[:3]) < 0.0015 and S.angle_between(pose[3:], last[3:]) < math.radians(1.)) else 0
        self.stall = [pose.copy(), n]
        if n >= 3: self.stall = [pose.copy(), 0]; return True
        return False

    def follow(self, obs, phase, gripper=None, step=None, tol=0.010, patience=6, rot_step=6.):
        """Advance along self.way (list of wrist poses)."""
        pose = self.pose(obs)
        while self.way:
            t = self.way[0]
            if _reached(pose, t, tol=tol if len(self.way) > 1 else min(tol, 0.008), ang=6.):
                self.way.pop(0); self.stalled(pose, False); self._best = None; continue
            dist = float(np.linalg.norm(pose[:3] - t[:3])) + 0.05 * S.angle_between(pose[3:], t[3:])
            best = getattr(self, '_best', None)
            if best is None or best[0] is not t or dist < best[1] - 0.004: self._best = (t, dist, 0)
            else: self._best = (t, best[1], best[2] + 1)
            no_progress = self._best[2] >= patience
            if no_progress: self._best = None
            if self.stalled(pose, True) or no_progress:
                if len(self.way) > 1: self.way.pop(0); continue
                return 'stuck'
            return _move(self.arm, pose, t, phase, gripper=gripper, step_size=step or P['fast_step'], rot_step=rot_step)
        return 'done'

    def transit_to(self, pose, goal, extra_clear=0.):
        """Waypoints: straight up to transit height, across, then down onto goal (fingertips hang below the wrist)."""
        drop = 0.145 * max(abs(S.approach_axis(goal[3:])[2]), abs(S.approach_axis(pose[3:])[2]))
        zt = max(P['transit_z'] + drop + extra_clear, goal[2])
        if pose[2] < zt - 0.02 or zt > goal[2] + 0.02:
            way = [np.r_[pose[0], pose[1], zt, goal[3:]], np.r_[goal[0], goal[1], zt, goal[3:]], goal]
        else: way = [goal]
        return way


class Pick(Skill):
    """Pinch an object given its observed world point cloud; verify the jaws hold something and it left the table."""
    name = 'pick'

    def __init__(self, arm, points, label='object', psis=(0., -15., 15., -30., 30., -45., 45., -60., 60., -75., 75., 90.),
                 thetas=(35., 45., 60., 75., 90.), place_xyz=None, band=None, abs_band=None, pad_margin=None, tiers=None, lift=None,
                 max_opening=None, extrude=None, approach_tol=0.006, min_opening=None, max_regrasps=2, min_reach=None, across=None,
                 refresh=None, keep_psi=False, guard_fail=False, replan_at_pre=False, clear_descent=False):
        super().__init__(arm); self.points = np.asarray(points, float); self.label = label; self.psis = psis; self.thetas = thetas
        self.start_on_table = True; self.band = band; self.abs_band = abs_band; self.pad_margin = pad_margin; self.tiers = tiers
        self.lift = P['lift'] if lift is None else float(lift); self.max_opening = max_opening; self.excluded = []; self.extrude = extrude; self.approach_tol = approach_tol; self.min_opening = min_opening; self.max_regrasps = max_regrasps
        self.min_reach = min_reach; self.across = across
        self.refresh = refresh; self.keep_psi = keep_psi; self.obs_last = None
        self.guard_fail = guard_fail
        self.replan_at_pre = replan_at_pre; self._replanned = False
        self.clear_descent = clear_descent
        self.place = None
        if place_xyz is not None:
            lift = float(np.asarray(points)[:, 2].min()); z = float(place_xyz[2]) + (0.05 if len(place_xyz) > 2 else 0.)
            self.place = dict(tcp=np.r_[np.asarray(place_xyz[:2], float), z + 0.04])
        self.g = None; self.q = None; self.tcp = None; self.pre = None; self.retry = 0

    def _bottom(self):
        """Object bottom height. A resting object whose lowest SEEN point is a few cm above the table had its base hidden
        (behind the hand, or below the camera's line of sight): it stands on the table."""
        b = float(self.points[:, 2].min())
        return S.TABLE_Z if S.TABLE_Z < b < S.TABLE_Z + 0.10 and self.start_on_table else b

    def _footprint_centre(self):
        """Where the object will stand once released. For an upright object the base sits under its plan-view centre; the
        lowest seen points are unreliable because the base is often hidden behind the hand or the object itself (t5b: the
        'base' points were the figure's body, 4 cm off). Use the median plan position of the whole observed cloud."""
        xy = self.points[:, :2]; lo, hi = np.percentile(xy, 2, 0), np.percentile(xy, 98, 0)
        return 0.5 * (lo + hi)

    def _extruded(self):
        pts = self.points; b = float(pts[:, 2].min())
        tall_ok = self.extrude if self.extrude is not None else float(pts[:, 2].max()) <= S.TABLE_Z + 0.06
        if self._bottom() != S.TABLE_Z or not S.TABLE_Z + 0.006 < b < S.TABLE_Z + 0.035 or not tall_ok: return pts
        band = pts[pts[:, 2] < b + 0.01]
        if len(band) > 400: band = band[np.linspace(0, len(band) - 1, 400).astype(int)]
        zs = np.arange(S.TABLE_Z + 0.003, b, 0.003)
        return np.concatenate([pts] + [np.c_[band[:, :2], np.full(len(band), z)] for z in zs])

    def plan(self):
        kw = {}; pts = self._extruded()
        if self.band is not None:
            b0 = self._bottom(); h = float(self.points[:, 2].max()) - b0
            kw = dict(min_z=b0 + self.band[0] * h, max_z=b0 + self.band[1] * h)
        if self.abs_band is not None:
            b0 = self._bottom(); kw = dict(min_z=b0 + self.abs_band[0], max_z=b0 + self.abs_band[1])
        if self.pad_margin is not None: kw['pad_margin'] = self.pad_margin
        if self.across is not None: kw['across'] = self.across
        if self.min_reach is not None:
            tall = float(self.points[:, 2].max() - self._bottom()) > 0.12
            kw['min_reach'] = self.min_reach; kw['pre_back'] = P['standoff'] + (0.04 if tall else 0.)
        g = dict(ok=False, reason='no tier')
        for t in (self.tiers or ()):
            g = plan_grasp(pts, P, self.arm, place=self.place, psis=self.psis, thetas=t.get('thetas', self.thetas), min_width=t['min_width'],
                           **{**kw, **({'min_z': kw['min_z'] - t.get('widen', 0.), 'max_z': kw['max_z'] + t.get('widen', 0.)} if 'min_z' in kw and t.get('widen') else {})})
            if g['ok']: break
        if not g['ok']: g = plan_grasp(pts, P, self.arm, place=self.place, psis=self.psis, thetas=self.thetas, min_width=0.03, **kw)
        kw0 = {k: v for k, v in kw.items() if k in ('pad_margin', 'min_reach', 'pre_back', 'across')}
        if not g['ok'] and kw: g = plan_grasp(pts, P, self.arm, place=self.place, psis=self.psis, thetas=self.thetas, min_width=0.03, **kw0)
        if not g['ok']: g = plan_grasp(pts, P, self.arm, place=self.place, psis=self.psis, thetas=self.thetas, min_width=0.015, **kw0)
        if not g['ok'] and self.place is not None:
            g = plan_grasp(pts, P, self.arm, psis=self.psis, thetas=self.thetas, min_width=0.015)
            if g['ok']: g['reason'] += ' (destination NOT reachable with this grasp)'
        if not g['ok']: return g['reason']
        self.g = g; self.q = S.grasp_quaternion(g['psi'], g['theta']); self.tcp = np.asarray(g['tcp'], float)
        tall = float(self.points[:, 2].max() - self._bottom()) > 0.12
        self.pre = self.tcp - (P['standoff'] + (0.04 if tall else 0.)) * S.approach_axis(self.q); return None

    def step(self, obs):
        self.calls += 1; pose = self.pose(obs)
        if self.calls > P['stage_limit'] * 4: return self.finish(False, reason='timeout', stage=self.sub)
        if self.sub == 'start':
            err = self.plan()
            if err: return self.finish(False, reason=f'no grasp: {err}')
            goal = S.wrist_pose_for_tcp(self.pre, self.q)
            top = float(self.points[:, 2].max())
            self.way = self.transit_to(pose, goal, extra_clear=max(0., top + 0.04 - P['transit_z']))
            if self.clear_descent and len(self.way) > 1 and top + 0.04 > self.pre[2]:
                self.way.insert(len(self.way) - 1, S.wrist_pose_for_tcp([self.pre[0], self.pre[1], top + 0.04], self.q))
            self.sub = 'pre'
        if self.sub == 'pre':
            r = self.follow(obs, 'approach', gripper=1.)
            if r == 'stuck': return self.finish(False, reason=f'pregrasp unreachable (reach {S.wrist_reach(self.arm, S.wrist_from_tcp(self.pre, self.q)):.2f})')
            if r != 'done': return r
            if self.replan_at_pre and self.refresh is not None and not self._replanned:
                self._replanned = True; old = (self.points, self.g, self.q, self.tcp, self.pre)
                try: pts = self.refresh(obs)
                except Exception: pts = None
                if pts is not None and len(pts) > 30:
                    self.points = np.asarray(pts, float)
                    if self.plan(): self.points, self.g, self.q, self.tcp, self.pre = old
                    else:
                        self.replan_shift = round(float(np.linalg.norm(self.tcp - old[3])), 4)
                        if self.replan_shift > 0.004 or S.angle_between(self.q, old[2]) > math.radians(3):
                            self.way = [S.wrist_pose_for_tcp(self.pre, self.q)]; return self.step(obs)
            self.way = [S.wrist_pose_for_tcp(self.tcp, self.q)]; self.sub = 'approach'
        if self.sub == 'approach':
            r = self.follow(obs, 'approach', gripper=1., step=P['slow_step'], tol=self.approach_tol)
            if r == 'stuck': return self.finish(False, reason='grasp pose unreachable')
            if r != 'done': return r
            self.sub = 'close'; return dict(skill='gripper', arm=self.arm, phase='grasp', gripper=0., steps=int(P['close_steps']))
        if self.sub == 'close':
            if self.opening(obs) < P['empty_opening']:
                if self.retry < 1:
                    self.retry += 1; self.way = [S.wrist_pose_for_tcp(self.pre, self.q)]; self.sub = 'reopen'
                    return dict(skill='gripper', arm=self.arm, phase='release', gripper=1., steps=int(P['open_steps']))
                return self.finish(False, reason='fingers closed on nothing', grasp=self.g['reason'])
            op_ = self.opening(obs)
            if ((self.max_opening is not None and op_ > self.max_opening) or (self.min_opening is not None and op_ < self.min_opening)) \
                    and op_ > P['empty_opening'] and len(self.excluded) < self.max_regrasps:
                self.excluded.append(float(self.g['psi']))
                if not self.keep_psi: self.psis = tuple(p_ for p_ in self.psis if p_ not in self.excluded) or self.psis
                self.regrasp_openings = getattr(self, 'regrasp_openings', []) + [round(op_, 3)]
                self.way = [S.wrist_pose_for_tcp(self.pre, self.q)]; self.sub = 'reopen'
                return dict(skill='gripper', arm=self.arm, phase='release', gripper=1., steps=int(P['open_steps']))
            if self.guard_fail and op_ > P['empty_opening'] and ((self.max_opening is not None and op_ > self.max_opening) or
                                                                  (self.min_opening is not None and op_ < self.min_opening)):
                self.way = [S.wrist_pose_for_tcp(self.pre, self.q)]; self.sub = 'guard_out'; self.guard_opening = round(op_, 3)
                return dict(skill='gripper', arm=self.arm, phase='release', gripper=1., steps=int(P['open_steps']))
            self.held_opening = self.opening(obs)
            self.way = [S.wrist_pose_for_tcp(S.tcp_position(pose) + [0, 0, self.lift], self.q)]; self.sub = 'lift'
        if self.sub == 'guard_out':
            r = self.follow(obs, 'recover', gripper=1.)
            if r not in ('done', 'stuck'): return r
            return self.finish(False, reason=f'opening guard: closed at {self.guard_opening}', openings=getattr(self, 'regrasp_openings', []))
        if self.sub == 'reopen':
            r = self.follow(obs, 'recover', gripper=1.)
            if r not in ('done', 'stuck'): return r
            if self.refresh is not None:
                try: pts = self.refresh(obs)
                except Exception: pts = None
                if pts is not None and len(pts) > 30: self.points = np.asarray(pts, float)
            self.sub = 'start'; return self.step(obs)
        if self.sub == 'lift':
            r = self.follow(obs, 'lift', step=P['slow_step'])
            if r not in ('done', 'stuck'): return r
            held = self.opening(obs) > P['empty_opening']
            return self.finish(held, reason=None if held else 'dropped during lift', grasp=self.g['reason'],
                               tcp=S.tcp_position(self.pose(obs)).round(3).tolist(), opening=round(self.opening(obs), 3),
                               grasp_q=[float(x) for x in self.q], psi=float(self.g['psi']), theta=float(self.g['theta']), object_bottom_below_tcp=round(float(self.tcp[2] - self._bottom()), 3),
                               object_offset_xy=[round(float(v), 4) for v in (self._footprint_centre() - self.tcp[:2])],
                               object_height=round(float(self.points[:, 2].max() - self._bottom()), 3),
                               replan_shift=getattr(self, 'replan_shift', None))
        return dict(skill='hold', arm=self.arm, phase='hold', steps=4)


class Place(Skill):
    """Carry the held object over a world target and lower it until its bottom is `clear` above `support_z`; open, rise.
    `bottom_below_tcp` comes from the pick (observed geometry)."""
    name = 'place'

    def __init__(self, arm, target_xy, support_z, bottom_below_tcp, clear=0.005, q=None, release_open=1., object_offset_xy=None,
                 object_height=None, axis_carry=False, min_bottom_z=None, correct_fn=None, press=None, settle=None,
                 open_half=None, retreat=None, carry_step=None, carry_q=None, rot_step=6., arc=None, retreat_max_z=None,
                 retreat_back=None, open_hold=0):
        super().__init__(arm); self.obj_height = object_height; self.axis_carry = axis_carry; self.min_bottom_z = min_bottom_z
        self.correct_fn = correct_fn; self.target_obj_xy = np.asarray(target_xy, float)[:2]
        off = np.zeros(2) if object_offset_xy is None else np.asarray(object_offset_xy, float)[:2]
        self.xy = np.asarray(target_xy, float)[:2] - off; self.support_z = float(support_z)
        self.bb = float(bottom_below_tcp); self.clear = float(clear); self.q = q; self.release_open = release_open; self.settle = 0
        self.press = P['place_press'] if press is None else float(press); self.n_settle = P['settle'] if settle is None else int(settle)
        self.open_half = open_half; self.retreat = retreat; self.carry_step = carry_step; self.rot_step = rot_step
        self.arc = arc
        self.retreat_max_z = retreat_max_z
        self.retreat_back = retreat_back
        self.open_hold = int(open_hold)
        if carry_q is not None and q is not None:
            dpsi = math.radians(S.yaw_of_axis(carry_q, [1, 0, 0]) - S.yaw_of_axis(q, [1, 0, 0]))
            c_, s_ = math.cos(dpsi), math.sin(dpsi); off = np.array([c_ * off[0] - s_ * off[1], s_ * off[0] + c_ * off[1]])
            self.xy = np.asarray(target_xy, float)[:2] - off; self.q = carry_q

    def step(self, obs):
        self.calls += 1; pose = self.pose(obs)
        if self.calls > P['stage_limit'] * 4: return self.finish(False, reason='timeout', stage=self.sub)
        q = np.asarray(self.q if self.q is not None else pose[3:], float); tcp = S.tcp_position(pose)
        z_final = self.support_z + self.bb + self.clear - self.press
        if self.sub == 'start':
            z_carry = max(z_final + 0.02, S.TABLE_Z + P['carry_clear'] + self.bb, tcp[2])
            if self.min_bottom_z is not None:
                z_carry = max(z_carry, self.min_bottom_z + 0.02 + self.bb)
            if self.arc is not None:
                peak = max(float(self.arc.get('peak', z_carry)), z_carry); n = 6
                a0 = np.array([tcp[0], tcp[1]]); a1 = self.xy
                pts = []
                for k in range(1, n + 1):
                    u = k / n; xy = a0 + (a1 - a0) * (0.5 - 0.5 * math.cos(math.pi * min(1., u * 1.15)))
                    zk = tcp[2] + (peak - tcp[2]) * math.sin(math.pi / 2 * min(1., u * 1.6))
                    pts.append(S.wrist_pose_for_tcp([xy[0], xy[1], zk], q))
                self.way = pts + [S.wrist_pose_for_tcp([self.xy[0], self.xy[1], z_final], q)]; self.slow_from = 10 ** 6
            elif self.axis_carry:
                ys = np.linspace(tcp[1], self.xy[1], max(2, int(np.ceil(abs(self.xy[1] - tcp[1]) / 0.03)) + 1))[1:]
                self.way = [S.wrist_pose_for_tcp([tcp[0], tcp[1], z_carry], q), S.wrist_pose_for_tcp([self.xy[0], tcp[1], z_carry], q)] + \
                           [S.wrist_pose_for_tcp([self.xy[0], y, z_carry], q) for y in ys] + [S.wrist_pose_for_tcp([self.xy[0], self.xy[1], z_final], q)]
                self.slow_from = 2
            else:
                self.way = [S.wrist_pose_for_tcp([tcp[0], tcp[1], z_carry], q), S.wrist_pose_for_tcp([self.xy[0], self.xy[1], z_carry], q),
                            S.wrist_pose_for_tcp([self.xy[0], self.xy[1], z_final], q)]
            self.n_way0 = len(self.way)
            reach = max(S.wrist_reach(self.arm, w[:3]) for w in self.way)
            if reach > P['reach_limit'] + 0.02:
                self.way = []; return self.finish(False, reason=f'place target {self.xy.round(3).tolist()} out of reach for the {self.arm} arm (wrist reach {reach:.2f}); '
                                                               f'the object is still held - choose another target or check the target object')
            self.sub = 'carry'
        if self.sub == 'carry':
            if self.correct_fn is not None and len(self.way) == 1 and not getattr(self, '_corrected', False):
                self._corrected = True
                try: seen = self.correct_fn(obs)
                except Exception: seen = None
                if seen is not None:
                    err = np.asarray(self.target_obj_xy, float) - np.asarray(seen[:2], float)
                    if 0.004 < np.linalg.norm(err) < 0.08:
                        f = self.way[0].copy(); f[:2] += err; self.way[0] = f; self.correction = err.round(4).tolist()
            last_leg = len(self.way) == 1
            y_leg = self.axis_carry and (self.n_way0 - len(self.way)) >= self.slow_from
            step = 0.004 if last_leg else (0.0025 if y_leg else (self.carry_step or P['carry_step']))
            if self.arc is not None and not last_leg: step = float(self.arc.get('step', 0.008))
            r = self.follow(obs, 'carry', step=step, patience=3 if last_leg else 8, rot_step=self.rot_step)
            if r == 'stuck' and last_leg: r = 'done'
            if r == 'stuck': return self.finish(False, reason='carry waypoint unreachable')
            if r != 'done': return r
            self.sub = 'settle'
        if self.sub == 'settle':
            self.settle += 1
            if self.settle <= self.n_settle: return dict(skill='hold', arm=self.arm, phase='place', steps=6)
            self.sub = 'open'
        if self.sub == 'open':
            if self.open_half is not None and not getattr(self, '_half', False):
                self._half = True; return dict(skill='gripper', arm=self.arm, phase='release', gripper=float(self.open_half), steps=int(P['open_steps']))
            if getattr(self, '_held', 0) < self.open_hold:
                self._held = getattr(self, '_held', 0) + 1; return dict(skill='hold', arm=self.arm, phase='release', steps=6)
            if self.opening(obs) < 0.9 * self.release_open: return dict(skill='gripper', arm=self.arm, phase='release', gripper=float(self.release_open), steps=int(P['open_steps']))
            self.settle += 1
            if self.settle <= P['settle'] + 2: return dict(skill='hold', arm=self.arm, phase='release', steps=4)
            up = max(P['retreat_up'], self.bb + self.obj_height + 0.03) if self.obj_height else P['retreat_up']
            if self.retreat is not None: up = max(up, float(self.retreat))
            if self.retreat_max_z is not None: up = max(0.03, min(up, float(self.retreat_max_z) - float(tcp[2])))
            if self.retreat_back:
                a_ = S.approach_axis(q); h = np.array([a_[0], a_[1], 0.]); h = h / max(np.linalg.norm(h), 1e-9)
                b = tcp - float(self.retreat_back) * h + [0, 0, 0.005]
                self.way = [S.wrist_pose_for_tcp(b, q), S.wrist_pose_for_tcp(b + [0, 0, up], q)]
            else:
                self.way = [S.wrist_pose_for_tcp(tcp + [0, 0, min(0.03, up)], q), S.wrist_pose_for_tcp(tcp + [0, 0, up], q)]
            self.sub = 'retreat'
        if self.sub == 'retreat':
            r = self.follow(obs, 'retreat', step=0.004 if len(self.way) > 1 else P['fast_step'])
            if r not in ('done', 'stuck'): return r
            return self.finish(True, released_at=tcp.round(3).tolist(), correction=getattr(self, 'correction', None))
        return dict(skill='hold', arm=self.arm, phase='hold', steps=4)


class Push(Skill):
    """Closed-fingertip push of an object along a horizontal world direction by `distance`, contact at the object's near face
    (from its observed point cloud). One push stroke; the planner re-perceives and decides whether to push again.
    The arm is chosen by the CONTACT point's side; the stroke is planned low (just over the object) and reach-checked first."""
    name = 'push'

    def __init__(self, arm, points, direction, distance, contact_offset=0., hover_z=None, thetas=(60., 75., 45., 90., 30.), turn_en_route=False):
        self.turn_en_route = turn_en_route
        self.hover_z = hover_z
        self.points = np.asarray(points, float); d = np.asarray(direction, float)[:2]
        self.dir = d / max(np.linalg.norm(d), 1e-9); self.dist = float(distance); self.off = float(contact_offset)
        u = self.dir; perp = np.array([-u[1], u[0]]); xy = self.points[:, :2]; c = xy.mean(0); s_ = (xy - c) @ u
        self.start = c + (s_.min() - P['push_back']) * u + self.off * perp
        self.end = self.start + (self.dist + P['push_back']) * u
        self.psi = 0. if u[1] > -0.5 else math.degrees(math.atan2(-u[0], u[1]))
        self.z = S.TABLE_Z + P['push_z']; self.top = float(self.points[:, 2].max())
        if arm not in ('left', 'right'): arm = 'left' if self.start[0] < 0 else 'right'
        best = None
        for a in (arm,):
            for th in thetas:
                q = S.grasp_quaternion(self.psi, th)
                rs = [S.wrist_reach(a, S.wrist_from_tcp([*p_, z], q)) for p_ in (self.start, self.end) for z in (self.z, self.top + 0.05)]
                lo, hi = min(rs), max(rs); cost = max(0., P['push_reach_min'] - lo) * 4 + max(0., hi - P['reach_limit']) * 4 + (hi - lo)
                if best is None or cost < best[0]: best = (cost, a, th, q)
        _, arm, self.theta, self.q = best
        super().__init__(arm)

    def reach(self):
        return max(S.wrist_reach(self.arm, S.wrist_from_tcp([*p_, z], self.q)) for p_ in (self.start, self.end) for z in (self.z, self.top + 0.05))

    def step(self, obs):
        self.calls += 1; pose = self.pose(obs)
        if self.calls > P['stage_limit'] * 3: return self.finish(False, reason='timeout', stage=self.sub)
        q = self.q; z = self.z; start, end = self.start, self.end
        if self.sub == 'start':
            r = self.reach()
            if r > P['reach_limit']:
                return self.finish(False, reason=f'push stroke out of reach for the {self.arm} arm (wrist reach {r:.2f} > {P["reach_limit"]}); '
                                                  f'try the other arm, a shorter stroke, or a different contact point')
            hover = max(self.top + 0.05, z + 0.06)
            if self.hover_z is not None: hover = max(hover, float(self.hover_z))
            tcp = S.tcp_position(pose)
            self.way = [S.wrist_pose_for_tcp([tcp[0], tcp[1], max(tcp[2], hover)], q if not self.turn_en_route else pose[3:]),
                        S.wrist_pose_for_tcp([start[0], start[1], hover], q)]
            self.sub = 'approach'
        if self.sub == 'approach':
            r = self.follow(obs, 'push', step=P['fast_step'], tol=0.010)
            if r == 'stuck': return self.finish(False, reason='push start unreachable', wrist_reach=round(self.reach(), 3))
            if r != 'done': return r
            if self.opening(obs) > 0.1 and not getattr(self, '_closed', False):
                self._closed = True; return dict(skill='gripper', arm=self.arm, phase='push', gripper=0., steps=int(P['close_steps']))
            self.way = [S.wrist_pose_for_tcp([start[0], start[1], z], q)]; self.sub = 'down'
        if self.sub == 'down':
            r = self.follow(obs, 'push', step=P['fast_step'], tol=0.008)
            if r == 'stuck' and S.tcp_position(pose)[2] > z + 0.006 and getattr(self, '_backoffs', 0) < 2:
                self._backoffs = getattr(self, '_backoffs', 0) + 1; self.start = self.start - 0.025 * self.dir
                self.end = self.start + (self.dist + P['push_back'] + 0.025 * self._backoffs) * self.dir
                tcp = S.tcp_position(pose); hover = max(self.top + 0.05, z + 0.06)
                self.way = [S.wrist_pose_for_tcp([tcp[0], tcp[1], hover], q), S.wrist_pose_for_tcp([self.start[0], self.start[1], hover], q),
                            S.wrist_pose_for_tcp([self.start[0], self.start[1], z], q)]
                return self.step(obs)
            if r == 'stuck': return self.finish(False, reason='push start unreachable', wrist_reach=round(self.reach(), 3))
            if r != 'done': return r
            n = max(1, int(math.ceil(float(np.linalg.norm(end - start)) / P['push_step'])))
            self.way = [S.wrist_pose_for_tcp(list(start + (end - start) * (k + 1) / n) + [z], q) for k in range(n)]; self.sub = 'push'
        if self.sub == 'push':
            r = self.follow(obs, 'push', step=P['slow_step'], tol=0.008)
            if r not in ('done', 'stuck'): return r
            tcp = S.tcp_position(self.pose(obs))
            self.way = [S.wrist_pose_for_tcp(tcp + [0, 0, 0.08], q)]; self.sub = 'up'
            self.pushed = float(np.dot(tcp[:2] - start, self.dir))
        if self.sub == 'up':
            r = self.follow(obs, 'push')
            if r not in ('done', 'stuck'): return r
            self.sub = 'open'
        if self.sub == 'open':
            if self.opening(obs) < 0.9: return dict(skill='gripper', arm=self.arm, phase='release', gripper=1., steps=int(P['open_steps']))
            return self.finish(True, hand_travel=round(self.pushed, 3), arm_used=self.arm)
        return dict(skill='hold', arm=self.arm, phase='hold', steps=4)


class Push2(Skill):
    name = 'push2'

    def __init__(self, points, direction, distance, turn_deg=0., adapt_z=False):
        super().__init__('left'); self.adapt_z = adapt_z
        self.points = np.asarray(points, float); d = np.asarray(direction, float)[:2]; u = d / max(np.linalg.norm(d), 1e-9)
        self.u = u; perp = np.array([-u[1], u[0]]); xy = self.points[:, :2]; c = xy.mean(0)
        s_ = (xy - c) @ u; t_ = (xy - c) @ perp; span = 0.5 * (np.percentile(t_, 95) - np.percentile(t_, 5))
        off = max(0.03, 0.55 * span)
        face = c + (s_.min() - P['push_back']) * u
        pts = {'+': face + off * perp, '-': face - off * perp}
        lp, rp = (pts['+'], pts['-']) if pts['+'][0] < pts['-'][0] else (pts['-'], pts['+'])
        lever = max(2 * off, 0.05); extra = np.tan(np.radians(float(turn_deg))) * lever
        side_l = float(np.dot(lp - face, perp)); dl = float(distance) + (extra / 2 if side_l < 0 else -extra / 2)
        dr = float(distance) - (extra / 2 if side_l < 0 else -extra / 2)
        self.start = dict(left=lp, right=rp); self.dist = dict(left=max(0., dl), right=max(0., dr))
        psi = math.degrees(math.atan2(-u[0], u[1])); self.z = S.TABLE_Z + P['push_z']; self.top = float(self.points[:, 2].max())
        self.q = {}
        for a in ('left', 'right'):
            best = None
            for th in (60., 75., 90., 45.):
                q = S.grasp_quaternion(psi, th)
                rs = [S.wrist_reach(a, S.wrist_from_tcp([*p_, self.z], q)) for p_ in (self.start[a], self.start[a] + (self.dist[a] + P['push_back']) * u)]
                cost = max(0., P['push_reach_min'] - min(rs)) * 4 + max(0., max(rs) - P['reach_limit']) * 4
                if best is None or cost < best[0]: best = (cost, q, max(rs))
            self.q[a] = best[1]; self.reach_ok = getattr(self, 'reach_ok', True) and best[2] <= P['reach_limit'] + 0.01
        self.ways = None

    def step(self, obs):
        self.calls += 1
        if self.calls > P['stage_limit'] * 3: return self.finish(False, reason='timeout', stage=self.sub)
        if self.sub == 'start':
            if not self.reach_ok: return self.finish(False, reason='two-hand push out of reach; push in shorter strokes or use push()')
            self.ways = {}
            for a in ('left', 'right'):
                pose = np.asarray(obs['state'][f'{a}_ee_pose'], float); tcp = S.tcp_position(pose); st = self.start[a]; q = self.q[a]
                hover = max(self.top + 0.05, self.z + 0.06)
                self.ways[a] = [S.wrist_pose_for_tcp([tcp[0], tcp[1], max(tcp[2], hover)], q), S.wrist_pose_for_tcp([st[0], st[1], hover], q)]
            self.sub = 'approach'; self.best = {}
        if self.sub == 'close':
            if any(float(obs['state'][f'{a}_ee_joint_state'][0]) > 0.1 for a in ('left', 'right')) and not getattr(self, '_closed', False):
                self._closed = True
                return dict(skill='parallel', phase='push', arms={a: dict(skill='gripper', arm=a, phase='push', gripper=0., steps=int(P['close_steps'])) for a in ('left', 'right')})
            for a in ('left', 'right'): self.ways[a] = [S.wrist_pose_for_tcp([self.start[a][0], self.start[a][1], self.z], self.q[a])]
            self.sub = 'down'; self.best = {}
        if self.sub in ('approach', 'down', 'push', 'up'):
            poses = {a: np.asarray(obs['state'][f'{a}_ee_pose'], float) for a in ('left', 'right')}
            at = {a: (not self.ways[a]) or _reached(poses[a], self.ways[a][0], tol=0.008, ang=6.) for a in ('left', 'right')}
            for a in ('left', 'right'):
                if self.ways[a] and not at[a]:
                    d = float(np.linalg.norm(poses[a][:3] - self.ways[a][0][:3])); b = self.best.get(a)
                    self.best[a] = (d, 0) if b is None or d < b[0] - 0.008 else (b[0], b[1] + 1)
                    if self.best[a][1] >= 3:
                        if self.sub == 'push': return self.finish(False, reason=f'{a} hand could not follow the stroke (contact blocked or out of reach)')
                        at[a] = True
            if all(at.values()):
                for a in ('left', 'right'):
                    if self.ways[a]: self.ways[a].pop(0)
                self.best = {}
            if any(self.ways[a] for a in ('left', 'right')):
                arms = {}
                for a in ('left', 'right'):
                    w = self.ways[a]
                    if w and not _reached(poses[a], w[0], tol=0.008, ang=6.):
                        arms[a] = _move(a, poses[a], w[0], 'push', step_size=P['slow_step'] if self.sub == 'push' else P['fast_step'])
                    else: arms[a] = dict(skill='hold', arm=a, phase='push', steps=4)
                if any(x['skill'] != 'hold' for x in arms.values()): return dict(skill='parallel', phase='push', arms=arms)
                return self.step(obs)
            if self.sub == 'approach':
                self.sub = 'close'; return self.step(obs)
            if self.sub == 'down':
                n = max(1, int(math.ceil((max(self.dist.values()) + P['push_back']) / P['push_step'])))
                for a in ('left', 'right'):
                    st = self.start[a]; en = st + (self.dist[a] + P['push_back']) * self.u
                    z = self.z
                    if self.adapt_z:
                        z = max(self.z, float(S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[2]))
                    self.ways[a] = [S.wrist_pose_for_tcp(list(st + (en - st) * (k + 1) / n) + [z], self.q[a]) for k in range(n)]
                self.sub = 'push'; return self.step(obs)
            if self.sub == 'push':
                for a in ('left', 'right'):
                    tcp = S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float)); self.ways[a] = [S.wrist_pose_for_tcp(tcp + [0, 0, 0.08], self.q[a])]
                self.sub = 'up'; return self.step(obs)
            self.sub = 'open'
        if self.sub == 'open':
            if any(float(obs['state'][f'{a}_ee_joint_state'][0]) < 0.9 for a in ('left', 'right')):
                return dict(skill='parallel', phase='release', arms={a: dict(skill='gripper', arm=a, phase='release', gripper=1., steps=int(P['open_steps'])) for a in ('left', 'right')})
            return self.finish(True)
        return dict(skill='hold', arm='left', phase='hold', steps=4)


class Home(Skill):
    """Both arms back to their initial poses with grippers open (many tasks require it for success)."""
    name = 'home'

    def __init__(self, initial, arms=('left', 'right'), max_calls=None):
        super().__init__(arms[0] if len(arms) == 1 else 'left'); self.initial = initial; self.ways = None; self.stalls = {}
        self.arms = tuple(arms); self.max_calls = max_calls

    def step(self, obs):
        self.calls += 1
        if self.calls > (self.max_calls or P['stage_limit'] * 2): return self.finish(False, reason='home did not converge')
        if self.ways is None:
            self.ways = {}
            for a in self.arms:
                pose = np.asarray(obs['state'][f'{a}_ee_pose'], float); t = np.asarray(self.initial[a], float)
                zt = max(pose[2] + 0.03, t[2] + 0.13); mid = np.r_[t[0], t[1] + 0.25, t[2] + 0.13]
                self.ways[a] = [np.r_[pose[:2], zt, pose[3:]], np.r_[mid, pose[3:]], np.r_[mid, t[3:]], np.r_[t[:2], t[2] + 0.13, t[3:]], t] \
                    if not _reached(pose, t, tol=0.03, ang=8.) else [t]
        arms = {}
        for a in self.arms:
            pose = np.asarray(obs['state'][f'{a}_ee_pose'], float); w = self.ways[a]
            while len(w) > 1 and _reached(pose, w[0], tol=0.02, ang=8.): w.pop(0)
            last, n = self.stalls.get(a, (None, 0))
            n = n + 1 if (last is not None and np.linalg.norm(pose[:3] - last[:3]) < 0.002 and S.angle_between(pose[3:], last[3:]) < math.radians(1.)) else 0
            self.stalls[a] = (pose.copy(), n)
            if n >= 3 and len(w) > 1: w.pop(0); self.stalls[a] = (pose.copy(), 0)
            t = w[0]
            if len(w) == 1 and _reached(pose, t, tol=0.03, ang=8.) and float(obs['state'][f'{a}_ee_joint_state'][0]) > 0.9:
                arms[a] = dict(skill='hold', arm=a, phase='home', steps=4)
            else: arms[a] = _move(a, pose, t, 'home', gripper=1., step_size=P['fast_step'])
        if all(x['skill'] == 'hold' for x in arms.values()): return self.finish(True)
        if len(self.arms) == 1: return arms[self.arms[0]]
        return dict(skill='parallel', phase='home', arms=arms)
