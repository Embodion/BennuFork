import math
import numpy as np
from .controller import ActionError, slerp, PROFILE_GAIN
from .rigid import rotation
from . import scene as S

DEFAULTS = dict(
    standoff=0.07,
    hover=0.06,
    lift=0.05,
    close_steps=10, open_steps=8,
    pose_tol=0.008, ang_tol=4., fast_step=0.02, carry_step=0.011, slow_step=0.008,
    reach_limit=0.47, pad_margin=0.008, pad_cover=0.035, min_tcp_above_table=0.012, psi_easy=50.,
    place_clearance=0.006,
    basket_clearance=0.012,
    carry_clear=0.04,
    carry_near=0.15,
    transit_tcp_z=0.86,
    slot_margin=0.02,
    wall=0.012,
    pivot_clear=0.045,
    missing_wait=400,
    handover_keepout=0.20,
    clear_view_tcp=(0.45, -0.25, 0.92),
    disturb_radius=0.15,
    early_stage=True,
    smooth_items=(),
    max_band=0.025,
    sync_open=0.85, sync_wait=250,
    handover_right_reach=0.41,
    pick_keepout=0.16,
    handover_min_gap=0.008,
    handover_margin=0.02,
    stage_limit=22, retreat_up=0.03, min_fingers=0.003,
    wait_steps=600,
    handed_keepout=0.,
    arm_clear=0.14,
    far_dist=0.34,
    left_max_dist=0.42,
    left_max_x=0.15,
    left_max_x_shared=0.02,
    far_psi=30.,
    min_contact=0.008,
    wait_fine=0.,
    fast_home=0.,
    resched_now=0.,
    carry_fast=0.,
    approach_fast=0.,
    sync_watch=0.,
    left_first=0.,
)

def _f(cfg, k, v):
    x = cfg.get(k, v)
    if isinstance(v, tuple): return tuple((t if isinstance(t, str) else float(t)) for t in x)
    if isinstance(v, bool): return bool(x)
    if isinstance(v, int) and not isinstance(v, bool): return int(x)
    return float(x)

def _move(arm, pose, target, phase, gripper=None, steps=10, step_size=None, rot_step=None, max_steps=25, max_rot=45., max_len=.25, smooth=False):
    delta = np.asarray(target[:3], float) - pose[:3]; n = np.linalg.norm(delta)
    q1 = np.asarray(target[3:], float); ang = S.angle_between(pose[3:], q1)
    k = max_steps - 0.5; gain = 1.5 if smooth else PROFILE_GAIN
    max_len = min(max_len, k / gain * (step_size if step_size is not None else .006)); max_ang = math.radians(min(max_rot, k / gain * (rot_step if rot_step is not None else 3.)))
    frac = min(1., max_len / n if n > 1e-9 else 1., max_ang / ang if ang > 1e-9 else 1.)
    if frac < 1.: delta = delta * frac; q1 = slerp(pose[3:], q1, frac)
    out = dict(skill='move_delta', arm=arm, phase=phase, delta_xyz=delta.tolist(), target_quaternion=[float(x) for x in q1], steps=int(steps))
    if gripper is not None: out['gripper'] = float(gripper)
    if step_size is not None or rot_step is not None or smooth:
        out['executor'] = {}
        if step_size is not None: out['executor']['translation_step'] = float(step_size)
        if rot_step is not None: out['executor']['rotation_step_degrees'] = float(rot_step)
        if smooth: out['executor']['smooth'] = True
    return out

def _hold(arm, phase, steps=4): return dict(skill='hold', arm=arm, phase=phase, steps=int(steps))

def _chunk_steps(prop, state):
    if prop.get('skill') != 'move_delta': return int(prop.get('steps', 4))
    ex = prop.get('executor', {}) or {}; ts = float(ex.get('translation_step', .006)); rs = float(ex.get('rotation_step_degrees', 3.))
    d = np.linalg.norm(np.asarray(prop.get('delta_xyz', [0, 0, 0]), float))
    q0 = np.asarray(state[prop['arm'] + '_ee_pose'], float)[3:]; ang = math.degrees(S.angle_between(q0, np.asarray(prop.get('target_quaternion', q0), float)))
    return max(int(prop.get('steps', 10)), int(math.ceil(PROFILE_GAIN * d / ts)), int(math.ceil(PROFILE_GAIN * ang / rs)))

def _inside(xy, o):
    c, axes, half = S.obb_world(o['position'], o['quaternion_wxyz'], o['bbox']); e = S.world_extent(axes, half)
    return abs(xy[0] - c[0]) < e[0] and abs(xy[1] - c[1]) < e[1]

def _fingers(snap, arm, opening):
    mf = (snap.get('measured_grippers') or {}).get(arm, {}).get('measured_finger_joint_positions')
    if mf: return mf
    return None if opening is None else [0.044 * float(opening)] * 2

def _centre(o):
    c, axes, half = S.obb_world(o['position'], o['quaternion_wxyz'], o['bbox']); return c

def _rect(o, centre_xy=None):
    """World-frame 2D rectangle (centre, two unit axes, two half extents) of an object's OBB footprint: the two local
    axes with the largest horizontal projection span the rectangle, the third axis' projection widens it."""
    c, axes, half = S.obb_world(o['position'], o['quaternion_wxyz'], o['bbox'])
    cols = sorted(range(3), key=lambda k: -np.linalg.norm(axes[:2, k]))
    k1, k2, k3 = cols
    a1 = axes[:2, k1]; n1 = np.linalg.norm(a1); u1 = a1 / max(n1, 1e-9)
    u2 = np.array([-u1[1], u1[0]])
    a2 = axes[:2, k2]; a3 = axes[:2, k3]
    h1 = half[k1] * n1 + abs(np.dot(a2, u1)) * half[k2] + abs(np.dot(a3, u1)) * half[k3]
    h2 = abs(np.dot(a2, u2)) * half[k2] + abs(np.dot(a3, u2)) * half[k3]
    cen = np.asarray(c[:2] if centre_xy is None else centre_xy, float)
    return cen, (u1, u2), (float(h1), float(h2))

def _rect_gap(a, a_centre_xy, b):
    """Largest separation (negative = overlap depth) between two footprint rectangles along their four edge normals."""
    ca, (ua1, ua2), (ha1, ha2) = _rect(a, a_centre_xy); cb, (ub1, ub2), (hb1, hb2) = _rect(b)
    best = -1.
    for n in (ua1, ua2, ub1, ub2):
        ra = abs(np.dot(ua1, n)) * ha1 + abs(np.dot(ua2, n)) * ha2; rb = abs(np.dot(ub1, n)) * hb1 + abs(np.dot(ub2, n)) * hb2
        best = max(best, abs(np.dot(cb - ca, n)) - ra - rb)
    return float(best)


class ItemRunner:
    """Pick-and-place of one object with one arm: plan -> pre -> approach -> close -> lift -> settle -> carry -> lower ->
    release -> retreat. kind 'basket' (into basket0) or 'handover' (onto the hand-over spot)."""
    def __init__(self, parent, label, arm, kind):
        self.P = parent; self.p = parent.p; self.label = label; self.arm = arm; self.kind = kind
        self.sub = 'plan'; self.calls = 0; self.done = False; self.failure = None
        self.g = None; self.q = None; self.tcp = None; self.pre = None; self.place = None; self.way = []; self.opening = None
        self.offset = None; self.offset_c = None; self.bottom_off = None; self.z_close = None; self.closed_once = False; self.retry = 0
        self.psi_flips = 0; self.flip_pending = False; self.alt = []; self.stall = [None, 0]; self.released = False; self.shrinks = 0

    def _adv(self, sub, step):
        self.P.events.append(dict(step=step, item=self.label, arm=self.arm, **{'from': self.sub, 'to': sub})); self.sub = sub; self.calls = 0

    def _finish(self, step, failure=None):
        self.done = True; self.failure = failure
        if failure:
            self.P.failures.append(f'{self.label}/{self.kind}: {failure}'); self.P.failure = '; '.join(self.P.failures)
            self.P.events.append(dict(step=step, item=self.label, arm=self.arm, failed=failure))
        elif self.kind == 'basket': self.P.placed.append(self.label)

    def _reached(self, pose, target, tol=None, ang=None):
        tol = self.p['pose_tol'] if tol is None else tol; ang = self.p['ang_tol'] if ang is None else ang
        return np.linalg.norm(pose[:3] - target[:3]) < tol and math.degrees(S.angle_between(pose[3:], target[3:])) < ang

    def _regrasp(self, step, p, reason):
        """A grasp that produced no object: shift the grasp a little and try again (at most twice)."""
        self.retry += 1; self.closed_once = False
        d = np.array([0., 0., -0.006]) if self.retry == 1 else np.array([0., 0., 0.006])
        self.tcp = self.tcp + d; self.pre = self.tcp - p['standoff'] * S.approach_axis(self.q)
        self.P.events.append(dict(step=step, item=self.label, regrasp=reason, retry=self.retry, tcp=np.round(self.tcp, 3).tolist()))
        self._adv('pre', step)
        return _move(self.arm, np.asarray(self.P.obs['state'][f'{self.arm}_ee_pose'], float), self._wrist(self.pre, self.q), 'recover', gripper=1., steps=8, step_size=p['fast_step'])

    def _stalled(self, pose, moving, step, target=None):
        last, n = self.stall
        if not moving: self.stall = [pose.copy(), 0]; return False
        if last is not None:
            moved = np.linalg.norm(pose[:3] - last[:3]); turned = S.angle_between(pose[3:], last[3:])
            small = moved < 0.0015 and turned < math.radians(1.)
            if target is not None and not small:
                want = min(0.12, np.linalg.norm(np.asarray(target[:3], float) - last[:3]))
                small = want > 0.02 and moved < 0.15 * want
            n = n + 1 if small else 0
        self.stall = [pose.copy(), n]
        if n >= 3:
            self.P.events.append(dict(step=step, stalled=self.arm, item=self.label, wrist=pose[:3].round(3).tolist(), reach=round(S.wrist_reach(self.arm, pose[:3]), 3)))
            self.stall = [pose.copy(), 0]; return True
        return False

    def _wrist(self, tcp, q): return S.wrist_pose_for_tcp(tcp, q)

    def plan(self, snap, step):
        p = self.p; name = self.label; arm = self.arm; obj = snap['objects'].get(name)
        if obj is None: return f'{name} not observed'
        if self.kind == 'basket':
            xy, rim = self.P.basket_slot(snap, obj); support_z = rim; clear = p['basket_clearance']
            g = self.P.grasp_for(obj, arm, np.r_[xy, rim + 0.06], attempt=self.retry + 1)
        else:
            xy, ok = self.P.handover_spot(snap, name)
            if not ok: return 'no free hand-over spot'
            support_z = S.TABLE_Z; clear = p['place_clearance']
            g = self.P.grasp_for(obj, arm, np.r_[xy, S.TABLE_Z + 0.06], attempt=self.retry + 1)
        if not g['ok']: return g['reason']
        self.g = g; self.q = S.grasp_quaternion(g['psi'], g['theta'])
        self.alt = [(a['psi'], a['theta']) for a in g.get('alternatives', [])]
        self.tcp = np.asarray(g['tcp'], float); self.pre = self.tcp - p['standoff'] * S.approach_axis(self.q)
        self.place = dict(xy=xy, support_z=support_z, clear=clear)
        self.P.events.append(dict(step=step, item=name, kind=self.kind, arm=arm, grasp=g['reason'], tcp=self.tcp.round(3).tolist(), place=np.round(xy, 3).tolist(),
                                  support_z=round(support_z, 3), pre_reach=round(S.wrist_reach(arm, S.wrist_from_tcp(self.pre, self.q)), 3)))
        return None

    def _lost(self, snap, arm, step, phase, p):
        mf = _fingers(snap, arm, self.opening)
        waiting = getattr(self, 'drop_wait', None) is not None
        if not waiting and (not mf or max(mf) >= p['min_fingers']):
            if mf: self.held_tcp = getattr(self, 'tcp_now', None)
            return False
        if not waiting: self.P.events.append(dict(step=step, item=self.label, lost_in=phase, measured=[round(float(v), 4) for v in mf]))
        tcp = getattr(self, 'held_tcp', None)
        held_over = tcp is not None and _inside(tcp[:2], self.P.snap['objects']['basket0'])
        now = getattr(self, 'tcp_now', None)
        if self.kind == 'basket' and phase in ('carry', 'lower') and not held_over and now is not None and _inside(now[:2], self.P.snap['objects']['basket0']):
            if getattr(self, 'drop_wait', None) is None:
                self.drop_wait = step; self.P.events.append(dict(step=step, item=self.label, drop_wait=True))
                return 'wait'
            held_over = self.P.not_on_table(self.label, step, path=(now if tcp is None else tcp, now))
            self.P.events.append(dict(step=step, item=self.label, ambiguous_drop=True, judged_in_basket=bool(held_over)))
            tcp = now
        if self.kind == 'basket' and phase in ('carry', 'lower') and held_over:
            self.P.events.append(dict(step=step, item=self.label, dropped_into_basket=True)); self.P.sync_since = step
            self.P.on_dropped_into_basket(self.label, tcp, step)
            self._finish(step); return True
        self._finish(step, f'object lost during {phase}'); return True

    def _smooth(self, obj):
        """Gentler (smoothstep) motion while holding an object listed in smooth_items."""
        return bool(obj is not None and (obj.get('model') or {}).get('name') in self.p['smooth_items'])

    def _pre_reach(self, arm):
        return S.wrist_reach(arm, S.wrist_from_tcp(self.pre, self.q))

    def _place_tcp(self):
        off = self.offset_c if self.offset_c is not None else self.offset; xy = self.place['xy'] - off[:2]
        z = self.place['support_z'] - self.bottom_off + self.place['clear']
        z = max(z, self.place['support_z'] + self.p['min_tcp_above_table'] + 0.004)
        return np.array([xy[0], xy[1], z])

    def _shrink_way(self, pose, step):
        """A carry/free waypoint the arm cannot reach: pull it in (a fraction of the remaining horizontal step, lower z)
        and retry; the arm loses some path quality but keeps the object."""
        self.shrinks += 1; tcp = S.tcp_position(pose); w = self.way[0]
        d = np.asarray(w[:3], float) - tcp
        new = np.r_[tcp[:2] + 0.6 * d[:2], tcp[2] + 0.6 * d[2], w[3:]]
        self.way = [new] + list(self.way[1:]); self.stall = [pose.copy(), 0]
        self.P.events.append(dict(step=step, item=self.label, waypoint_shrunk=new[:3].round(3).tolist(), reach=round(S.wrist_reach(self.arm, new[:3]), 3), shrink=self.shrinks))
        return True

    def _set_carry(self, tcp_now, step):
        p = self.p; final = self._place_tcp()
        over = self.P.corridor_top(tcp_now[:2], final[:2], self.label) - S.TABLE_Z + 0.025
        pivot = p['pivot_clear'] if self.kind == 'handover' and self.g is not None and self.g.get('theta', 90.) < 70. and over > p['carry_clear'] else 0.
        clear = max(p['carry_clear'], over + pivot)
        z_low = S.TABLE_Z + clear - self.bottom_off; z_hi = final[2] + 0.03
        z_low = max(z_low, min(tcp_now[2], z_hi))
        if self.kind == 'basket':
            z_low = max(z_low, z_hi)
        d = final[:2] - tcp_now[:2]; n = float(np.linalg.norm(d)); way = []
        if n > p['carry_near'] + 0.02:
            mid = tcp_now[:2] + d * (n - p['carry_near']) / n
            way.append(np.r_[mid[0], mid[1], z_low, self.q])
        last_from = way[-1][:2] if way else tcp_now[:2]
        blocked = self.kind == 'handover' and self.P.corridor_top(last_from, final[:2], self.label, width=0.06) > z_hi + self.bottom_off - 0.01
        way.append(np.r_[final[0], final[1], max(z_hi, z_low) if blocked else max(z_hi, z_low if n <= p['carry_near'] + 0.02 else z_hi), self.q])
        self.way = way
        self.P.events.append(dict(step=step, item=self.label, carry=[w[:3].round(3).tolist() for w in self.way], final=final.round(3).tolist(),
                                  place_reach=round(S.wrist_reach(self.arm, S.wrist_from_tcp(final, self.q)), 3)))

    def step(self, step, state, snap):
        p = self.p
        arm = self.arm
        name = self.label
        pose = np.asarray(state[f'{arm}_ee_pose'], float)
        tcp = S.tcp_position(pose)
        opening = float(state[f'{arm}_ee_joint_state'][0])
        obj = snap['objects'].get(name)
        self.opening = opening
        self.tcp_now = tcp
        self.calls += 1
        if self.calls > p['stage_limit'] and self.sub != 'plan':
            if self.sub == 'lower' and self.kind == 'handover':
                self.P.events.append(dict(step=step, item=name, lower_budget_release=True))
                self.calls = 0
                self._adv('release', step)
            else:
                self._finish(step, f'stage {self.sub} did not converge')
                return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=int(p['open_steps'])) if self.sub in ('carry', 'lower') else None
        if self.sub == 'plan':
            err = self.plan(snap, step)
            if err:
                self._finish(step, err)
                return None
            self._adv('pre', step)
        if self.sub == 'pre':
            if self.flip_pending:
                self.flip_pending = False
                self.psi_flips += 1
                if self.alt:
                    self.g['psi'], self.g['theta'] = self.alt.pop(0)
                    self.P.events.append(dict(step=step, item=name, alt_grasp=[self.g['psi'], self.g['theta']], reach=round(self._pre_reach(arm), 3)))
                else:
                    self.g['psi'] = float(self.g['psi'] + 180.0 if self.g['psi'] <= 0 else self.g['psi'] - 180.0)
                    self.P.events.append(dict(step=step, item=name, psi_flipped=self.g['psi'], reach=round(self._pre_reach(arm), 3)))
                self.q = S.grasp_quaternion(self.g['psi'], self.g['theta'])
                self.pre = self.tcp - p['standoff'] * S.approach_axis(self.q)
                self.way = []
                self.stall = [None, 0]
            if not self.way:
                goal = self._wrist(self.pre, self.q)
                drop = 0.145 * max(abs(S.approach_axis(self.q)[2]), abs(S.approach_axis(pose[3:])[2]))
                zt = max(p['transit_tcp_z'] + drop, goal[2])
                self.way = [np.r_[goal[0], goal[1], zt, goal[3:]], goal] if pose[2] < zt - 0.03 else [goal]
            target = self.way[0]
            if not self._reached(pose, target, tol=0.012 if len(self.way) > 1 else 0.01, ang=6.0):
                if self._stalled(pose, True, step, target):
                    if len(self.way) > 1:
                        self.way = self.way[1:]
                        self.P.events.append(dict(step=step, item=name, transit_skipped=True))
                    elif self.psi_flips < 1 + len(self.alt):
                        self.flip_pending = True
                        return self.step(step, state, snap)
                    else:
                        self._finish(step, f'pregrasp unreachable (reach {S.wrist_reach(arm, target[:3]):.2f})')
                        return None
                return _move(arm, pose, target, 'approach', gripper=self.g.get('jaw_cmd', 1.0), steps=8, step_size=p['fast_step'], rot_step=9.0)
            self._stalled(pose, False, step)
            self.way.pop(0)
            if self.way:
                return self.step(step, state, snap)
            self._adv('approach', step)
        if self.sub == 'approach':
            target = self._wrist(self.tcp, self.q)
            if not self._reached(pose, target, tol=0.006):
                if self._stalled(pose, True, step, target):
                    if self._reached(pose, target, tol=p.get('approach_near', 0.015), ang=6.0):
                        self.P.events.append(dict(step=step, item=name, approach_near=round(float(np.linalg.norm(pose[:3] - target[:3])), 4)))
                        self._stalled(pose, False, step)
                        self._adv('close', step)
                        return self.step(step, state, snap)
                    if self.psi_flips < 1 + len(self.alt):
                        self.flip_pending = True
                        self._adv('pre', step)
                        return self.step(step, state, snap)
                    self._finish(step, 'grasp pose unreachable')
                    return None
                return _move(arm, pose, target, 'approach', gripper=self.g.get('jaw_cmd', 1.0), steps=6, step_size=p['approach_fast'] if p['approach_fast'] > 0 else p['slow_step'])
            self._stalled(pose, False, step)
            self._adv('close', step)
        if self.sub == 'close':
            if not self.closed_once and self.P.sync_pending(step):
                return _hold(arm, 'hold', 4)
            if not self.closed_once:
                self.closed_once = True
                return dict(skill='gripper', arm=arm, phase='grasp', gripper=0.0, steps=int(p['close_steps']))
            self.offset = np.asarray(obj['position'], float) - tcp
            c, axes, half = S.obb_world(obj['position'], obj['quaternion_wxyz'], obj['bbox'])
            self.offset_c = c - tcp
            self.bottom_off = float(c[2] - S.world_extent(axes, half)[2] - tcp[2])
            self.z_close = float(obj['position'][2])
            fingers = _fingers(snap, arm, opening)
            self.P.events.append(dict(step=step, item=name, closed=True, opening=round(opening, 3), fingers=fingers, offset=self.offset.round(3).tolist(), bottom_off=round(self.bottom_off, 3)))
            if fingers and max(fingers) < p['min_fingers']:
                self.P.on_empty_grasp(name)
                if self.retry < 2:
                    return self._regrasp(step, p, 'fingers closed on nothing')
                self._finish(step, 'fingers closed on nothing repeatedly')
                return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=int(p['open_steps']))
            for l, o in snap['objects'].items():
                if o is None or l == name or 'basket' in l or (l in self.P.placed):
                    continue
                if np.linalg.norm(_centre(o)[:2] - tcp[:2]) < self.p['disturb_radius']:
                    self.P.on_disturbed(l)
            self.way = [np.r_[tcp + [0, 0, p['lift']], self.q]]
            self._adv('lift', step)
        if self.sub == 'lift':
            if self._lost(snap, arm, step, 'lift', p):
                return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=int(p['open_steps']))
            target = self._wrist(self.way[0][:3], self.q)
            if not self._reached(pose, target, tol=0.008):
                return _move(arm, pose, target, 'lift', gripper=0.0, steps=4, step_size=p['slow_step'], smooth=self._smooth(obj))
            rise = 1.0
            self.P.events.append(dict(step=step, item=name, rise=round(rise, 4)))
            if rise < 0.02:
                if self.retry < 1:
                    self.retry += 1
                    self.closed_once = False
                    self.P.events.append(dict(step=step, item=name, regrasp=True))
                    self._adv('pre', step)
                    return _move(arm, pose, self._wrist(self.pre, self.q), 'recover', gripper=1.0, steps=8, step_size=p['fast_step'])
                self._finish(step, f'not lifted (rise {rise:.3f})')
                return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=int(p['open_steps']))
            self._set_carry(tcp, step)
            self._adv('settle', step)
        if self.sub == 'settle':
            if self.kind == 'handover' and self.place is not None and self.P.spot_busy(self.place['xy']):
                self.calls = 0
                return dict(skill='move_delta', arm=arm, phase='lift', delta_xyz=[0.0, 0.0, 0.0], gripper=0.0, steps=4)
            self._adv('carry', step)
            return dict(skill='move_delta', arm=arm, phase='lift', delta_xyz=[0.0, 0.0, 0.0], gripper=0.0, steps=3)
        if self.sub == 'carry':
            if self._lost(snap, arm, step, 'carry', p):
                return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=int(p['open_steps']))
            target = self._wrist(self.way[0][:3], self.q)
            if not self._reached(pose, target, tol=0.01, ang=5.0):
                if self._stalled(pose, True, step, target):
                    if self.shrinks < 2 and self._shrink_way(pose, step):
                        return self.step(step, state, snap)
                    self._finish(step, f'carry waypoint unreachable (reach {S.wrist_reach(arm, target[:3]):.2f})')
                    return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=int(p['open_steps']))
                cs = p['carry_fast'] if self.kind == 'basket' and p['carry_fast'] > 0 else p['carry_step']
                return _move(arm, pose, target, 'carry', gripper=0.0, steps=10, step_size=cs, rot_step=6.0, max_steps=22)
            self._stalled(pose, False, step)
            self.way.pop(0)
            if self.way:
                return self.step(step, state, snap)
            self._adv('lower', step)
        if self.sub == 'lower':
            if self._lost(snap, arm, step, 'lower', p):
                return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=int(p['open_steps']))
            final = self._place_tcp()
            target = self._wrist(final, self.q)
            if not self._reached(pose, target, tol=0.006, ang=5.0):
                off = self.offset_c if self.offset_c is not None else self.offset
                tcp = S.tcp_position(pose)
                if self.kind == 'handover':
                    close_enough = self.calls > 4 and np.linalg.norm(tcp[:2] + off[:2] - final[:2]) < 0.02 and (tcp[2] < final[2] + 0.05)
                else:
                    close_enough = self.calls > 6 and np.linalg.norm(tcp - final) < 0.025
                if close_enough or self._stalled(pose, True, step, target):
                    if self.kind == 'handover' or _inside(tcp[:2] + off[:2], snap['objects']['basket0']):
                        self.P.events.append(dict(step=step, item=name, lower_stalled_release=True))
                        self._adv('release', step)
                    else:
                        self._finish(step, 'place pose unreachable')
                        return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=int(p['open_steps']))
                else:
                    return _move(arm, pose, target, 'place', gripper=0.0, steps=6, step_size=p['slow_step'], smooth=self._smooth(obj))
            if self.sub == 'lower':
                self._stalled(pose, False, step)
                self._adv('release', step)
        if self.sub == 'release':
            if opening < 0.9:
                if self.kind == 'basket':
                    lost = [l for l in self.P.placed if not self.P.in_basket(snap, l)]
                    if lost:
                        self.P.events.append(dict(step=step, item=name, hold_release=True, lost=lost))
                        return dict(skill='gripper', arm=arm, phase='grasp', gripper=0.0, steps=4)
                return dict(skill='gripper', arm=arm, phase='release', gripper=1.0, steps=int(p['open_steps']))
            up = p['retreat_up'] if self.kind == 'basket' else 0.08
            self.way = [np.r_[S.tcp_position(pose) + [0, 0, up], self.q]]
            self.released = True
            self.P.events.append(dict(step=step, item=name, released=True, obj=np.round(obj['position'], 3).tolist(), in_basket=self.P.in_basket(snap, name)))
            if self.kind == 'basket':
                self.P.sync_since = step
            else:
                rel = S.tcp_position(pose)[:2]
                for l, o in snap['objects'].items():
                    if o is None or l == name or 'basket' in l or (l in self.P.placed):
                        continue
                    if np.linalg.norm(_centre(o)[:2] - rel) < self.p['disturb_radius']:
                        self.P.on_disturbed(l)
            self.P.on_placed(name, S.tcp_position(pose) + self.offset, self.q, step)
            self._adv('retreat', step)
        if self.sub == 'retreat':
            target = self._wrist(self.way[0][:3], self.q)
            if not self._reached(pose, target, tol=0.012, ang=6.0):
                if self._stalled(pose, True, step, target):
                    if self.shrinks < 1 and self._shrink_way(pose, step):
                        return self.step(step, state, snap)
                    self.P.events.append(dict(step=step, item=name, retreat_give_up=True))
                    self._finish(step)
                    return None
                return _move(arm, pose, target, 'retreat', steps=4, step_size=p['fast_step'])
            if self.kind == 'basket' and (not self.P.in_basket(snap, name)):
                self._finish(step, 'released object is not inside basket0')
                return None
            self._finish(step)
            return None
        return _hold(arm, 'hold')


class HomeRunner:
    """Open the gripper and return one arm to its initial pose."""
    def __init__(self, parent, arm, tol=0.03, ang=8.):
        self.P = parent; self.arm = arm; self.tol = tol; self.ang = ang; self.done = False; self.calls = 0; self.kind = 'home'; self.label = 'home'; self.sub = 'home'
    def step(self, step, state, snap=None):
        self.calls += 1
        if self.P.initial is None or self.P.initial.get(self.arm) is None or self.calls > self.P.p['stage_limit']: self.done = True; return None
        pose = np.asarray(state[f'{self.arm}_ee_pose'], float); target = np.asarray(self.P.initial[self.arm], float)
        if np.linalg.norm(pose[:3] - target[:3]) < self.tol and math.degrees(S.angle_between(pose[3:], target[3:])) < math.radians(self.ang) * 180 / math.pi and float(state[f'{self.arm}_ee_joint_state'][0]) > 0.9:
            self.done = True; return None
        if self.P.p['fast_home'] > 0.5: return _move(self.arm, pose, target, 'home', gripper=1., steps=8, step_size=self.P.p['fast_step'], rot_step=9., max_rot=45., max_len=0.25)
        return _move(self.arm, pose, target, 'home', gripper=1., steps=8, step_size=0.015, rot_step=6., max_rot=25., max_len=0.15)


class ScriptedSorting:
    def __init__(self, cfg):
        self.p = {k: _f(cfg, k, v) for k, v in DEFAULTS.items()}
        self.order = None; self.placed = []; self.sub = 'wait'
        self.events = []; self.failures = []; self.failure = None; self.done = False
        self.runners = dict(left=None, right=None); self.initial = None; self.demo_done_step = None
        self.handed = {}
        self.handed_checked = {}; self.obs = None; self.snap = None; self.staged_fail = {}; self.pre_pos = {}; self.retry_after = {}
        self.stale_calls = {}; self.hk_logged = set()
        self.refresh = set()
        self.missing_since = {}; self.missing_seen = {}; self.disturbed = set(); self.cleared_view = set()
        self.sync_since = None
        self.attempts = {}

    @property
    def item(self):
        r = self.runners['left'] or self.runners['right']
        return None if r is None else dict(label=r.label, arm=r.arm, kind=r.kind)
    @property
    def label(self): return self.item['label'] if self.item else '-'

    def runner_for(self, arm): return self.runners.get(arm)

    def context(self):
        stage = ','.join(f"{a}:{r.label}:{r.kind}:{r.sub}" for a, r in self.runners.items() if r is not None) or self.sub
        return dict(stage=stage, order=self.order, placed=self.placed, failure=self.failure, failures=self.failures, events=self.events[-15:], demo_done_step=self.demo_done_step)

    def in_basket(self, snap, label):
        pred = (snap.get('official_predicates') or {}).get(f'{label}_in_basket0')
        if pred in (0.0, 1.0): return pred == 1.0
        o = snap['objects'].get(label); b = snap['objects'].get('basket0')
        return bool(o and b and _inside(_centre(o)[:2], b))

    def planner(self):
        """Grasp planner over an object estimate. Asset modes plan on the model mesh; the obsd subclass overrides this with
        an observed-point-cloud planner (imported lazily so the obsd runtime never loads the mesh module)."""
        import importlib
        if type(self).__name__.startswith('Obsd'): raise RuntimeError('obsd must plan on the observed cloud, not the mesh')
        return importlib.import_module(__package__ + '.grasps').plan_grasp

    def grasp_for(self, obj, arm, place_tcp, attempt=1):
        """Grasp for one arm. Far from the shoulder (horizontal distance > far_dist) the wrist must stay nearly in line
        with the arm (|psi| <= far_psi) and the hand pitched toward the robot (theta <= 75): yawed hands stall the IK
        there (runs s7/s8)."""
        p = self.p; c = _centre(obj)
        far = float(np.hypot(c[0] - S.SHOULDER[arm][0], c[1] - S.SHOULDER[arm][1])) > p['far_dist']
        psis = tuple(x for x in (0., 15., -15., 30., -30.) if abs(x) <= p['far_psi']) if far else (0., 15., -15., 30., -30., 45., -45., 60., -60., 75., -75., 90.)
        thetas_a = (75., 60.) if far else (90., 75.)
        q2 = dict(p)
        if attempt > 1:
            lo, hi = (0.016, 0.030) if attempt == 2 else (0.022, 0.040)
            q2['min_tcp_above_table'] = lo if attempt == 2 else p['min_tcp_above_table']
            q2['min_width'] = p['min_width']
            if attempt >= 3: q2['pad_margin'] = max(0.006, p['pad_margin'] - 0.002)
        marg = 0.004 if attempt < 3 else 0.006
        for cap in (S.TABLE_Z + p['max_band'], None):
            plan_grasp = self.planner()
            g = plan_grasp(obj, q2, arm, place=dict(tcp=place_tcp), psis=psis, thetas=thetas_a, max_z=cap)
            if not g['ok']: g = plan_grasp(obj, q2, arm, place=dict(tcp=place_tcp), psis=psis, thetas=(90., 75., 60.), pad_margin=marg, max_z=cap)
            if not g['ok']: g = plan_grasp(obj, q2, arm, place=dict(tcp=place_tcp), psis=psis, thetas=(60., 45.), pad_margin=marg, max_z=cap)
            if not g['ok'] and far:
                g = plan_grasp(obj, q2, arm, place=dict(tcp=place_tcp), thetas=(90., 75., 60.), pad_margin=marg, max_z=cap)
            if g['ok']: return g
        return g

    def basket_slot(self, snap, obj):
        """Drop point (world xy, for the object's OBB centre) inside basket0 and the rim height. The object's horizontal
        extent (any yaw) must stay slot_margin inside the inner walls; nearest free slot to the left shoulder."""
        p = self.p; b = snap['objects']['basket0']; c, axes, half = S.obb_world(b['position'], b['quaternion_wxyz'], b['bbox']); e = S.world_extent(axes, half)
        rim = float(c[2] + e[2]); inner = e[:2] - p['wall']
        _, oaxes, ohalf = S.obb_world(obj['position'], obj['quaternion_wxyz'], obj['bbox']); oe = S.world_extent(oaxes, ohalf)
        r = float(np.hypot(oe[0], oe[1]))
        lim = np.maximum(inner - p['slot_margin'] - r, 0.)
        ys = [c[1] - lim[1], c[1] - lim[1] / 2, c[1], c[1] + lim[1] / 2, c[1] + lim[1]]; xs = [c[0], c[0] + lim[0], c[0] - lim[0]]
        slots = [(x, y) for y in ys for x in xs]
        taken = [_centre(snap['objects'][l]) for l in self.placed if snap['objects'].get(l)]
        rad = [float(np.hypot(*S.world_extent(*S.obb_world(snap['objects'][l]['position'], snap['objects'][l]['quaternion_wxyz'], snap['objects'][l]['bbox'])[1:])[:2])) for l in self.placed if snap['objects'].get(l)]
        def clearance(s): return min([np.linalg.norm(np.asarray(s) - t[:2]) - rr for t, rr in zip(taken, rad)] + [1.])
        def reach(s): return S.wrist_reach('left', [s[0], s[1], rim + 0.06 + 0.145])
        free = [s for s in slots if clearance(s) >= r + 0.01]
        best = min(free, key=reach) if free else max(slots, key=clearance)
        return np.array(best), rim

    def corridor_top(self, a, b, label, width=0.10):
        """Highest top (world z) of any other object whose footprint comes within `width` of the segment a->b."""
        snap = self.snap; a = np.asarray(a, float); b = np.asarray(b, float); top = S.TABLE_Z
        for l, o in snap['objects'].items():
            if o is None or l == label or 'basket' in l: continue
            c, axes, half = S.obb_world(o['position'], o['quaternion_wxyz'], o['bbox']); e = S.world_extent(axes, half)
            ab = b - a; t = float(np.clip(np.dot(c[:2] - a, ab) / max(1e-9, np.dot(ab, ab)), 0., 1.)); d = float(np.linalg.norm(a + t * ab - c[:2]))
            if d < width + float(np.hypot(e[0], e[1])): top = max(top, float(c[2] + e[2]))
        return top

    def handover_spot(self, snap, label):
        """Free spot both arms reach for the carried object (its yaw is kept during the carry, so its world footprint at
        the spot is known): exact rotated-rectangle separation (SAT) against every other object's footprint, prefer the
        spawn-free zone and small reach; falls back to the least-overlapping spot."""
        zone = S.HANDOVER_ZONE
        cands = [(x, y) for y in np.arange(zone[1] + 0.01, zone[3] + 0.001, 0.02) for x in np.arange(zone[0] + 0.01, zone[2] - 0.009, 0.02)]
        cands += [(x, y) for y in np.arange(-0.27, -0.02, 0.02) for x in np.arange(-0.22, 0.005, 0.02)]
        obj = snap['objects'].get(label); b = snap['objects']['basket0']
        others = [o for l, o in snap['objects'].items() if o and l != label and 'basket' not in l]
        order = list(self.order or []); due = order.index(label) if label in order else len(order)
        pending = [_centre(snap['objects'][l])[:2] for l in order[:due] if l not in self.placed and snap['objects'].get(l) is not None]
        margin = self.p['handover_margin']
        def gap(s):
            if obj is None: return 1.
            return min([_rect_gap(obj, np.asarray(s), o) for o in others] + [1.])
        def score(s):
            rl = S.wrist_reach('left', [s[0], s[1], S.TABLE_Z + 0.015]); rr = S.wrist_reach('right', [s[0], s[1], S.TABLE_Z + 0.015])
            reach_ok = rl < self.p['reach_limit'] - 0.02 and rr < self.p['reach_limit'] - 0.02 and not _inside(s, b)
            g = gap(s)
            clear = all(np.linalg.norm(np.asarray(s) - q) >= self.p['handover_keepout'] for q in pending)
            left_ok = rl < self.p['handover_right_reach']
            both = rr < self.p['handover_right_reach'] and left_ok
            return (reach_ok, g >= self.p['handover_min_gap'], both, min(g, margin), rr < self.p['handover_right_reach'], clear, -rl)
        best = max(cands, key=score); sc = score(best)
        return np.array(best), bool(sc[0] and sc[1] >= -0.01)

    def left_can(self, snap, label, right_busy=False):
        """The left arm takes an object directly only with a steep grasp (a pitched grasp far from the shoulder let an
        upright action camera pivot out of the fingers during the carry) and only inside its own workspace; while the
        right arm is working, the shared middle strip is off limits (the arms collided in run v2). Otherwise the right
        arm hands the object over first."""
        obj = snap['objects'].get(label)
        if obj is None: return True
        c = _centre(obj); d = float(np.hypot(c[0] - S.SHOULDER['left'][0], c[1] - S.SHOULDER['left'][1]))
        max_x = self.p['left_max_x_shared'] if right_busy else self.p['left_max_x']
        if d > self.p['left_max_dist'] or c[0] > max_x:
            self.events.append(dict(item=label, left_cannot=f'too far for the left arm (d {d:.2f}, x {c[0]:.2f})')); return False
        xy, rim = self.basket_slot(snap, obj)
        g = self.grasp_for(obj, 'left', np.r_[xy, rim + 0.06])
        if g['ok'] and g['theta'] < 75. and g['height'] > 0.035:
            self.events.append(dict(item=label, left_cannot=f"only a pitched grasp (theta {g['theta']:.0f}) on a {g['height']:.3f} m tall object")); return False
        if not g['ok']: self.events.append(dict(item=label, left_cannot=g['reason']))
        return g['ok']

    def sync_pending(self, step):
        if self.sync_since is None: return False
        st = getattr(self, 'obs', None) and self.obs.get('state')
        early = self.p['sync_watch'] > 0.5 and step - self.sync_since < 15
        if st is not None and not early and all(float(st[f'{a}_ee_joint_state'][0]) >= self.p['sync_open'] for a in ('left', 'right')):
            self.events.append(dict(step=step, synced_after=step - self.sync_since)); self.sync_since = None; return False
        if step - self.sync_since > self.p['sync_wait']:
            self.events.append(dict(step=step, sync_timeout=True)); self.sync_since = None; return False
        return True

    def abort_runners(self, reason):
        """Recovery after a controller exception: drop both item runners so scheduling restarts from the current state
        (idle arms go home, the item is re-scheduled). Counts as an attempt so a runner that keeps raising is given up."""
        for arm, r in self.runners.items():
            if r is not None and getattr(r, 'label', None): self.attempts[r.label] = self.attempts.get(r.label, 0) + 1
            self.runners[arm] = None
        if self.sub == 'home': self.done = True
        self.events.append(dict(aborted=reason))

    def kind_of_estimate_is_stale(self, label):
        """Hook: a perception subclass reports an estimate it could not confirm (the object must be re-found first)."""
        return False

    def on_placed(self, label, foot_tcp, grasp_q, step):
        """The controller has just released `label` with its TCP at `foot_tcp` (the object's grip offset already added, so this is the object's centre), keeping the grasp orientation."""
        return None

    def on_empty_grasp(self, label):
        """Hook: a grasp closed on nothing (perception may widen its movement gate for this object)."""
        return None

    def not_on_table(self, label, step, path=None):
        """Hook: True when the object is NOT seen on the table (it fell into basket0)."""
        return self.in_basket(self.snap, label)

    def on_dropped_into_basket(self, label, tcp, step):
        return None

    def needs_clear_view(self, label):
        """True when the head camera's view of `label` was partly blocked by the right arm at home (perception decides)."""
        return False

    def _clear_view_first(self, nxt, state, step):
        """Before the right arm's first pick of a half-hidden item: park the right hand at clear_view_tcp, re-observe
        the item from there, then plan. True = not ready yet (this decision only moves the arm / refreshes)."""
        if not self.needs_clear_view(nxt): return False
        tgt = np.asarray(self.p['clear_view_tcp'], float); rt = S.tcp_position(np.asarray(state['right_ee_pose'], float))
        if np.linalg.norm(rt - tgt) > 0.04:
            self.pre_pos['right'] = tgt; return True
        self.cleared_view.add(nxt); self.pre_pos.pop('right', None)
        self.events.append(dict(step=step, item=nxt, clear_view=True))
        self.on_before_pick(nxt, step); return True

    def on_disturbed(self, label):
        """A neighbour of a pick or put-down: re-observe it before its own pick."""
        self.disturbed.add(label)

    def on_before_pick(self, label, step):
        """Hook for perception-based subclasses: refresh the estimate of a handed-over object. Return True to re-schedule."""
        return False

    def demo_finished(self, snap, step):
        if snap.get('demo_done') is not None: return bool(snap['demo_done'])
        return step >= self.p['wait_steps']

    def remaining(self, snap):
        for l in list(self.placed):
            if not self.in_basket(snap, l): self.placed.remove(l); self.events.append(dict(replace=l))
        return [l for l in self.order if l not in self.placed]

    def schedule(self, snap, step, state):
        """Assign runners: left = next target (basket), right = pre-staged hand-over of the next unreachable target."""
        rem = self.remaining(snap)
        L, R = self.runners['left'], self.runners['right']
        if L is None:
            if not rem:
                if R is None and self.sub != 'home': self.sub = 'home'; self.runners['left'] = HomeRunner(self, 'left'); self.runners['right'] = HomeRunner(self, 'right')
                return
            nxt = rem[0]
            if self.attempts.get(nxt, 0) >= 4:
                self.events.append(dict(step=step, give_up=nxt, stop=True)); self.order = [l for l in self.order if l in self.placed]; return
            if snap['objects'].get(nxt) is None and self.missing_since.setdefault(nxt, step) > step - self.p['missing_wait']:
                if R is None and 'right' not in self.pre_pos: self.pre_pos['right'] = np.asarray(self.p['clear_view_tcp'], float)
                if step - self.missing_seen.get(nxt, -99) >= 20: self.missing_seen[nxt] = step; self.on_before_pick(nxt, step)
                return
            if snap['objects'].get(nxt) is None:
                self.events.append(dict(step=step, give_up=nxt, stop=True, reason='never observed')); self.order = [l for l in self.order if l in self.placed]; return
            if self.kind_of_estimate_is_stale(nxt):
                self.stale_calls[nxt] = self.stale_calls.get(nxt, 0) + 1
                if self.stale_calls[nxt] > 4: self.stale_calls[nxt] = 0
                else:
                    if self.stale_calls[nxt] % 2 == 0: self.on_before_pick(nxt, step)
                    return
            if nxt not in self.placed and nxt in self.retry_after and not self.kind_of_estimate_is_stale(nxt) and self.in_basket(snap, nxt):
                self.retry_after.pop(nxt); self.placed.append(nxt); self.sync_since = step
                self.events.append(dict(step=step, item=nxt, found_in_basket=True)); return
            if nxt in self.retry_after:
                pose = np.asarray(state['left_ee_pose'], float)
                if step - self.retry_after[nxt] < 60 and S.tcp_position(pose)[2] < S.TABLE_Z + 0.16: return
                self.retry_after.pop(nxt); self.handed_checked.pop(nxt, None)
                if self.on_before_pick(nxt, step): return
            being_handed = R is not None and R.kind == 'handover' and R.label == nxt
            if being_handed:
                if R.place is not None and 'left' not in self.pre_pos:
                    self.pre_pos['left'] = np.r_[R.place['xy'][0] - 0.19, R.place['xy'][1] + 0.03, S.TABLE_Z + 0.13]
                return
            if R is not None and not self.handed.get(nxt) and self.left_can(snap, nxt, right_busy=False) and not self.left_can(snap, nxt, right_busy=True):
                return
            hk = self.handed.get(nxt) and self.p['handed_keepout'] > 0.5 and R is not None and R.sub in ('carry', 'lower', 'release')
            if R is not None and R.kind == 'handover' and R.place is not None and (not self.handed.get(nxt) or hk) and snap['objects'].get(nxt) is not None \
                    and R.sub not in ('retreat',) and np.linalg.norm(_centre(snap['objects'][nxt])[:2] - np.asarray(R.place['xy'])) < self.p['handover_keepout']:
                if hk and (nxt, R.label) not in self.hk_logged:
                    self.hk_logged.add((nxt, R.label)); self.events.append(dict(step=step, item=nxt, handed_keepout_wait=R.label))
                if 'left' not in self.pre_pos: self.pre_pos['left'] = np.r_[R.place['xy'][0] - 0.19, R.place['xy'][1] + 0.03, S.TABLE_Z + 0.13]
                return
            if self.handed.get(nxt) or self.left_can(snap, nxt, right_busy=R is not None):
                obj = snap['objects'].get(nxt)
                rt = S.tcp_position(np.asarray(state['right_ee_pose'], float))
                if (self.handed.get(nxt) or nxt in self.disturbed) and obj is not None and np.linalg.norm(rt[:2] - _centre(obj)[:2]) < self.p['arm_clear']: return
                if (self.handed.get(nxt) and not self.handed_checked.get(nxt)) or nxt in self.disturbed:
                    self.handed_checked[nxt] = True; self.disturbed.discard(nxt)
                    if self.on_before_pick(nxt, step) and not self._refreshed_now(snap, nxt, step): return
                self.attempts[nxt] = self.attempts.get(nxt, 0) + 1
                self.runners['left'] = ItemRunner(self, nxt, 'left', 'basket')
            elif R is None:
                if self._clear_view_first(nxt, state, step): return
                if nxt in self.refresh or nxt in self.disturbed:
                    self.refresh.discard(nxt); self.disturbed.discard(nxt)
                    if self.on_before_pick(nxt, step) and not self._refreshed_now(snap, nxt, step): return
                self.runners['right'] = ItemRunner(self, nxt, 'right', 'handover')
            return
        lo = snap['objects'].get(L.label); lx = _centre(lo)[0] if lo is not None else 0.
        ltcp = S.tcp_position(np.asarray(state['left_ee_pose'], float))
        clear_strip = lx <= self.p['left_max_x_shared'] or ltcp[0] < self.p['left_max_x_shared'] - 0.05
        early = L.kind == 'basket' and L.sub in ('plan', 'pre', 'approach') and self.p['early_stage']
        if R is None and L.kind == 'basket' and (L.sub in ('close', 'lift', 'settle', 'carry', 'lower', 'release', 'retreat') or early) and clear_strip:
            for nxt in [l for l in rem if l != L.label]:
                if self.handed.get(nxt): continue
                if self.left_can(snap, nxt, right_busy=False): continue
                if self.staged_fail.get(nxt, 0) >= 1: continue
                if not self.handover_spot(snap, nxt)[1]: break
                no = snap['objects'].get(nxt)
                if L.sub in ('plan', 'pre', 'approach', 'close', 'lift', 'settle') and no is not None and lo is not None and np.linalg.norm(_centre(no)[:2] - _centre(lo)[:2]) < self.p['pick_keepout']: break
                if self._clear_view_first(nxt, state, step): break
                if nxt in self.disturbed:
                    self.disturbed.discard(nxt)
                    if self.on_before_pick(nxt, step): break
                self.runners['right'] = ItemRunner(self, nxt, 'right', 'handover'); break

    def _refreshed_now(self, snap, label, step):
        """resched_now=1: the pre-pick refresh is done within this decision; True = go on and start the runner now with the
        refreshed estimate (copied into this decision's snapshot) instead of losing one decision (8-20 steps of the other arm's
        chunk) per handed-over / disturbed item. Only when the estimate exists and is not stale."""
        if self.p['resched_now'] < 0.5: return False
        e = getattr(self, 'estimates', {}).get(label)
        if e is None or e.get('stale') or self.kind_of_estimate_is_stale(label): return False
        snap['objects'][label] = dict(e)
        self.events.append(dict(step=step, item=label, resched_now=True)); return True

    def spot_busy(self, xy):
        """The left arm is (about to be) working within handover_keepout of this hand-over spot."""
        L = self.runners.get('left')
        if L is None or L.kind != 'basket' or L.sub not in ('plan', 'pre', 'approach', 'close', 'lift', 'settle'): return False
        st = self.obs['state'] if self.obs else None
        lo = self.snap['objects'].get(L.label) if self.snap else None
        pts = ([_centre(lo)[:2]] if lo is not None else []) + ([S.tcp_position(np.asarray(st['left_ee_pose'], float))[:2]] if st is not None else [])
        return any(np.linalg.norm(np.asarray(p) - np.asarray(xy)) < self.p['handover_keepout'] for p in pts)

    def proposal(self, obs, step, initial, snap):
        if snap is None: raise ActionError('Scripted sorting needs an object estimate snapshot')
        state = obs['state']; self.obs = obs; self.snap = snap
        if initial and self.initial is None: self.initial = {k: (np.asarray(v, float) if v is not None else None) for k, v in initial.items()}
        if self.order is None and snap.get('target_order'): self.order = list(snap['target_order'])
        if self.sub == 'wait':
            if not self.demo_finished(snap, step):
                fine = self.p['wait_fine'] > 0.5 and step + 25 > getattr(self, 'min_wait', self.p['wait_steps'])
                return dict(skill='hold', arm='left', phase='wait', steps=5 if fine else 25)
            self.demo_done_step = step; self.events.append(dict(step=step, demo_done=True, order=self.order))
            if not self.order: self.failure = 'no demonstrated order available'; self.done = True
            self.sub = 'sort'
        if self.done: return dict(skill='hold', arm='left', phase='done', steps=10)
        if self.p['sync_watch'] > 0.5 and self.sync_since is not None and step - self.sync_since >= 15 and all(float(state[f'{a}_ee_joint_state'][0]) >= self.p['sync_open'] for a in ('left', 'right')):
            self.events.append(dict(step=step, synced_after=step - self.sync_since, sync_watch=True)); self.sync_since = None
        for _ in range(4):
            for arm in ('left', 'right'):
                r = self.runners[arm]
                if r is not None and r.done:
                    if r.kind == 'handover' and r.failure is None: self.handed[r.label] = True
                    if r.kind == 'basket' and r.failure is not None and 'not inside' not in r.failure: self.retry_after[r.label] = step; self.lift_after_fail = r.arm
                    if r.kind == 'handover' and r.failure is not None: self.attempts[r.label] = self.attempts.get(r.label, 0) + 1; self.staged_fail[r.label] = self.staged_fail.get(r.label, 0) + 1; self.refresh.add(r.label)
                    self.runners[arm] = None
                    if r.kind in ('basket', 'handover') and self.sub != 'home':
                        pass
            if self.sub == 'home':
                if all(x is None for x in self.runners.values()): self.done = True; self.events.append(dict(step=step, home=True)); return dict(skill='hold', arm='left', phase='done', steps=10)
            else: self.schedule(snap, step, state)
            props = {}
            for arm in ('left', 'right'):
                r = self.runners[arm]
                if r is not None:
                    out = r.step(step, state, snap)
                    if out is not None: props[arm] = out
                    elif r.done: continue
            for arm in ('left', 'right'):
                if arm in props or self.runners[arm] is not None or arm not in self.pre_pos: continue
                pose = np.asarray(state[f'{arm}_ee_pose'], float); q = S.grasp_quaternion(0., 90.)
                target = S.wrist_pose_for_tcp(self.pre_pos[arm], q)
                if np.linalg.norm(pose[:3] - target[:3]) > 0.02 or math.degrees(S.angle_between(pose[3:], target[3:])) > 8.:
                    props[arm] = _move(arm, pose, target, 'approach', gripper=1., steps=8, step_size=self.p['fast_step'], rot_step=9.)
            if self.runners['left'] is not None: self.pre_pos.pop('left', None)
            if self.runners['right'] is not None: self.pre_pos.pop('right', None)
            for arm in ('left', 'right'):
                if arm in props or self.runners[arm] is not None or not self.retry_after or getattr(self, 'lift_after_fail', None) != arm: continue
                pose = np.asarray(state[f'{arm}_ee_pose'], float); tcp = S.tcp_position(pose)
                if tcp[2] < S.TABLE_Z + 0.16:
                    props[arm] = _move(arm, pose, np.r_[pose[:3] + [0, 0, S.TABLE_Z + 0.17 - tcp[2]], pose[3:]], 'retreat', gripper=1., steps=8, step_size=self.p['fast_step'])
            for arm in ('left', 'right'):
                if arm in props or self.runners[arm] is not None or self.initial is None or self.initial.get(arm) is None or arm in self.pre_pos: continue
                if self.retry_after and getattr(self, 'lift_after_fail', None) == arm: continue
                pose = np.asarray(state[f'{arm}_ee_pose'], float); target = np.asarray(self.initial[arm], float)
                if float(state[f'{arm}_ee_joint_state'][0]) > 0.9 and not (np.linalg.norm(pose[:3] - target[:3]) < 0.03 and math.degrees(S.angle_between(pose[3:], target[3:])) < 8.):
                    other = 'right' if arm == 'left' else 'left'; ro = self.runners[other]
                    if self.p['fast_home'] > 0.5: props[arm] = _move(arm, pose, target, 'home', gripper=1., steps=8, step_size=self.p['fast_step'], rot_step=9., max_rot=45., max_len=0.25)
                    else: props[arm] = _move(arm, pose, target, 'home', gripper=1., steps=8, step_size=0.012, rot_step=6., max_rot=20., max_len=0.12)
            if props: return self._merge(props, state)
            if any(r is not None and not r.done for r in self.runners.values()): return _hold('left', 'hold', 4)
        return _hold('left', 'hold', 4)

    def _left_first(self, props, state):
        """left_first=1: the left arm places every object (the critical path); a longer right-arm move merged with its basket
        runner's chunk made the left hold its endpoint for the difference (~60 steps per episode on o27 logs). Cut the right
        move to the left chunk's length (>= 6 steps); the right runner re-plans from where it got to next decision."""
        L = self.runners.get('left'); lp = props['left']; rp = props['right']
        if L is None or L.kind != 'basket' or lp.get('skill') == 'hold' or rp.get('skill') != 'move_delta': return
        nl = max(6, _chunk_steps(lp, state)); nr = _chunk_steps(rp, state)
        if nr <= nl: return
        f = (nl - 1.) / nr; q0 = np.asarray(state['right_ee_pose'], float)[3:]
        rp['delta_xyz'] = [float(v) * f for v in rp['delta_xyz']]
        if 'target_quaternion' in rp: rp['target_quaternion'] = [float(v) for v in slerp(q0, rp['target_quaternion'], f)]
        rp['steps'] = int(min(int(rp.get('steps', 10)), nl))
        self.lf_cut = getattr(self, 'lf_cut', 0) + nr - _chunk_steps(rp, state)
        if not getattr(self, 'lf_logged', False): self.lf_logged = True; self.events.append(dict(left_first_cut=[nr, _chunk_steps(rp, state)]))

    def _merge(self, props, state):
        if len(props) == 1:
            (arm, out), = props.items(); return out
        if self.p['left_first'] > 0.5: self._left_first(props, state)
        n = max(_chunk_steps(x, state) for x in props.values())
        for x in props.values():
            if x['skill'] == 'hold': x['steps'] = max(1, min(25, n))
        return dict(skill='parallel', phase=props['left'].get('phase', 'approach'), arms=props)
