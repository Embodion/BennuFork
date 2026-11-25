import numpy as np
from .scripted_fold import ScriptedFold
from . import obsd_perception as P
from . import scene as S

HELD_SUBS = ('close', 'lift', 'hold', 'carry', 'lower')
HELD_BODY = ('b_close', 'b_lift', 'b_carry', 'b_lower')
HELD_REDO = ('r_close', 'r_lift', 'r_carry', 'r_lower')

EDGE_BOX = 0.13
EDGE_ANG = 18.



class ObsdFold(ScriptedFold):
    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.p.update(hem_roll_all=True, hem_inset=(0.04, 0.02), sleeve_perp=False, retry_before=250)
        self.est = None; self.kps = None; self.obs_now = None; self.retry_point = {}
        self.redo_arm = None; self.redo_checked = False; self.edge_prev = False; self.hem_near = None; self.early_checked = False; self.redo_early = False

    def context(self):
        c = super().context()
        if self.est: c['estimate'] = dict(profile=self.est['profile'], n_points=self.est.get('n_points'), mask_score=self.est.get('mask_score'))
        return c

    def held_names(self):
        if self.stage == 'sleeves': return {a: f'{a}_sleeve' for a in ('left', 'right') if self.sub[a] in HELD_SUBS}
        if self.stage in HELD_BODY: return {a: f'{a}_hem' for a in ('left', 'right')}
        if self.stage in HELD_REDO and self.redo_arm: return {self.redo_arm: f'{self.redo_arm}_hem'}
        return {}

    def pseudo_snapshot(self, obs):
        if self.est is None:
            self.est = P.estimate(obs, guard=self.p['extent_guard'], max_span=self.p['max_span'])
            self.kps = {k: np.asarray(v, float) for k, v in self.est['keypoints'].items()}
            self._event('estimate', profile=self.est['profile'], n_points=self.est['n_points'])
        held = self.held_names()
        for arm, name in held.items():
            tcp = S.tcp_position(obs['state'][f'{arm}_ee_pose']); self.kps[name] = np.r_[tcp[:2], max(S.TABLE_Z + 0.01, tcp[2])]
        for name, v in self.kps.items():
            if name not in held.values(): v[2] = S.TABLE_Z + 0.01
        q = np.asarray(self.est['root_quaternion_wxyz'], float)
        checks = S.checks_from_keypoints(self.kps, q)
        return dict(mode='OBSD', garment=dict(model={}, keypoints={k: v.tolist() for k, v in self.kps.items()},
                    root_position=self.est['root_position'], root_quaternion_wxyz=q.tolist(), offsets=S.window_offsets(self.kps, q)),
                    official_predicates={k: float(v) for k, v in checks.items()})

    def proposal(self, obs, tick, initial_robot, snapshot):
        self.obs_now = obs
        return super().proposal(obs, tick, initial_robot, self.pseudo_snapshot(obs))


    def held(self, name):
        if not (self.p['wrist_check'] and name == 'right_sleeve') or self.obs_now is None: return True
        d = (self.obs_now.get('vision', {}).get('cam_right_wrist') or {}).get('depth')
        if d is None: return True
        d = np.asarray(d, float); H, W = d.shape; c = d[H // 4:3 * H // 4, W // 4:3 * W // 4]; c = c[np.isfinite(c) & (c > 0)]
        if c.size == 0: return True
        near = float((c < self.p['wrist_near']).mean()); ok = near >= self.p['wrist_min']
        self._event('wrist_check', arm='right', near=near, ok=ok)
        if not ok:
            g = self.grasp.get('right:right_sleeve')
            if g is not None: self.retry_point['right'] = np.asarray(g[:2], float).tolist()
        return ok

    def is_tube(self, arm):
        w = (self.est['profile'].get('sleeve_width') or {}).get(arm)
        return w is not None and w < self.p['tube_max']

    def grasp_point(self, arm, name):
        key = f'{arm}:{name}'
        if key not in self.grasp:
            if name.endswith('_hem'):
                xy = self.inset(name, self.kps[name][:2])
            elif arm in self.retry_point:
                xy = np.asarray(self.retry_point.pop(arm), float)
            else:
                xy = self.kps[name][:2].copy()
                if arm == 'right':
                    xy = self.clear_of_left_cuff(xy)
                    if self.p['right_cuff_out'] > 0 and not self.is_tube(arm):
                        sh = self.kps['right_shoulder'][:2]; a = xy - sh; n = np.linalg.norm(a)
                        if n > 1e-6: xy = xy + self.p['right_cuff_out'] * a / n
                if self.is_tube(arm):
                    sh = self.kps[f'{arm}_shoulder'][:2]; a = sh - xy; n = np.linalg.norm(a)
                    if n > 1e-6: xy = xy + 0.035 * a / n
            self.grasp[key] = np.r_[xy, S.TABLE_Z + self.p['grasp_floor']]
            if not name.endswith('_hem'):
                if self.is_tube(arm):
                    sh = self.kps[f'{arm}_shoulder'][:2]; a = sh - self.kps[name][:2]
                    psi_deg = float(np.degrees(np.arctan2(a[1], a[0]))) + 90.
                    self.orient[arm] = ((psi_deg - 180. + 90.) % 180. - 90., 0.)
                else:
                    self.orient.pop(arm, None)
        return self.grasp[key]

    def clear_of_left_cuff(self, xy):
        """Right-sleeve pinch away from the placed left cuff."""
        lc = self.kps['left_sleeve'][:2]; d = float(np.linalg.norm(xy - lc))
        if d >= 0.12: return xy
        sh = self.kps['right_shoulder'][:2]; a = xy - sh; n = np.linalg.norm(a)
        if n < 1e-6: return xy
        shift = min(0.05, 0.12 - d)
        self._event('right_pinch_shift', from_left_cuff=d, shift=shift)
        return xy + shift * a / n

    def sleeve_check(self, arm):
        """Silhouette extent on that arm's side after the sleeve release, relative to the flat shirt's half span."""
        if self.retried.get(arm) or self.obs_now is None or self.t > self.p['retry_before']: return True
        try:
            ext, back = P.side_extent(self.obs_now, self.est['frame'], arm, half=0.5 * self.est['profile']['span'] if self.p['extent_guard'] else None, side_max=self.p['side_max'])
        except Exception as exc:
            self._event('sleeve_check_error', arm=arm, error=str(exc)); return True
        half = 0.5 * self.est['profile']['span']
        ok = ext is None or ext < self.p['sleeve_out_frac'] * half
        self._event('sleeve_check', arm=arm, extent=ext, half_width=half, ok=ok)
        if not ok and back is not None:
            self.retry_point[arm] = back; self.kps[f'{arm}_sleeve'] = np.r_[np.asarray(back, float), S.TABLE_Z + 0.01]
        return ok

    TRAIL = dict(left_sleeve=(0.001, 0.013), right_sleeve=(0.0, 0.012), left_hem=(-0.001, -0.007), right_hem=(0.0, -0.012))

    def carry_target(self, arm, name, goal_xy, z):
        """Fingertips aim at goal - (held point offset), reflected about the fold axis for hems (see visual_fold)."""
        g = np.asarray(goal_xy, float)[:2] - self.p['trail_scale'] * np.asarray(self.TRAIL.get(name, (0., 0.)))
        if name.endswith('_hem'):
            ex, ey = S.garment_axes(self.frame()[1]); sx = 1. if name.startswith('left') else -1.
            phi = np.radians(getattr(self, 'hem_angle', 0.) or 0.); c2, s2 = np.cos(phi), np.sin(phi)
            dx, dy = -sx * self.p['hem_inset'][0], -self.p['hem_inset'][1]
            rx, ry = dx * c2 + dy * s2, dx * s2 - dy * c2
            g = g - rx * ex[:2] - ry * ey[:2]
        return np.r_[g, S.TABLE_Z + z]

    def move(self, arm, tcp, grip=None, q=None, tstep=None):
        if self.p['redo_drill'] and arm == 'right' and self.stage in HELD_BODY and grip is not None and grip < 0.5: grip = 1.
        return super().move(arm, tcp, grip=grip, q=q, tstep=tstep)

    def wrist_near(self, arm):
        d = (self.obs_now.get('vision', {}).get(f'cam_{arm}_wrist') or {}).get('depth') if self.obs_now else None
        if d is None: return None
        d = np.asarray(d, float); H, W = d.shape; c = d[H // 4:3 * H // 4, W // 4:3 * W // 4]; c = c[np.isfinite(c) & (c > 0)]
        return float((c < self.p['wrist_near']).mean()) if c.size else None

    def proposal_again(self):
        if self.p['hem_redo'] and self.stage == 'b_carry' and self.hem_near is None:
            self.hem_near = {a: self.wrist_near(a) for a in ('left', 'right')}; self._event('hem_near', near=self.hem_near)
        if not self.p['hem_redo']: return super().proposal_again()
        if self.stage == 'b_open' and getattr(self, 'release_pose', None) is None:
            self.release_pose = {a: np.asarray(self.state[f'{a}_ee_pose'], float).tolist() for a in ('left', 'right')}
        if self.stage.startswith('r_'): return self.redo(self.stage[2:])
        if self.p['redo_edge'] and self.stage in ('home', 'done') and not self.redo_checked and self.edge_passed():
            out = self.start_redo(early=False)
            if out is not None: return out
        was = self.stage; out = super().proposal_again()
        if self.p['hem_redo'] >= 2 and was == 'b_up' and self.stage == 'home' and not self.early_checked:
            self.early_checked = True
            if self.missed_hem() is not None and not self.redo_checked:
                red = self.start_redo(early=True)
                if red is not None: return red
        return out

    def start_redo(self, early):
        arm = self.left_behind()
        self.redo_checked = arm is not None or not early
        if arm is None: return None
        self.redo_arm = arm
        ex, _ = S.garment_axes(self.frame()[1]); yaw = float(np.degrees(np.arctan2(ex[1], ex[0])))
        cur = np.asarray(self.state[f'{arm}_ee_pose'], float)[3:]
        ang = {r: S.angle_between(cur, S.grasp_quaternion(yaw, self.p['theta'], r)) for r in (90., -90.)}
        self.orient[arm] = (yaw, min(ang, key=ang.get))
        self.redo_early = early
        self._event('redo_start', arm=arm, early=early)
        self._to('r_pre'); return self.redo('pre')

    def missed_hem(self):
        hn = self.hem_near or {}
        if hn.get('left') is None or hn.get('right') is None: return None
        lo = min(hn, key=hn.get); hi = 'right' if lo == 'left' else 'left'
        return lo if hn[lo] <= self.p['miss_near'] and hn[hi] >= self.p['held_near'] else None

    def edge_passed(self):
        """True on the second consecutive decision with both arms inside the official home tolerance (with margin) and
        both grippers open: the success edge has been evaluated, and the episode is still running, so it failed."""
        ok = self.t <= self.p['redo_last']
        for a in ('left', 'right'):
            cur = np.asarray(self.state[f'{a}_ee_pose'], float); h = np.asarray(self.initial[a], float)
            ok = ok and bool(np.all(np.abs(cur[:3] - h[:3]) < EDGE_BOX)) and np.degrees(S.angle_between(cur[3:], h[3:])) < EDGE_ANG and self.opening(a) > 0.9
        prev = self.edge_prev; self.edge_prev = ok
        return ok and prev

    def left_behind(self):
        """Arm whose hem corner still lies in the lower part of the garment (start-estimate frame), or None."""
        try:
            pts = P.cloth_points(self.obs_now, guard=self.p['extent_guard'], max_span=self.p['max_span'])
        except Exception as exc:
            self._event('redo_scan_error', error=str(exc)); return None
        if pts is None or len(pts) < 50:
            self._event('redo_scan', n=0 if pts is None else int(len(pts))); return None
        fr = self.est['frame']; c0 = np.asarray(fr['origin']); ex = np.asarray(fr['ex']); ey = np.asarray(fr['ey']); um = fr['uv_centre']
        uv0 = lambda k: np.array([(np.asarray(self.est['keypoints'][k][:2]) - c0) @ ex, (np.asarray(self.est['keypoints'][k][:2]) - c0) @ ey])
        hl, hr = uv0('left_hem'), uv0('right_hem'); sl, sr = uv0('left_shoulder'), uv0('right_shoulder')
        hem_v = 0.5 * (hl[1] + hr[1]); H = 0.5 * (sl[1] + sr[1]) - hem_v
        u = (pts[:, :2] - c0) @ ex; v = (pts[:, :2] - c0) @ ey
        half = 0.5 * (hr[0] - hl[0]); known = self.missed_hem() is not None
        low = (v < hem_v + (0.45 if known else self.p['redo_frac']) * H) & (np.abs(u - um) < half + 0.04)
        need = 30 if known else max(60, self.p['redo_min'] * float(self.est.get('n_points') or 0))
        n = int(low.sum()); c = None; arm = None
        if n >= need:
            arm = 'right' if float(np.mean(u[low])) > um else 'left'
            hn = self.hem_near or {}
            if self.missed_hem() is not None: arm = self.missed_hem()
            elif hn.get('left') is not None and hn.get('right') is not None and abs(hn['left'] - hn['right']) > 0.02:
                arm = min(hn, key=hn.get)
            vl = v[low]; bot = vl <= np.percentile(vl, 5)
            cu, cv = float(u[low][bot].mean()), float(vl[bot].mean()) + 0.02
            c = (c0 + cu * ex + cv * ey).tolist()
        self._event('redo_scan', n=n, need=need, arm=arm, corner=c, hem_v=hem_v, height=H, n_left=int((low & (u < um)).sum()), n_right=int((low & (u >= um)).sum()))
        if arm is None: return None
        self.kps[f'{arm}_hem'] = np.r_[c[:2], S.TABLE_Z + 0.01]
        self.grasp[f'{arm}:{arm}_hem'] = np.r_[c[:2], S.TABLE_Z + self.p['grasp_floor']]
        self._event('hem_redo', arm=arm, n=n, corner=c)
        return arm

    def redo(self, sub):
        """Single-arm hem fold (the body fold's moves for one arm); the other arm holds its start pose."""
        p = self.p; a = self.redo_arm; o = 'right' if a == 'left' else 'left'; name = f'{a}_hem'; key = f'{a}:{name}'; el = self.elapsed()
        if not hasattr(self, 'redo_hold'): self.redo_hold = np.asarray(self.state[f'{o}_ee_pose'], float).tolist()
        hold = dict(target=self.redo_hold, gripper=1., translation_step=p['tstep'], rotation_step_degrees=p['rstep'], open_steps=p['open_steps'])
        rel = (getattr(self, 'release_pose', None) or {}).get(o)
        if p['hem_redo'] >= 3 and self.redo_early and rel is not None and sub in ('pre', 'down', 'close', 'lift', 'carry', 'lower', 'open'):
            grip = 0. if sub in ('close', 'lift', 'carry', 'lower') else 1.
            hold = dict(target=list(rel), gripper=grip, translation_step=p['tstep_slow'], rotation_step_degrees=p['rstep'], open_steps=p['open_steps'])
        goal = self.hem_world[a]

        def cmd(c, phase, steps=1):
            return self.dual(c, hold, phase, steps) if a == 'left' else self.dual(hold, c, phase, steps)
        if sub == 'pre':
            g = self.grasp_point(a, name); tg = np.r_[g[:2], S.TABLE_Z + 0.01 + p['z_hover']]
            if self.reached(a, tg, tol=0.02) or self.stalled(a, 'rpre', 1) or el > 45:
                self._to('r_down'); return self.redo('down')
            return cmd(self.move(a, tg, grip=1., tstep=p['tstep_fast'], q=self.tilt_q(a, tg)), 'approach')
        if sub == 'down':
            tg = self.grasp_point(a, name)
            if self.descent_done(a, tg, 'redo') or self.stalled(a, 'rdown', 2) or el > 30:
                self.contact_pinch(a, key); self._to('r_close'); return self.redo('close')
            return cmd(self.move(a, tg, grip=1., tstep=p['tstep'], q=self.tilt_q(a, tg)), 'grasp')
        if sub == 'close':
            if self.close_done(a, el) or el >= p['close_max']:
                self._event('redo_closed', opening=self.opening(a)); self.last_open.clear(); self._to('r_lift'); return self.redo('lift')
            return cmd(self.move(a, self.grasp_point(a, name), grip=0., q='keep'), 'grasp', max(1, min(5, p['close_min'] - el)))
        if sub == 'lift':
            g0 = self.grasp_point(a, name); tg = np.r_[g0[:2], S.TABLE_Z + p['body_mid_z'] + 0.03]
            if self.reached(a, tg, tol=0.02) or (el > 4 and self.stalled(a, 'rlift', 1)) or el > 40:
                self._to('r_carry'); return self.redo('carry')
            return cmd(self.move(a, tg, grip=0., tstep=p['tstep'], q=self.tilt_q(a, tg)), 'lift')
        if sub == 'carry':
            tg = self.carry_target(a, name, goal, p['body_mid_z'] * 0.6)
            if (self.reached(a, tg, tol=0.02) and el > 2) or (el > 6 and self.stalled(a, 'rcarry', 1)) or el > 40:
                self._to('r_lower'); return self.redo('lower')
            return cmd(self.move(a, tg, grip=0., tstep=p['tstep_fast'], q=self.tilt_q(a, tg)), 'carry')
        if sub == 'lower':
            tg = self.carry_target(a, name, goal, p['body_place_z'])
            if self.reached(a, tg) or self.stalled(a, 'rlower', 1) or el > 14:
                self._to('r_open'); return self.redo('open')
            return cmd(self.move(a, tg, grip=0., tstep=p['tstep'], q=self.tilt_q(a, tg)), 'place')
        if sub == 'open':
            n = p['open_steps'] + 2
            if el >= n:
                self._to('r_up'); return self.redo('up')
            return cmd(self.move(a, self.tcp(a), grip=1., q='keep'), 'release', n - el)
        if sub == 'up':
            if el == 0 or not hasattr(self, 'redo_up'):
                cur = np.asarray(self.state[f'{a}_ee_pose'], float); tcp = self.tcp(a); ax = cur[:3] - tcp; ax = ax / max(1e-9, np.linalg.norm(ax))
                self.redo_up = [tcp + max(p['body_retract'], 0.04) * ax]; self.redo_ph = 0
            if self.redo_ph == 0 and (self.reached(a, self.redo_up[0]) or self.stalled(a, 'rup0', 1) or el > 10):
                self.redo_up[0] = np.r_[self.tcp(a)[:2], S.TABLE_Z + p['body_up2']]; self.redo_ph = 1
            if self.redo_ph == 1 and (self.reached(a, self.redo_up[0]) or self.stalled(a, 'rup1', 1) or el > 22):
                self.home_cleared = False; self._to('home'); return self.home()
            q = 'keep' if self.redo_ph == 0 else self.tilt_q(a, self.redo_up[0])
            return cmd(self.move(a, self.redo_up[0], grip=1., tstep=p['tstep'] if self.redo_ph == 0 else p['tstep_fast'], q=q), 'retreat')
        raise ValueError(f'unknown redo stage {sub}')
