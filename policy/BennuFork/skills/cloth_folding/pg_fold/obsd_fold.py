import numpy as np
from .scripted_fold import ScriptedFold
from . import obsd_perception as P
from . import scene as S

HELD_SUBS = ('close', 'lift', 'hold', 'carry', 'lower')
HELD_BODY = ('b_close', 'b_lift', 'b_carry', 'b_lower')



class ObsdFold(ScriptedFold):
    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.p.update(hem_roll_all=True, hem_inset=(0.04, 0.02), sleeve_perp=False, retry_before=250)
        self.est = None; self.kps = None; self.obs_now = None; self.retry_point = {}

    def context(self):
        c = super().context()
        if self.est: c['estimate'] = dict(profile=self.est['profile'], n_points=self.est.get('n_points'), mask_score=self.est.get('mask_score'))
        return c

    def held_names(self):
        if self.stage == 'sleeves': return {a: f'{a}_sleeve' for a in ('left', 'right') if self.sub[a] in HELD_SUBS}
        if self.stage in HELD_BODY: return {a: f'{a}_hem' for a in ('left', 'right')}
        return {}

    def pseudo_snapshot(self, obs):
        if self.est is None:
            self.est = P.estimate(obs)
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
            ext, back = P.side_extent(self.obs_now, self.est['frame'], arm)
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
