"""pour_balls_into_vase controller (obsd)."""
import numpy as np
from . import obsd_perception as P
from .sequence import PourJob, choose_frame
from .motion import hold, grip, combine
from pg_agent import robot as S

VASE_DEFAULTS = dict(park=0, via_row=0, fast_right=0, side_putdown=0, squeeze=1, tilt_rot_step=1.5, max_pour_tilt=0.,
                     transport_step=0.005, lift_step=0.004,
                     unpivot_step=22.5,
                     place_near_target=1, place_step=0.006, grasp_pitch=25., frame_yaws='0/30/-30', wrist_tracking=0, pour_schedule=[(95., 1), (105., 1), (115., 0)], mouth_clearance=0.02, pour_clearance=0.02, lip_inset=0.02, lip_inset_right=0.02,
                    
                     lag_left=0., lag_right=0., y_bias_left=0., y_bias_right=0., pivot_max=30., pin_tilt=95., carry_bottom_clearance=0.025)


def cup_shape(cup, grasp_frac=0.6):
    h = float(cup['height']); r = float(cup['radius'])
    return dict(bottom=0., mouth=h, radius=r, length=h, lip=r, neck=float(np.clip(grasp_frac * h, 0.035, h - 0.012)), com=0.4 * h,
                segments=[(0., h, r)], ring=[(0., r), (h, r)], source='depth')


class VasePour:
    def __init__(self, cfg):
        self.cfg = {**VASE_DEFAULTS, **dict(cfg)}; self.job = None; self.info = {}; self.relay = None
        if int(float(self.cfg.get('quick_pour', 0))):
            self.cfg.update(pour_schedule=[(95., 1), (float(self.cfg.get('quick_pour_tilt', 105.)), 0)], fast_right=int(float(self.cfg.get('quick_pour_fr', 1))))

    def context(self):
        gj = getattr(self, 'giver_job', None)
        return dict(task='pour_balls_into_vase', plan=self.info, job=self.job.context() if self.job else None, **({'giver': gj.context()} if gj else {}))

    def proposal(self, obs, step, initial):
        if self.job is None:
            sc = P.locate_vase(obs)
            if str(self.cfg.get('depth_source', 'sim')) == 'model' and str(self.cfg.get('model_vase_mouth', 'depth')) == 'sil':
                from .model_fixes import vase_mouth_model
                sc = vase_mouth_model(obs, sc)
            if str(self.cfg.get('depth_source', 'sim')) == 'model' and int(float(self.cfg.get('vase_med3', 0))) and 'vase' in sc:
                from .model_fixes import vase_centre_med3
                sc = vase_centre_med3(obs, sc)
            if str(self.cfg.get('depth_source', 'sim')) == 'model' and int(float(self.cfg.get('vase_2view', 0))) and 'vase' in sc:
                from .vase2view import vase_centre_2view
                sc = vase_centre_2view(obs, sc)
                if int(float(self.cfg.get('vase_2view_aim_only', 0))) and sc['vase'].get('head_centre') is not None:
                    self.aim_2view = list(sc['vase']['centre']); sc = dict(sc, vase=dict(sc['vase'], centre=list(sc['vase']['head_centre'])))
            if str(self.cfg.get('depth_source', 'sim')) == 'model' and int(self.cfg.get('model_cup_floor', 0)) and 'cup' in sc:
                from .model_fixes import cup_floor_model
                sc = dict(sc, cup=cup_floor_model(sc['cup'], sc['table_z']))
            if str(self.cfg.get('depth_source', 'sim')) == 'model' and int(float(self.cfg.get('model_cup_radius', 0))) and 'cup' in sc:
                from .model_fixes import cup_radius_model
                sc = dict(sc, cup=cup_radius_model(sc['cup']))
            if ('cup' not in sc or 'vase' not in sc) and getattr(self, 'plan_tries', 0) < int(float(self.cfg.get('plan_retry', 0))):
                self.plan_tries = getattr(self, 'plan_tries', 0) + 1
                self.info.setdefault('plan_retries', []).append(dict(step=int(step), cup='cup' in sc, vase='vase' in sc))
                return hold('left', 'observe', 3)
            if 'cup' not in sc or 'vase' not in sc: raise ValueError(f"cup {'cup' in sc} vase {'vase' in sc}: {sc.get('candidates')}")
            c = sc['cup']; v = sc['vase']; tz = sc['table_z']
            vessel = dict(centre=c['centre'], shape=cup_shape(c, float(self.cfg.get('grasp_frac', 0.6))), height=c['height'])
            target = dict(centre=v['centre'], top_z=v['top_z'], height=v['height'], radius=v['radius'], body_radius=v.get('body_radius', 0.06))
            if str(self.cfg.get('depth_source', 'sim')) == 'model':
                from .model_fixes import vase_target_model
                target = vase_target_model(target, float(self.cfg.get('model_rim_margin', 0.012)))
            if float(self.cfg.get('lip_back', 0.)) > 0 and float(target.get('radius', 1.)) < float(self.cfg.get('lip_back_r', 0.05)):
                lb = float(self.cfg['lip_back'])
                self.cfg = dict(self.cfg, lip_inset=float(self.cfg['lip_inset']) + lb, lip_inset_right=float(self.cfg['lip_inset_right']) + lb)
                self.lip_back_fired = round(lb, 4)
            yaws = tuple(float(y) for y in str(self.cfg.get('frame_yaws', '0/30/-30/60/-60/90/-90')).split('/'))
            if int(float(self.cfg.get('grasp_avoid_vase', 0))):
                yaws = self._clear_yaws(c, v, yaws)
            pitch = float(self.cfg.get('reach_pitch', 0.))
            ch = float(self.cfg.get('carry_reach_h', 0.05)) + vessel['shape']['neck'] if float(self.cfg.get('carry_reach_h', 0.05)) >= 0 else 0.
            glo = float(self.cfg.get('grasp_reach_lo', 0.10))
            sw = float(self.cfg.get('sing_w', 0.)); sd = float(self.cfg.get('sing_deg', 35.))
            opts = [(choose_frame(a_, c['centre'], tz + vessel['shape']['neck'], v['centre'], v['top_z'], yaws, pitch, ch, glo, sw, sd), a_) for a_ in ('left', 'right')]
            opts = [(fc_ + (0.0 if (a_ == 'left') == (c['centre'][0] < 0) else float(self.cfg.get('cross_penalty', 0.08))), fy_, a_) for (fy_, fc_), a_ in opts]
            fc, fy, arm = min(opts)
            if 'arm' in self.cfg: arm = str(self.cfg['arm']); fy, fc = choose_frame(arm, c['centre'], tz + vessel['shape']['neck'], v['centre'], v['top_z'], yaws, pitch)
            if 'frame_yaw' in self.cfg: fy = float(self.cfg['frame_yaw'])
            self.vessel, self.target, self.tz, self.initial, self.yaws, self.tries = vessel, target, tz, initial, yaws, 0
            self.relay = self._relay_plan(c, v) if int(float(self.cfg.get('relay', 0))) else None
            if self.relay:
                arm = self.relay['giver']
                if 'relay_gyaw' in self.cfg:
                    fy = (1. if arm == 'right' else -1.) * float(self.cfg['relay_gyaw']); fc = None
                else: fy, fc = choose_frame(arm, c['centre'], tz + vessel['shape']['neck'], self.relay['spot'], tz + 0.10, yaws, pitch)
                self.job = self._giver_job(fy)
            else: self.job = PourJob(self._job_cfg(), arm, vessel, target, tz, initial[arm], label='cup->vase', frame_yaw=fy)
            self.info = dict(table_z=round(tz, 4), arm=arm, frame_yaw=fy, frame_cost=fc, sign=self.job.unit.inner.force_sign, cup={k: (np.round(v_, 3).tolist() if isinstance(v_, list) else round(v_, 4) if isinstance(v_, float) else v_)
                                                              for k, v_ in c.items() if k in ('centre', 'top_z', 'height', 'radius', 'score')},
                             vase={k: (np.round(v_, 3).tolist() if isinstance(v_, list) else round(v_, 4) if isinstance(v_, float) else v_)
                                   for k, v_ in v.items() if k in ('centre', 'top_z', 'height', 'radius', 'body_radius', 'prompt', 'score', 'mouth_fix', 'depth_centre', 'med3', 'rim_centre', 'two_view', 'head_centre')})
            if getattr(self, 'plan_tries', 0): self.info['plan_retries'] = self.plan_tries
            if getattr(self, 'lip_back_fired', None) is not None: self.info['lip_back'] = dict(fired=self.lip_back_fired, lip_inset=round(float(self.cfg['lip_inset']), 4))
            if getattr(self, 'aim_2view', None) is not None:
                a2 = np.asarray(self.aim_2view, float); xy = self.job.unit._to_task_xy(a2)
                self.job.unit.estimate['cup']['position'][0] = float(xy[0]); self.job.unit.estimate['cup']['position'][1] = float(xy[1])
                self.target = dict(self.target, centre=[float(a2[0]), float(a2[1])]); self.info['vase']['centre'] = [round(float(x), 4) for x in a2]
                self.info['aim_2view'] = True
            tv_ = v.get('two_view') or {}
            if int(float(self.cfg.get('vase_look', 0))) and not self.relay and tv_ and not tv_.get('used') and tv_.get('reason') == 'no clean wrist view' and tv_.get('head_line'):
                from .vase2view import look_pose, VaseLook
                from pg_agent import robot as S_
                idle = 'right' if arm == 'left' else 'left'
                lp = look_pose(idle, initial[idle], np.asarray(v['centre'], float), tz, float(v['top_z']), float(v.get('body_radius', 0.06)), obs['state'])
                cup_d = None if lp is None else float(np.linalg.norm(np.asarray(c['centre'], float) - S_.tcp_position(lp[0])[:2]))
                self.info['look'] = dict(phi=None if lp is None else lp[1], cup_d=None if cup_d is None else round(cup_d, 3))
                if lp is not None and cup_d > float(self.cfg.get('look_clear', 0.18)):
                    self.look = VaseLook(idle, initial[idle], lp[0], lp[1], v['centre'], tz, float(v['top_z']), tv_['head_line'])
            if int(float(self.cfg.get('vase_passive', 0))) and not self.relay and tv_ and not tv_.get('used') and tv_.get('reason') == 'no clean wrist view' and tv_.get('head_line'):
                from .vase2view import VasePassive
                self.passive = VasePassive(v['centre'], tz, float(v['top_z']), tv_['head_line'])
            if getattr(self, '_narrow', None): self.info['narrow'] = self._narrow
            if self.relay: self.info['relay'] = {k: (np.round(x, 3).tolist() if isinstance(x, np.ndarray) else x) for k, x in self.relay.items()}
        if self.relay and self.relay['phase'] == 'give': return self._relay_give(obs, step)
        if self.relay:
            R = self.relay
            if self.job.done and not self.job.unit.closed and not R.get('pitched') and float(self._receiver_cfg()['grasp_pitch']) < 1.:
                R['pitched'] = int(step); R['events'].append(dict(pitched_retry=int(step))); self.info['relay']['pitched_retry'] = int(step)
                self.job = PourJob(self._receiver_cfg(pitched=True), R['receiver'], self.vessel, self.target, self.tz, self.initial[R['receiver']],
                                   label='relay->vase pitched', frame_yaw=R['ryaw'])
            pr = self._main(obs, step); g = self.relay['giver']
            pg = None if self.giver_job.done else self.giver_job.proposal(obs, step)
            return combine({g: pg, self.relay['receiver']: pr})
        return self._main(obs, step)

    def _main(self, obs, step):
        u = self.job.unit
        if u.stage == 'transport' and not getattr(self.job, '_held_checked', False):
            self.job._held_checked = True
            try: frac = P.held_in_wrist(obs, self.job.arm)
            except Exception: frac = 1.
            still = frac < float(self.cfg.get('held_min', 0.4))
            self.info['held_check'] = dict(step=int(step), wrist_near=round(frac, 3), missed=bool(still))
            if still and self.tries < int(self.cfg.get('max_tries', 2)) and step < int(self.cfg.get('retry_before', 330)):
                self.tries += 1; arm = self.job.arm
                fy, fc = choose_frame(arm, self.vessel['centre'], self.tz + self.vessel['shape']['neck'], self.target['centre'], self.target['top_z'], self.yaws, 0., sing_w=float(self.cfg.get('sing_w', 0.)), sing_deg=float(self.cfg.get('sing_deg', 35.)))
                self.job = PourJob(self._job_cfg(), arm, self.vessel, self.target, self.tz, self.initial[arm], label=f'cup->vase regrasp{self.tries}', frame_yaw=fy)
                self.info.setdefault('retries', []).append(dict(step=int(step), arm=arm, frame_yaw=fy, reason='missed grasp'))
                return grip(arm, 1., 'release', 8)
        if self.job.done and not self.job.unit.closed and self.tries < int(self.cfg.get('max_tries', 2)) and step < int(self.cfg.get('retry_before', 330)):
            self.tries += 1
            if int(float(self.cfg.get('level_retry', 0))) and self.tries == 1 and float(self.job.unit.inner.p.get('grasp_pitch', 0)) > 0:
                arm = self.job.arm
                fy, fc = choose_frame(arm, self.vessel['centre'], self.tz + self.vessel['shape']['neck'], self.target['centre'], self.target['top_z'], self.yaws, 0., sing_w=float(self.cfg.get('sing_w', 0.)), sing_deg=float(self.cfg.get('sing_deg', 35.)))
                self.job = PourJob(self._job_cfg(0.), arm, self.vessel, self.target, self.tz, self.initial[arm], dict(grasp_pitch=0.), label=f'cup->vase level{self.tries}', frame_yaw=fy)
                self.info.setdefault('retries', []).append(dict(step=int(step), arm=arm, frame_yaw=fy, reason='level grasp'))
                return hold(arm, 'hold', 2)
            arm = 'right' if self.job.arm == 'left' else 'left'
            fy, fc = choose_frame(arm, self.vessel['centre'], self.tz + self.vessel['shape']['neck'], self.target['centre'], self.target['top_z'], self.yaws, 0., sing_w=float(self.cfg.get('sing_w', 0.)), sing_deg=float(self.cfg.get('sing_deg', 35.)))
            self.job = PourJob(self._job_cfg(), arm, self.vessel, self.target, self.tz, self.initial[arm], label=f'cup->vase retry{self.tries}', frame_yaw=fy)
            self.info.setdefault('retries', []).append(dict(step=int(step), arm=arm, frame_yaw=fy))
        if self.job.done: return hold('left', 'done', 25)
        pa_ = getattr(self, 'passive', None)
        if pa_ is not None and self.job.unit.stage in ('pregrasp', 'approach') and len(pa_.lines) < 4:
            try: c_ = pa_.update(obs, self.job.arm, step)
            except Exception as exc: c_ = None; pa_.info['error'] = f'{type(exc).__name__}: {exc}'
            if c_ is not None:
                xy = self.job.unit._to_task_xy(c_)
                self.job.unit.estimate['cup']['position'][0] = float(xy[0]); self.job.unit.estimate['cup']['position'][1] = float(xy[1])
                self.target = dict(self.target, centre=[float(c_[0]), float(c_[1])])
                self.info['vase']['centre'] = [round(float(x), 4) for x in c_]
            self.info['passive'] = dict(pa_.info)
        lk = getattr(self, 'look', None)
        if lk is not None and lk.stage != 'done' and lk.arm != self.job.arm:
            pa = self.job.proposal(obs, step); pl = lk.step(obs)
            if lk.result is not None and not lk.info.get('applied_checked'):
                lk.info['applied_checked'] = True; st_ = self.job.unit.stage
                lk.info['job_stage'] = st_; lk.info['applied'] = st_ in ('pregrasp', 'approach', 'close', 'lift', 'select')
                if lk.info['applied']:
                    xy = self.job.unit._to_task_xy(lk.result)
                    self.job.unit.estimate['cup']['position'][0] = float(xy[0]); self.job.unit.estimate['cup']['position'][1] = float(xy[1])
                    self.target = dict(self.target, centre=[float(lk.result[0]), float(lk.result[1])])
                    self.info['vase']['centre'] = [round(float(x), 4) for x in lk.result]
            self.info['look'] = dict(self.info.get('look', {}), **{k: v_ for k, v_ in lk.info.items() if k != 'views'}, views=lk.info.get('views'), stage=lk.stage)
            if pl is None: return pa
            from .motion import combine
            return combine({self.job.arm: pa, lk.arm: pl})
        return self.job.proposal(obs, step)

    def _clear_yaws(self, c, v, yaws):
        import math
        cxy = np.asarray(c['centre'][:2], float); vxy = np.asarray(v['centre'][:2], float)
        need = float(v.get('body_radius', 0.06)) + float(self.cfg.get('avoid_margin', 0.04))
        def clear(yw):
            a = math.radians(yw); app = np.array([-math.sin(a), math.cos(a)])
            return min(float(np.linalg.norm(cxy - t * app - vxy)) for t in np.linspace(0., 0.30, 31)) >= need
        ok = tuple(y for y in yaws if clear(y))
        if not ok: ok = tuple(y for y in (60., -60.) if clear(y))
        self.info['clear_yaws'] = list(ok) if ok else None
        return ok if ok else yaws

    def _job_cfg(self, pitch=None):
        """cfg for a normal (non-relay) pour job. park_all (switch): keep the emptied cup in the hand at the home pose instead of
        setting it down (success = balls in the vase, cup upright, both wrists within 0.15 m / 20 deg of home: no put-down needed;
        the put-down + home took ~110 of the 600 steps). The hand parks pitched by (grasp pitch - park_all_tilt): the wrist stays
        inside the 20-deg home test and the cup within park_all_tilt of upright (15-deg test)."""
        nr = float(self.cfg.get('narrow_r', 0.))
        if nr > 0. and float(self.target.get('radius', 1.)) < nr and not int(float(self.cfg.get('park_all', 0))):
            c = dict(self.cfg, pour_clearance=float(self.cfg.get('narrow_pc', self.cfg.get('pour_clearance', 0.02))))
            ni = float(self.cfg.get('narrow_inset', 0.))
            if ni: c.update(lip_inset=float(self.cfg.get('lip_inset', 0.02)) + ni, lip_inset_right=float(self.cfg.get('lip_inset_right', 0.02)) + ni)
            self._narrow = dict(r=round(float(self.target['radius']), 4), pour_clearance=c['pour_clearance'], lip_inset=c.get('lip_inset'), lip_inset_right=c.get('lip_inset_right'))
            return c
        if not int(float(self.cfg.get('park_all', 0))): return self.cfg
        gp = float(self.cfg.get('grasp_pitch', 25.)) if pitch is None else float(pitch)
        pp = max(0., gp - float(self.cfg.get('park_all_tilt', 11.)))
        return dict(self.cfg, park=1, park_short=1, park_short_high=0., park_short_wait=0, park_home_q=1, park_after=float(self.cfg.get('park_all_after', 0)),
                    park_z_up=float(self.cfg.get('park_all_z', 0.07)), park_pitch=pp,
                    fast_right=int(float(self.cfg.get('park_all_fr', self.cfg.get('fast_right', 0)))))

    def _relay_plan(self, c, v):
        cx, cy = [float(x) for x in c['centre'][:2]]; vx, vy = [float(x) for x in v['centre'][:2]]
        if (cx < 0) == (vx < 0): return None
        if abs(vx) < float(self.cfg.get('relay_vx', 0.10)) or abs(cx - vx) < float(self.cfg.get('relay_dx', 0.25)): return None
        if abs(cx) < float(self.cfg.get('relay_cx', 0.)): return None
        giver = 'left' if cx < 0 else 'right'; sg = -1. if cx < 0 else 1.
        x = sg * float(self.cfg.get('relay_x', 0.03)); y = float(self.cfg.get('relay_y', -0.10))
        clear = float(v.get('body_radius', 0.06)) + float(c['radius']) + float(self.cfg.get('relay_gap', 0.05))
        while np.hypot(x - vx, y - vy) < clear and abs(x) < 0.30: x += sg * 0.01
        receiver = 'right' if giver == 'left' else 'left'
        ryaw = (-1. if receiver == 'left' else 1.) * float(self.cfg.get('relay_ryaw', 30.))
        return dict(giver=giver, receiver=receiver, spot=np.array([x, y]), phase='give', events=[], ryaw=ryaw)

    def _receiver_cfg(self, pitched=False):
        R = self.relay
        if R is not None and float(self.cfg.get('relay_cross_pitch', -1.)) >= 0. and (R['spot'][0] > 0) == (R['receiver'] == 'left') and abs(R['spot'][0]) > float(self.cfg.get('relay_cross_pitch', -1.)):
            pitched = True
        c = dict(self.cfg, grasp_pitch=float(self.cfg.get('relay_rpitch', 0.)) if not pitched else 25.)
        if int(float(self.cfg.get('relay_quick', 0))):
            c.update(quick_pour=1, pour_schedule=[(95., 1), (float(self.cfg.get('relay_quick_tilt', 115.)), 0)], fast_right=1,
                     right_rot=float(self.cfg.get('relay_right_rot', 3.)), stall_right=1)
        if int(float(self.cfg.get('relay_park', 0))):
            c.update(park=1, park_short=1, park_short_high=0., park_short_wait=0, park_home_q=1,
                     park_z_up=float(self.cfg.get('relay_park_z', 0.10)) if not pitched else float(self.cfg.get('park_all_z', 0.07)),
                     park_pitch=float(self.cfg.get('relay_park_pitch', 0.)) if not pitched else float(self.cfg.get('relay_park_pitch2', 14.)))
        return c

    def _ready_pose(self):
        """Receiver waiting pose during the give phase: behind and above its own pregrasp, already turned to the grasp orientation."""
        from . import geometry as G
        import math
        R = self.relay; fy = math.radians(R['ryaw']); p = math.radians(float(self._receiver_cfg()['grasp_pitch']))
        q = G.quat_multiply(np.array([math.cos(fy / 2), 0., 0., math.sin(fy / 2)]), G.quat_multiply(G.axis_angle_quaternion([1, 0, 0], -p), G.grasp_frame(None)))
        sr = -1. if R['receiver'] == 'left' else 1.; side = float(self.cfg.get('relay_ready_side', 0.))
        if side > 0:
            xy = R['spot'] + np.array([sr * side, -float(self.cfg.get('relay_ready_back', 0.10))])
        else:
            app = np.array([-math.sin(fy), math.cos(fy)]); xy = R['spot'] - float(self.cfg.get('relay_ready_back', 0.22)) * app
        tcp = np.r_[xy, self.tz + float(self.vessel['height']) + float(self.cfg.get('relay_ready_up', 0.10))]
        return S.wrist_pose_for_tcp(tcp, q)

    def _giver_job(self, fy, label='cup->relay'):
        j = PourJob(self.cfg, self.relay['giver'], self.vessel, dict(self.target), self.tz, self.initial[self.relay['giver']],
                    dict(lift=float(self.cfg.get('relay_lift', 0.04))), label=label, frame_yaw=fy)
        j.place_xy = np.asarray(self.relay['spot'], float); j.place_step = float(self.cfg.get('relay_place_step', j.place_step)); return j

    def _relocate_cup(self, obs, spot):
        """Head depth (no SAM): the short vessel standing nearest the relay spot, if it matches the measured cup."""
        try:
            depth = P.depth_of(obs, 'cam_head'); cam = P.nominal_cameras(obs['state'])['cam_head']; tz, _ = P.table_height(cam, depth)
            best = None
            for b in P.above_table_blobs(cam, depth, tz, min_px=150):
                m = P.measure_vessel(cam, depth, b, tz)
                if not (m and m.get('ok')) or abs(float(m['height']) - float(self.vessel['height'])) > 0.025: continue
                d = float(np.linalg.norm(np.asarray(m['centre'][:2], float) - spot))
                if d < float(self.cfg.get('relay_relocate', 0.06)) and (best is None or d < best[0]): best = (d, m)
            return None if best is None else np.asarray(best[1]['centre'][:2], float)
        except Exception: return None

    def _relay_give(self, obs, step):
        R = self.relay; g = R['giver']; j = self.job; u = j.unit
        if j.stage == 'pour' and u.stage == 'transport':
            try: frac = P.held_in_wrist(obs, g)
            except Exception: frac = 1.
            still = frac < float(self.cfg.get('held_min', 0.4))
            self.info['held_check'] = dict(step=int(step), wrist_near=round(frac, 3), missed=bool(still))
            if still and self.tries < int(self.cfg.get('max_tries', 2)) and step < int(self.cfg.get('retry_before', 330)):
                self.tries += 1; self.job = self._giver_job(j.frame_yaw, f'cup->relay regrasp{self.tries}')
                self.info.setdefault('retries', []).append(dict(step=int(step), arm=g, reason='missed grasp (relay)'))
                return grip(g, 1., 'release', 8)
            u.inner.advance('done'); R['events'].append(dict(relay_place=int(step)))
        if j.done and not j.unit.closed:
            R['events'].append(dict(relay_abort=int(step))); self.info['relay']['abort'] = int(step); self.relay = None
            return self._main(obs, step)
        pg = j.proposal(obs, step)
        r = R['receiver']; pr = None
        if int(float(self.cfg.get('relay_ready', 1))):
            if R.get('ready') is None:
                from .motion import Path
                R['ready'] = Path(r, [(self._ready_pose(), 0.012, 0.02)], phase='carry', gripper=1., patience=4)
            rr = R['ready'].step(obs); pr = rr if isinstance(rr, dict) else None
        if j.stage in ('home', 'finished') and any('pour_end' in e for e in j.events):
            tcp = S.tcp_position(np.asarray(obs['state'][f'{g}_ee_pose'], float))
            if j.done or float(np.linalg.norm(tcp[:2] - R['spot'])) > float(self.cfg.get('relay_clear', 0.10)):
                spot = np.asarray(R['spot'], float); seen = self._relocate_cup(obs, spot)
                rm = float(self.cfg.get('relay_reloc_max', 0.))
                if seen is not None and rm > 0. and float(np.linalg.norm(seen - spot)) > rm:
                    R['events'].append(dict(reloc_reject=[round(float(x), 3) for x in seen])); self.info['relay']['reloc_reject'] = [round(float(x), 3) for x in seen]; seen = None
                ctr = seen if seen is not None else spot
                self.vessel = dict(self.vessel, centre=[float(ctr[0]), float(ctr[1])]); fy = R['ryaw']
                cp = float(self.cfg.get('relay_close_pitch', 0.)); across = float(ctr[0]) if r == 'left' else -float(ctr[0])
                close = cp > 0. and across < cp
                nr = float(self.cfg.get('relay_near_pitch', 0.)); near = float(np.linalg.norm(np.asarray(ctr[:2], float) - np.asarray(S.BASE[r][:2], float)))
                if nr > 0. and near < nr:
                    close = True; self.info['relay']['near_pitch'] = round(near, 3)
                if close:
                    R['pitched'] = int(step); R['events'].append(dict(close_pitch=round(across, 3), near=round(near, 3))); self.info['relay']['close_pitch'] = round(across, 3)
                self.giver_job = j; self.job = PourJob(self._receiver_cfg(pitched=close), r, self.vessel, self.target, self.tz, self.initial[r],
                                                       label='relay->vase pitched' if close else 'relay->vase', frame_yaw=fy)
                R['phase'] = 'take'; R['events'].append(dict(take=int(step), seen=None if seen is None else [round(float(x), 3) for x in seen], frame_yaw=fy))
                self.info['relay'].update(take=int(step), seen=None if seen is None else [round(float(x), 3) for x in seen], receiver_yaw=fy)
                return combine({g: pg, r: self._main(obs, step)})
        return combine({g: pg, r: pr})
