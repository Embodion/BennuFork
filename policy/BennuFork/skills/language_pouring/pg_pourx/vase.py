"""pour_balls_into_vase controller (obsd)."""
import numpy as np
from . import obsd_perception as P
from .sequence import PourJob, choose_frame
from .motion import hold, grip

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
        self.cfg = {**VASE_DEFAULTS, **dict(cfg)}; self.job = None; self.info = {}

    def context(self): return dict(task='pour_balls_into_vase', plan=self.info, job=self.job.context() if self.job else None)

    def proposal(self, obs, step, initial):
        if self.job is None:
            sc = P.locate_vase(obs)
            if str(self.cfg.get('depth_source', 'sim')) == 'model' and str(self.cfg.get('model_vase_mouth', 'depth')) == 'sil':
                from .model_fixes import vase_mouth_model
                sc = vase_mouth_model(obs, sc)
            if str(self.cfg.get('depth_source', 'sim')) == 'model' and int(self.cfg.get('model_cup_floor', 0)) and 'cup' in sc:
                from .model_fixes import cup_floor_model
                sc = dict(sc, cup=cup_floor_model(sc['cup'], sc['table_z']))
            if 'cup' not in sc or 'vase' not in sc: raise ValueError(f"cup {'cup' in sc} vase {'vase' in sc}: {sc.get('candidates')}")
            c = sc['cup']; v = sc['vase']; tz = sc['table_z']
            vessel = dict(centre=c['centre'], shape=cup_shape(c, float(self.cfg.get('grasp_frac', 0.6))), height=c['height'])
            target = dict(centre=v['centre'], top_z=v['top_z'], height=v['height'], radius=v['radius'], body_radius=v.get('body_radius', 0.06))
            if str(self.cfg.get('depth_source', 'sim')) == 'model':
                from .model_fixes import vase_target_model
                target = vase_target_model(target, float(self.cfg.get('model_rim_margin', 0.012)))
            yaws = tuple(float(y) for y in str(self.cfg.get('frame_yaws', '0/30/-30/60/-60/90/-90')).split('/'))
            pitch = float(self.cfg.get('reach_pitch', 0.))
            ch = float(self.cfg.get('carry_reach_h', 0.05)) + vessel['shape']['neck'] if float(self.cfg.get('carry_reach_h', 0.05)) >= 0 else 0.
            glo = float(self.cfg.get('grasp_reach_lo', 0.10))
            opts = [(choose_frame(a_, c['centre'], tz + vessel['shape']['neck'], v['centre'], v['top_z'], yaws, pitch, ch, glo), a_) for a_ in ('left', 'right')]
            opts = [(fc_ + (0.0 if (a_ == 'left') == (c['centre'][0] < 0) else float(self.cfg.get('cross_penalty', 0.08))), fy_, a_) for (fy_, fc_), a_ in opts]
            fc, fy, arm = min(opts)
            if 'arm' in self.cfg: arm = str(self.cfg['arm']); fy, fc = choose_frame(arm, c['centre'], tz + vessel['shape']['neck'], v['centre'], v['top_z'], yaws, pitch)
            if 'frame_yaw' in self.cfg: fy = float(self.cfg['frame_yaw'])
            self.job = PourJob(self.cfg, arm, vessel, target, tz, initial[arm], label='cup->vase', frame_yaw=fy)
            self.vessel, self.target, self.tz, self.initial, self.yaws, self.tries = vessel, target, tz, initial, yaws, 0
            self.info = dict(table_z=round(tz, 4), arm=arm, frame_yaw=fy, frame_cost=fc, sign=self.job.unit.inner.force_sign, cup={k: (np.round(v_, 3).tolist() if isinstance(v_, list) else round(v_, 4) if isinstance(v_, float) else v_)
                                                              for k, v_ in c.items() if k in ('centre', 'top_z', 'height', 'radius', 'score')},
                             vase={k: (np.round(v_, 3).tolist() if isinstance(v_, list) else round(v_, 4) if isinstance(v_, float) else v_)
                                   for k, v_ in v.items() if k in ('centre', 'top_z', 'height', 'radius', 'body_radius', 'prompt', 'score', 'mouth_fix', 'depth_centre')})
        u = self.job.unit
        if u.stage == 'transport' and not getattr(self.job, '_held_checked', False):
            self.job._held_checked = True
            try: frac = P.held_in_wrist(obs, self.job.arm)
            except Exception: frac = 1.
            still = frac < float(self.cfg.get('held_min', 0.4))
            self.info['held_check'] = dict(step=int(step), wrist_near=round(frac, 3), missed=bool(still))
            if still and self.tries < int(self.cfg.get('max_tries', 2)) and step < int(self.cfg.get('retry_before', 330)):
                self.tries += 1; arm = self.job.arm
                fy, fc = choose_frame(arm, self.vessel['centre'], self.tz + self.vessel['shape']['neck'], self.target['centre'], self.target['top_z'], self.yaws, 0.)
                self.job = PourJob(self.cfg, arm, self.vessel, self.target, self.tz, self.initial[arm], label=f'cup->vase regrasp{self.tries}', frame_yaw=fy)
                self.info.setdefault('retries', []).append(dict(step=int(step), arm=arm, frame_yaw=fy, reason='missed grasp'))
                return grip(arm, 1., 'release', 8)
        if self.job.done and not self.job.unit.closed and self.tries < int(self.cfg.get('max_tries', 2)) and step < int(self.cfg.get('retry_before', 330)):
            self.tries += 1
            if int(float(self.cfg.get('level_retry', 0))) and self.tries == 1 and float(self.job.unit.inner.p.get('grasp_pitch', 0)) > 0:
                arm = self.job.arm
                fy, fc = choose_frame(arm, self.vessel['centre'], self.tz + self.vessel['shape']['neck'], self.target['centre'], self.target['top_z'], self.yaws, 0.)
                self.job = PourJob(self.cfg, arm, self.vessel, self.target, self.tz, self.initial[arm], dict(grasp_pitch=0.), label=f'cup->vase level{self.tries}', frame_yaw=fy)
                self.info.setdefault('retries', []).append(dict(step=int(step), arm=arm, frame_yaw=fy, reason='level grasp'))
                return hold(arm, 'hold', 2)
            arm = 'right' if self.job.arm == 'left' else 'left'
            fy, fc = choose_frame(arm, self.vessel['centre'], self.tz + self.vessel['shape']['neck'], self.target['centre'], self.target['top_z'], self.yaws, 0.)
            self.job = PourJob(self.cfg, arm, self.vessel, self.target, self.tz, self.initial[arm], label=f'cup->vase retry{self.tries}', frame_yaw=fy)
            self.info.setdefault('retries', []).append(dict(step=int(step), arm=arm, frame_yaw=fy))
        if self.job.done: return hold('left', 'done', 25)
        return self.job.proposal(obs, step)
