"""Shared pour job runner (pourx): pick + pour (BottlePour) -> either PARK (default: keep the upright vessel in the hand inside the home box) or carry it back to where it stood, set it down upright, open, back off along -Y and go home."""
import math
import numpy as np
from pg_agent import robot as S
from .pour_unit import BottlePour
from .motion import Path, hold, grip, in_home_box

Q_GRASP = np.array([math.sqrt(.5), 0., 0., math.sqrt(.5)])


def G_q(frame_yaw):
    """Wrist orientation of the side grasp in the world (approach = Rz(frame_yaw) @ +Y)."""
    from .geometry import quat_multiply
    a_ = math.radians(float(frame_yaw)); return quat_multiply(np.array([math.cos(a_ / 2), 0., 0., math.sin(a_ / 2)]), Q_GRASP)


def _reach_cost(arm, wrist_xyz, lo=0.30, hi=0.50):
    r = S.wrist_reach(arm, wrist_xyz); return max(0., lo - r) + max(0., r - hi)


def pour_sign(arm, target_xy, unit, want=None, target_z=None):
    t = np.asarray(unit._to_task_xy(target_xy), float); z = (target_z or 0.85) + 0.06
    def cost(sg):
        tcp_task = np.r_[t[0] - sg * 0.06, t[1], z]; w = unit.Rz @ (tcp_task + np.array([0., -0.145, 0.]))
        return _reach_cost(arm, w)
    return min((+1, -1), key=cost)


def sing_excess(arm, yaw, target_xy, target_z, deg=35.):
    """Wrist-singularity proxy (fork balls_f6b): s = pour sign x (approach heading - heading shoulder->target), degrees beyond `deg`."""
    class _U: pass
    u = _U(); a_ = math.radians(float(yaw)); u.Rz = np.array([[math.cos(a_), -math.sin(a_), 0.], [math.sin(a_), math.cos(a_), 0.], [0., 0., 1.]])
    u._to_task_xy = lambda xy: (u.Rz.T @ np.r_[np.asarray(xy, float)[:2], 0.])[:2].tolist()
    sg = pour_sign(arm, target_xy, u, target_z=target_z)
    sh = S.SHOULDER[arm]; hd = math.degrees(math.atan2(target_xy[1] - sh[1], target_xy[0] - sh[0]))
    d = (90. + float(yaw) - hd + 180.) % 360. - 180.
    return max(0., sg * d - float(deg))


def choose_frame(arm, obj_xy, grasp_z, target_xy, target_z, yaws=(0., 30., -30., 60., -60., 90., -90.), pitch=0., carry_h=0., grasp_lo=0.30, sing_w=0., sing_deg=35.):
    """Approach yaw for the side grasp (deg, 0 = +Y): pregrasp, grasp and pour wrists all inside a comfortable reach band; ties go
    to the smallest yaw (vase2a: cups at y -0.10..-0.17 are too close to the base for a +Y approach and the IK flailed)."""
    best = None
    for yw in yaws:
        a_ = math.radians(yw); pp = math.radians(pitch)
        app = np.array([-math.sin(a_) * math.cos(pp), math.cos(a_) * math.cos(pp), -math.sin(pp)])
        g = np.r_[np.asarray(obj_xy, float)[:2], grasp_z]
        c = _reach_cost(arm, g - 0.145 * app, lo=float(grasp_lo)) + _reach_cost(arm, g - 0.205 * app, lo=float(grasp_lo))
        tz = target_z + 0.06; perp = np.array([math.cos(a_), math.sin(a_), 0.])
        cp = min(_reach_cost(arm, np.r_[np.asarray(target_xy, float)[:2], tz] - sg * 0.06 * perp - 0.145 * app) for sg in (1, -1))
        if carry_h:
            app0 = np.array([-math.sin(a_), math.cos(a_), 0.])
            cp += min(_reach_cost(arm, np.r_[np.asarray(target_xy, float)[:2], target_z + carry_h] - sg * 0.025 * perp - 0.145 * app0, hi=0.46) for sg in (1, -1))
        cost = c + cp + 0.0005 * abs(yw)
        if sing_w > 0: cost += float(sing_w) * sing_excess(arm, yw, target_xy, target_z, sing_deg)
        if best is None or cost < best[0]: best = (cost, yw)
    return best[1], round(best[0], 4)


def away_pose(home, dy=0.08, dz=0.19):
    """A waiting pose outside the task's home box (per-axis 0.15 m) above the arm's own side."""
    h = np.asarray(home, float); return np.r_[h[0], h[1] + dy, h[2] + dz, h[3:]]


class PourJob:
    def __init__(self, cfg, arm, vessel, target, table_z, home, overrides=None, label='job', frame_yaw=0.):
        self.arm = arm; self.vessel = vessel; self.table_z = table_z; self.home = np.asarray(home, float); self.label = label
        self.cfg = cfg
        if str(cfg.get('unit', 'scripted')) == 'fast':
            from .fast_pour import FastPour
            c = dict(cfg); c.update(overrides or {})
            self.unit = FastPour(c, arm, vessel, target, table_z)
        else: self.unit = BottlePour(cfg, arm, vessel, target, table_z, overrides, frame_yaw)
        self.frame_yaw = float(frame_yaw); self.q_hold = G_q(frame_yaw)
        self.unit.inner.force_sign = pour_sign(arm, target['centre'], self.unit, target_z=target.get('top_z'))
        self.stage = 'pour'; self.path = None; self.events = []; self.wait = 0; self.place_xy = np.asarray(vessel['centre'], float)
        if int(float(cfg.get('place_near_target', 0))):
            tc = np.asarray(target['centre'], float); v0 = self.place_xy - tc; dist = float(np.linalg.norm(v0))
            d = float(target.get('body_radius', 0.06)) + float(vessel['shape']['radius']) + float(cfg.get('place_gap', 0.04))
            if float(target.get('radius', 0.)) > 0.05:
                d += float(cfg.get('place_gap_wide', 0.))
            if dist > d: self.place_xy = tc + v0 / dist * d
        self.target_xy = np.asarray(target['centre'], float); self.place_retried = False
        self.place_step = float(cfg.get('place_step', 0.010))
        self.park = bool(int(float(cfg.get('park', 1)))); self.park_dy = float(cfg.get('park_dy', 0.07)); self.holding = False
        self.cfg_keep_q = cfg.get('place_keep_q', 1); self.q_place = None; self.cfg_squeeze = cfg.get('squeeze', 0)
        self.cfg_park_high = float(cfg.get('park_high', 0.20)); self.cfg_park_wait = int(float(cfg.get('park_wait', 12)))
        self.park_step = float(cfg.get('park_step', 0.012))
        self.other_arm = None; self.other_home = None; self.after = 'home'
        sx = float(cfg.get('side_x', 0.33)); sy = float(cfg.get('side_y', -0.11))
        self.side_spot = [(-sx if arm == 'left' else sx), sy] if int(float(cfg.get('side_putdown', 1))) else None
        h = S.tcp_position(self.home); bb = float(self.unit.inner.grasp_local_z or vessel['shape']['neck'])
        self.park_tcp = np.array([h[0], h[1] + self.park_dy, max(h[2] + float(cfg.get('park_z_up', 0.)), table_z + bb + 0.03)])
        self.q_park = self.home[3:] / np.linalg.norm(self.home[3:]) if int(float(cfg.get('park_home_q', 0))) else self.q_hold
        if int(float(cfg.get('park_home_q', 0))) and float(cfg.get('park_pitch', 0.)):
            from .geometry import quat_multiply, axis_angle_quaternion
            self.q_park = quat_multiply(axis_angle_quaternion([1, 0, 0], -math.radians(float(cfg['park_pitch']))), self.q_park)
        self.unit.inner.park_wrist = self.unit._pose_to_task(S.wrist_pose_for_tcp(self.park_tcp, self.q_hold))

    @property
    def done(self): return self.stage == 'finished'

    def put_down(self, after='away'):
        """Re-open a parked job so it sets its vessel down; then 'away' (wait outside the home box), 'home', or 'none' (stop
        right after backing off - the same arm's next job starts from there)."""
        if self.holding: self.stage = 'putdown'; self.after = after

    def context(self):
        return dict(label=self.label, arm=self.arm, stage=self.stage, unit=self.unit.context() if self.stage == 'pour' else self.unit.inner.stage,
                    events=self.events[-6:])

    def _bottom_below_tcp(self, obs):
        pose = np.asarray(obs['state'][f'{self.arm}_ee_pose'], float); tcp = S.tcp_position(pose)
        b = self.unit.estimate['bottle']['position']
        return float(tcp[2] - b[2]) if self.unit.closed else float(self.unit.inner.grasp_local_z or 0.15)

    def proposal(self, obs, step):
        arm = self.arm; pose = np.asarray(obs['state'][f'{arm}_ee_pose'], float); tcp = S.tcp_position(pose)
        for _ in range(6):
            if self.stage == 'pour':
                if self.unit.stage not in ('done', 'failed'):
                    pr = self.unit.proposal(obs, step)
                    if not (int(float(self.cfg.get('quick_pour', 0))) and self.unit.stage in ('done', 'failed') and pr.get('phase') in ('done', 'recover')): return pr
                self.events.append(dict(pour_end=self.unit.stage, step=int(step), failure=self.unit.inner.failure))
                if not self.unit.closed:
                    self.path = Path(arm, [(np.r_[pose[:2], max(pose[2], self.home[2] + 0.05), pose[3:]], 0.012, 0.02), (self.home, 0.012, 0.02)], phase='home', gripper=1., patience=4)
                    self.stage = 'home'; continue
                bb = self._bottom_below_tcp(obs); self.bb = bb
                if self.park and int(step) < int(float(self.cfg.get('park_after', 0))):
                    self.park = False; self.events.append(dict(park_skipped=int(step)))
                if self.park:
                    zh = self.park_tcp[2] + float(self.cfg_park_high)
                    self.park_t0 = int(step)
                    if int(float(self.cfg.get('park_short', 0))):
                        zs = self.park_tcp[2] + float(self.cfg.get('park_short_high', 0.16))
                        self.path = Path(arm, [(S.wrist_pose_for_tcp([self.park_tcp[0], self.park_tcp[1], max(zs, min(tcp[2], zh))], self.q_park),
                                                self.park_step, 0.02)], phase='carry', patience=4)
                    else:
                        self.path = Path(arm, [(S.wrist_pose_for_tcp([tcp[0], tcp[1], max(tcp[2], zh)], self.q_hold), self.park_step, 0.02),
                                               (S.wrist_pose_for_tcp([self.park_tcp[0], self.park_tcp[1], zh], self.q_hold), self.park_step, 0.02)], phase='carry', patience=4)
                    self.stage = 'park'; self.wait = 0; continue
                zc = max(tcp[2], self.table_z + bb + 0.05)
                zf = self.table_z + bb + 0.004 - 0.008
                xy = self.place_xy
                ps = self.place_step
                qp = pose[3:] if int(float(self.cfg_keep_q)) else self.q_hold
                self.path = Path(arm, [(S.wrist_pose_for_tcp([tcp[0], tcp[1], zc], qp), ps, 0.012),
                                       (S.wrist_pose_for_tcp([xy[0], xy[1], zc], qp), ps, 0.012),
                                       (S.wrist_pose_for_tcp([xy[0], xy[1], zf + 0.03], qp), ps, 0.010),
                                       (S.wrist_pose_for_tcp([xy[0], xy[1], zf], qp), 0.004, 0.005)], phase='place', patience=3,
                                 stall_ends=bool(int(float(self.cfg.get('place_stall_release', 0)))))
                self.q_place = qp; self.place_zf = zf
                self.stage = 'place'
            if self.stage == 'park':
                r = self.path.step(obs)
                if isinstance(r, dict): return r
                self.stage = 'parkwait'; self.wait = 0
            if self.stage == 'parkwait':
                o = self.other_arm
                busy = o is not None and self.other_home is not None and in_home_box(obs['state'][f'{o}_ee_pose'], self.other_home, margin=0., rot_margin=0.)
                pw = int(float(self.cfg.get('park_short_wait', 4))) if int(float(self.cfg.get('park_short', 0))) else int(self.cfg_park_wait)
                if busy and self.wait < pw:
                    self.wait += 1; return hold(arm, 'carry', 5)
                self.events.append(dict(park_descend=int(step), other_home=bool(busy)))
                self.path = Path(arm, [(S.wrist_pose_for_tcp(self.park_tcp, self.q_park), self.park_step, 0.02)], phase='carry', patience=4)
                self.stage = 'parkdown'
            if self.stage == 'parkdown':
                r = self.path.step(obs)
                if isinstance(r, dict): return r
                self.holding = True; self.stage = 'finished'
                self.events.append(dict(parked=int(step), park_steps=int(step) - int(getattr(self, 'park_t0', step)))); continue
            if self.stage == 'putdown':
                bb = self.bb; zc = max(tcp[2], self.table_z + bb + 0.10); zf = self.table_z + bb - 0.004
                xy = np.asarray(self.side_spot if self.side_spot is not None else self.place_xy, float)
                self.path = Path(arm, [(S.wrist_pose_for_tcp([xy[0], xy[1], zc], self.q_hold), 0.012, 0.012),
                                       (S.wrist_pose_for_tcp([xy[0], xy[1], zf + 0.03], self.q_hold), 0.010, 0.010),
                                       (S.wrist_pose_for_tcp([xy[0], xy[1], zf], self.q_hold), 0.004, 0.005)], phase='place', patience=3)
                self.stage = 'place'; self.holding = False
            if self.stage == 'place':
                r = self.path.step(obs)
                if isinstance(r, dict):
                    if int(float(self.cfg_squeeze)) and r.get('skill') == 'move_delta': r = dict(r, gripper=0.)
                    return r
                if float(self.cfg.get('place_retry', 0)) > 0 and not self.place_retried and getattr(self, 'place_zf', None) is not None and tcp[2] > self.place_zf + 0.025:
                    self.place_retried = True; qp = self.q_place; zf = self.place_zf
                    v = np.asarray(tcp[:2], float) - self.target_xy; v = v / max(float(np.linalg.norm(v)), 1e-6)
                    xy = np.asarray(tcp[:2], float) + float(self.cfg.get('place_retry', 0.05)) * v
                    self.path = Path(arm, [(S.wrist_pose_for_tcp([xy[0], xy[1], tcp[2] + 0.025], qp), 0.010, 0.012),
                                           (S.wrist_pose_for_tcp([xy[0], xy[1], zf], qp), 0.006, 0.006)], phase='place', patience=3,
                                     stall_ends=bool(int(float(self.cfg.get('place_stall_release', 0)))))
                    self.events.append(dict(place_retry=int(step), xy=[round(float(x), 3) for x in xy])); continue
                self.stage = 'release'; self.wait = 0
            if self.stage == 'release':
                self.wait += 1
                if float(obs['state'][f'{arm}_ee_joint_state'][0]) < 0.9: return grip(arm, 1., 'release', 8)
                qb = self.q_place if self.q_place is not None else self.q_hold
                app = S.approach_axis(qb); app = np.r_[app[0], app[1], 0.]; app = app / max(np.linalg.norm(app), 1e-9)
                back = tcp - 0.09 * app
                way = [(S.wrist_pose_for_tcp(back, qb), 0.006, 0.012), (S.wrist_pose_for_tcp(back + [0, 0, 0.03], qb), 0.010, 0.015)]
                after = getattr(self, 'after', 'home')
                if after == 'away': way.append((away_pose(self.home), 0.012, 0.03))
                elif after == 'home': way.append((self.home, 0.012, 0.02))
                self.path = Path(arm, way, phase='home', gripper=1., patience=4)
                self.stage = 'home'
            if self.stage == 'home':
                r = self.path.step(obs)
                if isinstance(r, dict): return r
                self.stage = 'finished'; self.events.append(dict(finished=int(step)))
            if self.stage == 'finished': return hold(arm, 'done', 4)
        return hold(arm, 'hold', 4)
