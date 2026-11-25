import numpy as np
from . import scene as S


def hv_init(self, cfg):
    self.hv = int(float(cfg.get('hv', 0)))
    self.hv_margin = float(cfg.get('hv_margin', 0.10))
    self.hv_abs = float(cfg.get('hv_abs', 0.6))
    self.hv_n = int(cfg.get('hv_n', 2))
    self.hv_x_max = float(cfg.get('hv_x_max', -0.45))
    self.hv_hold = int(cfg.get('hv_hold', 25))
    self.hv_until = int(cfg.get('hv_until', 240))
    self.hv_step_max = int(cfg.get('hv_step_max', 430))
    self.hv_tcp_r = float(cfg.get('hv_tcp_r', 0.09))
    self.hv_used = False
    self.hv_fire = None
    self.hv_held = None
    self.hv_hold_n = 0
    self.hv_n_seen = 0
    self.hv_lock = int(cfg.get('hv_lock', 0))
    self.hv_new = None
    self.hv_small = int(cfg.get('hv_small', 0))
    self.hv_small_m = float(cfg.get('hv_small_m', 0.02))
    self.hv_small_abs = float(cfg.get('hv_small_abs', 0.4))
    self.hv_small_k = int(cfg.get('hv_small_k', 8))
    self.hv_streak = (None, 0)


def hv_observing(self):
    return bool(self.hv) and not self.hv_used and self.pk in ('p_close', 'p_lift', 'p_raise', 'p_carry') and getattr(self, 'b2h_shift', None) is None


def hv_skip(self, o, obs):
    """Belt objects near the picker TCP after the close are the held object / the hand (not new evidence)."""
    if self.pk not in ('p_close', 'p_lift', 'p_raise', 'p_carry'):
        return False
    tcp = S.tcp_position(np.asarray(obs['state']['left_ee_pose'], float))
    return float(np.hypot(o['xy'][0] - tcp[0], o['xy'][1] - tcp[1])) < self.hv_tcp_r


def hv_check(self, step, live, rec):
    """After the hyps update of a post-close observation: look for a clearly better object still upstream."""
    n_seen = len([x for x in self.hyps if len(x['scores']) >= 2 and -0.12 < x['y'] < 0.2])
    self.hv_n_seen = n_seen
    if not hv_observing(self) or self.cur_hyp is None:
        return
    if self.hv_held is None or self.hv_held[0] is not self.cur_hyp:
        self.hv_held = (self.cur_hyp, float(self._hyp_score(self.cur_hyp)), step)
    if self.hv_fire is not None or step > self.hv_step_max:
        return
    held, hs, _ = self.hv_held
    best = None
    for h in live:
        if h is held or len(h['scores']) < self.hv_n:
            continue
        x = h['bx'] + self.v * step
        if x > self.hv_x_max or not (-0.12 < h['y'] < 0.2):
            continue
        s = float(self._hyp_score(h))
        if best is None or s < best[1]:
            best = (h, s, x)
    if best is None:
        return
    rec['hv_best'] = [round(best[1], 3), round(hs, 3), round(best[2], 3)]
    small = False
    if self.hv_small:
        lead = hs <= self.hv_small_abs and best[1] < hs - self.hv_small_m
        k = self.hv_streak[1] + 1 if (lead and self.hv_streak[0] is best[0]) else (1 if lead else 0)
        self.hv_streak = (best[0] if lead else None, k)
        small = k >= self.hv_small_k
    if (best[1] <= self.hv_abs and best[1] <= hs - self.hv_margin) or small:
        self.hv_fire = (best[0], step)
        self.events.append(dict(step=step, hv_fire=dict(held=round(hs, 3), new=round(best[1], 3), x=round(best[2], 3), y=round(best[0]['y'], 3),
            n=len(best[0]['scores']), n_seen=n_seen, pk=self.pk, small=bool(small))))


def hv_locked(self, step):
    return bool(self.hv_lock) and self.hv_new is not None and self.cur_hyp is self.hv_new and step - self.hv_new.get('last', -99) <= 30


def hv_picker(self, step, state):
    """Called before the shared picker; returns a proposal when hv acts (release / hold), else None."""
    if not self.hv or self.hv_used:
        return None
    if self.pk not in ('p_close', 'p_lift', 'p_raise', 'p_carry'):
        self.hv_fire = None
        return None
    arm = 'left'
    pose = np.asarray(state['left_ee_pose'], float)
    early = self.pk == 'p_raise' or (self.pk == 'p_carry' and getattr(self, 'b2h_shift', None) is None and self.carry_xy is None)
    if self.hv_fire is not None and early:
        new, _ = self.hv_fire
        self.hv_used = True
        self.hv_fire = None
        tcp = S.tcp_position(pose)
        self.blacklist.append((float(tcp[0]) - self.v * step, float(tcp[1])))
        held = self.hv_held[0] if self.hv_held else None
        if held is not None and held in self.hyps:
            self.hyps.remove(held)
        self.events.append(dict(step=step, hv_release=[round(float(v), 3) for v in tcp], pk=self.pk, new_x=round(new['bx'] + self.v * step, 3)))
        self.cur_hyp = new
        self.hv_new = new
        new['full'] = True
        self.track = []
        self.target = None
        self.last_points = None
        self.last_seed = None
        self.wrist_fix = None
        self.g = None
        self.p_closed = False
        self.lift_z0 = None
        self.lift_start = None
        self.last_dz = None
        self.no_descent = 0
        self.raised = 0
        self.raise_up_done = False
        self.raise_up_z = None
        self.keep_grasp_q = None
        self.drop_tcp = None
        self.q_drop = None
        self.theta_drop_now = float(self.p['theta_drop'])
        self.carry_xy = None
        self.carry_wait = 0
        self.close_opening = None
        self.p_target = None
        self._adv('picker', 'p_wait', step)
        return self._move(arm, pose, np.r_[pose[:3] + [0., 0., 0.02], pose[3:]], 'release', gripper=1., steps=8)
    at_raise = self.pk == 'p_raise' and self.drop_tcp is not None and self.q_drop is not None and self._reached(pose, self._wrist(self.drop_tcp, self.q_drop), tol=0.012, ang=6.)
    if at_raise and self.hv_hold > 0 and self.p.get('sc', 0) > 0 and self.p.get('sc_hold', 0) > 0 and float(state['left_ee_joint_state'][0]) < self.p['sc_open']:
        return None
    if at_raise and self.hv_hold > 0:
        partial = step < min(self.hv_until, self.hv_step_max)
        if partial and self.hv_hold_n < self.hv_hold:
            if self.hv_hold_n == 0:
                self.events.append(dict(step=step, hv_hold=self.hv_n_seen, until=self.hv_until))
            self.hv_hold_n += 1
            return self._hold(arm, 'carry', steps=self.p['track_hold'])
    return None
