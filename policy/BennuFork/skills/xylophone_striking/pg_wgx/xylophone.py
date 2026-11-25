import math
import numpy as np
from pg_agent import robot as S
from . import motion as M, scene as SC
from .base import Base
from pg_agent.rigid import rotation
from .common import hand, DOWN, Z

TABLE = S.TABLE_Z
D_GRIP = 0.13
D_MAX = 0.175
TRAVEL_CLEAR = 0.047
FINGER_CLEAR = 0.012
TILT_DEG = 12.
REACH_OK = 0.475
BALL_IN = 0.012
AXIS_CLEAR = 0.022
LIFT = 0.065
GRIP_BELOW_TOP = 0.004
LAD_WR = 0.468
LAD_J6 = 2.85
LAD_TRIES = 3
LAD_SLOW = 0.25
LAD_DZ = 0.004


IK_SAG = {0.13: [-.012, -.016, -.016, -.017, -.019, -.020, -.023, -.024],
          0.145: [-.023, -.032, -.033, -.034, -.036, -.037, -.038, -.038],
          0.16: [-.026, -.039, -.047, -.054, -.059, -.065, -.075, -.082],
          0.175: [-.028, -.041, -.053, -.063, -.080, -.102, -.123, -.125]}
IK_REACH = 0.01
IK_J6_MARGIN = 0.25
IK_ENTRY = 0.034
IK_GATE = 0.03
IK_ERR = 0.002


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _axis_rot(k, ang):
    k = np.asarray(k, float) / np.linalg.norm(k); K_ = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return np.eye(3) + math.sin(ang) * K_ + (1. - math.cos(ang)) * K_ @ K_


def ik_row(arm, fest, mal, D, yaws, Rg, q_init=None, axis_clear=None):
    """xy_ikplan: our joint IK along the whole strike row for one arm, grip D and grasp hand Rg, for each strike yaw in `yaws` (a batch)."""
    from . import x5kin as K5
    axis_clear = AXIS_CLEAR if axis_clear is None else axis_clear
    yaws = np.asarray(yaws, float); n = len(yaws)
    g = np.asarray(mal['grasp_at'](D), float); u = mal['u']
    tilt = TILT_DEG if D > D_GRIP + 1e-6 else 0.
    sag = IK_SAG[min(IK_SAG, key=lambda d: abs(d - D))]
    dz0 = float(mal['ball'][2] - g[2]) + D * math.sin(math.radians(tilt))
    top = fest['top']; cruise_ball = top + axis_clear + LIFT
    yaw0 = math.degrees(math.atan2(u[1], u[0]))
    def hands(f):
        Rs, leads = [], []
        for y in yaws:
            R = _rz(f * ((y - yaw0 + 180.) % 360. - 180.)) @ Rg
            us = np.array([math.cos(math.radians(y)), math.sin(math.radians(y)), 0.])
            if tilt: R = _axis_rot(np.cross(us, [0., 0., 1.]), f * math.radians(tilt)) @ R
            Rs.append(R); leads.append(D * math.cos(math.radians(tilt)) * us[:2])
        return np.array(Rs), np.array(leads)
    Rs, leads = hands(1.)
    G = np.tile(Rg, (n, 1, 1))
    rise = np.r_[g[:2], max(g[2] + 0.05, cruise_ball - dz0)]
    legs = [(np.tile(g + [0, 0, 0.07], (n, 1)), G), (np.tile(g, (n, 1)), G), (np.tile(g + [0, 0, 0.05], (n, 1)), G),
            (np.tile(rise, (n, 1)), G)]
    k0 = np.c_[fest['keys'][0]['centre'][:2] - leads, np.full(n, cruise_ball - dz0)]
    for f in (0.25, 0.5, 0.75):
        legs.append(((1 - f) * rise + f * k0, hands(f)[0]))
    legs.append((k0, Rs))
    for i, k in enumerate(fest['keys']):
        dz = dz0 + sag[i]; c = k['centre'][:2] - leads; kt = k['top']
        over = cruise_ball - dz if i == 0 else kt + TRAVEL_CLEAR - dz
        hit = max(kt + IK_ENTRY - dz, kt + FINGER_CLEAR)
        for z in (over, hit, hit + IK_GATE)[:2 if i == len(fest['keys']) - 1 else 3]:
            legs.append((np.c_[c, np.full(n, z)], Rs))
    off = np.asarray(S.TCP_OFFSET, float)
    q1 = K5.ik_natural(arm, legs[0][0][0] - Rg @ off, Rg)[0] if q_init is None else np.asarray(q_init, float)
    Q = np.tile(q1, (n, 1))
    pe = np.zeros(n); re_ = np.zeros(n); j3 = np.full(n, -9.); j6 = np.zeros(n); bad = np.full(n, -1); el = np.zeros(n)
    for li, (tcp, R) in enumerate(legs):
        wr = tcp - R @ off
        Q, e_p, e_r = K5.ik(arm, wr, R, Q, iters=40)
        newbad = (bad < 0) & ((e_p > IK_ERR) | (e_r > 0.02) | (Q[:, 2] > K5.J3_STRAIGHT))
        bad[newbad] = li
        pe = np.maximum(pe, e_p); re_ = np.maximum(re_, e_r); j3 = np.maximum(j3, Q[:, 2]); j6 = np.maximum(j6, np.abs(Q[:, 5]))
        el = np.maximum(el, K5.elbow_reach(arm, Q))
    return dict(pos_err=pe, rot_err=re_, j3_margin=K5.J3_STRAIGHT - j3, j6_margin=K5.J6_LIM - j6, reach_slack=K5.J24_MAX - el,
                bad_leg=bad, n_legs=len(legs))


def ball_red(rgb):
    """Pixels of the mallet's red ball (hue 323-3 deg, sat > 0.55, value > 0.72; reddish table: hue 15-20, value ~0.5)."""
    h, s, v = SC.hsv_of(rgb)
    return ((h > 323) | (h < 3)) & (s > 0.55) & (v > 0.72)


class Xylophone(Base):
    def plan(self, obs, step):
        self.save_view(obs, 'start')
        fest = self.find_festival(obs)
        if fest is None:
            self.log(step, abort='no xylophone found'); self.script.push(self.fast_home()); return
        self.log(step, bars=fest['n_bars'], pitch=fest['pitch'], hue_spread=fest['hue_spread'], region=fest['region'], sam_px=fest['sam_px'], bar_top=round(fest['top'], 4),
                 keys=[k['centre'].round(3).tolist() for k in fest['keys']], len_cm=[round(k['L'] * 100, 1) for k in fest['keys']])
        mal = self.find_mallet(obs, fest)
        if str(self.cfg.get('depth_source', 'sim')) == 'model':
            mk, _ = SC.sam_mask(obs, 'mallet', 'cam_head', min_score=0.25)
            red0 = ball_red(np.asarray(obs['vision']['cam_head']['color']))
            self.static_red = SC.dilate(red0 & ~SC.dilate(mk, 8) if mk is not None else red0, 2)
        if mal is None:
            self.log(step, abort='no mallet found'); self.script.push(self.fast_home()); return
        plan = self.choose(fest, mal)
        if plan is None and float(self.cfg.get('xy_arm_any', 0)): plan = self.choose_any(step, fest, mal)
        if plan is not None and float(self.cfg.get('xy_ikplan', 0)): plan = self.choose_ik(step, fest, mal, plan)
        if float(self.cfg.get('xy_short_grip', 0)):
            sp = self.short_plan(step, fest, mal, plan)
            if sp is not None: plan = sp
        if plan is None:
            self.log(step, abort='no reachable strike yaw'); self.script.push(self.fast_home()); return
        self.fest, self.mal, self.plan_ = fest, mal, plan
        self.log(step, ball=mal['ball'].round(3), u=mal['u'].round(3), grasp=mal['grasp'].round(3), fat=mal['fat'], red_ends=mal['red_ends'],
                 arm=plan['arm'], strike_yaw=plan['yaw'], grip_D=plan['D'], worst_reach=round(plan['reach'], 3))
        arm = plan['arm']; g = mal['grasp']; qg = mal['q']
        self.stage = 'pick'
        self.script.push(self.go(arm, g + [0, 0, 0.07], qg, grip=1., rot=6., name='pregrasp', patience=6))
        self.script.push(self.go(arm, g, qg, grip=1., step=0.004, tol=0.003, name='descend', patience=3))
        self.script.push(M.Grip(arm, 0., steps=12, phase='grasp'))
        self.script.push(M.Hold(2))
        self.script.push(self.go(arm, g + [0, 0, 0.05], qg, grip=0., step=0.005, name='lift', patience=4))
        self.script.push(M.Call(self.check_hold, name='check hold'))
        self.script.push(M.Call(self.strikes, name='strikes'))
        self.script.push(self.fast_home())

    def find_festival(self, obs):
        """The xylophone's 8 key rectangles, left to right, from saturated bar pixels x depth."""
        P_ = SC.cloud(obs, 'cam_head'); rgb = np.asarray(obs['vision']['cam_head']['color'])
        h, s, v = SC.hsv_of(rgb); z = P_[..., 2] - TABLE
        col = (s > 0.45) & (v > 0.20) & (z > 0.004) & (z < 0.10) & ~SC.robot_mask(obs, P_)
        if str(self.cfg.get('depth_source', 'sim')) == 'model':
            col &= (z > 0.014) & (z < 0.035)
        mk, _ = SC.sam_mask(obs, 'xylophone', 'cam_head', min_score=0.25)
        regions = [('sam', col & SC.dilate(mk, 6))] if mk is not None and mk.sum() > 800 else []
        regions.append(('all', col))
        best = None
        for name, reg in regions:
            if reg.sum() < 500: continue
            p_, hu = P_[reg], h[reg]
            ax_, pk = SC.comb_fit(p_[:, :2], hu)
            if pk is None: continue
            if best is None or pk[0] < best[0][0]: best = (pk, ax_, p_, hu, name, int(reg.sum()))
        if best is None: return None
        pick, ax, pts, hue, region, npx = best
        xy = pts[:, :2]
        imp, gap_score, pitch, phase, cen = pick
        ac = np.array([-ax[1], ax[0]]); ss = xy @ ax; aa = xy @ ac
        keys = []
        for c0 in cen:
            sel = np.abs(ss - c0) < 0.30 * pitch
            if sel.sum() < 15: return None
            top = float(np.percentile(pts[sel, 2], 90))
            keys.append(dict(centre=np.r_[c0 * ax + float(np.median(aa[sel])) * ac, top],
                             L=float(np.percentile(aa[sel], 98) - np.percentile(aa[sel], 2)), top=top,
                             hue=float(np.median(hue[sel]))))
        Ls = [k['L'] for k in keys]
        if np.polyfit(range(len(Ls)), Ls, 1)[0] > 0: keys.reverse()
        return dict(keys=keys, axis=ax, across=ac, yaw=float(np.degrees(np.arctan2(ax[1], ax[0]))),
                    top=float(np.median([k['top'] for k in keys])), n_bars=len(keys), pitch=round(float(pitch), 4),
                    gap_score=round(float(gap_score), 3), hue_spread=round(float(imp), 1), region=region, region_px=npx,
                    sam_px=None if mk is None else int(mk.sum()))

    def find_mallet(self, obs, fest):
        """Mallet from its SAM 3 mask x depth: shaft axis u (pointing to the ball), ball centre, grasp pose."""
        cand = []
        for q in ('mallet', 'drumstick', 'stick with a red ball', 'wooden stick'):
            mk, sc = SC.sam_mask(obs, q, 'cam_head', min_score=0.25)
            pts = SC.mask_points(obs, 'cam_head', mk)
            if len(pts) >= 60: cand.append((sc, pts))
            if cand: break
        if not cand: return None
        sc, pts = max(cand, key=lambda c: (c[0], len(c[1])))
        xy = pts[:, :2]; c = xy.mean(0)
        a, _ = SC.pca_axis(xy); proj = (xy - c) @ a; across = (xy - c) @ np.array([-a[1], a[0]])
        lo, hi = np.percentile(proj, 1), np.percentile(proj, 99)
        if hi - lo < 0.12: return None
        third = 0.3 * (hi - lo)
        def width(s0, s1):
            sel = (proj >= s0) & (proj <= s1)
            return float(np.percentile(across[sel], 95) - np.percentile(across[sel], 5)) if sel.sum() >= 4 else 0.
        f_lo, f_hi = width(lo, lo + third), width(hi - third, hi)
        ball_hi = f_hi > f_lo
        P_h = SC.cloud(obs, 'cam_head'); hh, ss_, vv = SC.hsv_of(np.asarray(obs['vision']['cam_head']['color']))
        red = ((hh < 25) | (hh > 335)) & (ss_ > 0.6) & (vv > 0.3) & (P_h[..., 2] > TABLE + 0.008)
        rp = P_h[red][:, :2]
        if len(rp) >= 6:
            e_lo, e_hi = c + a * lo, c + a * hi
            n_lo = int((np.linalg.norm(rp - e_lo, axis=1) < 0.03).sum()); n_hi = int((np.linalg.norm(rp - e_hi, axis=1) < 0.03).sum())
            if max(n_lo, n_hi) >= 6 and max(n_lo, n_hi) >= 2 * min(n_lo, n_hi): ball_hi = n_hi > n_lo
            self.red_ends = (n_lo, n_hi)
        u = a if ball_hi else -a
        end = c + a * (hi if ball_hi else lo)
        ball = end - BALL_IN * u
        sel = np.abs(proj - (hi if ball_hi else lo)) < 0.02
        ball_z = float(np.percentile(pts[sel, 2], 50)) if sel.sum() >= 4 else float(np.percentile(pts[:, 2], 70))
        g = ball - D_GRIP * u
        near = np.abs(proj - float((g - c) @ a)) < 0.015
        shaft_top = float(np.percentile(pts[near, 2], 90)) if near.sum() >= 4 else float(np.percentile(pts[:, 2], 50))
        u3 = np.r_[u, 0.]
        q = hand(DOWN, np.cross(Z, u3))
        def grasp_at(D):
            g_ = ball - D * u; nr = np.abs(proj - float((g_ - c) @ a)) < 0.015
            st_ = float(np.percentile(pts[nr, 2], 90)) if nr.sum() >= 4 else shaft_top
            return np.r_[g_, st_ - GRIP_BELOW_TOP]
        L_ball_to_tail = float(abs((hi - lo))) - BALL_IN
        return dict(u=u, ball=np.r_[ball, ball_z], grasp=np.r_[g, shaft_top - GRIP_BELOW_TOP], q=q, grasp_at=grasp_at,
                    d_max=min(D_MAX, L_ball_to_tail - 0.025), fat=[round(f_lo, 4), round(f_hi, 4)], red_ends=getattr(self, 'red_ends', None), shaft_top=round(shaft_top, 4),
                    score=round(float(sc), 3))

    def choose(self, fest, mal):
        """Arm, strike yaw and grip distance D."""
        keys = np.array([k['centre'][:2] for k in fest['keys']]); top = fest['top']
        z_w = top + AXIS_CLEAR + LIFT + 0.145
        Ds = [d for d in (D_GRIP, 0.145, 0.16, D_MAX) if d <= mal['d_max'] + 1e-9] or [D_GRIP]
        pick = None
        for D in Ds:
            best = None
            for arm in ('left', 'right'):
                for yaw in range(0, 360, 5):
                    u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
                    wr = np.c_[keys - D * u, np.full(len(keys), z_w)]
                    mx = float(np.linalg.norm(wr - S.SHOULDER[arm], axis=1).max())
                    if best is None or mx < best[0]: best = (mx, arm, yaw)
            mx, arm, yaw = best
            g = mal['grasp_at'](D)
            if np.linalg.norm(np.r_[g[:2], g[2] + 0.145] - S.SHOULDER[arm]) > 0.53: continue
            pick = dict(arm=arm, yaw=yaw, reach=mx, D=D, grasp=g)
            if mx <= REACH_OK: break
        if pick is None: return None
        mal['grasp'] = pick['grasp']
        return pick

    def short_plan(self, step, fest, mal, plan):
        """SWITCH xy_short_grip (default 0). Grip the shaft SG_D (5 cm) behind the ball centre with the hand pitched below horizontal
        toward the ball and pick the hand pitch / yaw per key with our joint IK (short_grip.plan_keys). Any key without a feasible
        pose -> None and the caller keeps the start plan (decided at step 0 from our own perception only)."""
        from . import short_grip as SG
        from pg_agent.rigid import quaternion
        arm = plan['arm'] if plan is not None else 'left'
        g = mal['grasp_at'](SG.SG_D)
        ko = bool(float(self.cfg.get('xy_key_orient', 0)))
        keys = SG.plan_keys(arm, fest, mal, AXIS_CLEAR, g, pitches=SG.SG_PITCHES if ko else SG.SG_PITCHES[:1])
        if keys is None:
            self.log(step, short_grip=None); return None
        mal['grasp'] = g; mal['q'] = quaternion(SG.grasp_rot(mal['u'], SG.SG_PITCHES[0]))
        self.log(step, short_grip=dict(D=SG.SG_D, key_orient=ko, pitch=[k['pitch'] for k in keys], yaw=[k['yaw'] for k in keys]))
        return dict(arm=arm, yaw=plan['yaw'] if plan is not None else 0, reach=plan['reach'] if plan is not None else 0., D=SG.SG_D, grasp=g, short=keys)

    def choose_any(self, step, fest, mal):
        """SWITCH xy_arm_any (default 0; runs only where choose() returns None = the episode would abort at step 0)."""
        keys = np.array([k['centre'][:2] for k in fest['keys']]); top = fest['top']
        z_w = top + AXIS_CLEAR + LIFT + 0.145
        Ds = [d for d in (D_GRIP, 0.145, 0.16, D_MAX) if d <= mal['d_max'] + 1e-9] or [D_GRIP]
        pick = None
        for D in Ds:
            g = mal['grasp_at'](D); best = None
            for arm in ('left', 'right'):
                if np.linalg.norm(np.r_[g[:2], g[2] + 0.145] - S.SHOULDER[arm]) > 0.53: continue
                for yaw in range(0, 360, 5):
                    u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
                    mx = float(np.linalg.norm(np.c_[keys - D * u, np.full(len(keys), z_w)] - S.SHOULDER[arm], axis=1).max())
                    if best is None or mx < best[0]: best = (mx, arm, yaw)
            if best is None: continue
            mx, arm, yaw = best
            pick = dict(arm=arm, yaw=yaw, reach=mx, D=D, grasp=g)
            if mx <= REACH_OK: break
        self.log(step, arm_any=None if pick is None else dict(arm=pick['arm'], yaw=pick['yaw'], D=pick['D'], reach=round(pick['reach'], 3)))
        if pick is None: return None
        mal['grasp'] = pick['grasp']
        return pick

    def choose_ik(self, step, fest, mal, plan):
        """SWITCH xy_ikplan (default 0)."""
        lim_r, lim6 = IK_REACH, IK_J6_MARGIN
        q_as = mal['q']; q_fl = SC.rot_z_q(q_as, 180.)
        from pg_agent.rigid import rotation
        def ok(m):
            return (m['bad_leg'] < 0) & (m['reach_slack'] >= lim_r) & (m['j6_margin'] >= lim6)
        m = ik_row(plan['arm'], fest, mal, plan['D'], [plan['yaw']], rotation(q_as))
        self.log(step, ik_check=dict(slack=round(float(m['reach_slack'][0]), 4), j6m=round(float(m['j6_margin'][0]), 3),
                                     bad=int(m['bad_leg'][0]), err_mm=round(float(m['pos_err'][0]) * 1000, 1)))
        if ok(m)[0]: return plan
        Ds = [d for d in (D_GRIP, 0.145, 0.16, D_MAX) if d <= mal['d_max'] + 1e-9] or [D_GRIP]
        yaws = np.arange(0., 360., 5.)
        for D in Ds:
            best = None
            for arm in ('left', 'right'):
                for flip, q in ((False, q_as), (True, q_fl)):
                    m = ik_row(arm, fest, mal, D, yaws, rotation(q))
                    good = ok(m)
                    if not good.any(): continue
                    dev = np.abs((yaws - plan['yaw'] + 180.) % 360. - 180.) + (0. if arm == plan['arm'] else 1000.)
                    dev[~good] = np.inf; j = int(np.argmin(dev))
                    if best is None or dev[j] < best[0]:
                        best = (float(dev[j]), arm, int(yaws[j]), flip, q, float(m['reach_slack'][j]), float(m['j6_margin'][j]))
            if best is None: continue
            _, arm, yaw, flip, q, slack, j6m = best
            mal['q'] = q; g = mal['grasp_at'](D); mal['grasp'] = g
            self.log(step, ik_replan=dict(arm=arm, yaw=yaw, D=D, flip=flip, slack=round(slack, 4), j6m=round(j6m, 3)))
            return dict(arm=arm, yaw=yaw, reach=plan['reach'], D=D, grasp=g)
        self.log(step, ik_replan=None)
        return plan

    def check_hold(self, obs, tries=1):
        arm = self.plan_['arm']; op = self.opening(obs, arm)
        self.log(self.step_now, held_opening=round(op, 3))
        if op < 0.02 and tries > 0 and str(self.cfg.get('depth_source', 'sim')) == 'model':
            g = self.mal['grasp']; qg = self.mal['q']; g2 = np.r_[g[:2], max(g[2] - 0.012, TABLE + 0.004)]
            self.log(self.step_now, regrip_z=round(float(g2[2]), 4))
            return [M.Grip(arm, 1., steps=10, phase='grasp'),
                    self.go(arm, g2, qg, grip=1., step=0.004, tol=0.003, name='descend2', patience=3),
                    M.Grip(arm, 0., steps=12, phase='grasp'), M.Hold(2),
                    self.go(arm, g2 + [0, 0, 0.05], qg, grip=0., step=0.005, name='lift2', patience=4),
                    M.Call(lambda obs: self.check_hold(obs, 0), name='check hold 2')]
        if op < 0.02:
            self.log(self.step_now, abort='mallet not in the jaws after the lift'); self.script.ops = [self.fast_home()]
        return None

    def strikes(self, obs):
        arm = self.plan_['arm']; tcp0 = self.tcp(obs, arm); q0 = self.pose(obs, arm)[3:]
        ball_rel = self.mal['ball'] - self.mal['grasp']
        self.dz = float(ball_rel[2])
        yaw0 = math.degrees(math.atan2(self.mal['u'][1], self.mal['u'][0]))
        dyaw = (self.plan_['yaw'] - yaw0 + 180.) % 360. - 180.
        self.q_s = SC.rot_z_q(q0, dyaw)
        self.u_s = np.array([math.cos(math.radians(self.plan_['yaw'])), math.sin(math.radians(self.plan_['yaw']))])
        self.lead = self.plan_['D'] * self.u_s
        tilt = float(self.cfg.get('tilt_deg', TILT_DEG if self.plan_['D'] > D_GRIP + 1e-6 else 0.))
        if tilt:
            u3 = np.r_[self.u_s, 0.]; k = np.cross(u3, Z)
            self.q_s = S.rotate_about_world(self.q_s, k, math.radians(tilt))
            self.dz += self.plan_['D'] * math.sin(math.radians(tilt)); self.lead = self.lead * math.cos(math.radians(tilt))
        self.short = self.plan_.get('short')
        if self.short:
            from pg_agent.rigid import quaternion
            k0 = self.short[0]; self.q_s = quaternion(k0['R']); self.R_prev = k0['R']
            self.lead = np.asarray(k0['v'], float)[:2].copy(); self.dz = float(k0['v'][2])
            self.log(self.step_now, short_grip_start=dict(pitch=k0['pitch'], yaw=k0['yaw'], lead=np.round(self.lead, 3).tolist(), dz=round(self.dz, 4)))
        self.log(self.step_now, turn_deg=round(dyaw, 1), ball_dz=round(self.dz, 4), tilt_deg=tilt)
        self.axis_clear = float(self.cfg.get('axis_clear', AXIS_CLEAR))
        top = self.fest['top']; self.cruise_ball = top + self.axis_clear + LIFT
        first = self.fest['keys'][0]['centre'][:2] - self.lead
        ops = [self.go(arm, np.r_[tcp0[:2], max(tcp0[2], self.cruise_ball - self.dz)], q0, grip=0., step=0.008, name='rise', patience=4),
               self.go(arm, np.r_[first, self.cruise_ball - self.dz], self.q_s, grip=0., rot=4., step=0.008, name='turn+travel', patience=6)]
        for i in range(len(self.fest['keys'])):
            ops.append(self.set_stage(f'key{i}'))
            ops.append(M.Call(lambda obs, i=i: self.key_ops(obs, i), name=f'key{i}'))
        return ops

    def key_ops(self, obs, i):
        if getattr(self, 'short', None):
            from pg_agent.rigid import quaternion
            kp = self.short[i]; Rr = kp['R'] @ self.R_prev.T
            v = Rr @ np.r_[self.lead, self.dz]; self.lead, self.dz = v[:2], float(v[2])
            self.q_s = quaternion(kp['R']); self.R_prev = kp['R']
            self.log(self.step_now, key_plan=i, pitch=kp['pitch'], yaw=kp['yaw'])
        arm = self.plan_['arm']; k = self.fest['keys'][i]; q = self.q_s
        seen = self.see_ball(obs)
        if seen is not None:
            tcp = self.tcp(obs, arm); lead = seen[:2] - tcp[:2]; dz = float(seen[2] - tcp[2])
            if 0.07 < np.linalg.norm(lead) < 0.19 and -0.10 < dz < 0.08 and self.stick_ok(lead, dz):
                self.lead, self.dz = lead, dz
            self.log(self.step_now, key=i, ball_seen=seen.round(3).tolist(), lead=np.round(lead, 3).tolist(), dz=round(dz, 4),
                     used=bool(self.lead is lead))
        else:
            self.log(self.step_now, key=i, ball_seen=None)
        t = k['centre'][:2] - self.lead
        hit_z = k['top'] + self.axis_clear - self.dz; cru = self.cruise_ball - self.dz
        ops = []
        if np.linalg.norm(self.tcp(obs, arm)[:2] - t) > 0.004:
            trav = k['top'] + TRAVEL_CLEAR - self.dz if i > 0 else cru
            lad = bool(float(self.cfg.get('xy_ladder', 0)))
            ops.append(self.go(arm, np.r_[t, trav], q, grip=0., step=0.008, name=f'over{i}', patience=5,
                               slow=LAD_SLOW if lad else None))
            if lad: ops.append(M.Call(lambda obs, i=i, tg=np.r_[t, trav]: self.ladder(obs, i, tg), name=f'ladder{i}'))
            else: ops.append(M.Call(lambda obs, i=i: self.reach_fix(obs, i), name=f'reachfix{i}'))
            ops.append(M.Call(lambda obs, i=i: self.refine(obs, i), name=f'refine{i}'))
        ops.append(M.Call(lambda obs, i=i: self.hit_ops(obs, i), name=f'hit{i}'))
        return ops

    def reach_fix(self, obs, i, tries=1):
        arm = self.plan_['arm']; k = self.fest['keys'][i]
        t = k['centre'][:2] - self.lead
        if np.linalg.norm(self.tcp(obs, arm)[:2] - t) <= 0.012 or tries <= 0: return None
        best = None
        for d in (-30., 30., -50., 50.):
            c, s_ = math.cos(math.radians(d)), math.sin(math.radians(d))
            lead = np.array([c * self.lead[0] - s_ * self.lead[1], s_ * self.lead[0] + c * self.lead[1]])
            t2 = k['centre'][:2] - lead
            r = float(np.linalg.norm(np.r_[t2, self.cruise_ball - self.dz + 0.145] - S.SHOULDER[arm]))
            if best is None or r < best[0]: best = (r, d, lead, t2)
        r, d, lead, t2 = best
        self.q_s = SC.rot_z_q(self.q_s, d); self.lead = lead
        self.log(self.step_now, key=i, reach_fix_turn=d, new_reach=round(r, 3))
        return [self.go(arm, np.r_[t2, self.cruise_ball - self.dz], self.q_s, grip=0., rot=4., step=0.008, name=f'over{i}b', patience=5),
                M.Call(lambda obs, i=i: self.reach_fix(obs, i, tries - 1), name=f'reachfix{i}b')]

    @staticmethod
    def j6_of(arm, wrist, q):
        c = rotation(q)[:, 1]; b = S.BASE[arm]
        a = math.atan2(wrist[1] - b[1], wrist[0] - b[0]) - math.atan2(c[1], c[0]) + math.pi / 2
        return (a + math.pi) % (2 * math.pi) - math.pi

    def ladder(self, obs, i, target, n=0, tried=()):
        """SWITCH xy_ladder (default 0)."""
        arm = self.plan_['arm']; k = self.fest['keys'][i]; c = k['centre'][:2]
        tcp = self.tcp(obs, arm); pose = self.pose(obs, arm)
        t = c - self.lead
        if np.linalg.norm(tcp - target) <= 0.007: return None
        if n >= LAD_TRIES:
            self.log(self.step_now, key=i, ladder='exhausted'); return None
        wr0 = float(np.linalg.norm(pose[:3] - S.SHOULDER[arm]))
        j6_0 = float(obs['state'][f'{arm}_arm_joint_state'][5])
        if not hasattr(self, 'lad_keys'): self.lad_keys = {}
        lad = self.lad_keys.setdefault(i, {})
        top = k['top']; floor = top + FINGER_CLEAR
        b = tcp[:2] + self.lead; ax = self.fest['axis']; ac = self.fest['across']
        if abs((b - c) @ ax) <= 0.005 and abs((b - c) @ ac) <= 0.02 and 'hover' not in tried:
            lad['hover'] = tcp[:2].copy()
            self.log(self.step_now, key=i, ladder='hover', short=round(float(np.linalg.norm(tcp[:2] - t)), 4), wr=round(wr0, 3), j6=round(j6_0, 2))
            return None
        v0 = np.r_[self.lead, self.dz]
        L = float(np.linalg.norm(self.lead))
        th = math.degrees(math.atan2(-self.dz, L) - math.atan2(-LAD_DZ, L))
        th = min(th, 30.) if th >= 5. else 0.
        cands = [('lower', 0., 0.)]
        if th: cands.append(('pitch', th, 0.))
        sg = 1. if j6_0 > 0 else -1.
        for d in (25., 45.):
            cands.append(('lean', 0., sg * d))
            if th: cands.append(('pitch+lean', th, sg * d))
        rows = []
        for name, p_, d in cands:
            key = f'{name}{d:+.0f}'
            if key in tried: continue
            q = SC.rot_z_q(self.q_s, d) if d else self.q_s
            R = np.eye(3)
            if d: R = rotation(S.axis_angle_quaternion([0, 0, 1], math.radians(d)))
            v = R @ v0
            if p_:
                u = v[:2] / max(np.linalg.norm(v[:2]), 1e-9); kx = np.cross(np.r_[u, 0.], Z)
                q = S.rotate_about_world(q, kx, math.radians(p_))
                v = rotation(S.axis_angle_quaternion(kx, math.radians(p_))) @ v
            hz = top + self.axis_clear - v[2]
            if hz < floor - 0.004: continue
            tt = np.r_[c - v[:2], max(hz, floor)]
            w = S.wrist_from_tcp(tt, q); wr = float(np.linalg.norm(w - S.SHOULDER[arm])); j6 = self.j6_of(arm, w, q)
            ok = wr <= LAD_WR and abs(j6) <= LAD_J6 and (name != 'lower' or wr < wr0 - 0.01)
            rows.append((ok, key, name, p_, d, q, v, tt, wr, j6))
        self.log(self.step_now, key=i, ladder_n=n, wr0=round(wr0, 3), j6_0=round(j6_0, 2), short=round(float(np.linalg.norm(tcp[:2] - t)), 4),
                 cands=[f'{r[1]}:{r[8]:.3f}/{r[9]:.2f}{"*" if r[0] else ""}' for r in rows])
        ok = [r for r in rows if r[0]]
        if not ok:
            near = abs((b - c) @ ax) <= 0.012 and abs((b - c) @ ac) <= 0.03
            if near: lad['hover'] = tcp[:2].copy()
            self.log(self.step_now, key=i, ladder='no feasible rung', hover=bool(near)); return None
        _, key, name, p_, d, q, v, tt, wr, j6 = ok[0]
        if p_ and getattr(self, 'dz_base', None) is not None: self.dz_base += float(v[2] - self.dz)
        self.q_s, self.lead, self.dz = q, v[:2], float(v[2])
        lad['rung'] = key
        self.log(self.step_now, key=i, ladder=key, pitch=p_, turn=d, wr=round(wr, 3), j6=round(j6, 2), lead=np.round(v[:2], 3).tolist(), dz=round(float(v[2]), 4))
        return [self.go(arm, tt, q, grip=0., rot=4., step=0.008, tol=0.005, name=f'lad{i}_{key}', patience=4, slow=LAD_SLOW),
                M.Call(lambda obs, i=i, n=n, tt=tt, tr=tuple(tried) + (key,): self.ladder(obs, i, tt, n + 1, tr), name=f'ladder{i}b')]

    def wrist_look(self, obs, i):
        """SWITCH xy_wrist_ball (default 0), LOG ONLY: the red ball blob in the striking arm's wrist camera (our own HSV mask,
        same as ball_red): pixel centre, radius, aspect, and where the head-look ball projects in that image. Changes no motion."""
        from pg_agent.camera_geometry import nominal_cameras, project
        arm = self.plan_['arm']; cn = f'cam_{arm}_wrist'
        if cn not in obs['vision']: self.log(self.step_now, key=i, wrist_ball=None, why='no camera'); return
        m = ball_red(np.asarray(obs['vision'][cn]['color']))
        cam = nominal_cameras({k: np.asarray(v, float) for k, v in obs['state'].items()})[cn]
        tcp = self.tcp(obs, arm); pred = project(cam, np.r_[tcp[:2] + self.lead, tcp[2] + self.dz])[0][0]
        if m.sum() < 30: self.log(self.step_now, key=i, wrist_ball=None, why='few px', px=int(m.sum()), pred=np.round(pred, 1).tolist()); return
        lab, n = SC.label(m); best = max(range(1, n + 1), key=lambda j: int((lab == j).sum()))
        ys, xs = np.nonzero(lab == best); w = float(xs.max() - xs.min() + 1); h = float(ys.max() - ys.min() + 1)
        self.log(self.step_now, key=i, wrist_ball=dict(u=round(float(xs.mean()), 1), v=round(float(ys.mean()), 1), w=w, h=h, px=int(len(xs)), pred=np.round(pred, 1).tolist()))

    def refine(self, obs, i):
        """Over the key: look once more and adjust the plan offset (applied by hit_ops)."""
        arm = self.plan_['arm']; seen = self.see_ball(obs)
        if seen is None: return None
        tcp = self.tcp(obs, arm); lead = seen[:2] - tcp[:2]; dz = float(seen[2] - tcp[2])
        if 0.07 < np.linalg.norm(lead) < 0.19 and -0.10 < dz < 0.08 and self.stick_ok(lead, dz): self.lead, self.dz = lead, dz
        self.log(self.step_now, key=i, refine=seen.round(3).tolist(), lead=np.round(lead, 3).tolist(), dz=round(dz, 4))
        if float(self.cfg.get('xy_wrist_ball', 0)): self.wrist_look(obs, i)
        return None

    def hit_ops(self, obs, i):
        arm = self.plan_['arm']; k = self.fest['keys'][i]
        hit_z = k['top'] + self.axis_clear - self.dz
        floor = k['top'] + FINGER_CLEAR
        if hit_z < floor and self.dz > 0:
            need = floor - hit_z; L = float(np.linalg.norm(self.lead))
            ang = math.degrees(math.asin(min(0.9, need / max(L, 0.05))))
            u3 = np.r_[self.lead / max(L, 1e-9), 0.]; kx = np.cross(u3, Z)
            self.q_s = S.rotate_about_world(self.q_s, kx, -math.radians(ang))
            self.dz -= L * math.sin(math.radians(ang)); self.lead = self.lead * math.cos(math.radians(ang))
            hit_z = k['top'] + self.axis_clear - self.dz
            self.log(self.step_now, key=i, untilt_deg=round(ang, 1), dz=round(self.dz, 4))
        hit_z = max(hit_z, floor)
        if i == 0 and getattr(self, 'dz_base', None) is None: self.dz_base = self.dz
        q = self.q_s
        t = k['centre'][:2] - self.lead
        cru = self.cruise_ball - self.dz
        al = k['top'] + TRAVEL_CLEAR - self.dz if i > 0 else cru
        lad = getattr(self, 'lad_keys', {}).get(i)
        if lad is not None:
            if lad.get('hover') is not None: t = lad['hover']
            return [self.go(arm, np.r_[t, hit_z], q, grip=0., step=0.005, tol=0.003, name=f'hit{i}', patience=3),
                    M.Hold(3, phase='wait'),
                    self.go(arm, np.r_[t, cru], q, grip=0., step=0.008, name=f'up{i}', patience=3)]
        return [self.go(arm, np.r_[t, max(al, floor)], q, grip=0., step=0.006, tol=0.004, name=f'align{i}', patience=3),
                self.go(arm, np.r_[t, hit_z], q, grip=0., step=0.005, tol=0.003, name=f'hit{i}', patience=3),
                M.Hold(3, phase='wait'),
                self.go(arm, np.r_[t, cru], q, grip=0., step=0.008, name=f'up{i}', patience=3)]

    def stick_ok(self, lead, dz):
        """MODEL DEPTH ONLY (always True on the sim path)."""
        if str(self.cfg.get('depth_source', 'sim')) != 'model': return True
        step = float(np.clip(dz - self.dz, -0.015, 0.015))
        new = self.dz + step
        base = getattr(self, 'dz_base', None)
        if base is not None: new = float(np.clip(new, base - 0.05, base + 0.03))
        if abs(new - dz) > 1e-4: self.log(self.step_now, dz_clamped=round(dz - new, 4))
        self.lead, self.dz = lead, new
        return False

    def see_ball(self, obs):
        if str(self.cfg.get('depth_source', 'sim')) == 'model': return self.see_ball_rgb(obs)
        return self.see_ball_depth(obs)

    def see_ball_rgb(self, obs, win=26):
        """MODEL DEPTH ONLY - the ball's HEIGHT from RGB, no depth."""
        from pg_agent.camera_geometry import nominal_cameras, project
        arm = self.plan_['arm']; tcp = self.tcp(obs, arm)
        if getattr(self, 'lead', None) is None: return None
        xy = tcp[:2] + self.lead; zp = float(tcp[2] + self.dz)
        rgb = np.asarray(obs['vision']['cam_head']['color']); m = ball_red(rgb)
        st = getattr(self, 'static_red', None)
        if st is not None: m &= ~st
        cam = nominal_cameras({k: np.asarray(v, float) for k, v in obs['state'].items()})['cam_head']
        uv0 = project(cam, np.r_[xy, zp])[0][0]
        H, W = m.shape; yy, xx = np.mgrid[0:H, 0:W]
        m &= np.hypot(xx - uv0[0], yy - uv0[1]) < win
        if m.sum() < 6: return None
        lab, n = SC.label(m); best = max(range(1, n + 1), key=lambda i: int((lab == i).sum()))
        ys, xs = np.nonzero(lab == best)
        if len(xs) < 6: return None
        K = cam['K']; T = cam['camera_to_world']; o = T[:3, 3]
        r = T[:3, :3] @ np.array([(xs.mean() - K[0, 2]) / K[0, 0], (ys.mean() - K[1, 2]) / K[1, 1], 1.]); r /= np.linalg.norm(r)
        w = o[:2] - xy; a = r[:2]; t = -(a @ w) / max(float(a @ a), 1e-12)
        return np.r_[xy, float(o[2] + t * r[2])]

    def see_ball_depth(self, obs):
        """The red ball's centre from the head camera: strongly red pixels (hue within 10 deg of 0; the red bar is 338)
        higher than the bars (> bar top + 6 mm), within 25 cm of the hand. The visible cap's centroid sits about a third
        of a radius toward the camera; its height matches the mallet origin (calibrated, no offset)."""
        P = SC.cloud(obs, 'cam_head'); rgb = np.asarray(obs['vision']['cam_head']['color'])
        h, s, v = SC.hsv_of(rgb)
        tcp = self.tcp(obs, self.plan_['arm'])
        m = ((h < 25) | (h > 335)) & (s > 0.6) & (v > 0.3) & (P[..., 2] > self.fest['top'] + 0.012) & \
            (np.linalg.norm(P[..., :2] - tcp[:2], axis=-1) < 0.25)
        if m.sum() < 6: return None
        pts = P[m]; c = np.median(pts, 0)
        pts = pts[np.linalg.norm(pts - c, axis=1) < 0.025]
        if len(pts) < 5: return None
        c = np.median(pts, 0)
        return c
