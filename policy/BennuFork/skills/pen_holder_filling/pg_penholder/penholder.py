import math
import numpy as np
from pg_agent import robot as S
from pg_agent import skills as K
from pg_agent.perception import backproject, clean_points, erode
from pg_agent.camera_geometry import nominal_cameras
from pg_agent import segment
from pg_agent.rigid import rotation
from pg_penholder import kin

Q = dict(pen=['pen', 'marker', 'highlighter', 'writing instrument', 'object'], holder=['pen holder', 'orange cup', 'pencil cup'])
HOLD_AT = np.array([0.05, -0.13])
SLOTS = [(-0.007, 0.007), (0.007, -0.007), (-0.007, -0.007), (0.007, 0.007)]
T = dict(grasp_above_table=0.012, lift_z=1.0, drop_clear=0.025, grasp_off=0.2, fast=0.012, slow=0.006, hold_z=0.055, cone=90., head_free=40.,
         release_by=960, stage_y=-0.08, cramp_reach=0.16, push_to=0.14, reach_vert=0.48, slot_pick=1., drop_reach=0.40, regrip=0., push_mode=0., lift_h=0., slot_r=0.012, wrist_clear=0.03, long_L=0.16, long_drop=0., grip_hold=0., order=0., thick_w=0.018, retry=0., demo_hold=0., dh_z=0.08, dh_lift=0.15, dh_x=0.06, dh_y=-0.14, dh_psi_lo=30., dh_psi_hi=85., dh_rmin=0.25, dh_pre_x=0.04, dh_pre_y=0.0, bank=0., bank_from=1., cage=0., track=0., cage_release_by=1080, slide_max=0.15, slot_thick=0., slot_thick_w=0.023, thick_h=0.0225, rise_top=0., near_dx=0., grip_end=0.03, slide_cap=0., rgb_down=0., slide_push=0., ins_floor=0., near_min_hang=0., slip_check=0., push_fix=0., end_psi=0., push_stand=0., last_thin=0., last_thin_w=0.018, pen_budget=0., regrip_miss=0., near_tilt=1., home=1., home_by=0., side_exit=0., cramp_free=0.55, no65=0., free_near=0., slot_far=0., reach_cap=0.56, pitch_inplace=0., jcarry=0., jstep=0.15, short_fix=0., short_L=0.10, short_hang=0.11, edge_push=0., edge_op=0.61, free_near_y=9., miss_retry=0., miss_by=760., top_fix=0., top_tol=0.008, recount=0., recount_by=780., recount_last=850., recount_x=0.22, recount_bank=1., recount_right=0., recount_split=0.0, recount_hmin=0., wall_slot=0., wall_r=0.016, wall_from=2., wall_tops=1.,
         lean=0., lean_phi=25., lean_min=10., lean_hand=15., lean_r=0.010, lean_fan=0.009, lean_d=0.055, lean_tcp=0.035, lean_from=0., lean_pre=0.06, lean_carry=0.05, lean_d2=0., lean_wc=-1., lean_grip=0.,
         tilt=0., tilt_deg=20., tilt_lift=0.02, tilt_r=0.013, tilt_fan=0.008, tilt_d=0.05, tilt_d2=0.035, tilt_grip=1., tilt_pre=0.06, tilt_bias=0., tilt_tau=0., tilt_wc=-1., tilt_spear=0., tilt_c=0.05, tilt_r2=0., tilt_hdown=35., tilt_step=5., tilt_end=0., tilt_long=0., tilt_long1=0.,
         seat=0., seat_bias=0., seat_r=0., seat_wc=-1., seat_side=0., seat_side_h=0.015, seat_side_from=2., seat_tops=0., seat_spiral=0., seat_spiral_from=2., seat_deep=0., seat_wc_held=-1., seat_retry=0., seat_retry_h=0.025, seat_retry_d=0.015, seat_retry_up=0.03, seat_retry_dz=0., seat_grip=0., seat_wc_from=0.,
         reach=0., reach_soft=0.48, reach_goal=0.46, reach_th2=55., reach_th3=50., reach_shift=1., reach_hang=0.07, reach_up_th=58., reach_free=0., reach_end=0., reach_low=0., reach_low_h=0.03, reach_ik=0., reach_lean=0., reach_lean_z=0.006, reach_lean_op=0.5, reach_lean_w=0., reach_ik_goal=0., reach_lean_k=0., reach_ik_ns=0.)


_END_T = None


def _end_templates():
    """RGB strips of lying pens, down end first (48 along x 7 across x RGB)."""
    global _END_T
    if _END_T is None:
        from pathlib import Path
        _END_T = np.load(Path(__file__).with_name('pen_end_templates.npz'))['down_first'].astype(np.float32).reshape(-1, 48 * 7 * 3)
    return _END_T


def _bilinear(img, u, v):
    H, W = img.shape[:2]; u = np.clip(u, 0, W - 1.001); v = np.clip(v, 0, H - 1.001); u0 = np.floor(u).astype(int); v0 = np.floor(v).astype(int)
    du = (u - u0)[..., None]; dv = (v - v0)[..., None]
    return img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv) + img[v0 + 1, u0] * (1 - du) * dv + img[v0 + 1, u0 + 1] * du * dv


def pen_strip(rgb, mask, cam, c, a, s0, s1, na=48, nc=7):
    Tcw = np.linalg.inv(cam['camera_to_world']); K = cam['K']
    def proj(pw):
        pc_ = Tcw[:3, :3] @ np.r_[pw, S.TABLE_Z + 0.01] + Tcw[:3, 3]; return np.array([K[0, 0] * pc_[0] / pc_[2] + K[0, 2], K[1, 1] * pc_[1] / pc_[2] + K[1, 2]])
    p0 = proj(c + s0 * a); p1 = proj(c + s1 * a)
    ys, xs = np.nonzero(mask); P2 = np.c_[xs, ys].astype(float)
    ax = p1 - p0; ax = ax / max(np.linalg.norm(ax), 1e-6); nr = np.array([-ax[1], ax[0]])
    sp = (P2 - p0) @ ax; tp = (P2 - p0) @ nr; lo, hi = np.percentile(sp, [1, 99]); tc = np.median(tp); wpx = max(3., np.percentile(tp, 95) - np.percentile(tp, 5))
    s_ = np.linspace(lo, hi, na); t_ = np.linspace(-0.4 * wpx, 0.4 * wpx, nc) + tc
    U = p0[0] + s_[:, None] * ax[0] + t_[None, :] * nr[0]; V = p0[1] + s_[:, None] * ax[1] + t_[None, :] * nr[1]
    return _bilinear(rgb.astype(float) / 255., U, V).astype(np.float32)


def lean_pose(qf, hang, centre, rim, radius, width, k, tau_cap=None):
    D = np.asarray(centre, float) - S.SHOULDER['left'][:2]; D = D / np.linalg.norm(D); nD = np.array([-D[1], D[0]])
    a3 = S.approach_axis(qf); ah = a3[:2]; n_ = float(np.linalg.norm(ah))
    if n_ < 0.3: return None
    ah = ah / n_; cosd = float(ah @ D)
    e = math.degrees(math.asin(float(np.clip(a3[2], -1., 1.))))
    tau = float(np.clip(e / max(cosd, 0.5) + T['lean_hand'], min(T['lean_min'], T['lean_phi']), T['lean_phi']))
    if tau_cap is not None: tau = min(tau, float(tau_cap))
    q = S.rotate_about_world(qf, [nD[0], nD[1], 0.], math.radians(tau))
    off = -T['lean_r'] * D + (1., -1.)[int(k) % 2] * T['lean_fan'] * nD
    rmax = max(0.004, radius - 0.003 - 0.5 * width - 0.006)
    if np.linalg.norm(off) > rmax: off = off * rmax / np.linalg.norm(off)
    st, ct = math.sin(math.radians(tau)), math.cos(math.radians(tau))
    d_in = min(T['lean_d2'] if (T['lean_d2'] > 0 and int(k) >= 2) else T['lean_d'], hang * ct - T['lean_tcp'])
    az = float(S.approach_axis(q)[2]); z_ins = rim - d_in + hang * ct
    if az > 0.05: z_ins = max(z_ins, rim + (T['lean_wc'] if T['lean_wc'] >= 0 else T['wrist_clear']) + 0.145 * az)
    ah2 = S.approach_axis(q)[:2]; ah2 = ah2 / max(1e-6, float(np.linalg.norm(ah2)))
    return dict(q=q, ah=ah2, D=D, tau=tau, e=e, off=off, d_in=d_in, az=az, tcp_xy=np.asarray(centre, float) + off + hang * st * D, z_ins=z_ins,
                z_carry=rim + hang * ct + T['lean_carry'])


def _pose(obs, arm): return np.asarray(obs['state'][f'{arm}_ee_pose'], float)
def _opening(obs, arm): return float(obs['state'][f'{arm}_ee_joint_state'][0])


class Ways(K.Skill):
    """Follow a list of wrist poses with one arm (optionally a gripper command along the way)."""
    name = 'ways'

    def __init__(self, arm, way, gripper=None, step=None, phase='carry', tol=0.010, patience=6):
        super().__init__(arm); self.way = list(way); self.g = gripper; self.stp = step; self.ph = phase; self.tol = tol; self.pat = patience

    def step(self, obs):
        self.calls += 1
        if self.calls > 120: return self.finish(False, reason='ways timeout')
        r = self.follow(obs, self.ph, gripper=self.g, step=self.stp, tol=self.tol, patience=self.pat)
        if r == 'done': return self.finish(True)
        if r == 'stuck': return self.finish(False, reason='stuck', left=len(self.way))
        return r


class Par(K.Skill):
    """One Ways per arm, run in the same decisions (parallel proposals); an arm whose Ways has ended holds (pen_f9c par_home)."""
    name = 'par'

    def __init__(self, ways):
        super().__init__('left'); self.ways = dict(ways); self.res = {}

    def step(self, obs):
        self.calls += 1
        arms = {}
        for a in ('left', 'right'):
            w = self.ways.get(a)
            p = w.step(obs) if (w is not None and a not in self.res) else None
            if w is not None and p is None and a not in self.res: self.res[a] = w.result
            arms[a] = dict(p, arm=a) if p is not None else dict(skill='hold', arm=a, phase='hold', steps=4)
        if all(x['skill'] == 'hold' for x in arms.values()):
            return self.finish(all(r.get('ok', False) for r in self.res.values()), arms={a: r.get('ok') for a, r in self.res.items()})
        return dict(skill='parallel', phase='retreat', arms=arms)


class PenHolder:
    def __init__(self, cfg, perception):
        self.cfg = cfg; self.per = perception; self.skill = None; self.events = []; self.initial = None
        T.update({k[4:]: float(v) for k, v in dict(cfg).items() if str(k).startswith('pen_') and k[4:] in T})
        self.stage = 'start'; self.empty = 0; self.excluded = []; self.pens0 = []; self.held_holder = False; self.lifted = 0.; self.release_seq = []; self.bank_seq = []; self.holder_seq = []; self.holder_phase = ''; self.queue = []; self.n_done = 0; self.fails = 0; self.holder = None; self.cur = None; self.plan = []

    def scene(self, obs):
        """Head-camera instances: pens (lying, elongated) and the holder (tall, open top). Each instance keeps its own mask
        (pens often lie < 6 cm apart, so no centroid fusion)."""
        state = {k: np.asarray(v, float) for k, v in obs['state'].items()}
        cam = nominal_cameras(state)['cam_head']; rgb = obs['vision']['cam_head']['color']; depth = np.asarray(obs['vision']['cam_head']['depth'], np.float32)
        res = segment.text_masks(rgb, Q['pen'] + Q['holder'], min_score=0.3)
        tips = [S.tcp_position(state[f'{a}_ee_pose']) for a in ('left', 'right')]
        def inst(keys):
            out = []
            for q in keys:
                for r in sorted(res.get(q, []), key=lambda r: -r['score']):
                    if r['area'] < 40: continue
                    if any((r['mask'] & o['mask']).sum() > 0.5 * min(r['area'], o['area']) for o in out): continue
                    pts = clean_points(backproject(cam, depth, r['mask'], 1))
                    pts = pts[(pts[:, 2] > S.TABLE_Z + 0.002) & (pts[:, 2] < S.TABLE_Z + 0.30)]
                    if len(pts) < 15: continue
                    c = pts.mean(0)
                    if c[1] < -0.36 or any(np.linalg.norm(c - t) < 0.06 for t in tips): continue
                    out.append(dict(query=q, score=r['score'], area=r['area'], mask=r['mask'], points=pts, centroid=c))
            return out
        allh = inst(Q['holder'])
        self.holder_top_seen = max((float(np.percentile(h['points'][:, 2], 98)) for h in allh), default=None)
        tall = [h for h in allh if float(np.percentile(h['points'][:, 2], 98)) > S.TABLE_Z + 0.09]
        self.holder_tall_c = None
        if tall:
            hp = max(tall, key=lambda h: len(h['points']))['points']; rg = hp[hp[:, 2] > np.percentile(hp[:, 2], 98) - 0.02]
            self.holder_tall_c = 0.5 * (np.percentile(rg[:, :2], 3, 0) + np.percentile(rg[:, :2], 97, 0))
        holders = [h for h in allh if np.ptp(h['points'][:, 2]) > 0.06]
        hold = None
        if holders:
            h = max(holders, key=lambda h: len(h['points'])); p = h['points']
            if self.holder is not None: p = p[p[:, 2] < self.holder['rim'] + 0.006]
            if len(p) < 10: p = h['points']
            top = float(np.percentile(p[:, 2], 98)) if self.holder is None else min(self.holder['rim'], float(np.percentile(p[:, 2], 98)))
            ring = p[p[:, 2] > top - 0.02]
            if len(ring) < 5: ring = p
            lo, hi = np.percentile(ring[:, :2], 3, 0), np.percentile(ring[:, :2], 97, 0)
            centre = 0.5 * (lo + hi); radius = float(0.25 * ((hi - lo).sum()))
            hold = dict(centre=centre, rim=(self.holder['rim'] if self.holder is not None else top), radius=radius, points=p)
        pens = []
        for o in inst(Q['pen']):
            p = o['points']
            if np.ptp(p[:, 2]) > 0.05 or p[:, 2].max() > S.TABLE_Z + 0.05: continue
            if p[:, 0].mean() > (T['recount_x'] if getattr(self, 'recounting', False) else 0.05): continue
            if hold is not None and np.linalg.norm(p[:, :2].mean(0) - hold['centre']) < hold['radius'] + 0.02: continue
            xy = p[:, :2]; c = xy.mean(0); w, v = np.linalg.eigh(np.cov((xy - c).T)); a = v[:, 1]
            s = (xy - c) @ a; s0, s1 = np.percentile(s, [1, 99]); L = s1 - s0
            ww = float(np.ptp(np.percentile((xy - c) @ np.array([-a[1], a[0]]), [3, 97])))
            if not (0.08 < L < 0.24 or (0.045 < L <= 0.08 and L > 1.8 * ww)): continue
            mid = c + 0.5 * (s0 + s1) * a
            e0 = p[s < s0 + 0.2 * L]; e1 = p[s > s1 - 0.2 * L]
            h0 = float(np.percentile(e0[:, 2], 90)) if len(e0) > 3 else 9.; h1 = float(np.percentile(e1[:, 2], 90)) if len(e1) > 3 else 9.
            t = (xy - c) @ np.array([-a[1], a[0]])
            w0 = float(np.ptp(t[s < s0 + 0.2 * L])) if len(e0) > 3 else 9.; w1 = float(np.ptp(t[s > s1 - 0.2 * L])) if len(e1) > 3 else 9.
            down = -a if (h0 + 0.5 * w0) < (h1 + 0.5 * w1) else a
            if T['rgb_down'] > 0:
                try:
                    st_ = pen_strip(rgb, o['mask'], cam, c, a, s0, s1).ravel(); Tm = _end_templates()
                    d0 = float(np.min(np.sum((Tm - st_) ** 2, 1))); d1 = float(np.min(np.sum((Tm - pen_strip(rgb, o['mask'], cam, c, a, s0, s1)[::-1].ravel()) ** 2, 1)))
                    down = -a if d0 < d1 else a
                except Exception as exc:
                    self.log(-1, rgb_down_error=str(exc)[:120])
            pens.append(dict(mid=mid, axis=a, down=down, length=float(L), top=float(np.percentile(p[:, 2], 95)), ends=[h0, h1], widths=[w0, w1],
                             score=o['score'], points=p))
        return pens, hold

    def log(self, step, **kw):
        kw = {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
        self.events.append(dict(step=step, **kw))

    def context(self):
        return dict(stage=self.stage + (f':{self.skill.name}:{self.skill.sub}' if self.skill is not None else ''), done=self.n_done, events=self.events[-12:])

    def run_skill(self, obs):
        p = self.skill.step(obs)
        if p is not None: return p, None
        r = self.skill.result; self.skill = None; return None, r

    def proposal(self, obs, step, initial=None):
        p = self._proposal(obs, step, initial)
        if T['grip_hold'] > 0: return self.hold_grips(p)
        if T['tilt'] > 0 and T['tilt_grip'] > 0 and getattr(self, 'tilt', None) is not None and self.held_holder: return self.hold_right(p)
        return p

    def hold_right(self, p):
        """TILT: the executor commands every hand that has no 'gripper' field at its MEASURED opening (controller.execute), so the right
        hand's squeeze on the lifted, tilted holder would relax while the left arm works. Command the right hand closed in every action."""
        if not isinstance(p, dict): return p
        def closed(k):
            if 'gripper' in k: return k
            k = dict(k)
            if k.get('skill') == 'hold': k.update(skill='move_delta', delta_xyz=[0., 0., 0.])
            if k.get('skill') == 'move_delta': k['gripper'] = 0.
            return k
        if p.get('skill') == 'parallel':
            return dict(p, arms={a: (closed(k) if a == 'right' else k) for a, k in p['arms'].items()})
        if p.get('arm', 'left') == 'right': return closed(p)
        idle = dict(skill='move_delta', arm='right', phase='hold', delta_xyz=[0., 0., 0.], gripper=0., steps=max(1, min(25, int(p.get('steps', 8)))))
        return dict(skill='parallel', phase=p.get('phase', 'hold'), arms={'left': dict(p, arm='left'), 'right': idle})

    def tilt_start(self, o):
        """TILT: lift the held holder tilt_lift and roll the hand tilt_deg about its own (horizontal) approach axis through the TCP. Two
        parallel pads force the holder's axis to stay in their planes, so it tilts with the hand; the top goes to the side of the pad
        axis that points away from the left (placing) shoulder."""
        arm = 'right'; pr = _pose(o, arm); qa = pr[3:].copy(); tp = S.tcp_position(pr)
        a2 = S.approach_axis(qa)[:2]; a2 = a2 / max(1e-6, float(np.linalg.norm(a2)))
        D = np.asarray(self.holder['centre'], float) - S.SHOULDER['left'][:2]; D = D / np.linalg.norm(D)
        t = np.array([a2[1], -a2[0]]); sgn = 1. if float(t @ D) > 0 else -1.; t = sgn * t
        phi = math.radians(T['tilt_deg']); top = tp + np.array([0., 0., T['tilt_lift']]); n = max(2, int(np.ceil(T['tilt_deg'] / T['tilt_step'])))
        way = [S.wrist_pose_for_tcp(top, qa)] + [S.wrist_pose_for_tcp(top, S.rotate_about_world(qa, [a2[0], a2[1], 0.], sgn * phi * (k + 1) / n)) for k in range(n)]
        if T['tilt_bias'] != 0: self.holder = dict(self.holder, centre=np.asarray(self.holder['centre'], float) + T['tilt_bias'] * a2)
        self.tilt = dict(t=t, a=a2, sgn=sgn, q0=qa, tcp0=tp.copy(), centre0=np.asarray(self.holder['centre'], float).copy(), rim0=float(self.holder['rim']), h=float(self.holder['rim'] - tp[2]))
        self.log(-1, holder_tilt=dict(deg=T['tilt_deg'], lift=T['tilt_lift'], t=np.round(t, 2).tolist(), h=round(self.tilt['h'], 3),
                                      reach=[round(S.wrist_reach(arm, w[:3]), 3) for w in (way[0], way[-1])]))
        return Ways(arm, way, step=0.004, phase='carry', patience=6, tol=0.008)

    def tilt_geom(self, obs):
        """Mouth of the tilted holder from where the holding hand really is: axis u = (hand rotation since the grip) z, mouth centre =
        grip point + h u. Updates self.holder (centre = mouth centre xy, rim = mouth centre height)."""
        tl = self.tilt; pr = _pose(obs, 'right'); tp = S.tcp_position(pr)
        u = rotation(pr[3:]) @ (rotation(tl['q0']).T @ np.array([0., 0., 1.])); u = u / np.linalg.norm(u)
        base = np.r_[tl['centre0'] + (tp[:2] - tl['tcp0'][:2]), tp[2]]; c = base + tl['h'] * u
        phi = math.acos(float(np.clip(u[2], -1., 1.))); th = u[:2] / max(1e-6, float(np.linalg.norm(u[:2]))) if phi > math.radians(3.) else tl['t']
        self.holder = dict(self.holder, centre=c[:2].copy(), rim=float(c[2]))
        return dict(c=c, phi=phi, t=th, u=u)

    def untilt(self, o):
        """Roll the holder back upright, set it down where it is; holder belief back to a standing holder."""
        tl = self.tilt; self.tilt = None; arm = 'right'; pr = _pose(o, arm); tp = S.tcp_position(pr)
        u = rotation(pr[3:]) @ (rotation(tl['q0']).T @ np.array([0., 0., 1.])); deg = math.degrees(math.acos(float(np.clip(u[2], -1., 1.))))
        n = max(1, int(np.ceil((deg - 0.5) / T['tilt_step']))); ax = [tl['a'][0], tl['a'][1], 0.]
        way = [S.wrist_pose_for_tcp(tp, S.rotate_about_world(tl['q0'], ax, tl['sgn'] * math.radians(deg) * (n - 1 - k) / n)) for k in range(n)]
        way.append(S.wrist_pose_for_tcp(np.r_[tp[:2], tl['tcp0'][2] - 0.002], tl['q0']))
        self.holder = dict(self.holder, centre=tl['centre0'] + (tp[:2] - tl['tcp0'][:2]), rim=tl['rim0'])
        self.log(-1, holder_untilt=dict(deg=round(deg, 1), dz=round(float(tp[2] - tl['tcp0'][2]), 3)))
        return Ways(arm, way, gripper=0., step=0.004, phase='place', patience=6, tol=0.008)

    def hold_grips(self, p):
        """pg_agent's executor commands a hand that has no 'gripper' field (and the other arm of a single-arm action) at its
        MEASURED opening, so an object prying the jaws open loosens the grip step by step (right hand on the holder
        0.63 -> 0.80 in b17orc; same bug found by the pourx line). Keep every closed hand commanded closed: remember the
        last commanded close per arm and put it into every action, the idle arm as a zero move with that gripper."""
        if not isinstance(p, dict): return p
        cmd = self.__dict__.setdefault('grip_cmd', {'left': None, 'right': None})
        kids = list(p['arms'].values()) if p.get('skill') == 'parallel' else [p]
        for k in kids:
            if 'gripper' in k: cmd[k['arm']] = float(k['gripper']) if float(k['gripper']) < 0.5 else None
        if p.get('skill') == 'parallel':
            for k in kids:
                if cmd[k['arm']] is not None and 'gripper' not in k:
                    if k.get('skill') == 'hold': k.update(skill='move_delta', delta_xyz=[0., 0., 0.])
                    k['gripper'] = cmd[k['arm']]
            return p
        arm = p.get('arm', 'left'); other = 'right' if arm == 'left' else 'left'
        if cmd[arm] is not None and 'gripper' not in p:
            if p.get('skill') == 'hold': p = dict(p, skill='move_delta', delta_xyz=[0., 0., 0.])
            if p.get('skill') == 'move_delta': p = dict(p, gripper=cmd[arm])
        if cmd[other] is None: return p
        steps = int(p.get('steps', 8))
        idle = dict(skill='move_delta', arm=other, phase='hold', delta_xyz=[0., 0., 0.], gripper=cmd[other], steps=max(1, min(25, steps)))
        return dict(skill='parallel', phase=p.get('phase', 'hold'), arms={arm: dict(p, arm=arm), other: idle})

    def _proposal(self, obs, step, initial=None):
        if initial and self.initial is None: self.initial = {k: np.asarray(v, float) for k, v in initial.items()}
        for _ in range(8):
            if self.skill is not None:
                p, r = self.run_skill(obs)
                if p is not None: return p
                nxt = self.on_result(obs, step, r)
                if nxt is not None: return nxt
                continue
            p = self.decide(obs, step)
            if p is not None: return p
        return dict(skill='hold', arm='left', phase='observe', steps=2)

    def decide(self, obs, step):
        if self.stage == 'start':
            pens, hold = self.scene(obs)
            self.log(step, scene=dict(pens=[dict(mid=p['mid'].round(3).tolist(), L=round(p['length'], 3), down=p['down'].round(2).tolist(),
                                                ends=[round(e - S.TABLE_Z, 3) for e in p['ends']]) for p in pens],
                                      holder=None if hold is None else dict(c=hold['centre'].round(3).tolist(), rim=round(hold['rim'], 3), r=round(hold['radius'], 3))))
            if hold is None:
                self.fails += 1
                if self.fails > 3: self.stage = 'home'; return None
                return dict(skill='hold', arm='left', phase='observe', steps=3)
            self.holder = hold; self.pens0 = pens
            if T['cramp_free'] > 0 and self.cramped(hold) and self.left_drop_reach(hold['centre'], hold['rim']) < (T['cramp_free'] if T['cramp_free'] < 1 else T['drop_reach']):
                self.pushed = True; self.log(step, cramp_free=hold['centre'].round(3).tolist())
                self.stage = 'pen'; return None
            if T['free_near'] > 0 and np.linalg.norm(hold['centre'] - HOLD_AT) < T['free_near'] and hold['centre'][1] < T['free_near_y']:
                self.pushed = True; self.log(step, free_near=hold['centre'].round(3).tolist())
                self.stage = 'pen'; return None
            self.skill = self.holder_grip_demo(obs, hold) if T['demo_hold'] > 0 else self.holder_grip(obs, hold)
            self.stage = 'holder'; return None
        if self.stage == 'pen':
            if self.n_done >= (6 if T['retry'] > 0 else getattr(self, 'n_max', 4)) or step > (T['cage_release_by'] if getattr(self, 'caged', False) else T['home_by'] or T['release_by']) or self.fails >= (8 if T['retry'] > 0 else 6) \
                    or (getattr(self, 'n_recount', 0) > 0 and step > T['recount_last']):
                if self.n_done >= getattr(self, 'n_max', 4) and self.recount_start(obs, step): return None
                self.stage = 'home'; return None
            pens, h_now = self.scene(obs)
            self.log(step, holder_now=None if h_now is None else dict(c=np.round(h_now['centre'], 3).tolist(), r=round(h_now['radius'], 3), n=int(len(h_now['points'])), b=np.round(self.holder['centre'], 3).tolist()))
            if T['demo_hold'] > 0 and h_now is not None and self.held_holder and np.linalg.norm(h_now['centre'] - self.holder['centre']) < 0.04:
                self.holder = dict(self.holder, centre=np.asarray(h_now['centre'], float))
                if T['demo_hold'] > 1: self.holder['rim'] = float(h_now['rim'])
            if T['track'] > 0 and not self.held_holder and h_now is not None and np.linalg.norm(h_now['centre'] - self.holder['centre']) < 0.03:
                self.holder = dict(self.holder, centre=np.asarray(h_now['centre'], float))
            cand = []
            if T['short_fix'] > 0: self.short_relook(step, pens)
            for p0 in self.pens0:
                if any(np.linalg.norm(p0['mid'] - e) < 0.03 for e in self.excluded): continue
                near = [p for p in pens if np.linalg.norm(p['mid'] - p0['mid']) < 0.03]
                if T['short_fix'] > 0 and near and near[0]['length'] < p0['length'] - 0.015:
                    self.log(step, short_keep=dict(mid=np.round(p0['mid'], 3).tolist(), L0=round(p0['length'], 3), L=round(near[0]['length'], 3))); near = []
                cand.append(near[0] if near else p0)
            if not cand:
                if T['retry'] > 0 and not getattr(self, '_retried', False) and step < T['release_by'] - 150:
                    self._retried = True; self.excluded = []; self.pens0 = [p for p in pens]
                    self.log(step, second_pass=len(self.pens0))
                    if self.pens0: return dict(skill='hold', arm='left', phase='observe', steps=2)
                if T['miss_retry'] > 0 and getattr(self, 'missed', None) and not getattr(self, '_miss_retried', False) and step < T['miss_by']:
                    self._miss_retried = True
                    self.excluded = [e for e in self.excluded if all(np.linalg.norm(e - m_) > 1e-6 for m_ in self.missed)]
                    self.log(step, miss_retry=[np.round(m_, 3).tolist() for m_ in self.missed]); self.missed = []
                    return dict(skill='hold', arm='left', phase='observe', steps=2)
                self.log(step, all_excluded=True)
                if self.recount_start(obs, step): return None
                self.stage = 'home'; return None
            hc = self.holder['centre']
            if T['order'] > 0:
                def cls(p):
                    w = max(p['widths']) if p.get('widths') else 0.
                    return 0 if w > T['thick_w'] else (1 if p['length'] > T['long_L'] else 2)
                pen = min(cand, key=lambda p: (cls(p), np.linalg.norm(p['mid'] - hc)))
            else:
                pool = cand
                if T['last_thin'] > 0 and len(cand) > 1:
                    def thin_(p): return max([w for w in p.get('widths') or [0.] if w < 1.] or [0.]) <= T['last_thin_w']
                    th = [p for p in cand if thin_(p)]
                    if len(th) == 1: pool = [p for p in cand if not thin_(p)]
                if T['tilt'] > 0 and T['tilt_long1'] > 0 and self.held_holder and getattr(self, 'tilt', None) is not None:
                    lg_ = [p for p in pool if p['length'] >= T['long_L']]
                    if lg_ and len(lg_) < len(pool): pool = lg_; self.log(step, tilt_long_first=len(lg_))
                pen = min(pool, key=lambda p: np.linalg.norm(p['mid'] - hc))
            self.cur = pen; sk = None
            self.pen_arm = 'right' if (T['recount_right'] > 0 and getattr(self, 'recounting', False) and not self.held_holder
                                       and pen['mid'][0] > T['recount_split']) else 'left'
            for k_ in range(4):
                self._opt_idx = k_; sk = self.pen_skill(obs, pen, self.pen_arm) if self.pen_arm != 'left' else self.pen_skill(obs, pen)
                if sk is not None: break
            self._opt_idx = 0
            if sk is None:
                self.fails += 1; self.excluded.append(pen['mid']); self.log(step, pen_unreachable=pen['mid'].round(3).tolist())
                return dict(skill='hold', arm='left', phase='observe', steps=2)
            self.pen_t0 = step; self.skill = sk; self.log(step, pen=pen['mid'].round(3).tolist(), L=round(pen['length'], 3), slot=SLOTS[self.n_done % 4]); return None
        if self.stage == 'recount_look':
            self.recounting = True
            pens, _ = self.scene(obs)
            if T['recount_hmin'] > 0:
                pens = [p_ for p_ in pens if np.linalg.norm(p_['mid'] - self.holder['centre']) >= T['recount_hmin']]
            self.log(step, recount=[dict(mid=np.round(p_['mid'], 3).tolist(), L=round(p_['length'], 3)) for p_ in pens])
            if not pens or self.fails >= 6: self.recounting = False; self.stage = 'home'; return None
            self.pens0 = pens; self.excluded = []; self.n_max = self.n_done + len(pens); self.stage = 'pen'
            return None
        if self.stage == 'home':
            self.skill = self.release(obs); self.stage = 'homing'; return None
        if self.stage == 'done':
            return dict(skill='hold', arm='left', phase='done', steps=25)
        return None

    def on_result(self, obs, step, r):
        self.log(step, result={k: v for k, v in r.items() if k in ('skill', 'ok', 'reason', 'left')}, stage=self.stage)
        if self.stage == 'holder':
            if not r['ok'] and self.holder_seq and self.holder_seq[0] is not None and r.get('skill') == 'ways' and self.holder_phase == 'approach':
                self.log(step, holder_not_gripped=True); self.holder_seq = [lambda o: self.right_away(o)]
            while self.holder_seq:
                nxt = self.holder_seq.pop(0)(obs)
                if nxt is not None: self.skill = nxt; return None
            self.stage = 'pen'; return None
        if self.stage == 'penseq':
            if (T['pen_budget'] > 0 and not r['ok'] and getattr(self, 'pen_phase', '') != 'pick'
                    and step - getattr(self, 'pen_t0', step) > T['pen_budget'] and _opening(obs, 'left') < 0.9):
                self.fails += 1; self.excluded.append(self.cur['mid']); self.pen_seq = []
                self.log(step, pen_budget_abort=self.cur['mid'].round(3).tolist())
                pl = _pose(obs, 'left'); t = self.initial['left']
                self.skill = Ways('left', [np.r_[pl[:2], max(pl[2], 1.05), pl[3:]], np.r_[t[0], t[1] + 0.05, 1.05, pl[3:]]], gripper=0., step=T['fast'], phase='retreat', patience=4)
                self.stage = 'parking'; self._drop_after_park = True; return None
            if not r['ok'] and getattr(self, 'pen_phase', '') in ('pick',):
                self.fails += 1; self.excluded.append(self.cur['mid'])
                if T['miss_retry'] > 0 and not self.__dict__.pop('_lost_pen', False): self.missed = getattr(self, 'missed', []) + [self.cur['mid']]
                pa_ = getattr(self, 'pen_arm', 'left')
                if _opening(obs, pa_) < 0.9: self.skill = Grip(pa_, 1.); self.stage = 'parking'; return None
                self.stage = 'pen'; return None
            if self.pen_seq:
                self.skill = self.pen_seq.pop(0)(obs); return None
            self.n_done += 1; self.excluded.append(self.cur['mid'])
            self.drop_offs = getattr(self, 'drop_offs', []) + [getattr(self, 'cur_slot', np.zeros(2))]
            if T['bank'] > 0 and self.held_holder and self.n_done >= int(T['bank_from']):
                self.stage = 'banking'; self.skill = self.bank_stage(obs); return None
            self.stage = 'pen'; return None
        if self.stage == 'parking':
            if getattr(self, '_drop_after_park', False): self._drop_after_park = False; self.skill = Grip('left', 1.); return None
            self.stage = 'pen'; return None
        if self.stage == 'banking':
            while self.bank_seq:
                nxt = self.bank_seq.pop(0)(obs)
                if nxt is not None: self.skill = nxt; return None
            self.stage = 'pen'; return None
        if self.stage == 'recount':
            self.stage = 'recount_look'; return dict(skill='hold', arm='left', phase='observe', steps=2)
        if self.stage == 'recount_bank':
            if self.rc_seq: self.skill = self.rc_seq.pop(0)(obs); return None
            self.stage = 'recount_look'; return dict(skill='hold', arm='left', phase='observe', steps=2)
        if self.stage == 'homing':
            if self.release_seq: self.skill = self.release_seq.pop(0)(obs); return None
            self.stage = 'done'; return None
        return None

    def cramped(self, hold):
        q = S.grasp_quaternion(0., 0.); a = S.approach_axis(q)[:2]
        pre = np.r_[hold['centre'] - (hold['radius'] + 0.07) * a, S.TABLE_Z + T['hold_z']]
        return S.wrist_reach('right', S.wrist_from_tcp(pre, q)) < T['cramp_reach']

    def holder_push(self, obs, hold):
        """Right hand, fingers closed, approach -X (psi 90): come down beside the holder's +X side at 3 cm (below its centre of
        mass: the 0.2 kg holder slides, it does not tip) and push it slowly toward -X to x = push_to; back off, re-perceive and
        grip it from there."""
        arm = 'right'; c = hold['centre']; r = hold['radius']; q = S.grasp_quaternion(90., 0.); z = S.TABLE_Z + 0.03
        W = lambda x, y, zz: S.wrist_pose_for_tcp([x, y, zz], q)
        x0 = c[0] + r + 0.04; x1 = T['push_to'] + r + 0.004
        pose = _pose(obs, arm)
        way = [np.r_[pose[:2], max(pose[2], 0.98), pose[3:]], W(x0, c[1], 0.98), W(x0, c[1], z)]
        if T['push_fix'] > 0:
            zt = max(1.05, hold['rim'] + 0.16)
            way = [np.r_[pose[:2], zt, pose[3:]], np.r_[pose[:2], zt, q], W(x0, c[1], zt), W(x0, c[1], z + 0.05), W(x0, c[1], z)]
        self.push_way = [W(x1, c[1], z)]; self.push_back = [W(x1 + 0.06, c[1], z), W(x1 + 0.06, c[1], 0.98)]
        self.log(-1, holder_push=dict(frm=np.round(c, 3).tolist(), to_x=T['push_to'],
                                      reach=[round(S.wrist_reach(arm, w[:3]), 3) for w in way[1:] + self.push_way]))
        n_ = 1 if T['push_mode'] == 0 else max(1, int(np.ceil((x0 - x1) / 0.03)))
        self.push_way = [W(x0 - (x0 - x1) * (k + 1) / n_, c[1], z) for k in range(n_)]
        def push(o):
            if T['push_mode'] < 2: return Ways(arm, self.push_way, gripper=0., step=0.004, phase='push', patience=4, tol=0.006)
            pose = _pose(o, arm); qa = pose[3:]; a = S.approach_axis(qa)[:2]; a = a / max(1e-6, np.linalg.norm(a))
            if a[0] > -0.85 and a[1] * (c[0] - T['push_to']) / max(1e-6, -a[0]) > 0.06:
                self.log(-1, push_line='planned (hand yaw off)', appr=np.round(a, 2).tolist())
                return Ways(arm, self.push_way, gripper=0., step=0.004, phase='push', patience=4, tol=0.006)
            Wa = lambda xy: S.wrist_pose_for_tcp([xy[0], xy[1], z], qa)
            t_end = max(0., (c[0] - T['push_to']) / -a[0])
            st_ = c - (r + 0.04) * a; en_ = c + t_end * a - (r + 0.004) * a
            n2 = max(1, int(np.ceil(np.linalg.norm(en_ - st_) / 0.03)))
            way = [Wa(st_)] + [Wa(st_ + (en_ - st_) * (k + 1) / n2) for k in range(n2)]
            self.log(-1, push_line=dict(appr=np.round(a, 2).tolist(), start=np.round(st_, 3).tolist(), end=np.round(en_, 3).tolist()))
            self.push_back = [Wa(en_ - 0.06 * a), S.wrist_pose_for_tcp([*(en_ - 0.06 * a), 0.98], qa)]
            return Ways(arm, way, gripper=0., step=0.004, phase='push', patience=4, tol=0.006)
        def back(o): return Ways(arm, self.push_back, gripper=0., step=T['fast'], phase='retreat', patience=3)
        def back_home(o):
            t = self.initial[arm]
            if getattr(self, '_edge_pushed', False):
                pr_ = _pose(o, arm)
                return Ways(arm, [np.r_[pr_[:2], max(pr_[2], 0.98), pr_[3:]], np.r_[t[:2], 0.98, t[3:]], t], gripper=1., step=T['fast'], phase='retreat', patience=4)
            return Ways(arm, [np.r_[t[:2], 0.98, t[3:]], t], gripper=1., step=T['fast'], phase='retreat', patience=4)
        def regrip(o):
            if T['demo_hold'] > 0:
                _, h = self.scene(o); self.pushed = True
                if h is None:
                    self.log(-1, holder_fallen=None); self.fails = 99; return None
                self.holder = dict(self.holder, centre=np.asarray(h['centre'], float), **({'flat_psi': h['flat_psi']} if 'flat_psi' in h else {}))
                self.log(-1, holder_after_push=np.round(h['centre'], 3).tolist(), demo_regrip=True)
                return self._holder_grip_demo(o, self.holder)
            if T['regrip'] <= 0:
                _, h = self.scene(o)
                top = getattr(self, 'holder_top_seen', None)
                if (T['push_fix'] > 0 or T['push_stand'] > 0) and h is None and top is not None and top - S.TABLE_Z > 0.09 and getattr(self, 'holder_tall_c', None) is not None:
                    h = dict(self.holder, centre=np.asarray(self.holder_tall_c, float))
                if (T['push_fix'] > 0 or T['push_stand'] > 0) and h is not None and top is not None and top - S.TABLE_Z > 0.09 and np.linalg.norm(h['centre'] - c) < 0.25:
                    self.log(-1, push_short_standing=np.round(h['centre'], 3).tolist())
                elif h is None or np.linalg.norm(h['centre'] - np.r_[T['push_to'], c[1]]) > 0.08:
                    self.log(-1, holder_fallen=None if top is None else round(top - S.TABLE_Z, 3)); self.fails = 99; return None
                cen = h['centre']
                self.holder = dict(self.holder, centre=np.asarray(cen, float)); self.pushed = True
                self.log(-1, holder_after_push=np.round(cen, 3).tolist(), holder_free=True)
                return None
            _, h = self.scene(o)
            if h is None or np.linalg.norm(h['centre'] - np.r_[T['push_to'], c[1]]) > 0.08:
                self.log(-1, holder_after_push=None if h is None else np.round(h['centre'], 3).tolist())
                h = dict(self.holder, centre=np.r_[T['push_to'] - 0.01, c[1]]) if h is None else h
            self.holder = dict(self.holder, centre=h['centre']); self.log(-1, holder_after_push=np.round(h['centre'], 3).tolist())
            self.pushed = True
            return self.holder_grip(o, self.holder)
        self.holder_seq = [lambda o: Grip(arm, 0.), push, back, back_home, regrip]
        self.holder_phase = 'push'
        return Ways(arm, way, gripper=1., step=T['fast'], phase='approach', patience=4)

    def holder_grip(self, obs, hold, target=None):
        if not getattr(self, 'pushed', False) and self.cramped(hold): return self.holder_push(obs, hold)
        arm = 'right'; c = hold['centre']; r = hold['radius']
        z = S.TABLE_Z + T['hold_z']
        goal_ = HOLD_AT if target is None else np.asarray(target, float)
        if (T['cage'] > 0 or T['slide_cap'] > 0) and T['slide_max'] > 0 and target is None and np.linalg.norm(goal_ - c) > T['slide_max']:
            goal_ = c + (goal_ - c) * T['slide_max'] / np.linalg.norm(goal_ - c)
        tgt = c if np.linalg.norm(c - goal_) < 0.03 else goal_
        best = None
        for psi in ((self._force_psi,) if getattr(self, '_force_psi', None) is not None else (0., -30., -60., -90., 30.)):
            q_ = S.grasp_quaternion(psi, 0.); a_ = S.approach_axis(q_)
            pts = [np.r_[c[:2] - (r + 0.07) * a_[:2], z], np.r_[c[:2] + 0.004 * a_[:2], z], np.r_[tgt + 0.004 * a_[:2], z]]
            rs = [S.wrist_reach(arm, S.wrist_from_tcp(pt, q_)) for pt in pts]
            bad = sum(max(0., 0.28 - x) + max(0., x - 0.48) for x in rs)
            if best is None or bad < best[0] - 1e-6: best = (bad, psi, q_, a_)
        dsl = np.asarray(tgt, float) - c[:2]
        if T['slide_push'] > 0 and np.linalg.norm(dsl) > 0.05 and best[0] < 1e-6:
            dh_ = dsl / np.linalg.norm(dsl); pbest = None
            for psi_ in [float(v) for v in range(-150, 181, 15)]:
                q_ = S.grasp_quaternion(psi_, 0.); a_ = S.approach_axis(q_); a_2 = a_[:2] / np.linalg.norm(a_[:2])
                pts = [np.r_[c[:2] - (r + 0.07) * a_2, z], np.r_[c[:2] + 0.004 * a_2, z], np.r_[tgt + 0.004 * a_2, z]]
                if any(not 0.28 <= S.wrist_reach(arm, S.wrist_from_tcp(pt, q_)) <= 0.48 for pt in pts): continue
                key = float(a_2 @ dh_)
                if pbest is None or key > pbest[0] + 1e-6: pbest = (key, psi_, q_, a_)
            if pbest is not None and pbest[0] > -0.5:
                best = (0., pbest[1], pbest[2], pbest[3]); self.log(-1, slide_push=dict(psi=pbest[1], along=round(pbest[0], 2)))
        _, psi, q, a2 = best; a2 = a2[:2] / np.linalg.norm(a2[:2]); self.hold_dir = a2
        P = lambda xy, zz: S.wrist_pose_for_tcp([xy[0], xy[1], zz], q)
        pre = P(c - (r + 0.07) * a2, z); at = P(c + 0.004 * a2, z)
        self.log(-1, holder_grip_psi=psi)
        self.hold_target = np.asarray(tgt, float); self.holder_phase = 'approach'
        pose = _pose(obs, arm)
        way = [np.r_[pose[:2], max(pose[2], 0.98), pose[3:]], np.r_[pre[:2], 0.98, pre[3:]], pre, at]
        grip_tcp = np.r_[c + 0.004 * a2, z]
        def close(o):
            got = S.tcp_position(_pose(o, arm)); miss = float(np.linalg.norm(got[:2] - grip_tcp[:2]))
            if miss > 0.02 or abs(got[2] - z) > 0.02:
                self.log(-1, holder_grip_short=round(miss, 3)); self.holder_phase = 'missed'
                self.holder_seq = [lambda o2: None]; return self.right_away(o)
            self.holder_phase = 'grip'; return Grip(arm, 0.)
        def carry(o):
            op = _opening(o, arm)
            self.log(-1, holder_grip_opening=round(op, 3))
            if T['edge_push'] > 0 and T['edge_op'] > op >= 0.45 and not getattr(self, '_edge_regripped', False) and not getattr(self, 'pushed', False):
                self._edge_regripped = True; pr_ = _pose(o, arm)
                cands = []
                for dpsi in (30., -30.):
                    ps_ = psi + dpsi; q_ = S.grasp_quaternion(ps_, 0.); a_ = S.approach_axis(q_)[:2]; a_ = a_ / np.linalg.norm(a_)
                    pts = [np.r_[c[:2] - (r + 0.07) * a_, z], np.r_[c[:2] + 0.004 * a_, z], np.r_[tgt + 0.004 * a_, z]]
                    cands.append((sum(max(0., 0.28 - x) + max(0., x - 0.48) for x in [S.wrist_reach(arm, S.wrist_from_tcp(pt, q_)) for pt in pts]), ps_))
                bad_, ps_ = min(cands)
                self.log(-1, edge_regrip=dict(op=round(op, 3), psi=ps_, bad=round(bad_, 3)))
                def again_e(o2):
                    _, h2 = self.scene(o2)
                    if h2 is not None and np.linalg.norm(h2['centre'] - c) < 0.06: self.holder = dict(self.holder, centre=np.asarray(h2['centre'], float))
                    self._force_psi = ps_; self._slow_final = True
                    try: return self.holder_grip(o2, self.holder)
                    finally: self._force_psi = None
                self.holder_seq = [lambda o2: Ways(arm, [np.r_[pr_[:2] - 0.08 * a2, pr_[2], pr_[3:]], np.r_[pr_[:2] - 0.08 * a2, 0.98, pr_[3:]]], gripper=1., step=T['fast'], phase='retreat', patience=3), again_e]
                return Grip(arm, 1.)
            if T['edge_push'] > 0 and not getattr(self, 'pushed', False) and op < 0.45 and getattr(self, '_regripped', False):
                self.log(-1, edge_push=round(op, 3)); pr_ = _pose(o, arm)
                def push_(o2):
                    _, h2 = self.scene(o2)
                    if h2 is None: self.log(-1, edge_push_lost=True); return self.right_away(o2)
                    self.holder = dict(self.holder, centre=np.asarray(h2['centre'], float)); self.held_holder = False
                    self.log(-1, edge_push_from=np.round(h2['centre'], 3).tolist()); self._edge_pushed = True
                    return self.holder_push(o2, self.holder)
                self.holder_seq = [lambda o2: Ways(arm, [np.r_[pr_[:2] - 0.08 * a2, pr_[2], pr_[3:]], np.r_[pr_[:2] - 0.08 * a2, 0.98, pr_[3:]]], gripper=1., step=T['fast'], phase='retreat', patience=3), push_]
                return Grip(arm, 1.)
            if op < 0.45:
                if T['regrip_miss'] > 0 and not getattr(self, '_regripped', False):
                    self._regripped = True; self.log(-1, regrip_miss=True)
                    def again(o2):
                        _, h2 = self.scene(o2)
                        if h2 is None: return self.right_away(o2)
                        self.holder = dict(self.holder, centre=np.asarray(h2['centre'], float)); self._slow_final = True
                        return self.holder_grip(o2, self.holder)
                    pr_ = _pose(o, arm)
                    self.holder_seq = [lambda o2: Ways(arm, [np.r_[pr_[:2] - 0.08 * a2, pr_[2], pr_[3:]], np.r_[pr_[:2] - 0.08 * a2, 0.98, pr_[3:]]], gripper=1., step=T['fast'], phase='retreat', patience=3), again]
                    return Grip(arm, 1.)
                self.holder_phase = 'missed'; self.holder_seq = [lambda o2: self.right_away(o2)]; return Grip(arm, 1.)
            self.holder_phase = 'carry'; self.held_holder = True
            tp = S.tcp_position(_pose(o, arm)); d = np.r_[tgt - c, 0.]
            n_s = max(1, int(np.ceil(np.linalg.norm(d[:2]) / 0.03)))
            up_ = P(tp[:2], tp[2] + 0.012)
            over_seq = [P(tp[:2] + d[:2] * (k + 1) / n_s, tp[2] + 0.012) for k in range(n_s)]
            down_ = P(tp[:2] + d[:2], tp[2] - 0.006)
            tail = [] if T['cage'] > 0 else [down_]
            if T['end_psi'] > 0 and abs(psi) > 1.:
                q0 = S.grasp_quaternion(0., 0.); end_tcp = np.r_[tp[:2] + d[:2], tp[2] + 0.012]
                if 0.28 <= S.wrist_reach(arm, S.wrist_from_tcp(end_tcp, q0)) <= 0.48:
                    n_r = max(n_s, int(np.ceil(abs(psi) / 15.)))
                    seq_ = [up_]
                    for k in range(n_r):
                        f_ = (k + 1) / n_r; qk = S.grasp_quaternion(psi * (1. - f_), 0.)
                        seq_.append(S.wrist_pose_for_tcp(np.r_[tp[:2] + d[:2] * f_, tp[2] + 0.012], qk))
                    seq_ += [S.wrist_pose_for_tcp(np.r_[tp[:2] + d[:2], tp[2] - 0.006], q0)] if T['cage'] <= 0 else []
                    a0 = S.approach_axis(q0)[:2]; self.hold_dir = a0 / np.linalg.norm(a0); self.log(-1, end_psi=dict(frm=psi, n=n_r))
                    return Ways(arm, seq_, step=0.004, phase='carry', patience=8, tol=0.008)
            return Ways(arm, [up_] + over_seq + tail, step=0.004, phase='carry', patience=8, tol=0.008) if np.linalg.norm(tgt - c) > 0.005 else None
        def settle(o):
            tp = S.tcp_position(_pose(o, arm)); est = tp[:2] - 0.004 * a2
            if T['seat'] > 0 and T['seat_bias'] != 0:
                an_ = S.approach_axis(_pose(o, arm)[3:])[:2]; an_ = an_ / max(1e-6, float(np.linalg.norm(an_)))
                est = est + T['seat_bias'] * an_; self.log(-1, seat_bias=np.round(est, 3).tolist())
            _, h = self.scene(o)
            seen = None if h is None else h['centre']
            cen = seen if (seen is not None and np.linalg.norm(seen - est) < 0.03) else est
            if T['slip_check'] > 0 and seen is not None and np.linalg.norm(seen - est) > 0.06:
                pr_ = _pose(o, arm); w_ = pr_[:2]; t_ = tp[:2] - 0.03 * getattr(self, 'hold_dir', a2); ab = w_ - t_
                u_ = float(np.clip((seen - t_) @ ab / max(ab @ ab, 1e-9), 0., 1.))
                if np.linalg.norm(seen - (t_ + u_ * ab)) < 0.035:
                    self.log(-1, holder_seen_on_hand=np.round(seen, 3).tolist()); seen = None; cen = est
            if seen is not None and np.linalg.norm(seen - est) > 0.06:
                self.holder = dict(self.holder, centre=np.asarray(seen, float)); self.held_holder = False
                self.log(-1, holder_slipped=dict(est=np.round(est, 3).tolist(), seen=np.round(seen, 3).tolist()))
                self.holder_seq = [lambda o2: self.right_away(o2)]
                return Grip(arm, 1.)
            self.holder = dict(self.holder, centre=np.asarray(cen, float))
            self.log(-1, holder_held_at=np.round(cen, 3).tolist(), holder_est=np.round(est, 3).tolist(),
                     holder_seen=None if seen is None else np.round(seen, 3).tolist())
            if T['cage'] > 0 and T['lift_h'] <= 0:
                self.held_holder = False; self.caged = True; self.log(-1, cage=True)
                return Grip(arm, 1.)
            if T['lift_h'] > 0:
                tp_ = S.tcp_position(_pose(o, arm))
                self.lifted = float(T['lift_h']); self.holder = dict(self.holder, rim=self.holder['rim'] + self.lifted)
                self.log(-1, holder_lift=round(self.lifted, 3))
                return Ways(arm, [P(tp_[:2], tp_[2] + self.lifted)], step=0.004, phase='carry', patience=6, tol=0.008)
            if T['tilt'] > 0 and self.held_holder: return self.tilt_start(o)
            return None
        self.holder_seq = [close, carry, settle]
        if getattr(self, '_slow_final', False):
            self._slow_final = False
            self.holder_seq = [lambda o2: Ways(arm, [at], gripper=1., step=0.003, phase='approach', tol=0.006, patience=6)] + self.holder_seq
            return Ways(arm, way[:-1], gripper=1., step=T['fast'], phase='approach', tol=0.006, patience=4)
        return Ways(arm, way, gripper=1., step=T['fast'], phase='approach', tol=0.006, patience=4)

    def holder_grip_demo(self, obs, hold):
        if not getattr(self, 'pushed', False) and self.cramped(hold):
            return self.holder_push(obs, hold)
        return self._holder_grip_demo(obs, hold)

    def _holder_grip_demo(self, obs, hold):
        """Official-demo style (8/8 demos): the holding hand comes in HORIZONTALLY from the side away from the pens (+X for the
        right arm, approach -X), closes across the holder's upper body (TCP dh_z above the table, demo median 8 cm; jaws
        along world Y), lifts it dh_lift straight up and carries it in the air to DH_AT in front of the robot, where it
        stays for every drop; at the end it is set down straight below and released (release())."""
        arm = 'right'; c = np.asarray(hold['centre'], float); r = hold['radius']
        z = S.TABLE_Z + T['dh_z']
        if hold.get('flat_psi') is not None:
            f0 = float(hold['flat_psi']); cand_psi = sorted({round(((f0 + 60. * k + 180.) % 360.) - 180., 1) for k in range(6)})
        else:
            cand_psi = [float(v) for v in range(35, 80, 5)]
        best = None
        for psi in cand_psi:
            if not T['dh_psi_lo'] <= psi <= T['dh_psi_hi']: continue
            q_ = S.grasp_quaternion(psi, 0.); a_ = S.approach_axis(q_)[:2]; a_ = a_ / np.linalg.norm(a_)
            rs = [S.wrist_reach(arm, S.wrist_from_tcp(np.r_[pt, z], q_)) for pt in (c - (r + 0.07) * a_, c)]
            if min(rs) < T['dh_rmin'] or max(rs) > 0.50: continue
            key = abs(psi - 55.)
            if best is None or key < best[0]: best = (key, psi, q_, a_)
        if best is None:
            if not getattr(self, '_dh_moved', False):
                self._dh_moved = True; self.log(-1, demo_grip_none=dict(c=np.round(c, 3).tolist()), move_first=True)
                return self.holder_move_then_demo(obs, hold)
            for psi in cand_psi:
                q_ = S.grasp_quaternion(psi, 0.); a_ = S.approach_axis(q_)[:2]; a_ = a_ / np.linalg.norm(a_)
                rs = [S.wrist_reach(arm, S.wrist_from_tcp(np.r_[pt, z], q_)) for pt in (c - (r + 0.07) * a_, c)]
                bad = sum(max(0., 0.25 - x) + max(0., x - 0.50) for x in rs) + 0.01 * abs(psi - 55.)
                if best is None or bad < best[0]: best = (bad, psi, q_, a_)
        _, psi, q, a2 = best; self.hold_dir = a2
        P = lambda xy, zz: S.wrist_pose_for_tcp([xy[0], xy[1], zz], q)
        pre = P(c - (r + 0.07) * a2, z); at = P(c, z)
        pose = _pose(obs, arm)
        way = [np.r_[pose[:2], max(pose[2], 0.98), pose[3:]], np.r_[pre[:2], 0.98, pre[3:]], pre, at]
        self.holder_phase = 'approach'; self.log(-1, demo_grip=dict(c=np.round(c, 3).tolist(), psi=psi,
                                                                    reach=[round(S.wrist_reach(arm, w[:3]), 3) for w in (pre, at)]))
        tgt = np.array([T['dh_x'], T['dh_y']])
        def close(o):
            got = S.tcp_position(_pose(o, arm)); miss = float(np.linalg.norm(got[:2] - c))
            if miss > 0.02 or abs(got[2] - z) > 0.02:
                self.log(-1, holder_grip_short=round(miss, 3)); self.holder_phase = 'missed'
                self.holder_seq = [lambda o2: None]; return self.right_away(o)
            self.holder_phase = 'grip'; return Grip(arm, 0.)
        def lift(o):
            op = _opening(o, arm); self.log(-1, holder_grip_opening=round(op, 3))
            if op < 0.45:
                self.holder_phase = 'missed'; self.holder_seq = [lambda o2: self.right_away(o2)]; return Grip(arm, 1.)
            self.holder_phase = 'carry'; self.held_holder = True
            tp = S.tcp_position(_pose(o, arm)); self.grip_z = float(tp[2])
            up = tp[2] + T['dh_lift']; d = tgt - tp[:2]; n_s = max(1, int(np.ceil(np.linalg.norm(d) / 0.03)))
            seq = [P(tp[:2], up)] + [P(tp[:2] + d * (k + 1) / n_s, up) for k in range(n_s)]
            return Ways(arm, seq, step=0.005, phase='carry', patience=8, tol=0.008)
        def settle(o):
            tp = S.tcp_position(_pose(o, arm)); self.lifted = float(tp[2] - self.grip_z)
            est = tp[:2].copy(); _, h = self.scene(o)
            cen = h['centre'] if (h is not None and np.linalg.norm(h['centre'] - est) < 0.04) else est
            self.holder = dict(self.holder, centre=np.asarray(cen, float), rim=self.holder['rim'] + self.lifted)
            if h is not None and T['demo_hold'] > 1: self.holder['rim'] = float(h['rim'])
            self.log(-1, holder_held_at=np.round(cen, 3).tolist(), holder_lift=round(self.lifted, 3), rim=round(self.holder['rim'], 3))
            return Ways(arm, [P(tp[:2], tp[2])], step=0.004, phase='hold', patience=2, tol=0.01)
        self.holder_seq = [close, lift, settle]
        return Ways(arm, way, gripper=1., step=T['fast'], phase='approach', tol=0.006, patience=4)

    def holder_move_then_demo(self, obs, hold):
        """Slide the standing holder to DH_PRE with the v24 body grip, open, back the hand away, then demo-grip it there."""
        if getattr(self, 'pushed', False):
            self.held_holder = False; self.log(-1, holder_free=True, after_push_no_demo=True)
            self.holder_seq = []
            return self.right_away(obs)
        first = self.holder_grip(obs, dict(hold, flat_psi=None), target=np.array([T['dh_pre_x'], T['dh_pre_y']]))
        seq = self.holder_seq
        def let_go(o):
            self.held_holder = False; return Grip('right', 1.)
        def away(o):
            pr = _pose(o, 'right'); dv = getattr(self, 'hold_dir', np.array([0., 1.]))
            return Ways('right', [np.r_[pr[:2] - 0.10 * dv, pr[2], pr[3:]], np.r_[pr[:2] - 0.10 * dv, 0.98, pr[3:]]], gripper=1., step=T['fast'], phase='retreat', patience=3)
        def regrip(o):
            _, h = self.scene(o)
            if h is None: self.log(-1, holder_fallen=None); self.fails = 99; return None
            self.holder = dict(self.holder, centre=np.asarray(h['centre'], float), **({'flat_psi': h['flat_psi']} if 'flat_psi' in h else {}))
            return self._holder_grip_demo(o, self.holder)
        self.holder_seq = seq + [let_go, away, regrip]
        return first

    def bank_stage(self, obs):
        """Open the right hand where it is (open >= 0.8 for a few steps), then close it again (re-check the grip).
        A lifted holder (demo hold) is first set down so it doesn't fall when released, then lifted again."""
        arm = 'right'; seq = []
        lifted = getattr(self, 'lifted', 0.) > 0
        if lifted:
            seq.append(lambda o: Ways(arm, [np.r_[_pose(o, arm)[:2], _pose(o, arm)[2] - self.lifted - 0.004, _pose(o, arm)[3:]]],
                                      step=0.005, phase='place', patience=4, tol=0.008))
        seq.append(lambda o: Grip(arm, 1.))
        seq.append(lambda o: Grip(arm, 0.))
        def check(o):
            op = _opening(o, arm); self.log(-1, banked=self.n_done, regrip_opening=round(op, 3))
            if op < 0.45:
                self.held_holder = False; self.log(-1, bank_regrip_lost=True); return self.right_away(o)
            if lifted:
                return Ways(arm, [np.r_[_pose(o, arm)[:2], _pose(o, arm)[2] + self.lifted, _pose(o, arm)[3:]]],
                            step=0.005, phase='carry', patience=6, tol=0.008)
            return None
        seq.append(check)
        self.bank_seq = seq[1:]
        return seq[0](obs)

    def short_relook(self, step, pens):
        out = []
        for p0 in self.pens0:
            if p0['length'] < T['short_L']:
                best = None
                for q in pens:
                    a = np.asarray(q['axis'], float); d = np.asarray(p0['mid'], float) - q['mid']; along = float(d @ a)
                    perp = float(np.linalg.norm(d - along * a))
                    if (q['length'] > p0['length'] + 0.015 and perp < 0.015 and abs(along) < 0.5 * q['length'] + 0.01
                            and abs(float(a @ np.asarray(p0['axis'], float))) > 0.9 and (best is None or q['length'] > best['length'])):
                        best = q
                if best is not None:
                    self.log(step, short_relook=dict(frm=np.round(p0['mid'], 3).tolist(), L0=round(p0['length'], 3), to=np.round(best['mid'], 3).tolist(), L=round(best['length'], 3)))
                    p0 = best
            out.append(p0)
        self.pens0 = out

    def left_drop_reach(self, xy, rim):
        """Left wrist reach for the drop pose over xy: horizontal hand pointing shoulder -> xy, TCP 12 cm over the rim."""
        sh = S.SHOULDER['left']; dvec = np.asarray(xy, float) - sh[:2]; dvec = dvec / np.linalg.norm(dvec)
        tcp = np.r_[xy, rim + 0.12]; wrist = tcp - 0.145 * np.r_[dvec, 0.]
        return S.wrist_reach('left', wrist)

    def pen_top_probe(self, obs, arm, tag):
        try:
            st = {k: np.asarray(v, float) for k, v in obs['state'].items()}; tcp = S.tcp_position(st[f'{arm}_ee_pose'])
            cam = nominal_cameras(st)['cam_head']; depth = np.asarray(obs['vision']['cam_head']['depth'], np.float32)
            pts = backproject(cam, depth, None, 1); d = np.linalg.norm(pts[:, :2] - tcp[:2], axis=1)
            out = {}
            for r_ in (0.02, 0.035):
                z = pts[(d < r_) & (pts[:, 2] > tcp[2] + 0.015) & (pts[:, 2] < tcp[2] + 0.18), 2]
                out[f'n{int(r_ * 1000)}'] = int(len(z)); out[f'h{int(r_ * 1000)}'] = None if len(z) < 3 else round(float(np.percentile(z, 97)) - float(tcp[2]), 3)
            self.log(-1, pen_top=dict(tag=tag, tcp_z=round(float(tcp[2]), 3), **out))
            self.__dict__.setdefault('_pt', {})[tag] = out; return out
        except Exception as exc:
            self.log(-1, pen_top=dict(tag=tag, err=str(exc)[:80]))
            self.__dict__.setdefault('_pt', {})[tag] = {}; return {}

    def right_away(self, obs):
        arm = 'right'; pose = _pose(obs, arm); q = self.initial[arm][3:]
        self.held_holder = False
        dv = getattr(self, 'hold_dir', np.array([0., 1.]))
        return Ways(arm, [np.r_[pose[:2] - 0.10 * dv, pose[2], pose[3:]], np.r_[pose[:2] - 0.10 * dv, 0.98, pose[3:]], np.r_[0.30, -0.30, 0.98, q]],
                    gripper=1., step=T['fast'], phase='retreat', patience=3)

    def release(self, obs):
        seq = []
        if getattr(self, 'held_holder', False) and getattr(self, 'lifted', 0.) > 0:
            def lower(o):
                pr = _pose(o, 'right'); z0 = S.tcp_position(pr)[2]
                return Ways('right', [np.r_[pr[:2], pr[2] - self.lifted - 0.004, pr[3:]]], step=0.004, phase='place', patience=4, tol=0.008)
            seq.append(lower)
        if getattr(self, 'held_holder', False) and getattr(self, 'tilt', None) is not None and T['tilt_end'] > 0 and T['home'] > 0 and not seq:
            dv = getattr(self, 'hold_dir', np.array([0., 1.])); self.log(-1, tilt_end=True)
            def up_l(o): return max(_pose(o, 'left')[2] + 0.02, self.initial['left'][2], 1.0)
            def both(o):
                pl = _pose(o, 'left'); z_ = up_l(o)
                return Par(dict(right=self.untilt(o), left=Ways('left', [np.r_[pl[:2], z_, pl[3:]], np.r_[self.initial['left'][:2], z_, self.initial['left'][3:]], self.initial['left']],
                                                                 gripper=1., step=T['fast'], phase='retreat', patience=3, tol=0.03)))
            def r_home(o):
                pr = _pose(o, 'right'); back = np.r_[pr[:2] - 0.10 * dv, pr[2], pr[3:]]
                return Ways('right', [back, np.r_[self.initial['right'][:2], max(pr[2], self.initial['right'][2]), self.initial['right'][3:]], self.initial['right']],
                            gripper=1., step=T['fast'], phase='retreat', patience=3, tol=0.03)
            seq = [both, lambda o: Grip('right', 1.), r_home]
            for a in ('right', 'left'):
                def up(o, a): return max(_pose(o, a)[2], self.initial[a][2], 1.0)
                seq.append(lambda o, a=a: Ways(a, ([self.initial[a]] if np.linalg.norm(_pose(o, a)[:3] - self.initial[a][:3]) < 0.04 else
                                                   [np.r_[_pose(o, a)[:2], up(o, a), _pose(o, a)[3:]], np.r_[self.initial[a][:2], up(o, a), self.initial[a][3:]], self.initial[a]]),
                                               gripper=1., step=T['fast'], phase='retreat', patience=3, tol=0.03))
            self.release_seq = seq[1:]
            return seq[0](obs)
        if getattr(self, 'held_holder', False) and getattr(self, 'tilt', None) is not None: seq.append(lambda o: self.untilt(o))
        if getattr(self, 'held_holder', False):
            dv = getattr(self, 'hold_dir', np.array([0., 1.]))
            seq += [lambda o: Grip('right', 1.), lambda o: Ways('right', [np.r_[_pose(o, 'right')[:2] - 0.10 * dv, _pose(o, 'right')[2], _pose(o, 'right')[3:]]],
                                                               gripper=1., step=0.006, phase='retreat', patience=3)]
        pose = _pose(obs, 'left')
        seq.append(lambda o: Ways('left', [np.r_[_pose(o, 'left')[:2], max(_pose(o, 'left')[2] + 0.02, 1.0), _pose(o, 'left')[3:]]], gripper=1., step=0.006, phase='retreat', patience=3))
        if T['home'] > 0:
            for a in ('right', 'left'):
                def up(o, a): return max(_pose(o, a)[2], self.initial[a][2], 1.0)
                seq.append(lambda o, a=a: Ways(a, [np.r_[_pose(o, a)[:2], up(o, a), _pose(o, a)[3:]], np.r_[self.initial[a][:2], up(o, a), self.initial[a][3:]], self.initial[a]],
                                               gripper=1., step=T['fast'], phase='retreat', patience=3, tol=0.03))
        self.release_seq = seq[1:]
        return seq[0](obs)

    def pen_skill(self, obs, pen, arm='left'):
        sh = S.SHOULDER[arm]
        hold = self.holder; sr = T['slot_r']
        if T['slot_thick'] > 0:
            ws = [w for w in pen.get('widths') or [] if w < 1.]; hs = [e - S.TABLE_Z for e in pen.get('ends') or [] if e < 5.]
            if (ws and max(ws) > T['slot_thick_w']) or (hs and max(hs) > T['thick_h']): sr = T['slot_thick']
        slot = self.free_slot(obs) if T['slot_pick'] > 0 else np.sign(SLOTS[self.n_done % 4]) * sr
        if T['wall_slot'] > 0 and len(getattr(self, 'drop_offs', [])) >= int(T['wall_from']): slot = self.wall_slot(obs, pen)
        self.cur_slot = np.asarray(slot, float); goal = hold['centre'] + slot
        if T['reach'] > 0 and T['reach_end'] > 0 and arm == 'left' and not pen.get('_sw'):
            hd_ = goal - sh[:2]; hd_ = hd_ / np.linalg.norm(hd_); u_ = -np.asarray(pen['down'], float)
            ang_ = math.degrees(math.atan2(u_[0] * hd_[1] - u_[1] * hd_[0], u_ @ hd_))
            t0_ = np.r_[pen['mid'][:2] - T['grasp_off'] * pen['length'] * np.asarray(pen['down'], float)[:2], S.TABLE_Z + T['grasp_above_table']]
            def r90_(fl_):
                c_ = np.array([-u_[1], u_[0]]) * (-1. if fl_ else 1.); q_ = S.grasp_quaternion(math.degrees(math.atan2(-c_[1], -c_[0])), 90.)
                return max(S.wrist_reach(arm, S.wrist_from_tcp(t0_, q_)), S.wrist_reach(arm, S.wrist_from_tcp(t0_ + [0, 0, 0.07], q_)))
            if abs(ang_) > T['reach_end'] and min(r90_(False), r90_(True)) <= T['reach_vert']:
                pen = dict(pen, down=-np.asarray(pen['down'], float))
                if getattr(self, '_opt_idx', 0) == 0: self.log(-1, reach_end=dict(ang=round(ang_, 1), to=round(ang_ - math.copysign(180., ang_), 1)))
        g_xy = pen['mid'] - T['grasp_off'] * pen['length'] * pen['down']
        top_ = pen['top']
        if T['top_fix'] > 0:
            hs_ = [e for e in pen.get('ends') or [] if e < 5.]
            if hs_ and top_ > max(hs_) + T['top_tol']:
                self.log(-1, top_fix=dict(top=round(top_ - S.TABLE_Z, 3), ends=round(max(hs_) - S.TABLE_Z, 3))); top_ = max(hs_) + T['top_tol']
        tcp = np.r_[g_xy, max(S.TABLE_Z + T['grasp_above_table'], top_ - 0.012)]
        hang = (0.5 + T['grasp_off']) * pen['length']
        near = False; seg_ok = lambda p_: True
        if T['near_dx'] > 0 and arm == 'left':
            pr = _pose(obs, 'right'); poly = [S.tcp_position(pr)[:2], pr[:2], S.SHOULDER['right'][:2]]
            def segd(p_):
                out = 9.
                for a_, b_ in zip(poly[:-1], poly[1:]):
                    ab = b_ - a_; t_ = float(np.clip((p_ - a_) @ ab / max(ab @ ab, 1e-9), 0., 1.)); out = min(out, float(np.linalg.norm(p_ - (a_ + t_ * ab))))
                return out
            L_ = pen['length']; dn = np.asarray(pen['down'], float); t0 = -T['grasp_off'] * L_; tmax = max(0., 0.5 * L_ - T['grip_end'])
            tmax_dn = min(tmax, max(t0, 0.5 * L_ - T['near_min_hang'])) if T['near_min_hang'] > 0 else tmax
            d0 = segd(g_xy)
            if d0 < T['near_dx']:
                ts = np.linspace(-tmax, tmax_dn, 25); dd = np.array([segd(pen['mid'] + t_ * dn) for t_ in ts])
                okk = dd >= T['near_dx']
                t = float(ts[okk][np.argmin(np.abs(ts[okk] - t0))]) if okk.any() else float(ts[np.argmax(dd)])
                g_xy = pen['mid'] + t * dn; hang = 0.5 * L_ - t; tcp = np.r_[g_xy, tcp[2]]
                self.log(-1, near_shift=round(t - t0, 3), seg_d=[round(d0, 3), round(segd(g_xy), 3)])
            near = segd(g_xy) < T['near_dx'] and T['near_tilt'] > 0
            seg_ok = lambda p_: segd(p_) >= T['near_dx']
        if T['short_fix'] > 0 and pen['length'] < T['short_L'] and hang < T['short_hang']:
            self.log(-1, short_hang=dict(L=round(pen['length'], 3), frm=round(hang, 3))); hang = T['short_hang']
        hd = goal - sh[:2]; hd = hd / np.linalg.norm(hd); up0 = -np.asarray(pen['down'], float)
        def q_grasp(up_xy, theta, flip):
            c = np.array([-up_xy[1], up_xy[0]]) * (-1. if flip else 1.)
            return S.grasp_quaternion(math.degrees(math.atan2(-c[1], -c[0])), theta)
        def turns(qg):
            ang = math.degrees(math.atan2(up0[0] * hd[1] - up0[1] * hd[0], up0 @ hd))
            roll = float(np.clip(ang, -T['cone'], T['cone']))
            qr = S.rotate_about_world(qg, [0, 0, 1], math.radians(roll))
            cr = rotation(qr)[:, 1]; cr = cr / np.linalg.norm(cr)
            a0 = math.atan2(up0[1], up0[0]) + math.radians(roll); up_r = np.r_[math.cos(a0), math.sin(a0), 0.]
            qp = next(qq for qq in (S.rotate_about_world(qr, cr, sg * math.pi / 2) for sg in (1., -1.))
                      if (rotation(qq) @ (rotation(qr).T @ -up_r))[2] < -0.9)
            an = S.approach_axis(qp)[:2]; yaw = math.atan2(hd[1], hd[0]) - math.atan2(an[1], an[0]); yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
            hf_ = T['head_free']
            if T['reach'] > 0 and T['reach_free'] > hf_ and ang > T['cone']: hf_ = T['reach_free']
            yaw = math.copysign(max(0., abs(yaw) - math.radians(hf_)), yaw)
            return roll, qr, qp, S.rotate_about_world(qp, [0, 0, 1], yaw), yaw
        def psi_of(q): a = rotation(q)[:, 1]; return math.degrees(math.atan2(-a[1], -a[0]))
        opts = []
        for theta in ((90., 80.) if T['no65'] > 0 else (90., 80., 65.)):
            for flip in (False, True):
                qg = q_grasp(up0, theta, flip)
                r = max(S.wrist_reach(arm, S.wrist_from_tcp(tcp, qg)), S.wrist_reach(arm, S.wrist_from_tcp(tcp + [0, 0, 0.07], qg)))
                ps = abs((psi_of(qg) + 180.) % 360. - 180.)
                az = float(S.approach_axis(turns(qg)[3])[2]) if theta != 90. else 0.
                opts.append((r > T['reach_vert'] if theta == 90. else r > 0.55, theta != 90., theta == 80., az > 0.05, ps > 95., round(r, 2), theta, qg))
        opts.sort(key=lambda o: (near and o[6] == 90.,) + o[:6]); k_ = min(getattr(self, '_opt_idx', 0), len(opts) - 1); theta, qg = opts[k_][6], opts[k_][7]
        if T['reach'] > 0 and (T['reach_ik'] <= 0 or T['reach_ik_goal'] > 0) and arm == 'left' and k_ == 0 and theta == 65. and pen['length'] >= T['short_L']:
            r_of = lambda tc_, q_: max(S.wrist_reach(arm, S.wrist_from_tcp(tc_, q_)), S.wrist_reach(arm, S.wrist_from_tcp(tc_ + [0, 0, 0.07], q_)))
            r0 = r_of(tcp, qg)
            if r0 > T['reach_soft']:
                L_ = pen['length']; dn_ = np.asarray(pen['down'], float); mid_ = np.asarray(pen['mid'], float); t_cur = float((g_xy - mid_) @ dn_)
                ts_ = [t_cur] + (list(np.linspace(-(0.5 * L_ - T['grip_end']), min(0.5 * L_ - T['grip_end'], 0.5 * L_ - T['reach_hang']), 13)) if T['reach_shift'] > 0 else [])
                best_ = None
                for th_ in (65., T['reach_th2'], T['reach_th3']):
                    if th_ <= 0: continue
                    for fl_ in (False, True):
                        q_ = q_grasp(up0, th_, fl_); up_ = float(S.approach_axis(turns(q_)[3])[2]) > 0.05
                        same_ = th_ == 65. and S.angle_between(q_, qg) < 0.02
                        strict_ = self.n_done >= 2 and not (T['tilt'] > 0 and self.held_holder)
                        if up_ and not same_ and (strict_ or th_ < T['reach_up_th']): continue
                        for t_ in ts_:
                            xy_ = mid_ + t_ * dn_
                            if abs(t_ - t_cur) > 1e-9 and (not seg_ok(xy_) or (t_ > t_cur and strict_)): continue
                            r_ = r_of(np.r_[xy_, tcp[2]], q_)
                            cost_ = max(r_, T['reach_goal']) + 0.05 * abs(t_ - t_cur) + 0.0005 * (65. - th_) + (0.004 if up_ else 0.)
                            if best_ is None or cost_ < best_[0] - 1e-9: best_ = (cost_, r_, th_, t_, q_)
                if best_ is not None and best_[1] < r0 - 0.008:
                    _, r_, theta, t_, qg = best_; g_xy = mid_ + t_ * dn_; tcp = np.r_[g_xy, tcp[2]]; hang = 0.5 * L_ - t_
                    self.log(-1, reach=dict(r0=round(r0, 3), r=round(r_, 3), theta=theta, shift=round(t_ - t_cur, 3), hang=round(hang, 3)))
                else: self.log(-1, reach=dict(r0=round(r0, 3), kept=True))
        lean_q = None
        if T['reach'] > 0 and T['reach_ik'] > 0 and arm == 'left' and k_ == 0 and pen['length'] >= T['short_L']:
            sd_ = np.array([0., 1.6, 1.3, -0.8, 0., 0.])
            def fold_(tc_, q_):
                jg_, ok_ = kin.ik(arm, S.wrist_pose_for_tcp(tc_, q_), sd_, iters=60); fold_.j6 = abs(float((jg_[5] + math.pi) % (2 * math.pi) - math.pi))
                if not ok_ or not (0. < jg_[2] <= 2.88): return 9.
                jp_, okp_ = kin.ik(arm, S.wrist_pose_for_tcp(tc_ - 0.07 * S.approach_axis(q_), q_), jg_, iters=60)
                if not okp_ or not (0. < jp_[2] <= 2.88): return 9.
                return float(jg_[1] + jg_[2])
            f0 = fold_(tcp, qg)
            if f0 >= T['reach_ik']:
                L_ = pen['length']; dn_ = np.asarray(pen['down'], float); mid_ = np.asarray(pen['mid'], float); t_cur = float((g_xy - mid_) @ dn_)
                ts_ = [t_cur] + (list(np.linspace(-(0.5 * L_ - T['grip_end']), min(0.5 * L_ - T['grip_end'], 0.5 * L_ - T['reach_hang']), 9)) if T['reach_shift'] > 0 else [])
                strict_ = self.n_done >= 2 and not (T['tilt'] > 0 and self.held_holder) and f0 < 4.8
                goal_f = T['reach_ik_goal'] if T['reach_ik_goal'] > 0 else T['reach_ik'] - 0.1
                best_ = None; dbg_ = {}
                for th_ in (90., 65., T['reach_th2'], T['reach_th3']):
                    if th_ <= 0: continue
                    for fl_ in (False, True):
                        q_ = q_grasp(up0, th_, fl_); up_ = th_ != 90. and float(S.approach_axis(turns(q_)[3])[2]) > 0.05
                        same_ = th_ == theta and S.angle_between(q_, qg) < 0.02
                        if up_ and not same_ and (strict_ or th_ < T['reach_up_th']): dbg_['up'] = dbg_.get('up', 0) + 1; continue
                        for t_ in ts_:
                            xy_ = mid_ + t_ * dn_; moved_ = abs(t_ - t_cur) > 1e-9
                            if moved_ and (not seg_ok(xy_) or (t_ > t_cur and strict_)): dbg_['seg'] = dbg_.get('seg', 0) + 1; continue
                            if th_ == 90. and not (same_ and not moved_) and (near or not seg_ok(xy_)): dbg_['near90'] = dbg_.get('near90', 0) + 1; continue
                            tc_ = np.r_[xy_, tcp[2]]
                            if S.wrist_reach(arm, S.wrist_from_tcp(tc_, q_)) > T['reach_cap']: dbg_['cap'] = dbg_.get('cap', 0) + 1; continue
                            f_ = fold_(tc_, q_); dbg_['ik'] = dbg_.get('ik', 0) + 1; dbg_['inf'] = dbg_.get('inf', 0) + (f_ >= 8.)
                            cost_ = max(f_, goal_f) + 2.0 * abs(t_ - t_cur) + 0.002 * abs(theta - th_) + (0.05 if up_ else 0.) + (T['reach_ik_ns'] if moved_ else 0.)
                            if best_ is None or cost_ < best_[0] - 1e-9: best_ = (cost_, f_, th_, t_, q_)
                bl_ = None
                if T['reach_lean'] > 0 and f0 >= 8. and (best_ is None or best_[1] >= 8.):
                    ax3_ = np.r_[dn_, 0.]
                    for lg_ in (T['reach_lean'], T['reach_lean'] + 5.) + ((T['reach_lean'] + 10.,) if T['reach_lean_w'] > 0 else ()):
                        for fl_ in (False, True):
                            q0_ = q_grasp(up0, 90., fl_)
                            for sg_ in (1., -1.):
                                ql_ = S.rotate_about_world(q0_, ax3_, sg_ * math.radians(lg_))
                                if float(S.approach_axis(ql_)[:2] @ (tcp[:2] - sh[:2])) <= 0.: continue
                                for t_ in ts_:
                                    xy_ = mid_ + t_ * dn_
                                    if not seg_ok(xy_): continue
                                    tc_ = np.r_[xy_, tcp[2] + T['reach_lean_z']]
                                    if S.wrist_reach(arm, S.wrist_from_tcp(tc_, ql_)) > T['reach_cap']: continue
                                    f_ = fold_(tc_, ql_); c_ = max(f_, 4.4) + 2.0 * abs(t_ - t_cur) + (0.5 if (T['reach_lean_w'] > 0 and fold_.j6 > 1.6) else 0.)
                                    if f_ < 8. and (bl_ is None or c_ < bl_[0] - 1e-9): bl_ = (c_, f_, lg_, t_, q0_, ql_)
                        if bl_ is not None and bl_[1] < (5.0 if T['reach_lean_k'] > 0 else 4.6): break
                if bl_ is not None:
                    ang_l = math.degrees(math.atan2(up0[0] * hd[1] - up0[1] * hd[0], up0 @ hd))
                    if T['reach_end'] > 0 and abs(ang_l) > T['reach_end'] and not pen.get('_sw'):
                        self.log(-1, reach_end=dict(ang=round(ang_l, 1), to=round(ang_l - math.copysign(180., ang_l), 1), lean=True))
                        return self.pen_skill(obs, dict(pen, down=-np.asarray(pen['down'], float), _sw=True), arm)
                    th0_ = theta; _, f_, lg_, t_, qg, lean_q = bl_; theta = 90.; g_xy = mid_ + t_ * dn_; tcp = np.r_[g_xy, tcp[2] + T['reach_lean_z']]; hang = 0.5 * L_ - t_
                    self.log(-1, reach_ik=dict(f0=round(f0, 2), f=round(f_, 2), theta0=th0_, theta=theta, lean=lg_, shift=round(t_ - t_cur, 3), hang=round(hang, 3)))
                elif best_ is not None and best_[1] < f0 - 0.15:
                    th0_ = theta; _, f_, theta, t_, qg = best_; g_xy = mid_ + t_ * dn_; tcp = np.r_[g_xy, tcp[2]]; hang = 0.5 * L_ - t_
                    self.log(-1, reach_ik=dict(f0=round(f0, 2), f=round(f_, 2), theta0=th0_, theta=theta, shift=round(t_ - t_cur, 3), hang=round(hang, 3)))
                else: self.log(-1, reach_ik=dict(f0=round(f0, 2), kept=True, fmin=None if best_ is None else round(best_[1], 2), n=dbg_))
        roll, qr, qp, qf, yaw = turns(qg)
        z_ins = hold['rim'] + T['drop_clear'] + hang
        if T['seat'] > 0 and T['seat_deep'] > 0 and self.n_done >= int(T['seat_spiral_from']):
            z_ins = max(z_ins - T['seat_deep'], hold['rim'] + 0.03)
        az_f = float(S.approach_axis(qf)[2])
        if az_f > 0.05:
            wc_ = T['seat_wc'] if (T['seat'] > 0 and T['seat_wc'] >= 0) else T['wrist_clear']
            if T['seat'] > 0 and T['seat_wc_held'] >= 0 and self.held_holder: wc_ = T['seat_wc_held']
            if self.n_done < int(T['seat_wc_from']): wc_ = T['wrist_clear']
            z_ins = max(z_ins, hold['rim'] + wc_ + 0.145 * az_f)
            if wc_ != T['wrist_clear']: self.log(-1, seat_wc=round(z_ins - hold['rim'] - hang, 3))
        if pen['length'] > T['long_L'] and self.n_done >= 2 and az_f <= 0.05: z_ins -= T['long_drop']
        if T['ins_floor'] > 0:
            z_ins = max(z_ins, hold['rim'] + T['ins_floor'])
        z_carry = max(hold['rim'] + hang + 0.05, T['lift_z'])
        lean = None; tl = None; pre_d = 0.; spear = None; self.plan_qf0 = qf
        if T['tilt'] > 0 and getattr(self, 'tilt', None) is not None and self.held_holder:
            tl = self.tilt_geom(obs); hold = self.holder; k_ = len(getattr(self, 'drop_offs', []))
            ws_ = [w for w in pen.get('widths') or [] if w < 1.]; t_ = tl['t']; nt_ = np.array([-t_[1], t_[0]])
            off = -T['tilt_r'] * t_ + (1., -1.)[k_ % 2] * T['tilt_fan'] * nt_
            rmax = max(0.004, hold['radius'] - 0.003 - 0.5 * (max(ws_) if ws_ else 0.012) - 0.006)
            if np.linalg.norm(off) > rmax: off = off * rmax / np.linalg.norm(off)
            z_edge = float(tl['c'][2] - float(off @ t_) * math.tan(tl['phi']))
            tau = 0.; e_ = math.degrees(math.asin(float(np.clip(az_f, -1., 1.))))
            if T['tilt_tau'] > 0 and e_ > 3.:
                ahq = S.approach_axis(qf)[:2]; ahq = ahq / max(1e-6, float(np.linalg.norm(ahq)))
                tau = float(min(e_ / max(float(ahq @ t_), 0.5), T['tilt_tau'], math.degrees(tl['phi'])))
                qf = S.rotate_about_world(qf, [nt_[0], nt_[1], 0.], math.radians(tau)); az_f = float(S.approach_axis(qf)[2])
            st_, ct_ = math.sin(math.radians(tau)), math.cos(math.radians(tau))
            d_in = min(T['tilt_d2'] if (T['tilt_d2'] > 0 and k_ >= 2) else T['tilt_d'], hang * ct_ - T['lean_tcp'])
            goal = tl['c'][:2] + off + hang * st_ * t_; z_ins = z_edge - d_in + hang * ct_
            lg_s = 0.
            if T['tilt_long'] > 0 and pen['length'] >= T['long_L'] and k_ >= 2:
                ahl = S.approach_axis(qf)[:2]; ahl = ahl / max(1e-6, float(np.linalg.norm(ahl)))
                lg_s = T['tilt_long'] * (1. if theta == 90. else 1.3); goal = goal - lg_s * ahl
            if az_f > 0.05: z_ins = max(z_ins, z_edge + (T['tilt_wc'] if T['tilt_wc'] >= 0 else T['wrist_clear']) + 0.145 * az_f)
            z_carry = max(float(tl['c'][2]) + hold['radius'] * math.sin(tl['phi']) + hang * ct_ + 0.05, T['lift_z']); self.cur_slot = np.asarray(off, float); pre_d = T['tilt_pre']
            self.log(-1, tilt_entry=dict(phi=round(math.degrees(tl['phi']), 1), c=np.round(tl['c'], 3).tolist(), off=np.round(off, 3).tolist(), d_in=round(d_in, 3), k=k_,
                                         tau=round(tau, 1), e=round(e_, 1), az=round(az_f, 2), foot_d=round(z_edge - (z_ins - hang * ct_), 3), **({'long': round(lg_s, 3)} if lg_s else {})))
            if T['tilt_spear'] > 0 and tl['phi'] > math.radians(8.):
                u_ = tl['u']; t3_ = np.r_[math.cos(tl['phi']) * t_, -math.sin(tl['phi'])]; n3_ = np.r_[nt_, 0.]
                r_e = T['tilt_r2'] if (T['tilt_r2'] > 0 and k_ >= 2) else T['tilt_r']
                o2 = np.array([-r_e, (1., -1.)[k_ % 2] * T['tilt_fan']]); 
                if np.linalg.norm(o2) > rmax: o2 = o2 * rmax / np.linalg.norm(o2)
                entry = tl['c'] + o2[0] * t3_ + o2[1] * n3_
                qf0 = self.plan_qf0; e0 = math.degrees(math.asin(float(np.clip(S.approach_axis(qf0)[2], -1., 1.))))
                ahq = S.approach_axis(qf0)[:2]; ahq = ahq / max(1e-6, float(np.linalg.norm(ahq))); cosd = max(float(ahq @ t_), 0.5)
                tau = float(np.clip(min(math.degrees(tl['phi']), (e0 + T['tilt_hdown']) / cosd), 0., 60.))
                qf = S.rotate_about_world(qf0, [nt_[0], nt_[1], 0.], math.radians(tau)); az_f = float(S.approach_axis(qf)[2])
                pdir = np.r_[math.sin(math.radians(tau)) * t_, math.cos(math.radians(tau))]
                d_in = min(T['tilt_d2'] if (T['tilt_d2'] > 0 and k_ >= 2) else T['tilt_d'], hang - T['lean_tcp'])
                tcp_i = entry - d_in * u_ + hang * pdir; tcp_o = entry + T['tilt_c'] * u_ + hang * pdir
                if az_f > 0.05:
                    dz_ = (entry[2] + (T['tilt_wc'] if T['tilt_wc'] >= 0 else T['wrist_clear']) + 0.145 * az_f) - tcp_i[2]
                    if dz_ > 0: tcp_i = tcp_i + (dz_ / u_[2]) * u_
                spear = dict(tcp_i=tcp_i, tcp_o=tcp_o, u=u_)
                goal = tcp_o[:2].copy(); z_ins = float(tcp_i[2]); z_carry = max(float(tcp_o[2]), T['lift_z']); self.cur_slot = (entry - tl['c'])[:2]
                self.log(-1, tilt_spear=dict(tau=round(tau, 1), e=round(e0, 1), az=round(az_f, 2), entry=np.round(entry, 3).tolist(), d_in=round(d_in, 3),
                                             tcp_i=np.round(tcp_i, 3).tolist(), tcp_o=np.round(tcp_o, 3).tolist(), k=k_))
        elif T['lean'] > 0 and self.n_done >= int(T['lean_from']):
            ws_ = [w for w in pen.get('widths') or [] if w < 1.]
            for cap_ in (None, T['lean_min']):
                L_ = lean_pose(qf, hang, hold['centre'], hold['rim'], hold['radius'], max(ws_) if ws_ else 0.012, len(getattr(self, 'drop_offs', [])), tau_cap=cap_)
                if L_ is None: break
                zc_ = max(L_['z_carry'], T['lift_z'])
                chk_ = [np.r_[L_['tcp_xy'] - T['lean_pre'] * L_['ah'], zc_], np.r_[L_['tcp_xy'], zc_], np.r_[L_['tcp_xy'], L_['z_ins']]]
                if all(S.wrist_reach(arm, S.wrist_from_tcp(t_, L_['q'])) <= T['reach_cap'] for t_ in chk_): lean = L_; break
            if lean is None: self.log(-1, lean_skip=True)
            else:
                qf = lean['q']; goal = lean['tcp_xy']; z_ins = lean['z_ins']; z_carry = max(lean['z_carry'], T['lift_z']); self.cur_slot = np.asarray(lean['off'], float)
                pre_d = T['lean_pre']
        z_lift = max(tcp[2] + 0.07, S.TABLE_Z + 0.5 * pen['length'] + 0.04)
        W = S.wrist_pose_for_tcp
        qgc = qg if lean_q is None else lean_q
        g_pre = W(tcp - 0.07 * S.approach_axis(qgc), qgc); g_at = W(tcp, qgc)
        lift0 = W(np.r_[tcp[:2], z_lift], qgc)
        stage_xy = np.r_[np.clip(tcp[0], -0.24, -0.06) if arm == 'left' else np.clip(tcp[0], 0.06, 0.24), min(tcp[1], T['stage_y'])]
        far = bool(np.linalg.norm(stage_xy - tcp[:2]) > 0.02)
        if not far: stage_xy = tcp[:2].copy()
        stage0 = W(np.r_[stage_xy, z_lift], qgc)
        lift = W(np.r_[stage_xy, z_lift], qr)
        mid_xy = stage_xy + 0.5 * (goal - stage_xy)
        pitch = W(np.r_[mid_xy, z_carry], qp)
        over = W(np.r_[goal, z_carry], qf); ins = W(np.r_[goal, z_ins], qf)
        goal_o = goal; goal_i = goal; side_l = []
        if T['seat'] > 0 and T['seat_side'] > 0 and lean is None and tl is None and self.n_done >= int(T['seat_side_from']):
            z_side = hold['rim'] + T['seat_side_h'] + hang
            if az_f > 0.05: z_side = max(z_side, hold['rim'] + 0.01 + 0.145 * az_f)
            if z_ins + 0.01 < z_side < z_carry - 0.01:
                ah_s = S.approach_axis(qf)[:2]; ah_s = ah_s / max(1e-6, float(np.linalg.norm(ah_s))); p_out = goal - T['seat_side'] * ah_s
                side_l = [W(np.r_[p_out, z_carry], qf), W(np.r_[p_out, z_side], qf), W(np.r_[goal, z_side], qf)]
                if all(S.wrist_reach(arm, w[:3]) <= T['reach_cap'] for w in side_l):
                    goal_o = p_out; self.log(-1, seat_side=dict(out=np.round(p_out, 3).tolist(), z=round(z_side, 3)))
                else: side_l = []
        if spear is not None:
            over = W(spear['tcp_o'], qf); ins = W(spear['tcp_i'], qf); goal_o = spear['tcp_o'][:2].copy(); goal_i = spear['tcp_i'][:2].copy()
        ah_ = S.approach_axis(qf)[:2]; ah_ = ah_ / max(1e-6, float(np.linalg.norm(ah_)))
        pre_l = [W(np.r_[goal - pre_d * ah_, z_carry], qf)] if pre_d > 0 else []
        g_hold = 0. if (T['lean_grip'] > 0 and (lean is not None or tl is not None)) else None
        g_carry = 0. if (T['seat'] > 0 and T['seat_grip'] > 0) else g_hold
        ah = S.approach_axis(qf)[:2]; ah = ah / max(1e-6, np.linalg.norm(ah))
        rise = max(0.06, pen['length'] - hang + 0.05) if T['rise_top'] > 0 else 0.06
        back = W(np.r_[goal, z_ins + rise], qf)
        away = W(np.r_[goal - 0.10 * ah, z_ins + rise], qf)
        if spear is not None:
            b_ = spear['tcp_i'] + rise * spear['u']; back = W(b_, qf); away = W(np.r_[b_[:2] - 0.10 * ah, b_[2]], qf)
        if T['side_exit'] > 0:
            back = W(np.r_[goal - 0.10 * ah, z_ins], qf); away = W(np.r_[goal - 0.10 * ah, z_ins + rise], qf)
        self.plan_q = dict(qg=qg, qr=qr, qp=qp, qf=qf, roll=roll, yaw=math.degrees(yaw),
                           reach=[round(S.wrist_reach(arm, w[:3]), 3) for w in (g_pre, g_at, lift0, lift, pitch, over, ins)])
        for w in (g_pre, g_at, lift0, lift, pitch, over, ins):
            if S.wrist_reach(arm, w[:3]) > T['reach_cap']: return None
        if lean is not None:
            self.log(-1, lean=dict(tau=round(lean['tau'], 1), e=round(lean['e'], 1), D=np.round(lean['D'], 2).tolist(), off=np.round(lean['off'], 3).tolist(), d_in=round(lean['d_in'], 3), az=round(lean['az'], 2),
                                   k=len(getattr(self, 'drop_offs', [])), reach=[round(S.wrist_reach(arm, w[:3]), 3) for w in pre_l + [over, ins]]))
        self.log(-1, pen_plan=dict(tcp=tcp.round(3).tolist(), goal=goal.round(3).tolist(), hang=round(hang, 3), roll=round(roll, 1), theta=theta,
                                   yaw=round(math.degrees(yaw), 1), z_ins=round(z_ins, 3), z_carry=round(z_carry, 3)))
        pose = _pose(obs, arm)
        first_way = ([np.r_[pose[:2], max(pose[2], g_pre[2] + 0.03), pose[3:]]] if pose[2] < g_pre[2] else []) + [g_pre, g_at]
        g_first = 1.
        if lean_q is not None:
            g_first = T['reach_lean_op']
            if T['reach_lean_w'] > 0:
                ws_l = [w for w in pen.get('widths') or [] if w < 1.]
                w_l = float(np.clip(max(ws_l) if ws_l else 0.02, 0.010, 0.035))
                g_first = float(np.clip((w_l + T['reach_lean_w'] + T['reach_lean_k'] * max(0., w_l - 0.014)) / 0.108, 0.2, 0.6))
            self.log(-1, reach_lean=dict(op=round(g_first, 2), z=T['reach_lean_z']))
        first = Ways(arm, first_way, gripper=g_first, step=T['fast'], phase='approach', tol=0.006, patience=4)
        self.pen_phase = 'pick'
        def close(o):
            got = S.tcp_position(_pose(o, arm))
            if np.linalg.norm(got[:2] - tcp[:2]) > 0.015 or abs(got[2] - tcp[2]) > 0.015:
                return Fail(f'grasp pose not reached ({np.round(got - tcp, 3).tolist()})')
            return Grip(arm, 0.)
        def after_close(o):
            if _opening(o, arm) < 0.02: return Fail('fingers closed on nothing')
            self.pen_phase = 'carry'
            pre_c = [lift0, stage0] if far else []
            if T['reach'] > 0 and T['reach_low'] > 0 and far and arm == 'left':
                J_ = np.asarray(o['state'][f'{arm}_arm_joint_state'], float); f_ = float(J_[1] + J_[2])
                if f_ >= T['reach_low']:
                    h_ = T['reach_low_h']; ax_ = np.asarray(pen['axis'], float)[:2]; hl_ = 0.5 * float(pen['length'])
                    cor_ = [tcp[:2] + (stage_xy - tcp[:2]) * k / 9. + ax_ * hl_ * m / 2. for k in range(10) for m in (-2, -1, 0, 1, 2)]
                    oth_ = [np.asarray(p_['mid'], float)[:2] + np.asarray(p_['axis'], float)[:2] * 0.5 * float(p_['length']) * m / 2.
                            for p_ in getattr(self, 'pens0', []) if np.linalg.norm(np.asarray(p_['mid'], float)[:2] - np.asarray(pen['mid'], float)[:2]) > 0.03
                            and (not any(np.linalg.norm(np.asarray(p_['mid'], float)[:2] - np.asarray(e_, float)[:2]) < 0.03 for e_ in getattr(self, 'excluded', []))
                                 or any(np.linalg.norm(np.asarray(p_['mid'], float)[:2] - np.asarray(e_, float)[:2]) < 0.03 for e_ in getattr(self, 'missed', [])))
                            for m in (-2, -1, 0, 1, 2)]
                    blk_ = bool(oth_) and min(float(np.linalg.norm(c_ - o_)) for c_ in cor_ for o_ in oth_) < 0.025
                    hc_ = np.asarray(self.holder['centre'], float)
                    near_h_ = min(float(np.linalg.norm(c_ - hc_)) for c_ in cor_) < 0.08
                    if blk_: h_ = max(h_, 0.06)
                    if not near_h_ and tcp[2] + h_ < z_lift - 0.01:
                        zl_ = tcp[2] + h_
                        pre_c = [W(np.r_[tcp[:2], zl_], qgc), W(np.r_[stage_xy, zl_], qgc), stage0]
                    self.log(-1, reach_low=dict(f=round(f_, 2), d=round(float(np.linalg.norm(stage_xy - tcp[:2])), 3), h=round(h_, 3), blocked=blk_, used=len(pre_c) == 3))
            if T['jcarry'] > 0:
                def jc(o2):
                    q0 = np.asarray(o2['state']['left_arm_joint_state'], float)
                    path = kin.joint_path(arm, q0, over, step=0.03 * T['jstep'] / 0.15, jstep=T['jstep'])
                    self.log(-1, jcarry=None if path is None else len(path))
                    if path is None: return Ways(arm, [lift, pitch, over], step=T['fast'], phase='carry', patience=6)
                    return Ways(arm, path, step=T['fast'], phase='carry', patience=6, tol=0.02)
                self.pen_seq.insert(0, jc)
                return Ways(arm, [lift0], step=T['fast'], phase='carry', patience=6)
            if T['pitch_inplace'] > 0:
                return Ways(arm, pre_c + [lift, W(np.r_[stage_xy, z_carry], qp), pitch] + pre_l + [over], gripper=g_carry, step=T['fast'], phase='carry', patience=6)
            return Ways(arm, pre_c + [lift, pitch] + (side_l[:1] if side_l else pre_l + [over]), gripper=g_carry, step=T['fast'], phase='carry', patience=6)
        def insert(o):
            got = S.tcp_position(_pose(o, arm))
            if np.linalg.norm(got[:2] - goal_o) > 0.02 and not getattr(self, '_recarry', False):
                self._recarry = True; self.log(-1, recarry=round(float(np.linalg.norm(got[:2] - goal_o)), 3))
                self.pen_seq.insert(0, insert)
                return Ways(arm, [side_l[0]] if side_l else [over], gripper=g_carry, step=T['fast'], phase='carry', patience=10)
            self._recarry = False; self.pen_top_probe(o, arm, 'over')
            if T['seat'] > 0 and T['seat_grip'] > 0:
                op_ = _opening(o, arm); self.log(-1, seat_grip=round(op_, 3))
                if op_ < 0.03:
                    self.log(-1, seat_lost=np.round(self.cur['mid'], 3).tolist()); self.pen_phase = 'pick'; self._lost_pen = True; self.pen_seq = []
                    return Fail('pen lost in the carry')
            if T['seat'] > 0 and T['seat_retry'] > 0 and T['seat_retry_dz'] > 0 and lean is None and tl is None and not side_l:
                self._pt_base = (self.__dict__.get('_pt', {}).get('over') or {}).get('h35'); z0_ = float(got[2])
                self._stages = [max(z_ins, z0_ - T['seat_retry_dz'] * k) for k in range(1, 1 + int(np.ceil(max(0., z0_ - z_ins) / T['seat_retry_dz'])))]
                self._g_cur = np.asarray(goal_i, float).copy()
                def descend(o2):
                    g2_ = S.tcp_position(_pose(o2, arm)); h_ = self.pen_top_probe(o2, arm, 'st').get('h35')
                    d_ = None if (h_ is None or self._pt_base is None) else h_ - self._pt_base
                    if d_ is not None and d_ > T['seat_retry_d'] and self._n_retry < int(T['seat_retry']):
                        self._n_retry += 1; self._pt_base = h_
                        if self._n_retry == 1: self._slot0 = np.asarray(self.cur_slot, float).copy()
                        c0 = self._slot0; alt = np.zeros(2) if (self._n_retry == 1 and np.linalg.norm(c0) > 0.004) else -c0 if np.linalg.norm(c0) > 0.004 else (0.010 if self._n_retry == 1 else -0.010) * ah
                        self._g_cur = hold['centre'] + alt; self.cur_slot = alt; self._goal_i = self._g_cur.copy()
                        z_up = min(float(g2_[2]) + T['seat_retry_up'], z_carry)
                        self._stages = [max(z_ins, z_up - T['seat_retry_dz'] * k) for k in range(1, 1 + int(np.ceil(max(0., z_up - z_ins) / T['seat_retry_dz'])))]
                        self.log(-1, seat_retry=dict(n=self._n_retry, d=round(d_, 3), at_z=round(float(g2_[2]) - z_ins, 3), to=np.round(alt, 3).tolist()))
                        self.pen_seq.insert(0, descend)
                        return Ways(arm, [W(np.r_[g2_[:2], z_up], qf), W(np.r_[self._g_cur, z_up], qf)], gripper=g_hold, step=T['slow'], phase='place', patience=3, tol=0.006)
                    if self._stages:
                        z_ = self._stages.pop(0); self.pen_seq.insert(0, descend)
                        return Ways(arm, [W(np.r_[self._g_cur, z_], qf)], gripper=g_hold, step=T['slow'], phase='place', patience=3, tol=0.006)
                    return self.pen_seq.pop(0)(o2)
                return descend(o)
            if side_l: return Ways(arm, side_l[1:] + [ins], gripper=g_hold, step=T['slow'], phase='place', patience=3, tol=0.006)
            if T['seat'] > 0 and T['seat_spiral'] > 0 and lean is None and tl is None and self.n_done >= int(T['seat_spiral_from']):
                sp_ = [W(np.r_[goal, z_ins + 0.07], qf)]
                for k_s in range(1, 7):
                    a_s = k_s * math.pi / 2.; r_s = T['seat_spiral'] if k_s < 6 else 0.
                    sp_.append(W(np.r_[goal + r_s * np.array([math.cos(a_s), math.sin(a_s)]), z_ins + 0.07 * (1. - k_s / 6.)], qf))
                self.log(-1, seat_spiral=dict(r=T['seat_spiral'], z=[round(z_ins + 0.07, 3), round(z_ins, 3)]))
                return Ways(arm, sp_, gripper=g_hold, step=T['slow'], phase='place', patience=3, tol=0.004)
            return Ways(arm, [ins], gripper=g_hold, step=T['slow'], phase='place', patience=3, tol=0.006)
        def release(o):
            got = S.tcp_position(_pose(o, arm))
            gi_ = self._goal_i if getattr(self, '_goal_i', None) is not None else goal_i
            if np.linalg.norm(got[:2] - gi_) > 0.025 and not getattr(self, '_redrop', False):
                self._redrop = True; self.log(-1, redrop=round(float(np.linalg.norm(got[:2] - gi_)), 3))
                self.pen_seq.insert(0, release); self.pen_seq.insert(0, lambda o2: Ways(arm, [ins], step=0.004, phase='place', patience=4, tol=0.006))
                return Ways(arm, [over], step=T['fast'], phase='carry', patience=10)
            self._redrop = False; pr_ = self.pen_top_probe(o, arm, 'rel')
            if T['seat'] > 0 and T['seat_retry'] > 0 and T['seat_retry_dz'] <= 0 and lean is None and tl is None and self._n_retry < int(T['seat_retry']):
                po_ = self.__dict__.get('_pt', {}).get('over', {}); h_ = pr_.get('h35'); ho_ = po_.get('h35')
                up_ = None if h_ is None else h_ - (pen['length'] - hang); d_ = None if (h_ is None or ho_ is None) else h_ - ho_
                if self._n_retry > 0:
                    up_ = None; d_ = None if (h_ is None or self._pt_last is None) else h_ - self._pt_last
                if (up_ is not None and up_ > T['seat_retry_h']) or (d_ is not None and d_ > T['seat_retry_d']):
                    self._n_retry += 1; sl_ = float(np.clip(max(up_ or 0., d_ or 0.), 0.01, 0.06)); self._pt_last = h_
                    if self._n_retry == 1: self._slot0 = np.asarray(self.cur_slot, float).copy()
                    c0 = self._slot0; alt = np.zeros(2) if (self._n_retry == 1 and np.linalg.norm(c0) > 0.004) else -c0 if np.linalg.norm(c0) > 0.004 else (0.010 if self._n_retry == 1 else -0.010) * ah
                    g2 = hold['centre'] + alt; z_up = float(got[2]) + T['seat_retry_up']; z_new = max(float(got[2]) - sl_, hold['rim'] + 0.03)
                    self.cur_slot = alt; self._goal_i = g2.copy()
                    self.log(-1, seat_retry=dict(n=self._n_retry, up=None if up_ is None else round(up_, 3), d=None if d_ is None else round(d_, 3), to=np.round(alt, 3).tolist(), z=[round(z_up, 3), round(z_new, 3)]))
                    self.pen_seq = [release,
                                    lambda o2: Ways(arm, [W(np.r_[g2, z_new + rise], qf)], gripper=1., step=T['slow'], phase='retreat', patience=3),
                                    lambda o2: Ways(arm, [W(np.r_[g2 - 0.10 * ah, z_new + rise], qf)], gripper=1., step=T['fast'], phase='retreat', patience=3)]
                    return Ways(arm, [W(np.r_[got[:2], z_up], qf), W(np.r_[g2, z_up], qf), W(np.r_[g2, z_new], qf)], gripper=g_hold, step=T['slow'], phase='place', patience=3, tol=0.006)
            return Grip(arm, 1.)
        self._n_retry = 0; self._goal_i = None; self.__dict__['_pt'] = {}; self._pt_last = None; self._slot0 = None; self._stages = []; self._pt_base = None
        self.pen_seq = [close, after_close, insert, release,
                        lambda o: Ways(arm, [back if self._goal_i is None else W(np.r_[self._goal_i, z_ins + rise], qf)], gripper=1., step=T['slow'], phase='retreat', patience=3),
                        lambda o: Ways(arm, [away if self._goal_i is None else W(np.r_[self._goal_i - 0.10 * ah, z_ins + rise], qf)], gripper=1., step=T['fast'], phase='retreat', patience=3)]
        self.stage = 'penseq'
        return first

    def wall_slot(self, obs, pen):
        hold = self.holder; c = hold['centre']
        ws = [w for w in pen.get('widths') or [] if w < 1.]; w = max(ws) if ws else 0.012
        r = float(np.clip(min(T['wall_r'], hold['radius'] - 0.003 - 0.5 * w - 0.006), 0.006, T['wall_r']))
        if T['seat'] > 0 and T['seat_r'] > 0: r = min(r, T['seat_r'])
        prev = [np.asarray(o, float) for o in getattr(self, 'drop_offs', [])]
        tops = np.zeros((0, 2))
        if T['wall_tops'] > 0:
            try:
                st = {k: np.asarray(v, float) for k, v in obs['state'].items()}
                cam = nominal_cameras(st)['cam_head']; depth = np.asarray(obs['vision']['cam_head']['depth'], np.float32)
                pts = backproject(cam, depth, None, 2); rel = pts[:, :2] - c
                sel = (np.linalg.norm(rel, axis=1) < hold['radius'] + 0.01) & (pts[:, 2] > hold['rim'] + 0.012) & (pts[:, 2] < hold['rim'] + 0.10)
                tops = rel[sel]
            except Exception:
                tops = np.zeros((0, 2))
        best = None
        if T['seat'] > 0 and T['seat_tops'] > 0:
            for rr in (0., 0.5 * r, r):
                for a in (np.linspace(0, 2 * math.pi, 12, endpoint=False) if rr > 0 else [0.]):
                    off = rr * np.array([math.cos(a), math.sin(a)])
                    d1 = min([float(np.linalg.norm(off - o)) for o in prev] or [1.])
                    d2 = float(np.sort(np.linalg.norm(tops - off, axis=1))[2]) if len(tops) >= 5 else 1.
                    key = round(d2 / 0.002) - 0.1 * rr / max(r, 1e-6)
                    if best is None or key > best[0] + 1e-6: best = (key, off, d1, d2)
            self.log(-1, wall_slot=np.round(best[1], 3).tolist(), r=round(r, 3), d_prev=round(best[2], 3), d_tops=round(best[3], 3), n_tops=int(len(tops)), seat_tops=1)
            return best[1]
        for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            off = r * np.array([math.cos(a), math.sin(a)])
            d1 = min([float(np.linalg.norm(off - o)) for o in prev] or [1.])
            d2 = float(np.sort(np.linalg.norm(tops - off, axis=1))[2]) if len(tops) >= 5 else 1.
            key = min(d1, d2)
            if best is None or key > best[0] + 1e-6: best = (key, off, d1, d2)
        self.log(-1, wall_slot=np.round(best[1], 3).tolist(), r=round(r, 3), d_prev=round(best[2], 3), d_tops=round(best[3], 3), n_tops=int(len(tops)))
        return best[1]

    def free_slot(self, obs):
        hold = self.holder; c = hold['centre']
        try:
            st = {k: np.asarray(v, float) for k, v in obs['state'].items()}
            cam = nominal_cameras(st)['cam_head']; depth = np.asarray(obs['vision']['cam_head']['depth'], np.float32)
            pts = backproject(cam, depth, None, 2)
            rel = pts[:, :2] - c; inside = np.linalg.norm(rel, axis=1) < hold['radius'] - 0.004
            pts = pts[inside & (pts[:, 2] < hold['rim'] + 0.25)]
        except Exception:
            pts = np.zeros((0, 3))
        cands = [np.zeros(2)] + [np.array(v, float) for v in SLOTS] + [0.012 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        best = None
        tops = pts[pts[:, 2] > S.TABLE_Z + 0.05] if len(pts) else pts
        if T['slot_far'] > 0 and len(tops) >= 3:
            for off in cands:
                dmin = float(np.min(np.linalg.norm(tops[:, :2] - (c + off), axis=1)))
                key = (-round(dmin / 0.003), float(np.linalg.norm(off)))
                if best is None or key < best[0]: best = (key, off, dmin)
            self.log(-1, slot=np.round(best[1], 3).tolist(), slot_far=round(best[2], 3), tops_pts=int(len(tops)), inside_pts=int(len(pts)))
            return best[1]
        for off in cands:
            near = pts[np.linalg.norm(pts[:, :2] - (c + off), axis=1) < 0.012] if len(pts) else pts
            h = float(np.percentile(near[:, 2], 75)) if len(near) >= 3 else S.TABLE_Z
            key = (round(h / 0.01), float(np.linalg.norm(off)))
            if best is None or key < best[0]: best = (key, off, h)
        self.log(-1, slot=np.round(best[1], 3).tolist(), slot_top=round(best[2] - S.TABLE_Z, 3), inside_pts=int(len(pts)))
        return best[1]

    def recount_start(self, obs, step):
        if T['recount'] <= 0 or step >= T['recount_by'] or getattr(self, 'n_recount', 0) >= int(T['recount']): return False
        self.n_recount = getattr(self, 'n_recount', 0) + 1; self.log(step, recount_start=self.n_done)
        if T['recount_bank'] > 0 and self.held_holder and self.lifted <= 0:
            self.log(step, recount_bank=True); self.stage = 'recount_bank'
            def leave(o):
                pr = _pose(o, 'right'); dv = getattr(self, 'hold_dir', np.array([0., 1.])); t = self.initial['right']; up = max(pr[2] + 0.10, t[2], 1.0)
                self.held_holder = False
                rw = Ways('right', [np.r_[pr[:2] - 0.04 * dv, pr[2] + 0.03, pr[3:]], np.r_[pr[:2] - 0.08 * dv, up, pr[3:]], np.r_[t[:2], up, t[3:]], t],
                          gripper=1., step=T['fast'], phase='retreat', patience=3, tol=0.03)
                return Par({'left': self.clear_view(o), 'right': rw})
            if getattr(self, 'tilt', None) is not None:
                self.rc_seq = [lambda o: Grip('right', 1.), leave]; self.skill = self.untilt(obs); return True
            self.rc_seq = [leave]; self.skill = Grip('right', 1.); return True
        self.skill = self.clear_view(obs); self.stage = 'recount'; return True

    def clear_view(self, obs):
        arm = 'left'; pose = _pose(obs, arm); t = self.initial[arm]
        way = ([np.r_[pose[:2], 1.0, pose[3:]]] if pose[2] < 0.97 else []) + [np.r_[-0.40, -0.28, 1.02, t[3:]]]
        return Ways(arm, way, gripper=1., step=T['fast'], phase='retreat', patience=3, tol=0.03)

    def park(self, obs):
        arm = 'left'; t = self.initial[arm]; pose = _pose(obs, arm)
        return Ways(arm, [np.r_[pose[:2], max(pose[2], 1.0), pose[3:]], np.r_[t[0], t[1] + 0.05, t[2] + 0.12, t[3:]]], gripper=1., step=T['fast'], phase='retreat')


class Grip(K.Skill):
    name = 'grip'

    def __init__(self, arm, value):
        super().__init__(arm); self.v = float(value)

    def step(self, obs):
        self.calls += 1
        if self.calls == 1: return dict(skill='gripper', arm=self.arm, phase='grasp' if self.v < 0.5 else 'release', gripper=self.v, steps=10)
        if self.calls <= 2: return dict(skill='hold', arm=self.arm, phase='hold', steps=4)
        return self.finish(True, opening=round(_opening(obs, self.arm), 3))


class Fail(K.Skill):
    name = 'fail'

    def __init__(self, reason):
        super().__init__('left'); self.reason = reason

    def step(self, obs): return self.finish(False, reason=self.reason)
