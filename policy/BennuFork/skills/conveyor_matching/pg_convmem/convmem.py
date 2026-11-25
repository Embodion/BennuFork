import math
import numpy as np
from pg_agent import robot as S
from pg_agent.grasps import plan_grasp
from . import belt as B
from . import grasp as G

P = dict(pad_margin=0.008, pad_cover=0.03, min_tcp_above_table=0.008, hover=0.08, reach_limit=0.55, psi_easy=50.,
         x_mem=-0.30,
         x_intercept=(0.22, 0.30, 0.14, 0.36, 0.08, 0.42),
         hover_dz=0.09, standoff=0.08, side_out=0.075, descend_step=0.005, track_n=4, close_steps=8, lift_dz=0.26, lift_step=0.010, fast_step=0.012,
         lead=0.0, empty_opening=0.02, approach_tol=0.012, max_attempts=2, decide_x=-0.05, max_dist=0.65, last_x=0.10, settle_steps=12, straight_lift_on=1, straight_dz=0.06, demo_pitch_on=1, pitch_retry_on=0, tall_h=0.15, rim_z_cap=0.0, frame_h_reject=0.0, rim_no_side=0, rim_inset=0.0, strip_fallback=0, strip_lever=0, strip_slow=0, toy_low=0, model_h=0, transit_high=0, transit_z=0.13, strip_out=0.0, model_h_max=0.0, mh_gate_all=0, strip_h_robust=0, toy_pitch_any=0, demo_low_first=0, frames_fuse=8, min_obs=3)


def _q_angle(a, b): return math.degrees(S.angle_between(a, b))


class Track:
    def __init__(self, tid, step, o):
        self.id = tid; self.obs = []; self.sig = B.Signature(); self.born_x = float(o['xy'][0]); self.add(step, o)

    def add(self, step, o):
        self.obs.append(dict(step=step, xy=np.asarray(o['xy'], float), top=o['top'], h=o['height'], n=len(o['points']),
                             edge=o['edge'], points=o['points'], occluded=o.get('occluded', False)))
        if not o['edge'] and not o.get('occluded'): self.sig.add(o)
        self.obs = self.obs[-40:]

    def x_at(self, step, v):
        last = self.obs[-1]; return float(last['xy'][0] + v * (step - last['step']))


class ConvMem:
    def __init__(self, cfg):
        self.cfg = cfg; self.p = dict(P)
        for k, v in cfg.items():
            if k in self.p and not isinstance(self.p[k], tuple):
                try: self.p[k] = type(self.p[k])(v)
                except Exception: pass
        if str(cfg.get('depth_source', '')) == 'model' and 'tall_h' not in cfg: self.p['tall_h'] = 0.175
        if str(cfg.get('depth_source', '')) == 'model' and 'rim_z_cap' not in cfg: self.p['rim_z_cap'] = 0.021
        if str(cfg.get('depth_source', '')) == 'model' and 'frame_h_reject' not in cfg: self.p['frame_h_reject'] = 0.015
        if str(cfg.get('depth_source', '')) == 'model' and 'rim_no_side' not in cfg: self.p['rim_no_side'] = 1
        if str(cfg.get('depth_source', '')) == 'model' and 'rim_inset' not in cfg: self.p['rim_inset'] = 0.007
        if str(cfg.get('depth_source', '')) == 'model' and 'strip_fallback' not in cfg: self.p['strip_fallback'] = 0
        if str(cfg.get('depth_source', '')) == 'model' and 'toy_low' not in cfg: self.p['toy_low'] = 1
        if str(cfg.get('depth_source', '')) == 'model' and 'model_h' not in cfg: self.p['model_h'] = 1
        if str(cfg.get('depth_source', '')) == 'model' and 'transit_high' not in cfg: self.p['transit_high'] = 1
        if str(cfg.get('depth_source', '')) == 'model' and 'model_h_max' not in cfg: self.p['model_h_max'] = 0.08
        if str(cfg.get('depth_source', '')) == 'model' and 'mh_gate_all' not in cfg: self.p['mh_gate_all'] = 1
        if str(cfg.get('depth_source', '')) == 'model' and 'toy_pitch_any' not in cfg: self.p['toy_pitch_any'] = 1
        if str(cfg.get('depth_source', '')) == 'model' and 'demo_low_first' not in cfg: self.p['demo_low_first'] = 1
        self.belt_z = None; self.tracks = []; self.next_id = 0; self.v = None; self.memory = None; self.target = None
        self.phase = 'watch'; self.events = []; self.dist = {}; self.g = None; self.q = None; self.x_i = None; self.attempt = 0
        self.lift_goal = None; self.straight_lift = False; self.close_t = None; self.home = None; self.mem_track = None; self.skipped = set(); self.dropped = set()

    def perceive(self, obs, step):
        P_, _ = B.head_points(obs)
        if self.belt_z is None or step < 60:
            z = B.belt_height(P_)
            if z is not None: self.belt_z = z if self.belt_z is None else 0.8 * self.belt_z + 0.2 * z
        if self.belt_z is None: return
        objs, _ = B.objects(obs, self.belt_z)
        v = self.v if self.v is not None else 0.004
        used = set()
        for o in sorted(objs, key=lambda o: -len(o['points'])):
            best = None
            for t in self.tracks:
                if t.id in used: continue
                pred = np.array([t.x_at(step, v), t.obs[-1]['xy'][1]])
                d = float(np.linalg.norm(pred - o['xy']))
                if d < 0.07 and (best is None or d < best[0]): best = (d, t)
            if best: best[1].add(step, o); used.add(best[1].id)
            elif not o['edge'] or o['xy'][0] < -0.5:
                t = Track(self.next_id, step, o); self.next_id += 1; self.tracks.append(t); used.add(t.id)
        mem = [t for t in self.tracks if t.born_x > self.p['x_mem'] and t.obs[0]['step'] <= 10] if self.mem_track is None else [self.mem_track]
        if mem:
            m = self.mem_track = max(mem, key=lambda t: len(t.obs))
            self.memory = m.sig.summary()
        self.fit_speed(step)
        self.cands = [t for t in self.tracks if t is not self.mem_track and (t.born_x <= self.p['x_mem'] or t.obs[0]['step'] > 30) and t.sig.n >= self.p['min_obs'] and t.id not in getattr(self, 'dropped', ())]
        self.dist = {t.id: B.distance(t.sig.summary(), self.memory) for t in self.cands} if self.memory else {}

    def fit_speed(self, step):
        """Belt speed = median slope x(step) over recently observed tracks that are still moving with the belt."""
        slopes = []
        for t in self.tracks:
            o = [q for q in t.obs if step - q['step'] <= 150 and not q['edge'] and q['xy'][0] < 1.2]
            if len(o) < 5: continue
            st = np.array([q['step'] for q in o]); xs = np.array([q['xy'][0] for q in o])
            if np.ptp(st) < 20: continue
            k = float(np.polyfit(st, xs, 1)[0])
            if 0.002 < k < 0.008: slopes.append(k)
        if slopes: self.v = float(np.median(slopes))

    def choose(self, step):
        if not self.dist: return None
        best = min(self.cands, key=lambda t: self.dist[t.id]['total'])
        return best

    def fused_points(self, t, step):
        """The target's observed points from its last good frames, moved along the belt to `step`, voxel-thinned and
        extruded down to the belt (the head camera never sees an object's lower sides)."""
        good = [o for o in t.obs if not o['edge'] and not o['occluded']][-self.p['frames_fuse']:] or t.obs[-3:]
        if self.p['frame_h_reject'] > 0 and len(good) >= 3:
            med = float(np.median([o['h'] for o in good]))
            if med < 0.05: good = [o for o in good if abs(o['h'] - med) <= self.p['frame_h_reject']] or good
        pts = np.concatenate([o['points'] + [self.v * (step - o['step']), 0, 0] for o in good])
        q = np.round(pts / 0.004).astype(int); _, idx = np.unique(q, axis=0, return_index=True); pts = pts[idx]
        bz = self.belt_z; low = pts[pts[:, 2] < float(np.percentile(pts[:, 2], 10)) + 0.004]
        if len(low) > 300: low = low[np.linspace(0, len(low) - 1, 300).astype(int)]
        zl = float(np.percentile(pts[:, 2], 3))
        ext = [np.c_[low[:, :2], np.full(len(low), z)] for z in np.arange(bz + 0.002, zl, 0.004)]
        return np.concatenate([pts] + ext) if ext else pts

    def log(self, step, **kw): self.events.append(dict(step=step, **kw)); self.events = self.events[-40:]

    def context(self):
        t = self.target
        return dict(phase=self.phase, belt_z=self.belt_z, v=self.v, memory=None if not self.memory else
                    {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.memory.items() if k in ('h', 'long', 'short', 'n')},
                    tracks=[dict(id=k.id, born=round(k.born_x, 3), x=round(float(k.obs[-1]['xy'][0]), 3), y=round(float(k.obs[-1]['xy'][1]), 3),
                                 h=round(float(np.median([o['h'] for o in k.obs])), 3), n=k.sig.n, d=self.dist.get(k.id)) for k in self.tracks[-8:]],
                    target=None if t is None else t.id, x_i=self.x_i, grasp=None if self.g is None else self.g.get('reason'),
                    attempt=self.attempt, events=self.events[-6:])

    def hold(self, steps=2): return dict(skill='hold', arm='right', phase='observe', steps=steps)

    def move(self, obs, tcp, q, phase, steps, gripper=None):
        pose = np.asarray(obs['state']['right_ee_pose'], float)
        goal = S.wrist_pose_for_tcp(tcp, q); d = goal[:3] - pose[:3]
        n = float(np.linalg.norm(d))
        if n > 0.115: d = d * 0.115 / n
        ang = _q_angle(pose[3:], q)
        qq = q
        if ang > 44.:
            from pg_agent.controller import slerp
            qq = slerp(pose[3:], q, 44. / ang)
        steps = int(min(25, max(steps, math.ceil(np.linalg.norm(d) / 0.0119), math.ceil(min(ang, 44.) / 5.9))))
        out = dict(skill='move_delta', arm='right', phase=phase, delta_xyz=d.tolist(), target_quaternion=[float(x) for x in qq], steps=steps,
                   executor=dict(translation_step=0.012, rotation_step_degrees=6.))
        if gripper is not None: out['gripper'] = float(gripper)
        return out

    def plan(self, step, min_lead=45):
        """Grasp on the target's fused points, at the first intercept point whose grasp is reachable and still ahead."""
        t = self.target; x_now = t.x_at(step, self.v)
        pts_now = self.fused_points(t, step)
        for xi in self.p['x_intercept']:
            lead_steps = (xi - x_now) / self.v
            if lead_steps < min_lead: continue
            skip = getattr(self, 'slip', set())
            pts = pts_now + [xi - x_now, 0, 0]
            h = float(np.percentile(pts[:, 2], 98)) - self.belt_z
            mh_ok = self.p['model_h'] and (self.p['model_h_max'] <= 0 or float(np.percentile(pts[:, 2], 90)) - self.belt_z < self.p['model_h_max'])
            mh = mh_ok if self.p['mh_gate_all'] else self.p['model_h']
            if mh_ok:
                h = min(h, float(np.percentile(pts[:, 2], 90)) - self.belt_z + 0.01)
            g = G.plan(pts, self.belt_z, tall_h=self.p['tall_h'], psis=tuple(p for p in range(-75, 91, 15) if p not in skip)) if h > (0.075 if mh else 0.06) else dict(ok=False)
            if g['ok']: g['reason'] = 'mid-body: ' + g['reason']
            else: g = plan_grasp(pts, self.p, 'right', thetas=(90., 75., 60., 45., 30.),
                                 psis=tuple(p for p in (0., 15., -15., 30., -30., 45., -45., 60., -60., 75., -75., 90.) if p not in skip),
                                 max_z=(self.belt_z + 0.8 * h) if mh else None)
            if g['ok'] and self.p['demo_pitch_on'] and not getattr(self, 'no_demo_pitch', False) and g.get('theta', 0) >= 75 and 0.045 <= h < 0.08 \
                    and (float(g['tcp'][2]) - self.belt_z) < 0.5 * h:
                g2 = plan_grasp(pts, self.p, 'right', thetas=(65., 60., 75.), max_z=self.belt_z + 0.30 * h) if self.p['demo_low_first'] else dict(ok=False)
                if not g2['ok']: g2 = plan_grasp(pts, self.p, 'right', thetas=(65., 60., 75.))
                if g2['ok']: g = g2; g['reason'] = 'demo-pitch: ' + g['reason']
            elif g['ok'] and self.p['toy_low'] and self.p['demo_pitch_on'] and not getattr(self, 'no_demo_pitch', False) and \
                    g.get('theta', 0) >= 75 and 0.045 <= h < 0.08 and (float(g['tcp'][2]) - self.belt_z) >= 0.5 * h:
                g2 = plan_grasp(pts, self.p, 'right', thetas=(65., 60., 75.), max_z=self.belt_z + 0.30 * h) if self.p['demo_low_first'] else dict(ok=False)
                if not g2['ok']: g2 = plan_grasp(pts, self.p, 'right', thetas=(65., 60., 75.), max_z=self.belt_z + 0.45 * h)
                if g2['ok']: g = g2; g['reason'] = 'demo-pitch-low: ' + g['reason']
                elif self.p['toy_pitch_any']:
                    g3 = plan_grasp(pts, self.p, 'right', thetas=(65., 60., 75.), max_z=self.belt_z + 0.6 * h)
                    if g3['ok']: g = g3; g['reason'] = 'demo-pitch-any: ' + g['reason']
            hs = min(h, float(np.percentile(pts[:, 2], 90)) - self.belt_z + 0.01) if self.p['strip_h_robust'] else h
            if g['ok'] and 0.06 <= hs < self.p['tall_h'] and float(g['tcp'][2]) - self.belt_z > 0.6 * hs and \
                    G.min_width_below(pts, self.belt_z, float(g['tcp'][2]) - 0.01) > S.GRIPPER_OPEN:
                g2 = G.plan_strip(pts, self.belt_z, psis=tuple(p for p in range(-80, 91, 10) if p not in skip), lever_first=bool(self.p['strip_lever']))
                self.log(step, top_pinch=g['reason'][:60], strip=g2['reason'][:100])
                if g2['ok'] and g2['z_rel'] < 0.4 * hs: g = g2
            if not g['ok'] and self.p['strip_fallback'] and 0.06 <= h < self.p['tall_h'] and \
                    G.min_width_below(pts, self.belt_z, self.belt_z + 0.6 * h) > S.GRIPPER_OPEN:
                g2 = G.plan_strip(pts, self.belt_z, psis=tuple(p for p in range(-80, 91, 10) if p not in skip), lever_first=bool(self.p['strip_lever']))
                self.log(step, strip_fallback=g2['reason'][:100])
                if g2['ok'] and g2['z_rel'] < 0.4 * h: g = g2
            if not g['ok']:
                g2 = G.plan(pts, self.belt_z, tall_h=self.p['tall_h'], psis=tuple(p for p in range(-75, 91, 15) if p not in skip))
                if g2['ok']: g = g2; g['reason'] = 'robust: ' + g['reason']
            if not g['ok'] and h < 0.10:
                g2 = G.plan_rim_side(pts, self.belt_z, z_cap=self.p['rim_z_cap'], inset=self.p['rim_inset']) or {}
                if g2.get('ok'): g = g2
                else:
                    g2 = G.plan_rim(pts, self.belt_z)
                    if g2['ok']: g = g2
            if g['ok']:
                if not g.get('rim') and not g.get('local'): g = self.recentre(g, pts)
                if g.get('local') and self.p['strip_out'] > 0:
                    c_xy = 0.5 * (np.percentile(pts[:, :2], 3, 0) + np.percentile(pts[:, :2], 97, 0)); d = np.asarray(g['tcp'][:2]) - c_xy
                    if np.linalg.norm(d) > 1e-3: g = dict(g, tcp=np.r_[np.asarray(g['tcp'][:2]) + self.p['strip_out'] * d / np.linalg.norm(d), g['tcp'][2]])
                self.g = g; self.x_i = xi; self.q = S.grasp_quaternion(g['psi'], g['theta'])
                self.g_rel = np.asarray(g['tcp'], float) - [xi, 0, 0]; self.top_z = float(np.percentile(pts[:, 2], 98)); self.side = g['theta'] <= 45 and self.top_z - self.belt_z >= 0.045 and not (self.p['rim_no_side'] and g.get('rim')); self.t_ref = step; self.x_ref = x_now; self.lag = 0.
                self.log(step, plan=g['reason'], x_i=xi, x_now=round(x_now, 3)); return True
            self.log(step, plan_fail=g['reason'][:120], x_i=xi)
        return False

    def pre_offset(self):
        """Pre-grasp offset from the grasp TCP: back along the approach axis, plus a little height (fingers clear the top)."""
        a = S.approach_axis(self.q); off = -self.p['standoff'] * a
        off = off + [0, 0, max(0., self.p['hover_dz'] - off[2])] if a[2] < -0.95 else off + [0, 0, 0.03]
        lo = getattr(self, 'top_z', 0.) + 0.05 - (self.g_rel[2] + 0.)
        if off[2] < lo: off = off + [0, 0, lo - off[2]]
        return off

    def path_off(self, s):
        """Offset from the grasp TCP along the final approach, s = 1 (hover) .. 0 (grasp). Side grasps of tall objects
        (theta <= 45) go down OUTSIDE the object first, then slide in horizontally: a straight diagonal from the raised
        hover came down onto the ice-cream cup's 9.5 cm rim 5 cm above the band (o5-o7, 6 of 8 cup attempts)."""
        off = self.pre_offset()
        if not getattr(self, 'side', False): return s * off
        a = S.approach_axis(self.q); ah = np.array([a[0], a[1], 0.]); ah /= max(np.linalg.norm(ah), 1e-6)
        p1 = -self.p['side_out'] * ah + [0, 0, 0.005]
        return p1 + (2 * s - 1) * (off - p1) if s >= 0.5 else 2 * s * p1

    def lag_fix(self, cur, step, off):
        """Feed-forward of the measured tracking error along the belt (the arm trails a moving set-point by 1-4 cm)."""
        e = (self.grasp_tcp(step) + off)[0] - cur[0]
        self.lag = float(np.clip(getattr(self, 'lag', 0.) + 0.35 * e, -0.02, 0.05))
        return np.array([self.lag, 0., 0.])

    def recentre(self, g, pts):
        c = np.asarray(g.get('closing', None) if g.get('closing') is not None else
                       [-math.cos(math.radians(g['psi'])), -math.sin(math.radians(g['psi'])), 0.], float)
        n = np.array([-c[1], c[0], 0.]); xy = pts[:, :2]
        lo, hi = np.percentile(xy @ n[:2], [3, 97]); mid = 0.5 * (lo + hi)
        tcp = np.asarray(g['tcp'], float).copy(); shift = mid - float(tcp[:2] @ n[:2])
        tcp[:2] += shift * n[:2]; g = dict(g, tcp=tcp, reason=g['reason'] + f', recentred {shift:+.3f}')
        return g

    def lift_target(self, cur):
        """Lift goal: up by lift_dz, pulled toward the right shoulder until the wrist reach (current grasp orientation) is
        <= 0.44. Straight up from a side grasp at x ~0.38 (after riding the belt) left the wrist at reach 0.45-0.47 with the
        TCP stuck at z 0.92-0.95: the 22 cm garage toy rose only 1.4-8.6 cm of the required 10 (o18, 4 of 6)."""
        self.lift_dz = self.p['lift_dz'] + (0.08 if self.g.get('local') else 0.)
        sh = S.SHOULDER['right']; goal = cur + np.array([0.0, -0.03, self.lift_dz])
        for _ in range(12):
            if S.wrist_reach('right', S.wrist_from_tcp(goal, self.q)) <= 0.44: break
            goal[:2] += 0.12 * (sh[:2] - goal[:2])
        return goal

    def grasp_tcp(self, step):
        """Predicted grasp TCP at control step `step` (object rides the belt at v)."""
        x = self.x_ref + self.v * (step - self.t_ref)
        return self.g_rel + [x + self.p['lead'], 0, 0]

    def proposal(self, obs, step):
        if self.home is None: self.home = np.asarray(obs['state']['right_ee_pose'], float)
        if self.phase in ('watch', 'wait'): self.perceive(obs, step)
        if self.phase == 'watch':
            if self.v is None or self.memory is None: return self.hold(2)
            self.target = self.choose(step)
            if self.target is None: return self.hold(2)
            x = self.target.x_at(step, self.v)
            if x < self.p['decide_x']: return self.hold(2)
            poor = self.dist[self.target.id]['total'] > self.p['max_dist']
            seen = sum(1 for t in self.cands if t.sig.n >= 6)
            if poor and x >= self.p['last_x'] and seen < 4:
                if self.target.id not in self.dropped: self.dropped.add(self.target.id); self.log(step, dropped=self.target.id, seen=seen)
                self.cands = [t for t in self.cands if t.id not in self.dropped]; self.dist = {t.id: self.dist[t.id] for t in self.cands}
                return self.hold(2)
            if poor and x < self.p['last_x']:
                if self.target.id not in self.skipped: self.skipped.add(self.target.id); self.log(step, wait=self.target.id, dist=self.dist[self.target.id])
                return self.hold(2)
            self.log(step, chose=self.target.id, dist=self.dist.get(self.target.id), x=round(x, 3),
                     others={k: v['total'] for k, v in self.dist.items()})
            if not self.plan(step):
                self.log(step, failed='no grasp at any intercept'); self.phase = 'done'; return self.hold(10)
            self.phase = 'approach'
        if self.phase == 'approach':
            n = 6; pose = np.asarray(obs['state']['right_ee_pose'], float); cur = S.tcp_position(pose)
            off = self.pre_offset()
            tcp = self.grasp_tcp(step + n) + off
            if cur[2] < tcp[2] - 0.03 and np.linalg.norm(cur[:2] - tcp[:2]) > 0.05: tcp = np.r_[cur[:2], tcp[2]]
            err = float(np.linalg.norm(cur - (self.grasp_tcp(step) + off)))
            ang = _q_angle(pose[3:], self.q)
            if self.p['transit_high'] and (np.linalg.norm(cur[:2] - tcp[:2]) > 0.05 or ang > 15.):
                tcp = np.r_[tcp[:2], max(tcp[2], self.belt_z + self.p['transit_z'])]
            if err < self.p['approach_tol'] and ang < 5.:
                self.phase = 'descend'; self.descend_t = step; self.s = 1.; self.log(step, hover_reached=round(err, 4))
            elif self.x_ref + self.v * (step - self.t_ref) > self.x_i - 0.02:
                self.log(step, late=True)
                if not self.plan(step, min_lead=22): self.phase = 'done'; return self.hold(10)
                return self.hold(1)
            else: return self.move(obs, tcp + self.lag_fix(cur, step, off), self.q, 'approach', n, gripper=1.)
        if self.phase == 'descend':
            n = self.p['track_n']; pose = np.asarray(obs['state']['right_ee_pose'], float); cur = S.tcp_position(pose)
            off = self.pre_offset(); L = float(np.linalg.norm(off)) + (self.p['side_out'] if getattr(self, 'side', False) else 0.)
            g_now = self.grasp_tcp(step); res = cur - (g_now + self.path_off(self.s))
            if step - self.descend_t > 30 and self.s <= 0. and np.linalg.norm(cur[:2] - g_now[:2]) < 0.016 and \
                    abs(cur[2] - g_now[2]) < (0.025 if self.g.get('local') else 0.015):
                self.phase = 'close'; self.close_t = step; self.log(step, close_at=cur.round(3).tolist(), want=g_now.round(3).tolist(), short=True)
                return self.move(obs, self.grasp_tcp(step + self.p['close_steps']) + [self.lag, 0, cur[2] - g_now[2]], self.q, 'grasp', self.p['close_steps'], gripper=0.)
            if step - self.descend_t > (85 if getattr(self, 'side', False) else 50):
                self.log(step, descend_stalled=np.round(cur - g_now, 3).tolist()); self.attempt += 1
                if self.p['pitch_retry_on'] and 'demo-pitch' in str(self.g.get('reason', '')) and cur[2] - g_now[2] > 0.015:
                    self.no_demo_pitch = True; self.attempt = min(self.attempt, self.p['max_attempts'] - 1)
                    self.log(step, pitch_retry=True)
                self.phase = 'reopen' if self.attempt < self.p['max_attempts'] else 'giveup'; self.reopen_t = step
                return self.hold(1)
            if np.linalg.norm(res) < 0.02: self.s = max(0., self.s - self.p['descend_step'] * n / max(L, 1e-3))
            if np.linalg.norm(cur - g_now) < 0.016 and abs(cur[2] - g_now[2]) < 0.006:
                self.phase = 'close'; self.close_t = step; self.log(step, close_at=cur.round(3).tolist(), want=g_now.round(3).tolist())
            else:
                tcp = self.grasp_tcp(step + n) + self.path_off(self.s)
                return self.move(obs, tcp + self.lag_fix(cur, step, self.path_off(self.s)), self.q, 'approach', n, gripper=1.)
        if self.phase == 'close':
            n = self.p['close_steps']; tcp = self.grasp_tcp(step + n)
            if step - self.close_t < n: return self.move(obs, tcp + [getattr(self, 'lag', 0.), 0, 0], self.q, 'grasp', n, gripper=0.)
            op = float(obs['state']['right_ee_joint_state'][0])
            self.log(step, closed_opening=round(op, 3))
            if op < self.p['empty_opening']:
                self.attempt += 1
                if self.attempt >= self.p['max_attempts']: self.phase = 'giveup'
                else: self.phase = 'reopen'; self.reopen_t = step
            else:
                cur = S.tcp_position(np.asarray(obs['state']['right_ee_pose'], float))
                self.lift_goal = self.lift_target(cur)
                hh = self.top_z - self.belt_z
                self.straight_lift = bool(self.p['straight_lift_on']) and 0.05 <= hh < self.p['tall_h'] and (self.g_rel[2] - self.belt_z) < 0.40 * hh \
                    and float(self.g.get('theta', 90.)) >= 60.
                tall = (self.top_z - self.belt_z) >= self.p['tall_h']
                top_pinch = (self.g_rel[2] - self.belt_z) > 0.70 * max(self.top_z - self.belt_z, 1e-3)
                self.phase = 'settle' if (self.g.get('rim') or self.g.get('local') or getattr(self, 'slip', None) or tall or top_pinch) else 'lift'; self.settle_t = step
        if self.phase == 'reopen':
            cur = S.tcp_position(np.asarray(obs['state']['right_ee_pose'], float))
            if step - self.reopen_t < 10: return self.move(obs, cur + [0, 0, 0.06], self.q, 'release', 10, gripper=1.)
            self.phase = 'watch2'
        if self.phase == 'watch2':
            if self.plan(step, min_lead=22): self.phase = 'approach'; return self.hold(1)
            self.phase = 'giveup'
        if self.phase == 'settle':
            if step - self.settle_t < self.p['settle_steps']:
                tall = (self.top_z - self.belt_z) >= self.p['tall_h']
                if tall: return self.move(obs, S.tcp_position(np.asarray(obs['state']['right_ee_pose'], float)), self.q, 'grasp', 4, gripper=0.)
                return self.move(obs, self.grasp_tcp(step + 4) + [self.lag, 0, -0.002], self.q, 'grasp', 4, gripper=0.)
            cur = S.tcp_position(np.asarray(obs['state']['right_ee_pose'], float))
            self.lift_goal = self.lift_target(cur); self.phase = 'lift'; self.slow_lift = True
            self.log(step, settled=round(float(obs['state']['right_ee_joint_state'][0]), 3))
        if self.phase == 'lift':
            cur = S.tcp_position(np.asarray(obs['state']['right_ee_pose'], float))
            self.lift_t = getattr(self, 'lift_t', None) or step
            local = bool(self.g.get('local'))
            lim = 100 if local else (60 if (self.straight_lift or getattr(self, 'slow_lift', False)) else 40)
            if np.linalg.norm(cur - self.lift_goal) > 0.01 and step - self.lift_t < lim:
                if local and cur[2] < self.lift_goal[2] - self.lift_dz + 0.10:
                    dx = self.v * 4; self.lift_goal = self.lift_goal + [dx, 0, 0]
                    return self.move(obs, cur + [dx + getattr(self, 'lag', 0.) * 0.5, 0, 0.006 if self.p['strip_slow'] else 0.012], self.q, 'lift', 4, gripper=0.)
                if local:
                    d = self.lift_goal - cur; n_ = float(np.linalg.norm(d))
                    return self.move(obs, cur + d * min(1., 0.04 / max(n_, 1e-6)), self.q, 'lift', 6, gripper=0.)
                if getattr(self, 'slow_lift', False) and cur[2] < self.lift_goal[2] - self.lift_dz + 0.04:
                    return self.move(obs, cur + [0, 0, 0.012], self.q, 'lift', 6, gripper=0.)
                if self.straight_lift and cur[2] < self.lift_goal[2] - self.lift_dz + self.p['straight_dz']:
                    return self.move(obs, cur + [0, 0, 0.03], self.q, 'lift', 10, gripper=0.)
                return self.move(obs, self.lift_goal, self.q, 'lift', 10, gripper=0.)
            op = float(obs['state']['right_ee_joint_state'][0])
            if op > self.p['empty_opening']:
                self.phase = 'hold'; self.log(step, lifted=cur.round(3).tolist(), opening=round(op, 3))
            else:
                self.slip = getattr(self, 'slip', set()) | {float(self.g['psi'])}
                if self.p['pitch_retry_on'] and 'demo-pitch' in str(self.g.get('reason', '')): self.no_demo_pitch = True
                self.attempt += 1
                self.log(step, slipped=round(op, 3), excluded=sorted(self.slip), attempt=self.attempt)
                if self.attempt >= self.p['max_attempts'] + 1: self.phase = 'giveup'
                else: self.phase = 'reopen'; self.reopen_t = step; self.retry_via_track = True
        if self.phase == 'giveup':
            self.log(step, giveup=True); self.phase = 'done'
        if self.phase == 'hold':
            pose = np.asarray(obs['state']['right_ee_pose'], float)
            return self.move(obs, S.tcp_position(pose), pose[3:], 'lift', 10, gripper=0.)
        return self.hold(10 if self.phase == 'done' else 2)
