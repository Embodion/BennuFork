import numpy as np
from .scripted_sorting import ScriptedSorting, _centre
from . import scene as S
from . import obsd_perception as P
from .demo_sam3 import Sam3Watch
from .segment import text_masks
from .obsd_grasps import plan_grasp

HELD_MAX = 0.85
PROMPTS = ('small object', 'toy', 'phone', 'watch')
MODEL_HEIGHT_WEIGHT = 0.5
LOW_OBJECT = 0.025
HOME_RAY = 0.055
HOME_OCCLUDE = 0.06
FRANKA_ROI = (slice(0, 135), slice(255, 385))
JAW_NARROW = 0.072
JAW_SLACK = 0.020
HAND_CLEAR = 0.11


class ObsdSorting(ScriptedSorting):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.model_depth = str(cfg.get('depth_source', 'sim')) == 'model'
        w = float(cfg.get('pair_height_weight', MODEL_HEIGHT_WEIGHT)) if self.model_depth else 0.5
        P.set_height_weight(w); self.pair_height_weight = w
        P.DEDUPE_WORLD = str(cfg.get('dedupe_world', '0')) in ('1', 'true', 'True')
        self.hand_clear = self.model_depth and str(cfg.get('hand_clear', '0')) in ('1', 'true', 'True')
        self.jaws_avoid = self.model_depth and str(cfg.get('jaws_clear', '0')) in ('1', 'true', 'True')
        self.watch3 = Sam3Watch(); self.frame0 = None; self.cam = None
        self.estimates = {}; self.basket = {}; self.demo_objs = []; self.pairs = {}; self.perception = []
        self.demo_over = False; self.demo_over_step = None; self.franka_quiet = 0; self.quiet_seen = False
        self.held = {'left': None, 'right': None}; self.hand_local = {}; self.touched = set(); self.maybe_moved = set(); self.home_occluded = set(); self.last_tick = -1
        self.min_wait = int(cfg.get('min_wait', 380)); self.max_wait = int(cfg.get('max_wait', 700))
        self.franka_tol = float(cfg.get('franka_tol', 14.)); self.max_move = float(cfg.get('max_move', 0.15))
        self.still_move = float(cfg.get('still_move', 0.09))

    def planner(self):
        if not self.model_depth: return plan_grasp
        return self._plan_grasp_neighbours if self.jaws_avoid else self._plan_grasp_model_depth

    def _neighbour_points(self, obj, radius=0.15):
        """Cloud points of other unplaced, unheld objects near obj (for the jaw-sweep check)."""
        c = np.asarray(obj['points'], float).mean(0); held = {l for l in self.held.values() if l is not None}; out = []
        for l, e in self.estimates.items():
            if e is None or l == obj.get('label') or l in self.placed or l in held: continue
            pts = np.asarray(e['points'], float)
            if len(pts) and np.linalg.norm(pts.mean(0)[:2] - c[:2]) < radius: out.append(pts[::3])
        return np.vstack(out) if out else None

    def _plan_grasp_neighbours(self, obj, p, arm, **kw):
        """jaws_clear=1 (model depth only; the o21 rule without its wider re-detection): pick grasps whose open jaws do not sweep a neighbouring object, falling back to the plain plan when none is clear."""
        avoid = self._neighbour_points(obj)
        if avoid is None: return self._plan_grasp_model_depth(obj, p, arm, **kw)
        g = self._plan_grasp_model_depth(obj, p, arm, avoid=avoid, sweep_margin=JAW_SLACK, **kw)
        n = self._plan_grasp_model_depth(obj, p, arm, avoid=avoid, jaw_open=JAW_NARROW, sweep_margin=JAW_SLACK, **kw)
        if n['ok'] and (not g['ok'] or n['width'] < g['width'] - 0.005):
            n['jaw_cmd'] = JAW_NARROW / S.GRIPPER_OPEN; self.events.append(dict(item=obj.get('label'), jaws_narrow=round(n['jaw_cmd'], 2))); return n
        if g['ok']: return g
        self.events.append(dict(item=obj.get('label'), jaws_avoid_fallback=True))
        return self._plan_grasp_model_depth(obj, p, arm, **kw)

    def _plan_grasp_model_depth(self, obj, p, arm, **kw):
        """depth_source=model only: model depth flattens small objects into the table (the watch's strap ring measured 1.1-2.4 cm instead of 3.3 cm; with a band >= 1.2 cm above the table and >= 0.8 cm below the top no grasp existed, rdm_o20b / rdm_o20s1c lost 5 of 6 episodes on it)."""
        pts = np.asarray(obj['points'], float); top = float(pts[:, 2].max())
        if top - S.TABLE_Z >= LOW_OBJECT: return plan_grasp(obj, p, arm, **kw)
        cap = pts[pts[:, 2] >= top - 0.004]
        extra = [cap + [0., 0., dz] for dz in np.arange(0.002, S.TABLE_Z + LOW_OBJECT - top + 0.002, 0.002)]
        o2 = dict(obj); o2['points'] = np.vstack([pts] + extra) if extra else pts
        self.events.append(dict(item=obj.get('label'), low_object=round(top - S.TABLE_Z, 3)))
        return plan_grasp(o2, p, arm, **kw)

    def context(self):
        c = super().context(); c.update(perception=self.perception[-12:], pairs={str(k): v for k, v in self.pairs.items()},
                                        demo_over_step=self.demo_over_step); return c

    def _candidates(self, obs):
        rgb = obs['vision']['cam_head']['color']; depth = obs['vision']['cam_head'].get('depth')
        if depth is None: raise RuntimeError('obsd needs simulator depth (run with --env_cfg arx_x5_depth)')
        from .segment import auto_masks
        r3 = text_masks(rgb, PROMPTS, min_score=0.5)
        masks = [dict(mask=x['mask']) for q in PROMPTS for x in r3.get(q, [])] + list(auto_masks(rgb))
        cands, self._pool = P.objects_from_masks(rgb, depth, self.cam, obs['state'], masks, return_pool=True)
        return cands

    def _measure_baskets(self, obs):
        """Basket boxes from the depth cloud around the two basket centres: rim = 95th percentile height of the points
        there; footprint from the points above half the rim height."""
        depth = obs['vision']['cam_head']['depth']; H, W = depth.shape
        allpts = P.backproject(self.cam, depth, np.ones((H, W), bool), erode_px=0)
        for k, centre in (('basket0', S.BASKET0_CENTRE), ('basket1', S.BASKET1_CENTRE)):
            near = allpts[(np.abs(allpts[:, 0] - centre[0]) < 0.2) & (np.abs(allpts[:, 1] - centre[1]) < 0.2) & (allpts[:, 2] > S.TABLE_Z + 0.01) & (allpts[:, 2] < S.TABLE_Z + 0.15)]
            if len(near) < 50:
                rim = S.TABLE_Z + 0.078; hx, hy = 0.10, 0.15
            else:
                rim = float(np.percentile(near[:, 2], 95))
                ring = near[np.abs(near[:, 2] - rim) < 0.012]
                if len(ring) < 30: ring = near[near[:, 2] > 0.5 * (rim + S.TABLE_Z)]
                def half(v):
                    pos = v[v > 0]; neg = -v[v < 0]
                    sides = [float(np.percentile(s, 95)) for s in (pos, neg) if len(s) >= 10]
                    return min(sides) if sides else 0.1
                hx = half(ring[:, 0] - centre[0]); hy = half(ring[:, 1] - centre[1])
            hz = 0.5 * (rim - S.TABLE_Z)
            self.basket[k] = dict(position=[float(centre[0]), float(centre[1]), S.TABLE_Z + hz], quaternion_wxyz=[1., 0., 0., 0.],
                                  bbox=[[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], label=k)
        self.events.append(dict(step=0, baskets={k: dict(rim=round(v['position'][2] + v['bbox'][-1][2], 3), half=[round(v['bbox'][-1][0], 3), round(v['bbox'][-1][1], 3)]) for k, v in self.basket.items()}))

    def observe_initial(self, obs, step):
        rgb = obs['vision']['cam_head']['color']; self.cam = P.head_camera(obs); self.frame0 = rgb.astype(float)
        self._measure_baskets(obs)
        cands = [c for c in self._candidates(obs) if not P.in_basket(c['centroid'], 0) and not P.in_basket(c['centroid'], 1)]
        demo, ours = P.split_sides(cands)
        n_ours = len(ours); ours = P.merge_fragments(rgb, obs['vision']['cam_head']['depth'], self.cam, obs['state'], ours)
        if len(ours) < n_ours: self.events.append(dict(step=step, ours_merged=n_ours - len(ours)))
        if self.model_depth and len(ours) < P.N_OBJECTS:
            n_ours = len(ours)
            ours = P.split_ours(ours, [c for c in self._pool if c['centroid'][1] < 0 and not P.in_basket(c['centroid'], 0) and not P.in_basket(c['centroid'], 1)])
            if len(ours) > n_ours: self.events.append(dict(step=step, ours_split_union=len(ours) - n_ours))
        pool = [c for c in self._pool if not P.in_basket(c['centroid'], 0) and not P.in_basket(c['centroid'], 1)]
        demo, ours, fixes = P.repair_pairing(rgb, obs['vision']['cam_head']['depth'], self.cam, obs['state'], demo, ours, pool)
        if fixes: self.events.append(dict(step=step, pairing_repair=fixes))
        ours = sorted(ours, key=lambda c: (round(c['centroid'][0], 2), c['centroid'][1]))
        for i, c in enumerate(ours): self.estimates[f'o{i}'] = P.estimate(c, f'o{i}')
        rt = P.gripper_tcps(obs['state'])[1]
        rpose = np.asarray(obs['state']['right_ee_pose'], float)
        hand = [rt + (rpose[:3] - rt) * a for a in np.linspace(0., 1., 8)]
        C = np.asarray(self.cam['camera_to_world'], float)[:3, 3]
        def behind_hand(c):
            pts = np.asarray(c['points'], float); pts = pts[pts[:, 2] > S.TABLE_Z + 0.004][::5]
            if not len(pts): return False
            V = pts - C; L = np.linalg.norm(V, axis=1); U = V / L[:, None]
            for g in hand:
                t = (g - C) @ U.T; d = np.linalg.norm((g - C)[None] - t[:, None] * U, axis=1)
                if np.any((t > 0) & (t < L) & (d < HOME_RAY)): return True
            return False
        self.home_occluded = {f'o{i}' for i, c in enumerate(ours) if np.linalg.norm(c['centroid'][:2] - rt[:2]) < HOME_OCCLUDE or behind_hand(c)}
        if self.home_occluded: self.events.append(dict(step=step, home_occluded=sorted(self.home_occluded)))
        n0 = len(demo)
        demo, pairs = P.repair_unions(rgb, obs['vision']['cam_head']['depth'], self.cam, obs['state'], demo, ours)
        if len(demo) > n0: self.events.append(dict(step=step, demo_split=[i for i, c in enumerate(demo) if c.get('split')]))
        self.demo_objs = demo
        self.pairs = {i: f'o{j}' for i, j in pairs.items()}
        big = lambda c: ours and (c['height'] > 1.3 * max(o['height'] for o in ours) or c['size'][1] > 1.3 * max(o['size'][1] for o in ours))
        complete = len(self.pairs) >= P.N_OBJECTS
        junk = [i for i in range(len(demo)) if i not in self.pairs and (complete or big(demo[i]))]
        if junk:
            keep = [i for i in range(len(demo)) if i not in junk]
            remap = {old: new for new, old in enumerate(keep)}
            self.events.append(dict(step=step, demo_dropped=junk))
            self.demo_objs = demo = [demo[i] for i in keep]
            self.pairs = {remap[i]: l for i, l in self.pairs.items()}
        self.watch3.anchor_from([c['mask'] for c in demo])
        for i, c in enumerate(demo):
            self.perception.append(dict(step=step, side='demo', idx=i, xy=[round(float(v), 3) for v in c['centroid'][:2]], height=round(c['height'], 3), size=[round(v, 3) for v in c['size']], pair=self.pairs.get(i)))
        for l, e in self.estimates.items():
            self.perception.append(dict(step=step, side='ours', label=l, xy=[round(float(v), 3) for v in e['position'][:2]], height=round(e['height'], 3), size=[round(v, 3) for v in e['size']]))
        self.events.append(dict(step=step, initial=dict(demo=len(demo), ours=len(ours), pairs={str(k): v for k, v in self.pairs.items()})))

    def on_frame(self, obs, tick):
        if tick <= self.last_tick: return
        self.last_tick = tick
        if self.frame0 is None:
            if tick == 0: self.observe_initial(obs, tick)
            return
        if self.demo_over: return
        rgb = obs['vision']['cam_head']['color']
        self.watch3.update(rgb, tick)
        d = float(np.abs(rgb[FRANKA_ROI].astype(float) - self.frame0[FRANKA_ROI]).mean())
        self.franka_quiet = self.franka_quiet + 1 if d < self.franka_tol else 0
        if self.franka_quiet: self.quiet_seen = True
        gone = len(self.watch3.absent_now())
        if tick >= self.min_wait and self.franka_quiet >= 3 and gone >= len(self.demo_objs) - 1:
            self._end_demo(tick)
        elif tick >= self.max_wait and self.quiet_seen:
            self._end_demo(tick)

    def _end_demo(self, tick):
        self.demo_over = True; self.demo_over_step = tick
        idx = self.watch3.order()
        idx += [i for i in range(len(self.demo_objs)) if i not in idx]
        order = [self.pairs.get(i, f'u{i}') for i in idx]
        order += [l for l in self.estimates if l not in order]
        for l in order:
            if l.startswith('u'): self.estimates.setdefault(l, None)
        self.order = order
        self.events.append(dict(step=tick, demo_over=True, order=order, demo_idx_order=idx, onsets={str(k): v for k, v in self.watch3.change_points().items()}))

    def demo_finished(self, snap, step):
        return self.demo_over

    def _not_hand(self, obs, c, step):
        """hand_clear=1 (model depth only): False for a blob that is the gripper."""
        if not self.hand_clear: return True
        top = float(np.asarray(c['points'])[:, 2].max())
        for t in P.gripper_tcps(obs['state']):
            if S.TABLE_Z + 0.05 < t[2] < S.TABLE_Z + 0.25 and top > t[2] and np.linalg.norm(np.asarray(c['centroid'][:2]) - t[:2]) < HAND_CLEAR:
                self.events.append(dict(step=step, hand_blob=[round(float(v), 3) for v in c['centroid'][:2]], top=round(top - S.TABLE_Z, 3))); return False
        return True

    def _redetect(self, obs, step, free=None):
        searching = free is not None or getattr(self, 'dropped_free', None) is not None
        cands = [c for c in self._candidates(obs) if c['side'] == 'ours' and not P.in_basket(c['centroid'], 0) and (not searching or self._not_hand(obs, c, step))]
        held = {l for l in self.held.values() if l is not None}
        ests = {l: e for l, e in self.estimates.items() if e is not None and l not in self.placed and l not in held}
        still = {l: (0.25 if l in (free, getattr(self, 'dropped_free', None)) else (self.max_move if l in self.touched else self.still_move)) for l in ests}
        dropped = getattr(self, 'dropped_free', None)
        found = P.match_to_estimates(cands, ests, max_move=self.max_move, still=still, tumbled={free, dropped} | ((self.touched | self.maybe_moved) & set(ests)))
        if dropped in found: self.dropped_free = None
        return found

    def _adopt(self, obs, label, step):
        """A demo object that had no partner on our side: take the best-matching our-side object that no known label
        explains (unexplained = not matched to any current estimate)."""
        demo = self.demo_objs[int(label[1:])]
        cands = [c for c in self._candidates(obs) if c['side'] == 'ours' and not P.in_basket(c['centroid'], 0)]
        known = {l: e for l, e in self.estimates.items() if e is not None and l not in self.placed}
        taken = {id(c) for c in P.match_to_estimates(cands, known, max_move=self.max_move).values()}
        free = [c for c in cands if id(c) not in taken]
        best = min(free, key=lambda c: P.pair_cost(demo, c)) if free else None
        if best is not None and P.pair_cost(demo, best) < 1.2:
            self.estimates[label] = P.estimate(best, label)
        self.events.append(dict(step=step, adopt=label, found=self.estimates.get(label) is not None, free=len(free),
                                xy=None if self.estimates.get(label) is None else [round(float(v), 3) for v in self.estimates[label]['position'][:2]]))

    def redetect_target(self, obs, label, step):
        if label.startswith('u'):
            return self._adopt(obs, label, step)
        found = self._redetect(obs, step)
        after = found.get(label)
        old = self.estimates.get(label)
        if after is not None and old is not None and P.is_fragment(after, old):
            self.events.append(dict(step=step, redetect=label, fragment_kept_estimate=True)); old['stale'] = False
            self.maybe_moved.discard(label); return
        if after is not None:
            e = P.estimate(after, label); self.estimates[label] = e; self.touched.discard(label)
        elif self.estimates.get(label) is not None and label not in self.maybe_moved:
            self.estimates[label]['stale'] = True
        self.maybe_moved.discard(label)
        self.events.append(dict(step=step, redetect=label, found=after is not None,
                                xy=None if after is None else [round(float(v), 3) for v in after['box']['position'][:2]],
                                all={l: [round(float(v), 3) for v in c['box']['position'][:2]] for l, c in found.items()}))

    def on_before_pick(self, label, step):
        if self.obs is None: return False
        self.redetect_target(self.obs, label, step)
        if (self.estimates.get(label) or {}).get('stale'):
            self.events.append(dict(step=step, estimate_stale=label)); return True
        return True

    def needs_clear_view(self, label):
        return label in self.home_occluded and label not in self.cleared_view

    def on_disturbed(self, label):
        super().on_disturbed(label); self.maybe_moved.add(label)

    def on_empty_grasp(self, label):
        self.touched.add(label)

    def not_on_table(self, label, step, path=None):
        if self.obs is None: return False
        found = self._redetect(self.obs, step, free=label)
        on = label in found
        self.events.append(dict(step=step, drop_check=label, on_table=on))
        if on: self.estimates[label] = P.estimate(found[label], label)
        return not on

    def on_dropped_into_basket(self, label, tcp, step):
        e = self.estimates.get(label)
        if e is None: return
        c = _centre(e); shift = np.r_[tcp[0] - c[0], tcp[1] - c[1], 0.]
        e['position'] = (np.asarray(e['position'], float) + shift).tolist(); e['points'] = np.asarray(e['points']) + shift
        e['stale'] = False; self.touched.add(label)
        for arm in ('left', 'right'):
            if self.held.get(arm) == label: self.held[arm] = None

    def kind_of_estimate_is_stale(self, label):
        e = self.estimates.get(label); return bool(e is not None and e.get('stale'))

    @staticmethod
    def _tcp_frame(pose):
        pose = np.asarray(pose, float); return np.r_[S.tcp_position(pose), pose[3:]]

    def _track(self, state):
        """A held object (box AND cloud) follows the TCP rigidly from the moment the jaws closed on it."""
        from .rigid import relative_pose, compose_pose, rotation
        for arm in ('left', 'right'):
            pose = np.asarray(state[f'{arm}_ee_pose'], float); opening = float(state[f'{arm}_ee_joint_state'][0])
            held = self.held[arm]; r = self.runners.get(arm)
            if held is not None:
                e = self.estimates[held]
                if opening < 0.07:
                    self.held[arm] = None; e['stale'] = True; self.touched.add(held); self.dropped_free = held
                    pts = np.asarray(e['points']); dz = S.TABLE_Z - float(pts[:, 2].min())
                    e['points'] = pts + [0., 0., dz]; e['position'] = [e['position'][0], e['position'][1], e['position'][2] + dz]
                    self.events.append(dict(dropped=held, arm=arm, near=[round(float(v), 3) for v in e['position'][:2]]))
                elif opening > HELD_MAX:
                    self.held[arm] = None
                    drop = S.TABLE_Z - float(np.asarray(e['points'])[:, 2].min())
                    if drop < 0: e['position'][2] += drop; e['points'] = np.asarray(e['points']) + [0., 0., drop]
                else:
                    T = self._tcp_frame(pose); old = np.r_[np.asarray(e['position'], float), np.asarray(e['quaternion_wxyz'], float)]
                    new = compose_pose(T, self.hand_local[arm])
                    R = rotation(new[3:]) @ rotation(old[3:]).T
                    e['points'] = (np.asarray(e['points']) - old[:3]) @ R.T + new[:3]
                    e['position'] = [float(v) for v in new[:3]]; e['quaternion_wxyz'] = [float(v) for v in new[3:]]
            elif r is not None and r.kind in ('basket', 'handover') and r.sub in ('close', 'lift', 'settle') and 0.07 <= opening < HELD_MAX and r.closed_once:
                if self.estimates.get(r.label) is not None:
                    e = self.estimates[r.label]; self.held[arm] = r.label; self.touched.add(r.label)
                    self.hand_local[arm] = np.asarray(relative_pose(self._tcp_frame(pose), np.r_[np.asarray(e['position'], float), np.asarray(e['quaternion_wxyz'], float)]), float)

    def snapshot(self, obs, step):
        objects = {l: (dict(e) if e is not None else None) for l, e in self.estimates.items()}
        objects.update({k: dict(v) for k, v in self.basket.items()})
        return dict(mode='OBSD', step=step, objects=objects, target_order=list(self.order) if self.order else None, demo_done=self.demo_over,
                    measured_grippers={}, official_predicates={})

    def proposal(self, obs, step, initial, snap):
        if self.frame0 is None: self.observe_initial(obs, step)
        self._track(obs['state'])
        return super().proposal(obs, step, initial, self.snapshot(obs, step))
