import numpy as np
from .scripted_pick import ScriptedPick
from . import scene as S
from . import obsd_perception as OP
from .obsd_grasps import plan_grasp_points


class ObsdPick(ScriptedPick):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.g24 = str(cfg.get('g24', '0')).lower() in ('1', 'true', 'yes', 'on'); self.g24_model = None; self.g24_G = None
        self.g24_k = float(cfg.get('g24_k', 2.5)); self.g24_c = float(cfg.get('g24_c', 0.45)); self.g24_pic = float(cfg.get('g24_pic', 0.35)); self.g24_set = str(cfg.get('g24_set', 'full'))
        self.board = None; self.board_tries = 0; self.belt_z = None; self.belt_v_hist = []
        self.target = None; self.track = []
        self.last_points = None; self.last_seed = None; self._pts_step = 0; self.basket_est = None; self.basket_sizes = None; self.hyps = []; self.cur_hyp = None; self.perception = []; self.blacklist = []
        self.match_max = float(cfg.get('match_max', 1.8))
        self.match_margin = float(cfg.get('match_margin', 0.15))
        self.accept_sure = float(cfg.get('accept_sure', 1.3))
        self.match_w = dict(OP.MATCH_W, chrom=float(cfg.get('w_chrom', 0.5)), hue=float(cfg.get('w_hue', 2.)))
        self.accept_margin = float(cfg.get('accept_margin', 0.6))
        self.seen_filter = str(cfg.get('seen_filter', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.bar_fuse = str(cfg.get('depth_source', 'sim')) == 'model' and str(cfg.get('bar_fuse', 'true')).lower() in ('1', 'true', 'yes', 'on'); self.bar_hist = []
        if str(cfg.get('depth_source', 'sim')) == 'model' and 'park_accept' not in cfg: self.p['park_accept'] = 0.03
        if str(cfg.get('depth_source', 'sim')) != 'model':
            self.p['raise_chunk'] = 0
        self.half_x_floor = float(cfg.get('half_x_floor', 0.)) if str(cfg.get('depth_source', 'sim')) == 'model' else 0.
        self.half_x_guard = float(cfg.get('half_x_guard', 0.04))
        self.top_fuse = str(cfg.get('depth_source', 'sim')) == 'model' and str(cfg.get('top_fuse', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.top_fuse_k = int(cfg.get('top_fuse_k', 8)); self.top_fuse_flat = float(cfg.get('top_fuse_flat', 0.03))
        self.lockin_v2 = str(cfg.get('depth_source', 'sim')) == 'model' and str(cfg.get('lockin_v2', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.lock_margin = float(cfg.get('lock_margin', 0.1)); self.lock_urgent_x = float(cfg.get('lock_urgent_x', -0.50))
        self.lock_streak = 0; self.lock_last = None
        self.sticky = str(cfg.get('sticky_target', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.sticky_margin = float(cfg.get('sticky_margin', 0.1)); self.sticky_unseen = int(cfg.get('sticky_unseen', 90))
        self.match_v2 = str(cfg.get('match_v2', 'true')).lower() in ('1', 'true', 'yes', 'on') \
            and str(cfg.get('sam3_match', 'false')).lower() not in ('1', 'true', 'yes', 'on')
        if self.match_v2:
            self.w_dark = float(cfg.get('w_dark', 0.5)); self.accept_sure = float(cfg.get('accept_sure_v2', 0.4))
            self.match_max = float(cfg.get('match_max_v2', 0.8)); self.accept_margin = float(cfg.get('accept_margin_v2', 0.25))
            self.v2_early_max = float(cfg.get('v2_early_max', 0.6)); self.v2_margin = float(cfg.get('v2_margin', 0.3))
        self.sam3_match = str(cfg.get('sam3_match', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.api_ident = str(cfg.get('api_ident', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.api_max = int(cfg.get('api_max', 3)); self.api_calls = 0; self.api_veto = []; self.api_ok = set(); self.api_ref = None
        self.api_v2 = self.api_ident and str(cfg.get('api_v2', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.api_x_lo = float(cfg.get('api_x_lo', -0.70)); self.api_x_hi = float(cfg.get('api_x_hi', -0.40))
        self.api_recheck_dx = float(cfg.get('api_recheck_dx', 0.10)); self.api_veto_x = {}
        self.api_unsure_wait = self.api_v2 and str(cfg.get('api_unsure_wait', 'false')).lower() in ('1', 'true', 'yes', 'on'); self.api_soft = set()
        self.api_timeout = float(cfg.get('api_timeout', 0.))
        self.sam3_add = float(cfg.get('sam3_add', 0.3))
        if self.sam3_match:
            self.accept_sure = float(cfg.get('accept_sure_s3', 0.5))
        self.s3_early_max = float(cfg.get('s3_early_max', 1.4))
        self.all_seen_step = int(cfg.get('all_seen_step', 210))
        self.wrist_align = str(cfg.get('wrist_align', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.wa_gate = float(cfg.get('wa_gate', 0.05)); self.wa_stop = float(cfg.get('wa_stop', 0.03)); self.wrist_fix = None
        self.wa_nfrac = float(cfg.get('wa_nfrac', 0.)); self.wa_nmax = (None, 0)
        self.wa_belt = self.wrist_align and str(cfg.get('wa_belt', '0')).lower() in ('1', 'true', 'yes', 'on')
        self.wa_hfrac = float(cfg.get('wa_hfrac', 0.)) if self.wrist_align else 0.; self.wa_near = float(cfg.get('wa_near', 0.)) if self.wrist_align else 0.
        self.wa_nmin = int(float(cfg.get('wa_nmin', 0))) if self.wrist_align else 0; self.wa_far = float(cfg.get('wa_far', 0.)) if self.wrist_align else 0.; self.wa_top = float(cfg.get('wa_top', 0.)) if self.wrist_align else 0.
        self.wa_fix_view = 0.; self._wa_logged = set()
        self.track_lock = str(cfg.get('track_lock', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.obj_max_h = float(cfg.get('obj_max_h', 0.25))
        self.mid_xy = str(cfg.get('mid_xy', 'false')).lower() in ('1', 'true', 'yes', 'on')
        self.wrist_h = str(cfg.get('wrist_h', 'false')).lower() in ('1', 'true', 'yes', 'on'); self.wh = (None, [])
        self.wa_band = float(cfg.get('wa_band', 0.)) if self.wrist_align else 0.; self.wa_heights = []
        self.v_guard = float(cfg.get('v_guard', 0.)); self.v_guard_n = int(cfg.get('v_guard_n', 6))
        self.flat_hyp = (None, [], False)
        from .obsd_hv import hv_init; hv_init(self, cfg)

    def plan_target_grasp(self, tgt, p):
        bz = self.belt_z if self.belt_z is not None else S.BELT_Z
        if self.top_fuse and tgt.get('points') is not None and len(self.track) >= 2:
            tops = [t[2] for t in self.track[-self.top_fuse_k:]]; med = float(np.median(tops))
            if med - bz < self.top_fuse_flat:
                pts = np.asarray(tgt['points'], float); keep = pts[:, 2] <= med + 0.003
                if keep.sum() >= 20:
                    if keep.sum() < len(pts):
                        self.events.append(dict(step=getattr(self, '_obs_step', None), top_fuse=dict(
                            median_h=round(med - bz, 4), cloud_h=round(float(np.percentile(pts[:, 2], 98)) - bz, 4), dropped=int(len(pts) - keep.sum()))))
                    tgt = dict(tgt, points=pts[keep], seed_points=None)
        if self.flat_hyp[0] is self.cur_hyp and self.flat_hyp[2]: p = dict(p, no_flat=True)
        g = plan_grasp_points(tgt['points'], p, bz)
        if not g.get('ok') and tgt.get('seed_points') is not None:
            g2 = plan_grasp_points(tgt['seed_points'], p, bz)
            if g2.get('ok'): g2['reason'] = 'seed points: ' + g2['reason']; return g2
        return g

    def basket_frame(self, basket):
        return basket

    def basket_dims(self, bk):
        """Measured on the basket while it rides the belt (first good view), so the park/drop heights come from the scene."""
        d = self.basket_sizes
        if d is None: raise ValueError('basket not measured yet')
        return d

    def can_commit(self, step):
        if self.wrist_fix is not None and step - self.wrist_fix[0] <= int(self.p['commit_window']): return True
        return bool(self.track) and step - self.track[-1][0] <= int(self.p['commit_window'])

    def on_empty_grasp(self, step, tgt):
        if tgt is not None: self.blacklist.append((float(tgt['position'][0]) - self.v * step, float(tgt['position'][1])))
        if self.cur_hyp in self.hyps: self.hyps.remove(self.cur_hyp)
        self.track = []; self.target = None; self.cur_hyp = None; self.wrist_fix = None

    def on_hold_lost(self, step, tgt):
        pass

    def sc_wrist_extent(self):
        e = getattr(self, 'sc_ext', None)
        return None if e is None or e[0] is not self.cur_hyp or len(e[1]) < 2 else np.median(np.asarray(e[1][-5:], float), 0)

    def on_grip_lost(self, step, tgt, early, hand_xy=None):
        if early:
            self.sc_wide = True
            if hand_xy is not None: self.wrist_fix = (step, np.asarray(hand_xy, float).copy())
            return
        if self.cur_hyp in self.hyps: self.hyps.remove(self.cur_hyp)
        self.track = []; self.target = None; self.cur_hyp = None; self.wrist_fix = None; self.last_points = None; self.last_seed = None

    def context(self):
        c = super().context()
        c.update(board=None if not self.board else dict(box=self.board['box'], lab=np.round(self.board['lab'], 1).tolist(), n=self.board['n']),
                 belt_z=self.belt_z, perception=self.perception[-6:]); return c

    def object_score(self, o, dets, step):
        if dets is not None: return 2. * (1. - OP.exemplar_score(o, dets))
        if self.g24 and self.g24_model is not None:
            from . import g24_gallery as GG
            dd = GG.object_distances(self.g24_G, o.get('app'), self.g24_model)
            if dd is not None:
                o['g24'] = dd; return float(np.clip(self.g24_c + self.g24_k * (dd[0] - dd[1]), 0.05, 1.2))
        return OP.match_score_v2(o, self.board, self.w_dark) if self.match_v2 else OP.match_score(o, self.board, self.match_w)

    def _hyp_score(self, h):
        sc = h['scores'][-12:] if self.sam3_match else h['scores'][-8:]
        return float(np.mean(sorted(sc)[:4])) if self.sam3_match else float(np.mean(sc))

    def _blacklisted(self, xy, step):
        return any(abs(xy[0] - self.v * step - bx) < 0.04 and abs(xy[1] - by) < 0.04 for bx, by in self.blacklist)

    def _target_dict(self, step):
        if not self.track: return None
        s0, xy, top, n, _ = self.track[-1]
        x = xy[0] + self.v * (step - s0)
        if self.p.get('robust_track', True):
            rec = [t for t in self.track[-10:] if step - t[0] <= 120] or self.track[-1:]
            nmax = max(t[3] for t in rec)
            rec = [t for t in rec if t[3] >= 0.4 * nmax] or rec
            lb = rec[-1]; x = lb[1][0] + self.v * (step - lb[0])
            xy = np.array([x, float(np.median([t[1][1] for t in rec]))]); top = float(np.median([t[2] for t in rec]))
        if self.wrist_fix is not None and step - self.wrist_fix[0] <= 40:
            ws, wxy = self.wrist_fix; xy = np.array([wxy[0] + self.v * (step - ws), wxy[1]]); x = xy[0]
        sh = np.array([self.v * (step - self._pts_step), 0., 0.])
        pts = self.last_points + sh if self.last_points is not None else None
        seed = self.last_seed + sh if self.last_seed is not None else None
        h = top - (self.belt_z or S.BELT_Z); half = np.array([0.02, 0.02, 0.5 * h])
        if pts is not None:
            lo, hi = np.percentile(pts, 3, 0), np.percentile(pts, 97, 0); half = np.r_[(hi[:2] - lo[:2]) / 2, 0.5 * h]
        centre = np.array([x, xy[1], (self.belt_z or S.BELT_Z) + 0.5 * h])
        return dict(position=centre.tolist(), quaternion_wxyz=[1., 0., 0., 0.], bbox=[[-half[0], -half[1], -half[2]], [half[0], half[1], half[2]]],
                    points=pts, seed_points=seed, iou=self._view_quality(), rest='up')

    def _view_quality(self):
        """Fit quality for the shared re-plan rule (re-plan when quality rises by > 0.12)."""
        n = len(self.last_seed) if self.last_seed is not None else 0
        return float(min(1.0, n / 2000.))

    def observe(self, obs, step):
        head = obs['vision']['cam_head']; rgb = head['color']; depth = head.get('depth')
        if depth is None: raise ValueError('obsd mode needs depth (run with --env_cfg arx_x5_depth)')
        self._obs_step = step
        cam = OP.head_camera(obs); rec = dict(step=step)
        if self.belt_z is None or step < 40:
            z = OP.belt_plane_z(cam, depth, rgb)
            if z is not None: self.belt_z = z if self.belt_z is None else 0.8 * self.belt_z + 0.2 * z
        if self.board is None and self.board_tries < 20:
            self.board_tries += 1; self.board = OP.board_signature(rgb)
            if self.board: self.events.append(dict(step=step, board_box=self.board['box'], board_lab=np.round(self.board['lab'], 1).tolist()))
            if self.board and self.g24:
                from . import g24_gallery as GG
                self.g24_G = GG.load(self.g24_set); bb = OP.board_object_box(rgb, self.board)
                self.g24_model, dpic = GG.picture_model(self.g24_G, self.board.get('app'), bb[2] - bb[0] + 1, bb[3] - bb[1] + 1, self.g24_pic)
                self.events.append(dict(step=step, g24=-1 if self.g24_model is None else self.g24_model, picture_d=round(dpic, 3), set=self.g24_set))
        bg = OP.basket_geometry(OP.basket_points(rgb, depth, cam, self.belt_z), self.belt_z or S.BELT_Z)
        if self.bar_fuse and bg is not None and bg['bar'] is not None and self.h in ('h_go', 'h_track', 'h_descend', 'h_close'):
            from . import camera_geometry as CG
            bar = np.array(bg['bar'], float); bz = self.belt_z or S.BELT_Z
            self.bar_hist.append(float(bar[0] - self.v * step)); self.bar_hist = self.bar_hist[-12:]
            bar[0] = float(np.median(self.bar_hist)) + self.v * step
            wv = obs['vision'].get('cam_right_wrist', {})
            if wv.get('depth') is not None:
                wb = OP.wrist_bar(wv['color'], wv['depth'], CG.nominal_cameras(obs['state'])['cam_right_wrist'], bz)
                if wb is not None and np.hypot(*(wb[:2] - np.asarray(bg['bar'][:2], float))) < 0.06:
                    bar[1] = wb[1]; bar[2] = wb[2]; rec['bar_wrist'] = [round(float(v), 3) for v in wb]
            bg = dict(bg, bar=bar)
        if bg is not None and bg['bar'] is not None and self.basket_sizes is None and self.h in ('h_go', 'h_track') and bg['floor_z'] < (self.belt_z or S.BELT_Z) + 0.03:
            self.basket_sizes = dict(bar_above_floor=float(bg['bar'][2] - bg['floor_z']), rim_above_floor=float(bg['rim_z'] - bg['floor_z']),
                                     half_x=float(max(bg['half'])) if abs(bg['long_dir'][0]) > 0.7 else float(min(bg['half'])))
            if self.half_x_floor > 0:
                if self.half_x_floor - self.basket_sizes['half_x'] <= self.half_x_guard:
                    self.basket_sizes['half_x'] = max(self.basket_sizes['half_x'], self.half_x_floor)
            self.events.append(dict(step=step, basket_sizes={k: round(v, 3) for k, v in self.basket_sizes.items()}))
        if self.h not in ('h_go', 'h_track', 'h_descend', 'h_failed') and self.basket_sizes is not None and self.basket_est is not None:
            tcp_r = S.tcp_position(np.asarray(obs['state']['right_ee_pose'], float)); d = self.basket_sizes
            bar = tcp_r.copy(); floor = bar[2] - d['bar_above_floor']; rim = floor + d['rim_above_floor']
            self.basket_est = dict(centre=np.r_[bar[:2], 0.5 * (rim + floor)], bar=bar, apex=bar.copy(), rim_z=rim, bottom_z=floor,
                                   arch_dir=self.basket_est['arch_dir'], long_dir=self.basket_est['long_dir'], up=np.array([0., 0., 1.]))
            rec['basket_held'] = [round(float(v), 3) for v in self.basket_est['centre']]
            bg = None
        if bg is not None and bg['bar'] is not None:
            d = self.basket_sizes; bar = bg['bar']
            rim = bar[2] - (d['bar_above_floor'] - d['rim_above_floor']) if d else bg['rim_z']
            floor = bar[2] - d['bar_above_floor'] if d else bg['floor_z']
            self.basket_est = dict(centre=np.r_[bar[:2], 0.5 * (rim + floor)], bar=bar, apex=np.r_[bar[:2], bg['apex_z']], rim_z=rim,
                                   bottom_z=floor, arch_dir=bg['long_dir'], long_dir=bg['long_dir'], up=np.array([0., 0., 1.]))
            rec['basket'] = [round(float(v), 3) for v in bg['centre'][:2]] + [round(bg['rim_z'], 3)]
        from .obsd_hv import hv_observing, hv_skip, hv_check, hv_locked
        if self.board is not None and (self.pk in ('p_wait', 'p_hover', 'p_track', 'p_intercept') or (self.hv and hv_observing(self))):
            from .segment import auto_masks
            masks = auto_masks(rgb); dets = None
            if self.sam3_match:
                try:
                    from .segment import exemplar_masks
                    dets = exemplar_masks(rgb, OP.board_object_box(rgb, self.board))
                    for d in dets:
                        if d['score'] >= self.sam3_add and all(np.logical_and(d['mask'], m['mask']).sum() < 0.3 * max(1, d['area']) for m in masks):
                            masks.append(dict(mask=d['mask']))
                except RuntimeError as exc:
                    self.sam3_match = False; self.events.append(dict(step=step, sam3_failed=str(exc)[:200]))
            objs = OP.belt_objects(rgb, depth, cam, masks, self.belt_z or S.BELT_Z, self.board)
            if self.obj_max_h < 0.25:
                objs = [o for o in objs if o['height'] <= self.obj_max_h]
            for o in objs:
                if self._blacklisted(o['xy'], step) or (self.hv and hv_skip(self, o, obs)): continue
                sc = self.object_score(o, dets, step); bx = o['xy'][0] - self.v * step
                hyp = min(self.hyps, key=lambda h: abs(h['bx'] - bx) + abs(h['y'] - o['xy'][1]), default=None)
                if hyp is None or abs(hyp['bx'] - bx) + abs(hyp['y'] - o['xy'][1]) > 0.06:
                    hyp = dict(bx=bx, y=float(o['xy'][1]), scores=[], x_first=float(o['xy'][0])); self.hyps.append(hyp)
                hyp['bx'] = 0.7 * hyp['bx'] + 0.3 * bx; hyp['y'] = 0.7 * hyp['y'] + 0.3 * float(o['xy'][1])
                hyp['scores'].append(sc); hyp['last'] = step; hyp['obj'] = o
            live = [h for h in self.hyps if step - h.get('last', -99) <= 30 and len(h['scores']) >= 2]
            locked = self.pk in ('p_intercept', 'p_close', 'p_lift', 'p_raise', 'p_carry') and self.cur_hyp is not None
            if self.track_lock and not locked and self.cur_hyp is not None and self.pk in ('p_hover', 'p_track') and (
                    id(self.cur_hyp) in self.api_ok or (self.wrist_fix is not None and step - self.wrist_fix[0] <= 12)):
                locked = True
            if self.hv and not locked and hv_locked(self, step): locked = True
            if not locked and live:
                best = min(live, key=self._hyp_score)
                mb = self._hyp_score(best)
                if self.seen_filter:
                    seen_h = [x for x in self.hyps if len(x['scores']) >= 3 and -0.12 < x['y'] < 0.2 and x.get('x_first', -1.) < -0.45]
                    reps = []
                    for x in sorted(seen_h, key=lambda x: -len(x['scores'])):
                        if all(abs(x['bx'] - r_['bx']) + abs(x['y'] - r_['y']) > 0.10 for r_ in reps): reps.append(x)
                    n_seen = len(reps)
                else:
                    n_seen = len([x for x in self.hyps if len(x['scores']) >= 2 and -0.12 < x['y'] < 0.2])
                sure = mb < self.accept_sure or n_seen >= 4 or step >= self.all_seen_step
                if self.sam3_match and step < self.all_seen_step:
                    sure = mb < self.accept_sure or (mb <= self.s3_early_max and n_seen >= 4)
                others = [self._hyp_score(x) for x in live if x is not best]
                clear = bool(others) and min(others) - mb >= self.accept_margin and (n_seen >= 4 or step >= self.all_seen_step)
                if self.sam3_match and step < self.all_seen_step: clear = clear and mb <= self.s3_early_max
                if self.match_v2 and not clear and len(others) >= 2:
                    clear = mb < self.v2_early_max and min(others) - mb >= self.v2_margin
                if (self.sticky and self.cur_hyp is not None and best is not self.cur_hyp and self.cur_hyp.get('full')
                        and step - self.cur_hyp.get('last', -99) <= self.sticky_unseen):
                    cs = self._hyp_score(self.cur_hyp)
                    if not mb < cs - self.sticky_margin: best = self.cur_hyp; mb = cs
                if self.lockin_v2:
                    marg = (min(others) - mb) if others else 0.
                    ok = marg >= self.lock_margin and mb < self.match_max
                    self.lock_streak = (self.lock_streak + 1) if (ok and best is self.lock_last) else (1 if ok else 0)
                    self.lock_last = best if ok else None
                    upstream = n_seen < 4 and step < self.all_seen_step
                    urgent = best['bx'] + self.v * step > self.lock_urgent_x
                    take = self.lock_streak >= 2 and (not upstream or urgent)
                    sure = take; clear = False
                    if not take and self.cur_hyp is not None: best = self.cur_hyp; mb = self._hyp_score(best)
                if ((mb < self.match_max and sure) or clear) and self.api_v2 and best is not self.cur_hyp and id(best) not in self.api_ok:
                    x = best['bx'] + self.v * step; vetoed = id(best) in self.api_veto_x; soft = id(best) in self.api_soft
                    if x < self.api_x_lo: sure = clear = False
                    elif x > self.api_x_hi:
                        if vetoed and not soft: sure = clear = False
                    elif self.api_calls < self.api_max and (not vetoed or (self.api_veto_x[id(best)] is not None
                                                                           and x - self.api_veto_x[id(best)] >= self.api_recheck_dx)):
                        verdict = self._api_check(best, rgb, step)
                        if verdict == 'no':
                            sure = clear = False; self.api_soft.discard(id(best))
                            self.api_veto_x[id(best)] = None if vetoed else x
                        elif verdict == 'yes': self.api_ok.add(id(best)); self.api_veto_x.pop(id(best), None); self.api_soft.discard(id(best))
                        elif verdict == 'unsure' and self.api_unsure_wait and not vetoed:
                            sure = clear = False; self.api_veto_x[id(best)] = x; self.api_soft.add(id(best))
                            self.events.append(dict(step=step, api_unsure_wait=round(x, 3)))
                        elif vetoed and not soft: sure = clear = False
                    elif vetoed and soft:
                        if self.api_calls < self.api_max: sure = clear = False
                    elif vetoed: sure = clear = False
                elif ((mb < self.match_max and sure) or clear) and self.api_ident and best is not self.cur_hyp and id(best) not in self.api_ok:
                    if any(best is v for v in self.api_veto): sure = clear = False
                    elif self.api_calls < self.api_max:
                        verdict = self._api_check(best, rgb, step)
                        if verdict in ('no', 'unsure'): self.api_veto.append(best); sure = clear = False
                        elif verdict == 'yes': self.api_ok.add(id(best))
                if (mb < self.match_max and sure) or clear:
                    if best is not self.cur_hyp:
                        why = 'sure' if mb < self.accept_sure else 'n_seen' if n_seen >= 4 else 'step' if step >= self.all_seen_step else 'clear'
                        self.events.append(dict(step=step, commit=why, score=round(mb, 3), n_seen=n_seen, n_live=len(live)))
                    if best is not self.cur_hyp and self.cur_hyp is not None:
                        self.events.append(dict(step=step, target_switch=[round(best['bx'] + self.v * step, 3), round(best['y'], 3)])); self.track = []; self.last_points = None; self.last_seed = None
                        if not (self.track_lock and self.wrist_fix is not None and np.hypot(best['bx'] + self.v * step - self.wrist_fix[1][0] - self.v * (step - self.wrist_fix[0]), best['y'] - self.wrist_fix[1][1]) < 0.06):
                            self.wrist_fix = None
                    if best is not self.cur_hyp: best['full'] = n_seen >= 4 or step >= self.all_seen_step
                    self.cur_hyp = best
            h = self.cur_hyp
            if self.hv: hv_check(self, step, live, rec)
            if h is not None and h.get('last') == step:
                o = h['obj']; s_ = self._hyp_score(h); oxy = o['mxy'] if self.mid_xy else o['xy']
                if self.mid_xy and not getattr(self, '_mid_xy_logged', False):
                    self._mid_xy_logged = True; self.events.append(dict(step=step, mid_xy=[round(float(v_), 3) for v_ in (*o['xy'], *oxy)]))
                if self.track and 0 < step - self.track[-1][0] <= 20:
                    vv = (oxy[0] - self.track[-1][1][0]) / (step - self.track[-1][0])
                    if 0.002 < vv < 0.006:
                        self.belt_v_hist.append(vv); self.v = float(np.median(self.belt_v_hist[-15:]))
                        if self.v_guard > 0:
                            self.v = S.BELT_V if len(self.belt_v_hist) < self.v_guard_n else float(np.clip(self.v, S.BELT_V * (1 - self.v_guard), S.BELT_V * (1 + self.v_guard)))
                prev_step = self.track[-1][0] if self.track else None
                self.track.append((step, np.asarray(oxy, float).copy(), o['top_z'], o['n'], s_)); self.track = self.track[-30:]
                tcps = [S.tcp_position(np.asarray(obs['state'][s_ + '_ee_pose'], float)) for s_ in ('left', 'right')]
                full = OP.grow_object(cam, depth, o['points'], self.belt_z or S.BELT_Z, exclude=tcps) if self.p.get('grow_object', False) else o['points']
                if self.last_points is None or len(o['points']) >= 0.7 * len(self.last_seed) or prev_step is None or step - prev_step > 8:
                    self.last_points = full.copy(); self.last_seed = o['points'].copy(); self._pts_step = step
                rec['target'] = [round(float(o['xy'][0]), 3), round(float(o['xy'][1]), 3), round(s_, 2), round(o['height'], 3), o['n'], len(h['scores'])]
                if o.get('g24'): rec['g24'] = [round(o['g24'][0], 3), round(o['g24'][1], 3)]
            elif live: rec['rejected'] = round(min(self._hyp_score(x) for x in live), 2)
        if self.wrist_align: self._wrist_update(obs, step, rec)
        if self.wrist_h: self._wrist_height(obs, step, rec)
        self.perception.append(rec)
        tgt = self._target_dict(step)
        basket = self.basket_est if self.basket_est is not None else None
        return dict(mode='OBSD', step=step, objects=dict(target=tgt, basket=basket))

    def _wrist_height(self, obs, step, rec):
        """wrist_h: raise the planned pinch of a tall object the head camera sees short (see __init__)."""
        if self.pk not in ('p_hover', 'p_track', 'p_intercept') or self.cur_hyp is None or not self.track or not (self.g or {}).get('ok'): return
        wv = obs['vision'].get('cam_left_wrist', {})
        if wv.get('depth') is None: return
        bz = self.belt_z or S.BELT_Z; g = self.g
        tcp = S.tcp_position(np.asarray(obs['state']['left_ee_pose'], float))
        if self.wh[0] is not self.cur_hyp: self.wh = (self.cur_hyp, [])
        hs = self.wh[1]
        if self.pk != 'p_intercept':
            pred = self._target_dict(step)
            if pred is None: return
            from . import camera_geometry as CG
            from .obsd_wrist import wrist_object
            w = wrist_object(wv['depth'], CG.nominal_cameras(obs['state'])['cam_left_wrist'], bz, pred['position'][:2])
            if w is not None and float(np.hypot(*(w['xy'] - np.asarray(pred['position'][:2], float)))) <= 0.05:
                hs.append(float(w['top_z'] - bz)); rec['wrist_h'] = round(hs[-1], 3)
        if len(hs) < 2: return
        hw = float(np.median(hs[-5:]))
        if hw < 0.06 or hw < float(g.get('height', 0.)) + 0.02: return
        z_new = bz + min(float(self.p['band_lo']) * hw, hw - 0.03)
        if z_new > float(g['tcp_z']) + 0.003 and tcp[2] > z_new + 0.04:
            self.events.append(dict(step=step, wrist_h=[round(float(g['tcp_z']) - bz, 3), round(z_new - bz, 3), round(hw, 3), round(float(g.get('height', 0.)), 3), self.pk]))
            g['tcp_z'] = float(z_new); g['top_z'] = bz + hw; g['height'] = hw

    def _wrist_update(self, obs, step, rec):
        """wrist_align: refresh self.wrist_fix from the left wrist depth while tracking / descending on the target."""
        if self.pk not in ('p_track', 'p_intercept') or self.cur_hyp is None or not self.track or self.g is None: return
        wv = obs['vision'].get('cam_left_wrist', {})
        if wv.get('depth') is None: return
        tcp = S.tcp_position(np.asarray(obs['state']['left_ee_pose'], float))
        if self.pk == 'p_intercept' and tcp[2] - float(self.g.get('tcp_z', 0.)) < self.wa_stop: return
        if (self.wa_top > 0 and self.pk == 'p_intercept' and self.wrist_fix is not None and step - self.wrist_fix[0] <= 40
                and tcp[2] < float(self.g.get('top_z', float(self.g.get('tcp_z', 0.)) + 0.03)) + self.wa_top):
            if 'top' not in self._wa_logged:
                self._wa_logged.add('top'); self.events.append(dict(step=step, wa_top=round(float(tcp[2] - self.g.get('top_z', 0.)), 3)))
            return
        pred = self._target_dict(step)
        if pred is None: return
        from . import camera_geometry as CG
        from .obsd_wrist import wrist_object
        bz = self.belt_z or S.BELT_Z
        w = wrist_object(wv['depth'], CG.nominal_cameras(obs['state'])['cam_left_wrist'], bz, pred['position'][:2], belt_ref=self.wa_belt)
        if w is None: return
        d = float(np.hypot(*(w['xy'] - np.asarray(pred['position'][:2], float)))); bzw = bz
        if self.wa_belt:
            rec['wrist_belt'] = round(float(w['belt_off']), 4)
            if abs(w['belt_off']) >= 0.004 and 'belt' not in self._wa_logged:
                self._wa_logged.add('belt'); self.events.append(dict(step=step, wa_belt=round(float(w['belt_off']), 4), n=w['n']))
            bzw = bz + float(w['belt_off'])
        rec['wrist'] = [round(float(w['xy'][0]), 3), round(float(w['xy'][1]), 3), round(w['top_z'] - bzw, 3), w['n'], round(d, 3)]
        if self.wa_nmin > 0 and w['n'] < self.wa_nmin and not getattr(self, 'sc_wide', False):
            if d <= self.wa_gate and 'few' not in self._wa_logged:
                self._wa_logged.add('few'); self.events.append(dict(step=step, wa_few=rec['wrist']))
            rec['wrist_few'] = True; return
        if self.wa_nmax[0] is not self.cur_hyp: self.wa_nmax = (self.cur_hyp, 0)
        if self.wa_nfrac > 0 and w['n'] < self.wa_nfrac * self.wa_nmax[1]:
            if not getattr(self, '_wa_nfrac_logged', False):
                self._wa_nfrac_logged = True; self.events.append(dict(step=step, wa_nfrac=[w['n'], self.wa_nmax[1]], d=round(d, 3)))
            rec['wrist_small'] = True; return
        ph = float(self.g.get('height', 0.) or 0.); top_w = float(w['top_z'] - bzw)
        if self.wa_hfrac > 0 and ph >= 0.04 and top_w < self.wa_hfrac * ph:
            if 'low' not in self._wa_logged:
                self._wa_logged.add('low'); self.events.append(dict(step=step, wa_low=[round(top_w, 3), round(ph, 3), w['n']], d=round(d, 3)))
            rec['wrist_low'] = True; return
        gate = self.wa_gate
        view = float(tcp[0] - w['xy'][0])
        if (self.wa_near > 0 and gate < d <= self.wa_near and self.wrist_fix is not None and self.wa_fix_view > 0.06 and abs(view) <= min(0.08, self.wa_fix_view - 0.02)
                and w['n'] >= 1000 and ph > 0 and top_w >= 0.7 * ph and tcp[2] >= float(self.g.get('top_z', bz + ph)) + 0.005
                and not getattr(self, 'sc_wide', False)):
            self.events.append(dict(step=step, wa_near=rec['wrist'], view=round(view, 3), fix_view=round(self.wa_fix_view, 3)))
            gate = self.wa_near
        if self.wa_far > 0 and view > 0.06 and gate == self.wa_gate and not getattr(self, 'sc_wide', False):
            gate = min(gate, self.wa_far)
            if gate < d <= self.wa_gate:
                if 'far' not in self._wa_logged:
                    self._wa_logged.add('far'); self.events.append(dict(step=step, wa_far=rec['wrist'], view=round(view, 3)))
                rec['wrist_far'] = True
        if getattr(self, 'sc_wide', False):
            gate = max(gate, float(self.p['sc_gate']))
            if w['top_z'] - bzw > max(float(self.g.get('height', 0.)), 0.03) + 0.03 or w['n'] < 0.25 * self.wa_nmax[1]:
                rec['wrist_rejected'] = True; return
        if d <= gate:
            self.wa_nmax = (self.cur_hyp, max(self.wa_nmax[1], int(w['n'])))
            if getattr(self, 'sc_ext', None) is None or self.sc_ext[0] is not self.cur_hyp: self.sc_ext = (self.cur_hyp, [])
            if tcp[2] - float(self.g.get('tcp_z', 0.)) >= 0.06: self.sc_ext[1].append([float(w['ext'][0]), float(w['ext'][1])])
            if getattr(self, 'sc_wide', False):
                self.sc_wide = False; self.events.append(dict(step=step, sc_refix=rec['wrist']))
            if self.wrist_fix is None: self.events.append(dict(step=step, wrist_align=rec['wrist']))
            if self.p['shape_mode'] >= 1: self._flat_check(step, tgt=pred, top=float(w['top_z'] - bzw), tcp=tcp, bz=bz)
            self.wrist_fix = (step, np.asarray(w['xy'], float).copy()); self.wa_fix_view = view
            if self.p['eq_guard'] > 0 and self.p['band_tall_h'] > 0 and self.pk in ('p_track', 'p_intercept') and not (self.g or {}).get('flat'):
                if getattr(self, 'eq_hyp', None) is not self.cur_hyp: self.eq_hyp = self.cur_hyp; self.eq_heights = []
                self.eq_heights.append(float(w['top_z'] - bzw)); hw = float(np.median(self.eq_heights[-5:])); g = self.g
                if (len(self.eq_heights) >= 2 and float(g.get('height', 1.)) < self.p['band_tall_h'] and hw >= self.p['band_tall_h']
                        and hw >= float(g.get('height', 0.)) + 0.02):
                    z_new = min(bz + float(self.p['band_lo']) * hw, bz + hw - 0.03)
                    if z_new > float(g['tcp_z']) + 0.003 and tcp[2] > z_new + 0.02:
                        self.events.append(dict(step=step, eq_tall=[round(float(g['tcp_z']) - bz, 3), round(z_new - bz, 3), round(hw, 3), round(float(g.get('height', 0.)), 3)]))
                        g['tcp_z'] = float(z_new); g['top_z'] = bz + hw; g['height'] = hw
            if self.wa_band > 0 and self.pk in ('p_track', 'p_intercept'):
                self.wa_heights.append(float(w['top_z'] - bzw)); hw = float(np.median(self.wa_heights[-5:]))
                g = self.g
                if len(self.wa_heights) >= 2 and hw >= 0.06 and hw > float(g.get('height', 0.)) + 0.02:
                    z_new = min(bz + self.wa_band * hw, bz + hw - 0.03)
                    if z_new > float(g['tcp_z']) + 0.003:
                        self.events.append(dict(step=step, wa_band=[round(float(g['tcp_z']) - bz, 3), round(z_new - bz, 3), round(hw, 3)]))
                        g['tcp_z'] = float(z_new); g['top_z'] = bz + hw; g['height'] = hw

    def _flat_check(self, step, tgt, top, tcp, bz):
        """shape_mode: the head (model depth) sees some tall objects short (plush toy p10 3.2 cm), so a flat plan is only kept while
        the wrist camera agrees: once 2 wrist tops of this hypothesis have a median above flat_wrist_h and the pads are still >= 5 cm
        above the flat pinch, re-plan with the band planner (no flat mode for this hypothesis)."""
        if self.flat_hyp[0] is not self.cur_hyp: self.flat_hyp = (self.cur_hyp, [], False)
        self.flat_hyp[1].append(top)
        g = self.g or {}
        if not g.get('flat') or self.flat_hyp[2] or len(self.flat_hyp[1]) < 2: return
        hw = float(np.median(self.flat_hyp[1][-5:]))
        if hw <= self.p['flat_wrist_h'] or tcp[2] < float(g['tcp_z']) + 0.05: return
        p = dict(self.p, pad_margin=self.p['pad_margin'] + self.p['visual_margin'])
        self.flat_hyp = (self.cur_hyp, self.flat_hyp[1], True)
        g2 = self.plan_target_grasp(tgt, p)
        self.events.append(dict(step=step, flat_revert=round(hw, 3), ok=bool(g2.get('ok')), reason=g2.get('reason', '')[:120]))
        if not g2.get('ok'): return
        self.g = g2; self.q_p = S.grasp_quaternion(g2['psi'], g2['theta'], 0.)
        from .rigid import rotation
        off = rotation(self.q_p) @ S.TCP_OFFSET
        self.hover_tcp = np.array([self.p['pick_wrist_x'] + off[0], float(g2['centre'][1]), S.BELT_Z + self.p['hover']])

    def _api_check(self, hyp, rgb, step):
        import os
        from pg_api import configure
        from .api_ident import ask_same, cand_view, ref_view
        run = os.environ.get('PG_CONVEYOR_RUN_DIR', '/tmp'); self.api_calls += 1
        if self.api_calls == 1: configure(run, f"{os.path.basename(run)}_e{getattr(self, 'episode_tag', id(self))}", timeout_s=self.api_timeout or None)
        if self.api_ref is None: self.api_ref = ref_view(rgb, OP.board_object_box(rgb, self.board))
        o = hyp['obj']
        ans = ask_same(self.api_ref, cand_view(rgb, o['mask'], o['bbox']), 100 * o['height'],
                       f"{run}/api_tiles/{getattr(self, 'episode_tag', id(self))}_{step:03d}.png")
        v = None if ans is None else ans['same']
        self.events.append(dict(step=step, api_ident=v, at=[round(hyp['bx'] + self.v * step, 3), round(hyp['y'], 3)],
                                score=round(self._hyp_score(hyp), 3), reason=(ans or {}).get('reason', '')[:160]))
        return v

    def picker(self, step, state, snap):
        from .obsd_hv import hv_picker
        r = hv_picker(self, step, state) if self.hv else None
        return r if r is not None else super().picker(step, state, snap)
    
    def proposal(self, obs, step):
        snap = self.observe(obs, step)
        if snap['objects']['basket'] is None:
            return dict(skill='hold', arm='left', phase='observe', steps=4)
        return super().proposal(obs, step, None, snap)
