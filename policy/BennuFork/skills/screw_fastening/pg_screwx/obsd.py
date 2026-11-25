import numpy as np
from . import motion as M
from . import scene as SC
from .screws import ScrewBase, AHold


class FastenScrews(ScrewBase):
    @property
    def rgb(self):
        """depth_source=model (official env_cfg arx_x5, rd_depth estimate): coarse scene from head RGB + model depth, fine nut / bolt xy from straight-down wrist RGB looks (rgbfine)."""
        return str(self.cfg.get('depth_source', 'sim')) == 'model'

    def locate(self, obs):
        if self.rgb:
            from . import rgbfine as RF
            m = getattr(self, 'scan_scene', None)
            head = RF.measure_coarse(obs)
            if m is None: m = head
            elif len(m['nuts']) < len(head['nuts']):
                add = [k for k, hn in enumerate(head['nuts'])
                       if all(RF.paint_dist(hn['rgb'], sn['rgb']) > 0.3 for sn in m['nuts'])][:len(head['nuts']) - len(m['nuts'])]
                self.log(self.step_now, scan_fallback=dict(scan=len(m['nuts']), head=len(head['nuts']), added=add))
                m = dict(m, nuts=m['nuts'] + [head['nuts'][k] for k in add], bolts=m['bolts'] + [head['bolts'][k] for k in add])
                m['n_nuts'] = m['n_bolts'] = len(m['nuts'])
        else: m = SC.measure(obs)
        self.log(self.step_now, measured=dict(n_blobs=m['n_blobs'], n_nuts=m['n_nuts'], n_bolts=m['n_bolts'],
                                             costs=[round(n['cost'], 3) for n in m['nuts']]))
        nuts = [dict(xy=n['xy'], top=n['top'], phase=n['phase'], h=n['top'] - SC.TABLE_Z, rgb=n['rgb'].tolist()) for n in m['nuts']]
        bolts = [dict(xy=b['xy'], top=b['top'], rgb=b['rgb'].tolist(), n=b['n']) for b in m['bolts']]
        return dict(nuts=nuts, bolts=bolts)

    def refine_bolts(self, obs):
        try: bl = [b for b in SC.blobs(obs) if b['height'] >= SC.TALL]
        except Exception: return
        for i, bo in enumerate(self.scene['bolts']):
            if i in getattr(self, 'est', {}): continue
            near = [b for b in bl if np.linalg.norm(b['xy'] - bo['xy']) < 0.025 and abs(b['top'] - bo['top']) < 0.004]
            if not near: continue
            b = max(near, key=lambda b: len(b['pts_top']))
            if len(b['pts_top']) > bo.get('n', 0) + 5:
                self.log(self.step_now, bolt_refined=i, n=len(b['pts_top']), was=bo.get('n', 0),
                         moved_mm=round(float(np.linalg.norm(b['xy'] - bo['xy'])) * 1000, 1))
                bo['xy'] = b['xy']; bo['top'] = b['top']; bo['n'] = len(b['pts_top'])

    def proposal(self, obs, step, initial=None):
        if self.rgb and self.p('dual') and not getattr(self, 'scanned', False):
            if initial and self.initial is None: self.initial = {k: np.asarray(v, float) for k, v in initial.items()}
            self.step_now = step
            if not hasattr(self, 'scan'):
                self.scan = M.Script(self.log); self.scan.push(*self.scan_ops())
            p = self.scan.step(obs, step)
            if p is not None: return p
            self.scanned = True
        if not self.rgb and getattr(self, 'scene', None) is not None and step - getattr(self, '_last_refine', -99) >= 6:
            self._last_refine = step; self.refine_bolts(obs)
        return super().proposal(obs, step, initial)

    def nut_now(self, obs, i):
        est = getattr(self, 'est', {}).get(i)
        if est is not None and est.get('on_bolt'): return est
        last = self.scene['nuts'][i]
        want = np.asarray(self.spot[i], float) if i in getattr(self, 'spot', {}) else np.asarray(last['xy'], float)
        cands = [b for b in SC.blobs(obs) if 0.010 < b['height'] < SC.TALL]
        guess = dict(last, xy=want)
        if not cands: return guess
        c = min(cands, key=lambda b: float(np.linalg.norm(b['xy'] - want)) + 0.05 * SC.color_dist(b['rgb'], last['rgb']))
        if float(np.linalg.norm(c['xy'] - want)) > 0.05: return guess
        ph, _ = SC.hex_phase(c['pts_top'], c['xy'])
        return dict(xy=c['xy'], top=c['top'], phase=ph if ph is not None else last['phase'], h=c['top'] - SC.TABLE_Z, rgb=last['rgb'])

    def nut_lost(self, obs, arm, i):
        """The grip closed on nothing: open, look again (head camera) and pick again, at most `repick` times per nut."""
        self.tries = getattr(self, 'tries', {}); self.tries[i] = self.tries.get(i, 0) + 1
        if i is None or self.tries[i] > self.p('repick'): return None
        nut = self.nut_now(obs, i)
        self.log(self.step_now, repick=i, attempt=self.tries[i], nut=np.round(nut['xy'], 4))
        return [M.Grip(arm, 1., steps=8, phase='release'), AHold(arm, 1)] + self.pick(arm, nut, i)

    def recover(self, obs, arm, i):
        """Nut i fell off its bolt: lift the hand out of the head camera's way, find the nut on the table near the bolt
        (raised blob of nut height, colour-matched), pick, seat and screw again; at most `repick` times per nut."""
        self.tries = getattr(self, 'tries', {}); self.tries[i] = self.tries.get(i, 0) + 1
        if self.tries[i] > self.p('repick') or self.step_now > self.p('home_by') - 500: return None
        getattr(self, 'est', {}).pop(i, None)
        bolt = self.scene['bolts'][i]; last = self.scene['nuts'][i]
        pose = self.pose(obs, arm); tcp = self.tcp(obs, arm)
        out = np.r_[tcp[0] + (-0.08 if arm == 'left' else 0.08), tcp[1] - 0.08, tcp[2] + 0.10]

        def find(o):
            cands = [b for b in SC.blobs(o) if 0.010 < b['height'] < SC.TALL]
            near = [b for b in cands if SC.color_dist(b['rgb'], last['rgb']) < 0.25]
            if not near:
                self.log(self.step_now, recover=i, found=False, n_cands=len(cands)); return None
            c = min(near, key=lambda b: SC.color_dist(b['rgb'], last['rgb']) + 0.5 * float(np.linalg.norm(b['xy'] - bolt['xy'])))
            if (float(c['xy'][0]) < 0) != (arm == 'left') and abs(float(c['xy'][0])) > 0.05:
                self.log(self.step_now, recover=i, found='other side', nut=np.round(c['xy'], 4)); return None
            ph, _ = SC.hex_phase(c['pts_top'], c['xy'])
            nut = dict(xy=c['xy'], top=c['top'], phase=ph if ph is not None else 0., h=c['top'] - SC.TABLE_Z, rgb=last['rgb'])
            self.log(self.step_now, recover=i, attempt=self.tries[i], nut=np.round(c['xy'], 4), cost=round(SC.color_dist(c['rgb'], last['rgb']), 3))
            return self.pick(arm, nut, i) + [M.Call(lambda o2: self.onto_bolt(arm, i), name='onto'), M.Call(self.strokes(arm, i, 0), name='screw')]
        return [self.go(arm, out, pose[3:], grip=1., name='recover-clear', patience=3, phase='retreat'), AHold(arm, 2),
                M.Call(find, name='recover-find')]

    def refine_nut(self, obs, arm, nut, i):
        """Wrist-camera depth from the pre-pick pose: the raised nut-height blob nearest the expected xy (within 2.5 cm)."""
        if not self.p('wrist_look') or self.rgb: return None
        cam = f'cam_{arm}_wrist'
        try: bl = [b for b in SC.blobs(obs, cam, min_px=40) if 0.010 < b['height'] < SC.TALL]
        except Exception: return None
        xy = np.asarray(nut['xy'], float)
        def full(b):
            e = b['pts_top'][:, :2].max(0) - b['pts_top'][:, :2].min(0); return bool(e.min() > 0.030 and e.max() < 0.046)
        near = [b for b in bl if np.linalg.norm(b['xy'] - xy) < 0.025 and full(b)]
        if not near:
            self.log(self.step_now, wrist_look=i, found=False, n=len(bl)); return None
        b = min(near, key=lambda b: float(np.linalg.norm(b['xy'] - xy)))
        ph, st = SC.hex_phase(b['pts_top'], b['xy'])
        self.log(self.step_now, wrist_look=i, moved_mm=np.round((b['xy'] - xy) * 1000, 1), n=len(b['pts_top']),
                 top=round(b['top'], 4), phase=None if ph is None else round(ph, 1), strength=round(st, 2))
        out = dict(nut, xy=b['xy'], top=b['top'])
        if ph is not None and st > 0.15: out['phase'] = ph
        return out

    def look_ops(self, arm, key, guess_xy, guess_z, ref_rgb, done, tries=0, kind='nut', cam_h=0.16):
        """Wrist camera straight down 13 cm above the guess, colour silhouette -> xy; re-centre and look again while the
        object is > 25 px off the image centre (max 3 looks). done(obs, result_or_None) -> ops."""
        import math
        from . import rgbfine as RF
        from .common import level_view_hand
        y = math.radians(self.ref_yaw(arm, guess_xy[0])); q = level_view_hand([math.cos(y), math.sin(y), 0.])
        pose = RF.look_wrist_pose(arm, q, np.asarray(guess_xy, float), float(guess_z) + cam_h)

        def measure(o):
            self.save_view(o, f'look_{key}_{tries}')
            avoid = [b['xy'] for b in self.scene['bolts']] if kind == 'nut' else ()
            r = RF.look_measure(o, arm, ref_rgb, np.r_[guess_xy, guess_z], kind, avoid, max_px=170. * 0.13 / cam_h * (2. if cam_h > 0.2 else 1.))
            self.log(self.step_now, look=key, arm=arm, tries=tries, found=r is not None,
                     **({} if r is None else dict(xy=np.round(r['xy'], 4), moved_mm=np.round((r['xy'] - np.asarray(guess_xy)) * 1000, 1),
                                                  z=round(r['z'], 4), ztop=None if r['ztop'] is None else round(r['ztop'], 4),
                                                  off_px=round(r['off_px'], 1), n=r['n'], clipped=r['clipped'],
                                                  phase=None if r['phase'] is None else round(r['phase'], 1))))
            if r is None and tries == 0:
                return self.look_ops(arm, key, guess_xy, guess_z, ref_rgb, done, 1, kind, cam_h=0.22)
            if r is not None and (r['off_px'] > 25 or r['clipped']) and tries < 2:
                return self.look_ops(arm, key, r['xy'], r['z'], ref_rgb, done, tries + 1, kind)
            return done(o, r)
        def rise(o):
            tcp = self.tcp(o, arm)
            if tcp[2] >= SC.TABLE_Z + 0.12: return None
            return [M.Move({arm: M.wrist(np.r_[tcp[:2], SC.TABLE_Z + 0.12], self.pose(o, arm)[3:])}, step=0.012, rot_step=6., tol=0.008,
                           ang=6., patience=3, phase='raise', name=f'rise-{key}')]
        return [M.Call(rise, name=f'rise-{key}'),
                M.Move({arm: pose}, step=0.012, rot_step=6., tol=0.006, ang=4., patience=4, phase='approach', name=f'look-{key}'),
                AHold(arm, 2), M.Call(measure, name=f'measure-{key}')]

    def pick(self, arm, nut, i=None):
        if not self.rgb: return super().pick(arm, nut, i)
        ref = (self.scene['nuts'][i]['rgb'] if i is not None else nut.get('rgb'))

        def done(o, r):
            n2 = dict(nut)
            if r is not None:
                n2['xy'] = r['xy']
                if r['ztop'] is not None and SC.TABLE_Z + 0.008 < r['ztop'] < SC.TABLE_Z + 0.035:
                    n2['top'] = r['ztop']; n2['h'] = r['ztop'] - SC.TABLE_Z
                if r['phase'] is not None: n2['phase'] = r['phase']
            return ScrewBase.pick(self, arm, n2, i)
        return self.look_ops(arm, f'nut{i}', np.asarray(nut['xy'], float), float(nut['top']), ref, done)

    def plan(self, obs, step):
        super().plan(obs, step)
        if not self.rgb or not hasattr(self, 'scripts'): return
        from .common import side
        for arm in ('left', 'right'):
            ops = []
            for i, b in enumerate(self.scene['bolts']):
                if side(b['xy'][0]) != arm: continue

                def done(o, r, i=i):
                    bo = self.scene['bolts'][i]
                    if r is not None and not r['clipped']:
                        bo['xy'] = r['xy']; bo['n'] = 10 ** 9
                        if r['ztop'] is not None and r['ztop'] > SC.TABLE_Z + 0.03: bo['top'] = r['ztop']
                    return None
                ops += self.look_ops(arm, f'bolt{i}', np.asarray(b['xy'], float), float(b['top']), b['rgb'], done, kind='bolt')
            self.scripts[arm].ops[0:0] = ops

    def scan_ops(self):
        import math
        from . import rgbfine as RF
        from .common import level_view_hand
        poses = []
        for turn in (0., 60.):
            targets = {}
            for arm, x in (('left', -0.25), ('right', 0.25)):
                y = math.radians(self.ref_yaw(arm, x) + (turn if arm == 'left' else -turn))
                q = level_view_hand([math.cos(y), math.sin(y), 0.])
                targets[arm] = RF.look_wrist_pose(arm, q, np.r_[x, -0.15], SC.TABLE_Z + 0.30)
            poses.append(targets)
        self._scan_objs = []

        def grab(o, k):
            self.save_view(o, f'scan{k}')
            for arm in ('left', 'right'):
                try: self._scan_objs += RF.scan_objects(o, arm)
                except Exception as exc: self.log(self.step_now, scan_error=f'{type(exc).__name__}: {exc}')
            return None

        def build(o):
            objs = RF.merge_scans(self._scan_objs); self.scan_scene = RF.pair_scan(objs)
            self.log(self.step_now, scan=[dict(kind=x['kind'], xy=np.round(x['xy'], 4).tolist(), ztop=round(float(x['ztop']), 4),
                                               hole=float(x['hole']), rgb=np.round(x['rgb']).tolist(), clipped=bool(x['clipped']),
                                               cam=x['cam']) for x in objs])
            return None
        ops = []
        for k, targets in enumerate(poses):
            ops += [M.Move(targets, step=0.012, rot_step=6., tol=0.008, ang=4., patience=4, phase='approach', name=f'scan{k}'),
                    M.Hold(2), M.Call(lambda o, k=k: grab(o, k), name=f'scan-grab{k}')]
        return ops + [M.Call(build, name='scan-build')]
