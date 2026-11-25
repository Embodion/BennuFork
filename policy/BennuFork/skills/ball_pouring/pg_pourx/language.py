"""pour_by_language controller (obsd)."""
import numpy as np
from . import obsd_perception as P
from .sequence import PourJob
from .motion import hold, combine

LANG_DEFAULTS = dict(unit='fast', prefetch_putdown=1, fast_own_side=1,
                     pour_true_tilt=118, pour_true_tilt_hi=128, pour_tilt_cap=140, max_wrist_tilt=140, pour_true_tilt_max=4, finish_decisions=4, tilt_stall=1, park_high=0.17, park_wait=8, fast_raise=1)


class LanguagePour:
    def __init__(self, cfg):
        self.cfg = {**LANG_DEFAULTS, **{k: v for k, v in cfg.items()}}; self.plan = None; self.jobs = []; self.i = 0; self.info = {}; self.events = []

    def context(self):
        return dict(task='pour_by_language', plan=self.info, i=self.i, events=self.events[-8:],
                    job=self.jobs[self.i].context() if self.jobs and self.i < len(self.jobs) else None)

    def _setup(self, obs, initial):
        pairs = P.parse_language(obs['instruction'])
        if len(pairs) != 3: raise ValueError(f'could not parse instruction: {obs["instruction"]!r}')
        if str(self.cfg.get('depth_source', 'sim')) == 'model':
            from .model_fixes import locate_language_model
            sc = locate_language_model(obs, min_score=float(self.cfg.get('sam_min_score', 0.35)), bowl_top=str(self.cfg.get('model_bowl_top', 'own')), bottle_neck=str(self.cfg.get('model_bottle_neck', 'own')))
            if any(b.get('neck_min') for b in sc['bottles']): self.events.append(dict(model_fix='bottle_neck_min', measured=[round(b['shape']['measured_neck'], 4) for b in sc['bottles'][:3]]))
            if any(b.get('rim_median') for b in sc['bowls']): self.events.append(dict(model_fix='bowl_rim_median', measured=[round(b['measured_top_z'], 4) for b in sc['bowls'][:3]]))
            if any(b.get('rim_from_siblings') for b in sc['bowls']): self.events.append(dict(model_fix='bowl_rim_from_siblings'))
        else:
            sc = P.locate_language(obs, min_score=float(self.cfg.get('sam_min_score', 0.35)))
        if len(sc['bottles']) < 3 or len(sc['bowls']) < 3: raise ValueError(f"found {len(sc['bottles'])} bottles / {len(sc['bowls'])} bowls")
        bm = P.assign(sc['bottles'], [a for a, _ in pairs]); wm = P.assign(sc['bowls'], [b for _, b in pairs])
        tz = sc['table_z']; jobs = []
        side = [('left' if bm[bc]['centre'][0] < -0.07 else 'right' if bm[bc]['centre'][0] > 0.07 else None) for bc, _ in pairs]
        for k in range(3):
            if side[k] is None:
                prev = side[k - 1] if k > 0 else None
                side[k] = ('right' if prev == 'left' else 'left') if prev else ('right' if (side[k + 1] if k + 1 < 3 else None) == 'left' else 'left')
        for k, (bc, wc) in enumerate(pairs):
            b = bm[bc]; w = wm[wc]; arm = side[k]
            ov = {kk[len(f'{arm}.'):]: vv for kk, vv in self.cfg.items() if kk.startswith(f'{arm}.')}
            jobs.append(PourJob(self.cfg, arm, b, w, tz, initial[arm], ov, label=f'{k}:{bc}->{wc}'))
        for j in jobs:
            j.unit.inner.park_wrist = None
            j.other_arm = 'right' if j.arm == 'left' else 'left'; j.other_home = np.asarray(initial[j.other_arm], float)
        self.jobs = jobs; self.initial = initial; self.away = {}
        self.info = dict(pairs=pairs, table_z=round(tz, 4), bottles={c: dict(xy=np.round(v['centre'], 3).tolist(), rgb=np.round(v['rgb']).tolist(), h=round(v['height'], 3),
                                                                       neck=round(v['shape']['neck'], 3)) for c, v in bm.items()},
                         bowls={c: dict(xy=np.round(v['centre'], 3).tolist(), rgb=np.round(v['rgb']).tolist(), top=round(v['top_z'], 3), r=round(v['radius'], 3)) for c, v in wm.items()},
                         arms=[j.arm for j in jobs])

    def proposal(self, obs, step, initial):
        if not self.jobs: self._setup(obs, initial)
        while self.i < len(self.jobs) and self.jobs[self.i].done: self.i += 1; self.events.append(dict(job_done=self.i, step=int(step)))
        if self.i >= len(self.jobs): return hold('left', 'done', 25)
        cur = self.jobs[self.i]
        for j in self.jobs[:self.i]:
            if j.arm == cur.arm and (j.holding or j.stage != 'finished'):
                if j.holding: j.put_down('none'); self.events.append(dict(put_down=j.label, step=int(step)))
                return combine({j.arm: j.proposal(obs, step), **self._other(obs, step, cur.arm)})
        if cur.unit.inner.pause_after_lift: cur.unit.inner.pause_after_lift = False
        return combine({cur.arm: cur.proposal(obs, step), **self._other(obs, step, cur.arm)})

    def _other(self, obs, step, busy):
        """The idle arm works ahead in parallel: set down a bottle it still holds, then pre-grasp the NEXT pour's bottle, lift it and
        wait (a paused next job only moves into the home box when the current job has parked, so the both-arms-home event for the
        current pour happens before any liquid of the next bottle moves)."""
        if not int(float(self.cfg.get('parallel', 1))): return {}
        arm = 'right' if busy == 'left' else 'left'
        for j in self.jobs[:self.i]:
            if j.arm == arm and j.stage not in ('finished',):
                return {arm: j.proposal(obs, step)}
            if j.arm == arm and j.holding and int(float(self.cfg.get('prefetch_putdown', 0))) and \
                    any(k.arm == arm and k.stage == 'pour' for k in self.jobs[self.i + 1:]):
                j.put_down('none'); self.events.append(dict(put_down_prefetch=j.label, step=int(step)))
                return {arm: j.proposal(obs, step)}
            if j.arm == arm and j.holding:
                if arm not in self.away:
                    from .sequence import away_pose
                    from .motion import Path as _P
                    self.away[arm] = _P(arm, [(away_pose(self.initial[arm]), 0.012, 0.03)], phase='carry', patience=4)
                r = self.away[arm].step(obs)
                return {arm: r if isinstance(r, dict) else hold(arm, 'hold', 5)}
        nxt = next((j for j in self.jobs[self.i + 1:] if j.arm == arm and j.stage == 'pour'), None)
        if nxt is None:
            from .sequence import away_pose
            from .motion import Path as _P
            if arm not in self.away: self.away[arm] = _P(arm, [(away_pose(self.initial[arm]), 0.012, 0.03)], phase='home', patience=4)
            r = self.away[arm].step(obs)
            return {arm: r if isinstance(r, dict) else hold(arm, 'hold', 5)}
        inner = nxt.unit.inner
        bx = float(np.asarray(nxt.unit.estimate['bottle']['position'])[0]) if inner.stage == 'select' else None
        if bx is not None and abs(bx) < float(self.cfg.get('centre_x', 0.07)) and not self.jobs[self.i].done:
            from .sequence import away_pose
            from .motion import Path as _P
            if arm not in self.away: self.away[arm] = _P(arm, [(away_pose(self.initial[arm]), 0.012, 0.03)], phase='home', patience=4)
            r = self.away[arm].step(obs)
            return {arm: r if isinstance(r, dict) else hold(arm, 'hold', 5)}
        if inner.stage in ('select', 'pregrasp', 'approach', 'close', 'lift'): inner.pause_after_lift = True
        if inner.stage in ('waitlift', 'topark') and self.jobs[self.i].done: inner.pause_after_lift = False
        return {arm: nxt.proposal(obs, step)}
