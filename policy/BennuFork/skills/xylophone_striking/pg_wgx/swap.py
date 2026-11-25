import math
import numpy as np
from pg_agent import robot as S
from . import motion as M, scene as SC
from .base import Base
from .common import hand, DOWN, X, Y, Z, side

TABLE = S.TABLE_Z
CARRY_Z = 0.075
PRESS_DEPTH = 0.009
GRIP_BELOW_TOP = 0.016


class SwapBlocks(Base):
    def plan(self, obs, step):
        self.save_view(obs, 'start')
        sc = self.find_scene(obs)
        if sc is None:
            self.script.push(self.fast_home()); return
        self.sc = sc
        a, b = sc['cubes']; e = sc['empty']
        self.log(step, cubes=[c['c'].round(3).tolist() for c in sc['cubes']], mats=[m.round(3).tolist() for m in sc['mats']],
                 empty=e.round(3).tolist(), button=sc['button']['c'].round(3).tolist(), button_top=round(sc['button']['top'], 4))
        ma, mb = sc['home'][0], sc['home'][1]
        moves = [(a, e, 'a->empty'), (b, ma, 'b->a'), (None, mb, 'a->b')]
        for i, (cube, dst, name) in enumerate(moves):
            self.script.push(self.set_stage(name))
            self.script.push(M.Call(lambda obs, i=i, dst=dst, name=name: self.move(obs, i, dst, name), name=name))
            self.script.push(self.set_stage(f'press{i + 1}'))
            self.script.push(M.Call(self.press, name=f'press{i + 1}'))
        self.script.push(self.set_stage('home'))
        self.script.push(self.fast_home())
        self.where = [a['c'].copy(), b['c'].copy()]
        self.which = [0, 1, 0]

    def find_scene(self, obs):
        found = SC.blobs(obs, zmin=0.012, zmax=0.08, min_px=40)
        cubes, buttons = [], []
        for o in found:
            h = o['top'] - TABLE; w = float(max(o['extent'][:2]))
            if 0.030 < h < 0.050 and 0.026 < w < 0.048: cubes.append(o)
            elif 0.020 < h < 0.045 and 0.044 <= w < 0.07: buttons.append(o)
        mats = self.find_mats(obs)
        self.log(self.step_now, n_cubes=len(cubes), n_buttons=len(buttons), n_mats=len(mats))
        if len(cubes) != 2 or not buttons or len(mats) != 3:
            self.log(self.step_now, abort='scene not recognised'); return None
        btn = min(buttons, key=lambda o: o['centroid'][1])
        cs = []
        for o in cubes:
            c = np.asarray(o['centroid'][:2], float); pts = o['points']
            yaw = self.square_yaw(pts)
            cs.append(dict(c=np.r_[c, float(o['top'])], yaw=yaw, top=float(o['top'])))
        home = []
        for cb in cs:
            d = [np.linalg.norm(m[:2] - cb['c'][:2]) for m in mats]; home.append(mats[int(np.argmin(d))])
        free = [m for m in mats if min(np.linalg.norm(m[:2] - cb['c'][:2]) for cb in cs) > 0.04]
        if len(free) != 1:
            self.log(self.step_now, abort=f'{len(free)} free mats'); return None
        return dict(cubes=cs, home=home, empty=free[0], mats=mats,
                    button=dict(c=np.asarray(btn['centroid'], float), top=float(btn['top'])))

    def find_mats(self, obs):
        """The three pale disks: low (2-12 mm above the table), unsaturated and bright, in the band in front of the robot.
        A cube standing on a mat hides its middle, so the centre comes from the visible rim (the plan-view box centre)."""
        P = SC.cloud(obs, 'cam_head'); rgb = np.asarray(obs['vision']['cam_head']['color'])
        h, s, v = SC.hsv_of(rgb); z = P[..., 2] - TABLE
        m = (z > 0.002) & (z < 0.012) & (s < 0.45) & (v > 0.55) & (P[..., 1] > -0.30) & (P[..., 1] < -0.08) & (np.abs(P[..., 0]) < 0.3)
        lab, n = SC.label(m); mats = []
        for i in range(1, n + 1):
            sel = lab == i
            if sel.sum() < 80: continue
            pts = P[sel]; lo, hi = np.percentile(pts[:, :2], 3, 0), np.percentile(pts[:, :2], 97, 0)
            if max(hi - lo) < 0.04: continue
            mats.append(np.r_[0.5 * (lo + hi), float(np.median(pts[:, 2]))])
        mats.sort(key=lambda m: m[0])
        return mats

    @staticmethod
    def square_yaw(pts):
        """Yaw (deg, 0-90) of a box's sides from its TOP-face points: the rotation minimising the plan-view box area."""
        top = pts[pts[:, 2] > np.percentile(pts[:, 2], 90) - 0.006][:, :2]
        if len(top) < 10: top = pts[:, :2]
        c = top - top.mean(0); best = None
        for d in np.arange(0., 90., 1.):
            t = math.radians(d); R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
            q = c @ R.T; ext = np.percentile(q, 97, 0) - np.percentile(q, 3, 0); area = float(ext[0] * ext[1])
            if best is None or area < best[0]: best = (area, d)
        return best[1]

    def refine_cube(self, obs, guess):
        """Re-measure the cube nearest `guess` from the head view (arms parked elsewhere); keep the guess when not seen."""
        best = None
        for o in SC.blobs(obs, zmin=0.012, zmax=0.08, min_px=30):
            h = o['top'] - TABLE; w = float(max(o['extent'][:2]))
            if not (0.028 < h < 0.050 and 0.024 < w < 0.050): continue
            d = float(np.linalg.norm(np.asarray(o['centroid'][:2]) - guess[:2]))
            if d < 0.05 and (best is None or d < best[0]): best = (d, o)
        if best is None: return None
        o = best[1]
        return dict(c=np.r_[np.asarray(o['centroid'][:2], float), float(o['top'])], yaw=self.square_yaw(o['points']), top=float(o['top']))

    def arm_for(self, p0, p1):
        """The arm whose shoulder is nearer the move on average (mats at x -0.115 / 0 / +0.115)."""
        mid = 0.5 * (np.asarray(p0[:2]) + np.asarray(p1[:2]))
        return 'left' if mid[0] < 0 else ('right' if mid[0] > 0 else ('left' if p0[0] < 0 else 'right'))

    def move(self, obs, i, dst, name):
        k = self.which[i]
        cube = self.refine_cube(obs, self.where[k]) or dict(c=self.where[k], yaw=0., top=float(self.where[k][2]))
        arm = self.arm_for(cube['c'], dst)
        yaw = cube['yaw']; cands = [yaw, yaw + 90.]
        n = min(cands, key=lambda d: abs(math.sin(math.radians(d))))
        cl = np.array([math.cos(math.radians(n)), math.sin(math.radians(n)), 0.])
        cl = np.array([-cl[1], cl[0], 0.]) if abs(cl[0]) > abs(cl[1]) else cl
        q = hand(DOWN, cl)
        top = cube['top']; g = np.r_[cube['c'][:2], top - GRIP_BELOW_TOP]
        drop = np.r_[dst[:2], dst[2] + (top - TABLE) - GRIP_BELOW_TOP + 0.004]
        carry = TABLE + CARRY_Z + (top - TABLE) - GRIP_BELOW_TOP
        self.log(self.step_now, move=name, arm=arm, cube=cube['c'].round(3).tolist(), dst=np.asarray(dst).round(3).tolist(),
                 yaw=round(yaw, 1))
        other = 'right' if arm == 'left' else 'left'
        ops = [self.go(arm, np.r_[g[:2], carry + 0.02], q, grip=1., rot=6., name=f'{name} pre', patience=6),
               self.go(arm, g, q, grip=1., step=0.005, tol=0.003, name=f'{name} descend', patience=3),
               M.Grip(arm, 0., steps=10, phase='grasp'),
               M.Hold(1),
               self.go(arm, np.r_[g[:2], carry], q, grip=0., step=0.006, name=f'{name} lift', patience=4),
               self.go(arm, np.r_[drop[:2], carry], q, grip=0., step=0.008, name=f'{name} carry', patience=6),
               self.go(arm, drop, q, grip=0., step=0.004, tol=0.003, name=f'{name} lower', patience=3),
               M.Grip(arm, 0.7, steps=8, phase='release'),
               M.Hold(1),
               self.go(arm, np.r_[drop[:2], carry + 0.03], q, grip=0.7, step=0.008, name=f'{name} retreat', patience=4),
               M.Call(lambda obs, k=k, dst=dst: self._placed(k, dst), name='placed')]
        return ops

    def _placed(self, k, dst):
        self.where[k] = np.r_[np.asarray(dst)[:2], self.where[k][2]]; return None

    def press(self, obs):
        b = self.sc['button']; c = b['c']; top = b['top']
        arm = min(('left', 'right'), key=lambda a: float(np.linalg.norm(self.tcp(obs, a)[:2] - c[:2])))
        q = hand(DOWN, X)
        above = np.r_[c[:2], top + 0.05]; down = np.r_[c[:2], top - PRESS_DEPTH]
        self.log(self.step_now, press_arm=arm, at=c.round(3).tolist(), top=round(top, 4))
        return [self.go(arm, above, q, grip=0., rot=6., name='press over', patience=6),
                self.go(arm, down, q, grip=0., step=0.004, tol=0.002, name='press down', patience=3),
                M.Hold(2, phase='push'),
                self.go(arm, above, q, grip=0., step=0.010, name='press up', patience=4)]
