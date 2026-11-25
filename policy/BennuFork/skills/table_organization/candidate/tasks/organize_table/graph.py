"""organize_table, branch r0B_lean: minimal act-observe-retry graph."""
from __future__ import annotations

import time

import numpy as np

from agraph.contract import (DONE, FAIL, PASS, UNKNOWN, BudgetExhausted, EvidenceUnavailable, Graph, Node,
                             NodeResult)
from agraph.vendor.perception_geometry import backproject
from agraph.vendor.robot_io import IKFailure

TASK_ID = 'organize_table'
Z = np.array([0., 0., 1.])

SURVEY_QUERY = (
    'each of the following, using EXACTLY these label strings: '
    '"keyboard" (computer keyboard lying on the table); '
    '"mouse" (computer mouse); '
    '"alarm clock"; '
    '"figurine" (small toy figure / ornament / plant figurine; for it also give attributes.kind = exactly one of '
    '"cactus in pot", "iron man", "hulk", "other"); '
    '"drawer" (white drawer cabinet standing on the table); '
    '"mouse pad" (dark rectangular mat lying flat on the table); '
    '"keyboard frame" (thin flat rectangular outline marked on the table in front of the monitor, where the '
    'keyboard belongs); '
    '"stand" (very small square cushion / pad lying on the table, where the figurine belongs; it is NOT the '
    'mouse pad). Do not return the monitor or the robot.')

ROLE_QUERY = {
    'mouse': 'the computer mouse',
    'alarm': 'the alarm clock',
    'figurine': 'the figurine (small toy figure / ornament)',
    'keyboard': 'the computer keyboard',
    'stand': ('the stand: a very small grey square cushion / pad lying flat on the table where a figurine belongs '
              '(NOT the large dark mouse pad)'),
    'drawer': 'the white drawer cabinet standing on the table',
    'mousepad': 'the dark rectangular mouse pad lying flat on the table',
    'frame': 'the thin flat rectangular keyboard frame outline marked on the table in front of the monitor',
}


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def frame(approach, closing):
    a = unit(approach)
    c = np.asarray(closing, float)
    c = unit(c - a * float(np.dot(c, a)))
    return np.column_stack((a, c, np.cross(a, c)))


def pose(R, xyz):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(xyz, float)
    return T


def role_of(label):
    s = str(label).lower()
    if 'frame' in s or 'outline' in s or 'tray' in s:
        return 'frame'
    if 'keyboard' in s:
        return 'keyboard'
    if 'pad' in s or 'mat' in s:
        return 'mousepad'
    if 'mouse' in s:
        return 'mouse'
    if 'alarm' in s or 'clock' in s:
        return 'alarm'
    if 'figur' in s or 'toy' in s or 'cactus' in s or 'ornament' in s:
        return 'figurine'
    if 'stand' in s or 'cushion' in s:
        return 'stand'
    if 'drawer' in s or 'cabinet' in s:
        return 'drawer'
    return None


def top_rect(obs, band=.015, zmax=None):
    """xy bounds/centre and top height of the object's upper surface points (observed cloud). ``zmax`` drops
    points above it first (flat fixtures: stray high points, e.g. a gripper edge in the mask, would otherwise
    become the 'top' band and shrink the rectangle to a sliver)."""
    cloud = np.asarray(obs.cloud, float)
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    if zmax is not None and int(np.sum(cloud[:, 2] <= zmax)) >= 30:
        cloud = cloud[cloud[:, 2] <= zmax]
    top = float(np.quantile(cloud[:, 2], .97))
    pts = cloud[cloud[:, 2] >= top - band]
    if len(pts) < 10:
        pts = cloud
    lo, hi = np.quantile(pts[:, :2], .03, axis=0), np.quantile(pts[:, :2], .97, axis=0)
    return dict(lo=lo.tolist(), hi=hi.tolist(), center=((lo + hi) / 2).tolist(), top_z=top)


def summary(obs):
    g = obs.geometry
    return dict(label=obs.label, center=[round(float(v), 4) for v in g['center']],
                extent=[round(float(v), 4) for v in g['extent']], top_z=round(float(g['top_z']), 4),
                long_axis=[round(float(v), 3) for v in g['long_axis']], frame=obs.frame)


class Lean:
    def __init__(self, ctx):
        self.ctx, self.sk, self.io, self.p = ctx, ctx.skills, ctx.skills.io, ctx.params
        self.log = ctx.log
        self.table_z = float(self.p.get('table_z_default', .765))
        self.tol = (float(self.p.get('pos_tol', .006)), float(self.p.get('rot_tol', .06)))
        self.scene = {}
        self.dq_max = .10
        self.picked = set()
        self.bad_fig_z = []

    def guard(self):
        if self.io.stopped or self.io.action_count >= self.io.action_limit:
            raise BudgetExhausted()

    def remaining(self):
        return int(self.io.action_limit) - int(self.io.action_count)

    def limits(self):
        """Physical X5 joint limits (robot description; the URDF/cuRobo use +-10 rad, and solutions outside the
        physical range are not followed by the simulated arm: it stalls). None -> only the +-10 rad wrap."""
        lim = self.p.get('joint_limits_deg')
        if not lim:
            return None
        lo = np.radians([float(v[0]) for v in lim]) + 1e-3
        hi = np.radians([float(v[1]) for v in lim]) - 1e-3
        return lo, hi

    def wrap(self, q, ref):
        """Revolute joints are 2*pi periodic: express q as the equivalent nearest ``ref`` (FK unchanged), inside the
        physical joint range when configured (None if some joint has no in-range equivalent), else inside +-10 rad."""
        q, ref = np.asarray(q, float).copy(), np.asarray(ref, float)
        phys = self.limits()
        if phys is not None and len(phys[0]) == len(q):
            lo, hi = phys
            for i in range(len(q)):
                best = None
                for m in (-2, -1, 0, 1, 2):
                    v = q[i] + 2 * np.pi * m
                    if lo[i] <= v <= hi[i] and (best is None or abs(v - ref[i]) < abs(best - ref[i])):
                        best = v
                if best is None:
                    return None
                q[i] = best
            return q
        lim = np.array(self.p.get('joint_wrap_limits', [10., 10., 10., 10., 10., 3.14]), float)
        for i in range(min(len(q), len(ref), len(lim))):
            w = ref[i] + (q[i] - ref[i] + np.pi) % (2 * np.pi) - np.pi
            if abs(w) <= lim[i]:
                q[i] = w
        return q

    def solve(self, arm, T, ref=None, retries=0):
        ref = self.io.joints(arm) if ref is None else ref
        fails = 0
        for _ in range(int(self.p.get('ik_limit_tries', 3)) + int(retries)):
            try:
                q = np.asarray(self.io.solve(arm, T)['joint_value'], float)
            except IKFailure:
                fails += 1
                if fails > int(retries):
                    return None
                continue
            q = self.wrap(q, ref)
            if q is not None:
                return q
            self.n_out_of_limits = getattr(self, 'n_out_of_limits', 0) + 1
        return None

    def solve_near(self, arm, T):
        cur = np.asarray(self.io.joints(arm), float)
        A = self.io.tcp(arm)
        cosang = (np.trace(A[:3, :3] @ T[:3, :3].T) - 1) / 2
        rot = float(np.arccos(np.clip(cosang, -1, 1)))
        dist = float(np.linalg.norm(A[:3, 3] - T[:3, 3]))
        limit = float(self.p.get('joint_jump_rad', 1.5)) + 1.5 * rot + 10. * max(dist - .06, 0.)
        if getattr(self, 'gentle', False):
            q = self.solve_local(arm, T)
            if q is not None:
                return q
            limit = min(limit, float(self.p.get('gentle_jump_rad', .4)))
        best = None
        for _ in range(int(self.p.get('ik_retries', 4))):
            q = self.solve(arm, T)
            if q is None:
                continue
            jump = float(np.max(np.abs(q - cur)))
            if best is None or jump < best[0]:
                best = (jump, q)
            if jump <= limit:
                break
        if best is None:
            return None
        if best[0] > limit:
            self.log('lean_ik_jump_rejected', arm=arm, jump=round(best[0], 3), limit=round(limit, 3),
                     target=T[:3, 3].round(4).tolist())
            return None
        return best[1]

    def solve_local(self, arm, T, iters=12, q0=None):
        """Damped least-squares IK from the current joints (or ``q0``; numerical Jacobian of the TCP FK): stays on
        that branch; None when it does not converge within 3 mm / 0.04 rad or leaves the physical joint range."""
        try:
            q = np.asarray(self.io.joints(arm) if q0 is None else q0, float).copy()
            n = len(q)

            def perr(qq):
                A = self.io.tcp(arm, q=qq)
                Rr = T[:3, :3] @ A[:3, :3].T
                ang = float(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
                w = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
                w = w * (ang / (2 * np.sin(ang))) if ang > 1e-6 else .5 * w
                return np.r_[T[:3, 3] - A[:3, 3], w]
            lim = self.limits()
            for _ in range(iters):
                e = perr(q)
                if float(np.linalg.norm(e[:3])) < .003 and float(np.linalg.norm(e[3:])) < .04:
                    break
                J = np.zeros((6, n))
                for i in range(n):
                    dq = np.zeros(n)
                    dq[i] = 1e-4
                    J[:, i] = (e - perr(q + dq)) / 1e-4
                lam = .02
                q = q + J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
                if lim is not None and len(lim[0]) == n:
                    q = np.clip(q, lim[0], lim[1])
            e = perr(q)
            if float(np.linalg.norm(e[:3])) < .003 and float(np.linalg.norm(e[3:])) < .04:
                return q
        except Exception as exc:
            self.log('lean_solve_local_error', error=str(exc)[:160])
        return None

    def err(self, arm, T):
        """Position error plus 5 cm per rad of rotation error (progress measure for wrist-only motion)."""
        A = self.io.tcp(arm)
        cosang = (np.trace(A[:3, :3] @ T[:3, :3].T) - 1) / 2
        return float(np.linalg.norm(A[:3, 3] - T[:3, 3])) + .05 * float(np.arccos(np.clip(cosang, -1, 1)))

    def reached(self, arm, T, tol=None):
        tol = tol or self.tol
        A = self.io.tcp(arm)
        p = float(np.linalg.norm(A[:3, 3] - T[:3, 3]))
        cosang = (np.trace(A[:3, :3] @ T[:3, :3].T) - 1) / 2
        r = float(np.arccos(np.clip(cosang, -1, 1)))
        return p <= tol[0] and r <= tol[1]

    def lockstep(self, targets, grips, max_actions=40, tol=None):
        """Servo several arms to their TCP targets at once (one native action moves all of them)."""
        used = 0
        for arm, T in targets.items():
            if not self.reached(arm, T, tol) and self.solve(arm, T) is None and not (
                    getattr(self, 'gentle', False) and self.solve_local(arm, T, iters=15) is not None):
                raise IKFailure(dict(reason='kinematic_ik_failed', arm=arm, requested=T[:3, 3].round(4).tolist()))
        best = {a: np.inf for a in targets}
        stale = 0
        for _ in range(max_actions):
            pending = [a for a, T in targets.items() if not self.reached(a, T, tol)]
            if not pending:
                return used
            dist = {a: self.err(a, targets[a]) for a in pending}
            improved = any(dist[a] < best[a] - .001 for a in pending)
            for a in pending:
                best[a] = min(best[a], dist[a])
            stale = 0 if improved else stale + 1
            if stale >= int(self.p.get('stall_actions', 5)):
                self.log('lean_servo_stall', arms=pending, dist={a: round(dist[a], 4) for a in pending})
                return used
            self.guard()
            for a in pending:
                goal = self.solve_near(a, targets[a])
                if goal is None:
                    raise IKFailure(dict(reason='kinematic_ik_failed_midway', arm=a))
                cur = np.asarray(self.io.joints(a), float)
                d = goal - cur
                d *= min(1., self.dq_max / max(float(np.max(np.abs(d))), 1e-12))
                self.io.q[a] = cur + d
                self.io.g[a] = self._f21g(a, grips[a])
            self.io.step()
            used += 1
        return used

    def path(self, legs, grips, step=.04, final_tol=None, abort_stuck=None):
        """legs: {arm: [T, ...]}; Cartesian pieces of <= step metres, arms advanced in lockstep."""
        pieces = {}
        for arm, Ts in legs.items():
            prev, rows = self.io.tcp(arm)[:3, 3], []
            for T in Ts:
                n = max(1, int(np.ceil(np.linalg.norm(T[:3, 3] - prev) / step)))
                for k in range(1, n + 1):
                    W = T.copy()
                    W[:3, 3] = prev + (T[:3, 3] - prev) * k / n
                    rows.append(W)
                prev = T[:3, 3]
            pieces[arm] = rows
        n = max(len(r) for r in pieces.values())
        used = 0
        for k in range(n):
            tg = {a: rows[min(k, len(rows) - 1)] for a, rows in pieces.items()}
            used += self.lockstep(tg, grips, tol=final_tol if k == n - 1 else None)
            if abort_stuck is not None:
                for a, T in tg.items():
                    lag = float(np.linalg.norm(self.io.tcp(a)[:3, 3] - T[:3, 3]))
                    if lag > abort_stuck:
                        self.log('lean_path_stuck', arm=a, lag=round(lag, 4), piece=k, pieces=n)
                        raise IKFailure(dict(reason='blocked_motion', arm=a, lag=lag))
        return used

    def joint_move(self, arm, q, grip, max_actions=60, dq=.10):
        q = np.asarray(q, float)
        used, best, stale = 0, np.inf, 0
        for _ in range(int(max_actions)):
            cur = np.asarray(self.io.joints(arm), float)
            d = q - cur
            e = float(np.max(np.abs(d)))
            if e < .01:
                break
            stale = 0 if e < best - .005 else stale + 1
            best = min(best, e)
            if stale >= int(self.p.get('stall_actions', 5)):
                break
            self.guard()
            d *= min(1., float(dq) / max(float(np.max(np.abs(d))), 1e-12))
            self.io.q[arm] = cur + d
            self.io.g[arm] = self._f21g(arm, grip)
            self.io.step()
            used += 1
        self.log('lean_joint_move', arm=arm, actions=used)
        return used

    def _f21g(self, a, g):
        h = getattr(self, 'f21_hold', None)
        try:
            if h and a in h and float(g) == 0.:
                return h[a]
        except Exception:
            pass
        return g

    def hold(self, grips, n):
        for a, g in grips.items():
            self.io.g[a] = self._f21g(a, g)
        used = 0
        for _ in range(int(n)):
            self.guard()
            self.io.step()
            used += 1
        return used

    def home(self):
        c0 = self.io.action_count
        bg = getattr(self, 'bg', None) is not None
        for a in self.io.arms:
            if not (bg and a == self.bg_arm):
                self.io.g[a] = 1
        for _ in range(3):
            if bg:
                used = 0
                for a in self.io.arms:
                    if a != self.bg_arm:
                        used += self.sk.home(arm=a).actions
                if used == 0:
                    break
                continue
            r = self.sk.home()
            if r.actions == 0:
                break
        return self.io.action_count - c0

    def bg_start(self, plan):
        self.bg_arm = plan['arm']
        self.bg = self._bg_mouse_gen(plan)
        self.bg_last = None
        self.bg_ticks = 0
        self.bg_state = 'run'
        if getattr(self, '_io_step0', None) is None:
            self._io_step0 = self.io.step
            self.io.step = self._bg_step

    def _bg_step(self):
        if getattr(self, 'bg', None) is not None:
            arm = self.bg_arm
            last = self.bg_last
            if last is not None and (not np.allclose(np.asarray(self.io.q[arm], float), last[0], atol=1e-9)
                                     or float(self.io.g[arm]) != float(last[1])):
                self.bg, self.bg_state = None, 'aborted'
                self.log('lean_bg', state='aborted', ticks=self.bg_ticks)
            else:
                try:
                    q, g = next(self.bg)
                    q = np.asarray(q, float).copy()
                    self.io.q[arm] = q
                    self.io.g[arm] = g
                    self.bg_last = (q, g)
                    self.bg_ticks += 1
                except StopIteration:
                    self.bg, self.bg_state = None, 'done'
                    self.log('lean_bg', state='done', ticks=self.bg_ticks)
                except Exception as exc:
                    self.bg, self.bg_state = None, 'failed'
                    self.log('lean_bg', state='failed', ticks=self.bg_ticks, error=str(exc)[:200])
        return self._io_step0()

    def bg_drain(self, cap=300):
        """Finish the background script with the other arms holding (counts actions)."""
        c0 = self.io.action_count
        n = 0
        while getattr(self, 'bg', None) is not None and n < cap:
            self.guard()
            self.io.step()
            n += 1
        if getattr(self, 'bg', None) is not None:
            self.bg, self.bg_state = None, 'aborted'
            self.log('lean_bg', state='drain_cap', ticks=self.bg_ticks)
        return self.io.action_count - c0

    def _bg_mouse_gen(self, plan):
        arm = plan['arm']

        def go(T, grip, step=.04, tol=None):
            prev = self.io.tcp(arm)[:3, 3]
            n = max(1, int(np.ceil(np.linalg.norm(T[:3, 3] - prev) / step)))
            for k in range(1, n + 1):
                W = T.copy()
                W[:3, 3] = prev + (T[:3, 3] - prev) * k / n
                t = tol if k == n else None
                best, stale = np.inf, 0
                for _ in range(40):
                    if self.reached(arm, W, t):
                        break
                    d = self.err(arm, W)
                    stale = 0 if d < best - .001 else stale + 1
                    best = min(best, d)
                    if stale >= int(self.p.get('stall_actions', 5)):
                        break
                    goal = self.solve_near(arm, W)
                    if goal is None:
                        raise IKFailure(dict(reason='bg_ik_failed', arm=arm, requested=W[:3, 3].round(4).tolist()))
                    cur = np.asarray(self.io.joints(arm), float)
                    dl = goal - cur
                    dl *= min(1., .10 / max(float(np.max(np.abs(dl))), 1e-12))
                    yield cur + dl, grip

        def hold(grip, n):
            q = np.asarray(self.io.q[arm], float).copy()
            for _ in range(int(n)):
                yield q, grip

        yield from go(plan['pre'], 1)
        yield from go(plan['grasp'], 1, step=float(self.p.get('approach_step_m', .03)), tol=(.005, .06))
        yield from hold(0, int(self.p.get('close_actions', 10)))
        self.picked.add(plan.get('role'))
        yield from go(plan['lift'], 0)
        for leg in [plan['travel']] + ([plan['via']] if plan.get('via') is not None else []) + [plan['above']]:
            yield from go(leg, 0)
        yield from go(plan['place'], 0, tol=(.006, .06))
        yield from hold(1, int(self.p.get('open_actions', 8)))
        try:
            back = pose(plan['R'], self.io.tcp(arm)[:3, 3] - plan['R'][:, 0] * float(self.p.get('retreat_back_m', .08))
                        + Z * .02)
            yield from go(back, 1)
            T = self.io.tcp(arm).copy()
            T[2, 3] = max(T[2, 3] + .05, plan['clear_z'])
            yield from go(T, 1)
        except IKFailure as exc:
            self.log('lean_bg_retreat_ik', diag=str(exc)[:160])
        hq = np.asarray(self.sk.home_q[arm], float)
        for _ in range(80):
            cur = np.asarray(self.io.joints(arm), float)
            dl = hq - cur
            if float(np.max(np.abs(dl))) < .02:
                break
            dl *= min(1., .10 / max(float(np.max(np.abs(dl))), 1e-12))
            yield cur + dl, 1

    def up(self, arm, dz, grip):
        T = self.io.tcp(arm).copy()
        T[2, 3] += dz
        try:
            return self.path({arm: [T]}, {arm: grip})
        except IKFailure:
            return 0

    def snap(self, arm, stage):
        if self.p.get('wrist_snapshots', True):
            try:
                info = self.ctx.perception.observe_wrist(arm, stage)
                self.log('lean_snap', arm=arm, stage=stage, frame=info.get('frame'), ok=info.get('available'))
            except Exception as exc:
                self.log('lean_snap_error', arm=arm, stage=stage, error=str(exc)[:200])

    def sweep_guard(self, arm, role, placed=False):
        if role == 'figurine' and placed and self.f21('fig_clock_guard'):
            src = None if ('alarm' in getattr(self, 'picked', ()) or 'alarm' not in self.enabled) else self.scene.get('alarm')
        elif role not in ('alarm', 'alarm_stage') or not self.p.get('sweep_guard', True) or 'figurine' not in self.enabled:
            return None
        else:
            src = getattr(self, 'fig_placed', None) if placed else (
                None if self.done.get('figurine') else self.scene.get('figurine'))
        if src is None:
            return None
        try:
            from scipy.spatial import cKDTree
            cloud = np.asarray(src.cloud, float)
            cloud = cloud[cloud[:, 2] > self.table_z + .01]
            if len(cloud) < 20 or not hasattr(self.sk, 'kin'):
                return None
            return cKDTree(cloud)
        except Exception as exc:
            self.log('lean_sweep_guard_error', error=str(exc)[:200])
            return None

    def sweep_hits(self, arm, tree, qs):
        """Number of predicted arm configurations (FK of the URDF links + hand, incl. joint-space midpoints between
        consecutive waypoints) with >= 3 body points within ``sweep_margin_m`` of the figurine cloud."""
        margin = float(self.p.get('sweep_margin_m', .02))
        qs = [np.asarray(q, float) for q in qs if q is not None]
        seq = []
        for k, q in enumerate(qs):
            if k:
                seq += [qs[k - 1] + t * (q - qs[k - 1]) for t in (.25, .5, .75)]
            seq.append(q)
        hits = 0
        try:
            for q in seq[1:]:
                pts = np.asarray(self.sk.kin.body_points_at(arm, q), float)
                d, _ = tree.query(pts, distance_upper_bound=margin)
                hits += int(np.sum(np.isfinite(d)) >= 3)
        except Exception as exc:
            self.log('lean_sweep_hits_error', error=str(exc)[:200])
            return 0
        return hits

    def drawer_box(self, role):
        if role != 'figurine' or not self.p.get('fig_place_az_deg') or not hasattr(self.sk, 'kin'):
            return None
        dr = self.scene.get('drawer')
        if dr is None:
            return None
        try:
            cl = np.asarray(dr.cloud, float)
            cl = cl[np.isfinite(cl).all(axis=1)]
            cl = cl[cl[:, 2] > self.table_z + .02]
            if len(cl) < 50:
                return None
            lo, hi = np.quantile(cl[:, :2], .01, axis=0), np.quantile(cl[:, :2], .99, axis=0)
            box = dict(lo=lo, hi=hi, top=float(top_rect(dr)['top_z']))
            self.log('lean_drawer_box', lo=np.round(lo, 3).tolist(), hi=np.round(hi, 3).tolist(), top=round(box['top'], 3))
            return box
        except Exception as exc:
            self.log('lean_drawer_box_error', error=str(exc)[:200])
            return None

    def stage_box(self):
        if not self.p.get('stage_box_check', False) or not hasattr(self.sk, 'kin'):
            return None
        dr = self.scene.get('drawer')
        if dr is None:
            return None
        try:
            cl = np.asarray(dr.cloud, float)
            cl = cl[np.isfinite(cl).all(axis=1)]
            cl = cl[cl[:, 2] > self.table_z + .02]
            if len(cl) < 50:
                return None
            lo, hi = np.quantile(cl[:, :2], .01, axis=0), np.quantile(cl[:, :2], .99, axis=0)
            return dict(lo=lo, hi=hi, top=float(top_rect(dr)['top_z']))
        except Exception as exc:
            self.log('lean_stage_box_error', error=str(exc)[:200])
            return None

    def box_hits(self, arm, box, qs, fingers=None):
        """Configurations (incl. joint-space midpoints) with >= 3 predicted arm/hand points inside the drawer box
        grown by fig_box_margin_m (URDF FK only)."""
        m = float(self.p.get('fig_box_margin_m', .01))
        lo, hi, top = box['lo'] - m, box['hi'] + m, box['top'] + m
        qs = [np.asarray(q, float) for q in qs if q is not None]
        seq = []
        for k, q in enumerate(qs):
            if k:
                seq.append(.5 * (qs[k - 1] + q))
            seq.append(q)
        hits = 0
        try:
            for q in seq:
                P = np.asarray(self.sk.kin.body_points_at(arm, q, fingers=fingers), float)
                ins = (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1]) & (P[:, 2] < top)
                hits += int(np.sum(ins) >= 3)
        except Exception as exc:
            self.log('lean_box_hits_error', error=str(exc)[:200])
            return 0
        return hits

    def hand_low(self, arm, T):
        try:
            return float(self.io.hand_min_z(arm, T))
        except Exception:
            return float(T[2, 3]) - .02

    def ground_all(self, query, stage):
        waits = list(self.p.get('semantic_retry_waits_s', [30, 60, 120, 240]))
        for k in range(len(waits) + 1):
            try:
                return self.ctx.perception.ground_all(query, stage)
            except EvidenceUnavailable as exc:
                if not any(w in str(exc).lower() for w in ('semantic', 'sam3')) or k >= len(waits):
                    raise
                self.log('lean_semantic_wait', stage=stage, wait_s=waits[k], error=str(exc)[:160])
                time.sleep(float(waits[k]))
        return []

    def ground(self, role, near=None, stage=None):
        rows = self.ground_all(ROLE_QUERY[role], stage or ('check_' + role))
        rows = [r for r in rows if role_of(r.label) in (role, None)] or rows
        if role == 'stand':
            rows = [r for r in rows if self.stand_ok(r, self.scene.get('figurine'))]
        if role in ('mouse', 'alarm', 'figurine'):
            rows = [r for r in rows if float(r.top_z) - self.table_z > .015]
        if not rows:
            return None
        if near is not None:
            rows.sort(key=lambda r: float(np.linalg.norm(np.asarray(r.center[:2]) - np.asarray(near[:2]))))
        return rows[0]

    def survey(self):
        if not getattr(self, 'home_tcp', None):
            self.home_tcp = {a: self.io.tcp(a).copy() for a in self.io.arms}
        found = {}
        rows = self.ground_all(SURVEY_QUERY, 'survey')
        for r in rows:
            role = role_of(r.label)
            if role == 'stand' and self.p.get('stand_prior_pick', False) and self.stand_far(r.center[:2]):
                continue
            if role and role not in found:
                found[role] = r
        sup = [float(r.geometry['support_plane'].get('z_at_center')) for r in rows
               if isinstance(r.geometry.get('support_plane'), dict) and r.geometry['support_plane'].get('z_at_center')]
        if sup:
            z = float(np.median(sup))
            if .70 < z < .82:
                self.table_z = z
        st = found.get('stand')
        if st is not None and max(st.geometry['extent'][:2]) > .12:
            if 'mousepad' not in found:
                found['mousepad'] = st
            found.pop('stand')
        mp = found.get('mousepad')
        if mp is not None and max(mp.geometry['extent'][:2]) < .07 and 'stand' not in found:
            found['stand'] = found.pop('mousepad')
        if 'stand' in found and not self.stand_ok(found['stand'], found.get('figurine')):
            self.log('lean_stand_rejected', **summary(found.pop('stand')))
        if 'stand' not in found and self.p.get('stand_prior_fallback', False):
            st = self.prior_stand()
            if st is not None:
                found['stand'] = st
        st_ = found.get('stand')
        gate = st_ is None or float(np.min(np.asarray(st_.geometry['extent'], float)[:2])) < float(
            self.p.get('api_stand_gate_short_m', .025))
        if self.p.get('api_stand_review', False) and gate and not getattr(self, 'api_stand_done', False):
            self.api_stand_done = True
            _api_stand(self, found)
        fg = found.get('figurine')
        if (self.p.get('api_fig_review', False) and not getattr(self, 'api_fig_done', False)
                and (fg is None or float(getattr(fg, 'sam_score', 1.) or 0.) < float(self.p.get('api_fig_gate', .4)))):
            self.api_fig_done = True
            _api_figurine(self, found)
        self.log('lean_survey', roles={k: summary(v) for k, v in found.items()}, table_z=self.table_z,
                 labels=[r.label for r in rows])
        return found

    def fig_bias(self):
        return np.asarray(self.p.get('fig_goal_bias_xy') or [0., 0.], float)[:2]

    def stand_far(self, xy):
        c = self.p.get('stand_prior_xy')
        return c is not None and float(np.linalg.norm(np.asarray(xy, float)[:2] - np.asarray(c, float))) > float(
            self.p.get('stand_prior_r_m', .08))

    def prior_stand(self):
        c = self.p.get('stand_prior_xy')
        if c is None:
            return None
        from agraph.contract import Observed
        from agraph.vendor.perception_geometry import infer_geometry
        h = .5 * float(self.p.get('stand_prior_side_m', .04))
        g = np.linspace(-h, h, 9)
        xx, yy = np.meshgrid(g, g)
        pts = np.c_[xx.ravel() + float(c[0]), yy.ravel() + float(c[1]), np.full(xx.size, self.table_z + .001)]
        try:
            geom = infer_geometry(pts, {'z_at_center': self.table_z, 'source': 'table_prior'})
        except ValueError:
            return None
        self.log('lean_stand_prior', center=[float(c[0]), float(c[1])])
        return Observed(query='stand (fixed-fixture prior)', label='stand', frame=-1, rgb_sha256='', box_xyxy=[],
                        mask_pixels=0, sam_score=0., cloud=pts, geometry=geom, attributes=dict(source='prior'))

    def stand_ok(self, st, fig=None):
        """A stand candidate must be small and flat, and not the base of the figurine itself."""
        g = st.geometry
        if self.stand_far(st.center[:2]):
            self.log('lean_stand_far', center=np.round(np.asarray(st.center[:2], float), 4).tolist())
            return False
        if float(g['top_z']) - self.table_z > float(self.p.get('stand_max_height_m', .03)):
            return False
        if max(g['extent'][:2]) > float(self.p.get('stand_max_extent_m', .09)):
            return False
        if fig is not None and np.linalg.norm(np.asarray(st.center[:2]) - self.base_xy(fig)) < .06:
            return False
        for b in getattr(self, 'api_bad_stands', []):
            if float(np.linalg.norm(np.asarray(st.center[:2], float) - b)) < .03:
                return False
        if self.p.get('stand_base_check', False):
            for a in self.io.arms:
                if float(np.linalg.norm(np.asarray(st.center[:2]) - self.io.base_transform(a)[:2, 3])) < float(
                        self.p.get('stand_base_min_m', .2)):
                    return False
        return True

    def base_xy(self, obs):
        """xy of an upright object's foot: median of its observed points in the lowest few cm (head view sees the
        base of tall figurines), else the footprint centre; then shifted away from the head camera by a fraction of
        the object's width, since only its camera-facing half is observed."""
        cloud = np.asarray(obs.cloud, float)
        cloud = cloud[np.isfinite(cloud).all(axis=1)] if len(cloud) else cloud
        h = max(float(obs.top_z) - self.table_z, .01)
        xy = np.asarray(obs.center[:2], float)
        if len(cloud):
            low = cloud[cloud[:, 2] < self.table_z + min(float(self.p.get('base_band_m', .03)), .3 * h)]
            if len(low) >= 30:
                xy = np.median(low[:, :2], axis=0)
        try:
            cam = np.asarray(self.ctx.perception.last_frame()['T_world_camera'], float)[:2, 3]
            view = unit(np.r_[xy - cam, 0.])[:2]
            xy = xy + view * float(self.p.get('view_bias_frac', .25)) * float(obs.geometry['width'])
        except Exception:
            pass
        return xy

    def foot_fit(self, pts, z0, bands=None):
        pts = np.asarray(pts, float)
        if not len(pts):
            return None
        for band in bands or (float(self.p.get('fig_fit_band_m', .015)), float(self.p.get('base_band_m', .03))):
            s = pts[(pts[:, 2] > z0 + .003) & (pts[:, 2] < z0 + band)][:, :2]
            if len(s) >= int(self.p.get('fig_fit_min_pts', 15)):
                break
        else:
            return None

        def kasa(xy):
            sol = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy ** 2).sum(1), rcond=None)[0]
            return sol[:2], float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.)))
        c, r = kasa(s)
        for _ in range(2):
            res = np.abs(np.linalg.norm(s - c, axis=1) - r)
            k = res < max(.004, float(np.quantile(res, .8)))
            if k.sum() < 12:
                break
            c, r = kasa(s[k])
        if not (float(self.p.get('fig_fit_r_min_m', .008)) <= r <= float(self.p.get('fig_fit_r_max_m', .06))):
            return None
        return c, r, int(len(s))

    def fig_xy(self, obs):
        xy0 = np.asarray(self.base_xy(obs), float)
        if not self.p.get('fig_fit', True):
            return xy0
        cloud = np.asarray(obs.cloud, float)
        cloud = cloud[np.isfinite(cloud).all(axis=1)] if len(cloud) else cloud
        if not len(cloud):
            return xy0
        cloud = cloud[np.linalg.norm(cloud[:, :2] - xy0, axis=1) < .07]
        f = self.foot_fit(cloud, self.table_z)
        if f is None or float(np.linalg.norm(f[0] - xy0)) > float(self.p.get('fig_fit_max_dev_m', .04)):
            return xy0
        return np.asarray(f[0], float)

    def figurine_kind(self, obs):
        attrs = getattr(obs, 'attributes', None) or {}
        text = ' '.join([str(obs.label)] + [str(v) for v in attrs.values()]).lower()
        if any(k in text for k in ('plant', 'cact', 'pot', 'flower', 'succulent')):
            return 'plant'
        if any(k in text for k in ('bulky', 'hulk', 'muscular', 'wide')):
            return 'bulky'
        if any(k in text for k in ('slim', 'iron', 'robot', 'armor', 'armour', 'super', 'hero', 'human')):
            return 'slim'
        return 'other'

    def figurine_grasp(self, arm, obs):
        """Grasp height/point for a tall figurine from its observed cloud: a body band narrow enough for the jaws, whose band just above (finger roots) also fits, preferring a height just above the centre of mass so the held figure hangs (stable) instead of balancing on the grip (it pivots and topples)."""
        cloud = np.asarray(obs.cloud, float)
        cloud = cloud[np.isfinite(cloud).all(axis=1)] if len(cloud) else cloud
        if len(cloud) < 50:
            return None
        hz = cloud[:, 2] - self.table_z
        h = max(float(obs.top_z) - self.table_z, .02)
        kind = self.figurine_kind(obs)
        lo, hi, pref = dict(self.p.get('figurine_windows', {})).get(
            kind, dict(plant=(.30, .62, .33), slim=(.42, .86, .58)).get(kind, (.30, .80, .50)))
        base = self.io.base_transform(arm)[:2, 3]
        xy0 = self.base_xy(obs)
        reach0 = unit(np.r_[xy0 - base, 0.])[:2]
        jaw = float(self.p.get('jaw_max_object_m', .078))
        wmax = jaw - float(dict(self.p.get('fig_band_margin_by_kind', {})).get(kind, self.p.get('fig_band_margin_m', .025)))
        wup = jaw - float(self.p.get('fig_upper_margin_m', .012))
        half = float(self.p.get('fig_band_half_m', .008))
        best, rows = None, []
        f21c = []
        if kind == 'plant' and self.p.get('fig_rim_grasp', False) and not getattr(self, 'no_rim_grasp', False):
            best = self._fig_rim_band(cloud, hz, h, reach0, jaw, wup, half)
        kw = float(dict(self.p.get('fig_width_weight_by_kind', {})).get(kind, .2))
        for dang in ([] if best is not None else self.p.get('fig_approach_offsets_deg', [0, 30, -30, 60, -60])):
            t = np.radians(float(dang))
            reach = np.array([np.cos(t) * reach0[0] - np.sin(t) * reach0[1], np.sin(t) * reach0[0] + np.cos(t) * reach0[1]])
            c = np.array([-reach[1], reach[0]])
            for z in np.arange(lo * h, hi * h + 1e-9, .005):
                B0 = cloud[np.abs(hz - z) <= half]
                if len(B0) < 8:
                    continue
                pc = B0[:, :2] @ c
                q0, q1 = np.quantile(pc, [.03, .97])
                w = float(q1 - q0)
                B1 = cloud[(hz > z + half) & (hz <= z + .035)]
                w1 = float(np.subtract(*np.quantile(B1[:, :2] @ c, [.97, .03]))) if len(B1) >= 5 else 0.
                ok = .004 <= w <= wmax and w1 <= wup
                if ok and any(abs(z - bz) < float(self.p.get('bad_z_excl_m', .02)) for bz in self.bad_fig_z):
                    ok = False
                if dang == 0:
                    rows.append((round(float(z), 3), round(w, 3), round(w1, 3), ok))
                if not ok:
                    continue
                score = abs(z - pref * h) + kw * w + .03 * abs(float(dang)) / 30. + (.02 if w < .015 else 0.) \
                    + (float(self.p.get('fig_thin_penalty', .04)) if w < float(self.p.get('fig_thin_m', .025)) else 0.)
                tpen = float(self.p.get('fig_taper_penalty', 0.))
                if tpen > 0:
                    dz = float(self.p.get('fig_taper_dz_m', .01))
                    Bd, Bu = cloud[np.abs(hz - (z - dz)) <= half], cloud[np.abs(hz - (z + dz)) <= half]
                    if len(Bd) >= 8 and len(Bu) >= 8:
                        wd = float(np.subtract(*np.quantile(Bd[:, :2] @ c, [.97, .03])))
                        wu = float(np.subtract(*np.quantile(Bu[:, :2] @ c, [.97, .03])))
                        if wu - wd < float(self.p.get('fig_taper_min_m', .008)):
                            score += tpen
                f21up = (self.f21('slim_up_m') or self.f21('slim_neck_up_m')) if kind == 'slim' else None
                if best is None or score < best[0] or f21up is not None:
                    pr = B0[:, :2] @ reach
                    depth = min(max(w, .015), .04)
                    r_mid = float(np.quantile(pr, .10)) + .5 * depth + float(getattr(self, 'fig_reach_extra', 0.))
                    xy = reach * r_mid + c * float(.5 * (q0 + q1))
                    cand = (score, float(z), xy, w, w1, c, float(dang))
                    if f21up is not None:
                        f21c.append(cand)
                    if best is None or score < best[0]:
                        best = cand
        if best is not None and kind == 'slim' and self.f21('slim_up_m') is not None:
            up = [k for k in f21c if k[6] == best[6] and abs(k[1] - best[1] - float(self.f21('slim_up_m'))) < 1e-4
                  and best[1] >= float(self.f21('slim_up_min_frac') or 0.) * h]
            if up:
                self.log('f21_slim_up', z0=round(best[1], 3), z=round(up[0][1], 3), w0=round(best[3], 3), w=round(up[0][3], 3))
                best = up[0]
        f21neck = None
        if best is not None and kind == 'slim' and self.f21('slim_neck_up_m') is not None:
            dz = float(self.f21('slim_neck_up_m'))
            if any(k[6] == best[6] and abs(k[1] - best[1] - dz) < 1e-4 for k in f21c):
                f21neck = dz
        self.log('lean_fig_bands', kind=kind, h=round(h, 3), window=[lo, hi, pref], bands=rows[:40])
        if best is None:
            return None
        _, z, xy, w, w1, c, dang = best
        reach = np.array([c[1], -c[0]])
        foot = cloud[hz <= min(.03, .3 * h)]
        off = np.zeros(2)
        if len(foot) >= 15:
            pf = foot[:, :2] @ c
            f0, f1 = np.quantile(pf, [.03, .97])
            wf = float(f1 - f0)
            fxy = reach * (float(np.quantile(foot[:, :2] @ reach, .10)) + .5 * min(max(wf, .015), .04)) \
                + c * float(.5 * (f0 + f1))
            off = xy - fxy
            if float(np.linalg.norm(off)) < float(self.p.get('fig_lean_min_m', .012)):
                off = np.zeros(2)
        n = float(np.linalg.norm(off))
        if n > .03:
            off = off * .03 / n
        out = dict(z=z, xy=xy, closing=np.r_[c, 0.], width=w, kind=kind, offset=off, dang=dang, f21_neck=f21neck)
        self.log('lean_fig_grasp', kind=kind, z=round(z, 3), xy=np.round(xy, 4).tolist(), width=round(w, 3), dang=dang,
                 score=round(float(best[0]), 3),
                 upper=round(w1, 3), base=np.round(xy0, 4).tolist(), offset=np.round(off, 4).tolist())
        return out

    def _fig_rim_band(self, cloud, hz, h, reach0, jaw, wup, half):
        lo, hi = self.p.get('fig_rim_window', [.12, .42])
        wmin = float(self.p.get('fig_rim_wmin_m', .05))
        wmax = jaw - float(self.p.get('fig_rim_margin_m', .010))
        best = None
        cands = []
        for dang in self.p.get('fig_rim_offsets_deg', [0, 30, -30]):
            t = np.radians(float(dang))
            reach = np.array([np.cos(t) * reach0[0] - np.sin(t) * reach0[1], np.sin(t) * reach0[0] + np.cos(t) * reach0[1]])
            c = np.array([-reach[1], reach[0]])
            taper = bool(self.p.get('fig_rim_taper', False))
            zlo = max(lo * h, .02, float(self.p.get('fig_rim_taper_zmin_m', .03) if taper else self.p.get('fig_rim_zmin_m', 0.)))
            for z in np.arange(zlo, hi * h + 1e-9, .005):
                B0 = cloud[np.abs(hz - z) <= half]
                if len(B0) < 8:
                    continue
                pc = B0[:, :2] @ c
                q0, q1 = np.quantile(pc, [.03, .97])
                w = float(q1 - q0)
                B1 = cloud[(hz > z + half) & (hz <= z + .035)]
                w1 = float(np.subtract(*np.quantile(B1[:, :2] @ c, [.97, .03]))) if len(B1) >= 5 else 0.
                if not (wmin <= w <= wmax and w1 <= wup):
                    continue
                if taper:
                    perched = False
                    for dz in (.005, .010):
                        Bd = cloud[np.abs(hz - (z - dz)) <= half]
                        if len(Bd) >= 8 and float(np.subtract(*np.quantile(Bd[:, :2] @ c, [.97, .03]))) \
                                >= w + float(self.p.get('fig_rim_taper_m', .006)):
                            perched = True
                    if perched:
                        continue
                if any(abs(z - bz) < float(self.p.get('bad_z_excl_m', .02)) for bz in self.bad_fig_z):
                    continue
                kz = self.f21('rim_z_weight')
                kc = self.f21('rim_z_cap')
                if kz is None or kc is None:
                    zs = (.1 if kz is None else float(kz)) * float(z)
                else:
                    zs = float(kz) * min(float(z), float(kc)) + .1 * max(0., float(z) - float(kc))
                score = -w - zs + .003 * abs(float(dang)) / 30.
                step_tol = self.f21('rim_step_tol_m')
                if step_tol is not None:
                    score = -w - .1 * float(z) + .003 * abs(float(dang)) / 30.
                if best is None or score < best[0] or step_tol is not None:
                    pr = B0[:, :2] @ reach
                    r_mid = float(np.quantile(pr, .10)) + min(.5 * w, float(self.p.get('fig_rim_depth_max_m', .036))) \
                        + float(getattr(self, 'fig_reach_extra', 0.))
                    cand = (score, float(z), reach * r_mid + c * float(.5 * (q0 + q1)), w, w1, c, float(dang))
                    if step_tol is not None:
                        cands.append(cand)
                    if best is None or score < best[0]:
                        best = cand
        if best is not None and self.f21('rim_step_tol_m') is not None:
            tol, rise = float(self.f21('rim_step_tol_m')), float(self.f21('rim_step_rise_m') or .010)
            cap = float(self.f21('rim_z_cap') or .055)
            z0, w0 = best[1], best[3]
            up = [k for k in cands if k[6] == best[6] and z0 + 1e-6 < k[1] <= min(z0 + rise, cap) + 1e-6
                  and k[3] >= w0 - tol * (k[1] - z0) / .005 - 1e-9]
            if up:
                top = max(up, key=lambda k: k[1])
                self.log('f21_rim_step', z0=round(z0, 3), w0=round(w0, 4), z=round(top[1], 3), w=round(top[3], 4),
                         n=len(up))
                best = top
        self.log('lean_fig_rim', found=best is not None, z=None if best is None else round(best[1], 3),
                 zh=None if best is None else round(best[1] / h, 2), width=None if best is None else round(best[3], 3),
                 dang=None if best is None else best[6])
        return best

    def wide_figure(self, obs):
        """A figure whose body is much wider than the jaw (Hulk-like, survey extent ~16 cm vs 6-9 cm for the others).
        Decided once, from the first observation (a knocked or merged re-observation must not switch the grasp)."""
        if getattr(self, '_wide', None) is None:
            self._wide = max(obs.geometry['extent'][:2]) > float(self.p.get('wide_figure_m', .12))
        return self._wide

    def top_grasp(self, obs):
        """Grasp across the narrow horizontal axis of the figure's top few cm (head / hunched back), from the top
        band of the observed cloud (the head camera sees the top fully). The figure then hangs from the grip."""
        cloud = np.asarray(obs.cloud, float)
        cloud = cloud[np.isfinite(cloud).all(axis=1)] if len(cloud) else cloud
        top = float(obs.top_z)
        depth = float(self.p.get('top_grasp_depth_m', .025))
        band = cloud[cloud[:, 2] >= top - depth - .01] if len(cloud) else cloud
        if len(band) < 20:
            return None
        xy = band[:, :2]
        ctr = .5 * (np.quantile(xy, .03, axis=0) + np.quantile(xy, .97, axis=0))
        cov = np.cov((xy - xy.mean(axis=0)).T)
        w, v = np.linalg.eigh(cov)
        short = np.r_[v[:, 0], 0.]
        long_ = np.r_[v[:, 1], 0.]
        span = float(np.subtract(*np.quantile(xy @ short[:2], [.97, .03])))
        span_l = float(np.subtract(*np.quantile(xy @ long_[:2], [.97, .03])))
        jaw = float(self.p.get('jaw_max_object_m', .078))
        closings = []
        for dd in self.p.get('top_grasp_closing_offsets_deg', [0, 20, -20, 40, -40, 90]):
            t = np.radians(float(dd))
            cl = np.cos(t) * short + np.sin(t) * long_
            sp = float(np.subtract(*np.quantile(xy @ cl[:2], [.97, .03])))
            if sp <= jaw - .01:
                closings.append(cl)
        self.log('lean_top_grasp', top=round(top, 4), center=np.round(ctr, 4).tolist(), short=np.round(short, 3).tolist(),
                 span=round(span, 4), span_long=round(span_l, 4), n=int(len(band)))
        if not closings:
            return None
        return dict(z=top - depth - self.table_z, xy=ctr, closings=closings)

    def grasp_candidates(self, arm, obs, role):
        g = obs.geometry
        c = np.asarray(g['center'], float)
        top = float(g['top_z'])
        h = max(top - self.table_z, .01)
        if role == 'mouse' and h > float(self.p.get('mouse_max_h_m', .042)):
            h = float(self.p.get('mouse_max_h_m', .042))
            top = self.table_z + h
        depth = dict(mouse=min(.018, .5 * h), alarm=min(.03, .45 * h), figurine=min(.045, .4 * h)).get(role, .03)
        gz = max(top - depth, self.table_z + .012)
        jaw = float(self.p.get('jaw_max_object_m', .078))
        base_xy = self.io.base_transform(arm)[:2, 3]
        closings = []
        place_offset = np.zeros(2)
        tg = self.top_grasp(obs) if (role == 'figurine' and self.wide_figure(obs)
                                     and not getattr(self, 'no_top_grasp', False)) else None
        fg = None
        if tg is None and role == 'figurine' and self.p.get('fig_band_grasp', True):
            fg = self.figurine_grasp(arm, obs)
        if tg is not None:
            gz = self.table_z + tg['z']
            c = c.copy()
            c[:2] = tg['xy']
            closings.extend(tg['closings'])
        elif fg is not None:
            gz = self.table_z + fg['z']
            c = c.copy()
            c[:2] = fg['xy']
            closings.append(fg['closing'])
            place_offset = fg['offset']
        elif role in self.p.get('reach_grasp_roles', ['figurine']):
            frac, lo, hi = self.p.get('reach_grasp_height', [.35, .035, .07])
            gz = self.table_z + float(np.clip(frac * h, lo, min(hi, .8 * h)))
            c = c.copy()
            c[:2] = self.base_xy(obs)
            reach = unit(np.r_[c[:2] - base_xy, 0.])
            closings.append(unit(np.cross(Z, reach)))
        else:
            if g['width'] < jaw:
                closings.append(np.asarray(g['short_axis'], float))
            if g['length'] < jaw:
                closings.append(np.asarray(g['long_axis'], float))
            if not closings:
                closings.append(np.asarray(g['short_axis'], float))
        tilts = self.p.get('tilts', {}).get(role, [0, 20, 35, 50])
        if tg is not None:
            tilts = self.p.get('top_grasp_tilts', [0, 20, 35, 50, 65])
        out = []
        gw = float(fg['width']) if fg is not None else float(g['width'])
        if role == 'alarm' and self.p.get('alarm_depth_first', True):
            order = [(t, ci) for ci in range(len(closings)) for t in tilts]
        else:
            order = [(t, ci) for t in tilts for ci in range(len(closings))]
        for tilt, ci in order:
            for cl in closings[ci:ci + 1]:
                cl = unit([cl[0], cl[1], 0.])
                side = unit(np.cross(cl, Z))
                towards = [side] if tilt == 0 else sorted(
                    [side, -side], key=lambda s: -float(np.dot(s[:2], c[:2] - base_xy)))
                for tw in towards:
                    t = np.radians(tilt)
                    a = unit(-np.cos(t) * Z + np.sin(t) * tw)
                    gz_c = gz
                    if ((role == 'alarm' or (role == 'alarm_stage' and self.p.get('stage_width_low', False)))
                            and len(closings) > 1 and ci == 1 and self.p.get('alarm_width_low', True)):
                        gz_c = max(top - min(float(self.p.get('alarm_width_depth_m', .045)), .55 * h),
                                   self.table_z + .012)
                    c_c = c
                    reach = float(self.p.get('alarm_width_reach_m', 0.))
                    if role == 'alarm' and len(closings) > 1 and ci == 1 and tilt > 0 and reach > 0:
                        c_c = c.copy()
                        c_c[:2] = c[:2] + np.asarray(tw[:2], float) * reach
                    for sign in (1, -1):
                        out.append(dict(R=frame(a, sign * cl), tilt=tilt, closing=ci, approach=a, gz=gz_c, gw=gw,
                                        center=c_c, h=h, top=top, place_offset=place_offset, hang=tg is not None,
                                        kind=(fg['kind'] if fg is not None else None),
                                        f21_neck=(fg.get('f21_neck') if fg is not None else None)))
        return out

    def place_rotation(self, role, obs, R, cand=None):
        """Hand rotation at the place pose. Mouse: turn about world z so its observed long axis ends along world
        y (the mouse lies that way at spawn yaw 0, and the goal tolerates +-45 deg about it).
        alarm_stage (relay): turn so the clock's depth axis ends along world x, where the forward-tilted hand that
        reaches the drawer top closes (closing on the depth axis -> closing to x; on the width axis -> to y)."""
        if role == 'alarm_stage':
            cl = R[:, 1]
            want = 0. if (cand or {}).get('closing', 0) == 0 else np.pi / 2
            d = (want - float(np.arctan2(cl[1], cl[0])) + np.pi / 2) % np.pi - np.pi / 2
            c, s_ = np.cos(d), np.sin(d)
            return np.array([[c, -s_, 0.], [s_, c, 0.], [0., 0., 1.]]) @ R
        if role != 'mouse' or not self.p.get('mouse_align', True):
            return R
        u = np.asarray(obs.geometry['long_axis'], float)
        psi = float(np.arctan2(u[1], u[0]))
        d = (np.pi / 2 - psi + np.pi / 2) % np.pi - np.pi / 2
        if abs(d) < np.radians(10):
            return R
        c, s_ = np.cos(d), np.sin(d)
        Rz = np.array([[c, -s_, 0.], [s_, c, 0.], [0., 0., 1.]])
        return Rz @ R

    def plan_pick_place(self, arm, obs, role, place_xy, support_z, drop, only_closing=None):
        """IK-feasible hand orientation for pre-grasp, grasp, lift, travel and place poses: the smallest tilt that
        works; among the jaw-sign twins of that tilt the one with less joint motion to the pre-grasp."""
        tried, best, key = 0, None, None
        fails = {}
        pguard = self.sweep_guard(arm, role, placed=True)
        dbox = self.drawer_box(role)
        sbox = self.stage_box() if (role == 'alarm_stage' or (role == 'alarm' and self.p.get('stage_box_alarm', False))) \
            else None
        if dbox is not None and float(np.linalg.norm(np.clip(np.asarray(place_xy[:2], float), dbox['lo'], dbox['hi'])
                                                    - np.asarray(place_xy[:2], float))) > float(self.p.get('fig_box_near_m', .15)):
            dbox = None
        low_hs = None
        if role in self.p.get('low_carry_roles', []):
            low_hs = self.low_corridor_heights(obs, place_xy)
        gi, extra, last_group = -1, 0, None
        for cand in self.grasp_candidates(arm, obs, role):
            if only_closing is not None and cand['closing'] != only_closing:
                continue
            if (role, arm, cand['tilt'], cand['closing']) in getattr(self, 'ban_grasps', ()):
                continue
            group = (cand['tilt'], cand['closing'], tuple(np.round(cand['approach'], 3)))
            if best is not None and group != key:
                if not (best.get('fig_hits') or best.get('box_hits') or best.get('stage_hits')) \
                        or extra >= int(self.p.get('sweep_extra_groups', 3)):
                    break
            if group != last_group:
                last_group = group
                gi += 1
                if best is not None:
                    extra += 1
            R, a, c = cand['R'], cand['approach'], cand['center']
            gz = cand['gz']
            G = pose(R, [c[0], c[1], gz])
            low = self.hand_low(arm, G)
            if low < self.table_z + .003:
                gz += self.table_z + .004 - low
                G = pose(R, [c[0], c[1], gz])
            back = float(self.p.get('pre_back_m', {}).get(role, .10))
            up = float(self.p.get('lift_m', {}).get(role, .08))
            if cand.get('hang'):
                back, up = float(self.p.get('hang_pre_back_m', .06)), float(self.p.get('hang_lift_m', .05))
            pre = pose(R, G[:3, 3] - a * back)
            lift = pose(R, G[:3, 3] + Z * up)
            offset = gz - self.table_z
            zp = support_z + offset + drop
            zt = max(lift[2, 3], zp + .07)
            Rp0 = self.place_rotation(role, obs, R, cand)
            pxy = np.asarray(place_xy[:2], float) + np.asarray(cand.get('place_offset', np.zeros(2)), float)
            low_h = None
            if low_hs is not None:
                zl = max(lift[2, 3], zp + float(self.p.get('low_carry_clear_m', .02)))
                det = self.drawer_detour(role, pose(R, [c[0], c[1], zl]), pose(R, [pxy[0], pxy[1], zl]))
                low_h = low_hs[1] if det is not None else low_hs[0]
                zt = max(zl, self.table_z + offset + low_h + float(self.p.get('low_obstacle_clear_m', .015)))
            travel = pose(R, [c[0], c[1], zt])
            tried += 1
            ref = np.asarray(self.io.joints(arm), float)
            backs = [back] + [b for b in self.p.get('pre_back_steps_m', [.06, .03]) if b < back - 1e-6]
            qpre = None
            for b in backs:
                pre = pose(R, G[:3, 3] - a * b)
                qpre = self.solve(arm, pre, ref=ref, retries=int(self.p.get('pre_ik_retries', 1)))
                if qpre is not None:
                    break
            if qpre is None:
                fails['pre'] = fails.get('pre', 0) + 1
                continue
            if b != back:
                fails['pre_short'] = fails.get('pre_short', 0) + 1
            qs = [qpre]
            for T in (G, lift, travel):
                q = self.solve(arm, T, ref=ref)
                if q is None:
                    break
                qs.append(q)
            if len(qs) < 4:
                k = ('pre', 'grasp', 'lift', 'travel')[len(qs)]
                fails[k] = fails.get(k, 0) + 1
                continue
            found = None
            yaws = list(self.p.get('place_yaws_deg', {}).get(role, [0, 30, -30, 60, -60, 90, -90, 135, -135, 180]))
            if dbox is not None:
                az0 = float(np.degrees(np.arctan2(a[1], a[0])))
                yaws = [((float(az) - az0 + 180.) % 360.) - 180. for az in self.p.get('fig_place_az_deg')]
            fallback = None
            rel_f = float(np.clip(.5 * float(cand.get('gw', .06)) + float(self.p.get('fig_release_extra_m', .01)),
                                  .02, .044))
            via0 = None
            if dbox is not None:
                via0 = self.drawer_detour(role, travel, pose(R, [pxy[0], pxy[1], zt]))
                if via0 is not None and self.solve(arm, via0, ref=qs[-1]) is None:
                    via0 = None
            start = (via0 if via0 is not None else travel)[:3, 3]
            for yaw in yaws:
                y = np.radians(float(yaw))
                Rz = np.array([[np.cos(y), -np.sin(y), 0.], [np.sin(y), np.cos(y), 0.], [0., 0., 1.]])
                Rp = Rz @ Rp0
                above = pose(Rp, [pxy[0], pxy[1], zt])
                place = pose(Rp, [pxy[0], pxy[1], zp])
                qa = self.solve(arm, above, ref=qs[-1])
                qp = self.solve(arm, place, ref=qs[-1]) if qa is not None else None
                if qp is None:
                    continue
                if dbox is None:
                    found = (yaw, Rp, above, place, [], 0)
                    break
                turn, qt, prev = [], [], qs[-1]
                nt = int(np.ceil(abs(float(yaw)) / float(self.p.get('fig_turn_step_deg', 20.))))
                for k in range(1, nt):
                    f = k / float(nt)
                    yk = y * f
                    Rk = np.array([[np.cos(yk), -np.sin(yk), 0.], [np.sin(yk), np.cos(yk), 0.], [0., 0., 1.]]) @ R
                    Tk = pose(Rk, start + f * (above[:3, 3] - start))
                    qk = self.solve(arm, Tk, ref=prev)
                    if qk is None:
                        break
                    turn.append(Tk)
                    qt.append(qk)
                    prev = qk
                if len(turn) < max(nt - 1, 0):
                    fails['turn'] = fails.get('turn', 0) + 1
                    continue
                back = pose(Rp, place[:3, 3] - Rp[:, 0] * float(self.p.get('retreat_back_m', .08)) + Z * .02)
                qb = self.solve(arm, back, ref=qp)
                bh = self.box_hits(arm, dbox, qt[-1:] + [qa, qp] + ([qb] if qb is not None else []), fingers=[rel_f, rel_f])
                if role == 'figurine' and pguard is not None:
                    bh += self.sweep_hits(arm, pguard, [qa, qp] + ([qb] if qb is not None else []))
                if bh == 0:
                    found = (yaw, Rp, above, place, turn, 0)
                    break
                if fallback is None or bh < fallback[-1]:
                    fallback = (yaw, Rp, above, place, turn, bh)
            if found is None and fallback is not None:
                found = fallback
            if found is None:
                fails['place'] = fails.get('place', 0) + 1
                continue
            yaw, Rp, above, place, turn, bh = found
            if dbox is not None:
                via = via0
            else:
                via = self.drawer_detour(role, travel, above)
                if via is not None and self.solve(arm, via, ref=qs[-1]) is None:
                    via = None
            cost = float(np.sum(np.abs(qs[0] - ref)))
            foot_xy = self.base_xy(obs) if role == 'figurine' else np.asarray(c[:2], float)
            yr = np.radians(float(yaw))
            Rzy = np.array([[np.cos(yr), -np.sin(yr)], [np.sin(yr), np.cos(yr)]])
            foot_rel = Rzy @ (np.asarray(foot_xy, float) - G[:2, 3])
            plan = dict(foot_xy=foot_xy, foot_rel=foot_rel, h=cand['h'], obs_width=float(obs.geometry['width']),
                        goal_xy=np.asarray(place_xy[:2], float), arm=arm, q_pre=qs[0], pre_back=b, pre=pre, grasp=G, lift=lift, travel=travel, via=via, above=above, place=place, R=Rp,
                        tilt=cand['tilt'], closing=cand['closing'], cost=cost, offset=offset, yaw=yaw, drop=float(drop),
                        clear_z=support_z + cand['h'] + float(self.p.get('retreat_clear_m', .06)), hang=cand['hang'],
                        kind=cand.get('kind'), f21_neck=cand.get('f21_neck'))
            plan['q_seq'] = [ref] + qs + [qa, qp]
            plan['fig_hits'] = self.sweep_hits(arm, pguard, plan['q_seq']) if pguard is not None else 0
            plan['turn'] = turn
            plan['release_g'] = float(np.clip((rel_f + .01) / .054, 0., 1.)) if dbox is not None else 1.
            plan['grip_f'] = .5 * float(cand.get('gw', .06))
            plan['box_hits'] = int(bh)
            plan['_rank'] = (plan['fig_hits'] > 0, plan['box_hits'] > 0, gi, cost)
            if sbox is not None:
                plan['stage_hits'] = int(self.box_hits(arm, sbox, qs[:3], fingers=[.044, .044]))
                plan['_rank'] = (plan['fig_hits'] > 0, plan['stage_hits'] > 0, gi, cost)
            if best is None or plan['_rank'] < best['_rank']:
                best, key = plan, group
        if best is None:
            self.log('lean_plan_fail', role=role, arm=arm, tried=tried, fails=fails)
            return None
        self.log('lean_plan', role=role, arm=arm, tilt=best['tilt'], closing=best['closing'], tried=tried,
                 pre_back=round(float(best['pre_back']), 3), fails=fails,
                 cost=round(best['cost'], 3), grasp=best['grasp'][:3, 3].round(4).tolist(),
                 place=best['place'][:3, 3].round(4).tolist(), yaw=best['yaw'], box_hits=best.get('box_hits'),
                 turn=len(best.get('turn') or []), box=None if dbox is None else 1, stage_hits=best.get('stage_hits'))
        best['role'] = role
        if pguard is not None:
            self.log('lean_placed_sweep', role=role, fig_hits=int(best['fig_hits']), groups=gi + 1, extra=extra)
        if role in ('alarm', 'alarm_stage') and self.p.get('fig_first_by_sweep', True):
            tree = self.sweep_guard(arm, role) if self.fig_node is not None else None
            if tree is not None:
                t0 = time.time()
                hits = self.sweep_hits(arm, tree, best['q_seq'])
                need = int(self.p.get('fig_first_min_hits', 1))
                go = hits >= need and self.remaining() > int(self.p.get('fig_first_min_remaining', 450))
                self.log('lean_fig_first_sweep', role=role, arm=arm, fig_hits=int(hits), go=bool(go),
                         secs=round(time.time() - t0, 2))
                if go:
                    self.alarm_pending = True
                    try:
                        self.fig_node.run(self.ctx)
                    finally:
                        self.alarm_pending = False
                    self.log('lean_fig_first_sweep_done', remaining=self.remaining())
                    return self.plan_pick_place(arm, obs, role, place_xy, support_z, drop, only_closing)
        return best

    def low_corridor_heights(self, obs, place_xy):
        unk = float(self.p.get('low_unknown_h_m', .05))
        try:
            pts, _ = self.head_points('low_corridor')
        except Exception as exc:
            self.log('lean_low_corridor_unavailable', error=str(exc)[:160])
            return unk, unk
        foot = np.asarray(self.base_xy(obs), float)
        goal = np.asarray(place_xy[:2], float)
        ext = np.asarray(obs.geometry['extent'], float)
        rad = .5 * float(max(ext[0], ext[1]))
        half = rad + float(self.p.get('low_corridor_margin_m', .015))
        z0 = self.table_z + float(self.p.get('low_corridor_min_h_m', .006))
        sel = pts[(pts[:, 2] > z0) & (pts[:, 2] < self.table_z + .30)]
        own = np.asarray(obs.center[:2], float)
        sel = sel[np.linalg.norm(sel[:, :2] - own, axis=1) > rad + .015]
        sel = sel[np.linalg.norm(sel[:, :2] - foot, axis=1) > rad + .015]
        sel = sel[np.linalg.norm(sel[:, :2] - goal, axis=1) > float(self.p.get('low_goal_free_m', .03))]
        dr = self.scene.get('drawer')
        if dr is not None:
            r = top_rect(dr, band=.015)
            lo, hi = np.asarray(r["lo"], float) - .02, np.asarray(r["hi"], float) + .02
            sel = sel[~(np.all(sel[:, :2] >= lo, axis=1) & np.all(sel[:, :2] <= hi, axis=1))]
        for a in self.io.arms:
            try:
                sel = sel[np.linalg.norm(sel[:, :2] - self.io.tcp(a)[:2, 3], axis=1) > .09]
            except Exception:
                pass

        def seg_d(P, a, b):
            ab = b - a
            t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-9), 0., 1.)
            return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        corner = np.array([goal[0], foot[1]])
        hs = []
        clock, clock_d = None, []
        if self.f21('fig_clock_guard') and 'alarm' not in getattr(self, 'picked', ()) and self.scene.get('alarm') is not None:
            try:
                clock = np.asarray(self.scene['alarm'].cloud, float)
                clock = clock[np.isfinite(clock).all(axis=1) & (clock[:, 2] > self.table_z + .01)]
                clock = clock if len(clock) >= 20 else None
            except Exception:
                clock = None
        for legs in ([(foot, goal)], [(foot, corner), (corner, goal)]):
            m = np.zeros(len(sel), bool)
            for a, b in legs:
                m |= seg_d(sel[:, :2], a, b) < half
            hit = sel[m]
            h = float(np.quantile(hit[:, 2], .97)) - self.table_z if len(hit) >= int(self.p.get('low_min_pts', 15)) else 0.
            if clock is not None:
                dmin = min(float(np.min(seg_d(clock[:, :2], a, b))) for a, b in legs)
                clock_d.append(round(dmin, 3))
                if dmin < half + float(self.f21('clock_hand_m') or .08):
                    h = max(h, float(np.quantile(clock[:, 2], .99)) - self.table_z + float(self.f21('clock_clear_m') or .05))
                    hs.append(h)
                    continue
            hs.append(min(h, float(self.p.get('low_max_h_m', .12))))
        self.log('lean_low_corridor', foot=np.round(foot, 4).tolist(), goal=np.round(goal, 4).tolist(),
                 h_routes=[round(h, 4) for h in hs], n=int(len(sel)), clock_d=clock_d or None)
        return hs[0], hs[1]

    def drawer_detour(self, role, travel, above):
        dr = self.scene.get('drawer')
        if role not in self.p.get('detour_roles', ['figurine']) or dr is None:
            return None
        r = top_rect(dr, band=.015)
        m = float(self.p.get('drawer_clear_m', .03))
        lo, hi = np.asarray(r['lo'], float) - m, np.asarray(r['hi'], float) + m
        a, b = travel[:2, 3], above[:2, 3]

        def hits(p0, p1):
            for t in np.linspace(0., 1., 21):
                q = p0 + t * (p1 - p0)
                if np.all(q >= lo) and np.all(q <= hi):
                    return True
            return False
        if not hits(a, b):
            return None
        w = np.array([b[0], a[1]])
        if hits(a, w) or hits(w, b):
            return None
        V = travel.copy()
        V[:2, 3] = w
        self.log('lean_detour', via=np.round(w, 4).tolist())
        return V

    def pick(self, plan):
        self.f21_hold = {}
        self.f21_tilt_deg = 0.
        arm = plan['arm']
        c0 = self.io.action_count
        self.held_override = {}
        self.last_pick_ik = None
        try:
            legs = [plan['pre']]
            if plan.get('role') in self.p.get('high_approach_roles', ['figurine']):
                hi = plan['pre'].copy()
                hi[2, 3] = max(hi[2, 3], float(self.io.tcp(arm)[2, 3]))
                try:
                    self.path({arm: [hi]}, {arm: 1})
                except IKFailure as exc:
                    self.log('lean_prehigh_skip', arm=arm, diag=str(exc)[:200])
            try:
                self.path({arm: legs}, {arm: 1})
            except IKFailure as exc:
                if plan.get('q_pre') is None:
                    raise
                self.log('lean_pre_joint_fallback', arm=arm, diag=str(exc)[:160])
                q = self.wrap(plan['q_pre'], self.io.joints(arm))
                self.joint_move(arm, plan['q_pre'] if q is None else q, 1)
                if not self.reached(arm, plan['pre'], (.02, .1)):
                    raise IKFailure(dict(reason='pre_joint_fallback_not_reached', arm=arm))
            self.path({arm: [plan['grasp']]}, {arm: 1}, step=float(self.p.get('approach_step_m', .03)),
                      final_tol=(.005, .06))
            stall_m = float(self.p.get('fig_stall_abort_m', 0.))
            if plan.get('role') == 'figurine' and stall_m > 0:
                gap = float(np.linalg.norm(self.io.tcp(arm)[:3, 3] - plan['grasp'][:3, 3]))
                if gap > stall_m and getattr(self, 'fig_stall_aborts', 0) < int(self.p.get('fig_stall_abort_max', 2)):
                    self.fig_stall_aborts = getattr(self, 'fig_stall_aborts', 0) + 1
                    if not hasattr(self, 'ban_grasps'):
                        self.ban_grasps = set()
                    self.ban_grasps.add(('figurine', arm, plan.get('tilt'), plan.get('closing')))
                    self.log('lean_fig_stall_abort', arm=arm, gap=round(gap, 4), tilt=plan.get('tilt'),
                             closing=plan.get('closing'))
                    try:
                        self.path({arm: [plan['pre']]}, {arm: 1}, step=.01)
                    except IKFailure:
                        self.up(arm, .06, 1)
                    self.clear_up(arm, plan)
                    return False, self.io.action_count - c0
            self.snap(arm, 'pregrasp')
            two = dict(self.p.get('fig_two_step_close', {})).get(plan.get('kind') or '')
            if plan.get('role') == 'figurine' and two:
                n_all = int(self.p.get('close_actions', 10))
                n_l = int(two.get('light_actions', 4))
                g1 = float(np.clip((float(plan.get('grip_f', .03)) + float(two.get('margin_m', .004)) + .01) / .054, 0., 1.))
                self.hold({arm: g1}, n_l)
                self.log('lean_two_step_close', kind=plan.get('kind'), g=round(g1, 3), light=n_l)
                self.hold({arm: 0}, max(n_all - n_l, 4))
            else:
                self.hold({arm: 0}, int(self.p.get('close_actions', 10)))
            if plan.get('role') == 'figurine' and plan.get('f21_neck') and self.f21('slim_neck_up_m') is not None:
                try:
                    f0 = float(np.mean(np.asarray(self.io.fingers(arm), float)))
                except Exception:
                    f0 = None
                gf = float(plan.get('grip_f', .03))
                if f0 is not None and float(self.f21('slim_neck_shut_m') or -.008) < f0 \
                        < float(self.f21('slim_neck_ratio') or .5) * gf:
                    g1 = float(np.clip((gf + .014) / .054, 0., 1.))
                    self.hold({arm: g1}, 3)
                    T1 = self.io.tcp(arm).copy()
                    T1[2, 3] += float(plan['f21_neck'])
                    moved = True
                    try:
                        self.path({arm: [T1]}, {arm: g1}, step=.005)
                    except IKFailure:
                        moved = False
                    self.hold({arm: g1}, 2)
                    self.hold({arm: 0}, 8)
                    try:
                        f1 = float(np.mean(np.asarray(self.io.fingers(arm), float)))
                    except Exception:
                        f1 = None
                    self.log('f21_slim_neck', f0=round(f0, 4), f1=None if f1 is None else round(f1, 4), grip_f=round(gf, 4),
                             dz=float(plan['f21_neck']), moved=moved)
                else:
                    self.log('f21_slim_neck_skip', f0=None if f0 is None else round(f0, 4), grip_f=round(gf, 4))
            if plan.get('role') == 'figurine' and self.p.get('fig_pre_lift_hold', False):
                T1 = self.io.tcp(arm).copy()
                T1[2, 3] += float(self.p.get('fig_pre_lift_m', .01))
                try:
                    self.path({arm: [T1]}, {arm: 0}, step=.005)
                except IKFailure:
                    pass
                self.hold({arm: 0}, 2)
                h1 = self.holding(arm)
                self.log('lean_pre_lift_hold', held=None if h1 is None else bool(h1))
                if h1 is False and getattr(self, 'pre_lift_regrips', 0) < int(self.p.get('fig_pre_lift_max', 1)):
                    self.pre_lift_regrips = getattr(self, 'pre_lift_regrips', 0) + 1
                    try:
                        self.path({arm: [plan['grasp']]}, {arm: 0}, step=.005, abort_stuck=.015, final_tol=(.006, .06))
                    except IKFailure as exc:
                        self.log('lean_pre_lift_regrip_ik', diag=str(exc)[:120])
                    g2 = float(np.clip((float(plan.get('grip_f', .03)) + .02) / .054, 0., 1.))
                    self.hold({arm: g2}, 3)
                    self.hold({arm: 0}, 6)
                    self.log('lean_pre_lift_regrip', g=round(g2, 3), n=int(self.pre_lift_regrips))
            self.picked.add(plan.get('role'))
            self.rot_ref = None
            if plan.get('role') == 'figurine' and self.p.get('fig_rot_check', False):
                ref = _wrist_fig_mask(self, arm, 'rot_ref')
                self.rot_ref = None if ref is None else _central_parts(ref)
            if plan.get('role') in self.p.get('thin_grasp_roles', ['alarm', 'alarm_stage']):
                try:
                    f = float(np.mean(np.asarray(self.io.fingers(arm), float)))
                except Exception:
                    f = 1.
                if self.p.get('fingers_command_only', True):
                    f = 1.
                shut = (plan.get('role') in self.p.get('thin_shut_lift_roles', [])
                        and f < float(self.p.get('thin_shut_m', .002)))
                if shut:
                    self.log('lean_thin_shut_lift', role=plan.get('role'), fingers=round(f, 4))
                if f < float(self.p.get('alarm_thin_finger_m', .01)) and not shut:
                    self.log('lean_thin_grasp', role=plan.get('role'), fingers=round(f, 4))
                    for k in range(1, 5):
                        self.hold({arm: k / 4.}, 1)
                    self.hold({arm: 1}, 2)
                    try:
                        self.path({arm: [plan['pre']]}, {arm: 1}, step=.02)
                    except IKFailure:
                        self.up(arm, .06, 1)
                    return False, self.io.action_count - c0
            if plan.get('role') in self.p.get('lift_verify_roles', ['figurine']):
                ok, why = self.lift_verify(arm, plan)
                if not ok and self.api_confirm_held(arm, plan, 'lift_verify'):
                    ok, why = True, 'api_held'
                if not ok:
                    zf = float(plan['grasp'][2, 3]) - self.table_z
                    if why == 'fingers_shut' and self.p.get('shut_reach_retry', True):
                        self.fig_reach_extra = min(getattr(self, 'fig_reach_extra', 0.) + float(
                            self.p.get('shut_reach_step_m', .015)), float(self.p.get('shut_reach_max_m', .03)))
                    else:
                        self.bad_fig_z.append(zf)
                    self.log('lean_lift_verify_fail', why=why, z=round(zf, 3),
                             reach_extra=round(getattr(self, 'fig_reach_extra', 0.), 3))
                    D = plan['grasp'].copy()
                    try:
                        self.path({arm: [D]}, {arm: 0}, step=.005)
                    except IKFailure:
                        pass
                    if plan.get('role') == 'figurine' and self.p.get('fig_soft_putdown', False):
                        self.fig_soft_release(arm, plan, lower=False)
                        return False, self.io.action_count - c0
                    for k in range(1, 7):
                        self.hold({arm: k / 6.}, 1)
                    try:
                        self.path({arm: [plan['pre']]}, {arm: 1}, step=.02)
                    except IKFailure:
                        self.up(arm, .06, 1)
                    self.clear_up(arm, plan)
                    return False, self.io.action_count - c0
            lift_step = float(self.p.get('slow_lift_step_m', .01)) \
                if plan.get('role') in self.p.get('slow_lift_roles', ['figurine']) else .04
            self.dq_max = float(dict(self.p.get('carry_dq', {})).get(plan.get('role'), .10))
            try:
                self.path({arm: [plan['lift']]}, {arm: 0}, step=lift_step,
                          abort_stuck=float(self.p.get('stuck_abort_m', .04)))
                self.hold({arm: 0}, int(dict(self.p.get('post_lift_hold', {})).get(plan.get('role'), 0)))
            finally:
                self.dq_max = .10
            if getattr(self, 'rot_ref', None) is not None and _fig_rotated(self, arm, self.rot_ref, 'rot_lift'):
                return self.rot_putback(arm, plan, c0, 'lift')
        except IKFailure as exc:
            self.dq_max = .10
            self.last_pick_ik = str(exc)
            self.log('lean_pick_ik', arm=arm, diag=str(exc)[:300])
            if plan.get('role') == 'figurine' and self.p.get('fig_pickik_ban', False):
                if not hasattr(self, 'ban_grasps'):
                    self.ban_grasps = set()
                self.ban_grasps.add(('figurine', arm, plan.get('tilt'), plan.get('closing')))
                self.log('lean_fig_pickik_ban', arm=arm, tilt=plan.get('tilt'), closing=plan.get('closing'))
            self.up(arm, .08, 1)
            return False, self.io.action_count - c0
        held = self.holding(arm)
        self.log('lean_pick', arm=arm, held=held, fingers=np.asarray(self.io.fingers(arm)).round(4).tolist(),
                 actions=self.io.action_count - c0)
        hm = self.f21('slim_hold_m')
        if held and hm is not None and plan.get('role') == 'figurine' and plan.get('kind') == 'slim':
            try:
                f = float(np.mean(np.asarray(self.io.fingers(arm), float)))
            except Exception:
                f = 0.
            if f > float(hm) + float(self.f21('slim_hold_min_m') or .004):
                self.f21_hold = {arm: float(np.clip((f - float(hm)) / .054, 0., 1.))}
            self.log('f21_slim_hold', fingers=round(f, 4), g=None if not self.f21_hold else round(self.f21_hold[arm], 3))
        return bool(held), self.io.action_count - c0

    def clear_up(self, arm, plan):
        if plan.get('role') not in self.p.get('safe_home_roles', ['figurine']):
            return
        T = self.io.tcp(arm).copy()
        T[2, 3] = max(float(T[2, 3]), self.table_z + float(plan.get('h', .1)) + float(self.p.get('fail_clear_m', .04)))
        try:
            self.path({arm: [T]}, {arm: 1}, step=.02)
        except IKFailure:
            self.up(arm, .05, 1)
        self.safe_home(arm)

    def api_confirm_held(self, arm, plan, stage):
        if not self.p.get('api_held_review', False) or plan.get('role') != 'figurine':
            return False
        if getattr(self, 'api_held_calls', 0) >= int(self.p.get('api_held_max_calls', 6)):
            return False
        self.api_held_calls = getattr(self, 'api_held_calls', 0) + 1
        held = _api_held(self, arm, plan, stage)
        if held:
            self.held_override = {arm: True}
            return True
        return False

    def holding(self, arm):
        if getattr(self, 'held_override', {}).get(arm):
            return True
        h = self.sk._jaw_contact(arm)
        if self.p.get('fingers_command_only', True):
            return h
        try:
            f = float(np.mean(np.asarray(self.io.fingers(arm), float)))
        except Exception:
            return h
        if h and f < float(self.p.get('hold_min_finger_m', .0045)):
            return False
        return h

    def head_points(self, stage):
        self.ctx.perception.observe(stage)
        f = self.ctx.perception._last
        K, Tc = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
        pts = backproject(f['depth'], K, Tc, stride=int(self.p.get('inhand_stride', 2)))
        pts = pts[np.isfinite(pts).all(axis=1)]
        return pts, Tc

    def lift_verify(self, arm, plan):
        dz = float(self.p.get('lift_verify_m', .03))
        T = self.io.tcp(arm).copy()
        T[2, 3] += dz
        self.dq_max = float(dict(self.p.get('carry_dq', {})).get(plan.get('role'), .10))
        try:
            self.path({arm: [T]}, {arm: 0}, step=.01)
        except IKFailure:
            pass
        finally:
            self.dq_max = .10
        self.hold({arm: 0}, 2)
        shut = not self.holding(arm)
        veto = plan.get('role') == 'figurine' and self.p.get('fig_shut_veto', False)
        if shut and not (self.p.get('shut_foot_check', False) or veto):
            return False, 'fingers_shut'
        foot = plan.get('foot_xy')
        if shut and foot is None:
            return False, 'fingers_shut'
        if foot is None:
            return True, 'no_foot'
        try:
            pts, _ = self.head_points('lift_verify')
        except Exception as exc:
            self.log('lean_lift_verify_unavailable', error=str(exc)[:160])
            return True, 'no_frame'
        r = float(self.p.get('lift_verify_r_m', .025))
        near = pts[np.linalg.norm(pts[:, :2] - np.asarray(foot, float), axis=1) < r]
        lo = near[(near[:, 2] > self.table_z + .006) & (near[:, 2] < self.table_z + dz - .008)]
        tab = near[np.abs(near[:, 2] - self.table_z) <= .004]
        self.log('lean_lift_verify', foot=np.round(foot, 4).tolist(), n_low=int(len(lo)), n_table=int(len(tab)),
                 n=int(len(near)))
        if shut:
            stayed = len(lo) >= max(8, float(self.p.get('lift_verify_frac', .03)) * len(near))
            lifted = len(near) >= 15 and len(lo) <= 2 and len(tab) >= .5 * len(near)
            self.log('lean_shut_foot_check', lifted=bool(lifted), stayed=bool(stayed))
            if lifted:
                self.held_override = {arm: True}
                return True, 'shut_but_lifted'
            if veto and len(near) >= 15 and len(lo) < max(int(self.p.get('lift_verify_min_n', 8)),
                                                         float(self.p.get('lift_verify_frac', .03)) * len(near)):
                hang = None
                if self.p.get('fig_shut_veto_strict', False):
                    rel0 = plan.get('foot_rel')
                    try:
                        plan['foot_rel'] = np.asarray(foot, float) - np.asarray(plan['grasp'][:2, 3], float)
                        hang = self.measure_foot(arm, plan)
                    except Exception as exc:
                        self.log('lean_shut_veto_error', error=str(exc)[:160])
                    finally:
                        plan['foot_rel'] = rel0
                        plan['untrusted'] = None
                    if hang is None:
                        self.log('lean_shut_veto', ok=False, n_low=int(len(lo)), n=int(len(near)))
                        return False, 'fingers_shut'
                self.log('lean_shut_veto', ok=True, n_low=int(len(lo)), n=int(len(near)),
                         hang=None if hang is None else np.round(hang, 4).tolist())
                self.held_override = {arm: True}
                return True, 'shut_veto'
            return False, 'fingers_shut'
        if len(near) < 15:
            return True, 'occluded'
        if len(lo) >= max(int(self.p.get('lift_verify_min_n', 8)), float(self.p.get('lift_verify_frac', .03)) * len(near)):
            return False, 'foot_stayed'
        return True, 'lifted'

    def measure_foot(self, arm, plan, src=None):
        """Head depth only: xy of the held figure's foot from the points in a thin band just above its bottom (TCP height minus grasp offset) near where the foot should hang; drawer and unmoved items masked out."""
        try:
            pts, Tc = self.head_points('inhand_foot') if src is None else src
        except Exception as exc:
            self.log('lean_inhand_unavailable', error=str(exc)[:200])
            return None
        tcp = self.io.tcp(arm)[:3, 3]
        zb = float(tcp[2]) - float(plan['offset'])
        band = min(float(self.p.get('base_band_m', .03)), .3 * float(plan.get('h', .1)))
        exp = tcp[:2] + np.asarray(plan.get('foot_rel', np.zeros(2)), float)
        if src is not None and plan.get('goal_xy') is not None:
            exp = np.asarray(plan['goal_xy'], float)
        sel = pts[(pts[:, 2] > zb + .003) & (pts[:, 2] < zb + band)]
        sel = sel[np.linalg.norm(sel[:, :2] - exp, axis=1) < float(self.p.get('inhand_radius_m', .06))]
        for role in ('drawer', 'alarm', 'keyboard', 'mouse'):
            o = self.scene.get(role)
            if o is None or (role in self.picked and role != 'drawer'):
                continue
            cl = np.asarray(o.cloud, float)
            cl = cl[np.isfinite(cl).all(axis=1)] if len(cl) else cl
            if len(cl) >= 10 and len(sel):
                b0, b1 = np.quantile(cl[:, :2], .01, axis=0) - .01, np.quantile(cl[:, :2], .99, axis=0) + .01
                sel = sel[~(np.all(sel[:, :2] > b0, axis=1) & np.all(sel[:, :2] < b1, axis=1))]
        prox = float(self.p.get('foot_hand_prox_m', 0.))
        sel0 = sel
        try:
            if prox > 0 and len(sel):
                from scipy.spatial import cKDTree
                gf = float(plan.get('grip_f', .03))
                hp = self.io.hand_points(arm, self.io.tcp(arm), [gf - .004, gf, gf + .004])
                d, _ = cKDTree(hp).query(sel, k=1)
                sel = sel[d > prox]
                self.log('lean_foot_prox', n0=int(len(sel0)), n=int(len(sel)),
                         n_zcut=int(np.sum(sel0[:, 2] < float(hp[:, 2].min()) - .01)))
            else:
                hz = float(self.io.hand_min_z(arm, live=True))
                sel = sel[sel[:, 2] < hz - .01]
        except Exception as exc:
            if prox > 0:
                self.log('lean_foot_prox_error', error=str(exc)[:160])
                try:
                    sel = sel0[sel0[:, 2] < float(self.io.hand_min_z(arm, live=True)) - .01]
                except Exception:
                    sel = sel0
        n = int(len(sel))
        if n < int(self.p.get('inhand_min_pts', 25)):
            self.log('lean_inhand_few', n=n, zb=round(zb, 4), expect=np.round(exp, 4).tolist())
            return None
        xy = np.median(sel[:, :2], axis=0)
        view = unit(np.r_[xy - Tc[:2, 3], 0.])[:2]
        xy = xy + view * float(self.p.get('view_bias_frac', .25)) * float(plan.get('obs_width', .05))
        fit = self.foot_fit(sel, zb, bands=(float(self.p.get('fig_eye_fit_band_m', .03)),) if src is not None else None) \
            if self.p.get('fig_fit', True) and plan.get('role') == 'figurine' else None
        if src is not None and fit is None:
            self.log('lean_eye_nofit', n=n, med=np.round(xy, 4).tolist())
            return None
        if fit is not None and float(np.linalg.norm(fit[0] - xy)) <= float(
                self.p.get('fig_eye_fit_max_dev_m', .06) if src is not None else self.p.get('fig_fit_max_dev_m', .04)):
            self.log('lean_inhand_fit', med=np.round(xy, 4).tolist(), fit=np.round(fit[0], 4).tolist(),
                     r=round(fit[1], 4), n_fit=fit[2])
            xy = np.asarray(fit[0], float)
        spread = np.quantile(sel[:, :2], .9, axis=0) - np.quantile(sel[:, :2], .1, axis=0)
        self.log('lean_inhand_foot', n=n, foot=np.round(xy, 4).tolist(), expect=np.round(exp, 4).tolist(),
                 spread=np.round(spread, 4).tolist(), zb=round(zb, 4))
        if float(np.max(spread)) > float(self.p.get('inhand_max_spread_m', .09)):
            return None
        if float(np.linalg.norm(xy - exp)) > float(self.p.get('inhand_max_dev_m', .03)):
            self.log('lean_inhand_untrusted', dev=round(float(np.linalg.norm(xy - exp)), 4))
            if self.p.get('fig_untrusted_pair', False) and plan.get('role') == 'figurine':
                rel = xy - tcp[:2]
                prev = plan.get('untrusted')
                plan['untrusted'] = rel
                if prev is not None and float(np.linalg.norm(rel - prev)) < float(self.p.get('fig_untrusted_agree_m', .008)):
                    self.log('lean_untrusted_pair', rel=np.round(rel, 4).tolist(),
                             agree=round(float(np.linalg.norm(rel - prev)), 4))
                    return xy
            return None
        plan['untrusted'] = None
        return xy

    def fig_tilt(self, arm, plan):
        try:
            pts, _ = self.head_points('fig_tilt')
        except Exception as exc:
            self.log('lean_tilt_unavailable', error=str(exc)[:200])
            return None
        T = self.io.tcp(arm)
        tcp = T[:3, 3]
        zb = float(tcp[2]) - float(plan['offset'])
        try:
            hz = float(self.io.hand_min_z(arm, live=True)) - .01
        except Exception:
            hz = float(tcp[2]) - .03
        exp = tcp[:2] + np.asarray(plan.get('foot_rel', np.zeros(2)), float)
        sel = pts[(pts[:, 2] > zb + .01) & (pts[:, 2] < hz)]
        sel = sel[np.linalg.norm(sel[:, :2] - .5 * (exp + tcp[:2]), axis=1) < float(self.p.get('tilt_radius_m', .08))]
        for role in ('drawer', 'alarm', 'keyboard', 'mouse'):
            o = self.scene.get(role)
            if o is None or (role in self.picked and role != 'drawer'):
                continue
            cl = np.asarray(o.cloud, float)
            cl = cl[np.isfinite(cl).all(axis=1)] if len(cl) else cl
            if len(cl) >= 10 and len(sel):
                b0, b1 = np.quantile(cl[:, :2], .01, axis=0) - .01, np.quantile(cl[:, :2], .99, axis=0) + .01
                sel = sel[~(np.all(sel[:, :2] > b0, axis=1) & np.all(sel[:, :2] < b1, axis=1))]
        step = float(self.p.get('tilt_slice_m', .015))
        zs, xys = [], []
        for z0 in np.arange(zb + .01, hz, step):
            s = sel[(sel[:, 2] >= z0) & (sel[:, 2] < z0 + step)]
            if len(s) >= int(self.p.get('tilt_slice_min_pts', 6)):
                zs.append(float(np.median(s[:, 2])))
                xys.append(np.median(s[:, :2], axis=0))
        above = False
        if (len(zs) < int(self.p.get('tilt_min_slices', 4)) or max(zs) - min(zs) < float(self.p.get('tilt_min_span_m', .05))) \
                and self.f21('tilt_above'):
            zs, xys = self._f21_tilt_above(pts, T, plan, zb)
            above = True
        if len(zs) < int(self.p.get('tilt_min_slices', 4)) or max(zs) - min(zs) < float(self.p.get('tilt_min_span_m', .05)):
            self.log('lean_tilt', n=int(len(sel)), slices=len(zs), phi=None, above=above)
            return None
        zs, xys = np.asarray(zs), np.asarray(xys)
        A = np.c_[zs - zs.mean(), np.ones(len(zs))]
        slope = np.linalg.lstsq(A, xys, rcond=None)[0][0]
        a = unit(np.r_[slope, 1.])
        w = unit(np.asarray(T[:3, 1], float))
        ap = a - float(a @ w) * w
        phi = float(np.arctan2(float(w @ np.cross(ap, np.array([0., 0., 1.]))), float(ap[2])))
        self.f21_tilt_deg = float(np.degrees(np.arccos(min(a[2], 1.))))
        self.log('lean_tilt', n=int(len(sel)), slices=len(zs), span=round(float(zs.max() - zs.min()), 4),
                 slope=np.round(slope, 3).tolist(), tilt_deg=round(float(np.degrees(np.arccos(min(a[2], 1.)))), 1),
                 phi_deg=round(float(np.degrees(phi)), 1), w=np.round(w, 3).tolist(), above=above)
        if above and abs(phi) > np.radians(float(self.f21('tilt_above_max_deg') or 35.)):
            return None
        return phi

    def _f21_tilt_above(self, pts, T, plan, zb):
        """Slices (z medians, xy medians) of the held figure's body above the hand; ([], []) when too few."""
        tcp = np.asarray(T[:3, 3], float)
        hb = -np.asarray(T[:3, 0], float)[:2]
        n = float(np.linalg.norm(hb))
        if n < .3:
            return [], []
        hb = hb / n
        z_lo = float(tcp[2]) + float(self.f21('tilt_above_dz_m') or .035)
        z_hi = zb + float(plan.get('h') or .15) + .02
        d = pts[:, :2] - tcp[:2]
        dz = pts[:, 2] - float(tcp[2])
        sel = pts[(pts[:, 2] > z_lo) & (pts[:, 2] < z_hi) & (np.linalg.norm(d, axis=1) < .07) & (d @ hb < .5 * dz)]
        for role in ('drawer', 'alarm', 'keyboard', 'mouse'):
            o = self.scene.get(role)
            if o is None or (role in self.picked and role != 'drawer'):
                continue
            cl = np.asarray(o.cloud, float)
            cl = cl[np.isfinite(cl).all(axis=1)] if len(cl) else cl
            if len(cl) >= 10 and len(sel):
                b0, b1 = np.quantile(cl[:, :2], .01, axis=0) - .01, np.quantile(cl[:, :2], .99, axis=0) + .01
                sel = sel[~(np.all(sel[:, :2] > b0, axis=1) & np.all(sel[:, :2] < b1, axis=1))]
        step = float(self.p.get('tilt_slice_m', .015))
        zs, xys = [], []
        for z0 in np.arange(z_lo, z_hi, step):
            s = sel[(sel[:, 2] >= z0) & (sel[:, 2] < z0 + step)]
            if len(s) >= int(self.p.get('tilt_slice_min_pts', 6)):
                zs.append(float(np.median(s[:, 2])))
                xys.append(np.median(s[:, :2], axis=0))
        self.log('f21_tilt_above', n=int(len(sel)), slices=len(zs), z_lo=round(z_lo, 4), z_hi=round(z_hi, 4))
        return zs, xys

    def tilt_comp(self, arm, plan, mid):
        lo, hi = (np.radians(float(v)) for v in self.p.get('tilt_comp_deg', [8, 45]))
        best = None
        for i in range(int(self.p.get('tilt_reads', 2))):
            phi = self.fig_tilt(arm, plan)
            if phi is None:
                snap = plan.get('snap') or {}
                if i == 0 and snap.get('phi') is not None and self.p.get('fig_snap_tilt', True):
                    best = float(snap['phi'])
                    self.log('lean_snap_tilt', phi_deg=round(float(np.degrees(best)), 1))
                    if abs(best) < lo:
                        return mid
                    break
                return mid
            best = phi if best is None else .5 * (best + phi)
            if abs(phi) < lo:
                return mid
            self.hold({arm: 0}, 1)
        phi = float(best) * float(self.p.get('tilt_comp_gain', 1.))
        if not lo <= abs(phi) <= hi:
            self.log('lean_tilt_comp', phi_deg=round(float(np.degrees(phi)), 1), done=False, why='range')
            return mid
        T = self.io.tcp(arm).copy()
        w = unit(np.asarray(T[:3, 1], float))
        K = np.array([[0., -w[2], w[1]], [w[2], 0., -w[0]], [-w[1], w[0], 0.]])
        Rc = np.eye(3) + np.sin(phi) * K + (1 - np.cos(phi)) * K @ K
        T2 = T.copy()
        T2[:3, :3] = Rc @ T[:3, :3]
        if self.solve(arm, T2) is None:
            self.log('lean_tilt_comp', phi_deg=round(float(np.degrees(phi)), 1), done=False, why='no_ik')
            return mid
        try:
            self.path({arm: [T2]}, {arm: 0}, step=.01, final_tol=(.006, .06))
        except IKFailure as exc:
            self.log('lean_tilt_comp', phi_deg=round(float(np.degrees(phi)), 1), done=False, why=str(exc)[:80])
            return mid
        self.hold({arm: 0}, int(self.p.get('hang_settle_actions', 8)))
        R2 = Rc @ np.asarray(plan['place'][:3, :3], float)
        place = plan['place'].copy()
        place[:3, :3] = R2
        mid2 = mid.copy()
        mid2[:3, :3] = R2
        if self.solve(arm, place) is None or self.solve(arm, mid2) is None:
            self.log('lean_tilt_comp', phi_deg=round(float(np.degrees(phi)), 1), done=True, place_ik=False)
            mid2 = mid.copy()
            mid2[:3, :3] = T2[:3, :3]
            place[:3, :3] = T2[:3, :3]
        plan['place'] = place
        plan['R'] = np.asarray(place[:3, :3], float)
        self.log('lean_tilt_comp', phi_deg=round(float(np.degrees(phi)), 1), done=True)
        if self.p.get('tilt_recheck', True):
            self.fig_tilt(arm, plan)
        return mid2

    def inhand_correct(self, arm, plan):
        """Shift the held figure (hanging above the stand) until its measured foot is over the goal; returns the
        xy shift applied (to be applied to the final place pose too)."""
        goal = np.asarray(plan['goal_xy'], float)
        total = np.zeros(2)
        cap = float(self.p.get('inhand_max_shift_m', .045))
        best_n, best_total = None, np.zeros(2)
        for k in range(int(self.p.get('inhand_iters', 3))):
            foot = self.measure_foot(arm, plan)
            if foot is None:
                if k == 0 and plan.get('snap') is not None and self.p.get('fig_snap_shift', True):
                    total = self.snap_shift(arm, plan, goal, cap)
                break
            reads = [foot]
            for _ in range(int(self.p.get('inhand_reads', 1)) - 1):
                self.hold({arm: 0}, 1)
                f2 = self.measure_foot(arm, plan)
                if f2 is not None:
                    reads.append(f2)
            if len(reads) > 1:
                foot = np.median(np.asarray(reads, float), axis=0)
                self.log('lean_inhand_reads', n=len(reads), reads=np.round(reads, 4).tolist(),
                         spread=round(float(np.max(np.ptp(np.asarray(reads, float), axis=0))), 4))
            e = foot - goal
            n = float(np.linalg.norm(e))
            self.log('lean_inhand', k_iter=k, err=np.round(e, 4).tolist(), dist=round(n, 4),
                     total=np.round(total, 4).tolist())
            if n < float(self.p.get('inhand_tol_m', .006)) or n > float(self.p.get('inhand_max_err_m', .06)):
                break
            if best_n is not None and n > best_n - float(self.p.get('inhand_min_gain_m', .003)):
                self.log('lean_inhand_stop', dist=round(n, 4), best=round(best_n, 4))
                if float(np.linalg.norm(best_total - total)) > .002:
                    T = self.io.tcp(arm).copy()
                    T[:2, 3] += best_total - total
                    try:
                        self.path({arm: [T]}, {arm: 0}, step=.01)
                        total = best_total
                    except IKFailure:
                        pass
                break
            if best_n is None or n < best_n:
                best_n, best_total = n, total.copy()
            new = total - float(self.p.get('inhand_gain', 1.)) * e
            if float(np.linalg.norm(new)) > cap:
                new = new * cap / float(np.linalg.norm(new))
            T = self.io.tcp(arm).copy()
            T[:2, 3] += new - total
            if self.solve(arm, T) is None:
                break
            try:
                self.path({arm: [T]}, {arm: 0}, step=.01)
            except IKFailure:
                break
            total = new
            self.hold({arm: 0}, int(self.p.get('inhand_settle_actions', 4)))
        return total

    def fig_snapshot(self, arm, plan):
        plan['snap'] = None
        self.hold({arm: 0}, int(self.p.get('fig_snap_settle', 3)))
        T = self.io.tcp(arm).copy()
        rel0 = plan.get('foot_rel')
        try:
            plan['foot_rel'] = np.asarray(plan['foot_xy'], float) - np.asarray(plan['grasp'][:2, 3], float)
            foot = self.measure_foot(arm, plan)
            phi = self.fig_tilt(arm, plan) if foot is not None else None
        except Exception as exc:
            self.log('lean_snap', ok=False, error=str(exc)[:160])
            return
        finally:
            plan['foot_rel'] = rel0
            plan['untrusted'] = None
        if foot is None:
            self.log('lean_snap', ok=False)
            return
        zb = float(T[2, 3]) - float(plan['offset'])
        v = T[:3, :3].T @ (np.r_[foot, zb] - T[:3, 3])
        plan['snap'] = dict(v=v, phi=phi)
        self.log('lean_snap', ok=True, rel=np.round(np.asarray(foot) - T[:2, 3], 4).tolist(),
                 phi_deg=None if phi is None else round(float(np.degrees(phi)), 1))

    def snap_shift(self, arm, plan, goal, cap):
        T = self.io.tcp(arm).copy()
        foot = T[:3, 3] + T[:3, :3] @ np.asarray(plan['snap']['v'], float)
        e = foot[:2] - goal
        n = float(np.linalg.norm(e))
        self.log('lean_snap_shift', err=np.round(e, 4).tolist(), dist=round(n, 4))
        if n < float(self.p.get('inhand_tol_m', .006)) or n > float(self.p.get('inhand_max_err_m', .06)):
            return np.zeros(2)
        new = -float(self.p.get('fig_snap_gain', .8)) * e
        if float(np.linalg.norm(new)) > cap:
            new = new * cap / float(np.linalg.norm(new))
        T2 = T.copy()
        T2[:2, 3] += new
        if self.solve(arm, T2) is None:
            return np.zeros(2)
        try:
            self.path({arm: [T2]}, {arm: 0}, step=.01)
        except IKFailure:
            return np.zeros(2)
        self.hold({arm: 0}, int(self.p.get('inhand_settle_actions', 4)))
        return new

    def contact_correct(self, arm, plan, low):
        eye = None
        try:
            self._contact_correct(arm, plan, low)
        finally:
            if getattr(self, 'eye', None) is not None:
                self.eye_close()

    def _contact_correct(self, arm, plan, low):
        goal = np.asarray(plan['goal_xy'], float)
        for k in range(int(self.p.get('contact_iters', 2))):
            eye = getattr(self, 'eye', None)
            foot = self.measure_foot(arm, plan, src=self.eye_points() if eye is not None else None)
            if (foot is None and k == 0 and eye is None and self.p.get('fig_eye', False)
                    and plan.get('role') == 'figurine' and self.eye_open(arm, plan)):
                foot = self.measure_foot(arm, plan, src=self.eye_points())
                self.log('lean_eye_foot', found=foot is not None,
                         err=None if foot is None else np.round(foot - goal, 4).tolist())
            if foot is None:
                self.log('lean_contact_check', k_iter=k, foot=None)
                return
            e = foot - goal
            n = float(np.linalg.norm(e))
            self.log('lean_contact_check', k_iter=k, err=np.round(e, 4).tolist(), dist=round(n, 4))
            if n < float(self.p.get('contact_tol_m', .012)) or n > float(self.p.get('contact_max_err_m', .06)):
                return
            T = self.io.tcp(arm).copy()
            T[2, 3] += float(self.p.get('contact_lift_m', .012))
            S = T.copy()
            S[:2, 3] -= float(self.p.get('contact_gain', .9)) * e
            D = S.copy()
            D[2, 3] = float(low[2, 3])
            try:
                self.path({arm: [T]}, {arm: 0}, step=.005)
                self.path({arm: [S]}, {arm: 0}, step=.01, abort_stuck=.03)
                self.hold({arm: 0}, int(self.p.get('inhand_settle_actions', 4)))
                if plan.get('role') == 'figurine' and self.f21('contact_descent'):
                    self.f21_descent(arm, D, 'contact_correct')
                else:
                    self.path({arm: [D]}, {arm: 0}, step=.005, final_tol=(.006, .06))
                    self.hold({arm: 0}, int(self.p.get('settle_actions', 3)))
            except IKFailure as exc:
                self.log('lean_contact_ik', diag=str(exc)[:160])
                try:
                    self.path({arm: [D]}, {arm: 0}, step=.005)
                except IKFailure:
                    pass
                return

    def eye_open(self, arm, plan):
        E = dict(self.p.get('fig_eye_cfg') or {})
        others = [a for a in self.io.arms if a != arm]
        if not others or getattr(self, 'bg', None) is not None or not hasattr(self.sk, 'kin'):
            return False
        eye_arm = others[0]
        c0 = self.io.action_count
        try:
            q0 = np.asarray(self.io.joints(eye_arm), float).copy()
            if 'eye_X' not in self.__dict__:
                self.eye_X = {}
            if eye_arm not in self.eye_X:
                info = self.ctx.perception.observe_wrist(eye_arm, 'eye_cal')
                if not info.get('available'):
                    self.log('lean_eye', ok=False, why='no_wrist')
                    return False
                Tw = np.asarray(info['T_world_camera'], float)
                self.eye_X[eye_arm] = np.linalg.inv(self.io.tcp(eye_arm)) @ Tw
            X = self.eye_X[eye_arm]
            Xi = np.linalg.inv(X)
            tcp = self.io.tcp(arm)[:3, 3]
            zb = float(tcp[2]) - float(plan['offset'])
            goal = np.asarray(plan['goal_xy'], float)
            c = np.r_[goal, zb + float(E.get('aim_up', .015))]
            base_e = self.io.base_transform(eye_arm)[:2, 3]
            d0 = unit(np.r_[base_e - goal, 0.])[:2]
            qa = np.asarray(self.io.joints(arm), float)
            other_pts = np.asarray(self.sk.kin.body_points_at(arm, qa), float)
            h = float(plan.get('h', .15))
            fig_lo, fig_hi = zb, zb + h + .02
            clear = float(E.get('clear_m', .06))
            from scipy.spatial import cKDTree
            tree = cKDTree(other_pts)

            why = {}

            def body_ok(q):
                pts = np.asarray(self.sk.kin.body_points_at(eye_arm, q), float)
                far = np.linalg.norm(pts[:, :2] - base_e, axis=1) > float(E.get('base_r', .15))
                if np.any(pts[far, 2] < self.table_z + float(E.get('table_clear', .05))):
                    why['table'] = why.get('table', 0) + 1
                    return False
                d, _ = tree.query(pts, distance_upper_bound=clear)
                if np.any(np.isfinite(d)):
                    why['arm'] = why.get('arm', 0) + 1
                    return False
                fz = (pts[:, 2] > fig_lo - .01) & (pts[:, 2] < fig_hi)
                if np.any(np.linalg.norm(pts[fz, :2] - goal, axis=1) < float(E.get('fig_r', .07))):
                    why['fig'] = why.get('fig', 0) + 1
                    return False
                return True

            from scipy.spatial.transform import Rotation
            found = None
            tried = 0
            t0 = time.monotonic()
            grids = [(E.get('az_deg', [0, -30, 30, -55, 55]), E.get('dist', [.22, .28, .18]),
                      E.get('up', [.10, .16, .05]), float(E.get('search_s', 30)))]
            X2 = dict(self.p.get('fig_eye_ext') or {})
            if X2:
                grids.append((X2.get('az_deg', [80, -80, 105, -105, 130, -130]), X2.get('dist', [.25, .32, .18]),
                              X2.get('up', [.16, .22, .10]), float(X2.get('search_s', 25))))
            for gi, (azs, dists, ups, tmax) in enumerate(grids):
              if found:
                break
              if gi == 1:
                clear = float(X2.get('clear_m', clear))
                t0 = time.monotonic()
              for ang in azs:
                dh = Rotation.from_rotvec([0., 0., np.radians(float(ang))]).apply(np.r_[d0, 0.])
                for dist in dists:
                    for hz, roll in [(h_, r_) for h_ in ups for r_ in E.get('rolls', [0, 90, -90])]:
                        if time.monotonic() - t0 > tmax:
                            break
                        tried += 1
                        P = c + dh * float(dist) + np.array([0., 0., float(hz)])
                        f = unit(c - P)
                        zc = -f
                        y0 = Rotation.from_rotvec(f * np.radians(float(roll))).apply(unit(np.array([0., 0., 1.]) - f[2] * f))
                        C = np.eye(4)
                        C[:3, :3] = np.column_stack((np.cross(y0, zc), y0, zc))
                        C[:3, 3] = P
                        Tt = C @ Xi
                        q = self.solve(eye_arm, Tt)
                        if q is None:
                            why['ik'] = why.get('ik', 0) + 1
                            continue
                        if float(np.max(np.abs(q - q0)[:6])) > float(E.get('max_dq', 2.5)):
                            why['dq'] = why.get('dq', 0) + 1
                            continue
                        if not all(body_ok(q0 + t * (q - q0)) for t in (.25, .5, .75, 1.)):
                            continue
                        found = (q, dict(az=ang, dist=dist, up=hz, roll=roll, grid=gi))
                        break
                    if found:
                        break
                if found:
                    break
            if found is None:
                self.log('lean_eye', ok=False, why='no_pose', tried=tried, fails=why, arm=eye_arm,
                         X=np.round(X[:3, 3], 3).tolist(), base=np.round(base_e, 3).tolist())
                return False
            q, info = found
            self.eye = dict(arm=eye_arm, q0=q0, info=info)
            used = self.joint_move(eye_arm, q, 1, max_actions=int(E.get('move_max', 45)), dq=float(E.get('dq', .10)))
            self.hold({arm: 0, eye_arm: 1}, int(E.get('settle', 2)))
            self.log('lean_eye', ok=True, actions=self.io.action_count - c0, move=used, **info,
                     cam=np.round(self.io.tcp(eye_arm)[:3, 3], 4).tolist())
            return True
        except BudgetExhausted:
            raise
        except Exception as exc:
            self.log('lean_eye', ok=False, why='error', error=str(exc)[:200])
            if getattr(self, 'eye', None) is not None:
                self.eye_close()
            return False

    def eye_points(self):
        """World points from the idle arm's wrist depth (ft7) and that frame's camera pose."""
        e = self.eye
        info = self.ctx.perception.observe_wrist(e['arm'], 'eye_foot')
        if not info.get('available'):
            raise RuntimeError('eye wrist frame unavailable')
        f = self.ctx.perception.last_views[info['camera']]
        K, Tc = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
        pts = backproject(f['depth'], K, Tc, stride=int(self.p.get('inhand_stride', 2)))
        pts = pts[np.isfinite(pts).all(axis=1)]
        try:
            from scipy.spatial import cKDTree
            hp = self.io.hand_points(e['arm'], self.io.tcp(e['arm']), [.04, .044])
            d, _ = cKDTree(hp).query(pts, k=1)
            pts = pts[d > .03]
        except Exception:
            pass
        return pts, Tc

    def eye_close(self):
        e, self.eye = self.eye, None
        c0 = self.io.action_count
        try:
            self.joint_move(e['arm'], e['q0'], 1, max_actions=int(dict(self.p.get('fig_eye_cfg') or {}).get('move_max', 45)))
        except BudgetExhausted:
            raise
        except Exception as exc:
            self.log('lean_eye_close_error', error=str(exc)[:160])
        self.log('lean_eye_close', actions=self.io.action_count - c0)

    def dropped(self, arm, plan, leg, c0):
        """Held object slipped out during the carry: stop carrying an empty hand; open, rise; the item loop
        re-observes and retries from where it fell."""
        self.dq_max = .10
        if plan.get('role') == 'figurine':
            self.bad_fig_z.append(float(plan['grasp'][2, 3]) - self.table_z)
        self.log('lean_carry_drop', arm=arm, leg=leg, role=plan.get('role'),
                 fingers=np.asarray(self.io.fingers(arm)).round(4).tolist())
        self.held_override = {}
        self.f21_hold = {}
        if plan.get('role') == 'figurine' and self.p.get('fig_soft_putdown', False):
            self.fig_soft_release(arm, plan, lower=True)
            return False, self.io.action_count - c0
        self.hold({arm: 1}, 4)
        self.up(arm, .05, 1)
        return False, self.io.action_count - c0

    def rot_putback(self, arm, plan, c0, where):
        """f1026c: the held figure turned in the jaws (wrist silhouette moved): carry it back over its pickup spot,
        lower it to the grasp height while still held, open gradually, back out; the node regrasps elsewhere."""
        self.rot_ref = None
        self.dq_max = .10
        zf = float(plan['grasp'][2, 3]) - self.table_z
        self.bad_fig_z.append(zf)
        self.log('lean_rot_putback', where=where, z=round(zf, 3))
        self.dq_max = float(dict(self.p.get('carry_dq', {})).get('figurine', .10))
        try:
            if where != 'lift':
                self.path({arm: [plan['lift']]}, {arm: 0}, abort_stuck=float(self.p.get('stuck_abort_m', .04)))
            D = plan['grasp'].copy()
            D[2, 3] += float(self.p.get('rot_putback_dz_m', .003))
            self.path({arm: [D]}, {arm: 0}, step=.005, abort_stuck=.015)
        except IKFailure:
            pass
        finally:
            self.dq_max = .10
        for k in range(1, 7):
            self.hold({arm: k / 6.}, 1)
        try:
            self.path({arm: [plan['pre']]}, {arm: 1}, step=.02)
        except IKFailure:
            self.up(arm, .06, 1)
        self.clear_up(arm, plan)
        self.held_override = {}
        return False, self.io.action_count - c0

    def fig_soft_release(self, arm, plan, lower):
        if lower and plan.get('offset') is not None:
            T = self.io.tcp(arm).copy()
            T[2, 3] = self.table_z + float(plan['offset']) + float(self.p.get('fig_soft_above_m', .003))
            try:
                self.path({arm: [T]}, {arm: 0}, step=.005, abort_stuck=.015, final_tol=(.006, .06))
            except IKFailure as exc:
                self.log('lean_fig_soft_lower_ik', diag=str(exc)[:120])
            self.hold({arm: 0}, int(self.p.get('settle_actions', 3)))
        f = float(plan.get('grip_f', .03))
        g1 = float(np.clip(max((f + float(self.p.get('fig_release_open_m', .012)) + .01) / .054,
                               float(self.p.get('fig_release_min_g', .9))), 0., 1.))
        n = int(self.p.get('slow_open_actions', 8))
        for k in range(1, n + 1):
            self.hold({arm: min(g1, k / float(n))}, 1)
        self.hold({arm: g1}, int(self.p.get('post_open_settle', 4)))
        Rc = self.io.tcp(arm)[:3, :3].copy()
        q = dict(plan, R=Rc, release_g=g1)
        self.log('lean_fig_soft_release', lower=bool(lower), g=round(g1, 3), tcp=self.io.tcp(arm)[:3, 3].round(4).tolist())
        self.gentle = True
        self.dq_max = float(self.p.get('fig_retreat_dq', .05))
        try:
            self._retreat(arm, q, Rc, True, True)
        except IKFailure as exc:
            self.log('lean_fig_soft_retreat_ik', diag=str(exc)[:120])
            self.up(arm, .05, 1)
        finally:
            self.gentle = False
            self.dq_max = .10

    def fig_crack_open(self, arm, plan, g1):
        f = float(plan.get('grip_f', .03))
        gc = float(np.clip((f + float(self.p['fig_crack_m']) + .01) / .054, 0., g1))
        check = bool(self.p.get('fig_crack_check', True))
        for tr in range(1 + int(bool(self.p.get('fig_crack_reseat', False)))):
            ref = _crack_frame(self, arm, 'crack_ref', True) if check else None
            n = int(self.p.get('fig_crack_actions', 6))
            for k in range(1, n + 1):
                self.hold({arm: gc * k / float(n)}, 1)
            self.hold({arm: gc}, int(self.p.get('fig_crack_settle', 8)))
            frac = None
            if ref is not None:
                cur = _crack_frame(self, arm, 'crack_chk', False)
                if cur is not None:
                    region = ref['mask'] & ~cur['hand']
                    if int(region.sum()) >= int(self.p.get('fig_crack_min_px', 1500)):
                        d = np.abs(cur['rgb'].astype(np.int16) - ref['rgb'].astype(np.int16)).max(axis=2)
                        frac = float((d[region] > int(self.p.get('fig_crack_px_delta', 40))).mean())
            moved = frac is not None and frac > float(self.p.get('fig_crack_diff_max', .25))
            self.log('lean_fig_crack', g=round(gc, 3), tr=tr, diff=None if frac is None else round(frac, 3),
                     n_ref=None if ref is None else int(ref['mask'].sum()), src=None if ref is None else ref['src'],
                     moved=moved)
            if not moved or not self.p.get('fig_crack_reseat', False) or tr > 0:
                return gc
            for k in range(1, 5):
                self.hold({arm: gc * (1 - k / 4.)}, 1)
            self.hold({arm: 0}, int(self.p.get('settle_actions', 3)))
            T0 = self.io.tcp(arm).copy()
            T = T0.copy()
            T[2, 3] += float(self.p.get('contact_lift_m', .012))
            try:
                self.path({arm: [T]}, {arm: 0}, step=.005)
                self.hold({arm: 0}, int(self.p.get('inhand_settle_actions', 4)))
                T0[2, 3] -= float(self.p.get('figurine_press_m', .006))
                self.path({arm: [T0]}, {arm: 0}, step=.005, final_tol=(.006, .06))
                self.hold({arm: 0}, int(self.p.get('settle_actions', 3)))
            except IKFailure as exc:
                self.log('lean_fig_crack_reseat_ik', diag=str(exc)[:120])
                return 0.
        return gc

    def alarm_contact_descent(self, arm, low):
        piece = float(self.p.get('alarm_contact_piece_m', .004))
        extra = float(self.p.get('alarm_tray_extra_m', .024))
        T = low.copy()
        z0 = float(T[2, 3])
        n, lag = 0, 0.
        for k in range(int(round(extra / piece))):
            T[2, 3] = z0 - (k + 1) * piece
            try:
                self.path({arm: [T]}, {arm: 0}, step=piece,
                          final_tol=(float(self.p.get('alarm_contact_tol_m', .0015)), .06))
            except IKFailure:
                break
            n = k + 1
            lag = float(self.io.tcp(arm)[2, 3]) - float(T[2, 3])
            if lag > float(self.p.get('alarm_contact_lag_m', .0025)):
                break
        if self.p.get('alarm_release_anchor', True):
            self.io.q[arm] = np.asarray(self.io.joints(arm), float).copy()
        self.hold({arm: 0}, int(self.p.get('settle_actions', 3)))
        self.log('lean_alarm_contact', pieces=n, lag=round(lag, 4), dz=round(float(self.io.tcp(arm)[2, 3]) - z0, 4))

    def f21(self, key):
        cfg = self.p.get('f21') or {}
        if not cfg.get('enabled', False):
            return None
        return cfg.get(key)

    def f21_descent(self, arm, low, where):
        piece = float(self.f21('piece_m') or .004)
        thr = float(self.f21('lag_m') or .003)
        extra = float(self.f21('extra_m') or 0.)
        p0 = self.io.tcp(arm)[:3, 3].copy()
        p1 = np.asarray(low[:3, 3], float)
        n = max(1, int(np.ceil(float(np.linalg.norm(p1 - p0)) / piece)))
        n_extra = int(round(extra / piece))
        contact, lag, k_stop, used0 = False, 0., 0, self.io.action_count
        lags = []
        z_prev = float(p0[2])
        for k in range(1, n + n_extra + 1):
            W = low.copy()
            if k <= n:
                W[:3, 3] = p0 + (p1 - p0) * k / n
            else:
                W[2, 3] = float(p1[2]) - (k - n) * piece
                if self.hand_low(arm, W) < self.table_z + .002:
                    break
            ik_none = False
            for _ in range(int(self.f21('piece_actions') or 3)):
                A = self.io.tcp(arm)
                if abs(float(A[2, 3]) - float(W[2, 3])) <= .0015 and float(np.linalg.norm(A[:2, 3] - W[:2, 3])) <= .003:
                    break
                cur = np.asarray(self.io.joints(arm), float)
                goal = self.solve_near(arm, W)
                if goal is None:
                    goal = self.solve_local(arm, W, iters=25, q0=cur)
                if goal is None:
                    ik_none = True
                    break
                self.guard()
                d = np.asarray(goal, float) - cur
                d *= min(1., self.dq_max / max(float(np.max(np.abs(d))), 1e-12))
                self.io.q[arm] = cur + d
                self.io.g[arm] = 0
                self.io.step()
            if ik_none:
                if k <= n and float(self.io.tcp(arm)[2, 3]) - float(p1[2]) > .01:
                    raise IKFailure(dict(reason='kinematic_ik_failed', arm=arm, where='f21_descent',
                                         requested=W[:3, 3].round(4).tolist()))
                break
            k_stop = k
            z_now = float(self.io.tcp(arm)[2, 3])
            lag = z_now - float(W[2, 3])
            prog = z_prev - z_now
            z_prev = z_now
            lags.append([round(lag, 4), round(prog, 4)])
            if lag > thr and prog < float(self.f21('stall_prog_m') or .001):
                self.hold({arm: 0}, 1)
                z2 = float(self.io.tcp(arm)[2, 3])
                lag = z2 - float(W[2, 3])
                if lag > thr and z_now - z2 < .001:
                    contact = True
                    break
                z_prev = z2
        if self.f21('anchor') is not False:
            self.io.q[arm] = np.asarray(self.io.joints(arm), float).copy()
        self.hold({arm: 0}, int(self.p.get('settle_actions', 3)))
        self.log('f21_contact', where=where, contact=contact, pieces=k_stop, planned=n, lag=round(lag, 4),
                 above_low=round(float(self.io.tcp(arm)[2, 3]) - float(p1[2]), 4),
                 actions=self.io.action_count - used0, lags=lags)

    def carry_leg_q(self, plan, leg):
        """Planned joints of a carry leg (travel / above; q_seq = [ref, pre, grasp, lift, travel, above, place])."""
        qs = plan.get('q_seq') or []
        for key, i in (('travel', 4), ('above', 5)):
            if plan.get(key) is leg and len(qs) > i:
                return np.asarray(qs[i], float)
        return None

    def place(self, plan):
        arm = plan['arm']
        c0 = self.io.action_count
        try:
            if plan.get('role') in self.p.get('slow_place_roles', ['figurine']):
                slow = float(self.p.get('slow_place_m', .03))
                mid = plan['place'].copy()
                mid[2, 3] += slow
                if plan.get('role') in self.p.get('low_carry_roles', []):
                    mid[2, 3] = min(float(mid[2, 3]), float(plan['above'][2, 3]))
                role = plan.get('role')
                plan['untrusted'] = None
                if role == 'figurine' and self.p.get('fig_snap', False) and plan.get('goal_xy') is not None:
                    self.fig_snapshot(arm, plan)
                legs = [plan['travel']] + ([plan['via']] if plan.get('via') is not None else []) + list(
                    plan.get('turn') or []) + [plan['above']]
                self.dq_max = float(dict(self.p.get('carry_dq', {})).get(role, .10))
                try:
                    for leg in legs:
                        try:
                            self.path({arm: [leg]}, {arm: 0}, abort_stuck=float(self.p.get('stuck_abort_m', .04)))
                        except IKFailure as exc:
                            qf = self.carry_leg_q(plan, leg)
                            f21cj = role == 'figurine' and self.f21('carry_joint')
                            if qf is None or not (f21cj or role in self.p.get('carry_joint_roles', ['alarm', 'alarm_stage'])):
                                raise
                            self.log('lean_carry_joint_fallback', arm=arm, role=role, diag=str(exc)[:160])
                            q = self.wrap(qf, self.io.joints(arm))
                            self.joint_move(arm, qf if q is None else q, 0,
                                            dq=float(self.p.get('carry_joint_dq', .06)), max_actions=80)
                            if f21cj:
                                self.log('f21_carry_joint', arm=arm, reached=bool(self.reached(arm, leg, (.02, .1))),
                                         err=round(float(self.err(arm, leg)), 4), wrapped=q is not None)
                            if not self.reached(arm, leg, (.02, .1)):
                                raise IKFailure(dict(reason='carry_joint_fallback_not_reached', arm=arm))
                        if role in self.p.get('carry_check_roles', ['figurine', 'alarm']) and not self.holding(arm):
                            if not (role == 'figurine' and self.api_confirm_held(arm, plan, 'carry')):
                                dg = float(np.linalg.norm(self.io.tcp(arm)[:2, 3] - plan['above'][:2, 3]))
                                if (role == 'figurine' and self.p.get('fig_drop_continue', False)
                                        and dg < float(self.p.get('fig_drop_continue_m', .15))):
                                    self.log('lean_drop_continue', dist=round(dg, 4))
                                    self.held_override = {arm: True}
                                    continue
                                return self.dropped(arm, plan, 'carry', c0)
                        if (leg is legs[0] and getattr(self, 'rot_ref', None) is not None
                                and plan.get('lift') is not None
                                and _fig_rotated(self, arm, self.rot_ref, 'rot_carry')):
                            return self.rot_putback(arm, plan, c0, 'carry')
                finally:
                    self.dq_max = .10
                self.hold({arm: 0}, int(self.p.get('hang_settle_actions', 8)) if plan.get('hang')
                          else int(dict(self.p.get('above_hold_actions', {})).get(role, 0)))
                if plan.get('role') == 'figurine' and self.p.get('fig_tilt_comp', False) and plan.get('goal_xy') is not None:
                    mid = self.tilt_comp(arm, plan, mid)
                self.path({arm: [mid]}, {arm: 0}, step=.02)
                shift = np.zeros(2)
                if role in self.p.get('inhand_correct_roles', ['figurine']) and plan.get('goal_xy') is not None:
                    self.hold({arm: 0}, int(self.p.get('inhand_settle_actions', 4)))
                    shift = self.inhand_correct(arm, plan)
                fig = plan.get('role') == 'figurine'
                low = plan['place'].copy()
                if fig:
                    f21p = self.f21('press_m')
                    f21sp = self.f21('slim_press_m')
                    if f21sp is not None and getattr(self, 'f21_hold', None) and \
                            float(getattr(self, 'f21_tilt_deg', 0.)) >= float(self.f21('slim_press_tilt_deg') or 12.):
                        f21p = f21sp
                        self.log('f21_slim_press', tilt_deg=round(float(self.f21_tilt_deg), 1), press=float(f21sp))
                    low[2, 3] -= float(self.p.get('figurine_press_m', .006)) if f21p is None else float(f21p)
                else:
                    low[2, 3] -= float(plan.get('drop', 0.)) + float(self.p.get('contact_press_m', .004))
                low[:2, 3] += shift
                if fig and self.f21('contact_descent'):
                    self.f21_descent(arm, low, 'place')
                else:
                    self.path({arm: [low]}, {arm: 0}, step=float(self.p.get('figurine_place_step_m', .005)) if fig else .01,
                              final_tol=(.006, .06))
                    self.hold({arm: 0}, int(self.p.get('settle_actions', 3)))
                if (role == 'alarm' and self.p.get('alarm_low_release', False)
                        and (plan.get('closing') == 1 or self.p.get('alarm_low_release_all', False))):
                    self.alarm_contact_descent(arm, low)
                if fig and plan.get('goal_xy') is not None and self.p.get('contact_check', True):
                    self.contact_correct(arm, plan, low)
                if fig and plan.get('goal_xy') is not None and self.p.get('prerelease_check', False):
                    _prerelease_check(self, arm, plan, low)
            else:
                self.path({arm: [plan['travel']] + ([plan['via']] if plan.get('via') is not None else []) + [plan['above']]}, {arm: 0}, abort_stuck=float(self.p.get('stuck_abort_m', .04)))
                self.path({arm: [plan['place']]}, {arm: 0}, final_tol=(.006, .06))
        except IKFailure as exc:
            self.log('lean_place_ik', arm=arm, diag=str(exc)[:300])
            if plan.get('role') == 'figurine' and self.p.get('fig_block_relay', False):
                self.fig_blocked = True
            if plan.get('role') == 'figurine' and self.p.get('fig_place_block_ban', False):
                if not hasattr(self, 'ban_grasps'):
                    self.ban_grasps = set()
                self.ban_grasps.add(('figurine', arm, plan.get('tilt'), plan.get('closing')))
                self.log('lean_fig_place_ban', arm=arm, tilt=plan.get('tilt'), closing=plan.get('closing'))
            if plan.get('role') == 'figurine' and self.p.get('fig_soft_putdown', False):
                self.fig_soft_release(arm, plan, lower=True)
                return False, self.io.action_count - c0
            T = self.io.tcp(arm).copy()
            T[2, 3] = self.table_z + plan['offset'] + .02
            try:
                self.path({arm: [T]}, {arm: 0})
            except IKFailure:
                pass
            self.hold({arm: 1}, 8)
            self.up(arm, .10, 1)
            return False, self.io.action_count - c0
        self.snap(arm, 'preopen')
        R = plan['R']
        slow = plan.get('role') in self.p.get('slow_release_roles', ['figurine'])
        if slow:
            n = int(self.p.get('slow_open_actions', 8))
            g1 = float(plan.get('release_g', 1.))
            if g1 < 1.:
                try:
                    f_now = float(np.mean(np.asarray(self.io.fingers(arm), float)))
                    if self.p.get('fingers_command_only', True):
                        f_now = float(plan.get('grip_f', .03))
                    extra = float(self.p.get('fig_release_open_m', .012)) if plan.get('role') == 'figurine' else .012
                    g1 = float(np.clip(max(g1, (f_now + extra + .01) / .054), 0., 1.))
                    if plan.get('role') == 'figurine':
                        g1 = max(g1, float(self.p.get('fig_release_min_g', .9)))
                except Exception:
                    g1 = 1.
                plan['release_g'] = g1
                self.f21_hold = {}
                self.log('lean_release_g', g=round(g1, 3))
            g0 = 0.
            if plan.get('role') == 'figurine' and self.p.get('fig_release_anchor', False):
                self.io.q[arm] = np.asarray(self.io.joints(arm), float).copy()
                self.log('lean_release_anchor', tcp=self.io.tcp(arm)[:3, 3].round(4).tolist())
            if plan.get('role') == 'figurine' and float(self.p.get('fig_crack_m', 0.)) > 0:
                g0 = self.fig_crack_open(arm, plan, g1)
            for k in range(1, n + 1):
                self.hold({arm: max(g0, min(g1, k / float(n)))}, 1)
            self.hold({arm: g1}, int(self.p.get('post_open_settle', 4)))
        else:
            self.hold({arm: 1}, int(self.p.get('open_actions', 8)))
        self.held_override = {}
        gentle = plan.get('role') == 'figurine' and self.p.get('fig_gentle_retreat', True)
        if gentle:
            self.gentle = True
            self.dq_max = float(self.p.get('fig_retreat_dq', .05))
        try:
            self._retreat(arm, plan, R, slow, gentle)
        finally:
            self.gentle = False
            self.dq_max = .10
        return True, self.io.action_count - c0

    def _retreat(self, arm, plan, R, slow, gentle):
        back = pose(R, self.io.tcp(arm)[:3, 3] - plan['R'][:, 0] * float(self.p.get('retreat_back_m', .08)) + Z * .02)
        flat = None
        if plan.get('role') == 'figurine' and self.p.get('fig_flat_retreat', True):
            a = -np.asarray(plan['R'][:, 0], float)
            h = np.array([a[0], a[1], 0.])
            if float(np.linalg.norm(h)) >= np.sin(np.radians(float(self.p.get('fig_flat_min_tilt_deg', 30)))):
                h /= float(np.linalg.norm(h))
                back_m = float(self.p.get('fig_flat_back_m', .06))
                if self.p.get('fig_flat_geom', False):
                    fxy = np.asarray(plan['goal_xy'] if plan.get('goal_xy') is not None else self.io.tcp(arm)[:2, 3], float)
                    tip = self.io.tcp(arm)[:3, 3] + np.asarray(plan['R'][:, 0], float) * float(
                        self.p.get('fig_tip_ahead_m', .02))
                    along = float(np.dot(fxy - tip[:2], h[:2]))
                    need = .5 * float(plan.get('obs_width', .06)) + float(self.p.get('fig_flat_geom_margin_m', .04)) + along
                    back_m = float(np.clip(max(back_m, need), back_m, float(self.p.get('fig_flat_geom_max_m', .15))))
                    self.log('lean_fig_flat_geom', back=round(back_m, 4), width=round(float(plan.get('obs_width', 0)), 4),
                             along=round(along, 4))
                flat = pose(R, self.io.tcp(arm)[:3, 3] + h * back_m)
                if back_m > float(self.p.get('fig_flat_back_m', .06)) + 1e-6 and self.solve(arm, flat) is None:
                    self.log('lean_fig_flat_geom_noik', back=round(back_m, 4))
                    flat = pose(R, self.io.tcp(arm)[:3, 3] + h * float(self.p.get('fig_flat_back_m', .06)))
        if flat is not None:
            try:
                self.path({arm: [flat]}, {arm: float(plan.get('release_g', 1.))},
                          step=float(self.p.get('fig_flat_step_m', .006)),
                          abort_stuck=float(self.p.get('fig_flat_stuck_m', .015)))
                self.log('lean_fig_flat_retreat', ok=True, tcp=self.io.tcp(arm)[:3, 3].round(4).tolist())
            except IKFailure as exc:
                self.log('lean_fig_flat_retreat', ok=False, diag=str(exc)[:160])
                self.hold({arm: 1}, int(self.p.get('fig_flat_open_actions', 4)))
            if self.p.get('fig_home_dash', False) and plan.get('role') == 'figurine' and self._home_dash(arm):
                return
            T = self.io.tcp(arm).copy()
            T[2, 3] += float(self.p.get('fig_rise_m', .06))
            if flat is not None and float(self.p.get('fig_rise_back_m', 0.)) > 0:
                T[:3, 3] += h * float(self.p['fig_rise_back_m'])
            try:
                self.path({arm: [T]}, {arm: 1}, step=.01 if gentle else .02)
            except IKFailure as exc:
                self.log('lean_fig_rise_ik', diag=str(exc)[:160], tcp=self.io.tcp(arm)[:3, 3].round(4).tolist())
        else:
            try:
                self.path({arm: [back]}, {arm: float(plan.get('release_g', 1.))}, step=.01 if slow else .04)
            except IKFailure:
                pass
        if gentle:
            self.gentle_rise(arm, max(float(self.io.tcp(arm)[2, 3]) + .05, plan['clear_z']))
        else:
            T = self.io.tcp(arm).copy()
            T[2, 3] = max(T[2, 3] + .05, plan['clear_z'])
            try:
                self.path({arm: [T]}, {arm: 1})
            except IKFailure:
                self.up(arm, .06, 1)
        if gentle and self.p.get('fig_fast_clear', False):
            self.dq_max = float(self.p.get('fig_clear_dq', .10))
        if plan.get('role') in self.p.get('safe_home_roles', ['figurine']):
            self.safe_home(arm)

    def _home_dash(self, arm):
        try:
            r = self.sk.home(arm=arm)
        except Exception as exc:
            self.log('lean_fig_home_dash', arm=arm, ok=False, diag=str(exc)[:120])
            return False
        used = int(getattr(r, 'actions', 0) or 0)
        self.log('lean_fig_home_dash', arm=arm, ok=used > 0, status=str(getattr(r, 'status', None)), actions=used)
        return used > 0

    def gentle_rise(self, arm, z):
        base = self.io.base_transform(arm)[:2, 3]
        for k in range(int(self.p.get('gentle_rise_tries', 4))):
            T = self.io.tcp(arm).copy()
            if float(T[2, 3]) >= z - .005:
                return
            T[2, 3] = z
            try:
                self.path({arm: [T]}, {arm: 1}, step=.02)
                return
            except IKFailure as exc:
                self.log('lean_fig_clear_ik', k=k, diag=str(exc)[:120], tcp=self.io.tcp(arm)[:3, 3].round(4).tolist())
            T = self.io.tcp(arm).copy()
            v = base - T[:2, 3]
            T[:2, 3] += float(self.p.get('gentle_retract_m', .05)) * v / max(float(np.linalg.norm(v)), 1e-6)
            T[2, 3] += .01
            try:
                self.path({arm: [T]}, {arm: 1}, step=.01)
            except IKFailure as exc:
                self.log('lean_fig_retract_ik', k=k, diag=str(exc)[:120])
                return

    def safe_home(self, arm):
        H = getattr(self, 'home_tcp', {}).get(arm)
        if H is not None and getattr(self, 'gentle', False):
            Rcur = self.io.tcp(arm)[:3, :3]
            P = pose(Rcur, H[:3, 3])
            P[2, 3] = max(float(H[2, 3]), float(self.io.tcp(arm)[2, 3]))
            try:
                self.path({arm: [P]}, {arm: 1}, step=.03)
                Hz = H.copy()
                Hz[2, 3] = P[2, 3]
                self.path({arm: [Hz]}, {arm: 1}, step=.03)
            except IKFailure as exc:
                self.log('lean_safe_home_ik', arm=arm, gentle=True, diag=str(exc)[:160],
                         tcp=self.io.tcp(arm)[:3, 3].round(4).tolist())
            return
        if H is not None:
            P = H.copy()
            P[2, 3] = max(float(H[2, 3]), float(self.io.tcp(arm)[2, 3]))
            Rcur = self.io.tcp(arm)[:3, :3]
            mid = pose(Rcur, .5 * (self.io.tcp(arm)[:3, 3] + P[:3, 3]))
            mid[2, 3] = P[2, 3]
            try:
                self.path({arm: [mid, P]}, {arm: 1}, step=.04)
            except IKFailure as exc:
                self.log('lean_safe_home_ik', arm=arm, diag=str(exc)[:160])


def stand_patch_from_frame(rgb, depth, K, T, table_z, boxes=(), avoid=(), p=None):
    """Small flat light-grey square lying on the table plane, from one head RGB-D frame. The stand is ~1 mm high
    (survey top_z = table + 0.0007), so depth alone cannot separate it from the table; depth gives the table-plane
    membership and the metric size, colour (low saturation, bright, vs. the reddish wood) gives the patch.
    boxes: [(lo_xy, hi_xy)] footprints of other observed items to ignore; avoid: [(xy, r)] discs to ignore.
    Returns dict(points, center, extent, pixels, shift) or None."""
    from scipy import ndimage
    p = dict(p or {})
    depth = np.asarray(depth, float)
    H, W = depth.shape
    yy, xx = np.mgrid[:H, :W]
    rays = np.stack(((xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(depth)), -1)
    P = (rays * depth[..., None] * np.array([1., -1., -1.])) @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]
    good = np.isfinite(depth) & (depth > .05) & np.isfinite(P).all(-1)
    c = np.asarray(rgb)[:, :, :3].astype(int)
    mx, mn = c.max(-1), c.min(-1)
    m = good & (np.abs(P[..., 2] - table_z) < float(p.get('stand_patch_z_tol_m', .012)))
    m &= (mn > int(p.get('stand_patch_min_v', 120))) & (mx - mn < int(p.get('stand_patch_max_sat', 30)))
    x0, x1, y0, y1 = p.get('stand_patch_region', [-.65, .25, -.32, .40])
    m &= (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
    for lo, hi in boxes:
        m &= ~((P[..., 0] > lo[0]) & (P[..., 0] < hi[0]) & (P[..., 1] > lo[1]) & (P[..., 1] < hi[1]))
    for xy, r in avoid:
        m &= np.hypot(P[..., 0] - xy[0], P[..., 1] - xy[1]) > r
    lab, n = ndimage.label(m)
    best = None
    rows = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        comp = lab[sl] == k
        npx = int(comp.sum())
        if npx < int(p.get('stand_patch_min_px', 25)):
            continue
        pts = P[sl][comp]
        lo, hi = np.quantile(pts[:, :2], .04, axis=0), np.quantile(pts[:, :2], .96, axis=0)
        ext = hi - lo
        fill = npx / float(comp.size)
        rows.append([round(float(v), 3) for v in (*np.median(pts[:, :2], axis=0), *ext, fill)])
        if not (.005 <= ext.min() and .025 <= ext.max() <= float(p.get('stand_patch_max_m', .055)) and fill > float(p.get('stand_patch_min_fill', .45))):
            continue
        score = abs(float(ext.max()) - .037) + .3 * abs(float(ext.max() - ext.min()))
        if best is None or score < best[0]:
            best = (score, pts, ext, npx, k, sl)
    if best is None:
        return dict(found=False, comps=rows[:12])
    _, pts, ext, npx, k, sl = best
    ctr = .5 * (np.quantile(pts[:, :2], .04, axis=0) + np.quantile(pts[:, :2], .96, axis=0))
    size = float(p.get('stand_size_m', .036))
    comp = np.zeros(m.shape, bool)
    comp[sl] = lab[sl] == k
    ring = ndimage.binary_dilation(comp, iterations=3) & ~comp & good
    occ = ring & (P[..., 2] > table_z + .015)
    if int(occ.sum()) >= 5:
        d = np.median(P[occ][:, :2], axis=0) - ctr
    else:
        d = np.asarray(T)[:2, 3] - ctr
    shift = np.zeros(2)
    for i in range(2):
        if ext[i] < float(p.get("stand_patch_shift_frac", .6)) * size:
            shift[i] = np.sign(d[i]) * .5 * (size - ext[i])
    return dict(found=True, points=pts + np.r_[shift, 0.], center=(ctr + shift).tolist(), extent=ext.tolist(),
                pixels=npx, shift=shift.tolist(), occluder_px=int(occ.sum()), comps=rows[:12])


def find_stand_patch(L):
    from agraph.contract import Observed
    from agraph.vendor.perception_geometry import infer_geometry
    try:
        L.ctx.perception.observe('stand_search')
        rec = L.ctx.perception._last
        rgb, depth = rec['rgb'], rec['depth']
        K, T = np.asarray(rec['K'], float), np.asarray(rec['T_world_camera'], float)
    except Exception as exc:
        L.log('lean_stand_patch_error', error=str(exc)[:200])
        return None
    boxes, avoid = [], []
    mg = float(L.p.get('stand_patch_margin_m', .015))
    for k, v in L.scene.items():
        if k == 'stand':
            continue
        g = v.geometry
        cc, ext = np.asarray(g['center'], float)[:2], np.asarray(g['extent'], float)
        u = np.asarray(g['long_axis'], float)[:2]
        half = .5 * np.array([abs(u[0]) * ext[0] + abs(u[1]) * ext[1], abs(u[1]) * ext[0] + abs(u[0]) * ext[1]])
        if k == 'figurine':
            avoid.append((L.base_xy(v), float(L.p.get('stand_patch_fig_r', .05))))
            continue
        boxes.append((cc - half - mg, cc + half + mg))
    out = stand_patch_from_frame(rgb, depth, K, T, L.table_z, boxes, avoid, L.p)
    L.log('lean_stand_patch', found=out.get('found'), center=out.get('center'), extent=out.get('extent'),
          shift=out.get('shift'), pixels=out.get('pixels'), comps=out.get('comps'), frame=rec.get('frame'))
    if not out.get('found') or L.stand_far(out['center']):
        return None
    pts = np.asarray(out['points'], float)
    try:
        geom = infer_geometry(pts, {'z_at_center': L.table_z, 'source': 'table_prior'})
    except ValueError:
        return None
    return Observed(query='stand (head RGB-D patch fallback)', label='stand', frame=int(rec.get('frame', -1)),
                    rgb_sha256=str(rec.get('rgb_sha256', '')), box_xyxy=[], mask_pixels=int(out['pixels']),
                    sam_score=0., cloud=pts, geometry=geom, attributes=dict(source='rgbd_patch'))


def _place_spec(L, role, obs):
    """(arm, place xy, support z, drop) for an item, from survey fixtures; None if the fixture is unknown."""
    sc = L.scene
    if role == 'mouse':
        mp = sc.get('mousepad')
        if mp is None:
            return None
        r = top_rect(mp, band=.01, zmax=L.table_z + .025)
        return 'right', r['center'], max(r['top_z'], L.table_z), .012
    if role == 'figurine':
        st = sc.get('stand')
        if st is None:
            return None
        r = top_rect(st, band=.01, zmax=L.table_z + .025)
        arm = 'right' if float(r['center'][0]) > float(L.p.get('fig_right_arm_x', .1)) else 'left'
        return arm, r['center'], max(r['top_z'], L.table_z), float(L.p.get('figurine_drop_m', .005))
    if role == 'alarm':
        dr = sc.get('drawer')
        if dr is None:
            return None
        r = top_rect(dr, band=.015)
        lo, hi = np.asarray(r['lo']), np.asarray(r['hi'])
        m = float(L.p.get('drawer_margin_m', .07))
        x = float(np.clip(L.io.base_transform('left')[0, 3], lo[0] + m, hi[0] - m)) if hi[0] - lo[0] > 2 * m \
            else float((lo[0] + hi[0]) / 2)
        y = float(min(lo[1] + float(L.p.get('drawer_front_inset_m', .075)), (lo[1] + hi[1]) / 2))
        return 'left', [x, y], r['top_z'], .015
    return None


def seen_axis(obs):
    return obs.geometry['long_axis']


def _check(L, role, obs, spec):
    """Head-camera check of the item against its goal; returns (ok, details)."""
    c = np.asarray(obs.center, float)
    if role == 'mouse':
        r = top_rect(L.scene['mousepad'], band=.01, zmax=L.table_z + .025)
        lo, hi = np.asarray(r['lo']) + .01, np.asarray(r['hi']) - .01
        inside = bool(np.all(c[:2] >= lo) and np.all(c[:2] <= hi))
        u = np.asarray(seen_axis(obs), float)
        yaw = float(np.degrees(np.arccos(np.clip(abs(u[1]) / max(float(np.linalg.norm(u[:2])), 1e-9), 0., 1.))))
        ok = inside and yaw <= float(L.p.get('mouse_yaw_tol_deg', 30))
        return ok, dict(center=c.round(4).tolist(), pad_lo=lo.round(3).tolist(), pad_hi=hi.round(3).tolist(),
                        yaw_from_y=round(yaw, 1), inside=inside)
    if role == 'figurine':
        d_med = float(np.linalg.norm(L.base_xy(obs) - np.asarray(spec[1])))
        d = float(np.linalg.norm(L.fig_xy(obs) - np.asarray(spec[1])))
        upright = float(obs.top_z) - L.table_z > .6 * L.facts_h.get('figurine', .05)
        ok = d <= float(L.p.get('figurine_xy_tol_m', .02)) and upright
        return ok, dict(center=c.round(4).tolist(), stand=np.round(spec[1], 4).tolist(), dist=round(d, 4),
                        dist_med=round(d_med, 4), upright=upright)
    if role == 'alarm':
        cloud = np.asarray(obs.cloud, float)
        low = float(np.quantile(cloud[:, 2], .05)) if len(cloud) else 0.
        on_top = low > spec[2] - .03
        rise = float(obs.top_z) - float(spec[2])
        upright = rise > float(L.p.get('alarm_upright_rise_m', .042))
        ok = on_top and upright
        lying_table = (not on_top) and _clock_lying_table(L, obs)
        return ok, dict(center=c.round(4).tolist(), low_z=round(low, 4), drawer_top=round(spec[2], 4),
                        on_top=on_top, upright=upright, rise=round(rise, 4), lying_table=lying_table)
    return False, {}


def _figurine_in_alarm_sweep(L):
    """True when the figurine stands near the left arm's base->alarm corridor (xy) and its stand is known."""
    fig, al = L.scene.get('figurine'), L.scene.get('alarm')
    if (fig is None or al is None or 'stand' not in L.scene or 'figurine' not in L.enabled or L.done.get('figurine')
            or L.fig_node is None):
        return False
    b = L.io.base_transform('left')[:2, 3]
    a = np.asarray(al.center[:2], float)
    f = L.base_xy(fig)
    d = a - b
    t = float(np.clip(np.dot(f - b, d) / max(float(np.dot(d, d)), 1e-9), 0., 1.))
    dist = float(np.linalg.norm(b + t * d - f))
    L.log('lean_alarm_sweep', dist=round(dist, 4), along=round(t, 3))
    return dist < float(L.p.get('alarm_sweep_m', .12)) and t > .15


def _moved(obs, xy, yaw=0.):
    """Copy of an observation moved rigidly: turned by ``yaw`` about its centre, centre moved to ``xy``
    (planning a pick from a hypothetical staging spot/orientation)."""
    import dataclasses
    c0 = np.asarray(obs.center, float)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
    c1 = np.r_[np.asarray(xy, float), c0[2]]
    g = dict(obs.geometry)
    g['center'] = c1.tolist()
    for k in ('long_axis', 'short_axis'):
        if k in g:
            g[k] = (Rz @ np.asarray(g[k], float)).tolist()
    cloud = np.asarray(obs.cloud, float)
    if len(cloud):
        cloud = (cloud - c0) @ Rz.T + c1
    return dataclasses.replace(obs, geometry=g, cloud=cloud)


def _relay_ban(L, ctx, stage, held):
    if held or 'blocked' not in str(getattr(L, 'last_pick_ik', None) or ''):
        return
    L.relay_blocked_arm = stage['arm']
    if not L.p.get('relay_ban_blocked', False):
        return
    if not hasattr(L, 'ban_grasps'):
        L.ban_grasps = set()
    L.ban_grasps.add(('alarm_stage', stage['arm'], stage['tilt'], stage['closing']))
    ctx.log('lean_relay_ban', arm=stage['arm'], tilt=stage['tilt'], closing=stage['closing'])


def _alarm_relay(L, ctx, obs, spec):
    """Re-orienting relay for the clock: when the drawer-top place cannot be reached holding the clock across its
    depth (or not at all), pick it with a near-vertical hand and put it down turned so that its depth axis lies
    along world x, at a staging spot (its own spot first, then 0.38-0.46 m in front of the left base) from which
    the forward-tilted depth hold and the drawer place are IK-feasible and that is clear of the other surveyed
    items. Returns the re-observed clock or None."""
    arm, place_xy, support_z, drop = spec
    base = L.io.base_transform(arm)[:2, 3]
    others = [np.asarray(v.center[:2], float) for k, v in L.scene.items()
              if k not in ('alarm', 'drawer', 'frame', 'mousepad', 'keyboard', 'stand')
              and not (k == 'figurine' and L.done.get('figurine'))]
    kb = L.scene.get('keyboard')
    cur = np.asarray(obs.center[:2], float)
    spots = []
    if float(np.linalg.norm(cur - base)) >= float(L.p.get('alarm_stage_min_r', .33)):
        spots.append(cur)
    for r in L.p.get('alarm_stage_r', [.42, .38]):
        for phi in L.p.get('alarm_stage_deg', [90, 75, 105]):
            t = np.radians(float(phi))
            spots.append(base + r * np.array([np.cos(t), np.sin(t)]))
    import time
    t0 = time.monotonic()
    if L.p.get('relay_blocked_other_arm', False) and getattr(L, 'relay_blocked_arm', None) == arm:
        ctx.log('lean_alarm_relay_skip_blocked', arm=arm)
        spots = []
    sbox = L.stage_box()
    width_ok = sbox is not None and L.p.get('stage_width_on_hit', False)
    hit_other = sbox is not None and L.p.get('stage_hit_other_arm', False)
    width_mode = False
    for xy in spots:
        if time.monotonic() - t0 > float(L.p.get('alarm_relay_search_s', 150)):
            ctx.log('lean_alarm_relay_timeout')
            break
        if any(np.linalg.norm(xy - o) < .11 for o in others):
            continue
        if kb is not None:
            lo = np.asarray(kb.center[:2]) - .5 * np.asarray(kb.geometry['extent'][:2]) - .06
            hi = np.asarray(kb.center[:2]) + .5 * np.asarray(kb.geometry['extent'][:2]) + .06
            if np.all(xy >= lo) and np.all(xy <= hi):
                continue
        if width_mode:
            gap = float(np.linalg.norm(np.clip(xy, sbox['lo'], sbox['hi']) - xy))
            if gap < float(L.p.get('stage_width_gap_m', .045)):
                continue
            stage = L.plan_pick_place(arm, obs, 'alarm_stage', xy, L.table_z, .01, only_closing=1)
            ctx.log('lean_stage_width', xy=np.round(xy, 3).tolist(), gap=round(gap, 3),
                    width_hits=None if stage is None else stage.get('stage_hits'),
                    width_tilt=None if stage is None else stage['tilt'])
            if stage is not None and stage.get('stage_hits'):
                continue
        else:
            stage = L.plan_pick_place(arm, obs, 'alarm_stage', xy, L.table_z, .01,
                                      only_closing=0 if L.p.get('stage_depth_only', True) else None)
        if width_ok and not width_mode and stage is not None and stage.get('stage_hits'):
            ctx.log('lean_stage_width_mode', hits=stage['stage_hits'], tilt=stage['tilt'])
            width_mode = True
            gap = float(np.linalg.norm(np.clip(xy, sbox['lo'], sbox['hi']) - xy))
            if gap < float(L.p.get('stage_width_gap_m', .045)):
                continue
            stage = L.plan_pick_place(arm, obs, 'alarm_stage', xy, L.table_z, .01, only_closing=1)
            ctx.log('lean_stage_width', xy=np.round(xy, 3).tolist(), gap=round(gap, 3),
                    width_hits=None if stage is None else stage.get('stage_hits'),
                    width_tilt=None if stage is None else stage['tilt'])
            if stage is not None and stage.get('stage_hits'):
                continue
        if hit_other and stage is not None and stage.get('stage_hits'):
            ctx.log('lean_stage_hit_other', arm=arm, hits=stage['stage_hits'], tilt=stage['tilt'])
            L.stage_hit_arm = arm
            break
        if stage is None:
            continue
        Rg, Rp = stage['grasp'][:3, :3], stage['R']
        M = Rp @ Rg.T
        yaw = float(np.arctan2(M[1, 0], M[0, 0]))
        nxt = L.plan_pick_place(arm, _moved(obs, xy, yaw), 'alarm', np.asarray(place_xy[:2], float), support_z, drop,
                                only_closing=0)
        if nxt is None:
            continue
        if nxt.get('stage_hits'):
            ctx.log('lean_stage_next_hits', xy=np.round(xy, 3).tolist(), hits=nxt['stage_hits'])
            continue
        ctx.log('lean_alarm_relay', stage=np.round(xy, 4).tolist(), tilt=stage['tilt'], yaw_deg=round(np.degrees(yaw), 1),
                next_tilt=nxt['tilt'])
        L.relay_acted = True
        held, _ = L.pick(stage)
        _relay_ban(L, ctx, stage, held)
        if held:
            L.place(stage)
        L.home()
        try:
            return L.ground('alarm', near=xy if held else cur)
        except EvidenceUnavailable:
            return None
    if L.p.get('alarm_relay_other_arm', True):
        grid = [np.array([x, y], float) for x in L.p.get('alarm_relay2_x', [-.2, -.1, 0.]) for y in L.p.get('alarm_relay2_y', [-.15, -.05, .05])]
        grid.sort(key=lambda xy: float(np.linalg.norm(xy - base)))
        t1 = time.monotonic()
        for sarm in [a for a in L.io.arms if a != arm]:
            for xy in grid:
                if time.monotonic() - t1 > float(L.p.get('alarm_relay2_search_s', 120)):
                    break
                if any(np.linalg.norm(xy - o) < .11 for o in others) or float(np.linalg.norm(xy - cur)) < .08:
                    continue
                if sbox is not None and float(np.linalg.norm(np.clip(xy, sbox['lo'], sbox['hi']) - xy)) \
                        < float(L.p.get('stage_width_gap_m', .045)):
                    continue
                if kb is not None:
                    lo = np.asarray(kb.center[:2]) - .5 * np.asarray(kb.geometry['extent'][:2]) - .06
                    hi = np.asarray(kb.center[:2]) + .5 * np.asarray(kb.geometry['extent'][:2]) + .06
                    if np.all(xy >= lo) and np.all(xy <= hi):
                        continue
                stage = L.plan_pick_place(sarm, obs, 'alarm_stage', xy, L.table_z, .01)
                if stage is None:
                    continue
                Rg, Rp = stage['grasp'][:3, :3], stage['R']
                M = Rp @ Rg.T
                yaw = float(np.arctan2(M[1, 0], M[0, 0]))
                nxt = L.plan_pick_place(arm, _moved(obs, xy, yaw), 'alarm', np.asarray(place_xy[:2], float), support_z, drop,
                                        only_closing=0 if getattr(L, 'stage_hit_arm', None) == arm else None)
                if nxt is None:
                    continue
                ctx.log('lean_alarm_relay', stage=np.round(xy, 4).tolist(), arm=sarm, tilt=stage['tilt'],
                        yaw_deg=round(np.degrees(yaw), 1), next_tilt=nxt['tilt'])
                L.relay_acted = True
                stage['role'] = 'alarm_stage'
                held, _ = L.pick(stage)
                _relay_ban(L, ctx, stage, held)
                if held:
                    L.place(stage)
                L.home()
                try:
                    return L.ground('alarm', near=xy if held else cur)
                except EvidenceUnavailable:
                    return None
    ctx.log('lean_alarm_relay_none')
    return None


def _fig_relay(L, ctx, obs, place_xy, support_z, drop):
    import time
    f0, s0 = L.base_xy(obs), np.asarray(place_xy[:2], float)
    m = float(L.p.get('fig_relay_clear_m', .07))
    boxes = []
    for k, v in L.scene.items():
        if k == 'figurine':
            continue
        cl = np.asarray(v.cloud, float)
        cl = cl[np.isfinite(cl).all(axis=1)] if len(cl) else cl
        if len(cl) < 20:
            continue
        boxes.append((np.quantile(cl[:, :2], .02, axis=0) - m, np.quantile(cl[:, :2], .98, axis=0) + m))
    xs, ys = L.p.get('fig_relay_x', [-.2, -.1, 0., .1, .2]), L.p.get('fig_relay_y', [-.3, -.2, -.1, 0., .1])
    spots = [np.array([x, y], float) for x in xs for y in ys]
    spots = [xy for xy in spots if not any(np.all(xy >= lo) and np.all(xy <= hi) for lo, hi in boxes)
             and np.linalg.norm(xy - f0) > .08]
    mid = .5 * (f0 + s0)
    spots.sort(key=lambda xy: float(np.linalg.norm(xy - mid)))
    ctx.log('lean_fig_relay_spots', n=len(spots), fig=np.round(f0, 3).tolist(), stand=np.round(s0, 3).tolist())
    t0 = time.monotonic()
    for A in L.io.arms:
        for xy in spots:
            if time.monotonic() - t0 > float(L.p.get('fig_relay_search_s', 150)):
                ctx.log('lean_fig_relay_timeout')
                return None, None
            stage = L.plan_pick_place(A, obs, 'figurine', xy, L.table_z, drop)
            if stage is None:
                continue
            Rg, Rp = stage['grasp'][:3, :3], stage['R']
            M = Rp @ Rg.T
            yaw = float(np.arctan2(M[1, 0], M[0, 0]))
            for B in [b for b in L.io.arms if b != A]:
                nxt = L.plan_pick_place(B, _moved(obs, xy, yaw), 'figurine', s0, support_z, drop)
                if nxt is None:
                    continue
                ctx.log('lean_fig_relay', arm=A, to=B, stage=np.round(xy, 4).tolist(), secs=round(time.monotonic() - t0, 1))
                stage['role'] = 'figurine'
                stage['goal_xy'] = xy
                held, _ = L.pick(stage)
                if held:
                    L.place(stage)
                L.home()
                try:
                    seen = L.ground('figurine', near=np.r_[xy, obs.center[2]] if held else obs.center)
                except EvidenceUnavailable:
                    seen = None
                return seen, B
    ctx.log('lean_fig_relay_none', secs=round(time.monotonic() - t0, 1))
    return None, None


def _clock_lying_table(L, obs):
    """Clock lying on its back on the table: top ~4.2 cm above the table (upright ~8 cm with bells)."""
    h = float(obs.top_z) - L.table_z
    return h < float(L.p.get('alarm_lying_h_m', .06)) and max(obs.geometry['extent'][:2]) > .05


def _clock_top_dir(L, ctx, obs):
    from agraph.vendor.perception_geometry import project
    if L.p.get('z0_local', True):
        L.log('lean_clock_top_error', error='z0_local: alarm_top_dir disabled (zero-API)')
        return None
    try:
        info = ctx.perception.observe('alarm_top_dir')
        rec = ctx.perception._last
        K, T, depth = np.asarray(rec['K'], float), np.asarray(rec['T_world_camera'], float), np.asarray(rec['depth'])
        c = np.asarray(obs.center, float)
        uv = project(c[None], K, T)
        prompt = ('An alarm clock is lying on its back on a surface, its face looking up; it is near pixel '
                  f'({int(uv[0][0])}, {int(uv[0][1])}) of this {depth.shape[1]}x{depth.shape[0]} image. Return JSON '
                  '{"center": [u, v], "top": [u, v]}: the pixel of the middle of the clock face, and the pixel on the '
                  "clock's outline on its TOP side (where the bell / handle is, the 12 o'clock direction of the dial).")
        ans = ctx.agent.ask('alarm_top_dir', prompt, images=[info['rgb_path']], schema={'required': ['center', 'top']})
        pts = []
        for key in ('center', 'top'):
            u, v = [int(round(float(x))) for x in ans[key][:2]]
            u, v = int(np.clip(u, 0, depth.shape[1] - 1)), int(np.clip(v, 0, depth.shape[0] - 1))
            d = float(np.nanmedian(depth[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]))
            ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.]) * d * np.array([1., -1., -1.])
            pts.append(ray @ T[:3, :3].T + T[:3, 3])
        dvec = np.r_[pts[1][:2] - pts[0][:2], 0.]
        if float(np.linalg.norm(dvec)) < .01:
            return None
        u = unit(dvec)
        L.log('lean_clock_top', answer=ans, top_dir=np.round(u, 3).tolist())
        return u
    except Exception as exc:
        L.log('lean_clock_top_error', error=str(exc)[:200])
        return None


def _alarm_right(L, ctx, obs, on_drawer):
    """Stand a clock lying on its back up again by gravity: jaws across its width (perpendicular to its top
    direction), gripping near its top end, lift so it swings down and hangs upright below the jaws, lower it onto
    the table (a staging spot in front of the left base when it lay on the drawer), release, re-observe."""
    arm = 'left'
    up = _clock_top_dir(L, ctx, obs)
    if up is None:
        return None
    w = unit(np.cross(Z, up))
    cloud = np.asarray(obs.cloud, float)
    c = np.asarray(obs.center, float)
    support = float(obs.top_z) - float(L.p.get('alarm_depth_m', .042)) if on_drawer else L.table_z
    if len(cloud):
        pu = (cloud[:, :2] - c[:2]) @ up[:2]
        lu = float(np.quantile(pu, .97) - np.quantile(pu, .03))
        mid = .5 * float(np.quantile(pu, .97) + np.quantile(pu, .03))
    else:
        lu, mid = .08, 0.
    off = max(.5 * lu - float(L.p.get('right_grip_from_top_m', .018)), .005)
    gxy = c[:2] + up[:2] * (mid + off)
    gz = .5 * (float(obs.top_z) + support)
    hang = .5 * lu + off
    base = L.io.base_transform(arm)[:2, 3]
    if on_drawer:
        spots = [base + r * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])
                 for r in L.p.get('alarm_stage_r', [.42, .38]) for t in L.p.get('alarm_stage_deg', [90, 75, 105])]
    else:
        spots = [gxy]
    lift_up = hang - (gz - support) + float(L.p.get('right_clear_m', .03))
    plan = None
    for tilt in L.p.get('right_tilts', [0, 20, 35, 50, 65]):
        towards = [unit(np.cross(w, Z))] if tilt == 0 else sorted(
            [unit(np.cross(w, Z)), -unit(np.cross(w, Z))], key=lambda s_: -float(np.dot(s_[:2], gxy - base)))
        for tw in towards:
            t = np.radians(tilt)
            a = unit(-np.cos(t) * Z + np.sin(t) * tw)
            for sign in (1, -1):
                R = frame(a, sign * w)
                G = pose(R, [gxy[0], gxy[1], gz])
                low = L.hand_low(arm, G)
                if low < support + .003:
                    G[2, 3] += support + .004 - low
                ref = np.asarray(L.io.joints(arm), float)
                qpre = None
                for b in (.10, .06, .03):
                    pre = pose(R, G[:3, 3] - a * b)
                    qpre = L.solve(arm, pre, ref=ref, retries=1)
                    if qpre is not None:
                        break
                if qpre is None:
                    continue
                lift = pose(R, G[:3, 3] + Z * lift_up)
                if L.solve(arm, G, ref=ref) is None or L.solve(arm, lift, ref=ref) is None:
                    continue
                for sp in spots:
                    zt = max(lift[2, 3], L.table_z + hang + .06)
                    above = pose(R, [sp[0], sp[1], zt])
                    put = pose(R, [sp[0], sp[1], L.table_z + hang + .004])
                    if L.solve(arm, above, ref=ref) is not None and L.solve(arm, put, ref=ref) is not None:
                        plan = dict(arm=arm, q_pre=qpre, pre=pre, grasp=G, lift=lift, above=above, put=put, R=R,
                                    tilt=tilt, spot=sp)
                        break
                if plan:
                    break
            if plan:
                break
        if plan:
            break
    ctx.log('lean_alarm_right_plan', ok=plan is not None, on_drawer=on_drawer, grasp=np.round(gxy, 4).tolist(),
            up=np.round(up, 3).tolist(), lu=round(lu, 4), hang=round(hang, 4),
            tilt=None if plan is None else plan['tilt'])
    if plan is None:
        return None
    try:
        try:
            L.path({arm: [plan['pre']]}, {arm: 1})
        except IKFailure:
            q = L.wrap(plan['q_pre'], L.io.joints(arm))
            L.joint_move(arm, plan['q_pre'] if q is None else q, 1)
        L.path({arm: [plan['grasp']]}, {arm: 1}, step=.02, final_tol=(.006, .06))
        L.hold({arm: 0}, int(L.p.get('close_actions', 10)))
        held = L.sk._jaw_contact(arm)
        L.path({arm: [plan['lift']]}, {arm: 0}, step=.01)
        L.hold({arm: 0}, int(L.p.get('right_swing_actions', 10)))
        L.snap(arm, 'right_hang')
        L.path({arm: [plan['above']]}, {arm: 0}, step=.03)
        low = plan['put'].copy()
        low[2, 3] -= .01
        L.path({arm: [low]}, {arm: 0}, step=.005)
        L.hold({arm: 0}, 3)
        for k in range(1, 7):
            L.hold({arm: k / 6.}, 1)
        back = pose(plan['R'], L.io.tcp(arm)[:3, 3] - plan['R'][:, 0] * .06 + Z * .03)
        try:
            L.path({arm: [back]}, {arm: 1}, step=.02)
        except IKFailure:
            L.up(arm, .06, 1)
        ctx.log('lean_alarm_right_done', held=held)
    except IKFailure as exc:
        ctx.log('lean_alarm_right_ik', diag=str(exc)[:200])
        L.hold({arm: 1}, 6)
        L.up(arm, .08, 1)
    L.home()
    try:
        return L.ground('alarm', near=plan['spot'])
    except EvidenceUnavailable:
        return None


def _axis_rot(w, ang):
    """Rotation by ``ang`` (rad) about unit axis ``w`` (Rodrigues)."""
    w = unit(w)
    K = np.array([[0., -w[2], w[1]], [w[2], 0., -w[0]], [-w[1], w[0], 0.]])
    return np.eye(3) + np.sin(ang) * K + (1. - np.cos(ang)) * (K @ K)


def _fig_right(L, ctx, obs, spec):
    arm, stand, support_z = spec[0], np.asarray(spec[1][:2], float), float(spec[2])
    cloud = np.asarray(obs.cloud, float)
    cloud = cloud[np.isfinite(cloud).all(axis=1)] if len(cloud) else cloud
    if len(cloud) < 30:
        return None
    c = np.median(cloud[:, :2], axis=0)
    xy = cloud[:, :2] - c
    ev, evec = np.linalg.eigh(np.cov(xy.T))
    u = np.r_[evec[:, -1], 0.]
    pu = xy @ u[:2]
    lo, hi = float(np.quantile(pu, .03)), float(np.quantile(pu, .97))
    if np.linalg.norm(c + hi * u[:2] - stand) < np.linalg.norm(c + lo * u[:2] - stand):
        u, pu, lo, hi = -u, -pu, -hi, -lo
    lu = hi - lo
    w = unit(np.cross(Z, u))
    pw = xy @ w[:2]
    base = L.io.base_transform(arm)[:2, 3]
    d0 = float(np.arctan2(*(stand - base)[::-1]))
    plan, why = None, {}
    t0 = time.monotonic()
    for frac in L.p.get('fig_right_fracs', [.45, .55, .35]):
        if time.monotonic() - t0 > float(L.p.get('fig_right_search_s', 90)):
            why['timeout'] = 1
            break
        t = lo + frac * lu
        sec = np.abs(pu - t) < .01
        if sec.sum() < 8:
            why['sparse'] = why.get('sparse', 0) + 1
            continue
        width = float(np.quantile(pw[sec], .97) - np.quantile(pw[sec], .03))
        if width > float(L.p.get('fig_right_max_w', .07)):
            why['wide'] = why.get('wide', 0) + 1
            continue
        top = float(np.quantile(cloud[sec, 2], .95))
        g = np.r_[c + t * u[:2], .5 * (top + L.table_z)]
        s = t - lo
        zl = max(L.table_z + s, support_z + s + float(L.p.get('figurine_drop_m', .005))) + float(
            L.p.get('fig_right_clear_m', .05))
        ref = np.asarray(L.io.joints(arm), float)
        for alpha in L.p.get('fig_right_tilts', [25, 35, 15, 45, 5]):
            al = np.radians(float(alpha))
            a = unit(-np.cos(al) * Z - np.sin(al) * u)
            for sign in (1, -1):
                Rg = frame(a, sign * w)
                G = pose(Rg, g)
                low = L.hand_low(arm, G)
                if low < L.table_z + .003:
                    G[2, 3] += L.table_z + .004 - low
                qpre, pre = None, None
                for b in (.08, .05, .03):
                    pre = pose(Rg, G[:3, 3] - a * b)
                    qpre = L.solve(arm, pre, ref=ref, retries=1)
                    if qpre is not None:
                        break
                if qpre is None:
                    why['pre'] = why.get('pre', 0) + 1
                    continue
                lift = pose(Rg, [G[0, 3], G[1, 3], zl])
                if L.solve(arm, G, ref=qpre) is None or L.solve(arm, lift, ref=qpre) is None:
                    why['grasp'] = why.get('grasp', 0) + 1
                    continue
                for off in L.p.get('fig_right_yaw_offs', [0, 30, -30, 60, -60, 90, -90]):
                    if time.monotonic() - t0 > float(L.p.get('fig_right_search_s', 90)):
                        break
                    psi = d0 + np.radians(float(off)) - float(np.arctan2(u[1], u[0]))
                    n = int(L.p.get('fig_right_turn_steps', 6))
                    turn = []
                    for k in range(1, n + 1):
                        Q = _axis_rot(Z, psi * k / n) @ _axis_rot(w, -.5 * np.pi * k / n)
                        p_ = lift[:3, 3] + (np.r_[stand, zl] - lift[:3, 3]) * .5 * k / n
                        turn.append(pose(Q @ Rg, p_))
                    Rf = turn[-1][:3, :3]
                    above = pose(Rf, [stand[0], stand[1], zl])
                    place = pose(Rf, [stand[0], stand[1], support_z + s + float(L.p.get('figurine_drop_m', .005))])
                    qs, ok, q_turn = L.solve(arm, lift, ref=qpre), True, []
                    for T in turn + [above, place]:
                        best = None if qs is None else L.solve_local(arm, T, iters=25, q0=qs)
                        for _ in range(0 if best is not None else int(L.p.get('fig_right_ik_tries', 4))):
                            q = None if qs is None else L.solve(arm, T, ref=qs)
                            if q is not None and (best is None or np.max(np.abs(q - qs)) < np.max(np.abs(best - qs))):
                                best = q
                        if best is None or float(np.max(np.abs(best - qs))) > float(L.p.get('fig_right_max_jump', 1.2)):
                            ok = False
                            break
                        qs = best
                        q_turn.append(best)
                    if not ok:
                        why['turn'] = why.get('turn', 0) + 1
                        continue
                    plan = dict(arm=arm, role='fig_right', q_pre=qpre, pre=pre, grasp=G, lift=lift, travel=turn[-1],
                                turn=[], q_turn=q_turn[:n], above=above, place=place, R=Rf, release_g=1., grip_f=.5 * width,
                                clear_z=support_z + lu + .05, offset=.5 * width, hang=True, h=lu, goal_xy=None,
                                alpha=alpha, yaw_off=off, frac=frac, s=s)
                    break
                if plan:
                    break
            if plan:
                break
        if plan:
            break
    ctx.log('lean_fig_right_plan', ok=plan is not None, u=np.round(u, 3).tolist(), lu=round(lu, 4),
            fails=why, **({} if plan is None else dict(alpha=plan['alpha'], yaw_off=plan['yaw_off'],
                                                       frac=plan['frac'], s=round(plan['s'], 4),
                                                       grasp=plan['grasp'][:3, 3].round(4).tolist())))
    if plan is None:
        return None
    held, _ = L.pick(plan)
    ctx.log('lean_fig_right_pick', held=held)
    if held:
        for q in plan['q_turn']:
            qw = L.wrap(q, L.io.joints(arm))
            L.joint_move(arm, q if qw is None else qw, 0, dq=float(L.p.get('fig_right_turn_dq', .06)), max_actions=40)
        plan['role'] = 'figurine'
        ok, _ = L.place(plan)
        ctx.log('lean_fig_right_done', ok=ok)
    else:
        L.hold({arm: 1}, 4)
        L.up(arm, .06, 1)
    L.home()
    try:
        return L.ground('figurine', near=stand)
    except EvidenceUnavailable:
        return None


def _api_head_end(L, ends):
    from PIL import Image, ImageDraw
    from agraph.vendor.perception_geometry import project
    perc = L.ctx.perception
    try:
        hd = perc._new_frame('api_hang_head')
    except Exception as exc:
        L.log('api_error', purpose='fig_head_end', error=str(exc)[:160])
        return None
    img = np.asarray(hd['rgb'], np.uint8)
    hh, ww = img.shape[:2]
    try:
        uv = project(np.asarray(ends, float), np.asarray(hd['K'], float), np.asarray(hd['T_world_camera'], float))
    except Exception:
        return None
    uv = np.asarray(uv, float)[:, :2]
    cu, cv = uv.mean(axis=0)
    r = int(L.p.get('fig_hang_api_crop_px', 120))
    u0, v0 = int(np.clip(cu - r, 0, max(ww - 2 * r, 0))), int(np.clip(cv - r, 0, max(hh - 2 * r, 0)))
    crop = Image.fromarray(img[v0:v0 + 2 * r, u0:u0 + 2 * r])
    sc = 3
    crop = crop.resize((crop.width * sc, crop.height * sc), Image.BICUBIC)
    d = ImageDraw.Draw(crop)
    for name, (u, v), col in zip('AB', uv, [(255, 40, 40), (40, 120, 255)]):
        x, y = (u - u0) * sc, (v - v0) * sc
        d.ellipse([x - 10, y - 10, x + 10, y + 10], outline=col, width=4)
        d.text((x + 14, y - 14), name, fill=col)
    path = _api_png(L, np.asarray(crop), 'head_end')
    prompt = ('Zoomed view from a camera above a wooden table. A toy figurine (a potted cactus toy, a Hulk, an Iron '
              'Man or a Monkey King figure, usually on a round base / pot) has fallen over and lies on its side. Its '
              'two ends are marked with circles: A (red) and B (blue). Which marked end is the figure\'s HEAD / top '
              '(the end opposite its base, pot or feet)? Return JSON {"head": "A" or "B", "confidence": 0-1, '
              '"why": "few words"}.')
    ans = _api_ask(L, 'fig_head_end', prompt, path, ['head'])
    if ans is None:
        return None
    h = str(ans.get('head', '')).strip().upper()[:1]
    try:
        conf = float(ans.get('confidence', 1.))
    except (TypeError, ValueError):
        conf = 1.
    L.log('api_head_end', head=h, confidence=conf, why=str(ans.get('why'))[:120])
    if h not in ('A', 'B') or conf < float(L.p.get('fig_hang_api_min_conf', .6)):
        return None
    return 0 if h == 'A' else 1


def _api_fig_audit(L, ctx):
    from PIL import Image
    from agraph.vendor.perception_geometry import project
    perc = L.ctx.perception
    try:
        hd = perc._new_frame('api_fig_audit')
    except Exception as exc:
        L.log('api_error', purpose='fig_audit', error=str(exc)[:160])
        return None
    img = np.asarray(hd['rgb'], np.uint8)
    hh, ww = img.shape[:2]
    st = L.scene.get('stand')
    pts = [np.r_[np.asarray(st.center[:2], float), L.table_z]] if st is not None else []
    fg = L.scene.get('figurine')
    if fg is not None:
        pts.append(np.r_[np.asarray(fg.center[:2], float), L.table_z + .05])
    if not pts:
        return None
    try:
        uv = np.asarray(project(np.asarray(pts, float), np.asarray(hd['K'], float),
                                np.asarray(hd['T_world_camera'], float)), float)[:, :2]
    except Exception:
        return None
    cu, cv = uv.mean(axis=0)
    r = int(L.p.get('api_fig_audit_crop_px', 130))
    u0, v0 = int(np.clip(cu - r, 0, max(ww - 2 * r, 0))), int(np.clip(cv - r, 0, max(hh - 2 * r, 0)))
    crop = Image.fromarray(img[v0:v0 + 2 * r, u0:u0 + 2 * r])
    crop = crop.resize((crop.width * 3, crop.height * 3), Image.BICUBIC)
    path = _api_png(L, np.asarray(crop), 'fig_audit')
    prompt = ('Zoomed view from a camera above a wooden table, next to a white drawer cabinet. A robot had to put a toy '
              'figurine (a potted cactus toy, a Hulk, an Iron Man or a Monkey King figure, each on a base or pot) onto '
              'the stand: a very small grey square pad (about 3.5 cm) lying flat on the table near the cabinet. '
              'Classify the figurine: "ok" = standing upright with its base/pot resting on the grey pad (the pad may be '
              'hidden under the base); "lying" = fallen over on its side or back; "leaning" = base on or near the pad '
              'but the body clearly tilted, e.g. resting against the cabinet; "off" = standing upright but its base '
              'is not on the pad (pad visible beside it, or the figure stands elsewhere). '
              'Return JSON {"state": "ok"|"lying"|"leaning"|"off", "confidence": 0-1, "why": "few words"}.')
    ans = _api_ask(L, 'fig_audit', prompt, path, ['state'])
    if ans is None:
        return None
    s = str(ans.get('state', '')).strip().lower()
    try:
        conf = float(ans.get('confidence', 1.))
    except (TypeError, ValueError):
        conf = 1.
    L.log('api_fig_audit', state=s, confidence=conf, why=str(ans.get('why'))[:120])
    if s not in ('ok', 'lying', 'leaning', 'off') or conf < float(L.p.get('api_fig_audit_min_conf', .6)):
        return None
    return s


def _fig_hang_right(L, ctx, obs, spec):
    stand, support_z = np.asarray(spec[1][:2], float), float(spec[2])
    cloud = np.asarray(obs.cloud, float)
    cloud = cloud[np.isfinite(cloud).all(axis=1)] if len(cloud) else cloud
    if len(cloud) < 30:
        ctx.log('lean_fig_hang_plan', ok=False, why='sparse_cloud')
        return None
    c = np.median(cloud[:, :2], axis=0)
    xy = cloud[:, :2] - c
    ev, evec = np.linalg.eigh(np.cov(xy.T))
    u = np.r_[evec[:, -1], 0.]
    pu = xy @ u[:2]
    lo, hi = float(np.quantile(pu, .02)), float(np.quantile(pu, .98))
    if np.linalg.norm(c + hi * u[:2] - stand) < np.linalg.norm(c + lo * u[:2] - stand):
        u, pu, lo, hi = -u, -pu, -hi, -lo
    lu = hi - lo
    src = 'stand'
    if float(np.linalg.norm(c - stand)) > float(L.p.get('fig_hang_near_m', .10)):
        e = float(L.p.get('fig_hang_end_m', .03))
        z_lo = float(np.quantile(cloud[pu < lo + e, 2], .95)) if (pu < lo + e).sum() >= 5 else 0.
        z_hi = float(np.quantile(cloud[pu > hi - e, 2], .95)) if (pu > hi - e).sum() >= 5 else 0.
        if z_hi > z_lo + float(L.p.get('fig_hang_end_dz_m', .005)):
            u, pu, lo, hi = -u, -pu, -hi, -lo
        src = 'height'
        ctx.log('lean_fig_hang_ends', z_foot=round(max(z_lo, z_hi) - L.table_z, 4), z_head=round(min(z_lo, z_hi) - L.table_z, 4))
    if lu < float(L.p.get('fig_hang_min_len_m', .09)):
        ctx.log('lean_fig_hang_plan', ok=False, why='short', lu=round(lu, 4))
        return None
    if L.p.get('fig_hang_api', False):
        ends = [np.r_[c + lo * u[:2], L.table_z + .02], np.r_[c + hi * u[:2], L.table_z + .02]]
        k = _api_head_end(L, ends)
        if k == 0:
            u, pu, lo, hi = -u, -pu, -hi, -lo
            src = 'api_flip'
        elif k == 1:
            src = 'api_agree'
    lu = hi - lo
    w = unit(np.cross(Z, u))
    pw = xy @ w[:2]
    drop = float(L.p.get('fig_hang_drop_m', .012))
    clear = float(L.p.get('fig_hang_clear_m', .03))
    jaw = float(L.p.get('fig_hang_max_w', .065))
    arms = [spec[0]] + [a for a in L.io.arms if a != spec[0]]
    plan, why = None, {}
    t0 = time.monotonic()
    for inset in L.p.get('fig_hang_insets', [.025, .035, .045, .06]):
        t = hi - float(inset)
        sec = np.abs(pu - t) < .008
        if sec.sum() < 5:
            why['sparse'] = why.get('sparse', 0) + 1
            continue
        width = float(np.quantile(pw[sec], .95) - np.quantile(pw[sec], .05))
        if width > jaw:
            why['wide'] = why.get('wide', 0) + 1
            continue
        top = float(np.quantile(cloud[sec, 2], .95))
        pc = float(np.median(pw[sec]))
        g = np.r_[c + t * u[:2] + pc * w[:2], max(.5 * (top + L.table_z), L.table_z + .012)]
        s = t - lo
        z_hang = max(L.table_z, support_z) + s + clear
        z_place = support_z + s + drop
        for arm in arms:
            ref0 = np.asarray(L.io.joints(arm), float)
            rad = unit(np.r_[g[:2] - L.io.base_transform(arm)[:2, 3], 0.])
            dirs = [(t, u) for t in L.p.get('fig_hang_tilts', [0, 15, -15, 30, -30])]
            if L.p.get('fig_hang_radial_first', False):
                dirs = dirs[:1] + [(t, rad) for t in L.p.get('fig_hang_radial_tilts', [])] + dirs[1:]
                rad_done = True
            else:
                rad_done = False
            dirs += [] if rad_done else [(t, rad) for t in L.p.get('fig_hang_radial_tilts', [])]
            for alpha, tdir in dirs:
                if time.monotonic() - t0 > float(L.p.get('fig_hang_search_s', 60)):
                    why['timeout'] = 1
                    break
                al = np.radians(float(alpha))
                a = unit(-np.cos(al) * Z + np.sin(al) * tdir)
                if abs(float(np.dot(unit(w - a * float(np.dot(w, a))), Z))) > np.sin(np.radians(
                        float(L.p.get('fig_hang_max_pivot_tilt_deg', 35)))):
                    why['pivot'] = why.get('pivot', 0) + 1
                    continue
                for sign in (1, -1):
                    R = frame(a, sign * w)
                    G = pose(R, g)
                    low = L.hand_low(arm, G)
                    if low < L.table_z + .004:
                        G[2, 3] += L.table_z + .004 - low
                    pre = pose(R, G[:3, 3] - a * float(L.p.get('fig_hang_pre_m', .06)))
                    lift = pose(R, [G[0, 3], G[1, 3], max(z_hang, G[2, 3] + .03)])
                    above = pose(R, [stand[0], stand[1], lift[2, 3]])
                    place = pose(R, [stand[0], stand[1], z_place])
                    qs, ok = [], True
                    ref = ref0
                    for T in (pre, G, lift, above, place):
                        q = L.solve(arm, T, ref=ref, retries=int(L.p.get('fig_hang_ik_retries', 2)))
                        if q is None or (qs and float(np.max(np.abs(q - ref))) > float(L.p.get('fig_hang_max_jump', 1.2))):
                            ok = False
                            break
                        qs.append(q)
                        ref = q
                    if not ok:
                        why[f'ik{len(qs)}'] = why.get(f'ik{len(qs)}', 0) + 1
                        continue
                    plan = dict(arm=arm, pre=pre, grasp=G, lift=lift, above=above, place=place, q=qs, s=s,
                                width=width, alpha=alpha, inset=inset, radial=tdir is rad)
                    break
                if plan:
                    break
            if plan:
                break
        if plan:
            break
    ctx.log('lean_fig_hang_plan', ok=plan is not None, src=src, u=np.round(u, 3).tolist(), lu=round(lu, 4), fails=why,
            secs=round(time.monotonic() - t0, 1),
            **({} if plan is None else dict(arm=plan['arm'], alpha=plan['alpha'], radial=plan['radial'], inset=plan['inset'],
                                            s=round(plan['s'], 4), width=round(plan['width'], 4),
                                            grasp=plan['grasp'][:3, 3].round(4).tolist())))
    if plan is None:
        return None
    arm = plan['arm']
    c0 = L.io.action_count
    res = 'ik'
    try:
        hi_ = plan['pre'].copy()
        hi_[2, 3] = max(hi_[2, 3], float(L.io.tcp(arm)[2, 3]))
        try:
            L.path({arm: [hi_, plan['pre']]}, {arm: 1})
        except IKFailure:
            q = L.wrap(plan['q'][0], L.io.joints(arm))
            L.joint_move(arm, plan['q'][0] if q is None else q, 1)
            if not L.reached(arm, plan['pre'], (.02, .1)):
                raise IKFailure(dict(reason='hang_pre_not_reached', arm=arm))
        L.path({arm: [plan['grasp']]}, {arm: 1}, step=.02, final_tol=(.005, .06))
        L.hold({arm: 0}, int(L.p.get('close_actions', 10)))
        stuck = float(L.p.get('fig_hang_stuck_m', .03))
        L.path({arm: [plan['lift']]}, {arm: 0}, step=float(L.p.get('fig_hang_lift_step_m', .01)), abort_stuck=stuck)
        L.hold({arm: 0}, int(L.p.get('fig_hang_settle', 6)))
        held = L.holding(arm)
        ctx.log('lean_fig_hang_lift', held=held, actions=L.io.action_count - c0)
        if not held and not L.p.get('fig_hang_ignore_empty', True):
            res = 'empty'
        else:
            L.path({arm: [plan['above']]}, {arm: 0}, step=.02, abort_stuck=stuck)
            L.hold({arm: 0}, int(L.p.get('fig_hang_settle', 6)))
            L.path({arm: [plan['place']]}, {arm: 0}, step=.008, abort_stuck=stuck)
            L.hold({arm: 0}, 2)
            for k in range(1, 5):
                L.hold({arm: k / 4.}, 1)
            L.hold({arm: 1}, 2)
            back = plan['place'].copy()
            back[:3, 3] -= plan['place'][:3, 0] * .08
            L.path({arm: [back]}, {arm: 1}, step=.02)
            res = 'placed'
    except IKFailure as exc:
        ctx.log('lean_fig_hang_ik', diag=str(exc)[:200])
        for k in range(1, 4):
            L.hold({arm: k / 3.}, 1)
        T = L.io.tcp(arm).copy()
        T[:3, 3] -= T[:3, 0] * .06
        try:
            L.path({arm: [T]}, {arm: 1}, step=.02)
        except IKFailure:
            L.up(arm, .06, 1)
    ctx.log('lean_fig_hang_done', result=res, actions=L.io.action_count - c0)
    L.home()
    try:
        return L.ground('figurine', near=stand)
    except EvidenceUnavailable:
        return None


def _wrist_mount(L, arm):
    """Fixed TCP->wrist-camera transform of ``arm`` (encoder TCP and that frame's own camera pose), measured once."""
    mounts = getattr(L, 'wrist_mount', None)
    if mounts is None:
        mounts = L.wrist_mount = {}
    if arm not in mounts:
        rec = L.ctx.perception._new_frame('wrist_mount', wrist=arm)
        mounts[arm] = np.linalg.inv(L.io.tcp(arm)) @ np.asarray(rec['T_world_camera'], float)
    return mounts[arm]


def _look_pose(L, arm, target, top_z):
    """TCP pose putting ``arm``'s wrist camera wlook_dist from ``target`` (xyz), looking down at it from the arm's side
    (USD camera: looks along -Z, image up = +Y); whole arm clear of the drawer box, hand above the figure. None."""
    M = _wrist_mount(L, arm)
    Minv = np.linalg.inv(M)
    p = np.asarray(target, float)
    b = np.asarray(L.io.base_transform(arm)[:2, 3], float)
    h0 = unit(np.r_[b - p[:2], 0.])[:2]
    dbox = L.drawer_box('figurine')
    for dist in L.p.get('wlook_dists', [.30, .36, .25]):
        for el in L.p.get('wlook_elev_deg', [55, 65, 45]):
            for daz in L.p.get('wlook_az_deg', [0, 30, -30, 60, -60]):
                a = np.radians(daz)
                hd = np.array([np.cos(a) * h0[0] - np.sin(a) * h0[1], np.sin(a) * h0[0] + np.cos(a) * h0[1]])
                e = np.radians(el)
                zc = np.r_[np.cos(e) * hd, np.sin(e)]
                c = p + float(dist) * zc
                yc = unit(Z - zc * float(Z @ zc))
                xc = np.cross(yc, zc)
                for roll in (0, 180, 90, -90):
                    r = np.radians(roll)
                    x2, y2 = np.cos(r) * xc + np.sin(r) * yc, -np.sin(r) * xc + np.cos(r) * yc
                    Tc = np.eye(4)
                    Tc[:3, 0], Tc[:3, 1], Tc[:3, 2], Tc[:3, 3] = x2, y2, zc, c
                    T = Tc @ Minv
                    tcp = T[:3, 3]
                    if tcp[2] < float(top_z) + .03 and float(np.linalg.norm(tcp[:2] - p[:2])) < .10:
                        continue
                    q = L.solve(arm, T)
                    if q is None:
                        continue
                    if dbox is not None and L.box_hits(arm, dbox, [q]):
                        continue
                    return T, dict(dist=dist, elev=el, az=daz, roll=roll), q
    return None



WRIST_FIG_PHRASES = ('figurine', 'toy', 'potted plant', 'statue')
WRIST_BASE_PHRASES = ('figurine base', 'plant pot')
WRIST_STAND_PHRASES = ('small square tile', 'coaster', 'small square pad')


def _wrist_fig_mask(L, arm, stage):
    """f1026c: silhouette of the held figure in the holding arm's own wrist camera (union of the SAM3 figure/base
    masks, gripper pixels removed, 4x downsampled). The camera moves with the jaws, so a figure held rigidly keeps
    its silhouette from the close to the end of the carry; one that turns in the jaws does not. None if unavailable."""
    perc = L.ctx.perception
    if getattr(perc, 'local_grounder', None) is None:
        return None
    try:
        rec = perc._new_frame(stage, wrist=arm)
        dets = perc.local_grounder.client.detect(
            rec['png'], [(p, 'full', None) for p in WRIST_FIG_PHRASES + WRIST_BASE_PHRASES])
        h, w = np.asarray(rec['depth']).shape[:2]
        try:
            hand = perc._hand_pixels(rec)
        except Exception:
            hand = None
        hand = hand if hand is not None and hand.shape == (h, w) else np.zeros((h, w), bool)
        m = np.zeros((h, w), bool)
        for d in dets:
            if float(d['score']) >= float(L.p.get('rot_min_score', .3)):
                m |= np.asarray(d['mask'], bool)
        m &= ~hand
        return m[::4, ::4]
    except Exception as exc:
        L.log('lean_rot_mask_error', stage=stage, error=str(exc)[:160])
        return None


def _crack_frame(L, arm, stage, with_mask):
    """f1026d: holding-arm wrist frame -> dict(rgb, hand, mask, src). mask = SAM3 figure/base silhouette parts
    reaching the image centre (src 'sam3'), or, when SAM3 finds too little, the central lower image (src 'centre');
    gripper pixels are removed. None if unavailable."""
    perc = L.ctx.perception
    try:
        rec = perc._new_frame(stage, wrist=arm)
        rgb = np.asarray(rec['rgb'])
        h, w = rgb.shape[:2]
        try:
            hand = perc._hand_pixels(rec)
        except Exception:
            hand = None
        hand = hand if hand is not None and hand.shape == (h, w) else np.zeros((h, w), bool)
        out = dict(rgb=rgb, hand=hand, mask=None, src=None)
        if not with_mask:
            return out
        m = np.zeros((h, w), bool)
        if getattr(perc, 'local_grounder', None) is not None:
            dets = perc.local_grounder.client.detect(
                rec['png'], [(p, 'full', None) for p in WRIST_FIG_PHRASES + WRIST_BASE_PHRASES])
            for d in dets:
                if float(d['score']) >= float(L.p.get('rot_min_score', .3)):
                    m |= np.asarray(d['mask'], bool)
            m = _central_parts(m & ~hand)
        out['src'] = 'sam3'
        if int(m.sum()) < int(L.p.get('fig_crack_min_px', 1500)):
            m = np.zeros((h, w), bool)
            m[h // 3:, w // 4:3 * w // 4] = True
            m &= ~hand
            out['src'] = 'centre'
        out['mask'] = m
        return out
    except Exception as exc:
        L.log('lean_crack_frame_error', stage=stage, error=str(exc)[:160])
        return None


def _central_parts(m):
    """Connected parts of a downsampled wrist mask that reach the central half of the image (the held figure sits
    between the jaws; other figure-like detections in the background are dropped from the reference)."""
    from scipy.ndimage import label
    lab, n = label(m)
    h, w = m.shape
    keep = np.zeros_like(m)
    for i in range(1, n + 1):
        cc = lab == i
        if cc[h // 4:3 * h // 4, w // 4:3 * w // 4].any():
            keep |= cc
    return keep


def _fig_rotated(L, arm, ref, stage):
    """True when the held figure's wrist silhouette moved away from the reference taken after the close."""
    if ref is None or int(ref.sum()) < int(L.p.get('rot_min_px', 150)):
        return False
    m = _wrist_fig_mask(L, arm, stage)
    if m is None:
        return False
    cov = float((m & ref).sum()) / max(float(ref.sum()), 1.)
    rot = cov < float(L.p.get('rot_cov_min', .5))
    L.log('lean_rot_check', stage=stage, cov=round(cov, 3), n_ref=int(ref.sum()), n=int(m.sum()), rotated=rot)
    return rot


def _ray_table(K, T, u, v, z):
    """Pixel centres (u, v) -> world xy where their rays meet the plane z (USD camera: looks along -Z)."""
    u, v = np.asarray(u, float) + .5, np.asarray(v, float) + .5
    d = np.stack([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones_like(u)], 1) @ T[:3, :3].T
    s = (z - T[2, 3]) / d[:, 2]
    return T[:2, 3] + s[:, None] * d[:, :2]


def _wrist_silhouette_foot(L, perc, rec, near_xy):
    """r8b: depth-free foot centre from a wrist frame."""
    from scipy.ndimage import binary_dilation
    K, T = np.asarray(rec['K'], float), np.asarray(rec['T_world_camera'], float)
    client = perc.local_grounder.client
    prompts = [(p, 'full', None) for p in WRIST_FIG_PHRASES + WRIST_BASE_PHRASES + WRIST_STAND_PHRASES]
    dets = client.detect(rec['png'], prompts)
    h, w = np.asarray(rec['depth']).shape[:2]
    try:
        hand = perc._hand_pixels(rec)
    except Exception:
        hand = None
    hand = hand if hand is not None and hand.shape == (h, w) else np.zeros((h, w), bool)
    zt = L.table_z + float(L.p.get('wlook_contact_dz', .0015))
    near = np.asarray(near_xy[:2], float)

    def bottom_xy(m):
        ys, xs = np.nonzero(m)
        if not len(ys):
            return None
        k = ys >= np.quantile(ys, .97)
        return _ray_table(K, T, xs[k], ys[k], zt).mean(axis=0)
    figs = []
    for d in dets:
        if d['phrase'] in WRIST_FIG_PHRASES and float(d['score']) >= float(L.p.get('wlook_fig_min_score', .3)):
            m = d['mask'] & ~hand
            if m.sum() < 400:
                continue
            b = bottom_xy(m)
            if b is None or float(np.linalg.norm(b - near)) > float(L.p.get('wlook_near_m', .12)):
                continue
            figs.append((float(d['score']) + 1e-6 * float(m.sum()), m, b))
    out = dict(found=bool(figs))
    stands = [d for d in dets if d['phrase'] in WRIST_STAND_PHRASES and float(d['score']) >= .3]
    if stands:
        sm = max(stands, key=lambda d: float(d['score']))['mask']
        ys, xs = np.nonzero(sm)
        if 50 <= len(ys):
            out['stand_rp'] = _ray_table(K, T, xs, ys, L.table_z + .0015).mean(axis=0)
    if not figs:
        return out
    _, sil, _ = max(figs, key=lambda f: f[0])
    grow = binary_dilation(sil, iterations=3)
    for d in dets:
        if d['phrase'] in WRIST_BASE_PHRASES and float(d['score']) >= .3:
            m = d['mask'] & ~hand
            if (m & grow).sum() > .05 * max(int(m.sum()), 1) and m.sum() < 1.5 * sil.sum():
                sil = sil | m
    sil = sil & ~hand
    bear = _wrist_bearing(L, sil, K, T)
    if bear is not None:
        out.update(bearing=bear[0], bear_spread=round(bear[1], 4), cam_xy=T[:2, 3].copy())
    cols = np.flatnonzero(sil.any(axis=0))
    vb = np.array([np.flatnonzero(sil[:, u]).max() for u in cols])
    near_hand = binary_dilation(hand, iterations=3)
    ok = (vb < h - 2) & ~near_hand[np.minimum(vb + 1, h - 1), cols]
    cols, vb = cols[ok], vb[ok]
    if len(cols) < 10:
        out['fit'] = False
        return out
    xy = _ray_table(K, T, cols, vb, zt)
    front = xy[int(np.argmax(vb))]
    xy = xy[np.linalg.norm(xy - front, axis=1) < float(L.p.get('wlook_arc_m', .08))]
    view = unit(np.r_[front - T[:2, 3], 0.])[:2]
    fit = None
    if len(xy) >= 10:
        try:
            c, r = _trim_circle(xy)
            if float(L.p.get('wlook_r_min_m', .012)) <= r <= float(L.p.get('wlook_r_max_m', .06)) \
                    and float((c - front) @ view) > 0:
                fit = (c, r)
        except Exception:
            fit = None
    if fit is None:
        perp = np.abs((xy - front) @ np.array([-view[1], view[0]]))
        r = float(np.clip(np.quantile(perp, .95), .015, .05)) if len(perp) else .03
        out.update(foot=front + r * view, r=r, n=int(len(xy)), mode='front+r', fit=True)
    else:
        out.update(foot=fit[0], r=fit[1], n=int(len(xy)), mode='arc', fit=True)
    out['front'] = front
    return out


def _wrist_bearing(L, sil, K, T):
    """r8b: horizontal bearing (unit xy from the camera) of the vertical plane through the camera that holds the figure's
    axis: per-row midpoints of the lower silhouette (pedestal: lowest wbear_frac of its rows, rows clipped by the image
    border or the hand dropped) back-projected; every ray in a vertical plane through the camera shares its xy
    direction. Depth-free. Returns (bearing, spread_rad, rows) or None."""
    ys = np.flatnonzero(sil.any(axis=1))
    if len(ys) < 10:
        return None
    h, w = sil.shape
    lo = ys.max() - max(int(float(L.p.get('wbear_frac', .3)) * (ys.max() - ys.min() + 1)), 6)
    mids = []
    for v in range(max(lo, ys.min()), ys.max() + 1):
        xs = np.flatnonzero(sil[v])
        if len(xs) < 4 or xs.min() <= 1 or xs.max() >= w - 2:
            continue
        mids.append((.5 * (xs.min() + xs.max()), v))
    if len(mids) < 5:
        return None
    m = np.asarray(mids, float)
    d = np.stack([(m[:, 0] + .5 - K[0, 2]) / K[0, 0], -(m[:, 1] + .5 - K[1, 2]) / K[1, 1], -np.ones(len(m))], 1) @ T[:3, :3].T
    ang = np.arctan2(d[:, 1], d[:, 0])
    a0 = float(np.median(ang))
    return np.array([np.cos(a0), np.sin(a0)]), float(np.quantile(np.abs(ang - a0), .8)), int(len(m))


def _cross_bearings(c1, b1, c2, b2):
    """Intersection of two xy lines c + t b; None when nearly parallel (< 20 deg)."""
    A = np.c_[b1, -b2]
    if abs(float(np.linalg.det(A))) < np.sin(np.radians(20)):
        return None
    t = np.linalg.solve(A, np.asarray(c2, float) - np.asarray(c1, float))
    return np.asarray(c1, float) + t[0] * b1 if t[0] > 0 and t[1] > 0 else None


def _trim_circle(xy):
    def kasa(p):
        sol = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
        return sol[:2], float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.)))
    c, r = kasa(xy)
    for _ in range(2):
        res = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        k = res < max(.003, float(np.quantile(res, .8)))
        if k.sum() < 8:
            break
        c, r = kasa(xy[k])
    return c, r


def _seg_dist(p, a, b):
    """Distance from point p to the segment a-b (3-D)."""
    p, a, b = (np.asarray(x, float) for x in (p, a, b))
    d = b - a
    t = float(np.clip((p - a) @ d / max(float(d @ d), 1e-12), 0., 1.))
    return float(np.linalg.norm(p - (a + t * d)))


def _pr_look_pose(L, free, hold_arm, foot, top_z, head_xyz, avoid=None):
    M = _wrist_mount(L, free)
    Minv = np.linalg.inv(M)
    p = np.asarray(foot, float)
    b = np.asarray(L.io.base_transform(free)[:2, 3], float)
    h0 = unit(np.r_[b - p[:2], 0.])[:2]
    dbox = L.drawer_box('figurine')
    Th = L.io.tcp(hold_arm)
    hold_pts = [Th[:3, 3] - Th[:3, 0] * s_ for s_ in (0., .06, .12)]
    los, hlos = float(L.p.get('pr_los_m', .07)), float(L.p.get('pr_head_los_m', .08))
    for el in L.p.get('pr_elev_deg', [40, 50, 30]):
        for dist in L.p.get('pr_dists', [.30, .36]):
            for daz in L.p.get('pr_az_deg', [0, 30, -30, 60, -60, 90, -90]):
                a = np.radians(daz)
                hd = np.array([np.cos(a) * h0[0] - np.sin(a) * h0[1], np.sin(a) * h0[0] + np.cos(a) * h0[1]])
                e = np.radians(el)
                zc = np.r_[np.cos(e) * hd, np.sin(e)]
                c = p + float(dist) * zc
                if min(_seg_dist(q_, c, p) for q_ in hold_pts) < los:
                    continue
                if avoid is not None and float(np.dot(-hd, avoid)) > np.cos(np.radians(float(
                        L.p.get('pr_min_sep_deg', 40)))):
                    continue
                yc = unit(Z - zc * float(Z @ zc))
                xc = np.cross(yc, zc)
                for roll in (0, 180, 90, -90):
                    r = np.radians(roll)
                    x2, y2 = np.cos(r) * xc + np.sin(r) * yc, -np.sin(r) * xc + np.cos(r) * yc
                    Tc = np.eye(4)
                    Tc[:3, 0], Tc[:3, 1], Tc[:3, 2], Tc[:3, 3] = x2, y2, zc, c
                    T = Tc @ Minv
                    tcp = T[:3, 3]
                    if tcp[2] < float(top_z) + .03 and float(np.linalg.norm(tcp[:2] - p[:2])) < .10:
                        continue
                    fpts = [tcp - T[:3, 0] * s_ for s_ in (0., .06, .12)]
                    if head_xyz is not None and min(_seg_dist(q_, head_xyz, p) for q_ in fpts) < hlos:
                        continue
                    if min(float(np.linalg.norm(f_ - h_)) for f_ in fpts for h_ in hold_pts) < float(
                            L.p.get('pr_hand_gap_m', .12)):
                        continue
                    q = L.solve(free, T)
                    if q is None:
                        continue
                    if dbox is not None and L.box_hits(free, dbox, [q]):
                        continue
                    return T, dict(dist=dist, elev=el, az=daz, roll=roll), q
    return None


def _prerelease_check(L, arm, plan, low):
    ctx = L.ctx
    others = [a for a in L.io.arms if a != arm]
    if not others or getattr(L.ctx.perception, 'local_grounder', None) is None:
        return
    free = others[0]
    if L.remaining() < int(L.p.get('prerelease_min_remaining', 260)):
        ctx.log('pr_check', result='budget', remaining=L.remaining())
        return
    goal = np.asarray(plan['goal_xy'], float)
    foot0 = np.r_[goal, L.table_z + .02]
    top_z = L.table_z + float(plan.get('h', L.facts_h.get('figurine', .15)))
    perc = L.ctx.perception
    q0 = np.asarray(L.io.joints(free), float)
    c0 = L.io.action_count
    ms, avoid = [], None
    try:
        for v in range(2):
            try:
                lp = _pr_look_pose(L, free, arm, foot0, top_z, None, avoid=avoid)
            except Exception as exc:
                ctx.log('pr_check', result='look_error', view=v, error=str(exc)[:160])
                return
            if lp is None:
                ctx.log('pr_check', result='no_pose', view=v)
                return
            T, info, q = lp
            L.joint_move(free, q, 1, max_actions=int(L.p.get('wlook_move_max_actions', 60)))
            lag = float(np.linalg.norm(L.io.tcp(free)[:3, 3] - T[:3, 3]))
            if lag > float(L.p.get('pr_max_lag_m', .06)):
                ctx.log('pr_check', result='not_reached', view=v, lag=round(lag, 4), actions=L.io.action_count - c0)
                return
            try:
                rw = perc._new_frame('pr_wrist', wrist=free)
                m = _wrist_silhouette_foot(L, perc, rw, goal)
            except Exception as exc:
                ctx.log('pr_check', result='measure_error', view=v, error=str(exc)[:160])
                return
            ctx.log('pr_view', view=v, pose=info, frame=rw['frame'], found=m.get('found'),
                    bear_spread=m.get('bear_spread'),
                    bearing=None if m.get('bearing') is None else np.round(m['bearing'], 4).tolist(),
                    arc=None if m.get('foot') is None else np.round(m['foot'], 4).tolist())
            if m.get('bearing') is None:
                return
            ms.append(m)
            avoid = unit(np.r_[goal - np.asarray(m['cam_xy'], float), 0.])[:2]
        foot = _cross_bearings(ms[0]['cam_xy'], np.asarray(ms[0]['bearing']), ms[1]['cam_xy'],
                               np.asarray(ms[1]['bearing']))
        if foot is None or float(np.linalg.norm(foot - goal)) > float(L.p.get('prerelease_sane_m', .08)):
            ctx.log('pr_check', result='no_tri', foot=None if foot is None else np.round(foot, 4).tolist())
            return
        e = foot - goal
        n = float(np.linalg.norm(e))
        ctx.log('pr_check', result='measured', foot=np.round(foot, 4).tolist(), err=np.round(e, 4).tolist(),
                dist=round(n, 4), goal=np.round(goal, 4).tolist())
        if n < float(L.p.get('prerelease_tol_m', .007)) or n > float(L.p.get('prerelease_max_m', .045)):
            return
        Tl = L.io.tcp(arm).copy()
        Tl[2, 3] += float(L.p.get('contact_lift_m', .012))
        S = Tl.copy()
        S[:2, 3] -= float(L.p.get('prerelease_gain', .9)) * e
        D = S.copy()
        D[2, 3] = float(low[2, 3])
        try:
            L.path({arm: [Tl]}, {arm: 0}, step=.005)
            L.path({arm: [S]}, {arm: 0}, step=.01, abort_stuck=.03)
            L.hold({arm: 0}, int(L.p.get('inhand_settle_actions', 4)))
            L.path({arm: [D]}, {arm: 0}, step=.005, final_tol=(.006, .06))
            L.hold({arm: 0}, int(L.p.get('settle_actions', 3)))
            ctx.log('pr_shift', shift=np.round(-float(L.p.get('prerelease_gain', .9)) * e, 4).tolist())
        except IKFailure as exc:
            ctx.log('pr_check', result='shift_ik', diag=str(exc)[:160])
            try:
                L.path({arm: [D]}, {arm: 0}, step=.005)
            except IKFailure:
                pass
    finally:
        L.joint_move(free, q0, 1, max_actions=int(L.p.get('wlook_move_max_actions', 60)))
        ctx.log('pr_check_done', actions=L.io.action_count - c0)


API_IMAGE_CONTRACT = (
    'Image contract: exactly ONE image is supplied (the file listed below); open it with the Read tool. No '
    'other tool or file is available: do not run commands and do not crop, enlarge or save copies.')


def _api_png(L, img, tag):
    """Save an RGB array next to the perception frames for one semantic question -> path."""
    from PIL import Image
    d = L.ctx.perception.out / 'api'
    d.mkdir(parents=True, exist_ok=True)
    L.api_n = getattr(L, 'api_n', 0) + 1
    path = d / f'{L.api_n:03d}_{tag}.png'
    Image.fromarray(np.asarray(img, np.uint8)).save(path)
    return str(path)


def _api_ask(L, purpose, prompt, path, required):
    try:
        ans = L.ctx.agent.ask(purpose, prompt + '\n' + API_IMAGE_CONTRACT + f'\nImage: {path}', images=[path],
                              schema={'type': 'object', 'required': list(required)})
        L.log('api_answer', purpose=purpose, answer=ans, image=path)
        return ans
    except Exception as exc:
        L.log('api_error', purpose=purpose, error=f'{type(exc).__name__}: {exc}'[:200])
        return None


def _api_stand(L, found):
    from agraph.contract import Observed
    from agraph.perception import SamClient
    from agraph.vendor.perception_geometry import infer_geometry
    rec = L.ctx.perception._last
    if rec is None:
        return
    rgb = np.asarray(rec['rgb'])
    h, w = rgb.shape[:2]
    from PIL import Image
    up = np.asarray(Image.fromarray(rgb).resize((2 * w, 2 * h), Image.BICUBIC))
    path = _api_png(L, up, 'stand')
    prompt = (f'This {2 * w}x{2 * h} image is from a robot head camera looking down at a desk (wooden table top, '
              'white drawer unit at the back left, monitor, keyboard, mouse on a black mouse pad, an alarm clock, a '
              'figurine, two robot arms). Somewhere on the wooden table there is a small FLAT light-grey square tile, '
              'about 4 cm x 4 cm and 1-2 mm thick: the stand the figurine must be put on. It is NOT the mouse pad, '
              'not a key, not part of the drawer, keyboard, robot or figurine base, and not a thin strip or shadow. '
              'It may be partly or fully hidden behind the figurine, the clock or a robot arm. Return JSON '
              '{"visible": true/false, "box": [x0, y0, x1, y1] (pixel box tightly around the tile in this image, or '
              'null), "confidence": 0-1, "where": "few words"}.')
    ans = _api_ask(L, 'stand_box', prompt, path, ['visible', 'box'])
    if ans is None:
        return
    st = found.get('stand')
    pts = None
    if ans.get('visible') and isinstance(ans.get('box'), (list, tuple)) and len(ans['box']) == 4:
        try:
            x0, y0, x1, y1 = [float(v) / 2. for v in ans['box']]
            x0, x1 = sorted((max(0., x0), min(w - 1., x1)))
            y0, y1 = sorted((max(0., y0), min(h - 1., y1)))
            K, T = np.asarray(rec['K'], float), np.asarray(rec['T_world_camera'], float)
            mask = None
            try:
                sam = SamClient(L.p.get('z0_sam3_endpoint') or 'http://127.0.0.1:18891')
                m, sc, _ = sam.segment(rec['png'], rec['rgb_sha256'], [x0 - 2, y0 - 2, x1 + 2, y1 + 2])
                m = np.asarray(m, bool)
                box = np.zeros_like(m)
                box[int(y0) - 3:int(y1) + 4, int(x0) - 3:int(x1) + 4] = True
                m &= box
                if m.sum() >= 15:
                    mask = m
            except Exception as exc:
                L.log('api_stand_sam_error', error=str(exc)[:160])
            if mask is None:
                mask = np.zeros((h, w), bool)
                mask[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = True
            ys, xs = np.nonzero(mask)
            xy = _ray_table(K, T, xs, ys, L.table_z + .0015)
            span = np.quantile(xy, .95, axis=0) - np.quantile(xy, .05, axis=0)
            cen = np.median(xy, axis=0)
            L.log('api_stand_seen', center=np.round(cen, 4).tolist(), span=np.round(span, 4).tolist(),
                  pixels=int(len(xy)), sam=mask is not None)
            far_base = all(float(np.linalg.norm(cen - L.io.base_transform(a)[:2, 3])) > .2 for a in L.io.arms)
            if (float(np.min(span)) >= float(L.p.get('api_stand_min_span_m', .015))
                    and float(np.max(span)) <= float(L.p.get('api_stand_max_span_m', .08)) and far_base):
                pts = np.c_[xy, np.full(len(xy), L.table_z + .001)]
        except Exception as exc:
            L.log('api_stand_error', error=str(exc)[:200])
    if pts is not None:
        cen = np.median(pts[:, :2], axis=0)
        if st is not None and float(np.linalg.norm(np.asarray(st.center[:2], float) - cen)) < float(
                L.p.get('api_stand_agree_m', .025)):
            L.log('api_stand', result='agree', z0=np.round(np.asarray(st.center[:2], float), 4).tolist())
            return
        try:
            geom = infer_geometry(pts, {'z_at_center': L.table_z, 'source': 'table_prior'})
        except ValueError:
            return
        if st is not None:
            L.api_bad_stands = getattr(L, 'api_bad_stands', []) + [np.asarray(st.center[:2], float)]
        found['stand'] = Observed(query='stand (box + SAM3 ray-plane)', label='stand', frame=int(rec['frame']),
                                  rgb_sha256=str(rec.get('rgb_sha256', '')), box_xyxy=[], mask_pixels=int(len(pts)),
                                  sam_score=float(ans.get('confidence') or 0.), cloud=pts, geometry=geom,
                                  attributes=dict(source='api_box'))
        L.log('api_stand', result='replaced', center=np.round(cen, 4).tolist(),
              z0=None if st is None else np.round(np.asarray(st.center[:2], float), 4).tolist())
        return
    if st is not None and not ans.get('visible'):
        ext = np.asarray(st.geometry['extent'], float)[:2]
        if float(np.min(ext)) < float(L.p.get('api_stand_min_short_m', .025)):
            L.api_bad_stands = getattr(L, 'api_bad_stands', []) + [np.asarray(st.center[:2], float)]
            found.pop('stand')
            L.log('api_stand', result='dropped_strip', z0=np.round(np.asarray(st.center[:2], float), 4).tolist(),
                  extent=np.round(ext, 4).tolist())
            return
    L.log('api_stand', result='kept', visible=ans.get('visible'))


def _api_figurine(L, found):
    perc = L.ctx.perception
    g = getattr(perc, 'local_grounder', None)
    perc.local_grounder = None
    try:
        rows = perc.ground_all(ROLE_QUERY['figurine'], 'api_fig')
    except Exception as exc:
        L.log('api_error', purpose='api_fig', error=f'{type(exc).__name__}: {exc}'[:200])
        return
    finally:
        perc.local_grounder = g
    rows = [r for r in rows if role_of(r.label) in ('figurine', None) and float(r.top_z) - L.table_z > .03]
    fg = found.get('figurine')
    L.log('api_fig', n=len(rows), rows=[summary(r) for r in rows[:4]], z0=None if fg is None else summary(fg))
    if not rows:
        return
    r = rows[0]
    if fg is not None and float(np.linalg.norm(np.asarray(r.center[:2], float) - np.asarray(fg.center[:2], float))) < float(
            L.p.get('api_fig_agree_m', .04)):
        L.log('api_fig_result', result='agree')
        return
    found['figurine'] = r
    L.log('api_fig_result', result='replaced', kind=L.figurine_kind(r))


def _api_held(L, arm, plan, stage):
    from PIL import Image
    perc = L.ctx.perception
    try:
        wr = perc._new_frame(f'api_{stage}_wrist', wrist=arm)
        hd = perc._new_frame(f'api_{stage}_head')
    except Exception as exc:
        L.log('api_held_error', stage=stage, error=str(exc)[:160])
        return None
    wimg = np.asarray(wr['rgb'])
    himg = np.asarray(hd['rgb'])
    hh, ww = himg.shape[:2]
    from agraph.vendor.perception_geometry import project
    tcp = np.asarray(L.io.tcp(arm), float)[:3, 3]
    try:
        u, v = [int(x) for x in project(tcp[None], np.asarray(hd['K'], float), np.asarray(hd['T_world_camera'], float))[0][:2]]
    except Exception:
        u, v = ww // 2, hh // 2
    r = int(L.p.get('api_head_crop_px', 110))
    u, v = int(np.clip(u, r, ww - r)), int(np.clip(v, r, hh - r))
    crop = Image.fromarray(himg[v - r:v + r, u - r:u + r]).resize((wimg.shape[0], wimg.shape[0]), Image.BICUBIC)
    canvas = np.zeros((wimg.shape[0], wimg.shape[1] + wimg.shape[0], 3), np.uint8)
    canvas[:, :wimg.shape[1]] = wimg
    canvas[:, wimg.shape[1]:] = np.asarray(crop)
    path = _api_png(L, canvas, f'held_{stage}')
    prompt = ('A robot gripper has just closed on a toy figurine (a potted cactus toy, a Hulk, Iron Man or Monkey '
              'King figure) and tried to lift it a few cm off a wooden table. LEFT half: the camera on that gripper '
              '(its two black fingers are at the bottom-left and bottom-right corners; a held object sits between '
              'them, close to the camera). RIGHT half: zoomed view from the head camera above, centred on the '
              'gripper. Decide whether the figurine is actually held between the fingers and lifted with the hand '
              '(its base clear of the table, moving with the gripper), or whether the grasp missed / slipped (the '
              'figurine still stands on the table, fingers closed on nothing or only grazing it, or it fell over). '
              'Return JSON {"held": true/false, "fallen": true/false, "confidence": 0-1, "why": "few words"}.')
    ans = _api_ask(L, 'figurine_held', prompt, path, ['held'])
    if ans is None:
        return None
    try:
        conf = float(ans.get('confidence', 1.))
    except (TypeError, ValueError):
        conf = 1.
    held = bool(ans.get('held'))
    L.log('api_held', stage=stage, held=held, confidence=conf, why=str(ans.get('why'))[:120])
    if held and conf < float(L.p.get('api_held_min_conf', .6)):
        return None
    return held


def _wrist_find_stand(L, ctx):
    from agraph.contract import Observed
    from agraph.vendor.perception_geometry import infer_geometry
    perc = L.ctx.perception
    g = getattr(perc, 'local_grounder', None)
    if g is None or L.remaining() < int(L.p.get('wstand_min_remaining', 400)):
        return None
    last = getattr(perc, '_last', None)
    head = None if last is None else np.asarray(last['T_world_camera'], float)[:2, 3]
    targets = []
    for role in L.p.get('wstand_occluders', ['drawer', 'figurine', 'alarm']):
        o = L.scene.get(role)
        if o is None:
            continue
        c = np.asarray(o.center[:2], float)
        away = unit(np.r_[c - head, 0.])[:2] if head is not None else np.array([0., 1.])
        reach = .5 * float(max(o.geometry['extent'][:2])) + float(L.p.get('wstand_behind_m', .05))
        targets.append((role, c + away * reach))
    boxes = []
    for k, v in L.scene.items():
        if k in ('stand',):
            continue
        cc, ext = np.asarray(v.geometry['center'], float)[:2], np.asarray(v.geometry['extent'], float)
        boxes.append((cc - .5 * max(ext[:2]) - .005, cc + .5 * max(ext[:2]) + .005))
    c0 = L.io.action_count
    found = None
    try:
        for role, t in targets[:int(L.p.get('wstand_max_looks', 3))]:
            arm = min(L.io.arms, key=lambda a: float(np.linalg.norm(L.io.base_transform(a)[:2, 3] - t)))
            try:
                lp = _look_pose(L, arm, np.r_[t, L.table_z], L.table_z + .02)
            except Exception as exc:
                ctx.log('wstand_look', role=role, result='error', error=str(exc)[:160])
                continue
            if lp is None:
                ctx.log('wstand_look', role=role, result='no_pose', target=np.round(t, 4).tolist())
                continue
            T, info, q = lp
            L.joint_move(arm, q, 1, max_actions=int(L.p.get('wlook_move_max_actions', 60)))
            try:
                rec = perc._new_frame('wstand', wrist=arm)
                K, Tc = np.asarray(rec['K'], float), np.asarray(rec['T_world_camera'], float)
                dets = g.client.detect(rec['png'], [(p_, 'full', None) for p_ in WRIST_STAND_PHRASES])
            except Exception as exc:
                ctx.log('wstand_look', role=role, result='frame_error', error=str(exc)[:160])
                continue
            cands = []
            for d in dets:
                if float(d['score']) < float(L.p.get('wstand_min_score', .3)):
                    continue
                ys, xs = np.nonzero(d['mask'])
                if len(ys) < 50:
                    continue
                xy = _ray_table(K, Tc, xs, ys, L.table_z + .0015)
                span = np.quantile(xy, .95, axis=0) - np.quantile(xy, .05, axis=0)
                cen = np.median(xy, axis=0)
                if not (.02 <= float(np.max(span)) <= float(L.p.get('wstand_max_span_m', .055))):
                    continue
                if float(np.min(span)) < float(L.p.get('wstand_min_square', .6)) * float(np.max(span)):
                    continue
                if any(np.all(cen > lo) and np.all(cen < hi) for lo, hi in boxes):
                    continue
                if any(float(np.linalg.norm(cen - L.io.base_transform(a)[:2, 3])) < .2 for a in L.io.arms):
                    continue
                if L.stand_far(cen):
                    continue
                cands.append((float(d['score']), cen, xy, span, d['phrase']))
            ctx.log('wstand_look', role=role, arm=arm, result='seen', pose=info, frame=rec['frame'],
                    target=np.round(t, 4).tolist(), n_dets=len(dets),
                    cands=[[round(c_[0], 3), np.round(c_[1], 4).tolist(), np.round(c_[3], 3).tolist(), c_[4]]
                           for c_ in cands])
            if cands:
                sc, cen, xy, span, ph = max(cands, key=lambda c_: c_[0])
                pts = np.c_[xy, np.full(len(xy), L.table_z + .001)]
                try:
                    geom = infer_geometry(pts, {'z_at_center': L.table_z, 'source': 'table_prior'})
                except ValueError:
                    continue
                found = Observed(query='stand (wrist SAM3 ray-plane)', label='stand', frame=int(rec['frame']),
                                 rgb_sha256=str(rec.get('rgb_sha256', '')), box_xyxy=[], mask_pixels=int(len(xy)),
                                 sam_score=sc, cloud=pts, geometry=geom, attributes=dict(source='wrist_rayplane'))
                break
    finally:
        L.home()
        ctx.log('wstand_done', found=found is not None, actions=L.io.action_count - c0,
                center=None if found is None else np.round(np.asarray(found.center[:2], float), 4).tolist())
    return found


def _find_stand(L, ctx):
    fig = L.scene.pop('figurine', None)
    try:
        try:
            st = L.ground('stand', stage='lift_look_stand')
        except EvidenceUnavailable:
            st = None
        if st is None and L.p.get('stand_patch_fallback', True):
            st = find_stand_patch(L)
    finally:
        if fig is not None:
            L.scene['figurine'] = fig
    return st


def plan_place_held(L, arm, plan, place_xy, support_z, drop):
    """Place poses for the figure already held with ``plan``'s grasp: same hand orientation turned about world z."""
    R0 = plan['grasp'][:3, :3]
    zp = support_z + plan['offset'] + drop
    zt = max(float(L.io.tcp(arm)[2, 3]), zp + .07)
    for yaw in L.p.get('place_yaws_deg', {}).get('figurine', [0, 30, -30, 60, -60, 90, -90, 135, -135, 180]):
        y = np.radians(float(yaw))
        Rz = np.array([[np.cos(y), -np.sin(y), 0.], [np.sin(y), np.cos(y), 0.], [0., 0., 1.]])
        Rp = Rz @ R0
        above = pose(Rp, [place_xy[0], place_xy[1], zt])
        place = pose(Rp, [place_xy[0], place_xy[1], zp])
        if L.solve(arm, above) is not None and L.solve(arm, place) is not None:
            rel = Rz[:2, :2] @ (np.asarray(plan['foot_xy'], float) - plan['grasp'][:2, 3])
            cur = pose(R0, L.io.tcp(arm)[:3, 3])
            return dict(plan, travel=cur, via=None, above=above, place=place, R=Rp, yaw=yaw, foot_rel=rel,
                        goal_xy=np.asarray(place_xy[:2], float),
                        clear_z=support_z + plan['h'] + float(L.p.get('retreat_clear_m', .06)))
    return None


def _figurine_lift_look(L, ctx, obs):
    arm = 'left'
    fxy = L.base_xy(obs)
    plan = L.plan_pick_place(arm, obs, 'figurine', fxy, L.table_z, float(L.p.get('figurine_drop_m', .005)))
    if plan is None:
        return None
    plan['role'] = 'figurine'
    plan['goal_xy'] = fxy
    held, _ = L.pick(plan)
    if not held:
        L.home()
        return 'lost'
    lift = L.io.tcp(arm).copy()
    aside = None
    for d in L.p.get('lift_look_dirs', [[-1, 0], [0, -1], [1, 0]]):
        T = lift.copy()
        T[:2, 3] += np.asarray(d, float) * float(L.p.get('lift_look_shift_m', .14))
        T[2, 3] += float(L.p.get('lift_look_up_m', .06))
        if L.solve(arm, T) is not None:
            aside = T
            break
    if aside is not None:
        L.dq_max = float(dict(L.p.get('carry_dq', {})).get('figurine', .10))
        try:
            L.path({arm: [aside]}, {arm: 0}, abort_stuck=float(L.p.get('stuck_abort_m', .04)))
        except IKFailure:
            pass
        finally:
            L.dq_max = .10
    if not L.holding(arm):
        L.dropped(arm, plan, 'lift_look', L.io.action_count)
        L.home()
        return 'lost'
    st = _find_stand(L, ctx)
    ctx.log('lean_lift_look', aside=None if aside is None else aside[:3, 3].round(4).tolist(),
            stand=None if st is None else summary(st))
    if st is not None:
        L.scene['stand'] = st
        spec = _place_spec(L, 'figurine', obs)
        hp = plan_place_held(L, arm, plan, np.asarray(spec[1][:2], float) + L.fig_bias(), spec[2], spec[3]) if spec else None
        if hp is not None:
            placed, _ = L.place(hp)
            L.home()
            return 'placed' if placed else 'lost'
    placed, _ = L.place(plan)
    L.home()
    return 'put_back' if placed else 'lost'


def _mouse_bg_start(L, ctx):
    if 'mouse' not in L.enabled or L.done.get('mouse') or getattr(L, 'bg', None) is not None:
        return
    obs = L.scene.get('mouse')
    if obs is None or 'mousepad' not in L.scene:
        ctx.log('lean_bg_mouse_skip', why='not_surveyed')
        return
    spec = _place_spec(L, 'mouse', obs)
    if spec is None or spec[0] == 'left':
        ctx.log('lean_bg_mouse_skip', why='arm', arm=None if spec is None else spec[0])
        return
    arm, place_xy, support_z, drop = spec
    L.facts_h.setdefault('mouse', max(float(obs.top_z) - L.table_z, .01))
    try:
        plan = L.plan_pick_place(arm, obs, 'mouse', np.asarray(place_xy[:2], float), support_z, drop)
    except Exception as exc:
        ctx.log('lean_bg_mouse_skip', why='plan_error', error=str(exc)[:160])
        return
    if plan is None:
        ctx.log('lean_bg_mouse_skip', why='no_plan')
        return
    plan['goal_xy'] = np.asarray(place_xy[:2], float)
    L.bg_plan = plan
    L.bg_start(plan)
    ctx.log('lean_bg_mouse_start', arm=arm)


def make_item_node(L, role):
    def run(ctx):
        if role not in L.enabled:
            return NodeResult(PASS, 'skipped_by_params')
        if L.done.get(role):
            return NodeResult(PASS, 'already_attempted')
        L.done[role] = True
        c_start = L.io.action_count
        if role == 'alarm' and _figurine_in_alarm_sweep(L):
            ctx.log('lean_figurine_before_alarm')
            L.alarm_pending = True
            try:
                L.fig_node.run(ctx)
            finally:
                L.alarm_pending = False
        fixture = dict(mouse='mousepad', figurine='stand', alarm='drawer')[role]
        for need in (role, fixture):
            if need not in L.scene:
                try:
                    seen = L.ground(need)
                except EvidenceUnavailable as exc:
                    ctx.log('lean_reground_unavailable', role=need, error=str(exc)[:200])
                    seen = None
                if seen is None and need == 'stand' and L.p.get('wrist_stand_search', False):
                    seen = _wrist_find_stand(L, ctx)
                if seen is None and need == 'stand' and L.p.get('stand_patch_fallback', True):
                    seen = find_stand_patch(L)
                if seen is None and need == 'mouse' and L.p.get('mouse_clear_view', True):
                    used = L.up('right', float(L.p.get('clear_view_up_m', .15)), 1)
                    try:
                        seen = L.ground('mouse')
                    except EvidenceUnavailable:
                        seen = None
                    ctx.log('lean_mouse_clear_view', actions=used, found=seen is not None)
                    L.home()
                if seen is not None:
                    L.scene[need] = seen
                    ctx.log('lean_reground', role=need, **summary(seen))
        obs = L.scene.get(role)
        if (role == 'alarm' and obs is not None and L.p.get('alarm_clear_view', True)
                and max(obs.geometry['extent'][:2]) < float(L.p.get('alarm_small_m', .06))):
            used = L.up('left', float(L.p.get('clear_view_up_m', .15)), 1)
            try:
                fresh = L.ground('alarm', near=obs.center)
            except EvidenceUnavailable:
                fresh = None
            ctx.log('lean_alarm_clear_view', actions=used, before=summary(obs),
                    after=summary(fresh) if fresh is not None else None)
            jump = L.p.get('alarm_clear_view_max_jump_m')
            if fresh is not None and jump is not None and (
                    float(np.linalg.norm(np.asarray(fresh.center[:2], float) - np.asarray(obs.center[:2], float)))
                    > float(jump) or float(fresh.geometry['extent'][2]) > float(L.p.get('alarm_max_h_m', .12))):
                ctx.log('lean_alarm_clear_view_reject', jump=round(float(np.linalg.norm(
                    np.asarray(fresh.center[:2], float) - np.asarray(obs.center[:2], float))), 4),
                    h=round(float(fresh.geometry['extent'][2]), 4))
                fresh = None
            if fresh is not None:
                obs = L.scene['alarm'] = fresh
            L.home()
        if role == 'alarm' and L.p.get('mouse_bg', False):
            _mouse_bg_start(L, ctx)
        if role == 'mouse' and getattr(L, 'bg_plan', None) is not None:
            L.bg_plan = None
            used = L.bg_drain()
            st = getattr(L, 'bg_state', None)
            seen = None
            if st == 'done':
                try:
                    seen = L.ground('mouse', near=obs.center if obs is not None else None)
                except EvidenceUnavailable:
                    seen = None
            ctx.log('lean_bg_mouse', state=st, drain=used, seen=seen is not None)
            if seen is not None:
                spec_m = _place_spec(L, 'mouse', seen)
                if spec_m is not None:
                    ok, det = _check(L, 'mouse', seen, spec_m)
                    ctx.log('lean_check', role='mouse', attempt=-1, ok=ok, **det)
                    if ok:
                        L.scene['mouse'] = seen
                        return NodeResult(PASS, None, dict(role=role, history=['bg_placed'], details=det),
                                          L.io.action_count - c_start)
                obs = L.scene['mouse'] = seen
            else:
                try:
                    fresh = L.ground('mouse', near=obs.center if obs is not None else None)
                except EvidenceUnavailable:
                    fresh = None
                if fresh is not None:
                    obs = L.scene['mouse'] = fresh
        pre_placed = False
        if (role == 'figurine' and obs is not None and 'stand' not in L.scene and L.p.get('lift_look', True)
                and L.remaining() > int(L.p.get('lift_look_min_actions', 260))):
            res = _figurine_lift_look(L, ctx, obs)
            ctx.log('lean_lift_look_result', result=res)
            pre_placed = res == 'placed'
            if res == 'lost':
                try:
                    fresh = L.ground('figurine', near=obs.center)
                except EvidenceUnavailable:
                    fresh = None
                if fresh is not None:
                    obs = L.scene['figurine'] = fresh
        spec = None
        if obs is not None:
            spec = _place_spec(L, role, obs)
        if obs is None or spec is None:
            ctx.log('lean_item_skip', role=role, has_obs=obs is not None)
            return NodeResult(UNKNOWN, 'not_surveyed', dict(role=role))
        arm, place_xy, support_z, drop = spec
        L.facts_h.setdefault(role, max(float(obs.top_z) - L.table_z, .01))
        attempts = int(L.p.get('attempts', {}).get(role, 3))
        reserve = int(L.p.get('reserve_actions', {}).get(role, 200))
        hist = []
        corr = np.zeros(2)
        for k in range(attempts):
            kb_res = int(L.p.get('keyboard_pending_reserve', 220)) \
                if ('keyboard' in L.enabled and not L.done.get('keyboard') and k > 0) else 0
            al_res = int(L.p.get('alarm_pending_reserve', 380)) \
                if (role == 'figurine' and getattr(L, 'alarm_pending', False) and k > 0) else 0
            pend = dict(L.p.get('fig_pending_reserve') or {})
            if role == 'figurine' and pend and k > 0:
                al_res = max(al_res, sum(int(v) for r2, v in pend.items()
                                         if r2 != 'keyboard' and r2 in L.enabled and not L.done.get(r2)))
            if L.remaining() < reserve + kb_res + al_res:
                hist.append('budget_reserve')
                break
            if pre_placed:
                pre_placed = False
                hist.append('lift_look_placed')
            else:
                plan = L.plan_pick_place(arm, obs, role, np.asarray(place_xy[:2], float) + corr + (L.fig_bias() if role == 'figurine' else 0.), support_z, drop)
                near_base = float(np.linalg.norm(np.asarray(obs.center[:2]) - L.io.base_transform(arm)[:2, 3])) \
                    < float(L.p.get('alarm_stage_min_r', .33))
                if (role == 'alarm' and hist.count('relay') < int(L.p.get('alarm_max_relays', 2))
                        and L.p.get('alarm_relay', True)
                        and (plan is None or plan['closing'] != 0 or (near_base and 'relay' not in hist))
                        and not (L.f21('alarm_direct_width') and plan is not None and k == 0
                                 and (ctx.log('f21_alarm_direct', closing=plan['closing'], tilt=plan['tilt']) or True))
                        and L.remaining() > reserve + int(L.p.get('alarm_relay_actions', 110))):
                    hist.append('relay')
                    L.relay_acted = False
                    moved = _alarm_relay(L, ctx, obs, spec)
                    if moved is not None:
                        obs = moved
                        if (_clock_lying_table(L, obs) and hist.count('right') < int(L.p.get('alarm_max_rights', 1))
                                and L.p.get('alarm_right', True)
                                and L.remaining() > reserve + int(L.p.get('alarm_right_actions', 120))):
                            hist.append('right')
                            fresh = _alarm_right(L, ctx, obs, False)
                            obs = fresh if fresh is not None else obs
                        for t in range(int(L.p.get('relay_replan_tries', 2))):
                            plan = L.plan_pick_place(arm, obs, role, np.asarray(place_xy[:2], float), support_z, drop)
                            if plan is not None:
                                break
                            hist.append('relay_reobserve')
                            try:
                                fresh = L.ground('alarm', near=obs.center)
                            except EvidenceUnavailable:
                                fresh = None
                            if fresh is None:
                                break
                            obs = fresh
                        if plan is None and hist.count('relay') < int(L.p.get('alarm_max_relays', 2)):
                            hist.append('relay_again')
                            continue
                        if (plan is not None and plan['closing'] != 0 and L.p.get('relay_width_again', True)
                                and hist.count('relay') < int(L.p.get('alarm_max_relays', 2))
                                and L.remaining() > reserve + int(L.p.get('alarm_relay_actions', 110))):
                            hist.append('relay_width_again')
                            continue
                    elif L.relay_acted:
                        hist.append('relay_lost')
                        try:
                            fresh = L.ground('alarm', near=obs.center)
                        except EvidenceUnavailable:
                            fresh = None
                        if fresh is None or hist.count('relay') >= int(L.p.get('alarm_max_relays', 2)):
                            break
                        obs = fresh
                        continue
                if plan is None and role == 'figurine' and L.wide_figure(obs) and not getattr(L, 'no_top_grasp', False):
                    L.no_top_grasp = True
                    hist.append('top_grasp_no_plan')
                    plan = L.plan_pick_place(arm, obs, role, np.asarray(place_xy[:2], float) + corr + (L.fig_bias() if role == 'figurine' else 0.), support_z, drop)
                if (plan is None and role == 'figurine' and L.p.get('fig_rim_grasp', False)
                        and not getattr(L, 'no_rim_grasp', False)):
                    L.no_rim_grasp = True
                    hist.append('rim_no_plan')
                    plan = L.plan_pick_place(arm, obs, role, np.asarray(place_xy[:2], float) + corr + (L.fig_bias() if role == 'figurine' else 0.), support_z, drop)
                if plan is None and role == 'figurine' and L.p.get('fig_other_arm', True):
                    for alt in [a for a in L.io.arms if a != arm]:
                        plan = L.plan_pick_place(alt, obs, role, np.asarray(place_xy[:2], float) + corr + (L.fig_bias() if role == 'figurine' else 0.), support_z, drop)
                        if plan is not None:
                            hist.append('arm_' + alt)
                            arm = alt
                            break
                blocked = role == 'figurine' and getattr(L, 'fig_blocked', False)
                if blocked:
                    L.fig_blocked = False
                if ((plan is None or blocked) and role == 'figurine' and L.p.get('fig_relay', True) and 'fig_relay' not in hist
                        and L.remaining() > reserve + int(L.p.get('fig_relay_actions', 180))):
                    if plan is not None:
                        hist.append('fig_relay_blocked')
                    hist.append('fig_relay')
                    fresh, arm_b = _fig_relay(L, ctx, obs, place_xy, support_z, drop)
                    if fresh is not None:
                        obs = L.scene['figurine'] = fresh
                        arm = arm_b
                        ctx.log('lean_fig_relay_seen', **summary(fresh))
                        continue
                if plan is None:
                    hist.append('no_ik_plan')
                    break
                plan['goal_xy'] = np.asarray(place_xy[:2], float) + (L.fig_bias() if role == 'figurine' else 0.)
                held, _ = L.pick(plan)
                if not held:
                    hist.append('empty_grasp')
                    L.home()
                else:
                    placed, _ = L.place(plan)
                    hist.append('placed' if placed else 'place_ik_dropped')
                    L.home()
            try:
                seen = L.ground(role, near=obs.center)
            except EvidenceUnavailable as exc:
                hist.append('check_unavailable')
                ctx.log('lean_check_unavailable', role=role, error=str(exc)[:200])
                break
            if seen is None and role == 'mouse' and L.p.get('mouse_clear_view', True):
                used = L.up('right', float(L.p.get('clear_view_up_m', .15)), 1)
                try:
                    seen = L.ground(role, near=obs.center)
                except EvidenceUnavailable:
                    seen = None
                ctx.log('lean_mouse_clear_view', actions=used, found=seen is not None, stage='check')
                L.home()
            if seen is None:
                hist.append('not_seen')
                break
            ok, det = _check(L, role, seen, spec)
            ctx.log('lean_check', role=role, attempt=k, ok=ok, **det)
            if ok:
                L.scene[role] = seen
                if role == 'figurine':
                    L.fig_placed = seen
                return NodeResult(PASS, None, dict(role=role, history=hist, details=det),
                                  L.io.action_count - c_start)
            if role == 'alarm' and not det.get('upright', True) and (det.get('on_top') or det.get('lying_table')):
                if (hist.count('right') < int(L.p.get('alarm_max_rights', 1)) and L.p.get('alarm_right', True)
                        and L.remaining() > reserve + int(L.p.get('alarm_right_actions', 120))):
                    hist.append('right')
                    fresh = _alarm_right(L, ctx, seen, bool(det.get('on_top')))
                    if fresh is not None:
                        obs = fresh
                        continue
                hist.append('lying_stop')
                break
            if (role == 'figurine' and det.get('upright', True) and L.p.get('nudge_in_node', True)
                    and float(L.p.get('fig_nudge_trigger_m', float(L.p.get('figurine_xy_tol_m', .02)) * .6)) < float(det.get('dist', 0.))
                    <= _nudge_cap(L, 'node')):
                hist.append('nudge')
                L.nudge_floor = (int(L.p.get('keyboard_pending_reserve', 220))
                                 if ('keyboard' in L.enabled and not L.done.get('keyboard')) else 0) \
                    + (int(L.p.get('alarm_pending_reserve', 380)) if getattr(L, 'alarm_pending', False) else 0)
                L.nudge_floor += sum(int(v) for r2, v in dict(L.p.get('fig_pending_reserve') or {}).items()
                                     if r2 != 'keyboard' and r2 in L.enabled and not L.done.get(r2))
                try:
                    seen, ok, det = _nudge_loop(L, ctx, seen, spec, 'node')
                finally:
                    L.nudge_floor = 0
                if ok:
                    L.scene[role] = seen
                    L.fig_placed = seen
                    return NodeResult(PASS, None, dict(role=role, history=hist, details=det),
                                      L.io.action_count - c_start)
            if role == 'figurine' and not det.get('upright', True):
                hist.append('toppled_stop')
                break
            if role == 'figurine' and det.get('dist', 1.) < float(L.p.get('fig_correct_max_m', .06)):
                err = L.fig_xy(seen) - np.asarray(spec[1][:2], float)
                corr = corr - float(L.p.get('fig_correct_gain', .8)) * err
                n = float(np.linalg.norm(corr))
                if n > .04:
                    corr = corr * .04 / n
                ctx.log('lean_fig_correct', err=np.round(err, 4).tolist(), corr=np.round(corr, 4).tolist())
            obs = seen
        return NodeResult(FAIL, hist[-1] if hist else 'no_attempt', dict(role=role, history=hist),
                          L.io.action_count - c_start)
    return Node(name=role, run=run, postcondition=f'{role} at its goal per head-camera check')


def _push_frame(direction, tilt, sign=1):
    d = unit([direction[0], direction[1], 0.])
    closing = sign * unit(np.cross(Z, d))
    t = np.radians(tilt)
    a = unit(-np.cos(t) * Z + np.sin(t) * d)
    return frame(a, closing)


def _stroke(L, chosen, step, grip=0):
    """Lockstep stroke Ts -> Te for every chosen arm in pieces of ``step``; stops when an arm lags its piece by
    more than push_stall_m (blocked contact) instead of servoing a blocked arm for many actions."""
    rows = {}
    for a, v in chosen.items():
        s, e = v[1][:3, 3], v[2][:3, 3]
        n = max(1, int(np.ceil(np.linalg.norm(e - s) / step)))
        rows[a] = [pose(v[1][:3, :3], s + (e - s) * k / n) for k in range(1, n + 1)]
    n = max(len(r) for r in rows.values())
    lag_max, stalled, done = {a: 0. for a in rows}, False, 0
    stall = float(L.p.get('push_stall_m', .03))
    for k in range(n):
        tg = {a: r[min(k, len(r) - 1)] for a, r in rows.items()}
        L.lockstep(tg, {a: grip for a in rows}, max_actions=int(L.p.get('push_piece_actions', 6)),
                   tol=(.008, .08))
        done = k + 1
        for a, T in tg.items():
            lag = float(np.linalg.norm(L.io.tcp(a)[:3, 3] - T[:3, 3]))
            lag_max[a] = max(lag_max[a], lag)
            if lag > stall:
                stalled = True
        if stalled:
            break
    return dict(pieces=n, done=done, stalled=stalled, lag_max={a: round(v, 4) for a, v in lag_max.items()},
                tcp_end={a: L.io.tcp(a)[:3, 3].round(4).tolist() for a in rows})


def _push(L, contacts, direction, grip=0):
    """contacts: {arm: (start_xy, end_xy)}. Closed grippers, straight Cartesian stroke along ``direction``."""
    tilts = L.p.get('push_tilts', [0, 25, 45, 60])
    chosen = {}
    for arm, (s, e) in contacts.items():
        for tilt in tilts:
            for sign in (1, -1):
                R = _push_frame(direction, tilt, sign)
                T = pose(R, [s[0], s[1], L.table_z + .03])
                low = L.hand_low(arm, T)
                zc = T[2, 3] + (L.table_z + float(L.p.get('push_clearance_m', .006))) - low
                Ts = pose(R, [s[0], s[1], zc])
                Te = pose(R, [e[0], e[1], zc])
                Ta = pose(R, [s[0], s[1], zc + .10])
                if all(L.solve(arm, X) is not None for X in (Ta, Ts, Te)):
                    chosen[arm] = (Ta, Ts, Te, tilt, sign)
                    break
            if arm in chosen:
                break
        if arm not in chosen:
            L.log('lean_push_noik', arm=arm, start=np.round(s, 3).tolist(), end=np.round(e, 3).tolist())
            return False
    L.log('lean_push', grip=grip, arms={a: dict(start=v[1][:3, 3].round(4).tolist(), end=v[2][:3, 3].round(4).tolist(),
                                     tilt=v[3], sign=v[4]) for a, v in chosen.items()})
    grips = {a: grip for a in chosen}
    c0 = L.io.action_count
    try:
        L.path({a: [v[0]] for a, v in chosen.items()}, grips)
        L.path({a: [v[1]] for a, v in chosen.items()}, grips, step=.03)
        rep = _stroke(L, chosen, float(L.p.get('push_step_m', .015)), grip)
        L.log('lean_stroke', actions=L.io.action_count - c0, **rep)
        L.kb_last_stroke = rep
    except IKFailure as exc:
        L.log('lean_push_ik', diag=str(exc)[:300])
    for a in chosen:
        L.up(a, .08, grip)
    L.home()
    return True


def _push_multi(L, contacts, grip=0):
    tilts = L.p.get('kb_twist_tilts', L.p.get('push_tilts', [0, 25, 45, 60]))
    chosen = {}
    for arm, (s, e, direction) in contacts.items():
        for tilt in tilts:
            for sign in (1, -1):
                R = _push_frame(direction, tilt, sign)
                T = pose(R, [s[0], s[1], L.table_z + .03])
                zc = T[2, 3] + (L.table_z + float(L.p.get('push_clearance_m', .006))) - L.hand_low(arm, T)
                Ts = pose(R, [s[0], s[1], zc])
                Te = pose(R, [e[0], e[1], zc])
                Ta = pose(R, [s[0], s[1], zc + .10])
                if all(L.solve(arm, X) is not None for X in (Ta, Ts, Te)):
                    chosen[arm] = (Ta, Ts, Te, tilt, sign)
                    break
            if arm in chosen:
                break
        if arm not in chosen:
            L.log('lean_twist_noik', arm=arm, start=np.round(s, 3).tolist(), end=np.round(e, 3).tolist())
            return False
    L.log('lean_twist', grip=grip, arms={a: dict(start=v[1][:3, 3].round(4).tolist(), end=v[2][:3, 3].round(4).tolist(),
                                       tilt=v[3], sign=v[4]) for a, v in chosen.items()})
    grips = {a: grip for a in chosen}
    c0 = L.io.action_count
    try:
        L.path({a: [v[0]] for a, v in chosen.items()}, grips)
        L.path({a: [v[1]] for a, v in chosen.items()}, grips, step=.03)
        rep = _stroke(L, chosen, float(L.p.get('kb_twist_step_m', L.p.get('push_step_m', .015))), grip)
        L.log('lean_twist_stroke', actions=L.io.action_count - c0, **rep)
    except IKFailure as exc:
        L.log('lean_twist_ik', diag=str(exc)[:300])
    for a in chosen:
        L.up(a, .08, grip)
    L.home()
    return True


def _kb_native_margin(c, u, length, width):
    n = np.array([-u[1], u[0]])
    m = np.inf
    for x in (0., .2):
        for y in (-.03, .03):
            q = np.array([x, y]) - c
            m = min(m, .5 * length - abs(float(q @ u)), .5 * width - abs(float(q @ n)))
    return float(m)


def _kb_twist(L, kb, theta):
    c, u, _, _, _, length, width = _kb_geom(kb)
    n = np.array([-u[1], u[0]])
    e = 1. if theta < 0 else -1.
    inset = float(L.p.get('kb_twist_inset_m', .03))
    standoff = float(L.p.get('push_standoff_m', .04))
    r = .5 * length - inset
    d = r * np.tan(abs(theta)) * float(L.p.get('kb_twist_gain', .9))
    d = min(d, float(L.p.get('kb_twist_cap_m', .07)))
    face = float(L.p.get('kb_twist_face_m', .01))
    x_l = c[0] + e * r * u[0]
    s_l = (x_l - c[0] + .5 * width * n[0]) / u[0]
    y_l = c[1] + s_l * u[1] - .5 * width * n[1]
    x_d = c[0] - e * r * u[0]
    s_d = (x_d - c[0] - .5 * width * n[0]) / u[0]
    y_d = c[1] + s_d * u[1] + .5 * width * n[1]
    a_l, a_d = _arm_near(L, x_l), _arm_near(L, x_d)
    L.log('lean_kb_twist_plan', yaw_deg=round(float(np.degrees(theta)), 1), d=round(d, 4), lag=[round(x_l, 3), round(y_l, 3)],
          lead=[round(x_d, 3), round(y_d, 3)], arms=[a_l, a_d])
    if d < .005:
        return False
    st = L.scene.get('stand')
    if st is not None and L.done.get('figurine'):
        try:
            sxy = np.asarray(st.center, float)[:2]
            if float(np.linalg.norm(np.array([x_d, y_d]) - sxy)) < float(L.p.get('kb_twist_stand_clear_m', .10)):
                L.log('lean_kb_twist_stand_block', stand=sxy.round(3).tolist())
                return False
        except Exception:
            pass
    if a_l == a_d:
        a_d = next(a for a in L.io.arms if a != a_l)
    return _push_multi(L, {a_l: ((x_l, y_l - standoff), (x_l, y_l + d - face), (0., 1.)),
                           a_d: ((x_d, y_d + standoff), (x_d, y_d - d + face), (0., -1.))}, grip=0)


def _kb_push_y2(L, kb, trav, standoff, grip):
    c, u, theta, half_x, half_y, length, width = _kb_geom(kb)
    a = min(float(L.p.get('kb_y2_half_m', .09)), half_x - float(L.p.get('kb_y2_inset_m', .03)))
    n_ = np.array([-u[1], u[0]])
    con = []
    for xi in (c[0] - a, c[0] + a):
        s_ = (xi - c[0] + .5 * width * n_[0]) / u[0]
        ye = c[1] + s_ * u[1] - .5 * width * n_[1]
        con.append(((xi, ye - standoff), (xi, ye + trav)))
    if not {'left', 'right'} <= set(L.io.arms):
        return False
    ok = False
    if a > .03 and abs(float(u[0])) > .5:
        ok = _push(L, {'left': con[0], 'right': con[1]}, (0., 1.), grip=grip)
    L.log('lean_kb_push_y2', ok=bool(ok), half=round(float(a), 3), trav=round(float(trav), 4))
    return ok


def _kb_drag(L, kb, vec):
    vec = np.asarray(vec, float)
    n = float(np.linalg.norm(vec))
    if n < .002:
        return False
    d = vec / n
    c = np.asarray(kb.geometry['center'], float)[:2]
    top = float(kb.geometry['top_z'])
    press = float(L.p.get('kb_drag_press_m', .005))
    u = np.asarray(kb.geometry['long_axis'], float)[:2]
    u = unit(np.r_[u, 0.])[:2]
    nrm = np.array([-u[1], u[0]])
    nrm = nrm if nrm[1] < 0 else -nrm
    w = float(kb.geometry.get('width', .14)) if hasattr(kb.geometry, 'get') else .14
    side = float(L.p.get('kb_drag_side_m', .06))
    near = nrm * max(.5 * w - float(L.p.get('kb_drag_edge_inset_m', .025)), 0.)
    offs = [np.zeros(2), side * u, -side * u, near, near + side * u, near - side * u]
    gain = float(L.p.get('kb_drag_gain', 1.3))
    if abs(float(vec[0])) < 1e-6 and float(vec[1]) > 0:
        gain = float(L.p.get('kb_drag_gain_fwd', .75))
    vec = vec * gain
    cap = float(L.p.get('kb_drag_cap_m', .08))
    if float(np.linalg.norm(vec)) > cap:
        vec = vec * cap / float(np.linalg.norm(vec))
    arms = sorted(L.io.arms, key=lambda a: abs(float(L.io.base_transform(a)[0, 3]) - c[0]))
    chosen = None
    for arm in arms:
        for off in offs:
            p0 = c + off - d * float(L.p.get('kb_drag_back_m', .01))
            for tilt in L.p.get('kb_drag_tilts', [0, 25, 45, 60]):
                for sign in (1, -1):
                    R = _push_frame(d, tilt, sign)
                    T = pose(R, [p0[0], p0[1], top + .03])
                    zc = T[2, 3] + (top - press) - L.hand_low(arm, T)
                    Ts = pose(R, [p0[0], p0[1], zc])
                    Te = pose(R, [p0[0] + vec[0], p0[1] + vec[1], zc])
                    Ta = pose(R, [p0[0], p0[1], zc + .07])
                    if all(L.solve(arm, X) is not None for X in (Ta, Ts, Te)):
                        chosen = {arm: (Ta, Ts, Te, tilt, sign)}
                        break
                if chosen:
                    break
            if chosen:
                break
        if chosen:
            break
    if chosen is None:
        L.log('lean_kb_drag_noik', vec=np.round(vec, 4).tolist())
        return False
    arm, v = next(iter(chosen.items()))
    L.log('lean_kb_drag', arm=arm, vec=np.round(vec, 4).tolist(), start=v[1][:3, 3].round(4).tolist(), tilt=v[3])
    c0 = L.io.action_count
    try:
        L.path({arm: [v[0]]}, {arm: 0})
        L.path({arm: [v[1]]}, {arm: 0}, step=.01)
        L.hold({arm: 0}, 2)
        rep = _stroke(L, chosen, float(L.p.get('kb_drag_step_m', .006)), 0)
        L.log('lean_kb_drag_stroke', actions=L.io.action_count - c0, **rep)
    except IKFailure as exc:
        L.log('lean_kb_drag_ik', diag=str(exc)[:200])
    L.up(arm, .07, 0)
    L.home()
    return True


def _fig_nudge(L, seen, stand_xy):
    base = np.asarray(L.fig_xy(seen), float)
    goal = np.asarray(stand_xy[:2], float)
    e = goal - base
    dist = float(np.linalg.norm(e))
    if dist < .005:
        return False
    cloud = np.asarray(seen.cloud, float)
    cloud = cloud[np.isfinite(cloud).all(axis=1)] if len(cloud) else cloud
    dbox = L.drawer_box('figurine')
    arms = sorted(L.io.arms, key=lambda a: float(np.linalg.norm(L.io.tcp(a)[:2, 3] - base)))
    arms = sorted(arms, key=lambda a: 0 if a == 'left' and base[0] < 0 or a == 'right' and base[0] >= 0 else 1)
    moves = [e]
    if L.p.get('nudge_axis_split', True):
        comps = [np.array([e[0], 0.]), np.array([0., e[1]])]
        comps = sorted([c for c in comps if float(np.linalg.norm(c)) > float(L.p.get('nudge_axis_min_m', .008))],
                       key=lambda c: -float(np.linalg.norm(c)))
        moves += comps
    chosen = None
    for mv in moves:
        mdist = float(np.linalg.norm(mv))
        d = mv / mdist
        rb, rf = .04, .05
        if len(cloud) >= 30:
            proj = np.abs((cloud[:, :2] - base) @ d)
            low = cloud[:, 2] < L.table_z + .03
            if int(np.sum(low)) >= 15:
                rb = float(np.clip(np.quantile(proj[low], .95), .015, .06))
            rf = float(np.clip(np.quantile(proj, .97), rb, .09))
        lead = rf - rb + float(L.p.get('nudge_approach_m', .025))
        start = base - d * (rf + float(L.p.get('nudge_approach_m', .025)))
        end = start + d * (lead + mdist - float(L.p.get('nudge_short_m', .003)))
        for arm in arms:
            radial = start - np.asarray(L.io.base_transform(arm)[:2, 3], float)
            radial = radial / max(float(np.linalg.norm(radial)), 1e-9)
            leans = [('push', d)] + ([('radial', radial)] if L.p.get('nudge_radial_lean', True)
                                     and float(radial @ d) >= float(L.p.get('nudge_radial_min_dot', .3)) else [])
            for tilt in L.p.get('nudge_tilts', [0, 25, 45]):
                for lname, ld in leans:
                    if lname == 'radial' and float(tilt) == 0:
                        continue
                    t = np.radians(float(tilt))
                    a = unit(-np.cos(t) * Z + np.sin(t) * np.r_[ld, 0.])
                    for closing in (np.cross(Z, np.r_[d, 0.]), -np.cross(Z, np.r_[d, 0.]), np.r_[d, 0.], -np.r_[d, 0.]):
                        closing = closing - a * float(np.dot(closing, a))
                        if np.linalg.norm(closing) < .2:
                            continue
                        R = frame(a, unit(closing))
                        T = pose(R, [start[0], start[1], L.table_z + .03])
                        zc = T[2, 3] + (L.table_z + float(L.p.get('push_clearance_m', .006))) - L.hand_low(arm, T)
                        Ts, Te = pose(R, [start[0], start[1], zc]), pose(R, [end[0], end[1], zc])
                        Ta = pose(R, [start[0], start[1], max(zc + .10, float(seen.top_z) + .03)])
                        qa = L.solve(arm, Ta)
                        qs = L.solve(arm, Ts, ref=qa) if qa is not None else None
                        qe = L.solve(arm, Te, ref=qs) if qs is not None else None
                        if qe is None:
                            continue
                        bh = L.box_hits(arm, dbox, [qa, qs, qe]) if dbox is not None else 0
                        if bh == 0:
                            chosen = (arm, Ta, Ts, Te, tilt, lname, d)
                            break
                    if chosen:
                        break
                if chosen:
                    break
            if chosen:
                break
        if chosen:
            break
    L.log('lean_fig_nudge_plan', base=np.round(base, 4).tolist(), goal=np.round(goal, 4).tolist(), dist=round(dist, 4),
          arm=chosen and chosen[0], tilt=chosen and chosen[4], lean=chosen and chosen[5],
          move=chosen and np.round(chosen[6], 3).tolist(), axis_split=bool(chosen) and chosen[6] is not None
          and float(abs(float(chosen[6] @ unit(e)))) < .999)
    if chosen is None:
        return False
    arm, Ta, Ts, Te, _, _, d = chosen
    c0 = L.io.action_count
    try:
        L.path({arm: [Ta]}, {arm: 0})
        L.path({arm: [Ts]}, {arm: 0}, step=.02)
        rep = _stroke(L, {arm: (Ta, Ts, Te)}, float(L.p.get('nudge_step_m', .006)), 0)
        L.log('lean_fig_nudge', actions=L.io.action_count - c0, **rep)
    except IKFailure as exc:
        L.log('lean_fig_nudge_ik', diag=str(exc)[:200])
    L.gentle = bool(L.p.get('fig_gentle_retreat', True))
    try:
        T = L.io.tcp(arm).copy()
        T[:2, 3] -= d * .015
        try:
            L.path({arm: [T]}, {arm: 0}, step=.01)
        except IKFailure:
            pass
        T = L.io.tcp(arm).copy()
        T[2, 3] += .10
        try:
            L.path({arm: [T]}, {arm: 0}, step=.02)
        except IKFailure as exc:
            L.log('lean_fig_nudge_rise_ik', diag=str(exc)[:160])
    finally:
        L.gentle = False
    L.home()
    return True


def _nudge_cap(L, where):
    cap = float(L.p.get('nudge_max_m', .08))
    if where == 'node' and L.p.get('nudge_node_max_m') is not None:
        cap = min(cap, float(L.p['nudge_node_max_m']))
    return cap


def _nudge_loop(L, ctx, seen, spec, where):
    """Check -> push-back -> re-check, up to nudge_tries strokes; returns (seen, ok, det)."""
    ok, det = _check(L, 'figurine', seen, spec)
    for k in range(int(L.p.get('nudge_tries', 3))):
        if not (det.get('upright') and float(L.p.get('fig_nudge_trigger_m', float(L.p.get('figurine_xy_tol_m', .02)) * .6)) < float(det.get('dist', 0.))
                <= _nudge_cap(L, where)) or L.remaining() < int(L.p.get('nudge_min_actions', 70)) \
                + int(getattr(L, 'nudge_floor', 0) or 0) + (int(L.p.get('nudge_stroke_actions', 130)) if getattr(L, 'nudge_floor', 0) else 0):
            break
        if not _fig_nudge(L, seen, spec[1]):
            break
        try:
            seen2 = L.ground('figurine', near=seen.center)
        except EvidenceUnavailable:
            seen2 = None
        if seen2 is None:
            break
        seen = seen2
        ok, det = _check(L, 'figurine', seen, spec)
        ctx.log('lean_fig_final' if where == 'final' else 'lean_fig_nudge_check', result='nudge_check', k=k, ok=ok,
                remaining=L.remaining(), **det)
        if ok or not det.get('upright', True):
            break
    return seen, ok, det


def _kb_geom(kb):
    g = kb.geometry
    c = np.asarray(g['center'], float)[:2]
    u = np.asarray(g['long_axis'], float)[:2]
    u = unit(u if u[0] >= 0 else -u)
    theta = float(np.arctan2(u[1], u[0]))
    half_x = .5 * (abs(u[0]) * g['length'] + abs(u[1]) * g['width'])
    half_y = .5 * (abs(u[1]) * g['length'] + abs(u[0]) * g['width'])
    return c, u, theta, half_x, half_y, float(g['length']), float(g['width'])


def _arm_near(L, x):
    return min(L.io.arms, key=lambda a: abs(float(L.io.base_transform(a)[0, 3]) - x))


def _coverage(L, kb, fr_rect):
    """Min margin (m) by which the observed keyboard footprint covers the observed frame's inner rectangle."""
    c, u, theta, *_ , length, width = _kb_geom(kb)
    n = np.array([-u[1], u[0]])
    lo, hi = np.asarray(fr_rect['lo'], float), np.asarray(fr_rect['hi'], float)
    shrink = float(L.p.get('frame_shrink_m', .01))
    lo, hi = lo + shrink, hi - shrink
    m = np.inf
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            q = np.array([x, y]) - c
            m = min(m, .5 * length - abs(float(q @ u)), .5 * width - abs(float(q @ n)))
    return float(m)


def make_keyboard_node(L):
    def run(ctx):
        if 'keyboard' not in L.enabled:
            return NodeResult(PASS, 'skipped_by_params')
        c0 = L.io.action_count
        kb, fr = L.scene.get('keyboard'), L.scene.get('frame')
        if fr is None:
            try:
                fr = L.ground('frame')
            except EvidenceUnavailable:
                fr = None
        if kb is None or fr is None:
            return NodeResult(UNKNOWN, 'not_surveyed', dict(keyboard=kb is not None, frame=fr is not None))
        rect = top_rect(fr, band=.01, zmax=L.table_z + .025)
        goal = np.asarray(rect['center'], float)
        hist = []
        fig = L.scene.get('figurine')
        if fig is not None and 'figurine' in L.enabled and not L.done.get('figurine') and L.fig_node is not None:
            c, u, theta, half_x, half_y, length, width = _kb_geom(kb)
            f = L.base_xy(fig)
            in_sweep = (c[0] - half_x - .09 < f[0] < max(c[0], goal[0]) + half_x + .05
                        and c[1] - half_y - .08 < f[1] < goal[1] + half_y + .05)
            if in_sweep:
                ctx.log('lean_figurine_first', figurine=np.round(f, 3).tolist())
                L.fig_node.run(ctx)
                hist.append('figurine_first')
        L.done['keyboard'] = True
        standoff, face = float(L.p.get('push_standoff_m', .04)), float(L.p.get('finger_face_m', .04))
        face_small = float(L.p.get('finger_face_small_m', .01))
        tx, ty = float(L.p.get('kb_tol_x_m', .025)), float(L.p.get('kb_tol_y_m', .015))
        tyaw = np.radians(float(L.p.get('kb_tol_yaw_deg', 10)))
        need = float(L.p.get('kb_cover_margin_m', .006))
        wide = float(L.p.get('kb_wide_grip', 1))
        rot_extra, rot_prev, drag_c0 = 0., None, None
        force = False
        pending, slides, twists = None, {'x': [], 'y': []}, 0
        cal = bool(L.p.get('kb_slide_cal', False))
        for rnd in range(int(L.p.get('keyboard_rounds', 5))):
            c, u, theta, half_x, half_y, length, width = _kb_geom(kb)
            if rot_prev is not None:
                if abs(abs(theta) - abs(rot_prev)) < np.radians(float(L.p.get('kb_rot_noprog_deg', 2.))):
                    rot_extra = min(rot_extra + float(L.p.get('kb_rot_escalate_m', .02)), .04)
                    ctx.log('lean_kb_rot_noprogress', yaw_deg=round(float(np.degrees(theta)), 1),
                            extra=round(rot_extra, 3))
                rot_prev = None
            err = goal - c
            if L.p.get('kb_slide_cal', False) and pending is not None:
                ax, sgn, edge0, c_prev = pending
                st = getattr(L, 'kb_last_stroke', None)
                if st and not st.get('stalled') and st.get('tcp_end'):
                    fin = float(next(iter(st['tcp_end'].values()))[ax])
                    travel = (fin - edge0) * sgn
                    disp = (float(c[ax]) - c_prev) * sgn
                    if travel > -.01 and disp > .005:
                        slides['xy'[ax]].append(disp - travel)
                        ctx.log('lean_kb_slide', axis='xy'[ax], travel=round(travel, 4), disp=round(disp, 4),
                                slide=round(disp - travel, 4))
                pending = None
            cover = _coverage(L, kb, rect)
            ctx.log('lean_keyboard', round=rnd, center=c.round(4).tolist(), goal=goal.round(4).tolist(),
                    err=err.round(4).tolist(), yaw_deg=round(float(np.degrees(theta)), 1),
                    half=[round(half_x, 4), round(half_y, 4)], cover=round(cover, 4))
            nm = L.p.get('kb_native_margin_m')
            if nm is not None:
                nat = min(c[0] + half_x - .2, half_x - c[0], c[1] + half_y - .03, half_y - .03 - c[1])
                if L.p.get('kb_native_oriented', False):
                    nat = _kb_native_margin(c, u, length, width)
                if nat >= float(nm) and abs(float(np.degrees(theta))) <= float(L.p.get('kb_native_yaw_deg', 30)):
                    ctx.log('lean_kb_native_pass', margin=round(float(nat), 4))
                    return NodeResult(PASS, None, dict(history=hist, err=err.round(4).tolist(), native_margin=round(float(nat), 4)),
                                      L.io.action_count - c0)
            if hist and hist[-1] == 'drag' and drag_c0 is not None and float(np.linalg.norm(c - drag_c0)) < .003:
                hist.append('drag_noprogress')
                if not L.p.get('kb_noprog_push', False) or 'noprog_push' in hist:
                    break
                hist.append('noprog_push')
                force = True
            drag_c0 = None
            in_y = -float(L.p.get('kb_pass_y_lo_m', .008)) <= err[1] <= float(L.p.get('kb_pass_y_hi_m', .007))
            if cover >= need and (in_y or not L.p.get('kb_drag', True)):
                return NodeResult(PASS, None, dict(history=hist, err=err.round(4).tolist(), cover=round(cover, 4)),
                                  L.io.action_count - c0)
            if L.remaining() < int(L.p.get('keyboard_reserve', 80)):
                hist.append('budget_reserve')
                break
            ok = None
            fw = np.asarray(rect['hi'], float) - np.asarray(rect['lo'], float) - 2 * float(L.p.get('frame_shrink_m', .01))
            tx_c = max(tx, .5 * (length - fw[0]) - float(L.p.get('kb_x_margin_m', .012)))
            last_x = next((h for h in reversed(hist) if h.startswith('push_x_')), None)
            flip = last_x is not None and (last_x == 'push_x_left') != (err[0] > 0)
            if abs(err[0]) > tx_c and not (flip and abs(err[0]) < tx_c + .03 and not force):
                sx = np.sign(err[0])
                arm = 'left' if sx > 0 else 'right'
                x0 = c[0] - sx * (half_x + standoff)
                fx = face if abs(err[0]) > .06 else face_small
                if abs(err[0]) <= .06 and L.p.get('kb_x_face_small_m') is not None:
                    fx = max(face_small, min(float(L.p['kb_x_face_small_m']), abs(float(err[0])) - .005))
                x1 = goal[0] - sx * (half_x + fx)
                if cal:
                    fx = float(np.median(slides['x'])) if slides['x'] else float(L.p.get('kb_x_slide_prior_m', .055))
                    trav = max(abs(float(err[0])) - fx, float(L.p.get('kb_min_travel_m', .005)))
                    x1 = (c[0] - sx * half_x) + sx * trav
                L.kb_last_stroke = None
                pending = (0, sx, float(c[0] - sx * half_x), float(c[0]))
                ok = _push(L, {arm: ((x0, c[1]), (x1, c[1]))}, (sx, 0.))
                hist.append(f'push_x_{arm}' if ok else 'push_x_noik')
                if not ok and L.p.get('kb_x_noik_drag', False) and 'drag_x' not in hist:
                    ok = _kb_drag(L, kb, (float(err[0]), 0.))
                    hist.append('drag_x' if ok else 'drag_x_noik')
            elif abs(theta) > tyaw and err[1] > (float(L.p.get('kb_rot_min_err_y_m', .03)) if L.p.get('kb_drag', True) else -ty):
                n = np.array([-u[1], u[0]])
                end_sign = -1 if theta > 0 else 1
                x = c[0] + end_sign * (.5 * length * u[0] - float(L.p.get('kb_rot_inset_m', .03)))
                s_ = (x - c[0] + .5 * width * n[0]) / u[0]
                y_edge = c[1] + s_ * u[1] - .5 * width * n[1]
                d = abs(theta) * float(L.p.get('kb_rot_gain', .8)) * length
                d = min(d, 2 * max(err[1], 0.) + float(L.p.get('kb_rot_cap_extra_m', .03)))
                d += rot_extra
                rface = float(L.p.get('kb_rot_face_m', face_small))
                arm = _arm_near(L, x)
                ok = _push(L, {arm: ((x, y_edge - standoff), (x, y_edge - rface + d))}, (0., 1.), grip=wide)
                hist.append(f'rotate_{arm}' if ok else 'rotate_noik')
                rot_prev = theta
            elif err[1] > (float(L.p.get('kb_pass_y_hi_m', .007)) if force else
                           float(L.p.get('kb_push_y_min_m', .045)) if L.p.get('kb_drag', True) else ty):
                y0 = c[1] - (half_y + standoff)
                y1 = goal[1] - (half_y + (face if abs(err[1]) > .06 else face_small))
                xp = c[0] + float(L.p.get('kb_y_push_x_offset_m', .02))
                arm = _arm_near(L, xp)
                L.kb_last_stroke = None
                pending = (1, 1., float(c[1] - half_y), float(c[1]))
                ok = False
                if L.p.get('kb_y_two_arm', False) and hist.count('push_y2') < int(L.p.get('kb_y2_max', 3)):
                    ok = _kb_push_y2(L, kb, y1 - (c[1] - half_y), standoff, wide)
                    if ok:
                        hist.append('push_y2')
                if not ok:
                    ok = _push(L, {arm: ((xp, y0), (xp, y1))}, (0., 1.), grip=wide)
                    hist.append(f'push_y_{arm}' if ok else 'push_y_noik')
            elif (L.p.get('kb_twist', False) and twists < int(L.p.get('kb_twist_max', 2))
                  and abs(theta) > np.radians(float(L.p.get('kb_twist_min_deg', 8)))
                  and _kb_native_margin(c, u, length, width) < float(L.p.get('kb_native_margin_m', .012))
                  and abs(err[1]) <= float(L.p.get('kb_twist_max_err_y_m', .045))):
                twists += 1
                ok = _kb_twist(L, kb, theta)
                hist.append('twist' if ok else 'twist_noik')
                if not ok:
                    twists = 99
                    continue
            elif (cal and slides['y'] and err[1] > float(L.p.get('kb_pass_y_hi_m', .007)) and 'push_y_cal' not in hist
                  and err[1] - float(np.median(slides['y'])) >= float(L.p.get('kb_min_travel_m', .005))):
                trav = float(err[1]) - float(np.median(slides['y']))
                y0 = c[1] - (half_y + standoff)
                y1 = (c[1] - half_y) + trav
                xp = c[0] + float(L.p.get('kb_y_push_x_offset_m', .02))
                arm = _arm_near(L, xp)
                L.kb_last_stroke = None
                pending = (1, 1., float(c[1] - half_y), float(c[1]))
                ok = False
                if L.p.get('kb_y_two_arm', False) and hist.count('push_y2') < int(L.p.get('kb_y2_max', 3)):
                    ok = _kb_push_y2(L, kb, trav, standoff, wide)
                    if ok:
                        hist.append('push_y2')
                if not ok:
                    ok = _push(L, {arm: ((xp, y0), (xp, y1))}, (0., 1.), grip=wide)
                    hist.append('push_y_cal' if ok else 'push_y_noik')
            elif (L.p.get('kb_drag', True) and not force and hist.count('drag') + hist.count('drag_noik') < int(L.p.get('kb_drag_max', 3))
                  and abs(err[1]) <= float(L.p.get('kb_drag_max_m', .08))
                  and (not in_y or abs(err[0]) > float(L.p.get('kb_drag_x_tol_m', .015)))):
                vy = 0. if in_y else float(err[1])
                vx = float(err[0]) if abs(err[0]) > float(L.p.get('kb_drag_x_tol_m', .015)) else 0.
                drag_c0 = c.copy()
                ok = _kb_drag(L, kb, (vx, vy))
                hist.append('drag' if ok else 'drag_noik')
            else:
                hist.append('no_corrective_push')
                break
            force = False
            if not ok:
                break
            kb = _reobserve_keyboard(L, kb, hist)
            if kb is None:
                break
        return NodeResult(FAIL, hist[-1] if hist else 'no_push', dict(history=hist), L.io.action_count - c0)
    return Node(name='keyboard', run=run, postcondition='keyboard covers the observed keyboard frame')


def _reobserve_keyboard(L, kb, hist):
    try:
        seen = L.ground('keyboard', near=kb.center)
    except EvidenceUnavailable as exc:
        hist.append('kb_check_unavailable')
        L.log('lean_check_unavailable', role='keyboard', error=str(exc)[:200])
        return None
    if seen is None:
        hist.append('kb_not_seen')
    else:
        L.scene['keyboard'] = seen
    return seen


Z0_LABELS = {'mouse': 'mouse', 'alarm': 'alarm clock', 'figurine': 'figurine', 'keyboard': 'keyboard', 'stand': 'stand',
             'drawer': 'drawer', 'mousepad': 'mouse pad', 'frame': 'keyboard frame'}


def _z0_install(ctx):
    from agraph.z0_ground import Z0Grounder
    from agraph.z0_sam3_client import Sam3RawClient
    client = Sam3RawClient(ctx.params.get('z0_sam3_endpoint'))
    kp = ctx.params.get('z0_cactus_kind')
    if kp:
        import agraph.z0_ground as z0g
        phrase, thr = str(kp.get('phrase', 'potted cactus')), float(kp.get('min_score', .2))
        z0g.FIGURINE_KINDS = dict(z0g.FIGURINE_KINDS, **{phrase: 'cactus in pot'})
        orig_prompts = Z0Grounder.prompts
        Z0Grounder.prompts = staticmethod(lambda: orig_prompts() + [(phrase, 'full', None)])
        orig_detect = client.detect

        def detect(png, prompts):
            dets = orig_detect(png, prompts)
            for d in dets:
                if d['phrase'] == phrase:
                    d['score'] = 1. if d['score'] >= thr else 0.
            return dets
        client.detect = detect
    ms = ctx.params.get('z0_stand_min_short')
    if ms:
        import agraph.z0_ground as z0g
        z0g.PRIORS = dict(z0g.PRIORS, stand=dict(z0g.PRIORS['stand'], short=float(ms)))
    fs = ctx.params.get('z0_fig_size_max')
    if fs:
        import agraph.z0_ground as z0g
        fp = z0g.PRIORS['figurine']
        z0g.PRIORS = dict(z0g.PRIORS, figurine=dict(fp, size=(fp['size'][0], float(fs))))
    qmap = {SURVEY_QUERY: list(Z0_LABELS.values()), **{ROLE_QUERY[r]: [lab] for r, lab in Z0_LABELS.items()}}
    ctx.perception.local_grounder = Z0Grounder(client, qmap, log=ctx.log,
                                               hand_pixels=getattr(ctx.perception, '_hand_pixels', None))
    ctx.log('z0_grounder', endpoint=client.endpoint)


def build_graph(ctx):
    if ctx.params.get('z0_local', True):
        _z0_install(ctx)
    L = Lean(ctx)
    if ctx.params.get('home_joint_step') and isinstance(getattr(ctx.skills, 'p', None), dict):
        ctx.skills.p['home_joint_step'] = float(ctx.params['home_joint_step'])
    L.facts_h = {}
    L.done = {}
    L.fig_node = None
    L.enabled = set(ctx.params.get('only') or ['mouse', 'figurine', 'alarm', 'keyboard'])
    order = list(ctx.params.get('order') or ['mouse', 'alarm', 'keyboard', 'figurine'])
    ctx.facts['lean'] = L
    if hasattr(ctx.perception, 'hand_hulls'):
        ctx.perception.hand_hulls = L.io.hand_collision_world_hulls

    def survey(ctx):
        last = None
        for k in range(int(ctx.params.get('survey_tries', 2))):
            try:
                found = L.survey()
            except EvidenceUnavailable as exc:
                last = str(exc)[:200]
                continue
            for role, obs in found.items():
                L.scene.setdefault(role, obs)
            need = {'mouse', 'mousepad', 'figurine', 'stand', 'alarm', 'drawer', 'keyboard', 'frame'}
            if need <= set(L.scene):
                break
        missing = sorted({'mouse', 'mousepad', 'figurine', 'stand', 'alarm', 'drawer', 'keyboard', 'frame'}
                         - set(L.scene))
        st = PASS if not missing else (UNKNOWN if L.scene else FAIL)
        return NodeResult(st, None if st == PASS else 'roles_missing', dict(missing=missing, error=last))

    def finish(ctx):
        used = L.home()
        used += L.hold({a: 1 for a in L.io.arms}, 4)
        return NodeResult(PASS, None, dict(remaining=L.remaining()), used)

    def fig_final(ctx):
        if 'figurine' not in L.enabled or not L.p.get('fig_final_retry', True):
            return NodeResult(PASS, 'skipped_by_params')
        audit = None
        if getattr(L, 'fig_placed', None) is not None:
            if not (L.p.get('api_fig_audit', False) and L.remaining() > int(L.p.get('api_audit_min_actions', 150))):
                return NodeResult(PASS, 'figurine_ok')
            L.home()
            audit = _api_fig_audit(L, ctx)
            if audit in (None, 'ok'):
                return NodeResult(PASS, 'figurine_ok', dict(audit=audit))
            L.fig_placed = None
        if not L.done.get('figurine'):
            return NodeResult(PASS, 'not_attempted')
        if L.remaining() < int(L.p.get('nudge_min_actions', 70)) + 40:
            return NodeResult(PASS, 'budget', dict(remaining=L.remaining()))
        used0 = L.io.action_count
        L.home()
        if 'stand' not in L.scene and L.p.get('fig_final_refind_stand', True):
            try:
                st = L.ground('stand')
            except EvidenceUnavailable:
                st = None
            if st is None and L.p.get('stand_patch_fallback', True):
                st = find_stand_patch(L)
            ctx.log('lean_fig_final_stand', found=st is not None, **(summary(st) if st is not None else {}))
            if st is None:
                return NodeResult(PASS, 'no_stand')
            L.scene['stand'] = st
        prev = L.scene.get('figurine')
        try:
            seen = L.ground('figurine', near=None if prev is None else prev.center)
        except EvidenceUnavailable as exc:
            ctx.log('lean_fig_final', result='unavailable', error=str(exc)[:200])
            return NodeResult(PASS, 'unavailable')
        spec = _place_spec(L, 'figurine', seen) if seen is not None else None
        if seen is None or spec is None:
            ctx.log('lean_fig_final', result='not_seen')
            return NodeResult(PASS, 'not_seen')
        ok, det = _check(L, 'figurine', seen, spec)
        ctx.log('lean_fig_final', result='check', ok=ok, remaining=L.remaining(), audit=audit, **det)
        if audit == 'lying' and det.get('upright', True):
            ok, det = False, dict(det, upright=False)
        elif audit in ('leaning', 'off') and ok:
            ok = False
        if ok:
            L.fig_placed = seen
            return NodeResult(PASS, 'figurine_ok', det, L.io.action_count - used0)
        for k in range(int(L.p.get('fig_hang_tries', 2)) if L.p.get('fig_hang_right', False) else 0):
            if det.get('upright', True) or L.remaining() < int(L.p.get('fig_hang_actions', 150)):
                break
            fresh = _fig_hang_right(L, ctx, seen, spec)
            if fresh is None:
                break
            seen = fresh
            ok, det = _check(L, 'figurine', seen, spec)
            L.fig_hung = True
            ctx.log('lean_fig_final', result='hang_righted', k=k, ok=ok, remaining=L.remaining(), **det)
            if ok:
                L.fig_placed = seen
                return NodeResult(PASS, 'figurine_hang_righted', det, L.io.action_count - used0)
        if not det.get('upright', True):
            if not (L.p.get('fig_right', False) and L.remaining() > int(L.p.get('fig_right_actions', 170))):
                return NodeResult(PASS, 'toppled', det, L.io.action_count - used0)
            fresh = _fig_right(L, ctx, seen, spec)
            if fresh is None:
                return NodeResult(PASS, 'toppled', det, L.io.action_count - used0)
            seen = fresh
            ok, det = _check(L, 'figurine', seen, spec)
            ctx.log('lean_fig_final', result='righted', ok=ok, remaining=L.remaining(), **det)
            if ok:
                L.fig_placed = seen
                return NodeResult(PASS, 'figurine_righted', det, L.io.action_count - used0)
            if not det.get('upright', True) or L.remaining() < int(L.p.get('nudge_min_actions', 70)) + 40:
                return NodeResult(PASS, 'toppled_righting', det, L.io.action_count - used0)
        if audit not in ('leaning', 'off'):
            seen, ok, det = _nudge_loop(L, ctx, seen, spec, 'final')
        if ok:
            L.fig_placed = seen
            return NodeResult(PASS, 'figurine_nudged', det, L.io.action_count - used0)
        if not det.get('upright', True):
            return NodeResult(PASS, 'toppled_nudge', det, L.io.action_count - used0)
        hung = getattr(L, 'fig_hung', False)
        if L.remaining() < int(L.p.get('fig_final_min_actions', 230) if audit not in ('leaning', 'off') and not hung
                               else L.p.get('api_audit_retry_min', 180) if not hung
                               else L.p.get('fig_hang_retry_min', 230)):
            return NodeResult(PASS, 'budget', dict(remaining=L.remaining()))
        L.scene['figurine'] = seen
        L.done['figurine'] = False
        res = L.fig_node.run(ctx)
        ctx.log('lean_fig_final', result='retry', status=str(res.status), cause=res.cause)
        return NodeResult(PASS, 'retried_' + str(res.cause), dict(res.evidence or {}, status=res.status),
                          L.io.action_count - used0)

    nodes = {'survey': Node('survey', survey, postcondition='scene roles localized')}
    edges = {}
    names = ['survey']
    for role in order:
        nodes[role] = make_keyboard_node(L) if role == 'keyboard' else make_item_node(L, role)
        names.append(role)
    L.fig_node = nodes.get('figurine')
    if L.fig_node is not None and ctx.params.get('fig_final_retry', True):
        nodes['fig_final'] = Node('fig_final', fig_final, postcondition='figurine re-checked, retried with leftovers')
        names.append('fig_final')
    nodes['finish'] = Node('finish', finish, postcondition='both arms home, grippers open')
    names.append('finish')
    for a, b in zip(names[:-1], names[1:]):
        edges[a] = {PASS: b, FAIL: b, UNKNOWN: b}
    edges['finish'] = {PASS: DONE, FAIL: DONE, UNKNOWN: DONE}
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges, max_stagnant_visits=2,
                 max_transitions=20, description='lean act-observe-retry organize_table')
