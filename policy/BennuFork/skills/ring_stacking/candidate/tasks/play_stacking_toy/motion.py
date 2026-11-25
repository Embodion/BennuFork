from __future__ import annotations

import time

import numpy as np
from scipy.spatial.transform import Rotation

from agraph.vendor.robot_io import IKFailure

DEFAULT_JOINT_LIMITS_DEG = [[-180, 180], [0, 180], [0, 180], [-90, 90], [-90, 90], [-180, 180]]


def _sk(ctx):
    return ctx.skills


def _limits(ctx):
    lim = np.radians(np.asarray(ctx.params.get('joint_limits_deg', DEFAULT_JOINT_LIMITS_DEG), float))
    tol = np.radians(float(ctx.params.get('joint_limit_tol_deg', 2.)))
    return lim[:, 0] - tol, lim[:, 1] + tol


def wrap_near(q, ref, lo, hi):
    out = []
    for qi, ri, lo_i, hi_i in zip(np.asarray(q, float), np.asarray(ref, float), lo, hi):
        cands = [qi + 2 * np.pi * k for k in (-2, -1, 0, 1, 2) if lo_i <= qi + 2 * np.pi * k <= hi_i]
        if not cands:
            return None
        out.append(min(cands, key=lambda v: abs(v - ri)))
    return np.asarray(out)


class ArmChain:
    """r3R: serial chain base -> ee link of one arm, precomputed from the URDF tree RobotIO uses for FK
    (plus the gripper bias), giving fast FK, a geometric Jacobian and a damped-least-squares IK seeded
    from a reference configuration and clamped to the physical joint limits. Seeding from the current /
    previous configuration keeps consecutive poses on one branch (LESSONS #1, #16, #19)."""

    def __init__(self, io, arm, lo, hi):
        robot, tree = io.arms[arm], io._trees[arm]
        by_child = {j.find('child').get('link'): j for j in tree.findall('joint')}
        chain, link = [], robot.ee_link_name
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.find('parent').get('link')
        chain.reverse()
        names = list(robot.arm_joints_name)
        self.items = []
        for j in chain:
            o = j.find('origin')
            O = np.eye(4)
            if o is not None:
                O[:3, 3] = np.fromstring(o.get('xyz', '0 0 0'), sep=' ')
                O[:3, :3] = Rotation.from_euler('xyz', np.fromstring(o.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            ax = j.find('axis')
            axis = np.fromstring(ax.get('xyz', '1 0 0'), sep=' ') if ax is not None else np.array([1., 0, 0])
            axis = axis / max(np.linalg.norm(axis), 1e-12)
            idx = names.index(j.get('name')) if j.get('name') in names else None
            moving = j.get('type') in ('revolute', 'continuous') and idx is not None
            self.items.append((O, axis, idx if moving else None))
        self.n = len(names)
        self.base = np.asarray(io.base_transform(arm), float)
        self.bias = float(robot.gripper_bias)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)

    @staticmethod
    def _rot(axis, a):
        x, y, z = axis
        c, s = np.cos(a), np.sin(a)
        C = 1 - c
        return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                         [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                         [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])

    def fk(self, q, jac=False):
        T = self.base.copy()
        cols = []
        for O, axis, idx in self.items:
            T = T @ O
            if idx is not None:
                if jac:
                    cols.append((idx, T[:3, :3] @ axis, T[:3, 3].copy()))
                M = np.eye(4)
                M[:3, :3] = self._rot(axis, float(q[idx]))
                T = T @ M
        T = T.copy()
        T[:3, 3] += T[:3, 0] * self.bias
        if not jac:
            return T
        J = np.zeros((6, self.n))
        for idx, z, p in cols:
            J[:3, idx] += np.cross(z, T[:3, 3] - p)
            J[3:, idx] += z
        return T, J

    def dls(self, T_goal, q0, iters=120, lam=.03, pos_tol=1e-3, rot_tol=8e-3, max_dq=.25):
        T_goal = np.asarray(T_goal, float)
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        hist = []
        for i in range(iters):
            T, J = self.fk(q, jac=True)
            ep = T_goal[:3, 3] - T[:3, 3]
            er = Rotation.from_matrix(T_goal[:3, :3] @ T[:3, :3].T).as_rotvec()
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
                return q
            hist.append(float(np.linalg.norm(ep)) + .1 * float(np.linalg.norm(er)))
            if i >= 20 and hist[-1] > .9 * hist[-11]:
                return None
            dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), np.r_[ep, er])
            m = float(np.max(np.abs(dq)))
            if m > max_dq:
                dq *= max_dq / m
            q = np.clip(q + dq, self.lo, self.hi)
        return None


def get_chain(ctx, arm):
    """Validated ArmChain for ``arm`` (FK must match RobotIO.tcp at the current joints) or None."""
    chains = ctx.facts.setdefault('_chains', {})
    if arm in chains:
        return chains[arm]
    ch = None
    if ctx.params.get('dls', {}).get('enabled', True):
        try:
            io = _sk(ctx).io
            lo, hi = _limits(ctx)
            c = ArmChain(io, arm, lo, hi)
            q = np.asarray(io.joints(arm), float)
            A, B = c.fk(q), np.asarray(io.tcp(arm), float)
            pe = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
            re = float(Rotation.from_matrix(A[:3, :3] @ B[:3, :3].T).magnitude())
            ok = pe < 2e-3 and re < 1e-2
            ctx.log('arm_chain', arm=arm, fk_err=pe, rot_err=re, ok=ok, q=q.round(4).tolist())
            ch = c if ok else None
        except Exception as exc:
            ctx.log('arm_chain_error', arm=arm, error=f'{type(exc).__name__}: {exc}')
    chains[arm] = ch
    return ch


def _dls(ctx, arm, T, seed):
    ch = get_chain(ctx, arm)
    if ch is None:
        return None
    stats = ctx.facts.setdefault('ik_stats', dict(n=0, s=0., limit_rejects=0))
    t0 = time.monotonic()
    q = ch.dls(T, seed)
    stats['dls_n'] = stats.get('dls_n', 0) + 1
    stats['dls_s'] = stats.get('dls_s', 0.) + time.monotonic() - t0
    if q is None:
        stats['dls_fail'] = stats.get('dls_fail', 0) + 1
    return q


def solve_q(ctx, arm, T, ref=None, local=False):
    """Joint vector reaching TCP pose T within the physical limits, nearest ``ref``. IKFailure.
    r3R: first a damped-least-squares solve on the URDF chain seeded from ``ref`` (the current joints by
    default), then from the start configuration; ``local`` solves (Cartesian pieces, neighbouring poses)
    stop there. Otherwise native cuRobo (cached per pose) supplies a first solve; a solution outside the
    physical limits is clipped and refined by DLS instead of being discarded."""
    sk = _sk(ctx)
    ref = np.asarray(sk.io.joints(arm) if ref is None else ref, float)
    lo, hi = _limits(ctx)
    T = np.asarray(T, float)
    have_chain = get_chain(ctx, arm) is not None
    stats = ctx.facts.setdefault('ik_stats', dict(n=0, s=0., limit_rejects=0))
    home = getattr(sk, 'home_q', {}).get(arm)
    if have_chain:
        q = _dls(ctx, arm, T, ref)
        if q is not None:
            return q
        if local:
            raise IKFailure(dict(reason='dls_no_converge', arm=arm, requested_tcp=T[:3, 3].round(4).tolist()))
        if home is not None and float(np.max(np.abs(np.asarray(home) - ref))) > .05:
            q = _dls(ctx, arm, T, home)
            if q is not None:
                return q
        if home is not None and ctx.params.get('dls', {}).get('yaw_seeds', True):
            ch = get_chain(ctx, arm)
            hb = ch.fk(np.asarray(home, float))
            b = ch.base[:2, 3]
            d = np.arctan2(T[1, 3] - b[1], T[0, 3] - b[0]) - np.arctan2(hb[1, 3] - b[1], hb[0, 3] - b[0])
            d = (d + np.pi) % (2 * np.pi) - np.pi
            if abs(d) > .1:
                for sgn in (1., -1.):
                    seed = np.asarray(home, float).copy()
                    seed[0] += sgn * d
                    q = _dls(ctx, arm, T, seed)
                    if q is not None:
                        stats['yaw_seed_ok'] = stats.get('yaw_seed_ok', 0) + 1
                        return q
        if not ctx.params.get('dls', {}).get('native_fallback', True):
            stats['dls_only_fail'] = stats.get('dls_only_fail', 0) + 1
            raise IKFailure(dict(reason='dls_no_solution', arm=arm, requested_tcp=T[:3, 3].round(4).tolist()))
    stats = ctx.facts.setdefault('ik_stats', dict(n=0, s=0., limit_rejects=0))
    cache = ctx.facts.setdefault('ik_cache', {})
    key = (arm, tuple(np.round(T[:3, :4], 4).ravel().tolist()))
    hit = cache.get(key)

    def accept(qv):
        q = wrap_near(qv, ref, lo, hi)
        if q is not None:
            return q
        if have_chain:
            return _dls(ctx, arm, T, np.clip(np.asarray(qv, float), lo, hi))
        return None

    if hit is not None:
        stats['hits'] = stats.get('hits', 0) + 1
        if hit == 'fail':
            raise IKFailure(dict(reason='cached_failure', arm=arm))
        for qv in hit:
            q = accept(qv)
            if q is not None:
                return q
    found = []
    for _ in range(int(ctx.params.get('ik_tries', 2))):
        t0 = time.monotonic()
        try:
            r = sk.io.solve(arm, T)
        except IKFailure:
            if not found and hit is None:
                cache[key] = 'fail'
            raise
        finally:
            stats['n'] += 1
            stats['s'] += time.monotonic() - t0
        found.append(np.asarray(r['joint_value'], float))
        cache[key] = list(hit or []) + found if hit != 'fail' else found
        q = accept(r['joint_value'])
        if q is not None:
            return q
        stats['limit_rejects'] += 1
    raise IKFailure(dict(reason='joint_limits', arm=arm, requested_tcp=T[:3, 3].round(4).tolist()))


def ik_ok(ctx, arm, T):
    try:
        solve_q(ctx, arm, T)
        return True
    except IKFailure:
        return False


def interp_pose(T0, T1, s):
    T = np.eye(4)
    T[:3, 3] = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
    rel = Rotation.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_rotvec()
    T[:3, :3] = Rotation.from_rotvec(rel * s).as_matrix() @ T0[:3, :3]
    return T


def cart_qs(ctx, arm, T0, T1, q0):
    """Joint configurations along the straight Cartesian segment T0 -> T1 (rotation interpolated),
    each solved from the previous one; rejects a segment whose IK flips branch (joint jump)."""
    p = ctx.params.get('cart', {})
    T0, T1 = np.asarray(T0, float), np.asarray(T1, float)
    dist = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
    ang = float(Rotation.from_matrix(T1[:3, :3] @ T0[:3, :3].T).magnitude())
    n = max(1, int(np.ceil(dist / float(p.get('step', .03)))), int(np.ceil(ang / np.radians(float(p.get('rot_step_deg', 20))))))
    qs, ref = [], np.asarray(q0, float)
    max_jump = float(p.get('max_jump', .6))
    for k in range(1, n + 1):
        q = solve_q(ctx, arm, interp_pose(T0, T1, k / n), ref, local=True)
        if float(np.max(np.abs(q - ref))) > max_jump:
            raise IKFailure(dict(reason='ik_branch_jump', arm=arm, piece=k, of=n,
                                 jump=float(np.max(np.abs(q - ref)))))
        qs.append(q)
        ref = q
    return qs


def servo_q(ctx, arm, q_goal, grip, tol=.015, max_actions=40, T=None, ttol=None):
    """Joint-space servo to q_goal, at most ``joint_step`` rad per action on the largest joint.
    Done when joints are within ``tol`` or (with T) the encoder TCP meets ``ttol``."""
    sk = _sk(ctx)
    io = sk.io
    step = float(ctx.params.get('joint_step', .10))
    ttol = ttol or (sk.p['pos_tol'], sk.p['rot_tol'])
    q_goal = np.asarray(q_goal, float)
    used, best, since_best = 0, np.inf, 0
    stall_n = int(ctx.params.get('servo_stall_actions', 8))
    for _ in range(int(max_actions)):
        cur = np.asarray(io.joints(arm), float)
        d = q_goal - cur
        err = float(np.max(np.abs(d)))
        if err <= tol:
            return used
        if err < best - .005:
            best, since_best = err, 0
        else:
            since_best += 1
            if since_best >= stall_n:
                ctx.log('servo_stalled', arm=arm, joint_error=err, actions=used)
                break
        if T is not None and sk._reached(io.tcp(arm), T, ttol):
            return used
        sk._guard()
        io.q[arm] = cur + d * min(1., step / max(float(np.max(np.abs(d))), 1e-12))
        io.g[arm] = grip
        io.step()
        used += 1
    jerr = float(np.max(np.abs(q_goal - np.asarray(io.joints(arm), float))))
    if T is not None:
        pe, re = (float(np.linalg.norm(io.tcp(arm)[:3, 3] - T[:3, 3])),
                  float(Rotation.from_matrix(io.tcp(arm)[:3, :3] @ T[:3, :3].T).magnitude()))
        if pe > 2 * ttol[0] or re > 2 * ttol[1]:
            raise IKFailure(dict(reason='servo_not_converged', arm=arm, position_error=pe, rotation_error=re,
                                 joint_error=jerr, target_xyz=T[:3, 3].round(4).tolist(), actions=used))
    elif jerr > .1:
        raise IKFailure(dict(reason='servo_not_converged', arm=arm, joint_error=jerr, actions=used))
    return used


def run_qs(ctx, arm, qs, grip, T_final=None, ttol=None, max_actions=40, mid_tol=.05, last_tol=.012):
    used = 0
    for i, q in enumerate(qs):
        last = i == len(qs) - 1
        used += servo_q(ctx, arm, q, grip, tol=last_tol if last else mid_tol, max_actions=max_actions if last else 12,
                        T=T_final if last else None, ttol=ttol)
    return used


def down_pose(ctx, xyz, closing_deg, tilt_deg=0.):
    t = np.radians(closing_deg)
    R = _sk(ctx)._down_frame([np.cos(t), np.sin(t), 0.], tilt_deg)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(xyz, float)
    return T


def closing_candidates(ctx, arm, yaw):
    """Four face-normal closing directions, ordered by how little wrist yaw they need from the
    arm's current closing axis (projected on the table)."""
    cur = np.asarray(_sk(ctx).io.tcp(arm))[:3, 1]
    ref = np.degrees(np.arctan2(cur[1], cur[0])) if np.linalg.norm(cur[:2]) > .2 else 0.
    cands = [(yaw + 90. * k) % 360. for k in range(4)]
    return sorted(cands, key=lambda c: abs((c - ref + 180.) % 360. - 180.))


def grasp_z(ctx, block):
    p = ctx.params.get('grasp', {})
    depth = min(float(p.get('max_depth_below_top', .02)), float(p.get('depth_fraction', .5)) * block['height'])
    return block['top_z'] - depth


def hand_clear(ctx, arm, T, floor):
    try:
        return _sk(ctx).io.hand_min_z(arm, T) >= floor
    except Exception:
        return True


def bad_grasp(ctx, arm, tilt):
    return [arm, round(float(tilt))] in ctx.facts.get('bad_grasps', [])


def mark_bad_grasp(ctx, arm, tilt):
    ctx.facts.setdefault('bad_grasps', []).append([arm, round(float(tilt))])


def obstacles_except(ctx, color=None, near_xy=None, radius=.03):
    """Observed blocks (dicts with xy/top_z) other than ``color`` and, with ``near_xy``, other than the
    column at that spot (the stack being placed on)."""
    out = []
    for b in ctx.facts.get('scene_blocks', []):
        if color is not None and b.get('color') == color:
            continue
        if near_xy is not None and float(np.linalg.norm(np.asarray(b['xy']) - np.asarray(near_xy))) < radius:
            continue
        out.append(b)
    return out


def arm_points(ctx, arm, q):
    """Points along every parent->child link segment of the arm's kinematic tree at joints q (URDF FK)."""
    io = _sk(ctx).io
    tf = io.link_transforms(arm, q=np.asarray(q, float))
    pts = []
    for j in io._trees[arm].findall('joint'):
        a, b = tf.get(j.find('parent').get('link')), tf.get(j.find('child').get('link'))
        if a is None or b is None:
            continue
        for t in (0., .25, .5, .75, 1.):
            pts.append((1 - t) * a[:3, 3] + t * b[:3, 3])
    return np.asarray(pts)


def other_arm_points(ctx, arm):
    sk = _sk(ctx)
    out = []
    for other in sk.io.arms:
        if other == arm:
            continue
        q = np.asarray(sk.io.joints(other), float)
        if float(np.max(np.abs(sk.home_q[other] - q))) > float(ctx.params.get('other_arm_home_tol', .15)):
            q = np.asarray(sk.home_q[other], float)
        key = (other, tuple(np.round(q, 3).tolist()))
        cache = ctx.facts.setdefault('_other_pts', {})
        if key not in cache:
            io = sk.io
            tf = io.link_transforms(other, q=q)
            pts = []
            for j in io._trees[other].findall('joint'):
                a, b = tf.get(j.find('parent').get('link')), tf.get(j.find('child').get('link'))
                if a is None or b is None:
                    continue
                n = max(2, int(np.ceil(np.linalg.norm(b[:3, 3] - a[:3, 3]) / .02)) + 1)
                for t in np.linspace(0., 1., n):
                    pts.append((1 - t) * a[:3, 3] + t * b[:3, 3])
            cache[key] = np.asarray(pts)
        out.append(cache[key])
    return np.concatenate(out) if out else np.zeros((0, 3))


def collides(ctx, arm, qs, obstacles):
    """True when a link-axis point of any configuration in ``qs`` comes within ``link_radius`` of an
    observed block (a box of half-width ``block_half`` from the table up to its top)."""
    if not qs:
        return False
    p = ctx.params.get('collision', {})
    if not p.get('enabled', True) or ctx.facts.get('collision_relaxed'):
        return False
    r, half = float(p.get('link_radius', .035)), float(p.get('block_half', .02))
    if p.get('other_arm', True):
        try:
            other = other_arm_points(ctx, arm)
        except Exception as exc:
            ctx.log('collision_check_unavailable', error=str(exc))
            other = np.zeros((0, 3))
        if len(other):
            sep = float(p.get('arm_arm_sep', .075))
            for q in qs:
                try:
                    pts = arm_points(ctx, arm, q)
                except Exception:
                    break
                if float(np.min(np.linalg.norm(pts[:, None] - other[None], axis=2))) < sep:
                    ctx.facts['arm_arm_rejects'] = ctx.facts.get('arm_arm_rejects', 0) + 1
                    return True
    if not obstacles:
        return False
    cs = np.asarray([b['xy'] for b in obstacles], float)
    tops = np.asarray([b['top_z'] for b in obstacles], float)
    halves = np.asarray([float(b.get('half', half)) for b in obstacles], float)
    for q in qs:
        try:
            pts = arm_points(ctx, arm, q)
        except Exception as exc:
            ctx.log('collision_check_unavailable', error=str(exc))
            return False
        dxy = np.maximum(0., np.linalg.norm(pts[:, None, :2] - cs[None], axis=2) - halves[None])
        dz = np.maximum(0., pts[:, None, 2] - tops[None])
        if bool(np.any(np.hypot(dxy, dz) < r)):
            st = ctx.facts.setdefault('collision_rejects', 0)
            ctx.facts['collision_rejects'] = st + 1
            return True
    return False


def plan_picks(ctx, arm, block, tilts=None):
    """First (tilt, closing direction) whose pre pose and straight descent solve within joint limits.
    Tilt rotates the approach about the closing axis (fingers stay on the two gripped faces) and leans
    it away from the arm base, for blocks beyond vertical reach. (arm, tilt) pairs whose execution
    failed earlier in the episode are skipped. dict or None."""
    p = ctx.params.get('grasp', {})
    pre_h = float(p.get('pre_height', .08))
    floor = block['bottom_z'] + float(p.get('hand_floor_clearance', .004))
    base = np.asarray(_sk(ctx).io.base_transform(arm))[:2, 3]
    outward = np.asarray(block['xy'], float) - base
    outward /= max(np.linalg.norm(outward), 1e-9)
    for tilt in (tilts if tilts is not None else p.get('tilts', [0, 20, 35, 50])):
        for sign in ((1.,) if tilt == 0 else (1., -1.)):
            if bad_grasp(ctx, arm, sign * float(tilt)):
                continue
            for c in (block.get('closings') or closing_candidates(ctx, arm, block['yaw'])):
                G = down_pose(ctx, [*block['xy'], grasp_z(ctx, block)], c, sign * float(tilt))
                if tilt and float(G[:2, 0] @ outward) < 0:
                    continue
                if tilt and block.get('lean_to') is not None and \
                        float(G[:2, 0] @ np.asarray(block['lean_to'], float)) < -.1 * np.linalg.norm(G[:2, 0]):
                    continue
                for _ in range(5):
                    if hand_clear(ctx, arm, G, floor):
                        break
                    G[2, 3] += .004
                pre = G.copy()
                pre[:3, 3] = G[:3, 3] - G[:3, 0] * (pre_h + block['top_z'] - G[2, 3])
                try:
                    q_pre = solve_q(ctx, arm, pre)
                    qs_down = cart_qs(ctx, arm, pre, G, q_pre)
                except IKFailure:
                    continue
                if collides(ctx, arm, [q_pre] + qs_down, obstacles_except(ctx, block.get('color'))):
                    continue
                yield dict(closing=c, tilt=sign * float(tilt), grasp=G, pre=pre, q_pre=q_pre, qs_down=qs_down,
                           color=block.get('color'))


def plan_pick(ctx, arm, block):
    return next(plan_picks(ctx, arm, block), None)


def place_tcp(ctx, target, grasp_info, R):
    """TCP pose that puts the held block's bottom just above ``target`` top, centred in xy."""
    p = ctx.params.get('place', {})
    z = target['top_z'] + grasp_info['bottom_offset'] + float(target.get('gap', p.get('release_gap', .006)))
    xy = np.asarray(target['xy'], float) + np.asarray(grasp_info['xy_offset'], float)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [xy[0], xy[1], z]
    return T


def perp_deltas(target, R_grasp):
    """Wrist yaw changes that turn the closing axis (column 1) parallel to target['perp'] (either sign),
    smallest turn first, each with +-8 deg variants. None when the target has no closing constraint."""
    n = target.get('perp')
    if n is None:
        return None
    cur = np.degrees(np.arctan2(R_grasp[1, 1], R_grasp[0, 1]))
    want = np.degrees(np.arctan2(n[1], n[0]))
    out = []
    for base in (want, want + 180.):
        d = (base - cur + 180.) % 360. - 180.
        out.append(d)
    out.sort(key=abs)
    tol = float(target.get('perp_tol_deg', 8.))
    return [out[0], out[1], out[0] + tol, out[0] - tol, out[1] + tol, out[1] - tol]


def rot_z(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0.], [np.sin(t), np.cos(t), 0.], [0., 0., 1.]])


def carry_plan(ctx, arm, mover, target, R_grasp, grasp_tcp, info, obstacles_top, q_grasp, deltas=None):
    """Cartesian carry: straight up to travel height, straight across (wrist yawing; a cube is
    symmetric) to above the target, straight down to the release pose. Travel height puts the carried
    bottom ``clearance`` above the highest observed block top; clearances are tried highest first.
    Every piece is solved here (joint limits, no branch jumps); returns the joint lists or None."""
    p = ctx.params.get('place', {})
    grasp_tcp = np.asarray(grasp_tcp, float)
    for clear in p.get('carry_clearances', [.055, .045, .035]):
        travel = max(obstacles_top, target['top_z']) + float(clear) + info['bottom_offset']
        lift = grasp_tcp.copy()
        lift[2, 3] = max(travel, lift[2, 3] + .03)
        try:
            qs_lift = cart_qs(ctx, arm, grasp_tcp, lift, q_grasp)
        except IKFailure:
            continue
        for delta in (deltas or perp_deltas(target, R_grasp) or p.get('yaw_deltas', [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180])):
            R = rot_z(float(delta)) @ R_grasp
            off = rot_z(float(delta))[:2, :2] @ np.asarray(info['xy_offset'], float)
            T_place = place_tcp(ctx, target, dict(info, xy_offset=off.tolist()), R)
            above = T_place.copy()
            above[2, 3] = lift[2, 3]
            if get_chain(ctx, arm) is not None:
                if _dls(ctx, arm, above, qs_lift[-1]) is None:
                    continue
            elif not (ik_ok(ctx, arm, above) and ik_ok(ctx, arm, T_place)):
                continue
            try:
                tr = ctx.params.get('transit', {})
                with with_params(ctx, {'cart.step': tr.get('carry_cart_step'), 'cart.rot_step_deg': tr.get('carry_rot_step_deg')}):
                    qs_move = cart_qs(ctx, arm, lift, above, qs_lift[-1])
                qs_down = cart_qs(ctx, arm, above, T_place, qs_move[-1])
            except IKFailure:
                continue
            if collides(ctx, arm, qs_lift + qs_move, obstacles_except(ctx, mover.get('color'))) or \
                    collides(ctx, arm, qs_down, obstacles_except(ctx, mover.get('color'), near_xy=target['xy'])):
                continue
            return dict(lift=lift, above=above, place=T_place, yaw_delta=float(delta), clearance=float(clear),
                        qs_lift=qs_lift, qs_move=qs_move, qs_down=qs_down)
    return None


def nominal_info(plan, block):
    return dict(bottom_offset=float(plan['grasp'][2, 3] - block['bottom_z']), xy_offset=[0., 0.])


def arms_by_distance(ctx, xy):
    sk = _sk(ctx)
    return sorted(sk.io.arms, key=lambda a: np.linalg.norm(sk.io.base_transform(a)[:3, 3][:2] - np.asarray(xy)))


def choose_arm(ctx, block, target, obstacles_top, tilts=None, arms=None):
    """Arm whose pick AND full carry onto target solve (nearest base first). Returns (arm, plan, carry)
    or (None, None, None)."""
    why = {}
    n_max = int(ctx.facts.get('pick_plans_cap') or ctx.params.get('max_pick_plans', 12))
    sk = _sk(ctx)

    def reach_need(a):
        b = np.asarray(sk.io.base_transform(a))[:2, 3]
        return max(np.linalg.norm(b - np.asarray(block['xy'], float)), np.linalg.norm(b - np.asarray(target['xy'], float)))
    for arm in sorted(arms if arms is not None else sk.io.arms, key=reach_need):
        why[arm] = 'no_pick'
        for k, plan in enumerate(plan_picks(ctx, arm, block, tilts)):
            if k >= n_max:
                break
            carry = carry_plan(ctx, arm, block, target, plan['grasp'][:3, :3], plan['grasp'],
                               nominal_info(plan, block), obstacles_top, plan['qs_down'][-1])
            if carry is not None:
                return arm, plan, carry
            why[arm] = f'no_carry_{k + 1}'
    ctx.facts['choose_arm_why'] = why
    return None, None, None


def seg_dist(a, b, c):
    a, b, c = (np.asarray(v, float) for v in (a, b, c))
    ab = b - a
    t = float(np.clip((c - a) @ ab / max(ab @ ab, 1e-12), 0., 1.))
    return float(np.linalg.norm(a + t * ab - c))


def relay_top(ctx, mover, xy, obstacles_top, low_top, pegs):
    if low_top is None or not pegs:
        return obstacles_top
    m = float(ctx.params.get('relay', {}).get('low_peg_margin', .06))
    if all(seg_dist(mover['xy'], xy, pg) >= m for pg in pegs):
        return min(obstacles_top, low_top)
    return obstacles_top


def relay_spot(ctx, mover, target, blocks, obstacles_top, tilts_b=None, arms_b=None, low_top=None, pegs=None):
    """Table spot between mover and target where arm A can put the mover and arm B can pick it there
    and stack it onto target. Returns (A, B, spot) or None."""
    p = ctx.params.get('relay', {})
    sk = _sk(ctx)
    a_mov = np.asarray(mover['xy'], float)
    a_tgt = np.asarray(target['xy'], float)
    others = [np.asarray(b['xy'], float) for b in blocks]
    min_sep = float(p.get('min_separation', .07))
    table = dict(top_z=mover['bottom_z'])
    spots = []
    for f in p.get('fractions', [.5, .4, .6, .3, .7, 1.5, 1.7, 1.3]):
        for dy in p.get('offsets_y', [0., .05, -.05, .1, -.1]):
            xy = a_mov + f * (a_tgt - a_mov) + [0., dy]
            if all(np.linalg.norm(xy - o) >= min_sep for o in others):
                spots.append(xy)
    spots = spots[:int(p.get('max_spots', 20))]
    grid = p.get('grid')
    if grid:
        g = [np.asarray([x, y]) for x in np.arange(*grid['x']) for y in grid['y']]
        g = [xy for xy in g if all(np.linalg.norm(xy - o) >= min_sep for o in others)
             and np.linalg.norm(xy - a_tgt) >= min_sep and not any(np.allclose(xy, s0) for s0 in spots)]
        g.sort(key=lambda xy: float(np.linalg.norm(xy - a_tgt)))
        spots += g[:int(grid.get('max', 16))]
    a_deltas = [float(d) for d in p.get('a_deltas', [0, 18, -18, 30, -30, 54, -54, 90, -90, 126, -126, 162, 180])]
    star = mover.get('sym') is not None
    n_turns = int(p.get('star_turns', 2)) if star else 1
    period = 36. if star else 360.
    why = dict(a_pick=0, a_carry=0, b_fail=0)
    ctx.facts.pop('relay_delta', None)
    for A in arms_by_distance(ctx, mover['xy']):
        deadline = time.monotonic() + float(p.get('wall_s', 60)) / 2
        plan = plan_pick(ctx, A, mover)
        if plan is None:
            why['a_pick'] += 1
            continue
        same_ok = tilts_b is not None and p.get('same_arm', True)
        for B in sorted(sk.io.arms, key=lambda b: b == A):
            if B == A and not same_ok:
                continue
            if arms_b is not None and B not in arms_b:
                continue
            for xy in spots:
                if time.monotonic() > deadline:
                    ctx.log('relay_search_deadline', arm=A, why=why)
                    break
                tgt = dict(table, xy=xy.tolist())
                tried = []
                for d in a_deltas:
                    if len(tried) >= n_turns:
                        break
                    ca = carry_plan(ctx, A, mover, tgt, plan['grasp'][:3, :3], plan['grasp'],
                                    nominal_info(plan, mover), relay_top(ctx, mover, xy, obstacles_top, low_top, pegs),
                                    plan['qs_down'][-1], deltas=[d])
                    if ca is None:
                        continue
                    if any(abs(((d - t) + period / 2) % period - period / 2) < 6. for t in tried):
                        continue
                    tried.append(d)
                    moved = dict(mover, xy=xy.tolist(), yaw=float(mover.get('yaw', 0.)) + d)
                    if mover.get('closings'):
                        moved['closings'] = [float((c + d) % 360.) for c in mover['closings']]
                    for k, planB in enumerate(plan_picks(ctx, B, moved, tilts_b)):
                        if k >= int(ctx.params.get('max_pick_plans', 12)):
                            break
                        if carry_plan(ctx, B, moved, target, planB['grasp'][:3, :3], planB['grasp'],
                                      nominal_info(planB, moved), obstacles_top, planB['qs_down'][-1]) is not None:
                            ctx.facts['relay_delta'] = float(d)
                            return A, B, xy.tolist()
                    why['b_fail'] += 1
                if not tried:
                    why['a_carry'] += 1
    ctx.log('relay_none', why=why)
    return None


def open_hand(ctx, arm, n=None):
    return grip_settle(ctx, arm, 1, n or int(ctx.params.get('open_settle_actions', 6)))


def grip_settle(ctx, arm, grip, n):
    sk = _sk(ctx)
    ad = ctx.params.get('adaptive_settle') or {}
    if not ad.get('enabled'):
        return sk._hold(arm, grip, n)
    nmin, tol, need = int(ad.get('min', 3)), float(ad.get('tol', .0003)), int(ad.get('still', 2))
    moved_min = float(ad.get('moved', .002))
    sk.io.g[arm] = grip
    f0 = prev = float(np.sum(sk.io.fingers(arm)))
    used, still = 0, 0
    for _ in range(int(n)):
        sk._guard()
        sk.io.step()
        used += 1
        f = float(np.sum(sk.io.fingers(arm)))
        still = still + 1 if abs(f - prev) < tol else 0
        prev = f
        if used >= nmin and still >= need and abs(f - f0) > moved_min:
            break
    ctx.log('grip_settle', arm=arm, grip=grip, used=used, n=int(n), moved_mm=round((prev - f0) * 1000, 1))
    return used


def go_home(ctx):
    sk, used = _sk(ctx), 0
    for a in sk.io.arms:
        sk.io.g[a] = 1
    for _ in range(3):
        r = sk.home()
        used += r.actions
        far = max(float(np.max(np.abs(sk.home_q[a] - sk.io.joints(a)))) for a in sk.io.arms)
        if far < sk.p['home_tol'] or r.actions == 0:
            break
    return used


def home_arm(ctx, arm):
    sk = _sk(ctx)
    bg_cancel(ctx, arm)
    sk.io.g[arm] = 1
    step0 = sk.p['home_joint_step']
    sk.p['home_joint_step'] = float(ctx.params.get('idle_home_step', step0))
    try:
        r = sk.home(arm)
    finally:
        sk.p['home_joint_step'] = step0
    return r.actions


def lift_away(ctx, arm, heights=(.06, .04, .02)):
    """Straight up by the first height in ``heights`` that solves; 0 actions if none does."""
    sk = _sk(ctx)
    T0 = np.asarray(sk.io.tcp(arm), float)
    for h in heights:
        T = T0.copy()
        T[2, 3] += float(h)
        try:
            qs = cart_qs(ctx, arm, T0, T, sk.io.joints(arm))
            return run_qs(ctx, arm, qs, sk.io.g[arm], max_actions=15)
        except IKFailure:
            continue
    return 0


def _install_bg(ctx):
    io = _sk(ctx).io
    st = ctx.facts.get('_bg')
    if st is not None:
        return st
    st = ctx.facts['_bg'] = dict(goals={}, last={})
    orig = io.step

    def step(*a, **k):
        for arm in list(st['goals']):
            goal = st['goals'][arm]
            lastq = st['last'].get(arm)
            if lastq is not None and float(np.max(np.abs(np.asarray(io.q[arm], float) - lastq))) > 1e-9:
                st['goals'].pop(arm, None)
                st['last'].pop(arm, None)
                continue
            cur = np.asarray(io.joints(arm), float)
            d = goal['q'] - cur
            e = float(np.max(np.abs(d)))
            if e < goal['tol']:
                st['goals'].pop(arm, None)
                st['last'].pop(arm, None)
                continue
            q = cur + d * min(1., goal['step'] / max(e, 1e-12))
            io.q[arm] = q
            io.g[arm] = goal['grip']
            st['last'][arm] = np.asarray(q, float).copy()
        return orig(*a, **k)
    io.step = step
    return st


def bg_cancel(ctx, arm):
    st = ctx.facts.get('_bg')
    if st:
        st['goals'].pop(arm, None)
        st['last'].pop(arm, None)


def bg_pending(ctx, arm):
    st = ctx.facts.get('_bg')
    return bool(st and arm in st['goals'])


def bg_home(ctx, arm):
    sk = _sk(ctx)
    st = _install_bg(ctx)
    st['goals'][arm] = dict(q=np.asarray(sk.home_q[arm], float), step=float(ctx.params.get('idle_home_step', .16)),
                            tol=float(sk.p['home_tol']), grip=1)
    st['last'].pop(arm, None)


def clear_other_arm(ctx, arm):
    """Send the other arm home (after a short straight lift) when it is away from its start joints, so the working arm cannot hit it; the two arms share the middle of the table."""
    sk = _sk(ctx)
    used = 0
    bg_cancel(ctx, arm)
    for other in sk.io.arms:
        if other == arm:
            continue
        if bg_pending(ctx, other):
            continue
        if float(np.max(np.abs(sk.home_q[other] - sk.io.joints(other)))) > float(ctx.params.get('other_arm_home_tol', .15)):
            if ctx.params.get('bg_home', True):
                z = float(sk.io.tcp(other)[2, 3])
                floor = float(ctx.facts.get('bg_floor_z', ctx.facts.get('table_z', .74) + .16))
                if z < floor:
                    used += lift_away(ctx, other, (max(.02, floor - z + .01), .04, .02))
                bg_home(ctx, other)
            else:
                used += lift_away(ctx, other, (.04, .02))
                used += home_arm(ctx, other)
    return used


def with_params(ctx, over):
    """Context helper: temporarily override (possibly nested 'cart.step') ctx.params keys."""
    class _C:
        def __enter__(self_):
            self_.saved = []
            for k, v in over.items():
                if v is None:
                    continue
                d, key = ctx.params, k
                if '.' in k:
                    a, key = k.split('.', 1)
                    d = ctx.params.setdefault(a, {})
                self_.saved.append((d, key, d.get(key, _MISSING)))
                d[key] = v

        def __exit__(self_, *exc):
            for d, key, old in reversed(self_.saved):
                if old is _MISSING:
                    d.pop(key, None)
                else:
                    d[key] = old
            return False
    return _C()


_MISSING = object()


def approach(ctx, arm, plan, obstacles_top):
    """Move the open hand to the pre-grasp pose without sweeping through blocks: straight up to a safe
    height (above every observed block top), straight across, straight down to the pre pose; the
    descent is then re-solved from the configuration actually reached. Falls back to a joint-space
    move when that Cartesian route does not solve (e.g. first move from the start pose)."""
    sk = _sk(ctx)
    p = ctx.params.get('approach', {})
    cur = np.asarray(sk.io.tcp(arm), float)
    pre = np.asarray(plan['pre'], float)
    up_z = max(cur[2, 3], pre[2, 3], obstacles_top + float(p.get('safe_above_top', .07)))
    if float(np.linalg.norm(cur[:2, 3] - pre[:2, 3])) < float(p.get('direct_xy', .03)):
        up_z = cur[2, 3]
    A = cur.copy()
    A[2, 3] = up_z
    B = pre.copy()
    B[2, 3] = up_z
    qs = None
    fast = ctx.params.get('transit', {})
    fast_over = {'cart.step': fast.get('cart_step'), 'cart.rot_step_deg': fast.get('rot_step_deg')}
    n_fast = 0
    for extra in p.get('extra_heights', [0., .05]):
        A[2, 3] = B[2, 3] = up_z + float(extra)
        try:
            q = np.asarray(sk.io.joints(arm), float)
            route, nf = [], 0
            for si, (T0, T1) in enumerate(((cur, A), (A, B), (B, pre))):
                if float(np.linalg.norm(T1[:3, 3] - T0[:3, 3])) < 1e-4 and np.allclose(T0[:3, :3], T1[:3, :3]):
                    continue
                if si < 2:
                    with with_params(ctx, fast_over):
                        seg = cart_qs(ctx, arm, T0, T1, q)
                    nf += len(seg)
                else:
                    seg = cart_qs(ctx, arm, T0, T1, q)
                route += seg
                q = seg[-1]
        except IKFailure as exc:
            ctx.log('approach_cartesian_unavailable', arm=arm, extra=extra, diagnostics=exc.diagnostics)
            continue
        if collides(ctx, arm, route, obstacles_except(ctx, plan.get('color'))):
            ctx.log('approach_route_collides', arm=arm, extra=extra)
            if qs is None:
                qs, n_fast = route, nf
            continue
        qs, n_fast = route, nf
        break
    amax = int(ctx.params.get('approach_max_actions', 70))
    jfast = fast.get('joint_step')
    if qs:
        if 0 < n_fast < len(qs):
            with with_params(ctx, {'joint_step': jfast}):
                run_qs(ctx, arm, qs[:n_fast], 1, max_actions=amax, mid_tol=float(fast.get('mid_tol', .05)),
                       last_tol=float(fast.get('mid_tol', .05)))
            run_qs(ctx, arm, qs[n_fast:], 1, T_final=pre, max_actions=amax)
        else:
            run_qs(ctx, arm, qs, 1, T_final=pre, max_actions=amax)
    else:
        with with_params(ctx, {'joint_step': jfast}):
            servo_q(ctx, arm, plan['q_pre'], 1, max_actions=amax, tol=float(fast.get('mid_tol', .05)))
        servo_q(ctx, arm, plan['q_pre'], 1, max_actions=amax, T=pre)
    plan['qs_down'] = cart_qs(ctx, arm, pre, plan['grasp'], sk.io.joints(arm))


