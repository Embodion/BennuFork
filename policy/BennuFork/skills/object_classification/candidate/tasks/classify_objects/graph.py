from __future__ import annotations

import itertools
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, BudgetExhausted, EvidenceUnavailable, Graph, Node, NodeResult
from agraph.vendor.perception_geometry import backproject, infer_geometry, project
from agraph.vendor.robot_io import IKFailure, MotionFailure
from tasks.classify_objects.kin import Kin

TASK_ID = 'classify_objects'
ARMS = ('left', 'right')

PLAN_SCHEMA = {'required': ['baskets', 'objects']}
FINAL_SCHEMA = {'required': ['remaining']}


class Motion:
    """Joint-interpolated motion on top of RobotIO. One IK solve per Cartesian waypoint (not per action)."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.io = ctx.skills.io
        self.p = ctx.params['motion']
        self.home_q = {a: np.asarray(q, float).copy() for a, q in ctx.skills.home_q.items()}

    def guard(self):
        if self.io.stopped or self.io.action_count >= self.io.action_limit:
            raise BudgetExhausted()

    def tick(self):
        self.guard()
        self.io.step()

    def limits(self, arm):
        lim = getattr(self, '_limits', {})
        if arm not in lim:
            names = list(self.io.arms[arm].arm_joints_name)
            lo, hi = np.full(len(names), -np.inf), np.full(len(names), np.inf)
            for j in self.io._trees[arm].findall('joint'):
                if j.get('name') in names and j.find('limit') is not None:
                    k = names.index(j.get('name'))
                    lo[k], hi[k] = float(j.find('limit').get('lower')), float(j.find('limit').get('upper'))
            for k, (l, h) in (self.p.get('joint_lim_override') or {}).items():
                lo[int(k)], hi[int(k)] = max(lo[int(k)], float(l)), min(hi[int(k)], float(h))
            lim[arm] = (lo, hi)
            self._limits = lim
        return lim[arm]

    def kin(self, arm):
        ks = getattr(self, '_kin', None)
        if ks is None:
            ks = self._kin = {}
            for a in ARMS:
                try:
                    k = Kin(self.io, a, *self.limits(a))
                    q = self.io.joints(a)
                    err = float(np.abs(k.fk(q) - self.io.tcp(a, q=q)).max())
                    ks[a] = k if err < 1e-3 else None
                    self.ctx.log('c_kin_ready', arm=a, fk_err=err, enabled=ks[a] is not None)
                except Exception as exc:
                    ks[a] = None
                    self.ctx.log('c_kin_ready', arm=a, enabled=False, error=f'{type(exc).__name__}: {exc}'[:200])
        k = ks.get(arm)
        if k is not None:
            k.min_joint_z = _table_z(self.ctx) + float(self.p['min_joint_above_table_m'])
        return k

    def local(self, arm, T, seed):
        k = self.kin(arm)
        if k is None:
            try:
                return self._native(arm, T, np.asarray(seed, float))
            except Exception:
                return None
        return k.ik(np.asarray(T, float), np.asarray(seed, float))

    def ik(self, arm, T, ref=None):
        """Local IK seeded from ``ref`` (default: measured joints) first, so consecutive waypoints stay on one
        branch. Fallback: native IK, each revolute joint moved to its 2*pi-equivalent nearest the reference
        when that stays inside the URDF limits (cuRobo returns 2*pi-shifted solutions on +-10 rad joints)."""
        ref = self.io.joints(arm) if ref is None else np.asarray(ref, float)
        q = self.local(arm, T, ref)
        if q is not None:
            return q
        if self.p.get('joint_lim_override'):
            q = self.local(arm, T, self.home_q[arm])
            if q is not None and float(np.max(np.abs(q - ref))) <= float(self.p['max_branch_jump_rad']):
                return q
        return self._native(arm, T, ref)

    def _native(self, arm, T, ref):
        res = self.io.solve(arm, T)
        q = np.asarray(res['joint_value'], float)
        wrapped = ref + (q - ref + np.pi) % (2 * np.pi) - np.pi
        try:
            lo, hi = self.limits(arm)
            ok = (wrapped >= lo) & (wrapped <= hi)
        except Exception:
            ok = np.zeros(len(q), bool)
        q = np.where(ok, wrapped, q)
        if self.p.get('joint_lim_override') and not bool(np.all(ok)):
            raise IKFailure(dict(reason='joint_limits', arm=arm, q=np.round(q, 3).tolist()))
        return q

    def try_ik(self, arm, T, tag='', ref=None):
        try:
            return self.ik(arm, T, ref=ref)
        except Exception as exc:
            self.n_reject = getattr(self, 'n_reject', 0) + 1
            if self.n_reject <= 40:
                diag = getattr(exc, 'diagnostics', None)
                self.ctx.log('c_ik_reject', arm=arm, tag=tag, error=type(exc).__name__,
                             diag={k: v for k, v in (diag or {}).items() if k != 'requested_tcp'} if isinstance(diag, dict)
                             else str(exc)[:200], xyz=np.round(np.asarray(T)[:3, 3], 4).tolist(),
                             approach=np.round(np.asarray(T)[:3, 0], 3).tolist())
            return None

    def drive(self, targets, grips=None, cap=None, settle=0):
        """Linear joint interpolation of every arm in ``targets`` at once (one action per step)."""
        cap = float(cap or self.p['free_cap_rad'])
        q0 = {a: np.asarray(self.io.q[a], float).copy() for a in targets}
        if grips:
            for a, g in grips.items():
                self.io.g[a] = g
        dmax = max(float(np.max(np.abs(np.asarray(targets[a]) - q0[a]))) for a in targets)
        n = int(math.ceil(dmax / cap)) if dmax > 1e-4 else 0
        used = 0
        for k in range(1, n + 1):
            for a in targets:
                self.io.q[a] = q0[a] + (np.asarray(targets[a]) - q0[a]) * k / n
            self.tick()
            used += 1
        tol = float(self.p['settle_tol_rad'])
        for _ in range(int(settle)):
            if all(float(np.max(np.abs(self.io.joints(a) - np.asarray(targets[a])))) < tol for a in targets):
                break
            self.tick()
            used += 1
        return used

    def hold(self, n, grips=None):
        if grips:
            for a, g in grips.items():
                self.io.g[a] = g
        for _ in range(int(n)):
            self.tick()
        return int(n)

    def cart(self, arm, T_goal, grip, cap=None, settle=None, step_m=None):
        """Straight-line TCP path (position lerp + rotation slerp), IK at each waypoint."""
        step_m = float(step_m or self.p['cart_step_m'])
        T0 = self.io.tcp(arm)
        p0, p1 = T0[:3, 3], np.asarray(T_goal, float)[:3, 3]
        rots = Rotation.from_matrix(np.stack([T0[:3, :3], np.asarray(T_goal)[:3, :3]]))
        ang = float((rots[1] * rots[0].inv()).magnitude())
        n = max(1, int(math.ceil(max(np.linalg.norm(p1 - p0) / step_m, ang / 0.25))))
        slerp = Slerp([0, 1], rots)
        settle = self.p['settle_actions'] if settle is None else settle
        qs, prev = [], self.io.joints(arm)
        for k in range(1, n + 1):
            W = np.eye(4)
            W[:3, :3] = slerp([k / n]).as_matrix()[0]
            W[:3, 3] = p0 + (p1 - p0) * k / n
            q = self.ik(arm, W, ref=prev)
            jump = float(np.max(np.abs(q - prev)))
            if jump > float(self.p['max_branch_jump_rad']):
                raise MotionFailure(dict(reason='ik_branch_jump', arm=arm, jump=jump, waypoint=k))
            qs.append(q)
            prev = q
        return self.follow(arm, qs, grip, cap=cap, settle=settle)

    def follow(self, arm, qs, grip, cap=None, settle=0):
        """Move along the joint polyline ``qs`` at ``cap`` rad/action (max-norm arc length), so many small
        waypoints do not cost one action each."""
        cap = float(cap or self.p['free_cap_rad'])
        pts = [np.asarray(self.io.q[arm], float)] + [np.asarray(q, float) for q in qs]
        seg = [float(np.max(np.abs(pts[i + 1] - pts[i]))) for i in range(len(pts) - 1)]
        total = float(sum(seg))
        self.io.g[arm] = grip
        n = int(math.ceil(total / cap)) if total > 1e-4 else 0
        used, i, acc = 0, 0, 0.
        for k in range(1, n + 1):
            s = total * k / n
            while i < len(seg) - 1 and acc + seg[i] < s - 1e-12:
                acc += seg[i]
                i += 1
            f = 1. if seg[i] < 1e-12 else min(1., max(0., (s - acc) / seg[i]))
            self.io.q[arm] = pts[i] + (pts[i + 1] - pts[i]) * f
            self.tick()
            used += 1
        if qs:
            self.io.q[arm] = np.asarray(qs[-1], float)
        tol = float(self.p['settle_tol_rad'])
        for _ in range(int(settle)):
            if not qs or float(np.max(np.abs(self.io.joints(arm) - np.asarray(qs[-1])))) < tol:
                break
            self.tick()
            used += 1
        return used

    def home(self, arms=ARMS, settle=None):
        targets = {a: self.home_q[a] for a in arms}
        return self.drive(targets, {a: 1 for a in arms}, cap=self.p['free_cap_rad'],
                          settle=self.p['settle_actions'] if settle is None else settle)


def _park_q(ctx, arm):
    return ctx.facts.get('park_q', {}).get(arm, _motion(ctx).home_q[arm])


def _park(ctx, arms=ARMS, settle=2):
    m = _motion(ctx)
    return m.drive({a: _park_q(ctx, a) for a in arms}, {a: 1 for a in arms}, cap=m.p['free_cap_rad'], settle=settle)


def _motion(ctx):
    m = ctx.facts.get('_motion')
    if m is None:
        m = ctx.facts['_motion'] = Motion(ctx)
    return m


def _pose(R, xyz):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def _table_z(ctx):
    return float(ctx.facts.get('table_z', ctx.params['table_z_default']))


_SAM2_DOWN = []
_SAM3_FRAME = {}


def _sam3_box_mask(ctx, frame, box):
    from agraph.local_ground import detect_by_phrase, sam3
    from tasks.classify_objects.local_plan import all_phrases
    key = frame['rgb_sha256']
    if key not in _SAM3_FRAME:
        _SAM3_FRAME.clear()
        res = detect_by_phrase(sam3(ctx.perception), frame['rgb'], all_phrases(), min_score=.05)
        _SAM3_FRAME[key] = [d for ds in res.values() for d in ds]
    x0, y0, x1, y1 = [float(v) for v in box]
    best, best_iou = None, .2
    for d in _SAM3_FRAME[key]:
        ys, xs = np.nonzero(d['mask'])
        if not len(xs):
            continue
        if float(np.mean((xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1))) < .6:
            continue
        bx0, by0, bx1, by1 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
        inter = max(0., min(x1, bx1) - max(x0, bx0)) * max(0., min(y1, by1) - max(y0, by0))
        iou = inter / max(1e-6, (x1 - x0) * (y1 - y0) + (bx1 - bx0) * (by1 - by0) - inter)
        if iou > best_iou:
            best, best_iou = d, iou
    if best is None:
        raise ValueError('no SAM3 mask in box')
    return best['mask'].astype(bool), max(float(best['score']), .5)


def _segment(ctx, frame, box, near=None, radius=None, zmax=None):
    """SAM on one pixel box of ``frame`` -> supported geometry, or None."""
    per = ctx.perception
    h, w = frame['depth'].shape
    box = np.clip(np.asarray(box, float), 0, [w, h, w, h])
    if box[2] - box[0] < 3 or box[3] - box[1] < 3:
        return None
    try:
        if _SAM2_DOWN:
            raise RuntimeError('sam2 unavailable earlier')
        mask, score, _ = per.segmenter.segment(frame['png'], frame['rgb_sha256'], box)
    except Exception as exc:
        _SAM2_DOWN.append(1)
        try:
            mask, score = _sam3_box_mask(ctx, frame, box)
        except EvidenceUnavailable:
            raise
        except Exception as exc2:
            ctx.log('c_segment_reject', reason='sam_error', error=f'{type(exc).__name__}: {exc}'[:120],
                    sam3=f'{type(exc2).__name__}: {exc2}'[:120])
            return None
    if mask.shape != frame['depth'].shape or score < 0.5 or int(mask.sum()) < 30:
        ctx.log('c_segment_reject', reason='sam', score=float(score), pixels=int(mask.sum()), box=box.tolist())
        return None
    K, T = np.asarray(frame['K']), np.asarray(frame['T_world_camera'])
    raw = per.exclude(backproject(frame['depth'], K, T, mask))
    tz = ctx.facts.get('table_z')
    fp = ctx.params['grasp'].get('flat_retry') or {}

    def cut(z_cut):
        cloud = raw
        if tz is not None and len(cloud):
            cloud = cloud[cloud[:, 2] > tz + z_cut]
        if near is not None and len(cloud):
            cloud = cloud[np.linalg.norm(cloud[:, :2] - np.asarray(near)[:2], axis=1) < radius]
            cloud = _off_baskets(ctx, cloud)
        if zmax is not None and len(cloud):
            cloud = cloud[cloud[:, 2] < zmax]
        return cloud
    cloud = cut(0.004)
    if len(cloud) < 30 and fp.get('enabled') and tz is not None:
        pad = int(fp.get('ring_px', 15))
        ring = np.zeros_like(mask)
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        ring[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)] = True
        ring &= ~mask
        rz = backproject(frame['depth'], K, T, ring)[:, 2]
        rz = rz[np.abs(rz - tz) < 0.05]
        if len(rz) > 50:
            local = float(np.percentile(rz, 30))
            low = cut(local - tz + 0.004) if local < tz else cloud
            ctx.log('c_flat_retry', points=int(len(cloud)), low_points=int(len(low)), local_table=local, tz=tz)
            if len(low) >= 30 and local < tz:
                g = _geometry(ctx, frame, low, mask, score)
                if g is not None:
                    dz = tz - local
                    for k in ('top_z', 'bottom_z', 'observed_bottom_z'):
                        g[k] = float(g[k]) + dz
                    g['center'] = [g['center'][0], g['center'][1], float(g['center'][2]) + dz]
                    g['flat_retry_dz'] = dz
                return g
    if len(cloud) < 30:
        ctx.log('c_segment_reject', reason='cloud', points=int(len(cloud)), pixels=int(mask.sum()), box=box.tolist())
        return None
    return _geometry(ctx, frame, cloud, mask, score)


def _geometry(ctx, frame, cloud, mask, score):
    per = ctx.perception
    K, T = np.asarray(frame['K']), np.asarray(frame['T_world_camera'])
    scene = backproject(frame['depth'], K, T, ~mask, stride=3)
    try:
        support = per._support(scene, cloud)
    except Exception:
        z = _table_z(ctx)
        support = dict(normal=[0., 0., 1.], d=-z, z_at_center=z, source='table_fallback')
    try:
        g = infer_geometry(cloud, support, supported=True)
    except ValueError:
        return None
    if g['height'] > 0.12 or max(g['length'], g['width']) > 0.30:
        ctx.log('c_segment_reject', reason='size', height=g['height'], length=g['length'], width=g['width'])
        return None
    g['sam_score'] = float(score)
    g['mask_pixels'] = int(mask.sum())
    return g


def _off_baskets(ctx, cloud):
    m = float(ctx.params['grasp']['basket_exclude_margin_m'])
    keep = np.ones(len(cloud), bool)
    for b in ctx.facts.get('baskets', {}).values():
        keep &= ~((np.abs(cloud[:, 0] - b['center'][0]) < b['extent'][0] / 2 + m)
                  & (np.abs(cloud[:, 1] - b['center'][1]) < b['extent'][1] / 2 + m))
    return cloud[keep]


def _relocate(ctx, item, stage, radius=None):
    """Re-find an object near its last estimate with SAM only (no semantic call): project a 3D box around
    the estimate into a fresh head frame. ``radius`` caps the search radius (relay legs: we know the drop)."""
    g = item['geom']
    c = np.asarray(g['center'], float)
    half = max(g['length'], g['width']) / 2 + 0.03
    if radius is not None:
        half = min(half, float(radius))
    tz = _table_z(ctx)
    top = tz + max(g['height'], 0.02) + 0.02
    corners = np.array([[c[0] + sx * half, c[1] + sy * half, z] for sx in (-1, 1) for sy in (-1, 1)
                        for z in (tz, top)])
    frame = ctx.perception._new_frame(stage)
    px = project(corners, np.asarray(frame['K']), np.asarray(frame['T_world_camera']))
    if len(px) < 8:
        return None
    box = [px[:, 0].min() - 3, px[:, 1].min() - 3, px[:, 0].max() + 3, px[:, 1].max() + 3]
    g_new = _segment(ctx, frame, box, near=c, radius=half + 0.02, zmax=top + 0.01)
    if g_new is not None:
        return g_new
    return _depth_relocate(ctx, frame, box, c, half + 0.02, top + 0.01)


def _depth_relocate(ctx, frame, box, c, radius, zmax):
    """Sensor-only fallback: depth points inside the pixel box, above the table, below ``zmax``, near the last
    estimate, robot-hand points removed; iteratively re-centred on the nearest cluster."""
    h, w = frame['depth'].shape
    x0, y0, x1, y1 = [int(round(v)) for v in np.clip(box, 0, [w, h, w, h])]
    mask = np.zeros((h, w), bool)
    mask[y0:y1, x0:x1] = True
    K, T = np.asarray(frame['K']), np.asarray(frame['T_world_camera'])
    cloud = ctx.perception.exclude(backproject(frame['depth'], K, T, mask))
    tz = _table_z(ctx)
    cloud = cloud[(cloud[:, 2] > tz + 0.006) & (cloud[:, 2] < zmax)]
    centre = np.asarray(c, float)[:2]
    cloud = cloud[np.linalg.norm(cloud[:, :2] - centre, axis=1) < radius]
    cloud = _off_baskets(ctx, cloud)
    cloud_c = cloud
    for r in (0.07, 0.06, 0.06):
        if len(cloud) < 30:
            break
        d = np.linalg.norm(cloud[:, :2] - centre, axis=1)
        near = cloud[d < r]
        if len(near) < 30:
            break
        centre = np.median(near[:, :2], axis=0)
        cloud_c = near
    if len(cloud) < 30 or len(cloud_c) < 30:
        ctx.log('c_segment_reject', reason='depth_fallback', points=int(len(cloud)))
        return None
    pix = np.zeros((h, w), bool)
    g = _geometry(ctx, frame, cloud_c, pix, 0.0)
    if g is not None:
        g['source'] = 'depth_fallback'
        ctx.log('c_depth_relocate', center=g['center'], top_z=g['top_z'], points=int(len(cloud_c)))
    return g


def _plan_prompt(instruction, w, h, feedback=''):
    text = (
        f'Task instruction: "{instruction}"\n'
        f'The attached RGB image ({w}x{h} px) is the robot head camera looking at a table with three baskets.\n'
        'Return JSON {"baskets": [{"color": str, "box_xyxy": [x0,y0,x1,y1]}], '
        '"objects": [{"name": str, "category": str, "box_xyxy": [x0,y0,x1,y1]}]}.\n'
        'baskets: the three baskets, tight pixel boxes.\n'
        'objects: EVERY loose object lying on the table outside the baskets, one entry per physical instance '
        '(identical items get separate entries), tight pixel boxes around the visible object. Include small, thin '
        'and partly occluded objects (pens, watches, wristbands); do not list robot parts or the baskets.\n'
        'category: group the objects by object TYPE into exactly three categories (one per basket). Each type '
        'normally has two or three instances; instances of one type may differ in colour or style (e.g. a black '
        'pen and a white pen are both pens; differently coloured watches/wristbands are both watches). Use short '
        'type names like "pen", "watch", "toy car", "camera", "figurine". JSON only.')
    if feedback:
        text += '\nYour previous answer was rejected: ' + feedback
    return text


def _final_prompt(instruction, cats, w, h):
    return (f'Task instruction: "{instruction}"\n'
            f'The attached RGB image ({w}x{h} px) is the robot head camera after the robot tried to sort the '
            'objects. The categories in use are: ' + ', '.join(cats) + '.\n'
            'List every object that is still lying on the TABLE outside all baskets (ignore objects inside '
            'baskets and robot parts). Return JSON {"remaining": [{"name": str, "category": one of the categories '
            'above, "box_xyxy": [x0,y0,x1,y1]}]}; {"remaining": []} if none. JSON only.')


def _sam3_detect(ctx):
    from agraph.local_ground import detect_by_phrase, sam3
    from tasks.classify_objects.local_plan import all_phrases
    client = sam3(ctx.perception)
    cache = {}

    def detect(rgb, phrases, min_score):
        if not cache:
            cache.update(detect_by_phrase(client, rgb, all_phrases(), min_score=.05))
        out = [d for ph in phrases for d in cache.get(ph, []) if d['score'] >= min_score]
        return sorted(out, key=lambda r: -r['score'])
    return detect


def _local_plan(ctx, frame):
    from tasks.classify_objects.local_plan import plan_answer
    ans, info = plan_answer(_sam3_detect(ctx), frame['rgb'], ctx.params.get('local_plan'))
    ctx.log('c_local_plan', **info, objects=[dict(cat=o['category'], box=[round(v) for v in o['box_xyxy']],
                                                  scores={k: round(v, 3) for k, v in o['scores'].items()})
                                             for o in ans['objects']])
    return ans, info


def _local_final(ctx, frame, cats):
    """Objects still on the table (SAM3 proposals outside the bins), each labelled with its best mapped category."""
    from tasks.classify_objects.local_plan import box_of, inventory
    _, objs = inventory(_sam3_detect(ctx), frame['rgb'], ctx.params.get('local_plan'))
    rem = []
    for o in objs:
        sc = {c: o['cat'].get(c, 0.) for c in cats}
        best = max(sc, key=sc.get) if sc else None
        if best is None or sc[best] < float((ctx.params.get('local_plan') or {}).get('final_min', .1)):
            continue
        rem.append(dict(name=best, category=best, box_xyxy=box_of(o['mask'])))
    return dict(remaining=rem)


def _boxes_ok(rows, key='box_xyxy'):
    out = []
    for r in rows if isinstance(rows, list) else []:
        try:
            b = [float(v) for v in r[key]]
            if len(b) == 4 and b[0] < b[2] and b[1] < b[3]:
                out.append(dict(r, box_xyxy=b))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _grasp_candidates(ctx, item, arm):
    p = ctx.params['grasp']
    io, sk = ctx.skills.io, ctx.skills
    g = item['geom']
    c = np.asarray(g['center'], float)
    tz = _table_z(ctx)
    top = float(g['top_z'])
    height = max(top - tz, 0.005)
    short = np.asarray(g['short_axis'], float)
    short[2] = 0
    short /= max(np.linalg.norm(short), 1e-9)
    base = io.base_transform(arm)[:3, 3]
    z = top - min(float(p['depth_below_top_m']), float(p['max_depth_frac']) * height)
    z = max(z, tz + float(p['min_tcp_above_table_m']))
    out = []
    for tilt in p['tilts_deg']:
        for sgn in (1, -1):
            closing = sgn * short
            lean = np.cross(closing, [0., 0., 1.])
            if float(lean[:2] @ (c[:2] - base[:2])) < 0:
                lean = -lean
            R = sk._down_frame(closing, float(tilt), long_axis=lean)
            T = _pose(R, [c[0], c[1], z])
            try:
                lift = tz + float(p['hand_table_clearance_m']) - io.hand_min_z(arm, T)
            except Exception:
                lift = 0.
            if lift > 0:
                T[2, 3] += lift
            pre = T.copy()
            pre[:3, 3] -= R[:, 0] * float(p['pregrasp_dist_m'])
            out.append(dict(tilt=float(tilt), sign=sgn, T=T, pre=pre))
    return out


def _feasible_grasp(ctx, item, arm, skip=(), prefer=None, seed=None):
    """First grasp candidate whose pregrasp and straight descent are IK-feasible on one joint branch."""
    m = _motion(ctx)
    seed = ctx.skills.io.joints(arm) if seed is None else np.asarray(seed, float)
    cands = _grasp_candidates(ctx, item, arm)
    if prefer is not None:
        cands.sort(key=lambda c: (c['tilt'], c['sign']) != tuple(prefer))
    for cand in cands:
        if (cand['tilt'], cand['sign']) in skip:
            continue
        q_pre = m.try_ik(arm, cand['pre'], tag=f'pre_{item["id"]}_{cand["tilt"]}', ref=seed)
        if q_pre is None:
            continue
        down = _plan_path(ctx, arm, q_pre, cand['pre'], [cand['T']])
        if down is None:
            continue
        cand['q_pre'], cand['q_grasp'] = q_pre, down[0][-1]
        return cand
    return None


def _hang(ctx, it):
    """How far the held object may reach below the TCP."""
    rp = ctx.params['release']
    h = it['bottom_offset'] + 0.01
    L, W = float(it.get('length0', 0.)), float(it.get('width0', 1.))
    if W > 1e-6 and L / W >= float(rp['elongated_ratio']):
        h = max(h, float(rp['hang_frac']) * L)
    return h


def _release_xy(ctx, basket, arm):
    r = ctx.params['release']
    x, y = basket['center'][0], basket['center'][1] + float(r['y_offset_m'])
    if basket['slot'] == 'M':
        x += -float(r['center_basket_x_offset_m']) if arm == 'left' else float(r['center_basket_x_offset_m'])
    else:
        x += float(r['side_basket_x_offset_m'][arm])
        x += -float(r['side_divider_offset_m']) if arm == 'left' else float(r['side_divider_offset_m'])
    return np.array([x, y])


def _sym(R):
    """The same parallel-gripper pose rotated by pi about the approach axis (joint6 +- pi)."""
    R = np.asarray(R, float).copy()
    R[:, 1:] *= -1
    return R


def _release_rotations(ctx, arm, xy):
    """Hand pitched forward along the arm's radial direction (demo keyframes: the hand is pitched forward over
    the far baskets), closing axis horizontal and perpendicular to it; both jaw signs (pi-symmetric pairs)."""
    base = ctx.skills.io.base_transform(arm)[:3, 3]
    u = np.r_[np.asarray(xy, float)[:2] - base[:2], 0.]
    u /= max(np.linalg.norm(u), 1e-9)
    c = np.cross(u, [0., 0., 1.])
    out = []
    for tilt in ctx.params['release']['pitch_deg']:
        for sgn in (1, -1):
            out.append(ctx.skills._down_frame(sgn * c, float(tilt), long_axis=u))
    return out


def _release_cands(ctx, arm, xy, R_hold):
    """Held rotation and its pi-symmetric twin first, then the forward-pitch fan sorted by rotation from the
    held one (smallest wrist motion first)."""
    fan = _release_rotations(ctx, arm, xy)
    if R_hold is None:
        return fan
    Rh = Rotation.from_matrix(R_hold)
    fan.sort(key=lambda R: float((Rotation.from_matrix(R) * Rh.inv()).magnitude()))
    return [np.asarray(R_hold, float), _sym(R_hold)] + fan


def _rim_clear(ctx, bottom_offset):
    """Waypoint test: while the TCP is over (or near) a basket the held object's bottom stays above its rim."""
    bs = list(ctx.facts.get('baskets', {}).values())
    margin = float(ctx.params['carry']['rim_xy_margin_m'])
    gap = float(ctx.params['carry']['rim_z_clear_m'])

    def ok(p):
        for b in bs:
            if (abs(p[0] - b['center'][0]) < b['extent'][0] / 2 + margin
                    and abs(p[1] - b['center'][1]) < b['extent'][1] / 2 + margin
                    and p[2] - bottom_offset < b['top_z'] + gap):
                return False
        return True
    return ok


def _plan_path(ctx, arm, q0, T0, poses, ok=None):
    """Joint waypoints along straight TCP segments through ``poses`` (lerp + slerp), every waypoint solved by
    local IK seeded from the previous one. Returns (qs, travel_rad) or None (no IK, branch jump, ``ok`` false)."""
    m = _motion(ctx)
    cp = ctx.params['carry']
    jump_max = float(cp['path_jump_rad'])
    qs, prev, Tp = [], np.asarray(q0, float), np.asarray(T0, float)
    travel = 0.
    for Tg in poses:
        Tg = np.asarray(Tg, float)
        p0, p1 = Tp[:3, 3], Tg[:3, 3]
        rots = Rotation.from_matrix(np.stack([Tp[:3, :3], Tg[:3, :3]]))
        ang = float((rots[1] * rots[0].inv()).magnitude())
        n = max(1, int(math.ceil(max(np.linalg.norm(p1 - p0) / float(cp['plan_step_m']),
                                     ang / float(cp['plan_step_rad'])))))
        sl = Slerp([0, 1], rots)
        for k in range(1, n + 1):
            p = p0 + (p1 - p0) * k / n
            if ok is not None and not ok(p):
                return None
            q = m.local(arm, _pose(sl([k / n]).as_matrix()[0], p), prev)
            if q is None:
                return None
            d = float(np.max(np.abs(q - prev)))
            if d > jump_max:
                return None
            travel += d
            qs.append(q)
            prev = q
        Tp = Tg
    return qs, travel


def _plan_carry(ctx, arm, q0, T0, xy, z_rel, R_cands, bottom_offset, first=False):
    """Whole carry as joint waypoints from the lifted grasp (q0, T0) to the release pose, over release
    rotations x transit heights x path shapes (lift-then-travel, or diagonal). Minimum joint travel wins
    (fewest actions); ``first`` returns the first feasible plan (feasibility screening)."""
    cp = ctx.params['carry']
    tz = _table_z(ctx)
    T0 = np.asarray(T0, float)
    ok = _rim_clear(ctx, bottom_offset)
    transits = sorted({round(max(tz + float(h), z_rel + float(cp['min_clear_above_rim_m'])), 4)
                       for h in cp['transit_options_m']}, reverse=True)
    best = None
    for R in R_cands:
        for zt in transits:
            top = max(zt, float(T0[2, 3]))
            mid_xy = T0[:2, 3] + (np.asarray(xy) - T0[:2, 3]) * 0.5
            R_mid = Slerp([0, 1], Rotation.from_matrix(np.stack([T0[:3, :3], R])))([0.5]).as_matrix()[0]
            shapes = (
                ('diag', [_pose(R_mid, [mid_xy[0], mid_xy[1], zt]), _pose(R, [xy[0], xy[1], zt]),
                          _pose(R, [xy[0], xy[1], z_rel])]),
                ('lift', [_pose(T0[:3, :3], [T0[0, 3], T0[1, 3], top]), _pose(R, [xy[0], xy[1], zt]),
                          _pose(R, [xy[0], xy[1], z_rel])]),
            )
            for name, poses in shapes:
                res = _plan_path(ctx, arm, q0, T0, poses, ok=ok)
                if res is None:
                    continue
                plan = dict(qs=res[0], travel=res[1], R=R, transit=zt, shape=name)
                if first:
                    return plan
                if best is None or plan['travel'] < best['travel']:
                    best = plan
    return best


def _lifted(ctx, T):
    up = np.asarray(T, float).copy()
    up[2, 3] += float(ctx.params['grasp']['lift_m'])
    return up


def _arm_routes(ctx, it, arm, slots, routes):
    """Whole grasp->lift->carry->release screening for one arm and the given basket slots (first feasible
    plan per slot, local IK from the park pose / natural seeds). Fills ``routes[(arm, slot)] = (tilt, sign)``;
    returns True if some grasp is feasible."""
    m = _motion(ctx)
    baskets = ctx.facts['baskets']
    deliver = ctx.facts.get('deliver_ok', {})
    seeds = _seeds(ctx, arm)
    grasp_ok = False
    for cand in _grasp_candidates(ctx, it, arm):
        q_pre = next((q for q in (m.local(arm, cand['pre'], sd) for sd in seeds) if q is not None), None)
        if q_pre is None:
            continue
        down = _plan_path(ctx, arm, q_pre, cand['pre'], [cand['T']])
        if down is None:
            continue
        up = _lifted(ctx, cand['T'])
        lift = _plan_path(ctx, arm, down[0][-1], cand['T'], [up])
        if lift is None:
            continue
        grasp_ok = True
        bo = max(float(cand['T'][2, 3]) - _table_z(ctx), 0.005)
        for slot in slots:
            if (arm, slot) in routes or not deliver.get((arm, slot), True):
                continue
            b = baskets[slot]
            xy = _release_xy(ctx, b, arm)
            z_rel = b['top_z'] + bo + 0.01 + float(ctx.params['release']['above_rim_m'])
            plan = _plan_carry(ctx, arm, lift[0][-1], up, xy, z_rel,
                               _release_cands(ctx, arm, xy, cand['T'][:3, :3]), bo, first=True)
            if plan is not None:
                routes[(arm, slot)] = (cand['tilt'], cand['sign'])
        if all((arm, s) in routes or not deliver.get((arm, s), True) for s in slots):
            break
    return grasp_ok


def _item_routes(ctx, it):
    """Per arm: grasp feasible? per (arm, basket slot): a whole grasp->lift->carry->release joint path exists."""
    x = it['geom']['center'][0]
    own = 'left' if x < 0 else 'right'
    arms = [own] + ([a for a in ARMS if a != own]
                    if abs(x) <= float(ctx.params['plan']['cross_reach_max_abs_x_m']) else [])
    routes, grasp_arms = {}, []
    for arm in arms:
        if _arm_routes(ctx, it, arm, list(ctx.facts['baskets']), routes):
            grasp_arms.append(arm)
    it['grasp_arms'], it['routes'] = grasp_arms, routes
    return routes


def _seeds(ctx, arm):
    m = _motion(ctx)
    out = [_park_q(ctx, arm), m.home_q[arm]]
    out += [np.asarray(q, float) for q in ctx.params['motion']['natural_seeds']]
    return out


def _deliver_feasible(ctx, arm, basket, bottom_offset=0.03):
    """Release pose reachable for this arm/basket with some fan rotation (local IK from a few natural seeds;
    no native calls). Gates the per-item whole-path screening and relay legs."""
    m = _motion(ctx)
    xy = _release_xy(ctx, basket, arm)
    z = basket['top_z'] + bottom_offset + float(ctx.params['release']['above_rim_m'])
    for R in _release_rotations(ctx, arm, xy):
        for seed in _seeds(ctx, arm):
            if m.local(arm, _pose(R, [xy[0], xy[1], z]), seed) is not None:
                return True
    return False


def survey(ctx):
    """Move both grippers outward/up so the head camera sees the table area they hide at home."""
    m = _motion(ctx)
    io = ctx.skills.io
    targets = {}
    for arm in ARMS:
        T = io.tcp(arm)
        sx = 1. if io.base_transform(arm)[0, 3] > 0 else -1.
        for off in ctx.params['survey']['offsets']:
            W = T.copy()
            W[:3, 3] += [sx * off[0], off[1], off[2]]
            q = m.try_ik(arm, W)
            if q is not None:
                targets[arm] = q
                break
    used = m.drive(targets, {a: 1 for a in ARMS}, settle=4) if targets else 0
    ctx.facts['park_q'] = {a: np.asarray(targets.get(a, m.home_q[a]), float) for a in ARMS}
    return NodeResult(PASS if targets else UNKNOWN, None if targets else 'survey_pose_unreachable',
                      dict(arms=sorted(targets), actions=used), used)


def plan(ctx):
    pp = ctx.params['plan']
    ctx.facts['plan_rounds'] = ctx.facts.get('plan_rounds', 0) + 1
    if ctx.facts['plan_rounds'] > 2:
        return NodeResult(FAIL, 'plan_unavailable')
    frame = ctx.perception._new_frame('plan')
    h, w = frame['depth'].shape
    feedback, ans = '', None
    for _ in range(1):
        ans, info = _local_plan(ctx, frame)
        baskets, objects = _boxes_ok(ans.get('baskets')), _boxes_ok(ans.get('objects'))
        cats = sorted({str(o.get('category', '')).strip().lower() for o in objects} - {''})
        if len(baskets) != 3:
            feedback = f'expected exactly 3 baskets, got {len(baskets)}'
        elif len(cats) != 3:
            feedback = f'expected exactly 3 categories, got {len(cats)}: {cats}'
        elif len(objects) < 3:
            feedback = 'fewer than 3 objects listed'
        else:
            feedback = ''
            break
        ctx.log('plan_rejected', reason=feedback)
    if ans is None:
        return NodeResult(UNKNOWN, 'plan_semantic_unavailable', dict(feedback=feedback))
    baskets, objects = _boxes_ok(ans.get('baskets')), _boxes_ok(ans.get('objects'))
    bgeo = []
    for b in baskets[:3]:
        g = _segment(ctx, frame, b['box_xyxy'])
        if g is not None:
            bgeo.append(dict(color=str(b.get('color', '')), center=list(g['center']), top_z=float(g['top_z']),
                             extent=list(g['extent']), box=b['box_xyxy']))
    if len(bgeo) != 3:
        return NodeResult(UNKNOWN, 'baskets_not_grounded', dict(n=len(bgeo)))
    bgeo.sort(key=lambda b: b['center'][0])
    for slot, b in zip(('L', 'M', 'R'), bgeo):
        b['slot'] = slot
    rows = []
    for o in objects:
        g = _segment(ctx, frame, o['box_xyxy'])
        if g is None:
            ctx.log('object_not_grounded', name=o.get('name'), box=o['box_xyxy'])
            continue
        rows.append((o, g))
    supports = [float(g['support_plane']['z_at_center']) for _, g in rows]
    if supports:
        ctx.facts['table_z'] = float(np.median(supports))
    items = []
    for o, g in rows:
        c = np.asarray(g['center'])
        if _in_basket(ctx, g, bgeo):
            continue
        if any(np.linalg.norm(c[:2] - np.asarray(it['geom']['center'])[:2]) < float(pp['dedupe_radius_m'])
               for it in items):
            continue
        items.append(dict(id=f'o{len(items)}', name=str(o.get('name', '')),
                          category=str(o.get('category', '')).strip().lower(), geom=g, box=o['box_xyxy'],
                          attempts=0, status='pending', skip=[], width0=float(g['width']),
                          length0=float(g['length'])))
    if not items:
        return NodeResult(UNKNOWN, 'no_objects_grounded')
    ctx.facts['baskets'] = {b['slot']: b for b in bgeo}
    ctx.facts['items'] = items
    _assign(ctx)
    ctx.log('c_plan', baskets={b['slot']: dict(color=b['color'], center=b['center'], top_z=b['top_z']) for b in bgeo},
            objects=[dict(id=i['id'], name=i['name'], cat=i['category'], center=i['geom']['center'],
                          top_z=i['geom']['top_z'], arm=i.get('arm'), route=i.get('route'), basket=i.get('basket'))
                     for i in items],
            mapping=ctx.facts['mapping'], table_z=ctx.facts.get('table_z'))
    return NodeResult(PASS, None, dict(n_objects=len(items), mapping=ctx.facts['mapping']))


def _route(ctx, it, slot, deliver):
    """(kind, grasp arm, delivery arm, cost) for one item and destination basket slot. Direct routes need a
    whole-path-feasible carry (``it['routes']``); a cross-side direct pick costs more than an own-side one."""
    x = it['geom']['center'][0]
    own = 'left' if x < 0 else 'right'
    cost_cross = float(ctx.params['plan']['cross_direct_cost'])
    for a in [own] + [b for b in ARMS if b != own]:
        if (a, slot) in it.get('routes', {}):
            return ('direct', a, None, 0. if a == own else cost_cross)
    for a in [own] + [b for b in ARMS if b != own]:
        for d in ARMS:
            if d != a and a in it.get('grasp_arms', []) and deliver[(d, slot)]:
                return ('relay', a, d, 1.)
    return ('none', None, None, 5.)


def _assign(ctx):
    """Choose category -> basket (free in the task) and per-item arm/route minimising relays."""
    items, baskets = ctx.facts['items'], ctx.facts['baskets']
    t0 = time.time()
    deliver = {(a, s): _deliver_feasible(ctx, a, b) for a in ARMS for s, b in baskets.items()}
    ctx.facts['deliver_ok'] = deliver
    for it in items:
        _item_routes(ctx, it)
    ctx.log('c_route_table', seconds=round(time.time() - t0, 2), deliver=[f'{a}{s}' for (a, s), v in deliver.items() if v],
            items={it['id']: dict(grasp=it['grasp_arms'], routes=sorted(f'{a}{s}' for a, s in it['routes']))
                   for it in items})
    cats = sorted({it['category'] for it in items})
    by_count = sorted(cats, key=lambda c: -sum(it['category'] == c for it in items))
    cats3 = by_count[:3]

    def route(it, slot):
        return _route(ctx, it, slot, deliver)

    best = None
    for perm in itertools.permutations(('L', 'M', 'R'), len(cats3)):
        mapping = dict(zip(cats3, perm))
        cost, dist = 0., 0.
        for it in items:
            if it['category'] not in mapping:
                continue
            r = route(it, mapping[it['category']])
            cost += r[3]
            dist += abs(it['geom']['center'][0] - baskets[mapping[it['category']]]['center'][0])
        key = (round(cost, 3), dist)
        if best is None or key < best[0]:
            best = (key, mapping)
    mapping = best[1]
    ctx.facts['mapping'] = mapping
    ctx.facts['deliver_ok'] = deliver
    for it in items:
        if it['category'] not in mapping:
            it['status'] = 'no_basket'
            continue
        kind, a, d, _ = route(it, mapping[it['category']])
        it.update(basket=mapping[it['category']], route=kind, arm=a, dest_arm=d)
        if kind == 'none':
            it['status'] = 'unreachable'
    def key(it):
        x = it['geom']['center'][0]
        return (0, x) if it.get('arm') == 'left' else (1, -x)
    ctx.facts['queue'] = [it['id'] for it in sorted(items, key=key) if it['status'] == 'pending']


def _in_basket(ctx, g, baskets):
    """Inside = centre within a basket footprint AND visible bottom clearly above the table (basket floor).
    Objects may lie on the table right in front of a basket, inside its xy footprint estimate."""
    c = np.asarray(g['center'])
    bottom = float(g.get('observed_bottom_z', g['bottom_z']))
    for b in baskets:
        if (abs(c[0] - b['center'][0]) < b['extent'][0] / 2 - 0.01 and abs(c[1] - b['center'][1]) < b['extent'][1] / 2 - 0.01
                and bottom > _table_z(ctx) + 0.006):
            return True
    return False


def _item(ctx, iid):
    return next(it for it in ctx.facts['items'] if it['id'] == iid)


def next_item(ctx):
    b = ctx.params['budget']
    q = ctx.facts.get('queue', [])
    if not q:
        return NodeResult(FAIL, 'queue_empty')
    if ctx.remaining_actions() < int(b['home_reserve_actions']) + int(b['min_actions_per_object']):
        return NodeResult(FAIL, 'budget_reserve')
    ctx.facts['current'] = q[0]
    it = _item(ctx, q[0])
    return NodeResult(PASS, None, dict(item=it['id'], name=it['name'], arm=it['arm'], route=it['route'],
                                       basket=it['basket'], attempt=it['attempts']))


def _finish_item(ctx, it, status):
    it['status'] = status
    if ctx.facts.get('queue') and ctx.facts['queue'][0] == it['id']:
        ctx.facts['queue'].pop(0)


def _choose_arm(ctx, it):
    """After a relocation: recompute the whole-path route table at the new position and pick the arm."""
    slot = it['basket']
    _item_routes(ctx, it)
    for a in it.get('bad_arms', []):
        it['routes'].pop((a, slot), None)
    if it.get('relay_leg'):
        a = it['arm']
        if (a, slot) in it['routes']:
            return a
        alt = [b for b in ARMS if (b, slot) in it['routes']]
        return alt[0] if alt else None
    kind, a, d, _ = _route(ctx, it, slot, ctx.facts['deliver_ok'])
    if kind == 'none':
        return None
    it.update(route=kind, arm=a, dest_arm=d)
    return a


def _preshape(ctx, it):
    gp = ctx.params['grasp']
    lo, hi = gp['finger_scale']
    w = float(it['geom'].get('width', 0.05))
    target = min(float(hi), w / 2. + float(gp['preshape_margin_m']))
    return float(min(1., max(float(gp['preshape_min_cmd']), (target - lo) / (hi - lo))))


def _too_wide(ctx, it, fingers):
    gp = ctx.params['grasp']
    w = float(it.get('width0', it['geom'].get('width', 0.05)))
    limit = max(w / 2. + float(gp['wide_margin_m']), float(gp['wide_min_finger_m']))
    return limit if float(np.mean(fingers)) > limit else None


def _consistent(old, new):
    def ok(a, b, rel, ab):
        return abs(a - b) <= max(ab, rel * max(a, b))
    return (ok(float(old['height']), float(new['height']), 0.5, 0.012)
            and ok(float(old['length']), float(new['length']), 0.5, 0.03))


def pick(ctx):
    it = _item(ctx, ctx.facts['current'])
    m, io, gp = _motion(ctx), ctx.skills.io, ctx.params['grasp']
    it['attempts'] += 1
    used, cand, arm = 0, None, it['arm']
    try:
        if it['attempts'] > 1 or it.get('needs_relocate'):
            used += _park(ctx)
            g = _relocate(ctx, it, f'relocate_{it["id"]}',
                          radius=ctx.params['relay']['relocate_radius_m'] if it.get('relay_leg') else None)
            if g is not None and ctx.params['grasp'].get('relocate_consistency') and not _consistent(it['geom'], g):
                ctx.log('c_relocate_inconsistent', item=it['id'],
                        old={k: round(float(it['geom'][k]), 3) for k in ('height', 'length', 'width')},
                        new={k: round(float(g[k]), 3) for k in ('height', 'length', 'width')})
                g = None
            if g is None and it.get('relay_leg') and it.get('relay_geom') and it['attempts'] <= 1:
                g = dict(it['relay_geom'])
                ctx.log('c_relocate_fallback', item=it['id'], center=g['center'])
            if g is None and it.get('last_fail') == 'motion_failed' and gp.get('reuse_geom_after_motion_fail'):
                g = dict(it['geom'])
                ctx.log('c_relocate_fallback', item=it['id'], center=g['center'], why='motion_failed')
            if g is None:
                _finish_item(ctx, it, 'lost')
                return NodeResult(FAIL, 'relocate_failed', dict(item=it['id']), used)
            it['geom'] = g
            it['needs_relocate'] = False
            arm = _choose_arm(ctx, it)
            if arm is None:
                _finish_item(ctx, it, 'unreachable_after_relocate')
                return NodeResult(FAIL, 'unreachable_after_relocate', dict(item=it['id'], routes=sorted(
                    f'{a}{s}' for a, s in it.get('routes', {}))), used)
            it['arm'] = arm
        other = 'right' if arm == 'left' else 'left'
        cand = _feasible_grasp(ctx, it, arm, skip=it['skip'], prefer=it.get('routes', {}).get((arm, it['basket'])))
        if cand is None:
            _finish_item(ctx, it, 'grasp_unreachable')
            return NodeResult(FAIL, 'grasp_unreachable', dict(item=it['id'], arm=arm), used)
        targets = {arm: cand['q_pre']}
        if float(np.max(np.abs(io.joints(other) - _park_q(ctx, other)))) > 0.05:
            targets[other] = _park_q(ctx, other)
        g_pre = _preshape(ctx, it)
        used += m.drive(targets, {arm: g_pre, other: 1}, cap=m.p['free_cap_rad'], settle=4)
        used += m.cart(arm, cand['T'], g_pre, cap=m.p['fine_cap_rad'], settle=m.p['settle_actions'])
        rc = gp.get('reach_check') or {}
        if rc.get('enabled'):
            err = float(np.linalg.norm(io.tcp(arm)[:3, 3] - cand['T'][:3, 3]))
            if err > float(rc.get('tol_m', 0.03)):
                ctx.log('c_reach_short', item=it['id'], arm=arm, err=round(err, 4))
                raise MotionFailure(dict(reason='reach_short', arm=arm, err=err))
        used += m.hold(int(gp['close_actions']), {arm: 0})
        used += m.cart(arm, _lifted(ctx, io.tcp(arm)), 0, cap=m.p['loaded_cap_rad'], settle=0)
        contact = ctx.skills._jaw_contact(arm)
        fingers = [float(v) for v in io.fingers(arm)]
    except MotionFailure as exc:
        if cand is not None:
            it['skip'].append((cand['tilt'], cand['sign']))
        return _pick_failed(ctx, it, arm, 'motion_failed', used, dict(diag=str(exc.diagnostics)[:300]))
    if contact is False:
        it['skip'].append((cand['tilt'], cand['sign']))
        return _pick_failed(ctx, it, arm, 'empty_grasp', used, dict(fingers=fingers))
    wide = _too_wide(ctx, it, fingers)
    if wide is not None:
        it['skip'].append((cand['tilt'], cand['sign']))
        return _pick_failed(ctx, it, arm, 'blocked_grasp', used, dict(fingers=fingers, limit=wide))
    it['held_arm'] = arm
    it['bottom_offset'] = max(float(cand['T'][2, 3]) - _table_z(ctx), 0.005)
    it['grasp'] = dict(tilt=cand['tilt'], sign=cand['sign'])
    return NodeResult(PASS, None, dict(item=it['id'], arm=arm, tilt=cand['tilt'], contact=contact,
                                       fingers=fingers), used)


def _pick_failed(ctx, it, arm, cause, used, ev):
    m = _motion(ctx)
    try:
        used += m.hold(3, {arm: 1})
        up = ctx.skills.io.tcp(arm)
        if up[2, 3] < _table_z(ctx) + 0.10:
            up[2, 3] = _table_z(ctx) + 0.10
            used += m.cart(arm, up, 1, settle=0)
    except MotionFailure:
        pass
    it['last_fail'] = cause
    if it['attempts'] >= int(ctx.params['grasp']['max_attempts']):
        _finish_item(ctx, it, cause)
    else:
        it['needs_relocate'] = True
    ev.update(item=it['id'], arm=arm, attempt=it['attempts'])
    return NodeResult(FAIL, cause, ev, used)


def _carry_exec(ctx, arm, xy, z_rel, R_cands, bottom_offset):
    """Plan the whole carry from the measured state, then follow it. None if no plan (nothing moved)."""
    m, io = _motion(ctx), ctx.skills.io
    t0 = time.time()
    plan = _plan_carry(ctx, arm, io.joints(arm), io.tcp(arm), xy, z_rel, R_cands, bottom_offset)
    ctx.log('c_carry_plan', arm=arm, xy=np.round(xy, 3).tolist(), z=round(float(z_rel), 4),
            seconds=round(time.time() - t0, 2), found=plan is not None,
            **({} if plan is None else dict(shape=plan['shape'], travel=round(plan['travel'], 3),
                                            transit=plan['transit'], n=len(plan['qs']))))
    if plan is None:
        return None
    return m.follow(arm, plan['qs'], 0, cap=m.p['loaded_cap_rad'], settle=3)


def _release_and_retreat(ctx, arm):
    m, io, r = _motion(ctx), ctx.skills.io, ctx.params['release']
    used = m.hold(int(r['open_actions']), {arm: 1})
    up = io.tcp(arm)
    up[2, 3] += float(r['retreat_m'])
    try:
        used += m.cart(arm, up, 1, settle=0)
    except MotionFailure:
        pass
    return used


def _put_down(ctx, arm, it):
    """Recovery while holding: lower straight down to just above the table and open (never an in-air release
    that could drop the object into a wrong basket). Falls back to opening in place only if lowering fails."""
    m, io = _motion(ctx), ctx.skills.io
    used = 0
    T = io.tcp(arm)
    T[2, 3] = _table_z(ctx) + it.get('bottom_offset', 0.03) + 0.015
    try:
        used += m.cart(arm, T, 0, cap=m.p['loaded_cap_rad'], settle=2, step_m=0.06)
    except MotionFailure:
        pass
    used += _release_and_retreat(ctx, arm)
    return used


def _do_relay(ctx, it, arm, R_now):
    """Table relay: set the object down near the midline with a vertical hand whose yaw is chosen so that the receiving arm has a whole-path-feasible grasp->basket route for the object's resulting pose (the object's short axis follows the jaw closing axis)."""
    dest, slot = it['dest_arm'], it['basket']
    sk, io = ctx.skills, ctx.skills.io
    z = _table_z(ctx) + it['bottom_offset'] + float(ctx.params['relay']['drop_above_table_m'])
    t0 = time.time()
    for spot in _relay_spots(ctx, it):
        for deg in ctx.params['relay']['yaw_deg']:
            th = math.radians(float(deg))
            c = np.array([math.cos(th), math.sin(th), 0.])
            g = dict(it['geom'], center=[float(spot[0]), float(spot[1]), float(it['geom']['center'][2])],
                     short_axis=c.tolist(), long_axis=[-c[1], c[0], 0.])
            r = {}
            _arm_routes(ctx, dict(it, geom=g), dest, [slot], r)
            if (dest, slot) not in r:
                continue
            R = sk._down_frame(c, 0.)
            used = _carry_exec(ctx, arm, spot, z, [R, _sym(R)], it['bottom_offset'])
            if used is None:
                continue
            drop = io.tcp(arm)[:3, 3]
            used += _release_and_retreat(ctx, arm)
            used += _park(ctx, (arm,))
            g['center'] = [float(drop[0]), float(drop[1]), g['center'][2]]
            it['geom'] = g
            it['relay_geom'] = dict(g)
            it.update(arm=dest, route='relay', relay_leg=True, needs_relocate=True, attempts=0, skip=[])
            ctx.log('c_relay', item=it['id'], spot=np.round(spot, 3).tolist(), yaw=float(deg), dest=dest,
                    pref=r[(dest, slot)], seconds=round(time.time() - t0, 2))
            return NodeResult(PASS, 'relayed', dict(item=it['id'], spot=list(spot), yaw=float(deg)), used)
    ctx.log('c_relay', item=it['id'], found=False, seconds=round(time.time() - t0, 2))
    return None


def deliver(ctx):
    it = _item(ctx, ctx.facts['current'])
    arm = it['held_arm']
    io = ctx.skills.io
    used = 0
    R_now = io.tcp(arm)[:3, :3]
    basket = ctx.facts['baskets'][it['basket']]
    try:
        if it['route'] == 'relay' and not it.get('relay_leg'):
            res = _do_relay(ctx, it, arm, R_now)
            if res is not None:
                return res
        xy = _release_xy(ctx, basket, arm)
        z = basket['top_z'] + _hang(ctx, it) + float(ctx.params['release']['above_rim_m'])
        moved = _carry_exec(ctx, arm, xy, z, _release_cands(ctx, arm, xy, R_now), it['bottom_offset'])
        if moved is None:
            other = 'right' if arm == 'left' else 'left'
            if not it.get('relay_leg') and ctx.facts['deliver_ok'].get((other, it['basket'])):
                it['dest_arm'] = other
                res = _do_relay(ctx, it, arm, R_now)
                if res is not None:
                    return res
            used += _put_down(ctx, arm, it)
            it['needs_relocate'] = True
            it.setdefault('bad_arms', []).append(arm)
            if it['attempts'] >= int(ctx.params['grasp']['max_attempts']):
                _finish_item(ctx, it, 'undeliverable')
            return NodeResult(FAIL, 'carry_infeasible', dict(item=it['id'], arm=arm), used)
        used += moved
        if _elongated(ctx, it):
            used += _lay_pen(ctx, arm, basket, xy, z, it)
        used += _release_and_retreat(ctx, arm)
        if _elongated(ctx, it):
            used += _tip_sweep(ctx, arm, basket, xy)
    except MotionFailure as exc:
        used += _put_down(ctx, arm, it)
        it['needs_relocate'] = True
        it.setdefault('bad_arms', []).append(arm)
        if it['attempts'] >= int(ctx.params['grasp']['max_attempts']):
            _finish_item(ctx, it, 'carry_failed')
        return NodeResult(FAIL, 'carry_failed', dict(item=it['id'], diag=str(exc.diagnostics)[:300]), used)
    _finish_item(ctx, it, 'released_in_basket')
    return NodeResult(PASS, None, dict(item=it['id'], arm=arm, basket=it['basket'], xy=xy.tolist(), z=z), used)


def _elongated(ctx, it):
    L, W = float(it.get('length0', 0.)), float(it.get('width0', 1.))
    return W > 1e-6 and L / W >= float(ctx.params['release']['elongated_ratio'])


def _wall_room(b, P, d, wall):
    """Distance from P along the horizontal unit d to the basket's inner wall (axis-aligned footprint)."""
    t = np.inf
    for i in (0, 1):
        if abs(d[i]) > 1e-6:
            lim = (b['extent'][i] / 2 - wall) * np.sign(d[i])
            t = min(t, (b['center'][i] + lim - P[i]) / d[i])
    return float(t)


def _lay_pen(ctx, arm, basket, xy, z, it):
    """Pens hang vertically from the jaw (they pivot about the closing axis) and, released on end, stand
    against a wall/divider or bounce out (f1026cr: ~half the remaining failures). Lay them down instead: from
    the back of the basket, move the hand across it perpendicular to the closing axis (the pivot plane) while
    lowering, so the hanging pen drags on the floor and tilts forward; it then falls flat when the jaw opens."""
    lp = ctx.params['release'].get('lay') or {}
    if not lp.get('enabled'):
        return 0
    m, io = _motion(ctx), ctx.skills.io
    T = io.tcp(arm)
    R = T[:3, :3]
    d = np.cross(R[:, 1], [0., 0., 1.])[:2]
    if np.linalg.norm(d) < 0.3:
        return 0
    d /= np.linalg.norm(d)
    wall = float(lp.get('wall_m', 0.03))
    best = None
    for s in (d, -d):
        back = max(0., min(_wall_room(basket, xy, -s, wall), float(lp.get('back_max_m', 0.05))))
        S = np.asarray(xy, float) - back * s
        room = _wall_room(basket, S, s, wall)
        score = room
        if basket['slot'] != 'M':
            cx = float(basket['center'][0])
            if (S[0] - cx) * (S[0] + min(room, 0.15) * s[0] - cx) < 0:
                score -= 0.08
        if best is None or score > best[0]:
            best = (score, s, S, room)
    _, s, S, room = best
    dist = max(0., min(float(lp.get('dist_m', 0.07)), room - 0.02))
    E = S + dist * s
    z_end = max(z - float(lp.get('drop_m', 0.05)), float(basket['top_z']) + float(lp.get('min_above_rim_m', 0.035)))
    used = 0
    try:
        used += m.cart(arm, _pose(R, [S[0], S[1], z]), 0, cap=m.p['loaded_cap_rad'], settle=0)
        used += m.cart(arm, _pose(R, [E[0], E[1], z_end]), 0, cap=float(lp.get('cap_rad', 0.05)), settle=2,
                       step_m=0.02)
        ctx.log('c_lay', ok=True, item=it['id'], dir=np.round(s, 2).tolist(), dist=round(dist, 3),
                z_drop=round(z - z_end, 3), room=round(room, 3), actions=used)
    except MotionFailure as exc:
        ctx.log('c_lay', ok=False, item=it['id'], diag=str(exc.diagnostics)[:200])
    return used


def _tip_sweep(ctx, arm, basket, xy):
    sp = ctx.params['release'].get('tip_sweep') or {}
    if not sp.get('enabled') or ctx.remaining_actions() < int(sp.get('min_remaining', 250)):
        return 0
    m, io = _motion(ctx), ctx.skills.io
    base_x = float(io.base_transform(arm)[0, 3])
    toward = 1. if float(basket['center'][0]) >= base_x else -1.
    if basket['slot'] == 'M':
        toward = 1. if arm == 'left' else -1.
    z = float(basket['top_z']) + float(sp.get('z_above_rim_m', 0.03))
    R0 = io.tcp(arm)[:3, :3]
    used = 0
    pts = ((xy[0] - toward * float(sp.get('back_m', 0.05)), xy[1], z + 0.04),
           (xy[0] - toward * float(sp.get('back_m', 0.05)), xy[1], z),
           (xy[0] + toward * float(sp.get('fwd_m', 0.08)), xy[1], z),
           (xy[0] + toward * float(sp.get('fwd_m', 0.08)), xy[1], z + 0.08))
    rots = [R0, _sym(R0)] if sp.get('sym_retry') else [R0]
    if sp.get('fan_retry'):
        rots += _release_rotations(ctx, arm, xy)
    for i, R in enumerate(rots):
        try:
            if i:
                used += m.cart(arm, _pose(R, io.tcp(arm)[:3, 3]), 0, settle=0)
            for k, p in enumerate(pts):
                try:
                    used += m.cart(arm, _pose(R, list(p)), 0, settle=0)
                except MotionFailure:
                    if k or not sp.get('joint_first'):
                        raise
                    q = m.ik(arm, _pose(R, list(p)))
                    used += m.drive({arm: q}, {arm: 0}, cap=m.p['free_cap_rad'], settle=2)
            break
        except MotionFailure as exc:
            ctx.log('c_tip_sweep', ok=False, sym=i, diag=str(exc.diagnostics)[:200])
            if i == len(rots) - 1:
                used += m.hold(1, {arm: 1})
                return used
    used += m.hold(1, {arm: 1})
    ctx.log('c_tip_sweep', ok=True, arm=arm, basket=basket['slot'], actions=used)
    return used


def _knock_standing(ctx, frame):
    """End check for pens left standing on end in their basket (they stick out above the rim -> the whole
    category fails): SAM3 'pen' masks on the parked head frame, ft7 points inside the target basket footprint;
    top (95th pct z) above rim + margin -> closed-hand sweep at rim height through it, from the arm's side."""
    kp = ctx.params['release'].get('knock') or {}
    if not kp.get('enabled') or ctx.remaining_actions() < int(kp.get('min_remaining', 200)):
        return 0
    from tasks.classify_objects.local_plan import BANK
    cats = {it['category'] for it in ctx.facts['items']
            if _elongated(ctx, it) and it['status'] == 'released_in_basket'}
    if not cats:
        return 0
    detect = _sam3_detect(ctx)
    K, T = np.asarray(frame['K']), np.asarray(frame['T_world_camera'])
    io = ctx.skills.io
    used, seen = 0, []
    for cat in sorted(cats):
        b = ctx.facts['baskets'][ctx.facts['mapping'][cat]]
        for d in detect(frame['rgb'], list(BANK.get(cat, (cat,))), float(kp.get('min_score', .2))):
            pts = backproject(frame['depth'], K, T, d['mask'].astype(bool))
            inb = pts[(np.abs(pts[:, 0] - b['center'][0]) < b['extent'][0] / 2 + 0.02)
                      & (np.abs(pts[:, 1] - b['center'][1]) < b['extent'][1] / 2 + 0.02)] if len(pts) else pts
            if len(inb) < 20:
                continue
            top = float(np.percentile(inb[:, 2], 95))
            xy = np.median(inb[:, :2], axis=0)
            standing = top > float(b['top_z']) + float(kp.get('above_rim_m', 0.02))
            ctx.log('c_knock_seen', cat=cat, basket=b['slot'], top_above_rim=round(top - float(b['top_z']), 3),
                    xy=np.round(xy, 3).tolist(), points=int(len(inb)), score=round(float(d['score']), 3),
                    standing=bool(standing))
            if standing and all(np.linalg.norm(xy - q) > 0.04 for q in seen):
                seen.append(xy)
    for xy in seen[:int(kp.get('max_knocks', 2))]:
        if ctx.remaining_actions() < int(kp.get('min_remaining', 200)):
            break
        slot = min(ctx.facts['baskets'], key=lambda k: np.linalg.norm(
            np.asarray(ctx.facts['baskets'][k]['center'][:2]) - xy))
        b = ctx.facts['baskets'][slot]
        arms = sorted(ARMS, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - xy))
        for arm in arms:
            n = _knock(ctx, arm, b, xy)
            used += abs(n)
            if n > 0:
                break
        used += _park(ctx)
    return used


def _knock(ctx, arm, basket, xy):
    """Closed hand: joint move above the standing pen's far side (from the basket centre line), down to rim
    + z, sweep through the pen towards the basket's centre line. >0 actions on success, <=0 (negated) on fail."""
    kp = ctx.params['release'].get('knock') or {}
    m, io = _motion(ctx), ctx.skills.io
    cx = float(basket['center'][0])
    toward = 1. if cx >= xy[0] else -1.
    if abs(cx - xy[0]) < 0.02:
        toward = 1. if arm == 'left' else -1.
    z = float(basket['top_z']) + float(kp.get('z_above_rim_m', 0.03))
    back, fwd = float(kp.get('back_m', 0.06)), float(kp.get('fwd_m', 0.08))
    pts = ((xy[0] - toward * back, xy[1], z + 0.05), (xy[0] - toward * back, xy[1], z),
           (xy[0] + toward * fwd, xy[1], z), (xy[0] + toward * fwd, xy[1], z + 0.08))
    used = 0
    for R in _release_rotations(ctx, arm, xy):
        q = m.try_ik(arm, _pose(R, list(pts[0])), tag='knock', ref=io.joints(arm))
        if q is None:
            continue
        try:
            used += m.drive({arm: q}, {arm: 0}, cap=m.p['free_cap_rad'], settle=3)
            for p in pts[1:]:
                used += m.cart(arm, _pose(R, list(p)), 0, settle=0)
        except MotionFailure as exc:
            ctx.log('c_knock', ok=False, arm=arm, diag=str(exc.diagnostics)[:200])
            return -used
        ctx.log('c_knock', ok=True, arm=arm, basket=basket['slot'], xy=np.round(xy, 3).tolist(), actions=used)
        return used
    ctx.log('c_knock', ok=False, arm=arm, reason='no_ik')
    return -used


def _relay_spots(ctx, it):
    """Candidate table spots in front of the basket row: clear (>= min_spot_clearance from every pending object and unoccupied) in parameter order, then the rest with >= hard_min_clearance, most clearance first."""
    rp = ctx.params['relay']
    others = [np.asarray(o['geom']['center'][:2]) for o in ctx.facts['items']
              if o['id'] != it['id'] and o['status'] == 'pending']
    front = min(b['center'][1] - b['extent'][1] / 2 for b in ctx.facts['baskets'].values())
    strict, loose = [], []
    for s in rp['spots']:
        s = np.asarray(s, float)
        if s[1] > front - float(rp['min_basket_gap_m']):
            continue
        clear = min([float(np.linalg.norm(s - o)) for o in others] or [1.])
        if clear >= float(rp['min_spot_clearance_m']) and not _occupied(ctx, s):
            strict.append(s)
        elif clear >= float(rp['hard_min_clearance_m']):
            loose.append((clear, s))
    return strict + [s for _, s in sorted(loose, key=lambda t: -t[0])]


def _occupied(ctx, xy, radius=0.05):
    """Depth of the latest head frame shows something standing on the table near ``xy``."""
    f = getattr(ctx.perception, '_last', None)
    if f is None:
        return False
    try:
        pts = backproject(f['depth'], np.asarray(f['K']), np.asarray(f['T_world_camera']), stride=2)
    except Exception:
        return False
    near = np.linalg.norm(pts[:, :2] - np.asarray(xy)[:2], axis=1) < radius
    high = pts[:, 2] > _table_z(ctx) + 0.008
    low = pts[:, 2] < _table_z(ctx) + 0.15
    return int(np.sum(near & high & low)) > 20


def final_check(ctx):
    """Park both arms (clear view), then one semantic look for objects still on the table (one round at most)."""
    used = _park(ctx)
    b = ctx.params['budget']
    ctx.facts['final_rounds'] = ctx.facts.get('final_rounds', 0) + 1
    if (ctx.facts['final_rounds'] > int(b.get('final_rounds_max', 1))
            or ctx.remaining_actions() < int(b['final_check_min_actions'])):
        return NodeResult(PASS, 'final_check_skipped', dict(remaining=ctx.remaining_actions()), used)
    frame = ctx.perception._new_frame('final_check')
    h, w = frame['depth'].shape
    used += _knock_standing(ctx, frame)
    cats = sorted(ctx.facts['mapping'])
    ans = _local_final(ctx, frame, cats)
    new = []
    for r in _boxes_ok(ans.get('remaining')):
        cat = str(r.get('category', '')).strip().lower()
        if cat not in ctx.facts['mapping']:
            continue
        g = _segment(ctx, frame, r['box_xyxy'])
        if g is None:
            continue
        if _in_basket(ctx, g, ctx.facts['baskets'].values()):
            continue
        it = dict(id=f'f{len(ctx.facts["items"])}', name=str(r.get('name', '')), category=cat, geom=g,
                  box=r['box_xyxy'], attempts=0, status='pending', skip=[], width0=float(g['width']),
                  length0=float(g['length']))
        _item_routes(ctx, it)
        slot = ctx.facts['mapping'][cat]
        kind, arm, dest, _ = _route(ctx, it, slot, ctx.facts['deliver_ok'])
        if kind == 'none':
            continue
        it.update(basket=slot, route=kind, arm=arm, dest_arm=dest)
        ctx.facts['items'].append(it)
        new.append(it['id'])
    ctx.log('c_final_check', remaining=[dict(name=r.get('name'), category=r.get('category'))
                                        for r in _boxes_ok(ans.get('remaining'))], queued=new)
    if new:
        ctx.facts['queue'] = new
        return NodeResult(UNKNOWN, 'objects_remaining', dict(queued=new), used)
    return NodeResult(PASS, None, dict(remaining=0), used)


def finish(ctx):
    m = _motion(ctx)
    used = m.home(settle=8)
    used += m.hold(2, {a: 1 for a in ARMS})
    summary = {it['id']: dict(name=it['name'], cat=it['category'], status=it['status'], basket=it.get('basket'))
               for it in ctx.facts.get('items', [])}
    ctx.log('c_summary', items=summary)
    return NodeResult(PASS, None, dict(items=summary), used)


def _safe(fn):
    """Unexpected controller exceptions become FAIL (budget/evidence exceptions keep executor semantics)."""
    def run(ctx):
        try:
            return fn(ctx)
        except (BudgetExhausted, EvidenceUnavailable):
            raise
        except Exception as exc:
            ctx.log('c_node_error', node=fn.__name__, error=f'{type(exc).__name__}: {exc}'[:400])
            cur = ctx.facts.get('current')
            if fn.__name__ in ('pick', 'deliver') and cur is not None:
                try:
                    it = _item(ctx, cur)
                    if it.get('held_arm'):
                        _motion(ctx).hold(3, {it['held_arm']: 1})
                    _finish_item(ctx, it, 'error')
                except (BudgetExhausted, EvidenceUnavailable):
                    raise
                except Exception:
                    pass
            return NodeResult(FAIL, 'controller_exception:' + type(exc).__name__, dict(error=str(exc)[:400]))
    run.__name__ = fn.__name__
    return run


def build_graph(ctx):
    p = ctx.params
    nodes = {n: Node(n, _safe(f)) for n, f in (('survey', survey), ('plan', plan), ('next_item', next_item),
                                                ('pick', pick), ('deliver', deliver),
                                                ('final_check', final_check), ('finish', finish))}
    edges = {
        'survey': {PASS: 'plan', FAIL: 'plan', UNKNOWN: 'plan'},
        'plan': {PASS: 'next_item', UNKNOWN: 'plan', FAIL: 'finish'},
        'next_item': {PASS: 'pick', FAIL: 'final_check', UNKNOWN: 'final_check'},
        'pick': {PASS: 'deliver', FAIL: 'next_item', UNKNOWN: 'next_item'},
        'deliver': {PASS: 'next_item', FAIL: 'next_item', UNKNOWN: 'next_item'},
        'final_check': {PASS: 'finish', UNKNOWN: 'next_item', FAIL: 'finish'},
        'finish': {PASS: DONE, FAIL: DONE, UNKNOWN: DONE},
    }
    return Graph(TASK_ID, nodes, 'survey', edges, max_stagnant_visits=int(p['max_stagnant_visits']),
                 max_transitions=int(p['max_transitions']))
