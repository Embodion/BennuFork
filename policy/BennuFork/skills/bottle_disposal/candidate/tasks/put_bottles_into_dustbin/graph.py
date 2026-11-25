"""classify_objects, lean act-observe-retry graph (branch r0B_lean)."""
from __future__ import annotations

import itertools
import time

import numpy as np

from agraph.contract import ABORT, DONE, FAIL, PASS, UNKNOWN, BudgetExhausted, Graph, Node, NodeResult
from agraph.mailbox import SemanticUnavailable
from agraph.vendor.perception_geometry import backproject, fit_support_plane, infer_geometry, project
from agraph.vendor.robot_io import IKFailure
from scipy import ndimage
from scipy.spatial.transform import Rotation

TASK_ID = 'put_bottles_into_dustbin'

IMAGE_CONTRACT = (
    'Image contract: exactly ONE image is supplied (the file listed below); open it with the Read tool. No '
    'other tool or file is available: do not run commands and do not crop, enlarge or save copies. '
    'box_xyxy is in THIS image\'s original pixel coordinates: origin top-left, 0 <= x <= {w}, 0 <= y <= {h}.')

SURVEY_SCHEMA = {'type': 'object', 'required': ['containers', 'groups', 'objects']}
RESCAN_SCHEMA = {'type': 'object', 'required': ['objects']}


def _np(v):
    return np.asarray(v, float)


def _origin(node):
    T = np.eye(4)
    if node is not None:
        T[:3, 3] = np.fromstring(node.get('xyz', '0 0 0'), sep=' ')
        T[:3, :3] = Rotation.from_euler('xyz', np.fromstring(node.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return T


def _table_height(pts, prior):
    """Dominant horizontal plane in the 0.6..0.95 m band (head depth); prior if not enough points."""
    z = pts[:, 2]
    z = z[(z > .6) & (z < .95)]
    if len(z) < 500:
        return float(prior)
    hist, edges = np.histogram(z, bins=np.arange(.6, .95, .002))
    k = int(np.argmax(hist))
    near = z[np.abs(z - (edges[k] + .001)) < .004]
    return float(np.median(near))


def _components(xy, cell, min_n):
    """Grid connected components of xy points -> list of index arrays (largest first)."""
    if not len(xy):
        return []
    lo = xy.min(axis=0) - cell
    ij = np.floor((xy - lo) / cell).astype(int)
    occ = np.zeros(tuple(ij.max(axis=0) + 2), bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_closing(occ, iterations=1)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    ids = lab[ij[:, 0], ij[:, 1]]
    out = [np.where(ids == k)[0] for k in range(1, n + 1)]
    out = [o for o in out if len(o) >= min_n]
    out.sort(key=lambda o: -len(o))
    return out


def _find_dustbin(pts, tz, p):
    """The dustbin stands on the floor beside the table: its walls / interior are the largest depth component
    clearly below the table top and well above the floor. Rim = high quantile of that component's z."""
    zlo = float(p.get('bin_z_min', .2))
    m = (pts[:, 2] > zlo) & (pts[:, 2] < tz - float(p.get('bin_below_table', .012)))
    sub = pts[m]
    comps = _components(sub[:, :2], .02, int(p.get('bin_min_points', 800)))
    for idx in comps:
        c = sub[idx]
        lo, hi = np.quantile(c[:, :2], [.02, .98], axis=0)
        ext = hi - lo
        if max(ext) < .15 or max(ext) > .9:
            continue
        top = float(np.quantile(c[:, 2], .98))
        bottom = float(np.quantile(c[:, 2], .02))
        center = np.r_[(lo + hi) / 2, top]
        return dict(name='dustbin', center=center, top_z=top, bottom_z=bottom, half=(.5 * float(ext[0]), .5 * float(ext[1])),
                    long=np.array([1., 0, 0]), short=np.array([0., 1., 0]), lo=lo, hi=hi, n=int(len(c)))
    return None


def _split_long(c, max_len, min_n, depth=0):
    xy = c[:, :2] - c[:, :2].mean(axis=0)
    if len(c) < 2 * min_n or depth > 2:
        return [c]
    w, v = np.linalg.eigh(np.cov(xy.T))
    ax = v[:, -1]
    t = xy @ ax
    lo, hi = float(t.min()), float(t.max())
    if hi - lo <= max_len:
        return [c]
    edges = np.arange(lo, hi + .01, .01)
    k = np.clip(((t - lo) / .01).astype(int), 0, len(edges) - 1)
    cnt = np.bincount(k, minlength=len(edges)).astype(float)
    ztop = np.zeros(len(edges))
    np.maximum.at(ztop, k, c[:, 2] - c[:, 2].min())
    score = cnt * (ztop + .01)
    i0, i1 = int(.2 * len(edges)), max(int(.8 * len(edges)), int(.2 * len(edges)) + 1)
    cut = lo + .01 * (i0 + int(np.argmin(score[i0:i1])) + .5)
    a, b = c[t < cut], c[t >= cut]
    if len(a) < min_n or len(b) < min_n:
        return [c]
    return _split_long(a, max_len, min_n, depth + 1) + _split_long(b, max_len, min_n, depth + 1)


def _split_tall(c, tz, p):
    min_n = int(p.get('min_points', 60))
    tall_z = float(p.get('tall_split_z', .12))
    if float(np.quantile(c[:, 2], .98)) < tz + tall_z + .01 or max(np.ptp(c[:, :2], axis=0)) < .12:
        return [c]
    tall = c[c[:, 2] > tz + tall_z]
    if len(tall) < min_n // 2:
        return [c]
    cell = .01
    lo = c[:, :2].min(axis=0)
    ij = np.floor((c[:, :2] - lo) / cell).astype(int)
    occ = np.zeros(tuple(ij.max(axis=0) + 1), bool)
    tij = np.floor((tall[:, :2] - lo) / cell).astype(int)
    occ[tij[:, 0], tij[:, 1]] = True
    occ = ndimage.binary_dilation(occ, iterations=int(p.get('tall_split_dilate', 2)))
    inside = occ[ij[:, 0], ij[:, 1]]
    up, rest = c[inside], c[~inside]
    if len(rest) < min_n:
        return [c]
    lows = [rest[i] for i in _components(rest[:, :2], cell, min_n) if max(np.ptp(rest[i][:, :2], axis=0)) >= .08]
    if not lows:
        return [c]
    return [up] + lows


def _trim_lying(c, tz, jump=.035):
    xy = c[:, :2] - c[:, :2].mean(axis=0)
    w, v = np.linalg.eigh(np.cov(xy.T))
    t = xy @ v[:, -1]
    lo = float(t.min())
    k = ((t - lo) / .01).astype(int)
    nb = int(k.max()) + 1
    top = np.full(nb, np.nan)
    for i in range(nb):
        m = k == i
        if m.sum() >= 3:
            top[i] = float(np.quantile(c[m, 2], .95))
    med = float(np.nanmedian(top))
    high = np.where(np.isfinite(top), top > med + jump, False)
    if not high.any():
        return None
    keep = np.ones(nb, bool)
    i = 0
    while i < nb and (high[i] or not np.isfinite(top[i])):
        keep[i] = False
        i += 1
    j = nb - 1
    while j >= 0 and (high[j] or not np.isfinite(top[j])):
        keep[j] = False
        j -= 1
    if keep.all() or (~keep).sum() > .35 * nb or high[keep].any():
        return None
    out = c[keep[k]]
    return out if len(out) >= 30 else None


def _pca_wl(c):
    xy = c[:, :2] - c[:, :2].mean(axis=0)
    w, v = np.linalg.eigh(np.cov(xy.T))
    a = xy @ v[:, -1]
    b = xy @ v[:, 0]
    return float(np.quantile(b, .97) - np.quantile(b, .03)), float(np.quantile(a, .99) - np.quantile(a, .01))


def _split_wide(c, tz, p):
    min_n = int(p.get('min_points', 60))
    if len(c) < 2 * min_n or float(np.quantile(c[:, 2], .98)) > tz + float(p.get('tall_split_z', .12)):
        return [c]
    wd, ln = _pca_wl(c)
    if wd <= float(p.get('wide_split_w', .09)):
        return [c]
    xy = c[:, :2] - c[:, :2].mean(axis=0)
    w, v = np.linalg.eigh(np.cov(xy.T))
    best = None
    for d in (v[:, -1], v[:, 0], v[:, -1] + v[:, 0], v[:, -1] - v[:, 0]):
        lab = (xy @ d) > 0
        for _ in range(20):
            if lab.sum() < 3 or (~lab).sum() < 3:
                break
            dist = []
            for g in (lab, ~lab):
                q = xy[g]
                mu = q.mean(axis=0)
                _, vv = np.linalg.eigh(np.cov((q - mu).T))
                nrm = vv[:, 0]
                dist.append(np.abs((xy - mu) @ nrm))
            new = dist[0] < dist[1]
            if (new == lab).all():
                break
            lab = new
        for g in (True, False):
            idx = np.flatnonzero(lab == g)
            if len(idx) < 3:
                continue
            comps = _components(c[idx, :2], .01, 1)
            for o in comps[1:]:
                lab[idx[o]] = not g
        a, b = c[lab], c[~lab]
        if len(a) < min_n or len(b) < min_n:
            continue
        (wa, la), (wb, lb) = _pca_wl(a), _pca_wl(b)
        if max(wa, wb) > float(p.get('wide_part_w', .08)) or min(la, lb) < .08:
            continue
        if best is None or max(wa, wb) < best[0]:
            best = (max(wa, wb), a, b)
    return [c] if best is None else [best[1], best[2]]


def _find_objects(pts, tz, p, exclude=None):
    """Grounded depth clusters standing on the table plane (bottles upright or lying)."""
    x0, x1 = p.get('roi_x', [-.5, .65])
    y0, y1 = p.get('roi_y', [-.42, .3])
    keep = ((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)
            & (pts[:, 2] > tz + float(p.get('band_low', .007))) & (pts[:, 2] < tz + float(p.get('band_high', .35))))
    obj = pts[keep]
    if exclude is not None and len(obj):
        obj = exclude(obj)
    out = []
    parts = []
    for idx in _components(obj[:, :2], float(p.get('cell', .01)), int(p.get('min_points', 60))):
        for c0 in (_split_wide(obj[idx], tz, p) if p.get('wide_split', True) else [obj[idx]]):
            for c in _split_long(c0, float(p.get('split_len', .25)), int(p.get('min_points', 60))):
                parts += _split_tall(c, tz, p) if p.get('tall_split', True) else [c]
    for c in parts:
        ext = np.ptp(c[:, :2], axis=0)
        if max(ext) < .015 or max(ext) > float(p.get('max_extent', .32)):
            continue
        if float(np.quantile(c[:, 2], .02)) > tz + float(p.get('grounded_tol', .025)):
            continue
        try:
            g = infer_geometry(c, dict(normal=[0., 0., 1.], d=-tz, z_at_center=tz, source='table'), supported=True)
        except ValueError:
            continue
        if g['height'] < .015:
            continue
        if p.get('trim_lying', True) and g['height'] > float(p.get('trim_lying_h', .09)) \
                and not g['height'] > 1.3 * g['length']:
            c2 = _trim_lying(c, tz)
            if c2 is not None:
                try:
                    g = infer_geometry(c2, dict(normal=[0., 0., 1.], d=-tz, z_at_center=tz, source='table'), supported=True)
                    c = c2
                except ValueError:
                    pass
        h, wd, ln = float(g['height']), float(g['width']), float(g['length'])
        out.append(dict(center=_np(g['center']), top_z=float(g['top_z']), height=h, width=wd, length=ln,
                        short=_np(g['short_axis']), long=_np(g['long_axis']), upright=bool(h > 1.3 * ln),
                        n=int(len(c))))
    return out


def _gate_masks(dets, p):
    hi, lo, ov = float(p.get('sam3_min_score', .3)), float(p.get('sam3_low_score', .08)), float(p.get('sam3_low_overlap', .1))
    taken = []
    for d in sorted(dets, key=lambda r: -r['score']):
        m = d['mask']
        if d['score'] >= hi:
            taken.append(m)
        elif d['score'] >= lo and m.sum() > 0 and all((m & t).sum() < ov * m.sum() for t in taken):
            taken.append(m)
    return taken


def _masked_objects(pts_of_mask, masks, tz, p):
    out = []
    frac = float(p.get('sam3_keep_frac', .35))
    p = dict(p, grounded_tol=float(p.get('sam3_grounded_tol', .08)))
    for k, m in enumerate(masks):
        pts = pts_of_mask(m)
        if len(pts) < int(p.get('min_points', 60)):
            continue
        cl = _find_objects(pts, tz, p)
        if not cl:
            continue
        nmax = max(c['n'] for c in cl)
        for c in cl:
            if c['n'] >= frac * nmax:
                c['mask'] = k
                out.append(c)
    return out


class FastFK:
    """Precomputed serial chain base -> ee link from the robot URDF (encoder FK only), TCP offset along x."""

    def __init__(self, io, arm):
        robot = io.arms[arm]
        tree = io._trees[arm]
        names = list(robot.arm_joints_name)
        by_child = {j.find('child').get('link'): j for j in tree.findall('joint')}
        chain, link = [], robot.ee_link_name
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.find('parent').get('link')
        chain.reverse()
        self.steps = []
        for j in chain:
            axis_node = j.find('axis')
            axis = np.fromstring(axis_node.get('xyz', '1 0 0'), sep=' ') if axis_node is not None else np.array([1., 0, 0])
            k = names.index(j.get('name')) if j.get('name') in names else None
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            self.steps.append((_origin(j.find('origin')), K, k, j.get('type')))
        self.base = io.base_transform(arm)
        self.bias = float(robot.gripper_bias)

    def points(self, q):
        """World positions of every joint origin along the chain plus the TCP (encoder FK; for self-filtering)."""
        T = self.base.copy()
        I = np.eye(3)
        out = [T[:3, 3].copy()]
        for O, K, k, typ in self.steps:
            T = T @ O
            if k is not None and typ in ('revolute', 'continuous'):
                t = float(q[k])
                M = np.eye(4)
                M[:3, :3] = I + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)
                T = T @ M
            out.append(T[:3, 3].copy())
        out.append(T[:3, 3] + T[:3, 0] * self.bias)
        return np.array(out)

    def __call__(self, q):
        T = self.base.copy()
        I = np.eye(3)
        for O, K, k, typ in self.steps:
            T = T @ O
            if k is not None and typ in ('revolute', 'continuous'):
                t = float(q[k])
                M = np.eye(4)
                M[:3, :3] = I + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)
                T = T @ M
        T = T.copy()
        T[:3, 3] += T[:3, 0] * self.bias
        return T


class Lean:
    """All episode state for one run (stored in ctx.facts['lean'])."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.p = dict(ctx.params.get('lean') or {})
        self.io = ctx.skills.io
        self.skills = ctx.skills
        self.perc = ctx.perception
        self.sam3_calls = 0
        self.sam3 = None
        if self.p.get('sam3_mask', True):
            from agraph.local_vision import Sam3Client
            self.sam3 = Sam3Client(timeout=float(self.p.get('sam3_timeout', 60)))
        self.arms = list(self.io.arms)
        self.home_q = {a: _np(self.io.joints(a)).copy() for a in self.arms}
        self.home_tcp = {a: self.io.tcp(a) for a in self.arms}
        self.table_z = float(self.p.get('table_z_default', .74))
        self.containers = []
        self.groups = []
        self.items = []
        self.rounds = 0
        self.placed = 0
        self.attempts = 0
        self.fail_marks = []
        self.basket_fill = {}
        self.ik_calls = 0
        self.ik_time = 0.
        for a in self.arms:
            self.io.q[a] = _np(self.io.joints(a)).copy()
        self.limits = {}
        for a in self.arms:
            n = len(self.io.q[a])
            lo, hi = -np.full(n, np.pi * 3), np.full(n, np.pi * 3)
            robot = self.io.arms[a]
            names = list(getattr(robot, 'arm_joints_name', []) or [])
            trees = getattr(self.io, '_trees', {})
            for j in (trees[a].findall('joint') if a in trees else []):
                if j.get('name') in names and j.find('limit') is not None:
                    k = names.index(j.get('name'))
                    lo[k], hi[k] = float(j.find('limit').get('lower')), float(j.find('limit').get('upper'))
            phys = self.p.get('joint_limits_deg')
            if phys and len(phys) == n:
                lo = np.radians([float(v[0]) for v in phys]) + 1e-3
                hi = np.radians([float(v[1]) for v in phys]) - 1e-3
            self.limits[a] = (lo, hi)
        self.phases = None
        self._fk = {}
        for a in self.arms:
            try:
                f = FastFK(self.io, a)
                qt = _np(self.io.joints(a)) + .3
                if np.allclose(f(qt), self.io.tcp(a, q=qt), atol=1e-6):
                    self._fk[a] = f
                else:
                    self.ctx.log('lean_fastfk_mismatch', arm=a)
            except Exception as exc:
                self.ctx.log('lean_fastfk_unavailable', arm=a, error=f'{type(exc).__name__}: {exc}')
        self.reach_cache = {}
        self.known = []
        self.nudged = []
        self.pulled = []
        self.survey_at = 0
        self.toppled = []
        self.noik = {}
        self.ban_tilt = True
        self.bg = None
        self.bg_done = []
        if self.p.get('parallel_relay', False) and len(self.arms) > 1:
            self.bg_install()

    def log(self, event, **kw):
        for reserved in ('step', 't', 'event'):
            if reserved in kw:
                kw['_' + reserved] = kw.pop(reserved)
        self.ctx.log('lean_' + event, **kw)

    def remaining(self):
        return int(self.io.action_limit) - int(self.io.action_count)

    def guard(self):
        if self.io.stopped or self.io.action_count >= self.io.action_limit:
            raise BudgetExhausted()

    def home_cost(self):
        step = float(self.p.get('home_step', .2))
        need = 0
        for a in self.arms:
            need = max(need, float(np.max(np.abs(_np(self.io.joints(a)) - self.home_q[a]))))
        return int(np.ceil(need / step)) + int(self.p.get('home_settle', 4)) + 8

    def ik(self, arm, T, seed=None):
        q = self.dls(arm, T, _np(self.io.q[arm]) if seed is None else seed, mode='full', iters=100)
        if q is not None:
            return q
        t0 = time.monotonic()
        self.ik_calls += 1
        try:
            q = self.wrap(arm, _np(self.io.solve(arm, T)['joint_value']))
            lo, hi = self.limits[arm]
            if np.all(q >= lo) and np.all(q <= hi):
                return q
            self.native_out_of_limits = getattr(self, 'native_out_of_limits', 0) + 1
        except IKFailure:
            pass
        except Exception as exc:
            self.log('ik_error', arm=arm, error=f'{type(exc).__name__}: {exc}')
        finally:
            self.ik_time += time.monotonic() - t0
        return self.solve_seeds(arm, T)

    def solve_seeds(self, arm, T):
        """Local IK from several in-limit seeds (commanded joints, start joints, parked joints); the solution
        closest to the commanded joints wins."""
        lo, hi = self.limits[arm]
        cur = _np(self.io.q[arm])
        seeds = [cur, self.home_q[arm], getattr(self, '_park_q', {}).get(arm)] + list(self.p.get('extra_seeds', []))
        best = None
        for sd in seeds[1:]:
            if sd is None:
                continue
            q = self.dls(arm, T, np.clip(_np(sd), lo, hi), mode='full', iters=150)
            if q is not None:
                d = float(np.max(np.abs(q - cur)))
                if best is None or d < best[0]:
                    best = (d, q)
                if d < .8:
                    break
        return None if best is None else best[1]

    def wrap(self, arm, q, ref=None):
        """Equivalent joint vector (2*pi shifts) nearest to ``ref`` (default: commanded joints), within limits."""
        ref = _np(self.io.q[arm]) if ref is None else _np(ref)
        lo, hi = self.limits[arm]
        out = q.copy()
        for k in range(len(q)):
            best = q[k]
            for m in (-2, -1, 0, 1, 2):
                v = q[k] + 2 * np.pi * m
                if lo[k] <= v <= hi[k] and abs(v - ref[k]) < abs(best - ref[k]):
                    best = v
            out[k] = best
        return out

    def fk(self, arm, q):
        f = self._fk.get(arm)
        return f(q) if f is not None else self.io.tcp(arm, q=q)

    def dls(self, arm, T_goal, q0, mode='full', iters=80, tol_p=.0015, tol_r=.015, max_tilt=.7, w_rot=.35):
        """Local damped-least-squares IK seeded at q0 (keeps the current branch). mode 'full': position +
        orientation; 'down': position + approach axis (TCP x) toward world -z, yaw free. Returns q or None."""
        t0 = time.monotonic()
        lo, hi = self.limits[arm]
        q = np.clip(_np(q0), lo, hi)
        pg, Rg = T_goal[:3, 3], T_goal[:3, :3]
        down = np.array([0., 0., -1.])

        def err(T):
            ep = pg - T[:3, 3]
            if mode == 'full':
                er = Rotation.from_matrix(Rg @ T[:3, :3].T).as_rotvec()
            else:
                er = np.cross(T[:3, 0], down)
            return np.r_[ep, w_rot * er], float(np.linalg.norm(ep)), float(np.linalg.norm(er))

        ok = None
        try:
            for _ in range(iters):
                T = self.fk(arm, q)
                e, ep, er = err(T)
                if mode == 'full' and ep < tol_p and er < tol_r:
                    ok = q
                    break
                if mode == 'down' and ep < tol_p and (er < .03 or np.arccos(np.clip(-T[2, 0], -1, 1)) < max_tilt * .5):
                    ok = q
                    break
                J = np.zeros((6, len(q)))
                for k in range(len(q)):
                    dq = np.zeros(len(q))
                    dq[k] = 1e-4
                    e2, _, _ = err(self.fk(arm, q + dq))
                    J[:, k] = -(e2 - e) / 1e-4
                lam = .02
                step = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
                m = float(np.max(np.abs(step)))
                if m > .25:
                    step *= .25 / m
                q = np.clip(q + step, lo, hi)
            if ok is None and mode == 'down':
                T = self.fk(arm, q)
                _, ep, _ = err(T)
                if ep < tol_p * 2 and np.arccos(np.clip(-T[2, 0], -1, 1)) < max_tilt:
                    ok = q
        finally:
            self.ik_time += time.monotonic() - t0
            self.ik_calls += 1
        return ok

    def phase(self, name):
        if self.phases is not None:
            self.phases.append((name, int(self.io.action_count)))
        if self.p.get('diag_phases', True):
            row = dict(phase=name, at=int(self.io.action_count))
            for a in self.arms:
                row[a] = dict(q=np.round(self.io.joints(a), 3).tolist(), cmd=np.round(_np(self.io.q[a]), 3).tolist(),
                              tcp=np.round(self.io.tcp(a)[:3, 3], 3).tolist(),
                              ax=np.round(self.io.tcp(a)[:3, 0], 2).tolist(), g=self.io.g[a])
            self.log('phase', **row)

    def drive(self, goals, grips=None, step=.15, settle_tol=.03, max_settle=4, smooth=False, decel=True):
        """Joint-space ramp of the commanded joints of every arm in ``goals`` toward its goal, at most
        ``step`` rad per joint per native action; then up to ``max_settle`` hold actions until the
        measured joints are within ``settle_tol``. ``smooth`` (used while holding an object): the per-action
        step grows by at most ``smooth_acc`` from the previous action's step (no jerk at the start) and, with
        ``decel``, shrinks to max(smooth_floor, smooth_gain * remaining) near the goal (no hard stop).
        Returns native actions used."""
        grips = dict(grips or {})
        for a, g in grips.items():
            self.io.g[a] = g
        used = 0
        goals = {a: _np(q) for a, q in goals.items()}
        acc = float(self.p.get('smooth_acc', .03))
        gain = float(self.p.get('smooth_gain', .35))
        floor = float(self.p.get('smooth_floor', .012))
        spd = getattr(self, '_spd', None)
        if spd is None:
            spd = self._spd = {}
        while True:
            far = {a: goals[a] - _np(self.io.q[a]) for a in goals}
            if all(float(np.max(np.abs(d))) < 1e-4 for d in far.values()):
                break
            self.guard()
            for a, d in far.items():
                m = float(np.max(np.abs(d)))
                sp = step
                if smooth:
                    sp = min(sp, spd.get(a, 0.) + acc)
                    if decel:
                        sp = min(sp, max(floor, gain * m))
                self.io.q[a] = _np(self.io.q[a]) + d * min(1., sp / max(m, 1e-12))
                spd[a] = min(sp, m)
            self.io.step()
            used += 1
        if not smooth or decel:
            for a in goals:
                spd[a] = 0.
        for _ in range(int(max_settle)):
            err = max(float(np.max(np.abs(_np(self.io.joints(a)) - goals[a]))) for a in goals)
            if err < settle_tol:
                break
            self.guard()
            self.io.step()
            used += 1
        return used

    def hold(self, n, grips=None):
        for a, g in (grips or {}).items():
            self.io.g[a] = g
        used = 0
        for _ in range(int(n)):
            self.guard()
            self.io.step()
            used += 1
        return used

    def pose(self, R, xyz):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = xyz
        return T

    def line(self, arm, T_goal, grip, step, seg=.05, settle_tol=.03, max_settle=4, mode='full', smooth=False):
        """Cartesian straight line in <=seg m pieces (orientation slerped), each piece solved by local DLS IK
        seeded from the previous piece (no branch flips), falling back to native IK (wrapped). Returns (actions, ok)."""
        T0 = self.io.tcp(arm)
        start = T0[:3, 3]
        goal = T_goal[:3, 3]
        rots = Rotation.from_matrix(np.stack([T0[:3, :3], T_goal[:3, :3]]))
        ang = float((rots[1] * rots[0].inv()).magnitude())
        n = max(1, int(np.ceil(max(np.linalg.norm(goal - start) / seg, ang / .35))))
        from scipy.spatial.transform import Slerp
        slerp = Slerp([0., 1.], rots)
        used = 0
        seed = _np(self.io.q[arm])
        for k in range(1, n + 1):
            T = T_goal.copy()
            T[:3, 3] = start + (goal - start) * k / n
            if mode == 'full':
                T[:3, :3] = slerp([k / n]).as_matrix()[0]
            q = self.dls(arm, T, seed, mode=mode, iters=80 if mode == 'full' else 150)
            if q is None:
                q = self.ik(arm, T)
                if q is not None and float(np.max(np.abs(q - seed))) > 1.2:
                    self.log('ik_jump', arm=arm, jump=round(float(np.max(np.abs(q - seed))), 3))
            if q is None:
                return used, False
            seed = q
            used += self.drive({arm: q}, {arm: grip}, step=step,
                               settle_tol=settle_tol if k == n else .08, max_settle=max_settle if k == n else 1,
                               smooth=smooth, decel=(k == n))
        return used, True

    def down_frame(self, closing, tilt_deg=0., long_axis=None):
        closing = _np(closing).copy()
        closing[2] = 0
        closing /= np.linalg.norm(closing)
        long_axis = np.cross(closing, [0., 0., 1.]) if long_axis is None else _np(long_axis)
        t = np.radians(tilt_deg)
        x = long_axis * np.sin(t) - np.array([0., 0., 1.]) * np.cos(t)
        x /= np.linalg.norm(x)
        y = closing - x * float(closing @ x)
        y /= np.linalg.norm(y)
        return np.column_stack((x, y, np.cross(x, y)))

    def hand_min_z(self, arm, T):
        try:
            return float(self.io.hand_min_z(arm, T))
        except Exception:
            return float(T[2, 3]) - .03

    def park_goals(self):
        goals = {}
        back = self.p.get('park_back_xyz') or []
        cam = None
        if back:
            try:
                f = self.perc._new_frame('park_check')
                cam = (_np(f['K']), _np(f['T_world_camera']), f['depth'].shape)
            except Exception as exc:
                self.log('park_check_frame_failed', error=f'{type(exc).__name__}: {exc}')
        for a in self.arms:
            sign = -1. if a == 'left' else 1.
            R = self.home_tcp[a][:3, :3]
            for c in (back if cam is not None else []):
                xyz = np.array([sign * abs(c[0]), c[1], c[2]])
                T = self.pose(R, xyz)
                q = self.dls(a, T, self.home_q[a], mode='full', iters=150)
                if q is None:
                    continue
                try:
                    pts = self.io.hand_points(a, self.fk(a, q))
                    uv = project(pts, cam[0], cam[1])
                    h, w = cam[2]
                    inside = float(((uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)).mean()) if len(uv) else 1.
                    front = len(uv) / max(len(pts), 1)
                except Exception as exc:
                    self.log('park_check_failed', arm=a, error=f'{type(exc).__name__}: {exc}')
                    continue
                self.log('park_back_candidate', arm=a, xyz=xyz.round(3).tolist(), inside=round(inside * front, 3))
                if inside * front <= float(self.p.get('park_back_max_inside', .0)):
                    goals[a] = q
                    break
            if a in goals:
                continue
            q = (self.p.get('park_q') or {}).get(a)
            if q is not None and len(q) == len(self.home_q[a]):
                lo, hi = self.limits[a]
                goals[a] = np.clip(_np(q), lo, hi)
                continue
            sign = -1. if a == 'left' else 1.
            R = self.home_tcp[a][:3, :3]
            for c in self.p.get('park_xyz', []):
                xyz = np.array([sign * abs(c[0]), c[1], c[2]])
                q = self.ik(a, self.pose(R, xyz))
                if q is not None:
                    goals[a] = q
                    break
        self.log('park_goal', goals={a: np.round(q, 3).tolist() for a, q in goals.items()})
        return goals

    def park(self):
        if not hasattr(self, '_park_q'):
            self._park_q = self.park_goals()
        goals = dict(self._park_q)
        used = self.bg_finish()
        if goals:
            for a in goals:
                T = self.io.tcp(a)
                zl = float(self.p.get('park_lift_z', self.table_z + .16))
                if T[2, 3] < zl - .02 and float(np.max(np.abs(_np(self.io.q[a]) - goals[a]))) > .05:
                    up = T.copy()
                    up[2, 3] = zl
                    u, _ = self.line(a, up, self.io.g[a], step=float(self.p.get('free_step', .15)))
                    used += u
            used += self.drive(goals, {a: 1 for a in goals}, step=float(self.p.get('free_step', .15)))
        return used

    def hand_in_view(self, frame):
        K, T = _np(frame['K']), _np(frame['T_world_camera'])
        h, w = frame['depth'].shape
        out = {}
        for a in self.arms:
            try:
                pts = self.io.hand_points(a, self.io.tcp(a), self.io.fingers(a))
                uv = project(pts, K, T)
                inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                out[a] = round(float(inside.mean()) if len(uv) else 0., 3)
            except Exception as exc:
                out[a] = f'err {type(exc).__name__}'
        return out

    def segment(self, f, box):
        h, w = f['depth'].shape
        box = np.clip(_np(box), 0, [w, h, w, h])
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            raise ValueError('box outside frame')
        mask, score, _ = self.perc.segmenter.segment(f['png'], f['rgb_sha256'], box)
        if score < .5 or mask.sum() < 30:
            raise ValueError(f'sam uncertain {score:.2f} {int(mask.sum())}')
        K, T = _np(f['K']), _np(f['T_world_camera'])
        raw = backproject(f['depth'], K, T, mask)
        cloud = self.perc.exclude(raw)
        scene = backproject(f['depth'], K, T, ~mask, stride=3)
        try:
            support = fit_support_plane(scene, cloud)
        except ValueError:
            support = dict(normal=[0., 0., 1.], d=-self.table_z, z_at_center=self.table_z, source='prior')
        g = infer_geometry(cloud, support, supported=True)
        return g, mask, box

    def ask(self, purpose, prompt, image, schema):
        for attempt in range(2):
            try:
                return self.ctx.agent.ask(purpose, prompt, images=[image], schema=schema)
            except SemanticUnavailable as exc:
                self.log('semantic_unavailable', purpose=purpose, attempt=attempt, error=str(exc))
        return None

    def semantic_image(self, f):
        s = float(self.p.get('semantic_upscale', 2.0))
        if s <= 1.:
            return f['rgb_path'], 1.
        try:
            from PIL import Image
            h, w = f['rgb'].shape[:2]
            path = str(f['directory'] / f'rgb_x{s:g}.png')
            Image.fromarray(f['rgb']).resize((int(round(w * s)), int(round(h * s))), Image.BICUBIC).save(path)
            return path, s
        except Exception as exc:
            self.log('upscale_failed', error=f'{type(exc).__name__}: {exc}')
            return f['rgb_path'], 1.

    def survey(self):
        """Park arms, capture ONE head frame, depth only (no semantic call): table plane from the height histogram,
        the dustbin = the large depth component below the table top next to the table (its walls / floor), the
        bottles = grounded depth clusters standing on the table plane. Fills containers / items."""
        used = self.park()
        f = self.perc._new_frame('survey%d' % self.rounds)
        self.log('survey_frame', frame=f['frame'], hands_in_view=self.hand_in_view(f), parked_actions=used)
        K, Tc = _np(f['K']), _np(f['T_world_camera'])
        pts = backproject(f['depth'], K, Tc, stride=1)
        pts = pts[np.isfinite(pts).all(axis=1)]
        tz = _table_height(pts, self.table_z)
        self.table_z = tz
        if not self.containers:
            c = _find_dustbin(pts, tz, self.p)
            if c is not None:
                self.containers.append(c)
            else:
                self.log('dustbin_not_found', table_z=round(tz, 4))
                self.rounds += 1
                return used, 'dustbin_not_found'
        self.groups = [dict(id='A', category='bottle', container=0)]
        try:
            excl = lambda cl: self.perc.exclude(cl, radius=float(self.p.get('hand_radius', .03)))
            excl(pts[:2])
        except TypeError:
            excl = self.perc.exclude
        pts = self.drop_arm_points(pts, tz)
        items = []
        found = None
        if self.sam3 is not None:
            try:
                t0 = time.time()
                er = int(self.p.get('sam3_erode', 1))
                dets = self.sam3.detect(f['rgb'], list(self.p.get('sam3_prompts', ['bottle'])),
                                        min_score=float(self.p.get('sam3_low_score', .08)), keep=int(self.p.get('sam3_keep', 12)))
                masks = [ndimage.binary_erosion(m, iterations=er) if er > 0 else m for m in _gate_masks(dets, self.p)]

                def pts_of_mask(m):
                    q = backproject(f['depth'], K, Tc, m)
                    q = q[np.isfinite(q).all(axis=1)]
                    q = self.drop_arm_points(q, tz)
                    return excl(q) if len(q) else q
                found = _masked_objects(pts_of_mask, masks, tz, self.p)
                self.sam3_calls += 1
                self.log('sam3_survey', dets=[dict(score=round(float(d['score']), 3), mbox=[int(v) for v in d['mbox']], px=int(d['px']))
                                              for d in dets], kept=len(found), s=round(time.time() - t0, 2))
            except Exception as exc:
                self.log('sam3_failed', error=f'{type(exc).__name__}: {exc}'[:300])
                found = None
        if found is None:
            found = _find_objects(pts, tz, self.p, excl)
        for cl in found:
            c = cl['center']
            if self.in_container(c, margin=.01):
                continue
            items.append(dict(label='bottle', group='A', center=c, top_z=cl['top_z'], height=cl['height'],
                              short=cl['short'], long=cl['long'], width=cl['width'], length=cl['length'],
                              upright=cl['upright'], n=cl['n'], box=None, frame=f['frame']))
            if cl['upright'] and self.p.get('upright_recenter', True):
                v = c[:2] - Tc[:2, 3]
                v = v / max(np.linalg.norm(v), 1e-9)
                it = items[-1]
                sh = abs(float(_np(cl['short'])[:2] @ v))
                d = float(np.clip(.5 * (cl['length'] - cl['width']) * sh, 0., float(self.p.get('upright_recenter_max', .015))))
                it['center'] = c + np.r_[v * d, 0.]
                it['width'] = max(float(cl['width']), float(cl['length']))
                it['recenter'] = round(d, 4)
        if not self.known:
            for it in items:
                it['kid'] = len(self.known)
                self.known.append(dict(label=it['label'], group=it['group'], center=it['center'].copy(), state='loose'))
        else:
            self.match_known(items)
        self.items = items
        self.log('survey', round=self.rounds, frame=f['frame'], table_z=round(self.table_z, 4),
                 containers=[dict(name=c['name'], center=c['center'].round(3).tolist(), top_z=round(c['top_z'], 3),
                                  half=[round(v, 3) for v in c['half']], n=c.get('n')) for c in self.containers],
                 items=[dict(center=i['center'].round(3).tolist(), top=round(i['top_z'], 3), w=round(i['width'], 3),
                             l=round(i['length'], 3), h=round(i['height'], 3), up=i['upright'], n=i['n'], rc=i.get('recenter'))
                        for i in items])
        self.survey_at = int(self.io.action_count)
        self.rounds += 1
        return used, None

    def drop_arm_points(self, pts, tz):
        """it5b: remove above-table depth points within arm_radius of the parked arms' link chain (joint origins and TCP from encoder FK + URDF, densified segments)."""
        r = float(self.p.get('arm_radius', .07))
        if r <= 0:
            return pts
        above = pts[:, 2] > tz + .005
        if not above.any():
            return pts
        segs = []
        for a in self.arms:
            f = self._fk.get(a)
            if f is None:
                continue
            try:
                J = f.points(_np(self.io.joints(a)))
                if self.rounds == 0:
                    self.log('arm_chain', arm=a, pts=J.round(3).tolist())
            except Exception as exc:
                self.log('arm_points_failed', arm=a, error=f'{type(exc).__name__}: {exc}')
                continue
            for p0, p1 in zip(J[:-1], J[1:]):
                n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / (r / 2))))
                segs.extend(p0 + (p1 - p0) * t for t in np.linspace(0., 1., n + 1))
        if not segs:
            return pts
        from scipy.spatial import cKDTree
        tree = cKDTree(np.array(segs))
        idx = np.flatnonzero(above)
        d, _ = tree.query(pts[idx], k=1, distance_upper_bound=r)
        drop = idx[np.isfinite(d)]
        if len(drop):
            self.log('arm_points_dropped', n=int(len(drop)))
            keep = np.ones(len(pts), bool)
            keep[drop] = False
            pts = pts[keep]
        return pts

    def match_known(self, items):
        """Re-survey identity: a newly seen object within match_radius of an unsorted known object (greedy, nearest
        first) keeps that object's FIRST group; others become new known objects with the group just given."""
        rad = float(self.p.get('match_radius', .05))
        pairs = []
        for i, it in enumerate(items):
            for k, kn in enumerate(self.known):
                if kn['state'] == 'placed':
                    continue
                d = float(np.linalg.norm(it['center'][:2] - kn['center'][:2]))
                if d < rad:
                    pairs.append((d, i, k))
        used_i, used_k = set(), set()
        for d, i, k in sorted(pairs):
            if i in used_i or k in used_k:
                continue
            used_i.add(i)
            used_k.add(k)
            it, kn = items[i], self.known[k]
            if it['group'] != kn['group']:
                self.log('group_kept', label=it['label'], new_group=it['group'], kept=kn['group'], dist=round(d, 3))
                it['group'] = kn['group']
            it['kid'] = k
            kn['center'] = it['center'].copy()
            if kn['state'] != 'dropped':
                kn['state'] = 'loose'
        for i, it in enumerate(items):
            if i in used_i:
                continue
            drop = [k for k, kn in enumerate(self.known) if kn['state'] == 'dropped' and kn['group'] == it['group']
                    and k not in used_k]
            if drop:
                k = drop[0]
                used_k.add(k)
                it['kid'] = k
                self.known[k].update(center=it['center'].copy(), state='loose')
                continue
            it['kid'] = len(self.known)
            self.known.append(dict(label=it['label'], group=it['group'], center=it['center'].copy(), state='loose'))

    def failed_closings(self, item):
        """Unit xy closing axes of earlier failed grasps of this object near its current position."""
        k = item.get('kid')
        if k is None or k >= len(self.known):
            return []
        out = []
        for xy, cl in self.known[k].get('fails', []):
            if np.linalg.norm(_np(xy) - item['center'][:2]) < float(self.p.get('fail_radius', .04)):
                out.append(_np(cl))
        return out

    def note_fail(self, item, closing):
        k = item.get('kid')
        if k is None or k >= len(self.known) or closing is None:
            return
        cl = _np(closing)[:2]
        if np.linalg.norm(cl) < 1e-6:
            return
        self.known[k].setdefault('fails', []).append((item['center'][:2].copy(), cl / np.linalg.norm(cl)))

    def _gone(self, item):
        k = item.get('kid')
        if k is None or k >= len(self.known):
            return False
        return self.known[k]['state'] in ('placed', 'dropped', 'relayed')

    def mark(self, item, state, xy=None):
        k = item.get('kid')
        if k is None or k >= len(self.known):
            return
        self.known[k]['state'] = state
        if state == 'relayed':
            self.known[k]['was_relayed'] = True
        if xy is not None:
            self.known[k]['center'] = np.r_[_np(xy)[:2], self.known[k]['center'][2]]

    def in_container(self, xyz, margin=0.):
        for c in self.containers:
            d = _np(xyz)[:2] - c['center'][:2]
            if abs(d @ c['long'][:2]) <= c['half'][0] + margin and abs(d @ c['short'][:2]) <= c['half'][1] + margin:
                return c
        return None

    def bind_groups(self, items):
        """Group -> container: minimise the summed distance of each group's objects to its container."""
        ids = [g['id'] for g in self.groups]
        n = min(len(ids), len(self.containers))
        best, best_cost = None, np.inf
        for perm in itertools.permutations(range(len(self.containers)), n):
            cost = 0.
            for gi, ci in zip(range(n), perm):
                for it in items:
                    if it['group'] == ids[gi]:
                        cost += float(np.linalg.norm(it['center'][:2] - self.containers[ci]['center'][:2]))
            if cost < best_cost:
                best, best_cost = perm, cost
        for gi, g in enumerate(self.groups):
            g['container'] = None if best is None or gi >= n else int(best[gi])
        self.log('bind', groups=self.groups, cost=round(float(best_cost), 3) if best is not None else None)

    def container_for(self, item):
        for g in self.groups:
            if g['id'] == item['group']:
                return g.get('container')
        return None

    def grasp_options(self, arm, item):
        """Candidate (R, grasp_xyz, tilt, offset): top-down with closing along the short axis, then yawed closings
        whose observed extent still fits the jaw, then tilted short-axis grasps; each also at grasp points shifted
        along the long axis (elongated objects next to a container wall / neighbour), smallest shift first."""
        c = _np(item['center'])
        depth = float(np.clip(float(self.p.get('grasp_depth_frac', .45)) * item['height'],
                              float(self.p.get('grasp_depth', .022)), float(self.p.get('grasp_depth_max', .035))))
        if item.get('upright'):
            depth = float(self.p.get('upright_depth', .05))
        span = float(self.p.get('jaw_span', .085))
        z = max(item['top_z'] - min(depth, .6 * item['height']), self.table_z + .005)
        if not item.get('upright'):
            nf = len(self.failed_closings(item))
            if nf:
                z = max(z - float(self.p.get('fail_lower', .015)) * nf, self.table_z + .5 * float(item['height']) - .01,
                        self.table_z + .012)
        sh, lg = _np(item['short']), _np(item['long'])
        room = max(0., .5 * item['length'] - float(self.p.get('end_margin', .015)))
        offsets = [0.] + [s * o for o in self.p.get('grasp_offsets', [.025, .05, .075]) if o <= room for s in (1., -1.)]
        out = []
        failed = self.failed_closings(item)
        ypref = float(self.p.get('ypref_gain', .25))
        for off in offsets:
            xy = c[:2] + lg[:2] * off
            cands = []
            for yaw in self.p.get('grasp_yaws', [0, 30, -30, 60, -60, 90]):
                t = np.radians(yaw)
                cl = np.cos(t) * sh + np.sin(t) * lg
                fit = abs(np.cos(t)) * item['width'] + abs(np.sin(t)) * item['length']
                if yaw and fit > span - .012:
                    continue
                u = cl[:2] / max(np.linalg.norm(cl[:2]), 1e-9)
                key = -abs(float(u[1])) + (ypref if yaw else 0.)
                if any(abs(float(u @ fc)) > np.cos(np.radians(35)) for fc in failed):
                    key += 10.
                cands.append((key, abs(yaw), cl))
            cands.sort(key=lambda t: (t[0], t[1]))
            for _, _, cl in cands:
                for s in (1., -1.):
                    out.append((self.down_frame(s * cl), np.array([xy[0], xy[1], z]), 0, off))
        if item.get('upright') and self.p.get('side_grasp', True) and self.p.get('side_before_tilt', True):
            out += self.side_options(arm, item)
        if (item.get('upright') and self.ban_tilt
                and float(item['height']) > float(self.p.get('upright_tilt_max_h', .18))):
            offsets = []
        for off in offsets:
            xy = c[:2] + lg[:2] * off
            for t in self.p.get('tilts', [20, -20, 35, -35]):
                if t == 0:
                    continue
                for s in (1., -1.):
                    out.append((self.down_frame(s * sh, t, np.cross(s * sh, [0, 0, 1.])), np.array([xy[0], xy[1], z]), t, off))
        if item.get('upright') and self.p.get('side_grasp', True) and not self.p.get('side_before_tilt', True):
            out += self.side_options(arm, item)
        return out

    def side_options(self, arm, item):
        """Horizontal grasps of an upright bottle: approach axis level, pointing from the arm base toward the
        bottle (rotated by side_yaws), closing axis horizontal; grasp height side_frac of the bottle height (above
        its centre of mass) but at least side_min_above_table. Tagged tilt=90."""
        c = _np(item['center'])
        base = self.io.base_transform(arm)[:3, 3]
        d0 = c[:2] - base[:2]
        d0 /= max(np.linalg.norm(d0), 1e-9)
        h = float(item['height'])
        frac = float(self.p.get('side_frac', .6))
        if h > float(self.p.get('side_wide_h', .2)) and max(float(item['width']), float(item['length'])) >= float(self.p.get('side_wide_l', .058)):
            frac = float(self.p.get('side_frac_wide', .42))
        z = self.table_z + float(np.clip(frac * h, float(self.p.get('side_min_above_table', .06)),
                                         h - .03))
        out = []
        for yaw in self.p.get('side_yaws', [0, 25, -25, 50, -50]):
            t = np.radians(yaw)
            d = np.array([np.cos(t) * d0[0] - np.sin(t) * d0[1], np.sin(t) * d0[0] + np.cos(t) * d0[1], 0.])
            y = np.cross([0., 0., 1.], d)
            for sgn in (1., -1.):
                R = np.column_stack((d, sgn * y, np.cross(d, sgn * y)))
                out.append((R, np.array([c[0], c[1], z]), 90, 0.))
        return out

    def boxes_except(self, item):
        """Observed obstacle boxes (containers + other loose objects): (center_xy, long_xy, short_xy, half_l, half_w, top)."""
        out = []
        for c in self.containers:
            out.append((c['center'][:2], c['long'][:2], c['short'][:2], c['half'][0], c['half'][1], c['top_z']))
        for o in self.items:
            if o is item:
                continue
            out.append((o['center'][:2], o['long'][:2], o['short'][:2], .5 * o['length'], .5 * o['width'], o['top_z']))
        return out

    def hand_hits(self, arm, T, item, margin=.006, fingers=None):
        """Open-hand points at pose T inside any observed obstacle box (count). Vertical descent: the swept column
        above T only gets higher, so checking T is enough. ``fingers``: finger joint values to test (default: the
        full open..closed sweep)."""
        try:
            pts = self.io.hand_points(arm, T) if fingers is None else self.io.hand_points(arm, T, fingers)
        except Exception:
            return 0
        hits = 0
        for cxy, lx, sx, hl, hw, top in self.boxes_except(item):
            low = pts[pts[:, 2] < top + .004]
            if not len(low):
                continue
            d = low[:, :2] - cxy
            inside = (np.abs(d @ lx) < hl + margin) & (np.abs(d @ sx) < hw + margin)
            hits += int(inside.sum())
        return hits

    def plan_pick(self, arm, item):
        key = (arm, item.get('kid'), bool(self.ban_tilt), bool(item.get('upright')))
        xy0 = self.noik.get(key)
        if (key[1] is not None and xy0 is not None
                and np.linalg.norm(_np(xy0) - item['center'][:2]) < float(self.p.get('noik_radius', .015))):
            return None
        plan = self._plan_pick_any(arm, item)
        if plan is None and key[1] is not None:
            self.noik[key] = item['center'][:2].copy()
        return plan

    def _plan_pick_any(self, arm, item):
        plan = self._plan_pick(arm, item, avoid=True)
        if plan is None:
            plan = self._plan_pick(arm, item, avoid=False)
            if plan is not None:
                plan['hits_allowed'] = True
        return plan

    def _plan_pick(self, arm, item, avoid=True):
        """First feasible grasp in grasp_options order (for the leading pair, both closing signs, lower joint motion
        wins). The grasp is raised until the open hand clears the table; the pre-grasp is solved locally from the
        grasp joints so the descent stays on one IK branch. Returns dict or None."""
        clear = float(self.p.get('table_clear', .004))
        pre_h = float(self.p.get('pre_height', .09))
        if item.get('upright'):
            pre_h = float(self.p.get('upright_pre_height', .06))
        best = None
        for idx, (R, xyz, tilt, off) in enumerate(self.grasp_options(arm, item)):
            if best is not None and (idx % 2 == 0):
                break
            T = self.pose(R, xyz)
            lo = self.hand_min_z(arm, T)
            if lo < self.table_z + clear:
                T[2, 3] += self.table_z + clear - lo
            hits = self.hand_hits(arm, T, item) if avoid else 0
            pre_g = 1.
            if hits and self.p.get('preshape', True):
                cl = R[:, 1]
                ext = abs(float(cl @ _np(item['short']))) * item['width'] + abs(float(cl @ _np(item['long']))) * item['length']
                v = .5 * (ext + 2 * float(self.p.get('preshape_margin', .012)) + .003)
                lo_v, hi_v = float(self.p.get('finger_min', -.01)), float(self.p.get('finger_max', .044))
                if v < hi_v - .006 and self.hand_hits(arm, T, item, fingers=[v, lo_v]) == 0:
                    pre_g = float(np.clip((v - lo_v) / (hi_v - lo_v), .2, 1.))
                    hits = 0
            if hits:
                rejected = getattr(self, '_hit_rejects', 0)
                self._hit_rejects = rejected + 1
                continue
            q = self.ik(arm, T)
            if q is None:
                continue
            P = T.copy()
            P[:3, 3] -= R[:, 0] * (float(self.p.get('side_pre_back', .10)) if tilt == 90 else pre_h)
            qp = self.dls(arm, P, q, mode='full', iters=150)
            if qp is None and tilt == 90 and float(self.p.get('side_pre_back', .10)) > pre_h:
                P = T.copy()
                P[:3, 3] -= R[:, 0] * pre_h
                qp = self.dls(arm, P, q, mode='full', iters=150)
            if qp is None:
                continue
            cost = float(np.max(np.abs(qp - _np(self.io.q[arm]))))
            if best is None or cost < best['cost']:
                best = dict(T=T, P=P, q=q, qp=qp, tilt=tilt, cost=cost, option=idx, offset=off, pre_g=pre_g)
        return best

    def place_xyz(self, ci, below):
        """Release TCP position over the dustbin opening: toward the table side of the observed opening (shorter
        reach), object bottom drop_clear above the rim. Successive bottles shift along y (place_offsets_y)."""
        c = self.containers[ci]
        k = self.basket_fill.get(ci, 0)
        lo, hi = _np(c.get('lo', c['center'][:2] - c['half'])), _np(c.get('hi', c['center'][:2] + c['half']))
        x = float(np.clip(hi[0] - float(self.p.get('drop_from_table_edge', .10)), lo[0] + .08, hi[0] - .04))
        offs = list(self.p.get('place_offsets_y', [0., -.05, .05]))
        y = float(np.clip(c['center'][1] + offs[k % len(offs)], lo[1] + .08, hi[1] - .08))
        z = c['top_z'] + max(float(self.p.get('drop_clear', .03)) + below, .025)
        return np.array([x, y, z])

    def pitched(self, pitch_deg, closing, lean=None):
        """Hand frame: approach axis pitched by pitch_deg from straight down toward horizontal direction ``lean``
        (default +y), closing axis horizontal."""
        t = np.radians(pitch_deg)
        d = np.array([0., 1., 0.]) if lean is None else _np(lean).copy()
        d[2] = 0
        d /= max(np.linalg.norm(d), 1e-9)
        x = d * np.sin(t) - np.array([0., 0., 1.]) * np.cos(t)
        c = _np(closing).copy()
        c[2] = 0
        c = c - x * float(c @ x)
        if np.linalg.norm(c) < 1e-6:
            c = np.cross(x, [0., 0., 1.])
        c /= np.linalg.norm(c)
        return np.column_stack((x, c, np.cross(x, c)))

    def place_plan(self, arm, ci, below, seed=None, cz_want=None):
        """Release pose over container ci: straight-down first, then 20/35/50 deg forward pitch, keeping the
        current closing direction (or rotated 90 deg). The variant that worked last for (arm, ci) is tried first;
        a pair (arm, ci) that never solved is skipped after one full failed search. With ``cz_want`` (high-carry
        height), a variant must also reach the same orientation over the release point at the highest z in
        [cz_want .. release z] (2 cm steps); the first variant reaching cz_want wins, else the one reaching
        highest. Returns (T, q, cz) or (None, None, None)."""
        key = (arm, ci, bool(getattr(self, '_side', False)))
        if self.reach_cache.get(key) is False:
            return None, None, None
        seed = _np(self.io.q[arm]) if seed is None else seed
        closing = self.io.tcp(arm)[:3, 1]
        xyz = self.place_xyz(ci, below)
        pitches = self.p.get('place_pitches', [0, 20, 35, 50])
        if getattr(self, '_side', False):
            pitches = self.p.get('side_place_pitches', [90, 70])
        variants = [(p, c, s) for p in pitches for c in (0, 1) for s in (1., -1.)]
        if getattr(self, '_side', False) and self.p.get('side_keep_orientation', True):
            variants.insert(0, ('keep', 0, 1.))
        if cz_want is not None and self.p.get('carry_keep_closing', True):
            variants = [v for v in variants if v[1] == 0] + [v for v in variants if v[1] == 1]
        elif isinstance(self.reach_cache.get(key), tuple) and self.reach_cache[key] in variants:
            variants.remove(self.reach_cache[key])
            variants.insert(0, self.reach_cache[key])
        best = None
        groups = []
        for v in variants:
            k = (v[0], v[1]) if self.p.get('place_min_motion', True) else v
            if groups and groups[-1][0] == k:
                groups[-1][1].append(v)
            else:
                groups.append((k, [v]))
        for _k, vs in groups:
            cand = []
            for v in vs:
                r = self._place_variant(arm, v, closing, xyz, below, seed, cz_want)
                if r is not None:
                    cand.append(r)
            if not cand:
                continue
            if cz_want is None:
                T, q, v, cz = min(cand, key=lambda r: float(np.max(np.abs(r[1] - seed))))
                self.reach_cache[key] = v
                return T, q, None
            top = max(r[3] for r in cand)
            T, q, v, cz = min([r for r in cand if r[3] >= top - 1e-6], key=lambda r: float(np.max(np.abs(r[1] - seed))))
            if len(cand) > 1:
                self.log('place_variant_pick', arm=arm, v=list(map(str, v)),
                         dq=[round(float(np.max(np.abs(r[1] - seed))), 2) for r in cand])
            if best is None or cz > best[3] + 1e-6:
                best = (T, q, v, cz)
            if cz >= float(cz_want) - 1e-6:
                break
        if best is not None:
            self.reach_cache[key] = best[2]
            return best[0], best[1], best[3]
        if key not in self.reach_cache:
            self.reach_cache[key] = False
        return None, None, None

    def _place_variant(self, arm, v, closing, xyz, below, seed, cz_want):
        """One release-orientation variant of place_plan: (T, q, v, cz) or None."""
        if True:
            pitch, c, sgn = v
            cl = closing if c == 0 else np.cross([0, 0, 1.], closing)
            base = self.io.base_transform(arm)[:3, 3]
            if pitch == 'keep':
                R = self.io.tcp(arm)[:3, :3]
                pitch = 90
            else:
                R = self.pitched(pitch, sgn * _np(cl), lean=xyz - base)
            corr = 0. if getattr(self, '_side', False) else below * (np.cos(np.radians(pitch)) - 1)
            T = self.pose(R, xyz + np.array([0, 0, corr]))
            q = self.dls(arm, T, seed, mode='full', iters=120)
            if q is None:
                q = self.dls(arm, T, self.home_q[arm], mode='full', iters=120)
            if q is None:
                return None
            if cz_want is None:
                return T, q, v, None
            cz = None
            for z in np.arange(float(cz_want), float(T[2, 3]) + .015, -.02):
                Th = T.copy()
                Th[2, 3] = max(float(z), float(T[2, 3]))
                if self.dls(arm, Th, q, mode='full', iters=100) is not None:
                    cz = float(Th[2, 3])
                    break
            if cz is None:
                cz = float(T[2, 3])
            return T, q, v, cz

    def relay_spots(self, item, arm):
        """Candidate table spots for a relay, best first: the receiving arm (the other one) must reach a top-down
        grasp there (dry-run local IK), and the spot must keep relay_min_gap from every other observed bottle
        (centre distance minus half its length). Ordered by clearance class, then distance from the carrier."""
        others = [a for a in self.arms if a != arm]
        recv = others[0] if others else arm
        gap_min = float(self.p.get('relay_min_gap', .07))
        cands = []
        for x in self.p.get('relay_xs', [-.04, 0., .04, .08, -.08]):
            for y in self.p.get('relay_ys', [-.14, -.18, -.10, -.22, -.06]):
                p = np.array([float(x), float(y)])
                gaps = [np.linalg.norm(p - o['center'][:2]) - .5 * max(o['length'], o['width']) for o in self.items
                        if o is not item and not self._gone(o)]
                gaps += [np.linalg.norm(p - _np(k['center'])[:2]) - .1 for k in self.known if k['state'] == 'relayed'
                         and k is not (self.known[item['kid']] if item.get('kid') is not None else None)]
                g = min(gaps + [1.])
                cands.append((g < gap_min, -min(g, .15), abs(float(x)), p))
        cands.sort(key=lambda t: t[:3])
        out = []
        for bad, _, _, p in cands:
            zg = self.table_z + max(float(item['height']) - float(self.p.get('upright_depth', .05)), .02) \
                if item.get('upright') else self.table_z + .5 * float(item['height'])
            Tg = self.pose(self.down_frame([1., 0., 0.]), [p[0], p[1], zg])
            ok = self.ik(recv, Tg) is not None
            if not ok:
                Tg = self.pose(self.down_frame([0., 1., 0.]), [p[0], p[1], zg])
                ok = self.ik(recv, Tg) is not None
            if not ok and item.get('upright') and self.p.get('relay_recv_side', True):
                c3 = _np(item['center'])
                ghost = dict(item, center=[float(p[0]), float(p[1]), float(c3[2]) if len(c3) > 2 else 0.])
                for R, xyz, _, _ in self.side_options(recv, ghost):
                    if self.ik(recv, self.pose(R, xyz)) is not None:
                        ok = True
                        break
            if ok:
                out.append(p)
            if len(out) >= int(self.p.get('relay_n_spots', 12)):
                break
        self.log('relay_spots', arm=arm, receiver=recv, spots=[np.round(p, 3).tolist() for p in out])
        return out

    def line_feasible(self, arm, T0, lift_z, R):
        """Dry run (IK only, no actions) of the roll-lift: straight up roll_after, then to lift_z while turning to R."""
        from scipy.spatial.transform import Slerp
        first = T0.copy()
        first[2, 3] = min(lift_z, T0[2, 3] + float(self.p.get('roll_after', .03)))
        q = self.dls(arm, first, _np(self.io.q[arm]), mode='full', iters=80)
        if q is None:
            return False
        goal = self.pose(R, [T0[0, 3], T0[1, 3], lift_z])
        rots = Rotation.from_matrix(np.stack([first[:3, :3], R]))
        ang = float((rots[1] * rots[0].inv()).magnitude())
        n = max(1, int(np.ceil(max((lift_z - first[2, 3]) / .05, ang / .35))))
        sl = Slerp([0., 1.], rots)
        for k in range(1, n + 1):
            T = goal.copy()
            T[:3, 3] = first[:3, 3] + (goal[:3, 3] - first[:3, 3]) * k / n
            T[:3, :3] = sl([k / n]).as_matrix()[0]
            q = self.dls(arm, T, q, mode='full', iters=80)
            if q is None:
                return False
        return True

    def roll_target(self, arm):
        """Orientation after rolling joint 6 so the closing axis lies along world +-y (approach must be near
        vertical; joint 6 turns the hand about it). Chooses the sign/turn with the smallest joint-6 change that stays
        within the physical limit. Returns (R, dq6) or (None, None) when not needed / not possible."""
        if not self.p.get('roll_to_y', True):
            return None, None
        q = _np(self.io.q[arm]).copy()
        T = self.fk(arm, q)
        if float(T[2, 0]) > -.9:
            return None, None
        u = T[:2, 1] / max(np.linalg.norm(T[:2, 1]), 1e-9)
        if abs(float(u[1])) >= np.cos(np.radians(float(self.p.get('roll_min_deg', 30)))):
            return None, None
        dq = np.zeros(len(q))
        dq[-1] = .1
        T2 = self.fk(arm, q + dq)
        u2 = T2[:2, 1] / max(np.linalg.norm(T2[:2, 1]), 1e-9)
        k = float(np.arctan2(u[0] * u2[1] - u[1] * u2[0], u @ u2)) / .1
        if abs(abs(k) - 1.) > .2:
            return None, None
        phi = float(np.arctan2(u[1], u[0]))
        lo, hi = self.limits[arm]
        best = None
        for target in (np.pi / 2, -np.pi / 2):
            d = (target - phi + np.pi) % (2 * np.pi) - np.pi
            for m in (-1, 0, 1):
                d6 = d / k + 2 * np.pi * m
                if lo[-1] <= q[-1] + d6 <= hi[-1] and (best is None or abs(d6) < abs(best)):
                    best = d6
        if best is None or abs(best) > np.radians(float(self.p.get('roll_max_deg', 100))):
            return None, None
        qn = q.copy()
        qn[-1] += best
        return self.fk(arm, qn)[:3, :3], best

    def jaw_contact(self, arm):
        try:
            return self.skills._jaw_contact(arm)
        except Exception:
            return None

    def lift_clear(self, arm):
        T = self.io.tcp(arm)
        if T[2, 3] < self.table_z + .14:
            up = T.copy()
            up[2, 3] = self.table_z + .16
            self.line(arm, up, 1, step=float(self.p.get('free_step', .15)))

    def park_arm(self, arm):
        q = getattr(self, '_park_q', {}).get(arm)
        if q is None:
            return 0
        self.lift_clear(arm)
        return self.drive({arm: q}, {arm: 1}, step=float(self.p.get('free_step', .15)))

    def bg_install(self):
        """Wrap io.step once: every native action first advances the background arm's scripted joint job."""
        if getattr(self, '_bg_installed', False):
            return
        self._bg_installed = True
        self.bg = None
        orig = self.io.step

        def step():
            self.bg_tick()
            orig()
        self.io.step = step

    def bg_tick(self):
        job = self.bg
        while job is not None and job['wps']:
            wp = job['wps'][0]
            arm = job['arm']
            if wp[0] == 'check':
                ok = wp[1]()
                job['wps'].pop(0)
                if not ok:
                    job['ok'] = False
                    job['wps'] = job['abort']()
                continue
            kind, q, grip, step, n = wp
            self.io.g[arm] = grip
            if kind == 'hold':
                if n <= 0:
                    job['wps'].pop(0)
                    continue
                job['wps'][0] = (kind, q, grip, step, n - 1)
                return
            d = _np(q) - _np(self.io.q[arm])
            m = float(np.max(np.abs(d)))
            if m < 1e-4:
                job['wps'].pop(0)
                continue
            self.io.q[arm] = _np(self.io.q[arm]) + d * min(1., step / m)
            return
        if job is not None and not job['wps']:
            self.bg = None
            job['done_at'] = int(self.io.action_count)
            self.bg_done.append(job)

    def bg_installed_ok(self):
        return getattr(self, '_bg_installed', False) and 'left' in self.arms and 'right' in self.arms

    def bg_busy(self, arm=None):
        return self.bg is not None and (arm is None or self.bg['arm'] == arm)

    def bg_finish(self, arm=None):
        """Run native actions (foreground idle) until the background job (of ``arm``) is finished."""
        used = 0
        while self.bg_busy(arm):
            self.guard()
            self.io.step()
            used += 1
        return used

    def chain(self, arm, T0, T1, q0, seg=.03, mode='full'):
        """Dry-run straight Cartesian line T0->T1 as local-IK joint waypoints (no actions). None if any piece fails."""
        from scipy.spatial.transform import Slerp
        rots = Rotation.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]]))
        ang = float((rots[1] * rots[0].inv()).magnitude())
        n = max(1, int(np.ceil(max(np.linalg.norm(T1[:3, 3] - T0[:3, 3]) / seg, ang / .35))))
        sl = Slerp([0., 1.], rots)
        out, q = [], _np(q0)
        for k in range(1, n + 1):
            T = T1.copy()
            T[:3, 3] = T0[:3, 3] + (T1[:3, 3] - T0[:3, 3]) * k / n
            T[:3, :3] = sl([k / n]).as_matrix()[0]
            qn = self.dls(arm, T, q, mode='full', iters=80)
            if qn is None:
                qn = self.dls(arm, T, q, mode='full', iters=200)
            if qn is None:
                qn = self.ik(arm, T, seed=q)
                if qn is not None and float(np.max(np.abs(qn - q))) > float(self.p.get('chain_max_jump', 1.0)):
                    qn = None
            if qn is None:
                self._chain_fail = (k, n, np.round(T[:3, 3], 3).tolist())
                return None
            q = qn
            out.append(q)
        return out

    def bg_relay_job(self, arm, item):
        """Scripted pick -> relay-spot place -> park for ``arm`` (all joints solved now, executed open-loop in the
        background). A jaw check after the lift aborts to open/lift/park. Returns job dict or None."""
        plan = self.plan_pick(arm, item)
        if plan is None or plan.get('hits_allowed'):
            self.log('bg_fail', stage='plan')
            return None
        free = float(self.p.get('free_step', .15))
        slow = float(self.p.get('approach_step', .08))
        carry = float(self.p.get('bg_carry_step', .08))
        side = plan['tilt'] == 90
        pg = float(plan.get('pre_g', 1.))
        wps = []
        q_cur = _np(self.io.q[arm])
        T_cur = self.fk(arm, q_cur)
        travel = max(self.table_z + .16, item['top_z'] + .08)
        if T_cur[2, 3] < travel - .02:
            up0 = T_cur.copy()
            up0[2, 3] = travel
            c = self.chain(arm, T_cur, up0, q_cur, seg=.06)
            if c is None:
                self.log('bg_fail', stage='travel', at=getattr(self, '_chain_fail', None))
                return None
            wps += [('move', q, 1, free, 0) for q in c]
        wps.append(('move', plan['qp'], pg, free, 0))
        c = self.chain(arm, plan['P'], plan['T'], plan['qp'], seg=.03)
        if c is None:
            self.log('bg_fail', stage='descend', at=getattr(self, '_chain_fail', None))
            return None
        wps += [('move', q, pg, slow, 0) for q in c]
        wps.append(('hold', None, pg, 0, 3))
        wps.append(('hold', None, 0, 0, int(self.p.get('close_actions', 8))))
        Tg, qg = plan['T'], c[-1]
        lift_z = float(Tg[2, 3]) + float(self.p.get('side_lift', .07)) if side else max(self.table_z + .16, item['top_z'] + .10)
        Tl = Tg.copy()
        Tl[2, 3] = lift_z
        cl = self.chain(arm, Tg, Tl, qg, seg=.05)
        if cl is None:
            self.log('bg_fail', stage='lift', at=getattr(self, '_chain_fail', None))
            return None
        wps += [('move', q, 0, carry, 0) for q in cl]
        zr = float(Tg[2, 3]) + float(self.p.get('relay_clear_z', .012))
        cl0 = Tg[:3, 1]
        got = None
        for sp in self.relay_spots(item, arm):
            for yaw in ((0,) if side else (0, 90, 45, -45, 135, -135, 180)):
                t = np.radians(yaw)
                clv = np.array([np.cos(t) * cl0[0] - np.sin(t) * cl0[1], np.sin(t) * cl0[0] + np.cos(t) * cl0[1], 0.])
                R = Tg[:3, :3] if side else self.down_frame(clv)
                Tr = self.pose(R, [sp[0], sp[1], zr])
                Tu = Tr.copy()
                Tu[2, 3] = max(Tr[2, 3] + .05, float(self.p.get('relay_travel_z', .87)), lift_z)
                c1 = self.chain(arm, Tl, Tu, cl[-1], seg=.06)
                if c1 is None:
                    qu = self.ik(arm, Tu, seed=cl[-1])
                    if qu is None:
                        continue
                    c1 = [qu]
                c2 = self.chain(arm, Tu, Tr, c1[-1], seg=.04)
                if c2 is None:
                    continue
                got = (sp, c1, c2, Tr)
                break
            if got is not None:
                break
        if got is None:
            self.log('bg_fail', stage='relay', at=getattr(self, '_chain_fail', None))
            return None
        sp, c1, c2, Tr = got
        state = dict(contact=None)

        def check():
            c = self.jaw_contact(arm)
            state['contact'] = c
            return c is not False
        wps.append(('check', check))
        wps += [('move', q, 0, carry, 0) for q in c1 + c2]
        wps.append(('hold', None, 0, 0, 2))
        wps.append(('hold', None, 1, 0, int(self.p.get('open_actions', 5))))
        qe = c2[-1]
        if side:
            Tb = Tr.copy()
            Tb[:3, 3] -= Tr[:3, 0] * float(self.p.get('side_retreat', .08))
            cb = self.chain(arm, Tr, Tb, qe, seg=.05)
            if cb:
                wps += [('move', q, 1, free, 0) for q in cb]
                qe, Tr = cb[-1], Tb
        Tz = Tr.copy()
        Tz[2, 3] = max(Tr[2, 3], self.table_z + .16)
        cz = self.chain(arm, Tr, Tz, qe, seg=.06)
        if cz:
            wps += [('move', q, 1, free, 0) for q in cz]
        park = getattr(self, '_park_q', {}).get(arm)
        if park is not None:
            wps.append(('move', park, 1, free, 0))

        def abort():
            out = [('hold', None, 1, 0, 3)]
            Tn = self.io.tcp(arm)
            Tz2 = Tn.copy()
            Tz2[2, 3] = max(Tn[2, 3], self.table_z + .16)
            c = self.chain(arm, Tn, Tz2, _np(self.io.q[arm]), seg=.06)
            out += [('move', q, 1, free, 0) for q in (c or [])]
            if park is not None:
                out.append(('move', park, 1, free, 0))
            return out
        return dict(arm=arm, item=item, wps=wps, abort=abort, ok=True, spot=sp, state=state, side=side,
                    tilt=plan['tilt'], start_at=int(self.io.action_count))

    def other_in_way(self, arm, item, ci):
        others = [a for a in self.arms if a != arm]
        if not others:
            return None
        o = others[0]
        T = self.io.tcp(o)
        r = float(self.p.get('idle_clear_radius', .22))
        for xy in (item['center'][:2], self.containers[ci]['center'][:2]):
            if np.linalg.norm(T[:2, 3] - xy) < r:
                return o
        return None

    def do_item(self, arm, item, ci):
        """Pick ``item`` with ``arm`` and drop it into container ci. Returns (status, cause, info)."""
        free = float(self.p.get('free_step', .15))
        slow = float(self.p.get('approach_step', .08))
        carry = float(self.p.get('carry_step', .12))
        sm = bool(self.p.get('carry_smooth', True))
        self.bg_finish(arm)
        info = dict(arm=arm, label=item['label'], group=item['group'], container=ci,
                    center=item['center'].round(3).tolist())
        t0 = time.monotonic()
        plan = self.plan_pick(arm, item)
        info['plan_s'] = round(time.monotonic() - t0, 2)
        if plan is None:
            return FAIL, 'no_grasp_ik', info
        if plan['tilt'] == 90:
            carry = float(self.p.get('side_carry_step', .08))
        elif ((item.get('upright') and plan['tilt'] != 0)
              or abs(float(plan.get('offset') or 0.)) >= float(self.p.get('careful_offset', .05))):
            carry = float(self.p.get('careful_carry_step', .07))
            info['careful'] = True
        info.update(pre_g=round(float(plan.get('pre_g', 1.)), 3), tilt=plan['tilt'], option=plan['option'], offset=plan.get('offset'), hits_allowed=plan.get('hits_allowed', False), grasp=plan['T'][:3, 3].round(3).tolist(), grasp_close_ax=plan['T'][:3, 1].round(2).tolist())
        self.phases = [('start', int(self.io.action_count))]
        self.phase('pregrasp')
        T = self.io.tcp(arm)
        travel = max(self.table_z + .16, item['top_z'] + .08)
        if T[2, 3] < travel - .02:
            up = T.copy()
            up[2, 3] = travel
            self.line(arm, up, 1, step=free)
        pg = float(plan.get('pre_g', 1.))
        hi_done = False
        if plan['tilt'] == 90 and self.p.get('side_high_pregrasp', True):
            Tq = self.fk(arm, plan['qp'])
            Th = Tq.copy()
            Th[2, 3] = max(float(Tq[2, 3]), float(item['top_z']) + float(self.p.get('side_high_clear', .06)))
            qh = self.dls(arm, Th, plan['qp'], mode='full', iters=120) if Th[2, 3] > Tq[2, 3] + .01 else None
            if qh is not None:
                self.drive({arm: qh}, {arm: pg}, step=free, settle_tol=.03, max_settle=3)
                _, hi_done = self.line(arm, Tq, pg, step=free, seg=.05, settle_tol=.02, max_settle=4)
                info['side_high'] = bool(hi_done)
        if not hi_done:
            self.drive({arm: plan['qp']}, {arm: pg}, step=free, settle_tol=.02, max_settle=5)
        self.phase('descend')
        _, ok = self.line(arm, plan['T'], pg, step=slow, seg=.03, settle_tol=.01, max_settle=6)
        if not ok:
            self.lift_clear(arm)
            return FAIL, 'descent_ik', info
        dz = float(self.io.tcp(arm)[2, 3] - plan['T'][2, 3])
        info['descent_dz'] = round(dz, 4)
        if dz > float(self.p.get('blocked_dz', .02)):
            self.lift_clear(arm)
            return FAIL, 'descent_blocked', info
        self.phase('close')
        self.hold(int(self.p.get('close_actions', 10)), {arm: 0})
        tcp_close = self.io.tcp(arm)
        self.phase('lift')
        lift_z = max(self.table_z + .16, item['top_z'] + .10)
        if plan['tilt'] == 90:
            lift_z = float(tcp_close[2, 3]) + float(self.p.get('side_lift', .07))
        up = tcp_close.copy()
        up[2, 3] = lift_z
        R_roll, droll = self.roll_target(arm)
        if R_roll is not None and not self.line_feasible(arm, tcp_close, lift_z, R_roll):
            info['roll_skipped'] = round(float(np.degrees(droll)), 1)
            R_roll = None
        ok = False
        if R_roll is not None:
            info['roll_deg'] = round(float(np.degrees(droll)), 1)
            first = tcp_close.copy()
            first[2, 3] = min(lift_z, tcp_close[2, 3] + float(self.p.get('roll_after', .03)))
            self.line(arm, first, 0, step=carry, smooth=sm, seg=.05)
            upr = self.pose(R_roll, up[:3, 3])
            _, ok = self.line(arm, upr, 0, step=carry, smooth=sm, seg=.05)
            if not ok:
                self.log('roll_lift_failed', arm=arm, at=self.io.tcp(arm)[:3, 3].round(3).tolist(), roll=info['roll_deg'])
                up[:3, :3] = self.io.tcp(arm)[:3, :3] if float(self.io.tcp(arm)[2, 0]) < -.9 else tcp_close[:3, :3]
        if not ok:
            _, ok = self.line(arm, up, 0, step=carry, smooth=sm, seg=.05)
        contact = self.jaw_contact(arm)
        info['fingers'] = np.round(self.io.fingers(arm), 4).tolist()
        info['contact'] = contact
        if contact is False:
            self.hold(3, {arm: 1})
            return FAIL, 'empty_grasp', info
        self.phase('carry')
        below = float(tcp_close[2, 3] - (item['top_z'] - item['height']))
        rim = max([c['top_z'] for c in self.containers] + [self.table_z + .08])
        cz_want = max(float(self.p.get('carry_z', .97)), rim + below + float(self.p.get('carry_clear', .06)))
        self._place_len = float(item['length'])
        self._side = plan['tilt'] == 90
        try:
            Tp, qp, cz = self.place_plan(arm, ci, below, cz_want=cz_want)
        finally:
            self._place_len = 0.
            self._side = False
        if Tp is None:
            info['dest'] = None
            ok, spot = False, None
            side = plan['tilt'] == 90
            cl0 = tcp_close[:3, 1]
            zr = float(tcp_close[2, 3]) + float(self.p.get('relay_clear_z', .012))
            for sp in self.relay_spots(item, arm):
                yaws = (0,) if side else (0, 90, 45, -45, 135, -135, 180)
                for yaw in yaws:
                    t = np.radians(yaw)
                    cl = np.array([np.cos(t) * cl0[0] - np.sin(t) * cl0[1], np.sin(t) * cl0[0] + np.cos(t) * cl0[1], 0.])
                    R = tcp_close[:3, :3] if side else self.down_frame(cl)
                    T = self.pose(R, [sp[0], sp[1], zr])
                    up = T.copy()
                    up[2, 3] = max(T[2, 3] + .05, float(self.p.get('relay_travel_z', .87)))
                    q_up = self.ik(arm, up)
                    if q_up is None or self.ik(arm, T, seed=q_up) is None:
                        continue
                    if not self.line(arm, up, 0, step=carry, smooth=sm, seg=.08)[1]:
                        self.drive({arm: q_up}, {arm: 0}, step=carry, smooth=sm)
                    ok = self.line(arm, T, 0, step=carry, smooth=sm, seg=.05)[1]
                    info['relay_yaw'] = yaw
                    spot = sp
                    break
                if spot is not None:
                    break
            if spot is None:
                spot = item['center'][:2]
            if side and ok:
                info['relay_receiver_ok'] = True
            info['relay'] = [round(float(v), 3) for v in spot] if ok else None
            if not ok:
                self.line(arm, tcp_close, 0, step=carry, smooth=sm, seg=.05)
            self.hold(int(self.p.get('open_actions', 6)), {arm: 1})
            if side:
                Tb = self.io.tcp(arm).copy()
                Tb[:3, 3] -= Tb[:3, 0] * float(self.p.get('side_retreat', .08))
                self.line(arm, Tb, 1, step=free, seg=.05, settle_tol=.08, max_settle=0)
            self.lift_clear(arm)
            return FAIL, 'relayed' if ok else 'basket_unreachable', info
        info['dest'] = Tp[:3, 3].round(3).tolist()
        info['dest_ax'] = Tp[:3, 0].round(2).tolist()
        info['carry_z'] = round(float(cz), 3)
        cz = max(float(cz), lift_z)
        here = self.io.tcp(arm)
        mid = self.pose(Tp[:3, :3], [here[0, 3], here[1, 3], cz])
        over = self.pose(Tp[:3, :3], [Tp[0, 3], Tp[1, 3], cz])
        okm = self.line(arm, mid, 0, step=carry, smooth=sm, seg=.05)[1] if self.p.get('carry_pitch_first', True) else False
        if not okm:
            self.log('carry_mid_failed', arm=arm, at=self.io.tcp(arm)[:3, 3].round(3).tolist(), cz=round(cz, 3))
        _, ok = self.line(arm, over, 0, step=carry, smooth=sm, seg=.06)
        if not ok:
            self.log('carry_line_failed', arm=arm, at=self.io.tcp(arm)[:3, 3].round(3).tolist())
            self.drive({arm: qp}, {arm: 0}, step=carry, smooth=sm)
        elif Tp[2, 3] < over[2, 3] - .005:
            self.line(arm, Tp, 0, step=carry, smooth=sm, seg=.04)
        info['release_tcp'] = self.io.tcp(arm)[:3, 3].round(3).tolist()
        contact2 = self.jaw_contact(arm)
        info['contact_before_release'] = contact2
        self.phase('release')
        self.hold(int(self.p.get('open_actions', 6)), {arm: 1})
        self.basket_fill[ci] = self.basket_fill.get(ci, 0) + 1
        rr = float(self.p.get('release_retreat', .05))
        if rr > 0:
            Tr = self.io.tcp(arm).copy()
            Tr[2, 3] += rr
            self.line(arm, Tr, 1, step=float(self.p.get('free_step', .15)), seg=.06, settle_tol=.08, max_settle=0)
        if contact2 is False:
            return FAIL, 'dropped_in_carry', info
        return PASS, None, info

    def wall_gap(self, item):
        """Nearest container rim to the item: (gap between the item's side and the rim, unit push direction away
        from that container in the table plane) or (None, None)."""
        best = (None, None)
        c0 = _np(item['center'])[:2]
        for c in self.containers:
            d = c0 - c['center'][:2]
            lx, sx = c['long'][:2] / np.linalg.norm(c['long'][:2]), c['short'][:2] / np.linalg.norm(c['short'][:2])
            dl, ds = float(d @ lx), float(d @ sx)
            el, es = abs(dl) - c['half'][0], abs(ds) - c['half'][1]
            if el <= 0 and es <= 0:
                continue
            if el <= 0:
                dist, n = es, sx * np.sign(ds)
            elif es <= 0:
                dist, n = el, lx * np.sign(dl)
            else:
                v = lx * np.sign(dl) * el + sx * np.sign(ds) * es
                dist, n = float(np.linalg.norm(v)), v / np.linalg.norm(v)
            if abs(float(_np(item['long'])[:2] @ n)) > float(self.p.get('nudge_max_cos', .6)):
                continue
            gap = dist - .5 * item['width']
            if best[0] is None or gap < best[0]:
                best = (gap, n)
        return best

    def needs_nudge(self, item):
        if not self.p.get('nudge', True):
            return None
        if item['width'] > float(self.p.get('nudge_max_width', .03)) or item['length'] < 2.2 * item['width']:
            return None
        gap, n = self.wall_gap(item)
        if gap is None or gap > float(self.p.get('nudge_gap', .045)) or gap < float(self.p.get('nudge_min_gap', .022)):
            return None
        for xy in self.nudged:
            if np.linalg.norm(_np(xy) - item['center'][:2]) < .015:
                return None
        return gap, n

    def nudge(self, arm, item, gap, n):
        """Closed gripper, hand pitched so its body leans away from the rim, fingertips lowered into the gap on the
        rim side of the item, then swept along ``n`` (away from the container) so a normal grasp fits next round."""
        free = float(self.p.get('free_step', .15))
        slow = float(self.p.get('push_step', .06))
        info = dict(arm=arm, label=item['label'], center=item['center'].round(3).tolist(), gap=round(float(gap), 3),
                    push_dir=np.round(n, 2).tolist())
        n = np.array([n[0], n[1], 0.])
        n /= np.linalg.norm(n)
        theta = np.radians(float(self.p.get('nudge_pitch', 35)))
        x = -n * np.sin(theta) - np.array([0, 0, 1.]) * np.cos(theta)
        tip_off = .5 * item['width'] + float(self.p.get('nudge_tip_half', .0095)) + .003
        start = item['center'][:2] - n[:2] * tip_off
        push = float(np.clip(float(self.p.get('nudge_target_gap', .08)) - gap, .03, .08))
        q = qp = qe = None
        for sgn in (1., -1.):
            cl = sgn * np.cross([0, 0, 1.], n)
            cl /= np.linalg.norm(cl)
            R = np.column_stack((x, cl, np.cross(x, cl)))
            T = self.pose(R, [start[0], start[1], self.table_z + .03])
            try:
                lo = float(self.io.hand_points(arm, T, [0., 0.])[:, 2].min())
            except Exception:
                lo = float(T[2, 3]) - .015
            T[2, 3] += self.table_z + float(self.p.get('nudge_clear', .004)) - lo
            P = T.copy()
            P[2, 3] += .08
            E = T.copy()
            E[:2, 3] += n[:2] * push
            q = self.ik(arm, T)
            qp = None if q is None else self.dls(arm, P, q, mode='full', iters=150)
            qe = None if q is None else self.dls(arm, E, q, mode='full', iters=150)
            if q is not None and qp is not None and qe is not None:
                break
        info.update(start=T[:3, 3].round(3).tolist(), push=round(push, 3))
        if q is None or qp is None or qe is None:
            return FAIL, 'nudge_ik', info
        self.nudged.append(item['center'][:2].copy())
        self.phases = [('start', int(self.io.action_count))]
        self.phase('nudge_pre')
        Tc = self.io.tcp(arm)
        if Tc[2, 3] < self.table_z + .14:
            up = Tc.copy()
            up[2, 3] = self.table_z + .16
            self.line(arm, up, self.io.g[arm], step=free)
        self.drive({arm: qp}, {arm: 0}, step=free, settle_tol=.02, max_settle=5)
        self.hold(4, {arm: 0})
        self.phase('nudge_down')
        _, ok = self.line(arm, T, 0, step=slow, seg=.03, settle_tol=.01, max_settle=4)
        if ok:
            self.phase('nudge_push')
            _, ok = self.line(arm, E, 0, step=slow, seg=.015, settle_tol=.01, max_settle=3)
        self.phase('nudge_up')
        up = self.io.tcp(arm).copy()
        up[2, 3] = self.table_z + .14
        self.line(arm, up, 0, step=free)
        self.hold(1, {arm: 1})
        item['center'] = item['center'] + np.r_[n[:2] * push * .8, 0.]
        return (PASS if ok else FAIL), ('nudged' if ok else 'nudge_line_failed'), info

    def still_upright(self, item):
        """it8d: fresh head frame, no parking: True if depth points still fill the upper part of the bottle column
        (0.6 h .. h above the table, within L/2 + 1 cm of its centre), False if the camera sees past that spot,
        None if something nearer than the bottle (an arm) hides it. Level side grasps after a background relay
        in the same round: 14 PASS / 28 empty (the relay or the previous carry had knocked the bottle over);
        first grasp of a round: 50 PASS / 1 empty."""
        try:
            f = self.perc._new_frame('chk%d' % self.rounds)
        except Exception:
            return None
        K, Tc = _np(f['K']), _np(f['T_world_camera'])
        tz, h = self.table_z, float(item['height'])
        c = item['center']
        rad = .5 * max(float(item['width']), float(item['length'])) + .01
        pts = backproject(f['depth'], K, Tc, stride=2)
        pts = pts[np.isfinite(pts).all(axis=1)]
        pts = self.drop_arm_points(pts, tz)
        sel = ((np.linalg.norm(pts[:, :2] - c[:2], axis=1) < rad) & (pts[:, 2] > tz + .6 * h)
               & (pts[:, 2] < tz + h + .03))
        n = int(sel.sum())
        info = dict(center=c.round(3).tolist(), n=n, frame=f['frame'])
        if n >= int(self.p.get('upright_check_min', 15)):
            self.log('upright_check', ok=True, **info)
            return True
        col = np.array([[c[0], c[1], tz + fr * h] for fr in (.65, .8, .95)])
        try:
            uv = project(col, K, Tc)
            cam = (col - Tc[:3, 3]) @ Tc[:3, :3]
            D = np.asarray(f['depth'], float).squeeze()
            near = 0
            for (u, v), zc in zip(uv, -cam[:, 2]):
                u, v = int(round(u)), int(round(v))
                win = D[max(v - 3, 0):v + 4, max(u - 3, 0):u + 4]
                win = win[np.isfinite(win)]
                if len(win) and float(np.median(win)) < zc - .06:
                    near += 1
        except Exception:
            near = 0
        info['near'] = near
        if near >= 2:
            self.log('upright_check', ok=None, **info)
            return None
        self.log('upright_check', ok=False, **info)
        return False

    def needs_topple(self, item):
        if not self.p.get('topple', True) or not item.get('upright') or len(self.toppled) >= int(self.p.get('topple_max', 3)):
            return False
        if float(item['height']) <= float(self.p.get('topple_min_h', .2)):
            return False
        if max(float(item['width']), float(item['length'])) < float(self.p.get('topple_min_l', .065)):
            return False
        return not any(np.linalg.norm(_np(xy) - item['center'][:2]) < .05 for xy in self.toppled)

    def topple_dirs(self, item):
        """Push directions whose lying footprint (from the bottle's edge out to its height) stays on the table, off
        the dustbin and away from the other loose bottles; ranked by how close the lying centre ends up to the
        work area."""
        c = item['center'][:2]
        h = float(item['height'])
        r = .5 * max(float(item['width']), float(item['length']))
        x0, x1 = self.p.get('topple_x', [-.38, .5])
        y0, y1 = self.p.get('topple_y', [-.3, .17])
        home = _np(self.p.get('topple_home', [0., -.12]))
        out = []
        for a in range(0, 360, 30):
            n = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            seg = c + np.outer(np.linspace(r, r + h, 8), n)
            if not ((seg[:, 0] > x0) & (seg[:, 0] < x1) & (seg[:, 1] > y0) & (seg[:, 1] < y1)).all():
                continue
            bad = False
            for cxy, lx, sx, hl, hw, top in self.boxes_except(item):
                d = seg - cxy
                if ((np.abs(d @ lx) < hl + .04) & (np.abs(d @ sx) < hw + .04)).any():
                    bad = True
                    break
            if bad:
                continue
            mid = c + n * (r + .5 * h)
            out.append((float(np.linalg.norm(mid - home)), n))
        out.sort(key=lambda t: t[0])
        return [n for _, n in out]

    def topple(self, item):
        """Closed fingers (closing axis across the push direction, hand pitched back away from the bottle) lowered
        beside the bottle at topple_frac of its height, then swept through its axis along n: it tips over onto
        the table and is grasped lying next round."""
        free = float(self.p.get('free_step', .15))
        slow = float(self.p.get('push_step', .06))
        h = float(item['height'])
        r = .5 * max(float(item['width']), float(item['length']))
        c = item['center']
        info = dict(label=item['label'], center=c.round(3).tolist(), h=round(h, 3))
        theta = np.radians(float(self.p.get('topple_pitch', 25)))
        zt = self.table_z + float(self.p.get('topple_frac', .75)) * h
        push = r + float(self.p.get('topple_push', .07))
        dirs = self.topple_dirs(item)
        info['n_dirs'] = len(dirs)
        best = None
        rej = dict(body=0, ik=0, pre=0, end=0)
        for n2 in dirs[:int(self.p.get('topple_max_dirs', 6))]:
            n = np.array([n2[0], n2[1], 0.])
            x = n * np.sin(theta) - np.array([0, 0, 1.]) * np.cos(theta)
            start = c[:2] - n2 * (r + float(self.p.get('topple_gap', .025)))
            arms = sorted(self.arms, key=lambda a: np.linalg.norm(self.io.base_transform(a)[:2, 3] - start))
            for arm in arms:
                for sgn in (1., -1.):
                    cl = sgn * np.cross([0, 0, 1.], n)
                    R = np.column_stack((x, cl, np.cross(x, cl)))
                    T = self.pose(R, [start[0], start[1], zt])
                    try:
                        hp = self.io.hand_points(arm, T, [0., 0.])
                    except Exception:
                        continue
                    T[2, 3] += zt - float(hp[:, 2].min())
                    hp[:, 2] += zt - float(hp[:, 2].min())
                    low = hp[hp[:, 2] < item['top_z'] + .01]
                    if len(low) and float(np.min(np.linalg.norm(low[:, :2] - c[:2], axis=1))) < r + .004:
                        rej['body'] += 1
                        continue
                    q = self.ik(arm, T)
                    if q is None:
                        rej['ik'] += 1
                        continue
                    P = T.copy()
                    P[2, 3] += float(item['top_z']) + float(self.p.get('topple_pre_clear', .04)) - zt
                    E = T.copy()
                    E[:2, 3] += n2 * push
                    qp = self.dls(arm, P, q, mode='full', iters=150)
                    qe = None if qp is None else self.dls(arm, E, q, mode='full', iters=150)
                    rej['pre'] += int(qp is None)
                    rej['end'] += int(qp is not None and qe is None)
                    if qp is not None and qe is not None:
                        best = (arm, T, P, E, q, qp, n2)
                        break
                if best:
                    break
            if best:
                break
        self.toppled.append(c[:2].copy())
        info['rej'] = rej
        if best is None:
            return FAIL, 'topple_ik', info
        arm, T, P, E, q, qp, n2 = best
        info.update(arm=arm, push_dir=np.round(n2, 2).tolist(), start=T[:3, 3].round(3).tolist(), push=round(push, 3))
        other = self.other_in_way(arm, item, 0)
        if other is not None:
            self.bg_finish(other)
            self.park_arm(other)
        self.bg_finish(arm)
        self.phases = [('start', int(self.io.action_count))]
        self.phase('topple_pre')
        Tc = self.io.tcp(arm)
        if Tc[2, 3] < P[2, 3] - .02:
            up = Tc.copy()
            up[2, 3] = P[2, 3]
            self.line(arm, up, self.io.g[arm], step=free)
        self.drive({arm: qp}, {arm: 0}, step=free, settle_tol=.02, max_settle=5)
        self.hold(3, {arm: 0})
        self.phase('topple_down')
        _, ok = self.line(arm, T, 0, step=slow, seg=.03, settle_tol=.01, max_settle=4)
        info['down_dz'] = round(float(self.io.tcp(arm)[2, 3] - T[2, 3]), 4)
        if ok:
            self.phase('topple_push')
            _, ok = self.line(arm, E, 0, step=slow, seg=.02, settle_tol=.01, max_settle=3)
        self.phase('topple_up')
        up = self.io.tcp(arm).copy()
        up[2, 3] = max(float(up[2, 3]), self.table_z + .2)
        up[:2, 3] -= n2 * .04
        self.line(arm, up, 0, step=free)
        self.hold(1, {arm: 1})
        return (PASS if ok else FAIL), ('toppled' if ok else 'topple_line_failed'), info

    def wall_clearance(self, item):
        """Nearest container wall: (gap between the item's observed extent and the wall, unit direction away from that
        container in the table plane) or (None, None). No orientation filter (cf. wall_gap)."""
        best = (None, None)
        c0 = _np(item['center'])[:2]
        sh, lg = _np(item['short'])[:2], _np(item['long'])[:2]
        for c in self.containers:
            d = c0 - c['center'][:2]
            lx, sx = c['long'][:2] / np.linalg.norm(c['long'][:2]), c['short'][:2] / np.linalg.norm(c['short'][:2])
            dl, ds = float(d @ lx), float(d @ sx)
            el, es = abs(dl) - c['half'][0], abs(ds) - c['half'][1]
            if el <= 0 and es <= 0:
                continue
            if el <= 0:
                dist, n = es, sx * np.sign(ds)
            elif es <= 0:
                dist, n = el, lx * np.sign(dl)
            else:
                v = lx * np.sign(dl) * el + sx * np.sign(ds) * es
                dist, n = float(np.linalg.norm(v)), v / np.linalg.norm(v)
            ext = abs(float(n @ sh)) * item['width'] + abs(float(n @ lg)) * item['length']
            gap = dist - .5 * ext
            if best[0] is None or gap < best[0]:
                best = (gap, n)
        return best

    def needs_pull(self, item):
        if not self.p.get('pull', True) or not self.failed_closings(item):
            return None
        gap, n = self.wall_clearance(item)
        if gap is None or gap > float(self.p.get('pull_gap', .03)):
            return None
        for xy in self.pulled:
            if np.linalg.norm(_np(xy) - item['center'][:2]) < .02:
                return None
        return gap, n

    def pull(self, arm, item, gap, n, tilts=None, dists=None, fracs=None):
        """Closed fingertips pressed lightly onto the wall-side half of the item's top, then dragged along ``n``
        (away from the container wall) so the next round can grasp it with both fingers clear of the wall."""
        free = float(self.p.get('free_step', .15))
        slow = float(self.p.get('push_step', .06))
        info = dict(arm=arm, label=item['label'], center=item['center'].round(3).tolist(), gap=None if gap is None else round(float(gap), 3),
                    pull_dir=np.round(n, 2).tolist())
        n = np.array([n[0], n[1], 0.])
        n /= np.linalg.norm(n)
        sh, lg = _np(item['short']), _np(item['long'])
        ext = abs(float(n @ sh)) * item['width'] + abs(float(n @ lg)) * item['length']
        fracs = fracs or [.25]
        press = float(np.clip(.3 * item['height'], .004, float(self.p.get('pull_press', .012))))
        dist = float(self.p.get('pull_dist', .06)) if dists is None else float(dists[0])
        lo_v = float(self.p.get('finger_min', -.01))
        q = qp = qe = None
        T = P = E = None
        found = False
        for frac, tilt in [(f, t) for f in fracs for t in (tilts or (0,))]:
            xy = item['center'][:2] - n[:2] * float(frac) * ext
            for cl in (np.cross([0, 0, 1.], n), -np.cross([0, 0, 1.], n)):
                T = self.pose(self.down_frame(cl, tilt, -n), [xy[0], xy[1], item['top_z']])
                try:
                    low = float(self.io.hand_points(arm, T, [lo_v])[:, 2].min())
                except Exception:
                    low = float(T[2, 3]) - .01
                T[2, 3] += (item['top_z'] - press) - low
                P = T.copy()
                P[2, 3] += .06
                q = self.ik(arm, T)
                qp = None if q is None else self.dls(arm, P, q, mode='full', iters=150)
                if q is None or qp is None:
                    continue
                for dist in (dists or [dist]):
                    E = T.copy()
                    E[:2, 3] += n[:2] * float(dist)
                    E[2, 3] += .004
                    qe = self.dls(arm, E, q, mode='full', iters=150)
                    if qe is not None:
                        break
                if qe is not None:
                    found = True
                    info['pull_tilt'] = tilt
                    info['pull_frac'] = frac
                    break
            if found:
                break
        info.update(start=None if T is None else T[:3, 3].round(3).tolist(), press=round(press, 4),
                    dist=round(float(dist), 3))
        if q is None or qp is None or qe is None:
            return FAIL, 'pull_ik', info
        self.pulled.append(item['center'][:2].copy())
        self.phases = [('start', int(self.io.action_count))]
        self.phase('pull_pre')
        Tc = self.io.tcp(arm)
        if Tc[2, 3] < self.table_z + .14:
            up = Tc.copy()
            up[2, 3] = self.table_z + .16
            self.line(arm, up, self.io.g[arm], step=free)
        self.drive({arm: qp}, {arm: 0}, step=free, settle_tol=.02, max_settle=5)
        self.hold(3, {arm: 0})
        self.phase('pull_down')
        _, ok = self.line(arm, T, 0, step=slow, seg=.03, settle_tol=.01, max_settle=3)
        if ok:
            self.phase('pull_drag')
            _, ok = self.line(arm, E, 0, step=slow, seg=.015, settle_tol=.01, max_settle=2)
        self.phase('pull_up')
        up = self.io.tcp(arm).copy()
        up[2, 3] = max(up[2, 3] + .06, self.table_z + .14)
        self.line(arm, up, 0, step=free)
        self.hold(1, {arm: 1})
        item['center'] = item['center'] + np.r_[n[:2] * dist * .7, 0.]
        return (PASS if ok else FAIL), ('pulled' if ok else 'pull_line_failed'), info

    def arm_order(self, item, ci):
        """Arms ordered by preference: the arm on the object's side first, preferring one whose relaxed-down IK
        reaches the container (local IK seeded at the arm's commanded joints)."""
        x = item['center'][0]
        order = ['left', 'right'] if x < 0 else ['right', 'left']
        order = [a for a in order if a in self.arms]
        ok = [self.place_plan(a, ci, .04)[0] is not None for a in order]
        ranked = [a for a, k in zip(order, ok) if k] + [a for a, k in zip(order, ok) if not k]
        return ranked, dict(zip(order, ok))



def _lean(ctx):
    if 'lean' not in ctx.facts:
        ctx.facts['lean'] = Lean(ctx)
    return ctx.facts['lean']


def node_survey(ctx):
    L = _lean(ctx)
    a0 = L.io.action_count
    used, err = L.survey()
    ev = dict(round=L.rounds, items=len(L.items), containers=len(L.containers), groups=len(L.groups))
    if err:
        return NodeResult(UNKNOWN, err, ev, actions=L.io.action_count - a0)
    if not L.containers or not L.groups:
        return NodeResult(FAIL, 'no_containers_or_groups', ev, actions=L.io.action_count - a0)
    if not L.items:
        return NodeResult(FAIL, 'nothing_loose', ev, actions=L.io.action_count - a0)
    return NodeResult(PASS, None, ev, actions=L.io.action_count - a0)


def node_work(ctx):
    """Process every loose object from the latest survey once (act), with the jaw as the in-loop check."""
    L = _lean(ctx)
    a0 = L.io.action_count
    reserve = int(L.p.get('reserve', 30))
    per_item = int(L.p.get('min_item_actions', 45))
    results = []
    todo = []
    for it in L.items:
        ci = L.container_for(it)
        if ci is None:
            results.append(dict(label=it['label'], status='skip', cause='no_container_for_group'))
            continue
        todo.append((it, ci))
    todo.sort(key=lambda t: (t[0]['center'][0] > 0, float(np.linalg.norm(t[0]['center'][:2] - L.containers[t[1]]['center'][:2]))))
    relay_q = []
    if L.bg_installed_ok():
        keep = []
        for it, ci in todo:
            kn = L.known[it['kid']] if it.get('kid') is not None and it['kid'] < len(L.known) else {}
            if (it['center'][0] > float(L.p.get('relay_x_min', -.02)) and not kn.get('was_relayed')
                    and L.plan_pick('left', it) is None):
                relay_q.append((it, ci))
            else:
                keep.append((it, ci))
        todo = keep

    def launch():
        while relay_q and not L.bg_busy() and L.remaining() > L.home_cost() + reserve + per_item:
            it, ci = relay_q.pop(0)
            job = L.bg_relay_job('right', it)
            if job is None:
                L.log('bg_relay_unplanned', center=it['center'].round(3).tolist())
                todo.append((it, ci))
                continue
            L.bg = job
            L.log('bg_relay_start', center=it['center'].round(3).tolist(), spot=np.round(job['spot'], 3).tolist(),
                  tilt=job['tilt'], wps=len(job['wps']), at=int(L.io.action_count))

    def collect():
        while L.bg_done:
            job = L.bg_done.pop(0)
            it = job['item']
            ok = job['ok'] and job['state'].get('contact') is not False
            if ok:
                L.mark(it, 'relayed', job['spot'])
            else:
                L.note_fail(it, None)
            L.attempts += 1
            L.log('bg_relay_end', center=it['center'].round(3).tolist(), ok=ok, contact=job['state'].get('contact'),
                  spot=np.round(job['spot'], 3).tolist(), actions=job['done_at'] - job['start_at'],
                  fingers=np.round(L.io.fingers('right'), 4).tolist())
            results.append(dict(label='bottle', status='bg_relay', ok=ok, spot=np.round(job['spot'], 3).tolist()))

    launch()
    k = 0
    while k < len(todo) or relay_q or L.bg_busy():
        if k >= len(todo):
            L.bg_finish()
            collect()
            launch()
            continue
        it, ci = todo[k]
        k += 1
        collect()
        launch()
        if L.bg_busy() and it['center'][0] > float(L.p.get('bg_fg_x_max', -.12)):
            L.bg_finish()
            collect()
        if L.remaining() < L.home_cost() + reserve + per_item:
            results.append(dict(label=it['label'], status='skip', cause='reserve'))
            continue
        b0 = L.io.action_count
        nd = L.needs_nudge(it)
        if nd is not None:
            narm = ('left' if it['center'][0] < 0 else 'right') if len(L.arms) > 1 else L.arms[0]
            other = L.other_in_way(narm, it, ci)
            if other is not None:
                L.park_arm(other)
            status, cause, info = L.nudge(narm, it, *nd)
            info.update(status=status, cause=cause, actions=L.io.action_count - b0)
            if L.phases:
                marks = L.phases + [('end', int(L.io.action_count))]
                info['phases'] = {marks[i][0]: marks[i + 1][1] - marks[i][1] for i in range(len(marks) - 1)}
                L.phases = None
            L.log('nudge', **info)
            results.append(info)
            if cause != 'nudge_ik':
                L.mark(it, 'loose', it['center'])
                continue
        pl = L.needs_pull(it)
        if pl is not None:
            parm = ('left' if it['center'][0] < 0 else 'right') if len(L.arms) > 1 else L.arms[0]
            other = L.other_in_way(parm, it, ci)
            if other is not None:
                L.park_arm(other)
            status, cause, info = L.pull(parm, it, *pl)
            info.update(status=status, cause=cause, actions=L.io.action_count - b0)
            if L.phases:
                marks = L.phases + [('end', int(L.io.action_count))]
                info['phases'] = {marks[i][0]: marks[i + 1][1] - marks[i][1] for i in range(len(marks) - 1)}
                L.phases = None
            L.log('pull', **info)
            results.append(info)
            if cause != 'pull_ik':
                L.mark(it, 'loose', it['center'])
                continue
        if L.needs_topple(it):
            status, cause, info = L.topple(it)
            info.update(status=status, cause=cause, actions=L.io.action_count - b0)
            if L.phases:
                marks = L.phases + [('end', int(L.io.action_count))]
                info['phases'] = {marks[i][0]: marks[i + 1][1] - marks[i][1] for i in range(len(marks) - 1)}
                L.phases = None
            L.log('topple', **info)
            results.append(info)
            if cause != 'topple_ik':
                L.mark(it, 'loose', it['center'])
                continue
        if (it.get('upright') and L.p.get('upright_check', True) and L.io.action_count > L.survey_at
                and L.still_upright(it) is False):
            results.append(dict(label=it['label'], status='skip', cause='not_upright',
                                center=it['center'].round(3).tolist()))
            continue
        arms, reach = L.arm_order(it, ci)
        status, cause, info = FAIL, 'no_arm', dict(reach=reach)
        for arm in arms[:2]:
            other = L.other_in_way(arm, it, ci)
            if other is not None:
                L.bg_finish(other)
                L.park_arm(other)
            status, cause, info = L.do_item(arm, it, ci)
            info['reach'] = reach
            if status == PASS or cause not in ('no_grasp_ik', 'descent_ik'):
                break
        if (cause == 'no_grasp_ik' and it.get('upright') and L.ban_tilt
                and float(it['height']) > float(L.p.get('upright_tilt_max_h', .18))):
            L.ban_tilt = False
            try:
                for arm in arms[:2]:
                    other = L.other_in_way(arm, it, ci)
                    if other is not None:
                        L.bg_finish(other)
                        L.park_arm(other)
                    status, cause, info = L.do_item(arm, it, ci)
                    info.update(reach=reach, tilt_fallback=True)
                    if status == PASS or cause not in ('no_grasp_ik', 'descent_ik'):
                        break
            finally:
                L.ban_tilt = True
        if (cause == 'no_grasp_ik' and len(L.arms) > 1 and L.p.get('pull_back', True)
                and (float(it['center'][1]) > float(L.p.get('pull_back_y', .12))
                     or abs(float(it['center'][0])) > float(L.p.get('pull_back_x', .45)))
                and sum(1 for xy in L.pulled if np.linalg.norm(_np(xy) - it['center'][:2]) < .25) < int(L.p.get('pull_back_max', 2))):
            parm = 'left' if it['center'][0] < 0 else 'right'
            tgt = np.array([np.sign(float(it['center'][0])) * float(L.p.get('pull_back_tx', .2)), float(L.p.get('pull_back_ty', -.1))])
            nb = tgt - it['center'][:2]
            nb = nb / max(np.linalg.norm(nb), 1e-9)
            other = L.other_in_way(parm, it, ci)
            if other is not None:
                L.bg_finish(other)
                L.park_arm(other)
            p0 = L.io.action_count
            pst, pca, pinfo = L.pull(parm, it, None, nb, tilts=L.p.get('pull_back_tilts', [0, 20, 35, 50]),
                                     dists=L.p.get('pull_back_dists', [.12, .08, .05]),
                                     fracs=L.p.get('pull_back_fracs', [.25, 0., -.25]))
            if pca == 'pull_ik' and len(L.arms) > 1:
                parm = 'right' if parm == 'left' else 'left'
                pst, pca, pinfo = L.pull(parm, it, None, nb, tilts=L.p.get('pull_back_tilts', [0, 20, 35, 50]),
                                         dists=L.p.get('pull_back_dists', [.12, .08, .05]),
                                         fracs=L.p.get('pull_back_fracs', [.25, 0., -.25]))
            pinfo.update(status=pst, cause=pca, actions=L.io.action_count - p0, back=True)
            if L.phases:
                marks = L.phases + [('end', int(L.io.action_count))]
                pinfo['phases'] = {marks[i][0]: marks[i + 1][1] - marks[i][1] for i in range(len(marks) - 1)}
                L.phases = None
            L.log('pull', **pinfo)
            results.append(pinfo)
            if pca == 'pull_ik':
                L.pulled.append(it['center'][:2].copy())
        info.update(status=status, cause=cause, actions=L.io.action_count - b0)
        if L.phases:
            marks = L.phases + [('end', int(L.io.action_count))]
            info['phases'] = {marks[i][0]: marks[i + 1][1] - marks[i][1] for i in range(len(marks) - 1)}
            L.phases = None
        if L.p.get('debug_frames', True):
            try:
                fr = L.perc._new_frame('after_item')
                info['frame'] = fr['frame']
            except Exception as exc:
                info['frame_error'] = str(exc)
        L.attempts += 1
        if status == PASS:
            L.placed += 1
            L.mark(it, 'placed')
        elif cause == 'dropped_in_carry':
            L.mark(it, 'dropped')
        if cause in ('empty_grasp', 'descent_blocked', 'dropped_in_carry'):
            L.note_fail(it, info.get('grasp_close_ax'))
        elif cause == 'relayed' and info.get('relay'):
            L.mark(it, 'relayed', info['relay'])
        results.append(info)
        L.log('item', **info)
    ev = dict(results=results, ik_calls=L.ik_calls, ik_time=round(L.ik_time, 1))
    if L.remaining() < L.home_cost() + reserve + per_item or L.rounds >= int(L.p.get('max_rounds', 4)):
        return NodeResult(FAIL, 'stop_retry', ev, actions=L.io.action_count - a0)
    return NodeResult(PASS, None, ev, actions=L.io.action_count - a0)


def node_home(ctx):
    L = _lean(ctx)
    a0 = L.io.action_count
    L.bg_finish()
    for a in L.arms:
        T = L.io.tcp(a)
        if T[2, 3] < L.table_z + .10:
            up = T.copy()
            up[2, 3] = L.table_z + .14
            try:
                L.line(a, up, 1, step=.15)
            except BudgetExhausted:
                raise
    L.drive(L.home_q, {a: 1 for a in L.arms}, step=float(L.p.get('home_step', .2)), settle_tol=.02,
            max_settle=int(L.p.get('home_settle', 6)))
    err = max(float(np.max(np.abs(_np(L.io.joints(a)) - L.home_q[a]))) for a in L.arms)
    ev = dict(home_joint_err=round(err, 4), placed=L.placed, attempts=L.attempts, rounds=L.rounds,
              ik_calls=L.ik_calls, ik_time=round(L.ik_time, 1))
    L.log('end', sam3_calls=L.sam3_calls, **ev)
    return NodeResult(PASS, None, ev, actions=L.io.action_count - a0)


def build_graph(ctx):
    nodes = {
        'survey': Node('survey', node_survey, postcondition='loose objects, containers and groups observed'),
        'work': Node('work', node_work, postcondition='each observed loose object attempted once'),
        'home': Node('home', node_home, postcondition='both arms at start joints, grippers open'),
    }
    edges = {
        'survey': {PASS: 'work', FAIL: 'home', UNKNOWN: 'home'},
        'work': {PASS: 'survey', FAIL: 'home', UNKNOWN: 'home'},
        'home': {PASS: DONE, FAIL: DONE, UNKNOWN: DONE},
    }
    return Graph(task=TASK_ID, nodes=nodes, start='survey', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 6)),
                 max_transitions=int(ctx.params.get('max_transitions', 30)))
