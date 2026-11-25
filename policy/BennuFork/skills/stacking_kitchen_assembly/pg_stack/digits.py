"""arrange_largest_number (+ _random), obsd: digits -> pads, largest number left to right."""
import json, math, time
import numpy as np
from PIL import Image, ImageDraw
from pg_agent import robot as S, skills as K
from . import common as C
from .common import Seq, Move, ArmHome, plan_arms, other

PAD_Q = ['round wooden coaster', 'wooden circle', 'round pad']
DIGIT_Q = ['small toy', 'plastic number', 'object']
CROSS = 0.17
RELAY = (0.0, -0.175)
DEFAULTS = dict(digit_press=0, digit_turn=1, digit_overlap=1, digit_fasthome=1, digit_squeeze=1, digit_squeeze_soft=1, digit_lowhome=1,
                digit_reread=1, digit_softopen=1, digit_pinch=1, digit_trim=1, digit_font1=1, digit_rgbsil=1, digit_declutter=1,
                digit_declutter2=1)


def digit_yaw(o):
    """Digit yaw (deg, about +Z) from its footprint, or 0 when the footprint is too square to tell."""
    hl = o.get('half_lengths'); yl = o.get('yaw_deg')
    if not hl or yl is None or hl[1] < 1e-4 or hl[0] / hl[1] < 1.2: return 0.
    y = yl - 90. if yl > 0 else yl + 90.
    return float(y) if abs(y) <= 50. else 0.


HOLES = {0: 1, 4: 1, 6: 1, 8: 2, 9: 1}
_TEMPLATES = None
RGBSIL = False
AREA1 = False


class _Cloud(np.ndarray):
    """A head cluster's points; .sil = its colour silhouette (RGBSIL), which silhouette() then returns; .sil_c = the
    silhouette's centre (xy on the crest plane)."""
    sil = None
    sil_c = None


def sil_points(c, h=0.0155):
    """v25: the colour silhouette of head cluster c as points on the crest plane (inverse of rgb_silhouette's raster)."""
    rr, cc = np.nonzero(c.sil)
    return np.c_[c.sil_c[0] + (cc - 32) * 0.001, c.sil_c[1] + (31 - rr) * 0.001, np.full(len(rr), S.TABLE_Z + h)]


def rgb_silhouette(cam, rgb, rows, cols, h=0.0155, q=0.3, centre_out=None):
    import cv2
    H, W = rgb.shape[:2]
    r0, r1, c0, c1 = max(rows.min() - 4, 0), min(rows.max() + 5, H), max(cols.min() - 4, 0), min(cols.max() + 5, W)
    lum = rgb[r0:r1, c0:c1].max(-1); foot = np.zeros(lum.shape, bool); foot[rows - r0, cols - c0] = True
    keep = foot & (lum >= np.quantile(lum[foot], q))
    K = cam['K']; T = cam['camera_to_world']

    def plane(u, v):
        d = np.c_[(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)] @ T[:3, :3].T
        return T[:2, 3] + ((S.TABLE_Z + h - T[2, 3]) / d[:, 2])[:, None] * d[:, :2]
    c = plane(cols.astype(float), rows.astype(float)).mean(0)
    if centre_out is not None: centre_out.extend(c)
    uv = np.array([[c0, r0], [c1 - 1, r0], [c1 - 1, r1 - 1], [c0, r1 - 1]], float); xy = plane(uv[:, 0], uv[:, 1])
    dst = np.c_[(xy[:, 0] - c[0]) / 0.001 + 32, 63 - ((xy[:, 1] - c[1]) / 0.001 + 32)]
    Hm = cv2.getPerspectiveTransform((uv - [c0, r0]).astype(np.float32), dst.astype(np.float32))
    g = cv2.warpPerspective(keep.astype(np.float32), Hm, (64, 64), flags=cv2.INTER_LINEAR) > 0.5
    return cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def head_digit_clouds(obs):
    """Point clusters of everything 8-30 mm above the table and saturated in colour (digits come in several colours;
    pads top out at ~6 mm, grippers are grey) seen by the head camera, one per connected 2 mm-raster blob."""
    import cv2
    from pg_agent.camera_geometry import nominal_cameras
    from pg_agent.perception import backproject
    cam = nominal_cameras({k: np.asarray(v, float) for k, v in obs['state'].items()})['cam_head']
    rgb = np.asarray(obs['vision']['cam_head']['color'])[..., :3].astype(float)
    dep = np.asarray(obs['vision']['cam_head']['depth'], np.float32); H, W = dep.shape
    mx = rgb.max(-1); mn = rgb.min(-1); sat = (mx - mn) > 0.35 * np.maximum(mx, 1)
    pts = backproject(cam, dep, None, 1).reshape(H, W, 3)
    sel = sat & (pts[..., 2] > S.TABLE_Z + 0.008) & (pts[..., 2] < S.TABLE_Z + 0.03) & (pts[..., 1] > -0.33) & (pts[..., 1] < 0.05)
    p = pts[sel]
    if len(p) < 30: return []
    lo = p[:, :2].min(0); ij = np.floor((p[:, :2] - lo) / 0.002).astype(int)
    grid = np.zeros(ij.max(0) + 1, np.uint8); grid[ij[:, 0], ij[:, 1]] = 1
    n, lab = cv2.connectedComponents(cv2.dilate(grid, np.ones((7, 7), np.uint8)))
    pl = lab[ij[:, 0], ij[:, 1]]
    if not RGBSIL: return [p[pl == k] for k in range(1, n) if (pl == k).sum() >= 30]
    rr, cc = np.nonzero(sel); out = []
    for k in range(1, n):
        m = pl == k
        if m.sum() < 30: continue
        c = p[m].view(_Cloud); cen = []; c.sil = rgb_silhouette(cam, rgb, rr[m], cc[m], centre_out=cen); c.sil_c = np.asarray(cen)
        out.append(c)
    return out


def silhouette(pts, band=0.004):
    """Top face (z > p95 - band, 4 mm by default) rasterised at 1 mm, +y (away from the robot) up: the glyph as read from
    the robot. A head cluster carrying a colour silhouette (RGBSIL) returns that instead."""
    if getattr(pts, 'sil', None) is not None: return pts.sil
    import cv2
    top = float(np.percentile(pts[:, 2], 95)); f = pts[pts[:, 2] > top - band][:, :2]
    c = 0.5 * (f.min(0) + f.max(0)); ij = np.round((f - c) / 0.001).astype(int) + 32
    ij = ij[(ij >= 0).all(1) & (ij < 64).all(1)]; g = np.zeros((64, 64), np.uint8); g[ij[:, 1], ij[:, 0]] = 1
    return cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))[::-1]


def _norm(g):
    import cv2
    ys, xs = np.nonzero(g)
    if len(xs) < 5: return np.zeros((32, 32), np.float32)
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    h, w = g.shape; s = max(h, w); c = np.zeros((s, s), np.uint8)
    c[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = g
    c = np.pad(cv2.resize(c * 255, (28, 28), interpolation=cv2.INTER_AREA), 2).astype(np.float32) / 255.
    return cv2.GaussianBlur(c, (3, 3), 0.8)


def _rotate(g, deg):
    import cv2; h, w = g.shape
    return cv2.warpAffine(np.ascontiguousarray(g, np.uint8), cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.), (w, h), flags=cv2.INTER_NEAREST) > 0


def _holes(g):
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - np.ascontiguousarray(g, np.uint8), connectivity=4)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return sum(1 for k in range(1, n) if k not in border and st[k, cv2.CC_STAT_AREA] >= 6)


FONT1 = False


def templates():
    """Glyphs 0-9 rendered from the system DejaVu fonts (generic typography, nothing task-specific)."""
    global _TEMPLATES
    if _TEMPLATES is None or len(_TEMPLATES) != (4 if FONT1 else 2):
        from PIL import ImageFont
        _TEMPLATES = []
        for footless in ((False, True) if FONT1 else (False,)):
            for fp in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
                f = ImageFont.truetype(fp, 60); t = {}
                for d in range(10):
                    im = Image.new('L', (96, 96), 0); ImageDraw.Draw(im).text((20, 5), str(d), fill=255, font=f)
                    a = np.asarray(im) > 127
                    if footless and d == 1:
                        ys = np.nonzero(a.any(1))[0]; a = a.copy(); a[ys.max() - int(0.16 * (ys.max() - ys.min())):ys.max() + 1] = False
                    t[d] = _norm(a)
                _TEMPLATES.append(t)
    return _TEMPLATES


def _scores(sils):
    T = templates(); sc = np.zeros((len(sils), 10)); rot = np.zeros((len(sils), 10)); e = np.array([HOLES.get(d, 0) for d in range(10)])
    for i, g in enumerate(sils):
        h = _holes(g); best = np.full(10, -1.)
        for deg in range(-50, 51, 5):
            v = _norm(_rotate(g, deg)); vv = float((v * v).sum())
            for t in T:
                for d in range(10):
                    s = float((v * t[d]).sum() / np.sqrt(vv * float((t[d] * t[d]).sum()) + 1e-9))
                    if s > best[d]: best[d] = s; rot[i, d] = deg
        sc[i] = best - 0.06 * np.maximum(e - h, 0) - 0.15 * np.maximum(h - e, 0)
        if AREA1 and RGBSIL and int(g.sum()) > 630:
            sc[i, 1] -= 0.15
    return sc, rot


DECLUTTER_HEAD_FIRST = True
READVOTE = False


def classify_clouds(clouds, yaw_out=None, score_out=None):
    """classify() on point clouds."""
    if not READVOTE: return classify([silhouette(c) for c in clouds], yaw_out, score_out)
    if not clouds: return []
    S = None
    for b in (0.003, 0.004, 0.005):
        sc, rot = _scores([silhouette(c, b) for c in clouds])
        S = sc if S is None else S + sc
        if b == 0.004: R = rot
    return _assign(S / 3., R, yaw_out, score_out)


def _assign(sc, rot, yaw_out=None, score_out=None):
    import itertools
    n = len(sc)
    if n == 0: return []
    perm = max(itertools.permutations(range(10), n), key=lambda p: sum(sc[i, p[i]] for i in range(n)))
    if yaw_out is not None: yaw_out.extend(-float(rot[i, perm[i]]) for i in range(n))
    if score_out is not None: score_out.extend(float(sc[i, perm[i]]) for i in range(n))
    return [int(v) for v in perm]


def classify(sils, yaw_out=None, score_out=None):
    """Values for the silhouettes: best cosine match over rotations -50..+50 deg (spawn yaw is +-45, so 6/9 stay apart), minus a hole-count prior, then the best assignment with every value used at most once."""
    import itertools
    sc, rot = _scores(sils)
    n = len(sils)
    if n == 0: return []
    perm = max(itertools.permutations(range(10), n), key=lambda p: sum(sc[i, p[i]] for i in range(n)))
    if yaw_out is not None: yaw_out.extend(-float(rot[i, perm[i]]) for i in range(n))
    if score_out is not None: score_out.extend(float(sc[i, perm[i]]) for i in range(n))
    return [int(v) for v in perm]


def yaw_of(obs, xy, v):
    """Yaw (deg) of the digit of known value v lying near xy, from the head camera: best template match over a full turn
    (the value is known, so no 6/9 or mod-180 ambiguity). None when no head cluster lies within 3 cm."""
    clouds = head_digit_clouds(obs)
    if not clouds: return None
    cents = [c[:, :2].mean(0) for c in clouds]; xy = np.asarray(xy, float)[:2]
    j = int(np.argmin([np.linalg.norm(c - xy) for c in cents]))
    if np.linalg.norm(cents[j] - xy) > 0.03: return None
    g = silhouette(clouds[j]); best = (None, -1.)
    for deg in range(-180, 180, 5):
        a = _norm(_rotate(g, deg)); aa = float((a * a).sum())
        for t in templates():
            sc = float((a * t[v]).sum() / np.sqrt(aa * float((t[v] * t[v]).sum()) + 1e-9))
            if sc > best[1]: best = (deg, sc)
    return None if best[0] is None else -float(best[0])


def parallel_pinch(pts, half=0.004, res=0.001, angles=None):
    """(centre xy, closing angle deg, width) of a solid, parallel-walled pinch on a flat digit's top face, or None."""
    import cv2
    top = float(np.percentile(pts[:, 2], 95)); f = pts[pts[:, 2] > top - 0.003][:, :2]
    if len(f) < 30: return None
    lo = f.min(0) - 0.006; ij = np.floor((f - lo) / res).astype(int)
    m = np.zeros(ij.max(0) + 8, np.uint8); m[ij[:, 0], ij[:, 1]] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    idx = np.argwhere(m > 0); cen = idx.mean(0); H = np.array(m.shape)

    def inside(p): q = np.round(p).astype(int); return bool((q >= 0).all() and (q < H).all() and m[q[0], q[1]])

    def run(c, u):
        n = 1
        for sgn in (1, -1):
            k = 1
            while k < 60 and inside(c + sgn * k * u): k += 1
            n += k - 1
        return n
    best = None
    for ang in (range(0, 180, 15) if angles is None else angles):
        a = math.radians(ang); u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
        pu = idx @ u; pv = idx @ v
        for c in idx[::2]:
            w = run(c.astype(float), u)
            if not 6 <= w <= 30: continue
            if not all(inside(c + s_ * v) for s_ in (-4, -2, 2, 4)): continue
            par = max(abs(run(c + s_ * v, u) - w) for s_ in (-4, -2, 2, 4))
            if par > 3: continue
            strip = np.abs(pv - c @ v) <= half / res
            if np.ptp(pu[strip]) > w + 2: continue
            sc = -1.0 * par - 0.25 * float(np.linalg.norm(c - cen)) - 0.05 * max(0, w - 18)
            if best is None or sc > best[0]: best = (sc, c, ang, w)
    if best is None: return None
    _, c, ang, w = best
    return lo + (c + 0.5) * res, ang, w * res


class PinchFlatPick(C.FlatPick):
    """FlatPick with the jaws moved onto the best parallel-walled pinch (v12, used for the '2')."""
    loop_yaw = None
    pinch_points = None

    def _loop_pts(self, pts):
        """v29b: the '2''s upper loop - glyph-frame y > +4 mm (frame from the reader's yaw), closing axis 120-150 deg in that frame."""
        a = -math.radians(float(self.loop_yaw)); Rm = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        G = (pts[:, :2] - pts[:, :2].mean(0)) @ Rm.T; G -= 0.5 * (G.min(0) + G.max(0))
        return pts[G[:, 1] > 0.004], [int(round((g0 - math.degrees(a)) % 180)) for g0 in range(120, 151, 5)]

    def plan(self):
        err = super().plan()
        if err: return err
        pts = np.asarray(self.points, float); pp = None
        if self.loop_yaw is not None:
            sub, angs = self._loop_pts(pts if self.pinch_points is None else np.asarray(self.pinch_points, float))
            if len(sub) >= 30: pp = parallel_pinch(sub, angles=angs)
        if pp is None: pp = parallel_pinch(pts)
        if pp is None: return None
        c, ang, w = pp; psi = (ang + 90.) % 180. - 90.
        tcp = np.array([c[0], c[1], self.tcp[2]])
        for th in (90., 80., 70., 60.):
            q = S.grasp_quaternion(psi, th)
            r = max(S.wrist_reach(self.arm, S.wrist_from_tcp(tcp, q)), S.wrist_reach(self.arm, S.wrist_from_tcp(tcp + [0, 0, 0.10], q)))
            if self.place is not None: r = max(r, S.wrist_reach(self.arm, S.wrist_from_tcp(self.place['tcp'], q)))
            if r <= K.P['reach_limit']:
                self.g = dict(psi=psi, theta=th, reason=f'parallel pinch psi {psi:.0f} theta {th:.0f} width {w:.3f} reach {r:.2f}')
                self.q = q; self.tcp = tcp; self.pre = tcp + np.array([0, 0, 0.045]); return None
        return None


class DemoFlatPick(C.FlatPick):
    yaw0 = 0.

    def plan(self):
        err = super().plan()
        if err: return err
        pts = np.asarray(self.points, float); top = float(np.percentile(pts[:, 2], 95)); f = pts[pts[:, 2] > top - 0.003][:, :2]
        if len(f) < 12: return None
        a = math.radians(float(self.yaw0)); u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
        c = f.mean(0); c = c - v * 0.25 * float(np.ptp(f @ v))
        psi = (float(self.yaw0) + 90.) % 180. - 90.; tcp = np.array([c[0], c[1], self.tcp[2]])
        for th in (90., 80., 70., 60.):
            q = S.grasp_quaternion(psi, th)
            r = max(S.wrist_reach(self.arm, S.wrist_from_tcp(tcp, q)), S.wrist_reach(self.arm, S.wrist_from_tcp(tcp + [0, 0, 0.10], q)))
            if self.place is not None: r = max(r, S.wrist_reach(self.arm, S.wrist_from_tcp(self.place['tcp'], q)))
            if r <= K.P['reach_limit']:
                w = float(np.ptp(f @ u))
                self.g = dict(psi=psi, theta=th, reason=f'demo pinch psi {psi:.0f} theta {th:.0f} width {w:.3f} reach {r:.2f}')
                self.q = q; self.tcp = tcp; self.pre = tcp + np.array([0, 0, 0.045]); return None
        return None


class AltFlatPick(C.FlatPick):
    """FlatPick turned 90 deg: jaws across the footprint's LONG axis when that still fits the gripper (v8 re-grasp)."""

    def plan(self):
        err = super().plan()
        if err: return err
        from pg_agent.perception import footprint
        pts = self.points; top = float(np.percentile(pts[:, 2], 95)); face = pts[pts[:, 2] > top - 0.003]
        hl = footprint((face if len(face) >= 12 else pts)[:, :2])['half_lengths']
        if 2 * max(hl) > S.GRIPPER_OPEN - 0.012: return None
        psi = (float(self.g['psi']) + 180.) % 180. - 90.
        q = S.grasp_quaternion(psi, float(self.g['theta']))
        r = max(S.wrist_reach(self.arm, S.wrist_from_tcp(self.tcp, q)), S.wrist_reach(self.arm, S.wrist_from_tcp(self.tcp + [0, 0, 0.10], q)))
        if r > K.P['reach_limit']: return None
        self.g = dict(self.g, psi=psi, reason=self.g['reason'] + ' | alt axis'); self.q = q
        self.pre = self.tcp + np.array([0, 0, 0.045]); return None


class PadFlatPick(C.FlatPick):
    """v27 (`digit_padgrasp`): keep the OPEN fingers off the pads. The jaws open to 88 mm, and a digit lying next to a pad
    (mostly after a drop) put one finger on the 6 mm wooden pad: the approach stalled at TCP table+16.8 mm (commanded +8)
    and Pick reported 'grasp pose unreachable'. In all finished obsd runs 52 of 60 stuck approaches had a fingertip within
    4 cm of a pad centre vs 2 of 1733 approaches that reached the digit (frame f7a1 ep2 d30). Digit ON a pad (21 of
    60): grasp 6 mm higher. Beside one (25 of 60): turn the closing axis until both fingertips clear (median 23 deg)."""
    pads = ()
    TIP = 0.046
    CLEAR = 0.046

    def _clear(self, xy, psi):
        u = np.array([math.cos(math.radians(psi)), math.sin(math.radians(psi))]); P = np.asarray(self.pads, float)[:, :2]
        return min(float(np.min(np.linalg.norm(P - (xy + s * self.TIP * u), axis=1))) for s in (1., -1.))

    def plan(self):
        err = super().plan()
        if err or not len(self.pads) or self.g is None: return err
        xy = np.asarray(self.tcp[:2], float); psi0 = float(self.g['psi'])
        if float(np.min(np.linalg.norm(np.asarray(self.pads, float)[:, :2] - xy, axis=1))) < 0.040:
            self.tcp = np.array([xy[0], xy[1], float(self.tcp[2]) + 0.006]); self.pre = self.tcp + np.array([0, 0, 0.045])
            self.g = dict(self.g, reason=self.g['reason'] + ' | on pad +6 mm', padgrasp='on_pad'); return None
        if self._clear(xy, psi0) >= self.CLEAR: return None
        pts = np.asarray(self.points, float); top = float(np.percentile(pts[:, 2], 95)); f = pts[pts[:, 2] > top - 0.003][:, :2]
        if len(f) < 12: f = pts[:, :2]
        for d in sorted(range(-60, 61, 5), key=abs):
            if d == 0: continue
            psi = (psi0 + d + 90.) % 180. - 90.
            if self._clear(xy, psi) < self.CLEAR: continue
            u = np.array([math.cos(math.radians(psi)), math.sin(math.radians(psi))])
            if float(np.ptp(f @ u)) > S.GRIPPER_OPEN - 0.012: continue
            for th in (90., 80., 70., 60.):
                q = S.grasp_quaternion(psi, th)
                r = max(S.wrist_reach(self.arm, S.wrist_from_tcp(self.tcp, q)), S.wrist_reach(self.arm, S.wrist_from_tcp(self.tcp + [0, 0, 0.10], q)))
                if self.place is not None: r = max(r, S.wrist_reach(self.arm, S.wrist_from_tcp(self.place['tcp'], q)))
                if r <= K.P['reach_limit']:
                    self.q = q; self.pre = self.tcp + np.array([0, 0, 0.045])
                    self.g = dict(self.g, psi=psi, theta=th, reason=self.g['reason'] + f' | pad clear psi {psi:.0f}', padgrasp=['rot', d]); return None
        return None


class DigitMove(Move):
    """Move that, with `digit_overlap`, skips the serial ArmHome after a relay drop: Digits.proposal parks that arm in
    parallel with the receiving arm's pick instead (46 steps per relay in ref1, every one of them serial)."""
    overlap = False

    squeeze = False

    alt_axis = False
    value = None
    softopen = False
    pinch = False
    trim = False
    demograsp = False
    lowcarry = False
    softstart = False
    unfold = False
    yaw0 = None

    def step(self, obs, step):
        if self.sub != 'clear': self._clear2 = False
        if self.overlap and self.sub == 'clear' and not getattr(self, '_clear2', False): self.sub = 'find'; self.fresh = False
        if getattr(self, 'retry_init', False):
            if self.sub == 'clear' and self.sk is not None:
                p = self.sk.step(obs)
                if p is not None: return p
            self.retry_init = False; self.sub = 'find'; self.sk = None; self.refind(obs)
            if not self.fresh:
                self.ctl.log(step, item=self.name, retry2_lost=True); self.sub = 'done'; self.ok = False; return None
            self.wide = True
            if self.value is not None and self.ctl.cfg.get('digit_turn'):
                y = yaw_of(obs, self.obj['centroid'], self.value)
                if y is not None:
                    y = (y + 180.) % 360. - 180.
                    self.turn = 0. if abs(y) < 20. else -float(np.clip(y, -135., 135.))
                    self.ctl.log(step, item=self.name, retry2_yaw=round(y), turn=round(self.turn))
        if self.squeeze and self.sk is not None and self._holding() and not getattr(self, '_gopen', 0.):
            self._gopen = float(np.asarray(obs['state'][f'{self.sk.arm}_ee_joint_state'], float).reshape(-1)[0])
        if self.squeeze and self.sk is not None and not self._holding(): self._gopen = 0.
        if self.squeeze and self.sk is not None and self._holding() and not self._at_place():
            off = float(self.ctl.cfg.get('squeeze_off', 0.05))
            if self.ctl.cfg.get('digit_squeeze_soft') and self._gopen and off < 0.01:
                thr = float(self._gopen) - 0.035
            else:
                thr = (max(0., float(self._gopen) - off) + min(0.012, 0.4 * off)) if (self.ctl.cfg.get('digit_squeeze_soft') and self._gopen) else 0.04
            if float(np.asarray(obs['state'][f'{self.sk.arm}_ee_joint_state'], float).reshape(-1)[0]) < thr:
                self.ctl.log(step, item=self.name, dropped=self.sub); self.alt_axis = True; self.re_yaw = True
                tcp = S.tcp_position(np.asarray(obs['state'][f'{self.sk.arm}_ee_pose'], float))
                self.obj = dict(self.obj, centroid=[float(tcp[0]), float(tcp[1]), float(self.obj['centroid'][2])]); self.wide = True; self._gopen = 0.
                self.fail(step, 'dropped')
        if getattr(self, 're_yaw', False) and self.sub == 'find' and self.value is not None and self.ctl.cfg.get('digit_turn'):
            self.re_yaw = False
            y = yaw_of(obs, self.obj['centroid'], self.value)
            if y is not None:
                y = (y + 180.) % 360. - 180.
                self.turn = 0. if abs(y) < 20. and not self.demograsp else -float(np.clip(y, -135., 135.))
                if self.demograsp: self.yaw0 = y; self.alt_axis = False
                self.ctl.log(step, item=self.name, re_yaw=round(y), turn=round(self.turn))
        if self.unfold and self.sub == 'find' and self.leg == 0 and not getattr(self, '_unfolded', False):
            self._unfolded = True
            last = (getattr(self.ctl, 'last_release', {}) or {}).get(self.arm)
            if last is not None and abs(float(last[0])) < 0.07:
                self.sk = SafeArmHome(self.arm, self.ctl.initial); self.sk.low = True; self.sub = 'clear'
                self.ctl.log(step, item=self.name, unfold=self.arm, after=[round(float(v), 3) for v in last[:2]])
                self.ctl.last_release.pop(self.arm, None)
        if self.ctl.cfg.get('digit_unfold2') and self.sub == 'find' and self.ctl.initial is not None and getattr(self, '_unfolds2', 0) < 2:
            arm = self.leg_goal()[0]; j = np.asarray(obs['state'][f'{arm}_arm_joint_state'], float).reshape(-1)
            if j[1] > 2.55 or j[3] < -1.65:
                self._unfolds2 = getattr(self, '_unfolds2', 0) + 1
                self.sk = SafeArmHome(arm, self.ctl.initial); self.sk.low = True; self.sub = 'clear'; self._clear2 = True
                self.ctl.log(step, item=self.name, unfold2=[arm, round(float(j[1]), 2), round(float(j[3]), 2)])
        if getattr(self, 'wide', False) and self.sub == 'find':
            self.refind(obs)
            if not self.fresh:
                if not getattr(self, '_cleared', False):
                    self._cleared = True; self.sk = SafeArmHome(self.arm if self.relay is None or self.leg == 0 else other(self.arm), self.ctl.initial)
                    self.sk.low = bool(self.ctl.cfg.get('digit_lowhome')); self.sub = 'clear'
                    self.ctl.log(step, item=self.name, drop_clear=True)
                else:
                    self.ctl.log(step, item=self.name, drop_lost=True); self.sub = 'done'; self.ok = False; return None
            else:
                self.wide = True
        if self.lowcarry and self.sub == 'pick' and self.sk is not None and getattr(self.sk, 'sub', None) in ('start', 'pre', 'approach', 'close'):
            self.sk.lift = 0.027
        keep = C.FlatPick
        if self.alt_axis: C.FlatPick = AltFlatPick
        elif self.demograsp and self.yaw0 is not None: C.FlatPick = type('DemoFlatPickY', (DemoFlatPick,), dict(yaw0=float(self.yaw0)))
        elif self.pinch and self.value == 2:
            C.FlatPick = PinchFlatPick
            if self.ctl.cfg.get('digit_loop2') and self.yaw0 is not None:
                C.FlatPick = type('PinchFlatPickLoop', (PinchFlatPick,), dict(loop_yaw=float(self.yaw0)))
            elif self.ctl.cfg.get('digit_loop2b') and RGBSIL and self.leg == 0 and self.sub == 'find':
                lp = self._loop2b(obs, step)
                if lp is not None: C.FlatPick = type('PinchFlatPickLoopB', (PinchFlatPick,), lp)
        if self.ctl.cfg.get('digit_padgrasp') and getattr(self.ctl, 'pads', None):
            base = C.FlatPick
            C.FlatPick = type('PadFlatPickX', (PadFlatPick,) if base is keep else (PadFlatPick, base),
                              dict(pads=[np.asarray(p.get('footprint_center') or p['centroid'][:2], float)[:2] for p in self.ctl.pads]))
        try: p = super().step(obs, step)
        finally: C.FlatPick = keep
        g = getattr(self.sk, 'g', None)
        if isinstance(g, dict) and g.get('padgrasp') is not None and getattr(self, '_padlog', None) is not self.sk:
            self._padlog = self.sk; self.ctl.log(step, item=self.name, padgrasp=g['padgrasp'], psi=round(float(g['psi'])))
        if self.squeeze and isinstance(p, dict) and self.sk is not None:
            if self._holding() and p.get('arm') == self.sk.arm and 'gripper' not in p:
                if self.ctl.cfg.get('digit_liftsoft') and not getattr(self, '_gopen', 0.):
                    self._gopen = float(np.asarray(obs['state'][f'{self.sk.arm}_ee_joint_state'], float).reshape(-1)[0])
                g = 0.
                if self.ctl.cfg.get('digit_squeeze_soft'):
                    g = max(0., float(getattr(self, '_gopen', 0.) or 0.) - float(self.ctl.cfg.get('squeeze_off', 0.05)))
                if p.get('skill') == 'move_delta': p = dict(p, gripper=g)
                elif p.get('skill') == 'hold':
                    p = dict(skill='move_delta', arm=p['arm'], phase=p.get('phase', 'carry'), delta_xyz=[0., 0., 0.],
                             gripper=g, steps=int(p.get('steps', 4)))
        if self.demograsp and isinstance(p, dict) and self.sub == 'pick' and self.sk is not None and getattr(self.sk, 'sub', None) == 'approach' \
                and p.get('skill') == 'move_delta' and p.get('arm') == self.sk.arm:
            p = dict(p, gripper=0.80)
        if self.trim and isinstance(p, dict) and self.sk is not None and p.get('arm') == getattr(self.sk, 'arm', None):
            sub = getattr(self.sk, 'sub', None)
            if p.get('skill') == 'move_delta' and ((self.sub == 'place' and sub == 'retreat') or (self.sub == 'pick' and sub == 'lift')):
                ts = 0.012 if sub == 'retreat' else 0.010
                d = float(np.linalg.norm(np.asarray(p.get('delta_xyz') or [0., 0., 0.], float)))
                p = dict(p, steps=max(1, int(math.ceil(d / ts))), executor=dict(p.get('executor') or {}, translation_step=ts))
            elif p.get('skill') == 'gripper' and p.get('phase') == 'grasp' and not self.demograsp:
                p = dict(p, steps=min(int(p.get('steps', 10)), 6))
        if self.softstart and isinstance(p, dict) and self.sk is not None and p.get('arm') == getattr(self.sk, 'arm', None) \
                and p.get('skill') == 'move_delta':
            sub = getattr(self.sk, 'sub', None); ts = None
            if self.sub == 'pick' and sub == 'lift': ts = 0.004
            elif self.sub == 'place' and sub == 'carry':
                self._carry_n = getattr(self, '_carry_n', 0) + 1
                if self._carry_n <= 3: ts = 0.006
            if ts is not None:
                d = float(np.linalg.norm(np.asarray(p.get('delta_xyz') or [0., 0., 0.], float)))
                p = dict(p, steps=max(1, min(25, int(math.ceil(d / ts)))), executor=dict(p.get('executor') or {}, translation_step=ts))
        if self.sub != 'place': self._carry_n = 0
        if self.softopen and isinstance(p, dict) and self.sub == 'place' and self.sk is not None \
                and getattr(self.sk, 'sub', None) == 'open' and p.get('skill') == 'gripper' and p.get('arm') == self.sk.arm \
                and float(p.get('gripper', 0.)) >= 0.9:
            ref = float(getattr(self.sk, 'grasp_open', 1.) or 1.)
            if ref < 0.2 and self.value == 7 and (self.relay is None or self.leg == 1):
                if not getattr(self, '_eased', False): self._eased = True; p = dict(p, gripper=min(1., ref + 0.10), steps=25)
                else: p = dict(p, steps=25)
        return p

    def _loop2b(self, obs, step):
        """v29c (`digit_loop2b`): leg 0 only - pinch the '2' on its upper loop, found on its colour silhouette at a FRESH yaw (a dropped '2' lies at a new yaw)."""
        near = np.asarray(self.obj['centroid'][:2], float)
        cl = [c for c in head_digit_clouds(obs) if getattr(c, 'sil_c', None) is not None]
        if not cl: return None
        c = min(cl, key=lambda c: np.linalg.norm(c.sil_c - near))
        if np.linalg.norm(c.sil_c - near) > 0.025 or int(c.sil.sum()) < 200: return None
        if any(np.linalg.norm(S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[:2] - c.sil_c) < 0.06 for a in ('left', 'right')): return None
        yaw = yaw_of(obs, c.sil_c, 2)
        if yaw is None: return None
        if getattr(self, '_loop2b_log', None) != self.tries:
            self._loop2b_log = self.tries; self.ctl.log(step, item=self.name, loop2b=[round(float(yaw)), int(c.sil.sum())])
        return dict(loop_yaw=float(yaw), pinch_points=sil_points(c))

    def refind(self, obs):
        self._refind(obs)
        if self.fresh and RGBSIL and self.ctl.cfg.get('digit_rgbgrasp'): self._rgbgrasp(obs)

    def _rgbgrasp(self, obs):
        """v25 (`digit_rgbgrasp`, with digit_rgbsil): plan the jaws on the digit's colour silhouette instead of the depth cloud."""
        near = np.asarray(self.obj['centroid'][:2], float)
        cl = [c for c in head_digit_clouds(obs) if getattr(c, 'sil_c', None) is not None]
        if not cl: return
        c = min(cl, key=lambda c: np.linalg.norm(c.sil_c - near))
        if np.linalg.norm(c.sil_c - near) > 0.025 or int(c.sil.sum()) < 200: return
        if any(np.linalg.norm(S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[:2] - c.sil_c) < 0.06 for a in ('left', 'right')): return
        self.obj = dict(self.obj, points=sil_points(c))
        self.ctl.log(getattr(self.ctl, 'step', -1), item=self.name, rgbgrasp=[round(float(c.sil_c[0]), 3), round(float(c.sil_c[1]), 3), int(c.sil.sum())])

    def _relayfind(self, obs):
        """v30 (`digit_relayfind`): the receiving arm's refind at the hand-over."""
        rel = self.info.get('released0')
        near = np.asarray((rel if rel is not None else self.obj['centroid'])[:2], float)
        try: cands, _ = self.ctl.perceive(obs, self.queries, self.filt, gap=self.gap)
        except Exception as exc: self.info['perceive_error'] = str(exc); cands = []
        placed = list(getattr(self.ctl, 'placed_xy', []) or [])
        cands = [c for c in cands if np.linalg.norm(np.asarray(c['centroid'][:2]) - near) < 0.025
                 and all(np.linalg.norm(np.asarray(c['centroid'][:2]) - p) >= 0.025 for p in placed) and len(c['points']) >= 12]
        self.fresh = False
        if cands:
            self.obj = min(cands, key=lambda c: np.linalg.norm(np.asarray(c['centroid'][:2]) - near)); self.fresh = True
        elif rel is not None:
            self.obj = dict(self.obj, centroid=[float(near[0]), float(near[1]), float(self.obj['centroid'][2])])
            if self.blind: self.fresh = True
        self.ctl.log(getattr(self.ctl, 'step', -1), item=self.name, relayfind='seen' if cands else ('blind retry' if self.blind else 'blind'), at=[round(float(v), 3) for v in near])

    def _refind(self, obs):
        if self.ctl.cfg.get('digit_relayfind') and self.relay is not None and self.leg == 1 and not getattr(self, 'wide', False):
            return self._relayfind(obs)
        if not getattr(self, 'wide', False): return super().refind(obs)
        near = np.asarray(self.obj['centroid'][:2], float); self.fresh = False
        clouds = [c for c in head_digit_clouds(obs) if np.linalg.norm(c[:, :2].mean(0) - near) < 0.12]
        ex = getattr(self, 'exclude_xy', None)
        if ex: clouds = [c for c in clouds if all(np.linalg.norm(c[:, :2].mean(0) - p) >= 0.025 for p in ex)]
        if not clouds: return
        pick = None
        if self.value is not None and len(clouds) > 1:
            vals = classify([silhouette(c) for c in clouds])
            hit = [c for c, v in zip(clouds, vals) if v == self.value]
            if hit: pick = hit[0]
        if pick is None: pick = min(clouds, key=lambda c: np.linalg.norm(c[:, :2].mean(0) - near))
        top = float(np.percentile(pick[:, 2], 95))
        self.obj = dict(self.obj, points=pick, centroid=[*map(float, pick[:, :2].mean(0)), top], top_z=top)
        self.fresh = True; self.wide = False

    def _at_place(self):
        sub = getattr(self.sk, 'sub', None)
        return self.sub in ('place', 'drop') and (sub == 'settle' or (sub == 'carry' and len(getattr(self.sk, 'way', []) or []) <= 1))

    def _holding(self):
        sub = getattr(self.sk, 'sub', None)
        return (self.sub == 'pick' and sub == 'lift') or (self.sub in ('place', 'drop') and sub in ('start', 'carry', 'settle'))


class SafeArmHome(ArmHome):
    """One arm home along K.Home's path (pg_agent/skills.py Home): rise, go with the CURRENT orientation to a point 25 cm in front of / 13 cm above home, turn there, slide back over home, drop."""

    low = False

    def at_home(self, obs):
        pose = self.pose(obs); t = np.asarray(self.initial[self.arm], float)
        return float(np.max(np.abs(pose[:3] - t[:3]))) < 0.06 and math.degrees(S.angle_between(pose[3:], t[3:])) < 10.

    def step(self, obs):
        self.calls += 1
        if self.initial is None or self.calls > 60 or self.at_home(obs): return self.finish(True)
        if not self.way:
            if self.calls > 1: return self.finish(True)
            pose = self.pose(obs); t = np.asarray(self.initial[self.arm], float)
            if self.low:
                zl = float(np.clip(pose[2] + 0.02, 0.96, 0.99)); back = np.r_[t[0], t[1] + 0.10, zl]
                self.way = [np.r_[pose[:2], zl, pose[3:]], np.r_[back, pose[3:]], np.r_[back, t[3:]], t]
            else:
                zt = max(pose[2] + 0.03, t[2] + 0.13); mid = np.r_[t[0], t[1] + 0.25, t[2] + 0.13]
                self.way = [np.r_[pose[:2], zt, pose[3:]], np.r_[mid, pose[3:]], np.r_[mid, t[3:]], np.r_[t[:2], t[2] + 0.13, t[3:]], t]
        r = self.follow(obs, 'home', gripper=1., tol=0.02)
        if r in ('done', 'stuck'): return self.finish(True)
        return r


class FastHome:
    name = 'home'

    def __init__(self, initial, low=False):
        self.initial = initial; self.arms = {a: SafeArmHome(a, initial) for a in ('left', 'right')}; self.calls = 0; self.result = None
        for sk in self.arms.values(): sk.low = low

    def home(self, obs, a):
        pose = np.asarray(obs['state'][f'{a}_ee_pose'], float); t = np.asarray(self.initial[a], float)
        return (float(np.max(np.abs(pose[:3] - t[:3]))) < 0.06 and math.degrees(S.angle_between(pose[3:], t[3:])) < 10.
                and float(obs['state'][f'{a}_ee_joint_state'][0]) > 0.9)

    def step(self, obs):
        self.calls += 1; arms = {}
        for a, sk in self.arms.items():
            p = None if (sk is None or self.home(obs, a)) else sk.step(obs)
            if p is None: self.arms[a] = None; p = dict(skill='hold', arm=a, phase='home', steps=4)
            arms[a] = p
        if all(sk is None for sk in self.arms.values()) or self.calls > 60:
            self.result = dict(skill='home', ok=all(self.home(obs, a) for a in self.arms), calls=self.calls); return None
        return dict(skill='parallel', phase='home', arms=arms)


class Peek:
    """v9: move the arm whose gripper hides a low-confidence digit out of the head camera's way (low path, wrist z 0.98,
    halfway to the midline and 15 cm forward), so the next job boundary can re-read it before anything is placed."""

    def __init__(self, arm, initial):
        self.arm = arm; self.initial = initial; self.ok = False; self.info = {}; self.sk = None; self.calls = 0

    def describe(self): return f'peek:{self.arm}'
    def holding(self): return False

    def step(self, obs, step):
        self.calls += 1
        if self.sk is None:
            pose = np.asarray(obs['state'][f'{self.arm}_ee_pose'], float)
            self.sk = ArmHome(self.arm, self.initial)
            self.sk.way = [np.r_[pose[0], pose[1], 0.98, pose[3:]], np.r_[0.5 * pose[0], pose[1] + 0.15, 0.98, pose[3:]]]
        p = None if self.calls > 12 else self.sk.step(obs)
        if p is None: self.ok = True; return None
        return p


class Digits(Seq):
    def __init__(self, cfg, perception):
        cfg = {**DEFAULTS, **cfg}
        super().__init__(cfg, perception); self.budget = int(cfg.get('step_budget', 1050))
        global FONT1, READVOTE, RGBSIL, AREA1
        FONT1 = bool(cfg.get('digit_font1', 0)); READVOTE = bool(cfg.get('digit_readvote', 0)); RGBSIL = bool(cfg.get('digit_rgbsil', 0))
        AREA1 = bool(cfg.get('digit_area1', 0))
        self.home_reserve = int(cfg.get('home_reserve', 20))

    def _fixup_check(self, obs, step):
        """v31 (`digit_fixup`): every job done - look at each placed digit on its pad (head camera, colour silhouette) and re-pick it once if it lies the wrong way (|yaw| > 45 deg, not 0/8) or > 18 mm off the pad centre."""
        if getattr(self, '_fixups', 0) >= 2 or step > self.budget - 160 or not getattr(self, 'moves', None): return
        done_ok = {e['done'].split(':')[0] for e in self.events if 'done' in e and e.get('ok')}
        checked = self.__dict__.setdefault('_fix_checked', set())
        tcps = [S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[:2] for a in ('left', 'right')]
        cl = None
        for m in self.moves:
            if m.get('peek') or m.get('v') is None or m.get('dst') is None or m.get('fixup'): continue
            key = (m['v'], tuple(np.round(m['dst'], 3)))
            if key in checked or f"digit{m['v']}" not in done_ok: continue
            dst = np.asarray(m['dst'], float)
            if min(np.linalg.norm(t - dst) for t in tcps) < 0.10: continue
            if cl is None: cl = [c for c in head_digit_clouds(obs) if getattr(c, 'sil_c', None) is not None and int(c.sil.sum()) >= 200]
            checked.add(key)
            if not cl: continue
            c = min(cl, key=lambda c: np.linalg.norm(c.sil_c - dst)); off = float(np.linalg.norm(c.sil_c - dst))
            if off > 0.04: continue
            y = yaw_of(obs, c.sil_c, m['v']); y = None if y is None else (y + 180.) % 360. - 180.
            wrong = y is not None and m['v'] not in (0, 8) and abs(y) > 45. and not (m['v'] == 2 and abs(y) > 150.)
            if not wrong and off <= 0.018: continue
            fx = dict(m, d=dict(points=np.asarray(c, float), centroid=[float(c.sil_c[0]), float(c.sil_c[1]), float(m['z']) + 0.016], top_z=float(m['z']) + 0.016),
                      relay=None, arm='left' if dst[0] <= 0 else 'right', turn=-float(np.clip(y, -135., 135.)) if wrong else 0., yaw_raw=y, fixup=True)
            self.moves.append(fx); self.jobs.append(lambda obs_, step_, m=fx: self._start_fix(m))
            self._fixups = getattr(self, '_fixups', 0) + 1; self.skill = None
            self.log(step, fixup=[m['v'], None if y is None else round(y), round(off * 1000)])
            if self._fixups >= 2: return

    def _start_fix(self, m):
        """v31 job factory: the placed digit is re-picked off its pad (fingertips 6 mm higher: it lies on the pad) via the
        value-matched head-cluster refind (`wide`), turned by m['turn'] and set back on the same pad."""
        mv = self.make(m)
        mv.wide = True; mv.tip_above = float(mv.tip_above or 0.) + max(0., float(m['z']) - S.TABLE_Z)
        return mv

    def note_release(self, job):
        """v22: where each arm last let go (a relay's leg 0 is the first arm, leg 1 the other one)."""
        info = getattr(job, 'info', None) or {}
        lr = self.__dict__.setdefault('last_release', {})
        if info.get('released0') is not None: lr[job.arm] = info['released0']
        if info.get('released1') is not None and getattr(job, 'relay', None) is not None: lr[other(job.arm)] = info['released1']

    def proposal(self, obs, step, initial=None):
        """v3 (`digit_overlap`): while one arm works, send the other one home in the same decision (skill 'parallel')."""
        if self.cfg.get('digit_reread') and self.planned and hasattr(self, 'entries') and self.job is not None \
                and all(m.get('peek') for m in self.moves[:self.k]) and not self.job.holding() \
                and getattr(self.job, 'sub', None) in ('find', 'pick') and getattr(getattr(self.job, 'sk', None), 'sub', None) in (None, 'start', 'pre') \
                and any(e['conf'] < 0.85 for e in self.entries):
            try:
                if self.reread(obs, step, force=True): self.job = None
            except Exception as exc: self.log(step, reread_error=f'{type(exc).__name__}: {exc}')
        if self.cfg.get('digit_retry2') and self.planned and self.k >= len(self.jobs) and not self.homed and getattr(self, '_retry_pending', None):
            try: self._retry_check(step)
            except Exception as exc: self.log(step, retry2_error=f'{type(exc).__name__}: {exc}')
        if self.cfg.get('digit_fixup') and self.planned and self.k >= len(self.jobs) and not self.homed and self.initial is not None:
            try: self._fixup_check(obs, step)
            except Exception as exc: self.log(step, fixup_error=f'{type(exc).__name__}: {exc}')
        if self.cfg.get('digit_fasthome') and self.planned and self.k >= len(self.jobs) and not self.homed \
                and self.initial is not None and not isinstance(self.skill, FastHome):
            self.skill = FastHome(self.initial, low=bool(self.cfg.get('digit_lowhome'))); self.log(step, fast_home=True)
        job0 = self.job
        p = super().proposal(obs, step, initial)
        if self.cfg.get('digit_unfold') and job0 is not None and job0 is not self.job and isinstance(job0, DigitMove): self.note_release(job0)
        if self.cfg.get('digit_retry2') and job0 is not None and job0 is not self.job and isinstance(job0, DigitMove):
            if not job0.ok and getattr(job0, 'move', None) is not None and not job0.move.get('retry') \
                    and job0.move['v'] not in self.__dict__.setdefault('_retry_seen', set()):
                self._retry_seen.add(job0.move['v'])
                self.__dict__.setdefault('_retry_pending', []).append((job0.move, dict(job0.obj)))
            elif job0.ok:
                info = getattr(job0, 'info', None) or {}; fin = info.get('released1') or info.get('released0')
                if fin is not None: self.__dict__.setdefault('placed_xy', []).append(np.asarray(fin[:2], float))
        if self.cfg.get('digit_relayfind') and job0 is not None and job0 is not self.job and getattr(job0, 'ok', False):
            info = getattr(job0, 'info', None) or {}; fin = info.get('released1') or info.get('released0')
            if fin is not None: self.__dict__.setdefault('placed_xy', []).append(np.asarray(fin[:2], float))
        if not self.cfg.get('digit_overlap') or self.job is None or self.initial is None or not isinstance(p, dict): return p
        x = p.get('arm')
        if p.get('skill') not in ('move_delta', 'gripper', 'hold') or x not in ('left', 'right'): return p
        y = other(x); st = obs['state']
        pose_y = np.asarray(st[f'{y}_ee_pose'], float)
        park = getattr(self, '_park', {})
        self._park = park; park.pop(x, None)
        rl = getattr(self.job, 'relay', None)
        if self.cfg.get('digit_prepos') and rl is not None and getattr(self.job, 'leg', 1) == 0 and y == other(getattr(self.job, 'arm', x)) \
                and float(st[f'{y}_ee_joint_state'][0]) > 0.9:
            q = S.grasp_quaternion(0., 90.); side = 0.13 if y == 'right' else -0.13
            goal = S.wrist_pose_for_tcp([float(rl[0]) + side, float(rl[1]), 0.98 - 0.145], q)
            sk = park.get(y)
            if not (isinstance(sk, ArmHome) and getattr(sk, 'stage', False)):
                if np.linalg.norm(pose_y[:3] - goal[:3]) < 0.02: return p
                sk = park[y] = ArmHome(y, self.initial); sk.stage = True
                sk.way = [np.r_[pose_y[:2], max(pose_y[2], 0.98), pose_y[3:]], goal]; self.log(step, stage=y)
            py = sk.step(obs)
            if py is None or py.get('arm') != y: return p
            tcp_x = S.tcp_position(np.asarray(st[f'{x}_ee_pose'], float)); tcp_y = S.tcp_position(pose_y)
            if p.get('skill') == 'move_delta' and np.linalg.norm((tcp_x + np.asarray(p.get('delta_xyz') or [0., 0., 0.]))[:2] - tcp_y[:2]) < 0.10:
                p = dict(skill='hold', arm=x, phase='hold', steps=4)
                sk_x = getattr(self.job, 'sk', None)
                if sk_x is not None: sk_x.stall = [None, 0]; sk_x._best = None
            return dict(skill='parallel', phase='home', arms={x: p, y: py})
        if self.cfg.get('digit_preapproach') and float(st[f'{y}_ee_joint_state'][0]) > 0.9 \
                and not (rl is not None and getattr(self.job, 'leg', 1) == 0 and y == other(getattr(self.job, 'arm', x))):
            hp = self._preapproach(y, x, st)
            if hp is not None:
                sk = park.get(y)
                if not (isinstance(sk, ArmHome) and getattr(sk, 'hover', None) is not None and np.allclose(sk.hover, hp[:3])):
                    if np.linalg.norm(pose_y[:3] - hp[:3]) < 0.02: return p
                    sk = park[y] = ArmHome(y, self.initial); sk.hover = hp[:3].copy()
                    sk.way = [np.r_[pose_y[:2], max(pose_y[2], 0.98), pose_y[3:]], hp]; self.log(step, preapproach=y)
                py = sk.step(obs)
                if py is not None and py.get('arm') == y:
                    tcp_x = S.tcp_position(np.asarray(st[f'{x}_ee_pose'], float)); tcp_y = S.tcp_position(pose_y)
                    if p.get('skill') == 'move_delta' and np.linalg.norm((tcp_x + np.asarray(p.get('delta_xyz') or [0., 0., 0.]))[:2] - tcp_y[:2]) < 0.10:
                        p = dict(skill='hold', arm=x, phase='hold', steps=4)
                        sk_x = getattr(self.job, 'sk', None)
                        if sk_x is not None: sk_x.stall = [None, 0]; sk_x._best = None
                    return dict(skill='parallel', phase='home', arms={x: p, y: py})
                return p
        if np.linalg.norm(pose_y[:3] - np.asarray(self.initial[y], float)[:3]) < 0.03 or float(st[f'{y}_ee_joint_state'][0]) < 0.9:
            park.pop(y, None); return p
        sk = park.get(y)
        if sk == 'done': return p
        if sk is None:
            sk = park[y] = SafeArmHome(y, self.initial); sk.low = bool(self.cfg.get('digit_lowhome')); self.log(step, park=y)
        py = sk.step(obs)
        if py is None: park[y] = 'done'; return p
        if py.get('arm') != y: return p
        tcp_x = S.tcp_position(np.asarray(st[f'{x}_ee_pose'], float)); tcp_y = S.tcp_position(pose_y)
        goal_x = tcp_x + np.asarray(p.get('delta_xyz') or [0., 0., 0.], float)
        if p.get('skill') == 'move_delta' and np.linalg.norm(goal_x[:2] - tcp_y[:2]) < 0.12:
            p = dict(skill='hold', arm=x, phase='hold', steps=4)
            sk_x = getattr(self.job, 'sk', None)
            if sk_x is not None: sk_x.stall = [None, 0]; sk_x._best = None
        return dict(skill='parallel', phase='home', arms={x: p, y: py})

    def _preapproach(self, y, x, st):
        """v23: wrist pose over the next job's digit for idle arm y, or None when not applicable/safe."""
        moves = getattr(self, 'moves', None) or []
        k = self.k + 1
        while k < len(moves) and moves[k].get('peek'): k += 1
        if k >= len(moves): return None
        m = moves[k]
        if m.get('arm') != y or m.get('d') is None: return None
        if self.cfg.get('digit_reread') and any(e['conf'] < 0.85 for e in getattr(self, 'entries', [])
                                                 if e['id'] not in {mm.get('id') for mm in moves[:self.k + 1]}):
            return None
        xy = np.asarray(m['d']['centroid'][:2], float)
        cur = moves[self.k] if self.k < len(moves) else None
        if cur is not None and cur.get('d') is not None:
            work = [np.asarray(cur['d']['centroid'][:2], float)]
            if cur.get('dst') is not None: work.append(np.asarray(cur['dst'], float))
            if cur.get('relay') is not None: work.append(np.asarray(cur['relay'], float))
            if min(np.linalg.norm(xy - w) for w in work) < 0.15: return None
        tcp_x = S.tcp_position(np.asarray(st[f'{x}_ee_pose'], float))
        if np.linalg.norm(xy - tcp_x[:2]) < 0.15: return None
        hp = S.wrist_pose_for_tcp([xy[0], xy[1], 0.98 - 0.145], S.grasp_quaternion(0., 90.))
        if S.wrist_reach(y, hp[:3]) > 0.50: return None
        return hp

    def find_pads(self, obs):
        pads, info = self.perceive(obs, PAD_Q, lambda o: o['top_z'] < S.TABLE_Z + 0.02 and max(o['extent'][:2]) < 0.13 and o['extent'][0] > 0.04,
                                    cams=('cam_head',))
        pads = [p for p in pads if p['centroid'][1] > -0.20]
        pads.sort(key=lambda p: p['centroid'][0]); return pads

    def find_digits(self, obs, pads):
        def ok(o):
            if o['top_z'] > S.TABLE_Z + 0.04 or max(o['extent'][:2]) > 0.09 or o['n'] < 12: return False
            return all(np.linalg.norm(np.asarray(o['centroid'][:2]) - np.asarray(p['centroid'][:2])) > 0.035 for p in pads)
        ds, info = self.perceive(obs, DIGIT_Q, ok, gap=0.025)
        return [d for d in ds if -0.33 < d['centroid'][1] < 0.05]

    def dump(self, obs, step, tag):
        import os
        d = os.environ.get('PG_AGENT_RUN_DIR')
        if not d: return
        try:
            n = getattr(self, '_dumps', 0)
            if n >= 6: return
            self._dumps = n + 1
            v = obs['vision']['cam_head']
            np.savez_compressed(f"{d}/readobs_{os.getpid()}_{id(self) % 100000}_{step:04d}_{tag}.npz", depth=np.asarray(v['depth'], np.float32),
                                color=np.asarray(v['color'], np.uint8), state=json.dumps({k: np.asarray(x, float).tolist() for k, x in obs['state'].items()}))
        except Exception as exc: self.log(step, dump_error=str(exc))

    def _declutter(self, obs, pads, digits, step):
        """v33 (`digit_declutter`): keep clutter out of the plan (arrange_largest_number_random: 20 clutter objects on the table)."""
        P = [np.asarray(p['centroid'][:2], float) for p in pads]
        if len(P) >= 3:
            keep = [i for i in range(len(P)) if min(np.linalg.norm(P[i] - P[j]) for j in range(len(P)) if j != i) <= 0.12]
            if len(keep) < len(P):
                self.log(step, declutter_pads=[[round(float(v), 3) for v in P[i]] for i in range(len(P)) if i not in keep])
                pads = [pads[i] for i in keep]; self._decluttered = True
        trig = len(digits) > len(pads) or getattr(self, '_decluttered', False)
        if trig and self.cfg.get('digit_declutter2'): pads, digits = self._declutter2(obs, pads, digits, step)
        if len(digits) <= len(pads): return pads, digits
        clouds = head_digit_clouds(obs); cents = [c[:, :2].mean(0) for c in clouds]; pts = []; head = []
        for d in digits:
            xy = np.asarray(d['centroid'][:2], float)
            j = int(np.argmin([np.linalg.norm(c - xy) for c in cents])) if cents else -1
            if j >= 0 and np.linalg.norm(cents[j] - xy) < 0.03: pts.append(clouds[j]); head.append(True)
            else: pts.append(np.asarray(d['points'], float)); head.append(False)
        bands = (0.003, 0.004, 0.005) if READVOTE else (0.004,)
        tot = None
        for b in bands:
            sc, _ = _scores([silhouette(c, b) for c in pts])
            tot = sc if tot is None else tot + sc
        best = (tot / len(bands)).max(1)
        order = sorted(range(len(digits)), key=lambda i: ((head[i] if DECLUTTER_HEAD_FIRST else 0), float(best[i])), reverse=True)
        kept = sorted(order[:len(pads)]); self._decluttered = True
        self.log(step, declutter=dict(kept=[[round(float(v), 3) for v in digits[i]['centroid'][:2]] for i in kept],
                                      dropped=[[round(float(v), 3) for v in digits[i]['centroid'][:2]] for i in range(len(digits)) if i not in kept],
                                      score=[round(float(x), 3) for x in best], head=head))
        return pads, [digits[i] for i in kept]

    def _declutter2(self, obs, pads, digits, step):
        """v34 (`digit_declutter2`, on top of v33 and only when v33 triggered - never on standard): (1) drop detections outside the digits' spawn region."""
        def inside(xy): return abs(xy[0]) <= 0.43 and -0.275 <= xy[1] <= -0.02
        out = [d for d in digits if not inside(d['centroid'][:2])]
        if out:
            digits = [d for d in digits if inside(d['centroid'][:2])]; self._decluttered = True
            self.log(step, declutter2_out=[[round(float(v), 3) for v in d['centroid'][:2]] for d in out])
        if len(digits) < len(pads):
            cl = [c for c in head_digit_clouds(obs) if getattr(c, 'sil_c', None) is not None and int(c.sil.sum()) >= 200 and inside(c.sil_c)]
            cl = [c for c in cl if all(np.linalg.norm(c.sil_c - np.asarray(d['centroid'][:2], float)) >= 0.03 for d in digits)]
            if cl:
                sc = []; classify_clouds(cl, None, sc)
                add = sorted([(s_, i) for i, s_ in enumerate(sc) if s_ >= 0.85], reverse=True)[:len(pads) - len(digits)]
                for s_, i in add:
                    c = np.asarray(cl[i], float); top = float(np.percentile(c[:, 2], 95))
                    digits = digits + [dict(centroid=[float(cl[i].sil_c[0]), float(cl[i].sil_c[1]), float(c[:, 2].mean())], points=c, top_z=top,
                                            extent=list(np.ptp(c, 0)), n=len(c), score=float(s_))]
                if add:
                    self._decluttered = True
                    self.log(step, declutter2_add=[[round(float(cl[i].sil_c[0]), 3), round(float(cl[i].sil_c[1]), 3), round(float(s_), 3)] for s_, i in add])
        return pads, digits

    def read_values(self, obs, digits):
        if not digits: return []
        self.dump(obs, getattr(self, 'step', 0), 'plan')
        clouds = head_digit_clouds(obs); cents = [c[:, :2].mean(0) for c in clouds]; pts = []; src = []
        for d in digits:
            xy = np.asarray(d['centroid'][:2], float)
            j = int(np.argmin([np.linalg.norm(c - xy) for c in cents])) if cents else -1
            if j >= 0 and np.linalg.norm(cents[j] - xy) < 0.03: pts.append(clouds[j]); src.append('head')
            else: pts.append(np.asarray(d['points'], float)); src.append('sam')
        yaws = []; scs = []; vals = classify_clouds(pts, yaws, scs)
        self.yaw_est = [y if s_ == 'head' else None for y, s_ in zip(yaws, src)]
        self.conf = [round(c, 3) for c in scs]
        self.read_text = f'clusters {len(clouds)} src {src}'
        return vals

    def plan(self, obs, step):
        pads = self.find_pads(obs); digits = self.find_digits(obs, pads)
        self.log(step, pads=[p['centroid'] for p in pads], digits=[d['centroid'] for d in digits])
        if not pads or not digits: self.log(step, plan='nothing found'); return
        alld = digits
        if self.cfg.get('digit_declutter'): pads, digits = self._declutter(obs, pads, digits, step)
        vals = self.read_values(obs, digits)
        self.log(step, values=vals, reply=getattr(self, 'read_text', ''))
        turn = bool(self.cfg.get('digit_turn', 0)); ye = list(getattr(self, 'yaw_est', None) or [None] * len(digits))
        self.log(step, yaw_est=[None if y is None else round(y) for y in ye])
        conf = list(getattr(self, 'conf', None) or [1.] * len(digits))
        self.log(step, conf=conf)
        if len(pads) != len(digits): self.log(step, warn=f'{len(pads)} pads vs {len(digits)} digits')
        self.pads = pads
        self.entries = [dict(id=i, v=v, d=d, y=y, conf=c) for i, (v, d, y, c) in enumerate(zip(vals, digits, ye, conf))]
        moves = self._moves([(e, pads[k]) for k, e in enumerate(sorted(self.entries, key=lambda e: -e['v'])[:len(pads)])])
        h = [float(d['top_z']) - S.TABLE_Z for d in digits if d.get('top_z')]
        self.piece_h = float(np.median(h)) if h else 0.016
        if self.cfg.get('digit_reread'):
            for e in self.entries:
                if e['conf'] >= 0.85: continue
                xy = np.asarray(e['d']['centroid'][:2], float)
                near = [a for a in ('left', 'right') if np.linalg.norm(S.tcp_position(np.asarray(obs['state'][f'{a}_ee_pose'], float))[:2] - xy) < 0.25]
                if near and self.initial is not None:
                    a = near[0]; moves = [dict(id=None, pad=None, v=None, arm=a, relay=None, yaw=0., dst=None, peek=True)] + moves
                    self.log(step, peek=dict(arm=a, id=e['id'], conf=e['conf'])); break
        self.moves = moves
        for m in moves:
            self.jobs.append(lambda obs_, step_, m=m: self._start(m, obs_, step_))
        self.all = alld
        self.log(step, plan=[dict(v=m['v'], arm=m['arm'], relay=m['relay'] is not None, yaw=round(m['yaw']), dst=m['dst']) for m in moves])

    def _moves(self, pairs):
        """Moves for (entry, pad) pairs, easy direct ones first."""
        turn = bool(self.cfg.get('digit_turn', 0)); moves = []
        for e, pad in pairs:
            v, d, y_est = e['v'], e['d'], e['y']
            dst = np.asarray(pad.get('footprint_center') or pad['centroid'][:2], float)
            arm, relay = plan_arms(d['centroid'][:2], dst, RELAY, S.TABLE_Z + 0.01, pad['top_z'] + 0.01,
                                    slack=CROSS, cross_reach=0.46)
            if turn:
                yaw = float(np.clip(y_est, -50., 50.)) if y_est is not None and (abs(y_est) >= 20. or self.cfg.get('digit_demograsp')) else 0.
            else: yaw = digit_yaw(d) if v not in (0, 8) else 0.
            moves.append(dict(v=v, d=d, id=e['id'], yaw_raw=y_est, pad=pad, dst=dst, z=float(pad['top_z']), arm=arm, relay=relay, yaw=yaw, turn=-yaw if turn else 0., dist=float(np.linalg.norm(np.asarray(d['centroid'][:2]) - dst))))
        moves.sort(key=lambda m: (m['relay'] is not None, m['dist']))
        return moves

    def _start(self, m, obs, step):
        """Job factory, called by Seq.proposal exactly at a job boundary: re-read first (v9), then build the job - from the
        possibly re-planned list."""
        if self.cfg.get('digit_reread') and self.k > 0 and getattr(self, '_reread_k', -1) != self.k and hasattr(self, 'entries'):
            try: self.reread(obs, step)
            except Exception as exc: self.log(step, reread_error=f'{type(exc).__name__}: {exc}')
            m = self.moves[self.k] if self.k < len(self.moves) else m
        return Peek(m['arm'], self.initial) if m.get('peek') else self._mk(m)

    def _mk(self, m):
        mv = self.make(m)
        if self.cfg.get('digit_retry2'): mv.move = m
        return mv

    def _retry_check(self, step):
        """v32 (`digit_retry2`): second pass over failed digits with the idle steps. v24 ft7 clean episodes: of 413 below 100,
        302 had a failed job (Move.fail gives up after 2 tries) and then idled a median 328 steps at home; 163 of 543 had
        exactly one failed job and enough steps for one more try. Each failed digit gets ONE more job from where it lies now
        (arm/relay re-planned), value-matched head-cluster refind that skips placed digits, fresh yaw, picking arm home first.
        At most 2 retries per episode; only if the steps fit (direct 160, relayed 290: p90 of a clean move + home reserve)."""
        pend = self.__dict__.setdefault('_retry_pending', [])
        while pend and getattr(self, '_retries', 0) < 2:
            m, obj = pend.pop(0)
            entry = dict(v=m['v'], d=dict(points=np.asarray(obj['points'], float), centroid=list(obj['centroid'])), y=None, id=m.get('id'))
            m2 = self._moves([(entry, m['pad'])])[0]
            need = 290 if m2['relay'] is not None else 160
            if step + need > self.budget:
                self.log(step, retry2_skip=[m['v'], need, step]); continue
            m2['retry'] = True; self.moves.append(m2); self.jobs.append(lambda obs_, step_, m=m2: self._start_retry(m))
            self._retries = getattr(self, '_retries', 0) + 1; self.skill = None
            self.log(step, retry2=[m['v'], m2['relay'] is not None, step])

    def _start_retry(self, m):
        mv = self.make(m)
        mv.wide = True; mv.retry_init = True
        mv.exclude_xy = [np.asarray(p, float) for p in getattr(self, 'placed_xy', []) or []]
        if self.initial is not None:
            mv.sk = SafeArmHome(m['arm'], self.initial); mv.sk.low = True; mv.sub = 'clear'; mv._clear2 = True
        return mv

    def reread(self, obs, step, force=False):
        started = {m['id'] for m in self.moves[:self.k]}
        low = [e for e in self.entries if e['id'] not in started and e['conf'] < 0.85]
        if not force: self._reread_k = self.k
        if not low: return False
        clouds = head_digit_clouds(obs)
        if getattr(self, '_decluttered', False):
            ec = [np.asarray(e['d']['centroid'][:2], float) for e in self.entries]
            clouds = [c for c in clouds if min(np.linalg.norm(c[:, :2].mean(0) - x) for x in ec) < 0.03]
        self.dump(obs, step, 'reread')
        if not clouds: return False
        cents = [c[:, :2].mean(0) for c in clouds]; yaws = []; scs = []
        vals = classify_clouds(clouds, yaws, scs)
        changed = False
        for e in low:
            xy = np.asarray(e['d']['centroid'][:2], float)
            j = int(np.argmin([np.linalg.norm(c - xy) for c in cents]))
            if np.linalg.norm(cents[j] - xy) > 0.03 or scs[j] < 0.85: continue
            self.log(step, reread=dict(id=e['id'], old=e['v'], new=vals[j], conf=round(scs[j], 3)))
            if vals[j] != e['v']: changed = True
            e.update(v=vals[j], conf=scs[j], y=yaws[j])
        if not changed: return False
        used = {id(m['pad']) for m in self.moves[:self.k] if m.get('pad') is not None}
        rank = sorted(self.entries, key=lambda e: -e['v'])
        free = [p for p in self.pads if id(p) not in used]; pairs = []
        for e in rank:
            if e['id'] in started or not free: continue
            want = self.pads[rank.index(e)] if rank.index(e) < len(self.pads) else None
            pad = want if want is not None and id(want) not in used and want in free else free[0]
            free.remove(pad); pairs.append((e, pad))
        new = self._moves(pairs)
        self.moves = self.moves[:self.k] + new
        self.jobs = self.jobs[:self.k] + [lambda obs_, step_, m=m: self._start(m, obs_, step_) for m in new]
        self.log(step, replan=[dict(v=m['v'], arm=m['arm'], relay=m['relay'] is not None, dst=m['dst']) for m in new])
        return True

    def make(self, m):
        press = float(self.cfg.get('digit_press', 0.01))
        mv = DigitMove(self, f"digit{m['v']}", DIGIT_Q, m['d'], m['dst'], m['z'], m['arm'], relay=m['relay'],
                    filt=lambda o: o['top_z'] < S.TABLE_Z + 0.05 and max(o['extent'][:2]) < 0.09,
                    pick_kw=dict(thetas=(90., 75., 60.)), place_kw=dict(arc=dict(peak=S.TABLE_Z + (0.04 if self.cfg.get('digit_lowcarry') else 0.07), step=0.012), press=press, settle=0 if self.cfg.get('digit_trim') else 1), fast=True, flat=True,
                    turn_deg=float(m.get('turn', 0.)), gap=0.025, obstacles_fn=lambda: self.all,
                    tip_above=float(np.clip(0.35 * getattr(self, 'piece_h', 0.016), 0.004, 0.011)))
        mv.overlap = bool(self.cfg.get('digit_overlap', 0)); mv.squeeze = bool(self.cfg.get('digit_squeeze', 0)); mv.value = m['v']; mv.softopen = bool(self.cfg.get('digit_softopen', 0)); mv.pinch = bool(self.cfg.get('digit_pinch', 0)); mv.trim = bool(self.cfg.get('digit_trim', 0))
        mv.demograsp = bool(self.cfg.get('digit_demograsp', 0)); mv.yaw0 = m.get('yaw_raw'); mv.lowcarry = bool(self.cfg.get('digit_lowcarry', 0)); mv.softstart = bool(self.cfg.get('digit_softstart', 0)); mv.unfold = bool(self.cfg.get('digit_unfold', 0)); return mv


def build(cfg, perception): return Digits(cfg, perception)
