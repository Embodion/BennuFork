"""RGB + two-view geometry for the insertx detectors that need mm-level structure (keyhole, outlet slots, coin slit / coin top)."""
import numpy as np

_ORIG = {}
KEYWAY_V2 = False


def luminance(obs, cam):
    return np.asarray(obs['vision'][cam]['color'], float).mean(-1)


def ray(cam, uv):
    """World origin and unit direction of the ray through pixel(s) uv (OpenCV, +Z forward)."""
    uv = np.atleast_2d(np.asarray(uv, float)); K = cam['K']; T = cam['camera_to_world']
    d = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))] @ T[:3, :3].T
    return T[:3, 3], d / np.linalg.norm(d, axis=1, keepdims=True)


def triangulate(cam_a, uv_a, cam_b, uv_b):
    """Midpoint of the closest points of two rays; returns (point, gap between the rays in m)."""
    oa, da = ray(cam_a, uv_a); ob, db = ray(cam_b, uv_b); da, db = da[0], db[0]
    w = oa - ob; a, b, c = da @ da, da @ db, db @ db; d, e = da @ w, db @ w; den = a * c - b * b
    if abs(den) < 1e-12: return None, np.inf
    s = (b * e - c * d) / den; t = (a * e - b * d) / den
    pa = oa + s * da; pb = ob + t * db
    return 0.5 * (pa + pb), float(np.linalg.norm(pa - pb))


def dark_components(mask_dark, mask_region, label):
    lab, n = label(mask_dark & mask_region)
    return lab, n


def keyhole(obs, cam, centre_xy, z_top, radius=0.02, drop=0.006):
    """RGB keyhole: in the region within `radius` of the estimate on the face z = z_top, the keyhole is the darkest connected
    blob (near black; the copper face and its shading stay > ~40/255). Shape analysis is the one in scene.keyhole, pixels
    put onto the face by exact rays. `drop` is unused (no depth)."""
    SC = _ORIG['module']
    L = luminance(obs, cam); H, W = L.shape
    rp = SC.ray_plane(obs, cam, np.ones((H, W), bool), z_top).reshape(H, W, 3)
    P = SC.cloud(obs, cam)
    region = (np.linalg.norm(rp[..., :2] - np.asarray(centre_xy)[:2], axis=-1) < max(radius, 0.025)) & ~SC.dilate(SC.robot_mask(obs, P), 3)
    if region.sum() < 50: return None
    ref = float(np.percentile(L[region], 60))
    dark = region & (L < min(35., 0.3 * ref))
    lab, n = SC.label(dark)
    if n == 0: return None
    sizes = [(lab == i).sum() for i in range(1, n + 1)]; i = int(np.argmax(sizes)) + 1
    seed = lab == i
    rim = region & SC.dilate(~region, 2)
    m = seed
    for thr in range(40, 125, 5):
        hi = region & (L < thr); labh, nh = SC.label(hi)
        ids = np.unique(labh[seed]); ids = ids[ids > 0]
        g = np.isin(labh, ids) if len(ids) else seed
        if (g & rim).any() or span(rp[g][:, :2]) > 0.020: break
        m = g
    m = fill_holes(m, SC.label)
    if m.sum() < 8: return None
    return _ORIG['keyhole_shape'](rp, m, cam)


def teeth_side(obs, cam, u, t, centre_xy, z_top):
    """key_f1: which side of the table key its bit (teeth) sticks out on, from a wrist camera looking down at it (A's pregrasp hover, ~5 cm above)."""
    import cv2
    SC = _ORIG['module']
    rgb = np.asarray(obs['vision'][cam]['color']); hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 2] > 170) & (hsv[..., 1] < 60)
    rp = SC.ray_plane(obs, cam, np.ones(m.shape, bool), z_top).reshape(m.shape + (3,))[..., :2]
    m &= np.linalg.norm(rp - np.asarray(centre_xy)[:2], axis=-1) < 0.06
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n < 2: return None, dict(reason='no key pixels')
    m = lab == 1 + int(np.argmax(st[1:, 4]))
    P = rp[m]; s = P @ np.asarray(u)[:2]; r = P @ np.asarray(t)[:2]
    lo, hi = np.percentile(s, [1, 99]); L = hi - lo
    if not 0.035 < L < 0.075: return None, dict(reason='length %.1f mm' % (L * 1e3))
    B = []
    for a in np.arange(lo, hi, 0.0015):
        k = (s >= a) & (s < a + 0.0015)
        if k.sum() >= 3: B.append((a - lo, float(np.percentile(r[k], 5)), float(np.percentile(r[k], 95))))
    B = np.array(B); w = B[:, 2] - B[:, 1]
    mid = (B[:, 0] > 0.25 * L) & (B[:, 0] < 0.60 * L)
    if mid.sum() < 3: return None, dict(reason='no shaft')
    sw = float(np.median(w[mid])); sc = float(np.median(0.5 * (B[mid, 1] + B[mid, 2])))
    wide = (B[:, 0] > 0.60 * L) & (w > sw + 0.002)
    if wide.sum() < 2: return None, dict(reason='no bit')
    pos = float(np.mean(B[wide, 2] - sc - 0.5 * sw)); neg = float(np.mean(sc - 0.5 * sw - B[wide, 1]))
    info = dict(out_pos=round(pos * 1e3, 1), out_neg=round(neg * 1e3, 1), L=round(L * 1e3, 1))
    if abs(pos - neg) < 0.0015: return None, info
    return (1 if pos > neg else -1), info


def span(xy):
    """Length of a planar point set along its principal axis (2nd-98th percentile)."""
    if len(xy) < 3: return 0.
    c = xy - xy.mean(0); w, v = np.linalg.eigh(np.cov(c.T)); s = c @ v[:, 1]
    return float(np.percentile(s, 98) - np.percentile(s, 2))


def fill_holes(m, label):
    """The near-black part of a keyhole is its outline rim and the deep end of the keyway; the round part's interior is lit
    (35-50/255, about as dark as shaded face elsewhere). Fill what the dark outline encloses (components of the complement,
    inside the blob's bounding box, that do not touch the box border)."""
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return m
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = m[y0:y1, x0:x1]; lab, n = label(~sub); out = m.copy(); fill = sub.copy()
    for i in range(1, n + 1):
        c = lab == i
        if not (c[0].any() or c[-1].any() or c[:, 0].any() or c[:, -1].any()): fill |= c
    out[y0:y1, x0:x1] = fill
    return out


def outlet_rows(obs, cam, strip, z_top, depth_drop=0.003):
    """RGB outlet slots: inside the strip's footprint on its top face, the slot openings are dark blobs on the white face."""
    SC = _ORIG['module']
    c0 = np.asarray(strip['footprint_center'] if strip.get('footprint_center') else strip['centroid'][:2], float)
    yaw = np.radians(strip['yaw_deg']); u = np.array([np.cos(yaw), np.sin(yaw)]); v = np.array([-u[1], u[0]])
    hl, hw = strip['half_lengths']
    L = luminance(obs, cam); H, W = L.shape
    rp = SC.ray_plane(obs, cam, np.ones((H, W), bool), z_top).reshape(H, W, 3)
    P = SC.cloud(obs, cam)
    rel = rp[..., :2] - c0; s = rel @ u; t = rel @ v
    inbox = (np.abs(s) < hl - 0.003) & (np.abs(t) < hw - 0.002) & ~SC.dilate(SC.robot_mask(obs, P), 3)
    if inbox.sum() < 50: return dict(centre=c0, u=u, v=v, slots=[])
    ref = float(np.percentile(L[inbox], 60))
    m = inbox & (L < 0.82 * ref)
    lab, n = SC.label(m); slots = []
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < 4: continue
        ss, tt = s[sel], t[sel]; cs, ct = float(ss.mean()), float(tt.mean())
        if sel.sum() >= 6:
            w_, v_ = np.linalg.eigh(np.cov(np.c_[ss - cs, tt - ct].T)); ax = v_[:, 1]; elong = float(np.sqrt(max(w_[1], 0) / max(w_[0], 1e-12)))
        else: ax, elong = np.array([1., 0.]), 1.
        slots.append(dict(s=cs, t=ct, n=int(sel.sum()), axis=ax, elong=elong))
    return dict(centre=c0, u=u, v=v, slots=slots)


def _keyhole_shape(rp, m, cam):
    """scene.keyhole's shape analysis on a given hole mask (copied, depth-free)."""
    pts = rp[m][:, :2]; c = pts.mean(0); w, v = np.linalg.eigh(np.cov((pts - c).T)); a = v[:, 1]; b = np.array([-a[1], a[0]])
    s = (pts - c) @ a; r = (pts - c) @ b; lo, hi = np.percentile(s, [2, 98]); L = hi - lo
    def wid(x0, x1):
        q = (s >= x0) & (s <= x1)
        return float(np.percentile(r[q], 97) - np.percentile(r[q], 3)) if q.sum() >= 4 else 0.
    w_lo, w_hi = wid(lo, lo + 0.3 * L), wid(hi - 0.3 * L, hi)
    k = a if w_lo >= w_hi else -a
    tip = c + a * (lo if w_lo >= w_hi else hi)
    rad = 0.5 * max(w_lo, w_hi)
    q = (s - (lo if w_lo >= w_hi else hi)) * (1 if w_lo >= w_hi else -1)
    across = float(np.median(r[q < 2 * rad])) if np.sum(q < 2 * rad) >= 4 else 0.
    centre = tip + k * rad + b * across
    if m.sum() >= 200:
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        ep = rp[edge][:, :2]; qe = (ep - tip) @ k
        sel = qe < 1.5 * rad + 0.002
        if sel.sum() >= 12:
            x, y = ep[sel, 0], ep[sel, 1]; A_ = np.c_[2 * x, 2 * y, np.ones_like(x)]
            sol = np.linalg.lstsq(A_, x ** 2 + y ** 2, rcond=None)[0]; cc = sol[:2]; rr = float(np.sqrt(max(sol[2] + cc @ cc, 0.)))
            if 0.6 * rad < rr < 2.5 * rad and np.linalg.norm(cc - centre) < 0.004: centre, rad = cc, rr
    d_ = pts - centre; far = (np.linalg.norm(d_, axis=1) > 1.3 * rad) & ((d_ @ k) > 0)
    if far.sum() >= 6:
        kk = d_[far].mean(0); kk = kk / np.linalg.norm(kk)
        if KEYWAY_V2 and kk @ k > 0.94: k = kk
    return dict(centre=centre, k=k, radius=rad, length=float(L), n=int(m.sum()), camera=cam, w_round=max(w_lo, w_hi), w_key=min(w_lo, w_hi))


def install(SC):
    """Swap the depth-drop detectors of the scene module for the RGB ones (model-depth runs only)."""
    if _ORIG: return
    _ORIG.update(module=SC, keyhole=SC.keyhole, outlet_rows=SC.outlet_rows, keyhole_shape=_keyhole_shape, find_charger=SC.find_charger,
                 find_strip=SC.find_strip, strip_holes=SC.strip_holes)
    SC.keyhole = keyhole; SC.outlet_rows = outlet_rows


def ray_through(cam, point):
    """Ray from the camera centre through a world point (the point found by intersecting a pixel ray with any plane lies
    on that pixel's ray, so this recovers the observation ray independent of the plane height used)."""
    o = cam['camera_to_world'][:3, 3]; d = np.asarray(point, float) - o
    return o, d / np.linalg.norm(d)


def triangulate_points(cam_a, p_a, cam_b, p_b):
    """3D point from the same feature seen by two cameras, each given as a point on its observation ray. Returns
    (point, gap between the rays in m)."""
    oa, da = ray_through(cam_a, p_a); ob, db = ray_through(cam_b, p_b)
    w = oa - ob; a, b, c = da @ da, da @ db, db @ db; d, e = da @ w, db @ w; den = a * c - b * b
    if abs(den) < 1e-12: return None, np.inf
    s = (b * e - c * d) / den; t = (a * e - b * d) / den
    pa = oa + s * da; pb = ob + t * db
    return 0.5 * (pa + pb), float(np.linalg.norm(pa - pb))


def white_mask(obs, cam):
    """The key (bright, colourless) against the copper face, the wood and the black fingers."""
    im = np.asarray(obs['vision'][cam]['color'], float); mx = im.max(-1); mn = im.min(-1)
    return (mn > 100) & (mx - mn < 45)


def key_far_end(obs, cam, tcp, a, label, max_len=0.075):
    """Pixel of the hanging key's far end in B's own wrist camera: the white component that contains pixels of the key's
    expected line (tcp + a * 5..25 mm projected), its pixel farthest from the projected fingertip centre."""
    from pg_agent.camera_geometry import project
    from pg_agent.camera_geometry import nominal_cameras
    c = nominal_cameras({k: np.asarray(v, float) for k, v in obs['state'].items()})[cam]
    m = white_mask(obs, cam); H, W = m.shape
    probe = np.array([tcp + a * f for f in np.linspace(0.005, 0.025, 9)])
    uv, z = project(c, probe); uv = np.round(uv).astype(int)
    lab, n = label(m); ids = set()
    for u, v in uv:
        if 0 <= v < H and 0 <= u < W and lab[v, u] > 0: ids.add(int(lab[v, u]))
        else:
            win = lab[max(0, v - 4):v + 5, max(0, u - 4):u + 5]; ids.update(int(x) for x in np.unique(win) if x > 0)
    if not ids: return None
    sel = np.isin(lab, list(ids))
    ys, xs = np.nonzero(sel); d = np.hypot(xs - uv[0][0], ys - uv[0][1])
    far = d >= np.percentile(d, 99)
    return np.array([xs[far].mean(), ys[far].mean()]), int(sel.sum()), c


COIN_REST_TOP = 0.0305
COIN_STEREO_OFFSET = 0.0030
SAM_LEN_RANGE = (0.055, 0.065)
SAM_AREA_MAX = 600
_CFG = {}
GRIP_BAND = (0.040, 0.075)
KEY_REST_TOP = 0.0116


PINCH_SPAN = 0.0569


def key_chirality(sh):
    """key_f7a switch key_chir (default 0)."""
    sh = dict(sh); u = np.asarray(sh['u'], float); t0 = np.asarray(sh['t'], float); flip_u = bool(u[1] < 0)
    if flip_u:
        u = -u; sh['bow_tip'], sh['blade_tip'] = np.asarray(sh['blade_tip'], float), np.asarray(sh['bow_tip'], float)
        L = float(sh['length']); sh['bow_centre'] = sh['bow_tip'] + u * 0.18 * L
    t = np.array([u[1], -u[0]])
    sh['u'], sh['t'] = u, t
    return sh, dict(u_flipped=flip_u, t_flipped=bool(float(t @ t0) < 0), u=np.round(u, 3).tolist(), t=np.round(t, 3).tolist())


def key_class():
    from .insert_key import InsertKeyDirect, DOWN, Z
    from .common import hand, near
    from . import motion as M, scene as SC
    from pg_agent import robot as S
    import math

    class InsertKeyDirectRGB(InsertKeyDirect):
        """insert_key with model depth: the same moves as InsertKeyDirect; the perception steps that need mm accuracy use RGB
        and exact camera geometry instead of depth:
        - keyhole: RGB dark blob (rgb_geom.keyhole, installed into scene) in B's close look;
        - face height: the keyhole centre triangulated from B's close look and a second look 4 cm away (active stereo);
        - hanging key (lean, tip, drop): the key is lowered until its tip stops on the face beside the hole; the tip pixel's
          ray meets the (now known) face plane at the tip, which with the fingertip centre gives lean and drop."""

        def direct_take(self, obs):
            from .keygeom import KeyTracker, key_to_world3, TPL
            A, B = self.A, self.B; self.stage = 'handover'
            if getattr(self, 'tracker', None) is None: self.tracker = KeyTracker(A)
            r = self.tracker.update(obs)
            self.log(self.step_now, key_rgb=None if r is None else {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})
            if r is None or not r.get('key_in_hand', True):
                return InsertKeyDirect.direct_take(self, obs)
            droop = r['droop']
            if droop > float(self.cfg.get('key_repinch', 15.)) and not getattr(self, 'repinched', False) and self.step_now < 140:
                self.tracker = None; return self.repinch(obs)
            st = {k: np.asarray(v, float) for k, v in obs['state'].items()}
            bl = float(self.cfg.get('key_bl_droop', 0) or 0)
            if bl > 0 and B == 'left' and droop < bl:
                self.log(self.step_now, bl_droop=dict(measured=round(droop, 2), used=bl)); droop = bl
            T = key_to_world3(st, A, math.radians(droop), r['slide'], r['shift'])
            ring = T[:3, :3] @ np.array([TPL['ring_cx'], 0.5 * (TPL['ring_top'] + TPL['ring_bot']), TPL['ring_cz']]) + T[:3, 3]
            w = -T[:3, 2]; w = w / np.linalg.norm(w)
            nrm = Z - w * (w @ Z); nrm /= np.linalg.norm(nrm)
            tA = self.tcp(obs, A)
            along = float((tA - ring) @ w)
            if along < 0.0265: ring = ring - w * (0.0265 - along)
            bp = float(self.cfg.get('key_bpitch', 0) or 0)
            if bp > 0 and droop > bp:
                Tc = key_to_world3(st, A, math.radians(bp), r['slide'], r['shift'])
                w = -Tc[:3, 2]; w = w / np.linalg.norm(w); nrm = Z - w * (w @ Z); nrm /= np.linalg.norm(nrm)
                self.log(self.step_now, bpitch=dict(measured=round(droop, 2), used=bp))
            qB = near(self.pose(obs, B)[3:], w, nrm)
            self.log(self.step_now, droop=round(droop, 1), bow=ring, A_tcp=tA, fit='rgb')
            sh = self.key['shape']; tw = np.r_[sh['t'], 0.]
            tr = getattr(self, 'teeth_world', None)
            if tr is not None and abs(float(tw[:2] @ tr)) > 0.7 and float(tw[:2] @ tr) < 0:
                tw = -tw; self.log(self.step_now, teeth_flipped_by_rgb=True)
            sigma = 1. if np.dot(M.axes(hand(DOWN, tw))[1], tw) > 0 else -1.
            teeth = sigma * M.axes(self.qA_meet)[1]
            bB = np.cross(*M.axes(qB)[:2]); self.tau = 1. if np.dot(teeth, bB) > 0 else -1.
            if self.tau < 0 and self.cfg.get('key_tau_force'):
                qB = M.frame(w, -np.asarray(M.axes(qB)[1])); bB = np.cross(*M.axes(qB)[:2])
                self.tau = 1. if np.dot(teeth, bB) > 0 else -1.; self.log(self.step_now, tau_forced=self.tau)
            self.log(self.step_now, teeth=teeth, tau=self.tau)
            self.save_view(obs, 'take'); self.bow_goal = ring; self.take_droop = droop
            if self.cfg.get('key_retake'):
                return [self.go(B, ring, qB, step=0.006, tol=0.002, name='B in', patience=2),
                        M.Call(lambda o: (self.save_view(o, 'bin'), self.log(self.step_now, B_tcp=self.tcp(o, B), B_goal=self.bow_goal))[0], name='log'),
                        M.Call(lambda o, t_=tA, q_=qB: self.retake(o, t_, q_), name='retake')]
            return [self.go(B, ring, qB, step=0.006, tol=0.002, name='B in', patience=2),
                    M.Call(lambda o: (self.save_view(o, 'bin'), self.log(self.step_now, B_tcp=self.tcp(o, B), B_goal=self.bow_goal))[0], name='log'),
                    M.Call(self.bin_guard, name='B in guard'),
                    M.Grip(B, 0., steps=10), M.Hold(2),
                    M.Call(lambda o, t_=tA, q_=qB: self.after_b_close(o, t_, q_), name='check B grip')]

        def bin_guard(self, obs):
            """key_f20 `key_bin_guard` (mm, DEFAULT 0 = off): B did not reach the ring - do not close there."""
            thr = float(self.cfg.get('key_bin_guard', 0) or 0) * 1e-3
            if thr <= 0: return None
            A, B = self.A, self.B; t = self.tcp(obs, B); err = float(np.linalg.norm(t - np.asarray(self.bow_goal, float)))
            if err <= thr or getattr(self, 'repinched', False) or self.step_now >= 140:
                if err > thr: self.log(self.step_now, bin_guard='short but no repinch left', err_mm=round(err * 1e3, 1))
                return None
            self.log(self.step_now, bin_guard='B short of the ring -> repinch', err_mm=round(err * 1e3, 1))
            p = self.pose(obs, B); a = M.axes(p[3:])[0]
            self.script.ops.clear()
            self.tracker = None
            return [M.Move({B: M.wrist(t - 0.05 * a, p[3:])}, step=0.010, rot_step=4., tol=0.006, patience=2, phase='retreat', name='B back off',
                           chunk=self.chunk),
                    M.Call(self.repinch, name='repinch')]

        def ring_goal(self, obs, r):
            """B's grasp goal (ring centre, kept >= 26.5 mm from A's fingertips) and hand for a tracker result r (as direct_take)."""
            from .keygeom import key_to_world3, TPL
            A, B = self.A, self.B
            st = {k: np.asarray(v, float) for k, v in obs['state'].items()}
            T = key_to_world3(st, A, math.radians(r['droop']), r['slide'], r['shift'])
            ring = T[:3, :3] @ np.array([TPL['ring_cx'], 0.5 * (TPL['ring_top'] + TPL['ring_bot']), TPL['ring_cz']]) + T[:3, 3]
            w = -T[:3, 2]; w = w / np.linalg.norm(w)
            nrm = Z - w * (w @ Z); nrm /= np.linalg.norm(nrm)
            tA = self.tcp(obs, A); along = float((tA - ring) @ w)
            if along < 0.0265: ring = ring - w * (0.0265 - along)
            return ring, near(self.pose(obs, B)[3:], w, nrm)

        def retake(self, obs, tA, qB):
            """key_f7a `key_retake` (DEFAULT OFF): the key keeps creeping (drooping) in A's pads during B's ~10-step approach, so B arrives aimed at the droop measured at the take."""
            from .keygeom import KeyTracker
            A, B = self.A, self.B
            r = None
            try: r = KeyTracker(A).update(obs)
            except Exception as exc: self.log(self.step_now, retake_error=f'{type(exc).__name__}: {exc}'[:200])
            tail = [M.Grip(B, 0., steps=10), M.Hold(2), M.Call(lambda o, t_=tA, q_=qB: self.after_b_close(o, t_, q_), name='check B grip')]
            if r is None or not r.get('key_in_hand', True) or r['score'] < -3.0:
                self.log(self.step_now, retake=None if r is None else dict(droop=round(r['droop'], 1), score=round(r['score'], 2), used=False))
                return tail
            dd = float(r['droop']) - float(getattr(self, 'take_droop', r['droop']))
            ring, q1 = self.ring_goal(obs, r)
            mv = float(np.linalg.norm(ring - self.tcp(obs, B)))
            self.log(self.step_now, retake=dict(droop=round(r['droop'], 1), score=round(r['score'], 2), d_droop=round(dd, 1),
                                                move_mm=round(mv * 1000, 1), used=bool(2. < dd < 20. and mv < 0.012)))
            if not (2. < dd < 20. and mv < 0.012): return tail
            self.bow_goal = ring
            return [self.go(B, ring, q1, step=0.003, tol=0.0015, name='B re-aim', patience=2), *tail[:2],
                    M.Call(lambda o, t_=tA, q_=q1: self.after_b_close(o, t_, q_), name='check B grip')]

        def after_b_close(self, obs, tA, qB):
            """Did B actually get the key?"""
            A, B = self.A, self.B; op = float(self.opening(obs, B))
            lo, hi = GRIP_BAND
            self.log(self.step_now, B_opening=op, grip_ok=bool(lo <= op <= hi))
            tail = [M.Grip(A, 1., steps=6, phase='release'), M.Hold(1),
                    self.go(A, tA + [0, 0, 0.06], self.pose(obs, A)[3:], step=0.012, name='A up', patience=2),
                    M.Call(self.to_hole, name='to keyhole')]
            if not self.cfg.get('key_grip_guard'):
                return tail
            if (lo <= op <= hi) or getattr(self, 'b_retried', False):
                if not (lo <= op <= hi): self.log(self.step_now, b_grip_bad=round(op, 3), retry='already used')
                return tail
            self.b_retried = True
            self.log(self.step_now, b_grip_bad=round(op, 3), retry='B re-approach')
            back = np.asarray(self.bow_goal, float) - 0.03 * np.asarray(getattr(self, 'b_approach', np.array([0., 0., -1.])), float)
            return [M.Grip(B, 1., steps=6, phase='release'), M.Hold(1),
                    M.Move({B: M.wrist(back, qB)}, step=0.008, rot_step=4., tol=0.003, patience=2, phase='retreat',
                           name='B back off', chunk=self.chunk),
                    self.go(B, self.bow_goal, qB, step=0.004, tol=0.0015, name='B in again', patience=3),
                    M.Grip(B, 0., steps=10), M.Hold(2),
                    M.Call(lambda o, t_=tA, q_=qB: self.after_b_close(o, t_, q_), name='check B grip again')]


        def plan(self, obs, step):
            global KEYWAY_V2
            KEYWAY_V2 = str(self.cfg.get('key_keyway_v2', 0)) not in ('0', 'False')
            SC_ = SC; orig_slot, orig_key = SC_.find_slot, SC_.find_key
            slot = orig_slot(obs)
            key = orig_key(obs, exclude_xy=None if slot is None else np.asarray(slot['centroid'][:2]))
            from .sam3ex import sam3_ex as X
            rgb = np.asarray(obs['vision']['cam_head']['color'])
            if slot is None:
                r = X.find_slot(rgb)
                if r is not None:
                    P = SC_.cloud(obs, 'cam_head'); z = float(np.median(P[r['mask']][:, 2]))
                    xy = SC_.ray_plane(obs, 'cam_head', r['mask'], z)[:, :2]
                    slot = dict(centroid=np.r_[np.median(xy, 0), z], top=z, n=int(r['mask'].sum()), source='sam3-exemplar')
            if key is None:
                sam_min = float(self.cfg.get('key_sam_min', 0.25))
                r = X.find_table_key(rgb, min_score=sam_min)
                if r is not None:
                    zt = SC_.TABLE_Z + 0.008
                    xy = SC_.ray_plane(obs, 'cam_head', r['mask'], zt)[:, :2]
                    pts = np.c_[xy, np.full(len(xy), zt)]
                    shape = SC_.key_shape(pts)
                    lo, hi = SAM_LEN_RANGE; area = int(r['mask'].sum())
                    if float(r['score']) < 0.25 and not (lo <= float(shape['length']) <= hi):
                        self.log(step, sam_key_rejected='length', score=round(float(r['score']), 3),
                                 length=round(float(shape['length']), 4), area=area)
                        r = None
                    elif float(r['score']) < 0.25 and area > SAM_AREA_MAX:
                        self.log(step, sam_key_rejected='area', score=round(float(r['score']), 3),
                                 length=round(float(shape['length']), 4), area=area)
                        r = None
                if r is not None:
                    key = dict(centroid=np.r_[np.median(xy, 0), zt], points=pts, n=len(pts), shape=shape, source='sam3-text')
                    if float(r['score']) < 0.25:
                        self.log(step, sam_key_lowscore=round(float(r['score']), 3), length=round(float(shape['length']), 4),
                                 area=int(r['mask'].sum()))
            slot = self.slot_const(slot, step)
            if key is None and self.cfg.get('key_rgbfind'):
                from .keyfind import rgb_key
                k3 = rgb_key(obs, None if slot is None else np.asarray(slot['centroid'][:2]))
                self.log(step, key_rgbfind=None if k3 is None else dict(n=int(k3['n']), length=round(float(k3['shape']['length']), 4),
                                                                         centroid=np.round(k3['centroid'], 4).tolist()))
                if k3 is not None: k3.pop('mask', None); key = k3
            if key is None and slot is not None:
                key = self.api_find_key(obs, slot, step) or key
            if key is not None:
                key = dict(key); key['shape'] = dict(key['shape']); key['shape']['top'] = self.key_top(obs, key, X)
                if self.cfg.get('key_chir'):
                    key['shape'], fix = key_chirality(key['shape'])
                    self.log(step, key_chir=fix)
                pt = float(self.cfg.get('key_pinch_tip', 0) or 0)
                if pt > 0 and key.get('source') != 'rgb-metal':
                    from .keyfind import rgb_key
                    k3 = rgb_key(obs, None if slot is None else np.asarray(slot['centroid'][:2])); sh = key['shape']; u_ = np.asarray(sh['u'], float)
                    sh3 = None if k3 is None else (key_chirality(k3['shape'])[0] if self.cfg.get('key_chir') else k3['shape'])
                    same = bool(sh3 is not None and float(np.linalg.norm(np.asarray(k3['centroid'][:2]) - np.asarray(key['centroid'][:2]))) < 0.010
                                and float(np.dot(np.asarray(sh3['u'], float), u_)) > 0.985)
                    if same:
                        short = PINCH_SPAN - float((np.asarray(sh3['blade_tip'], float) - np.asarray(sh['bow_tip'], float)) @ u_)
                        use = bool(short > pt * 1e-3)
                        if use:
                            sh['bow_tip'] = np.asarray(sh['bow_tip'], float) - u_ * short
                            sh['bow_centre'] = np.asarray(sh['bow_centre'], float) - u_ * short
                        self.log(step, pinch_tip=dict(short_mm=round(short * 1e3, 1), used=use))
                    else:
                        self.log(step, pinch_tip=None)
            self.log(step, coarse_fallback=dict(slot=None if slot is None else slot.get('source', 'depth'), key=None if key is None else key.get('source', 'depth')))
            SC_.find_slot = lambda o: slot
            SC_.find_key = lambda o, exclude_xy=None: key
            try: return InsertKeyDirect.plan(self, obs, step)
            finally: SC_.find_slot, SC_.find_key = orig_slot, orig_key

        def key_top(self, obs, key, X):
            top_c = SC.TABLE_Z + KEY_REST_TOP; med = None
            try:
                r = X.find_table_key(np.asarray(obs['vision']['cam_head']['color']))
                if r is not None:
                    P = SC.cloud(obs, 'cam_head'); z = P[..., 2][r['mask']]
                    if len(z) >= 20: med = float(np.median(z))
            except Exception as exc:
                self.log(self.step_now, key_top_mask_error=str(exc))
            if med is None: use = top_c
            elif self.cfg.get('key_top_const'):
                use = top_c
                if abs(med - top_c) > 0.005: self.log(self.step_now, key_top_forced_mm=round(1000 * (med - top_c), 1))
            elif self.cfg.get('key_top_oneside'): use = med if med - top_c > 0.005 else top_c
            else: use = top_c if abs(med - top_c) <= 0.005 else med
            self.log(self.step_now, key_top_const=round(top_c, 4), key_top_mask_median=None if med is None else round(med, 4),
                     key_top_depth=round(float(key['shape']['top']), 4), key_top_used=round(use, 4))
            return use

        def repinch(self, obs):
            A, B = self.A, self.B; self.repinched = True; self.stage = 'repinch'; self.tracker = None
            tA = self.tcp(obs, A); qA = self.pose(obs, A)[3:]
            down = np.r_[tA[:2], self.z_pick]; c = self.chunk
            self.log(self.step_now, repinch_put_down=down)
            if self.cfg.get('key_rpfast'):
                self.log(self.step_now, rpfast=True)
                return [M.Move({A: M.wrist(down + [0, 0, 0.004], qA)}, step=0.010, rot_step=6., tol=0.003, patience=2, phase='place', name='A put down', chunk=c),
                        M.Move({A: M.wrist(down, qA)}, step=0.003, rot_step=6., tol=0.002, patience=2, phase='place', name='A put down slow', chunk=c),
                        M.Grip(A, 1., steps=6, phase='release'),
                        M.Call(self.relocate_key, name='re-pinch at the put-down position')]
            return [M.Move({A: M.wrist(down + [0, 0, 0.004], qA)}, step=0.010, rot_step=6., tol=0.003, patience=2, phase='place', name='A put down', chunk=c),
                    M.Move({A: M.wrist(down, qA)}, step=0.003, rot_step=6., tol=0.002, patience=2, phase='place', name='A put down slow', chunk=c),
                    M.Grip(A, 1., steps=6, phase='release'),
                    M.Move({A: M.wrist(down + [0, 0, 0.04], qA)}, step=0.010, rot_step=6., tol=0.004, patience=2, phase='retreat', name='A clear', chunk=c),
                    M.Hold(1), M.Call(self.relocate_key, name='relocate key')]

        def relocate_key(self, obs):
            from .sam3ex import sam3_ex as X
            A, B = self.A, self.B; c = self.chunk; sh0 = self.key['shape']
            sh = None; src = None
            for cam in (() if self.cfg.get('key_rpfast') else ('cam_head', f'cam_{A}_wrist')):
                r = X.find_table_key(np.asarray(obs['vision'][cam]['color']))
                if r is None: continue
                zt = SC.TABLE_Z + 0.008; xy = SC.ray_plane(obs, cam, r['mask'], zt)[:, :2]
                if len(xy) >= 20 and np.linalg.norm(np.median(xy, 0) - self.tcp(obs, A)[:2]) < 0.10:
                    sh = SC.key_shape(np.c_[xy, np.full(len(xy), zt)]); src = cam; break
            if sh is None and str(self.cfg.get('api_relocate', 0)) not in ('0', 'False', ''):
                try:
                    import os
                    from pg_api import configure
                    from .api_insert import ask_key_box
                    cam_a = f'cam_{A}_wrist'
                    rgb_a = np.asarray(obs['vision'][cam_a]['color'])
                    d_ = os.environ.get('PG_AGENT_RUN_DIR') or '/tmp'
                    configure(d_, f'insertx_key_ep{self.ep_i:02d}')
                    box = ask_key_box(rgb_a, f'{d_}/api/relocate_ep{self.ep_i:02d}_{self.step_now:03d}.png')
                except Exception as exc:
                    box = None
                    self.log(self.step_now, api_relocate_error=f'{type(exc).__name__}: {exc}'[:200])
                if box is not None:
                    try:
                        m_ = None
                        for v_ in X.query(rgb_a, boxes=[box]).values():
                            for d2 in v_:
                                m_ = d2['mask']; break
                            if m_ is not None: break
                        if m_ is not None and m_.sum() >= 20:
                            zt = SC.TABLE_Z + 0.008
                            xy = SC.ray_plane(obs, cam_a, m_, zt)[:, :2]
                            if len(xy) >= 20:
                                sh = SC.key_shape(np.c_[xy, np.full(len(xy), zt)]); src = f'api:{cam_a}'
                                self.log(self.step_now, api_relocate='found', box=[round(b, 1) for b in box],
                                         px=int(m_.sum()), xy=[round(float(x), 4) for x in np.median(xy, 0)])
                    except Exception as exc:
                        self.log(self.step_now, api_relocate_error=f'{type(exc).__name__}: {exc}'[:200])
                if sh is None:
                    self.log(self.step_now, api_relocate='no usable box')
            if sh is None:
                self.log(self.step_now, relocate='key not found - put-down position')
                tA = self.tcp(obs, A); u = self.u0; new = np.r_[tA[:2] - u[:2] * 0.004, self.z_pick]
                lift = np.r_[new[:2], self.tA_lift[2]]; self.tA_lift = lift; self.bow_pred = self.bow_pred - u * 0.004
                pre = self.bow_pred - 0.03 * u; qA = self.pose(obs, A)[3:]
                return [M.Move({A: M.wrist(new + [0, 0, 0.012], qA)}, step=0.006, rot_step=6., tol=0.003, patience=2, phase='approach', name='A re-aim', chunk=c),
                        M.Move({A: M.wrist(new, qA)}, step=0.004, rot_step=6., tol=0.002, patience=2, phase='approach', name='A re-descend', chunk=c),
                        M.Grip(A, 0., steps=10), M.Hold(2),
                        M.Move({A: M.wrist(lift, qA), B: M.wrist(pre, self.pose(obs, B)[3:])}, step=0.010, rot_step=6., tol=0.004, patience=2,
                               phase='lift', name='A lift again', chunk=c),
                        M.Call(self.direct_take, name='take')]
            self.log(self.step_now, relocate_src=src)
            if self.cfg.get('key_chir'):
                sh, fix = key_chirality(sh); self.log(self.step_now, key_chir_relocate=fix)
            u = np.r_[sh['u'], 0.]; t = np.r_[sh['t'], 0.]
            dp = float(self.cfg.get('key_pinch', 0.033)) - 0.004
            pinch = np.asarray(sh['bow_tip']) + sh['u'] * dp
            qA = hand(DOWN, t); self.qA_meet = qA; self.u0 = u
            tcp = np.r_[pinch, self.z_pick]
            lift = np.r_[pinch, self.tA_lift[2]]; self.tA_lift = lift
            kthick = float(np.clip(self.key['shape']['top'] - SC.TABLE_Z, 0.006, 0.012))
            self.bow_pred = np.r_[np.asarray(sh['bow_tip']) + sh['u'] * (dp - 0.0265), lift[2] - 0.001 - 0.5 * kthick]
            pre = self.bow_pred - 0.03 * u
            self.log(self.step_now, relocated=pinch, key_u=sh['u'], relocate_via=src)
            return [M.Move({A: M.wrist(tcp + [0, 0, 0.012], qA)}, step=0.010, rot_step=6., tol=0.003, patience=2, phase='approach', name='A re-aim', chunk=c),
                    M.Move({A: M.wrist(tcp, qA)}, step=0.004, rot_step=6., tol=0.002, patience=2, phase='approach', name='A re-descend', chunk=c),
                    M.Grip(A, 0., steps=10), M.Hold(2),
                    M.Move({A: M.wrist(lift, qA), B: M.wrist(pre, self.pose(obs, B)[3:])}, step=0.010, rot_step=6., tol=0.004, patience=2,
                           phase='lift', name='A lift again', chunk=c),
                    M.Call(self.direct_take, name='take')]

        def refine_hole(self, obs):
            InsertKeyDirect.refine_hole(self, obs)
            if str(self.cfg.get('key_teeth_rgb', 0)) not in ('0', 'False'):
                sh = self.key['shape']
                try: sg, info = teeth_side(obs, f'cam_{self.A}_wrist', sh['u'], sh['t'], self.key['centroid'][:2], float(sh['top']))
                except Exception as exc: sg, info = None, dict(error=f'{type(exc).__name__}: {exc}')
                self.teeth_world = None if sg is None else sg * np.asarray(sh['t'], float)[:2]
                self.log(self.step_now, teeth_rgb=sg, teeth_info=info)
            B = self.B; p = self.pose(obs, B); t = S.tcp_position(p); q = p[3:]
            self.look1 = (obs, t)
            a = M.axes(q)[0]; side_ = np.cross(np.array([0., 0., 1.]), a); side_ = side_ / max(np.linalg.norm(side_), 1e-9)
            if np.linalg.norm(side_) < 0.5: side_ = np.array([1., 0., 0.])
            t2 = t + 0.04 * side_ * (1. if t[0] < 0 else -1.)
            return [M.Move({B: M.wrist(t2, q)}, step=0.012, rot_step=6., tol=0.003, ang=2., patience=2, phase='observe', name='look 2', chunk=2),
                    M.Hold(1), M.Call(self.face_stereo, name='face stereo')]

        def face_stereo(self, obs):
            B = self.B; cam = f'cam_{B}_wrist'; z0 = float(self.slot['top'])
            o1 = self.look1[0]
            k1 = SC.keyhole(o1, cam, self.kh['centre'], z0, radius=0.015)
            k2 = SC.keyhole(obs, cam, self.kh['centre'], z0, radius=0.015)
            if k1 is None or k2 is None:
                self.log(self.step_now, face_stereo='keyhole not seen', k1=k1 is not None, k2=k2 is not None); return None
            c1 = SC.cams(o1)[cam]; c2 = SC.cams(obs)[cam]
            pt, gap = triangulate_points(c1, np.r_[k1['centre'], z0], c2, np.r_[k2['centre'], z0])
            ok = pt is not None and gap < 0.003 and abs(pt[2] - z0) < float(self.cfg.get('key_face_tol', 0.02))
            self.log(self.step_now, face_z=None if pt is None else round(float(pt[2]), 4), z_model=round(z0, 4), gap=round(gap, 4), used=bool(ok))
            if ok:
                self.slot['top'] = float(pt[2])
                k = SC.keyhole(obs, cam, pt[:2], float(pt[2]), radius=0.015)
                if k is not None and np.linalg.norm(k['centre'] - pt[:2]) < 0.004:
                    if str(self.cfg.get('key_k_close', 0)) not in ('0', 'False', '') and getattr(self, 'k_close_ok', False):
                        kc = np.asarray(self.kh['k'], float); kc = kc if float(kc @ np.asarray(k['k'], float)) >= 0 else -kc
                        k = dict(k); k['k'] = kc
                    self.kh = k
                self.log(self.step_now, hole_stereo=self.kh['centre'], k_stereo=self.kh['k'])
            return None

        def key_in_b(self, obs):
            from .keygeom import KeyTracker, key_pose, TPL
            if getattr(self, '_kib_step', None) == self.step_now: return self._kib
            if getattr(self, 'trB', None) is None: self.trB = KeyTracker(self.B, grasp='B')
            r = self.trB.update(obs); out = None
            if r is not None:
                T = key_pose(obs['state'], self.B, r, grasp='B')
                tip = T[:3, :3] @ np.array([0., 0., TPL['tip_z']]) + T[:3, 3]
                p = self.pose(obs, self.B); t = S.tcp_position(p); a, c, b = M.axes(p[3:])
                if self.B == 'right' and self.cfg.get('key_tipcal'):
                    da = 0.00116; db = -0.0018 if int(r.get('n_looks', 1)) >= 2 else -0.00151
                    tip = tip - a * da - b * db
                    self.log(self.step_now, key_tipcal=[round(da * 1000, 2), round(db * 1000, 2)])
                out = dict(tip=tip, tip_b=float((tip - t) @ b), tip_a=float((tip - t) @ a), tilt=-float(r['lean']), n=int(r.get('n_looks', 1)),
                           bands=int(r.get('n_looks', 1)), lean_rgb=float(r['lean']))
                self.log(self.step_now, key_b_rgb=dict(lean=round(r['lean'], 2), slide=round(r['slide'], 4), shift=round(r['shift'], 4),
                                                       n_looks=r.get('n_looks'), s=round(r.get('seconds', 0.), 2), held=r.get('key_in_hand'),
                                                       ambiguous=r.get('ambiguous'), alt=r.get('alt_lean'), at_bound=r.get('at_bound')))
                out['ambiguous'] = bool(r.get('ambiguous')); out['held'] = r.get('key_in_hand', True)
                if r.get('key_in_hand') is False: out = None
            self._kib_step = self.step_now; self._kib = out
            return out

        def direct_align(self, obs):
            """The tracker needs two looks with the hand turned >= 5 deg between them: if the first look would not trigger an
            untilt (|lean| < 2 deg), turn the hand 8 deg about its closing axis anyway and look again."""
            k = self.key_in_b(obs)
            if k is None and self.cfg.get('key_relook') and not getattr(self, 'relooked', False) \
                    and GRIP_BAND[0] <= self.opening(obs, self.B) <= GRIP_BAND[1]:
                self.relooked = True; p = self.pose(obs, self.B); q = p[3:]; t = S.tcp_position(p); c = M.axes(q)[1]
                q1 = S.quat_multiply(S.axis_angle_quaternion(c, math.radians(8.)), q); self.log(self.step_now, relook=8.)
                return [M.Move({self.B: M.wrist(t, q1)}, step=0.004, rot_step=3., tol=0.002, ang=1., patience=2, phase='approach',
                               name='relook turn', chunk=self.chunk), M.Hold(2), M.Call(self.direct_align, name='align')]
            if k is not None and k.get('ambiguous') and k['n'] >= 2 and not getattr(self, 'ambig_turn', False):
                self.ambig_turn = True; p = self.pose(obs, self.B); q = p[3:]; t = S.tcp_position(p); c = M.axes(q)[1]
                q1 = S.quat_multiply(S.axis_angle_quaternion(c, math.radians(15.)), q); self.log(self.step_now, ambig_turn=15.)
                return [M.Move({self.B: M.wrist(t, q1)}, step=0.004, rot_step=3., tol=0.002, ang=1., patience=2, phase='approach',
                               name='look turn 2', chunk=self.chunk), M.Hold(2), M.Call(self.direct_align, name='align')]
            if k is not None and k['n'] < 2 and not getattr(self, 'forced_turn', False):
                p = self.pose(obs, self.B); q = p[3:]; t = S.tcp_position(p); c = M.axes(q)[1]
                a_, c_, b_ = M.axes(q); w = a_ + math.tan(math.radians(k['tilt'])) * b_; w /= np.linalg.norm(w)
                dn = DOWN - c * (DOWN @ c); dn /= np.linalg.norm(dn); wp = w - c * (w @ c); wp /= np.linalg.norm(wp)
                lean = math.degrees(math.atan2(np.cross(wp, dn) @ c, wp @ dn))
                if abs(lean) <= 2.0:
                    self.forced_turn = True; sg = 1. if lean >= 0 else -1.
                    q1 = S.quat_multiply(S.axis_angle_quaternion(c, math.radians(8. * sg)), q)
                    self.log(self.step_now, forced_turn=8. * sg)
                    return [M.Move({self.B: M.wrist(t, q1)}, step=0.004, rot_step=3., tol=0.002, ang=1., patience=2, phase='approach',
                                   name='look turn', chunk=self.chunk), M.Hold(2), M.Call(self.direct_align, name='align')]
            return InsertKeyDirect.direct_align(self, obs)

    return InsertKeyDirectRGB


def charger_mask(obs, cam):
    """The charger body (cyan-tinted white: B - R ~ +24, G - R ~ +24) against the neutral white strip and the red wood."""
    im = np.asarray(obs['vision'][cam]['color'], int); R, G, Bc = im[..., 0], im[..., 1], im[..., 2]
    return (Bc - R > 10) & (G - R > 10) & (np.minimum(G, Bc) > 70)


def port_pixel(obs, cam, label):
    """The USB-C port on the charger's back face (fixed to the charger): a dark slot (about 3:1, 40-600 px) enclosed by the
    charger body and clear of the body's outline (the dark seam along the bottom edge is not the port). Its pixel in the
    holding hand's own wrist camera only moves if the charger slides in the pads."""
    im = np.asarray(obs['vision'][cam]['color'], float); L = im.mean(-1)
    body = charger_mask(obs, cam)
    if body.sum() < 3000: return None
    lab, n = label(body); sizes = [(lab == i).sum() for i in range(1, n + 1)]; body = lab == (int(np.argmax(sizes)) + 1)
    if body.sum() < 3000: return None
    filled = _fill(body, label)
    inner = filled.copy()
    for _ in range(4): inner = inner & np.roll(inner, 1, 0) & np.roll(inner, -1, 0) & np.roll(inner, 1, 1) & np.roll(inner, -1, 1)
    dark = filled & ~body & (L < 90)
    lab2, n2 = label(dark); best = None
    for i in range(1, n2 + 1):
        sel = lab2 == i; k = int(sel.sum())
        if not 40 <= k <= 600 or not (sel & inner).sum() >= 0.8 * k: continue
        ys, xs = np.nonzero(sel); h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        el = max(h, w) / float(min(h, w))
        if not 1.8 <= el <= 8. or k / float(h * w) < 0.4: continue
        if best is None or k > best[2]: best = (el, np.array([xs.mean(), ys.mean()]), k)
    return None if best is None else (best[1], best[2])


def charger_anchor(obs, cam, label, kind=None):
    if kind in (None, 'port'):
        pp = port_pixel(obs, cam, label)
        if pp is not None: return 'port', pp[0], pp[1]
        if kind == 'port': return None
    body = charger_mask(obs, cam)
    lab, n = label(body)
    if n == 0: return None
    sizes = [(lab == i).sum() for i in range(1, n + 1)]; body = lab == (int(np.argmax(sizes)) + 1)
    if body.sum() < 3000: return None
    ys, xs = np.nonzero(body); top = ys < np.median(ys)
    return 'body', np.array([xs[top].mean(), ys[top].mean()]), int(body.sum())


def _fill(m, label):
    out = m.copy(); lab, n = label(~m); H, W = m.shape
    for i in range(1, n + 1):
        c = lab == i
        if not (c[0].any() or c[-1].any() or c[:, 0].any() or c[:, -1].any()): out |= c
    return out


STRIP_TOP_ABOVE_TABLE = 0.0198
CHARGER_TOP_ABOVE_TABLE = 0.0276
CONST_GUARD = 0.005
CONST_GUARD_CHARGER = 0.008


def _const_top(measured, above, plausible=(0.005, 0.035), guard=None):
    """The observed constant, unless the measurement is plausible for the object lying on the table (plausible range above the table) AND more than CONST_GUARD from the constant (then the premise looks wrong: keep the measurement)."""
    SC = _ORIG['module']; c = SC.TABLE_Z + above
    if measured is None: return c
    m = float(measured); ok = plausible[0] < m - SC.TABLE_Z < plausible[1]
    return m if ok and abs(m - c) >= (CONST_GUARD if guard is None else guard) else c


def strip_rgb(obs, near_xy=None, near_tol=0.08):
    SC = _ORIG['module']; z = SC.TABLE_Z + STRIP_TOP_ABOVE_TABLE
    im = np.asarray(obs['vision']['cam_head']['color'], int); mn = im.min(-1); sp = im.max(-1) - mn
    m = (mn > 200) & (sp < 14)
    P = SC.cloud(obs, 'cam_head'); m &= ~SC.robot_mask(obs, P)
    lab, n = SC.label(m); best = None
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < 150: continue
        xy = SC.ray_plane(obs, 'cam_head', sel, z)[:, :2]
        if not (-0.6 < np.median(xy[:, 0]) < 0.6 and -0.34 < np.median(xy[:, 1]) < 0.25): continue
        c = xy.mean(0); a = SC.min_area_axis(xy - c); b = np.array([-a[1], a[0]])
        L = float(np.ptp((xy - c) @ a)); W = float(np.ptp((xy - c) @ b))
        if W > L: a, b, L, W = b, a, W, L
        if not (0.10 < L < 0.20 and 0.02 < W < 0.07 and L > 2 * W): continue
        if near_xy is not None and np.linalg.norm(xy.mean(0) - np.asarray(near_xy, float)[:2]) > near_tol: continue
        if best is None or sel.sum() > best[0]: best = (int(sel.sum()), xy, a, sel)
    if best is None: return None
    k, xy, a, sel = best; bn = np.array([-a[1], a[0]])
    s = (xy - xy.mean(0)) @ a; t = (xy - xy.mean(0)) @ bn
    ctr = xy.mean(0) + a * 0.5 * (np.percentile(s, 1) + np.percentile(s, 99)) + bn * 0.5 * (np.percentile(t, 1) + np.percentile(t, 99))
    yaw = float((np.degrees(np.arctan2(a[1], a[0])) + 90.) % 180. - 90.)
    hl = [0.5 * float(np.percentile(s, 99) - np.percentile(s, 1)), 0.5 * float(np.percentile(t, 99) - np.percentile(t, 1))]
    return dict(camera='cam_head', mask=sel, points=np.c_[xy, np.full(len(xy), z)], centroid=np.r_[ctr, z], top=z, bottom=SC.TABLE_Z,
                extent=np.r_[2 * hl[0], 2 * hl[1], z - SC.TABLE_Z], n=k, footprint_center=ctr.tolist(), yaw_deg=yaw, half_lengths=hl, source='rgb')


def strip_any_cam(obs, max_top=0.035, cams=('cam_head', 'cam_left_wrist', 'cam_right_wrist')):
    """The strip's low blob from whichever camera sees MOST of it, not the head alone."""
    SCm = _ORIG['module']; best = None
    for cam in cams:
        if cam not in obs.get('vision', {}): continue
        try: bl = [b for b in SCm.blobs(obs, cam=cam, zmax=0.06)
                   if b['half_lengths'] and b['top'] - SCm.TABLE_Z < max_top and 2 * b['half_lengths'][0] > 0.10]
        except Exception: continue
        for b in bl:
            if best is None or b['half_lengths'][0] > best['half_lengths'][0]: best = b
    return best


def find_strip_model(obs, max_top=0.035):
    """Depth blob finder (model depth), else the multi-camera blob, else the RGB strip; top = the observed constant (guarded)."""
    st = _ORIG['find_strip'](obs, max_top=max_top)
    if st is None and str(_CFG.get('strip_any_cam', 0)) not in ('0', 'False'):
        st = strip_any_cam(obs, max_top=max_top)
    if st is None:
        SCm = _ORIG['module']; hint = None
        if str(_CFG.get('strip_agree', 0)) not in ('0', 'False'):
            try:
                short = [b for b in SCm.blobs(obs, cam='cam_head', zmax=0.06)
                         if b['half_lengths'] and b['top'] - SCm.TABLE_Z < max_top and 2 * b['half_lengths'][0] > 0.06]
                if short: hint = np.asarray(max(short, key=lambda b: b['half_lengths'][0])['centroid'], float)[:2]
            except Exception: hint = None
        st = strip_rgb(obs, near_xy=hint)
    if st is not None and st.get('source') != 'rgb':
        st = dict(st); st['top'] = _const_top(st['top'], STRIP_TOP_ABOVE_TABLE); st['centroid'] = np.r_[np.asarray(st['centroid'])[:2], st['top']]
    return st


def charger_rgb(obs, exclude_xy=None):
    SC = _ORIG['module']; z = SC.TABLE_Z + CHARGER_TOP_ABOVE_TABLE
    m = charger_mask(obs, 'cam_head'); P = SC.cloud(obs, 'cam_head'); m &= ~SC.robot_mask(obs, P)
    lab, n = SC.label(m); best = None
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < 60: continue
        xy = SC.ray_plane(obs, 'cam_head', sel, z)[:, :2]; c = np.median(xy, 0)
        if exclude_xy is not None and np.linalg.norm(c - np.asarray(exclude_xy)[:2]) < 0.09: continue
        a = SC.min_area_axis(xy - c); b = np.array([-a[1], a[0]]); La = float(np.ptp((xy - c) @ a)); Lb = float(np.ptp((xy - c) @ b))
        if not (0.03 < max(La, Lb) < 0.075 and min(La, Lb) > 0.02): continue
        if best is None or sel.sum() > best[0]: best = (int(sel.sum()), xy, c, a, b, La, Lb)
    if best is None: return None
    k, xy, c, a, b, La, Lb = best
    if Lb > La: a, b, La, Lb = b, a, Lb, La
    sa = (xy - c) @ a; sb = (xy - c) @ b
    ctr = c + a * 0.5 * (np.percentile(sa, 1) + np.percentile(sa, 99)) + b * 0.5 * (np.percentile(sb, 1) + np.percentile(sb, 99))
    return dict(centre=ctr, p=a, x=np.array([-a[1], a[0]]), length=La, width=Lb, top=z, n_prong=0, blob=None, source='rgb')


def find_charger_model(obs, exclude_xy=None):
    SC = _ORIG['module']; ch = _ORIG['find_charger'](obs, exclude_xy=exclude_xy)
    if ch is None: return charger_rgb(obs, exclude_xy=exclude_xy)
    ch = dict(ch); ch['top'] = _const_top(ch['top'], CHARGER_TOP_ABOVE_TABLE, plausible=(0.02, 0.04), guard=CONST_GUARD_CHARGER); return ch


def strip_holes_model(obs, strip, *a, **k):
    h = _ORIG['strip_holes'](obs, strip, *a, **k)
    if h is not None: h = dict(h); h['top_measured'] = h['top']; h['top'] = _const_top(h['top'], STRIP_TOP_ABOVE_TABLE)
    return h


class _scene_patch:
    """Within PlugChargerRGB.plan only: scene finders -> the model-depth versions above (st0/ch0/holes0 pinned when given)."""
    def __init__(self, st=None, ch=None, holes=None): self.st, self.ch, self.holes = st, ch, holes

    def __enter__(self):
        SC = _ORIG['module']; self.saved = (SC.find_strip, SC.find_charger, SC.strip_holes)
        SC.find_strip = (lambda o, max_top=0.035: self.st) if self.st is not None else find_strip_model
        SC.find_charger = (lambda o, exclude_xy=None: self.ch) if self.ch is not None else find_charger_model
        SC.strip_holes = (lambda o, strip, *a, **k: self.holes) if self.holes is not None else strip_holes_model

    def __exit__(self, *e):
        SC = _ORIG['module']; SC.find_strip, SC.find_charger, SC.strip_holes = self.saved


def charger_class():
    from .plug_charger import PlugCharger
    from . import motion as M
    from pg_agent import robot as S
    from pg_agent.rigid import rotation
    from pg_agent.camera_geometry import project

    from .common import DOWN, side, hand

    class PlugChargerRGB(PlugCharger):
        BACK_TOL = 0.008


        def plan(self, obs, step):
            """First a look at the charger from above with the arm on its side (camera ~8 cm over it): with model depth the charger's long and short sides came out swapped (prong axis 90 deg off, rgxpc2o/3o), so the pick gripped it across its length."""
            SC_ = _ORIG['module']; self.stage = 'look'
            _CFG.clear(); _CFG.update(self.cfg or {})
            st = find_strip_model(obs)
            ch = find_charger_model(obs, exclude_xy=None if st is None else np.asarray(st['centroid'][:2]))
            self.st0 = st
            self.holes0 = None if st is None else strip_holes_model(obs, st)
            self.log(step, strip_src=None if st is None else st.get('source', 'depth'), charger_src=None if ch is None else ch.get('source', 'depth'))
            if ch is None or self.cfg.get('ch_rgb_look', 1) in (0, '0'):
                with _scene_patch(st=st, ch=ch, holes=self.holes0): return PlugCharger.plan(self, obs, step)
            arm = side(ch['centre'][0]); self.look_arm = arm; self.ch0 = ch; self.st_excl = None if st is None else np.asarray(st['centroid'][:2])
            q = hand(DOWN, np.r_[ch['x'], 0.]); tcp = np.r_[ch['centre'], ch['top'] + 0.07]
            self.log(step, ch_depth=ch['centre'], p_depth=ch['p'], look_arm=arm)
            self.script.push(M.Move({arm: M.wrist(tcp, q)}, step=0.012, rot_step=6., tol=0.004, ang=3., patience=2, phase='observe',
                                    name='charger look', chunk=2), M.Hold(1), M.Call(self.after_look, name='charger rgb'))

        def after_look(self, obs):
            SC_ = _ORIG['module']; ch0 = self.ch0; self.save_view(obs, 'chlook')
            r = charger_top_rgb(obs, f'cam_{self.look_arm}_wrist', float(ch0['top']) + 0.0015, ch0['centre'], SC_.label)
            self.log(self.step_now, ch_rgb=None if r is None else r['centre'], p_rgb=None if r is None else r['p'],
                     len_rgb=None if r is None else round(r['length'], 4), w_rgb=None if r is None else round(r['width'], 4),
                     blades=None if r is None else r['counts'])
            if r is not None and r['width'] < CHARGER_MIN_WIDTH:
                self.log(self.step_now, ch_rgb_rejected='width', w_rgb=round(r['width'], 4)); r = None
            if r is not None and np.linalg.norm(r['centre'] - ch0['centre'][:2]) < 0.03:
                ch = dict(ch0); ch.update(centre=r['centre'], p=r['p'], x=r['x'], length=r['length'], width=r['width'], n_prong=r['n_prong'])
                with _scene_patch(st=self.st0, ch=ch, holes=self.holes0): PlugCharger.plan(self, obs, self.step_now)
            else:
                with _scene_patch(st=self.st0, ch=ch0, holes=self.holes0): PlugCharger.plan(self, obs, self.step_now)
            return None

        def port_slip(self, obs):
            arm = self.holder; cam = f'cam_{arm}_wrist'; ref = getattr(self, 'port_ref', None)
            if ref is None: return None, None
            an = charger_anchor(obs, cam, _ORIG['module'].label, kind=ref[0])
            if an is None: return None, None
            pp = (an[1], an[2])
            p = self.pose(obs, arm); t = S.tcp_position(p); R = rotation(p[3:]); a = R[:, 0]
            O, pv, _ = self.obj_world(obs); back = O - pv * (self.L if ref[0] == 'port' else 0.6 * self.L)
            c = _ORIG['module'].cams(obs)[cam]
            (u0, v0), (u1, v1) = project(c, np.array([back, back - a * 0.001]))[0]
            g = np.array([u1 - u0, v1 - v0]); px_per_mm = float(np.linalg.norm(g))
            if px_per_mm < 0.5: return None, pp
            d = pp[0] - ref[1]
            return float(d @ g / px_per_mm ** 2) / 1000., pp

        def descend(self, obs):
            if not hasattr(self, 'port_ref'):
                an = charger_anchor(obs, f'cam_{self.holder}_wrist', _ORIG['module'].label)
                self.port_ref = an; self.slip_applied = 0.
                self.log(self.step_now, anchor=None if an is None else an[0], anchor_px=None if an is None else np.round(an[1], 1).tolist())
            return PlugCharger.descend(self, obs)

        def check_in(self, obs):
            arm = self.holder; k = getattr(self, 'k_search', 0)
            O, p, _ = self.obj_world(obs); slip, pp = self.port_slip(obs)
            off = getattr(self, 'search', [np.zeros(2)]); d = off[k] if k < len(off) else np.zeros(2)
            tgt = self.target + self.u * d[0] + self.v * d[1]
            tcp_in, _ = self.hand_for(tgt - [0, 0, 0.002], self.u, self.q_ins)
            reached = float(self.tcp(obs, arm)[2] - tcp_in[2])
            new_slip = None if slip is None else slip - self.slip_applied
            total = None if slip is None else slip - getattr(self, 'slip_at_press', 0.)
            if slip is not None and slip > 0.003: self.saw_slip = True
            lost = slip is None and (getattr(self, 'saw_slip', False) or getattr(self, 'port_ref', None) is not None)
            inserted = reached < 0.003 and not lost and (total is None or total < 0.003)
            self.log(self.step_now, try_=k, O_model=O, slip_px=None if pp is None else np.round(pp[0], 1).tolist(),
                     slip_total=None if slip is None else round(slip, 4), slip_new=None if new_slip is None else round(new_slip, 4),
                     slip_this_press=None if total is None else round(total, 4),
                     above_press=round(reached, 4), inserted=inserted)
            if not hasattr(self, 'search'):
                self.search = [np.zeros(2)] + [np.array(v_) for v_ in ((0.0005, 0), (-0.0005, 0), (0, 0.0012), (0, -0.0012))]
            if inserted or k + 1 >= len(self.search) or self.step_now > 300:
                return [M.Grip(arm, 1., steps=6, phase='release'), M.Hold(3),
                        M.Call(lambda o: self.log(self.step_now, released_O=self.obj_world(o)[0]), name='log'),
                        self.go(arm, self.tcp(obs, arm) - 0.05 * M.axes(self.pose(obs, arm)[3:])[0] + [0, 0, 0.02], self.pose(obs, arm)[3:],
                                step=0.010, name='retreat', patience=3),
                        self.set_stage('home'), M.Call(self.b_home, name='B home')]
            if new_slip is not None and new_slip > 0.003:
                self.obj['O'] = self.obj['O'] - np.array([new_slip, 0., 0.]); self.slip_applied += new_slip
            if slip is not None: self.slip_at_press = slip
            self.k_search = k + 1
            up, q = self.hand_for(self.target + [0, 0, 0.008], self.u, self.q_ins)
            return [M.Move({arm: M.wrist(up, q)}, step=0.004, rot_step=2., tol=0.002, ang=2., patience=3, phase='lift', name='up'),
                    M.Call(self.descend, name='descend')]

    return PlugChargerRGB


def charger_face_in_hand(obs, arm, label, cam='cam_head', min_px=150):
    """Prong-face centre of the charger held by `arm`, from RGB: the pads centre the charger on the hand's a-b plane (closing
    axis c = 0), so the rays of the charger's pixels in a camera OFF that plane (the head; the hand's own wrist camera lies in
    it) meet the plane on the charger's mid section; the face is its far end along the approach a. Returns (point, n)."""
    from pg_agent.camera_geometry import nominal_cameras
    from pg_agent import robot as S
    from pg_agent.rigid import rotation
    c = nominal_cameras({k: np.asarray(v, float) for k, v in obs['state'].items()})[cam]
    m = charger_mask(obs, cam); lab, n = label(m)
    if n == 0: return None
    sizes = [(lab == i).sum() for i in range(1, n + 1)]; m = lab == (int(np.argmax(sizes)) + 1)
    if m.sum() < min_px: return None
    p = np.asarray(obs['state'][f'{arm}_ee_pose'], float); t = S.tcp_position(p); R = rotation(p[3:]); a, cc, b = R[:, 0], R[:, 1], R[:, 2]
    ys, xs = np.nonzero(m); O, D = ray(c, np.c_[xs, ys]); den = D @ cc; ok = np.abs(den) > 0.05
    tt = ((t - O) @ cc) / np.where(ok, den, 1.); X = O + tt[:, None] * D
    sa, sb = (X - t) @ a, (X - t) @ b
    sel = ok & (tt > 0) & (sa > 0.0) & (sa < 0.09) & (np.abs(sb) < 0.04)
    if sel.sum() < min_px: return None
    far = sel & (sa > np.percentile(sa[sel], 97))
    return t + a * float(np.median(sa[far])) + b * float(np.median(sb[sel])), int(sel.sum())


def find_charger(obs, exclude_xy=None):
    """EXPERIMENT, not installed (see install). Charger with model depth: the blob finder (depth) gives where and how high its top face is (top within ~1.5 mm);
    the face outline and the prong end come from RGB. The top-face outline = the charger-coloured pixels of the head view
    put onto the top plane; rectangle = min-area box. Prong end: the blades are thin bright neutral (non-cyan) strips sticking
    out of one end face; count such pixels 1-20 mm beyond each of the four edges."""
    SC = _ORIG['module']
    ch = _ORIG['find_charger'](obs, exclude_xy=exclude_xy)
    if ch is None: return None
    top = float(ch['top']); c0 = np.asarray(ch['centre'], float)
    best = None
    for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        if cam not in obs['vision']: continue
        m = charger_mask(obs, cam)
        if m.sum() < 80: continue
        rp = SC.ray_plane(obs, cam, m, top)
        near = np.linalg.norm(rp[:, :2] - c0, axis=1) < 0.05
        if near.sum() < 80: continue
        if best is None or near.sum() > best[0]: best = (int(near.sum()), cam, rp[near][:, :2])
    if best is None: return ch
    n_px, cam, tf = best
    tc = tf.mean(0); a = SC.min_area_axis(tf - tc); b = np.array([-a[1], a[0]])
    im = np.asarray(obs['vision'][cam]['color'], int); R_, G_, B_ = im[..., 0], im[..., 1], im[..., 2]
    metal = (np.minimum(np.minimum(R_, G_), B_) > 120) & (np.abs(B_ - R_) < 14) & (np.abs(G_ - R_) < 14)
    mp = SC.ray_plane(obs, cam, metal, top)
    res = []
    for ax in (a, b):
        for sg in (1., -1.):
            d = sg * ax; s_tf = (tf - tc) @ d; edge = float(np.percentile(s_tf, 99))
            s = (mp[:, :2] - tc) @ d; r = (mp[:, :2] - tc) @ np.array([-d[1], d[0]])
            res.append((int(((s > edge + 0.001) & (s < edge + 0.02) & (np.abs(r) < 0.015)).sum()), d))
    res.sort(key=lambda x: -x[0]); n_prong, p = res[0]
    if n_prong < 3: p = np.asarray(ch['p'], float)
    x = np.array([-p[1], p[0]])
    sp = (tf - tc) @ p; sx = (tf - tc) @ x
    lo_p, hi_p = np.percentile(sp, [1, 99]); lo_x, hi_x = np.percentile(sx, [1, 99])
    centre = tc + p * 0.5 * (lo_p + hi_p) + x * 0.5 * (lo_x + hi_x)
    out = dict(ch); out.update(centre=centre, p=p, x=x, length=float(hi_p - lo_p), width=float(hi_x - lo_x), n_prong=n_prong,
                               rgb_cam=cam, rgb_px=n_px, prong_counts=[r_[0] for r_ in res])
    return out


def coin_class():
    from .deposit_coin import DepositCoin
    from . import motion as M
    from .common import DOWN, near
    from pg_agent import robot as S

    class DepositCoinRGB(DepositCoin):

        def plan(self, obs, step):
            """Coin position: model depth sometimes took a robot part for the coin; check it against the head view's gold
            pixels and, when they disagree by > 2 cm, take the coin found at the RGB position."""
            SC_ = _ORIG['module']
            pig = SC_.find_piggy(obs); ex = None if pig is None else np.asarray(pig['centroid'][:2])
            xy = find_coin_rgb(obs, exclude_xy=ex)
            c = SC_.find_coin(obs, exclude_xy=ex)
            self.log(step, coin_rgb_xy=xy, coin_depth=None if c is None else c['centre'])
            if xy is not None and (c is None or np.linalg.norm(np.asarray(c['centre'][:2]) - xy) > 0.02):
                orig_blobs = SC_.blobs
                def near_blobs(o, *a, **k):
                    return [b for b in orig_blobs(o, *a, **k) if np.linalg.norm(np.asarray(b['centroid'][:2]) - xy) < 0.03]
                SC_.blobs = near_blobs
                try: c2 = SC_.find_coin(obs, exclude_xy=ex)
                finally: SC_.blobs = orig_blobs
                if c2 is None:
                    c2 = dict(centre=np.r_[xy, SC_.TABLE_Z + 0.03], top=SC_.TABLE_Z + 0.03, axis=np.array([1., 0.]), normal=np.array([0., 1.]),
                              normal3=None, n_arc=0, width=0.)
                orig_fc = SC_.find_coin
                SC_.find_coin = lambda o, exclude_xy=None: c2
                try: return DepositCoin.plan(self, obs, step)
                finally: SC_.find_coin = orig_fc
            return DepositCoin.plan(self, obs, step)

        def refine_slit(self, obs):
            SC_ = _ORIG['module']; cam = f'cam_{self.B}_wrist'
            sl = SC_.find_slit(obs, self.pig, cams_=(cam,), around=None if self.slit is None else self.slit['centre'][:2])
            if sl is not None and sl['source'] == 'sam' and np.linalg.norm(np.asarray(sl['centre'][:2]) - np.asarray(self.pig['centroid'][:2])) < 0.06:
                self.slit = dict(sl, centre=np.asarray(sl['centre'], float)); self.log(self.step_now, slit_close_model=sl['centre'])
            DepositCoin.refine_slit(self, obs)
            if self.slit is None or self.slit.get('source') != 'sam': return None
            B = self.B; p = self.pose(obs, B); t = S.tcp_position(p); q = p[3:]
            self.look1 = (obs, dict(self.slit))
            ax = np.r_[self.slit['axis'], 0.]; nrm = np.array([-ax[1], ax[0], 0.])
            t2 = t + 0.04 * nrm * (1. if nrm @ (np.array([0., -0.2, 0.]) - t) > 0 else -1.)
            return [M.Move({B: M.wrist(t2, q)}, step=0.012, rot_step=6., tol=0.003, ang=2., patience=2, phase='observe', name='slit look 2', chunk=2),
                    M.Hold(1), M.Call(self.slit_stereo, name='slit stereo')]

        def pick_ops(self, obs, A, qA, tcp):
            """Before the first pick: measure the coin from RGB with A's own wrist camera (model depth put the coin top up to 17 mm low and the normal up to 18 deg off; the pinch is set 1 mm above the top)."""
            if getattr(self, 'coin_measured', False): return DepositCoin.pick_ops(self, obs, A, qA, tcp)
            pre = DepositCoin.pick_ops(self, obs, A, qA, tcp)[0]
            return [pre, M.Hold(1), M.Call(lambda o, A_=A: self.coin_look(o, A_), name='coin look')]

        def coin_look(self, obs, A):
            SC_ = _ORIG['module']; cam = f'cam_{A}_wrist'; self.coin_measured = True
            r = coin_rgb(obs, self.coin['centre'][:2], float(self.coin['top']), cam, side_cams=())
            self.save_view(obs, 'coinlook1')
            if r is None:
                self.log(self.step_now, coin_rgb='not seen from above'); return DepositCoin.pick_ops(self, obs, A, self.qA0, self.tcp0)[1:]
            self.coin_top_view = r; self.coin_obs1 = obs
            if self.cfg.get('coin_stereo', 1) in (0, '0'):
                return [M.Call(lambda o, A_=A: self.coin_look2(o, A_), name='coin top')]
            p = self.pose(obs, A); t = S.tcp_position(p); n3 = np.r_[r['normal'], 0.]
            sg = 1. if n3 @ (np.array([0., -0.45, 0.]) - t) > 0 else -1.
            self.coin_tcp1 = t
            return [M.Move({A: M.wrist(t + 0.04 * sg * n3, p[3:])}, step=0.012, rot_step=6., tol=0.003, ang=2., patience=2,
                           phase='observe', name='coin look 2', chunk=2), M.Hold(1),
                    M.Call(lambda o, A_=A: self.coin_look2(o, A_), name='coin top')]

        def coin_look2(self, obs, A):
            SC_ = _ORIG['module']; cam = f'cam_{A}_wrist'; r = self.coin_top_view; self.save_view(obs, 'coinlook2')
            top_head = coin_top_head(obs, r['centre'], r['axis'], r['normal']); top_st = None; gap = None
            if self.cfg.get('coin_stereo', 1) not in (0, '0'):
                top_st, gap = coin_rim_stereo(self.coin_obs1, obs, cam, r['centre'], float(self.coin['top']))
            top_c = SC_.TABLE_Z + COIN_REST_TOP
            if top_st is not None and abs(top_st + COIN_STEREO_OFFSET - top_c) > 0.005: top = top_st + COIN_STEREO_OFFSET
            else: top = top_c
            self.log(self.step_now, coin_top_stereo=None if top_st is None else round(top_st, 4), rim_gap=gap,
                     coin_top_head=None if top_head is None else round(top_head, 4), coin_top_const=round(top_c, 4), coin_top_used=round(top, 4))
            if top is not None and not abs(top - SC_.TABLE_Z - 0.03) < 0.02: top = None
            if top is not None and self.cfg.get('coin_top_bias'):
                top += float(self.cfg['coin_top_bias'])
            self.log(self.step_now, coin_centre_rgb=r['centre'], coin_normal_rgb=r['normal'], coin_top_rgb=None if top is None else round(top, 4),
                     coin_top_depth=round(float(self.coin['top']), 4))
            cen = np.asarray(r['centre'], float); d_xy = np.asarray(self.coin['centre'][:2], float); ax = np.asarray(r['axis'], float)
            if np.linalg.norm(d_xy - cen) < 0.010: cen = cen + ax * float((d_xy - cen) @ ax)
            self.log(self.step_now, coin_centre_used=cen, centre_shift_mm=round(float(np.linalg.norm(cen - np.asarray(r['centre']))) * 1000, 1))
            r = dict(r, centre=cen)
            c = dict(self.coin); c['centre'] = np.r_[r['centre'], top if top is not None else c['top']]; c['normal'] = r['normal']
            c['normal3'] = None
            if top is not None: c['top'] = top
            self.coin = c; self.coin0_xy = np.asarray(r['centre'], float)
            self.tcp0 = np.r_[r['centre'], c['top'] + 0.001]
            self.qA0 = near(self.qA_h, DOWN, np.r_[r['normal'], 0.])
            return DepositCoin.pick_ops(self, obs, A, self.qA0, self.tcp0)

        def check_lift(self, obs):
            """A first pinch that comes up (nearly) empty is retried once 2 mm lower (the RGB coin top can read ~3 mm high: the
            pads then close above the coin's rim). Held coins show 115-720 hand points, empty pinches 47-62 (model depth)."""
            h = self.in_hand(obs)
            g = gold_mask(obs, f'cam_{self.A}_wrist'); gd = None
            if g.sum() >= 150: gd = float(np.median(np.asarray(obs['vision'][f'cam_{self.A}_wrist']['depth'], float)[g]))
            held_rgb = gd is not None and gd < 0.12
            self.log(self.step_now, lift_in_hand=h, lift_gold=int(g.sum()), lift_gold_depth=None if gd is None else round(gd, 3), held_rgb=held_rgb)
            self.save_view(obs, 'lift')
            if h < 90 and not held_rgb and not getattr(self, 'repinched', False) and self.step_now < 150:
                self.repinched = True; self.log(self.step_now, repinch_in_hand=h)
                self.tcp0 = self.tcp0 - np.array([0., 0., float(self.cfg.get('coin_repinch_dz', 0.0))])
                return [M.Grip(self.A, 1., steps=6, phase='release')] + DepositCoin.pick_ops(self, obs, self.A, self.qA0, self.tcp0)
            return DepositCoin.check_lift(self, obs)

        def check_slit(self, obs):
            """Coin left standing in the slit?"""
            SC_ = _ORIG['module']; B = self.B; cam = f'cam_{B}_wrist'; slit, nrm = self.slit_frame(); c = np.asarray(slit['centre'], float)
            g = gold_mask(obs, cam); n = 0
            if g.sum() >= 10:
                xy = SC_.ray_plane(obs, cam, g, c[2] + 0.01)[:, :2]; n = int((np.linalg.norm(xy - c[:2], axis=1) < 0.016).sum())
            self.log(self.step_now, slit_check_gold=n)
            if n < 40 or self.step_now > 262: return None
            return DepositCoin.check_slit(self, obs)

        def slit_stereo(self, obs):
            SC = _ORIG['module']; cam = f'cam_{self.B}_wrist'; o1, s1 = self.look1
            s2 = SC.find_slit(obs, self.pig, cams_=(cam,), around=s1['centre'][:2])
            if s2 is None or s2.get('source') != 'sam':
                self.log(self.step_now, slit_stereo='not seen in look 2'); return None
            c1 = SC.cams(o1)[cam]; c2 = SC.cams(obs)[cam]
            pt, gap = triangulate_points(c1, np.asarray(s1['centre'], float), c2, np.asarray(s2['centre'], float))
            ok = pt is not None and gap < 0.003 and abs(pt[2] - float(s1['centre'][2])) < 0.02
            self.log(self.step_now, slit_z_stereo=None if pt is None else round(float(pt[2]), 4), slit_z_depth=round(float(s1['centre'][2]), 4),
                     gap=round(gap, 4), slit_xy_stereo=None if pt is None else pt[:2], used=bool(ok))
            if ok:
                s_new = SC.find_slit(o1, self.pig, cams_=(cam,), around=pt[:2])
                if s_new is not None and s_new.get('source') == 'sam':
                    m_xy = np.asarray(s_new['centre'][:2]); self.slit = dict(s_new)
                else: m_xy = pt[:2]
                self.slit['centre'] = np.r_[0.5 * (m_xy + pt[:2]), float(pt[2])]
            return None

    return DepositCoinRGB


def charger_mask_grown(obs, cam, iters=12):
    """charger_mask plus the over-exposed part of the charger face: a specular highlight washes the cyan tint out (pixels
    near-neutral white), which clipped the mask and the min-area box (width 24.7-27.6 mm on three wrist looks). Grow the cyan
    mask into adjacent bright near-neutral pixels (min channel > 170, spread < 30), a bounded number of steps."""
    import cv2
    base = charger_mask(obs, cam)
    im = np.asarray(obs['vision'][cam]['color'], int); mn = im.min(-1); sp = im.max(-1) - mn
    allow = base | ((mn > 170) & (sp < 30))
    g = base.astype(np.uint8); k = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        g2 = cv2.dilate(g, k) & allow.astype(np.uint8)
        if (g2 == g).all(): break
        g = g2
    op = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)).astype(bool)
    return base | op


CHARGER_MIN_WIDTH = 0.030


def charger_top_rgb(obs, cam, top, centre_xy, label):
    """Charger top face from a wrist camera looking down at it from a few cm (A's own camera at its pregrasp): the
    charger-coloured component nearest the estimate, put onto the top plane; min-area box -> axes, length, width; prong end =
    the box end with more bright neutral (blade) pixels just beyond it. Returns dict(centre, p, x, length, width, n_prong)."""
    SC = _ORIG['module']
    m = charger_mask_grown(obs, cam); lab, n = label(m)
    if n == 0: return None
    best = None
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < 2000: continue
        xy = SC.ray_plane(obs, cam, sel, top)[:, :2]; d = float(np.linalg.norm(np.median(xy, 0) - np.asarray(centre_xy)[:2]))
        if d < 0.04 and (best is None or sel.sum() > best[0]): best = (int(sel.sum()), xy)
    if best is None: return None
    tf = best[1]; tc = np.median(tf, 0); a = SC.min_area_axis(tf - tc); b = np.array([-a[1], a[0]])
    if np.ptp((tf - tc) @ b) > np.ptp((tf - tc) @ a): a, b = b, a
    im = np.asarray(obs['vision'][cam]['color'], int); R_, G_, B_ = im[..., 0], im[..., 1], im[..., 2]
    big = lab == (int(np.argmax([(lab == i).sum() for i in range(1, n + 1)])) + 1)
    metal = (np.minimum(np.minimum(R_, G_), B_) > 150) & (np.abs(B_ - R_) < 12) & (np.abs(G_ - R_) < 12) & ~_fill(big, label)
    mp = SC.ray_plane(obs, cam, metal, SC.TABLE_Z + 0.5 * (top - SC.TABLE_Z))[:, :2] if metal.any() else np.zeros((0, 2))
    res = []
    for ax in (a,):
        for sg in (1., -1.):
            d = sg * ax; s_tf = (tf - tc) @ d; edge = float(np.percentile(s_tf, 99))
            s = (mp - tc) @ d; r = (mp - tc) @ np.array([-d[1], d[0]])
            res.append((int(((s > edge - 0.003) & (s < edge + 0.030) & (np.abs(r) < 0.012)).sum()), d))
    filled = _fill(lab == (int(np.argmax([(lab == i).sum() for i in range(1, n + 1)])) + 1), label)
    L_ = im.mean(-1); dk = filled & ~m & (L_ < 100); lab3, n3 = label(dk); port_s = []
    for i in range(1, n3 + 1):
        sel = lab3 == i
        if 4 <= sel.sum() <= 800:
            xy = SC.ray_plane(obs, cam, sel, top)[:, :2]; port_s.append(float((np.median(xy, 0) - tc) @ a))
    port_end = None
    if port_s:
        ps = max(port_s, key=abs); hl = 0.5 * np.ptp((tf - tc) @ a)
        if abs(ps) > 0.5 * hl: port_end = 1. if ps > 0 else -1.
    res.sort(key=lambda x: -x[0]); n_prong, p = res[0]
    if n_prong == 0 or res[0][0] == res[1][0]:
        cxy = _ORIG['module'].cams(obs)[cam]['camera_to_world'][:2, 3]
        p = a if ((tc + a * 0.02) - cxy) @ ((tc + a * 0.02) - cxy) > ((tc - a * 0.02) - cxy) @ ((tc - a * 0.02) - cxy) else -a
        if port_end is not None: p = -port_end * a
    x = np.array([-p[1], p[0]]); sp = (tf - tc) @ p; sx = (tf - tc) @ x
    lo_p, hi_p = np.percentile(sp, [1, 99]); lo_x, hi_x = np.percentile(sx, [1, 99])
    return dict(centre=tc + p * 0.5 * (lo_p + hi_p) + x * 0.5 * (lo_x + hi_x), p=p, x=x, length=float(hi_p - lo_p),
                width=float(hi_x - lo_x), n_prong=n_prong, counts=[r_[0] for r_ in res], n=best[0], port_end=port_end)


def coin_rim_stereo(obs1, obs2, cam, centre_xy, z_guess, radius=0.025, off=None):
    """Coin rim height from two top-down views of A's wrist camera, 4 cm apart across the rim line: the ray through the gold
    blob's median pixel in each view, triangulated. Returns (z + offset, ray gap mm) or (None, None)."""
    SC = _ORIG['module']; uv = []
    for o in (obs1, obs2):
        g = gold_mask(o, cam)
        if g.sum() < 15: return None, None
        xy = SC.ray_plane(o, cam, g, z_guess)[:, :2]; near = np.linalg.norm(xy - np.asarray(centre_xy)[:2], axis=1) < radius
        if near.sum() < 15: return None, None
        ys, xs = np.nonzero(g); uv.append(np.array([np.median(xs[near]), np.median(ys[near])]))
    c1 = SC.cams(obs1)[cam]; c2 = SC.cams(obs2)[cam]
    o1, d1 = ray(c1, uv[0]); o2, d2 = ray(c2, uv[1])
    pt, gap = triangulate_points(c1, o1 + d1[0], c2, o2 + d2[0])
    if pt is None: return None, None
    return float(pt[2]) + (COIN_RIM_OFFSET if off is None else off), round(gap * 1000, 2)


COIN_RIM_OFFSET = 0.0


def coin_top_head(obs, centre, axis, normal, min_px=15):
    SC = _ORIG['module']; cam = 'cam_head'
    g = gold_mask(obs, cam)
    if g.sum() < min_px: return None
    cm = SC.cams(obs)[cam]; ys, xs = np.nonzero(g); O, D = ray(cm, np.c_[xs, ys])
    n3 = np.r_[normal, 0.]; den = D @ n3; ok = np.abs(den) > 0.2
    t = ((np.r_[centre, 0.] - O) @ n3) / np.where(ok, den, 1.); X = O + t[:, None] * D
    sel = ok & (t > 0) & (np.abs((X[:, :2] - centre) @ axis) < 0.02) & (X[:, 2] > SC.TABLE_Z) & (X[:, 2] < SC.TABLE_Z + 0.06)
    if sel.sum() < min_px: return None
    return float(np.percentile(X[sel, 2], 95)) - 0.0015


def find_coin_rgb(obs, exclude_xy=None, z_mid=None):
    SC = _ORIG['module']; g = gold_mask(obs, 'cam_head')
    if g.sum() < 5: return None
    lab, n = SC.label(g); best = None
    z = SC.TABLE_Z + 0.025 if z_mid is None else z_mid
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < 4: continue
        xy = np.median(SC.ray_plane(obs, 'cam_head', sel, z)[:, :2], 0)
        if exclude_xy is not None and np.linalg.norm(xy - exclude_xy) < 0.12: continue
        if abs(xy[0]) > 0.45 or not -0.35 < xy[1] < 0.15: continue
        if best is None or sel.sum() > best[0]: best = (int(sel.sum()), xy)
    return None if best is None else best[1]


def gold_mask(obs, cam):
    """The coin (gold: G - B > 45) against the wood (G - B ~ 15-25), the white holder and the pink bank."""
    im = np.asarray(obs['vision'][cam]['color'], int); R, G, B = im[..., 0], im[..., 1], im[..., 2]
    return (G - B > 45) & (G > 60) & (R >= G - 10) & (R - G < 70)


def coin_rgb(obs, centre_xy, z_guess, top_cam, side_cams=('cam_head',), label=None, radius=0.03):
    """Coin standing on edge, from RGB only: in the camera looking down on it (top_cam) its gold rim is a short line -> in-plane
    axis + centre (rays put on z_guess, the rim height). In an oblique view (the head) its face is visible: those pixels' rays
    meet the coin's vertical plane -> its silhouette in 3D -> top height. Returns dict(centre, top, axis, normal) or None."""
    SC = _ORIG['module']
    m = gold_mask(obs, top_cam)
    if m.sum() < 15: return None
    xy = SC.ray_plane(obs, top_cam, m, z_guess)[:, :2]
    near = np.linalg.norm(xy - np.asarray(centre_xy)[:2], axis=1) < radius
    if near.sum() < 15: return None
    xy = xy[near]; c = np.median(xy, 0); w, v = np.linalg.eigh(np.cov((xy - c).T)); ax = v[:, 1]
    s = (xy - c) @ ax; c = c + ax * 0.5 * (np.percentile(s, 97) + np.percentile(s, 3))
    nrm = np.array([-ax[1], ax[0]])
    tops = []
    for cam in side_cams:
        g = gold_mask(obs, cam)
        if g.sum() < 10: continue
        cm = SC.cams(obs)[cam]; ys, xs = np.nonzero(g); O, D = ray(cm, np.c_[xs, ys])
        n3 = np.r_[nrm, 0.]; den = D @ n3; ok = np.abs(den) > 0.05
        t = ((np.r_[c, 0.] - O) @ n3) / np.where(ok, den, 1.); X = O + t[:, None] * D
        sel = ok & (t > 0) & (np.abs((X[:, :2] - c) @ ax) < 0.02) & (X[:, 2] > SC.TABLE_Z) & (X[:, 2] < SC.TABLE_Z + 0.06)
        if sel.sum() >= 10: tops.append(float(np.percentile(X[sel, 2], 98)))
    top = float(np.median(tops)) if tops else None
    return dict(centre=c, axis=ax, normal=nrm, top=top, n_top=int(near.sum()))
