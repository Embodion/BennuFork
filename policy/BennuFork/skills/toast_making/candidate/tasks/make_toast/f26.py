from __future__ import annotations

import contextlib
import os
import threading

import numpy as np

DEFAULTS = dict(
    f26_uw=0,
    f26_uw_ik=1,
    f26_uw_home=1,
    f26_uw_home_max=5,
    f26_lp=0,
    f26_rim=0,
    f26_rim_yaw=1,
    f26_rim_ac=1,
    f26_rim_lev=0,
    f26_rim_len=.109,
    f26_rim_q=.026,
    f26_rim_face_lo=.136, f26_rim_face_hi=.152,
    f26_rim_open_lo=.084, f26_rim_open_hi=.098,
    f26_dp=0,
    f26_dp_thr=.003,
    f26_dp_keep=0.,
    f26_dp_cap=.009,
    f26_lw=0,
    f26_lw_aim=1,
    f26_lw_chk=1,
    f26_lw_len=.109,
    f26_lw_tries=3,
    f26_lw_px=4060.,
    f26_lw_t=.002,
    f26_lw_t2=.002,
    f26_lw_t3=.001,
    f26_lw_tol=.001,
    f26_lw_max=.035,
    f26_lw_dx=150.,
    f26_lw_cy_lo=45., f26_lw_cy_hi=215.,
    f26_lw_col=40.,
)


def opts():
    out = dict(DEFAULTS)
    for kv in (os.environ.get('F21_OPTS') or os.environ.get('F12_OPTS') or '').split(','):
        if '=' not in kv:
            continue
        k, v = kv.split('=', 1)
        try:
            v = float(v)
        except ValueError:
            v = v.strip()
        out[k.strip()] = v
    return out


def O(ctx):
    o = ctx.facts.get('f26')
    if o is None:
        o = ctx.facts['f26'] = opts()
    return o


def install(ctx):
    """Called from build_graph."""
    o = O(ctx)
    on = {k: v for k, v in o.items() if k.startswith('f26') and v != DEFAULTS.get(k)}
    if on:
        ctx.log('f26_opts', **{k: v for k, v in o.items() if k.startswith('f26')})


def _uw(ctx, sub):
    o = O(ctx)
    return bool(o.get('f26_uw') and o.get(sub))


_TL = threading.local()


@contextlib.contextmanager
def lever_scope(ctx):
    """Marks the calling thread as 'moving for the lever' (no-op unless f26_uw=1 and f26_uw_ik=1)."""
    if not _uw(ctx, 'f26_uw_ik'):
        yield
        return
    _install_solve(ctx)
    prev = getattr(_TL, 'lever', False)
    _TL.lever = True
    try:
        yield
    finally:
        _TL.lever = prev


def _install_solve(ctx):
    from .graph import _unwrap_q
    io = ctx.skills.io
    if getattr(io, '_f26_solve', None) is not None:
        return
    orig = io.solve
    stat = io._f26_solve = dict(calls=0, changed=0, max_saved=0.)

    def solve(arm, T):
        res = orig(arm, T)
        if not getattr(_TL, 'lever', False):
            return res
        stat['calls'] += 1
        q = np.asarray(res['joint_value'], float)
        cur = np.asarray(io.joints(arm), float)
        q2 = _unwrap_q(ctx, q, cur)
        if np.any(np.abs(q2 - q) > 1e-9):
            stat['changed'] += 1
            saved = float(np.max(np.abs(q - cur)) - np.max(np.abs(q2 - cur)))
            if saved > stat['max_saved'] + .05:
                stat['max_saved'] = saved
                ctx.log('f26_unwrap', arm=arm, q=np.round(q, 2).tolist(), q2=np.round(q2, 2).tolist(),
                        cur=np.round(cur, 2).tolist(), saved=round(saved, 2), calls=stat['calls'])
            res = dict(res)
            res['joint_value'] = q2.tolist() if isinstance(res['joint_value'], list) else q2
        return res
    io.solve = solve


def join_home(ctx):
    if not _uw(ctx, 'f26_uw_home'):
        return
    sk = ctx.skills
    tol = float(sk.p['home_tol'])
    err0 = float(np.max(np.abs(sk.io.joints('right') - sk.home_q['right'])))
    if err0 < tol:
        return
    a0, n = sk.io.action_count, 0
    for n in range(1, int(O(ctx)['f26_uw_home_max']) + 1):
        sk.home('right')
        if float(np.max(np.abs(sk.io.joints('right') - sk.home_q['right']))) < tol:
            break
    ctx.log('f26_join_home', err0=round(err0, 4), calls=n, actions=int(sk.io.action_count - a0),
            err=round(float(np.max(np.abs(sk.io.joints('right') - sk.home_q['right']))), 4))


def _lp(ctx):
    return bool(O(ctx).get('f26_lp'))


def _frame(ctx):
    t = ctx.facts['toaster']
    la = np.asarray(t['long_axis'], float)[:2]
    return np.asarray(t['body_center'], float)[:2], la, np.array([-la[1], la[0]])


def tick(ctx, arm, tag):
    """After one action of a lever move: remember the measured TCP in the toaster frame (along, across, z)."""
    if not _lp(ctx):
        return
    try:
        body, la, w = _frame(ctx)
        p = ctx.skills.io.tcp(arm)[:3, 3]
        ctx.facts.setdefault('f26_path', []).append(
            [tag, round(float((p[:2] - body) @ la), 4), round(float((p[:2] - body) @ w), 4), round(float(p[2]), 4)])
    except Exception:
        pass


def probe_log(ctx, a, got):
    if _lp(ctx):
        ctx.facts.setdefault('f26_probe', []).append([round(float(a), 4), round(float(got), 4)])


def snap(ctx, arm, tag):
    if not _lp(ctx):
        return
    from . import graph
    for fn, a in ((graph._wrist, (ctx, arm, 'f26_' + tag + '_w')), (graph._head, (ctx, 'f26_' + tag + '_h'))):
        try:
            fn(*a)
        except Exception as exc:
            ctx.log('f26_snap_failed', tag=tag, error=str(exc)[:120])


def press_flush(ctx):
    if not _lp(ctx):
        return
    path, probe = ctx.facts.pop('f26_path', []), ctx.facts.pop('f26_probe', [])
    ctx.log('f26_press_path', probe=probe, path=path, top=round(float(ctx.facts['toaster']['top_z']), 4))


def _dil(a):
    b = a.copy()
    b[1:] |= a[:-1]
    b[:-1] |= a[1:]
    b[:, 1:] |= a[:, :-1]
    b[:, :-1] |= a[:, 1:]
    b[1:, 1:] |= a[:-1, :-1]
    b[:-1, :-1] |= a[1:, 1:]
    b[1:, :-1] |= a[:-1, 1:]
    b[:-1, 1:] |= a[1:, :-1]
    return b


def top_face(Pw, ctr, la, top, band=(-.008, .006), R=.2, cell=.002, half=.07, span=15., seed_r=.05, sec=.03,
             fill=.5):
    """Top face of the toaster from world points of the survey depth frame.
    Cells (2 mm) of the height band around the surveyed top that are connected to the cells within seed_r of ctr.
    Yaw: the angle within +-span deg of the surveyed axis la giving the narrowest across extent of the face's mid
    part (|along| < half; the face's ends are left out, the robot's own hand can stand next to one of them).
    Across the width, in the section |along| < sec: rim strip - opening - rim strip.
    Returns dict(la, w, ddeg, width, lo, hi, o_lo, o_hi, strips, n) (across values relative to ctr) or None."""
    Pw = np.asarray(Pw, float)
    ctr = np.asarray(ctr, float)[:2]
    la = np.asarray(la, float)[:2]
    la = la / np.linalg.norm(la)
    m = (np.isfinite(Pw).all(1) & (Pw[:, 2] > top + band[0]) & (Pw[:, 2] < top + band[1])
         & (np.abs(Pw[:, 0] - ctr[0]) < R) & (np.abs(Pw[:, 1] - ctr[1]) < R))
    if m.sum() < 300:
        return None
    n = int(round(2 * R / cell))
    G = np.zeros((n, n), bool)
    ij = np.clip(((Pw[m, :2] - ctr + R) / cell).astype(int), 0, n - 1)
    G[ij[:, 1], ij[:, 0]] = True
    G = _dil(G)
    yy, xx = np.mgrid[0:n, 0:n]
    reg = G & (np.hypot(xx - n / 2, yy - n / 2) * cell < seed_r)
    if not reg.any():
        return None
    for _ in range(4 * n):
        nxt = _dil(reg) & G
        if nxt.sum() == reg.sum():
            break
        reg = nxt
    ys, xs = np.nonzero(reg)
    pts = np.stack([xs, ys], 1) * cell - R + cell / 2
    if len(pts) < 300:
        return None
    a0 = np.arctan2(la[1], la[0])

    def ext(th):
        d = np.array([np.cos(th), np.sin(th)])
        ac = pts @ np.array([-d[1], d[0]])
        k = np.abs(pts @ d) < half
        if k.sum() < 100:
            return 9., 0., 0.
        lo, hi = np.percentile(ac[k], 1.), np.percentile(ac[k], 99.)
        return float(hi - lo), float(lo), float(hi)
    ths = np.radians(np.arange(-span, span + 1e-6, .5))
    ws = np.array([ext(a0 + t)[0] for t in ths])
    i = int(np.argmin(ws))
    if i in (0, len(ths) - 1):
        return None
    fine = ths[i] + np.radians(np.arange(-.5, .5 + 1e-6, .1))
    wf = [ext(a0 + t) for t in fine]
    j = int(np.argmin([x[0] for x in wf]))
    th = a0 + fine[j]
    wid, lo, hi = wf[j]
    d = np.array([np.cos(th), np.sin(th)])
    wv = np.array([-d[1], d[0]])
    ac = pts @ wv
    k = np.abs(pts @ d) < sec
    nb = int(np.ceil((hi - lo) / cell))
    h = np.bincount(np.clip(((ac[k] - lo) / cell).astype(int), 0, nb - 1), minlength=nb) / (2 * sec / cell)
    solid = h > fill
    i0 = 0
    while i0 < nb and not solid[i0]:
        i0 += 1
    i1 = i0
    while i1 < nb and solid[i1]:
        i1 += 1
    k1 = nb - 1
    while k1 >= 0 and not solid[k1]:
        k1 -= 1
    k0 = k1
    while k0 >= 0 and solid[k0]:
        k0 -= 1
    return dict(la=d, w=wv, ddeg=float(np.degrees(fine[j])), width=float(wid), lo=float(lo), hi=float(hi),
                o_lo=float(lo + i1 * cell), o_hi=float(lo + (k0 + 1) * cell),
                strips=[float((i1 - i0) * cell), float((k1 - k0) * cell)], n=int(len(pts)))


def top_fix(ctx, frame, toaster):
    o = O(ctx)
    if not o.get('f26_rim'):
        return toaster
    ev = dict(applied=False)
    try:
        lens = [float(s.get('length') or 0.) for s in toaster['slots']]
        if not lens or min(lens) >= float(o['f26_rim_len']):
            ev['why'] = 'not_short'
            return toaster
        if len(toaster['slots']) != 2 or frame.get('depth') is None:
            ev['why'] = 'slots_or_depth'
            return toaster
        from . import perc
        Pw = perc.backproject(frame['depth'], np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float))
        ctr = np.asarray(toaster['body_center'], float)[:2]
        f = top_face(Pw, ctr, toaster['long_axis'], float(toaster['top_z']))
        if f is None:
            ev['why'] = 'no_face'
            return toaster
        ev.update(ddeg=round(f['ddeg'], 2), face=round(f['width'], 4), opening=round(f['o_hi'] - f['o_lo'], 4),
                  strips=[round(x, 4) for x in f['strips']], n=f['n'])
        if not float(o['f26_rim_face_lo']) <= f['width'] <= float(o['f26_rim_face_hi']):
            ev['why'] = 'face_width'
            return toaster
        new = dict(toaster)
        new['f26_orig'] = toaster
        la0 = np.asarray(toaster['long_axis'], float)
        if o.get('f26_rim_yaw'):
            la = np.array(la0, float)
            la[:2] = f['la']
            new['long_axis'] = la.tolist()
        if o.get('f26_rim_ac'):
            oc = .5 * (f['o_lo'] + f['o_hi'])
            if not float(o['f26_rim_open_lo']) <= f['o_hi'] - f['o_lo'] <= float(o['f26_rim_open_hi']):
                oc = .5 * (f['lo'] + f['hi'])
                ev['oc'] = 'face'
            if True:
                cs = [np.asarray(s['center'], float) for s in toaster['slots']]
                ac = [float((c[:2] - ctr) @ f['w']) - oc for c in cs]
                if ac[0] * ac[1] >= 0:
                    ev['why'] = 'slots_same_side'
                    if not o.get('f26_rim_yaw'):
                        return toaster
                else:
                    q = float(o['f26_rim_q'])
                    slots = []
                    for s, c, a in zip(toaster['slots'], cs, ac):
                        c2 = np.array(c, float)
                        c2[:2] = c[:2] + f['w'] * (np.sign(a) * q - a)
                        slots.append(dict(s, center=c2.tolist()))
                    a_al = [float((np.asarray(s['center'], float)[:2] - ctr) @ f['la']) for s in slots]
                    if slots[1].get('mirrored') and o.get('f26_rim_yaw'):
                        c2 = np.asarray(slots[1]['center'], float)
                        c2[:2] = c2[:2] + f['la'] * (a_al[0] - a_al[1])
                        slots[1] = dict(slots[1], center=c2.tolist())
                    new['slots'] = slots
                    ev.update(across0=[round(a, 4) for a in ac], along_shift=round(a_al[0] - a_al[1], 4) if slots[1].get('mirrored') else 0.)
        ev['applied'] = True
        return new
    except Exception as exc:
        ev['error'] = str(exc)[:160]
        return toaster
    finally:
        ctx.log('f26_rim', **ev)


def lev_t(ctx, toaster=None):
    """Toaster for the lever code: the survey's own one unless f26_rim_lev=1."""
    t = ctx.facts['toaster'] if toaster is None else toaster
    if isinstance(t, dict) and t.get('f26_orig') is not None and not O(ctx).get('f26_rim_lev'):
        return t['f26_orig']
    return t


def pick2_aim(ctx, want, o1, dev, info):
    o = O(ctx)
    if not o.get('f26_dp'):
        return want
    try:
        if dev <= float(o['f26_dp_thr']):
            return want
        sh = min(float(dev) - float(o['f26_dp_keep']), float(o['f26_dp_cap']))
        if sh <= 0.:
            return want
        info['f26_dp'] = round(sh, 4)
        ctx.log('f26_dp', dev=round(float(dev), 4), shift=round(sh, 4))
        return np.asarray(want, float) + np.asarray(o1, float) * sh
    except Exception as exc:
        ctx.log('f26_dp', error=str(exc)[:120])
        return want


def pad_look(rgb, near=320., roi=(10, 250, 60, 580), bright=190., sat=40., col_min=18, w_lo=60, w_hi=170, h_hi=120):
    """Lever pad (white, on the dark end face) in a 640x480 wrist frame taken at the press start pose."""
    im = np.asarray(rgb)[..., :3].astype(float)
    y0, y1, x0, x1 = roi
    W = ((im.mean(2) > bright) & (im.max(2) - im.min(2) < sat))[y0:y1, x0:x1]
    col = W.sum(0)
    on = col >= col_min
    runs, s = [], None
    for i, v in enumerate(np.r_[on, False]):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i - 1))
            s = None
    best = None
    for a, b in runs:
        wd = b - a + 1
        if a == 0 or b == len(on) - 1 or not w_lo <= wd <= w_hi or col[a:b + 1].max() > h_hi:
            continue
        ys = np.nonzero(W[:, a:b + 1])[0]
        c = dict(cx=float(x0 + a + (wd - 1) / 2.), width=int(wd), cy=float(y0 + np.median(ys)), n=int(len(ys)))
        if best is None or abs(c['cx'] - near) < abs(best['cx'] - near):
            best = c
    out = dict(found=best is not None)
    if best is not None:
        out.update(best)
    return out


def lw_on(ctx, toaster, gap_mode):
    """f26_lw applies: switch on, non-gap lever press, short-slot toaster (what the survey saw)."""
    o = O(ctx)
    if not o.get('f26_lw') or gap_mode:
        return False
    try:
        lens = [float(s.get('length') or 0.) for s in toaster.get('slots', [])]
        lens = [x for x in lens if x > 0.]
        return bool(lens) and min(lens) < float(o['f26_lw_len'])
    except Exception:
        return False


def lw_tries(ctx):
    return max(1, int(O(ctx)['f26_lw_tries']))


def _lw_frame(ctx, arm, stage, near):
    from . import graph
    f = graph._wrist(ctx, arm, stage)
    if f is None:
        return None, None, None
    rgb = np.asarray(f['rgb'])
    if rgb.shape[:2] != (480, 640):
        return None, None, None
    cam_x = np.asarray(f['T_world_camera'], float)[:2, 0]
    return pad_look(rgb, near=near), cam_x, np.asarray(ctx.skills.io.tcp(arm)[:2, 3], float)


def lw_aim(ctx, arm, w, it, k):
    """Hand at the press start pose (k = look number of this press, 0 first). Returns the across shift (along w,
    m) the caller adds to its across offset and moves by; 0. = no move (then the caller stops looking)."""
    o = O(ctx)
    st = ctx.facts.setdefault('f26_lw', {})
    if k == 0:
        st.clear()
    ev = dict(it=int(it), k=int(k))
    try:
        r, cam_x, p = _lw_frame(ctx, arm, 'f26_lw_a', 320.)
        if r is None:
            ev['why'] = 'no_frame'
            return 0.
        ev.update({a: (round(b, 1) if isinstance(b, float) else b) for a, b in r.items()})
        ok = bool(r['found'] and abs(r['cx'] - 320.) <= float(o['f26_lw_dx'])
                  and float(o['f26_lw_cy_lo']) <= r['cy'] <= float(o['f26_lw_cy_hi']))
        s = float(np.dot(cam_x, np.asarray(w, float)[:2]))
        if not ok or abs(s) < .9:
            ev['why'] = 'no_pad' if not ok else 'camera_axis'
            st.clear()
            return 0.
        st.update(found=True, cx=float(r['cx']), cy=float(r['cy']), p=p, cam_x=cam_x)
        if not o.get('f26_lw_aim'):
            return 0.
        px = float(o['f26_lw_px'])
        tg = float(o[('f26_lw_t', 'f26_lw_t2', 'f26_lw_t3')[min(int(it), 2)]])
        d = tg + (r['cx'] - 320.) / px
        d = float(np.clip(d, -float(o['f26_lw_max']), float(o['f26_lw_max'])))
        ev.update(off=round(-(r['cx'] - 320.) / px, 4), target=tg, move=round(d, 4))
        if abs(d) < float(o['f26_lw_tol']):
            return 0.
        return d * (1. if s > 0. else -1.)
    except Exception as exc:
        ev['error'] = str(exc)[:160]
        st.clear()
        return 0.
    finally:
        ctx.log('f26_lw_aim', **ev)


def lw_state(ctx, arm, it, depth):
    o = O(ctx)
    st = ctx.facts.get('f26_lw') or {}
    if not st.get('found'):
        return None
    st['found'] = False
    ev = dict(it=int(it), depth=None if depth is None else round(float(depth), 4))
    try:
        px = float(o['f26_lw_px'])
        p_now = np.asarray(ctx.skills.io.tcp(arm)[:2, 3], float)
        exp = st['cx'] - float(np.dot(p_now - st['p'], st['cam_x'])) * px
        ev['expect'] = round(exp, 1)
        if not 110. <= exp <= 530.:
            ev['why'] = 'out_of_view'
            return None
        r, _, _ = _lw_frame(ctx, arm, 'f26_lw_s', exp)
        if r is None:
            ev['why'] = 'no_frame'
            return None
        ev.update({a: (round(b, 1) if isinstance(b, float) else b) for a, b in r.items()})
        up = bool(r['found'] and abs(r['cx'] - exp) <= float(o['f26_lw_col']) and r['cy'] >= float(o['f26_lw_cy_lo']))
        ev['state'] = 'up' if up else 'down'
        return ev['state'] if o.get('f26_lw_chk') else None
    except Exception as exc:
        ev['error'] = str(exc)[:160]
        return None
    finally:
        ctx.log('f26_lw_state', **ev)
