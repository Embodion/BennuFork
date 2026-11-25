"""pack_objects_into_box, branch r0B_lean: act-observe-retry loop, no route search."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from agraph.contract import DONE, FAIL, PASS, UNKNOWN, Graph, Node, NodeResult
from agraph.mailbox import SemanticUnavailable
from agraph.vendor.robot_io import IKFailure

from . import localsurvey as LS
from .lean import (NAMES, Collider, Mover, OutOfActions, box_geometry, down_frame, fit_box_rect, frame_cloud, leg_clearance_z,
                   object_geometry, pose, table_height, tilted, unit, wrap, yaw_of)

TASK_ID = 'pack_objects_into_box'

SURVEY_SCHEMA = {'type': 'object', 'required': ['items']}

FRONT_TEXT = ('car: front bumper / nose (headlights, hood end); back: rear bumper. '
              'shoe: toe; back: heel. '
              'hammer: the metal head; back: the end of the handle. '
              'electric_toothbrush: the brush head (thin end with bristles); back: the thick base/handle end.')


def _prompt(instruction, w, h):
    return (f'Task instruction: "{instruction}"\n'
            f'The image ({w}x{h} px) is a head-camera view of a table with an open cardboard box and up to four '
            'objects: a toy car, an electric toothbrush, a hammer and a shoe. Robot arms may be at the image edges.\n'
            'Return JSON {"items": [...]} with one entry per visible thing among: "box", "car", '
            '"electric_toothbrush", "hammer", "shoe". Each entry: {"name": one of those five, '
            '"box_xyxy": [x0,y0,x1,y1] tight pixel box around the visible thing (for the box include its walls '
            'and flaps), "where": "table" if it lies on the table outside the box, "in_box" if it is inside the '
            'box, "other" otherwise, and for the four objects also "front_px": [x,y] a pixel ON the object at its '
            'front end and "back_px": [x,y] a pixel ON the object at its back end}.\n'
            f'Front/back definitions: {FRONT_TEXT}\n'
            f'Omit things that are not visible. Pixel coordinates: origin top-left, 0<=x<={w}, 0<=y<={h}.\n'
            'Image contract: exactly ONE image is supplied (the file listed below); open it with the Read tool. '
            'No other tool or file is available: do not run commands and do not crop or save copies.')


def _st(ctx):
    st = ctx.facts.get('lean')
    if st is None:
        p = dict(ctx.params.get('lean') or {})
        io = ctx.skills.io
        rg = dict(p.get('random_gate') or {})
        if rg.get('enabled', False):
            p = _random_gate(ctx, p, rg)
        import time
        st = dict(p=p, io=io, t0=time.time(), mv=Mover(io, ctx.log, p), rounds=0, attempts={}, placed=[], park_q=None, ready_q=None)
        if p.get('head_table_fix', False):
            from . import lean as _lean
            _lean.TABLE_FIX['prior'] = float(p.get('table_z_prior', .765))
        ctx.facts['lean'] = st
        jaw = {}
        for a in io.arms:
            try:
                jaw[a] = dict(span=io.jaw_span(a), stop=io.finger_stop(a), fingers=io.fingers(a).tolist())
            except Exception as exc:
                jaw[a] = str(exc)
        st['col'] = None
        if p.get('collision_check', True) and all(st['mv'].dls_ok.get(a) for a in io.arms):
            try:
                st['col'] = Collider(io, st['mv'].chain, margin=float(p.get('coll_margin', .01)),
                                     finger_margin=float(p.get('coll_finger_margin', .006)))
            except Exception as exc:
                ctx.log('collider_unavailable', error=f'{type(exc).__name__}: {exc}'[:300])
        ctx.log('lean_start', home_tcp={a: io.tcp(a).round(4).tolist() for a in io.arms},
                base={a: io.base_transform(a)[:3, 3].round(4).tolist() for a in io.arms}, jaw=jaw,
                remaining=st['mv'].remaining())
    return st


def _random_gate(ctx, p, rg):
    """RND1: pack_objects_into_box_random runs this same controller."""
    rec = dict(max_frac=float(rg.get('max_frac', .25)))
    try:
        f = ctx.perception.capture()
        rgb = np.asarray(f['rgb'])[:, :, :3].astype(float)
        h = rgb.shape[0]
        P = rgb[int(h * .2):int(h * .55):4, ::4].reshape(-1, 3)
        frac = float((np.linalg.norm(P - np.asarray(rg.get('wood', [153, 103, 82]), float), axis=1)
                      < float(rg.get('tol', 45))).mean())
        rec.update(frac=round(frac, 4), random=frac < rec['max_frac'])
    except Exception as exc:
        rec.update(random=False, error=f'{type(exc).__name__}: {exc}'[:160])
    if rec['random']:
        p = dict(p, **dict(rg.get('overrides') or {}))
        rec['overrides'] = sorted(rg.get('overrides') or {})
    ctx.log('random_gate', **rec)
    return p


def _arm_side(io, arm):
    return float(np.sign(io.base_transform(arm)[0, 3]) or 1.)


def _park_cap(p):
    return float(p.get('park_cap', .15))


def _reach_map(ctx, st):
    import time
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    t0 = time.time()
    rows = {}
    for arm in io.arms:
        base_xy = io.base_transform(arm)[:2, 3]
        for yaw in (0, 90):
            for tilt in (0, 25, 45):
                ok = []
                for x in np.arange(-.45, .46, .15):
                    for y in (-.25, -.15, -.05, .05):
                        for z in (.80, .88, .94, 1.0):
                            R = tilted(down_frame(math.radians(yaw)), base_xy, [x, y], tilt)
                            if mv.feasible(arm, pose([x, y, z], R)):
                                ok.append([round(float(x), 2), y, z])
                rows[f'{arm}_yaw{yaw}_tilt{tilt}'] = ok
    ctx.log('reach_map', seconds=round(time.time() - t0, 1), ik_calls=mv.ik_calls, rows=rows)


def _park(ctx):
    """Both arms: raise from home, then swing joint1 outward so hands and links leave the head view."""
    st = _st(ctx)
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    if p.get('reach_probe') and not st.get('reach_done'):
        st['reach_done'] = True
        _reach_map(ctx, st)
    used = 0
    try:
        if st['park_q'] is None:
            for arm in io.arms:
                T = io.tcp(arm)
                T[2, 3] += float(p.get('ready_raise', .08))
                used += mv.line(arm, T, 1)
            st['ready_q'] = {a: io.joints(a).copy() for a in io.arms}
            if (p.get('depth_scale') or {}).get('virtual_retake', False):
                _cache_wrist_views(ctx, st)
            park = {}
            for arm in io.arms:
                q0 = st['ready_q'][arm]
                best = None
                for sgn in (1., -1.):
                    q = q0.copy()
                    q[0] += sgn * float(p.get('park_swing', 1.35))
                    x = io.tcp(arm, q=q)[:3, 3]
                    score = x[0] * _arm_side(io, arm) - x[1]
                    if best is None or score > best[0]:
                        best = (score, q, x)
                park[arm] = best[1]
                ctx.log('park_choice', arm=arm, tcp=best[2].round(3).tolist(),
                        ready_tcp=io.tcp(arm)[:3, 3].round(3).tolist())
            st['park_q'] = park
        used += mv.joints_to(st['park_q'], grips={a: 1 for a in io.arms}, cap=_park_cap(p))
    except OutOfActions:
        return NodeResult(FAIL, 'reserve', dict(actions=used))
    except IKFailure as exc:
        return NodeResult(FAIL, 'park_ik', dict(diag=exc.diagnostics))
    return NodeResult(PASS, None, dict(actions=used))


def _shoe_heading(g, table_z, rec, thr):
    """Shoe front check from depth: the heel collar is the highest part of a lying shoe, the toe the lowest,
    so the toe (front) is the end away from the height peak. Flips the semantic heading when the peak sits
    clearly on its front half."""
    pts, h = g['cloud'], unit(np.asarray(g['heading'], float))
    c, L = np.asarray(g['center'], float), max(float(g['length']), .05)
    s = (pts[:, :2] - c) @ h
    z = pts[:, 2] - table_z
    keep = np.abs(s) < L / 2
    s, z = s[keep], z[keep]
    if len(z) < 50:
        return g
    top = z >= np.quantile(z, .9)
    peak = float(np.mean(s[top])) / L
    rec['shoe_peak'] = round(peak, 3)
    if peak > thr:
        rec['shoe_flipped'] = True
        g = dict(g, heading=[float(-h[0]), float(-h[1])], heading_src='heel_peak')
    return g


FRONT_ZOOM_TEXT = {
    'car': 'a toy car or toy pickup truck seen from above. FRONT = the nose: bumper/headlights at the end of the '
           'hood. The windshield sits between the hood and the roof, so the front end is on the hood side of the '
           'windshield. On a pickup truck the open, flat cargo bed is the BACK and the cab is toward the front.',
    'electric_toothbrush': 'an electric toothbrush seen from above. FRONT = the thin brush head end with the '
                           'bristles; BACK = the thick handle/base end.',
    'hammer': 'a hammer seen from above. FRONT = the metal head (the wide T-shaped end); BACK = the handle end.',
}
FRONT_ZOOM_TEXT['shoe'] = ('a shoe lying on its sole seen from above. FRONT = the toe (the rounded closed end, away '
                           'from the heel and the ankle opening/collar); BACK = the heel with the ankle opening.')
FRONT_SCHEMA = {'type': 'object', 'required': ['front']}


def _front_check(ctx, st, f, name, g, rec):
    p = st['p']
    h = unit(np.asarray(g['heading'], float))
    c = np.asarray(g['center'], float)
    cache = st.setdefault('front_cache', [])
    for nm, cc, hh in cache:
        if nm == name and np.linalg.norm(cc - c) < float(p.get('front_cache_r', .03)) and abs(float(hh @ h)) > .9:
            if float(hh @ h) < 0:
                g['heading'] = [float(hh[0]), float(hh[1])]
                g['heading_src'] = 'zoom_cached_flip'
            rec['front_check'] = 'cached'
            return g
    from PIL import Image, ImageDraw
    from .lean import project
    L = float(g.get('length', .14))
    z = float(g.get('top_local', g.get('top', .8)))
    ends = np.array([[*(c + h * L / 2), z], [*(c - h * L / 2), z]])
    px = np.asarray(project(ends, np.asarray(f['K']), np.asarray(f['T_world_camera'])), float)
    if px.shape != (2, 2) or not np.isfinite(px).all():
        rec['front_check'] = 'no_projection'
        return g
    mid, span = px.mean(0), float(np.linalg.norm(px[0] - px[1]))
    half = max(36., .5 * span + 22.)
    img = Image.fromarray(f['rgb'])
    x0, y0 = mid - half
    S = int(p.get('front_zoom_px', 400))
    k = S / (2 * half)
    crop = img.crop((int(x0), int(y0), int(x0 + 2 * half), int(y0 + 2 * half))).resize((S, S), Image.LANCZOS)
    D = ImageDraw.Draw(crop)
    d = (px[0] - px[1]) / max(span, 1e-6)
    for lab, q, sg, col in (('A', px[0], 1, (255, 40, 40)), ('B', px[1], -1, (40, 120, 255))):
        u = (q - np.array([x0, y0])) * k + sg * d * 26
        u = np.clip(u, 14, S - 14)
        D.ellipse((u[0] - 13, u[1] - 13, u[0] + 13, u[1] + 13), fill=col, outline=(255, 255, 255), width=2)
        D.text((u[0] - 4, u[1] - 7), lab, fill=(255, 255, 255))
    path = str(Path(f['directory']) / f'front_{name}.png')
    crop.save(path)
    prompt = (f'The image is a {S}x{S} px zoomed crop of a head-camera view. It shows {FRONT_ZOOM_TEXT.get(name, name)}\n'
              'Two round markers are drawn just beyond the two ends of the object: a red marker labelled "A" and a '
              'blue marker labelled "B". Decide which marked end is the object\'s FRONT. Look at the object itself '
              '(shape, windshield/hood, bristles, metal head), not at the markers.\n'
              'Return JSON {"front": "A" or "B" or "unsure", "reason": "<one short sentence>"}.\n'
              'Image contract: exactly ONE image is supplied (the file listed below); open it with the Read tool. '
              'No other tool or file is available: do not run commands and do not crop or save copies.')
    try:
        ans = ctx.agent.ask('front_check', prompt, images=[path], schema=FRONT_SCHEMA)
    except SemanticUnavailable:
        rec['front_check'] = 'unavailable'
        return g
    v = str(ans.get('front', '')).strip().upper()[:1]
    rec['front_check'] = v or 'empty'
    rec['front_reason'] = str(ans.get('reason', ''))[:160]
    if v == 'B':
        h = -h
        g['heading'] = [float(h[0]), float(h[1])]
        g['heading_src'] = 'zoom_flip'
    elif v == 'A':
        g['heading_src'] = 'zoom_keep'
    if v in ('A', 'B'):
        cache.append((name, c.copy(), h.copy()))
    return g



def _sam3_dets(ctx, f):
    """SAM3 text-prompt detections for every survey phrase on one head frame, from the shared node-local SAM3 service (agraph.local_vision, port 18891)."""
    from agraph import local_vision
    p = st_p(ctx)
    phrases = [ph for v in LS.PHRASES.values() for ph in v]
    resp = local_vision.Sam3Client().detect_raw(f['png'], phrases, keep=int(p.get('sam3_keep', 8)),
                                                min_score=float(p.get('sam3_min_score', .01)))
    shape = np.asarray(f['depth']).shape[:2]
    out = {ph: [] for ph in phrases}
    for d in resp['dets']:
        out.setdefault(d['phrase'], []).append((float(d['score']), local_vision.decode_det(d, shape)))
    for ph in out:
        out[ph].sort(key=lambda x: -x[0])
    return out


def _size_rescue_cfg(p, f=None, table_z=None):
    sr = dict(p.get('size_rescue') or {})
    if not sr.get('enabled', False):
        return None
    cfg = dict(min_score=float(sr.get('min_score', .7)), L_max=float(sr.get('L_max', .26)),
               W_gain=float(sr.get('W_gain', 1.5)), H={k: tuple(v) for k, v in sr['H'].items()},
               L_cap={k: float(v) for k, v in sr['L_cap'].items()})
    if sr.get('plane', False) and f is not None:
        from agraph.vendor.perception_geometry import backproject
        T = np.asarray(f['T_world_camera'], float)
        C = T[:3, 3]

        def plane_cloud(mask, dz):
            m = np.asarray(mask, bool)
            r = backproject(np.ones(m.shape, np.float32), np.asarray(f['K']), T, m) - C
            lam = (float(table_z) + dz - C[2]) / r[:, 2]
            return C + r * lam[:, None]
        cfg.update(plane_cloud=plane_cloud, H_mid={k: .5 * (v[0] + v[1]) for k, v in sr['H'].items()},
                   geom_min_score=float(sr.get('geom_min_score', .85)))
    return cfg


def st_p(ctx):
    return _st(ctx)['p']

def _frame(ctx, st, stage):
    f = ctx.perception._new_frame(stage)
    ds = dict(st['p'].get('depth_scale') or {})
    if not ds.get('enabled', False):
        return f
    try:
        s, n = _narrow_scale(f, ds)
        f['depth'] = np.asarray(f['depth'], np.float32) * np.float32(s)
        f['depth_scale'] = s
        ctx.log('depth_scale', stage=stage, frame=f['frame'], scale=round(s, 5), points=n)
    except Exception as exc:
        ctx.log('depth_scale', stage=stage, frame=f.get('frame'), error=f'{type(exc).__name__}: {exc}'[:160])
        if ds.get('virtual_retake', False) and _virtual_retake(ctx, st, f, ds, stage):
            return f
        if ds.get('ready_retake', False) and _ready_retake(ctx, st, f, ds, stage):
            return f
        if ds.get('wide_fallback', False):
            _wide_scale(ctx, f, ds, stage)
    return f


def _narrow_scale(f, ds):
    """Depth scale that puts the table pixels on the known table plane (+-3 cm window); (scale, points)."""
    z0 = float(ds.get('table_z', .766))
    T = np.asarray(f['T_world_camera'], float)
    P = frame_cloud(f, stride=2)
    P = P[np.isfinite(P).all(1)]
    dz = P[:, 2] - T[2, 3]
    sel = (np.abs(P[:, 0]) < .55) & (P[:, 1] > -.32) & (P[:, 1] < .12) & (np.abs(P[:, 2] - z0) < .03) & (dz < -.05)
    s = 1.
    for band in (.02, .008):
        k = sel & (np.abs(T[2, 3] + s * dz - z0) < band)
        if k.sum() < int(ds.get('min_points', 2000)):
            raise ValueError(f'too few table points ({int(k.sum())})')
        s = float(np.median((z0 - T[2, 3]) / dz[k]))
    if abs(s - 1.) > float(ds.get('max_dev', .04)):
        raise ValueError(f'scale {s:.4f} out of range')
    return s, int(k.sum())


def _cache_wrist_views(ctx, st):
    try:
        md = getattr(ctx.perception.capture, 'model_depth', None)
        if md is None:
            raise RuntimeError('no model-depth rig')
        md.frame('cam_head')
        st['wrist_cache'] = {c: dict(rgb=np.asarray(md.frames[c]['rgb'], np.uint8).copy(), K=np.asarray(md.frames[c]['K'], float).copy(),
                                     T=np.asarray(md.frames[c]['T_world_camera'], float).copy())
                             for c in ('cam_left_wrist', 'cam_right_wrist')}
        ctx.log('wrist_cache', ok=True, at_action=int(st['io'].action_count))
    except Exception as exc:
        ctx.log('wrist_cache', ok=False, error=f'{type(exc).__name__}: {exc}'[:160])


def _virtual_retake(ctx, st, f, ds, stage):
    cache = st.get('wrist_cache')
    md = getattr(ctx.perception.capture, 'model_depth', None)
    if not cache or md is None or st.get('vretake_off'):
        return False
    rec = dict(stage=stage, frame=f.get('frame'))
    try:
        cams = ('cam_left_wrist', 'cam_right_wrist')
        images = [np.asarray(f['rgb'], np.uint8)] + [cache[c]['rgb'] for c in cams]
        Ks = [np.asarray(f['K'], float)] + [cache[c]['K'] for c in cams]
        Ts = [np.asarray(f['T_world_camera'], float) @ md.USD_TO_CV] + [cache[c]['T'] @ md.USD_TO_CV for c in cams]
        depth = md.client.predict_views(images, Ks, Ts)
        d0 = np.asarray(depth[0], np.float32)
        s, n = _narrow_scale(dict(f, depth=d0), ds)
        f['depth'] = d0 * np.float32(s)
        f['depth_scale'] = s
        rec.update(ok=True, scale=round(s, 5), points=n)
    except Exception as exc:
        rec.update(ok=False, error=f'{type(exc).__name__}: {exc}'[:160])
        st['vretake_fail'] = st.get('vretake_fail', 0) + 1
        if st['vretake_fail'] >= 2:
            st['vretake_off'] = True
    ctx.log('virtual_retake', **rec)
    return bool(rec.get('ok'))


def _ready_retake(ctx, st, f, ds, stage):
    io, mv = ctx.skills.io, st['mv']
    if st.get('ready_q') is None or st.get('retake_off') or any(float(io.g[a]) < .5 for a in io.arms):
        return False
    q0 = {a: np.asarray(io.joints(a), float).copy() for a in io.arms}
    if max(float(np.abs(q0[a] - st['ready_q'][a]).max()) for a in io.arms) < .05:
        return False
    rec = dict(stage=stage, frame=f.get('frame'))
    used = 0
    try:
        used += mv.joints_to(st['ready_q'], grips={a: 1 for a in io.arms}, cap=_park_cap(st['p']), settle=2) or 0
        f2 = ctx.perception._new_frame(f'{stage}_ready')
        rec['frame2'] = f2['frame']
        s, n = _narrow_scale(f2, ds)
        from scipy import ndimage
        A, B = np.asarray(f['rgb'], np.int16), np.asarray(f2['rgb'], np.int16)
        arm = ndimage.binary_dilation(np.abs(A - B).max(2) > int(ds.get('retake_rgb_diff', 30)),
                                      iterations=int(ds.get('retake_dilate', 4)))
        d0, d2 = np.asarray(f['depth'], np.float32), np.asarray(f2['depth'], np.float32) * np.float32(s)
        ok = (~arm) & np.isfinite(d0) & np.isfinite(d2) & (d0 > .05) & (d2 > .05)
        r = float(np.median(d2[ok] / d0[ok])) if ok.sum() > 500 else s
        f['depth'] = np.where(arm, d0 * np.float32(r), d2).astype(np.float32)
        f['depth_scale'] = s
        rec.update(scale=round(s, 5), points=n, arm_px=int(arm.sum()), arm_ratio=round(r, 4), ok=True)
    except OutOfActions:
        raise
    except Exception as exc:
        rec.update(ok=False, error=f'{type(exc).__name__}: {exc}'[:160])
        st['retake_off'] = True
    try:
        used += mv.joints_to(q0, grips={a: 1 for a in io.arms}, cap=_park_cap(st['p']), settle=2) or 0
    except Exception as exc:
        rec['back_error'] = f'{type(exc).__name__}: {exc}'[:120]
    rec['actions'] = used
    ctx.perception._last = f
    ctx.perception.last_views[f.get('camera', 'cam_head')] = f
    ctx.log('ready_retake', **rec)
    return bool(rec.get('ok'))


def _wide_scale(ctx, f, ds, stage):
    try:
        z0 = float(ds.get('table_z', .766))
        depth = np.asarray(f['depth'], np.float32)
        T = np.asarray(f['T_world_camera'], float)
        P = frame_cloud(f, stride=2)
        P = P[np.isfinite(P).all(1)]
        dz = P[:, 2] - T[2, 3]
        P, dz = P[dz < -.05], dz[dz < -.05]
        r = (z0 - T[2, 3]) / dz
        X = T[0, 3] + (P[:, 0] - T[0, 3]) * r
        Y = T[1, 3] + (P[:, 1] - T[1, 3]) * r
        sel = (np.abs(X) < .55) & (Y > -.32) & (Y < .12)
        lo, hi = ds.get('wide_range', [.65, 1.4])
        hist, edges = np.histogram(r[sel], bins=np.arange(lo, hi, .005))
        i = int(np.argmax(hist))
        s = float((edges[i] + edges[i + 1]) / 2)
        for band in (.03, .02, .008):
            k = sel & (np.abs(T[2, 3] + s * dz - z0) < band)
            if k.sum() < int(ds.get('min_points', 2000)):
                raise ValueError(f'too few table points ({int(k.sum())})')
            s = float(np.median((z0 - T[2, 3]) / dz[k]))
        f['depth'] = depth * np.float32(s)
        f['depth_scale'] = s
        ctx.log('depth_scale', stage=stage, frame=f['frame'], scale=round(s, 5), points=int(k.sum()), wide=True)
    except Exception as exc:
        ctx.log('depth_scale', stage=stage, frame=f.get('frame'), error=f'wide {type(exc).__name__}: {exc}'[:160])


def _rgb_heading(f, mask, name, g, hinfo, z_ref, suffix=''):
    """Model depth: front/back from the colour profile along the depth axis (localsurvey.heading_rgb); the depth
    template result stays in hinfo['depth'] for the log. Any failure keeps the depth template heading."""
    try:
        from agraph.vendor.perception_geometry import backproject
        depth = np.asarray(f['depth'], float).squeeze()
        good = np.asarray(mask, bool) & np.isfinite(depth) & (depth > .015) & (depth < 20)
        pts = backproject(depth, np.asarray(f['K']), np.asarray(f['T_world_camera']), good)
        pts, rgb = LS.above_table(pts, np.asarray(f['rgb'])[good].astype(float), z_ref)
        if len(pts) < 40:
            raise ValueError(f'too few points ({len(pts)})')
        h, info = LS.heading_rgb(name, pts, rgb)
        info['depth'] = dict(hinfo)
        hinfo.clear(); hinfo.update(info)
        g['heading'], g['heading_src'] = h, 'rgb_template' + suffix
    except Exception as exc:
        hinfo['rgb_error'] = f'{type(exc).__name__}: {exc}'[:120]


def _car_rtemplate(f, mask, g, hinfo, rc, z_ref):
    if 'rgb_error' not in hinfo:
        if hinfo.get('cue') not in ('rgb', 'rgb_dark'):
            return
        d = min(float(hinfo.get('d_fwd', 0.)), float(hinfo.get('d_rev', 0.)))
        if d <= float(rc.get('min_dist', 40.)) or float(hinfo.get('margin', 1.)) >= float(rc.get('max_margin', .05)):
            return
    try:
        from agraph.vendor.perception_geometry import backproject
        m = np.asarray(mask, bool)
        T = np.asarray(f['T_world_camera'], float)
        P1 = backproject(np.ones(m.shape, np.float32), np.asarray(f['K']), T, m)
        C = T[:3, 3]
        r = P1 - C
        lam = (float(z_ref) + float(rc.get('plane_dz', .02)) - C[2]) / r[:, 2]
        xy = (C + r * lam[:, None])[:, :2]
        if len(xy) < 60:
            raise ValueError(f'too few pixels ({len(xy)})')
        h, info = LS.heading_rcar(xy, np.asarray(f['rgb'])[m].astype(float))
        hinfo['rcar'] = info
        if info['margin'] < float(rc.get('min_margin', .03)):
            return
        a = unit(np.asarray(g['axis'], float)[:2])
        h = a if float(a @ np.asarray(h)) >= 0 else -a
        g['heading'] = [float(h[0]), float(h[1])]
        g['heading_src'] = str(g.get('heading_src', '')) + '+rcar'
        hinfo['cue'] = 'rcar'
    except Exception as exc:
        hinfo['rcar'] = f'{type(exc).__name__}: {exc}'[:120]


def _car_windshield(f, mask, g, hinfo, cw):
    if hinfo.get('cue') not in ('rgb', 'rgb_dark'):
        return
    d = min(float(hinfo.get('d_fwd', 0.)), float(hinfo.get('d_rev', 0.)))
    if d <= float(cw.get('min_dist', 40.)) or float(hinfo.get('margin', 1.)) >= float(cw.get('max_margin', .05)):
        return
    try:
        from agraph import local_vision
        from agraph.vendor.perception_geometry import project
        m = np.asarray(mask, bool)
        ys, xs = np.nonzero(m)
        cm = np.array([xs.mean(), ys.mean()])
        pad = float(cw.get('pad_px', 30))
        crop = [float(xs.min() - pad), float(ys.min() - pad), float(xs.max() + pad), float(ys.max() + pad)]
        resp = local_vision.Sam3Client().detect_raw(f['png'], [dict(phrase='windshield', crop=crop)], keep=3,
                                                     min_score=float(cw.get('min_score', .2)))
        best = None
        for det in sorted(resp['dets'], key=lambda r: -r['score']):
            w = local_vision.decode_det(det, m.shape)
            n = int(w.sum())
            if n < 15 or n > .6 * m.sum() or (w & m).sum() < .5 * n:
                continue
            best = (float(det['score']), w)
            break
        if best is None:
            hinfo['windshield'] = 'none'
            return
        wy, wx = np.nonzero(best[1])
        a = unit(np.asarray(g['axis'], float)[:2])
        c3 = np.array([*g['center'], float(g.get('top_local', g.get('top', .8)))])
        px = project(np.array([c3, c3 + np.r_[a, 0.] * .05]), np.asarray(f['K']), np.asarray(f['T_world_camera']))
        gi = px[1] - px[0]
        gi = gi / max(float(np.linalg.norm(gi)), 1e-6)
        off = float((np.array([wx.mean(), wy.mean()]) - cm) @ gi)
        hinfo['windshield'] = dict(score=round(best[0], 3), off_px=round(off, 1), template=list(np.round(g['heading'], 3)))
        if abs(off) >= float(cw.get('min_off_px', 1.)):
            h = a if off > 0 else -a
            g['heading'] = [float(h[0]), float(h[1])]
            g['heading_src'] = str(g.get('heading_src', '')) + '+windshield'
            hinfo['cue'] = 'windshield'
    except Exception as exc:
        hinfo['windshield'] = f'{type(exc).__name__}: {exc}'[:120]


def _box_prior(ctx, g, f, table_z, bp, prev=None):
    rec = dict(meas_center=np.round(g['center'], 3).tolist(), meas_L=round(float(g['length']), 3),
               meas_W=round(float(g['width']), 3), meas_rim=round(float(g['rim_z']), 3), meas_note=g['note'])
    h0, htol = float(bp.get('height', .109)), float(bp.get('height_tol', .006))
    g['rim_z'] = float(np.clip(g['rim_z'], table_z + h0 - htol, table_z + float(bp.get('height_hi', h0 + htol))))
    L, W = float(bp.get('length', .196)), float(bp.get('width', .17))
    try:
        cloud = ctx.perception.exclude(frame_cloud(f, stride=2))
        gc, gu, n_in, n_all, frac = fit_box_rect(cloud, table_z, g['rim_z'], L, W, g['center'], g['long_axis'],
                                                  search=float(bp.get('search', .12)), ang_deg=float(bp.get('ang', 30.)),
                                                  band=float(bp.get('band', .01)))
        rec.update(fit_center=np.round(gc, 3).tolist(), fit_axis=np.round(gu, 3).tolist(), inliers=n_in, frac=round(frac, 3))
        ws = dict(bp.get('world_seed') or {})
        if ws.get('enabled', False):
            ref = np.array([-1., 0.]) if prev is None else np.asarray(prev['long_axis'], float)
            dev = math.degrees(math.acos(min(1., abs(float(np.asarray(gu) @ ref)))))
            rec['seed_dev'] = round(dev, 1)
            if prev is None:
                wc, wu, w_in, _, wfrac = fit_box_rect(cloud, table_z, g['rim_z'], L, W, g['center'], ref,
                                                      search=float(bp.get('search', .12)),
                                                      ang_deg=float(ws.get('ang', 36.)), band=float(bp.get('band', .01)))
                rec.update(world_center=np.round(wc, 3).tolist(), world_axis=np.round(wu, 3).tolist(), world_frac=round(wfrac, 3))
                if dev > float(ws.get('max_dev', 40.)) or wfrac > frac + float(ws.get('margin', .02)):
                    gc, gu, n_in, frac = wc, wu, w_in, wfrac
                    rec['seed'] = 'world'
            elif dev > float(ws.get('max_dev_tracked', 45.)):
                frac = -1.
                rec['seed'] = 'mask_rejected'
        if prev is not None and bp.get('track_seed', False):
            tc, tu, t_in, _, tfrac = fit_box_rect(cloud, table_z, g['rim_z'], L, W, prev['center'], prev['long_axis'],
                                                  search=float(bp.get('track_search', .08)),
                                                  ang_deg=float(bp.get('track_ang', 20.)), band=float(bp.get('band', .01)))
            rec.update(track_center=np.round(tc, 3).tolist(), track_frac=round(tfrac, 3))
            if tfrac >= float(bp.get('min_frac', .4)) and tfrac + float(bp.get('track_margin', .05)) >= frac:
                gc, gu, n_in, frac = tc, tu, t_in, tfrac
                rec['seed'] = 'tracked'
        if frac >= float(bp.get('min_frac', .4)):
            g.update(center=list(gc), long_axis=list(gu), short_axis=[-gu[1], gu[0]], length=L, width=W, note='measured')
            rec['adopted'] = True
    except Exception as exc:
        rec['error'] = f'{type(exc).__name__}: {exc}'[:200]
    if not rec.get('adopted') and prev is not None and bp.get('keep_tracked', False):
        g.update(center=list(prev['center']), long_axis=list(prev['long_axis']), short_axis=list(prev['short_axis']),
                 length=L, width=W, note='measured')
        rec['kept_tracked'] = True
    if prev is not None and (rec.get('kept_tracked') or rec.get('seed') == 'tracked') and prev.get('cloud') is not None:
        u0, u1 = np.asarray(prev['long_axis'], float), np.asarray(g['long_axis'], float)
        u1 = u1 if float(u0 @ u1) >= 0 else -u1
        ang = math.atan2(u1[1], u1[0]) - math.atan2(u0[1], u0[0])
        Rz = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        cl = np.asarray(prev['cloud'], float).copy()
        cl[:, :2] = (cl[:, :2] - np.asarray(prev['center'], float)) @ Rz.T + np.asarray(g['center'], float)
        g['cloud'] = cl
    ctx.log('box_prior', **rec)


def _survey(ctx):
    st = _st(ctx)
    p, mv = st['p'], st['mv']
    fix_only = False
    if st['rounds'] >= int(p.get('max_rounds', 3)) + st.get('push_breaks', 0):
        fp = dict(p.get('fix_axis') or {})
        if not (fp.get('enabled', False) and fp.get('extra_round', True) and not st.get('fix_round')):
            return NodeResult(FAIL, 'round_cap', {})
        st['fix_round'] = fix_only = True
    import time
    if time.time() - st['t0'] > float(p.get('controller_seconds', 1900)):
        return NodeResult(FAIL, 'controller_time_cap', {})
    if mv.remaining() < mv.reserve + int(p.get('min_actions_per_object', 110)):
        return NodeResult(FAIL, 'reserve', dict(remaining=mv.remaining()))
    perc = ctx.perception
    f = _frame(ctx, st, f'survey_{st["rounds"]}')
    h, w = f['depth'].shape
    dets = None
    for attempt in range(1 + int(p.get('survey_retries', 1))):
        try:
            dets = _sam3_dets(ctx, f)
            break
        except Exception as exc:
            ctx.log('sam3_retry', attempt=attempt, error=f'{type(exc).__name__}: {exc}'[:300])
    if dets is None:
        return NodeResult(UNKNOWN, 'sam3_unavailable', {})
    st['rounds'] += 1
    st['acted_since_survey'] = False
    table_z, tsrc = table_height(f, float(p.get('table_z_prior', .765)))
    cloud_of = lambda m: perc.exclude(frame_cloud(f, m))
    bp = dict(p.get('box_prior') or {})
    box_cloud_of = None
    if bp.get('erode_px', 0):
        from scipy import ndimage
        box_cloud_of = lambda m: perc.exclude(frame_cloud(f, ndimage.binary_erosion(m, iterations=int(bp['erode_px']))))
    box_geom = box_geometry
    if p.get('box_body_band'):
        band = tuple(float(x) for x in p['box_body_band'])
        box_geom = lambda cl, tz: box_geometry(cl, tz, band)
    obj_geom = object_geometry
    if dict(p.get('local_geom') or {}).get('enabled', False):
        obj_geom = _local_geom_fn(st, f, perc, dict(p['local_geom']), ctx)
    ib = dict(p.get('inbox_defer') or {})
    f21_ib = False
    if not ib.get('enabled', False) and _f21(st, 'inbox_defer'):
        ib = dict(_f21(st, 'inbox_defer'))
        f21_ib = True
    defer = None
    if ib.get('enabled', False):
        defer = dict(classes=[n for n in LS.SIZE if n not in st.get('released', set())],
                     max_score=float(ib.get('max_score', .3)))
        if ib.get('released_strong') is not None:
            defer['strong'] = {n: float(ib['released_strong']) for n in st.get('released', set())}
            defer['classes'] = list(LS.SIZE)
    gbox, taken, glog = LS.ground(dets, cloud_of, table_z, box_geom, obj_geom,
                                  max_cands=int(p.get('sam3_max_cands', 8)), box_cloud_of=box_cloud_of, defer=defer,
                                  rescue=_size_rescue_cfg(p, f, table_z))
    if gbox is not None and bp.get('enabled', False):
        _box_prior(ctx, gbox[1], f, table_z, bp, prev=st.get('box'))
        if bp.get('rewhere', False):
            for name in list(taken):
                c_, g_, w_ = taken[name]
                w2 = LS.where_of(g_, gbox[1], table_z)
                if w2 != w_ and (w2 == 'in_box' or bp.get('rewhere') != 'to_in_box'):
                    ctx.log('rewhere', name=name, old=w_, new=w2, center=np.round(g_['center'], 3).tolist())
                    taken[name] = (c_, g_, w2)
    if f21_ib:
        hit = [r for r in glog.get('rejected', []) if r[2] == 'inbox_defer']
        if hit:
            ctx.log('f21_inbox_defer', deferred=hit, taken={n: (round(c_['score'], 3), w_) for n, (c_, g_, w_) in taken.items()})
    out, report = {}, []
    if gbox is not None:
        c, g = gbox
        rec = dict(name='box', where='table', sam3=round(c['score'], 3), phrase=c['phrase'], mask_px=int(c['mask'].sum()))
        rec.update({k: v for k, v in g.items() if k != 'cloud'})
        g['where'] = 'table'
        out['box'] = g
        report.append(rec)
    for name, (c, g, where) in taken.items():
        rec = dict(name=name, where=where, sam3=round(c['score'], 3), phrase=c['phrase'], n_phrases=c['n'],
                   mask_px=int(c['mask'].sum()))
        try:
            L_min = float(dict(p.get('length_floor', {})).get(name, 0.))
            if g['length'] < L_min:
                rec['length_raw'] = round(float(g['length']), 3)
                g['length_raw'] = rec['length_raw']
                g['length'] = L_min
            if where == 'table':
                rgb = f['rgb'][c['mask']].astype(float)
                g['heading'], hinfo = LS.heading(name, g['cloud'], rgb, table_z)
                g['heading_src'] = 'depth_template'
                if name in p.get('rgb_heading', []):
                    _rgb_heading(f, c['mask'], name, g, hinfo, table_z)
                if name == 'car' and dict(p.get('car_rtemplate') or {}).get('enabled', False):
                    _car_rtemplate(f, c['mask'], g, hinfo, p['car_rtemplate'], table_z)
                if name == 'car' and dict(p.get('car_windshield') or {}).get('enabled', False):
                    _car_windshield(f, c['mask'], g, hinfo, p['car_windshield'])
                rec['head'] = hinfo
                try:
                    st.setdefault('f21_head', {})[name] = dict(margin=hinfo.get('margin'), cue=hinfo.get('cue'),
                                                               src=g.get('heading_src'))
                except Exception:
                    pass
                af = dict(p.get('api_front') or {})
                if af.get('enabled', False) and name in af.get('names', []):
                    hs = str(g.get('heading_src', ''))
                    m = (hinfo.get('rcar') or {}).get('margin') if 'rcar' in hs else hinfo.get('margin')
                    if m is not None and float(m) < float(af.get('max_margin', .06)):
                        try:
                            g = _front_check(ctx, st, f, name, g, rec)
                        except Exception as exc:
                            rec['front_check'] = f'error {type(exc).__name__}'
                        rec['api_front_margin'] = round(float(m), 3)
                        ctx.log('api_front', name=name, margin=round(float(m), 3), verdict=rec.get('front_check'),
                                heading=np.round(g['heading'], 3).tolist())
            elif where == 'in_box' and dict(p.get('fix_axis') or {}).get('enabled', False) and len(g['cloud']) > 30:
                try:
                    rgb = f['rgb'][c['mask']].astype(float)
                    z_ref = float(np.quantile(np.asarray(g['cloud'])[:, 2], .02)) - .003
                    g['heading'], hinfo = LS.heading(name, g['cloud'], rgb, z_ref)
                    g['heading_src'] = 'depth_template_inbox'
                    if name in p.get('rgb_heading', []):
                        _rgb_heading(f, c['mask'], name, g, hinfo, z_ref, '_inbox')
                    if name == 'car' and dict(p.get('car_rtemplate') or {}).get('enabled', False):
                        _car_rtemplate(f, c['mask'], g, hinfo, p['car_rtemplate'], z_ref)
                    if name == 'car' and dict(p.get('car_windshield') or {}).get('enabled', False):
                        _car_windshield(f, c['mask'], g, hinfo, p['car_windshield'])
                    rec['head'] = hinfo
                except Exception as exc:
                    rec['head_error'] = f'{type(exc).__name__}: {exc}'
                if name == 'shoe' and p.get('shoe_heel_check', False):
                    g = _shoe_heading(g, table_z, rec, float(p.get('shoe_peak_frac', .06)))
            if name in p.get('com_grasp', []) and g.get('heading') is not None:
                cs = _com_shift(g, table_z)
                if cs is not None:
                    g['com_shift'] = cs
            rec.update({k: v for k, v in g.items() if k != 'cloud'})
            g['where'] = where
            out[name] = g
        except Exception as exc:
            rec['error'] = f'{type(exc).__name__}: {exc}'
        report.append(rec)
    items = report
    ctx.log('survey', frame=f['frame'], table_z=table_z, table_src=tsrc, table_dz=f.get('_dz'), items=report, ground=glog)
    if 'box' in out:
        old = st.get('box')
        if old is None or np.linalg.norm(np.asarray(old['center']) - np.asarray(out['box']['center'])) > .01 or \
                abs(old['rim_z'] - out['box']['rim_z']) > .01 or float(np.asarray(old['long_axis']) @ np.asarray(out['box']['long_axis'])) < .995:
            st['end_memo'] = {}
        st['box'] = out['box']
        _set_obstacles(st)
    st['table_z'] = table_z
    st['f21_table'] = {n: o for n, o in out.items() if n != 'box' and o.get('where') == 'table'}
    order = list(p.get('order', ['shoe', 'car', 'hammer', 'electric_toothbrush']))
    cap = int(p.get('max_attempts_per_object', 2))
    xa = dict(p.get('extra_attempt') or {})
    if xa.get('enabled', False) and mv.remaining() >= mv.reserve + int(xa.get('min_remaining', 250)):
        cap += int(xa.get('extra', 1))
    f21_ma = _f21(st, 'more_attempts')
    if f21_ma and mv.remaining() >= mv.reserve + int(f21_ma.get('min_remaining', 300)):
        extra_for = [n for n in order if n in out and out[n].get('where') == 'table' and out[n].get('heading') is not None
                     and cap <= st['attempts'].get(n, 0) < cap + int(f21_ma.get('extra', 1))]
        if extra_for:
            ctx.log('f21_more_attempts', names=extra_for, cap=cap, remaining=mv.remaining())
        cap += int(f21_ma.get('extra', 1))
    todo = [n for n in order if n in out and out[n].get('where') == 'table' and out[n].get('heading') is not None
            and st['attempts'].get(n, 0) < cap]
    st['todo'] = [] if fix_only else [(n, out[n]) for n in todo]
    if 'box' not in st:
        return NodeResult(UNKNOWN, 'box_not_observed', dict(items=len(items)))
    if not st['todo'] and 'box' in st:
        fix = _fix_targets(st, out)
        for _, _, n, g in fix:
            if n in p.get('front_check', []):
                rec = next((r for r in report if r['name'] == n), {})
                _front_check(ctx, st, f, n, g, rec)
                ctx.log('fix_front', name=n, front_check=rec.get('front_check'), heading=np.round(g['heading'], 3).tolist())
        st['fix_todo'] = [(n, g) for _, _, n, g in fix]
        if fix:
            ctx.log('fix_targets', items=[(n, round(a, 1), round(t, 3)) for a, t, n, _ in fix])
            return NodeResult(PASS, None, dict(fix=[n for _, _, n, _ in fix]))
    if not st['todo']:
        return NodeResult(FAIL, 'nothing_left', dict(items=[(r['name'], r.get('where')) for r in report]))
    return NodeResult(PASS, None, dict(todo=todo, table_z=table_z))


def _box_axes(st):
    box = st['box']
    c, u, v = np.asarray(box['center'], float), np.asarray(box['long_axis'], float), np.asarray(box['short_axis'], float)
    front = v if v[1] < 0 else -v
    return c, u, front


def _set_obstacles(st):
    if st.get('col') is not None and st.get('box') is not None:
        box, extra = st['box'], None
        fo = dict(st['p'].get('flap_outside') or {})
        pts = np.asarray(box.get('cloud') if box.get('cloud') is not None else np.zeros((0, 3)), float)
        if fo.get('enabled', False) and len(pts):
            c, u, front = _box_axes(st)
            rel = pts[:, :2] - c
            m = float(fo.get('margin', .012))
            out = (np.abs(rel @ u) > .5 * float(box['length']) + m) | (np.abs(rel @ front) > .5 * float(box['width']) + m)
            extra = pts[out & (pts[:, 2] > float(st.get('table_z', st['p'].get('table_z_prior', .765))) + float(fo.get('min_h', .03)))]
            extra = np.vstack([extra + np.array([0., 0., float(dz)]) for dz in fo.get('lift', [0.])])
            st['n_flap_outside'] = int(len(extra))
        st['col'].set_obstacles(box.get('cloud'), flap_z=float(box['rim_z']) + .005, flap_extra=extra)
        ls = dict(st['p'].get('link_solid') or {})
        if ls.get('enabled', False):
            c, u, front = _box_axes(st)
            hl = .5 * float(box['length']) + float(ls.get('pad', .01))
            hw = .5 * float(box['width']) + float(ls.get('pad', .01))
            tz = float(st.get('table_z', st['p'].get('table_z_prior', .765)))
            above = float(ls.get('above_rim', .05))
            if ls.get('to_top', False) and box.get('top_z') is not None:
                above = max(above, min(float(box['top_z']) - float(box['rim_z']) + float(ls.get('top_pad', .01)),
                                       float(ls.get('max_above_rim', .11))))
            zs = np.arange(tz + .02, float(box['rim_z']) + above + 1e-9, .01)
            ring = [c + u * a + front * b for a in np.arange(-hl, hl + 1e-9, .01) for b in (-hw, hw)] + \
                   [c + u * a + front * b for b in np.arange(-hw, hw + 1e-9, .01) for a in (-hl, hl)]
            pts = np.array([[q[0], q[1], z] for q in ring for z in zs], float)
            st['col'].set_link_solid(pts, links=tuple(ls.get('links', ['link2', 'link3'])))


def _f21_relax_hits(st, arm, S):
    col = st.get('col')
    if not st.get('coll_relax') or col is None or col.tree is None or \
            not (st['p'].get('f21_relook_log', False) or _f21(st, 'relax_guard')):
        return None
    gm = float(st['p'].get('coll_grasp_margin', .008))
    out = {}
    try:
        for lab in ('prehover', 'hover', 'grasp', 'lift'):
            best = None
            for q in S.get(lab, []):
                h = col.hits(arm, q, finger=.044, fingers=True, palm=True, margin=gm, hand_flaps_only=True)
                if h and (best is None or sum(h.values()) > sum(best.values())):
                    best = h
            if best:
                out[lab] = best
    except Exception as exc:
        out['error'] = f'{type(exc).__name__}: {exc}'[:100]
    return out


def _path_hits(st, arm, segs):
    """segs: [(label, [q...], finger_value or None (fingers not checked), palm_on)]. First colliding
    (label, piece, hits) or None. No collider: None."""
    col = st.get('col')
    if col is None or col.tree is None:
        return None
    need = int(st['p'].get('coll_min_hits', 2))
    gm = float(st['p'].get('coll_grasp_margin', .008))
    sw = _f21(st, 'solid_wrist')
    if sw and getattr(col, 'tree_solid', None) is not None:
        base_links = tuple(col.solid_links)
        try:
            col.solid_links = base_links + tuple(x for x in sw.get('links', ['link4', 'link5']) if x not in base_links)
            pick = [x for x in segs if x[0] in ('prehover', 'hover', 'grasp', 'lift')]
            hit = _path_hits0(st, arm, pick, col, need, gm)
        finally:
            col.solid_links = base_links
        if hit is not None:
            st['f21_sw_rejects'] = st.get('f21_sw_rejects', 0) + 1
            return hit
        segs = [x for x in segs if x[0] not in ('prehover', 'hover', 'grasp', 'lift')]
    return _path_hits0(st, arm, segs, col, need, gm)


def _path_hits0(st, arm, segs, col, need, gm):
    for label, qs, finger, palm in segs:
        mg = gm if label in ('hover', 'grasp', 'lift') else None
        if mg is not None and st.get('coll_relax'):
            rg = _f21(st, 'relax_guard')
            if rg:
                for k, q in enumerate(qs):
                    h = col.hits(arm, q, fingers=False, palm=palm, margin=mg, hand_flaps_only=True)
                    if sum(h.values()) >= int(rg.get('min_hits', need)):
                        return label, k, h
            continue
        pw = float(st['p'].get('palm_wall_margin', 0.)) if mg is not None else 0.
        for k, q in enumerate(qs):
            h = col.hits(arm, q, finger=.044 if finger is None else finger, fingers=finger is not None, palm=palm,
                         margin=mg, hand_flaps_only=mg is not None)
            if sum(h.values()) >= need:
                return label, k, h
            if pw > 0 and palm:
                h2 = col.hits(arm, q, fingers=False, palm=True, links=False, margin=pw)
                if h2.get('palm', 0) >= int(st['p'].get('palm_wall_min_hits', 3)):
                    return label, k, dict(palm_wall=h2['palm'])
    return None


def _joint_samples(q0, q1, n=6):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    return [q0 + (q1 - q0) * t for t in np.linspace(0, 1, n)[1:]]


def _com_shift(g, table_z, cell=.005):
    """Centre of mass along the heading (m from the measured centre) for a uniform-density object, from its
    top-view cloud: every 5 mm column counts with its height above the table. None if too few cells."""
    pts = np.asarray(g['cloud'], float)
    h = unit(np.asarray(g['heading'], float))
    rel = pts[:, :2] - np.asarray(g['center'], float)
    sa, sp, z = rel @ h, rel @ np.array([-h[1], h[0]]), pts[:, 2] - table_z
    L = float(g.get('length', .15))
    ok = (np.abs(sa) < .5 * L + .01) & (z > .002)
    if ok.sum() < 40:
        return None
    ia, ip = np.floor(sa[ok] / cell).astype(int), np.floor(sp[ok] / cell).astype(int)
    cols = {}
    for a, b, zz in zip(ia, ip, z[ok]):
        k = (int(a), int(b))
        cols[k] = max(cols.get(k, 0.), float(zz))
    if len(cols) < 15:
        return None
    ka = np.array([k[0] for k in cols], float)
    hz = np.array(list(cols.values()), float)
    return float(((ka + .5) * cell * hz).sum() / hz.sum())


def _base_shift(st, name, g=None):
    """Default grasp offset along the heading: the measured uniform-density centre of mass for objects that
    pitch in the pinch (hammer: a grasp off the CoM lets the handle swing down), else the class constant."""
    p = st['p']
    if g is not None and g.get('com_shift') is not None and name in p.get('com_grasp', []):
        L = float(g.get('length', .15))
        lim = max(0., .5 * L - float(p.get('shift_end_keep', .03)))
        cs = float(g['com_shift']) + float(dict(p.get('com_bias', {})).get(name, 0.))
        return float(np.clip(cs, -lim, lim))
    return float(dict(p.get('grasp_shift_by', {})).get(name, 0.))


def _grasp_shifts(st, name, L, g=None):
    """Grasp point offsets along the object axis (m, signed along heading): default first, then the
    alternatives used only when the default grasp collides with the box."""
    p = st['p']
    base = _base_shift(st, name, g)
    lim = max(0., .5 * L - float(p.get('shift_end_keep', .03)))
    out = [base]
    for d in p.get('coll_shifts', [.03, -.03, .055, -.055]):
        x = base + float(d)
        if abs(x) <= lim + 1e-9:
            out.append(x)
    return out


def _box_end(st, base_xy, yf, hang, L, w, tilt, sv, su, extra=0.):
    """Low side-entry box end for the OBJECT centre: entry point just outside the near (robot-side) wall,
    the release point (box centre shifted ``sv`` toward the robot and ``su`` along the long axis toward the
    arm), the slide height z_low (object bottom ``wall_margin`` above the rim) and the release height (object
    bottom ``release_below_rim`` under the rim). Hand rotation: closing yaw ``yf``, leaning outward by tilt."""
    p, box, table_z = st['p'], st['box'], st['table_z']
    c, u, front = _box_axes(st)
    side = 1. if float((np.asarray(base_xy) - c) @ u) >= 0 else -1.
    dest = c + front * sv + u * su * side
    radial = unit(dest - np.asarray(base_xy, float))
    drop = math.sin(math.radians(tilt)) * (.5 * L * abs(float(u @ radial)) + .5 * w)
    hang_t = hang + drop
    rim = float(box['rim_z'])
    droop = float(p.get('entry_droop', {}).get(st.get('leg_name'), 0.))
    z_low0 = rim + hang_t + float(p.get('wall_margin', .015)) + droop
    z_low = z_low0 + float(extra)
    z_rel = max(rim - float(p.get('release_below_rim', .02)) + hang_t, table_z + hang_t + .03)
    entry = c + front * (float(box['width']) / 2 + w / 2 + float(p.get('entry_gap', .03))) + u * su * side
    R = tilted(down_frame(yf), base_xy, dest, tilt)
    return dict(dest=dest, entry=entry, z_low=z_low, z_low0=z_low0, extra=float(extra), z_rel=z_rel, R=R, hang_t=hang_t, tilt=tilt, sv=sv, su=su)


def _end_ok(st, arm, yf, hang, L, w, tilt, sv, su, extra=0.):
    """Per-episode cache: is this box end (entry, above, release) reachable on the ready branch of ``arm``?"""
    mv = st['mv']
    key = (arm, round(wrap(yf), 2), round(math.ceil(hang / .005) * .005, 3), int(tilt), round(sv, 3), round(su, 3),
           round(L, 2), round(w, 2), st.get('leg_name') in st['p'].get('entry_droop', {}), round(float(extra), 3))
    memo = st.setdefault('end_memo', {})
    if key not in memo:
        base_xy = st['io'].base_transform(arm)[:2, 3]
        E = _box_end(st, base_xy, yf, math.ceil(hang / .005) * .005, L, w, tilt, sv, su, extra=extra)
        poses = [pose([*E['entry'], E['z_low']], E['R']), pose([*E['dest'], E['z_low']], E['R']),
                 pose([*E['dest'], E['z_rel']], E['R'])]
        memo[key] = mv.chain_ik(arm, poses, st['ready_q'][arm], first_native=bool(st['p'].get('plan_native', False))) is not None
        st.setdefault('end_log', []).append([arm, round(math.degrees(wrap(yf))), round(hang, 3), tilt, sv, su,
                                             round(float(extra), 3), memo[key]])
    return memo[key]


def _dest_offsets(st, name, L=.16, w=.05):
    """(sv, su) release offsets for the object centre, best first. Wide objects (car, shoe) take a lane of
    their own (front lane first: nearer the robots); thin ones go to the middle."""
    p = st['p']
    lane = float(p.get('lane', .035))
    su_max = max(0., min(float(p.get('su_max', .02)), (float(st['box']['length']) - .012 - L) / 2))
    su_list = [0.] + ([su_max] if su_max > .008 else [])
    taken = st.setdefault('lanes', {})
    wide = name in ('shoe', 'car')
    sv_max = max(0., float(st['box']['width']) / 2 - float(p.get('wall_inner', .012)) - (w / 2 + float(p.get('finger_reach', .03))))
    lane = min(lane, sv_max)
    if wide:
        svs = [s for s in (lane, -lane) if not any(n2 in ('shoe', 'car') and abs(s2 - s) < .03
                                                  for n2, s2 in taken.items())] + [0.]
    elif p.get('thin_lanes', False):
        thin = [n2 for n2 in taken if n2 not in ('shoe', 'car')]
        svs = [s for s in (lane, -lane) if not any(abs(taken[n2] - s) < .03 for n2 in thin)] + [0.]
        if name in p.get('middle_lane', []):
            svs = [0.] + [s for s in svs if s != 0.]
    else:
        svs = [0., lane, -lane]
    svs = list(dict.fromkeys(round(x, 4) for x in svs))
    return [(sv, su) for sv in svs for su in su_list]


def _carry_legs(st, start_xy, end_xy, hang, L):
    """Carry height (TCP z) and xy legs from start to end that clear the observed box points (flaps too)
    by ``carry_margin`` under the hanging object; direct leg or a dogleg via the box front line."""
    p, box = st['p'], st['box']
    obstacles = box['cloud']
    margin = float(p.get('carry_margin', .02))
    radius = max(float(p.get('carry_radius', .10)), .5 * L + .01)
    c, u, front = _box_axes(st)
    start, end = np.asarray(start_xy, float), np.asarray(end_xy, float)
    cands = [[end]]
    k = float((end - start) @ front)
    if k < -.02:
        pass
    else:
        P = start + front * k
        if np.linalg.norm(P - start) > .02 and np.linalg.norm(P - end) > .02:
            cands.append([P, end])
    for s_off in p.get('standoff', [.10, .14]):
        line = float(box['width']) / 2 + float(s_off)
        P1 = start + front * max(0., line - float((start - c) @ front))
        P2 = c + front * line + u * float((end - c) @ u)
        legs = [x for x in (P1, P2) if np.linalg.norm(x - start) > .02 and np.linalg.norm(x - end) > .02]
        if legs:
            cands.append(legs + [end])
    best = None
    for legs in cands:
        z = -1.
        pts = [start] + legs
        for a, b in zip(pts[:-1], pts[1:]):
            top = leg_clearance_z(np.r_[a, 0.], np.r_[b, 0.], obstacles, radius)
            if top is not None:
                z = max(z, top + hang + margin)
        if best is None or z < best[0] - float(p.get('dogleg_gain', .01)):
            best = (z, legs)
    return best


def _carry_waypoints(start_xy, legs, yg, d, z, p):
    pts = [np.asarray(start_xy, float)] + [np.asarray(x, float) for x in legs]
    seg = [float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:])]
    total = max(sum(seg), 1e-6)
    sub = max(1, int(math.ceil(abs(d) / math.radians(float(p.get('carry_yaw_piece_deg', 45))))))
    out, acc = [], 0.
    for (a_, b_), Lg in zip(zip(pts[:-1], pts[1:]), seg):
        m = max(1, int(round(sub * Lg / total)), int(math.ceil(Lg / .12)))
        for j in range(1, m + 1):
            t = (acc + Lg * j / m) / total
            out.append(pose([*(a_ + (b_ - a_) * j / m), z], down_frame(yg + d * t)))
        acc += Lg
    return out


def _grasp_pose(ctx, st, arm, g, yg, shift=None):
    io, p, table_z = st['io'], st['p'], st['table_z']
    depth = float(dict(p.get('grasp_depth_by', {})).get(g.get('name'), p.get('grasp_depth', .028)))
    z_grasp = max(g['top_local'] - depth, table_z + float(p.get('min_grasp_above_table', .008)))
    hmax = dict(p.get('grasp_hang_max') or {}).get(g.get('name'))
    if hmax is not None:
        z_grasp = min(z_grasp, table_z + float(hmax))
    if shift is None:
        shift = _base_shift(st, g.get('name'), g)
    c = np.asarray(g['center'], float)
    if shift and g.get('heading') is not None:
        c = c + unit(np.asarray(g['heading'], float)) * shift
    T_g = pose([*c, z_grasp], down_frame(yg))
    try:
        dz = io.hand_min_z(arm, T_g) - T_g[2, 3]
        T_g[2, 3] = max(T_g[2, 3], table_z + float(p.get('finger_table_clearance', .004)) - dz)
    except Exception as exc:
        ctx.log('hand_min_z_unavailable', error=str(exc))
    return _wall_roll(ctx, st, arm, g, T_g)


def _gkey(T):
    return tuple(np.round(np.asarray(T, float)[:3, :4], 4).ravel().tolist())


def _wall_roll(ctx, st, arm, g, T_g):
    """Object lying next to the box: the top-down pinch puts the outer finger and the palm on the wall
    (grasp_blocked, box pushed). Roll the hand about the object's long axis so the wrist leans away from
    the box and narrow the pre-shape; keep the first (roll, opening) whose palm and fingers clear the full
    box cloud. The chosen opening is remembered for the plan (_grip_f)."""
    p = st['p']
    wr = dict(p.get('wall_roll') or {})
    col, box, io = st.get('col'), st.get('box'), st['io']
    if not wr.get('enabled', False) or st.get('roll_off') or col is None or col.tree is None or box is None:
        return T_g
    c = np.asarray(box['center'], float)
    xy = T_g[:2, 3]
    if wr.get('names') is not None and g.get('name') not in wr['names']:
        return T_g
    if wr.get('front_gap') is not None and g.get('center') is not None:
        cg, _, over = _wall_gap(st, g)
        if not over or cg > float(wr['front_gap']) or cg < -.02:
            return T_g
    near = float(wr.get('near', .12))
    d0, _ = col.tree.query(np.r_[xy, T_g[2, 3]], distance_upper_bound=near + .06)
    if not np.isfinite(d0):
        return T_g
    w = float(g.get('width_local', .05))
    f0 = _preshape(p, w)[0]
    mg = float(wr.get('margin', .005))
    table_z = st['table_z']
    R0 = T_g[:3, :3]
    y = R0[:, 1]
    tow = c - xy
    memo = st.setdefault('roll_memo', {})
    k0 = (arm, st.get('box_version', 0), _gkey(T_g))
    if k0 in memo:
        T1, f = memo[k0]
        if T1 is not None:
            st.setdefault('grip_f', {})[_gkey(T1)] = f
            return T1.copy()
        return T_g

    def clear(T, f):
        pts = io.hand_points(arm, T, [f])[::int(wr.get('stride', 2))]
        d, _ = col.tree.query(pts, distance_upper_bound=mg)
        return int(np.sum(np.isfinite(d)))

    h0 = clear(T_g, f0)
    if h0 < int(wr.get('min_hits', 1)):
        memo[k0] = (None, None)
        return T_g
    best = None
    for phi in wr.get('phis', [0, 10, 15, 20, 25, 30]):
        for ex in wr.get('extras', [.02, .012, .007]):
            f = float(np.clip(.5 * w + float(ex), .012, .044))
            R1 = R0
            if phi:
                for sg in (1., -1.):
                    Q = Rotation.from_rotvec(R0[:, 2] * math.radians(phi) * sg).as_matrix() @ R0
                    if Q[:2, 0] @ tow > 0:
                        R1 = Q
                        break
            T1 = T_g.copy()
            T1[:3, :3] = R1
            dz = float(io.hand_points(arm, T1, [-.01, f])[:, 2].min()) - T1[2, 3]
            T1[2, 3] = max(T_g[2, 3], table_z + float(p.get('finger_table_clearance', .004)) - dz)
            if T1[2, 3] - T_g[2, 3] > float(wr.get('max_rise', .012)):
                continue
            if clear(T1, f) == 0:
                rise = float(T1[2, 3] - T_g[2, 3])
                cand = (round(rise, 3) + .0001 * phi, T1, f, phi)
                if best is None or cand[0] < best[0]:
                    best = cand
    if best is not None:
        best = best[1:]
    ctx.log('wall_roll', arm=arm, name=g.get('name'), hits0=h0, phi=None if best is None else best[2],
            f=None if best is None else round(best[1], 4), dz=None if best is None else round(float(best[0][2, 3] - T_g[2, 3]), 4))
    if best is None:
        memo[k0] = (None, None)
        return T_g
    memo[k0] = (best[0], best[1])
    st.setdefault('grip_f', {})[_gkey(best[0])] = best[1]
    return best[0].copy()


def _grip_f(st, p, T_g, w):
    """Pre-shape finger value for a grasp pose (wall_roll may have narrowed it) and its grip command."""
    f = st.get('grip_f', {}).get(_gkey(T_g))
    if f is None:
        return _preshape(p, w)
    return f, float(np.clip((f + .01) / .054, 0., 1.))


def _turn_options(axis, heading, dest_heading):
    delta = 0. if dest_heading is None else wrap(yaw_of(dest_heading) - yaw_of(heading))
    closing0 = yaw_of([-axis[1], axis[0]])
    options = []
    for s in (0., math.pi):
        for k in (-1, 0, 1):
            d = delta + 2 * math.pi * k
            if abs(d) <= math.pi + 1e-6 or (k != 0 and abs(d) < 1.5 * math.pi):
                options.append((abs(d), wrap(closing0 + s), d))
    options.sort(key=lambda o: o[0])
    return options


def _box_path(st, arm, start_xy, yg, d, tilt, sv, su, hang, L, w, z_min, off=(0., 0.), extra=0.):
    """Poses after the lift for a box leg. ``off`` = object centre minus TCP in xy at the grasp yaw."""
    base_xy = st['io'].base_transform(arm)[:2, 3]
    E = _box_end(st, base_xy, yg + d, hang, L, w, tilt, sv, su, extra=extra)
    c, s = math.cos(d), math.sin(d)
    off_f = np.array([[c, -s], [s, c]]) @ np.asarray(off, float)
    dest_t, entry_t = E['dest'] - off_f, E['entry'] - off_f
    z_c, legs = _carry_legs(st, start_xy, entry_t, hang, L)
    z_c = max(z_c, E['z_low'], z_min)
    legs = list(legs[:-1])
    carry = _carry_waypoints(start_xy, legs + [entry_t], yg, d, z_c, st['p'])
    lift = pose([*np.asarray(start_xy, float), z_c], down_frame(yg))
    entry_low = pose([*entry_t, E['z_low']], E['R'])
    above = pose([*dest_t, E['z_low']], E['R'])
    release = pose([*dest_t, E['z_rel']], E['R'])
    p = st['p']
    z_out = max(E['z_low0'], float(st['box']['rim_z']) + float(p.get('out_clear', .03)) +
                .06 * math.sin(math.radians(tilt)))
    rise = pose([*dest_t, z_out], E['R'])
    out = pose([*entry_t, z_out], E['R'])
    return dict(z_c=z_c, lift=lift, carry=carry, entry_low=entry_low, above=above, release=release, E=E,
                dest_t=dest_t, entry_t=entry_t, rise=rise, out=out, z_out=z_out)


def _with_prehover(st, arm, poses, labels, S):
    p, col, box = st['p'], st.get('col'), st.get('box')
    hp = dict(p.get('hover_transit') or {})
    if not hp.get('enabled', False) or col is None or col.tree is None or box is None:
        return S
    need = int(p.get('coll_min_hits', 2))
    if not any(sum(col.hits(arm, q, finger=.044, links=False).values()) >= need for q in S['hover'][:-1]):
        return S
    pre = np.asarray(poses[0], float).copy()
    z = float(box['rim_z']) + float(hp.get('clear', .10))
    if z < pre[2, 3] + .02:
        return S
    pre[2, 3] = z
    qs = st['mv'].chain_ik(arm, [pre] + list(poses), st['ready_q'][arm], first_native=bool(p.get('plan_native', False)))
    st.setdefault('prehover_log', []).append([arm, round(z, 3), qs is not None])
    if qs is None:
        return S
    return dict(zip(['prehover'] + list(labels), qs))


def _plan_box_leg(ctx, st, arm, g, name, tilts, first_only=False):
    st['leg_name'] = name
    """Top-down grasp of ``g`` with ``arm``, untilted carry turning the object front toward the box long
    axis (-x), low side entry over the near wall, slight outward tilt only on the final slide."""
    mv, p, table_z = st['mv'], st['p'], st['table_z']
    _, u, _ = _box_axes(st)
    axis, heading = np.asarray(g['axis'], float), unit(np.asarray(g['heading'], float))
    L, w = float(g.get('length', .16)), float(g.get('width_local', .05))
    center = np.asarray(g['center'], float)
    tried = []
    shifts = _grasp_shifts(st, name, L, g)
    fw = min(.044, .5 * w + .002)
    extras = [float(e) for e in (st.get('extras_override') or p.get('slide_extra', [0.]))] or [0.]
    for tilt in tilts:
        for sv, su in _dest_offsets(st, name, L, w):
            for _, yg, d in _turn_options(axis, heading, u):
                for si, shift in enumerate(shifts):
                    T_g = _grasp_pose(ctx, st, arm, g, yg, shift=shift)
                    hang = T_g[2, 3] - table_z
                    gxy = T_g[:2, 3].copy()
                    off0 = center - gxy
                    hover = pose([*gxy, T_g[2, 3] + float(p.get('hover', .10))], T_g[:3, :3])
                    res = 'break'
                    for extra in extras:
                        if not _end_ok(st, arm, yg + d, hang, L, w, tilt, sv, su, extra=extra):
                            tried.append((tilt, sv, su, round(math.degrees(yg)), 'end', extra))
                            continue
                        B = _box_path(st, arm, gxy, yg, d, tilt, sv, su, hang, L, w, T_g[2, 3] + .03, off=off0,
                                      extra=extra)
                        labels = ['hover', 'grasp', 'lift'] + [f'carry{i}' for i in range(len(B['carry']))] + \
                                 ['entry_low', 'above', 'release', 'rise', 'out']
                        poses = [hover, T_g, B['lift']] + B['carry'] + [B['entry_low'], B['above'], B['release'],
                                                                        B['rise'], B['out']]
                        qs = mv.chain_ik(arm, poses, st['ready_q'][arm], first_native=bool(st['p'].get('plan_native', False)))
                        if qs is None:
                            tried.append((tilt, sv, su, round(math.degrees(yg)), 'path', extra))
                            continue
                        S = _with_prehover(st, arm, poses, labels, dict(zip(labels, qs)))
                        fpre = _grip_f(st, p, T_g, w)[0]
                        grasp_segs = [('hover', S['hover'], fpre, True), ('grasp', S['grasp'], fpre, True),
                                      ('lift', S['lift'], fw, True)]
                        hit = _path_hits(st, arm, grasp_segs)
                        if hit is not None:
                            tried.append((tilt, sv, su, round(math.degrees(yg)), f'coll_{hit[0]}', round(shift, 3), hit[2]))
                            res = 'continue'
                            break
                        rest = [(lab, S[lab], fw, True) for lab in labels[3:3 + len(B['carry'])]] + \
                               [(lab, S[lab], None, True) for lab in ('entry_low', 'above', 'release', 'rise', 'out')] + \
                               [('to_ready', _joint_samples(S['out'][-1], st['ready_q'][arm]), None, True)]
                        hit = _path_hits(st, arm, rest)
                        if hit is not None:
                            tried.append((tilt, sv, su, round(math.degrees(yg)), f'coll_{hit[0]}', hit[2], extra))
                            continue
                        return dict(arm=arm, kind='box', name=name, g=g, yg=yg, delta=d, tilt=tilt, sv=sv, su=su,
                                    hang=hang, L=L, w=w, T_g=T_g, off0=off0, z_carry=B['z_c'], center=center, dest=B['dest_t'],
                                    z_low=B['E']['z_low'], z_rel=B['E']['z_rel'], segs=S, shift=shift,
                                    T_above=B['above'], T_entry=B['entry_low'], T_rise=B['rise'], T_out=B['out'],
                                    labels=labels, ncarry=len(B['carry']), tried=tried,
                                    f21_rh=_f21_relax_hits(st, arm, S),
                                    slide_extra=float(extra), z_low0=float(B['E']['z_low0']))
                    if res == 'continue':
                        continue
                    break
            if first_only:
                break
    ctx.log('box_leg_infeasible', arm=arm, name=name, center=np.round(center, 3).tolist(), tried=tried[-30:],
            n_tried=len(tried))
    return None


def _hand_rot(yaw, gt):
    R0 = down_frame(yaw)
    if abs(gt) < 1e-9:
        return R0
    return Rotation.from_rotvec(R0[:, 1] * gt).as_matrix() @ R0


def _f21_path_top(st, name, a, b, L, rc):
    """Highest top (m) of the other objects still on the table whose footprint lies within the swept lane of a
    relay carry from a to b (xy), or None."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    ab = b - a
    n2 = float(ab @ ab)
    best = None
    for n, o in st.get('f21_table', {}).items():
        if n == name:
            continue
        c = np.asarray(o['center'], float)[:2]
        t = 0. if n2 < 1e-9 else float(np.clip((c - a) @ ab / n2, 0., 1.))
        d = float(np.linalg.norm(a + t * ab - c))
        if d < .5 * float(o.get('length', .15)) + .5 * L * float(rc.get('len_frac', .5)) + float(rc.get('pad', .05)):
            top = float(o.get('top', o.get('top_local', 0.)) or 0.)
            best = top if best is None else max(best, top)
    return best


def _plan_relay_leg(ctx, st, arm, g, R, dest_heading):
    """Arm picks g and sets it down at table point R, turned so its front is ``dest_heading`` (None: as is).
    Far objects may be grasped with the hand pitched about its closing axis (only when that axis is roughly
    perpendicular to the arm's radial direction, so the pinch stays square); the same hand-relative pitch is
    kept to R so the object is set down flat."""
    mv, p, table_z, box, io = st['mv'], st['p'], st['table_z'], st['box'], st['io']
    axis, heading = np.asarray(g['axis'], float), unit(np.asarray(g['heading'], float))
    center, R = np.asarray(g['center'], float), np.asarray(R, float)
    base_xy = io.base_transform(arm)[:2, 3]
    radial = unit(center - base_xy)
    L, w = float(g.get('length', .16)), float(g.get('width_local', .05))
    fw = min(.044, .5 * w + .002)
    shifts = _grasp_shifts(st, g.get('name'), L, g)
    gtds = list(p.get('relay_grasp_tilts', [0, 15, 30]))
    rv = _f21(st, 'retry_vary')
    ban_here = False
    if rv and not st.get('f21_no_ban'):
        fails = [x for x in st.get('f21_fail', {}).get(g.get('name'), []) if x[0] == 'grasp_blocked' and x[1] == 'relay'
                 and x[2] == arm and x[4] > float(rv.get('min_z_err', .02))]
        if fails:
            banned = set(x[3] for x in fails)
            steeper = sorted(set(t for t in gtds + list(rv.get('extra_tilts', [45])) if t > max(banned)), reverse=True)
            gtds = steeper + [t for t in gtds if t < min(banned)]
            st['f21_ban_used'] = (g.get('name'), arm, sorted(banned), gtds)
            ban_here = True
    rc = _f21(st, 'relay_clear')
    for gtd in gtds:
      for _, yg, d in _turn_options(axis, heading, dest_heading):
        for shift in shifts:
            yh = np.array([math.cos(yg), math.sin(yg)])
            gt = 0.
            if gtd:
                if abs(float(yh @ radial)) > float(p.get('grasp_tilt_max_dot', .5)):
                    break
                gt = math.radians(gtd)
                if _hand_rot(yg, gt)[:2, 0] @ radial < 0:
                    gt = -gt
            T_g = _grasp_pose(ctx, st, arm, g, yg, shift=shift)
            if gt:
                T_g[:3, :3] = _hand_rot(yg, gt)
                try:
                    dz = io.hand_min_z(arm, T_g) - T_g[2, 3]
                    T_g[2, 3] = max(T_g[2, 3], table_z + float(p.get('finger_table_clearance', .004)) - dz)
                except Exception:
                    pass
            hang = T_g[2, 3] - table_z
            z_c = max(g['top_local'], table_z) + float(p.get('relay_lift', .05))
            top = leg_clearance_z(np.r_[center, 0.], np.r_[R, 0.], box['cloud'], max(float(p.get('relay_radius', .06)), .5 * L + float(p.get('relay_radius_pad', .02))))
            if top is not None:
                z_c = max(z_c, top + hang + float(p.get('carry_margin', .02)))
            z_c = max(z_c, T_g[2, 3] + .03)
            z_try = [z_c]
            if rc:
                z_o = _f21_path_top(st, g.get('name'), center, R, L, rc)
                if z_o is not None and z_o + hang + float(rc.get('margin', .03)) > z_c:
                    z_try = [z_o + hang + float(rc.get('margin', .03)), z_c]
            rel_z = T_g[2, 3] + float(p.get('relay_release_gap', .012))
            hover = T_g.copy()
            hover[:3, 3] = T_g[:3, 3] - T_g[:3, 0] * float(p.get('hover', .10))
            gxy = T_g[:2, 3].copy()
            cs, sn = math.cos(d), math.sin(d)
            R_tcp = R + np.array([[cs, -sn], [sn, cs]]) @ (gxy - center)
            release = pose([*R_tcp, rel_z], _hand_rot(yg + d, gt))
            up = pose([*R_tcp, rel_z + float(p.get('relay_up', .08))], _hand_rot(yg + d, gt))
            qs = None
            for z_c in z_try:
                lift = pose([*gxy, z_c], T_g[:3, :3])
                carry = _carry_waypoints(gxy, [R_tcp], yg, d, z_c, p)
                for Tw in carry:
                    Tw[:3, :3] = _hand_rot(yaw_of(Tw[:2, 1]), gt)
                labels = ['hover', 'grasp', 'lift'] + [f'carry{i}' for i in range(len(carry))] + ['release', 'up']
                qs = mv.chain_ik(arm, [hover, T_g, lift] + carry + [release, up], st['ready_q'][arm], first_native=bool(st['p'].get('plan_native', False)))
                if qs is not None:
                    break
            f21_clear = (round(float(z_try[1]), 3), round(float(z_c), 3)) if len(z_try) > 1 and qs is not None and z_c == z_try[0] else None
            if qs is None:
                break
            S = _with_prehover(st, arm, [hover, T_g, lift] + carry + [release, up], labels, dict(zip(labels, qs)))
            fpre = _grip_f(st, p, T_g, w)[0]
            hit = _path_hits(st, arm, [('hover', S['hover'], fpre, True), ('grasp', S['grasp'], fpre, True),
                                       ('lift', S['lift'], fw, True)])
            if hit is not None:
                st.setdefault('relay_gcoll', []).append([arm, round(shift, 3), round(math.degrees(yg)), gtd, hit[0], hit[2]])
                continue
            hit = _path_hits(st, arm, [(lab, S[lab], fw, True) for lab in labels[3:-2]] +
                             [('release', S['release'], fw, True), ('up', S['up'], .044, True),
                              ('to_ready', _joint_samples(S['up'][-1], st['ready_q'][arm]), None, True)])
            if hit is not None:
                st.setdefault('relay_coll', []).append([arm, np.round(R, 3).tolist(), hit[0], hit[2]])
                break
            return dict(arm=arm, kind='relay', g=g, yg=yg, delta=d, tilt=0, grasp_tilt=round(math.degrees(gt)),
                        hang=hang, T_g=T_g, z_carry=z_c, center=center, dest=R, z_rel=rel_z, shift=shift,
                        segs=S, labels=labels, ncarry=len(carry), f21_clear=f21_clear,
                        f21_rh=_f21_relax_hits(st, arm, S),
                        f21_ban=st.get('f21_ban_used') if ban_here else None)
    return None


def _relay_points(st, picker, placer, todo_centers, L=.16):
    """Table staging points for the relay: within the reach radius of both arms (top-down, table height),
    clear of the box and of objects still to be moved, nearest the box first."""
    p, box, io = st['p'], st['box'], st['io']
    c, u, front = _box_axes(st)
    W, Lb = float(box['width']), float(box['length'])
    reach = float(st.get('relay_reach_override') or p.get('relay_reach', .47))
    bases = [io.base_transform(a)[:2, 3] for a in {picker, placer}]
    cands = []
    rf = dict(p.get('f4_relay_far') or {})
    fronts = list(p.get('relay_front', [.075, .11, .15])) + (list(rf.get('extra_front', [])) if rf.get('enabled', False) else [])
    for dv in fronts:
        for du in p.get('relay_side', [0., .06, -.06, .12, -.12, .18, -.18]):
            cands.append(c + front * (W / 2 + float(dv)) + u * float(du))
    for x in np.arange(-.30, .301, .05):
        for y in np.arange(-.26, -.079, .04):
            cands.append(np.array([x, y], float))
    pts = []
    for q in cands:
        r = q - c
        if abs(r @ u) < Lb / 2 + max(.07, .5 * L + float(p.get('relay_end_gap', .06))) and abs(r @ front) < W / 2 + .065:
            continue
        if not (-.45 <= q[0] <= .45 and -.30 <= q[1] <= .12):
            continue
        if any(np.linalg.norm(q - b) > reach for b in bases):
            continue
        if any(np.linalg.norm(q - np.asarray(o)) < .12 for o in todo_centers):
            continue
        if any(np.linalg.norm(q - x) < .01 for x in pts):
            continue
        pts.append(q)
    if rf.get('enabled', False):
        mg = float(rf.get('min_gap', .14))

        def gap(q):
            r = q - c
            return max(abs(float(r @ u)) - Lb / 2, abs(float(r @ front)) - W / 2)
        pts.sort(key=lambda q: (gap(q) < mg, float(np.linalg.norm(q - c))))
    else:
        pts.sort(key=lambda q: float(np.linalg.norm(q - c)))
    return pts[:int(p.get('max_relay_points', 14))]


def _over_box(st, arm, S, ob):
    ch = st['mv'].chain.get(arm)
    if ch is None or st.get('box') is None:
        return False
    c, u, front = _box_axes(st)
    hl = .5 * float(st['box']['length']) + float(ob.get('pad', .02))
    hw = .5 * float(st['box']['width']) + float(ob.get('pad', .02))
    ztop = float(st['box']['rim_z']) + float(ob.get('z_above', .15))
    links = tuple(ob.get('links', ['link3', 'link4', 'link5', 'link6']))
    for lab in ('prehover', 'hover', 'grasp', 'lift'):
        for q in S.get(lab, []):
            F = ch.frames(q)
            for name in links:
                T = F.get(name)
                if T is None:
                    continue
                r = T[:2, 3] - c
                if abs(float(r @ u)) < hl and abs(float(r @ front)) < hw and float(T[2, 3]) < ztop:
                    st.setdefault('over_log', []).append([arm, lab, name])
                    return True
    return False


def _plan_object(ctx, st, name, g, others):
    """wall_roll first; when no rolled plan exists fall back to the plain top-down grasps."""
    st.pop('f21_ban_used', None)
    st.pop('f21_relay_clear', None)
    try:
        return _plan_object0(ctx, st, name, g, others)
    except ValueError:
        if st.get('f21_ban_used') and not st.get('f21_no_ban'):
            st['f21_no_ban'] = True
            try:
                plans = _plan_object(ctx, st, name, g, others)
                ctx.log('f21_ban_fallback', name=name)
                return plans
            finally:
                st['f21_no_ban'] = False
        if not dict(st['p'].get('wall_roll') or {}).get('enabled', False) or st.get('roll_off'):
            raise
        st['roll_off'] = True
        try:
            plans = _plan_object0(ctx, st, name, g, others)
            ctx.log('wall_roll_fallback', name=name)
            return plans
        finally:
            st['roll_off'] = False


def _plan_object0(ctx, st, name, g, others):
    st['leg_name'] = name
    """Direct plan (one arm) or relay plan (arm A turns it and sets it down near the box, arm B carries it in).
    Untilted box ends first, then slightly tilted ones (tilt only on the final slide)."""
    import time
    io, p = st['io'], st['p']
    t0, ik0, dls0 = time.time(), st['mv'].ik_calls, st['mv'].dls_calls
    target = np.asarray(st['box']['long_axis'], float)
    center = np.asarray(g['center'])
    arms = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - center))
    passes = [list(x) for x in p.get('tilt_passes', [[0], [10], [20]])]
    g = dict(g, name=name)
    result = None
    hf = dict(p.get('high_first') or {})
    hi = [float(e) for e in p.get('slide_extra', [0.]) if float(e) >= float(hf.get('min_extra', .035))] \
        if hf.get('enabled', False) else []
    hpasses = [list(x) for x in hf.get('tilt_passes', passes)]
    tf = dict(p.get('tilt_first') or {})
    if tf.get('enabled', False) and name in tf.get('names', ['shoe', 'car']):
        tfp = [list(x) for x in tf.get('passes', [[20], [10], [0]])]
        passes, hpasses = tfp, tfp
        ctx.log('tilt_first', name=name, passes=tfp)
    legA_cache = {}
    ob = dict(p.get('f4_over_ban') or {})

    def direct(tilts, extras=None):
        st['extras_override'] = extras
        try:
            for arm in arms:
                plan = _plan_box_leg(ctx, st, arm, g, name, tilts)
                if plan is not None:
                    return [plan]
        finally:
            st['extras_override'] = None
        return None

    def relay(tilts, extras=None, tgt=None):
        tgt = target if tgt is None else tgt
        deferred = []
        for B in arms[::-1]:
            closing = yaw_of([-tgt[1], tgt[0]])
            hang0 = _grasp_pose(ctx, st, B, dict(g, axis=list(tgt)), closing)[2, 3] - st['table_z']
            Lg, wg = float(g.get('length', .16)), float(g.get('width_local', .05))
            if not any(_end_ok(st, B, closing + s, hang0, Lg, wg, t, sv, su) for t in tilts for s in (0., math.pi)
                       for sv, su in _dest_offsets(st, name, Lg, wg)):
                ctx.log('relay_skip_placer', name=name, placer=B, tilts=tilts)
                continue
            for A in [a for a in arms if a != B] + [B]:
                for R in _relay_points(st, A, B, others, L=float(g.get('length', .16))):
                    key = (A, round(float(R[0]), 4), round(float(R[1]), 4), round(float(tgt[0]), 3))
                    if key not in legA_cache:
                        legA_cache[key] = _plan_relay_leg(ctx, st, A, g, R, tgt)
                    legA = legA_cache[key]
                    if legA is None:
                        continue
                    if ob.get('enabled', False) and _over_box(st, A, legA['segs'], ob):
                        deferred.append((A, B, R, legA))
                        continue
                    g2 = dict(name=name, center=[float(R[0]), float(R[1])], axis=[float(tgt[0]), float(tgt[1])],
                              heading=[float(tgt[0]), float(tgt[1])], top_local=g['top_local'],
                              top=g.get('top', g['top_local']), length=g.get('length', .16),
                              width_local=g.get('width_local', .05), com_shift=g.get('com_shift'))
                    st['extras_override'] = extras
                    try:
                        legB = _plan_box_leg(ctx, st, B, g2, name, tilts)
                    finally:
                        st['extras_override'] = None
                    if legB is not None:
                        if deferred:
                            ctx.log('over_ban', name=name, n=len(deferred), picker=A, placer=B, avoided=True)
                        return [legA, legB]
        if deferred:
            ctx.log('over_ban', name=name, n=len(deferred), avoided=False)
        for A, B, R, legA in deferred:
            g2 = dict(name=name, center=[float(R[0]), float(R[1])], axis=[float(tgt[0]), float(tgt[1])],
                      heading=[float(tgt[0]), float(tgt[1])], top_local=g['top_local'],
                      top=g.get('top', g['top_local']), length=g.get('length', .16),
                      width_local=g.get('width_local', .05), com_shift=g.get('com_shift'))
            st['extras_override'] = extras
            try:
                legB = _plan_box_leg(ctx, st, B, g2, name, tilts)
            finally:
                st['extras_override'] = None
            if legB is not None:
                ctx.log('over_ban_fallback', name=name, picker=A, placer=B)
                return [legA, legB]
        return None

    if hi:
        for tilts in hpasses:
            result = direct(tilts, hi)
            if result:
                break
        ctx.log('high_first', name=name, stage='direct', found=bool(result),
                tilt=None if result is None else result[-1]['tilt'])
    relay_hi_done = False
    if not result and p.get('direct_all_first', False):
        for tilts in passes:
            result = direct(tilts)
            if result:
                break
        ctx.log('direct_all_first', name=name, found=bool(result), tilt=None if result is None else result[-1]['tilt'])
    for tilts in ([] if result else passes):
        result = None if p.get('direct_all_first', False) else direct(tilts)
        if result:
            break
        if hi and hf.get('relay', True) and not relay_hi_done:
            relay_hi_done = True
            for ht in hpasses:
                result = relay(ht, hi)
                if result:
                    break
            ctx.log('high_first', name=name, stage='relay', found=bool(result),
                    tilt=None if result is None else result[-1]['tilt'])
            if result:
                break
        result = relay(tilts)
        if result:
            break
    rr = dict(p.get('relay_rescue') or {})
    if result is None and rr.get('enabled', False):
        st['relay_reach_override'] = float(rr.get('reach', .52))
        try:
            for tilts in passes:
                result = relay(tilts, tgt=-target)
                if result:
                    break
        finally:
            st['relay_reach_override'] = None
        ctx.log('relay_rescue', name=name, found=bool(result))
    ft = dict(p.get('f5_far_tilt') or {})
    if result is None and ft.get('enabled', False):
        for tilts in [list(x) for x in ft.get('tilt_passes', [[30], [40]])]:
            result = direct(tilts) or relay(tilts)
            if result:
                break
        ctx.log('far_tilt', name=name, found=bool(result), tilt=None if result is None else result[-1]['tilt'])
    ctx.log('plan_cost', name=name, seconds=round(time.time() - t0, 1), native_ik=st['mv'].ik_calls - ik0,
            dls=st['mv'].dls_calls - dls0, found=bool(result))
    if result is None:
        raise ValueError('no direct or relay plan')
    return result


def _preshape(p, w):
    """Finger joint value and grip command for the approach: object half width + clearance (thin objects do
    not need the full 4.4 cm stroke, which widens the hand by ~3.5 cm)."""
    f = float(np.clip(.5 * float(w) + float(p.get('preshape_extra', .02)), .015, .044))
    return f, float(np.clip((f + .01) / .054, 0., 1.))


def _held(io, arm, p, sk=None):
    if sk is not None and hasattr(sk, 'grasp_verify'):
        v = sk._jaw_contact(arm)
        return v is not False, 'vis_' + {True: 'held', False: 'empty', None: 'unknown'}[v]
    f = np.asarray(io.fingers(arm), float)
    return float(np.mean(f)) > io.finger_stop(arm) + float(p.get('held_gap', .003)), f.round(4).tolist()


def _to_ready(st, arm):
    st['mv'].joints_to({arm: st['ready_q'][arm]}, grips={arm: 1}, cap=_park_cap(st['p']), settle=1)


def _to_park(st, arm):
    st['mv'].joints_to({arm: st['park_q'][arm]}, grips={arm: 1}, cap=_park_cap(st['p']), settle=1)


def _measure_in_hand(ctx, st, arm, plan):
    from agraph.vendor.perception_geometry import project
    io, perc, p, table_z = st['io'], ctx.perception, st['p'], st['table_z']
    g = plan['g']
    T = io.tcp(arm)
    tcp = T[:3, 3]
    L, w, hang = plan['L'], plan['w'], plan['hang']
    try:
        f = perc._new_frame(f'in_hand_{plan.get("name", "")}', wrist=arm)
    except Exception as exc:
        ctx.log('in_hand_unavailable', error=f'{type(exc).__name__}: {exc}')
        return None
    axis = unit(np.asarray(g['axis'], float))
    perp = np.array([-axis[1], axis[0]])
    corners = []
    for a in (-1, 1):
        for b in (-1, 1):
            for z in (tcp[2] - hang - .01, tcp[2] + .02):
                corners.append([*(tcp[:2] + axis * a * (L / 2 + .02) + perp * b * (w / 2 + .02)), z])
    px = project(np.asarray(corners), np.asarray(f['K']), np.asarray(f['T_world_camera']))
    h, wd = f['depth'].shape
    mask = None
    rec = {}
    if len(px) >= 4:
        box = np.array([max(0, px[:, 0].min()), max(0, px[:, 1].min()), min(wd, px[:, 0].max()), min(h, px[:, 1].max())])
        if box[2] - box[0] > 4 and box[3] - box[1] > 4:
            try:
                mask, score, _ = perc.segmenter.segment(f['png'], f['rgb_sha256'], box)
                rec.update(sam=round(float(score), 3), mask_px=int(mask.sum()), box=box.round(1).tolist())
            except Exception as exc:
                rec['sam_error'] = f'{type(exc).__name__}: {exc}'[:200]
    pts = frame_cloud(f, mask) if mask is not None else frame_cloud(f)
    try:
        pts = perc.exclude(pts, radius=.006) if getattr(perc, '_exclude_radius', False) else perc.exclude(pts)
    except Exception:
        pass
    pts = pts[np.isfinite(pts).all(1)]
    rel = pts - tcp
    sel = (np.linalg.norm(rel[:, :2], axis=1) < L / 2 + .02) & (pts[:, 2] > table_z + .09) & (rel[:, 2] < .03) & \
          (rel[:, 2] > -hang - .06)
    pts = pts[sel]
    rec.update(points=int(len(pts)), frame=f['frame'])
    if len(pts) < int(p.get('in_hand_min_points', 60)):
        ctx.log('in_hand', ok=False, **rec)
        return None
    top_meas = float(np.quantile(pts[:, 2], .97))
    try:
        q = pts - pts.mean(0)
        v = np.linalg.eigh(q.T @ q)[1][:, -1]
        rec.update(pitch_deg=round(math.degrees(math.asin(min(1., abs(float(v[2]))))), 1),
                   bottom_rel=round(float(np.quantile(pts[:, 2], .03) - tcp[2]), 4))
    except Exception:
        pass
    expect_rel = float(g.get('top', g['top_local'])) - float(plan['T_g'][2, 3])
    slip = expect_rel - (top_meas - tcp[2])
    off = np.median(pts[:, :2], 0) - tcp[:2]
    clipped = True
    if mask is not None:
        m = np.asarray(mask, bool)
        clipped = bool(m[:4].any() or m[-4:].any() or m[:, :4].any() or m[:, -4:].any())
    if clipped:
        off = None
    rec['mask_clipped'] = clipped
    if slip >= 0:
        extra = float(min(slip, .04))
    elif plan.get('name') in p.get('pitch_objects', ['hammer']) and slip < -float(p.get('pitch_slip', .015)):
        extra = float(min(-slip * float(p.get('pitch_gain', 1.)), float(p.get('pitch_extra_max', .03))))
        rec['pitch'] = True
    else:
        extra = 0.
    if off is not None:
        off0 = np.asarray(plan.get('off0', (0., 0.)), float)
        dev = off - off0
        off = off0 + dev * min(1., float(p.get('in_hand_max_off', .03)) / max(float(np.linalg.norm(dev)), 1e-9))
    rec.update(ok=True, top_meas=round(top_meas, 4), expect_top_rel=round(expect_rel, 4),
               slip=round(slip, 4), extra_hang=round(extra, 4), off=None if off is None else np.round(off, 4).tolist())
    ctx.log('in_hand', **rec)
    return extra, off


def _head_hang(ctx, st, arm, plan, extra):
    io, perc, hp, table_z = st['io'], ctx.perception, st['p'].get('head_hang', {}), st['table_z']
    from agraph.vendor.perception_geometry import project
    from scipy import ndimage
    tcp = io.tcp(arm)[:3, 3]
    hang, rad = float(plan['hang']), float(hp.get('radius', .05))
    rec = dict(name=plan.get('name'), hang=round(hang, 4), extra_in=round(float(extra), 4))
    try:
        f = _frame(ctx, st, f'hang_{plan.get("name", "")}')
        corners = [[tcp[0] + a * rad, tcp[1] + b * rad, z] for a in (-1, 1) for b in (-1, 1)
                   for z in (table_z + .005, tcp[2] + .01)]
        px = project(np.asarray(corners), np.asarray(f['K']), np.asarray(f['T_world_camera']))
        h, wd = np.asarray(f['depth']).shape[:2]
        box = np.array([max(0, px[:, 0].min()), max(0, px[:, 1].min()), min(wd, px[:, 0].max()), min(h, px[:, 1].max())])
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            raise ValueError('column off image')
        mask, score, _ = perc.segmenter.segment(f['png'], f['rgb_sha256'], box)
        mask = ndimage.binary_erosion(np.asarray(mask, bool), iterations=int(hp.get('erode', 3)))
        rec.update(sam=round(float(score), 3), mask_px=int(mask.sum()), frame=f['frame'])
        pts = frame_cloud(f, mask)
        try:
            pts = perc.exclude(pts)
        except Exception:
            pass
        pts = pts[np.isfinite(pts).all(1)]
        rel = pts - tcp
        pts = pts[(np.linalg.norm(rel[:, :2], axis=1) < rad) & (pts[:, 2] > table_z + float(hp.get('table_gap', .015)))
                  & (rel[:, 2] < -.01)]
        rec['points'] = int(len(pts))
        if len(pts) < int(hp.get('min_points', 40)):
            raise ValueError(f'too few points ({len(pts)})')
        meas = float(tcp[2] - np.quantile(pts[:, 2], float(hp.get('q', .05))))
        rec['hang_meas'] = round(meas, 4)
        add = meas - hang
        if add < max(float(extra), 0.) + float(hp.get('min_add', .025)):
            ctx.log('head_hang', ok=True, used=False, **rec)
            return None
        out = float(min(add, float(hp.get('max_extra', .08))))
        ctx.log('head_hang', ok=True, used=True, extra=round(out, 4), **rec)
        return out
    except OutOfActions:
        raise
    except Exception as exc:
        ctx.log('head_hang', ok=False, error=f'{type(exc).__name__}: {exc}'[:160], **rec)
        return None


def _local_geom_fn(st, f, perc, lg, ctx):
    full = {}

    def geom(cloud, tz):
        try:
            return object_geometry(cloud, tz)
        except ValueError:
            pts = cloud[np.isfinite(cloud).all(1)]
            if len(pts) < 40:
                raise
            if 'pts' not in full:
                P = perc.exclude(frame_cloud(f, stride=2))
                full['pts'] = P[np.isfinite(P).all(1)]
            R = np.median(pts[:, :2], 0)
            L = float(np.ptp(pts[:, :2], 0).max())
            tz_loc = _local_table(dict(st, p=dict(st['p'], local_table=dict(st['p'].get('local_table') or {},
                                                                             band=float(lg.get('band', .03))))),
                                  full['pts'], R, min(L, .3), tz)
            dz = tz - tz_loc
            if not (float(lg.get('min_dz', .003)) <= dz <= float(lg.get('max_dz', .03))):
                raise
            g = object_geometry(pts + np.array([0., 0., dz]), tz)
            g['local_dz'] = round(float(dz), 4)
            ctx.log('local_geom', center=np.round(g['center'], 3).tolist(), dz=round(float(dz), 4), points=g['points'])
            return g
    return geom


def _local_table(st, pts, R, L, table_z):
    """Model depth: the table plane is warped by several mm; table height = median of the near-table points in
    a ring around R (outside the object, away from the box footprint). Falls back to table_z."""
    lt = dict(st['p'].get('local_table') or {})
    r_in = L / 2 + float(lt.get('ring_in', .05))
    d = np.linalg.norm(pts[:, :2] - np.asarray(R, float)[:2], axis=1)
    ring = (d > r_in) & (d < r_in + float(lt.get('ring_w', .08))) & (np.abs(pts[:, 2] - table_z) < float(lt.get('band', .02)))
    box = st.get('box')
    if box is not None:
        c, u, front = _box_axes(st)
        r2 = pts[:, :2] - c
        ring &= ~((np.abs(r2 @ u) < float(box['length']) / 2 + .03) & (np.abs(r2 @ front) < float(box['width']) / 2 + .03))
    if ring.sum() < 200:
        return table_z
    return float(np.median(pts[ring, 2]))


def _depth_object(st, f, R, h, L, w, top_hint, win=.05):
    """Depth-only localization in a window around R (no SAM): points above the table inside the window,
    away from the box footprint and the arms, largest grid-connected cluster nearest R."""
    from scipy import ndimage
    table_z = st['table_z']
    pts = frame_cloud(f, stride=1)
    pts = pts[np.isfinite(pts).all(1)]
    lt = dict(st['p'].get('local_table') or {})
    z_floor = table_z + .006
    if lt.get('enabled', False):
        table_z = _local_table(st, pts, R, L, table_z)
        z_floor = table_z + float(lt.get('min_h', .009))
    perp = np.array([-h[1], h[0]])
    rel = pts[:, :2] - R
    sel = (np.abs(rel @ h) < L / 2 + win) & (np.abs(rel @ perp) < w / 2 + win) & \
          (pts[:, 2] > z_floor) & (pts[:, 2] < max(top_hint, table_z + .04) + .04)
    pts = pts[sel]
    box = st.get('box')
    if box is not None and len(pts):
        c, u, front = _box_axes(st)
        r2 = pts[:, :2] - c
        inside = (np.abs(r2 @ u) < float(box['length']) / 2 + .03) & (np.abs(r2 @ front) < float(box['width']) / 2 + .03)
        pts = pts[~inside]
    if len(pts) < 40:
        raise ValueError(f'depth window: too few points ({len(pts)})')
    cell = .008
    ij = np.floor((pts[:, :2] - pts[:, :2].min(0)) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(ndimage.binary_closing(grid, iterations=1) | grid)
    ids = lab[ij[:, 0], ij[:, 1]]
    best, best_score = None, None
    for k in range(1, n + 1):
        m = ids == k
        if m.sum() < 40:
            continue
        score = float(np.linalg.norm(pts[m, :2].mean(0) - R)) - 1e-5 * m.sum()
        if best_score is None or score < best_score:
            best, best_score = m, score
    if best is None:
        raise ValueError('depth window: no cluster')
    return object_geometry(pts[best], table_z)


def _f21(st, key):
    f = st['p'].get('f21')
    if not isinstance(f, dict) or not f.get('enabled', False):
        return None
    c = f.get(key)
    if not isinstance(c, dict) or not c.get('enabled', False):
        return None
    return c


def _f21_relook(st, f, mask, name, gs, cloud, tz, h_int):
    p = st['p']
    if not (p.get('f21_relook_log', False) or _f21(st, 'relook')):
        return None
    try:
        g = dict(gs)
        pts = np.asarray(cloud if g.get('cloud') is None else g['cloud'], float)
        g['cloud'] = pts
        rgb = np.asarray(f['rgb'])[np.asarray(mask, bool)].astype(float)
        g['heading'], hinfo = LS.heading(name, pts, rgb, tz)
        g['heading_src'] = 'depth_template'
        if name in p.get('rgb_heading', []):
            _rgb_heading(f, mask, name, g, hinfo, tz)
        if name == 'car' and dict(p.get('car_rtemplate') or {}).get('enabled', False):
            _car_rtemplate(f, mask, g, hinfo, p['car_rtemplate'], tz)
        m = (hinfo.get('rcar') or {}).get('margin') if 'rcar' in str(g.get('heading_src', '')) and \
            isinstance(hinfo.get('rcar'), dict) else hinfo.get('margin')
        return dict(dot=round(float(unit(np.asarray(g['heading'], float)) @ np.asarray(h_int, float)), 3),
                    margin=m, cue=hinfo.get('cue'), src=g.get('heading_src'), model=hinfo.get('model'),
                    depth_margin=(hinfo.get('depth') or {}).get('margin'), err=hinfo.get('rgb_error'))
    except Exception as exc:
        return dict(error=f'{type(exc).__name__}: {exc}'[:120])


def _relocalize(ctx, st, name, g2, pad=.04, max_move=.08, stage=None):
    from agraph.vendor.perception_geometry import project
    perc, table_z = ctx.perception, st['table_z']
    R, h = np.asarray(g2['center'], float), unit(np.asarray(g2['heading'], float))
    L, w = float(g2.get('length', .16)), float(g2.get('width_local', .05))
    perp = np.array([-h[1], h[0]])
    rec = dict(name=name, R=np.round(R, 3).tolist())
    try:
        f = _frame(ctx, st, stage or f'relay_{name}')
    except Exception as exc:
        rec.update(ok=False, error=f'{type(exc).__name__}: {exc}'[:200])
        ctx.log('relocalize', **rec)
        return None
    lo_r, hi_r = st['p'].get('depth_len_range', [.8, 1.15])

    def valid(gx):
        return float(np.linalg.norm(np.asarray(gx['center']) - R)) <= max_move and \
            lo_r * L <= gx['length'] <= hi_r * L + .005 and gx['width_local'] <= max(1.6 * w, w + .02)

    cands = []
    try:
        corners = [[*(R + h * a * (L / 2 + pad) + perp * b * (w / 2 + pad)), z]
                   for a in (-1, 1) for b in (-1, 1) for z in (table_z, float(g2['top_local']) + .01)]
        px = project(np.asarray(corners), np.asarray(f['K']), np.asarray(f['T_world_camera']))
        hh, ww = f['depth'].shape
        box = np.array([max(0, px[:, 0].min()), max(0, px[:, 1].min()), min(ww, px[:, 0].max()), min(hh, px[:, 1].max())])
        mask, score, _ = perc.segmenter.segment(f['png'], f['rgb_sha256'], box)
        lt = dict(st['p'].get('local_table') or {})
        tz_obj = table_z
        if lt.get('enabled', False):
            from scipy import ndimage
            if int(lt.get('erode_px', 0)):
                mask = ndimage.binary_erosion(np.asarray(mask, bool), iterations=int(lt['erode_px']))
            full = frame_cloud(f, stride=2)
            tz_loc = _local_table(st, full[np.isfinite(full).all(1)], R, L, table_z)
            rec['table_loc'] = round(tz_loc, 4)
            tz_obj = tz_loc + float(lt.get('min_h', .009)) - .003
        cloud = perc.exclude(frame_cloud(f, mask))
        gs = object_geometry(cloud, tz_obj)
        rec.update(sam=round(float(score), 3), sam_geo=[np.round(gs['center'], 3).tolist(), round(gs['length'], 3)])
        if valid(gs):
            cands.append(('sam', gs))
            rl = _f21_relook(st, f, mask, name, gs, cloud, tz_obj, h)
            if rl is not None:
                rec['relook'] = rl
    except Exception as exc:
        rec['sam_error'] = f'{type(exc).__name__}: {exc}'[:160]
    try:
        gd = _depth_object(st, f, R, h, L, w, float(g2.get('top', g2['top_local'])),
                           win=float(st['p'].get('depth_window', .03)))
        rec['depth_geo'] = [np.round(gd['center'], 3).tolist(), round(gd['length'], 3), round(gd['width_local'], 3)]
        if valid(gd):
            cands.append(('depth', gd))
    except Exception as exc:
        rec['depth_error'] = f'{type(exc).__name__}: {exc}'[:160]
    if not cands:
        rec.update(ok=False, frame=f['frame'])
        ctx.log('relocalize', **rec)
        if 'sam_error' in rec and 'depth_error' in rec:
            st['f21_reloc_empty'] = name
        return None
    src, g = min(cands, key=lambda x: abs(x[1]['length'] - L))
    rec['src'] = src
    a = np.asarray(g['axis'], float)
    heading = a if a @ h >= 0 else -a
    rec.update(frame=f['frame'], center=np.round(g['center'], 3).tolist(), length=round(g['length'], 3),
               width=round(g['width_local'], 3), heading_dot=round(float(heading @ h), 3))
    moved = float(np.linalg.norm(np.asarray(g['center']) - R))
    if moved > max_move or g['length'] < .5 * L or g['length'] > 1.4 * L + .03:
        rec['ok'] = False
        ctx.log('relocalize', **rec)
        return None
    rec['ok'] = True
    rk = _f21(st, 'relook')
    rl = rec.get('relook')
    if rk and rk.get('act', False) and rl and src == 'sam' and name in rk.get('names', ['car', 'shoe', 'electric_toothbrush']) \
            and rl.get('dot', 1.) < 0 and (stage is None or str(stage).startswith('relay_')):
        m1 = (st.get('f21_head', {}).get(name) or {}).get('margin')
        m2 = rl.get('margin')
        if m2 is not None and float(m2) >= float(rk.get('min_margin', .05)) and \
                (m1 is None or float(m2) >= float(rk.get('ratio', 1.5)) * float(m1)):
            heading = -heading
            rec['relook_flip'] = True
            ctx.log('f21_relook_flip', name=name, m1=m1, m2=m2, cue=rl.get('cue'))
    ctx.log('relocalize', **rec)
    return dict(g2, center=g['center'], axis=[float(heading[0]), float(heading[1])],
                heading=[float(heading[0]), float(heading[1])], top_local=g['top_local'], top=g['top'])


def _reobserve_box(ctx, st):
    perc, table_z, box = ctx.perception, st['table_z'], st['box']
    c, u, front = _box_axes(st)
    Lb, Wb = float(box['length']), float(box['width'])
    p = st['p']
    rec = dict(old_center=np.round(c, 3).tolist())
    try:
        f = _frame(ctx, st, 'box_check')
        cloud = perc.exclude(frame_cloud(f, stride=2))
        gc, gu, n_in, n_all, frac = fit_box_rect(cloud, table_z, float(box['rim_z']), Lb, Wb, c, u,
                                                  search=float(p.get('box_fit_search', .20)),
                                                  ang_deg=float(p.get('box_fit_ang', 45.)))
        rec.update(frame=f['frame'], center=np.round(gc, 3).tolist(), axis=np.round(gu, 3).tolist(),
                   inliers=n_in, points=n_all, frac=round(frac, 3))
    except Exception as exc:
        rec.update(ok=False, error=f'{type(exc).__name__}: {exc}'[:200])
        st['box_check_raw'] = (None, None, False)
        ctx.log('box_check', **rec)
        return False
    ok = n_in >= int(p.get('box_fit_min_inliers', 150)) and frac >= float(p.get('box_fit_min_frac', .35))
    moved = float(np.linalg.norm(np.asarray(gc) - c))
    turn = math.degrees(math.acos(min(1., abs(float(np.asarray(gu) @ u)))))
    rec.update(ok=ok, moved=round(moved, 4), turn_deg=round(turn, 1))
    st['last_box_move'] = (moved, turn) if ok else None
    st['box_check_raw'] = (moved, turn, ok)
    st['box_check_frac'] = frac
    if ok and (moved > float(p.get('box_move_tol', .008)) or turn > 2.5):
        u_new = np.asarray(gu, float)
        ang = math.atan2(u_new[1], u_new[0]) - math.atan2(u[1], u[0])
        Rz = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        cloud0 = np.asarray(box['cloud'], float).copy()
        cloud0[:, :2] = (cloud0[:, :2] - c) @ Rz.T + np.asarray(gc, float)
        st['box'] = dict(box, center=list(gc), long_axis=[float(u_new[0]), float(u_new[1])],
                         short_axis=[float(-u_new[1]), float(u_new[0])], cloud=cloud0)
        st['end_memo'] = {}
        rec['adopted'] = True
        st['box_version'] = st.get('box_version', 0) + 1
        _set_obstacles(st)
    sr = dict(p.get('soft_release') or {})
    if sr.get('enabled', False):
        c2, u2, f2 = _box_axes(st)
        rel = cloud[:, :2] - c2
        a, b = rel @ u2, rel @ f2
        inset = float(sr.get('inset', .02))
        inn = (np.abs(a) < Lb / 2 - inset) & (np.abs(b) < Wb / 2 - inset) & np.isfinite(cloud).all(1) & \
            (cloud[:, 2] < float(st['box']['rim_z']) + .05)
        st['box_inner'] = np.c_[a[inn], b[inn], cloud[inn, 2]]
        rec['inner_pts'] = int(inn.sum())
    ctx.log('box_check', **rec)
    return ok


def _box_far(st):
    io = st['io']
    c = np.asarray(st['box']['center'], float)
    return min(float(np.linalg.norm(c - io.base_transform(a)[:2, 3])) for a in io.arms)


def _wall_gap(st, g):
    """(centre gap, edge gap, lateral overlap) of a table object to the box's front (robot-side) long wall."""
    box = st['box']
    c, u, front = _box_axes(st)
    Lb, W = float(box['length']), float(box['width'])
    oc = np.asarray(g['center'], float)
    cg = float((oc - c) @ front) - W / 2
    pts = np.asarray(g.get('cloud', np.zeros((0, 3))), float)
    if len(pts) >= 10:
        rel = pts[:, :2] - pts[:, :2].mean(0) + oc - c
        a, b = rel @ u, rel @ front
        lane = np.abs(a) < Lb / 2 + .01
        if int(lane.sum()) < 5:
            return cg, None, False
        return cg, float(np.min(b[lane])) - W / 2, True
    ax = unit(np.asarray(g.get('axis', u), float))
    half = .5 * float(g.get('length', .1)) * abs(float(ax @ u)) + .5 * float(g.get('width_local', .03))
    over = abs(float((oc - c) @ u)) < Lb / 2 + half
    return cg, cg - .5 * float(g.get('width_local', .03)) - .5 * float(g.get('length', .1)) * abs(float(ax @ front)), over


def _wall_clear(ctx, st, name, g):
    """A low object lying against the box's front wall cannot be pinched (the outer finger/palm lands on
    the wall: grasp_blocked, box pushed). Shove the box away from the robot by pinching the wall top
    (fingers above the object) so the object gets a free side. Returns True when the box was moved."""
    p = st['p']
    wc = dict(p.get('wall_shove') or {})
    wr = _f21(st, 'wall_retry')
    forced = False
    if not wc.get('enabled', False) and wr and name in wr.get('names', ['electric_toothbrush', 'hammer']) and \
            any(x[0] in wr.get('after', ['lost_before_carry', 'grasp_blocked']) for x in st.get('f21_fail', {}).get(name, [])):
        wc = dict(wc, **{k: v for k, v in wr.items() if k not in ('enabled', 'names', 'after')}, enabled=True)
        forced = True
    if not wc.get('enabled', False) or st.get('box') is None:
        return False
    done = st.setdefault('wall_cleared', {})
    if done.get(name, 0) >= int(wc.get('per_object', 1)) or st.get('shoves', 0) >= int(wc.get('max_total', 3)):
        return False
    if st['mv'].remaining() < st['mv'].reserve + 2 * int(p.get('min_actions_per_object', 110)) + 100:
        return False
    cg, eg, over = _wall_gap(st, g)
    if not over or cg < -.01:
        return False
    if not (cg < float(wc.get('center_gap', .075)) or (eg is not None and eg < float(wc.get('edge_gap', .045)))):
        return False
    rim = float(st['box']['rim_z'])
    top = float(g.get('top_local', g.get('top', 0.)) or 0.)
    dp = dict(p.get('drag') or {})
    if top > rim - float(dp.get('overlap', .035)) - float(wc.get('top_margin', .015)):
        ctx.log('wall_clear_skip', name=name, why='tall', top=round(top, 3), cg=round(cg, 3))
        return False
    D = min(max(float(wc.get('target_gap', .095)) - cg, float(wc.get('min_d', .03))), float(wc.get('max_d', .07)))
    done[name] = done.get(name, 0) + 1
    ctx.log('wall_shove', name=name, cg=round(cg, 3), eg=None if eg is None else round(eg, 3), D=round(D, 3), top=round(top, 3))
    ok = _drag_back(ctx, st, f'wall_{name}', push=D)
    if ok:
        st['shoves'] = st.get('shoves', 0) + 1
    if forced:
        ctx.log('f21_wall_retry', name=name, ok=bool(ok), cg=round(cg, 3), D=round(D, 3))
    return ok


def _drag_lateral(st, c, u, front, W, Lb, D_front, bases, dp, lc):
    target_r = float(dp.get('target_r', .42))
    rnear = lambda x: min(float(np.linalg.norm(x - b)) for b in bases.values())
    min_fy = float(dp.get('min_front_y', -.17))
    r0 = rnear(c + front * D_front)
    if r0 <= target_r + 1e-6:
        return []
    out = []
    land = float(lc.get('land_pad', 0.))
    P = [np.asarray(g2.get('cloud', np.zeros((0, 3))), float)[:, :2] for _, g2 in st.get('todo', [])]
    P = np.concatenate([x for x in P if len(x)] or [np.zeros((0, 2))])
    if land > 0 and len(P):
        rel0 = P - c
        P = P[~((np.abs(rel0 @ u) < Lb / 2 + land) & (np.abs(rel0 @ front) < W / 2 + land))]
    for s in (1., -1.):
        best = None
        free = float(lc.get('max_lat', .2))
        for n2, g2 in st.get('todo', []):
            pts = np.asarray(g2.get('cloud', np.zeros((0, 3))), float)
            if not len(pts):
                continue
            rel = pts[:, :2] - c
            a, b = (rel @ u) * s, rel @ front
            lane = (a > Lb / 2 - .01) & (np.abs(b) < W / 2 + float(lc.get('lane_pad', .03)))
            if int(lane.sum()) >= 10:
                free = min(free, float(np.min(a[lane])) - Lb / 2 - float(dp.get('blocker_gap', .04)))
        for Dl in np.arange(float(lc.get('min_lat', .03)), free + 1e-9, .01):
            for Df in np.arange(0., D_front + 1e-9, .005):
                c2 = c + front * Df + u * s * Dl
                if abs(float(c2[0])) > float(lc.get('max_abs_x', .3)):
                    continue
                if min(float((c2 + front * W / 2 + u * k * Lb / 2)[1]) for k in (-1., 1.)) < min_fy:
                    continue
                n = math.hypot(Df, Dl)
                if n > float(lc.get('max_norm', .2)):
                    continue
                if land > 0 and len(P):
                    rel = P - c2
                    if int(np.sum((np.abs(rel @ u) < Lb / 2 + land) & (np.abs(rel @ front) < W / 2 + land))) >= 10:
                        continue
                r = rnear(c2)
                key = (r > target_r + 1e-6, n if r <= target_r + 1e-6 else r)
                if best is None or key < best[0]:
                    best = (key, float(Df), float(s * Dl), r, free)
        if best is not None and r0 - best[3] >= float(lc.get('min_gain', .02)):
            out.append(best)
    return sorted(out, key=lambda b: b[0])


def _drag_back(ctx, st, why, push=None):
    """Pull a box that sits (or was pushed) out of reach back toward the robots: pinch the top of its front
    (robot-side) wall with the fingers straddling it and pull along the wall's outward normal at ~6 mm per
    action, then open and lift (sibling branch r1F_dragbox: 14 pinches, no tip-over, yaw change 0-9 deg).
    Target: box centre ``target_r`` from the nearest arm base, front wall no nearer than ``min_front_y``
    (the start hand pose at y~-0.21 must stay clear). Returns True when the box was pulled."""
    io, mv, p = st['io'], st['mv'], st['p']
    dp = dict(p.get('drag') or {})
    if dp.get('reobserve', False):
        _reobserve_box(ctx, st)
    box = st['box']
    c, u, front = _box_axes(st)
    W, rim = float(box['width']), float(box['rim_z'])
    bases = {a: io.base_transform(a)[:2, 3] for a in io.arms}
    target_r = float(dp.get('target_r', .42))
    D = 0.
    for k in range(1, 41):
        Dk = .005 * k
        c2 = c + front * Dk
        if c2[1] - W / 2 < float(dp.get('min_front_y', -.17)):
            break
        D = Dk
        if min(float(np.linalg.norm(c2 - b)) for b in bases.values()) <= target_r:
            break
    D = min(D, float(dp.get('max_d', .16)))
    Lb = float(box['length'])
    block = []
    sgn = 1.
    if push is not None:
        D, sgn = float(push), -1.
        for n2, g2 in st.get('todo', []):
            pts = np.asarray(g2.get('cloud', np.zeros((0, 3))), float)
            if not len(pts):
                continue
            rel = pts[:, :2] - c
            a, b = rel @ u, -(rel @ front)
            lane = (np.abs(a) < Lb / 2 + .06) & (b > W / 2 - .01)
            if int(lane.sum()) >= 10:
                free = float(np.min(b[lane])) - W / 2 - float(dp.get('blocker_gap', .04))
                block.append((n2, round(free, 3)))
                D = min(D, free)
    for n2, g2 in ([] if push is not None else st.get('todo', [])):
        pts = np.asarray(g2.get('cloud', np.zeros((0, 3))), float)
        if not len(pts):
            continue
        rel = pts[:, :2] - c
        a, b = rel @ u, rel @ front
        lane = (np.abs(a) < Lb / 2 + .06) & (b > W / 2 - .01)
        if int(lane.sum()) >= 10:
            free = float(np.min(b[lane])) - W / 2 - float(dp.get('blocker_gap', .04))
            block.append((n2, round(free, 3)))
            D = min(D, free)
    info = dict(why=why, blockers=block, center=np.round(c, 3).tolist(), r_near=round(_box_far(st), 3), D=round(D, 3))
    lc = dict(dp.get('lateral') or {}) if push is None else {}
    lat, tall_a, cands = 0., [], [None]
    if lc.get('enabled', False):
        min_d = float(dp.get('min_d', .04))
        lats = _drag_lateral(st, c, u, front, W, Lb, D if D >= min_d else 0., bases, dp, lc)
        if lats:
            if D >= min_d:
                cands = lats + [None]
            else:
                cands = lats
            info['lat_cands'] = [(round(b[1], 3), round(b[2], 3), round(b[3], 3)) for b in lats]
            z_hit = rim - float(dp.get('overlap', .035)) - float(lc.get('z_margin', .012))
            for n2, g2 in st.get('todo', []):
                pts = np.asarray(g2.get('cloud', np.zeros((0, 3))), float)
                if len(pts):
                    rel = pts[:, :2] - c
                    a, b = rel @ u, rel @ front
                    tall = (np.abs(b - W / 2) < float(lc.get('finger_band', .05))) & (pts[:, 2] > z_hit)
                    tall_a += [float(x) for x in a[tall]]
            info['n_tall'] = len(tall_a)
            info['tall_a'] = [round(min(tall_a), 3), round(max(tall_a), 3)] if tall_a else None
    if cands == [None] and D < (float(dict(p.get('wall_shove') or {}).get('min_d', .03)) - 1e-6 if push is not None else float(dp.get('min_d', .04))):
        ctx.log('drag_skip', **info)
        return False
    overlap = float(dp.get('overlap', .035))
    R = down_frame(yaw_of(front))
    wall_xy = c + front * (W / 2 - float(dp.get('wall', .004)) / 2)
    plan, tried = None, []
    fh = float(lc.get('finger_halfwidth', .05))
    D_straight = D
    for cand in cands:
        D, lat = (D_straight, 0.) if cand is None else (cand[1], cand[2])
        pull = front * D * sgn + u * lat
        for arm in sorted(io.arms, key=lambda a: (lat != 0. and float((bases[a] - c) @ u) * lat < 0,
                                                  np.linalg.norm(bases[a] - wall_xy))):
            side = float(np.sign((bases[arm] - c) @ u) or 1.)
            for tilt in dp.get('tilts', [0, 15, 30]):
                for off in (lc.get('offsets', [0., .03, -.03, .06, -.06]) if lat != 0. else dp.get('offsets', [0., .03])):
                    if lat != 0.:
                        a0 = side * float(off)
                        lo, hi = min(a0, a0 + lat) - fh, max(a0, a0 + lat) + fh
                        if abs(a0) > Lb / 2 - .03 or any(lo < x < hi for x in tall_a):
                            continue
                        if info['r_near'] > float(lc.get('edge_r', 9.)) and abs(float(off)) > float(lc.get('edge_max_off', 9.)):
                            continue
                    xy0 = wall_xy + u * side * float(off)
                    xy1 = xy0 + pull
                    Rt = tilted(R, bases[arm], xy0, float(tilt))
                    low = io.hand_min_z(arm, pose([0., 0., 0.], Rt))
                    z_p = rim - overlap - low
                    up = -Rt[:, 0]
                    poses = [pose(np.r_[xy0, z_p] + up * .07, Rt), pose([*xy0, z_p], Rt), pose([*xy1, z_p], Rt),
                             pose(np.r_[xy1, z_p] + up * .08, Rt)]
                    qs = mv.chain_ik(arm, poses, st['ready_q'][arm], piece=.015)
                    tried.append((arm, tilt, off, qs is not None))
                    if qs is not None:
                        plan = dict(arm=arm, off=off, qs=qs, z_p=z_p, tilt=tilt)
                        break
                if plan:
                    break
            if plan:
                break
        if plan:
            if cand is not None:
                info.update(lat=round(lat, 3), D=round(D, 3), r_after=round(cand[3], 3), lat_free=round(cand[4], 3))
            else:
                info.update(D=round(D, 3))
            break
    info['tried'] = tried
    if plan is None:
        ctx.log('drag_infeasible', **info)
        return False
    arm, qs = plan['arm'], plan['qs']
    a0 = io.action_count
    info.update(arm=arm, offset=plan['off'], tilt=plan['tilt'], z_pinch=round(plan['z_p'], 3))
    try:
        for other in io.arms:
            if other != arm:
                _to_park(st, other)
        _to_ready(st, arm)
        mv.run_pieces(arm, qs[0], 1, cap=_park_cap(p), settle=3)
        mv.run_pieces(arm, qs[1], 1, cap=.06, final_tol=.008, settle=6)
        mv.hold(arm, 0, int(dp.get('close_actions', 14)))
        pinched, info['pinch_fingers'] = _held(io, arm, p, ctx.skills)
        if not pinched:
            info['state'] = 'pinch_missed'
            mv.hold(arm, 1, int(p.get('open_actions', 8)))
            mv.run_pieces(arm, qs[1][::-1] + [qs[0][-1]], 1, cap=.1, final_tol=.02, settle=1)
        else:
            mv.run_pieces(arm, qs[2], 0, cap=float(dp.get('cap', .012)), final_tol=.01, settle=6)
            info['end_err'] = round(float(np.linalg.norm(io.tcp(arm)[:2, 3] - mv.chain[arm].fk(qs[2][-1])[:2, 3])), 4)
            mv.hold(arm, 1, int(p.get('open_actions', 8)))
            info['state'] = 'pulled'
            mv.run_pieces(arm, qs[3], 1, cap=.1, final_tol=.02, settle=1)
        _to_ready(st, arm)
        _to_park(st, arm)
    except IKFailure as exc:
        info['error'] = f'{type(exc).__name__}: {exc}'[:300]
        try:
            _recover(ctx, st)
        except IKFailure:
            pass
    info['actions'] = io.action_count - a0
    st['drags'] = st.get('drags', 0) + 1
    ctx.log('drag_box', **info)
    ver = st.get('box_version', 0)
    fit_ok = _reobserve_box(ctx, st)
    if info.get('state') == 'pulled' and not fit_ok and st.get('box_version', 0) == ver:
        shift = pull
        cloud0 = np.asarray(box['cloud'], float).copy()
        cloud0[:, :2] += shift
        st['box'] = dict(box, center=list(c + shift), cloud=cloud0)
        st['end_memo'] = {}
        st['box_version'] = ver + 1
        _set_obstacles(st)
        ctx.log('drag_assumed_shift', shift=np.round(shift, 3).tolist())
    return info.get('state') == 'pulled'


def _box_dev(st):
    """Signed angle (deg, -90..90] of the tracked box long axis from world x."""
    u = np.asarray(st['box']['long_axis'], float)
    a = math.degrees(math.atan2(u[1], u[0])) % 180.
    return a - 180. if a > 90. else a


def _maybe_rotate(ctx, st, where):
    rp = dict(st['p'].get('rotate') or {})
    if not rp.get('enabled', False) or st.get('rotations', 0) >= int(rp.get('max_rot', 2)):
        return False
    if abs(_box_dev(st)) <= float(rp.get('thr', 28.)):
        return False
    mv = st['mv']
    if mv.remaining() < mv.reserve + int(rp.get('min_actions', 90)):
        return False
    try:
        return _rotate_box(ctx, st, where)
    except OutOfActions:
        raise
    except (IKFailure, ValueError) as exc:
        ctx.log('rotate_box', why=where, state='error', error=f'{type(exc).__name__}: {exc}'[:300])
        try:
            _recover(ctx, st)
        except IKFailure:
            pass
        return False


def _rotate_box(ctx, st, why):
    io, mv, p = st['io'], st['mv'], st['p']
    rp = dict(p.get('rotate') or {})
    dp = dict(p.get('drag') or {})
    st['box_check_frac'] = 0.
    fit_ok = _reobserve_box(ctx, st)
    dev = _box_dev(st)
    info = dict(why=why, dev=round(dev, 1), frac=round(float(st.get('box_check_frac', 0.)), 3))
    if not fit_ok or st['box_check_frac'] < float(rp.get('min_frac', .40)):
        ctx.log('rotate_box', state='poor_fit', **info)
        return False
    if abs(dev) <= float(rp.get('thr', 28.)):
        ctx.log('rotate_box', state='within', **info)
        return False
    st['rotations'] = st.get('rotations', 0) + 1
    box = st['box']
    c, u, front = _box_axes(st)
    Lb, W, rim = float(box['length']), float(box['width']), float(box['rim_z'])
    full = -math.copysign(min(abs(dev) - float(rp.get('target', 0.)), float(rp.get('max_turn', 50.))), dev)
    bases = {a: io.base_transform(a)[:2, 3] for a in io.arms}
    rot2 = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    P = [np.asarray(g2.get('cloud', np.zeros((0, 3))), float)[:, :2] for _, g2 in st.get('todo', [])]
    P = np.concatenate([x for x in P if len(x)] or [np.zeros((0, 2))])
    pad = float(rp.get('sweep_pad', .015))
    if len(P):
        rel0 = P - c
        P = P[~((np.abs(rel0 @ u) < Lb / 2 + pad) & (np.abs(rel0 @ front) < W / 2 + pad))]

    def swept_clear(th):
        for k in range(1, 7):
            Rk = rot2(math.radians(th) * k / 6)
            uk, fk = Rk @ u, Rk @ front
            rel = P - c
            if len(P) and int(np.sum((np.abs(rel @ uk) < Lb / 2 + pad) & (np.abs(rel @ fk) < W / 2 + pad))) >= 10:
                return False
        return True

    turns = []
    for frac in (1., .75, .5):
        th = full * frac
        if abs(dev + th) <= 40. - float(rp.get('margin', 8.)) or frac == 1.:
            if swept_clear(th):
                turns.append(th)
    if not turns:
        ctx.log('rotate_box', state='swept_blocked', **info)
        return False
    overlap = float(dp.get('overlap', .035))
    wall_in = float(dp.get('wall', .004)) / 2
    end_in = float(rp.get('end_in', .035))
    plan, tried = None, []
    for th in turns:
        K = max(2, int(math.ceil(abs(th) / float(rp.get('step_deg', 6.)))))
        ends = []
        for s in (1., -1.):
            xy0 = c + front * (W / 2 - wall_in) + u * s * (Lb / 2 - end_in)
            vel = math.radians(th) * np.array([-(xy0 - c)[1], (xy0 - c)[0]])
            ends.append((-float(vel @ front), s, xy0))
        ends.sort(key=lambda e: e[0])
        for _, s, xy0 in ends:
            for arm in sorted(io.arms, key=lambda a: np.linalg.norm(bases[a] - xy0)):
                for tilt in rp.get('tilts', [0, 15, 30]):
                    Rt0 = tilted(down_frame(yaw_of(front)), bases[arm], xy0, float(tilt))
                    low = io.hand_min_z(arm, pose([0., 0., 0.], Rt0))
                    z_p = rim - overlap - low
                    up0 = -Rt0[:, 0]
                    arc = []
                    for k in range(1, K + 1):
                        t = math.radians(th) * k / K
                        xyk = c + rot2(t) @ (xy0 - c)
                        Rk = tilted(down_frame(yaw_of(front) + t), bases[arm], xyk, float(tilt))
                        arc.append(pose([*xyk, z_p], Rk))
                    upk = -arc[-1][:3, 0]
                    poses = [pose(np.r_[xy0, z_p] + up0 * .07, Rt0), pose([*xy0, z_p], Rt0), *arc,
                             pose(arc[-1][:3, 3] + upk * .08, arc[-1][:3, :3])]
                    qs = mv.chain_ik(arm, poses, st['ready_q'][arm], piece=.015)
                    tried.append((arm, s, tilt, round(th, 1), qs is not None))
                    if qs is not None:
                        plan = dict(arm=arm, s=s, tilt=tilt, th=th, qs=qs, z_p=z_p, K=K)
                        break
                if plan:
                    break
            if plan:
                break
        if plan:
            break
    info['tried'] = tried
    if plan is None:
        ctx.log('rotate_box', state='infeasible', **info)
        return False
    arm, qs, K = plan['arm'], plan['qs'], plan['K']
    a0 = io.action_count
    info.update(arm=arm, end=plan['s'], tilt=plan['tilt'], turn=round(plan['th'], 1), z_pinch=round(plan['z_p'], 3))
    for other in io.arms:
        if other != arm:
            _to_park(st, other)
    _to_ready(st, arm)
    mv.run_pieces(arm, qs[0], 1, cap=_park_cap(p), settle=3)
    mv.run_pieces(arm, qs[1], 1, cap=.06, final_tol=.008, settle=6)
    mv.hold(arm, 0, int(dp.get('close_actions', 14)))
    pinched, info['pinch_fingers'] = _held(io, arm, p, ctx.skills)
    if not pinched:
        info['state'] = 'pinch_missed'
        mv.hold(arm, 1, int(p.get('open_actions', 8)))
        mv.run_pieces(arm, qs[1][::-1] + [qs[0][-1]], 1, cap=.1, final_tol=.02, settle=1)
    else:
        for k in range(K):
            mv.run_pieces(arm, qs[2 + k], 0, cap=float(rp.get('cap', .012)), final_tol=.01, settle=2 if k < K - 1 else 6)
        mv.hold(arm, 1, int(p.get('open_actions', 8)))
        info['state'] = 'turned'
        mv.run_pieces(arm, qs[2 + K], 1, cap=.1, final_tol=.02, settle=1)
    _to_ready(st, arm)
    _to_park(st, arm)
    info['actions'] = io.action_count - a0
    ver = st.get('box_version', 0)
    fit_ok = _reobserve_box(ctx, st)
    if info['state'] == 'turned' and not fit_ok and st.get('box_version', 0) == ver:
        Rz = rot2(math.radians(plan['th']))
        u2 = Rz @ u
        cloud0 = np.asarray(box['cloud'], float).copy()
        cloud0[:, :2] = (cloud0[:, :2] - c) @ Rz.T + c
        st['box'] = dict(box, long_axis=[float(u2[0]), float(u2[1])], short_axis=[float(-u2[1]), float(u2[0])], cloud=cloud0)
        st['end_memo'] = {}
        st['box_version'] = ver + 1
        _set_obstacles(st)
        info['assumed'] = True
    info['dev_after'] = round(_box_dev(st), 1)
    ctx.log('rotate_box', **info)
    st['acted_since_survey'] = True
    return info['state'] == 'turned'


def _soft_descend(ctx, st, arm, plan, f_closed, log):
    io, mv, p = st['io'], st['mv'], st['p']
    sr = dict(p.get('soft_release') or {})
    if not sr.get('enabled', False) or plan.get('kind') != 'box':
        return None
    if sr.get('objects') is not None and st['leg_name'] not in sr['objects']:
        return None
    box = st['box']
    c, u, front = _box_axes(st)
    T0 = io.tcp(arm, q=np.asarray(io.q[arm], float))
    zm = float(io.tcp(arm)[2, 3])
    lag0 = zm - float(T0[2, 3])
    bottom = float(box['rim_z']) - float(p.get('release_below_rim', .02)) + zm - float(plan.get('z_rel', zm))
    floor = float(st['table_z']) + float(sr.get('floor', .01))
    top, src = floor, 'floor'
    P = st.get('box_inner')
    d = np.asarray(plan['dest'], float)[:2] - c
    da, db = float(d @ u), float(d @ front)
    L, w = float(plan.get('L', .16)), float(plan.get('w', .05))
    if P is not None and len(P):
        near = (np.abs(P[:, 0] - da) < .5 * L + .01) & (np.abs(P[:, 1] - db) < .5 * w + .01)
        if int(near.sum()) >= int(sr.get('min_pts', 20)):
            top = max(floor, float(np.percentile(P[near, 2], float(sr.get('pct', 90)))))
            src = 'inner'
        elif st.get('lanes'):
            log.update(soft=dict(skip='few_pts', n=int(near.sum())))
            return None
    elif st.get('lanes'):
        log.update(soft=dict(skip='no_inner'))
        return None
    drop = min(bottom - top - float(sr.get('margin', .012)), float(sr.get('max_drop', .08)))
    rec = dict(bottom=round(bottom, 3), top=round(top, 3), src=src, drop=round(drop, 3))
    log.update(soft=rec)
    if drop < float(sr.get('min_drop', .01)):
        return None
    R = np.asarray(T0[:3, :3], float)
    if sr.get('level', False) and plan.get('tilt'):
        R = down_frame(math.atan2(float(T0[1, 1]), float(T0[0, 1])))
    col = st.get('col')
    need = int(p.get('coll_min_hits', 2))
    zt = float(T0[2, 3]) - drop
    q_goal = None
    while zt < float(T0[2, 3]) - .005:
        Tg = pose([*T0[:3, 3][:2], zt], R)
        q = mv.chain_ik(arm, [Tg], np.asarray(io.q[arm], float), piece=.02)
        if q is not None:
            q = q[-1][-1]
            if col is None or col.tree is None or \
                    sum(col.hits(arm, q, finger=f_closed, fingers=False).values()) < need:
                q_goal = q
                break
        zt += .01
    if q_goal is None:
        rec.update(result='no_pose')
        return None
    rec.update(z_goal=round(zt, 3))
    lag_tol = float(sr.get('lag', .004))
    step = float(sr.get('step', .015))
    z = float(T0[2, 3])
    n = 0
    a0 = io.action_count
    try:
        while z > zt + 1e-4:
            z = max(zt, z - step)
            frac = min(1., (float(T0[2, 3]) - z) / max(1e-6, float(T0[2, 3]) - zt))
            Rk = Slerp([0, 1], Rotation.from_matrix([T0[:3, :3], R]))(frac).as_matrix()
            q = mv.solve_near(arm, pose([*T0[:3, 3][:2], z], Rk), np.asarray(io.q[arm], float), allow_native=False)
            if q is None:
                rec.update(result='ik_stop')
                break
            mv.joints_to({arm: q}, cap=float(sr.get('cap', .04)), tol=.004, settle=int(sr.get('settle', 4)))
            n += 1
            lag = float(io.tcp(arm)[2, 3] - io.tcp(arm, q=np.asarray(io.q[arm], float))[2, 3]) - lag0
            if lag > lag_tol:
                rec.update(result='contact', lag=round(lag, 4))
                Tm = io.tcp(arm)
                Tm[2, 3] += .002
                qb = mv.solve_near(arm, Tm, np.asarray(io.q[arm], float), allow_native=False)
                if qb is not None:
                    mv.joints_to({arm: qb}, cap=.04, tol=.004, settle=2)
                break
        else:
            rec.update(result='reached')
    except IKFailure:
        rec.update(result='ik_err')
    rec.update(steps=n, actions=io.action_count - a0, z_end=round(float(io.tcp(arm)[2, 3]), 3))
    return T0


def _execute(ctx, st, name, plan, leg):
    io, mv, p = st['io'], st['mv'], st['p']
    arm, yg = plan['arm'], plan['yg']
    st['leg_name'] = name
    S = plan['segs']
    held_cap, tilt_cap = float(p.get('held_cap', .08)), float(p.get('tilt_cap', .06))
    slow = float(p.get('slow_carry', {}).get(name, 1.))
    held_cap, tilt_cap = held_cap * slow, tilt_cap * slow
    log = dict(name=name, leg=leg, kind=plan['kind'], arm=arm, yaw_grasp=round(math.degrees(yg), 1), tilt=plan['tilt'],
               turn=round(math.degrees(plan['delta']), 1), grasp_tilt=plan.get('grasp_tilt', 0),
               center=np.round(plan['center'], 3).tolist(), dest=np.round(plan['dest'], 3).tolist(), z_grasp=round(float(plan['T_g'][2, 3]), 3),
               hang=round(plan['hang'], 3), z_carry=round(float(plan['z_carry']), 3),
               z_release=round(float(plan['z_rel']), 3), sv=plan.get('sv'), su=plan.get('su'),
               z_low=None if plan.get('z_low') is None else round(float(plan['z_low']), 3),
               slide_extra=plan.get('slide_extra'))
    if plan.get('f21_rh') is not None:
        log['relax_hits'] = plan['f21_rh']
    a0 = io.action_count
    marks = {}
    held = False

    def lost(where, **extra):
        log.update(extra)
        mv.hold(arm, 1, 4)
        T = io.tcp(arm)
        T[2, 3] += .05
        try:
            mv.line(arm, T, 1)
        except IKFailure:
            pass
        _to_ready(st, arm)
        log.update(result=where, actions=io.action_count - a0, marks=marks)
        st['last_result'] = where
        ctx.log('object_attempt', **log)
        return False

    try:
        _to_ready(st, arm)
        w_obj = plan.get('w', plan['g'].get('width_local', .05))
        grip_pre = _grip_f(st, p, plan['T_g'], w_obj)[1]
        log['grip_pre'] = round(grip_pre, 3)
        if 'prehover' in S:
            log['prehover'] = True
            mv.run_pieces(arm, S['prehover'], grip_pre, settle=1)
        mv.run_pieces(arm, S['hover'], grip_pre, settle=2)
        marks['hover'] = io.action_count - a0
        mv.run_pieces(arm, S['grasp'], grip_pre, cap=.08, final_tol=.008, settle=8)
        marks['at_grasp'] = io.action_count - a0
        ev = io.tcp(arm)[:3, 3] - plan['T_g'][:3, 3]
        log['grasp_tcp_err'] = round(float(np.linalg.norm(ev)), 4)
        log['grasp_err_vec'] = np.round(ev, 4).tolist()
        tol_b = float(p.get('grasp_block_tol', .008))
        if tol_b > 0 and float(np.linalg.norm(ev)) > tol_b:
            h = unit(np.asarray(plan['g'].get('heading', [1., 0.]), float))
            sh = float(plan.get('shift', 0.) or 0.)
            step_s = -math.copysign(float(p.get('block_shift', .015)), sh) if abs(sh) > 1e-6 else 0.
            T_up = io.tcp(arm)
            T_up[2, 3] += float(p.get('block_rise', .04))
            mv.line(arm, T_up, grip_pre, piece=.03, settle=2)
            T2 = np.asarray(plan['T_g'], float).copy()
            T2[:2, 3] += h * step_s
            mv.line(arm, T2, grip_pre, piece=.02, cap=.08, final_tol=.008, settle=8)
            ev2 = io.tcp(arm)[:3, 3] - T2[:3, 3]
            log.update(block_retry=True, block_shift=round(step_s, 3), grasp_err_vec2=np.round(ev2, 4).tolist())
            if float(np.linalg.norm(ev2)) > tol_b:
                bc = _f21(st, 'block_close')
                if not (bc and name in bc.get('names', ['shoe', 'car']) and
                        float(np.linalg.norm(ev2[:2])) <= float(bc.get('xy_tol', .012)) and
                        -.004 <= float(ev2[2]) <= float(bc.get('z_max', .02))):
                    st.setdefault('f21_fail', {}).setdefault(name, []).append(
                        ('grasp_blocked', plan['kind'], arm, abs(int(plan.get('grasp_tilt', 0) or 0)), round(float(ev2[2]), 3)))
                    return lost('grasp_blocked')
                log['f21_block_close'] = True
                ctx.log('f21_block_close', name=name, arm=arm, kind=plan['kind'], err=np.round(ev2, 4).tolist())
            if step_s:
                plan = dict(plan, off0=np.asarray(plan.get('off0', (0., 0.)), float) - h * step_s, force_replan=True)
        mv.hold(arm, 0, int(p.get('close_actions', 12)))
        held, fingers = _held(io, arm, p, ctx.skills)
        log.update(closed_fingers=fingers, held_after_close=held)
        mv.run_pieces(arm, S['lift'], 0, cap=held_cap, settle=3)
        marks['lifted'] = io.action_count - a0
        held, fingers = _held(io, arm, p, ctx.skills)
        log.update(lift_fingers=fingers, held_after_lift=held)
        if not held:
            st.setdefault('f21_fail', {}).setdefault(name, []).append(
                ('lost_before_carry', plan['kind'], arm, abs(int(plan.get('grasp_tilt', 0) or 0)), 0.))
            return lost('lost_before_carry')
        carry_labels = [f'carry{i}' for i in range(plan['ncarry'])]
        tail = ['release'] if plan['kind'] == 'relay' else ['entry_low', 'above', 'release', 'rise', 'out']
        if plan['kind'] == 'box' and p.get('measure_in_hand', True):
            m = _measure_in_hand(ctx, st, arm, dict(plan, name=name))
            if p.get('head_hang', {}).get('enabled', False):
                hh = _head_hang(ctx, st, arm, dict(plan, name=name), 0. if m is None else float(m[0]))
                if hh is not None:
                    m = (hh, None if m is None else m[1])
            if m is None and plan.get('force_replan'):
                m = (0., None)
            if m is not None:
                extra, off = m
                off0 = np.asarray(plan.get('off0', (0., 0.)), float)
                off = off0 if off is None else np.asarray(off, float)
                if abs(extra) > .004 or float(np.linalg.norm(off - off0)) > .006 or plan.get('force_replan'):
                    start_xy = io.tcp(arm)[:2, 3]
                    B = _box_path(st, arm, start_xy, yg, plan['delta'], plan['tilt'], plan['sv'], plan['su'],
                                  plan['hang'] + extra, plan['L'], plan['w'], float(io.tcp(arm)[2, 3]), off=off,
                                  extra=plan.get('slide_extra', 0.))
                    poses = B['carry'] + [B['entry_low'], B['above'], B['release'], B['rise'], B['out']]
                    qs = mv.chain_ik(arm, poses, np.asarray(io.q[arm], float))
                    if qs is not None:
                        carry_labels = [f'rc{i}' for i in range(len(B['carry']))]
                        S = dict(S, **dict(zip(carry_labels + tail, qs)))
                        plan = dict(plan, T_above=B['above'], T_entry=B['entry_low'], T_rise=B['rise'], T_out=B['out'],
                                    dest=B['dest_t'])
                        if p.get('soft_release'):
                            plan['z_rel'] = float(B['E']['z_rel'])
                        log.update(replanned=True, dest_t=np.round(B['dest_t'], 3).tolist(),
                                   z_low=round(B['E']['z_low'], 3), z_release=round(B['E']['z_rel'], 3),
                                   z_carry=round(B['z_c'], 3))
                    else:
                        log.update(replanned=False)
        for i, lab in enumerate(carry_labels, 1):
            mv.run_pieces(arm, S[lab], 0, cap=held_cap, settle=3 if i == len(carry_labels) else 1)
            if not _held(io, arm, p, ctx.skills)[0]:
                return lost('lost_in_carry', lost_at_waypoint=i, of=len(carry_labels))
        marks['carried'] = io.action_count - a0
        if plan['kind'] == 'box':
            mv.run_pieces(arm, S['entry_low'], 0, cap=tilt_cap, final_tol=.008, settle=10)
            sag = float(plan['T_entry'][2, 3] - io.tcp(arm)[2, 3])
            xy_err = float(np.linalg.norm(plan['T_entry'][:2, 3] - io.tcp(arm)[:2, 3]))
            log.update(entry_sag=round(sag, 4), entry_xy_err=round(xy_err, 4))
            if sag > float(p.get('sag_tol', .004)):
                lift = min(sag, float(p.get('sag_max', .04))) * float(p.get('sag_gain', 1.2))
                T_list = []
                for key in ('T_entry', 'T_above'):
                    T2 = np.asarray(plan[key], float).copy()
                    T2[2, 3] += lift
                    T_list.append(T2)
                T_rel = io.tcp(arm, q=S['release'][-1])
                T_rel[2, 3] += lift
                T_list.append(T_rel)
                T_list += [plan['T_rise'], plan['T_out']]
                qs = mv.chain_ik(arm, T_list, np.asarray(io.q[arm], float))
                if qs is not None:
                    mv.run_pieces(arm, qs[0], 0, cap=tilt_cap, final_tol=.008, settle=6)
                    S = dict(S, above=qs[1], release=qs[2], rise=qs[3], out=qs[4])
                    log.update(sag_lift=round(lift, 4), entry_sag_after=round(float(T_list[0][2, 3] - io.tcp(arm)[2, 3]), 4))
                else:
                    log.update(sag_lift=None)
            mv.run_pieces(arm, S['above'], 0, cap=tilt_cap, final_tol=.01, settle=6)
            log.update(above_sag=round(float(io.tcp(arm, q=S['above'][-1])[2, 3] - io.tcp(arm)[2, 3]), 4))
            marks['above'] = io.action_count - a0
            if not _held(io, arm, p, ctx.skills)[0]:
                log.update(lost_at='above')
        mv.run_pieces(arm, S['release'], 0, cap=.08, final_tol=.012, settle=4)
        marks['at_release'] = io.action_count - a0
        try:
            q_goal = S['release'][-1]
            log.update(release_tcp=np.round(io.tcp(arm)[:3, 3], 3).tolist(),
                       release_goal=np.round(io.tcp(arm, q=q_goal)[:3, 3], 3).tolist(),
                       release_joint_err=round(float(np.max(np.abs(io.joints(arm) - mv.unwrap(arm, q_goal, io.joints(arm))))), 3))
        except Exception:
            pass
        held, fingers = _held(io, arm, p, ctx.skills)
        log.update(release_fingers=fingers, held_at_release=held)
        if plan['kind'] == 'box':
            f_closed = float(np.clip(.5 * float(w_obj), -.01, .044))
            lo_s, hi_s = -.01, .044
            c_box, _, front = _box_axes(st)
            dv = abs(float((np.asarray(plan['dest'], float) - c_box) @ front))
            f_safe = float(st['box']['width']) / 2 - float(p.get('wall_clear', .02)) - .0034 - dv
            f_open = float(np.clip(f_safe, f_closed + float(p.get('release_open', .01)), hi_s))
            grip_out = float(np.clip((f_open - lo_s) / (hi_s - lo_s), .2, 1.))
            log.update(release_grip=round(grip_out, 3), closed_finger=round(f_closed, 4), f_safe=round(f_safe, 4))
            T_up = _soft_descend(ctx, st, arm, plan, f_closed, log)
            go = dict(p.get('gentle_open') or {})
            if go.get('enabled', False):
                nr = int(go.get('ramp', 4))
                for k in range(1, nr + 1):
                    mv.hold(arm, grip_out * k / nr, int(go.get('ramp_actions', 2)))
                mv.hold(arm, grip_out, int(go.get('wait', 4)))
            else:
                mv.hold(arm, grip_out, int(p.get('open_actions', 8)))
            if T_up is not None:
                try:
                    mv.line(arm, T_up, grip_out, piece=.03, cap=float(go.get('rise_cap', .06)), final_tol=.012, settle=1)
                except IKFailure:
                    log.setdefault('soft', {})['up_fail'] = True
            mv.run_pieces(arm, S['rise'], grip_out, cap=float(go.get('rise_cap', .08)), final_tol=.012, settle=2)
            mv.hold(arm, 1, int(p.get('top_open_actions', 5)))
            mv.run_pieces(arm, S['out'], 1, cap=.1, final_tol=.02, settle=1)
        else:
            mv.hold(arm, 1, int(p.get('open_actions', 8)))
            if 'up' in S:
                mv.run_pieces(arm, S['up'], 1, cap=.1, final_tol=.02, settle=1)
            else:
                for up in (.08, .04):
                    T = io.tcp(arm)
                    T[2, 3] += up
                    try:
                        mv.line(arm, T, 1, piece=.08)
                        break
                    except IKFailure:
                        continue
        _to_ready(st, arm)
    except Exception:
        log.update(result='interrupted', actions=io.action_count - a0, marks=marks)
        st['last_result'] = 'interrupted'
        ctx.log('object_attempt', **log)
        raise
    log.update(result=('released_' + plan['kind']) if held else 'released_empty', actions=io.action_count - a0,
               marks=marks)
    st['last_result'] = log['result']
    if log['result'] == 'released_box':
        st.setdefault('released', set()).add(name)
    ctx.log('object_attempt', **log)
    if held and plan['kind'] == 'box':
        st.setdefault('lanes', {})[name] = float(plan.get('sv', 0.))
    return held


def _recover(ctx, st):
    io, mv = ctx.skills.io, st['mv']
    for arm in io.arms:
        if io.g[arm] < .5:
            mv.hold(arm, 1, 6)
            T = io.tcp(arm)
            T[2, 3] += .08
            try:
                mv.line(arm, T, 1)
            except IKFailure:
                pass
    mv.joints_to(st['ready_q'], grips={a: 1 for a in io.arms}, cap=.15, settle=2)


def _fix_targets(st, out):
    fp = dict(st['p'].get('fix_axis') or {})
    if not fp.get('enabled', False) or st.get('box') is None:
        return []
    _, u, _ = _box_axes(st)
    u = unit(np.asarray(u, float)[:2])
    res = []
    for n, g in out.items():
        if n == 'box' or g.get('where') != 'in_box' or g.get('axis') is None or g.get('heading') is None:
            continue
        if n in fp.get('exclude', []):
            continue
        if st.setdefault('fixes', {}).get(n, 0) >= int(fp.get('max_per_object', 1)):
            continue
        vis = float(g.get('length_raw', g.get('length', 0.)))
        if vis < float(dict(fp.get('min_vis_len', {})).get(n, .09)) or int(g.get('points', 0)) < int(fp.get('min_points', 150)):
            continue
        a = unit(np.asarray(g['axis'], float)[:2])
        ang = math.degrees(math.acos(min(1., abs(float(a @ u)))))
        if ang >= float(fp.get('min_angle', 60.)):
            res.append((ang, float(g.get('top_local', g.get('top', 0.))), n, dict(g, name=n)))
    res.sort(key=lambda r: -r[0] if fp.get('worst_first', False) else -r[1])
    return res[:int(fp.get('max_per_round', 1))]


def _fix_axis(ctx, st, name, g):
    """Turn an in-box object onto the box long axis: top grasp in the box, straight lift until it clears the
    rim, turn (front toward the box -x end) over its own slot, lower a little and release, rise, ready."""
    io, mv, p = st['io'], st['mv'], st['p']
    fp = dict(p.get('fix_axis') or {})
    box = st['box']
    c_box, u, v = _box_axes(st)
    c_box, u, v = np.asarray(c_box, float)[:2], unit(np.asarray(u, float)[:2]), unit(np.asarray(v, float)[:2])
    axis, heading = np.asarray(g['axis'], float), unit(np.asarray(g['heading'], float))
    L, w = float(g.get('length', .15)), float(g.get('width_local', .05))
    rim = float(box['rim_z'])
    center = np.asarray(g['center'], float)[:2]
    mu = max(0., float(box['length']) / 2 - L / 2 - .01)
    mvv = max(0., float(box['width']) / 2 - w / 2 - .01)
    dest = c_box + u * float(np.clip((center - c_box) @ u, -mu, mu)) + v * float(np.clip((center - c_box) @ v, -mvv, mvv))
    arms = sorted(io.arms, key=lambda a: np.linalg.norm(io.base_transform(a)[:2, 3] - center))
    log = dict(name=name, center=np.round(center, 3).tolist(), dest=np.round(dest, 3).tolist(),
               heading=np.round(heading, 3).tolist(), L=round(L, 3))
    plan = None
    tried = []
    roll0 = st.get('roll_off')
    st['roll_off'] = True
    ftl = dict(p.get('f5_far_tilt') or {})
    fix_tilts = list(fp.get('tilts', [0, 10, 20])) + (list(ftl.get('fix_tilts', [30, 40])) if ftl.get('enabled', False) else [])
    opts = [(tilt, rc, arm, yg, d) for tilt in fix_tilts for rc in fp.get('rim_clears', [.03, 0., -.03])
            for arm in arms for _, yg, d in _turn_options(axis, heading, u)]
    for tilt, rc, arm, yg, d in opts:
        T_g = _grasp_pose(ctx, st, arm, g, yg)
        bxy = io.base_transform(arm)[:2, 3]
        R0 = T_g[:3, :3].copy()
        T_g[:3, :3] = tilted(R0, bxy, T_g[:2, 3], float(tilt))
        hang = float(T_g[2, 3] - st['table_z'])
        z_up = max(rim + hang + float(rc), float(T_g[2, 3]) + .05)
        dest_r = dest if rc >= float(fp.get('rim_clear', .03)) - 1e-6 else c_box + u * float((dest - c_box) @ u)
        off0 = center - T_g[:2, 3]
        Rz = Rotation.from_euler('z', d).as_matrix()
        tcp_dest = dest_r - Rz[:2, :2] @ off0
        R1 = tilted(Rz @ R0, bxy, tcp_dest, float(tilt))
        hover = pose([*T_g[:2, 3], min(float(T_g[2, 3]) + float(p.get('hover', .10)), z_up)], T_g[:3, :3])
        lift = pose([*T_g[:2, 3], z_up], T_g[:3, :3])
        turn = pose([*tcp_dest, z_up], R1)
        rel = pose([*tcp_dest, float(T_g[2, 3]) + float(fp.get('drop', .03))], R1)
        rise = pose([*tcp_dest, z_up], R1)
        qs = mv.chain_ik(arm, [hover, T_g, lift, turn, rel, rise], st['ready_q'][arm])
        if qs is None:
            tried.append((tilt, rc, arm, round(math.degrees(yg)), round(math.degrees(d)), 'ik'))
            continue
        S = dict(zip(['hover', 'grasp', 'lift', 'turn', 'release', 'rise'], qs))
        fpre, grip_pre = _grip_f(st, p, T_g, w)
        fw = min(.044, .5 * w + .002)
        hit = _path_hits(st, arm, [('hover', S['hover'], fpre, True), ('grasp', S['grasp'], fpre, True),
                                   ('lift', S['lift'], fw, True)])
        if hit is None:
            hit = _path_hits(st, arm, [(lab, S[lab], None, True) for lab in ('turn', 'rise')] +
                             [('to_ready', _joint_samples(S['rise'][-1], st['ready_q'][arm]), None, True)])
        if hit is not None:
            tried.append((tilt, rc, arm, round(math.degrees(yg)), round(math.degrees(d)), f'coll_{hit[0]}'))
            continue
        plan = dict(arm=arm, yg=yg, d=d, T_g=T_g, S=S, grip_pre=grip_pre, z_up=z_up, rc=rc, dest=dest_r, tilt=tilt)
        break
    st['roll_off'] = roll0
    log['tried'] = tried[-12:]
    if plan is None:
        ctx.log('fix_axis', result='no_plan', **log)
        return False
    arm, S = plan['arm'], plan['S']
    dest = plan['dest']
    log.update(arm=arm, yaw_grasp=round(math.degrees(plan['yg']), 1), turn=round(math.degrees(plan['d']), 1),
               z_grasp=round(float(plan['T_g'][2, 3]), 3), z_up=round(plan['z_up'], 3), rim_clear=plan['rc'], tilt=plan['tilt'],
               dest=np.round(dest, 3).tolist())
    a0 = io.action_count
    held_cap = float(p.get('held_cap', .08)) * float(p.get('slow_carry', {}).get(name, 1.))

    def back(result):
        T = io.tcp(arm)
        T[2, 3] = max(float(T[2, 3]) + .05, plan['z_up'])
        try:
            mv.line(arm, T, 1)
        except IKFailure:
            pass
        _to_ready(st, arm)
        log.update(result=result, actions=io.action_count - a0)
        ctx.log('fix_axis', **log)
        return False

    _to_ready(st, arm)
    mv.run_pieces(arm, S['hover'], plan['grip_pre'], settle=2)
    mv.run_pieces(arm, S['grasp'], plan['grip_pre'], cap=.08, final_tol=.008, settle=8)
    ev = io.tcp(arm)[:3, 3] - plan['T_g'][:3, 3]
    log['grasp_err_vec'] = np.round(ev, 4).tolist()
    if float(np.linalg.norm(ev)) > float(p.get('grasp_block_tol', .008)) * float(fp.get('block_tol_gain', 1.5)):
        return back('blocked')
    mv.hold(arm, 0, int(p.get('close_actions', 12)))
    mv.run_pieces(arm, S['lift'], 0, cap=held_cap, settle=3)
    held, fingers = _held(io, arm, p, ctx.skills)
    log['lift_fingers'] = fingers
    if not held:
        return back('lost')
    mv.run_pieces(arm, S['turn'], 0, cap=held_cap, settle=3)
    mv.run_pieces(arm, S['release'], 0, cap=.08, final_tol=.012, settle=4)
    held, fingers = _held(io, arm, p, ctx.skills)
    f_closed = float(np.clip(.5 * w, -.01, .044))
    dv = abs(float((dest - c_box) @ v))
    f_safe = float(box['width']) / 2 - float(p.get('wall_clear', .02)) - .0034 - dv
    f_open = float(np.clip(f_safe, f_closed + float(p.get('release_open', .01)), .044))
    grip_out = float(np.clip((f_open + .01) / .054, .2, 1.))
    mv.hold(arm, grip_out, int(p.get('open_actions', 8)))
    mv.run_pieces(arm, S['rise'], grip_out, cap=.08, final_tol=.012, settle=2)
    mv.hold(arm, 1, int(p.get('top_open_actions', 5)))
    _to_ready(st, arm)
    log.update(result='released' if held else 'released_empty', release_fingers=fingers,
               actions=io.action_count - a0)
    ctx.log('fix_axis', **log)
    return held




class _Lockstep:
    """Turn-based lockstep for two leg threads on one Mover: a thread runs until it asks for an action, then hands
    over; the action is sent once every active thread has asked for it. Only one thread runs Python at a time."""

    def __init__(self, mv, ids):
        import threading
        self.real, self.cv = mv._act, threading.Condition()
        self.order, self.active, self.pending = list(ids), list(ids), set()
        self.turn, self.err, self.steps = ids[0], None, 0

    @staticmethod
    def _me():
        import threading
        return threading.current_thread().name

    def _pass(self, me):
        if self.active:
            k = self.order.index(me)
            for j in range(1, len(self.order) + 1):
                c = self.order[(k + j) % len(self.order)]
                if c in self.active:
                    self.turn = c
                    break
        self.cv.notify_all()

    def _step_if_all(self, homing=False):
        if self.active and self.pending and set(self.active) <= self.pending:
            self.pending.clear()
            try:
                self.real(homing)
                self.steps += 1
            except BaseException as exc:
                self.err = exc

    def _wait(self, me):
        while self.turn != me and self.err is None:
            self.cv.wait(1.)
        if self.err is not None:
            raise OutOfActions(f'lockstep: {self.err}')

    def act(self, homing=False):
        me = self._me()
        with self.cv:
            if self.err is not None:
                raise OutOfActions(f'lockstep: {self.err}')
            self.pending.add(me)
            self._step_if_all(homing)
            self._pass(me)
            self._wait(me)

    def wait_turn(self):
        with self.cv:
            self._wait(self._me())

    def finish(self):
        me = self._me()
        with self.cv:
            if me in self.active:
                self.active.remove(me)
            self.pending.discard(me)
            self._step_if_all()
            self._pass(me)


def _leg_qseq(st, plan, q0, park=False):
    """Commanded joints per action of a planned leg as _execute runs it (caps as there; settle waits and
    in-leg replans ignored), plus a held flag per action."""
    p, mv, arm, S = st['p'], st['mv'], plan['arm'], plan['segs']
    slow = float(p.get('slow_carry', {}).get(plan['g'].get('name'), 1.))
    jc, pc = float(p.get('joint_cap', .12)), _park_cap(p)
    hc, tc = float(p.get('held_cap', .08)) * slow, float(p.get('tilt_cap', .06)) * slow
    seq, held, cur = [], [], [np.asarray(q0, float)]

    def go(goal, cap, h):
        goal = mv.unwrap(arm, np.asarray(goal, float), cur[0])
        d = goal - cur[0]
        m = float(np.max(np.abs(d)))
        n = int(math.ceil(m / cap)) if m > 1e-6 else 0
        for k in range(1, n + 1):
            seq.append(cur[0] + d * k / n)
            held.append(h)
        cur[0] = goal

    def segs(lab, cap, h):
        for q in S.get(lab, []):
            go(q, cap, h)

    def wait(n, h):
        seq.extend([cur[0]] * int(n))
        held.extend([h] * int(n))

    go(st['ready_q'][arm], pc, False)
    segs('prehover', jc, False)
    segs('hover', jc, False)
    segs('grasp', .08, False)
    wait(int(p.get('close_actions', 12)) + 3, True)
    segs('lift', hc, True)
    for k in range(int(plan.get('ncarry', 0))):
        segs(f'carry{k}', hc, True)
    if plan['kind'] == 'box':
        segs('entry_low', tc, True)
        segs('above', tc, True)
        segs('release', .08, True)
        wait(int(p.get('open_actions', 8)) + 6, False)
        segs('rise', .08, False)
        wait(int(p.get('top_open_actions', 5)), False)
        segs('out', .1, False)
    else:
        segs('release', .08, True)
        wait(int(p.get('open_actions', 8)), False)
        segs('up', .1, False)
    go(st['ready_q'][arm], pc, False)
    if park:
        go(st['park_q'][arm], pc, False)
    return seq, held


def _arm_pts(st, arm, q):
    """Link origins, their midpoints and the TCP of one arm at joints q (world)."""
    ch = st['mv'].chain[arm]
    P = [T[:3, 3] for T in ch.frames(q).values()]
    P = P[1:]
    P += [.5 * (a + b) for a, b in zip(P[:-1], P[1:])]
    tcp = ch.fk(q)[:3, 3]
    return np.asarray(P + [tcp], float), tcp


def _pipe_clear(st, planA, planB, pp):
    """Start delay of the relay leg B (actions; B waits at its current pose) with a clear timeline against box leg
    A, smallest first among ``delays`` that still saves ``min_save`` actions. Returns (ok, margin, at, lens, delay)."""
    io = st['io']
    out = []
    for plan, park in ((planA, False), (planB, True)):
        seq, held = _leg_qseq(st, plan, np.asarray(io.q[plan['arm']], float), park=park)
        pts = [_arm_pts(st, plan['arm'], q) for q in seq]
        L = float(plan.get('L', plan['g'].get('length', .16)))
        out.append((pts, held, L))
    nA, nB = len(out[0][0]), len(out[1][0])
    res = None
    for dly in [int(x) for x in pp.get('delays', [0])]:
        if nA + nB - max(nA, dly + nB) < int(pp.get('min_save', 30)):
            break
        PB, HB, LB = out[1]
        r = _pipe_margin(out[0], ([PB[0]] * dly + PB, [False] * dly + HB, LB), pp)
        res = r + (dly,)
        if r[0]:
            break
    if res is None:
        return False, None, None, (nA, nB), None
    return res


def _pipe_margin(a, b, pp):
    """Minimum over the two legs' timelines (actions t, t' within ``window``) of the arm-to-arm point distance
    minus the required gap (``d_link``; + half the held object's length around a loaded TCP). > 0 = clear."""
    from scipy.spatial.distance import cdist
    (PA, HA, LA), (PB, HB, LB) = a, b
    n = max(len(PA), len(PB))
    W, dl = int(pp.get('window', 30)), float(pp.get('d_link', .12))
    k = len(PB[0][0])
    BP = np.stack([x[0] for x in PB])
    BT = np.stack([x[1] for x in PB])
    BH = np.asarray(HB, bool)
    best, at = 9., None
    for t in range(n):
        a_pts, a_tcp = PA[min(t, len(PA) - 1)]
        a_h = HA[min(t, len(HA) - 1)]
        lo, hi = max(0, t - W), min(len(PB), t + W + 1)
        if lo >= hi:
            lo, hi = len(PB) - 1, len(PB)
        D = cdist(a_pts, BP[lo:hi].reshape(-1, 3)).reshape(len(a_pts), hi - lo, k)
        m = D.min(axis=(0, 2)) - dl
        if a_h:
            m = np.minimum(m, np.linalg.norm(BP[lo:hi] - a_tcp, axis=2).min(1) - dl - .5 * LA)
        if BH[lo:hi].any():
            mt = np.linalg.norm(a_pts[None, :, :] - BT[lo:hi, None, :], axis=2).min(1) - dl - .5 * LB
            m = np.where(BH[lo:hi], np.minimum(m, mt), m)
        j = int(np.argmin(m))
        if float(m[j]) < best:
            best, at = float(m[j]), (t, lo + j)
    return best > 0, round(best, 3), at, (len(PA), len(PB))


def _pipe_prepare(ctx, st, name, plan, todo, i):
    """Plan the next todo object now; pipeline when its first leg is a relay by the other arm, its staging point is
    clear of this object, and the two legs keep the arms apart. Returns dict(name, g, plans) or None."""
    try:
        return _pipe_prepare0(ctx, st, name, plan, todo, i)
    except OutOfActions:
        raise
    except Exception as exc:
        st['leg_name'] = name
        ctx.log('pipe_check', why='error', name=name, error=f'{type(exc).__name__}: {exc}'[:300])
        return None


def _pipe_prepare0(ctx, st, name, plan, todo, i):
    pp = dict(st['p'].get('pipe_relay') or {})
    if not pp.get('enabled', False) or plan['kind'] != 'box' or i + 1 >= len(todo):
        return None
    mv, p = st['mv'], st['p']
    name2, g2 = todo[i + 1]
    rec = dict(name=name, arm=plan['arm'], name2=name2)
    if name2 == name or name2 in st.get('piped', {}):
        return None
    if mv.remaining() < mv.reserve + int(pp.get('min_remaining', 400)):
        ctx.log('pipe_check', why='budget', remaining=mv.remaining(), **rec)
        return None
    wc = dict(p.get('wall_shove') or {})
    if wc.get('enabled', False):
        cg, eg, over = _wall_gap(st, g2)
        if over and cg >= -.01 and (cg < float(wc.get('center_gap', .075)) or (eg is not None and eg < float(wc.get('edge_gap', .045)))):
            ctx.log('pipe_check', why='wall_shove', **rec)
            return None
    rp = dict(p.get('rotate') or {})
    if rp.get('enabled', False) and st.get('rotations', 0) < int(rp.get('max_rot', 2)) and \
            abs(_box_dev(st)) > float(rp.get('thr', 28.)):
        ctx.log('pipe_check', why='rotate', **rec)
        return None
    if p.get('pregrasp_relocalize', True) and st.get('acted_since_survey'):
        g_new = _relocalize(ctx, st, name2, dict(g2, name=name2), pad=float(p.get('pregrasp_pad', .08)),
                            max_move=float(p.get('pregrasp_max_move', .14)), stage=f'pipe_{name2}')
        if g_new is not None:
            g2 = dict(g_new, where=g2.get('where'))
            todo[i + 1] = (name2, g2)
    others = [np.asarray(plan['center'], float).tolist()] + [o['center'] for _, o in todo[i + 2:]]
    try:
        plans2 = _plan_object(ctx, st, name2, g2, others)
    except ValueError:
        plans2 = None
    finally:
        st['leg_name'] = name
    srch = pp.get('search', False) and (not plans2 or plans2[0]['kind'] == 'relay' or len(plans2) == 2)
    if not plans2 or len(plans2) != 2 or plans2[0]['kind'] != 'relay' or plans2[0]['arm'] == plan['arm']:
        ctx.log('pipe_check', why='shape', legs=None if not plans2 else [(q['kind'], q['arm']) for q in plans2], **rec)
        plans2 = _pipe_search(ctx, st, plan, name2, g2, others, pp) if srch else None
        if plans2 is None:
            return None
    late = st.get('late_done', set())
    if name2 in p.get('late_if_steep', ['shoe']) and name2 not in late and \
            any(q['kind'] == 'box' and q['tilt'] >= float(p.get('steep_tilt', 20)) for q in plans2) and \
            any(n3 not in late for n3, _ in todo[i + 2:]):
        ctx.log('pipe_check', why='late', **rec)
        return None
    sep = float(np.linalg.norm(np.asarray(plans2[0]['dest'], float) - np.asarray(plan['center'], float)))
    if sep < float(pp.get('min_sep', .15)):
        ctx.log('pipe_check', why='sep', sep=round(sep, 3), **rec)
        ok = False
    else:
        ok, margin, at, lens, dly = _pipe_clear(st, plan, plans2[0], pp)
        plans2[0]['pipe_delay'] = dly
        ctx.log('pipe_check', why='ok' if ok else 'clearance', margin=margin, at=at, lens=lens, sep=round(sep, 3), delay=dly,
                dest2=np.round(plans2[0]['dest'], 3).tolist(), arm2=plans2[0]['arm'], **rec)
    if not ok and srch:
        plans2 = _pipe_search(ctx, st, plan, name2, g2, others, pp)
        ok = plans2 is not None
    return dict(name=name2, g=g2, plans=plans2) if ok else None


def _pipe_search(ctx, st, plan, name2, g2, others, pp):
    """No pipelinable default plan: try staging points for a relay by the other arm, farthest from this box leg's
    pick-to-box line first; each needs a relay leg, a box leg from it and a clear timeline. Returns plans or None."""
    p, io = st['p'], st['io']
    A = [a for a in io.arms if a != plan['arm']][0]
    c = np.asarray(st['box']['center'], float)
    s0 = np.asarray(plan['center'], float)
    tgt = np.asarray(st['box']['long_axis'], float)
    g2 = dict(g2, name=name2)
    L2 = float(g2.get('length', .16))

    def seg_d(q):
        d = c - s0
        t = float(np.clip((q - s0) @ d / max(float(d @ d), 1e-9), 0., 1.))
        return float(np.linalg.norm(q - (s0 + t * d)))

    st3 = dict(st, p=dict(p, max_relay_points=int(pp.get('search_points', 40))))
    st3.pop('relay_reach_override', None)
    ob = dict(p.get('f4_over_ban') or {})
    tried = []
    for B in [plan['arm'], A]:
        pts = [q for q in _relay_points(st3, A, B, others, L=L2)
               if float(np.linalg.norm(q - s0)) >= float(pp.get('min_sep', .15))]
        pts.sort(key=lambda q: -seg_d(q))
        for R in pts[:int(pp.get('search_max', 6))]:
            legA = _plan_relay_leg(ctx, st, A, g2, R, tgt)
            if legA is None:
                tried.append([B, np.round(R, 3).tolist(), 'relay'])
                continue
            if ob.get('enabled', False) and _over_box(st, A, legA['segs'], ob):
                tried.append([B, np.round(R, 3).tolist(), 'over_box'])
                continue
            gs = dict(name=name2, center=[float(R[0]), float(R[1])], axis=[float(tgt[0]), float(tgt[1])],
                      heading=[float(tgt[0]), float(tgt[1])], top_local=g2['top_local'],
                      top=g2.get('top', g2['top_local']), length=g2.get('length', .16),
                      width_local=g2.get('width_local', .05), com_shift=g2.get('com_shift'))
            legB = None
            for tilts in [list(x) for x in p.get('tilt_passes', [[0], [10], [20]])]:
                legB = _plan_box_leg(ctx, st, B, gs, name2, tilts)
                if legB is not None:
                    break
            if legB is None:
                tried.append([B, np.round(R, 3).tolist(), 'box'])
                continue
            ok, margin, at, _, dly = _pipe_clear(st, plan, legA, pp)
            legA['pipe_delay'] = dly
            tried.append([B, np.round(R, 3).tolist(), margin, dly])
            if ok:
                ctx.log('pipe_search', found=True, name2=name2, tried=tried)
                return [legA, legB]
        if not pp.get('search_other_placer', False):
            break
    ctx.log('pipe_search', found=False, name2=name2, tried=tried)
    return None


def _pipe_run(ctx, st, name, plan, leg, pipe):
    """This box leg (calling thread) and the next object's relay leg (worker, on a shallow copy of st) in
    lockstep. Returns this leg's result; the relay outcome is kept in st['piped'] for the next object."""
    import threading
    mv = st['mv']
    planB, name2 = pipe['plans'][0], pipe['name']
    ver0 = st.get('box_version', 0)
    st['attempts'][name2] = st['attempts'].get(name2, 0) + 1
    ctx.log('pipe_start', name=name, arm=plan['arm'], name2=name2, arm2=planB['arm'], delay=planB.get('pipe_delay'),
            dest2=np.round(planB['dest'], 3).tolist())
    me = threading.current_thread().name
    wid = me + '_pipe'
    ls = _Lockstep(mv, [me, wid])
    st2 = dict(st)
    out = {}

    def work():
        try:
            ls.wait_turn()
            for _ in range(int(planB.get('pipe_delay') or 0)):
                mv._act()
            out['ok'] = _execute(ctx, st2, name2, planB, 0)
            _to_park(st2, planB['arm'])
        except BaseException as exc:
            out['exc'] = exc
        finally:
            ls.finish()

    th = threading.Thread(target=work, name=wid, daemon=True)
    a0 = st['io'].action_count
    mv._act = ls.act
    exc_main, ok = None, False
    try:
        th.start()
        try:
            ok = _execute(ctx, st, name, plan, leg)
        except BaseException as exc:
            exc_main = exc
        res = st2.get('last_result'), st.get('last_result')
        ls.finish()
        th.join()
    finally:
        mv.__dict__.pop('_act', None)
    st['last_result'] = res[1]
    st['acted_since_survey'] = True
    relay_ok = bool(out.get('ok')) and 'exc' not in out
    st.setdefault('piped', {})[name2] = dict(ok=relay_ok, plans=pipe['plans'], ver0=ver0)
    werr = out.get('exc')
    ctx.log('pipe_end', name=name, ok=bool(ok), name2=name2, relay_ok=relay_ok, relay_result=res[0],
            actions=st['io'].action_count - a0, steps=ls.steps,
            worker_error=None if werr is None else f'{type(werr).__name__}: {werr}'[:200])
    if werr is not None and not isinstance(werr, OutOfActions) and exc_main is None:
        try:
            _recover(ctx, st)
        except (IKFailure, ValueError):
            pass
    if exc_main is not None:
        raise exc_main
    if isinstance(werr, OutOfActions):
        raise werr
    return ok


def _pipe_between(ctx, st, name, plans, ver0):
    """Piped object: its relay leg is done (park, relocalize at the staging point, replan the box leg) - the
    same steps the round runs between a relay and its box leg."""
    p = st['p']
    _to_park(st, plans[0]['arm'])
    nxt = plans[1]
    box_moved = st.get('box_version', 0) != ver0
    if p.get('relocalize_relay', True) and nxt['kind'] == 'box':
        g2 = _relocalize(ctx, st, name, dict(nxt['g'], name=name))
        if g2 is not None or box_moved:
            g2 = g2 if g2 is not None else dict(nxt['g'], name=name)
            new = None
            for tilts in [list(x) for x in p.get('tilt_passes', [[0], [10], [20]])]:
                new = _plan_box_leg(ctx, st, nxt['arm'], g2, name, tilts)
                if new is not None:
                    break
            ctx.log('relay_replan', name=name, ok=new is not None, box_moved=box_moved, piped=True,
                    tilt=None if new is None else new['tilt'])
            if new is not None:
                plans[1] = new
            elif box_moved:
                return False
    return True


def _pack_round(ctx):
    st = _st(ctx)
    io, mv, p = ctx.skills.io, st['mv'], st['p']
    fix_todo = st.pop('fix_todo', None)
    try:
        _maybe_rotate(ctx, st, 'round_start')
    except OutOfActions:
        pass
    if fix_todo:
        done = []
        fp = dict(p.get('fix_axis') or {})
        for name, g in fix_todo:
            st.setdefault('fixes', {})[name] = st['fixes'].get(name, 0) + 1
            if mv.remaining() < mv.reserve + int(fp.get('min_actions', 90)):
                ctx.log('fix_axis', name=name, result='no_actions', remaining=mv.remaining())
                break
            try:
                if _fix_axis(ctx, st, name, g):
                    done.append(name)
            except OutOfActions:
                break
            except (IKFailure, ValueError) as exc:
                ctx.log('fix_axis', name=name, result='error', error=f'{type(exc).__name__}: {exc}'[:400])
                try:
                    _recover(ctx, st)
                except (OutOfActions, IKFailure):
                    break
        try:
            mv.joints_to(st['park_q'], grips={a: 1 for a in io.arms}, cap=_park_cap(p), settle=2)
        except OutOfActions:
            pass
        return NodeResult(PASS if done else FAIL, None if done else 'fix_failed', dict(fixed=done))
    done, failed = [], []
    todo = list(st.get('todo', []))
    st['piped'] = {}
    import time
    deferred = []
    i = -1
    while True:
        i += 1
        if i >= len(todo):
            if not deferred:
                break
            todo += deferred
            deferred = []
            st['coll_relax'] = True
            ctx.log('coll_relax', names=[n for n, _ in todo[i:]])
        name, g = todo[i]
        pre = st.setdefault('piped', {}).pop(name, None)
        if mv.remaining() < mv.reserve + int(p.get('min_actions_per_object', 110)):
            break
        if time.time() - st['t0'] > float(p.get('controller_seconds', 1900)):
            ctx.log('controller_time_cap', seconds=round(time.time() - st['t0']))
            break
        try:
            _maybe_rotate(ctx, st, f'before_{name}')
        except OutOfActions:
            break
        others = [o['center'] for n2, o in todo[i + 1:]]
        if pre is None and p.get('pregrasp_relocalize', True) and st.get('acted_since_survey'):
            st.pop('f21_reloc_empty', None)
            g_new = _relocalize(ctx, st, name, dict(g, name=name), pad=float(p.get('pregrasp_pad', .08)),
                                max_move=float(p.get('pregrasp_max_move', .14)), stage=f'pregrasp_{name}')
            if g_new is not None:
                g = dict(g_new, where=g.get('where'))
                todo[i] = (name, g)
            else:
                vn = _f21(st, 'vanish')
                nskip = st.setdefault('f21_vanish_n', {})
                if vn and st.pop('f21_reloc_empty', None) == name and name in vn.get('names', ['shoe', 'car']) and \
                        nskip.get(name, 0) < int(vn.get('max_skips', 2)):
                    nskip[name] = nskip.get(name, 0) + 1
                    st.get('f21_table', {}).pop(name, None)
                    ctx.log('f21_vanish', name=name, n=nskip[name], center=np.round(g['center'], 3).tolist())
                    failed.append(name)
                    continue
        if pre is None and _wall_clear(ctx, st, name, g):
            st['acted_since_survey'] = True
            g_new = _relocalize(ctx, st, name, dict(g, name=name), pad=float(p.get('pregrasp_pad', .08)),
                                max_move=float(p.get('pregrasp_max_move', .14)), stage=f'wallclear_{name}')
            if g_new is not None:
                g = dict(g_new, where=g.get('where'))
                todo[i] = (name, g)
        try:
            start_leg = 0
            if pre is not None:
                plans = pre['plans']
                ctx.log('object_plan', name=name, piped=True, relay_ok=pre['ok'],
                        legs=[(pl['kind'], pl['arm'], round(math.degrees(pl['delta'])), pl['tilt']) for pl in plans])
                if not pre['ok'] or not _pipe_between(ctx, st, name, plans, pre['ver0']):
                    failed.append(name)
                    continue
                start_leg = 1
            else:
                try:
                    plans = _plan_object(ctx, st, name, g, others)
                except ValueError:
                    dp = dict(p.get('drag') or {})
                    if dp.get('enabled', False) and st.get('drags', 0) < int(dp.get('max_drags', 2)) and \
                            _box_far(st) > float(dp.get('trigger_r', .45)) and \
                            mv.remaining() > mv.reserve + 2 * int(p.get('min_actions_per_object', 110)):
                        if _drag_back(ctx, st, f'no_plan_{name}'):
                            st['acted_since_survey'] = True
                            i -= 1
                            continue
                    if not st.get('coll_relax') and st.get('col') is not None and p.get('defer_flap_objects', True):
                        deferred.append((name, g))
                        ctx.log('object_deferred', name=name)
                        continue
                    st['attempts'][name] = st['attempts'].get(name, 0) + 1
                    raise
                late = st.setdefault('late_done', set())
                if name in p.get('late_if_steep', ['shoe']) and name not in late and \
                        any(pl['kind'] == 'box' and pl['tilt'] >= float(p.get('steep_tilt', 20)) for pl in plans) and \
                        any(n2 not in late for n2, _ in todo[i + 1:]):
                    late.add(name)
                    todo.append((name, g))
                    ctx.log('object_late', name=name, tilt=max(pl['tilt'] for pl in plans))
                    continue
                st['attempts'][name] = st['attempts'].get(name, 0) + 1
                ctx.log('object_plan', name=name, legs=[(pl['kind'], pl['arm'], round(math.degrees(pl['delta'])), pl['tilt']) for pl in plans])
                if st.get('f21_sw_rejects'):
                    ctx.log('f21_solid_wrist', name=name, rejects=st.pop('f21_sw_rejects'))
                if plans[0]['kind'] == 'relay':
                    bu, rcl = plans[0].get('f21_ban'), plans[0].get('f21_clear')
                    if bu and bu[0] == name and bu[1] == plans[0]['arm']:
                        ctx.log('f21_retry_vary', name=name, arm=bu[1], banned=bu[2], tilts=bu[3], grasp_tilt=plans[0].get('grasp_tilt'))
                    if rcl:
                        ctx.log('f21_relay_clear', name=name, z_was=rcl[0], z_carry=rcl[1])
            ok = True
            for leg, plan in enumerate(plans):
                if leg < start_leg:
                    continue
                if len(plans) > 1 and mv.remaining() < mv.reserve + 2 * int(p.get('min_actions_per_object', 110)) // (leg + 1):
                    ok = False
                    break
                ver0 = st.get('box_version', 0)
                pipe = _pipe_prepare(ctx, st, name, plan, todo, i) if p.get('pipe_relay') else None
                if pipe is not None:
                    ok = _pipe_run(ctx, st, name, plan, leg, pipe)
                else:
                    ok = _execute(ctx, st, name, plan, leg)
                st['acted_since_survey'] = True
                if not ok and plan['kind'] == 'box' and st.get('last_result') == 'lost_before_carry' and \
                        p.get('regrasp', True) and mv.remaining() > mv.reserve + int(p.get('min_actions_per_object', 110)):
                    g3 = _relocalize(ctx, st, name, dict(plan['g'], name=name))
                    new = None
                    if g3 is not None:
                        for tilts in [list(x) for x in p.get('tilt_passes', [[0], [10], [20]])]:
                            new = _plan_box_leg(ctx, st, plan['arm'], g3, name, tilts)
                            if new is not None:
                                break
                    ctx.log('regrasp', name=name, ok=new is not None)
                    if new is not None:
                        plan = new
                        ok = _execute(ctx, st, name, plan, leg)
                st['last_box_move'] = None
                st['box_check_raw'] = None
                if p.get('box_check', True) and (plan['kind'] == 'box' or p.get('box_check_relay', True)):
                    _reobserve_box(ctx, st)
                sb = dict(p.get('stale_box') or {})
                raw = st.get('box_check_raw')
                if sb.get('enabled', False) and raw is not None and not raw[2] and \
                        (raw[0] is None or raw[0] >= float(sb.get('min_move', .05))) and \
                        st.get('push_breaks', 0) < int(sb.get('max_breaks', 2)):
                    st['push_breaks'] = st.get('push_breaks', 0) + 1
                    st['push_break_now'] = True
                    ctx.log('stale_box_resurvey', name=name, moved=None if raw[0] is None else round(raw[0], 3),
                            breaks=st['push_breaks'])
                    if leg < len(plans) - 1:
                        ok = False
                        break
                pb = dict(p.get('pushback') or {})
                mvb = st.get('last_box_move')
                if pb.get('enabled', False) and mvb is not None:
                    far_ok = _box_far(st) > float(pb.get('trigger_r', .45))
                    cap_ok = st.get('pushbacks', 0) < int(pb.get('max_total', 2))
                    act_ok = mv.remaining() > mv.reserve + int(pb.get('min_remaining', 260))
                    if mvb[0] >= float(pb.get('min_move', .05)) and far_ok and cap_ok and act_ok:
                        st['pushbacks'] = st.get('pushbacks', 0) + 1
                        ctx.log('pushback', name=name, moved=round(mvb[0], 3), r_near=round(_box_far(st), 3), n=st['pushbacks'])
                        try:
                            pulled = _drag_back(ctx, st, 'pushback_' + name)
                        except (IKFailure, ValueError) as exc:
                            pulled = False
                            ctx.log('pushback_error', name=name, error=(type(exc).__name__ + ': ' + str(exc))[:300])
                        ctx.log('pushback_done', name=name, pulled=bool(pulled), r_near=round(_box_far(st), 3))
                        st['last_box_move'] = mvb
                        st['acted_since_survey'] = True
                pr = dict(p.get('push_resurvey') or {})
                mvd = st.get('last_box_move')
                if ok and plan['kind'] == 'box' and pr.get('enabled', False) and mvd is not None and \
                        (mvd[0] >= float(pr.get('min_move', .03)) or mvd[1] >= float(pr.get('min_turn', 10.))) and \
                        st.get('push_breaks', 0) < int(pr.get('max_breaks', 2)):
                    st['push_breaks'] = st.get('push_breaks', 0) + 1
                    st['push_break_now'] = True
                    ctx.log('push_resurvey', name=name, moved=round(mvd[0], 3), turn=round(mvd[1], 1),
                            breaks=st['push_breaks'])
                if not ok:
                    break
                if leg < len(plans) - 1:
                    _to_park(st, plan['arm'])
                    nxt = plans[leg + 1]
                    box_moved = st.get('box_version', 0) != ver0
                    if p.get('relocalize_relay', True) and nxt['kind'] == 'box':
                        g2 = _relocalize(ctx, st, name, dict(nxt['g'], name=name))
                        if g2 is not None or box_moved:
                            g2 = g2 if g2 is not None else dict(nxt['g'], name=name)
                            new = None
                            for tilts in [list(x) for x in p.get('tilt_passes', [[0], [10], [20]])]:
                                new = _plan_box_leg(ctx, st, nxt['arm'], g2, name, tilts)
                                if new is not None:
                                    break
                            ctx.log('relay_replan', name=name, ok=new is not None, box_moved=box_moved,
                                    tilt=None if new is None else new['tilt'])
                            if new is not None:
                                plans[leg + 1] = new
                            elif box_moved:
                                ok = False
                                break
            (done if ok else failed).append(name)
            if ok:
                st.get('f21_table', {}).pop(name, None)
            if st.pop('push_break_now', False):
                break
        except OutOfActions:
            failed.append(name)
            break
        except (IKFailure, ValueError) as exc:
            failed.append(name)
            ctx.log('object_error', name=name, error=f'{type(exc).__name__}: {exc}'[:600],
                    diag=getattr(exc, 'diagnostics', None))
            try:
                _recover(ctx, st)
            except OutOfActions:
                break
            except IKFailure:
                pass
    st['coll_relax'] = False
    st['placed'] += done
    try:
        _maybe_rotate(ctx, st, 'round_end')
    except OutOfActions:
        pass
    ctx.log('end_cache', rows=st.get('end_log', [])[-80:], n=len(st.get('end_memo', {})),
            dls=st['mv'].dls_calls, native_ik=st['mv'].ik_calls)
    try:
        mv.joints_to(st['park_q'], grips={a: 1 for a in io.arms}, cap=_park_cap(p), settle=2)
    except OutOfActions:
        pass
    return NodeResult(PASS if done else FAIL, None if done else 'no_object_placed',
                      dict(done=done, failed=failed, remaining=mv.remaining()))


def _home(ctx):
    st = _st(ctx)
    try:
        used = 0
        hs = dict(st['p'].get('home_safe') or {})
        if hs.get('enabled', False) and st.get('ready_q'):
            try:
                used += st['mv'].joints_to(dict(st['ready_q']), grips={a: 1 for a in st['ready_q']},
                                           cap=float(hs.get('cap', .15)), settle=1, homing=True)
            except OutOfActions:
                raise
            except Exception as exc:
                ctx.log('home_safe_error', error=f'{type(exc).__name__}: {exc}'[:160])
        used += st['mv'].home()
    except OutOfActions:
        return NodeResult(FAIL, 'no_actions_for_home', {})
    return NodeResult(PASS, None, dict(actions=used, ik_calls=st['mv'].ik_calls))


def build_graph(ctx):
    nodes = dict(park=Node('park', _park, postcondition='both arms swung out of the head view'),
                 survey=Node('survey', _survey, postcondition='box + objects still on the table localized'),
                 pack_round=Node('pack_round', _pack_round, postcondition='each table object attempted once'),
                 home=Node('home', _home, postcondition='both arms at start joints, grippers open'))
    edges = dict(park={PASS: 'survey', FAIL: 'home', UNKNOWN: 'home'},
                 survey={PASS: 'pack_round', FAIL: 'home', UNKNOWN: 'home'},
                 pack_round={PASS: 'park', FAIL: 'park', UNKNOWN: 'park'},
                 home={PASS: DONE, FAIL: DONE, UNKNOWN: DONE})
    return Graph(task=TASK_ID, nodes=nodes, start='park', edges=edges,
                 max_stagnant_visits=int(ctx.params.get('max_stagnant_visits', 6)),
                 max_transitions=int(ctx.params.get('max_transitions', 30)),
                 description='lean act-observe-retry: park/survey/pack_round loop, then home')
