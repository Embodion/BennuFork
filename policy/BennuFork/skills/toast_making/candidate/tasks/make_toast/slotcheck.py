from __future__ import annotations

import io as _io

import numpy as np
from PIL import Image, ImageDraw

from agraph.vendor.robot_io import IKFailure

from . import perc

SCHEMA = {'type': 'object', 'required': ['state'],
          'properties': {'state': {'type': 'string', 'enum': ['seated', 'stuck', 'absent']},
                         'tilt_deg': {'type': ['number', 'null']},
                         'box_xyxy': {'type': ['array', 'null']},
                         'reason': {'type': 'string'}}}

PROMPT = """The attached image is an upscaled crop ({w}x{h} px) of a robot's head camera, looking down at a toaster \
on a table from the robot's side. The toaster has two slot openings on its top. The robot has just dropped a slice of \
bread into the slot marked with the RED RING (ring centre = middle of that slot opening at the toaster top).
Judge ONLY the slice in the marked slot. The slice is about 12 cm tall; the opening is a bit wider than the slice is \
thick, so a slice that went all the way down may lean slightly against a slot wall, and from above you then see part \
of its face. That is fine.
- "seated": the slice went down deep into the slot: its top edge is level with the toaster top or only a few cm above \
it, inside the opening outline (a slight sideways lean against a wall is fine).
- "stuck": the slice did not go down: it rests on the rim, the end of the opening or the middle divider, hangs over \
the rim outside the opening outline, is strongly tilted (top edge clearly slanted), more than about half of its \
height sticks out above the toaster top, or it lies on the toaster.
- "absent": no slice in or on the marked slot.
The other slot may hold another slice; ignore it.
Return JSON {{"state": "seated"|"stuck"|"absent", "tilt_deg": estimated tilt of that slice from vertical (number) or \
null, "box_xyxy": [x0,y0,x1,y1] tight pixel box (in this image) around the visible part of that slice, or null, \
"reason": "short"}}."""


def _project(f, P):
    K, T = np.asarray(f['K'], float), np.asarray(f['T_world_camera'], float)
    c = (np.atleast_2d(P) - T[:3, 3]) @ T[:3, :3]
    c = c * np.array([1., -1., -1.])
    return np.stack((K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]), 1)


def _axes(ctx):
    t = ctx.facts['toaster']
    la = np.asarray(t['long_axis'], float)[:2]
    la = la / np.linalg.norm(la)
    return t, la, np.array([-la[1], la[0]])


def _crop_box(ctx, f, li):
    V = ctx.params['verify_mt']
    t, la, w = _axes(ctx)
    top = float(t['top_z'])
    pts = []
    for s in t['slots']:
        c = np.asarray(s['center'], float)[:2]
        hl, hw = .5 * float(s.get('length') or .13) + .02, .5 * float(s.get('width') or .03) + .02
        for a in (-hl, hl):
            for b in (-hw, hw):
                for z in (top - .10, top + .12):
                    pts.append(np.r_[c + la * a + w * b, z])
    uv = _project(f, np.array(pts))
    H, W = f['depth'].shape
    m = float(V.get('crop_margin_px', 25))
    x0, y0 = np.clip(uv.min(0) - m, 0, [W - 1, H - 1])
    x1, y1 = np.clip(uv.max(0) + m, 1, [W, H])
    return [int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))]


def _local(ctx, f, li, box):
    """Slice points over the inserted slot's footprint: (height of slice top above toaster top, det, points)."""
    V, P = ctx.params['verify_mt'], ctx.params['perception_mt']
    t, la, w = _axes(ctx)
    top = float(t['top_z'])
    sxy = np.asarray(li['sxy'], float)[:2]
    dets = perc.detect(perc_sam(ctx), f, P['bread_phrases'], float(V.get('min_score', .03)), crop=box, keep=8)
    best = None
    for d in dets:
        c = perc._cloud(f, d['mask'])
        if not len(c):
            continue
        rel = c[:, :2] - sxy
        sel = ((np.abs(rel @ la) < float(V['win_long'])) & (np.abs(rel @ w) < float(V['win_width']))
               & (c[:, 2] > top - .01) & (c[:, 2] < top + .2))
        n = int(sel.sum())
        if n >= int(V['min_pts']) and (best is None or n > best[0]):
            best = (n, d, c[sel])
    if best is None:
        return None, None, None
    n, d, pts = best
    h = float(np.percentile(pts[:, 2], 95)) - top
    return dict(h=round(h, 4), n=n, score=round(float(d['score']), 3)), d, pts


def perc_sam(ctx):
    from .graph import _sam
    return _sam(ctx)


def _ask(ctx, f, li, box):
    V = ctx.params['verify_mt']
    t, la, w = _axes(ctx)
    x0, y0, x1, y1 = box
    im = Image.fromarray(f['rgb']).crop((x0, y0, x1, y1))
    s = float(V.get('upscale_to', 640)) / max(x1 - x0, y1 - y0)
    s = max(1., s)
    im = im.resize((int(round((x1 - x0) * s)), int(round((y1 - y0) * s))), Image.BICUBIC)
    u, v = _project(f, np.r_[np.asarray(li['sxy'], float)[:2], float(t['top_z'])])[0]
    u, v = (u - x0) * s, (v - y0) * s
    r = 6 * s
    dr = ImageDraw.Draw(im)
    dr.ellipse((u - r, v - r, u + r, v + r), outline=(255, 0, 0), width=max(2, int(s)))
    path = f['directory'] / 'slotcheck_crop.png'
    im.save(path)
    ans = ctx.agent.ask('slot_check', PROMPT.format(w=im.size[0], h=im.size[1]), images=[str(path)], schema=SCHEMA)
    out = dict(state=ans.get('state'), tilt=ans.get('tilt_deg'), reason=str(ans.get('reason', ''))[:160])
    b = ans.get('box_xyxy')
    try:
        b = np.asarray(b, float)
        if b.shape == (4,) and b[0] < b[2] and b[1] < b[3]:
            out['box'] = [round(float(x0 + b[0] / s), 1), round(float(y0 + b[1] / s), 1),
                          round(float(x0 + b[2] / s), 1), round(float(y0 + b[3] / s), 1)]
    except (TypeError, ValueError):
        pass
    return out


def _box_pts(ctx, f, box):
    """ft7 points of the SAM3 mask inside a (full-frame) box, or None."""
    try:
        mask, score, _ = ctx.perception.segmenter.segment(f['png'], f['rgb_sha256'], [float(v) for v in box])
    except Exception as exc:
        ctx.log('slotcheck_segment_failed', error=str(exc)[:120])
        return None
    if mask is None or mask.shape != f['depth'].shape or mask.sum() < 30:
        return None
    c = perc._cloud(f, mask)
    return c if len(c) >= 30 else None


def verdict(ctx, li, stage):
    from .graph import _head
    V = ctx.params['verify_mt']
    f = _head(ctx, stage)
    box = _crop_box(ctx, f, li)
    res = dict(box=box)
    try:
        loc, det, pts = _local(ctx, f, li, box)
    except Exception as exc:
        loc, det, pts = dict(error=str(exc)[:120]), None, None
    if loc is not None and 'h' in loc:
        loc['state'] = 'stuck' if loc['h'] > float(V['stuck_h']) else 'seated'
    res['local'] = loc
    api = None
    if V.get('api'):
        try:
            api = _ask(ctx, f, li, box)
        except Exception as exc:
            api = dict(error=f'{type(exc).__name__}: {str(exc)[:120]}')
        res['api'] = api
    if api is not None and api.get('state') in ('seated', 'stuck', 'absent'):
        state = api['state']
    elif loc is not None and loc.get('state'):
        state = loc['state']
    else:
        state = 'absent'
    res['state'] = state
    if state == 'stuck':
        if api is not None and api.get('box'):
            bp = _box_pts(ctx, f, api['box'])
            if bp is not None:
                pts = bp
        res['grip'] = _grip_geom(ctx, li, pts)
    return res


def _grip_geom(ctx, li, pts):
    """Visible slice above the toaster top: plane fit -> lean about the slot long axis (beta, + = top toward +w),
    top-edge band centre, grip point grip_below down the slice from it. Fallback: slot centre, probe from above."""
    V = ctx.params['verify_mt']
    t, la, w = _axes(ctx)
    sxy = np.asarray(li['sxy'], float)[:2]
    top = float(t['top_z'])
    if pts is None or len(pts) < int(V['min_pts']):
        return dict(xy=sxy.round(4).tolist(), z_top=None, beta=0.)
    vis = pts[(pts[:, 2] > top + .003) & (np.linalg.norm(pts[:, :2] - sxy, axis=1) < .15)]
    if len(vis) < int(V['min_pts']):
        return dict(xy=sxy.round(4).tolist(), z_top=None, beta=0.)
    lc = float(np.median((vis[:, :2] - sxy) @ la))
    near = vis[np.abs((vis[:, :2] - sxy) @ la - lc) < .015]
    near = near if len(near) >= 10 else vis
    zt = float(np.percentile(near[:, 2], 90))
    ct = np.median(near[near[:, 2] > zt - .015], 0)
    L3, W3 = np.r_[la, 0.], np.r_[w, 0.]
    beta = 0.
    if len(vis) >= 60 and zt - top > .02:
        X = vis - vis.mean(0)
        _, sv, Vt = np.linalg.svd(X, full_matrices=False)
        n = Vt[2]
        u = np.cross(n, L3)
        u = u / (np.linalg.norm(u) + 1e-9)
        if u[2] < 0:
            u = -u
        beta = float(np.degrees(np.arctan2(u @ W3, u[2])))
        if sv[1] < 1e-3:
            beta = 0.
    bm = float(V['beta_max'])
    beta = float(np.clip(beta, -bm, bm)) if abs(beta) >= float(V['beta_min']) else 0.
    b = np.radians(beta)
    u = W3 * np.sin(b) + np.r_[0., 0., 1.] * np.cos(b)
    off = float((ct[:2] - sxy) @ la)
    off = float(np.clip(off, -float(V['grip_long_max']), float(V['grip_long_max'])))
    cw = float((ct[:2] - sxy) @ w)
    p_top = np.r_[sxy + la * off + w * cw, zt]
    return dict(xy=p_top[:2].round(4).tolist(), z_top=round(zt, 4), beta=round(beta, 1), long=round(off, 4),
                wid=round(cw, 4), n=int(len(vis)), u=u.round(3).tolist())


def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def regrasp_reinsert(ctx, li, v):
    """Right hand onto the stuck slice's top edge with the jaw rolled to its lean (closing axis = slice normal),
    close, pull it out along the slice and up, turn back upright over the slot, stepped insertion."""
    from .graph import _gap_cmd, _go_home, _insert_release, _linear, _pose, _solve_ok, _turn_in_place, _via_high
    V, G, D = ctx.params['verify_mt'], ctx.params['grasp_mt'], ctx.params['demo_mt']
    sk, io = ctx.skills, ctx.skills.io
    t, la, w = _axes(ctx)
    top = float(t['top_z'])
    R0 = np.asarray(li['R_ins'], float)
    g = v.get('grip') or dict(xy=np.asarray(li['sxy'], float)[:2].tolist(), z_top=None, beta=0.)
    p_top = np.r_[np.asarray(g['xy'], float), g['z_top'] if g.get('z_top') is not None
                  else top + float(V['default_top_above'])]
    open_cmd = _gap_cmd(float(V['open_gap']))
    tol = (float(G['tol_pos']), float(G['tol_rot']))
    L3 = np.r_[la, 0.]
    zc = float(li['zc']) + float(V['lift_extra'])
    out = dict(p_top=p_top.round(4).tolist(), beta=g.get('beta'))
    if g.get('z_top') is not None and float(g['z_top']) - top < float(V['min_h_grip']):
        out['fail'] = 'too_low'
        return out
    chosen = None
    for frac in (1., .5, 0.):
        bta = float(g.get('beta') or 0.) * frac
        R = _rot(L3, -bta) @ R0
        u = R @ (R0.T @ np.r_[0., 0., 1.])
        p = p_top - u * float(V['grip_below'])
        pre = p - R[:, 0] * float(V['pre_back'])
        lift = p + u * float(V['pull_out'])
        if all(_solve_ok(ctx, 'right', _pose(R, x)) for x in (pre, p, lift, np.r_[lift[:2], zc])):
            chosen = (bta, R, u, p, pre, lift)
            break
    if chosen is None:
        out['fail'] = 'no_ik'
        return out
    bta, R, u, p, pre, lift = chosen
    out.update(beta_used=round(bta, 1), p=p.round(4).tolist())
    try:
        _via_high(ctx, 'right', _pose(R, pre), open_cmd)
        sk._goto('right', _pose(R, pre), open_cmd, tol=(.004, .06), max_actions=25)
        try:
            _linear(ctx, 'right', p - R[:, 0] * .01, R, open_cmd, .015, tol=tol)
        except IKFailure as exc:
            out['approach_stop'] = io.tcp('right')[:3, 3].round(4).tolist()
        z0 = io.tcp('right')[:3, 3].copy()
        for k in range(1, 6):
            tgt = z0 + R[:, 0] * .004 * k
            try:
                sk._goto('right', _pose(R, tgt), open_cmd, tol=(.003, .08), max_actions=5)
            except IKFailure:
                break
            if np.linalg.norm(io.tcp('right')[:3, 3] - tgt) > .003:
                break
        out['p_close'] = io.tcp('right')[:3, 3].round(4).tolist()
        sk._hold('right', 0, int(G['close_hold']))
        _linear(ctx, 'right', lift, R, 0, .015, tol=tol)
        _linear(ctx, 'right', np.r_[lift[:2], zc], R, 0, .02, tol=tol)
        if abs(bta) > 1e-3:
            out['turn'] = _turn_in_place(ctx, 'right', R0, 0, float(ctx.params['demo_mt']['turn_step_deg']), tol)
        ev = {}
        _insert_release(ctx, 'right', R0, np.asarray(li['sxy'], float), zc, float(li['rel_z']), ev,
                        ok_below=float(li['zc']) - float(D['ok_depth']), deeper=float(D['deeper']))
        out['insert'] = ev.get('insert_tries')
    except IKFailure as exc:
        out['fail'] = str(exc.diagnostics)[:160]
        sk._hold('right', 1, int(G['open_hold']))
    try:
        _go_home(ctx, 'right')
    except Exception as exc:
        out['home'] = str(exc)[:80]
    return out
