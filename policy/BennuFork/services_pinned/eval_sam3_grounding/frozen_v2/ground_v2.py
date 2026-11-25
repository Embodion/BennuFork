#!/usr/bin/env python3
import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).parent))
import bank

EVAL = Path((__import__('os').environ['RSI_PKG']+'/services_pinned/eval_sam3_grounding'))
H, W = 480, 640


def sub(d):
    if '_sub' in d:
        return d['_sub']
    x0, y0, x1, y1 = d['mbox']
    n = (x1 - x0) * (y1 - y0)
    d['_sub'] = np.unpackbits(np.frombuffer(base64.b64decode(d['bits']), np.uint8))[:n].reshape(y1 - y0, x1 - x0).astype(bool)
    return d['_sub']


def decode(d):
    if '_m' in d:
        return d['_m']
    x0, y0, x1, y1 = d['mbox']
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = sub(d)
    d['_m'] = m
    return m


def _inter(a, b):
    ba, bb = a['mbox'], b['mbox']
    x0, y0, x1, y1 = max(ba[0], bb[0]), max(ba[1], bb[1]), min(ba[2], bb[2]), min(ba[3], bb[3])
    if x1 <= x0 or y1 <= y0:
        return 0
    sa = sub(a)[y0 - ba[1]:y1 - ba[1], x0 - ba[0]:x1 - ba[0]]
    sb = sub(b)[y0 - bb[1]:y1 - bb[1], x0 - bb[0]:x1 - bb[0]]
    return int(np.logical_and(sa, sb).sum())


def miou(a, b):
    i = _inter(a, b)
    if not i:
        return 0.
    return i / max(1, a['px'] + b['px'] - i)


def contain(a, b):
    """a 被 b 覆盖的比例。"""
    return _inter(a, b) / max(1, a['px'])


def packfull(m):
    return base64.b64encode(np.packbits(m.reshape(-1))).decode()


class Scene:
    def __init__(self, fdir):
        self.meta = json.loads((fdir / 'meta.json').read_text())
        from PIL import Image
        self.rgb = np.asarray(Image.open(fdir / 'head_rgb.png').convert('RGB'))
        dp = fdir / 'depth.npy'
        self.ok = dp.exists()
        if not self.ok:
            return
        d = np.load(dp).astype(np.float64)
        K, T = np.array(self.meta['K']), np.array(self.meta['T_world_camera'])
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        x = (u - K[0, 2]) / K[0, 0] * d
        y = (v - K[1, 2]) / K[1, 1] * d
        P = np.stack([x, -y, -d, np.ones_like(d)], -1) @ T.T
        self.P = P[..., :3]
        self.valid = np.isfinite(d) & (d > 0.05) & (d < 5)
        z = self.P[..., 2][self.valid & (np.arange(H)[:, None] > 60) & (np.arange(H)[:, None] < 400)]
        hist, edges = np.histogram(z, bins=np.arange(0.3, 1.5, 0.005))
        i = hist.argmax()
        sel = z[(z > edges[i] - 0.01) & (z < edges[i + 1] + 0.01)]
        self.zt = float(np.median(sel))
        tab = self.valid & (np.abs(self.P[..., 2] - self.zt) < 0.008)
        xy = self.P[..., :2][tab]
        self.xlim = np.percentile(xy[:, 0], [0.5, 99.5])
        self.ylim = np.percentile(xy[:, 1], [0.5, 99.5])
        self.hsv = None

    def feat(self, d):
        if 'feat' in d:
            return d['feat']
        x0, y0, x1, y1 = d['mbox']
        sm = sub(d)
        f = dict(px=int(sm.sum()))
        ys, xs = np.nonzero(sm)
        f['cx'], f['cy'] = (float(xs.mean()) + x0, float(ys.mean()) + y0) if len(xs) else (0., 0.)
        m = sm & self.valid[y0:y1, x0:x1] if self.ok else sm
        if self.ok and m.sum() >= 5:
            p = self.P[y0:y1, x0:x1][m]
            zr = p[:, 2] - self.zt
            f['bottom'], f['top'], f['zmed'] = (float(np.percentile(zr, 5)), float(np.percentile(zr, 95)), float(np.median(zr)))
            above = p[zr > 0.004] if (zr > 0.004).sum() >= 5 else p
            c = above[:, :2] - above[:, :2].mean(0)
            if len(c) >= 3:
                ev, evec = np.linalg.eigh(np.cov(c.T))
                proj = c @ evec
                ext = np.percentile(proj, 97, 0) - np.percentile(proj, 3, 0)
                f['long'], f['short'] = float(max(ext)), float(min(ext))
            else:
                f['long'] = f['short'] = 0.
            mx, my = np.median(p[:, 0]), np.median(p[:, 1])
            f['wx'], f['wy'] = float(mx), float(my)
            f['on_table'] = bool(self.xlim[0] - 0.03 <= mx <= self.xlim[1] + 0.03 and self.ylim[0] - 0.03 <= my <= self.ylim[1] + 0.03)
        d['feat'] = f
        return f

    def colour(self, d):
        """掩码内部（腐蚀后）像素的 HSV 中位数。"""
        import cv2
        if self.hsv is None:
            self.hsv = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2HSV_FULL).astype(float)
        m = decode(d).astype(np.uint8)
        e = cv2.erode(m, np.ones((3, 3), np.uint8)) if m.sum() > 60 else m
        px = self.hsv[e.astype(bool)]
        if not len(px):
            return None
        sat = px[px[:, 1] > 60]
        hp = sat if len(sat) >= max(5, 0.2 * len(px)) else px
        ang = hp[:, 0] / 256 * 2 * np.pi
        hue = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) + 360) % 360
        return dict(h=float(hue), s=float(np.median(px[:, 1])), v=float(np.median(px[:, 2])),
                    sat_frac=float((px[:, 1] > 60).mean()))


GLOBAL_PRIOR = dict(bottom=(-0.04, 0.15), top=(-0.02, 0.45))
SIZE_PRIOR = {
    ('organize_table', 'mouse pad'): dict(top=(-0.02, 0.03), long=(0.12, 0.45)),
    ('organize_table', 'stand'): dict(top=(-0.02, 0.05), long=(0.0, 0.09)),
    ('organize_table', 'keyboard frame'): dict(top=(-0.02, 0.03), long=(0.15, 0.6)),
    ('organize_table', 'alarm clock'): dict(long=(0.03, 0.16)),
    ('organize_table', 'mouse'): dict(long=(0.04, 0.16)),
    ('organize_table', 'figurine'): dict(long=(0.02, 0.2)),
    ('organize_table', 'keyboard'): dict(long=(0.2, 0.6)),
    ('pack_objects_into_box', 'electric_toothbrush'): dict(long=(0.1, 0.32)),
    ('pack_objects_into_box', 'hammer'): dict(long=(0.1, 0.4)),
    ('pack_objects_into_box', 'car'): dict(long=(0.04, 0.25)),
    ('pack_objects_into_box', 'shoe'): dict(long=(0.07, 0.4)),
    ('store_tools_in_toolbox', 'wrench'): dict(long=(0.08, 0.35)),
    ('store_tools_in_toolbox', 'hammer'): dict(long=(0.08, 0.4)),
    ('store_tools_in_toolbox', 'pliers'): dict(long=(0.06, 0.3)),
    ('store_tools_in_toolbox', 'tape_measure'): dict(long=(0.03, 0.15)),
    ('store_laptop_and_headphones', 'rack'): dict(long=(0.03, 0.25)),
    ('store_laptop_and_headphones', 'headphones'): dict(long=(0.1, 0.35)),
    ('play_stacking_toy', 'peg base'): dict(long=(0.18, 0.6), top=(-0.02, 0.12)),
    ('play_stacking_toy', 'all_pieces'): dict(long=(0.0, 0.12)),
    ('stack_blocks_by_language', '*'): dict(long=(0.0, 0.1)),
    ('stack_blocks', '*'): dict(long=(0.0, 0.1)),
    ('build_tower', '*'): dict(long=(0.0, 0.45)),
    ('fill_egg_holder', 'all_eggs'): dict(long=(0.0, 0.1)),
    ('put_bottles_into_dustbin', 'all_bottles'): dict(long=(0.04, 0.35)),
}
OFF_TABLE_OK = {('store_laptop_and_headphones', 'laptop'), ('fill_egg_holder', 'all_eggs')}


def prior_ok(sc, task, label, d):
    if not sc.ok:
        return True
    f = sc.feat(d)
    if 'bottom' not in f:
        return True
    rules = dict(GLOBAL_PRIOR)
    if (task, label) in OFF_TABLE_OK:
        rules['bottom'] = (-0.04, 0.3)
    rules.update(SIZE_PRIOR.get((task, label)) or SIZE_PRIOR.get((task, '*')) or {})
    for k, (lo, hi) in rules.items():
        if not (lo <= f.get(k, lo) <= hi):
            return False
    return f.get('on_table', True)


def collect(rec, phrases, label, opt, tile_phrases=()):
    out = []
    for r in rec['runs']:
        src = r['src']
        if src == 'full' and r['phrase'] in phrases:
            pass
        elif src.startswith('tile') and opt.get('tile') and r['phrase'] in tile_phrases:
            pass
        elif src.startswith('ex_') and opt.get('ex') and src.split(':', 1)[1] == label:
            if opt.get('ex') == 'text' and not src.startswith('ex_text'):
                continue
        else:
            continue
        for d in r['dets']:
            d['_src'], d['_phrase'] = src, r['phrase']
            if src.startswith('tile'):
                ti = int(src[4:])
                tb = TILES[ti]
                x0, y0, x1, y1 = d['mbox']
                if (x0 <= tb[0] + 1 and tb[0] > 0) or (x1 >= tb[2] - 1 and tb[2] < W) or (y0 <= tb[1] + 1 and tb[1] > 0) \
                        or (y1 >= tb[3] - 1 and tb[3] < H):
                    continue
                d['_s'] = d['score'] * opt.get('tile_w', 1.0)
            elif src.startswith('ex_'):
                d['_s'] = d['score'] * opt.get('ex_w', 1.0)
            else:
                d['_s'] = d['score']
            d['_s'] *= opt.get('_pw', {}).get(r['phrase'], 1.0)
            out.append(d)
    return out


TILES = [(x0, y0, x0 + 256, y0 + 180) for y0 in (40, 180) for x0 in (0, 192, 384)]
EXCL_TASKS = {'organize_table', 'pack_objects_into_box', 'store_tools_in_toolbox', 'store_laptop_and_headphones'}


def cluster(dets, iou=0.5):
    dets = sorted(dets, key=lambda d: -d['_s'])
    cl = []
    for d in dets:
        for c in cl:
            if miou(d, c['rep']) >= iou:
                c['members'].append(d)
                c['phrases'].add(d['_phrase'])
                break
        else:
            cl.append(dict(rep=d, score=d['_s'], members=[d], phrases={d['_phrase']}))
    return cl


def ground_frame(task, tag, queries, opt, calib, rec, sc):
    instruction = sc.meta['instruction']
    PH = dict(bank.PHRASES.get(task, {}))
    if task == 'general_pickup':
        PH['target'] = bank.pickup_phrases(instruction)
        if opt.get('pw'):
            opt = dict(opt, _pw=bank.pickup_weights(instruction))
    tilep = set(bank.tile_phrases(task, instruction))
    thr = opt['thr']
    res = []
    cache = {}

    def clusters_for(key, label=None, prior_label=None):
        label = label or key
        ck = (key, label, prior_label)
        if ck in cache:
            return cache[ck]
        phr = PH.get(key, [])
        if not opt.get('ens'):
            phr = phr[:1]
        dets = collect(rec, phr, label, opt, tile_phrases=tilep & set(PH.get(key, [])) if opt.get('ens') else tilep & set(phr))
        cl = cluster(dets)
        if opt.get('prior'):
            cl = [c for c in cl if prior_ok(sc, task, prior_label or label, c['rep'])]
        cache[ck] = cl
        return cl

    def det_out(c, conf=None):
        m = decode(c['rep'])
        b = c['rep']['box']
        return dict(score=float(c['score']), box_xyxy=[float(v) for v in b], pixels=int(m.sum()), shape=[H, W],
                    mask_packbits=packfull(m), src=c['rep']['_src'], phrase=c['rep']['_phrase'],
                    n_phrases=len(c['phrases']), conf=conf)

    def thr_for(qkind, label):
        t = calib.get('thr', {}).get(f'{task}|{label}') if opt.get('per_label_thr') else None
        if t is None:
            t = calib.get('thr_kind', {}).get(qkind) if opt.get('per_kind_thr') else None
        return thr if t is None else t

    excl = {}
    if opt.get('excl') and task in EXCL_TASKS:
        labs = [q['qid'] for q in queries if q['kind'] == 'single']
        cand = {l: list(clusters_for(l)) for l in labs}
        left = set(labs)
        while left:
            best = max(((c['score'], l, c) for l in left for c in cand[l][:1]), default=None, key=lambda x: x[0])
            if best is None:
                break
            sc_, l, c = best
            excl[l] = cand[l]
            left.discard(l)
            for o in left:
                cand[o] = [x for x in cand[o] if miou(x['rep'], c['rep']) <= 0.5]
        for l in left:
            excl[l] = []
        cache.update({(l, l, None): v for l, v in excl.items()})

    if opt.get('canon'):
        calib = dict(calib, colour_protos=dict(red=0., orange=30., yellow=60., green=120., cyan=180., blue=240.))
    for q in queries:
        qid, kind = q['qid'], q['kind']
        out = dict(qid=qid, variant=opt['name'], text='|'.join(PH.get(qid, PH.get(q['label'], []))[:3]), prompt_s=None)
        if kind == 'multi':
            cl = clusters_for(qid)
            if task == 'play_stacking_toy' and opt.get('prior'):
                base = clusters_for('peg base')
                if base and base[0]['score'] >= thr_for('single', 'peg base'):
                    cl = [c for c in cl if contain(c['rep'], base[0]['rep']) < 0.5]
            t = thr_for('multi', qid)
            keep = [c for c in cl if c['score'] >= t]
            keep2 = []
            for c in keep:
                if any(miou(c['rep'], k['rep']) > 0.3 for k in keep2):
                    continue
                keep2.append(c)
            rej = [c['score'] for c in cl if c['score'] < t]
            out['detections'] = [det_out(c) for c in keep2]
            out['qfeat'] = dict(min_keep=min([c['score'] for c in keep2], default=None), max_rej=max(rej, default=0.),
                                n=len(keep2), thr=t)
        elif kind == 'colour' and opt.get('attr'):
            out.update(colour_query(sc, q['label'], clusters_for('all_blocks', prior_label='*'), calib, thr_for('colour', qid)))
            out['detections'] = [det_out(c) for c in out.pop('_pick')]
        elif kind == 'kind' and opt.get('attr'):
            out.update(kind_query(sc, q['label'], clusters_for('all_blocks', prior_label='*'), calib, thr_for('kind', qid)))
            out['detections'] = [det_out(c) for c in out.pop('_pick')]
        elif kind == 'relational' and opt.get('attr'):
            side = 'leftmost' if 'leftmost' in qid else 'rightmost'
            cl = [c for c in clusters_for('all_blocks', prior_label='*') if c['score'] >= thr_for('relational', qid)]
            if task == 'build_tower':
                cl = [c for c in cl if classify_kind(sc, c, calib)[0] == 'cube']
            cl = dedup(cl)
            pick = sorted(cl, key=lambda c: sc.feat(c['rep'])['cx'])
            pick = pick[:1] if side == 'leftmost' else pick[-1:]
            out['detections'] = [det_out(c) for c in pick]
            xs = sorted(sc.feat(c['rep'])['cx'] for c in cl)
            gap = (xs[1] - xs[0] if side == 'leftmost' else xs[-1] - xs[-2]) if len(xs) >= 2 else 100.
            out['qfeat'] = dict(top=pick[0]['score'] if pick else 0., gap_px=gap, n=len(cl))
        else:
            if kind == 'relational':
                v1 = EVAL / 'results' / 'sam3' / task / f'{tag}.json'
                dets = []
                if v1.exists():
                    for r in json.loads(v1.read_text())['queries']:
                        if r['qid'] == qid and r['variant'] == 'short':
                            dets = [d for d in r['detections'] if d['score'] >= thr_for(kind, qid)][:1]
                for d in dets:
                    d.update(src='v1', phrase=q['sam3_prompts']['short'], n_phrases=1, conf=None)
                out['detections'] = dets
                out['qfeat'] = dict(top=dets[0]['score'] if dets else 0.)
                res.append(out)
                continue
            key = qid if qid in PH else q['label']
            cl = clusters_for(key, label=key)
            t = thr_for(kind, key)
            top = cl[0]['score'] if cl else 0.
            sec = cl[1]['score'] if len(cl) > 1 else 0.
            out['detections'] = [det_out(cl[0])] if top >= t else []
            out['qfeat'] = dict(top=top, second=sec, thr=t, n_phr=len(cl[0]['phrases']) if cl else 0)
        res.append(out)
    return res


def dedup(cl):
    keep = []
    for c in cl:
        if any(miou(c['rep'], k['rep']) > 0.3 for k in keep):
            continue
        keep.append(c)
    return keep


def hue_dist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def colour_query(sc, colour, cl, calib, t):
    protos = calib['colour_protos']
    blocks = dedup([c for c in cl if c['score'] >= t])
    best, cand = None, []
    for c in blocks:
        col = sc.colour(c['rep'])
        if col is None:
            continue
        ds = sorted((hue_dist(col['h'], h), name) for name, h in protos.items())
        c['_col'] = ds[0][1]
        c['_col_margin'] = ds[1][0] - ds[0][0]
        if ds[0][1] == colour:
            cand.append(c)
    cand.sort(key=lambda c: -c['_col_margin'])
    pick = cand[:1]
    near = min([hue_dist(sc.colour(c['rep'])['h'], protos[colour]) for c in blocks if sc.colour(c['rep'])] or [180])
    return dict(_pick=pick, qfeat=dict(top=pick[0]['score'] if pick else 0., col_margin=pick[0]['_col_margin'] if pick else None,
                                       nearest_deg=near, n_same=len(cand), n_blocks=len(blocks)))


def classify_kind(sc, c, calib):
    col = sc.colour(c['rep'])
    f = sc.feat(c['rep'])
    if col is None:
        return None, 0.
    if col['s'] < calib['white_s_max'] and col['v'] > calib['white_v_min']:
        return 'cube', 1.
    if 70 <= col['h'] <= 170 and col['s'] > 60:
        return 'prism', 1.
    long = f.get('long', 0.)
    return ('board' if long >= calib['board_min_long'] else 'plate'), abs(long - calib['board_min_long'])


def kind_query(sc, kind, cl, calib, t):
    blocks = dedup([c for c in cl if c['score'] >= t])
    cand = []
    for c in blocks:
        k, m = classify_kind(sc, c, calib)
        if k == kind:
            cand.append((m, c))
    cand.sort(key=lambda x: (-x[1]['score']))
    return dict(_pick=[c for _, c in cand[:1]], qfeat=dict(top=cand[0][1]['score'] if cand else 0., n=len(cand),
                                                           margin=cand[0][0] if cand else None))


VARIANTS = {
    'v2_base': dict(thr=0.5),
    'v2_ens': dict(thr=0.5, ens=1),
    'v2_ens_prior': dict(thr=0.5, ens=1, prior=1),
    'v2_ens_prior_tile': dict(thr=0.5, ens=1, prior=1, tile=1),
    'v2_ens_prior_tile_ex': dict(thr=0.5, ens=1, prior=1, tile=1, ex='all'),
    'v2_ens_prior_tile_ex_attr': dict(thr=0.5, ens=1, prior=1, tile=1, ex='all', attr=1),
    'v2_full': dict(thr=0.5, ens=1, prior=1, tile=1, ex='all', attr=1, excl=1),
    'v2_full_cal': dict(thr=0.5, ens=1, prior=1, tile=1, ex='all', attr=1, excl=1, per_kind_thr=1, per_label_thr=1),
    'v2_full_cal_canon': dict(thr=0.5, ens=1, prior=1, tile=1, ex='all', attr=1, excl=1, per_kind_thr=1, per_label_thr=1, canon=1),
    'v2_full_cal_pw': dict(thr=0.5, ens=1, prior=1, tile=1, ex='all', attr=1, excl=1, per_kind_thr=1, per_label_thr=1, pw=1),
}
for _k in ('prior', 'tile', 'ex', 'ens', 'attr', 'excl'):
    VARIANTS[f'v2_cal_no{_k}'] = {k: v for k, v in VARIANTS['v2_full_cal'].items() if k != _k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--out', default=str(EVAL / 'results' / 'sam3v2'))
    ap.add_argument('--only', default=None)
    ap.add_argument('--calib', default=str(EVAL / 'results' / 'calib_v2.json'))
    ap.add_argument('--tuning-only', action='store_true')
    ap.add_argument('--heldout-only', action='store_true')
    ap.add_argument('--extra-grid', default='')
    a = ap.parse_args()
    for t in [float(x) for x in a.extra_grid.split(',') if x]:
        VARIANTS[f'v2_t{t:g}'] = dict(VARIANTS['v2_full'], thr=t)
    calib = json.loads(Path(a.calib).read_text())
    import re as _re
    queries = json.loads((EVAL / 'data' / 'queries.json').read_text())
    n = 0
    for fr in queries:
        task, tag = fr['task'], fr['tag']
        if a.only and task not in a.only.split(','):
            continue
        _m = _re.match(r'dev3(\d+)$', tag)
        held = bool(_m and int(_m.group(1)) >= 8)
        if (a.tuning_only and held) or (a.heldout_only and not held):
            continue
        if not (EVAL / 'results' / 'sam3bank' / task / f'{tag}.json').exists():
            continue
        rec = dict(task=task, tag=tag, encode_s=None, queries=[])
        bk = json.loads((EVAL / 'results' / 'sam3bank' / task / f'{tag}.json').read_text())
        sc = Scene(EVAL / 'data' / 'frames' / task / tag)
        for v in a.variants.split(','):
            opt = dict(VARIANTS[v], name=v)
            rec['queries'] += ground_frame(task, tag, fr['queries'], opt, calib, bk, sc)
        dst = Path(a.out) / task / f'{tag}.json'
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(rec))
        n += 1
    print('frames', n)


if __name__ == '__main__':
    main()
