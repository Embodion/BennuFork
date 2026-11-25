import numpy as np

PHRASES = {
    'keyboard': ['computer keyboard', 'keyboard'],
    'mouse': ['computer mouse', 'mouse'],
    'alarm clock': ['alarm clock', 'clock', 'small white clock', 'small cream box'],
    'figurine': ['figurine', 'toy figure', 'small statue', 'cactus in pot', 'iron man figure', 'hulk figure'],
    'drawer': ['white drawer cabinet', 'white cabinet', 'white dresser', 'white box'],
    'mouse pad': ['mouse pad', 'black mat', 'black rectangle'],
    'keyboard frame': ['thin rectangular outline', 'rectangle outline'],
    'stand': ['small square tile', 'small square pad', 'small square cushion', 'coaster'],
}
TILE_PHRASES = ['alarm clock', 'small cream box', 'small square cushion', 'coaster', 'figurine', 'rectangle outline', 'mouse pad']
TILES = [(x0, y0, x0 + 256, y0 + 180) for y0 in (40, 180) for x0 in (0, 192, 384)]
KIND_MIN_SCORE = .1
FIGURINE_KINDS = {'cactus in pot': 'cactus in pot', 'iron man figure': 'iron man', 'hulk figure': 'hulk'}

PRIORS = {
    'keyboard': dict(h=(.008, .06), size=(.2, .55), short=.07, score=.3),
    'mouse': dict(h=(.015, .085), size=(.04, .16), short=.025, score=.08),
    'alarm clock': dict(h=(.03, .45), size=(.04, .17), short=.025, score=.02),
    'figurine': dict(h=(.025, .32), size=(.02, .18), short=.0, score=.15),
    'drawer': dict(h=(.08, .45), size=(.12, .7), short=.06, score=.08),
    'mouse pad': dict(h=(-.01, .02), size=(.14, .45), short=.12, score=.3),
    'keyboard frame': dict(h=(-.01, .015), size=(.22, .65), short=.05, score=.3),
    'stand': dict(h=(-.006, .012), size=(.02, .058), short=.008, score=.03),
}
ORDER = ['keyboard', 'mouse', 'drawer', 'mouse pad', 'alarm clock', 'figurine', 'keyboard frame', 'stand']
ALARM_ON_TABLE_MAX_TOP = .15
ALARM_DRAWER_MARGIN = .03


def phrase_label(phrase):
    return [lab for lab, ps in PHRASES.items() if phrase in ps]


def backproject_mask(depth, K, T, mask):
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    d = depth[v, u]
    ray = np.stack([(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], np.ones_like(d)], 1) * d[:, None]
    ray = ray * np.array([1., -1., -1.])
    T = np.asarray(T, float)
    return ray @ T[:3, :3].T + T[:3, 3]


def stats(mask, depth, K, T, table_z):
    P = backproject_mask(depth, K, T, mask)
    if len(P) < 8:
        return None
    z = P[:, 2] - table_z
    lo, hi = np.quantile(P[:, :2], .03, axis=0), np.quantile(P[:, :2], .97, axis=0)
    xy = P[:, :2] - P[:, :2].mean(0)
    w, V = np.linalg.eigh(np.cov(xy.T) + 1e-9 * np.eye(2))
    proj = xy @ V
    ext = np.quantile(proj, .97, axis=0) - np.quantile(proj, .03, axis=0)
    return dict(top=float(np.quantile(z, .95)), size=float(max(hi - lo)), short=float(min(ext)),
                long=float(max(ext)), centroid=P.mean(0).tolist(), n=len(P), lo=lo.tolist(), hi=hi.tolist())


FLOAT_CUT_LABELS = ('alarm clock', 'mouse')
FLOAT_GAP_M, FLOAT_MIN_LOW_FRAC = .03, .35


def cut_floating(mask, depth, K, T):
    """mask minus the pixels above the first >= FLOAT_GAP_M gap in back-projected z, when the part below holds at
    least FLOAT_MIN_LOW_FRAC of the points; returns (mask, cut pixel count)."""
    valid = mask & np.isfinite(depth) & (depth > 0)
    P = backproject_mask(depth, K, T, valid)
    if len(P) < 30:
        return mask, 0
    z = np.sort(P[:, 2])
    k = np.flatnonzero(np.diff(z) >= FLOAT_GAP_M)
    if not len(k) or (k[0] + 1) < FLOAT_MIN_LOW_FRAC * len(z):
        return mask, 0
    zcut = z[k[0]] + .5 * FLOAT_GAP_M
    v, u = np.nonzero(valid)
    out = mask.copy()
    hi = P[:, 2] > zcut
    out[v[hi], u[hi]] = False
    return out, int(hi.sum())


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.


def select(dets, depth, K, T, table_z, labels=None, priors=None, log=None, alarm_support_rule=False):
    priors = priors or PRIORS
    labels = labels or ORDER
    rejected, passing = [], {lab: [] for lab in labels}
    for d in dets:
        labs = [lab for lab in phrase_label(d['phrase']) if lab in passing and d['score'] >= priors[lab]['score']]
        if not labs or d['mask'].sum() < 6:
            continue
        st = stats(d['mask'], depth, K, T, table_z)
        for lab in labs:
            pr = priors[lab]
            if (st is not None and pr['h'][0] <= st['top'] <= pr['h'][1] and pr['size'][0] <= st['size'] <= pr['size'][1]
                    and st['short'] >= pr['short']):
                passing[lab].append(dict(d, stats=st))
            elif d['score'] >= .3:
                rejected.append(dict(label=lab, score=round(d['score'], 3), phrase=d['phrase'], src=d.get('src'),
                                     stats=None if st is None else {k: round(v, 3) for k, v in st.items()
                                                                    if k not in ('centroid', 'lo', 'hi')}))
    cands = []
    for lab, ds in passing.items():
        clusters = []
        for d in sorted(ds, key=lambda d: -d['score']):
            for c in clusters:
                if iou(c['rep'], d['mask']) >= .5 or iou(c['big']['mask'], d['mask']) >= .5:
                    c['members'].append(d)
                    if d['mask'].sum() > c['big']['mask'].sum():
                        c['big'] = d
                    break
            else:
                clusters.append(dict(score=d['score'], rep=d['mask'], big=d, phrase=d['phrase'], members=[d]))
        for c in clusters:
            nph = len({(m['phrase'], m.get('src', 'full')) for m in c['members']})
            cands.append(dict(label=lab, score=c['score'], rank=c['score'] + .02 * min(nph - 1, 5), mask=c['big']['mask'],
                              phrase=c['phrase'], stats=c['big']['stats'], members=c['members'], support=nph))
    cands.sort(key=lambda c: -c['rank'])
    drawer = next((c for c in cands if c['label'] == 'drawer'), None)
    keep = []
    for c in cands:
        if alarm_support_rule and c['label'] == 'alarm clock' and c['stats']['top'] > ALARM_ON_TABLE_MAX_TOP:
            cx, cy = c['stats']['centroid'][:2]
            dl, dh = (drawer['stats']['lo'], drawer['stats']['hi']) if drawer else ((9, 9), (-9, -9))
            dtop = drawer['stats']['top'] if drawer else 9
            if not (dl[0] - ALARM_DRAWER_MARGIN <= cx <= dh[0] + ALARM_DRAWER_MARGIN
                    and dl[1] - ALARM_DRAWER_MARGIN <= cy <= dh[1] + ALARM_DRAWER_MARGIN
                    and c['stats']['top'] >= dtop + .02):
                rejected.append(dict(label='alarm clock', score=round(c['score'], 3), phrase=c['phrase'], why='high_off_drawer'))
                continue
        keep.append(c)
    cands = keep
    out, taken = {}, []
    for c in cands:
        if c['label'] in out:
            continue
        if any(iou(c['mask'], t) > .3 for t in taken):
            continue
        if c['label'] == 'figurine':
            best = None
            for d in dets:
                kind = FIGURINE_KINDS.get(d['phrase'])
                if not kind or d['score'] < KIND_MIN_SCORE:
                    continue
                area = d['mask'].sum()
                if area and np.logical_and(d['mask'], c['mask']).sum() / area >= .6 and (best is None or d['score'] > best[0]):
                    best = (d['score'], kind)
            c['kind'] = best[1] if best else 'other'
        out[c['label']] = c
        taken.append(c['mask'])
    out['_rejected'] = rejected
    return out


def estimate_table_z(depth, K, T, lo=.6, hi=.95, stride=4):
    """Height of the dominant horizontal surface in the frame (the table top): mode of back-projected z in
    2 mm bins, refined by the median of points within 4 mm of it. Observation only."""
    m = np.zeros(depth.shape, bool)
    m[::stride, ::stride] = True
    P = backproject_mask(depth, K, T, m)
    z = P[:, 2]
    z = z[(z > lo) & (z < hi)]
    if len(z) < 200:
        return None
    hist, edges = np.histogram(z, bins=np.arange(lo, hi + .002, .002))
    z0 = .5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])
    near = z[np.abs(z - z0) < .004]
    return float(np.median(near)) if len(near) > 100 else float(z0)


class Z0Grounder:
    """perception.local_grounder: fresh head frame -> instances for the labels a query asks for."""

    def __init__(self, client, query_labels, log=None, table_z_fallback=.765, hand_pixels=None):
        self.client, self.query_labels = client, dict(query_labels)
        self.hand_pixels = hand_pixels
        self.log = log or (lambda event, **kw: None)
        self.table_z_fallback = table_z_fallback
        self.calls = []

    @staticmethod
    def prompts():
        out = [(p, 'full', None) for ps in PHRASES.values() for p in ps]
        out += [(p, f'tile{i}', tb) for i, tb in enumerate(TILES) for p in TILE_PHRASES]
        seen, uniq = set(), []
        for p in out:
            if (p[0], p[1]) not in seen:
                seen.add((p[0], p[1]))
                uniq.append(p)
        return uniq

    def __call__(self, frame, query, stage):
        import time
        labels = self.query_labels.get(query)
        if not labels:
            raise KeyError(f'z0: no labels for query {query[:60]!r}')
        t = time.time()
        dets = self.client.detect(frame['png'], self.prompts())
        t_det = time.time() - t
        depth, K, T = np.asarray(frame['depth'], float), np.asarray(frame['K'], float), np.asarray(frame['T_world_camera'], float)
        tz = estimate_table_z(depth, K, T)
        hand = None
        if self.hand_pixels is not None:
            try:
                hand = self.hand_pixels(frame)
            except Exception:
                hand = None
        if hand is not None and hand.shape == depth.shape and hand.any():
            cut = 0
            for d in dets:
                k = int((d['mask'] & hand).sum())
                if k:
                    d['mask'] = d['mask'] & ~hand
                    cut += k
            self.log('z0_hand_cut', stage=stage, pixels=cut)
        nf = 0
        for d in dets:
            if any(lab in FLOAT_CUT_LABELS for lab in phrase_label(d['phrase'])):
                d['mask'], k = cut_floating(d['mask'], depth, K, T)
                nf += k
        if nf:
            self.log('z0_float_cut', stage=stage, pixels=nf)
        tz_used = tz if tz is not None and abs(tz - self.table_z_fallback) < .06 else self.table_z_fallback
        out = select(dets, depth, K, T, tz_used, alarm_support_rule=(stage == 'survey'))
        rows = []
        for lab in labels:
            c = out.get(lab)
            if c is None:
                continue
            ys, xs = np.nonzero(c['mask'])
            attrs = dict(source='sam3_z0', phrase=c['phrase'], support=c['support'])
            if lab == 'figurine':
                attrs['kind'] = c.get('kind', 'other')
            rows.append(dict(label=lab, box_xyxy=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                             attributes=attrs, _mask=c['mask'], _score=float(c['score']),
                             _provenance=dict(model='sam3', selector='z0_ground', phrase=c['phrase'])))
        rec = dict(stage=stage, labels=labels, n_dets=len(dets), detect_s=round(t_det, 2),
                   select_s=round(time.time() - t - t_det, 2), table_z=tz, table_z_used=tz_used,
                   found={lab: (round(float(out[lab]['score']), 3), out[lab]['phrase']) for lab in ORDER if lab in out},
                   rejected=out['_rejected'][:12])
        self.calls.append(rec)
        self.log('z0_ground', **rec)
        return rows
