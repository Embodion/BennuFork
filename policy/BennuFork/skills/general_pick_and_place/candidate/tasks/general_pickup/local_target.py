import re

import numpy as np

GENERIC = {'tool', 'toy', 'object', 'item', 'thing', 'figurine', 'set', 'cup', 'frame'}


def parse_desc(instruction):
    m = re.search(r'pick\s+up\s+(?:the\s+)?(.+?)\s+by\s+\d+\s*cm', instruction or '', re.I | re.S)
    return (m.group(1) if m else (instruction or 'object')).strip().rstrip('.')


def target_phrases(instruction):
    desc = parse_desc(instruction)
    w = desc.split()
    out = [desc]
    if len(w) >= 2 and w[-1].lower() in GENERIC:
        out.append(' '.join(w[:-1]))
        if len(w) >= 3:
            out.append(w[-2])
    if len(w) >= 3:
        out.append(' '.join(w[-2:]))
    if len(w) >= 2 and w[-1].lower() not in GENERIC:
        out.append(w[-1])
    seen = []
    for p in out:
        if p not in seen:
            seen.append(p)
    return seen


def _iou(a, b):
    return float(np.logical_and(a, b).sum()) / max(1, int(np.logical_or(a, b).sum()))


def rank_dets(per_phrase, weights=None, merge_iou=.5):
    phrases = list(per_phrase)
    weights = weights or {p: (1.5 if i == 0 else 1.) for i, p in enumerate(phrases)}
    objs = []
    for p in phrases:
        for d in per_phrase[p]:
            for o in objs:
                if _iou(d['mask'], o['mask']) >= merge_iou:
                    o['hits'][p] = max(o['hits'].get(p, 0.), float(d['score']))
                    break
            else:
                objs.append(dict(d, hits={p: float(d['score'])}))
    for o in objs:
        o['ens'] = sum(weights[p] * s for p, s in o['hits'].items())
    return sorted(objs, key=lambda o: -o['ens'])
