import numpy as np
from .segment import text_masks

PROMPT = 'small object'

class Sam3Watch:
    def __init__(self, every=5, min_score=0.25, w_false=1.0):
        self.anchors = []; self.history = []; self.every = every; self.min_score = min_score; self.w_false = w_false

    def anchor_from(self, masks):
        self.anchors = [np.asarray(m, bool) for m in masks]; self.history = []
        return self.anchors

    def evidence(self, rgb):
        dets = [r['mask'] for r in text_masks(rgb, (PROMPT,), min_score=self.min_score).get(PROMPT, [])]
        return [max([float(np.logical_and(a, d).sum()) / max(1, int(a.sum())) for d in dets] or [0.]) for a in self.anchors]

    def update(self, rgb, step):
        if not self.anchors or step % self.every: return None
        ev = self.evidence(rgb); self.history.append((step, ev)); return ev

    def change_points(self):
        """{anchor: removal step}; an anchor best explained as never removed maps to None."""
        if not self.history: return {}
        ts = [t for t, _ in self.history]; E = np.array([e for _, e in self.history])
        out = {}
        for i in range(E.shape[1]):
            e = E[:, i]; best = None
            for k in range(len(e) + 1):
                c = float((1 - e[:k]).sum() + self.w_false * e[k:].sum())
                if best is None or c < best[0]: best = (c, k)
            out[i] = ts[best[1]] if best[1] < len(ts) else None
        return out

    def order(self):
        cp = self.change_points()
        return sorted([i for i, t in cp.items() if t is not None], key=lambda i: cp[i])

    def absent_now(self, last=2, below=0.3):
        """Anchors whose evidence was below `below` in each of the last `last` samples."""
        if len(self.history) < last: return []
        E = np.array([e for _, e in self.history[-last:]])
        return [i for i in range(E.shape[1]) if (E[:, i] < below).all()]
