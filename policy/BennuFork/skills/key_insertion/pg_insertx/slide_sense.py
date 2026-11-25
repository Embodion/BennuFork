"""Key slide in B's pads from B's own wrist camera (key_step_insert): the camera is fixed to the hand, so the held key's
ring sits at a fixed image place unless the key slides along the pads. A blocked press pushes the key up into the hand and
the ring moves down the image (~8 px/mm); a key that enters the hole does not move in the image."""
import numpy as np

BAND = (280, 362)
ROWS = (220, 430)


def _gray(im): return np.asarray(im, np.float32)[..., :3].mean(-1)


def ring_patch(im):
    """Rows of the ring (wide neutral-bright run in the finger band) and its grayscale patch, or None."""
    im = np.asarray(im)
    f = im[..., :3].astype(np.int16); mx = f.max(-1); mn = f.min(-1)
    m = (mn > 95) & (mx - mn < 40)
    w = m[:, BAND[0]:BAND[1]].sum(1)
    rows = np.nonzero(w >= 18)[0]
    rows = rows[(rows >= ROWS[0]) & (rows <= ROWS[1])]
    if len(rows) < 8: return None
    runs = np.split(rows, np.nonzero(np.diff(rows) > 3)[0] + 1); run = max(runs, key=len)
    if len(run) < 8: return None
    r0, r1 = int(run[0]), int(run[-1])
    g = _gray(im)[max(0, r0 - 4):r1 + 5, BAND[0]:BAND[1]]
    return dict(rows=[r0, r1], top=max(0, r0 - 4), patch=g)


def ring_shift(pt, im, lo=-12, hi=140):
    """Vertical image shift (px, + = down the image = key pushed up into the hand) of the ring patch in image `im`."""
    g = _gray(im)[:, BAND[0]:BAND[1]]; P = pt['patch']; h = len(P)
    P0 = P - P.mean(); nP = np.sqrt((P0 * P0).sum()) + 1e-6
    best = (None, -2.)
    for dy in range(lo, hi + 1):
        a = pt['top'] + dy
        if a < 0 or a + h > g.shape[0]: continue
        W = g[a:a + h]; W0 = W - W.mean(); s = float((W0 * P0).sum() / (np.sqrt((W0 * W0).sum()) * nP + 1e-6))
        if s > best[1]: best = (dy, s)
    return dict(dy=best[0], ncc=round(best[1], 3))
