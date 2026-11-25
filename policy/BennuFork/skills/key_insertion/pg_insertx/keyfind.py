import numpy as np, cv2
from . import scene as SC
LEN = (0.045, 0.070); AREA = (60, 900)

def rgb_key_mask(obs, slot_xy=None, zt=None, dbg=None):
    zt = SC.TABLE_Z + 0.008 if zt is None else zt
    im = np.asarray(obs['vision']['cam_head']['color'])[..., :3].astype(np.int32); H, W = im.shape[:2]
    xy = SC.ray_plane(obs, 'cam_head', np.ones((H, W), bool), zt)[:, :2].reshape(H, W, 2)
    reg = (np.abs(xy[..., 0]) < 0.45) & (xy[..., 1] > -0.34) & (xy[..., 1] < 0.15)
    P = SC.cloud(obs, 'cam_head')
    reg &= ~SC.dilate(SC.robot_mask(obs, P), 4)
    reg &= ~SC.dilate(P[..., 2] > SC.TABLE_Z + 0.04, 3)
    if slot_xy is not None: reg &= np.linalg.norm(xy - np.asarray(slot_xy, float)[:2], axis=-1) > 0.07
    mx = im.max(-1); mn = im.min(-1); chroma = mx - mn
    if reg.sum() < 1000: return None
    wood = np.median(chroma[reg])
    m = reg & (chroma < 0.45 * wood) & (mx > 70)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    best = None
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if not AREA[0] <= a <= AREA[1]: continue
        mi = lab == i; p = xy[mi]; c = p.mean(0); w, v = np.linalg.eigh(np.cov((p - c).T)); s = (p - c) @ v[:, 1]; r = (p - c) @ v[:, 0]
        L = float(np.percentile(s, 98) - np.percentile(s, 2)); Wd = float(np.percentile(r, 98) - np.percentile(r, 2))
        if dbg is not None: dbg.append(dict(area=a, L=round(L * 1e3, 1), W=round(Wd * 1e3, 1), c=np.round(c, 3).tolist()))
        if not (LEN[0] <= L <= LEN[1]) or Wd > 0.035 or Wd < 0.008: continue
        if best is None or a > best[0]: best = (a, mi)
    return None if best is None else best[1]

def rgb_key(obs, slot_xy=None, dbg=None):
    zt = SC.TABLE_Z + 0.008; m = rgb_key_mask(obs, slot_xy, zt, dbg)
    if m is None: return None
    xy = SC.ray_plane(obs, 'cam_head', m, zt)[:, :2]; pts = np.c_[xy, np.full(len(xy), zt)]
    return dict(centroid=np.r_[np.median(xy, 0), zt], points=pts, n=len(pts), shape=SC.key_shape(pts), source='rgb-metal', mask=m)
