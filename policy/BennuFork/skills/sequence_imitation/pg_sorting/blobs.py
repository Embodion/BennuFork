import numpy as np
import cv2
from . import scene as S
from . import camera_geometry as CG
from .detect import ground_point, colour_hist

AIM_REGION = ((-0.36, 0.30), (0.06, 0.36))
TGT_REGION = ((-0.36, 0.46), (-0.27, 0.00))
EMPTY_PATCHES = [((-0.09, 0.09), (-0.19, -0.16)), ((-0.3, 0.25), (0.02, 0.05)), ((-0.3, 0.25), (0.33, 0.37))]
BASKET0_XY = ((-0.52, -0.28), (-0.32, 0.02)); BASKET1_XY = ((0.23, 0.48), (0.08, 0.42))

def region_mask(camera, xr, yr, shape, z=S.TABLE_Z, n=24):
    """Image polygon of a table rectangle."""
    xs = np.linspace(xr[0], xr[1], n); ys = np.linspace(yr[0], yr[1], n)
    pts = [(x, yr[0]) for x in xs] + [(xr[1], y) for y in ys] + [(x, yr[1]) for x in xs[::-1]] + [(xr[0], y) for y in ys[::-1]]
    uv, depth = CG.project(camera, np.array([[x, y, z] for x, y in pts]))
    img = np.zeros(shape[:2], np.uint8); cv2.fillPoly(img, [np.round(uv).astype(np.int32)], 1)
    return img.astype(bool)

class TableModel:
    def __init__(self, rgb, camera):
        lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(float)
        m = np.zeros(rgb.shape[:2], bool)
        for xr, yr in EMPTY_PATCHES: m |= region_mask(camera, xr, yr, rgb.shape)
        px = lab[m]
        self.mean = px.mean(0); self.cov = np.cov(px.T) + np.eye(3) * 4.; self.icov = np.linalg.inv(self.cov)
        d = self.distance(lab[m]); self.thresh = float(np.percentile(d, 99.5))

    def distance(self, lab_px):
        z = lab_px - self.mean
        return np.sqrt(np.einsum('ij,jk,ik->i', z, self.icov, z))

    def foreground(self, rgb, factor=1.3):
        lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(float).reshape(-1, 3)
        d = self.distance(lab).reshape(rgb.shape[:2])
        return d > self.thresh * factor

def blobs(rgb, camera, table, side, min_area=60, max_area=3500, exclude_boxes=()):
    xr, yr = AIM_REGION if side == 'aim' else TGT_REGION
    region = region_mask(camera, xr, yr, rgb.shape)
    for bx, by in (BASKET0_XY, BASKET1_XY): region &= ~region_mask(camera, bx, by, rgb.shape)
    fg = table.foreground(rgb) & region
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(fg, 8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area: continue
        mk = lab == i; ys, xs = np.nonzero(mk)
        v_bottom = ys.max(); u_bottom = float(xs[ys >= v_bottom - 1].mean())
        g = ground_point(camera, (u_bottom, v_bottom))
        if g is None: continue
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        if any(bbox[0] < b[2] and bbox[2] > b[0] and bbox[1] < b[3] and bbox[3] > b[1] for b in exclude_boxes): continue
        out.append(dict(mask=mk, area=area, side=side, bbox=bbox, centre=(float(xs.mean()), float(ys.mean())), bottom=(u_bottom, float(v_bottom)),
                        ground=g, rgb=rgb[mk].astype(float).mean(0), hist=colour_hist(rgb, mk)))
    out.sort(key=lambda b: -b['area'])
    return out

def merge_close(bl, px=14):
    """Merge blobs whose bounding boxes are within px of each other (one object split by a highlight)."""
    merged = []
    for b in bl:
        for m in merged:
            if b['bbox'][0] < m['bbox'][2] + px and b['bbox'][2] > m['bbox'][0] - px and b['bbox'][1] < m['bbox'][3] + px and b['bbox'][3] > m['bbox'][1] - px:
                m['mask'] = m['mask'] | b['mask']; m['area'] += b['area']
                m['bbox'] = [min(m['bbox'][0], b['bbox'][0]), min(m['bbox'][1], b['bbox'][1]), max(m['bbox'][2], b['bbox'][2]), max(m['bbox'][3], b['bbox'][3])]
                break
        else: merged.append(dict(b))
    return merged
