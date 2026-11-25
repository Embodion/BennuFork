import math
import numpy as np
import cv2
from pg_agent.camera_geometry import nominal_cameras,project
from pg_agent.rigid import rotation
from pg_agent import segment

def depth_of(obs,cam):
    d=obs['vision'].get(cam,{}).get('depth')
    if d is None:raise ValueError('obsd needs simulator depth in the observation (--env_cfg arx_x5_depth)')
    return np.asarray(d,np.float32)


def pixel_rays(cam,us,vs):
    """World ray origin and unit directions for pixel centres (us, vs)."""
    K=cam['K'];T=cam['camera_to_world']
    d=np.c_[(np.asarray(us,float)-K[0,2])/K[0,0],(np.asarray(vs,float)-K[1,2])/K[1,1],np.ones(len(us))]@T[:3,:3].T
    return T[:3,3],d/np.linalg.norm(d,axis=1,keepdims=True)


def pixel_points(cam,depth,ys,xs):
    z=depth[ys,xs].astype(float);K=cam['K']
    x=(xs-K[0,2])/K[0,0]*z;y=(ys-K[1,2])/K[1,1]*z
    return (np.c_[x,y,z,np.ones_like(z)]@cam['camera_to_world'].T)[:,:3]


def valid(depth,ys,xs):
    d=depth[ys,xs];return np.isfinite(d)&(d>0.03)&(d<6.)


def table_height(cam,depth,stride=4):
    """Height of the dominant horizontal surface in front of the robot (2 mm histogram peak, refined by the median)."""
    H,W=depth.shape;ys,xs=np.mgrid[0:H:stride,0:W:stride];ys=ys.ravel();xs=xs.ravel();ok=valid(depth,ys,xs)
    P=pixel_points(cam,depth,ys[ok],xs[ok])
    sel=(np.abs(P[:,0])<0.6)&(P[:,1]>-0.35)&(P[:,1]<0.35)&(P[:,2]>0.3)&(P[:,2]<1.2)
    z=P[sel,2]
    if len(z)<200:raise ValueError('table plane not found in head depth')
    h,e=np.histogram(z,bins=np.arange(0.3,1.2,0.002));peak=e[int(np.argmax(h))]+0.001
    near=np.abs(z-peak)<0.004
    return float(np.median(z[near])),dict(n=int(near.sum()),fraction=round(float(near.mean()),3))


def object_points(cam,depth,mask,erode_px=2):
    """World points of a mask, eroded so edge pixels (which mix object and background depth) are dropped."""
    m=mask.astype(np.uint8)
    if erode_px and m.sum()>400:m=cv2.erode(m,np.ones((2*erode_px+1,2*erode_px+1),np.uint8))
    ys,xs=np.nonzero(m);ok=valid(depth,ys,xs)
    return pixel_points(cam,depth,ys[ok],xs[ok])


def fit_circle(xy):
    """Algebraic (Kasa) circle fit; returns centre, radius."""
    x,y=xy[:,0],xy[:,1];A=np.c_[2*x,2*y,np.ones(len(x))];b=x*x+y*y
    c,*_=np.linalg.lstsq(A,b,rcond=None);r=math.sqrt(max(c[2]+c[0]**2+c[1]**2,0.))
    return np.array([c[0],c[1]]),r


def ransac_circle(xy,tol=0.003,iters=300,rmin=0.015,rmax=0.09,seed=0):
    rng=np.random.default_rng(seed);best=None;best_n=0
    if len(xy)<10:return None
    for _ in range(iters):
        c,r=fit_circle(xy[rng.choice(len(xy),3,replace=False)])
        if not rmin<=r<=rmax:continue
        n=int((np.abs(np.linalg.norm(xy-c,axis=1)-r)<tol).sum())
        if n>best_n:best,best_n=(c,r),n
    if best is None:return None
    inl=np.abs(np.linalg.norm(xy-best[0],axis=1)-best[1])<tol
    c,r=fit_circle(xy[inl]);return c,r,float(inl.mean())


def silhouette_profile(cam,mask,centre_xy,z_lo,z_hi):
    """(z, r) samples of a vertical surface of revolution with axis through centre_xy: for each mask row, the rays through the
    leftmost/rightmost mask pixels graze the surface, so their closest approach to the axis is r at that height."""
    rows=np.nonzero(mask.any(1))[0];us=[];vs=[]
    for v in rows:
        cols=np.nonzero(mask[v])[0]
        splits=np.nonzero(np.diff(cols)>1)[0];runs=np.split(cols,splits+1);run=max(runs,key=len)
        if len(run)<3:continue
        us+=[run[0]-0.5,run[-1]+0.5];vs+=[v,v]
    if not us:return np.zeros((0,2))
    o,d=pixel_rays(cam,us,vs);c=np.r_[centre_xy,0.]
    dh=d[:,:2];t=((c[:2]-o[:2])@dh.T)/np.maximum((dh*dh).sum(1),1e-12)
    p=o+t[:,None]*d;r=np.linalg.norm(p[:,:2]-c[:2],axis=1);z=p[:,2]
    keep=(z>z_lo)&(z<z_hi)&(t>0)
    return np.c_[z[keep],r[keep]]


def measure_bottle(cam,depth,mask,table_z,bin_h=0.005,neck_above_start=0.030):
    """Upright bottle from its head-camera mask: axis centre, height, radius profile, neck grasp height, lip radius."""
    P=object_points(cam,depth,mask);P=P[P[:,2]>table_z+0.003]
    if len(P)<80:return None
    top=float(np.percentile(P[:,2],99.5));H=top-table_z
    if not 0.08<H<0.40:return dict(ok=False,reason=f'height {H:.3f}')
    body=P[(P[:,2]>table_z+0.015)&(P[:,2]<table_z+0.5*H)]
    if len(body)<40:return dict(ok=False,reason='few body points')
    rc=ransac_circle(body[:,:2],tol=0.002,rmin=0.015,rmax=0.08)
    if rc is None:return dict(ok=False,reason='no body circle')
    centre,r_fit,inl=rc
    prof=silhouette_profile(cam,mask,centre,table_z+0.004,top+0.002)
    if len(prof)<20:return dict(ok=False,reason='no silhouette profile')
    edges=np.arange(table_z,top+bin_h,bin_h);rz=[]
    for z0,z1 in zip(edges[:-1],edges[1:]):
        s=prof[(prof[:,0]>=z0)&(prof[:,0]<z1),1]
        rz.append(float(np.median(s)) if len(s)>=2 else np.nan)
    rz=np.array(rz);zc=(edges[:-1]+edges[1:])/2-table_z
    ok=np.isfinite(rz)
    if ok.sum()<8:return dict(ok=False,reason='sparse profile')
    rz=np.interp(zc,zc[ok],rz[ok])
    rz=np.array([np.median(rz[max(0,i-1):i+2]) for i in range(len(rz))])
    lower=zc<0.5*H
    r_body=float(np.percentile(rz[lower],80)) if lower.any() else float(r_fit)
    upper=zc>0.3*H
    lip=float(np.median(rz[zc>H-0.012])) if (zc>H-0.012).any() else float(rz[-1])
    near=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    Q=object_points(cam,depth,near,erode_px=0);hq=np.linalg.norm(Q[:,:2]-centre,axis=1);zq=Q[:,2]-table_z
    keep=(hq<2.*r_body)&(zq>0.003);hq,zq=hq[keep],zq[keep]
    neck_start=None
    for z0 in np.arange(round(0.4*H,3),H-0.02,0.0025):
        sl=hq[(zq>=z0)&(zq<z0+0.005)]
        if len(sl)>5 and np.percentile(sl,90)<=1.15*lip:neck_start=float(z0);break
    neck=float(np.clip(neck_start+neck_above_start,0.55*H,0.88*H)) if neck_start is not None else 0.75*H
    vol=rz**2;com=float((vol*zc).sum()/max(vol.sum(),1e-9))
    segs=[];z0=0.;rs=[rz[0]]
    for i in range(1,len(rz)):
        if abs(rz[i]-np.median(rs))>0.004:
            segs.append((z0,float(edges[i]-table_z),float(np.median(rs))));z0=float(edges[i]-table_z);rs=[]
        rs.append(rz[i])
    segs.append((z0,H,float(np.median(rs))))
    shoulder=float(zc[np.nonzero(rz>=0.9*r_body)[0].max()]) if (rz>=0.9*r_body).any() else 0.5*H
    shape=dict(bottom=0.,mouth=H,radius=r_body,length=H,lip=lip,neck=neck,com=com,segments=segs,
               ring=[(0.,float(rz[0])),(shoulder,r_body),(H,lip)],source='depth')
    return dict(ok=True,centre=[float(centre[0]),float(centre[1])],table_z=table_z,height=H,neck_start=neck_start,radius_fit=float(r_fit),inliers=inl,
                shape=shape,profile=[[round(float(a),4),round(float(b),4)] for a,b in zip(zc,rz)],n_points=int(len(P)))


def measure_cup(cam,depth,mask,table_z):
    """Cup rim from its head-camera mask: rim height (top of the points) and a RANSAC circle on the rim slab (front and back rim
    are both visible from the head camera; the handle's top sits below the rim and drops out as an outlier)."""
    P=object_points(cam,depth,mask,erode_px=1);P=P[P[:,2]>table_z+0.003]
    if len(P)<60:return None
    top=float(np.percentile(P[:,2],99.8));h=top-table_z
    if not 0.03<h<0.25:return dict(ok=False,reason=f'height {h:.3f}')
    slab=P[P[:,2]>top-0.008]
    rc=ransac_circle(slab[:,:2],tol=0.003,rmin=0.02,rmax=0.09)
    if rc is None:return dict(ok=False,reason='no rim circle')
    c,r,inl=rc
    return dict(ok=True,centre=[float(c[0]),float(c[1])],top_z=top,height=h,radius=float(r),inliers=inl,n_points=int(len(P)))


def box_iou(a,b):
    ix=max(0.,min(a[2],b[2])-max(a[0],b[0]));iy=max(0.,min(a[3],b[3])-max(a[1],b[1]));i=ix*iy
    u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i;return i/u if u>0 else 0.


def gripper_mask(obs,arm,near=0.22):
    """Wrist-camera pixels of the robot's own gripper: everything closer than `near` before anything is held (measured live)."""
    cam='cam_'+arm+'_wrist'
    if cam not in obs['vision'] or 'depth' not in obs['vision'][cam]:return None
    d=np.asarray(obs['vision'][cam]['depth'],np.float32);return np.isfinite(d)&(d>0)&(d<near)


ESCAPE_CHAMFER=15.2


def silhouette(cam,pos,q,shape_hw,bshape,n=28):
    full=np.zeros(shape_hw[:2],np.uint8);R=rotation(q);p=np.asarray(pos,float)
    for z0,z1,r in bshape['segments']:
        pts=[p+R@np.array([r*math.cos(a),r*math.sin(a),z]) for z in (z0,z1) for a in np.linspace(0,2*np.pi,n,endpoint=False)]
        uv,dep=project(cam,np.array(pts))
        if not (dep>0.01).all():return None
        cv2.fillConvexPoly(full,cv2.convexHull(uv.astype(np.float32)).astype(np.int32),1)
    return full.astype(bool)


def held_bottle_chamfer(obs,pos,q,bshape,band=40):
    rgb=obs['vision']['cam_head']['color'];cam=nominal_cameras(obs['state'])['cam_head']
    sil=silhouette(cam,pos,q,rgb.shape,bshape)
    if sil is None:return None
    edges=cv2.Canny(cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2GRAY),60,160)>0
    dist=cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2,3)
    cs,_=cv2.findContours(sil.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not cs:return None
    pts=np.concatenate([c.reshape(-1,2) for c in cs]);h,w=rgb.shape[:2]
    pts=pts[(pts[:,0]>2)&(pts[:,0]<w-2)&(pts[:,1]>2)&(pts[:,1]<h-2)]
    return float(np.minimum(dist[pts[:,1],pts[:,0]],band).mean()) if len(pts)>=40 else None


COLOUR_RGB = dict(red=(220, 30, 30), turquoise=(30, 210, 200), violet=(190, 170, 225), black=(45, 45, 48), white=(235, 235, 235),
                  brown=(110, 85, 75))


def parse_language(instruction):
    """[(bottle colour, bowl colour)] in the order the instruction asks for."""
    import re
    pairs = re.findall(r'from the \w+ (\w+) bottle into the \w+ (\w+) bowl', str(instruction))
    return [(a.lower(), b.lower()) for a, b in pairs]


def colour_cost(rgb_mean, word):
    ref = np.asarray(COLOUR_RGB.get(word, (128, 128, 128)), float); c = np.asarray(rgb_mean, float)
    cn = c / max(c.sum(), 1.); rn = ref / max(ref.sum(), 1.)
    return float(np.linalg.norm(cn - rn) * 3. + abs(c.mean() - ref.mean()) / 255.)


def assign(cands, words):
    """Brute-force one-to-one assignment of detections to colour words (3! permutations)."""
    import itertools
    best = None
    for perm in itertools.permutations(range(len(cands)), len(words)):
        c = sum(colour_cost(cands[i]['rgb'], w) for i, w in zip(perm, words))
        if best is None or c < best[0]: best = (c, perm)
    return None if best is None else {w: cands[i] for i, w in zip(best[1], words)}


def _dedupe(dets, min_dist=0.05):
    out = []
    for d in sorted(dets, key=lambda d: -d['score']):
        if all(np.linalg.norm(np.asarray(d['centre']) - np.asarray(o['centre'])) > min_dist for o in out): out.append(d)
    return out


def locate_language(obs, min_score=0.35):
    """Bottles (measured profile) and bowls (rim) from the head camera, each with the mean colour of its mask."""
    rgb = obs['vision']['cam_head']['color']; depth = depth_of(obs, 'cam_head'); cam = nominal_cameras(obs['state'])['cam_head']
    table_z, tinfo = table_height(cam, depth)
    res = segment.text_masks(rgb, ('bottle', 'bowl'), min_score=0.25)
    bottles = []; bowls = []; rej = []
    for d in res.get('bottle', []):
        if d['score'] < min_score: continue
        m = measure_bottle(cam, depth, d['mask'], table_z)
        if not m or not m.get('ok'): rej.append(dict(kind='bottle', box=d['box'], reason=(m or {}).get('reason', 'few points'))); continue
        er = cv2.erode(d['mask'].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        bottles.append(dict(m, score=float(d['score']), box=d['box'], rgb=rgb[er if er.sum() > 50 else d['mask']].mean(0).tolist()))
    for d in res.get('bowl', []):
        if d['score'] < min_score: continue
        m = measure_cup(cam, depth, d['mask'], table_z)
        if not m or not m.get('ok'): rej.append(dict(kind='bowl', box=d['box'], reason=(m or {}).get('reason', 'few points'))); continue
        er = cv2.erode(d['mask'].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        bowls.append(dict(m, score=float(d['score']), box=d['box'], rgb=rgb[er if er.sum() > 50 else d['mask']].mean(0).tolist()))
    bottles = _dedupe(bottles); bowls = _dedupe(bowls)
    return dict(table_z=table_z, table=tinfo, bottles=bottles, bowls=bowls, rejected=rej)


def above_table_blobs(cam, depth, table_z, min_px=300, rise=0.01):
    """Connected head-image regions standing > rise above the table plane inside the workspace (robot arms excluded by y)."""
    H, W = depth.shape; ys, xs = np.mgrid[0:H, 0:W]; ok = valid(depth, ys.ravel(), xs.ravel()).reshape(H, W)
    P = pixel_points(cam, depth, ys.ravel(), xs.ravel()).reshape(H, W, 3)
    m = ok & (P[..., 2] > table_z + rise) & (np.abs(P[..., 0]) < 0.55) & (P[..., 1] > -0.32) & (P[..., 1] < 0.35)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    out = []
    for i in range(1, n):
        if st[i, 4] < min_px: continue
        b = lab == i
        if P[..., 1][b].min() > -0.29: out.append(b); continue
        part = b & (P[..., 1] > -0.24) & (P[..., 2] < table_z + 0.12)
        if part.sum() >= min_px:
            k, lab2, st2, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8))
            out += [(lab2 == j) for j in range(1, k) if st2[j, 4] >= min_px]
    return out


def measure_vessel(cam, depth, mask, table_z):
    """Upright open vessel (cup or vase) from its head mask: rim height, opening centre + radius (RANSAC circle on the top slab),
    footprint centre and max body radius (from all points)."""
    P = object_points(cam, depth, mask, erode_px=1); P = P[P[:, 2] > table_z + 0.003]
    if len(P) < 60: return None
    top = float(np.percentile(P[:, 2], 99.8)); h = top - table_z
    if not 0.03 < h < 0.30: return dict(ok=False, reason=f'height {h:.3f}')
    slab = P[P[:, 2] > top - 0.006]
    rc = ransac_circle(slab[:, :2], tol=0.003, rmin=0.012, rmax=0.09)
    if rc is None: return dict(ok=False, reason='no rim circle')
    c, r, inl = rc
    body = P[P[:, 2] < table_z + 0.6 * h]
    bc = np.median(body[:, :2], 0) if len(body) > 20 else c
    rmax = float(np.percentile(np.linalg.norm(P[:, :2] - c, axis=1), 95))
    return dict(ok=True, centre=[float(c[0]), float(c[1])], top_z=top, height=h, radius=float(r), inliers=inl, body_centre=bc.tolist(),
                body_radius=rmax, n_points=int(len(P)))


def locate_vase(obs, min_score=0.3):
    """Cup and vase."""
    rgb = obs['vision']['cam_head']['color']; depth = depth_of(obs, 'cam_head'); cam = nominal_cameras(obs['state'])['cam_head']
    table_z, tinfo = table_height(cam, depth)
    res = segment.text_masks(rgb, ('cup', 'yellow cup', 'vase', 'white vase'), min_score=0.2)
    blobs = []
    for b in above_table_blobs(cam, depth, table_z):
        m = measure_vessel(cam, depth, b, table_z)
        if not m or not m.get('ok'): continue
        sc = dict(cup=0., vase=0.)
        for q in res:
            for d in res[q]:
                ov = float((d['mask'] & b).sum()) / max(1., float(min(d['mask'].sum(), b.sum())))
                if ov > 0.5: k = 'cup' if 'cup' in q else 'vase'; sc[k] = max(sc[k], float(d['score']))
        blobs.append(dict(m, area=int(b.sum()), sam=sc))
    out = dict(table_z=table_z, table=tinfo, candidates=[{k: v for k, v in b.items()} for b in blobs])
    short = [b for b in blobs if b['height'] < 0.12]; tall = [b for b in blobs if b['height'] >= 0.10]
    if short: out['cup'] = max(short, key=lambda b: (b['sam']['cup'], -b['height']))
    rest = [b for b in tall if 'cup' not in out or b is not out['cup']]
    if rest: out['vase'] = max(rest, key=lambda b: (b['sam']['vase'], b['area']))
    for k in ('cup', 'vase'):
        if k in out: out[k] = dict(out[k], score=out[k]['sam'][k], prompt='blob+sam3')
    return out


def vessel_still_on_table(obs, centre_xy, height, radius=0.06, tol=0.03):
    """Head depth check after a lift: is there still an object of about `height` standing at `centre_xy`? (depth only, no SAM)"""
    depth = depth_of(obs, 'cam_head'); cam = nominal_cameras(obs['state'])['cam_head']
    table_z, _ = table_height(cam, depth)
    for b in above_table_blobs(cam, depth, table_z, min_px=150):
        m = measure_vessel(cam, depth, b, table_z)
        if m and m.get('ok') and abs(m['height'] - height) < tol and np.linalg.norm(np.asarray(m['centre']) - np.asarray(centre_xy)) < radius:
            return True
    return False


def held_in_wrist(obs, arm, near=0.12):
    """Fraction of the wrist camera's central window closer than `near` m."""
    d = depth_of(obs, f'cam_{arm}_wrist'); H, W = d.shape
    c = d[int(0.15 * H):int(0.6 * H), int(0.25 * W):int(0.75 * W)]
    return float(((c > 0.02) & (c < near)).mean())
