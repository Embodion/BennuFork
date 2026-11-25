import math
import numpy as np
import cv2
from .camera_geometry import nominal_cameras,project
from .rigid import rotation
from . import segment

BOTTLE_REGION=dict(x=(0.03,0.33),y=(-0.24,0.10))
CUP_REGION=dict(x=(-0.12,0.12),y=(-0.18,0.08))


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


def measure_bottle(cam,depth,mask,table_z,bin_h=0.005,neck_above_start=0.037):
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
        if len(sl)>5 and np.median(sl)<=1.15*lip:neck_start=float(z0);break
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


def in_region(xy,region,margin=0.):
    return region['x'][0]-margin<=xy[0]<=region['x'][1]+margin and region['y'][0]-margin<=xy[1]<=region['y'][1]+margin


def box_iou(a,b):
    ix=max(0.,min(a[2],b[2])-max(a[0],b[0]));iy=max(0.,min(a[3],b[3])-max(a[1],b[1]));i=ix*iy
    u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i;return i/u if u>0 else 0.


def locate(obs,min_score=0.4,prompts=(('bottle',),('cup','mug')),neck_above_start=None):
    """Bottle and cup from the head camera: SAM 3 masks, each measured in 3D; candidates must sit where the task places them."""
    rgb=obs['vision']['cam_head']['color'];depth=depth_of(obs,'cam_head');cam=nominal_cameras(obs['state'])['cam_head']
    table_z,tinfo=table_height(cam,depth)
    allp=tuple(p for group in prompts for p in group)
    res=segment.text_masks(rgb,allp,min_score=0.25)
    out=dict(table_z=table_z,table=tinfo,n_masks=sum(len(v) for v in res.values()),bottle_candidates=[],cup_candidates=[],segmenter='sam3+depth')
    bottles=[]
    for p in prompts[0]:
        for d in res.get(p,[]):
            if d['score']<min_score:continue
            m=measure_bottle(cam,depth,d['mask'],table_z,**({} if neck_above_start is None else dict(neck_above_start=neck_above_start)))
            if not m or not m.get('ok'):out['bottle_candidates'].append(dict(score=d['score'],box=d['box'],reason=(m or {}).get('reason','few points')));continue
            if not in_region((abs(m['centre'][0]),m['centre'][1]),BOTTLE_REGION):
                out['bottle_candidates'].append(dict(score=d['score'],centre=m['centre'],reason='outside bottle region'));continue
            bottles.append(dict(m,score=float(d['score']),box=d['box']))
    bottles.sort(key=lambda b:-b['score'])
    cups=[]
    for p in prompts[1]:
        for d in res.get(p,[]):
            if d['score']<min_score:continue
            if bottles and box_iou(d['box'],bottles[0]['box'])>0.25:continue
            m=measure_cup(cam,depth,d['mask'],table_z)
            if not m or not m.get('ok'):out['cup_candidates'].append(dict(score=d['score'],box=d['box'],reason=(m or {}).get('reason','few points')));continue
            if not in_region(m['centre'],CUP_REGION):
                out['cup_candidates'].append(dict(score=d['score'],centre=m['centre'],reason='outside cup region'));continue
            cups.append(dict(m,score=float(d['score']),box=d['box'],prompt=p))
        if cups:break
    if not cups:
        m=depth_cup_mask(cam,depth,table_z,exclude=bottles[0]['box'] if bottles else None)
        if m is not None:
            c=measure_cup(cam,depth,m,table_z)
            if c and c.get('ok') and in_region(c['centre'],CUP_REGION):cups.append(dict(c,score=0.,box=None,prompt='depth_fallback'))
            else:out['cup_candidates'].append(dict(prompt='depth_fallback',reason=(c or {}).get('reason','few points')))
    cups.sort(key=lambda c:-c['score'])
    def brief(x):return {k:v for k,v in x.items() if k not in ('profile',)}
    out['bottle_candidates']+= [brief(b) for b in bottles[:3]];out['cup_candidates']+=[brief(c) for c in cups[:3]]
    if bottles:out['bottle']=bottles[0]
    if cups:out['cup']=cups[0]
    return out


def depth_cup_mask(cam,depth,table_z,exclude=None,min_h=0.02):
    """Pixels of the largest connected blob that stands >= min_h above the table inside CUP_REGION (bottle box excluded)."""
    H,W=depth.shape;ys,xs=np.mgrid[0:H,0:W];ys=ys.ravel();xs=xs.ravel();ok=valid(depth,ys,xs)
    P=np.full((H*W,3),np.nan);P[ok]=pixel_points(cam,depth,ys[ok],xs[ok])
    sel=ok&(P[:,2]>table_z+min_h)&(P[:,2]<table_z+0.3)
    sel&=(P[:,0]>CUP_REGION['x'][0]-0.03)&(P[:,0]<CUP_REGION['x'][1]+0.03)&(P[:,1]>CUP_REGION['y'][0]-0.03)&(P[:,1]<CUP_REGION['y'][1]+0.03)
    m=sel.reshape(H,W).astype(np.uint8)
    if exclude is not None:
        x0,y0,x1,y1=[int(v) for v in exclude];m[max(0,y0-3):y1+4,max(0,x0-3):x1+4]=0
    n,lab,stats,_=cv2.connectedComponentsWithStats(m,8)
    if n<2:return None
    k=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    return lab==k if stats[k,cv2.CC_STAT_AREA]>=150 else None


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


def fit_held_bottle(cam,depth,mask,pos,q,bshape,zc=0.15):
    """Refine the believed in-hand bottle pose (bottom-origin frame) from head depth: 2 lateral offsets of the axis at height zc (near the grasp) and 2 axis tilts, minimising the clipped distance of the mask's 3D points to the surface of revolution with the measured radius profile."""
    pts=object_points(cam,depth,mask,erode_px=1)
    if len(pts)<60:return None
    R=rotation(q);ax0=R[:,2];u=R[:,0];v=R[:,1];c0=np.asarray(pos,float)+zc*ax0;segs=bshape['segments']
    def rad(t):
        r=np.full(len(t),np.nan)
        for z0,z1,rr in segs:r[(t>=z0)&(t<=z1)]=rr
        return r
    def model(x):
        a=ax0+x[2]*u+x[3]*v;a=a/np.linalg.norm(a);return c0+x[0]*u+x[1]*v-zc*a,a
    def resid(x):
        o,a=model(x);d=pts-o;t=d@a;perp=np.linalg.norm(d-np.outer(t,a),axis=1);r=rad(t)
        return np.where(np.isfinite(r),perp-np.nan_to_num(r),0.02)
    def cost(x):return float(np.mean(np.minimum(np.abs(resid(x)),0.01)))
    best=None
    for x0 in ([0,0,0,0],[0.03,0,0,0],[-0.03,0,0,0],[0,0.03,0,0],[0,-0.03,0,0]):
        x=np.array(x0,float);c=cost(x);step=np.array([0.02,0.02,0.2,0.2])
        while step[0]>0.0005:
            improved=False
            for i in range(4):
                for sg in (-1,1):
                    y=x.copy();y[i]+=sg*step[i];cy=cost(y)
                    if cy<c:x,c,improved=y,cy,True
            if not improved:step=step/2
        if best is None or c<best[0]:best=(c,x)
    o,a=model(best[1]);return float(np.median(np.abs(resid(best[1])))),o,a
