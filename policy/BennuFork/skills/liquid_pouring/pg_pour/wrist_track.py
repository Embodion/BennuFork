"""Observation-only refinement of the bottle-in-wrist relation from the pouring arm's WRIST camera.

The wrist camera is rigidly attached to the gripper and looks along the fingers, so the held bottle's silhouette in it is a
direct measurement of bottle-in-wrist: sag in the pad plane rotates the silhouette, slip translates it. We segment the
bottle (SAM2, point prompt on the predicted body centre, box from the predicted silhouette), then locally search the
relation (3 small rotations, 2 translations across the bottle axis) maximising silhouette IoU. Never reads simulator state.
"""
import math
import numpy as np,cv2
from .camera_geometry import nominal_cameras,project
from . import geometry as G
from .rigid import rotation
from .controller import quat
from . import segment


def _rings(cam,p,R,z0,z1,r,n=28):
    pts=[]
    for z in (z0,z1):
        for a in np.linspace(0,2*np.pi,n,endpoint=False):pts.append(p+R@np.array([r*math.cos(a),r*math.sin(a),z]))
    uv,dep=project(cam,np.array(pts));return uv if (dep>0.01).all() else None

def silhouette(cam,bottle_pos,bottle_q,shape,bshape):
    full=np.zeros(shape[:2],np.uint8);R=rotation(bottle_q);p=np.asarray(bottle_pos)
    for z0,z1,r in bshape['segments']:
        uv=_rings(cam,p,R,z0,z1,r)
        if uv is None:return None
        hull=cv2.convexHull(uv.astype(np.float32)).astype(np.int32);cv2.fillConvexPoly(full,hull,1)
    return full.astype(bool)

def _iou(a,b):
    inter=np.logical_and(a,b).sum();union=np.logical_or(a,b).sum();return float(inter/union) if union else 0.

def bottle_from_relation(ee,rel):
    rw=rotation(ee[3:]);p=ee[:3]+rw@rel[:3];q=quat(G.quaternion(rw@rotation(rel[3:])));return p,q

def perturb(rel,d,grasp_local_z=0.1):
    """rel perturbed by d=(rx,ry,rz [rad] about the wrist axes, ty,tz [m] in the wrist frame)."""
    rx,ry,rz,ty,tz=d;Rd=rotation(G.axis_angle_quaternion([1,0,0],rx))@rotation(G.axis_angle_quaternion([0,1,0],ry))@rotation(G.axis_angle_quaternion([0,0,1],rz))
    R=rotation(rel[3:]);axis=R[:,2];zc=float(np.dot(np.array([0.145,0.,0.])-rel[:3],axis))
    zc=zc if 0.<zc<0.2 else grasp_local_z
    contact=rel[:3]+axis*zc;out=rel.copy()
    out[:3]=contact+Rd@(rel[:3]-contact)+np.array([0.,ty,tz]);out[3:]=quat(G.quaternion(Rd@rotation(rel[3:])));return out

def observe(obs,arm,rel,bshape,mask=None):
    rgb=obs['vision']['cam_'+arm+'_wrist']['color'];cam=nominal_cameras(obs['state'])['cam_'+arm+'_wrist'];ee=np.asarray(obs['state'][arm+'_ee_pose'],float)
    p0,q0=bottle_from_relation(ee,rel);pred=silhouette(cam,p0,q0,rgb.shape,bshape)
    if pred is None or pred.sum()<2000:return None
    ys,xs=np.where(pred);box=[max(0,xs.min()-40),max(0,ys.min()-40),min(639,xs.max()+40),min(479,ys.max()+40)]
    body=p0+rotation(q0)@np.array([0,0,0.03]);ub=project(cam,body[None])[0][0]
    if mask is None:mask,score=segment.prompt_mask(rgb,box=box,points=[ub.tolist()],labels=[1])
    else:score=1.
    if mask.sum()<2000:return dict(ok=False,reason='mask too small',score=float(score))
    base=_iou(pred,mask)
    def score_of(d):
        p,q=bottle_from_relation(ee,perturb(rel,d));s=silhouette(cam,p,q,rgb.shape,bshape);return _iou(s,mask) if s is not None else -1.
    best=np.zeros(5);best_s=base
    for step in ((0.06,0.06,0.06,0.012,0.012),(0.02,0.02,0.02,0.004,0.004),(0.007,0.007,0.007,0.0015,0.0015)):
        improved=True
        while improved:
            improved=False
            for i in range(5):
                for sgn in (-1,1):
                    d=best.copy();d[i]+=sgn*step[i];s=score_of(d)
                    if s>best_s+1e-4:best,best_s,improved=d,s,True
    new=perturb(rel,best);p1,q1=bottle_from_relation(ee,new)
    mouth0=p0+rotation(q0)@G.mouth_local(bshape);mouth1=p1+rotation(q1)@G.mouth_local(bshape)
    return dict(ok=True,iou_before=base,iou_after=best_s,delta=best.tolist(),relation=new.tolist(),mouth_shift=(mouth1-mouth0).tolist(),
                tilt_before=G.tilt_angle_degrees(q0),tilt_after=G.tilt_angle_degrees(q1),score=float(score),mask_area=int(mask.sum()),box=box)

def edge_map(rgb,static_mask=None,lo=60,hi=160):
    gray=cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2GRAY);edges=cv2.Canny(gray,lo,hi)>0
    if static_mask is not None:edges&=~cv2.dilate(static_mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
    return edges

def contour_points(sil):
    cs,_=cv2.findContours(sil.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not cs:return None
    pts=np.concatenate([c.reshape(-1,2) for c in cs]);keep=(pts[:,0]>2)&(pts[:,0]<637)&(pts[:,1]>2)&(pts[:,1]<477)
    return pts[keep] if keep.sum()>50 else None

def observe_edges(obs,arm,rel,bshape,static_mask=None,band=45):
    rgb=obs['vision']['cam_'+arm+'_wrist']['color'];cam=nominal_cameras(obs['state'])['cam_'+arm+'_wrist'];ee=np.asarray(obs['state'][arm+'_ee_pose'],float)
    p0,q0=bottle_from_relation(ee,rel);pred=silhouette(cam,p0,q0,rgb.shape,bshape)
    if pred is None or pred.sum()<2000:return None
    edges=edge_map(rgb,static_mask)
    near=cv2.dilate(pred.astype(np.uint8),np.ones((2*band+1,2*band+1),np.uint8)).astype(bool);edges&=near
    if edges.sum()<200:return dict(ok=False,reason='no edges')
    dist=cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2,3)
    def cost(d):
        p,q=bottle_from_relation(ee,perturb(rel,d));s=silhouette(cam,p,q,rgb.shape,bshape)
        if s is None:return 1e9
        c=contour_points(s)
        if c is None:return 1e9
        return float(np.minimum(dist[c[:,1],c[:,0]],band).mean())
    best=np.zeros(5);best_c=cost(best);base=best_c
    for step in ((0.06,0.06,0.06,0.012,0.012),(0.02,0.02,0.02,0.004,0.004),(0.007,0.007,0.007,0.0015,0.0015)):
        improved=True
        while improved:
            improved=False
            for i in range(5):
                for sgn in (-1,1):
                    d=best.copy();d[i]+=sgn*step[i];c=cost(d)
                    if c<best_c-1e-3:best,best_c,improved=d,c,True
    new=perturb(rel,best);p1,q1=bottle_from_relation(ee,new)
    mouth0=p0+rotation(q0)@G.mouth_local(bshape);mouth1=p1+rotation(q1)@G.mouth_local(bshape)
    return dict(ok=True,cost_before=base,cost_after=best_c,delta=best.tolist(),relation=new.tolist(),mouth_shift=(mouth1-mouth0).tolist(),
                tilt_before=G.tilt_angle_degrees(q0),tilt_after=G.tilt_angle_degrees(q1))

PRIOR={'left':(-4.5,2.9),'right':(11.5,-6.5)}

def oriented_edges(rgb,static_mask=None,lo=60,hi=160):
    gray=cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2GRAY);edges=cv2.Canny(gray,lo,hi)>0
    if static_mask is not None:edges&=~cv2.dilate(static_mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3);ang=np.arctan2(gy,gx)
    return edges,ang

def fit_rotations(obs,arm,rel,bshape,static_mask=None,band=40,grid=2.5,span=30.,lam=0.05,n_orient=8,com_rise_max=0.004):
    rgb=obs['vision']['cam_'+arm+'_wrist']['color'];cam=nominal_cameras(obs['state'])['cam_'+arm+'_wrist'];ee=np.asarray(obs['state'][arm+'_ee_pose'],float)
    p0,q0=bottle_from_relation(ee,rel);pred=silhouette(cam,p0,q0,rgb.shape,bshape)
    if pred is None or pred.sum()<2000:return None
    edges,ang=oriented_edges(rgb,static_mask)
    near=cv2.dilate(pred.astype(np.uint8),np.ones((2*band+1,2*band+1),np.uint8)).astype(bool);edges&=near
    if edges.sum()<200:return dict(ok=False,reason='no edges')
    bins=((ang%np.pi)/np.pi*n_orient).astype(int)%n_orient;dists=[]
    for b in range(n_orient):
        e=edges&((bins==b)|(bins==(b+1)%n_orient)|(bins==(b-1)%n_orient))
        dists.append(cv2.distanceTransform((~e).astype(np.uint8),cv2.DIST_L2,3) if e.any() else np.full(rgb.shape[:2],band,np.float32))
    def cost_of(rel_):
        p,q=bottle_from_relation(ee,rel_);s=silhouette(cam,p,q,rgb.shape,bshape)
        if s is None:return 1e9
        c=contour_points(s)
        if c is None:return 1e9
        su=s.astype(np.float32);gx=cv2.Sobel(su,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(su,cv2.CV_32F,0,1,ksize=3)
        a=np.arctan2(gy[c[:,1],c[:,0]],gx[c[:,1],c[:,0]]);b=((a%np.pi)/np.pi*n_orient).astype(int)%n_orient
        d=np.array([dists[bi][y,x] for bi,(x,y) in zip(b,c)]);return float(np.minimum(d,band).mean())
    com_local=np.array([0,0,float(bshape['com'])]);com0=p0+rotation(q0)@com_local;prior=PRIOR.get(arm,(0.,0.))
    best=None;best_c=1e9;base=cost_of(rel)
    for rx in np.arange(-span,span+1e-6,grid):
        for ry in np.arange(-span,span+1e-6,grid):
            rel_=perturb(rel,(math.radians(rx),math.radians(ry),0.,0.,0.));p,q=bottle_from_relation(ee,rel_)
            if (p+rotation(q)@com_local)[2]-com0[2]>com_rise_max:continue
            c=cost_of(rel_)+lam*(abs(rx-prior[0])+abs(ry-prior[1]))
            if c<best_c:best_c,best=c,(rx,ry)
    if best is None:return dict(ok=False,reason='no feasible rotation')
    new=perturb(rel,(math.radians(best[0]),math.radians(best[1]),0.,0.,0.));p1,q1=bottle_from_relation(ee,new)
    mouth0=p0+rotation(q0)@G.mouth_local(bshape);mouth1=p1+rotation(q1)@G.mouth_local(bshape)
    return dict(ok=True,rx=best[0],ry=best[1],cost_before=base,cost_after=cost_of(new),relation=new.tolist(),mouth_shift=(mouth1-mouth0).tolist(),
                tilt_before=G.tilt_angle_degrees(q0),tilt_after=G.tilt_angle_degrees(q1))

def _radius_at(z,bshape):
    r=np.full(z.shape,np.nan)
    for z0,z1,rr in bshape['segments']:r[(z>=z0)&(z<z1)]=rr
    return r

def depth_fit(obs,arm,rel,bshape,dilate=15,max_depth=0.35,n_max=3000,clamp=0.02,prefilter=0.,grid=None):
    from .obsd_perception import pixel_points,valid
    v=obs['vision'].get('cam_'+arm+'_wrist',{});depth=v.get('depth')
    if depth is None:return dict(ok=False,reason='no wrist depth')
    depth=np.asarray(depth,np.float32);cam=nominal_cameras(obs['state'])['cam_'+arm+'_wrist'];ee=np.asarray(obs['state'][arm+'_ee_pose'],float)
    p0,q0=bottle_from_relation(ee,rel);pred=silhouette(cam,p0,q0,depth.shape,bshape)
    if pred is None:return dict(ok=False,reason='no silhouette')
    m=cv2.dilate(pred.astype(np.uint8),np.ones((2*dilate+1,2*dilate+1),np.uint8)).astype(bool)&(depth<max_depth)
    ys,xs=np.nonzero(m);ok=valid(depth,ys,xs);ys,xs=ys[ok],xs[ok]
    if len(ys)<500:return dict(ok=False,reason='few points',n=int(len(ys)))
    if len(ys)>n_max:sel=np.random.default_rng(0).choice(len(ys),n_max,replace=False);ys,xs=ys[sel],xs[sel]
    pts=pixel_points(cam,depth,ys,xs)
    if prefilter>0:
        R0=rotation(q0);loc=(pts-p0)@R0;res0=np.abs(np.hypot(loc[:,0],loc[:,1])-_radius_at(loc[:,2],bshape))
        keep=np.isfinite(res0)&(res0<prefilter)
        if keep.sum()<300:return dict(ok=False,reason='few points near start',n=int(keep.sum()))
        pts=pts[keep]
    def moved(d):
        rx,ry,rz,s,ty,tz=d;out=perturb(rel,(math.radians(rx),math.radians(ry),math.radians(rz),ty,tz))
        out[:3]=out[:3]+rotation(out[3:])[:,2]*s;return out
    def cost(d):
        p,q=bottle_from_relation(ee,moved(d));R=rotation(q);loc=(pts-p)@R
        res=np.hypot(loc[:,0],loc[:,1])-_radius_at(loc[:,2],bshape);res[np.isnan(res)]=clamp
        return float(np.mean(np.minimum(np.abs(res),clamp)))
    d=np.zeros(6);cur=cost(d);base=cur
    if grid:
        span,step=grid
        for rx in np.arange(-span,span+1e-6,step):
            for ry in np.arange(-span,span+1e-6,step):
                dd=np.array([rx,ry,0.,0.,0.,0.]);c=cost(dd)
                if c<cur:d,cur=dd,c
    for st in ((4.,4.,4.,0.004,0.003,0.003),(1.5,1.5,1.5,0.0015,0.001,0.001),(0.5,0.5,0.5,0.0005,0.0003,0.0003)):
        improved=True
        while improved:
            improved=False
            for i in (0,1,3,4,5):
                for sgn in (-1,1):
                    dd=d.copy();dd[i]+=sgn*st[i]
                    if abs(dd[0])>60 or abs(dd[1])>60 or abs(dd[3])>0.04 or abs(dd[4])>0.02 or abs(dd[5])>0.02:continue
                    c=cost(dd)
                    if c<cur-1e-6:d,cur,improved=dd,c,True
    new=moved(d);p1,q1=bottle_from_relation(ee,new)
    return dict(ok=True,cost_before=round(base*1000,2),cost_after=round(cur*1000,2),n=int(len(pts)),delta=[round(float(x),4) for x in d],relation=new.tolist(),
                tilt_after=G.tilt_angle_degrees(q1))

def bottle_xy_wrist(obs,arm,est_xy,table_z,bshape,dilate=25,clamp=0.015):
    from .obsd_perception import pixel_points,valid
    v=obs['vision'].get('cam_'+arm+'_wrist',{});depth=v.get('depth')
    if depth is None:return None
    depth=np.asarray(depth,np.float32);cam=nominal_cameras(obs['state'])['cam_'+arm+'_wrist']
    sil=silhouette(cam,np.array([est_xy[0],est_xy[1],table_z]),np.array([1.,0,0,0]),depth.shape,bshape)
    if sil is None:return None
    m=cv2.dilate(sil.astype(np.uint8),np.ones((2*dilate+1,2*dilate+1),np.uint8)).astype(bool);ys,xs=np.nonzero(m);ok=valid(depth,ys,xs)
    P=pixel_points(cam,depth,ys[ok],xs[ok]);H=float(bshape['mouth'])
    P=P[(P[:,2]>table_z+0.02)&(P[:,2]<table_z+0.5*H)&(np.hypot(P[:,0]-est_xy[0],P[:,1]-est_xy[1])<0.08)]
    if len(P)<300:return dict(ok=False,n=int(len(P)))
    r=0.961*float(bshape['radius']);c=np.array(est_xy[:2],float)
    f=lambda c:float(np.mean(np.minimum(np.abs(np.hypot(P[:,0]-c[0],P[:,1]-c[1])-r),clamp)))
    cur=f(c)
    for st in (0.008,0.004,0.002,0.001,0.0005):
        imp=True
        while imp:
            imp=False
            for dx,dy in ((st,0),(-st,0),(0,st),(0,-st)):
                cc=c+[dx,dy];val=f(cc)
                if val<cur-1e-7:c,cur,imp=cc,val,True
    return dict(ok=True,xy=[float(c[0]),float(c[1])],cost=round(cur*1000,2),n=int(len(P)))

def depth_track_step(obs,arm,prev,clo,rgb_rel,bshape,prefilter=0.015,lost=4.5,tip=25.):
    cand=[]
    if prev is not None:
        o=depth_fit(obs,arm,prev,bshape,prefilter=prefilter)
        if o.get('ok') and o['cost_after']<=lost:o['src']='track';return o
        if o.get('ok'):cand.append(depth_fit(obs,arm,np.array(o['relation']),bshape))
    starts=[rgb_rel,clo]+[perturb(clo,(math.radians(a),math.radians(b),0.,0.,0.)) for a,b in ((tip,0),(-tip,0),(0,tip),(0,-tip))]
    for s0 in starts:
        if s0 is not None:cand.append(depth_fit(obs,arm,np.asarray(s0,float),bshape))
    cand=[c for c in cand if c.get('ok')]
    if not cand:return dict(ok=False,reason='no fit')
    best=min(cand,key=lambda c:c['cost_after']);best['src']='acquire';return best
