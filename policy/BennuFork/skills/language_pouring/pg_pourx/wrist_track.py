"""Observation-only refinement of the bottle-in-wrist relation from the pouring arm's WRIST camera.

The wrist camera is rigidly attached to the gripper and looks along the fingers, so the held bottle's silhouette in it is a
direct measurement of bottle-in-wrist: sag in the pad plane rotates the silhouette, slip translates it. pourx copy: only the
oriented-chamfer fit over the two in-hand rotations (fit_rotations) is kept. Never reads simulator state.
"""
import math
import numpy as np,cv2
from pg_agent.camera_geometry import nominal_cameras,project
from . import geometry as G
from pg_agent.rigid import rotation
from pg_agent.controller import quat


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

def contour_points(sil):
    cs,_=cv2.findContours(sil.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not cs:return None
    pts=np.concatenate([c.reshape(-1,2) for c in cs]);keep=(pts[:,0]>2)&(pts[:,0]<637)&(pts[:,1]>2)&(pts[:,1]<477)
    return pts[keep] if keep.sum()>50 else None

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
