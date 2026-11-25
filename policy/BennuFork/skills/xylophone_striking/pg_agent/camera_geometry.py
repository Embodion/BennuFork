"""Pinhole geometry from static public sensor design + observed robot pose.

Never queries simulator cameras or object state. Nominal models require RGB
consistency checks before their triangulations can support control.
"""
import numpy as np
from .rigid import rotation


def euler_matrix(angles,intrinsic=False):
    x,y,z=np.asarray(angles,float);cx,cy,cz=np.cos([x,y,z]);sx,sy,sz=np.sin([x,y,z])
    rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return rx@ry@rz if intrinsic else rz@ry@rx


def transform(position,rot):
    t=np.eye(4);t[:3,:3]=rot;t[:3,3]=position
    return t


def pose_transform(pose):
    return transform(pose[:3],rotation(pose[3:]))


def nominal_cameras(state,square_pixels=True):
    """Public arx_x5 camera/URDF constants. OpenCV camera convention +Z forward.

    This is a hypothesis, not retrieved runtime extrinsic metadata. Source and
    its numerical validation are recorded by prepare_metric_grasp.
    """
    head=transform([0,-.41,1.308],euler_matrix(np.deg2rad([30,0,0]),True))
    mount=transform([.057,0,0],euler_matrix([0,0,-3.1416]))
    mount=mount@transform([-.0275,0,.05],euler_matrix([0,.3491,np.pi]))
    mount=mount@transform([0,0,.001],euler_matrix(np.deg2rad([0,-80,-90]),True))
    usd_to_cv=np.diag([1.,-1.,-1.,1.])
    result={}
    for name,world,focal,ha,va in [
        ('cam_head',head,10.,22.212,14.266),
        ('cam_left_wrist',pose_transform(state['left_ee_pose'])@mount,13.,20.955,15.71625),
        ('cam_right_wrist',pose_transform(state['right_ee_pose'])@mount,13.,20.955,15.71625)]:
        fx=640*focal/ha;fy=fx if square_pixels else 480*focal/va
        result[name]=dict(K=np.array([[fx,0,320],[0,fy,240],[0,0,1]]),camera_to_world=world@usd_to_cv)
    return result


def projection(camera):
    return camera['K']@np.linalg.inv(camera['camera_to_world'])[:3]


def project(camera,points):
    pts=np.atleast_2d(points);h=np.c_[pts,np.ones(len(pts))]
    uvz=(projection(camera)@h.T).T
    return uvz[:,:2]/uvz[:,2,None],uvz[:,2]


def fundamental(a,b):
    relative=np.linalg.inv(b['camera_to_world'])@a['camera_to_world']
    x,y,z=relative[:3,3];skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.linalg.inv(b['K']).T@skew@relative[:3,:3]@np.linalg.inv(a['K'])


def epipolar_error(a,b,uv_a,uv_b):
    x=np.c_[np.atleast_2d(uv_a),np.ones(len(np.atleast_2d(uv_a)))]
    y=np.c_[np.atleast_2d(uv_b),np.ones(len(np.atleast_2d(uv_b)))]
    f=fundamental(a,b);fx=x@f.T;fty=y@f
    denom=np.sqrt(np.sum(fx[:,:2]**2,axis=1)+np.sum(fty[:,:2]**2,axis=1))
    return np.abs(np.sum(y*fx,axis=1))/np.maximum(denom,1e-12)


def triangulate(a,b,uv_a,uv_b,max_reprojection=2.,min_angle_degrees=3.):
    import cv2
    p=np.asarray(uv_a,float).reshape(2);q=np.asarray(uv_b,float).reshape(2)
    if not np.isfinite(np.r_[p,q]).all():raise ValueError('Nonfinite image coordinates')
    rays=[]
    for cam,uv in ((a,p),(b,q)):
        ray=cam['camera_to_world'][:3,:3]@np.linalg.solve(cam['K'],np.r_[uv,1.])
        rays.append(ray/np.linalg.norm(ray))
    angle=float(np.rad2deg(np.arccos(np.clip(np.dot(*rays),-1,1))))
    if min(angle,180-angle)<min_angle_degrees:raise ValueError('Insufficient triangulation angle')
    pp,qq=cv2.correctMatches(fundamental(a,b),p.reshape(1,1,2),q.reshape(1,1,2))
    pp,qq=pp.ravel(),qq.ravel()
    if not np.isfinite(np.r_[pp,qq]).all():raise ValueError('Nonfinite optimal correspondence')
    h=cv2.triangulatePoints(projection(a),projection(b),pp[:,None],qq[:,None])[:,0]
    if abs(h[3])<1e-10:raise ValueError('Point at infinity')
    xyz=h[:3]/h[3];errors=[]
    for camera,uv in ((a,p),(b,q)):
        projected,depth=project(camera,xyz)
        if depth[0]<=0:raise ValueError('Point behind camera')
        errors.append(float(np.linalg.norm(projected[0]-uv)))
    if max(errors)>max_reprojection:raise ValueError('Cross-view reprojection inconsistent')
    return dict(position=xyz.tolist(),reprojection_pixels=errors,ray_angle_degrees=angle,
                triangulation_method='optimal_original_pixel_reprojection')
