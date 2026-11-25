"""Current RGB rack pose from public 5x2 hole grid; no scene state."""
import cv2
import numpy as np
from .camera_geometry import nominal_cameras,project
from .controller import ActionError


def locate_rack(obs,prior=None):
    image=obs['vision']['cam_head']['color']
    if image.shape[:2]!=(480,640):raise ActionError('Rack localization needs original640x480 RGB')
    hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([85,70,80]),np.array([115,255,255]))
    contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    centers=[]
    for c in contours:
        if len(c)<5 or not 70<cv2.contourArea(c)<200:continue
        center,axes,_=cv2.fitEllipse(c)
        if min(axes)<7 or max(axes)>22:continue
        centers.append(center)
    model=np.array([[x,y,0.] for y in (-.018,.018) for x in (-.072,-.036,0.,.036,.072)])
    cam=nominal_cameras(obs['state'])['cam_head']
    if prior is None:
        if len(centers)!=10:raise ActionError(f'Need10 visible unoccupied large rack holes, found{len(centers)}')
        points=np.array(centers);_,_,v=np.linalg.svd(points-points.mean(axis=0))
        right=v[0] if v[0,0]>0 else -v[0];down=np.array([-right[1],right[0]])
        order=np.argsort(points@down);far=points[order[:5]];near=points[order[5:]]
        image_points=np.r_[near[np.argsort(near@right)],far[np.argsort(far@right)]]
        indices=np.arange(10)
    else:
        if not centers:raise ActionError('No currently visible rack holes')
        predicted,_=project(cam,prior['holes'])
        distances=np.linalg.norm(predicted[:,None,:]-np.array(centers)[None,:,:],axis=2)
        pairs=[(i,j) for i in range(10) for j in range(len(centers))
               if distances[i,j]<3 and sum(distances[i]<3)==1 and sum(distances[:,j]<3)==1]
        indices=np.array([i for i,j in pairs],dtype=int)
        five_hole=len(indices)==5 and prior.get('support_height') is not None
        if (len(indices)<6 and not five_hole) or len(set(indices//5))!=2 or len(set(indices%5))<3:
            raise ActionError('Need6 uniquely matched current holes across both rows and3 columns')
        image_points=np.array([centers[j] for i,j in pairs])
    ok,rv,tv=cv2.solvePnP(model[indices],image_points,cam['K'],None,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:raise ActionError('Rack PnP failed')
    rot,_=cv2.Rodrigues(rv);world=cam['camera_to_world']
    r=world[:3,:3]@rot;t=world[:3,:3]@tv.ravel()+world[:3,3]
    yaw=float(np.arctan2(r[1,0],r[0,0]))
    def geometry(params):
        c,s=np.cos(params[0]),np.sin(params[0])
        rr=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        return model@rr.T+params[1:],rr
    def residuals(params):
        points,_=geometry(params);pixels,_=project(cam,points)
        return (pixels[indices]-image_points).ravel()
    params=np.r_[yaw,t]
    dated_height=prior.get('support_height') if prior is not None else None
    if dated_height is not None:params[3]=dated_height
    dimensions=3 if dated_height is not None else 4
    for _ in range(20):
        error=residuals(params)
        jac=np.column_stack([(residuals(params+np.eye(4)[j]*1e-6)-error)/1e-6 for j in range(dimensions)])
        weights=(1+(error/.3)**2)**(-.25)
        delta=np.linalg.lstsq(jac*weights[:,None],-error*weights,rcond=None)[0]
        params[:dimensions]+=delta
        if np.linalg.norm(delta)<1e-9:break
    if not np.isfinite(params).all():raise ActionError('Horizontal rack fit failed')
    holes,r=geometry(params);t=params[1:];uv,depth=project(cam,holes)
    residual=np.linalg.norm(uv[indices]-image_points,axis=1)
    if max(residual)>(.75 if len(indices)==5 else 1.5) or min(depth)<=0 or r[2,2]<np.cos(np.deg2rad(8)):
        raise ActionError('Rack geometry/reprojection inconsistent with horizontal grid')
    return dict(source='current_RGB_public_horizontal_hole_grid',holes=holes.tolist(),pixels=image_points.tolist(),
        support_height=float(params[3]),height_source='dated_RGB_full_grid' if dated_height is not None else 'current_RGB_full_grid',
        visible_hole_indices=indices.tolist(),
        max_reprojection_px=float(max(residual)),rotation=r.tolist(),center=t.tolist(),
        note='Planar nominal-camera development estimate; not certified millimeter accuracy')
