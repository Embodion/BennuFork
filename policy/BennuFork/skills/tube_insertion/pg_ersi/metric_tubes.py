"""Development RGB stereo tube estimates and wrist support checks."""
import itertools
import cv2
import numpy as np
from .camera_geometry import nominal_cameras,epipolar_error,triangulate,project
from .visual_tubes import tube_candidates


def pixel_sensitivity(a,b,p,q,pixels=1.5):
    """Maximum tip displacement under a bounded pixel perturbation grid.

    A local sensitivity measure, NOT a statistical confidence interval and NOT
    a bound on calibration/model/silhouette bias.
    """
    center=np.array(triangulate(a,b,p,q,3.)['position']);distances=[]
    for signs in itertools.product((-1.,1.),repeat=4):
        delta=np.array(signs)*pixels
        try:
            point=triangulate(a,b,np.array(p)+delta[:2],np.array(q)+delta[2:],10.)
        except ValueError:return float('inf')
        distances.append(float(np.linalg.norm(np.array(point['position'])-center)))
    return max(distances)


CAP_FROM_TIP=.105
CAP_RISE=.012
CAP_FALLBACK_WRIST_TOLERANCE_PX=60.


def head_cap_axis(camera,tip,cap_pixel):
    """Horizontal tube bearing from the head camera cap ray at cap height."""
    ray=camera['camera_to_world'][:3,:3]@np.linalg.solve(camera['K'],np.r_[cap_pixel,1.])
    origin=camera['camera_to_world'][:3,3]
    if abs(ray[2])<.1:raise ValueError('Degenerate head cap ray')
    z=tip[2]+CAP_RISE;hit=origin+ray*((z-origin[2])/ray[2])
    delta=hit-tip;delta[2]=0;length=float(np.linalg.norm(delta))
    if length<1e-6:raise ValueError('Cap ray coincides with tip')
    return delta/length,length


def locate_tubes(obs):
    a_name='cam_head';b_name='cam_left_wrist'
    if any(c not in obs.get('vision',{}) for c in (a_name,b_name)):
        return dict(status='unavailable',reason='Head and left wrist RGB required',candidates=[])
    if any(obs['vision'][c]['color'].shape[:2]!=(480,640) for c in (a_name,b_name)):
        return dict(status='unavailable',reason='Nominal calibration requires640x480',candidates=[])
    cams=nominal_cameras(obs['state']);a,b=cams[a_name],cams[b_name]
    heads=tube_candidates(obs['vision'][a_name]['color'])
    wrists=tube_candidates(obs['vision'][b_name]['color'],'wrist')
    proposals=[]
    for hi,h in enumerate(heads):
        for wi,w in enumerate(wrists):
            epi=[float(epipolar_error(a,b,h[k],w[k])[0]) for k in ('tip_pixel','cap_center_pixel')]
            if epi[0]>2.:continue
            try:tip=triangulate(a,b,h['tip_pixel'],w['tip_pixel'],2.5)
            except ValueError:continue
            cap=None;axis_source='stereo_cap_centroid'
            if epi[1]<=2.:
                try:cap=triangulate(a,b,h['cap_center_pixel'],w['cap_center_pixel'],2.5)
                except ValueError:cap=None
            if cap is not None:
                delta=np.array(cap['position'])-tip['position'];length=float(np.linalg.norm(delta))
                if not .07<=length<=.17 or abs(delta[2])/length>.25:continue
                axis=delta.copy();axis[2]=0;axis/=np.linalg.norm(axis)
            else:
                try:
                    wrist_axis,length=head_cap_axis(b,np.array(tip['position']),w['cap_center_pixel'])
                    head_axis,head_length=head_cap_axis(a,np.array(tip['position']),h['cap_center_pixel'])
                except ValueError:continue
                if not .07<=length<=.17 or not .07<=head_length<=.17:continue
                if float(np.degrees(np.arccos(np.clip(wrist_axis@head_axis,-1,1))))>10.:continue
                axis=wrist_axis+head_axis;axis/=np.linalg.norm(axis)
                predicted=np.array(tip['position'])+CAP_FROM_TIP*axis+[0,0,CAP_RISE]
                uv_w,depth_w=project(b,predicted);uv_h,depth_h=project(a,predicted)
                if min(depth_w[0],depth_h[0])<=0:continue
                wrist_err=float(np.linalg.norm(uv_w[0]-w['cap_center_pixel']));head_err=float(np.linalg.norm(uv_h[0]-h['cap_center_pixel']))
                if wrist_err>CAP_FALLBACK_WRIST_TOLERANCE_PX or head_err>8.:continue
                cap=dict(position=predicted.tolist(),reprojection_pixels=[head_err,wrist_err])
                axis_source='mean_cap_ray_at_tip_height'
            sensitivity=pixel_sensitivity(a,b,h['tip_pixel'],w['tip_pixel'])
            if sensitivity>.02:continue
            proposals.append(dict(head_index=hi,wrist_index=wi,position=tip['position'],
                axis_world=axis.tolist(),cap_surface_position=cap['position'],axis_source=axis_source,
                tube_boxes={a_name:(np.array(h['box_xyxy'])/[640,480,640,480]).tolist(),
                            b_name:(np.array(w['box_xyxy'])/[640,480,640,480]).tolist()},
                tip_pixels={a_name:h['tip_pixel'],b_name:w['tip_pixel']},
                cap_pixels={a_name:h['cap_center_pixel'],b_name:w['cap_center_pixel']},
                tip_reprojection_pixels=tip['reprojection_pixels'],
                cap_reprojection_pixels=cap['reprojection_pixels'],
                epipolar_pixels=epi,tip_pixel_sensitivity_m=sensitivity,
                precision_ready=sensitivity<=.008,
                ray_angle_degrees=tip['ray_angle_degrees'],
                source='current_RGB_stereo_public_nominal_camera_and_proprioception',
                verified_identity=False,systematic_error_bounded=False))
    accepted=[p for p in proposals if sum(q['head_index']==p['head_index'] for q in proposals)==1
              and sum(q['wrist_index']==p['wrist_index'] for q in proposals)==1]
    for i,p in enumerate(accepted):p['candidate_id']=f'S{i}'
    return dict(status='candidates' if accepted else 'unavailable',candidates=accepted,
                head_candidates=len(heads),wrist_candidates=len(wrists),
                reason='Development stereo consistency, not certified identity' if accepted else 'No unambiguous full tube in both views; keep open/reacquire view')


def projected_cap_shape(image,cap_pixel,body_pixels,observation_id=None,use_sam=False):
    """Near-grasp silhouette plus connected body at current projected landmarks.

    This supplements a striped cap's unreliable center color. It supplies no
    metric pose or timestamp; the caller still requires current head evidence,
    precise recent stereo, and the reached grasp pose before closure.
    """
    from .cap_retention import cap_component,cap_from_mask
    from .controller import ActionError
    segmentation=None
    cap=None;failure=None
    for method in (() if use_sam else ('warm_silhouette','uniform','dark_warm')):
        try:cap=cap_component(image,method=method,expected=tuple(map(float,cap_pixel)));break
        except ActionError as exc:failure=exc
    if cap is None and not use_sam:
        for method in ('warm_silhouette','uniform','dark_warm'):
            try:cap=cap_component(image,method=method,expected=tuple(map(float,cap_pixel)),max_residual=.15);break
            except ActionError as exc:failure=exc
    if cap is None:
        exc=failure or ActionError('Use independent current-image segmentation')
        if observation_id is None:return dict(supported=False,reason=str(exc))
        from .sam2_cap import infer,metadata
        try:segmentation=infer(image,observation_id);cap=cap_from_mask(segmentation['mask'])
        except ActionError as exc:return dict(supported=False,reason=str(exc))
    theta=np.deg2rad(cap['ellipse_angle'])
    rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    local=(np.array(cap_pixel)-cap['center'])@rot
    radius=float(np.linalg.norm(local/(np.array(cap['ellipse_axes'])/2)))
    direction=np.mean(body_pixels,axis=0)-cap_pixel
    direction/=max(np.linalg.norm(direction),1e-8)
    lateral=float(abs(np.dot(np.array(cap['center'])-cap_pixel,[-direction[1],direction[0]])))
    if lateral>15:return dict(supported=False,reason='Cap displaced across projected tube axis',lateral_residual_px=lateral,
        cap_center_px=list(map(float,cap['center'])),cap_feature=cap.get('feature'))
    hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    warm=cv2.inRange(hsv,np.array([8,45,170]),np.array([35,255,255]))
    cx,cy=np.rint(cap['center']).astype(int)
    if 3<=cx<637 and 3<=cy<477:
        seed=np.median(image[cy-3:cy+4,cx-3:cx+4].reshape(-1,3),axis=0)
        own=(np.linalg.norm(image.astype(float)-seed,axis=2)<30).astype('uint8')*255
        if hsv[cy,cx,0]<=40 and hsv[cy,cx,1]>=45:warm=cv2.bitwise_or(warm,own)
    warm=cv2.morphologyEx(warm,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    if segmentation is not None:warm=segmentation['mask']
    _,caps,cstats,_=cv2.connectedComponentsWithStats(warm)
    x,y=np.rint(cap['center']).astype(int);cid=int(caps[y,x])
    if cid==0 or not 6000<cstats[cid,4]<65000:
        return dict(supported=False,reason='Cap has no bounded connected silhouette')
    px,py=np.rint(cap_pixel).astype(int)
    contour=cv2.findContours((caps==cid).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    hull=cv2.convexHull(max(contour,key=cv2.contourArea))
    if cv2.pointPolygonTest(hull,(float(px),float(py)),False)<0:
        return dict(supported=False,reason='Projected cap outside connected silhouette')
    white=cv2.inRange(hsv,np.array([0,0,150]),np.array([179,65,255]))
    _,bodies,stats,_=cv2.connectedComponentsWithStats(white)
    ids=[]
    for x,y in np.rint(body_pixels).astype(int):
        if 2<=x<638 and 2<=y<478:
            values,counts=np.unique(bodies[y-2:y+3,x-2:x+3],return_counts=True)
            ids.append(int(values[np.argmax(counts)]))
    matches=[i for i in set(ids) if i and ids.count(i)>=2 and 1000<stats[i,4]<45000]
    if len(matches)!=1:return dict(supported=False,reason='Projected body is missing or ambiguous')
    bid=matches[0];body=(bodies==bid).astype(np.uint8)
    contact=(cv2.dilate((caps==cid).astype(np.uint8),np.ones((7,7),np.uint8))>0)&(body>0)
    diameter=max(cap['ellipse_axes'])
    yy_grid,xx_grid=np.indices(contact.shape)
    dx=xx_grid-cap['center'][0];dy=yy_grid-cap['center'][1]
    along=dx*direction[0]+dy*direction[1]
    cross=-dx*direction[1]+dy*direction[0]
    nearest=float(np.min((np.array(body_pixels)-cap['center'])@direction))
    contact &= (abs(cross)<.25*diameter)&(along>0)&(along<nearest)
    yy,xx=np.where(contact)
    joined=len(xx)>=30 and abs(float(xx.mean())-cap['center'][0])<.25*diameter and float(yy.mean())>cap['center'][1]
    bx,by,bw,bh,area=stats[bid]
    sections=[]
    for x,y in np.rint(body_pixels).astype(int):
        if not (0<=x<640 and 0<=y<480) or bodies[y,x]!=bid:continue
        left=right=int(x)
        while left>0 and bodies[y,left-1]==bid:left-=1
        while right<639 and bodies[y,right+1]==bid:right+=1
        sections.append(dict(width=right-left+1,center=(left+right)/2,residual=abs((left+right)/2-x)))
    aligned=sum(.25*diameter<s['width']<.85*diameter and s['residual']<=15 for s in sections)>=2
    return dict(supported=bool(joined and aligned),cap=cap,projected_cap_radius=radius,
        contact_pixels=len(xx),body_box=[int(bx),int(by),int(bw),int(bh)],body_sections=sections,
        segmentation=metadata(segmentation) if segmentation is not None else None,
        source='current_wrist_cap_contour_and_connected_projected_body',new_metric_pose=False)


def wrist_support(obs,position,axis,cap_surface_position,grasp_distance=.09,observation_id=None):
    """Check current RGB near projected grasp body and cap; no stale image reuse."""
    image=obs['vision']['cam_left_wrist']['color'];cam=nominal_cameras(obs['state'])['cam_left_wrist']
    point=np.array(position)+np.array(axis)*grasp_distance
    body_points=[np.array(position)+np.array(axis)*d for d in (.045,.06,.075)]
    uv,depth=project(cam,[point,cap_surface_position,*body_points]);h,w=image.shape[:2]
    result=dict(status='unknown',grasp_pixel=uv[0].tolist(),cap_pixel=uv[1].tolist(),
                reason='Projected landmarks outside wrist view or behind camera')
    visible=(depth>0)&(uv[:,0]>=10)&(uv[:,0]<w-10)&(uv[:,1]>=10)&(uv[:,1]<h-10)
    if not visible[0] or not visible[1] or sum(visible[2:])<2:return result
    hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV);scores=[]
    for index,p in enumerate(uv):
        if not visible[index]:scores.append(0.);continue
        x,y=np.rint(p).astype(int);patch=hsv[y-7:y+8,x-7:x+8]
        mask=(patch[:,:,1]<=65)&(patch[:,:,2]>=150) if index!=1 else ((patch[:,:,0]>=8)&(patch[:,:,0]<=35)&(patch[:,:,1]>=45)&(patch[:,:,2]>=140))
        scores.append(float(mask.mean()))
    body_ok=sum(s>=.7 for s in scores[2:])>=2
    near_grasp=uv[1,1]>200 and np.linalg.norm(uv[2]-uv[4])>60
    shape=projected_cap_shape(image,uv[1],uv[2:],observation_id) if body_ok and (near_grasp or scores[1]<.35) else None
    if shape is not None and not shape['supported'] and observation_id is not None:
        previous=shape
        shape=projected_cap_shape(image,uv[1],uv[2:],observation_id,use_sam=True)
        shape['color_shape_failure']=previous
    supported=body_ok and ((shape is not None and shape['supported']) if near_grasp else scores[1]>=.35)
    result.update(status='supported' if supported else 'unknown',grasp_pixel_body_fraction=scores[0],
                  body_fractions=scores[2:],body_pixels=uv[2:].tolist(),cap_fraction=scores[1],cap_shape=shape,
                  reason='Current body/cap color at projected landmarks; heuristic support, not grasp success' if supported else 'Current wrist RGB does not support projected body/cap')
    return result
