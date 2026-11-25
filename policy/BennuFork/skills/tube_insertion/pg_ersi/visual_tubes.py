"""RGB-only development tube candidates; no metric position or identity claim.

Specialized to light tube bodies with tan caps. Thresholds are explicit camera-
resolution-scaled development heuristics; occluded tubes may be missed.
"""
import cv2
import numpy as np


def tube_candidates(rgb,view='head',_opening=False):
    if view not in ('head','wrist'):raise ValueError('Unknown camera view')
    rgb=np.asarray(rgb,dtype=np.uint8);h,w=rgb.shape[:2]
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([0,0,170]),np.array([179,65,255]))
    if _opening:
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    scale=w/640.;area_scale=w*h/(640*480.)
    candidates=[]
    for i in range(1,count):
        bx,by,bw,bh,area=stats[i]
        if not 250*area_scale<=area<=(18000 if view=='wrist' else 2000)*area_scale:continue
        pts=np.column_stack(np.where(labels==i)[::-1]).astype(np.float32)
        center,sides,angle=cv2.minAreaRect(pts)
        length,width=max(sides),min(sides)
        if width<7*scale or not 25*scale<=length<=(300 if view=='wrist' else 110)*scale:continue
        if not (2.2 if view=='wrist' else 2.5)<=length/width<=5.5 or area/(length*width)<.72:continue
        if bx<=1 or by<=1 or bx+bw>=w-1 or by+bh>=h-1:continue
        theta=np.deg2rad(angle+(90 if sides[1]>sides[0] else 0))
        axis=np.array([np.cos(theta),np.sin(theta)])
        center=np.array(center);ends=[center-axis*length/2,center+axis*length/2]
        cap_scores=[]
        radius=max(3,int(width*.6))
        for end in ends:
            x,y=np.rint(end).astype(int)
            patch=hsv[max(0,y-radius):min(h,y+radius+1),max(0,x-radius):min(w,x+radius+1)]
            cap=((patch[:,:,0]>=8)&(patch[:,:,0]<=35)&(patch[:,:,1]>=45)&(patch[:,:,1]<=170)&(patch[:,:,2]>=195))
            cap_scores.append(float(cap.mean()) if cap.size else 0.)
        best=int(np.argmax(cap_scores));margin=abs(cap_scores[0]-cap_scores[1])
        if cap_scores[best]<.12 or margin<.1:continue
        tip=ends[1-best];cap=ends[best]
        x,y=np.rint(cap).astype(int);radius=max(3,int(width*.85))
        x0=max(0,x-radius);y0=max(0,y-radius)
        patch=hsv[y0:min(h,y+radius+1),x0:min(w,x+radius+1)]
        cap_mask=((patch[:,:,0]>=8)&(patch[:,:,0]<=35)&(patch[:,:,1]>=45)&(patch[:,:,1]<=170)&(patch[:,:,2]>=195))
        ys,xs=np.where(cap_mask)
        cap_center=np.array([xs.mean()+x0,ys.mean()+y0])
        directed=cap_center-pts.mean(axis=0);directed/=np.linalg.norm(directed)
        projected=pts@directed
        tip=pts[projected<=np.quantile(projected,.025)].mean(axis=0)
        candidates.append(dict(box_xyxy=[int(bx),int(by),int(bx+bw),int(by+bh)],
            tip_pixel=tip.tolist(),cap_body_junction_pixel=cap.tolist(),
            cap_center_pixel=cap_center.tolist(),
            axis_tip_to_cap_pixel=((cap-tip)/np.linalg.norm(cap-tip)).tolist(),
            body_length_pixels=float(length),body_width_pixels=float(width),
            cap_color_support=cap_scores[best],cap_direction_margin=margin,
            source='current_RGB_color_shape_candidate',verified_identity=False))
    if not candidates and view=='wrist' and not _opening:
        candidates=tube_candidates(rgb,view,_opening=True)
        for c in candidates:c['source']='current_RGB_color_shape_candidate_after_opening'
        return candidates
    candidates.sort(key=lambda c:c['tip_pixel'][0])
    for i,c in enumerate(candidates):c['candidate_id']=f'T{i}'
    return candidates


def orphan_cap_candidates(rgb,candidates,min_separation_px=30):
    """Tan cap blobs in the head view that belong to no accepted tube candidate.

    A tube whose white body is clipped by a gripper fails the body shape
    gates, but its cap is still a compact warm blob. Returns cap centres and,
    when a white component touches the blob, the pixel direction from the
    cap toward that body. Viewing hints only; no metric pose or identity.
    """
    rgb=np.asarray(rgb,dtype=np.uint8);h,w=rgb.shape[:2];area_scale=w*h/(640*480.)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    cap=((hsv[:,:,0]>=8)&(hsv[:,:,0]<=35)&(hsv[:,:,1]>=45)&(hsv[:,:,1]<=170)&(hsv[:,:,2]>=195)).astype(np.uint8)
    count,labels,stats,centers=cv2.connectedComponentsWithStats(cap)
    white=cv2.inRange(hsv,np.array([0,0,170]),np.array([179,65,255]))
    wcount,wlabels,wstats,wcenters=cv2.connectedComponentsWithStats(white)
    taken=[np.array(c['cap_center_pixel']) for c in candidates];out=[]
    for i in range(1,count):
        bx,by,bw,bh,area=stats[i]
        if not 40*area_scale<=area<=400*area_scale or max(bw,bh)>2.5*min(bw,bh):continue
        if any(np.linalg.norm(centers[i]-t)<min_separation_px for t in taken):continue
        blob=(labels==i).astype(np.uint8);ring=cv2.dilate(blob,np.ones((9,9),np.uint8))>0
        touching=[j for j in np.unique(wlabels[ring]) if j and 60*area_scale<=wstats[j,4]<=3000*area_scale]
        direction=None
        if len(touching)==1:
            d=wcenters[touching[0]]-centers[i];n=np.linalg.norm(d)
            if n>4:direction=(d/n).tolist()
        out.append(dict(cap_center_pixel=centers[i].tolist(),area=int(area),body_direction_pixel=direction,
            source='current_RGB_orphan_cap_blob',verified_identity=False))
    return out


def annotate(rgb,candidates,grasp_fraction=None):
    out=np.asarray(rgb).copy()
    for c in candidates:
        tip=np.rint(c['tip_pixel']).astype(int);cap=np.rint(c['cap_body_junction_pixel']).astype(int)
        x0,y0,x1,y1=c['box_xyxy']
        cv2.rectangle(out,(x0,y0),(x1,y1),(0,255,180),1)
        cv2.arrowedLine(out,tuple(tip),tuple(cap),(0,255,180),2,tipLength=.2)
        cv2.putText(out,c['candidate_id'],(x0,max(12,y0-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,180),1)
        if grasp_fraction is not None:
            p=np.rint(tip+(cap-tip)*grasp_fraction).astype(int)
            cv2.drawMarker(out,tuple(p),(255,100,220),cv2.MARKER_CROSS,12,2)
    return out
