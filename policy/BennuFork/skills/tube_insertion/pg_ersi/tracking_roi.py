import cv2
import numpy as np
from .controller import ActionError
from .grasp import gray,match_patch


def wrist_tracking_box(rgb,evidence):
    if evidence.get('status')!='supported':raise ActionError('Current wrist support required for tube patch')
    h,w=rgb.shape[:2];hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([0,0,150]),np.array([179,65,255]))
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    points=np.asarray(evidence['body_pixels']);votes=[]
    for p in points:
        x,y=np.rint(p).astype(int)
        if 0<=x<w and 0<=y<h and labels[y,x]>0:votes.append(int(labels[y,x]))
    ids=[i for i in set(votes) if votes.count(i)>=2]
    if len(ids)!=1:raise ActionError('Projected body landmarks do not identify one current white component')
    i=ids[0];bx,by,bw,bh,area=stats[i]
    if area<250 or area>w*h*.2:raise ActionError('Current body component size inconsistent with isolated tube')
    ys,xs=np.where(labels==i);pts=np.c_[xs,ys]
    cap=np.asarray(evidence['cap_pixel']);center=pts.mean(axis=0)
    direction=cap-center;direction/=max(np.linalg.norm(direction),1e-6)
    along=pts@direction;edge=pts[along>=np.quantile(along,.95)].mean(axis=0)
    image=gray(rgb)
    for size in ((min(200,bw+24),80),(80,80),(120,100)):
        lo=np.maximum(np.floor(edge-np.array(size)/2),[0,0]).astype(int)
        hi=np.minimum(np.ceil(edge+np.array(size)/2),[w,h]).astype(int)
        if min(hi-lo)<8:continue
        box=tuple(np.r_[lo,hi]);fraction=float((labels[lo[1]:hi[1],lo[0]:hi[0]]==i).mean())
        if not .15<=fraction<=.85:continue
        if match_patch(image,image,box,radius=40)['valid']:
            return (np.array(box)/[w,h,w,h]).tolist()
    raise ActionError('No distinctive current tube boundary patch; keep open')
