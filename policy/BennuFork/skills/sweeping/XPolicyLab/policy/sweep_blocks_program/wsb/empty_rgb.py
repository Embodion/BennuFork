"""A second look after a registered, parked, empty depth scan. Only observed RGB, current camera fit and pan pose."""
import cv2
import numpy as np

def outside_marks(rgb, matrix, origin, plane, pm):
    hsv=cv2.cvtColor(np.ascontiguousarray(rgb[...,:3],dtype=np.uint8),cv2.COLOR_RGB2HSV)
    h,s,v=cv2.split(hsv)
    wood=(h>=4)&(h<=17)&(v<200)
    pan=(h>=15)&(h<=38)&(s<170)
    chroma=(s>=95)&(v>=100)&~wood&~pan
    neutral=(s<38)&(v>=185)
    a,b,c=plane
    origin=np.asarray(origin);matrix=np.asarray(matrix)
    entry=np.asarray(pm['entry']);out=np.asarray(pm['out']);out=out/max(np.linalg.norm(out),1e-9)
    normal=np.array([-out[1],out[0]])
    def xy(u,vv):
        ray=matrix@np.array([u+.5,vv+.5,1.])
        den=ray[2]-a*ray[0]-b*ray[1]
        if abs(den)<1e-9:return None
        d=(.0125-origin[2]+a*origin[0]+b*origin[1]+c)/den
        return origin[:2]+d*ray[:2] if d>0 else None
    marks=[]
    for mask in (chroma,neutral):
        _,_,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for (u,wv,w,hh,area),(uc,vc) in zip(stats[1:],centers[1:]):
            if not (25<=area<=450 and .60<=w/hh<=1.75 and area>=.56*w*hh):continue
            p=xy(uc,vc);p0=xy(u,wv);px=xy(u+w,wv);py=xy(u,wv+hh)
            if any(x is None for x in (p,p0,px,py)):continue
            if not all(.011<=np.linalg.norm(a-p0)<=.052 for a in (px,py)):continue
            delta=p-entry;sout=float(delta@out);lat=float(delta@normal)
            if not (-.13<sout<.40 and abs(lat)<.25):continue
            if sout<.018 and abs(lat)<pm['pan_width']/2+.018:continue
            marks.append({'xy':p.tolist(),'uv':[round(uc,1),round(vc,1)],'area':int(area),'class':'neutral' if mask is neutral else 'chroma'})
    return marks

def stable_marks(prev,cur):
    return [a for a in cur if sum(b['class']==a['class'] and np.linalg.norm(np.array(b['xy'])-a['xy'])<.012 for b in prev)==1]
