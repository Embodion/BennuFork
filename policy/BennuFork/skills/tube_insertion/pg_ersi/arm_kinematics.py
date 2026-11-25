import numpy as np

CHAIN=[((0,0,.0605),(0,0,0),(0,0,1)),((.02,0,.04),(0,0,0),(0,1,0)),((-.264,0,0),(3.1416,0,0),(0,1,0)),
       ((.245,0,-.056),(0,0,0),(0,1,0)),((.06775,.0005,-.0865),(0,0,0),(0,0,1)),((.02895,0,.0865),(-3.1416,0,0),(1,0,0))]
BASE={'left':(-.3,-.45,.765),'right':(.3,-.45,.765)}


def _rot(axis,a):
    k=np.asarray(axis,float);n=np.linalg.norm(k)
    if n==0:return np.eye(3)
    k=k/n;K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K


def _T(xyz,rpy=None,R=None):
    M=np.eye(4)
    M[:3,:3]=R if R is not None else _rot((0,0,1),rpy[2])@_rot((0,1,0),rpy[1])@_rot((1,0,0),rpy[0])
    M[:3,3]=xyz;return M


def chain_points(arm,q):
    """World positions of base, shoulder, elbow, wrist joints and the flange, plus the flange pose."""
    M=_T(BASE[arm],(0,0,np.pi/2));pts=[M[:3,3].copy()]
    for (xyz,rpy,ax),qi in zip(CHAIN,q):
        M=M@_T(xyz,rpy)@_T((0,0,0),R=_rot(ax,qi));pts.append(M[:3,3].copy())
    return np.array(pts),M


def elbow_bend_deg(arm,q):
    """Signed elbow bend: positive when the elbow lies above the shoulder-wrist
    chord (normal configuration), negative when it has folded under it. Every
    archived IK branch jump of a held tube started from a negative bend."""
    pts,_=chain_points(arm,np.asarray(q,float)[:6])
    s,e,w=pts[2],pts[3],pts[4]
    chord=w-s;chord[2]=0;n=np.linalg.norm(chord)
    if n<1e-6:return 0.
    lateral=np.cross([0,0,1],chord/n);up=e-s;fo=w-e
    return float(np.degrees(np.arctan2(np.dot(np.cross(up,fo),lateral),np.dot(up,fo))))
