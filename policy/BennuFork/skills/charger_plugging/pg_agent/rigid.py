import numpy as np
from .controller import quat, vector

TCP_OFFSET=np.array([.145,0.,0.])

def rotation(q):
    w,x,y,z=quat(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def quaternion(matrix):
    xx,yx,zx,xy,yy,zy,xz,yz,zz=np.asarray(matrix).flat
    k=np.array([[xx-yy-zz,yx+xy,zx+xz,yz-zy],[yx+xy,yy-xx-zz,zy+yz,zx-xz],
                [zx+xz,zy+yz,zz-xx-yy,xy-yx],[yz-zy,zx-xz,xy-yx,xx+yy+zz]])/3
    _,vectors=np.linalg.eigh(k);q=vectors[:,-1][[3,0,1,2]]
    return quat(q if q[0]>=0 else -q)

def relative_pose(parent,child):
    parent=vector(parent,7);child=vector(child,7);r=rotation(parent[3:])
    return np.r_[r.T@(child[:3]-parent[:3]),quaternion(r.T@rotation(child[3:]))].tolist()

def compose_pose(parent,local):
    parent=vector(parent,7);local=vector(local,7);r=rotation(parent[3:])
    return np.r_[parent[:3]+r@local[:3],quaternion(r@rotation(local[3:]))].tolist()
