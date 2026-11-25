"""Pour-specific rigid geometry. World frame = environment-relative frame of ee_pose; quaternions wxyz."""
import math
import numpy as np
from pg_agent.rigid import rotation,quaternion,TCP_OFFSET
from pg_agent.controller import quat,vector

def mouth_local(shape):
    return np.array([0.,0.,float(shape['mouth'])])

def mouth_height_above_rim(tilt_degrees,rim_above_table,shape,clearance=0.03,upright_margin=0.04,cup_radius=0.055):
    """Collision-aware height of the bottle mouth above the cup rim while the mouth is pinned over the cup centre.

    Upright: the whole bottle must clear the rim. Tilted: the body (radius ~0.04) must not sweep the rim ring and
    the far end must stay above the table. Past ~90 deg only the clearance applies."""
    theta=math.radians(tilt_degrees)
    h_upright=shape['length']+upright_margin
    h_rim=h_upright if theta<1e-3 else (cup_radius+shape['radius'])/math.tan(theta)+0.02 if theta<math.pi/2-1e-6 else -1.
    h_rim=min(h_upright,h_rim)
    h_table=shape['length']*math.cos(theta)-rim_above_table+0.02
    return max(clearance,h_rim,h_table)

def axis_angle_quaternion(axis,angle):
    axis=vector(axis,3);n=np.linalg.norm(axis)
    if n<1e-9:raise ValueError('Zero rotation axis')
    axis=axis/n;s=math.sin(angle/2)
    return np.array([math.cos(angle/2),*(axis*s)])

def quat_multiply(a,b):
    w1,x1,y1,z1=quat(a);w2,x2,y2,z2=quat(b)
    return quat([w1*w2-x1*x2-y1*y2-z1*z2,w1*x2+x1*w2+y1*z2-z1*y2,w1*y2-x1*z2+y1*w2+z1*x2,w1*z2+x1*y2-y1*x2+z1*w2])

def tcp_position(ee_pose):
    pose=vector(ee_pose,7);return pose[:3]+rotation(pose[3:])@TCP_OFFSET

def wrist_from_tcp(tcp,q):
    return np.asarray(tcp,float)-rotation(q)@TCP_OFFSET

def bottle_axis(bottle_q):
    return rotation(bottle_q)[:,2]

def tilt_angle_degrees(bottle_q):
    return float(np.degrees(np.arccos(np.clip(bottle_axis(bottle_q)[2],-1,1))))

def grasp_frame(bottle,approach='+y'):
    """Wrist orientation for a horizontal side grasp with the approach axis (local +X) along +Y world.

    Closing axis (local Y) is then world -X; local Z stays world +Z so the bottle axis is parallel
    to the gripper local Z and a pour tilt toward +-X is a pure roll about the approach axis."""
    if approach!='+y':raise ValueError('Only +y approach implemented')
    return np.array([math.sqrt(.5),0.,0.,math.sqrt(.5)])

def pour_bottle_pose(cup_center,cup_top_z,grasp_local_z,tilt_degrees,toward_x_sign,mouth_clearance=.025,mouth_inset=0.,shape=None):
    """Bottle pose (position,quaternion) tilted about the world Y axis so its mouth sits over the cup.

    toward_x_sign: +1 if the mouth should swing toward +X (bottle came from -X side), else -1.
    Returns bottle pose and the fixed grasp point G (world) that the tilt rotates about."""
    theta=math.radians(tilt_degrees)
    q=axis_angle_quaternion([0,1,0],toward_x_sign*theta)
    r=rotation(q)
    mouth=np.array([cup_center[0]+toward_x_sign*mouth_inset,cup_center[1],cup_top_z+mouth_clearance])
    g_local=np.array([0,0,grasp_local_z])
    position=mouth-r@mouth_local(shape)
    g=position+r@g_local
    return position,q,g

def upright_bottle_pose_at_grasp(g,grasp_local_z):
    return np.array(g)-np.array([0,0,grasp_local_z]),np.array([1.,0,0,0])

def bottle_in_wrist(ee_pose,bottle_pose):
    """Rigid transform of the bottle expressed in the wrist frame (recorded at closure)."""
    ee=vector(ee_pose,7);b=vector(bottle_pose,7);rw=rotation(ee[3:])
    return np.r_[rw.T@(b[:3]-ee[:3]),quaternion(rw.T@rotation(b[3:]))]

def wrist_for_bottle(bottle_pose,bottle_in_wrist_pose):
    """Wrist pose that places the held bottle at bottle_pose given the closure-time relative transform."""
    b=vector(bottle_pose,7);rel=vector(bottle_in_wrist_pose,7)
    rb=rotation(b[3:]);rrel=rotation(rel[3:])
    rw=rb@rrel.T
    return np.r_[b[:3]-rw@rel[:3],quaternion(rw)]

def angle_between(q0,q1):
    return float(2*math.acos(min(1.,abs(float(np.dot(quat(q0),quat(q1)))))))


def pivot_bottle_pose(g,grasp_local_z,tilt_degrees,toward_x_sign):
    """Bottle pose tilted about the fixed grasp point g (world), used while the bottle is still high above the cup."""
    q=axis_angle_quaternion([0,1,0],toward_x_sign*math.radians(tilt_degrees))
    return np.asarray(g,float)-rotation(q)@np.array([0,0,grasp_local_z]),q

def bottle_lowest_point(position,q,shape):
    """Lowest world point of the bottle approximated by its bottom disc edge and the shoulder ring."""
    r=rotation(q);axis=r[:,2];cands=[]
    for z_local,radius in shape['ring']:
        centre=np.asarray(position)+axis*z_local
        down=np.array([0,0,-1.]);perp=down-axis*np.dot(down,axis);n=np.linalg.norm(perp)
        cands.append(centre+(perp/n*radius if n>1e-9 else 0))
    return min(cands,key=lambda p:p[2])

def rim_clearance(position,q,cup_centre,cup_top,cup_radius,shape):
    """Negative when any sampled bottle point is inside the rim cylinder (below the rim and within the cup radius+margin)."""
    r=rotation(q);axis=r[:,2];worst=1.
    for z_local,radius in [(z,r) for z0,z1,r in shape['segments'] for z in (z0,z1)]+[(shape['mouth'],shape['lip'])]:
        centre=np.asarray(position)+axis*z_local
        for ang in np.linspace(0,2*math.pi,8,endpoint=False):
            u=np.cross(axis,[1,0,0]);u/=max(np.linalg.norm(u),1e-9);v=np.cross(axis,u)
            p=centre+radius*(math.cos(ang)*u+math.sin(ang)*v)
            horiz=np.hypot(p[0]-cup_centre[0],p[1]-cup_centre[1])
            if horiz<cup_radius+0.005 and p[2]<cup_top+0.005:
                worst=min(worst,p[2]-cup_top-0.005)
            elif abs(horiz-cup_radius)<0.012:
                worst=min(worst,p[2]-cup_top)
    return worst
