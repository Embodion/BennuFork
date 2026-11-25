"""Observed held geometry guides a checked route in front of reserved rack holes."""
import math
import numpy as np
from .insertion_reference import OUTER_HOLES
from .controller import ActionError,quat,slerp
from .rigid import rotation,quaternion,TCP_OFFSET
from .twin_scene import path_clear
from .insertion_reference import InsertionReference


def reserved_holes(rack,hole_index):
    return [dict(center=list(rack['holes'][i]),radius=.035,bottom=rack['holes'][i][2]-.065,
                 top=rack['holes'][i][2]+.125) for i in OUTER_HOLES if i!=hole_index]


def final_rotation(pose,axis,yaw):
    axis=np.asarray(axis,float);axis=axis/np.linalg.norm(axis)
    angle=math.acos(float(np.clip(axis[2],-1,1)));cross=np.cross(axis,[0,0,1])
    rot=rotation(pose[3:])
    if angle>1e-6:
        if np.linalg.norm(cross)<1e-8:raise ActionError('Ambiguous inverted held axis')
        cross/=np.linalg.norm(cross)
        rot=rotation(np.r_[math.cos(angle/2),cross*math.sin(angle/2)])@rot
    delta=(yaw-math.atan2(rot[1,0],rot[0,0])+math.pi)%(2*math.pi)-math.pi
    return rotation([math.cos(delta/2),0,0,math.sin(delta/2)])@rot


def swept_clear(poses,tip_local,axis_local,obstacles,table_z):
    """Check wrist/TCP and the held tube radius without reducing any envelope."""
    if not path_clear(poses,obstacles):return False
    for pose in poses:
        rot=rotation(pose[3:])
        for distance in np.linspace(0,.17,18):
            point=np.asarray(pose[:3])+rot@(tip_local+distance*axis_local)
            if point[2]<table_z+.025:return False
            for obstacle in obstacles:
                if (obstacle['bottom']-.021<=point[2]<=obstacle['top']+.021
                    and np.linalg.norm(point[:2]-obstacle['center'][:2])<obstacle['radius']+.021):return False
    return True


class TransportRoute:
    def __init__(self,pose,tip,axis,rack,hole_index,step,reference=None):
        pose=np.asarray(pose,float);tip=np.asarray(tip,float);axis=np.asarray(axis,float)
        rot=rotation(pose[3:]);self.tip_local=rot.T@(tip-pose[:3]);self.axis_local=rot.T@(axis/np.linalg.norm(axis))
        self.step=step;self.index=0;self.hole_index=hole_index
        self.rack_center=np.array(rack['center']);self.obstacles=reserved_holes(rack,hole_index)
        self.table_z=float(rack['center'][2]-.058)
        ref=reference or InsertionReference(hole_index);entry=ref.target(rack,'above_hole')
        self.q=quaternion(final_rotation(pose,axis,ref.yaw(rack)))
        front=entry.copy();front[1]=min(tip[1],min(o['center'][1]-o['radius']-.025-.03 for o in self.obstacles))
        self.goals=[front,entry];self.audit=[]
        samples=[pose]
        for goal in self.goals:
            samples.extend(self.segment(samples[-1],goal))
        if not swept_clear(samples,self.tip_local,self.axis_local,self.obstacles,self.table_z):
            raise ActionError('Held transport route intersects reserved hole or table envelope')
        self.rack_holes=np.array(rack['holes'])

    def segment(self,pose,goal):
        pose=np.asarray(pose,float);rot=rotation(pose[3:]);center=pose[:3]+rot@TCP_OFFSET
        finish=goal-rotation(self.q)@(self.tip_local-TCP_OFFSET)
        angle=2*np.arccos(np.clip(abs(quat(pose[3:])@self.q),0,1))
        n=max(1,int(np.ceil(np.linalg.norm(finish-center)/.003)),int(np.ceil(angle/np.deg2rad(2))))
        return [np.r_[center+(finish-center)*t-rotation(slerp(pose[3:],self.q,t))@TCP_OFFSET,
            slerp(pose[3:],self.q,t)] for t in np.linspace(1/n,1,n)]

    def next(self,pose,tip,axis,step,rack):
        pose=np.asarray(pose,float);tip=np.asarray(tip,float)
        if step-self.step>120:raise ActionError('Held transport route expired')
        if np.linalg.norm(np.asarray(rack['center'])-self.rack_center)>.008:
            raise ActionError('Rack moved relative to held transport route')
        if np.max(np.linalg.norm(np.asarray(rack['holes'])-self.rack_holes,axis=1))>.008:
            raise ActionError('Rack moved relative to held transport route')
        self.obstacles=reserved_holes(rack,self.hole_index)
        self.tip_local=rotation(pose[3:]).T@(tip-pose[:3])
        self.axis_local=rotation(pose[3:]).T@np.asarray(axis)
        while self.index<len(self.goals):
            goal=self.goals[self.index]
            if np.linalg.norm(tip-goal)<.003 and abs(quat(pose[3:])@self.q)>math.cos(math.radians(2)/2):self.index+=1
            else:break
        if self.index==len(self.goals):return None
        samples=[pose]+self.segment(pose,self.goals[self.index])
        if not swept_clear(samples,self.tip_local,self.axis_local,self.obstacles,self.table_z):
            raise ActionError('Current held transport path is obstructed')
        target=samples[1]
        for candidate in samples[1:]:
            angle=2*np.arccos(np.clip(abs(quat(pose[3:])@quat(candidate[3:])),0,1))
            if np.linalg.norm(candidate[:3]-pose[:3])>.04 or angle>np.deg2rad(12):break
            target=candidate
        return dict(skill='move_delta',arm='left',phase='align',gripper=0.,steps=1,
            delta_xyz=(target[:3]-pose[:3]).tolist(),target_quaternion=target[3:].tolist(),
            tags=['checked_front_transport'])

    def context(self):
        return dict(source='observed_held_geometry_and_reserved_RGB_rack_holes',observed_step=self.step,
            waypoint_index=self.index,tip_goals=[x.tolist() for x in self.goals],target_quaternion=self.q.tolist(),
            obstacle_envelopes=self.obstacles,table_z=self.table_z,
            limitation='Conservative wrist/TCP and tube sweep; not whole-arm collision certification.')
