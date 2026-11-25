"""Bounded Cartesian skill executor. World-frame poses use wxyz quaternions."""
import math
import numpy as np
from .observations import PHASES

import os as _os
PROFILE = _os.environ.get('PG_SORTING_PROFILE', 'trapezoid')
RAMP = 0.25
PROFILE_GAIN = 1. / (1. - RAMP) if PROFILE == 'trapezoid' else 1.5

def profile_alpha(t):
    if PROFILE != 'trapezoid': return t * t * (3 - 2 * t)
    k = 2 * RAMP * (1 - RAMP)
    if t < RAMP: return t * t / k
    if t <= 1 - RAMP: return (t - RAMP / 2) / (1 - RAMP)
    return 1 - (1 - t) ** 2 / k

class ActionError(ValueError): pass

def vector(value,n):
    x=np.asarray(value,dtype=float)
    if x.shape!=(n,) or not np.isfinite(x).all(): raise ActionError('Invalid finite vector')
    return x

def quat(q):
    q=vector(q,4);norm=np.linalg.norm(q)
    if norm<1e-6:raise ActionError('Zero quaternion')
    return q/norm

def slerp(q0,q1,alpha):
    q0,q1=quat(q0),quat(q1)
    if np.dot(q0,q1)<0:q1=-q1
    theta=math.acos(float(np.clip(np.dot(q0,q1),-1,1)))
    if theta<1e-7:return quat((1-alpha)*q0+alpha*q1)
    return quat((math.sin((1-alpha)*theta)*q0+math.sin(alpha*theta)*q1)/math.sin(theta))

def project_motion(proposal,state):
    """Take one bounded step toward an absolute target, then observe again."""
    if not isinstance(proposal,dict):raise ActionError('Proposal must be an object')
    applied=dict(proposal);feedback=[]
    if proposal.get('skill')!='move_delta':return applied,feedback
    arm=proposal.get('arm','left')
    if arm not in ('left','right'):raise ActionError('Invalid arm')
    delta=vector(proposal.get('delta_xyz',[0,0,0]),3)
    length=np.linalg.norm(delta)
    if length>.25:
        applied['delta_xyz']=(delta*(.25/length)).tolist()
        feedback.append('Translation shortened to 0.25m; observe and replan remaining motion')
    q0=quat(vector(state[f'{arm}_ee_pose'],7)[3:])
    if 'target_quaternion' in proposal:
        q1=quat(proposal['target_quaternion'])
        angle=2*math.acos(float(np.clip(abs(np.dot(q0,q1)),-1,1)))
        if angle>math.radians(45):
            applied['target_quaternion']=slerp(q0,q1,math.radians(45)/angle).tolist()
            feedback.append(f'Rotation shortened from {math.degrees(angle):.2f} to 45deg; observe and replan remaining rotation')
    return applied,feedback

def execute(proposal,state,translation_step=.006,rotation_step_degrees=3.,smooth=False):
    if not .001<=translation_step<=.020 or not 1<=rotation_step_degrees<=10.:
        raise ActionError('Invalid executor step bounds')
    allowed={'skill','arm','phase','delta_xyz','target_quaternion','gripper','steps','tags','explanation'}
    if not isinstance(proposal,dict) or set(proposal)-allowed:raise ActionError('Unknown action fields')
    if proposal.get('skill') not in ('hold','move_delta','gripper'):raise ActionError('Unknown skill')
    if proposal.get('phase','unknown') not in PHASES:raise ActionError('Unknown phase')
    arm=proposal.get('arm','left')
    if arm not in ('left','right'):raise ActionError('Invalid arm')
    steps=proposal.get('steps',10)
    if type(steps) is not int or not 1<=steps<=25:raise ActionError('steps must be 1..25')
    initial={side:vector(state[f'{side}_ee_pose'],7) for side in ('left','right')}
    start=initial[arm]
    delta=vector(proposal.get('delta_xyz',[0,0,0]),3)
    if proposal['skill']!='move_delta' and np.linalg.norm(delta)>1e-9:raise ActionError('Non-motion skill has displacement')
    if np.linalg.norm(delta)>0.250001:raise ActionError('Translation exceeds 25cm per decision')
    q0=quat(start[3:]);q1=quat(proposal.get('target_quaternion',q0))
    if np.dot(q0,q1)<0:q1=-q1
    angle=2*math.acos(float(np.clip(np.dot(q0,q1),-1,1)))
    if angle>math.radians(45)+1e-6:raise ActionError('Rotation exceeds 45 degrees per decision')
    if proposal['skill']!='move_delta' and angle>1e-6:raise ActionError('Non-motion skill has rotation')
    opening=float(proposal.get('gripper',state[f'{arm}_ee_joint_state'][0]))
    if not math.isfinite(opening) or not 0<=opening<=1:raise ActionError('Gripper must be in [0,1]')
    if proposal['skill']=='hold' and abs(opening-state[f'{arm}_ee_joint_state'][0])>1e-6:raise ActionError('Hold changes gripper')
    gain=1.5 if smooth else PROFILE_GAIN
    steps=max(steps,int(math.ceil(gain*np.linalg.norm(delta)/translation_step)),int(math.ceil(gain*angle/math.radians(rotation_step_degrees))))
    if steps>25:raise ActionError('Motion cannot fit bounded chunk')
    actions=[]
    for i in range(1,steps+1):
        t=i/steps;alpha=((t*t*(3-2*t)) if smooth else profile_alpha(t)) if proposal['skill']=='move_delta' and steps>=4 else t
        pose=start.copy();pose[:3]+=alpha*delta;pose[3:]=slerp(q0,q1,alpha)
        action={}
        for side in ('left','right'):
            action[f'{side}_ee_pose']=(pose if side==arm else initial[side]).astype(np.float32)
            old=float(state[f'{side}_ee_joint_state'][0])
            action[f'{side}_ee_joint_state']=np.array([old+alpha*(opening-old) if side==arm else old],dtype=np.float32)
        actions.append(action)
    return actions


def execute_parallel(proposal,state):
    """Merge independently bounded arm paths; pad a shorter path by holding its endpoint."""
    if not isinstance(proposal,dict) or proposal.get('skill')!='parallel':raise ActionError('Expected parallel proposal')
    allowed={'skill','phase','arms','tags','explanation'}
    if set(proposal)-allowed:raise ActionError('Unknown parallel fields')
    if proposal.get('phase','unknown') not in PHASES:raise ActionError('Unknown phase')
    arms=proposal.get('arms')
    if not isinstance(arms,dict) or set(arms)!={'left','right'}:raise ActionError('Parallel requires exactly both arms')
    trajectories={};applied={};feedback=[]
    for side,child in arms.items():
        if not isinstance(child,dict) or child.get('arm')!=side:raise ActionError('Parallel arm mismatch')
        child=dict(child);exec_kw=child.pop('executor',{}) or {}
        if not isinstance(exec_kw,dict):raise ActionError('Invalid executor options')
        applied[side],notes=project_motion(child,state)
        trajectories[side]=execute(applied[side],state,**exec_kw)
        feedback.extend(side+': '+note for note in notes)
    actions=[]
    for i in range(max(map(len,trajectories.values()))):
        action={}
        for side,path in trajectories.items():
            frame=path[min(i,len(path)-1)]
            for suffix in ('ee_pose','ee_joint_state'):action[side+'_'+suffix]=frame[side+'_'+suffix]
        actions.append(action)
    return actions,{**proposal,'arms':applied},feedback
