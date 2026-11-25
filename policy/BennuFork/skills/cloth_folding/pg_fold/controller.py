"""Bounded Cartesian skill executor. World-frame poses use wxyz quaternions."""
import math
import numpy as np
from .observations import PHASES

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
    if length>.12:
        applied['delta_xyz']=(delta*(.12/length)).tolist()
        feedback.append('Translation shortened to 0.12m; observe and replan remaining motion')
    q0=quat(vector(state[f'{arm}_ee_pose'],7)[3:])
    if 'target_quaternion' in proposal:
        q1=quat(proposal['target_quaternion'])
        angle=2*math.acos(float(np.clip(abs(np.dot(q0,q1)),-1,1)))
        if angle>math.radians(45):
            applied['target_quaternion']=slerp(q0,q1,math.radians(45)/angle).tolist()
            feedback.append(f'Rotation shortened from {math.degrees(angle):.2f} to 45deg; observe and replan remaining rotation')
    return applied,feedback

def execute(proposal,state,translation_step=.006,rotation_step_degrees=3.):
    if not .001<=translation_step<=.012 or not 1<=rotation_step_degrees<=6.:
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
    if np.linalg.norm(delta)>0.120001:raise ActionError('Translation exceeds 12cm per decision')
    q0=quat(start[3:]);q1=quat(proposal.get('target_quaternion',q0))
    if np.dot(q0,q1)<0:q1=-q1
    angle=2*math.acos(float(np.clip(np.dot(q0,q1),-1,1)))
    if angle>math.radians(45)+1e-6:raise ActionError('Rotation exceeds 45 degrees per decision')
    if proposal['skill']!='move_delta' and angle>1e-6:raise ActionError('Non-motion skill has rotation')
    opening=float(proposal.get('gripper',state[f'{arm}_ee_joint_state'][0]))
    if not math.isfinite(opening) or not 0<=opening<=1:raise ActionError('Gripper must be in [0,1]')
    if proposal['skill']=='hold' and abs(opening-state[f'{arm}_ee_joint_state'][0])>1e-6:raise ActionError('Hold changes gripper')
    steps=max(steps,int(math.ceil(np.linalg.norm(delta)/translation_step)),int(math.ceil(angle/math.radians(rotation_step_degrees))))
    if steps>25:raise ActionError('Motion cannot fit bounded chunk')
    actions=[]
    for i in range(1,steps+1):
        alpha=i/steps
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


def execute_dual(proposal,state):
    """Both arms toward absolute wrist targets with ABSOLUTE gripper commands (fold line).

    A friction-only cloth pinch must keep the closed command (0) on every action: interpolating from the measured
    opening, as execute() does, would relax the squeeze at the start of each chunk. Opening is ramped over
    open_steps actions so the fingers release the cloth gently. Per-action increments stay bounded."""
    if not isinstance(proposal,dict) or proposal.get('skill')!='dual':raise ActionError('Expected dual proposal')
    if set(proposal)-{'skill','phase','arms','steps','tags','explanation'}:raise ActionError('Unknown dual fields')
    if proposal.get('phase','unknown') not in PHASES:raise ActionError('Unknown phase')
    arms=proposal.get('arms')
    if not isinstance(arms,dict) or set(arms)!={'left','right'}:raise ActionError('Dual requires exactly both arms')
    min_steps=proposal.get('steps',1)
    if type(min_steps) is not int or not 1<=min_steps<=25:raise ActionError('steps must be 1..25')
    plans={}
    for side,child in arms.items():
        if not isinstance(child,dict) or set(child)-{'target','gripper','translation_step','rotation_step_degrees','open_steps'}:raise ActionError('Unknown arm fields')
        start=vector(state[f'{side}_ee_pose'],7)
        target=vector(child.get('target',start),7)
        tstep=float(child.get('translation_step',.008));rstep=float(child.get('rotation_step_degrees',4.))
        if not .001<=tstep<=.012 or not 1<=rstep<=6.:raise ActionError('Invalid executor step bounds')
        delta=target[:3]-start[:3];dist=float(np.linalg.norm(delta))
        q0=quat(start[3:]);q1=quat(target[3:])
        if np.dot(q0,q1)<0:q1=-q1
        angle=2*math.acos(float(np.clip(np.dot(q0,q1),-1,1)))
        n=max(1,int(math.ceil(dist/tstep-1e-9)),int(math.ceil(angle/math.radians(rstep)-1e-9)))
        grip=float(child.get('gripper',state[f'{side}_ee_joint_state'][0]))
        if not math.isfinite(grip) or not 0<=grip<=1:raise ActionError('Gripper must be in [0,1]')
        ramp=int(child.get('open_steps',4))
        if not 1<=ramp<=25:raise ActionError('open_steps must be 1..25')
        plans[side]=dict(start=start,delta=delta,q0=q0,q1=q1,n=n,grip=grip,old=float(state[f'{side}_ee_joint_state'][0]),ramp=ramp)
    total=min(25,max(min_steps,*(p['n'] for p in plans.values())))
    actions=[]
    for i in range(1,total+1):
        action={}
        for side,p in plans.items():
            alpha=min(1.,i/p['n'])
            pose=p['start'].copy();pose[:3]+=alpha*p['delta'];pose[3:]=slerp(p['q0'],p['q1'],alpha)
            g=p['grip'] if p['grip']<=p['old'] else p['old']+min(1.,i/p['ramp'])*(p['grip']-p['old'])
            action[f'{side}_ee_pose']=pose.astype(np.float32);action[f'{side}_ee_joint_state']=np.array([g],dtype=np.float32)
        actions.append(action)
    applied={side:dict(target=(p['start'][:3]+min(1.,total/p['n'])*p['delta']).tolist(),gripper=p['grip'],n=p['n']) for side,p in plans.items()}
    return actions,{**proposal,'applied':applied}
