import math
import numpy as np
from .controller import ActionError,quat,switch
from .rigid import rotation,quaternion,TCP_OFFSET
from .held_tube import HeldTube,RetentionUncertain
from .rack_vision import locate_rack
from .reach import staging_translation,STAGE_R_MIN,STAGE_R_MIN_OUTER
from .upright_safety import plan_upright_staging,BASE_XY


class VisualInsertion:
    def __init__(self,candidate,obs,step,hole_index=0,return_home=True,rack=None,arm='left',reference=None,rack_locator=None):
        self.held=HeldTube(candidate,np.array(obs['state']['left_ee_pose']),step)
        self.stage='extra_lift';self.target=None;self.rack=None;self.rack_step=None
        self.failure=None;self.calls=0;self.insertion_q=None;self.release_step=None;self.evidence={}
        self.hole_index=hole_index;self.return_home=return_home
        self.neighbor_release=hole_index in (2,7);self.retreat_opening=1.;self.soft_capx_logged=False
        self.settle_consecutive=0;self.settle_history=[]
        self.contact_unloads=[]
        self.cap_x_step=None
        self.view_recoveries=[]
        if reference is None:
            import importlib
            reference=importlib.import_module('pg_ersi.insertion_reference').InsertionReference(hole_index,arm=arm)
        self.reference=reference
        self.rack_locator=rack_locator or locate_rack
        self.release_confirmed_step=None;self.release_checks=0;self.yaw_reference_step=None
        self.rack_wait_started=None
        self.compact_transport=False;self.transport_route=None;self.transport_attempted=False;self.transport_events=[]
        self.insert_watch=None;self.insert_stalls=0;self.jam_recoveries=[]
        self.lateral_offset=np.zeros(3)
        self.contact_doubt=0;self.contact_progress_log=[];self.extra_lift_note=None
        self.arm=arm;self.staging=None;self.upright_mode=None;self.pre_lift_pull_in=None;self.upright_staging=None;self.upright_staging_failed=None
        self.table_z=float(candidate['position'][2]);self.tip_floor_lifts=[]
        if rack is not None:self.rack=rack;self.rack_step=step
        try:self.held.initialize_retention(obs)
        except ActionError as exc:
            if switch('soft_enroll') and self.held.soft_retain:
                self.held.retention=None
                print(f'[f7a soft_enroll] step {step} {arm}: no cap baseline ({exc}); continuing',flush=True)
            else:self.failure=str(exc);self.stage='failed'

    def command(self,pose,target,phase,opening=0,limit=.04):
        delta=np.array(target[:3])-pose[:3];length=np.linalg.norm(delta)
        if length>limit:delta*=limit/length
        return dict(skill='move_delta',arm='left',phase=phase,delta_xyz=delta.tolist(),
            target_quaternion=list(target[3:]),gripper=opening,steps=1)

    def update_transport_rack(self,rack,rack_step,step):
        if rack is None or rack_step is None or step-rack_step>80:
            raise ActionError('Held transport requires recent RGB rack geometry')
        if self.rack is not None and np.max(np.linalg.norm(
                np.asarray(rack['holes'])-np.asarray(self.rack['holes']),axis=1))>.008:
            raise ActionError('Rack localization jumped during held transport')
        self.rack=rack;self.rack_step=rack_step

    def proposal(self,obs,step,home):
        self._last_obs=obs
        if self.stage=='done':return dict(skill='hold',arm='left',phase='done',steps=25)
        pose=np.array(obs['state']['left_ee_pose']);self.calls+=1
        if self.failure:return dict(skill='hold',arm='left',phase='unknown',steps=25)
        if self.calls>95:self.failure='Insertion decision limit reached';return self.proposal(obs,step,home)
        if self.stage in ('done','failed'):return dict(skill='hold',arm='left',phase='done',steps=25)
        try:return self._proposal(obs,step,pose,np.array(home))
        except RetentionUncertain as exc:
            self.evidence=self.held.context()
            self.settle_consecutive+=1
            self.settle_history.append(dict(step=step,stage=self.stage,reason=str(exc),evidence=self.evidence))
            del self.settle_history[:-24]
            if self.stage=='insert' and self.near_seated(pose):
                return self.begin_release(step,pose)
            if self.stage=='insert':
                if self.lip_slip(step,pose):
                    try:return self.lip_recover(step,pose,'f8a lip_slip under retention doubt: '+str(exc))
                    except ActionError as inner:
                        self.failure=str(inner);self.stage='failed'
                        return dict(skill='hold',arm='left',phase='recover',steps=25)
                if self.descending_in_contact(step,pose) and self.contact_doubt_allowed(obs):
                    self.contact_doubt+=1;self.held.retention_misses=0
                    self.contact_progress_log.append(dict(step=step,reason=str(exc),measured_z=float(pose[2]),
                        contact_doubt=self.contact_doubt,descent_authorized=True,baseline_reset=False))
                    return self.insert_step(obs,step,pose)
                if self.bottomed_at_seat(pose):
                    self.settle_history.append(dict(step=step,stage=self.stage,reason=str(exc),action='release_bottomed_at_seat'))
                    return self.begin_release(step,pose)
                try:return self.jam_recover(step,pose,'retention_doubt_without_descent: '+str(exc))
                except ActionError as inner:
                    self.failure=str(inner);self.stage='failed'
                    return dict(skill='hold',arm='left',phase='recover',steps=25)
            return dict(skill='hold',arm='left',phase='observe',steps=2)
        except (ActionError,ValueError) as exc:
            self.evidence=self.held.context()
            if self.stage=='insert' and str(exc).startswith('Held tube tip not supported') and self.near_seated(pose):
                self.settle_history.append(dict(step=step,stage=self.stage,reason=str(exc),action='release_at_seated_goal'))
                return self.begin_release(step,pose)
            if self.stage=='above_hole' and str(exc).startswith(('No currently visible rack holes','Need6 uniquely matched')):
                if self.rack_wait_started is None:self.rack_wait_started=step
                if step-self.rack_wait_started<=40:
                    return dict(skill='hold',arm='left',phase='observe',steps=2)
            if (self.stage=='upright' and str(exc).startswith('Held tube tip not supported')
                    and self.evidence and self.evidence.get('wrist_cap_retention',{}).get('supported')
                    and (self.evidence.get('body_support_samples',0)>=2 or self.evidence.get('wrist_body_support',{}).get('supported'))
                    and self.evidence.get('tip_age_steps',999)<=20 and len(self.view_recoveries)<2):
                return self.recover_held_view(obs,step,pose)
            if (self.stage=='insert' and str(exc).startswith('Insertion requires stable current wrist cap')
                    and '(lost)' not in str(exc) and self.lip_slip(step,pose)):
                try:return self.lip_recover(step,pose,'f8a lip_slip under cap doubt: '+str(exc))
                except ActionError as inner:
                    self.failure=str(inner);self.stage='failed'
                    return dict(skill='hold',arm='left',phase='recover',steps=25)
            if (self.stage=='insert' and str(exc).startswith('Insertion requires stable current wrist cap')
                    and '(lost)' not in str(exc) and self.descending_in_contact(step,pose) and self.contact_doubt_allowed(obs)):
                self.contact_doubt+=1;self.held.retention_misses=0
                self.contact_progress_log.append(dict(step=step,reason=str(exc),measured_z=float(pose[2]),
                    contact_doubt=self.contact_doubt,descent_authorized=True,baseline_reset=False))
                return self.insert_step(obs,step,pose)
            if (self.stage=='insert' and str(exc).startswith('Insertion requires stable current wrist cap')
                    and len(self.contact_unloads)<2 and self.can_unload_contact(step)):
                self.contact_unloads.append(dict(step=step,distance_m=.006,reason=str(exc),
                    evidence=self.evidence,descent_authorized=False,baseline_reset=False))
                self.settle_consecutive=0;self.held.retention_misses=0
                return dict(skill='move_delta',arm='left',phase='recover',delta_xyz=[0,0,.006],
                    target_quaternion=pose[3:].tolist(),gripper=0.,steps=1)
            self.failure=str(exc);self.stage='failed'
            return dict(skill='hold',arm='left',phase='recover',steps=25)

    NEIGHBOR_CLEAR_M=.045
    NEIGHBOR_CAP_TOP_M=.1404-.045
    CLEARANCE_MARGIN_M=.012

    def clearance_target(self,tip,desired):
        """Raise-translate-lower around already placed neighbours.

        The straight line from the current tip to the entry point may sweep a
        placed tube's cap. When it passes within NEIGHBOR_CLEAR_M of an occupied
        hole, first climb to a safe height over the caps, translate there, and
        only descend to the entry once laterally within 1.5 cm of it.
        """
        if not self.neighbor_release or self.rack is None:return desired
        holes=np.asarray(self.rack['holes']);occupied=[holes[i] for i in (0,4)]
        a=tip[:2];b=desired[:2];ab=b-a;length=float(np.linalg.norm(ab))
        lateral=length
        if lateral<=.015:return desired
        near=False
        for h in occupied:
            t=0. if length<1e-9 else float(np.clip((h[:2]-a)@ab/(length*length),0.,1.))
            if np.linalg.norm(a+t*ab-h[:2])<self.NEIGHBOR_CLEAR_M:near=True;break
        if not near:return desired
        safe=float(holes[self.hole_index][2]+self.NEIGHBOR_CAP_TOP_M+self.CLEARANCE_MARGIN_M)
        direction=ab/length;d_near=length
        for h in occupied:
            rel=h[:2]-a;along=float(rel@direction);perp=float(np.linalg.norm(rel-along*direction))
            if perp<self.NEIGHBOR_CLEAR_M:
                reach=along-float(np.sqrt(max(self.NEIGHBOR_CLEAR_M**2-perp**2,0.)))
                d_near=min(d_near,max(reach,0.))
        self.evidence['neighbor_clearance']=dict(safe_tip_z=safe,lateral_m=lateral,path_to_clearance_m=d_near,active=True)
        if tip[2]<safe-.005:
            climb=safe-tip[2]
            if d_near<.02:return np.r_[tip[:2],safe]
            horizontal=min(d_near,lateral)
            return np.r_[a+direction*horizontal,safe]
        return np.r_[desired[:2],max(safe,desired[2])]

    MAX_CONTACT_DOUBT=16
    MAX_CONTACT_DOUBT_HELD=32

    def contact_doubt_allowed(self,obs):
        if self.contact_doubt<self.MAX_CONTACT_DOUBT:return True
        g=self.held.grasp_opening
        if g is None or self.contact_doubt>=self.MAX_CONTACT_DOUBT_HELD:return False
        d=float(obs['state']['left_ee_joint_state'][0])-g
        return -.045<=d<=.01

    def seated_goal(self):
        hole=np.asarray(self.rack['holes'][self.hole_index]);r=np.asarray(self.rack['rotation'])
        return hole+r@np.asarray(self.reference.record['seated_tip_hole'])+self.lateral_offset

    def near_seated(self,pose):
        if self.rack is None:return False
        tip=np.array((self.evidence or {}).get('tip') or (pose[:3]+rotation(pose[3:])@self.held.tip_local))
        return float(np.linalg.norm(self.seated_goal()-tip))<.004

    SEATED_DZ_M=.006
    SEATED_DXY_M=.012

    def bottomed_at_seat(self,pose):
        if self.rack is None:return False
        tip=np.array((self.evidence or {}).get('tip') or (pose[:3]+rotation(pose[3:])@self.held.tip_local))
        d=tip-self.seated_goal()
        return abs(float(d[2]))<=self.SEATED_DZ_M and float(np.linalg.norm(d[:2]))<=self.SEATED_DXY_M

    def begin_release(self,step,pose):
        self.stage='release';self.release_step=step
        retreat=self.reference.retreat(self.rack)
        self.target=np.r_[pose[:3]+retreat,pose[3:]]
        self.retreat_opening=self.reference.record['release_opening']
        return dict(skill='gripper',arm='left',phase='release',gripper=self.retreat_opening,steps=8)

    def descending_in_contact(self,step,pose):
        """True when the last commanded descent was mostly realised by the wrist."""
        w=self.insert_watch
        if w is None or step<=w['step'] or w['dz']>-.003:return False
        measured=float(pose[2]-w['z'])
        return measured<=.3*w['dz']

    LIP_SLIP_MAX=2
    LIP_LOW_M=.025
    LIP_DEPTH_MAX_M=.0045

    def lip_slip(self,step,pose):
        if not switch('lip_slip') or self.rack is None:return False
        opening=float(self._last_obs['state']['left_ee_joint_state'][0])
        if getattr(self,'lip_g0',None) is None:self.lip_g0=opening
        w=self.insert_watch
        if w is None or step<=w['step'] or w['dz']>-.003:return False
        if getattr(self,'lip_slips',0)>=self.LIP_SLIP_MAX or getattr(self,'lip_step',None)==step:return False
        self.lip_step=step
        tip=np.array((self.evidence or {}).get('tip') or (pose[:3]+rotation(pose[3:])@self.held.tip_local))
        depth=float(np.asarray(self.rack['holes'][self.hole_index])[2]-tip[2])
        measured=float(pose[2]-w['z'])
        slow=-.004<=depth<=self.LIP_DEPTH_MAX_M and measured>.6*w['dz'] and opening<=self.lip_g0+.004
        self.lip_slow=getattr(self,'lip_slow',0)+1 if slow else 0
        if self.lip_slow<2:return False
        self.lip_slow=0;self.lip_g0=None;self.lip_slips=getattr(self,'lip_slips',0)+1
        if switch('lip_low'):self.lip_low=True
        print(f'[f8a lip_slip] step {step}: depth {depth:.4f} m, measured {measured:.4f} m for {w["dz"]:.4f} m; lift and realign',flush=True)
        self.settle_history.append(dict(step=step,stage=self.stage,action='f8a_lip_slip',depth_m=depth,measured_m=measured))
        return True

    def lip_recover(self,step,pose,reason):
        """jam_recover for a lip_slip."""
        prev=np.array(self.lateral_offset,dtype=float)
        result=self.jam_recover(step,pose,reason)
        last=self.jam_recoveries[-1] if self.jam_recoveries else {}
        if (switch('lip_accum') and getattr(self,'lip_slips',0)>=2 and last.get('offset_source')=='wrist_cap_lean_direction'
                and np.linalg.norm(prev)>0 and self.stage=='above_hole'):
            self.lateral_offset=prev+self.lateral_offset
            last['lateral_offset_world_m']=self.lateral_offset.tolist();last['offset_source']='f8a_lip_accum_lean'
            print(f'[f8a lip_accum] step {step}: cumulative offset {np.round(self.lateral_offset,4).tolist()}',flush=True)
        return result

    def insert_step(self,obs,step,pose):
        """One bounded insertion increment along the kinematic tip toward the seated goal.

        Used while the wrist cap is in doubt but the tube is measurably going
        in: the lateral target is frozen at the last accepted estimate and only
        the vertical increment continues, with the same 4 mm precision bound.
        """
        hole=np.asarray(self.rack['holes'][self.hole_index]);r=np.asarray(self.rack['rotation'])
        seated=hole+r@np.asarray(self.reference.record['seated_tip_hole'])+self.lateral_offset
        tip=np.array((self.evidence or {}).get('tip') or (pose[:3]+rotation(pose[3:])@self.held.tip_local))
        dz=float(np.clip(seated[2]-tip[2],-.004,.004))
        if abs(dz)<.002:
            self.stage='release';self.release_step=step
            retreat=self.reference.retreat(self.rack)
            self.target=np.r_[pose[:3]+retreat,pose[3:]]
            self.retreat_opening=self.reference.record['release_opening']
            return dict(skill='gripper',arm='left',phase='release',gripper=self.retreat_opening,steps=8)
        self.insert_watch=dict(step=step,z=float(pose[2]),dz=dz)
        return self.command(pose,np.r_[pose[:3]+[0,0,dz],self.insertion_q],'insert',limit=.012)

    JAM_SEARCH_M=[(0.,0.),(.002,0.),(-.002,0.),(0.,.002),(0.,-.002),(.002,.002),(-.002,-.002)]
    MAX_JAM_RECOVERIES=3

    SWING_BLEND_DEG=40.
    TIP_FLOOR_MARGIN_M=.012

    def upright_goal_rotation(self,pose,axis):
        """Gripper rotation with the held tube vertical and the gripper at the insertion yaw.

        The minimal rotation about cross(axis, z) makes the tube vertical; any
        further rotation about z keeps it vertical, so the goal is that minimal
        rotation followed by the z rotation that turns the gripper x axis to
        the reference yaw (when the rack is known).
        """
        rot=rotation(pose[3:]);axis=np.asarray(axis,dtype=float);axis=axis/np.linalg.norm(axis)
        angle=math.acos(float(np.clip(axis[2],-1,1)))
        if angle>1e-6 and abs(angle-math.pi)>1e-6:
            cross=np.cross(axis,[0.,0.,1.]);cross/=np.linalg.norm(cross)
            swing=rotation(np.r_[math.cos(angle/2),cross*math.sin(angle/2)])
        else:swing=np.eye(3)
        upright=swing@rot
        if self.rack is None:return upright
        x=upright[:,0];yaw=math.atan2(x[1],x[0])
        delta=(self.reference.yaw(self.rack)-yaw+math.pi)%(2*math.pi)-math.pi
        return rotation([math.cos(delta/2),0,0,math.sin(delta/2)])@upright

    def upright_wrist_offsets(self,pose,axis,samples=25):
        """Horizontal (wrist - grasp centre) offsets along the planned upright rotation:
        the pure swing down to SWING_BLEND_DEG from vertical, then the blended rotation to the goal."""
        rot=rotation(pose[3:]);axis=np.asarray(axis,dtype=float);axis=axis/np.linalg.norm(axis)
        out=[(-rot@TCP_OFFSET)[:2]]
        angle=math.acos(float(np.clip(axis[2],-1,1)))
        swing_part=max(0.,angle-math.radians(self.SWING_BLEND_DEG))
        if swing_part>1e-6:
            cross=np.cross(axis,[0.,0.,1.]);cross/=np.linalg.norm(cross)
            for t in np.linspace(0,1,samples)[1:]:
                a=t*swing_part;r=rotation(np.r_[math.cos(a/2),cross*math.sin(a/2)])@rot
                out.append((-r@TCP_OFFSET)[:2])
            rot=rotation(np.r_[math.cos(swing_part/2),cross*math.sin(swing_part/2)])@rot
            axis=rotation(np.r_[math.cos(swing_part/2),cross*math.sin(swing_part/2)])@axis
        goal=self.upright_goal_rotation(np.r_[pose[:3],quaternion(rot)],axis);rel=goal@rot.T
        total=math.acos(float(np.clip((np.trace(rel)-1)/2,-1,1)))
        if total<1e-6:return out
        n=np.array([rel[2,1]-rel[1,2],rel[0,2]-rel[2,0],rel[1,0]-rel[0,1]]);n/=np.linalg.norm(n)
        for t in np.linspace(0,1,samples)[1:]:
            a=t*total;r=rotation(np.r_[math.cos(a/2),n*math.sin(a/2)])@rot
            out.append((-r@TCP_OFFSET)[:2])
        return out

    def jam_recover(self,step,pose,reason):
        """Lift to entry height and retry the descent with a lateral search offset.

        Each retry is a bounded, fully observed re-entry: the above_hole stage
        realigns to the current RGB rack and head tip before descending again.
        No baseline, timestamp or gate is refreshed here.
        """
        if switch('deep_release') and self.stage=='insert' and self.rack is not None:
            tip=np.array((self.evidence or {}).get('tip') or (pose[:3]+rotation(pose[3:])@self.held.tip_local))
            hole=np.asarray(self.rack['holes'][self.hole_index])
            depth=float(hole[2]-tip[2]);lateral=float(np.linalg.norm(tip[:2]-hole[:2]))
            if depth>=.015 and lateral<=.008:
                print(f'[f7a deep_release] step {step}: jam at depth {depth:.3f} m, lateral {lateral:.3f} m ({reason[:60]}); release',flush=True)
                self.settle_history.append(dict(step=step,stage=self.stage,reason=reason,action='f7a_deep_release',depth_m=depth,lateral_m=lateral))
                return self.begin_release(step,pose)
        if len(self.jam_recoveries)>=self.MAX_JAM_RECOVERIES:
            raise ActionError('Insertion jammed at hole entry; no bounded retry left')
        index=len(self.jam_recoveries)+1
        dx,dy=self.JAM_SEARCH_M[index%len(self.JAM_SEARCH_M)]
        rot=np.asarray(self.rack['rotation']) if self.rack is not None else np.eye(3)
        offset=rot@np.array([dx,dy,0.]);source='fixed_search_pattern'
        lean=self.cap_lean_direction()
        if lean is not None:
            offset=.0025*lean;source='wrist_cap_lean_direction'
        self.lateral_offset=offset
        self.jam_recoveries.append(dict(step=step,reason=reason,measured_z=float(pose[2]),
            lateral_offset_rack_m=[dx,dy],lateral_offset_world_m=offset.tolist(),offset_source=source,
            action='lift_to_entry_and_realign',descent_authorized=False,baseline_reset=False))
        self.insert_stalls=0;self.insert_watch=None;self.settle_consecutive=0
        self.held.retention_misses=0
        self.stage='above_hole';self.rack_wait_started=None
        return self.command(pose,np.r_[pose[:3]+[0,0,.03],self.insertion_q],'recover')

    def cap_lean_direction(self):
        """Horizontal world direction of the wrist-cap displacement, or None."""
        from .camera_geometry import nominal_cameras
        e=self.evidence or {};ret=e.get('wrist_cap_retention') or {}
        current=(ret.get('top_geometry') or {}).get('current') or ret.get('current')
        base=getattr(self.held.retention,'base',None)
        if not isinstance(current,dict) or 'center' not in current or not isinstance(base,dict):return None
        shift=np.array(current['center'],float)-np.array(base['center'],float)
        if np.linalg.norm(shift)<6.:return None
        obs=getattr(self,'_last_obs',None)
        if obs is None:return None
        cam=nominal_cameras(obs['state'])['cam_left_wrist'];r=cam['camera_to_world'][:3,:3]
        world=r@np.array([shift[0],shift[1],0.]);world[2]=0.
        norm=float(np.linalg.norm(world))
        return world/norm if norm>1e-9 else None

    def can_unload_contact(self,step):
        """Fresh visible cap/body and stable closed fingers permit only up."""
        e=self.evidence or {};retained=e.get('wrist_cap_retention',{});current=retained.get('current') or {}
        dimensions=np.array(retained.get('dimension_ratios',[]))
        return bool(e.get('step')==step and self.held.grasp_confirmed_step is not None
            and e.get('axis',[0,0,0])[2]>=.97 and e.get('tip_age_steps',999)<=120
            and e.get('wrist_body_support',{}).get('supported')
            and (e.get('cap_supported') or e.get('current_projected_tip_body_support'))
            and e.get('transport_propagation',{}).get('opening_stable')
            and retained.get('method')=='sam2_full_cap' and current.get('observation_id')==str(step)
            and current.get('score',0)>=.9 and .7<=retained.get('area_ratio',0)<=1.3
            and dimensions.shape==(2,) and np.all((dimensions>.8)&(dimensions<1.2))
            and retained.get('mask_iou',0)>=.75)

    def recover_held_view(self,obs,step,pose):
        """Bounded roll about held tube axis, never descent/release or fresh3D.

        Current wrist retention AND head body samples support only this small
        viewing action. Ordinary motion resumes only after observe() passes.
        """
        from .camera_geometry import nominal_cameras,project
        rot=rotation(pose[3:]);center=pose[:3]+rot@TCP_OFFSET
        tip=np.array(self.evidence['tip']);cam=nominal_cameras(obs['state'])['cam_head']
        axis=np.array(self.evidence['axis']);axis/=np.linalg.norm(axis)
        candidates=[]
        signs=([1 if self.view_recoveries[0]['angle_degrees']>0 else -1] if self.view_recoveries else [-1,1])
        for sign in signs:
            angle=sign*math.radians(15)
            turn=rotation(np.r_[math.cos(angle/2),axis*math.sin(angle/2)])
            newrot=turn@rot;newtip=center+turn@(tip-center)
            wrist=center-newrot@TCP_OFFSET
            pixels,depth=project(cam,[newtip,newtip+.03*axis,wrist])
            if min(depth)>0:
                candidates.append((float(min(np.linalg.norm(pixels[0]-pixels[2]),np.linalg.norm(pixels[1]-pixels[2]))),sign,newrot))
        if not candidates:raise ActionError('No visible bounded held-view recovery')
        separation,sign,newrot=max(candidates,key=lambda c:c[0])
        self.view_recoveries.append(dict(step=step,kind='current_wrist_retained_roll_about_tube_axis',
            angle_degrees=sign*15,axis_world=axis.tolist(),tip_observed_step=self.held.last_tip_step,
            predicted_body_wrist_separation_px=separation,evidence=self.evidence,
            insertion_authorized=False,release_authorized=False))
        target=np.r_[center-newrot@TCP_OFFSET,quaternion(newrot)]
        return self.command(pose,target,'recover')

    def _proposal(self,obs,step,pose,home):
        def reached(target,tolerance=.005):
            return np.linalg.norm(pose[:3]-target[:3])<tolerance and abs(quat(pose[3:])@quat(target[3:]))>math.cos(math.radians(2)/2)
        if self.stage in ('release','open_after_retreat'):
            desired=self.retreat_opening if self.stage=='release' else 1.
            observed=float(obs['state']['left_ee_joint_state'][0]);self.release_checks+=1
            if abs(observed-desired)>.04:
                if self.release_checks>4:raise ActionError('Release opening did not converge; no retreat authorized')
                return dict(skill='gripper',arm='left',phase='release',gripper=desired,steps=4)
            self.release_checks=0
            if self.stage=='release':
                self.release_confirmed_step=step;self.stage='retreat'
            else:self.stage='home' if self.return_home else 'done'
            if self.stage=='done':return dict(skill='hold',arm='left',phase='done',steps=1)
        if self.stage=='retreat':
            if not reached(self.target):return self.command(pose,self.target,'retreat',self.retreat_opening)
            if self.retreat_opening<1:
                self.retreat_opening=1.
                self.stage='open_after_retreat'
                return dict(skill='gripper',arm='left',phase='release',gripper=1.,steps=4)
            if not self.return_home:
                self.stage='done';return dict(skill='hold',arm='left',phase='done',steps=1)
            self.stage='home'
        if self.stage=='home':
            if not reached(home):return self.command(pose,home,'retreat',1)
            self.stage='done';return dict(skill='hold',arm='left',phase='done',steps=25)
        prev_tip=(self.evidence or {}).get('tip')
        in_hole=bool(self.stage=='insert' and self.rack is not None and prev_tip is not None
                     and prev_tip[2]<float(np.asarray(self.rack['holes'][self.hole_index])[2])-.005)
        tip,axis=(self.held.observe(obs,step,inserting=True,in_hole=True) if in_hole
                  else self.held.observe(obs,step,inserting=self.stage in ('insert','release')))
        self.settle_consecutive=0
        self.evidence=self.held.context()
        if self.stage=='extra_lift':
            if self.target is None:
                self.target=np.r_[pose[:3]+[0,0,.06],pose[3:]];self.lift_start_z=float(pose[2]);self.lift_watch=None;self.lift_stalls=0
                tcp=pose[:3]+rotation(pose[3:])@TCP_OFFSET
                dxy,ctx=staging_translation(self.arm,tcp[:2],[],None)
                if ctx.get('case')=='extension':
                    self.pre_lift_pull_in=dict(step=step,dxy_m=[float(dxy[0]),float(dxy[1])],start_xy=[float(pose[0]),float(pose[1])],**{k:v for k,v in ctx.items() if k!='case'})
                    self.target[:2]=self.target[:2]+dxy
            if self.pre_lift_pull_in is not None and not self.pre_lift_pull_in.get('done'):
                goal=np.r_[np.asarray(self.pre_lift_pull_in['start_xy'])+self.pre_lift_pull_in['dxy_m'],pose[2],pose[3:]]
                if not reached(goal):return self.command(pose,goal,'align')
                self.pre_lift_pull_in['done']=True;self.lift_start_z=float(pose[2]);self.lift_watch=None;self.lift_stalls=0
            if not reached(self.target):
                if self.lift_watch is not None and step>self.lift_watch['step']:
                    self.lift_stalls=self.lift_stalls+1 if float(pose[2]-self.lift_watch['z'])<.001 else 0
                if self.evidence is None:self.evidence={}
                if self.lift_stalls>=2 and float(pose[2]-self.lift_start_z)>=.03:
                    self.extra_lift_note=dict(step=step,achieved_m=float(pose[2]-self.lift_start_z),reason='wrist stopped rising; reach limit')
                    self.evidence['extra_lift_shortened']=self.extra_lift_note
                else:
                    self.lift_watch=dict(step=step,z=float(pose[2]))
                    return self.command(pose,self.target,'align')
            self.stage='stage';self.target=None
        if self.stage=='stage':
            if self.evidence is None:self.evidence={}
            if self.staging is None:
                tcp=pose[:3]+rotation(pose[3:])@TCP_OFFSET
                offsets=self.upright_wrist_offsets(pose,axis)
                dxy,ctx=staging_translation(self.arm,tcp[:2],offsets,self.rack['holes'] if self.rack is not None else None,axis_xy=axis[:2],
                    r_min=STAGE_R_MIN if self.neighbor_release else STAGE_R_MIN_OUTER)
                self.staging=dict(step=step,dxy_m=[float(dxy[0]),float(dxy[1])],dy_m=float(dxy[1]),start_xy=[float(pose[0]),float(pose[1])],**ctx)
                self.evidence['fold_staging']=self.staging
            if np.linalg.norm(self.staging['dxy_m'])>0:
                goal=np.r_[np.asarray(self.staging['start_xy'])+self.staging['dxy_m'],pose[2],pose[3:]]
                if not reached(goal):return self.command(pose,goal,'align')
            self.stage='upright';self.target=None
        if self.stage=='upright':
            if self.compact_transport:
                import importlib
                TransportRoute=importlib.import_module('pg_ersi.transport_route').TransportRoute
                if not self.transport_attempted:
                    self.transport_attempted=True
                    try:
                        self.transport_route=TransportRoute(pose,tip,axis,self.rack,self.hole_index,step,reference=self.reference)
                        self.transport_events.append(dict(step=step,status='planned',route=self.transport_route.context()))
                    except ActionError as exc:
                        self.transport_events.append(dict(step=step,status='rejected',reason=str(exc)));raise
                if self.transport_route is not None:
                    try:
                        action=self.transport_route.next(pose,tip,axis,step,self.rack)
                        if action is not None:return action
                        self.transport_events.append(dict(step=step,status='completed'))
                    except ActionError as exc:
                        self.transport_events.append(dict(step=step,status='rejected',reason=str(exc)));raise
                    self.transport_route=None
            angle=math.acos(float(np.clip(axis[2],-1,1)))
            if angle>math.radians(.4):
                rot=rotation(pose[3:]);center=pose[:3]+rot@TCP_OFFSET
                carried=np.zeros(3)
                if not self.upright_staging_failed:
                    try:
                        outward,up,margin,pair,feasible=plan_upright_staging(self.arm,
                            obs['state']['left_arm_joint_state'],center,rot,axis)
                    except Exception as exc:
                        self.upright_staging_failed=f'{type(exc).__name__}: {exc}'
                        if self.evidence is not None:self.evidence['upright_staging_failed']=self.upright_staging_failed
                        outward=up=0.;feasible=False
                    if feasible and (outward>1e-6 or up>1e-6):
                        radial=center[:2]-np.asarray(BASE_XY[self.arm]);norm=np.linalg.norm(radial)
                        if norm>1e-9:carried[:2]=radial/norm*outward
                        carried[2]=up
                        self.upright_staging=dict(step=step,outward_m=float(outward),up_m=float(up),
                            worst_margin=float(margin),pair=list(pair or []))
                        if self.evidence is not None:self.evidence['upright_staging']=self.upright_staging
                if angle>math.radians(self.SWING_BLEND_DEG):
                    cross=np.cross(axis,[0.,0.,1.]);cross/=np.linalg.norm(cross);increment=min(angle,math.radians(12))
                    n=cross;self.upright_mode='swing'
                else:
                    goal=self.upright_goal_rotation(pose,axis);rel=goal@rot.T
                    total=math.acos(float(np.clip((np.trace(rel)-1)/2,-1,1)))
                    if total>1e-6:
                        n=np.array([rel[2,1]-rel[1,2],rel[0,2]-rel[2,0],rel[1,0]-rel[0,1]]);n/=np.linalg.norm(n)
                    else:n=np.array([0.,0.,1.])
                    increment=min(total,math.radians(12));self.upright_mode='blend'
                dq=np.r_[math.cos(increment/2),n*math.sin(increment/2)]
                newrot=rotation(dq)@rot
                center=center+carried
                wrist=center-newrot@TCP_OFFSET
                tip_z=float((center+rotation(dq)@(np.asarray(tip)-center))[2]);floor=self.table_z+self.TIP_FLOOR_MARGIN_M
                if tip_z<floor:
                    wrist=wrist+[0,0,floor-tip_z]
                    self.tip_floor_lifts.append(dict(step=step,raised_m=float(floor-tip_z),predicted_tip_z=tip_z));del self.tip_floor_lifts[:-8]
                return self.command(pose,np.r_[wrist,quaternion(newrot)],'align')
            if self.rack is not None:
                rot=rotation(pose[3:]);yaw=math.atan2(rot[1,0],rot[0,0])
                delta=(self.reference.yaw(self.rack)-yaw+math.pi)%(2*math.pi)-math.pi
                if abs(delta)>math.radians(3):
                    increment=float(np.clip(delta,-math.radians(12),math.radians(12)))
                    newrot=rotation([math.cos(increment/2),0,0,math.sin(increment/2)])@rot
                    center=pose[:3]+rot@TCP_OFFSET
                    return self.command(pose,np.r_[center-newrot@TCP_OFFSET,quaternion(newrot)],'align')
                self.yaw_reference_step=step
            self.insertion_q=pose[3:].copy();self.stage='above_hole'
            self.held.phase_rebase(obs,step,'upright_rotation_complete')
        if self.stage=='above_hole':
            if self.neighbor_release:
                try:
                    tip=self.held.refine_upright_cap_x(obs,tip,axis);self.cap_x_step=step
                except ActionError as exc:
                    if (self.cap_x_step is None or step-self.cap_x_step>40
                            or not self.evidence.get('wrist_cap_retention',{}).get('supported')):
                        if not switch('soft_capx'):raise
                        if not self.soft_capx_logged:
                            self.soft_capx_logged=True;print(f'[soft_capx] step {step}: {exc}; keep kinematic cap x',flush=True)
                        self.evidence['cap_x_refinement']=dict(source='soft_capx_kinematic',reason=str(exc))
                    else:
                        self.evidence['cap_x_refinement']=dict(source='dated_RGB_cap_x_with_current_wrist_retention',
                            observed_step=self.cap_x_step,age_steps=step-self.cap_x_step)
            try:
                fresh=self.rack_locator(obs,self.rack)
                if self.rack is not None and np.linalg.norm(np.array(fresh['holes'][self.hole_index])-self.rack['holes'][self.hole_index])>.008:
                    raise ActionError('Rack localization jumped')
                self.rack=fresh;self.rack_step=step
                self.rack_wait_started=None
            except ActionError:
                if self.rack is None or step-self.rack_step>80:raise
            desired=self.reference.target(self.rack,'above_hole')+self.lateral_offset
            if getattr(self,'lip_low',False):
                desired=desired-np.array([0.,0.,self.LIP_LOW_M])
            if np.linalg.norm(desired-tip)>.003:
                target=self.clearance_target(tip,desired)
                return self.command(pose,np.r_[pose[:3]+target-tip,self.insertion_q],'align')
            self.stage='insert'
            tip,axis=self.held.observe(obs,step,inserting=True)
            self.evidence=self.held.context()
        if self.stage=='insert':
            desired=self.reference.target(self.rack,'insert',tip)+self.lateral_offset
            if axis[2]<.97:raise ActionError('Held axis no longer upright')
            delta=desired-tip
            if self.lip_slip(step,pose):
                return self.lip_recover(step,pose,'f8a lip_slip: tube sliding in the fingers at the hole lip')
            if self.insert_watch is not None and step>self.insert_watch['step']:
                measured=float(pose[2]-self.insert_watch['z'])
                self.insert_stalls=self.insert_stalls+1 if (self.insert_watch['dz']<=-.003 and measured>-.001) else 0
                if self.insert_stalls>=2:
                    return self.jam_recover(step,pose,f'measured descent {measured:.4f} m for commanded {self.insert_watch["dz"]:.4f} m')
            if np.linalg.norm(delta)<.004:
                self.stage='release';self.release_step=step
                retreat=self.reference.retreat(self.rack)
                self.target=np.r_[pose[:3]+retreat,pose[3:]]
                self.retreat_opening=self.reference.record['release_opening']
                return dict(skill='gripper',arm='left',phase='release',gripper=self.retreat_opening,steps=8)
            hole_z=float(np.asarray(self.rack['holes'][self.hole_index])[2])
            increment=.006 if tip[2]-hole_z>.008 else .004
            delta=np.clip(delta,-increment,increment)
            self.insert_watch=dict(step=step,z=float(pose[2]),dz=float(delta[2]))
            return self.command(pose,np.r_[pose[:3]+delta,self.insertion_q],'insert',limit=.012)
        raise ActionError('Unknown visual insertion stage')

    def context(self):return dict(stage=self.stage,failure=self.failure,calls=self.calls,held=self.evidence,
        transport_events=self.transport_events,transport_route=self.transport_route.context() if self.transport_route else None,
        insertion_reference=self.reference.context(),release_confirmed_step=self.release_confirmed_step,
        release_checks=self.release_checks,rack_wait_started=self.rack_wait_started,yaw_reference_step=self.yaw_reference_step,
        contact_settles=self.settle_history,
        contact_unloads=self.contact_unloads,jam_recoveries=self.jam_recoveries,lateral_offset=self.lateral_offset.tolist(),
        contact_progress=self.contact_progress_log,extra_lift_note=self.extra_lift_note,fold_staging=self.staging,upright_mode=self.upright_mode,pre_lift_pull_in=self.pre_lift_pull_in,tip_floor_lifts=self.tip_floor_lifts,
        view_recoveries=self.view_recoveries,
        cap_x_observed_step=self.cap_x_step,
        rack=self.rack,rack_observed_step=self.rack_step,release_step=self.release_step,
        limitation='Held height from kinematics; visible tip corrects lateral only. Not certified pose/force sensing.')
