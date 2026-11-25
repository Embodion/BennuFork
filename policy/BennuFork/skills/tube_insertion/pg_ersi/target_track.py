"""Observation-revalidated stereo target; cached geometry is explicitly dated.

Tracking checks image support and bounded drift. It is not an object identity
certificate, learned pose estimator, or general collision planner.
"""
import copy
import cv2
import numpy as np
from .camera_geometry import nominal_cameras,project
from .metric_tubes import locate_tubes,wrist_support
from .visual_tubes import tube_candidates
from .controller import ActionError,quat,vector,switch
from .rigid import compose_pose,rotation
from .reach import radial,corridor_offset_for_reach,lean_rotation,clip_radial,VIEW_LOWER_R,VIEW_R_MAX,GRASP_DISTANCE


def partial_head_support(obs,candidate):
    """Current cap and a single white body component support OPEN approach only.

    No new3D estimate is manufactured from this partial silhouette.
    """
    tip=np.array(candidate['position']);axis=np.array(candidate['axis_world'])
    uv,depth=project(nominal_cameras(obs['state'])['cam_head'],
        [tip+d*axis for d in (.03,.05,.07,.09)]+[candidate['cap_surface_position']])
    if min(depth)<=0 or not np.isfinite(uv).all():return False
    hsv=cv2.cvtColor(obs['vision']['cam_head']['color'],cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([0,0,155]),np.array([179,75,255]))
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask);ids=[]
    for x,y in np.rint(uv[:-1]).astype(int):
        if not (3<=x<637 and 3<=y<477):continue
        area=labels[y-2:y+3,x-2:x+3];values,counts=np.unique(area[area>0],return_counts=True)
        if len(values):ids.append(int(values[np.argmax(counts)]))
    supported=[i for i in set(ids) if ids.count(i)>=3 and 150<stats[i,4]<1800]
    x,y=np.rint(uv[-1]).astype(int)
    if not (5<=x<635 and 5<=y<475):return False
    patch=hsv[y-4:y+5,x-4:x+5]
    cap=float(((patch[:,:,0]>=8)&(patch[:,:,0]<=35)&(patch[:,:,1]>=45)&(patch[:,:,2]>=130)).mean())
    return len(supported)==1 and cap>=.45


def visible_head_tip(obs,candidate):
    """Validate visible tip/body when fingers obscure the cap near closure."""
    tip=np.array(candidate['position']);axis=np.array(candidate['axis_world'])
    uv,depth=project(nominal_cameras(obs['state'])['cam_head'],
        [tip+d*axis for d in (0,.005,.015,.03,.045,.06)])
    if min(depth)<=0 or not np.isfinite(uv).all():return None
    hsv=cv2.cvtColor(obs['vision']['cam_head']['color'],cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([0,0,170]),np.array([179,65,255]))
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask);ids=[]
    for x,y in np.rint(uv[1:]).astype(int):
        if not (3<=x<637 and 3<=y<477):continue
        area=labels[y-2:y+3,x-2:x+3];values,counts=np.unique(area[area>0],return_counts=True)
        if len(values):ids.append(int(values[np.argmax(counts)]))
    matches=[i for i in set(ids) if ids.count(i)>=3 and 150<stats[i,4]<1800]
    if len(matches)!=1:return None
    i=matches[0];ys,xs=np.where(labels==i);points=np.c_[xs,ys]
    direction=uv[-1]-uv[0];direction/=max(np.linalg.norm(direction),1e-8)
    along=points@direction;pixel=points[along<=np.quantile(along,.025)].mean(axis=0)
    residual=float(np.linalg.norm(pixel-uv[0]))
    if residual>3:return None
    x,y,w,h,_=stats[i]
    return dict(tip_pixel=pixel.tolist(),residual_px=residual,
        box=[max(0,x-2)/640,max(0,y-2)/480,min(640,x+w+2)/640,min(480,y+h+2)/480])


def body_silhouette_support(obs,candidate,stations=(.015,.03,.045,.06)):
    tip=np.array(candidate['position']);axis=np.array(candidate['axis_world'])
    cam=nominal_cameras(obs['state'])['cam_head']
    uv,depth=project(cam,[tip+d*axis for d in stations]+[tip,tip+.06*axis,candidate['cap_surface_position']])
    if min(depth)<=0 or not np.isfinite(uv).all():return None
    hsv=cv2.cvtColor(obs['vision']['cam_head']['color'],cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([0,0,170]),np.array([179,65,255]))>0
    along=uv[-2]-uv[-3];along/=max(np.linalg.norm(along),1e-8);lateral=np.array([-along[1],along[0]])
    widths=[]
    for u in uv[:len(stations)]:
        runs=[]
        for sign in (1,-1):
            k=0
            while k<40:
                x,y=np.rint(u+sign*k*lateral).astype(int)
                if not (0<=x<640 and 0<=y<480) or not mask[y,x]:break
                k+=1
            runs.append(k)
        widths.append((runs[0]+runs[1],abs(runs[0]-runs[1])))
    ok=sum(1 for w,a in widths if 9<=w<=24 and a<=5)
    x,y=np.rint(uv[-1]).astype(int)
    if not (5<=x<635 and 5<=y<475):return None
    patch=hsv[y-4:y+5,x-4:x+5]
    cap=float(((patch[:,:,0]>=8)&(patch[:,:,0]<=35)&(patch[:,:,1]>=45)&(patch[:,:,2]>=130)).mean())
    if ok<len(stations)-1 or cap<.3:return None
    return dict(widths_px=[w for w,_ in widths],asymmetry_px=[a for _,a in widths],stations_ok=ok,cap_fraction=cap)


REACHABLE_ABS_X=.50
TRANSIT_LIMIT=.08
PRECISION_LIMIT=.04


class TargetTrack:
    DEFAULT_VIEW_HEIGHT=.245
    MIN_VIEW_HEIGHT=.19

    def __init__(self,candidate,step,compact=False,approach_side=0,arm='left',grasp_distance=GRASP_DISTANCE,lean_deg=0.):
        self.candidate=copy.deepcopy(candidate);self.stereo_step=step
        self.last_step=step;self.pregrasp_reached=False;self.descending=False
        self.evidence=None;self.recovery_requests=0
        self.compact=compact;self.arm=arm
        self.grasp_distance=float(grasp_distance);self.lean_deg=float(lean_deg)
        self.approach_side=approach_side;self.corridor_reached=False
        self.corridor_offset=.12
        self.motion_watch=None;self.stalled_chunks=0;self.motion_recoveries=[];self.raise_stalls=0;self.raise_stall=bool(switch("raise_stall"));self.raise_count=0
        self.axis_refinements=[];self.view_height=self.DEFAULT_VIEW_HEIGHT
        try:
            grasp=np.asarray(candidate['position'][:2])+self.grasp_distance*np.asarray(candidate['axis_world'][:2])
            if radial(arm,grasp)>VIEW_LOWER_R:self.view_height=self.MIN_VIEW_HEIGHT;self.view_height_source='reach_limited_from_start'
            else:self.view_height_source='default'
        except (KeyError,TypeError):self.view_height_source='default'

    def check_motion_progress(self,current,step):
        """Detect failed execution from legal proprioception at chunk boundaries."""
        previous=self.motion_watch
        if previous is None or step<=previous['step']:return
        translation=float(np.linalg.norm(current[:3]-previous['pose'][:3]))
        angle=float(np.rad2deg(2*np.arccos(np.clip(abs(quat(current[3:])@quat(previous['pose'][3:])),0,1))))
        error=float(np.linalg.norm(current[:3]-previous['target'][:3]))
        stalled=translation<.0005 and angle<.3 and error>.008
        self.stalled_chunks=self.stalled_chunks+1 if stalled else 0
        if self.stalled_chunks<3:return
        if previous['stage']=='side_corridor_for_visibility' and self.corridor_offset>0:
            old=self.corridor_offset;self.corridor_offset=max(0.,old-.06)
            self.motion_recoveries.append(dict(step=step,reason='three_executed_chunks_without_pose_progress',
                target_error_m=error,old_corridor_offset=old,new_corridor_offset=self.corridor_offset))
            self.stalled_chunks=0
        elif previous['stage'] in ('translate_above_target','turn_above_target','side_corridor_for_visibility') and self.view_height>self.MIN_VIEW_HEIGHT+1e-9:
            old=self.view_height;self.view_height=max(self.MIN_VIEW_HEIGHT,old-.03)
            self.motion_recoveries.append(dict(step=step,reason='three_executed_chunks_without_pose_progress_at_viewing_height',
                target_error_m=error,old_view_height_m=old,new_view_height_m=self.view_height))
            self.stalled_chunks=0
        else:raise ActionError('Approach execution stalled; no remaining bounded route alternative')

    def observe(self,obs,step):
        if type(step) is not int or step<self.last_step:raise ActionError('Nonmonotonic target observation')
        self.last_step=step
        c=self.candidate;cam=nominal_cameras(obs['state'])['cam_head']
        uv,depth=project(cam,[c['position'],c['cap_surface_position']])
        matches=[]
        for head in tube_candidates(obs['vision']['cam_head']['color']):
            residual=[float(np.linalg.norm(np.array(head[k])-uv[i])) for i,k in enumerate(('tip_pixel','cap_center_pixel'))]
            if max(residual)<=6.:matches.append((head,residual))
        head_ok=len(matches)==1 and bool(np.all(depth>0))
        partial_ok=self.compact and not head_ok and partial_head_support(obs,c)
        tip_support=visible_head_tip(obs,c) if self.compact and not head_ok else None
        body_support=body_silhouette_support(obs,c) if self.compact and self.descending and not head_ok and tip_support is None else None
        stereo=locate_tubes(obs);consistent=[];agreeing_fallback=[]
        for fresh in stereo['candidates']:
            distance=float(np.linalg.norm(np.array(fresh['position'])-c['position']))
            angle=float(np.rad2deg(np.arccos(np.clip(np.dot(fresh['axis_world'],c['axis_world']),-1,1))))
            agrees=distance<=.015 and angle<=8.
            if fresh.get('axis_source','stereo_cap_centroid')!='stereo_cap_centroid' and (c.get('precision_ready') or not fresh.get('precision_ready')):
                if agrees and fresh.get('precision_ready'):agreeing_fallback.append(fresh)
                continue
            if agrees:consistent.append(fresh)
        refreshed=False;redated=False
        if head_ok and len(consistent)==1:
            self.candidate=copy.deepcopy(consistent[0]);self.stereo_step=step;c=self.candidate;refreshed=True
        elif head_ok and len(agreeing_fallback)==1 and c.get('precision_ready'):
            self.stereo_step=step;redated=True
            self.redatings=getattr(self,'redatings',[])+[dict(step=step,source='current_two_view_tip_agreement',
                distance_m=float(np.linalg.norm(np.array(agreeing_fallback[0]['position'])-c['position'])))]
            del self.redatings[:-8]
        elif (head_ok or partial_ok or tip_support is not None) and switch('track_upgrade') and (not c.get('precision_ready') or step-self.stereo_step>self.DESCENT_AGE_STEPS//2):
            near=[f for f in stereo['candidates'] if f.get('precision_ready')
                  and float(np.linalg.norm(np.array(f['position'])-c['position']))<=.04
                  and float(np.rad2deg(np.arccos(np.clip(np.dot(f['axis_world'],c['axis_world']),-1,1))))<=15.]
            if len(near)==1:
                self.upgrades=getattr(self,'upgrades',[])+[dict(step=step,source='f7a_track_upgrade_precise_current_stereo',
                    distance_m=float(np.linalg.norm(np.array(near[0]['position'])-c['position'])),axis_source=near[0].get('axis_source'))]
                print(f'[f7a track_upgrade] step {step} arm {self.arm} moved {self.upgrades[-1]["distance_m"]:.3f} m',flush=True)
                self.candidate=copy.deepcopy(near[0]);self.stereo_step=step;c=self.candidate;refreshed=True
        wrist=wrist_support(obs,c['position'],c['axis_world'],c['cap_surface_position'],observation_id=step)
        refinement=None
        shape=wrist.get('cap_shape') or {}
        displaced=next((d for d in (shape,shape.get('color_shape_failure') or {}) if str(d.get('reason','')).startswith('Cap displaced')),None)
        if wrist['status']!='supported' and displaced is not None:
            refined=self.refine_axis_from_wrist_cap(obs,c,displaced)
            if refined is not None:
                check=wrist_support(obs,refined['position'],refined['axis_world'],refined['cap_surface_position'],observation_id=step)
                if check['status']=='supported':
                    self.candidate.update(axis_world=refined['axis_world'],cap_surface_position=refined['cap_surface_position'],
                        axis_refined_step=step,axis_refinement_degrees=refined['degrees'])
                    c=self.candidate;wrist=check;refinement=refined
                    self.axis_refinements.append(dict(step=step,degrees=refined['degrees'],source='current_wrist_cap_ellipse_ray_at_tracked_cap_height'))
        age=step-self.stereo_step
        self.evidence=dict(observed_step=step,last_stereo_step=self.stereo_step,stereo_age_steps=age,
            geometry_source='current_stereo' if refreshed else ('precise_stereo_redated_by_current_two_view_tip' if redated else ('cached_stereo_revalidated_against_current_tip_RGB' if tip_support is not None else ('cached_stereo_revalidated_against_current_body_silhouette' if body_support is not None else ('cached_stereo_revalidated_against_current_partial_RGB' if partial_ok else ('cached_stereo_revalidated_against_current_RGB' if head_ok else 'cached_stereo_without_head_support'))))),
            head_supported=head_ok or partial_ok or tip_support is not None or body_support is not None,full_head_supported=head_ok,
            partial_head_supported=partial_ok,head_matches=len(matches),
            visible_tip_support=tip_support,body_silhouette_support=body_support,elbow_bend_deg=self.elbow_bend(obs),
            head_residual_pixels=matches[0][1] if len(matches)==1 else None,
            head_box=(np.array(matches[0][0]['box_xyxy'])/[640,480,640,480]).tolist() if head_ok else (tip_support['box'] if tip_support else None),
            wrist=wrist,precision_ready=c['precision_ready'],axis_refinement=refinement,
            approach_allowed=bool((head_ok or partial_ok or tip_support is not None or body_support is not None) and age<=140),
            descent_allowed=bool((head_ok or tip_support is not None or body_support is not None) and wrist['status']=='supported' and c['precision_ready']
                                 and age<=(self.DESCENT_AGE_CONTINUING if self.descending else self.DESCENT_AGE_STEPS)))
        return self.evidence

    MAX_AXIS_REFINEMENT_DEG=8.

    def elbow_bend(self,obs):
        """Signed elbow bend of the active arm from its reported joints (log only)."""
        try:
            from .arm_kinematics import elbow_bend_deg
            return round(elbow_bend_deg(self.arm,obs['state']['left_arm_joint_state']),1)
        except Exception:return None
    DESCENT_AGE_STEPS=40
    DESCENT_AGE_CONTINUING=80

    def refine_axis_from_wrist_cap(self,obs,c,shape):
        """Bearing of the tube from the CURRENT wrist cap ellipse centre.

        The stereo cap landmark can carry a 2-4 deg bearing error when it came
        from a single-camera ray. Near the grasp the wrist camera looks down
        on the cap top; its ray at the tracked cap-surface height locates the
        cap laterally to a few millimetres. Position, timestamp and precision
        are untouched: only the horizontal bearing is corrected, by at most
        MAX_AXIS_REFINEMENT_DEG, and the unchanged wrist support check must
        then pass before the refinement is accepted.
        """
        pixel=shape.get('cap_center_px')
        if pixel is None:return None
        cam=nominal_cameras(obs['state'])['cam_left_wrist']
        tip=np.array(c['position']);surface=np.array(c['cap_surface_position'])
        ray=cam['camera_to_world'][:3,:3]@np.linalg.solve(cam['K'],np.r_[pixel,1.]);origin=cam['camera_to_world'][:3,3]
        if abs(ray[2])<.1:return None
        hit=origin+ray*((surface[2]-origin[2])/ray[2])
        delta=hit-tip;delta[2]=0;length=float(np.linalg.norm(delta))
        if not .07<=length<=.17:return None
        axis=delta/length;old=np.array(c['axis_world'])
        degrees=float(np.degrees(np.arccos(np.clip(axis@old,-1,1))))
        if degrees>self.MAX_AXIS_REFINEMENT_DEG:return None
        new_surface=tip+axis*float(np.linalg.norm((surface-tip)[:2]));new_surface[2]=surface[2]
        return dict(position=c['position'],axis_world=axis.tolist(),cap_surface_position=new_surface.tolist(),degrees=degrees)

    def target(self,record,waypoint):
        from .grasp_reference import canonical_anchor,axis_frame
        pose=[*self.candidate['position'],*axis_frame(self.candidate['axis_world'])]
        anchor=list(canonical_anchor(record,waypoint))
        anchor[1]+=self.grasp_distance-GRASP_DISTANCE
        target=compose_pose(pose,anchor)
        tilt=record.get('approach_tilt_deg')
        if tilt and any(abs(t)>1e-9 for t in tilt):
            from .obsd_geometry import tilt_about_tcp
            target=tilt_about_tcp(target,tilt)
        if self.lean_deg:
            from .rigid import rotation,quaternion,TCP_OFFSET
            R=rotation(target[3:]);tcp=np.asarray(target[:3])+R@TCP_OFFSET
            Rl=lean_rotation(self.arm,tcp[:2],R,self.lean_deg)
            target=np.r_[tcp-Rl@TCP_OFFSET,quaternion(Rl)].tolist()
        return target

    def motion(self,record,obs,step,waypoint,steps):
        from .grasp_reference import ReferenceAlignment
        if waypoint not in ('pregrasp','grasp','reacquire'):raise ActionError('Tracked waypoint must be pregrasp, grasp, or reacquire')
        if type(steps) is not int or not 1<=steps<=25:raise ActionError('steps must be1..25')
        e=self.observe(obs,step)
        if not e['approach_allowed']:raise ActionError('Tracked target not supported by current head RGB or stereo expired; hold and relocalize')
        current=vector(obs['state']['left_ee_pose'],7)
        if waypoint!='grasp':self.check_motion_progress(current,step)
        pre=self.target(record,'pregrasp');target=pre
        if waypoint=='grasp':
            if not e['descent_allowed']:raise ActionError('Descent needs current head/wrist support and recent precise stereo')
            if not self.pregrasp_reached:
                ReferenceAlignment.require_reached(obs,pre,'Reach tracked pregrasp before descent')
                self.pregrasp_reached=True
            self.descending=True;target=self.target(record,'grasp');stage='descend'
            if switch('narrow_descent'):target,stage=self.narrow_check(current,target,stage,step)
        else:
            if self.descending and waypoint!='reacquire':raise ActionError('Use reacquire to leave an unfinished descent')
            if waypoint=='reacquire':
                self.recovery_requests+=1;self.descending=False;self.pregrasp_reached=False
                if self.recovery_requests>8:raise ActionError('View recovery limit reached; hold for review')
            safe_z=float(self.candidate['position'][2]+self.view_height)
            previous=self.motion_watch
            if (previous is not None and previous['stage']=='raise_for_view' and step>previous['step']
                    and (float(np.linalg.norm(current[:3]-previous['pose'][:3]))<.0005
                         or (self.raise_stall and float(current[2]-previous['pose'][2])<.001))):
                self.raise_stalls+=1
                if self.raise_stalls>=2 and float(current[2]-self.candidate['position'][2])>=self.MIN_VIEW_HEIGHT:
                    self.view_height=float(current[2]-self.candidate['position'][2]);safe_z=float(current[2])
                    self.motion_recoveries.append(dict(step=step,reason='raise_for_view_stalled_accept_achieved_height',view_height_m=self.view_height))
                    self.raise_stalls=0
            elif previous is None or previous['stage']!='raise_for_view':self.raise_stalls=0
            pass_z=min(float(current[2]),safe_z)
            r_pass=max(VIEW_R_MAX,radial(self.arm,pre[:2]))
            angle=float(np.rad2deg(2*np.arccos(np.clip(abs(np.dot(quat(current[3:]),quat(pre[3:]))),0,1))))
            lateral=float(np.linalg.norm(current[:2]-pre[:2]))
            if self.approach_side and abs(current[1]-pre[1])<.03:self.corridor_reached=True
            if angle>3. or lateral>.008:
                if (self.raise_stall and current[2]<safe_z-.003 and self.raise_count>=3
                        and float(current[2]-self.candidate['position'][2])>=self.MIN_VIEW_HEIGHT):
                    self.view_height=float(current[2]-self.candidate['position'][2]);safe_z=float(current[2]);pass_z=safe_z
                    self.raise_count=0
                    self.motion_recoveries.append(dict(step=step,reason='raise_for_view_alternating_accept_achieved_height',view_height_m=self.view_height))
                if current[2]<safe_z-.003:
                    if self.raise_stall:self.raise_count+=1
                    target=[*current[:2],safe_z,*current[3:]];stage='raise_for_view'
                elif angle>3.:
                    xy=([self.corridor_x(pre),current[1]] if self.approach_side and not self.corridor_reached else (pre[:2] if self.compact else current[:2]))
                    target=[*clip_radial(self.arm,xy,r_pass),pass_z,*pre[3:]];stage='turn_above_target'
                elif self.approach_side and not self.corridor_reached:
                    x=self.corridor_x(pre)
                    y=current[1] if abs(current[0]-x)>.008 else pre[1]
                    target=[*clip_radial(self.arm,[x,y],r_pass),pass_z,*pre[3:]];stage='side_corridor_for_visibility'
                else:
                    target=[*clip_radial(self.arm,pre[:2],r_pass),pass_z,*pre[3:]];stage='translate_above_target'
            else:
                target=pre;stage='lower_to_pregrasp'
                if np.linalg.norm(current[:3]-pre[:3])<=.008:self.pregrasp_reached=True
        approach=rotation(target[3:])[:,0]
        if waypoint=='grasp' and -approach[2]<np.cos(np.deg2rad(20)):raise ActionError('Tracked grasp must be top-down')
        delta=np.array(target[:3])-current[:3]
        limit=TRANSIT_LIMIT if stage in ('raise_for_view','turn_above_target','side_corridor_for_visibility','translate_above_target') else PRECISION_LIMIT
        if np.linalg.norm(delta)>limit:delta*=limit/np.linalg.norm(delta)
        self.evidence.update(motion_stage=stage,requested_waypoint=waypoint,target_wrist_pose=target,
            pregrasp_reached=self.pregrasp_reached,
            clearance_note='Nominal TCP sweep bound, not whole-arm collision clearance')
        self.motion_watch=dict(step=step,pose=current.copy(),target=np.array(target),stage=stage)
        narrow=getattr(self,'narrow',None)
        return dict(skill='move_delta',arm='left',phase='approach',gripper=self.NARROW_OPENING if narrow else 1.,steps=steps,
            tags=['precision_descent'] if waypoint=='grasp' else [],
            delta_xyz=delta.tolist(),target_quaternion=target[3:],**({'narrow_open':True} if narrow else {}))

    NARROW_OPENING=.42

    def narrow_check(self,current,target,stage,step):
        log=self.__dict__.setdefault('descent_z',[]);log.append(float(current[2]))
        narrow=getattr(self,'narrow',None)
        if narrow is None and len(log)>=5 and log[-5]-log[-1]<.003 and current[2]>target[2]+.005:
            narrow=self.narrow=dict(step=step,z=float(current[2]),lifted=False)
            print(f'[f7a narrow_descent] step {step} arm {self.arm}: descent stalled at z={current[2]:.3f} (grasp z {target[2]:.3f}); lift and re-descend part-open',flush=True)
        if narrow is not None and not narrow['lifted']:
            if current[2]<narrow['z']+.025:return [*current[:2],narrow['z']+.03,*target[3:]],'narrow_lift'
            narrow['lifted']=True
        return target,stage

    def corridor_x(self,pre):
        """Outboard viewing corridor, clipped to the arm's measured reach.

        The bound is radial from the arm base (reach.py), so a corridor that
        would leave the viewing envelope is shortened rather than attempted;
        the previous fixed |x| bound let far tubes burn three stalled chunks.
        """
        offset=corridor_offset_for_reach(self.arm,pre[:2],self.approach_side,self.corridor_offset)
        x=pre[0]+self.approach_side*offset
        bound=self.approach_side*REACHABLE_ABS_X
        if self.approach_side>0:x=min(x,max(bound,pre[0]))
        elif self.approach_side<0:x=max(x,min(bound,pre[0]))
        return float(x)

    def before_close(self,record,obs,step):
        from .grasp_reference import ReferenceAlignment
        if not self.descending:raise ActionError('Tracked descent has not been authorized')
        e=self.observe(obs,step)
        if not e['descent_allowed']:raise ActionError('Current tracking no longer supports closure')
        ReferenceAlignment.require_reached(obs,self.target(record,'grasp'),'Tracked grasp pose not reached; keep open')

    def context(self):
        return dict(last_stereo_step=self.stereo_step,candidate=self.candidate,
                    evidence=self.evidence,pregrasp_reached=self.pregrasp_reached,
                    descending=self.descending,recovery_requests=self.recovery_requests,
                    motion_recoveries=self.motion_recoveries,stalled_chunks=self.stalled_chunks,axis_refinements=self.axis_refinements,
                    corridor_offset=self.corridor_offset,view_height=self.view_height,
                    view_height_source=getattr(self,'view_height_source','default'),redatings=getattr(self,'redatings',[]),
                    arm=self.arm,grasp_distance_m=self.grasp_distance,lean_deg=self.lean_deg)
