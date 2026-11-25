import numpy as np
from .arm_view import arm_view
from .controller import ActionError,switch
from .grasp import SingleGraspGate
from .grasp_reference import ReferenceAlignment, canonical_anchor, axis_frame
from .metric_tubes import locate_tubes, wrist_support
from .target_track import TargetTrack
from .visual_probe import proposal as grasp_proposal
from .visual_insert import VisualInsertion
from .rack_vision import locate_rack
from .camera_geometry import nominal_cameras
from .rigid import compose_pose
from .visual_tubes import tube_candidates,orphan_cap_candidates
from .arm_scheduler import ArmScheduler
from .reach import grasp_distance_for_reach,grasp_plan_for_reach,clip_radial,GRASP_DISTANCE


CENTER_HOLE=2


def home_action(obs,arm,target,limit=.08):
    """Open-gripper retreat toward a stored pose; one bounded transit chunk."""
    pose=np.array(obs['state'][arm+'_ee_pose']);target=np.array(target)
    delta=target[:3]-pose[:3]
    if np.linalg.norm(delta)>limit:delta*=limit/np.linalg.norm(delta)
    return dict(skill='move_delta',arm=arm,phase='retreat',delta_xyz=delta.tolist(),
        target_quaternion=target[3:].tolist(),gripper=1.,steps=1)


class ArmInsertion:
    def __init__(self, arm, record, candidate, step, hole, grasp_distance=GRASP_DISTANCE, lean_deg=0., obsd=False, obsd_params='default'):
        self.arm=arm;self.record=record;self.hole=hole;self.calls=0;self.failure=None;self.obsd=obsd;self.obsd_params=obsd_params
        self.alignment=ReferenceAlignment(record)
        self.alignment.track=TargetTrack(candidate,step,compact=True,approach_side=1 if arm=='right' and hole==4 else 0,
                                         arm=arm,grasp_distance=grasp_distance,lean_deg=lean_deg)
        self.gate=SingleGraspGate(max_decisions=50,table_background=True,lift_steps=5);self.insertion=None
        self.open_view_recoveries=[];self.descent_reacquisitions=[];self.descent_doubt=0;self.descent_doubts=[]
        self.compact_transport=False
        self.grasp_only=False;self.grasped=False;self.close_pose=None

    def proposal(self, obs, step, home, rack, rack_step):
        view=arm_view(obs,self.arm);self.calls+=1
        try:
            if self.failure:raise ActionError(self.failure)
            if self.grasp_only and self.gate.stage=='closed' and self.close_pose is None:
                self.close_pose=list(obs['state'][self.arm+'_ee_pose'])
            if self.grasp_only and self.gate.stage=='supported':
                self.grasped=True
                return dict(skill='hold',arm=self.arm,phase='lift',steps=1)
            if self.gate.stage=='closed' and self.insertion is None:
                extra={}
                if self.obsd:
                    from .obsd_geometry import MeasuredInsertion,locate_rack_measured
                    extra=dict(reference=MeasuredInsertion(self.hole,self.arm,CENTER_HOLE,params=self.obsd_params,
                        grasp_distance=self.alignment.track.grasp_distance),rack_locator=locate_rack_measured)
                self.insertion=VisualInsertion(self.alignment.track.candidate,view,step,
                    hole_index=self.hole,return_home=False,rack=rack,arm=self.arm,**extra)
                self.insertion.rack_step=rack_step
                self.insertion.compact_transport=self.compact_transport
            action=self.gate.automatic(view,self.calls)
            if self.gate.stage in ('exhausted','unconfirmed'):
                raise ActionError('Grasp evidence failed: '+self.gate.stage)
            if self.grasp_only and self.gate.stage=='supported':
                self.grasped=True
                return dict(skill='hold',arm=self.arm,phase='lift',steps=1)
            if self.gate.stage=='supported':
                self.insertion.held.confirm_grasp(step,view)
                if self.compact_transport and self.insertion.stage in ('extra_lift','stage','upright'):
                    self.insertion.update_transport_rack(rack,rack_step,step)
                action=self.insertion.proposal(view,step,home)
                if self.insertion.failure:raise ActionError(self.insertion.failure)
            if action is None:
                action=grasp_proposal(self.alignment,view,step)
                if action['skill']=='tracked_template_move':
                    action=self.alignment.resolve_tracked(action,view,step)
                elif action['skill']=='gripper':
                    self.alignment.before_close(view,step)
                action=self.gate.constrain(action,view)
            if action['skill']=='hold' and action.get('phase')!='observe':action={**action,'steps':1}
            self.descent_doubt=0
            return {**action,'arm':self.arm}
        except (ActionError,ValueError) as exc:
            track=self.alignment.track
            fingers_open=float(view['state']['left_ee_joint_state'][0])>.95
            recoverable=(str(exc).startswith('Visual probe lost current head RGB support') or
                         str(exc).startswith('At pregrasp but precise current support unavailable'))
            if (recoverable and self.gate.stage=='approach' and not track.descending
                    and fingers_open and len(self.open_view_recoveries)<3):
                self.open_view_recoveries.append(dict(step=step,reason=str(exc),distance_m=.03,
                    source='current_proprioceptive_open_vertical_view_lift',last_stereo_step=track.stereo_step))
                return dict(skill='move_delta',arm=self.arm,phase='observe',delta_xyz=[0,0,.03],gripper=1.,steps=5)
            descent_lost=(str(exc).startswith('Current tracking no longer supports closure') or
                          str(exc).startswith('Descent needs current head/wrist support'))
            if descent_lost and self.gate.stage=='approach' and track.descending and fingers_open and self.descent_doubt<2:
                self.descent_doubt+=1
                self.descent_doubts.append(dict(step=step,reason=str(exc),action='hold_and_reobserve'))
                return dict(skill='hold',arm=self.arm,phase='observe',steps=2)
            if (descent_lost and self.gate.stage=='approach' and track.descending and fingers_open
                    and len(self.descent_reacquisitions)<2):
                self.descent_doubt=0
                try:
                    action=self.alignment.resolve_tracked(dict(skill='tracked_template_move',arm='left',phase='approach',
                        template_id=self.record['id'],waypoint='reacquire',observation_step=step,steps=1),view,step)
                    self.descent_reacquisitions.append(dict(step=step,reason=str(exc),source='bounded_open_reacquire_from_above',
                        last_stereo_step=track.stereo_step,attempt=len(self.descent_reacquisitions)+1))
                    return {**self.gate.constrain(action,view),'arm':self.arm}
                except (ActionError,ValueError) as inner:
                    exc=ActionError(str(exc)+'; reacquire refused: '+str(inner))
            self.failure=str(exc)
            return dict(skill='hold',arm=self.arm,phase='recover',steps=1)

    @property
    def done(self):return self.insertion is not None and self.insertion.stage=='done'

    def context(self):
        return dict(arm=self.arm,hole_index=self.hole,calls=self.calls,failure=self.failure,
            reference_id=self.record['id'],grasp=self.gate.context(),
            track=self.alignment.track.context(),insertion=self.insertion.context() if self.insertion else None,
            open_view_recoveries=self.open_view_recoveries,descent_reacquisitions=self.descent_reacquisitions,descent_doubts=self.descent_doubts,
            view_keys='Internal left means active arm; all coordinates remain in world frame')


class MultiInsertion:
    def __init__(self,twin_folder=None,episode=0,obsd=False,references=None,obsd_params='default'):
        self.obsd=obsd;self.obsd_params=obsd_params
        if obsd:
            from .obsd_geometry import params_of
            params_of(obsd_params)
        if obsd and references is not None:raise ValueError('obsd never uses frozen grasp templates')
        self._references=references
        self.arms={};self.wave='initialize';self.failure=None;self.rack=None;self.rack_step=None
        self.completed=[];self.plane_z=None;self.homes=None
        self.acquire_calls=0;self.acquisition=None
        self.scheduler=ArmScheduler()
        self.initial_view_moves={s:0 for s in ('left','right')};self.relay_view_shift={}
        self.initial_view_history=[];self.initial_view_hypothesis={}
        self.outer_order='parallel';self.started_arms=set()
        self.advisor_enabled=False
        self.remaining_hint=None;self.remaining_history=[];self.blind_view_lifts=0
        self.parked_calls=0;self.parked_view_lifts=0
        self.opening_detections=None;self.opening_step=None;self.opening_scene=[];self.opening_orphan_caps=[]
        self.reach_adjustments=[]
        self.finishing_left=None
        self.center_arm='right';self.center_arm_source='default_right'
        self._last_state=None
        self.transfer_enabled=bool(switch('transfer'));self.transfer=None;self.transfer_done=False;self.blind_initial={s:0 for s in ('left','right')}
        self.retry_limit=switch('retry_arm');self.retries={s:0 for s in ('left','right')};self.resets={};self.retry_log=[]
        self.twin=None
        if twin_folder is not None:
            if obsd:raise ActionError('obsd never runs the online twin')
            import importlib
            self.twin=importlib.import_module('pg_ersi.twin_third').TwinThird(twin_folder,episode)

    def head_table_candidates(self,obs,detections=None):
        """Dated table plane gives viewing hints only, never grasp geometry."""
        if self.plane_z is None:return []
        camera=nominal_cameras(obs['state'])['cam_head']
        def point(pixel,z):
            ray=camera['camera_to_world'][:3,:3]@np.linalg.solve(camera['K'],[*pixel,1.])
            origin=camera['camera_to_world'][:3,3]
            if abs(ray[2])<.1:raise ActionError('Degenerate table-plane viewing ray')
            return origin+ray*((z-origin[2])/ray[2])
        result=[]
        for c in (tube_candidates(obs['vision']['cam_head']['color']) if detections is None else detections):
            tip=point(c['tip_pixel'],self.plane_z)
            cap=point(c['cap_center_pixel'],self.plane_z+.012)
            axis=cap-tip;axis[2]=0
            if np.linalg.norm(axis)<.04:continue
            axis/=np.linalg.norm(axis)
            result.append(dict(tip=tip.tolist(),axis=axis.tolist(),tip_pixel=c['tip_pixel'],cap_pixel=c['cap_center_pixel']))
        return result

    def remember_remaining(self,obs,step):
        selected={s:np.array(a.alignment.track.candidate['position']) for s,a in self.arms.items()}
        self.opening_scene=[]
        for index,c in enumerate(self.head_table_candidates(obs,self.opening_detections)):
            matches=[s for s,p in selected.items() if np.linalg.norm(np.array(c['tip'])[:2]-p[:2])<=.04]
            role='selected_'+matches[0] if len(matches)==1 else ('remaining' if not matches else 'ambiguous')
            self.opening_scene.append(dict(id='opening_'+str(index),**c,role=role,
                observed_step=self.opening_step,plane_observed_step=step,
                source='opening_RGB_rays_at_initial_stereo_plane',metric_grasp_authorized=False))
        candidates=[c for c in self.opening_scene if c['role']=='remaining']
        if not candidates and len(self.opening_scene)==2 and len(self.opening_orphan_caps)==1:
            c=self.orphan_cap_hint(self.opening_orphan_caps[0])
            self.opening_scene.append(dict(id='opening_orphan_cap',**c,role='remaining',observed_step=self.opening_step,
                plane_observed_step=step,source='opening_RGB_orphan_cap_ray_at_initial_stereo_plane',metric_grasp_authorized=False))
            candidates=[self.opening_scene[-1]]
        elif not candidates and self.opening_orphan_caps and not (self.transfer_done and switch('relay_center_keep')):
            ends=[]
            for a in self.arms.values():
                c=a.alignment.track.candidate;tip=np.array(c['position'])[:2]
                cap=np.array(c['cap_surface_position'])[:2] if 'cap_surface_position' in c else tip+.105*np.array(c['axis_world'])[:2]
                ends+= [tip,cap]
            free=[]
            for orphan in self.opening_orphan_caps:
                try:c=self.orphan_cap_hint(orphan)
                except ActionError:continue
                if min(np.linalg.norm(np.array(c['cap'])[:2]-e) for e in ends)>.05:free.append(c)
            if len(free)==1:
                self.opening_scene.append(dict(id='opening_orphan_cap',**free[0],role='remaining',observed_step=self.opening_step,
                    plane_observed_step=step,source='opening_RGB_orphan_cap_ray_at_initial_stereo_plane',metric_grasp_authorized=False))
                candidates=[self.opening_scene[-1]]
        if len(candidates)==1:
            c=candidates[0]
            self.remaining_hint=dict(tip=c['tip'],axis=c['axis'],observed_step=c['observed_step'],
                source=c.get('source') if c.get('id')=='opening_orphan_cap' else 'opening_head_rays_excluding_selected_outer_targets')
            if 'cap' in c:self.remaining_hint['cap']=c['cap']
            self.remaining_history.append(dict(event='remember_view_hint',**self.remaining_hint))
            middle=float(self.rack['center'][0]) if self.rack is not None and 'center' in self.rack else 0.
            if self.transfer_done and switch('relay_center_keep'):
                print(f'[f7a relay_center_keep] keep centre arm {self.center_arm} (hint x {c["tip"][0]:.3f})',flush=True)
            else:self.center_arm='left' if c['tip'][0]<middle else 'right';self.center_arm_source='opening_remaining_side'
            self.remaining_history.append(dict(event='center_arm_selected',arm=self.center_arm,remaining_x=c['tip'][0],rack_x=middle))

    def orphan_cap_hint(self,orphan):
        """Viewing hint from a cap blob without an accepted body candidate."""
        camera=nominal_cameras(self._last_state)['cam_head']
        def point(pixel,z):
            ray=camera['camera_to_world'][:3,:3]@np.linalg.solve(camera['K'],[*pixel,1.])
            origin=camera['camera_to_world'][:3,3]
            if abs(ray[2])<.1:raise ActionError('Degenerate table-plane viewing ray')
            return origin+ray*((z-origin[2])/ray[2])
        cap=point(orphan['cap_center_pixel'],self.plane_z+.012)
        if orphan.get('body_direction_pixel') is not None:
            far=point(np.array(orphan['cap_center_pixel'])+40*np.array(orphan['body_direction_pixel']),self.plane_z)
            axis=cap-far;axis[2]=0
            axis=axis/np.linalg.norm(axis) if np.linalg.norm(axis)>1e-6 else np.array([0.,1.,0.])
            axis_source='orphan_cap_attached_body_direction'
        else:axis=np.array([0.,1.,0.]);axis_source='table_forward_default'
        tip=cap-.105*axis;tip[2]=self.plane_z
        return dict(tip=tip.tolist(),axis=axis.tolist(),cap=cap.tolist(),cap_pixel=list(orphan['cap_center_pixel']),axis_source=axis_source)

    def select_remaining(self,candidates,key):
        if len(candidates)==1:return candidates[0]
        if candidates and self.remaining_hint:
            if self.remaining_hint.get('cap') is not None:
                prior=np.array(self.remaining_hint['cap'])[:2]
                def where(c):
                    if 'cap_surface_position' in c:return np.array(c['cap_surface_position'])[:2]
                    return np.array(c['tip'])[:2]+.105*np.array(c['axis'])[:2]
            else:
                prior=np.array(self.remaining_hint['tip'])[:2]
                where=lambda c:np.array(c[key])[:2]
            ranked=sorted(candidates,key=lambda c:np.linalg.norm(where(c)-prior))
            distances=[np.linalg.norm(where(c)-prior) for c in ranked]
            if distances[0]<.06 and distances[1]-distances[0]>.03:return ranked[0]
        raise ActionError('Remaining tube candidates absent or ambiguous; reacquire open view')

    @property
    def other_arm(self):return 'left' if self.center_arm=='right' else 'right'

    def outer_handoff_ready(self):
        """Centre arm done, and the other arm has at least released its tube."""
        if not self.arms or any(s not in self.arms for s in ('left','right')):return False
        if not self.arms[self.center_arm].done:return False
        other=self.arms[self.other_arm]
        if other.done:return True
        if self.transfer_done and switch('early_center') and self.other_arm not in self.resets and not other.failure:
            return True
        stage=other.insertion.stage if other.insertion is not None else None
        return stage in ('retreat','open_after_retreat','home','done') and other.insertion.release_confirmed_step is not None

    def initialize_or_reacquire(self,obs,step):
        """Only open upward viewing moves until both arms have fresh stereo."""
        if not all(self.scheduler.ready(s) for s in ('left','right')):
            duration=max(1,min(25,max(len(self.scheduler.pending[s]) for s in ('left','right'))))
            return dict(skill='parallel',phase='observe',arms={s:self.scheduler.proposals[s] if not self.scheduler.ready(s)
                else dict(skill='hold',arm=s,phase='observe',steps=duration) for s in ('left','right')})
        self.arms={};missing={}
        for arm,hole in (('left',0),('right',4)):
            try:self.initialize_arm(obs,step,arm,hole,True)
            except ActionError as exc:missing[arm]=str(exc)
        if not missing:
            self.remember_remaining(obs,step)
            return None
        if (self.transfer_enabled and not self.transfer_done and len(missing)==1
                and self.blind_initial[next(iter(missing))]>=self.TRANSFER_AFTER_BLIND
                and self.head_side_count(obs,'left' if next(iter(missing))=='right' else 'right')>=2):
            receiver=next(iter(missing));donor='left' if receiver=='right' else 'right'
            self.start_transfer(obs,step,donor,receiver,missing[receiver])
            return dict(skill='parallel',phase='observe',arms={s:dict(skill='hold',arm=s,phase='observe',steps=1) for s in ('left','right')})
        actions={}
        for arm in ('left','right'):
            if arm in missing:
                if self.initial_view_moves[arm]>=self.MAX_INITIAL_VIEW_MOVES:raise ActionError(f'{arm} initial view acquisition exhausted: {missing[arm]}')
                if float(obs['state'][arm+'_ee_joint_state'][0])<.95:
                    if not self.transfer_done:raise ActionError('Initial view recovery requires open fingers')
                    actions[arm]=dict(skill='move_delta',arm=arm,phase='observe',delta_xyz=[0,0,0],
                        target_quaternion=list(obs['state'][arm+'_ee_pose'][3:]),gripper=1.,steps=4)
                    continue
                self.initial_view_moves[arm]+=1
                guided=self.initial_view_move(obs,step,arm)
                if guided is not None:
                    actions[arm]=guided['action']
                    self.initial_view_history.append(dict(step=step,arm=arm,attempt=self.initial_view_moves[arm],
                        reason=missing[arm],action='open_head_ray_view_move',**{k:v for k,v in guided.items() if k!='action'}))
                else:
                    self.blind_initial[arm]+=1
                    actions[arm]=dict(skill='move_delta',arm=arm,phase='observe',delta_xyz=[0,0,.03],gripper=1.,steps=5)
                    self.initial_view_history.append(dict(step=step,arm=arm,attempt=self.initial_view_moves[arm],
                        reason=missing[arm],action='open_vertical_view_lift',distance_m=.03))
            else:actions[arm]=dict(skill='hold',arm=arm,phase='observe',steps=5)
        return dict(skill='parallel',phase='observe',arms=actions)

    MAX_INITIAL_VIEW_MOVES=10
    TRANSFER_AFTER_BLIND=2
    TRANSFER_DROP={'left':(-.05,-.19),'right':(.05,-.19)}

    def head_side_count(self,obs,arm):
        plane=self.plane_z if self.plane_z is not None else self.NOMINAL_TABLE_TIP_Z
        saved=self.plane_z;self.plane_z=plane
        try:candidates=self.head_table_candidates(obs)
        finally:self.plane_z=saved
        return sum((c['tip'][0]<0)==(arm=='left') for c in candidates)

    def start_transfer(self,obs,step,donor,receiver,reason):
        view=arm_view(obs,donor);candidates=locate_tubes(view)['candidates']
        if not candidates:raise ActionError(f'transfer: no {donor} stereo candidate')
        pool=[dict(tip=list(c['position']),axis=list(c['axis_world'])) for c in candidates]
        saved=self.plane_z;self.plane_z=self.plane_z if self.plane_z is not None else self.NOMINAL_TABLE_TIP_Z
        try:pool+=[dict(tip=list(c['tip']),axis=list(c['axis'])) for c in self.head_table_candidates(obs) if (c['tip'][0]<0)==(donor=='left')]
        except ActionError:pass
        finally:self.plane_z=saved
        self.transfer_pool=pool
        self.initialize_arm(obs,step,donor,4 if donor=='right' else 0,True,inner=True)
        self.arms[donor].grasp_only=True
        self.transfer=dict(donor=donor,receiver=receiver,stage='grasp',start=step,reason=reason,calls=0,
            candidate=self.arms[donor].alignment.track.candidate['position'])
        self.wave='transfer'
        if switch('fast_transit'):self.scheduler.fast=True
        self.remaining_history.append(dict(event='transfer_start',**{k:v for k,v in self.transfer.items()}))
        print(f'[transfer] step {step}: {receiver} side empty ({reason}); {donor} hands over its innermost tube at {np.round(self.transfer["candidate"],3).tolist()}',flush=True)

    def move_to(self,obs,arm,target,phase,limit=.08,gripper=None):
        pose=np.array(obs['state'][arm+'_ee_pose']);delta=np.array(target)-pose[:3]
        if np.linalg.norm(delta)>limit:delta*=limit/np.linalg.norm(delta)
        action=dict(skill='move_delta',arm=arm,phase=phase,delta_xyz=delta.tolist(),target_quaternion=pose[3:].tolist(),steps=1)
        if gripper is not None:action['gripper']=gripper
        return action

    def transfer_proposal(self,obs,step,home):
        t=self.transfer;donor=t['donor'];receiver=t['receiver'];t['calls']+=1
        if t['stage']=='grasp':t['grasp_calls']=t['calls']
        if t['calls']-t.get('grasp_calls',0)>80 or t['calls']>250:raise ActionError('transfer exhausted at stage '+t['stage'])
        hold=dict(skill='hold',arm=receiver,phase='observe',steps=1)
        if t['stage']!='grasp':
            if not self.scheduler.ready(receiver):hold=self.scheduler.proposals[receiver]
            else:
                drop=self.TRANSFER_DROP[receiver];out=-.12 if receiver=='left' else .12
                wait=np.array([drop[0]+out,drop[1]-.02,float(home[receiver][2])])
                rpose=np.array(obs['state'][receiver+'_ee_pose'])
                if np.linalg.norm(rpose[:3]-wait)>.01:hold=self.move_to(obs,receiver,wait,'approach',gripper=1.)
        if not self.scheduler.ready(donor):
            return dict(skill='parallel',phase='approach',arms={donor:self.scheduler.proposals[donor],receiver:hold})
        pose=np.array(obs['state'][donor+'_ee_pose'])
        if t['stage']=='grasp':
            a=self.arms[donor]
            action=a.proposal(obs,step,home[donor],self.rack,self.rack_step)
            if a.failure:raise ActionError(donor+' transfer grasp: '+a.failure)
            if not a.grasped:return dict(skill='parallel',phase='approach',arms={donor:action,receiver:hold})
            z=float((a.close_pose or pose)[2])
            drop=self.TRANSFER_DROP[receiver]
            t.update(stage='raise',close_z=z,carry_z=max(float(pose[2]),z+.07),drop=[drop[0],drop[1],z+.012])
            self.remaining_history.append(dict(event='transfer_grasped',step=step,close_z=z))
        target=None
        if t['stage']=='raise':
            target=[pose[0],pose[1],t['carry_z']]
            if abs(pose[2]-t['carry_z'])<.01:t['stage']='carry'
        if t['stage']=='carry':
            target=[t['drop'][0],t['drop'][1],t['carry_z']]
            if np.linalg.norm(pose[:2]-np.array(t['drop'][:2]))<.008:t['stage']='lower'
        if t['stage']=='lower':
            target=t['drop']
            if abs(pose[2]-t['drop'][2])<.006 or t.get('lower_calls',0)>=12:t['stage']='open'
            t['lower_calls']=t.get('lower_calls',0)+1
        if t['stage']=='open':
            t['stage']='lift'
            return dict(skill='parallel',phase='release',arms={donor:dict(skill='move_delta',arm=donor,phase='release',
                delta_xyz=[0,0,0],target_quaternion=pose[3:].tolist(),gripper=1.,steps=6),receiver:hold})
        if t['stage']=='lift':
            t['stage']='done'
            return dict(skill='parallel',phase='retreat',arms={donor:dict(skill='move_delta',arm=donor,phase='retreat',
                delta_xyz=[0,0,.10],gripper=1.,steps=9),receiver:hold})
        if t['stage']=='done':
            for arm in (donor,receiver):
                if float(obs['state'][arm+'_ee_joint_state'][0])<.95 and t.get('reopen',0)<4:
                    t['reopen']=t.get('reopen',0)+1
                    other=receiver if arm==donor else donor
                    return dict(skill='parallel',phase='release',arms={arm:dict(skill='move_delta',arm=arm,phase='release',
                        delta_xyz=[0,0,0],target_quaternion=list(obs['state'][arm+'_ee_pose'][3:]),gripper=1.,steps=4),
                        other:dict(skill='hold',arm=other,phase='observe',steps=1)})
            self.center_arm=donor;self.center_arm_source='transfer_donor_side'
            self.transfer_done=True;self.arms={};self.wave='initialize'
            self.initial_view_moves={s:0 for s in ('left','right')};self.initial_view_hypothesis={};self.blind_initial={s:0 for s in ('left','right')}
            self.opening_detections=None
            self.remaining_history.append(dict(event='transfer_done',step=step))
            print(f'[transfer] step {step}: tube set down; re-initializing both arms',flush=True)
            return dict(skill='parallel',phase='observe',arms={s:dict(skill='hold',arm=s,phase='observe',steps=1) for s in ('left','right')})
        return dict(skill='parallel',phase='approach',arms={donor:self.move_to(obs,donor,target,'approach' if t['stage']!='lower' else 'align'),receiver:hold})
    NOMINAL_TABLE_TIP_Z=.781

    def initial_view_move(self,obs,step,arm):
        """Open-hand viewing move above the arm's outermost head-camera tube.

        The home wrist view covers only part of the table. Head rays at the
        nominal table height locate tube tips within 5 mm laterally (archived
        stereo comparison), which is enough to bring the wrist camera above
        the tube; fresh stereo plus the unchanged wrist/head gates are still
        required before any descent or closure.
        """
        plane=self.plane_z if self.plane_z is not None else self.NOMINAL_TABLE_TIP_Z
        saved=self.plane_z;self.plane_z=plane
        try:candidates=self.head_table_candidates(obs)
        finally:self.plane_z=saved
        where=(lambda c:c['tip'][0]+.09*c['axis'][0]) if self.transfer_done else (lambda c:c['tip'][0])
        side=[c for c in candidates if (where(c)<0)==(arm=='left')]
        previous=self.initial_view_hypothesis.get(arm)
        if previous is not None:
            near=[c for c in side if np.linalg.norm(np.array(c['tip'][:2])-np.array(previous['tip'][:2]))<.05]
            pick=min(near,key=lambda c:np.linalg.norm(np.array(c['tip'][:2])-np.array(previous['tip'][:2]))) if near else previous
        elif side:pick=(min if arm=='left' else max)(side,key=lambda c:c['tip'][0])
        else:return None
        self.initial_view_hypothesis[arm]=dict(tip=list(pick['tip']),axis=list(pick['axis']))
        tip=np.array(pick['tip']);axis=np.array(pick['axis'])
        record=self.grasp_record_for(arm,True)
        pre=np.array(compose_pose([*tip,*axis_frame(axis)],canonical_anchor(record,'pregrasp')))
        pose=np.array(obs['state'][arm+'_ee_pose']);safe_z=float(tip[2]+.245)
        if pose[2]<safe_z-.003:target=np.r_[pose[:2],safe_z,pose[3:]]
        else:target=np.r_[clip_radial(arm,pre[:2]),max(safe_z,pre[2]),pre[3:]]
        if self.transfer_done and switch('relay_view_shift'):
            shift=self.relay_view_shift.setdefault(arm,dict(parked=0,on=False))
            if not shift['on'] and np.linalg.norm(pose[:3]-target[:3])<.015:
                shift['parked']+=1
                if shift['parked']>=1:
                    shift['on']=True;self.initial_view_moves[arm]=max(0,self.initial_view_moves[arm]-4)
                    print(f'[f7a relay_view_shift] step {step} {arm}: parked without stereo; viewing 6 cm further out',flush=True)
            if shift['on']:target=np.r_[clip_radial(arm,target[:2]+[0.,.06]),target[2:]]
        return dict(action=home_action(obs,arm,target),hypothesis_tip=tip.tolist(),hypothesis_axis=axis.tolist(),
            plane_z=plane,plane_source='initial_stereo' if saved is not None else 'nominal_table_height',
            target_wrist_pose=target.tolist(),descent_authorized=False,closure_authorized=False)

    MAX_PARKED_VIEW_LIFTS=3

    def acquire_center(self,obs,step=None):
        """Open viewing move from head rays and the earlier stereo table height.

        This is only a view-acquisition hypothesis; no descent or closure is
        possible until a NEW full head/wrist stereo candidate is available.
        """
        self.acquire_calls+=1;arm=self.center_arm
        if self.acquire_calls>24:raise ActionError('Remaining view acquisition exhausted')
        if float(obs['state'][arm+'_ee_joint_state'][0])<.95:
            raise ActionError('Remaining view acquisition requires measured open fingers')
        try:
            chosen=self.select_remaining(self.head_table_candidates(obs),'tip')
            self.remaining_hint=dict(**chosen,observed_step=step,source='current_head_rays_at_dated_stereo_table_height')
        except ActionError:
            if self.remaining_hint is None and self.transfer_done and getattr(self,'transfer_pool',None):
                used=[np.array(self.transfer['candidate'][:2])]+([np.array(self.transfer['donor_outer'][:2])] if self.transfer.get('donor_outer') else [])
                free=[c for c in self.transfer_pool if min(np.linalg.norm(np.array(c['tip'][:2])-u) for u in used)>.05]
                if free:
                    c=free[0]
                    self.remaining_hint=dict(tip=c['tip'],axis=c['axis'],observed_step=self.transfer['start'],source='transfer_pool_donor_side')
                    self.remaining_history.append(dict(event='remaining_from_transfer_pool',**self.remaining_hint))
                else:
                    x=.32 if self.center_arm=='right' else -.32
                    self.remaining_hint=dict(tip=[x,-.20,float(self.plane_z or self.NOMINAL_TABLE_TIP_Z)],axis=[0.,1.,0.],
                        observed_step=step,source='transfer_outer_side_view')
                    self.remaining_history.append(dict(event='remaining_outer_side_view',**self.remaining_hint))
            if self.remaining_hint is None and self.blind_view_lifts<3:
                self.blind_view_lifts+=1
                self.acquisition=dict(source='current_proprioceptive_open_vertical_view_lift',step=step,
                    attempt=self.blind_view_lifts,calls=self.acquire_calls,descent_authorized=False,closure_authorized=False)
                self.remaining_history.append(dict(self.acquisition))
                return dict(skill='move_delta',arm=arm,phase='observe',delta_xyz=[0,0,.03],gripper=1.,steps=5)
            if self.remaining_hint is None:raise ActionError('Remaining target invisible after bounded open view lifts')
        if self.twin is not None:
            action=self.twin.viewing(obs,step,self)
            if action is not None:return action
        tip=np.array(self.remaining_hint['tip']);axis=np.array(self.remaining_hint['axis'])
        grasp_distance_for_reach(arm,tip,axis)
        record=self.grasp_record_for(arm,False)
        pre=np.array(compose_pose([*tip,*axis_frame(axis)],canonical_anchor(record,'pregrasp')))
        pose=np.array(obs['state'][arm+'_ee_pose']);safe_z=float(tip[2]+.245)
        if pose[2]<safe_z-.003:target=np.r_[pose[:2],safe_z,pose[3:]]
        else:target=np.r_[clip_radial(arm,pre[:2]),max(safe_z,pre[2]),pre[3:]]
        target[2]+=.03*self.parked_view_lifts
        if float(np.linalg.norm(pose[:3]-target[:3]))<.005:self.parked_calls+=1
        else:self.parked_calls=0
        if self.parked_calls>=2 and self.parked_view_lifts<self.MAX_PARKED_VIEW_LIFTS:
            self.parked_view_lifts+=1;self.parked_calls=0;target[2]+=.03
            self.remaining_history.append(dict(event='parked_view_lift',step=step,attempt=self.parked_view_lifts,
                calls=self.acquire_calls,descent_authorized=False,closure_authorized=False))
        self.acquisition=dict(source=self.remaining_hint['source'],hint_observed_step=self.remaining_hint['observed_step'],step=step,
            plane_z=self.plane_z,tip=tip.tolist(),axis=axis.tolist(),calls=self.acquire_calls,
            reference_id=record['id'],reference_waypoint='pregrasp',transferred_pregrasp=pre.tolist(),
            descent_authorized=False,closure_authorized=False)
        self.remaining_history.append(dict(self.acquisition))
        return home_action(obs,arm,target)

    @property
    def references(self):
        """Asset version only: frozen grasp templates, loaded on first use by module
        name so the obsd runtime (which never reaches this) does not import the reader."""
        if self.obsd:return None
        if self._references is None:
            import importlib
            self._references=importlib.import_module('pg_ersi.asset_references').frozen_grasp_records()
        return self._references

    def grasp_record_for(self,arm,outer):
        """Asset version: the arm's frozen template. obsd: the rule record."""
        if self.obsd:
            from .obsd_geometry import grasp_record
            return grasp_record(arm,params=self.obsd_params)
        return self.references.select(arm) if outer else self.center_record(arm)

    def head_pixels_for(self,obs,candidate):
        """Head-image tip/cap pixels of the detection closest to a stereo candidate."""
        from .camera_geometry import project
        cam=nominal_cameras(obs['state'])['cam_head']
        uv=project(cam,np.array([candidate['position']]))[0][0]
        best=None
        for c in tube_candidates(obs['vision']['cam_head']['color']):
            d=float(np.linalg.norm(np.asarray(c['tip_pixel'])-uv))
            if d<25 and (best is None or d<best[0]):best=(d,c)
        return best[1] if best else None

    def center_record(self,arm):
        """Object-relative grasp template for the centre tube: this arm's centre
        teacher record if one exists, else this arm's outer record (anchors are
        tube-relative, so the geometry is identical)."""
        for r in self.references.records:
            if r['source']['arm']==arm and r['source']['object_label']=='tube0':return r
        return self.references.select(arm)

    def initialize_arm(self,obs,step,arm,hole,outer,inner=False):
        view=arm_view(obs,arm);candidates=locate_tubes(view)['candidates']
        if outer and self.transfer_done and self.transfer:
            drop=np.array(self.TRANSFER_DROP[self.transfer['receiver']])
            mid=lambda c:float(np.linalg.norm(np.array(c['position'][:2])+.09*np.array(c['axis_world'][:2])-drop))<.10
            candidates=[c for c in candidates if mid(c)==(arm==self.transfer['receiver'])]
        if not candidates:raise ActionError(f'No current {arm} stereo candidate')
        candidate=((max if arm=='left' else min) if inner else (min if arm=='left' else max))(candidates,key=lambda c:c['position'][0]) if outer else self.select_remaining(candidates,'position')
        if outer and self.transfer_done and self.transfer and arm==self.transfer['donor']:self.transfer['donor_outer']=list(candidate['position'])
        support=wrist_support(view,candidate['position'],candidate['axis_world'],candidate['cap_surface_position'],observation_id=step)
        if support['status']!='supported':raise ActionError(f'{arm} initial wrist body/cap unsupported')
        record=self.grasp_record_for(arm,outer)
        if not outer and self.twin is not None:record=self.twin.grasp_record(record,obs,step,self,candidate)
        limits={}
        if self.obsd:
            from .obsd_geometry import tube_length,table_and_rack_top,scaled_grasp_distances,grasp_record
            length=None
            try:
                table,_=table_and_rack_top(view)
                pixels=self.head_pixels_for(view,candidate)
                if pixels is not None:length=tube_length(view,pixels,table)
            except ActionError:length=None
            nominal,minimum=scaled_grasp_distances(length,self.obsd_params)
            limits=dict(nominal=nominal,minimum=minimum)
            record=grasp_record(arm,length,self.obsd_params)
            self.remaining_history.append(dict(event='obsd_tube_measured',step=step,arm=arm,tube_length_m=length,
                grasp_nominal_m=nominal,grasp_minimum_m=minimum))
        grasp_distance,lean,grasp_radius=grasp_plan_for_reach(arm,candidate['position'],candidate['axis_world'],**limits)
        self.arms[arm]=ArmInsertion(arm,record,candidate,step,hole,grasp_distance=grasp_distance,lean_deg=lean,obsd=self.obsd,obsd_params=self.obsd_params)
        if grasp_distance!=GRASP_DISTANCE or lean:
            self.reach_adjustments.append(dict(step=step,arm=arm,hole=hole,grasp_distance_m=grasp_distance,lean_deg=lean,
                wrist_radius_m=grasp_radius,source='measured_top_down_reach_envelope'))
        self.arms[arm].compact_transport=(self.twin is not None and arm=='right' and
            (outer or bool((record.get('online_twin_transport') or {}).get('copy_verified'))))
        if self.twin is not None and outer and arm=='right':
            self.arms[arm].alignment.track.corridor_offset=0.
        self.plane_z=float(candidate['position'][2])
        if not outer:
            self.remaining_history.append(dict(event='fresh_stereo_acquired',step=step,arm=arm,
                position=candidate['position'],reference_id=record['id'],stereo_step=step))

    def proposal(self,obs,step,home):
        if self.homes is None:self.homes={s:list(home[s]) for s in ('left','right')}
        self._last_state=obs['state']
        if self.failure:return dict(skill='hold',arm='left',phase='recover',steps=25)
        try:
            if self.opening_detections is None:
                self.opening_detections=tube_candidates(obs['vision']['cam_head']['color'])
                self.opening_orphan_caps=orphan_cap_candidates(obs['vision']['cam_head']['color'],self.opening_detections)
                self.opening_step=step
            try:
                if self.obsd:
                    from .obsd_geometry import locate_rack_measured
                    self.rack=locate_rack_measured(obs,self.rack)
                else:self.rack=locate_rack(obs,self.rack)
                self.rack_step=step
            except ActionError:
                if self.rack is None:raise
            if self.wave=='transfer':return self.transfer_proposal(obs,step,home)
            if self.wave=='initialize':
                recovery=self.initialize_or_reacquire(obs,step)
                if recovery is not None:return recovery
                self.wave='outer'
            center=self.center_arm;other=self.other_arm
            if self.wave=='outer' and self.outer_handoff_ready():
                self.completed=[a.context() for a in self.arms.values() if a.done]
                self.finishing_left=self.arms.get(other) if not self.arms[other].done else None
                self.wave='center_acquire';self.arms={}
            if self.wave=='center_acquire':
                try:
                    if not self.scheduler.ready(center):raise ActionError('Finish current open viewing chunk')
                    self.initialize_arm(obs,step,center,CENTER_HOLE,False)
                except ActionError:
                    if not self.scheduler.ready(other):left=self.scheduler.proposals[other]
                    elif self.finishing_left is not None:
                        left=self.finishing_left.proposal(obs,step,home[other],self.rack,self.rack_step)
                        if self.finishing_left.failure:raise ActionError(other+': '+self.finishing_left.failure)
                        if self.finishing_left.done:
                            self.completed.append(self.finishing_left.context());self.finishing_left=None
                    else:left=home_action(obs,other,home[other])
                    return dict(skill='parallel',phase='observe',arms={
                        center:self.acquire_center(obs,step) if self.scheduler.ready(center) else self.scheduler.proposals[center],
                        other:left})
                self.wave='center'
            if self.wave=='center' and self.arms[center].done:
                self.completed.append(self.arms[center].context());self.wave='home'
            actions={}
            for arm in ('left','right'):
                if self.wave=='outer' and self.outer_order!='parallel':
                    first=self.outer_order.split('_')[0]
                    if arm!=first and not self.arms[first].done:
                        actions[arm]=dict(skill='hold',arm=arm,phase='observe',steps=1)
                        continue
                    if arm not in self.started_arms:
                        try:self.initialize_arm(obs,step,arm,0 if arm=='left' else 4,True)
                        except (ActionError,ValueError) as exc:
                            raise ActionError(arm+': '+str(exc)) from exc
                        self.started_arms.add(arm)
                if not self.scheduler.ready(arm):
                    actions[arm]=self.scheduler.proposals[arm]
                elif self.wave=='outer' and self.arms[arm].done:
                    other='right' if arm=='left' else 'left'
                    duration=max(1,len(self.scheduler.pending[other]))
                    actions[arm]=dict(skill='hold',arm=arm,phase='done',steps=min(25,duration))
                elif arm==other and self.finishing_left is not None and self.wave in ('center_acquire','center','home','done'):
                    actions[arm]=self.finishing_left.proposal(obs,step,home[arm],self.rack,self.rack_step)
                    if self.finishing_left.failure:raise ActionError(arm+': '+self.finishing_left.failure)
                    if self.finishing_left.done:
                        self.completed.append(self.finishing_left.context());self.finishing_left=None
                elif self.wave in ('home','done') or (self.wave=='center' and arm==other):
                    actions[arm]=home_action(obs,arm,home[arm])
                    if self.wave in ('home','done') and switch('fast_home'):actions[arm]['tags']=['fast_home']
                elif arm in self.resets:
                    actions[arm]=self.reset_proposal(obs,step,arm,home[arm])
                else:
                    actions[arm]=self.arms[arm].proposal(obs,step,home[arm],self.rack,self.rack_step)
                    if self.arms[arm].failure:
                        if self.retries[arm]>=self.retry_limit or self.wave not in ('outer','center'):
                            raise ActionError(arm+': '+self.arms[arm].failure)
                        self.retries[arm]+=1
                        self.resets[arm]=dict(arm=arm,wave=self.wave,hole=self.arms[arm].hole,start=step,stage='lift',calls=0,views=0,
                            reason=self.arms[arm].failure,attempt=self.retries[arm])
                        self.retry_log.append(dict(event='retry_start',step=step,arm=arm,wave=self.wave,reason=self.arms[arm].failure,attempt=self.retries[arm]))
                        print(f'[retry_arm] step {step} {arm} ({self.wave}) restarts after: {self.arms[arm].failure}',flush=True)
                        actions[arm]=self.reset_proposal(obs,step,arm,home[arm])
                if self.wave=='center_acquire':
                    return self.proposal(obs,step,home)
            return dict(skill='parallel',phase='approach',arms=actions)
        except (ActionError,ValueError) as exc:
            self.scheduler.cancel()
            self.failure=str(exc)
            return dict(skill='hold',arm='left',phase='recover',steps=25)

    def reset_proposal(self,obs,step,arm,home):
        """retry_arm: open, lift, go home, then re-acquire the arm's tube from fresh stereo."""
        r=self.resets[arm];r['calls']+=1
        if r['calls']>80:raise ActionError(arm+': retry reset exhausted after: '+r['reason'])
        if r['stage']=='lift':
            r['stage']='home'
            return dict(skill='move_delta',arm=arm,phase='retreat',delta_xyz=[0,0,.06],gripper=1.,steps=8)
        pose=np.array(obs['state'][arm+'_ee_pose'])
        if r['stage']=='home':
            if np.linalg.norm(pose[:3]-np.array(home[:3]))>.015:return home_action(obs,arm,home)
            r['stage']='acquire'
        if r['wave']=='center':
            del self.resets[arm];self.arms={};self.wave='center_acquire'
            self.acquire_calls=0;self.parked_calls=0;self.parked_view_lifts=0;self.blind_view_lifts=0
            self.retry_log.append(dict(event='retry_center_acquire',step=step,arm=arm))
            return dict(skill='hold',arm=arm,phase='observe',steps=1)
        try:
            self.initialize_arm(obs,step,arm,r['hole'],True)
        except (ActionError,ValueError) as exc:
            if r['views']>=6:raise ActionError(arm+': retry acquisition exhausted: '+str(exc))
            r['views']+=1
            guided=self.initial_view_move(obs,step,arm)
            return guided['action'] if guided is not None else dict(skill='move_delta',arm=arm,phase='observe',delta_xyz=[0,0,.03],gripper=1.,steps=5)
        del self.resets[arm]
        self.retry_log.append(dict(event='retry_acquired',step=step,arm=arm))
        print(f'[retry_arm] step {step} {arm} re-acquired a tube',flush=True)
        return dict(skill='hold',arm=arm,phase='observe',steps=1)

    def context(self):
        return dict(wave=self.wave,failure=self.failure,retry_log=self.retry_log,transfer=self.transfer,arms={s:a.context() for s,a in self.arms.items()},
            finishing_left=self.finishing_left.context() if self.finishing_left is not None else None,
            completed=self.completed,rack=self.rack,rack_observed_step=self.rack_step,
            acquisition=self.acquisition,
            remaining_hint=self.remaining_hint,remaining_history=self.remaining_history,
            opening_scene=self.opening_scene,opening_observed_step=self.opening_step,opening_orphan_caps=self.opening_orphan_caps,
            reach_adjustments=self.reach_adjustments,
            initial_view_history=self.initial_view_history,
            pending_steps={s:len(v) for s,v in self.scheduler.pending.items()},
                        outer_order=self.outer_order,center_arm=self.center_arm,center_arm_source=self.center_arm_source,
            online_twin=self.twin.context() if self.twin else None)
