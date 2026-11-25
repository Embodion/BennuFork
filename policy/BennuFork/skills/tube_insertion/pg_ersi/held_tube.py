"""RGB checks and lateral correction of a kinematically propagated held tube."""
import cv2
import numpy as np
from .camera_geometry import nominal_cameras,project
from .controller import ActionError,switch
from .rigid import rotation

RETENTION_MISS_LIMIT=3
BODY_SUPPORTED_LIMIT=12


class RetentionUncertain(ActionError):
    """Single-frame retention doubt; the caller must hold and re-observe."""


def wrist_body_support(obs,tip,axis):
    """Current body at predicted wrist landmarks; recovery evidence, not new3D."""
    cam=nominal_cameras(obs['state'])['cam_left_wrist']
    uv,depth=project(cam,[tip+d*axis for d in (.03,.045,.06,.075)])
    hsv=cv2.cvtColor(obs['vision']['cam_left_wrist']['color'],cv2.COLOR_RGB2HSV)
    fractions=[]
    for (x,y),z in zip(np.rint(uv).astype(int),depth):
        if z<=0 or not (3<=x<637 and 3<=y<477):fractions.append(0.);continue
        patch=hsv[y-3:y+4,x-3:x+4]
        fractions.append(float(((patch[:,:,1]<=65)&(patch[:,:,2]>=80)).mean()))
    return dict(supported=sum(f>=.7 for f in fractions)>=3,fractions=fractions,pixels=uv.tolist(),
        source='current_wrist_RGB_at_predicted_body_landmarks',new_metric_pose=False)


def wrist_depth(obs):
    return obs['vision']['cam_left_wrist'].get('depth')


class HeldTube:
    def __init__(self,candidate,pose,step):
        r=rotation(pose[3:]);self.tip_local=r.T@(np.array(candidate['position'])-pose[:3])
        self.axis_local=r.T@np.array(candidate['axis_world']);self.last_tip_step=step;self.evidence=None
        self.retention=None;self.grasp_confirmed_step=None;self.previous_pose=None
        self.transport_travel=0.;self.grasp_opening=None
        self.retention_misses=0;self.retention_log=[];self.rebased_step=None;self.body_supported_count=0
        self.slip_compensations=[]
        self.soft_retain=bool(switch('soft_retain'));self.soft_since=None

    def confirm_grasp(self,step,obs):
        """Caller must have passed both independent RGB lift checks."""
        if self.grasp_confirmed_step is None:
            self.grasp_confirmed_step=step
            self.grasp_opening=float(obs['state']['left_ee_joint_state'][0])
            from .cap_retention import CapRetention
            if isinstance(self.retention,CapRetention):
                rgb=obs['vision']['cam_left_wrist']['color']
                self.retention=self.retention.rebase_at_confirmation(rgb)
                self.retention.enroll_sam(rgb,step)
                self.retention.set_depth_reference(wrist_depth(obs))

    def initialize_retention(self,obs):
        from .cap_retention import CapRetention
        self.retention=CapRetention(obs['vision']['cam_left_wrist']['color'])
        self.retention.set_depth_reference(wrist_depth(obs))
        self.retention_log.append(dict(event='enrolled',center=list(self.retention.base['center']),methods=list(self.retention.bases)))

    def observe(self,obs,step,inserting=False,in_hole=False):
        pose=np.array(obs['state']['left_ee_pose']);rot=rotation(pose[3:])
        translation=angle=0.
        if self.previous_pose is not None:
            translation=float(np.linalg.norm(pose[:3]-self.previous_pose[:3]))
            angle=float(np.arccos(np.clip((np.trace(rotation(self.previous_pose[3:]).T@rot)-1)/2,-1,1)))
        self.previous_pose=pose.copy()
        self.transport_travel+=translation+.12*angle
        tip=pose[:3]+rot@self.tip_local;axis=rot@self.axis_local
        cam=nominal_cameras(obs['state'])['cam_head'];im=obs['vision']['cam_head']['color']
        uv,depth=project(cam,[tip,tip+.015*axis,tip+.03*axis,tip+.045*axis,tip+.06*axis,tip+.12*axis])
        if min(depth)<=0 or not np.isfinite(uv).all():raise ActionError('Held tube projects behind camera')
        hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
        mask=cv2.inRange(hsv,np.array([0,0,155]),np.array([179,75,255]))
        _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
        ids=[]
        for p in uv[1:-1]:
            x,y=np.rint(p).astype(int)
            if 2<=x<638 and 2<=y<478:
                area=labels[y-2:y+3,x-2:x+3];values,counts=np.unique(area[area>0],return_counts=True)
                if len(values):ids.append(int(values[np.argmax(counts)]))
        evidence=dict(step=step,predicted_tip=tip.tolist(),axis=axis.tolist(),source='grasp_relative_kinematics',
            height_observed=False,last_visible_tip_step=self.last_tip_step)
        matches=[i for i in set(ids) if ids.count(i)>=2 and 100<stats[i,4]<2200]
        valid=len(matches)==1
        evidence['body_support_samples']=len(ids)
        if valid:
            ys,xs=np.where(labels==matches[0]);points=np.c_[xs,ys]
            direction=uv[-1]-uv[0];direction/=max(np.linalg.norm(direction),1e-8)
            along=points@direction;pixel=points[along<=np.quantile(along,.025)].mean(axis=0)
            error=float(np.linalg.norm(pixel-uv[0]));evidence.update(tip_pixel=pixel.tolist(),tip_pixel_residual=error)
            if error<=8 and not inserting:
                ray=cam['camera_to_world'][:3,:3]@np.linalg.solve(cam['K'],np.r_[pixel,1.])
                origin=cam['camera_to_world'][:3,3];observed=origin+ray*((tip[2]-origin[2])/ray[2])
                correction=observed-tip
                if np.linalg.norm(correction[:2])<=.015:
                    applied=.35*correction
                    tip=tip+applied;self.tip_local=rot.T@(tip-pose[:3]);self.last_tip_step=step
                    evidence.update(source='filtered_current_head_RGB_lateral_at_kinematic_height',
                        raw_lateral_correction=correction.tolist(),lateral_correction=applied.tolist(),filter_gain=.35)
        x,y=np.rint(uv[-1]).astype(int);cap_ok=False
        if 6<=x<634 and 6<=y<474:
            patch=hsv[y-6:y+7,x-6:x+7]
            cap_ok=float(((patch[:,:,0]>=8)&(patch[:,:,0]<=35)&(patch[:,:,1]>=45)&(patch[:,:,2]>=130)).mean())>=.15
        evidence.update(tip=tip.tolist(),visible_tip=self.last_tip_step==step,cap_supported=cap_ok,
            tip_age_steps=step-self.last_tip_step)
        opening=float(obs['state']['left_ee_joint_state'][0])
        retained=(self.retention.observe(obs['vision']['cam_left_wrist']['color'],observation_id=step,contact=inserting,allow_fallback=not in_hole,
                                         depth=wrist_depth(obs))
                  if self.retention else dict(supported=False))
        evidence['wrist_cap_retention']=retained
        evidence['wrist_body_support']=wrist_body_support(obs,tip,axis)
        cap_strong=bool(retained.get('supported')
            and retained.get('method') in ('sam2_full_cap','sam2_full_cap_top_invariant')
            and retained.get('mask_iou',0)>=.85 and retained.get('center_displacement_px',99)<=8.
            and self.grasp_opening is not None and abs(opening-self.grasp_opening)<=.01)
        near_identical=((retained.get('method') in ('sam2_full_cap','sam2_full_cap_top_invariant') and retained.get('mask_iou',0)>=.9
                        and retained.get('center_displacement_px',99)<=6.)
                        or (retained.get('method')=='sam2_full_cap_top_invariant' and retained.get('supported')))
        evidence['cap_evidence_strong']=cap_strong
        if retained.get('requires_unchanged_opening') and retained.get('supported'):
            if self.grasp_opening is None or abs(opening-self.grasp_opening)>.01:
                retained['supported']=False;retained['reason']='SAM3 cap needs unchanged finger opening'
        if retained.get('requires_current_body_support') and not evidence['wrist_body_support']['supported']:
            if cap_strong or near_identical:
                retained['body_support_veto_waived']='strong_cap_and_unchanged_opening' if cap_strong else 'near_identical_cap'
            else:
                retained['supported']=False;retained['reason']='SAM2 cap requires current projected tube body'
        if retained.get('contact_compliant') and retained.get('supported'):
            if self.grasp_opening is None or opening<self.grasp_opening-.03:
                retained['supported']=False;retained['reason']='Contact-compliant cap needs unchanged finger opening'
        tx,ty=np.rint(uv[0]).astype(int);tip_patch=False
        if 2<=tx<638 and 2<=ty<478:
            tip_patch=float((mask[ty-2:ty+3,tx-2:tx+3]>0).mean())>=.3 and len(ids)>=2
        evidence['current_projected_tip_body_support']=tip_patch
        if self.last_tip_step==step:self.transport_travel=0.
        opening_stable=(self.grasp_opening is not None and opening<.8 and abs(opening-self.grasp_opening)<=.12)
        transport_supported=(not inserting and self.grasp_confirmed_step is not None
            and retained['supported'] and opening_stable
            and step-self.last_tip_step<=120 and self.transport_travel<=.6
            and translation<=.10 and angle<=np.deg2rad(35))
        evidence['transport_propagation']=dict(supported=bool(transport_supported),
            grasp_confirmed_step=self.grasp_confirmed_step,travel_since_visible_tip_m=self.transport_travel,
            grasp_opening=self.grasp_opening,current_opening=opening,opening_stable=opening_stable,
            translation_since_observation_m=translation,rotation_since_observation_degrees=float(np.degrees(angle)),
            insertion_authorized=False,new_metric_pose=False)
        occlusion_supported=(cap_ok or tip_patch) and retained['supported'] and step-self.last_tip_step<=120
        holdover_candidate=(not inserting and self.grasp_confirmed_step is not None and evidence['wrist_body_support']['supported']
            and opening_stable and self.grasp_opening is not None and abs(opening-self.grasp_opening)<=.03)
        if self.last_tip_step!=step and occlusion_supported:
            evidence['source']='dated_tip_kinematics_with_current_head_tube_and_wrist_cap_support'
        elif self.last_tip_step!=step and transport_supported:
            evidence['source']='confirmed_grasp_dated_tip_propagation_with_current_wrist_retention'
        status=self.classify_retention(retained,opening,in_hole)
        body_supported=(status=='uncertain' and not inserting and self.grasp_confirmed_step is not None
            and evidence['wrist_body_support']['supported'] and opening_stable and abs(opening-self.grasp_opening)<=.03
            and self.cap_absent_not_displaced(retained))
        evidence.update(retention_status=status,retention_misses=self.retention_misses,retention_rebased_step=self.rebased_step,
            body_supported_holdover=bool(body_supported),body_supported_count=self.body_supported_count)
        self.evidence=evidence
        compensated=False
        if (status=='uncertain' and not inserting and self.grasp_confirmed_step is not None
                and evidence['wrist_body_support']['supported'] and opening_stable and abs(opening-self.grasp_opening)<=.03
                and len(self.slip_compensations)<self.MAX_SLIP_COMPENSATIONS):
            try:d,details=self.axial_slip(obs,retained,tip,axis)
            except Exception as exc:d,details=None,dict(reason='axial slip estimate failed: '+type(exc).__name__)
            evidence['axial_slip_check']=details
            if d is not None:
                from .cap_retention import CapRetention
                rgb=obs['vision']['cam_left_wrist']['color']
                try:fresh=CapRetention(rgb)
                except ActionError:fresh=None
                if fresh is not None:
                    fresh.enroll_sam(rgb,step);fresh.set_depth_reference(wrist_depth(obs))
                    tip=tip+d*axis;self.tip_local=rot.T@(tip-pose[:3])
                    previous=self.retention;self.retention=fresh;self.retention_misses=0
                    self.slip_compensations.append(dict(step=step,**details,previous_base_center=list(previous.base['center']),
                        new_base_center=list(fresh.base['center']),sam_enrolled=fresh.sam_base is not None))
                    self.retention_log.append(dict(step=step,event='axial_slip_compensated',d_m=d))
                    evidence.update(tip=tip.tolist(),source='kinematic_tip_corrected_for_measured_axial_slip',
                        axial_slip_compensation=self.slip_compensations[-1])
                    retained['supported']=True;retained['method']='axial_slip_compensated';status='supported';compensated=True
                    transport_supported=(step-self.last_tip_step<=120 and self.transport_travel<=.6
                        and translation<=.10 and angle<=np.deg2rad(35))
                    occlusion_supported=(cap_ok or tip_patch) and step-self.last_tip_step<=120
                    evidence['transport_propagation']['supported']=bool(transport_supported)
        evidence['retention_status']=status
        if status=='supported':self.retention_misses=0;self.body_supported_count=0
        elif body_supported and self.body_supported_count<BODY_SUPPORTED_LIMIT:
            self.body_supported_count+=1;evidence['body_supported_count']=self.body_supported_count
            self.retention_log.append(dict(step=step,status='body_supported_holdover',count=self.body_supported_count,
                reason=retained.get('reason'),opening=opening))
            del self.retention_log[:-12]
            retained['holdover']=True;retained['supported']=True
            retained['limitation']='Body-and-opening hold-over; cap top not observed, no slip evidence either way'
            transport_supported=(transport_supported or (holdover_candidate and step-self.last_tip_step<=120 and self.transport_travel<=.6
                and translation<=.10 and angle<=np.deg2rad(35)))
            occlusion_supported=occlusion_supported or ((cap_ok or tip_patch) and holdover_candidate and step-self.last_tip_step<=120)
            evidence['transport_propagation']['supported']=bool(transport_supported)
            if self.last_tip_step!=step and (occlusion_supported or transport_supported):
                evidence['source']='dated_tip_kinematics_with_wrist_body_and_finger_opening_holdover'
        elif inserting or self.grasp_confirmed_step is not None:
            self.retention_misses+=1;evidence['retention_misses']=self.retention_misses
            self.retention_log.append(dict(step=step,status=status,misses=self.retention_misses,inserting=inserting,
                reason=retained.get('reason'),method=retained.get('method'),opening=opening))
            del self.retention_log[:-12]
            message=('Insertion requires stable current wrist cap; possible slip or occlusion' if inserting
                     else 'Confirmed grasp requires current wrist retention; possible slip or occlusion')
            if self.soft_retain and (self.soft_since is not None or status=='lost' or self.retention_misses>=RETENTION_MISS_LIMIT):
                if self.soft_since is None:
                    self.soft_since=step;print(f'[soft_retain] continue on kinematics at step {step}: {message} ({status})',flush=True)
                self.retention_log.append(dict(step=step,event='soft_retain_continue',status=status,inserting=inserting))
                del self.retention_log[:-12]
                evidence.update(soft_retain=True,soft_since=self.soft_since)
                return tip,axis
            if status=='lost' or self.retention_misses>=RETENTION_MISS_LIMIT:
                raise ActionError(message+(' (lost)' if status=='lost' else f' ({self.retention_misses} consecutive frames)'))
            raise RetentionUncertain(message+f'; re-observing ({self.retention_misses}/{RETENTION_MISS_LIMIT})')
        if self.last_tip_step!=step and not (occlusion_supported or transport_supported):
            if self.soft_retain and self.grasp_confirmed_step is not None:
                if self.soft_since is None:
                    self.soft_since=step;print(f'[soft_retain] continue on kinematics at step {step}: tip unsupported',flush=True)
                evidence.update(soft_retain=True,soft_since=self.soft_since)
                return tip,axis
            raise ActionError('Held tube tip not supported by current RGB; stop before further motion')
        return tip,axis

    CAP_FROM_TIP=.1404
    MAX_SLIP_COMPENSATIONS=2

    def axial_slip(self,obs,retained,tip,axis):
        """Estimate an axial slide of the tube in the fingers from the cap shift.

        A cap top that moved along the projected tube axis, with unchanged
        diameter and no lateral component, is the same cap further along the
        tube: the tube slid in the fingers (typically pushed up by the rack).
        Returns (d_metres, details) or (None, details). Image evidence only.
        """
        from .cap_retention import CapRetention
        if not isinstance(self.retention,CapRetention):return None,dict(reason='no colour baseline')
        base=self.retention.base;current=None
        fit=lambda c:isinstance(c,dict) and 'center' in c and 'ellipse_axes' in c
        for name,a in (retained.get('attempts') or {}).items():
            if isinstance(a,dict) and fit(a.get('current')):current=a['current'];break
        if current is None:
            top=(retained.get('top_geometry') or {}).get('current')
            if fit(top):current=top
        if current is None:return None,dict(reason='no current cap-top fit')
        cam=nominal_cameras(obs['state'])['cam_left_wrist']
        cap=tip+self.CAP_FROM_TIP*axis
        uv,depth=project(cam,[cap,cap+.01*axis])
        if min(depth)<=0:return None,dict(reason='cap behind camera')
        u=uv[1]-uv[0];norm=float(np.linalg.norm(u))
        if norm<1e-6:return None,dict(reason='axis degenerate in image')
        u/=norm;shift=np.array(current['center'])-np.array(base['center'])
        along=float(shift@u);perp=float(np.linalg.norm(shift-along*u))
        diameter=float(max(current['ellipse_axes'])/max(base['ellipse_axes']))
        ds=np.linspace(-.01,.01,401);best=None
        for d in ds:
            pred,_=project(cam,cap+d*axis);err=float(np.linalg.norm((pred[0]-uv[0])-shift))
            if best is None or err<best[1]:best=(float(d),err)
        details=dict(along_px=along,perp_px=perp,diameter_ratio=diameter,d_m=best[0],residual_px=best[1])
        if perp>4. or not .90<=diameter<=1.12 or abs(best[0])>.008 or best[1]>3.:return None,details
        return best[0],details

    def phase_rebase(self,obs,step,reason):
        """Re-enroll the cap baseline at a phase boundary, once per tube.

        Allowed only with a confirmed grasp, finger opening unchanged since
        confirmation (a dropped tube lets the fingers close), current wrist
        body support at the predicted landmarks and a recently seen head tip.
        The previous baseline is kept in the log; a failed fit keeps it active.
        """
        from .cap_retention import CapRetention
        if self.grasp_confirmed_step is None or getattr(self,'rebased_step',None) is not None:return False
        e=self.evidence or {}
        opening=float(obs['state']['left_ee_joint_state'][0])
        if self.grasp_opening is None or abs(opening-self.grasp_opening)>.03:return False
        if not (e.get('wrist_body_support') or {}).get('supported'):return False
        if step-self.last_tip_step>20:return False
        rgb=obs['vision']['cam_left_wrist']['color']
        previous=self.retention
        try:fresh=CapRetention(rgb,expected=previous.base['center'] if isinstance(previous,CapRetention) else None)
        except ActionError as exc:
            self.retention_log.append(dict(step=step,event='phase_rebase_refused',reason=str(exc)));return False
        if isinstance(previous,CapRetention):
            agreement=CapRetention.compare(fresh.base,previous.base)
            if not (agreement['supported'] and .85<=agreement['area_ratio']<=1.15 and .93<agreement['diameter_ratio']<1.07):
                self.retention_log.append(dict(step=step,event='phase_rebase_refused',reason='fresh cap fit disagrees with the enrolled baseline',
                    center_displacement_px=agreement['center_displacement_px'],area_ratio=agreement['area_ratio'],diameter_ratio=agreement['diameter_ratio']))
                return False
        fresh.enroll_sam(rgb,step);fresh.set_depth_reference(wrist_depth(obs))
        self.retention=fresh;self.rebased_step=step;self.retention_misses=0
        self.retention_log.append(dict(step=step,event='phase_rebase',reason=reason,opening=opening,
            previous_base_center=list(previous.base['center']) if isinstance(previous,CapRetention) else None,
            new_base_center=list(fresh.base['center']),sam_enrolled=fresh.sam_base is not None))
        return True

    @staticmethod
    def cap_absent_not_displaced(retained):
        """True when every method failed to FIND a cap top, none measured a displacement."""
        if retained.get('method')=='sam2_full_cap' or retained.get('method')=='sam2_full_cap_contact':return False
        attempts=retained.get('attempts') or {}
        if not attempts:return False
        for name,a in attempts.items():
            reason=str(a.get('reason',''))
            if name=='sam2':
                if 'score insufficient' not in reason and 'missing or ambiguous' not in reason and 'unavailable' not in reason:return False
            elif 'missing or ambiguous' not in reason:return False
        return True

    def classify_retention(self,retained,opening,in_hole=False):
        """supported / uncertain / lost. Only physical or unambiguous image evidence is 'lost'."""
        if retained.get('supported'):return 'supported'
        if self.grasp_opening is not None and (opening<self.grasp_opening-.08 or opening>.8):return 'lost'
        if retained.get('method')=='sam2_full_cap' and retained.get('mask_iou',1.)<.5:
            if not (in_hole and self.grasp_opening is not None and -.045<=opening-self.grasp_opening<=.01):return 'lost'
        return 'uncertain'

    def context(self):return self.evidence

    def refine_upright_cap_x(self,obs,tip,axis):
        """Observe horizontal cap position when fingers hide the center tip.

        Only world X is refined: head camera X is horizontal; Y/depth from a
        tiny cap ellipse is poorly conditioned. Height remains kinematic.
        """
        cam=nominal_cameras(obs['state'])['cam_head'];cap=tip+.12*axis
        pixel,_=project(cam,cap);hsv=cv2.cvtColor(obs['vision']['cam_head']['color'],cv2.COLOR_RGB2HSV)
        mask=cv2.inRange(hsv,np.array([8,20,190]),np.array([35,255,255]))
        count,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
        candidates=[i for i in range(1,count) if 40<stats[i,4]<600 and np.linalg.norm(centers[i]-pixel[0])<12]
        if len(candidates)!=1:raise ActionError('Need unique current held head cap for horizontal alignment')
        center=centers[candidates[0]]
        ray=cam['camera_to_world'][:3,:3]@np.linalg.solve(cam['K'],np.r_[center,1.])
        origin=cam['camera_to_world'][:3,3];observed=origin+ray*((cap[2]-origin[2])/ray[2])
        correction=float(observed[0]-cap[0])
        if abs(correction)>.015:raise ActionError('Held cap horizontal correction too large')
        tip=tip.copy();tip[0]+=correction
        pose=np.array(obs['state']['left_ee_pose']);self.tip_local=rotation(pose[3:]).T@(tip-pose[:3])
        self.evidence.update(cap_x_refinement=dict(pixel=center.tolist(),delta_x=correction,height_observed=False),tip=tip.tolist())
        return tip

