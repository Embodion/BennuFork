import json
from pathlib import Path
import numpy as np
from .controller import ActionError,quat,vector
from .rigid import compose_pose,rotation,quaternion,relative_pose
from .observations import STATE_KEYS
from .grasp import check_trackable_boxes,CAMERAS
from .paths import ROOT


def exact(obj,keys):
    if not isinstance(obj,dict):raise ValueError('Expected grasp-reference JSON object')
    expected=set(keys.split());missing=expected-set(obj);extra=set(obj)-expected
    if missing or extra:raise ValueError(f'Grasp-reference fields: missing={sorted(missing)}, unexpected={sorted(extra)}')


def axis_frame(axis,up=(0.,0.,1.)):
    """Right-handed tube frame: +Y tip-to-cap, +Z normal projected off axis."""
    y=vector(axis,3);norm=np.linalg.norm(y)
    if norm<1e-6:raise ActionError('Tube axis must be nonzero')
    y=y/norm;z=vector(up,3);z=z-y*np.dot(y,z)
    if np.linalg.norm(z)<1e-6:raise ActionError('Tube axis cannot be parallel to table normal')
    z=z/np.linalg.norm(z)
    return quaternion(np.column_stack((np.cross(y,z),y,z)))


def canonical_anchor(record,waypoint):
    old=record['anchors']['grasp']['wrist_pose_object_local']
    up=-rotation(old[3:])[:,0]
    frame=[0,0,0,*axis_frame([0,1,0],up)]
    return relative_pose(frame,record['anchors'][waypoint]['wrist_pose_object_local'])






class ReferenceAlignment:
    def __init__(self,record):
        self.record=record;self.last=None;self.pregrasp_estimate=None;self.visual_reference=None;self.track=None

    def context(self):
        return dict(reference_id=self.record['id'],last_transfer=self.last,
                    current_object_pose_verified=False,
                    pose_source='current_RGB_stereo_nominal_calibration' if self.visual_reference else 'model_estimate_from_current_RGB_and_proprioception',
                    target_track=self.track.context() if self.track else None,
                    alignment='tube_axis_plus_world_up; arbitrary object roll discarded')

    def resolve_visual(self,proposal,obs,step):
        """Resolve an observation-local stereo candidate; never accept model XYZ."""
        from .metric_tubes import locate_tubes,wrist_support
        exact({k:v for k,v in proposal.items() if k not in ('tags','explanation')},
              'skill arm phase template_id waypoint candidate_id observation_step steps')
        if proposal['skill']!='visual_template_move':raise ActionError('Expected visual_template_move')
        if type(proposal['observation_step']) is not int or proposal['observation_step']!=step:
            raise ActionError('Visual candidate must refer to current observation_step')
        result=locate_tubes(obs)
        matches=[c for c in result['candidates'] if c['candidate_id']==proposal['candidate_id']]
        if len(matches)!=1:raise ActionError('Requested stereo candidate unavailable; keep open and reacquire both views')
        candidate=matches[0]
        if proposal['waypoint']=='grasp' and not candidate['precision_ready']:
            raise ActionError('Stereo pixel sensitivity exceeds8mm; only pregrasp approach permitted')
        support=wrist_support(obs,candidate['position'],candidate['axis_world'],candidate['cap_surface_position'])
        if support['status']!='supported':raise ActionError('Current wrist RGB does not support projected body/cap')
        translated={k:proposal[k] for k in ('arm','phase','template_id','waypoint','steps')}
        translated.update(skill='template_move',tube_boxes=candidate['tube_boxes'],object_pose_estimate=dict(
            position=candidate['position'],axis_world=candidate['axis_world'],observation_step=step,source='current_rgb_proprio_estimate'))
        action=self.resolve(translated,obs,step)
        self.visual_reference=dict(candidate=candidate,observed_step=step)
        self.last['visual_geometry']=candidate;self.last['wrist_support']=support
        self.last['note']='Target grounded in current RGB stereo; nominal camera and detector biases remain'
        from .target_track import TargetTrack
        self.track=TargetTrack(candidate,step)
        if proposal['waypoint']=='pregrasp':
            action=self.track.motion(self.record,obs,step,'pregrasp',proposal['steps'])
        else:
            self.track.pregrasp_reached=True;self.track.descending=True
        return action

    def resolve_tracked(self,proposal,obs,step):
        exact({k:v for k,v in proposal.items() if k not in ('tags','explanation')},
              'skill arm phase template_id waypoint observation_step steps')
        if proposal['skill']!='tracked_template_move' or proposal['arm']!='left' or proposal['phase']!='approach':
            raise ActionError('Tracked action only supports left open approach')
        if proposal['template_id']!=self.record['id']:raise ActionError('Unknown template')
        if type(proposal['observation_step']) is not int or proposal['observation_step']!=step:
            raise ActionError('Tracked action requires current observation_step')
        if self.track is None:raise ActionError('Initialize target using a current visual_template_move candidate')
        action=self.track.motion(self.record,obs,step,proposal['waypoint'],proposal['steps'])
        self.last=dict(waypoint=proposal['waypoint'],target_wrist_pose=self.track.target(
            self.record,'grasp' if proposal['waypoint']=='grasp' else 'pregrasp'),
            note='Dated stereo target revalidated against current images; see target_track evidence')
        self.visual_reference=dict(candidate=self.track.candidate,observed_step=self.track.stereo_step)
        return action

    def resolve(self,proposal,obs,step):
        if not isinstance(proposal,dict):raise ActionError('Expected template_move object')
        exact({k:v for k,v in proposal.items() if k not in ('tags','explanation')},
              'skill arm phase template_id waypoint object_pose_estimate tube_boxes steps')
        if proposal['skill']!='template_move' or proposal['arm']!='left' or proposal['phase']!='approach':raise ActionError('Template transfers only support left open approach')
        if proposal['template_id']!=self.record['id']:raise ActionError('Unknown reference template')
        waypoint=proposal['waypoint']
        if waypoint not in ('pregrasp','grasp'):raise ActionError('Only pregrasp/grasp pose transfers permitted')
        estimate=proposal['object_pose_estimate']
        if not isinstance(estimate,dict):raise ActionError('Expected object_pose_estimate object')
        orientation='axis_world' if 'axis_world' in estimate else 'quaternion_wxyz'
        exact(estimate,f'position {orientation} observation_step source')
        if type(estimate['observation_step']) is not int or estimate['observation_step']!=step or estimate['source']!='current_rgb_proprio_estimate':
            raise ActionError('Require fresh current RGB/proprioception pose estimate, never a reference pose or GT')
        position=vector(estimate['position'],3)
        axis=vector(estimate['axis_world'],3) if orientation=='axis_world' else rotation(quat(estimate['quaternion_wxyz']))[:,1]
        q=axis_frame(axis)
        if np.linalg.norm(position)>3:raise ActionError('Object estimate outside local workspace')
        if abs(rotation(q)[2,1])>.25:raise ActionError('This top-down reference requires a nearly horizontal tube axis')
        boxes=proposal['tube_boxes']
        if not isinstance(boxes,dict) or set(boxes)!=set(CAMERAS):raise ActionError('Both current camera localizations required')
        check_trackable_boxes(obs,boxes)
        pose=np.r_[position,q].tolist()
        pretarget=compose_pose(pose,canonical_anchor(self.record,'pregrasp'))
        if waypoint=='grasp':
            if self.pregrasp_estimate is None:raise ActionError('Visit pregrasp before descending to grasp')
            prior=np.array(self.pregrasp_estimate)
            if np.linalg.norm(position-prior[:3])>.02 or abs(np.dot(q,prior[3:]))<np.cos(np.deg2rad(10)/2):
                raise ActionError('Object estimate changed; re-establish pregrasp first')
            if not self.last or self.last['waypoint']!='grasp':
                self.require_reached(obs,pretarget,'Reach pregrasp with correct orientation before descending')
        target=compose_pose(pose,canonical_anchor(self.record,waypoint))
        approach=rotation(target[3:])[:,0]
        downward_angle=float(np.rad2deg(np.arccos(np.clip(-approach[2],-1,1))))
        if downward_angle>20:raise ActionError(f'Transferred approach is {downward_angle:.1f}deg from downward; require <=20deg')
        steps=proposal['steps']
        if type(steps) is not int or not 1<=steps<=25:raise ActionError('steps must be1..25')
        applied=dict(skill='move_delta',arm='left',phase='approach',gripper=1.,steps=steps,
                     delta_xyz=(np.array(target[:3])-np.array(obs['state']['left_ee_pose'][:3])).tolist(),target_quaternion=target[3:])
        self.last=dict(waypoint=waypoint,target_wrist_pose=target,estimate=estimate,
                       canonical_object_pose=pose,angle_to_world_down_degrees=downward_angle,
                       note='Axis/gravity transfer; position and tube identity still unverified')
        self.visual_reference=None
        self.track=None
        if waypoint=='pregrasp':self.pregrasp_estimate=pose
        return applied

    @staticmethod
    def require_reached(obs,target,message):
        actual=vector(obs['state']['left_ee_pose'],7)
        if np.linalg.norm(actual[:3]-target[:3])>.008 or abs(np.dot(quat(actual[3:]),quat(target[3:])))<np.cos(np.deg2rad(3)/2):
            raise ActionError(message)

    def before_close(self,obs,step=None):
        if self.track is not None:
            if step is None:raise ActionError('Tracked closure needs current observation_step')
            self.track.before_close(self.record,obs,step)
            return
        if not self.last or self.last['waypoint']!='grasp':raise ActionError('Object-relative mode requires transferred pregrasp then grasp before closing')
        self.require_reached(obs,self.last['target_wrist_pose'],'Transferred grasp target not reached; keep gripper open')
        if self.visual_reference is not None:
            from .metric_tubes import wrist_support
            c=self.visual_reference['candidate']
            support=wrist_support(obs,c['position'],c['axis_world'],c['cap_surface_position'])
            if support['status']!='supported':raise ActionError('Current wrist body/cap support lost; keep gripper open')


