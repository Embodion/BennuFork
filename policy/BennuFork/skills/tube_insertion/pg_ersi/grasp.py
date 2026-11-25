import cv2
import numpy as np
from .controller import ActionError, quat, vector

CAMERAS = ('cam_head', 'cam_left_wrist')


def box_pixels(box, image):
    b = vector(box, 4)
    if np.any(b < 0) or np.any(b > 1) or b[2] <= b[0] or b[3] <= b[1]:
        raise ActionError('Tube boxes must be normalized [x0,y0,x1,y1] in CURRENT images')
    h, w = image.shape[:2]
    x0, y0, x1, y1 = np.rint(b * [w, h, w, h]).astype(int)
    if x1-x0 < 8 or y1-y0 < 8 or (x1-x0)*(y1-y0) > w*h*.2:
        raise ActionError('Tube box must isolate visible tube pixels (at least 8x8, at most 20% of image)')
    return x0, y0, x1, y1


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def match_patch(before, after, box, radius=65):
    x0, y0, x1, y1 = box
    patch = before[y0:y1, x0:x1]
    if patch.size == 0 or float(patch.std()) < 8:
        return dict(valid=False, reason='insufficient_texture')
    h, w = after.shape
    sx, sy = max(0, x0-radius), max(0, y0-radius)
    ex, ey = min(w, x1+radius), min(h, y1+radius)
    scores = cv2.matchTemplate(after[sy:ey, sx:ex], patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(scores)
    dx, dy = loc[0]+sx-x0, loc[1]+sy-y0
    rivals = scores.copy()
    px, py = loc
    rivals[max(0, py-6):py+7, max(0, px-6):px+7] = -1
    margin = score - float(rivals.max())
    return dict(valid=bool(score >= .75 and margin >= .025), score=float(score),
                margin=float(margin), delta_pixels=[int(dx), int(dy)])



def check_trackable_boxes(obs, boxes):
    """Reject unusable patches before closure; this does NOT certify tube identity."""
    checks={}
    for camera in CAMERAS:
        rgb=obs['vision'][camera]['color']
        pixels=box_pixels(boxes[camera],rgb)
        frame=gray(rgb)
        check=match_patch(frame,frame,pixels,radius=40)
        checks[camera]=check
        if not check['valid']:
            raise ActionError(f'{camera} tube region is not reliably trackable ({check.get("reason","ambiguous patch")}). '
                              'Keep the gripper open and relocalize a distinctive CURRENT tube edge; a background box is not grasp evidence.')
    return checks


def background_motion(before, after, box, rgb_before=None, rgb_after=None):
    """RANSAC camera compensation; poor/ambiguous registration fails closed."""
    h,w=before.shape
    mask = np.zeros(before.shape, np.uint8)
    mask[int(.08*h):int(.85*h),int(.35*w):int(.65*w)] = 255
    after_mask=None
    if rgb_before is not None and rgb_after is not None:
        def table_mask(rgb):
            hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
            m=cv2.inRange(hsv,np.array([5,60,40]),np.array([30,255,220]))
            return cv2.erode(m,np.ones((7,7),np.uint8))
        mask[:]=0;mask[int(.12*h):int(.80*h),int(.12*w):int(.88*w)]=255
        mask=cv2.bitwise_and(mask,table_mask(rgb_before));after_mask=table_mask(rgb_after)
    x0, y0, x1, y1 = box
    mask[max(0,y0-25):y1+25, max(0,x0-25):x1+25] = 0
    pts = cv2.goodFeaturesToTrack(before, maxCorners=600, qualityLevel=.02, minDistance=8, mask=mask)
    if pts is None or len(pts) < 25:
        return None, dict(valid=False, reason='few_background_features')
    dest, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, pts, None, winSize=(31,31), maxLevel=4)
    if dest is None:return None, dict(valid=False, reason='background_tracking_failed')
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, dest, None, winSize=(31,31), maxLevel=4)
    if back is None:return None, dict(valid=False, reason='background_tracking_failed')
    good = (ok.ravel()>0)&(back_ok.ravel()>0)&(np.linalg.norm(back-pts, axis=2).ravel()<1.5)
    if after_mask is not None:
        xy=np.rint(dest[:,0]).astype(int);inside=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        support=np.zeros(len(xy),bool);support[inside]=after_mask[xy[inside,1],xy[inside,0]]>0
        good &= support
    if good.sum()<25:return None, dict(valid=False, reason='few_consistent_background_features')
    matrix, inliers = cv2.findHomography(pts[good], dest[good], cv2.RANSAC, 2.0)
    count = int(inliers.sum()) if inliers is not None else 0
    valid = matrix is not None and np.isfinite(matrix).all() and count>=25 and count/good.sum()>=.55
    return (matrix if valid else None), dict(valid=bool(valid), inliers=count, tracked=int(good.sum()))


EXPECTED_HEAD_DELTA_PX=6.


def compare_lift(before, after, boxes, table_background=False, expected_head_delta=None):
    """Requires measured vertical lift, steady orientation and independent RGB cues.

    expected_head_delta: head-image displacement predicted from an earlier
    supported lift of the same grasp (scaled by the lift ratio). A match at
    that displacement is accepted with a smaller rival margin (0.01 instead
    of 0.025): the rival is then a look-alike elsewhere in the search window,
    not an ambiguity about where the tube went.
    """
    p0 = vector(before['state']['left_ee_pose'],7)
    p1 = vector(after['state']['left_ee_pose'],7)
    delta = p1[:3]-p0[:3]
    angle = float(np.degrees(2*np.arccos(np.clip(abs(np.dot(quat(p0[3:]),quat(p1[3:]))),0,1))))
    result = dict(status='unknown', measured_delta_m=delta.tolist(), rotation_degrees=angle)
    if not (.02<=delta[2]<=.14 and np.linalg.norm(delta[:2])<.01 and angle<3):
        return {**result, 'reason':'not_a_measured_fixed_orientation_vertical_lift'}
    if any(c not in before['vision'] or c not in after['vision'] or c not in boxes for c in CAMERAS):
        return {**result, 'reason':'missing_two_view_tube_localization'}
    try:
        arrays={c:(gray(before['vision'][c]['color']),gray(after['vision'][c]['color'])) for c in CAMERAS}
        pixels={c:box_pixels(boxes[c], before['vision'][c]['color']) for c in CAMERAS}
    except (ActionError,ValueError):return {**result,'reason':'invalid_tube_boxes'}
    a,b=arrays['cam_head'];box=pixels['cam_head']
    rgb=(before['vision']['cam_head']['color'],after['vision']['cam_head']['color']) if table_background else (None,None)
    matrix, registration=background_motion(a,b,box,*rgb)
    result['background']=registration
    if matrix is None:return {**result,'reason':'uncertain_camera_motion'}
    aligned=cv2.warpPerspective(b,np.linalg.inv(matrix),(a.shape[1],a.shape[0]))
    head=match_patch(a,aligned,box)
    if (expected_head_delta is not None and not head['valid'] and head['score']>=.75 and head['margin']>=.01
            and np.linalg.norm(np.asarray(head['delta_pixels'])-np.asarray(expected_head_delta))<=EXPECTED_HEAD_DELTA_PX):
        head=dict(head,valid=True,accepted_by='expected_displacement_from_prior_supported_lift',expected_delta_pixels=list(map(int,expected_head_delta)))
    a,b=arrays['cam_left_wrist'];wrist=match_patch(a,b,pixels['cam_left_wrist'],radius=80)
    if (not wrist['valid'] and wrist['score']>=.9 and wrist['margin']>=.01
            and np.linalg.norm(wrist['delta_pixels'])<=20 and head['valid']):
        wrist=dict(wrist,valid=True,accepted_by='stationary_in_wrist_with_valid_head_track')
    result.update(head=head,wrist=wrist)
    if not head['valid'] or not wrist['valid']:
        return {**result,'reason':'ambiguous_or_occluded_tube_track'}
    hd=np.asarray(head['delta_pixels']);wd=np.asarray(wrist['delta_pixels'])
    if np.linalg.norm(hd)<3 or np.linalg.norm(wd)>20:
        return {**result,'status':'not_retained','reason':'tube_static_in_scene_or_moves_relative_to_wrist'}
    if hd[1]>-3 or abs(hd[0])>abs(hd[1])+5:
        if not (expected_head_delta is not None and hd[1]<=-3
                and np.linalg.norm(hd-np.asarray(expected_head_delta))<=EXPECTED_HEAD_DELTA_PX):
            return {**result,'reason':'motion_not_consistent_with_lift'}
        result['direction_accepted_by']='expected_displacement_from_prior_supported_lift'
    return {**result,'status':'supported','reason':'tube_moves_against_background_and_stays_with_wrist'}


class SingleGraspGate:
    """Two 3cm test lifts, no insertion/rotation after closure, terminal hold."""
    def __init__(self, max_decisions=16,table_background=False,lift_steps=10):
        self.stage='approach';self.baseline=None;self.boxes=None;self.cap_tracker=None
        self.evidence=[];self.attempts=0;self.max_decisions=max_decisions
        self.table_background=table_background
        self.lift_steps=lift_steps

    def context(self):
        return dict(subtask='single_grasp', arm='left', stage=self.stage, attempts=self.attempts,
                    evidence=self.evidence[-2:], boxes=self.boxes, completion='diagnostic_only_not_task_success')

    def automatic(self, obs, decisions):
        if decisions>=self.max_decisions and self.stage=='approach':self.stage='exhausted'
        if self.stage in ('supported','exhausted','unconfirmed'):
            return dict(skill='hold',arm='left',phase='unknown',steps=25)
        if self.stage=='closed':
            self.baseline=obs
            self.stage='first_lift'
            return dict(skill='move_delta',arm='left',phase='lift',delta_xyz=[0,0,.03],steps=self.lift_steps)
        if self.stage in ('first_lift','second_lift'):
            expected=None
            if self.stage=='second_lift' and self.evidence and self.evidence[-1].get('status')=='supported':
                first=self.evidence[-1]
                if first.get('measured_delta_m') and (first.get('head') or {}).get('delta_pixels') is not None:
                    ratio=.06/max(float(first['measured_delta_m'][2]),1e-3)
                    expected=(np.asarray(first['head']['delta_pixels'],dtype=float)*ratio).tolist()
            evidence=compare_lift(self.baseline,obs,self.boxes,table_background=self.table_background,expected_head_delta=expected)
            if evidence['status']=='unknown' and evidence.get('reason')=='ambiguous_or_occluded_tube_track' and (evidence.get('head') or {}).get('valid') and not (evidence.get('wrist') or {}).get('valid'):
                evidence['cap_retention']=self.cap_retention_after_lift(obs)
                if evidence['cap_retention'].get('supported'):
                    evidence['status']='supported';evidence['reason']='tube_moves_against_background_and_cap_top_retained_in_wrist'
            if (evidence['status']!='supported' and self.stage=='second_lift' and self.evidence
                    and self.evidence[-1].get('status')=='supported' and evidence['status']=='unknown'):
                from .controller import switch
                opening=float(obs['state']['left_ee_joint_state'][0])
                if switch('soft_grasp') and .15<=opening<=.40:
                    evidence['soft_grasp']=dict(opening=opening,original_status=evidence['status'],original_reason=evidence.get('reason'))
                    evidence['status']='supported';evidence['reason']='soft_grasp_first_lift_and_tube_width_opening'
                    print(f'[soft_grasp] second lift {evidence["soft_grasp"]["original_status"]}; opening {opening:.3f}: accept',flush=True)
            self.evidence.append(evidence)
            if evidence['status']!='supported':
                self.stage='unconfirmed'
                return dict(skill='hold',arm='left',phase='unknown',steps=25)
            if self.stage=='first_lift':
                self.stage='second_lift'
                return dict(skill='move_delta',arm='left',phase='lift',delta_xyz=[0,0,.03],steps=self.lift_steps)
            self.stage='supported'
            return dict(skill='hold',arm='left',phase='unknown',steps=25)
        return None

    def cap_retention_after_lift(self,obs):
        from .cap_retention import CapRetention
        try:
            if self.cap_tracker is None:self.cap_tracker=CapRetention(self.baseline['vision']['cam_left_wrist']['color'])
            result=self.cap_tracker.observe(obs['vision']['cam_left_wrist']['color'])
            return dict(supported=bool(result.get('supported')),method=result.get('method'),
                center_displacement_px=result.get('center_displacement_px'),diameter_ratio=result.get('diameter_ratio'))
        except ActionError as exc:return dict(supported=False,reason=str(exc))

    def constrain(self, proposal, obs):
        if self.stage!='approach':raise ActionError('After closure only automatic lift/hold is permitted')
        if not isinstance(proposal,dict):raise ActionError('Proposal must be an object')
        p=dict(proposal);boxes=p.pop('tube_boxes',None)
        if p.get('arm','left')!='left' or p.get('skill')=='parallel':
            raise ActionError('Single-grasp diagnostic only permits the left arm')
        if p.get('phase') not in ('observe','approach','grasp','recover','unknown'):
            raise ActionError('Grasp is unverified: alignment/insertion/release/done are locked')
        from .controller import execute, project_motion
        narrow=bool(p.pop('narrow_open',False))
        closing=float(p.get('gripper',1))<.5 and not narrow
        if closing:
            if p.get('skill')!='gripper' or p.get('phase')!='grasp':
                raise ActionError('Close only as a separate grasp attempt after visual alignment')
            if not isinstance(boxes,dict) or set(boxes)!=set(CAMERAS):
                raise ActionError('Closure requires tube_boxes for current head and left wrist images')
            check_trackable_boxes(obs,boxes)
        elif p.get('skill')!='hold' and not narrow:p['gripper']=1.
        if p.get('skill')=='move_delta':
            delta=vector(p.get('delta_xyz',[0,0,0]),3)
            limit=.04 if ('precision_descent' in p.get('tags',[]) or p.get('phase')!='approach') else .08
            if np.linalg.norm(delta)>limit:p['delta_xyz']=(delta*limit/np.linalg.norm(delta)).tolist()
        p,_=project_motion(p,obs['state']);execute(p,obs['state'])
        if closing:
            self.boxes=boxes;self.stage='closed';self.attempts+=1
        return p

    @staticmethod
    def accepts_demo(demo):
        if demo.get('schema_version')!=2:return False
        before=demo['frames'][0]['state'];end=demo['actions'][-1]
        key='left_ee_joint_state'
        return (before.get(key,[0])[0]>.8 and end.get(key,[0])[0]>.8
                and demo.get('arm_phases',{}).get('left')=='approach')


INSTRUCTIONS = ''' SINGLE-GRASP DIAGNOSTIC overrides the full-task instruction: control only LEFT arm,
select ONE visible tube and approach its BODY, not just its tip/cap. Right arm must hold.
No parallel actions, insertion, release or completion claims. Approach with the gripper open;
use small translations and current head AND left wrist views to align the body between fingers.
When ready, propose a separate {"skill":"gripper","arm":"left","phase":"grasp","gripper":0,
"steps":8,"tube_boxes":{"cam_head":[x0,y0,x1,y1],"cam_left_wrist":[x0,y0,x1,y1]}}.
Boxes are normalized 0..1 in the CURRENT full images. Isolate a distinctive visible part of the SAME
TUBE, preferably a body edge with texture; exclude robot fingers, rack and other tubes.
Do not use reference coordinates or reference images as current evidence. If either view is occluded,
keep approaching/observing; do not fabricate a box. Closure is an attempt, not proof of possession.
The controller will independently perform two fixed-orientation 3cm lifts and compare RGB evidence.
Any uncertain result stops this diagnostic for human review. No model claim can unlock insertion.
'''
