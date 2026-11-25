import numpy as np
from .controller import ActionError
from .metric_tubes import locate_tubes


def proposal(alignment,obs,step):
    shared=dict(arm='left',phase='approach',template_id=alignment.record['id'],observation_step=step,steps=1)
    if alignment.track is None:
        candidates=locate_tubes(obs)['candidates']
        if not candidates:raise ActionError('No current stereo candidate to initialize visual probe')
        candidate=min(candidates,key=lambda c:c['position'][0])
        return dict(skill='visual_template_move',waypoint='pregrasp',candidate_id=candidate['candidate_id'],**shared)
    track=alignment.track;e=track.observe(obs,step)
    if not e['approach_allowed']:
        reason = ('lost current head RGB support' if not e['head_supported'] else
                  f"stereo geometry expired (age {e['stereo_age_steps']} steps, limit 140)")
        raise ActionError(f'Visual probe {reason}; stopping for review')
    if track.descending:
        try:alignment.require_reached(obs,track.target(alignment.record,'grasp'),'Grasp not reached')
        except ActionError:
            return dict(skill='tracked_template_move',waypoint='grasp',**shared)
        track.before_close(alignment.record,obs,step)
        from .tracking_roi import wrist_tracking_box
        box=wrist_tracking_box(obs['vision']['cam_left_wrist']['color'],e['wrist'])
        return dict(skill='gripper',arm='left',phase='grasp',gripper=0.,steps=8,
                    tube_boxes={'cam_head':e['head_box'],'cam_left_wrist':box})
    try:alignment.require_reached(obs,track.target(alignment.record,'pregrasp'),'Pregrasp not reached')
    except ActionError:
        return dict(skill='tracked_template_move',waypoint='pregrasp',**shared)
    if not e['descent_allowed']:raise ActionError('At pregrasp but precise current support unavailable; stopping for review')
    return dict(skill='tracked_template_move',waypoint='grasp',**shared)
