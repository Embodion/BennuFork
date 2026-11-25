"""Reuse single-arm geometry in world coordinates with a named active arm.

Both public X5 wrist camera mounts are identical. Only robot/camera key names
are exchanged; images, world poses and quaternion values are never reflected.
"""

def arm_view(obs, arm):
    if arm not in ('left', 'right'):
        raise ValueError('Unknown arm')
    if arm == 'left':
        return obs
    state = dict(obs['state'])
    for suffix in ('ee_pose', 'ee_joint_state', 'arm_joint_state'):
        for dst, src in (('left', 'right'), ('right', 'left')):
            key = src + '_' + suffix
            if key in obs['state']:
                state[dst + '_' + suffix] = obs['state'][key]
    vision = dict(obs['vision'])
    vision['cam_left_wrist'] = obs['vision']['cam_right_wrist']
    vision['cam_right_wrist'] = obs['vision']['cam_left_wrist']
    return {**obs, 'state': state, 'vision': vision}
