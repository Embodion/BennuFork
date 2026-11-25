"""Rack-relative insertion reference interface."""
import json
import numpy as np
from .paths import DATA
from .controller import ActionError


OUTER_HOLES=(0,4)
CENTER_HOLE=2


class InsertionReference:
    def __init__(self,hole_index,path=None,arm=None):
        raise ActionError('historical insertion references are not part of this package')

    def target(self,rack,phase,tip=None):
        """Interpolate the teacher's commanded tip path by CURRENT estimated depth.

        Only the lateral path is sampled; motion increments remain bounded by
        the local controller. This does not import historical world positions.
        """
        r=np.asarray(rack['rotation']);hole=np.asarray(rack['holes'][self.record['hole_index']])
        if phase=='above_hole':local=np.asarray(self.record['entry_tip_hole']).copy()
        elif phase=='insert':
            local=np.asarray(self.record['seated_tip_hole']).copy()
            if tip is not None:
                points=np.array([x['commanded_tip_hole'] for x in self.record['trajectory'] if x['phase']=='insert'])
                order=np.argsort(points[:,2]);points=points[order]
                current=r.T@(np.asarray(tip)-hole)
                for j in (0,1):local[j]=np.interp(max(local[2],current[2]-.004),points[:,2],points[:,j])
        else:raise ActionError('Unsupported insertion reference phase')
        world=hole+r@local
        self.last=dict(reference_id=self.record['id'],phase=phase,target_tip_hole=local.tolist(),
            target_tip_world=world.tolist(),source=('successful_twin_relative_path_aligned_to_current_RGB_rack'
                if self.record['id'].startswith('online_twin:') else 'historical_relative_path_aligned_to_current_RGB_rack'))
        return world

    def yaw(self,rack):
        r=np.asarray(rack['rotation'])
        return float(np.arctan2(r[1,0],r[0,0])+self.record['wrist_yaw_in_rack'])

    def retreat(self,rack):return np.asarray(rack['rotation'])@self.record['retreat_delta_hole']

    def context(self):
        return dict(id=self.record['id'],source=self.record['source'],last_transfer=self.last,
            entry_tip_hole=self.record['entry_tip_hole'],seated_tip_hole=self.record['seated_tip_hole'],
            wrist_yaw_in_rack=self.record['wrist_yaw_in_rack'],release_opening=self.record['release_opening'],
            retreat_delta_hole=self.record['retreat_delta_hole'],trajectory_samples=len(self.record['trajectory']),
            limitation='One successful historical layout; current metric pose and contact still need observation checks.')
