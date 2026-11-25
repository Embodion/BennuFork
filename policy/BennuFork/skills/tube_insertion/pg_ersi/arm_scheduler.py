"""Observe at the next arm boundary without padding the shorter arm's path.

Pending actions were bounded by the ordinary executor. A controller is called
again only after ALL actions in its previous chunk have actually executed.
"""
from .controller import execute, project_motion, ActionError


class ArmScheduler:
    def __init__(self):
        self.pending={s:[] for s in ('left','right')};self.proposals={}
        self.fast=False

    def ready(self,arm):return not self.pending[arm]

    def execute(self,proposal,state):
        if proposal.get('skill')!='parallel' or set(proposal.get('arms',{}))!={'left','right'}:
            raise ActionError('Scheduler requires both arms')
        feedback=[];continued=[]
        for arm in ('left','right'):
            if self.ready(arm):
                child=proposal['arms'][arm]
                if child.get('arm')!=arm:raise ActionError('Scheduled arm mismatch')
                applied,notes=project_motion(child,state)
                transit=applied.get('phase') in ('approach','align','retreat') and 'precision_descent' not in applied.get('tags',[])
                open_hand=applied.get('gripper',0)>.8
                if transit and (self.fast or 'fast_home' in applied.get('tags',[])):translation,rotation=.019,9.
                elif transit:translation,rotation=.012,6.
                else:translation,rotation=.006,3.
                self.pending[arm]=execute(applied,state,translation_step=translation,rotation_step_degrees=rotation)
                self.proposals[arm]=applied
                feedback.extend(arm+': '+note for note in notes)
            else:continued.append(arm)
        n=min(len(v) for v in self.pending.values());actions=[]
        for i in range(n):
            action={}
            for arm in ('left','right'):
                for suffix in ('ee_pose','ee_joint_state'):
                    key=arm+'_'+suffix;action[key]=self.pending[arm][i][key]
            actions.append(action)
        for arm in ('left','right'):self.pending[arm]=self.pending[arm][n:]
        applied={**proposal,'arms':dict(self.proposals),
            'tags':['continued_'+arm+'_bounded_chunk' for arm in continued]}
        return actions,applied,feedback

    def cancel(self):
        self.pending={s:[] for s in ('left','right')}
