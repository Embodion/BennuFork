"""Policy shell shared by every fold mode: observation cleaning, action execution, logging. Never imports the simulator
or any controller; subclasses choose the controller (policy.Policy: hold/scripted/visual, obsd_policy.ObsdPolicy: obsd)."""
import json
import os
import time
from pathlib import Path
import numpy as np
from .controller import execute,execute_dual,execute_parallel,project_motion,ActionError
from .observations import clean_observation,save_observation
from .paths import DATA,initialize

MODES=('hold','scripted','visual','obsd')

class Shell:
    def __init__(self,cfg):
        initialize();self.cfg=cfg
        self.mode=str(cfg.get('mode','hold'))
        if self.mode not in MODES:raise ValueError('Unknown policy mode')
        self.task=str(cfg.get('task_name','fold_clothes'))
        self.run=Path(os.environ.get('PG_FOLD_RUN_DIR',DATA/'runs/manual'));self.run.mkdir(parents=True,exist_ok=True)
        self.episode=-1;self.reset()

    def reset(self):
        self.episode+=1;self.tick=0;self.calls=0;self.phase='observe';self.obs=None;self.initial_robot=None;self.history=[]
        self.last_qpos=None;self.controller=self.make_controller();self.stop_reason=None

    def make_controller(self):
        return None

    def snapshot_for_log(self):
        return None

    def update_obs(self,obs):
        try:self.obs=clean_observation(obs)
        except ValueError as exc:
            if self.obs is None or 'Nonfinite' not in str(exc):raise
            bad=dict(obs);bad['state']={k:v for k,v in obs.get('state',{}).items() if k not in self.obs['state']}
            fresh=clean_observation(dict(bad,state={}))
            self.obs=dict(fresh,state=self.obs['state'])
            if not self.stop_reason:self.stop_reason=f'ValueError: {exc} (holding last finite state)'
        self.tick+=1
        if self.initial_robot is None:self.initial_robot={s:self.obs['state'].get(s+'_ee_pose') for s in ('left','right')}

    def context(self):
        return self.controller.context() if self.controller else None

    def get_action(self):
        if self.obs is None:raise ValueError('Observation required')
        started=time.monotonic()
        feedback=[];snapshot=None
        try:
            snapshot=self.snapshot_for_log()
            if self.controller is None or self.stop_reason:
                proposal=dict(skill='hold',arm='left',phase='observe',steps=10)
            else:
                proposal=self.controller.proposal(self.obs,self.tick-1,self.initial_robot,snapshot)
            requested=dict(proposal);exec_kw=proposal.pop('executor',{}) if isinstance(proposal,dict) else {}
            if proposal.get('skill')=='dual':
                actions,proposal=execute_dual(proposal,self.obs['state'])
            elif proposal.get('skill')=='parallel':
                actions,proposal,feedback=execute_parallel(proposal,self.obs['state'])
            else:
                proposal,feedback=project_motion(proposal,self.obs['state'])
                actions=execute(proposal,self.obs['state'],**exec_kw)
        except (ActionError,ValueError,TypeError,KeyError,RuntimeError,IndexError) as exc:
            self.stop_reason=f'{type(exc).__name__}: {exc}'
            feedback=[f'Rejected action: {exc}. Holding for the rest of the episode.']
            requested=None;proposal=dict(skill='hold',arm='left',phase='recover',steps=25)
            actions=execute(proposal,self.obs['state'])
        want=getattr(self.controller,'save_frame',None) if self.controller else None
        frame=save_observation(self.obs,self.run/'frames'/f'{self.episode:03d}_{self.calls:04d}') if (self.calls%5==0 or want) else None
        if frame is not None and want:frame['tag']=want
        if want:self.controller.save_frame=None
        self.phase=proposal.get('phase','unknown')
        qpos=np.concatenate([self.obs['state'][f'{side}_arm_joint_state'] for side in ('left','right')])
        row=dict(episode=self.episode,decision=self.calls,obs_step=self.tick-1,phase=self.phase,mode=self.mode,observation=frame,
                 state=self.obs['state'],proposal=proposal,requested_proposal=requested,controller_feedback=feedback,
                 n_actions=len(actions),qpos_delta_l2=float(np.linalg.norm(qpos-self.last_qpos)) if self.last_qpos is not None else None,
                 stop_reason=self.stop_reason,seconds=time.monotonic()-started,diagnostic=self.context())
        with (self.run/'decisions.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        self.last_qpos=qpos.copy();self.calls+=1
        return actions

    def on_trial_end(self,result=None):
        with (self.run/'episodes.jsonl').open('a') as f:
            f.write(json.dumps(dict(episode=self.episode,result=result,stop_reason=self.stop_reason,diagnostic=self.context()))+'\n')
