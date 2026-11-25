import json
import os
import time
from pathlib import Path
import numpy as np
from .controller import execute,execute_parallel,project_motion,ActionError
from .observations import clean_observation,save_observation,inject_model_depth
from .paths import DATA,initialize

MODES=('hold','obsd')

class Policy:
    def __init__(self,cfg):
        initialize();self.cfg=cfg
        self.mode=str(cfg.get('mode','hold'))
        if self.mode not in MODES:raise ValueError('Unknown policy mode')
        self.task=str(cfg.get('task_name','pour_liquid_into_cup'))
        self.run=Path(os.environ.get('PG_POUR_RUN_DIR',DATA/'runs/manual'));self.run.mkdir(parents=True,exist_ok=True)
        self.episode=-1;self.reset()

    def reset(self):
        self.episode+=1;self.tick=0;self.calls=0;self.phase='observe';self.obs=None;self.initial_robot=None;self.history=[]
        self.last_qpos=None;self.controller=None;self.stop_reason=None
        if self.mode=='obsd':
            from .obsd_pour import ObsdPour
            self.controller=ObsdPour(self.cfg)

    def update_obs(self,obs):
        self.obs=clean_observation(obs);self.tick+=1
        if self.initial_robot is None:self.initial_robot={s:self.obs['state'].get(s+'_ee_pose') for s in ('left','right')}

    def context(self):
        return self.controller.context() if self.controller else None

    def get_action(self):
        if self.obs is None:raise ValueError('Observation required')
        if str(self.cfg.get('depth_source','sim'))=='model':self.model_depth=inject_model_depth(self.obs)
        started=time.monotonic()
        stage=getattr(getattr(self.controller,'inner',None),'stage',None)
        every=2 if stage in ('approach','close','lift','transport','pivot','tilt','pour','right','raise','unpivot') else 5
        frame=save_observation(self.obs,self.run/'frames'/f'{self.episode:03d}_{self.calls:04d}') if self.calls%every==0 else None
        feedback=[]
        try:
            if self.controller is None or self.stop_reason:
                proposal=dict(skill='hold',arm='left',phase='observe',steps=25)
            else:
                proposal=self.controller.proposal(self.obs,self.tick-1,self.initial_robot,None)
            requested=dict(proposal);exec_kw=proposal.pop('executor',{}) if isinstance(proposal,dict) else {}
            if proposal.get('skill')=='parallel':
                actions,proposal,feedback=execute_parallel(proposal,self.obs['state'])
            else:
                proposal,feedback=project_motion(proposal,self.obs['state'])
                actions=execute(proposal,self.obs['state'],**exec_kw)
        except (ActionError,ValueError,TypeError,KeyError) as exc:
            self.stop_reason=f'{type(exc).__name__}: {exc}'
            feedback=[f'Rejected action: {exc}. Holding for the rest of the episode.']
            requested=None;proposal=dict(skill='hold',arm='left',phase='recover',steps=25)
            actions=execute(proposal,self.obs['state'])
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
