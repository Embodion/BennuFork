import json
import os
import time
import traceback
from pathlib import Path
import numpy as np
from .controller import execute,execute_parallel,project_motion,ActionError
from .observations import clean_observation,save_observation
from .paths import DATA,initialize
from .obsd_sorting import ObsdSorting

MODES=('hold','obsd')
RD_DEPTH=(__import__('os').environ['RSI_RD_DEPTH_ROOT']+'')

class Policy:
    def __init__(self,cfg):
        initialize();self.cfg=cfg
        self.mode=str(cfg.get('mode','hold'))
        if self.mode not in MODES:raise ValueError('Unknown policy mode')
        self.task=str(cfg.get('task_name','imitate_sorting_sequence'))
        self.depth_source=str(cfg.get('depth_source','sim'));self._dc=None
        self.run=Path(os.environ.get('PG_SORTING_RUN_DIR',DATA/'runs/manual'));self.run.mkdir(parents=True,exist_ok=True)
        self.episode=-1;self.reset()

    def reset(self):
        self.episode+=1;self.tick=0;self.calls=0;self.phase='observe';self.obs=None;self.initial_robot=None;self.history=[]
        self.last_qpos=None;self.controller=None;self.stop_reason=None;self.errors=0;self.consecutive_errors=0
        if self.mode=='obsd':
            self.controller=ObsdSorting(self.cfg)

    def ensure_depth(self):
        """Inject model depth into self.obs once per observation (only with depth_source=model and no depth present)."""
        if self.depth_source!='model' or 'depth' in self.obs['vision'].get('cam_head',{}):return
        if self._dc is None:
            import sys
            if RD_DEPTH not in sys.path:sys.path.insert(0,RD_DEPTH)
            from rd_depth.client import DepthClient
            port=int(self.cfg.get('depth_port') or os.environ.get('RD_DEPTH_PORT',18765))
            self._dc=DepthClient(port=port)
            try:info=self._dc.info()
            except Exception as exc:info=dict(error=repr(exc))
            info.update(port=port,rd_depth_port_env=os.environ.get('RD_DEPTH_PORT'),episode=self.episode,time=time.strftime('%Y-%m-%d %H:%M:%S'))
            with (self.run/'depth_info.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
        self._dc.inject(self.obs)

    def update_obs(self,obs):
        self.obs=clean_observation(obs);self.tick+=1
        if self.tick==1:self.ensure_depth()
        if self.initial_robot is None:self.initial_robot={s:self.obs['state'].get(s+'_ee_pose') for s in ('left','right')}
        every=int(self.cfg.get('save_frames_every',0) or 0)
        if every and (self.tick-1)%every==0:save_observation(self.obs,self.run/'frames'/f'{self.episode:03d}_t{self.tick-1:04d}',cams=('cam_head',))
        if self.controller is not None and hasattr(self.controller,'on_frame'):
            try:self.controller.on_frame(self.obs,self.tick-1)
            except Exception as exc:self.history.append(f'on_frame error at {self.tick-1}: {exc}');self.log_error('on_frame',exc)

    def log_error(self,where,exc):
        with (self.run/'errors.log').open('a') as f:
            f.write(f'=== episode {self.episode} obs_step {self.tick-1} decision {self.calls} in {where}\n'+''.join(traceback.format_exception(exc)))

    def close_look(self):
        """Logging only (frame rate): True while an arm holds an object or approaches / closes on one. Reads state only."""
        c=self.controller
        if c is None or not self.cfg.get('dense_frames'):return False
        if any(v is not None for v in getattr(c,'held',{}).values()):return True
        return any(r is not None and getattr(r,'sub',None) in ('approach','close','lift','settle','carry','lower','release') for r in getattr(c,'runners',{}).values())

    def context(self):
        return self.controller.context() if self.controller else None

    def get_action(self):
        if self.obs is None:raise ValueError('Observation required')
        started=time.monotonic()
        self.ensure_depth()
        frame=save_observation(self.obs,self.run/'frames'/f'{self.episode:03d}_{self.calls:04d}') if self.calls%(2 if self.close_look() else 5)==0 else None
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
        except Exception as exc:
            self.errors+=1;self.consecutive_errors+=1;self.log_error('proposal',exc)
            if self.consecutive_errors>=3:
                self.stop_reason=f'{type(exc).__name__}: {exc}'
                feedback=[f'Rejected action: {exc}. Third consecutive error: holding for the rest of the episode.']
            else:
                feedback=[f'Controller error ({type(exc).__name__}: {exc}); dropping the active runners and retrying.']
                if self.controller is not None and hasattr(self.controller,'abort_runners'):
                    try:self.controller.abort_runners(f'{type(exc).__name__}: {exc}')
                    except Exception as exc2:self.log_error('abort_runners',exc2)
            requested=None;proposal=dict(skill='hold',arm='left',phase='recover',steps=5)
            actions=execute(proposal,self.obs['state'])
        else:
            self.consecutive_errors=0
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
