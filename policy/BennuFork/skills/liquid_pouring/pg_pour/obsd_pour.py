import numpy as np
from .controller import ActionError,slerp
from .scripted_pour import ScriptedPour
from . import geometry as G
from . import obsd_perception as P
from .rigid import rotation


class ObsdPour:
    def __init__(self,cfg):
        self.cfg=cfg;self.inner=ScriptedPour(cfg);self.estimate=None;self.perception=None;self.bottle_in_wrist=None;self.closed=False
        self.wrist_tracking=bool(int(float(cfg.get('wrist_tracking',1))));self.closure_relation=None;self.wrist_fit=None;self.wrist_fits=0
        self.shape=None;self.escape_cost=None;self.escaped=False;self.escape_hits=0;self.regrasps=0
        self.model_depth=str(cfg.get('depth_source','sim'))=='model'
        self.depth_track=bool(int(float(cfg.get('depth_track',0))));self.depth_rel=None;self.depth_override=False;self.depth_fit=None
        from . import segment
        segment._start3()

    def context(self):
        ctx=self.inner.context()
        ctx.update(estimate=self.estimate,perception=self.perception,closed=self.closed,wrist_fit=self.wrist_fit,wrist_fits=self.wrist_fits,
                   escape_cost=self.escape_cost,escaped=self.escaped,depth_fit=self.depth_fit,grasp_xy=getattr(self,'grasp_xy',None),depth_override=self.depth_override,track_rejects=getattr(self,'track_rejects',0),head_fit=getattr(self,'head_fit',None),shape=self.shape and {k:v for k,v in self.shape.items() if k!='segments'})
        return ctx

    def _measure(self,obs):
        nas=self.cfg.get('neck_above_start')
        out=P.locate(obs,min_score=float(self.cfg.get('sam_min_score',0.4)),neck_above_start=None if nas is None else float(nas))
        self.perception={k:v for k,v in out.items() if k not in ('bottle','cup')}
        for k in ('bottle','cup'):
            if k in out:self.perception[k]={kk:vv for kk,vv in out[k].items() if kk not in ('shape',)}
        if self.model_depth and 'bottle' in out and out['bottle'].get('shape'):self._model_shape(out)
        return out

    MODEL_PROFILE=((0.,.55,.961),(.55,.60,.851),(.60,.65,.682),(.65,.70,.371),(.70,1.,.363))
    def _model_shape(self,out):
        """rd_depth is least accurate on the thin dark neck top: measured heights 18.3-19.4 cm on a 21.8 cm bottle (6/12 ft3 episodes), which moved the grasp 13.5-18.9 cm."""
        b=out['bottle'];sh=b['shape'];r_meas=float(sh['radius']);H=float(np.median([float(b['height']),5.511*r_meas,float(self.cfg.get('model_typical_height',0.2182))]))
        r=H/5.511;nas=self.cfg.get('neck_above_start');nas=0.037 if nas is None else float(nas)
        neck=float(np.clip(0.594*H+nas,0.55*H,0.88*H))
        b['shape']=dict(bottom=0.,mouth=H,radius=r,length=H,lip=0.3725*r,neck=neck,com=0.357*H,
                        segments=[(a*H,c*H,f*r) for a,c,f in self.MODEL_PROFILE],ring=[(0.,0.961*r),(0.55*H,0.961*r),(H,0.3725*r)],source='model_template')
        b['height']=H
        self.perception['bottle'].update(model_template=dict(H_meas=round(float(sh['length']),4),r_meas=round(r_meas,4),H=round(H,4),neck=round(neck,4)),height=round(H,4))

    def _snapshot(self,obs):
        if self.estimate is None:
            out=self._measure(obs)
            if 'bottle' not in out:raise ActionError('No bottle measured in the head depth')
            if 'cup' not in out:raise ActionError('No cup measured in the head depth')
            b=out['bottle'];c=out['cup'];tz=out['table_z']
            self.shape=b['shape'];self.inner.shape=self.shape;self.inner.table_z=tz
            r=c['radius'];h=c['height']
            self.estimate=dict(table_z=tz,bottle=dict(position=[b['centre'][0],b['centre'][1],tz],quaternion_wxyz=[1.,0,0,0]),
                               cup=dict(position=[c['centre'][0],c['centre'][1],tz+h/2],quaternion_wxyz=[1.,0,0,0],
                                        bbox=[[-r,-r,-h/2],[r,r,h/2]],radius=r))
            if int(float(self.cfg.get('grasp_xy_wrist',0))):self._refine_bottle_xy(obs)
        return dict(mode='OBSERVATION_ESTIMATE',objects=self.estimate,measured_grippers={},fluid={})

    def _regrasp(self,obs,step):
        """The bottle left the fingers. Re-measure; if it stands upright on the table (measured height matches) and there is time,
        restart from pregrasp."""
        if step>int(self.cfg.get('regrasp_max_step',170)):
            self.inner.events.append(dict(regrasp='skipped_no_time',step=int(step)));return
        try:out=self._measure(obs)
        except Exception as exc:self.inner.events.append(dict(regrasp='locate_failed',error=type(exc).__name__));return
        b=out.get('bottle')
        if not b:self.inner.events.append(dict(regrasp='bottle_not_found'));return
        if abs(b['height']-self.shape['length'])>0.02:
            self.inner.events.append(dict(regrasp='bottle_not_upright',height=round(b['height'],3)));return
        self.estimate['bottle'].update(position=[b['centre'][0],b['centre'][1],out['table_z']],quaternion_wxyz=[1.,0,0,0])
        self.closed=False;self.bottle_in_wrist=None;self.closure_relation=None;self.escaped=False;self.escape_hits=0
        inn=self.inner
        inn.bottle_in_wrist=None;inn.closure_relation=None;inn.measured_relation=False;inn.measured_tilt=None;inn.closed_tilt_holds=0
        inn.bottle_z_at_close=None;inn.finger_at_close=None;inn.tilt=0.;inn.pour_holds=0;inn.lip_shift=np.zeros(2)
        inn.advance('pregrasp');inn.target=None
        self.depth_rel=None;self.depth_override=False;self.rgb_rel=None;inn.aim_extra=np.zeros(2)
        self.regrasps+=1;inn.events.append(dict(regrasp='restart',bottle=[round(v,3) for v in b['centre']],step=int(step)))

    def _track_wrist(self,obs,arm):
        from . import wrist_track
        cam='cam_'+arm+'_wrist'
        if cam not in obs.get('vision',{}):return
        try:
            out=wrist_track.fit_rotations(obs,arm,self.closure_relation,self.shape,None,lam=0.1,grid=5.,span=30.)
            if out and out.get('ok'):out=wrist_track.fit_rotations(obs,arm,np.array(out['relation']),self.shape,None,lam=0.1,grid=1.25,span=5.) or out
        except Exception as exc:
            self.wrist_fit=dict(ok=False,reason=f'{type(exc).__name__}: {exc}');return
        self.wrist_fit={k:v for k,v in (out or {}).items() if k!='relation'};self.wrist_fit['stage']=self.inner.stage
        if not out or not out.get('ok'):return
        if out.get('cost_after') is not None and out['cost_after']>float(self.cfg.get('track_max_cost',18.)):
            self.wrist_fit['rejected']=True;self.track_rejects=getattr(self,'track_rejects',0)+1
            if self.bottle_in_wrist is not None and self.inner.measured_relation:
                w=np.asarray(obs['state'][arm+'_ee_pose'],float)
                self.inner.measured_tilt=G.tilt_angle_degrees(G.quaternion(rotation(w[3:])@rotation(self.bottle_in_wrist[3:])))
            return
        rel=np.array(out['relation'],float)
        if self.inner.stage=='pour' and self.inner.measured_relation and self.bottle_in_wrist is not None:
            prev=self.bottle_in_wrist;a=float(self.inner.p['relation_alpha'])
            ang=np.degrees(G.angle_between(prev[3:],rel[3:]))
            if ang*a>self.inner.p['relation_max_step']:a=self.inner.p['relation_max_step']/ang
            rel=np.r_[prev[:3]+a*(rel[:3]-prev[:3]),slerp(prev[3:],rel[3:],a)]
            w=np.asarray(obs['state'][arm+'_ee_pose'],float)
            out['tilt_after']=G.tilt_angle_degrees(G.quaternion(rotation(w[3:])@rotation(rel[3:])))
            self.wrist_fit['tilt_filtered']=out['tilt_after']
        self.bottle_in_wrist=rel;self.inner.bottle_in_wrist=rel;self.inner.measured_relation=True;self.wrist_fits+=1
        if out.get('tilt_after') is not None:
            bias=float(self.cfg.get('tilt_bias_right',0.)) if arm=='right' else 0.
            self.inner.measured_tilt=float(out['tilt_after'])-bias

    def _refine_bottle_xy(self,obs):
        from . import wrist_track
        b=self.estimate['bottle'];xy=np.asarray(b['position'][:2],float);arm='left' if xy[0]<0 else 'right'
        try:out=wrist_track.bottle_xy_wrist(obs,arm,xy,float(self.estimate['table_z']),self.shape)
        except Exception as exc:out=dict(ok=False,reason=f'{type(exc).__name__}: {exc}')
        self.grasp_xy=out
        if not out or not out.get('ok') or out['cost']>float(self.cfg.get('grasp_xy_max_cost',4.)):return
        shift=float(np.linalg.norm(np.asarray(out['xy'])-xy));out['shift']=round(shift*1000,1)
        if shift<float(self.cfg.get('grasp_xy_min_shift',0.008)) or shift>0.03:return
        b['position']=[out['xy'][0],out['xy'][1],b['position'][2]];out['applied']=True

    def _hybrid(self,obs,arm,drel,rrel):
        """depth_track_hybrid=1: bottle axis = the depth fit's azimuth with the RGB tracker's tilt, pivoted about the depth fit's pad contact."""
        w=np.asarray(obs['state'][arm+'_ee_pose'],float);rw=rotation(w[3:])
        Rd=rw@rotation(drel[3:]);pd=w[:3]+rw@drel[:3];ad=Rd[:,2];ar=(rw@rotation(np.asarray(rrel,float)[3:]))[:,2]
        h=ad[:2];n=float(np.linalg.norm(h))
        if n<1e-6:return drel
        th=float(np.arccos(np.clip(ar[2],-1.,1.)));ah=np.r_[np.sin(th)*h/n,np.cos(th)]
        v=np.cross(ad,ah);sn=float(np.linalg.norm(v));cs=float(np.dot(ad,ah))
        if sn<1e-9:return drel
        k=v/sn;K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]);Q=np.eye(3)+sn*K+(1-cs)*K@K
        tcp=w[:3]+rw@np.array([0.145,0.,0.]);c=pd+ad*float(np.dot(tcp-pd,ad))
        ph=c+Q@(pd-c);Rh=Q@Rd
        self.depth_fit['hybrid_deg']=round(float(np.degrees(np.arctan2(sn,cs))),2)
        return np.r_[rw.T@(ph-w[:3]),G.quaternion(rw.T@Rh)]

    def _depth_track(self,obs,arm):
        from . import wrist_track
        if self.bottle_in_wrist is None:return
        start=self.depth_rel if self.depth_rel is not None else np.asarray(self.bottle_in_wrist,float)
        try:
            if int(float(self.cfg.get('depth_track_multi',0)))==2:
                out=wrist_track.depth_track_step(obs,arm,self.depth_rel,None if self.closure_relation is None else np.asarray(self.closure_relation,float),
                                                 np.asarray(self.bottle_in_wrist,float),self.shape,prefilter=float(self.cfg.get('depth_track_prefilter',0.015)),
                                                 lost=float(self.cfg.get('depth_track_lost',4.5)))
            else:out=wrist_track.depth_fit(obs,arm,start,self.shape)
            if int(float(self.cfg.get('depth_track_multi',0)))==1 and self.closure_relation is not None:
                import math
                clo=np.asarray(self.closure_relation,float);starts=[np.asarray(self.bottle_in_wrist,float),clo]
                starts+=[wrist_track.perturb(clo,(math.radians(a),math.radians(b),0.,0.,0.)) for a,b in ((25,0),(-25,0),(0,25),(0,-25))]
                for s0 in starts:
                    o=wrist_track.depth_fit(obs,arm,s0,self.shape)
                    if o.get('ok') and (not out.get('ok') or o['cost_after']<out['cost_after']):out=o
        except Exception as exc:
            self.depth_fit=dict(ok=False,reason=f'{type(exc).__name__}: {exc}');return
        self.depth_fit={k:v for k,v in out.items() if k!='relation'};self.depth_fit['stage']=self.inner.stage
        if not out.get('ok') or out['cost_after']>float(self.cfg.get('depth_track_max_cost',8.)):return
        rel=np.array(out['relation'],float);self.depth_rel=rel
        if int(float(self.cfg.get('depth_track_hybrid',0))) and getattr(self,'rgb_rel',None) is not None:rel=self._hybrid(obs,arm,rel,self.rgb_rel)
        ang=float(np.degrees(np.arccos(np.clip(rotation(rel[3:])[:,2]@rotation(np.asarray(self.bottle_in_wrist,float)[3:])[:,2],-1.,1.))))
        self.depth_fit['axis_vs_rgb']=round(ang,2)
        if int(float(self.cfg.get('depth_track_hybrid',0))) and getattr(self,'rgb_rel',None) is not None:
            rw=rotation(np.asarray(obs['state'][arm+'_ee_pose'],float)[3:]);ad=(rw@rotation(self.depth_rel[3:]))[:,2];ar=(rw@rotation(np.asarray(self.rgb_rel,float)[3:]))[:,2]
            ang=0. if min(np.linalg.norm(ad[:2]),np.linalg.norm(ar[:2]))<0.34 else abs(float(np.degrees((np.arctan2(ad[1],ad[0])-np.arctan2(ar[1],ar[0])+np.pi)%(2*np.pi)-np.pi)))
            self.depth_fit['azim_vs_rgb']=round(ang,2)
        if not self.depth_override:
            self.gate_hits=(getattr(self,'gate_hits',0)+1) if ang>float(self.cfg.get('depth_track_gate',12.)) else 0
            if int(float(self.cfg.get('depth_track_gate_track',0))) and self.depth_fit.get('src')!='track':self.gate_hits=0
            if self.gate_hits<int(float(self.cfg.get('depth_track_gate_n',1))):return
        if not self.depth_override:self.inner.events.append(dict(depth_override=round(ang,1),stage=self.inner.stage))
        self.depth_override=True
        self.inner.aim_extra=np.array([float(self.cfg.get('depth_lip_dx',0.)),float(self.cfg.get('depth_lip_dy',0.))])
        self.bottle_in_wrist=rel;self.inner.bottle_in_wrist=rel;self.inner.measured_relation=True
        if str(self.cfg.get('depth_track_tilt','depth'))=='rgb':return
        w=np.asarray(obs['state'][arm+'_ee_pose'],float)
        bias=float(self.cfg.get('tilt_bias_right',0.)) if arm=='right' else 0.
        self.inner.measured_tilt=G.tilt_angle_degrees(G.quaternion(rotation(w[3:])@rotation(rel[3:])))-bias

    def _head_fit(self,obs,arm):
        """head_fit=1 (A/B flag): measure the held bottle's lateral position in head depth and shift the believed relation so the
        believed MOUTH matches the fitted mouth in world y (the wrist tracker cannot see the slide along the approach axis)."""
        from . import segment
        from .camera_geometry import nominal_cameras
        try:
            b=self.estimate['bottle'];pos=np.asarray(b['position'],float);q=np.asarray(b['quaternion_wxyz'],float);Rb=rotation(q)
            cam=nominal_cameras(obs['state'])['cam_head'];depth=P.depth_of(obs,'cam_head')
            best=None
            for m in segment.text_masks(obs['vision']['cam_head']['color'],('bottle',),min_score=0.3).get('bottle',[]):
                pts=P.object_points(cam,depth,m['mask'],erode_px=1)
                if len(pts)<60:continue
                dist=float(np.median(np.linalg.norm(np.cross(pts-pos,Rb[:,2]),axis=1)))
                if best is None or dist<best[0]:best=(dist,m['mask'])
            if best is None or best[0]>0.12:self.head_fit=dict(ok=False,reason='no mask near belief');return
            out=P.fit_held_bottle(cam,depth,best[1],pos,q,self.shape)
            if out is None or out[0]>float(self.cfg.get('head_fit_max_resid',0.002)):
                self.head_fit=dict(ok=False,resid=None if out is None else round(out[0],4));return
            resid,o,a=out;H=float(self.shape['mouth']);dy=float((o+a*H)[1]-(pos+Rb[:,2]*H)[1])
            head_tilt=float(np.degrees(np.arccos(np.clip(a[2],-1,1))))
            if int(float(self.cfg.get('head_tilt',0))) and self.inner.measured_tilt is not None:
                if abs(self.inner.measured_tilt-head_tilt)>float(self.cfg.get('head_tilt_gate',5.)):
                    self.head_tilt_overrides=getattr(self,'head_tilt_overrides',0)+1;self.inner.measured_tilt=head_tilt
            dy*=float(self.cfg.get('head_fit_alpha',0.5));dy=float(np.clip(dy,-0.01,0.01))
            self.head_dy=float(np.clip(getattr(self,'head_dy',0.)+dy,-0.03,0.03))
            w=np.asarray(obs['state'][arm+'_ee_pose'],float);rw=rotation(w[3:])
            rel=self.bottle_in_wrist.copy();rel[:3]=rel[:3]+rw.T@np.array([0.,self.head_dy,0.]);self.inner.bottle_in_wrist=rel
            self.estimate['bottle']['position']=(w[:3]+rw@rel[:3]).tolist()
            self.head_fit=dict(ok=True,resid=round(resid,4),dy=round(dy,4),total=round(self.head_dy,4),tilt=round(head_tilt,1),overrides=getattr(self,'head_tilt_overrides',0))
        except Exception as exc:self.head_fit=dict(ok=False,reason=f'{type(exc).__name__}: {exc}')

    def proposal(self,obs,step,initial,snap=None):
        snap=self._snapshot(obs);arm=self.inner.arm
        if self.closed and self.bottle_in_wrist is not None:
            if self.closure_relation is None and self.inner.closure_relation is not None:self.closure_relation=np.array(self.inner.closure_relation,float)
            if self.wrist_tracking and self.closure_relation is not None and self.inner.stage in ('tilt','pour','right'):
                dt_on=self.depth_track and arm in str(self.cfg.get('depth_track_arms','left,right')).split(',')
                rgb_tilt=dt_on and str(self.cfg.get('depth_track_tilt','depth'))=='rgb'
                if rgb_tilt and self.depth_override and getattr(self,'rgb_rel',None) is not None:
                    self.bottle_in_wrist=self.rgb_rel;self.inner.bottle_in_wrist=self.rgb_rel
                self._track_wrist(obs,arm)
                if rgb_tilt:self.rgb_rel=None if self.bottle_in_wrist is None else np.asarray(self.bottle_in_wrist,float).copy()
                if dt_on:self._depth_track(obs,arm)
            w=np.asarray(obs['state'][arm+'_ee_pose']);rw=rotation(w[3:])
            rel=self.bottle_in_wrist
            if getattr(self,'head_dy',0.):
                rel=rel.copy();rel[:3]=rel[:3]+rw.T@np.array([0.,self.head_dy,0.]);self.inner.bottle_in_wrist=rel
            self.estimate['bottle']['position']=(w[:3]+rw@rel[:3]).tolist()
            self.estimate['bottle']['quaternion_wxyz']=G.quaternion(rw@rotation(rel[3:])).tolist()
        if self.closed and self.inner.stage in ('pour','right') and 'cam_head' in obs.get('vision',{}):
            try:
                b=self.estimate['bottle'];c=P.held_bottle_chamfer(obs,np.asarray(b['position']),np.asarray(b['quaternion_wxyz']),self.shape)
                self.escape_cost=c
                if c is not None and c>float(self.cfg.get('escape_chamfer',P.ESCAPE_CHAMFER)):
                    self.escape_hits+=1
                    if self.escape_hits>=2 and not self.escaped:
                        self.escaped=True;self.inner.events.append(dict(escape_detected=round(c,2),stage=self.inner.stage,step=int(step)))
                        self._regrasp(obs,step)
                else:self.escape_hits=0
            except Exception as exc:self.escape_cost=f'{type(exc).__name__}'
        if (not self.model_depth) and (int(float(self.cfg.get('head_fit' if arm=='right' else 'head_fit_left',1)))
                and self.closed and self.inner.stage=='pour' and self.inner.measured_relation):self._head_fit(obs,arm)
        prop=self.inner.proposal(obs,step,initial,snap)
        if prop.get('skill')=='gripper' and float(prop.get('gripper',1))<0.5 and not self.closed:
            w=np.asarray(obs['state'][self.inner.arm+'_ee_pose']);b=self.estimate['bottle']
            self.bottle_in_wrist=G.bottle_in_wrist(w,np.r_[b['position'],b['quaternion_wxyz']]);self.closed=True
        return prop
