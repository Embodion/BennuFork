"""Strict projection of simulator messages onto default policy observations."""
import base64
import io
import re
from pathlib import Path
import numpy as np
from PIL import Image

STATE_KEYS = {f'{side}_{suffix}' for side in ('left','right') for suffix in ('arm_joint_state','ee_joint_state','ee_pose')}
PHASES = {'observe','approach','grasp','lift','align','insert','release','retreat','recover','done','unknown','transport','tilt','pour','right'}

def clean_observation(obs):
    state={}
    for key in STATE_KEYS:
        if key in obs.get('state',{}):
            value=np.asarray(obs['state'][key],dtype=float)
            if not np.isfinite(value).all(): raise ValueError('Nonfinite robot state')
            state[key]=value.tolist()
    vision={}
    for name,data in obs.get('vision',{}).items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+',name): raise ValueError('Invalid camera name')
        if 'color' in data:
            arr=np.asarray(data['color'])
            if arr.ndim!=3 or arr.shape[-1]!=3 or arr.dtype!=np.uint8:
                raise ValueError('Expected RGB uint8 camera image')
            vision[name]={'color':arr.copy()}
            if 'depth' in data:
                d=np.asarray(data['depth'],dtype=np.float32)
                if d.ndim==3 and d.shape[-1]==1:d=d[...,0]
                if d.shape==arr.shape[:2]:vision[name]['depth']=d
    if not vision: raise ValueError('No RGB observations')
    return {'instruction':str(obs.get('instruction','')), 'state':state, 'vision':vision}

_DEPTH_CLIENT=None

def inject_model_depth(obs):
    global _DEPTH_CLIENT
    if 'depth' in obs['vision'].get('cam_head',{}):return False
    import os,sys
    sys.path.insert(0,(__import__('os').environ['RSI_RD_DEPTH_ROOT']+''))
    from rd_depth.client import DepthClient
    if _DEPTH_CLIENT is None:_DEPTH_CLIENT=DepthClient(port=int(os.environ.get('RD_DEPTH_PORT',18765)))
    _DEPTH_CLIENT.inject(obs)
    return True

def image_part(array, size=480):
    img=Image.fromarray(array)
    img.thumbnail((size,size))
    buf=io.BytesIO();img.save(buf,format='JPEG',quality=75)
    return {'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode(),'detail':'low'}

def save_observation(obs, folder, depth_cams=('cam_head','cam_left_wrist','cam_right_wrist')):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    obs=clean_observation(obs)
    result={'instruction':obs['instruction'],'state':obs['state'],'images':{}}
    for name,data in obs['vision'].items():
        path=folder/(name+'.png');Image.fromarray(data['color']).save(path)
        if 'depth' in data and name in depth_cams:np.save(folder/(name+'_depth.npy'),data['depth'].astype(np.float16))
        result['images'][name]=str(path)
    return result
