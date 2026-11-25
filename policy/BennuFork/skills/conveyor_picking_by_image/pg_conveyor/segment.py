"""Client for the isolated SAM2 worker. Lazy single process; masks decoded to bool arrays."""
import base64,json,subprocess,sys,threading,uuid
from pathlib import Path
import numpy as np
from .paths import ROOT

_proc=None;_lock=threading.Lock()

def _start():
    global _proc
    if _proc is not None and _proc.poll() is None:return _proc
    py=ROOT/'envs/sam2_probe/bin/python'
    _proc=subprocess.Popen([str(py),str(ROOT/'pg_conveyor/segment_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(ROOT/'pg_conveyor_data/reports/segment_worker.log','a'),text=True,bufsize=1,env=dict(__import__('os').environ,CUDA_VISIBLE_DEVICES=__import__('os').environ.get('PG_SAM_GPU','1'),PG_SAM_GPU='0'))
    ready=json.loads(_proc.stdout.readline())
    if not ready.get('ready'):raise RuntimeError('SAM2 worker failed to start')
    return _proc

def _call(req):
    with _lock:
        p=_start();req['request_id']=uuid.uuid4().hex
        p.stdin.write(json.dumps(req)+'\n');p.stdin.flush()
        resp=json.loads(p.stdout.readline())
    if resp.get('error'):raise RuntimeError(resp['error'])
    if resp.get('request_id')!=req['request_id']:raise RuntimeError('SAM2 response mismatch')
    return resp

def _decode(b64,shape):
    h,w=shape[:2];bits=np.unpackbits(np.frombuffer(base64.b64decode(b64),np.uint8))[:h*w]
    return bits.reshape(h,w).astype(bool)

def auto_masks(rgb):
    rgb=np.ascontiguousarray(np.asarray(rgb,np.uint8))
    resp=_call(dict(mode='auto',rgb=base64.b64encode(rgb.tobytes()).decode(),shape=list(rgb.shape)))
    return [dict(area=m['area'],bbox=m['bbox'],iou=m['iou'],stability=m['stability'],mask=_decode(m['mask'],rgb.shape)) for m in resp['masks']]

def prompt_mask(rgb,box=None,points=None,labels=None):
    rgb=np.ascontiguousarray(np.asarray(rgb,np.uint8));req=dict(mode='prompt',rgb=base64.b64encode(rgb.tobytes()).decode(),shape=list(rgb.shape))
    if box is not None:req['box']=[float(v) for v in box]
    if points is not None:req['points']=[[float(a),float(b)] for a,b in points];req['labels']=[int(v) for v in labels]
    resp=_call(req);return _decode(resp['mask'],rgb.shape),resp['score']

def close():
    global _proc
    if _proc and _proc.poll() is None:
        _proc.stdin.close();_proc.wait(timeout=10)
    _proc=None


SAM3_PY=(__import__('os').environ['RSI_SAM3_PYTHON']+'')
_proc3=None;_lock3=threading.Lock()

def _start3():
    global _proc3
    if _proc3 is not None and _proc3.poll() is None:return _proc3
    import os
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=os.environ.get('PG_CONVEYOR_SAM3_GPU',os.environ.get('PG_SAM_GPU','1')),PYTHONNOUSERSITE='1')
    _proc3=subprocess.Popen([SAM3_PY,'-I',str(ROOT/'pg_conveyor/sam3_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                            stderr=open(ROOT/'pg_conveyor_data/reports/sam3_worker.log','a'),text=True,bufsize=1,env=env)
    while True:
        line=_proc3.stdout.readline()
        if not line:raise RuntimeError('SAM3 worker failed to start (see pg_conveyor_data/reports/sam3_worker.log)')
        try:ready=json.loads(line)
        except ValueError:continue
        if ready.get('ready'):return _proc3

def text_masks(rgb,prompts,min_score=0.1):
    rgb=np.ascontiguousarray(np.asarray(rgb,np.uint8))
    with _lock3:
        p=_start3();rid=uuid.uuid4().hex
        p.stdin.write(json.dumps(dict(request_id=rid,rgb=base64.b64encode(rgb.tobytes()).decode(),shape=list(rgb.shape),prompts=list(prompts),min_score=min_score))+'\n');p.stdin.flush()
        while True:
            line=p.stdout.readline()
            if not line:raise RuntimeError('SAM3 worker died')
            try:resp=json.loads(line)
            except ValueError:continue
            if resp.get('request_id')==rid or resp.get('error'):break
    if resp.get('error'):raise RuntimeError(resp['error'])
    return {k:[dict(r,mask=_decode(r['mask'],rgb.shape)) for r in v] for k,v in resp['results'].items()}

def exemplar_masks(rgb,box,min_score=0.02):
    rgb=np.ascontiguousarray(np.asarray(rgb,np.uint8))
    with _lock3:
        p=_start3();rid=uuid.uuid4().hex
        p.stdin.write(json.dumps(dict(request_id=rid,rgb=base64.b64encode(rgb.tobytes()).decode(),shape=list(rgb.shape),exemplar=[float(v) for v in box],min_score=min_score))+'\n');p.stdin.flush()
        while True:
            line=p.stdout.readline()
            if not line:raise RuntimeError('SAM3 worker died')
            try:resp=json.loads(line)
            except ValueError:continue
            if resp.get('request_id')==rid or resp.get('error'):break
    if resp.get('error'):raise RuntimeError(resp['error'])
    return [dict(r,mask=_decode(r['mask'],rgb.shape)) for r in resp['results'].get('exemplar',[])]

def close3():
    global _proc3
    if _proc3 and _proc3.poll() is None:
        _proc3.stdin.close();_proc3.wait(timeout=20)
