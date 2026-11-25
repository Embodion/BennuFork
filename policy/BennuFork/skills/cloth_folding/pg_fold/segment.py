"""Client for the isolated SAM3 text-prompt worker (user's sam3 conda env; copied from pg_organize, not imported).
Lazy single process on PG_SAM_GPU; masks decoded to bool arrays."""
import base64,json,subprocess,threading,uuid
import numpy as np
from .paths import ROOT

def _decode(b64,shape):
    h,w=shape[:2];bits=np.unpackbits(np.frombuffer(base64.b64decode(b64),np.uint8))[:h*w]
    return bits.reshape(h,w).astype(bool)

SAM3_PY=(__import__('os').environ['RSI_SAM3_PYTHON']+'')
GARMENT_PROMPTS=('shirt',)
_proc3=None;_lock3=threading.Lock()

def _start3():
    global _proc3
    if _proc3 is not None and _proc3.poll() is None:return _proc3
    import os
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=os.environ.get('PG_SAM_GPU','1'),PYTHONNOUSERSITE='1')
    _proc3=subprocess.Popen([SAM3_PY,'-I',str(ROOT/'pg_fold/sam3_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                            stderr=open(ROOT/'pg_fold_data/reports/sam3_worker.log','a'),text=True,bufsize=1,env=env)
    while True:
        line=_proc3.stdout.readline()
        if not line:raise RuntimeError('SAM3 worker failed to start (see pg_fold_data/reports/sam3_worker.log)')
        try:ready=json.loads(line)
        except ValueError:continue
        if ready.get('ready'):return _proc3

def text_masks(rgb,prompts=GARMENT_PROMPTS,min_score=0.3):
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

def close3():
    global _proc3
    if _proc3 and _proc3.poll() is None:
        _proc3.stdin.close();_proc3.wait(timeout=20)
