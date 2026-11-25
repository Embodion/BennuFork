"""Synchronous, image-bound SAM3 concept segmentation of the held cap."""
import atexit,base64,hashlib,json,os,select,subprocess,time,uuid
from pathlib import Path
import cv2
import numpy as np
from .paths import ROOT,DATA
from .controller import ActionError

PYTHON=os.environ.get('PG_ERSI_SAM3_PYTHON',(__import__('os').environ['RSI_SAM3_PYTHON']+''))
SCORE_MIN=.5
READY_SECONDS=90
INFER_SECONDS=5

_worker=None
_disabled=False
_cache={}


def enabled():
    return os.environ.get('PG_ERSI_SAM3')=='1'


def available():
    return enabled() and Path(PYTHON).exists() and not _disabled


def close():
    global _worker
    if _worker is not None:
        _worker.terminate()
        try:_worker.wait(timeout=3)
        except subprocess.TimeoutExpired:_worker.kill();_worker.wait()
        _worker=None


atexit.register(close)


def _receive(seconds):
    if not select.select([_worker.stdout],[],[],seconds)[0]:raise TimeoutError('SAM3 inference deadline')
    line=_worker.stdout.readline()
    if not line:raise RuntimeError('SAM3 worker exited')
    return json.loads(line)


def _spawn():
    global _worker
    dest=Path(os.environ.get('PG_ERSI_RUN_DIR',str(DATA/'reports/sam3_caps')));dest.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=os.environ.get('PG_ERSI_SAM3_GPU',os.environ.get('PG_SAM_GPU','1')))
    with (dest/'sam3_worker.log').open('a') as log:
        _worker=subprocess.Popen([PYTHON,'-I',str(Path(__file__).resolve().parent/'sam3_worker.py')],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,cwd='/tmp',env=env)
    while True:
        message=_receive(READY_SECONDS)
        if message.get('ready'):return
        if message.get('error'):raise RuntimeError(message['error'])


def prewarm():
    """Start the worker before the episode; model load takes ~20 s."""
    global _disabled
    if _worker is not None:return True
    if not enabled() or _disabled or not Path(PYTHON).exists():return False
    try:_spawn();return True
    except Exception:_disabled=True;close();return False


def infer(rgb,observation_id):
    """All 'orange cap' instances in the current wrist frame (largest first)."""
    global _disabled
    if observation_id is None:raise ActionError('SAM3 requires current observation ID')
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:raise ActionError('SAM3 needs original wrist RGB')
    digest=hashlib.sha256(rgb.tobytes()).hexdigest();key=(str(observation_id),digest)
    if key in _cache:return _cache[key]
    if _disabled or not Path(PYTHON).exists():raise ActionError('SAM3 worker unavailable')
    start=time.monotonic()
    try:
        if _worker is None:_spawn()
        request=dict(request_id=uuid.uuid4().hex,observation_id=str(observation_id),image_sha256=digest,
            rgb=base64.b64encode(rgb.tobytes()).decode())
        _worker.stdin.write(json.dumps(request)+'\n');_worker.stdin.flush()
        response=_receive(INFER_SECONDS)
        if response.get('error'):raise ActionError('SAM3 '+response['error'])
        for k in ('request_id','observation_id','image_sha256'):
            if response.get(k)!=request[k]:raise ActionError('Stale or mismatched SAM3 '+k)
        caps=[]
        for inst in response['instances']:
            if not np.isfinite(inst['score']) or inst['score']<SCORE_MIN:continue
            packed=base64.b64decode(inst['mask'],validate=True)
            if len(packed)!=480*640//8:raise ActionError('Wrong SAM3 mask shape')
            mask=np.unpackbits(np.frombuffer(packed,np.uint8)).reshape(480,640).astype(np.uint8)
            count,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
            if count<2:continue
            i=1+int(np.argmax(stats[1:,4]));x,y,w,h,area=stats[i]
            caps.append(dict(mask=(labels==i).astype(np.uint8)*255,center=centers[i].tolist(),area=int(area),
                box=[int(x),int(y),int(w),int(h)],score=float(inst['score'])))
        caps.sort(key=lambda c:-c['area'])
        result=dict(caps=caps,image_sha256=digest,observation_id=str(observation_id),
            seconds=time.monotonic()-start,source='current_image_SAM3_orange_cap')
        if len(_cache)>=24:_cache.pop(next(iter(_cache)))
        _cache[key]=result
        return result
    except ActionError:raise
    except Exception as exc:
        _disabled=True;close();raise ActionError('SAM3 unavailable: '+type(exc).__name__) from exc


def metadata(cap):return {k:v for k,v in cap.items() if k!='mask'}
