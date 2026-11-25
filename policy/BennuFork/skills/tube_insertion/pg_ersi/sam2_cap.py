"""Synchronous, image-bound local segmentation with fail-closed deadlines."""
import atexit,base64,hashlib,json,os,select,subprocess,time,uuid
from pathlib import Path
import cv2
import numpy as np
from .paths import ROOT,DATA
from .controller import ActionError

_worker=None
_disabled=False
_cache={}


def close():
    global _worker
    if _worker is not None:
        _worker.terminate()
        try:_worker.wait(timeout=3)
        except subprocess.TimeoutExpired:_worker.kill();_worker.wait()
        _worker=None


atexit.register(close)


def receive(seconds):
    if not select.select([_worker.stdout],[],[],seconds)[0]:raise TimeoutError('SAM2 inference deadline')
    line=_worker.stdout.readline()
    if not line:raise RuntimeError('SAM2 worker exited')
    return json.loads(line)


def validate_response(response,request):
    if response.get('error'):raise ActionError(response['error'])
    for key in ('request_id','observation_id','image_sha256'):
        if response.get(key)!=request[key]:raise ActionError('Stale or mismatched SAM2 '+key)
    packed=base64.b64decode(response['mask'],validate=True)
    if len(packed)!=480*640//8:raise ActionError('Wrong SAM2 mask shape')
    if not np.isfinite(response['score']) or response['score']<.9:raise ActionError('SAM2 cap score insufficient')
    return np.unpackbits(np.frombuffer(packed,np.uint8)).reshape(480,640).astype(np.uint8)


def prewarm():
    """Start the worker before the episode so the first held frame is not delayed."""
    global _worker,_disabled
    if _worker is not None or _disabled:return _worker is not None
    try:
        _spawn()
        return True
    except Exception as exc:
        _disabled=True;close();return False


def _spawn():
    global _worker
    dest=Path(os.environ.get('PG_ERSI_RUN_DIR',str(DATA/'reports/sam2_caps')));dest.mkdir(parents=True,exist_ok=True)
    with (dest/'sam2_worker.log').open('a') as log:
        _worker=subprocess.Popen([str(ROOT/'envs/sam2_probe/bin/python'),str(ROOT/'pg_ersi/sam2_worker.py')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,cwd=ROOT,env=dict(__import__('os').environ,CUDA_VISIBLE_DEVICES=__import__('os').environ.get('PG_SAM_GPU','1'),PG_SAM_GPU='0'))
    if not receive(30).get('ready'):raise RuntimeError('SAM2 worker did not initialize')


def infer(rgb,observation_id):
    global _worker,_disabled
    if observation_id is None:raise ActionError('SAM2 requires current observation ID')
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:raise ActionError('SAM2 needs original wrist RGB')
    digest=hashlib.sha256(rgb.tobytes()).hexdigest();key=(str(observation_id),digest)
    if key in _cache:return _cache[key]
    if _disabled:raise ActionError('SAM2 worker unavailable')
    start=time.monotonic()
    try:
        if _worker is None:_spawn()
        request=dict(request_id=uuid.uuid4().hex,observation_id=str(observation_id),image_sha256=digest,
            rgb=base64.b64encode(rgb.tobytes()).decode())
        _worker.stdin.write(json.dumps(request)+'\n');_worker.stdin.flush()
        response=receive(5);mask=validate_response(response,request)
        count,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
        candidates=[i for i in range(1,count) if 6000<stats[i,4]<65000 and np.linalg.norm(centers[i]-[320,245])<80]
        if len(candidates)!=1:raise ActionError('SAM2 cap component missing or ambiguous')
        i=candidates[0];x,y,w,h,area=stats[i]
        if not (130<w<280 and 90<h<230 and area/float(mask.sum())>=.9):raise ActionError('SAM2 cap silhouette invalid')
        result=dict(mask=(labels==i).astype(np.uint8)*255,center=centers[i].tolist(),area=int(area),
            box=[int(x),int(y),int(w),int(h)],score=response['score'],image_sha256=digest,
            observation_id=str(observation_id),seconds=time.monotonic()-start,source='current_image_SAM2_cap')
        if len(_cache)>=24:_cache.pop(next(iter(_cache)))
        _cache[key]=result
        return result
    except ActionError:raise
    except Exception as exc:
        _disabled=True;close();raise ActionError('SAM2 unavailable: '+type(exc).__name__) from exc


def metadata(result):return {k:v for k,v in result.items() if k!='mask'}
