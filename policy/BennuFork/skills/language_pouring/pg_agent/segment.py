"""Client for the isolated SAM 3 text-prompt worker (copied pattern from pg_organize, not imported).
Lazy single process; masks decoded to bool arrays."""
import base64, json, os, subprocess, threading, uuid
import numpy as np
from .paths import ROOT, DATA

SAM3_PY = (__import__('os').environ['RSI_SAM3_PYTHON']+'')
_proc = None; _lock = threading.Lock()


def _decode(b64, shape):
    h, w = shape[:2]; bits = np.unpackbits(np.frombuffer(base64.b64decode(b64), np.uint8))[:h * w]
    return bits.reshape(h, w).astype(bool)


def _start():
    global _proc
    if _proc is not None and _proc.poll() is None: return _proc
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('PG_SAM_GPU', '0'), PYTHONNOUSERSITE='1')
    (DATA / 'reports').mkdir(parents=True, exist_ok=True)
    _proc = subprocess.Popen([SAM3_PY, '-I', str(ROOT / 'pg_agent/sam3_worker.py')], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=open(DATA / 'reports/sam3_worker.log', 'a'), text=True, bufsize=1, env=env)
    while True:
        line = _proc.stdout.readline()
        if not line: raise RuntimeError('SAM3 worker failed to start (see pg_agent_data/reports/sam3_worker.log)')
        try: ready = json.loads(line)
        except ValueError: continue
        if ready.get('ready'): return _proc


def text_masks(rgb, prompts, min_score=0.3):
    rgb = np.ascontiguousarray(np.asarray(rgb, np.uint8))
    with _lock:
        p = _start(); rid = uuid.uuid4().hex
        p.stdin.write(json.dumps(dict(request_id=rid, rgb=base64.b64encode(rgb.tobytes()).decode(), shape=list(rgb.shape),
                                      prompts=list(prompts), min_score=min_score)) + '\n'); p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line: raise RuntimeError('SAM3 worker died')
            try: resp = json.loads(line)
            except ValueError: continue
            if resp.get('request_id') == rid or resp.get('error'): break
    if resp.get('error'): raise RuntimeError(resp['error'])
    return {k: [dict(r, mask=_decode(r['mask'], rgb.shape)) for r in v] for k, v in resp['results'].items()}


def close():
    global _proc
    if _proc and _proc.poll() is None:
        _proc.stdin.close(); _proc.wait(timeout=20)
    _proc = None
