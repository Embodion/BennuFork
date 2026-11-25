"""Client for sam3_ex_worker.py (one lazy process on PG_SAM_GPU, default 0) + the paste-an-exemplar trick: SAM 3's visual
exemplar is a box in the SAME image, so a crop from another frame is pasted into a corner of the target and boxed."""
import base64, json, os, subprocess, uuid, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PY = (__import__('os').environ['RSI_SAM3_PYTHON']+'')
_p = None


def _start():
    global _p
    if _p is not None and _p.poll() is None: return _p
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('PG_SAM_GPU', '0'), PYTHONNOUSERSITE='1')
    os.makedirs(f'{HERE}/logs', exist_ok=True)
    _p = subprocess.Popen([PY, '-I', f'{HERE}/sam3_ex_worker.py'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=open(f'{HERE}/logs/sam3_ex_worker.log', 'a'), text=True, bufsize=1, env=env)
    while True:
        line = _p.stdout.readline()
        if not line: raise RuntimeError('SAM3 worker failed (logs/sam3_ex_worker.log)')
        try:
            if json.loads(line).get('ready'): return _p
        except ValueError: pass


def _decode(b64, shape):
    h, w = shape[:2]; return np.unpackbits(np.frombuffer(base64.b64decode(b64), np.uint8))[:h * w].reshape(h, w).astype(bool)


def query(rgb, boxes=None, prompts=None, min_score=0.02):
    rgb = np.ascontiguousarray(np.asarray(rgb, np.uint8)); p = _start(); rid = uuid.uuid4().hex
    p.stdin.write(json.dumps(dict(request_id=rid, rgb=base64.b64encode(rgb.tobytes()).decode(), shape=list(rgb.shape),
                                  boxes=boxes or [], prompts=prompts or [], min_score=min_score)) + '\n'); p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line: raise RuntimeError('SAM3 worker died')
        try: resp = json.loads(line)
        except ValueError: continue
        if resp.get('request_id') == rid or resp.get('error'): break
    if resp.get('error'): raise RuntimeError(resp['error'])
    return {k: [dict(r, mask=_decode(r['mask'], rgb.shape)) for r in v] for k, v in resp['results'].items()}


def with_exemplars(rgb, crops, corner='tl', pad=4):
    """Paste exemplar crops (HxWx3) along one image edge; returns (composite, boxes, pasted_mask)."""
    im = np.array(rgb, np.uint8, copy=True); H, W = im.shape[:2]; boxes = []; m = np.zeros((H, W), bool); x = pad
    for c in crops:
        h, w = c.shape[:2]; y = pad if corner[0] == 't' else H - h - pad
        x0 = x if corner[1] == 'l' else W - x - w
        im[y:y + h, x0:x0 + w] = c; boxes.append([x0, y, x0 + w, y + h]); m[y:y + h, x0:x0 + w] = True; x += w + pad
    return im, boxes, m


EXEMPLARS = f'{HERE}/exemplars'


def find_slot(rgb_head, max_area=20000, exemplar='slot_head_s0L4.png'):
    from PIL import Image
    ex = np.asarray(Image.open(f'{EXEMPLARS}/{exemplar}').convert('RGB'))
    comp, boxes, pm = with_exemplars(rgb_head, [ex]); import cv2
    excl = cv2.dilate(pm.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    for d in query(comp, boxes=boxes)['exemplar']:
        m = d['mask'] & ~excl
        if m.sum() < 50 or m.sum() < 0.5 * d['mask'].sum() or m.sum() > max_area: continue
        ys, xs = np.nonzero(m); return dict(mask=m, score=d['score'], centroid_uv=(float(xs.mean()), float(ys.mean())), box=d['box'])
    return None


def find_table_key(rgb_head, min_score=0.25):
    dets = query(rgb_head, prompts=['key'])['key']
    for d in dets:
        if d['score'] < min_score or d['mask'].sum() > 3000: continue
        ys, xs = np.nonzero(d['mask']); return dict(mask=d['mask'], score=d['score'], centroid_uv=(float(xs.mean()), float(ys.mean())), box=d['box'])
    return None
