import base64, json, os, subprocess, uuid
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY = (__import__('os').environ['RSI_SAM3_PYTHON']+'')
LOG = os.path.join(os.path.dirname(HERE), 'pg_wgx_data', 'logs', 'sam3_inst_worker.log')
GRID = 80
SCALE = 2
_p = None

PROMPT = """This is one RGB image from a camera looking down at a table in front of a robot (original size {W} x {H} pixels;
it is shown enlarged, with grid lines every {g} original pixels labelled in ORIGINAL pixel coordinates).
Find two things:
1. "block": one solid T-shaped block standing on the table, about 8 cm long and 5.5 cm wide, both bars about 2 cm wide,
   about 1.5 cm tall (it casts a small shadow and has visible side faces). A robot gripper may cover part of it.
2. "target": one flat T-shaped patch of about the same size and shape printed flush on the table surface - no height, no
   side faces, no shadow; it is a marking, not an object.
Many other objects lie on the table; ignore them, and do not rely on colour - judge by the T shape, size and height.
Answer with tight bounding boxes in ORIGINAL pixel coordinates [x0, y0, x1, y1] (x to the right, y down), or null if that
thing is not visible. Reply with JSON only: {{"t_box": [x0, y0, x1, y1] or null, "pad_box": [x0, y0, x1, y1] or null}}"""
SCHEMA = {'type': 'object', 'required': ['t_box', 'pad_box'],
          'properties': {'t_box': {'type': ['array', 'null']}, 'pad_box': {'type': ['array', 'null']}}}


def _start():
    global _p
    if _p is not None and _p.poll() is None: return _p
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('PG_SAM_GPU', '0'), PYTHONNOUSERSITE='1')
    _p = subprocess.Popen([PY, '-I', f'{HERE}/sam3_inst_worker.py'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=open(LOG, 'a'), text=True, bufsize=1, env=env)
    while True:
        line = _p.stdout.readline()
        if not line: raise RuntimeError('SAM3 inst worker failed (' + LOG + ')')
        try:
            if json.loads(line).get('ready'): return _p
        except ValueError: pass


def segment_box(rgb, box):
    try:
        rgb = np.ascontiguousarray(np.asarray(rgb, np.uint8)); p = _start(); rid = uuid.uuid4().hex
        p.stdin.write(json.dumps(dict(request_id=rid, rgb=base64.b64encode(rgb.tobytes()).decode(), shape=list(rgb.shape),
                                      box=[float(v) for v in box])) + '\n'); p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line: return None, None
            try: r = json.loads(line)
            except ValueError: continue
            if r.get('request_id') == rid: break
        if r.get('error'): return None, None
        h, w = rgb.shape[:2]
        m = np.unpackbits(np.frombuffer(base64.b64decode(r['mask']), np.uint8))[:h * w].reshape(h, w).astype(bool)
        return m, r['score']
    except Exception:
        return None, None


def grid_image(rgb, path):
    """Head RGB enlarged SCALE x with labelled grid lines (original pixel coordinates); written as PNG."""
    import cv2
    a = np.asarray(rgb, np.uint8); H, W = a.shape[:2]
    big = cv2.resize(a, (W * SCALE, H * SCALE), interpolation=cv2.INTER_CUBIC)
    for x in range(GRID, W, GRID):
        cv2.line(big, (x * SCALE, 0), (x * SCALE, H * SCALE - 1), (255, 255, 255), 1)
        cv2.putText(big, str(x), (x * SCALE + 3, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    for y in range(GRID, H, GRID):
        cv2.line(big, (0, y * SCALE), (W * SCALE - 1, y * SCALE), (255, 255, 255), 1)
        cv2.putText(big, str(y), (3, y * SCALE - 4), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    return path


def _box(b, W, H):
    """Validated [x0, y0, x1, y1] in pixel coords, or None."""
    try:
        x0, y0, x1, y1 = [float(v) for v in b]
    except (TypeError, ValueError):
        return None
    x0, x1 = sorted((max(0., x0), min(W - 1., x1))); y0, y1 = sorted((max(0., y0), min(H - 1., y1)))
    return [x0, y0, x1, y1] if (x1 - x0) >= 4 and (y1 - y0) >= 4 else None


def ask_boxes(rgb, img_path, purpose='wgx_ground'):
    """dict(t_box, pad_box) in original pixel coords (each None if absent / invalid), or None if the call failed."""
    from pg_api import ask
    H, W = np.asarray(rgb).shape[:2]
    grid_image(rgb, img_path)
    a = ask(purpose, PROMPT.format(W=W, H=H, g=GRID), images=[img_path], schema=SCHEMA)
    if a is None: return None
    return dict(t_box=_box(a.get('t_box'), W, H) if a.get('t_box') else None,
                pad_box=_box(a.get('pad_box'), W, H) if a.get('pad_box') else None)
