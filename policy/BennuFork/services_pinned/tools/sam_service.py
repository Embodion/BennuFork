"""Loopback-only official SAM2.1 (hiera small) segmentation service for the native episodes."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _HERE] + [_HERE]
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import queue
import time

import numpy as np
from PIL import Image

MODELS = Path(__file__).resolve().parents[1] / 'sam2_models'
CHECKPOINT_SHA = '6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=18873)
    ap.add_argument('--checkpoint', default=str(MODELS / 'sam2.1_hiera_small.pt'))
    ap.add_argument('--backend', default=str(MODELS / 'sam2_backend'))
    ap.add_argument('--replicas', type=int, default=4)
    ap.add_argument('--provenance-out', default='/tmp/rsi_sam2_provenance.json')
    args = ap.parse_args()
    sys.path.insert(0, str(args.backend))
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    config = 'configs/sam2.1/sam2.1_hiera_s.yaml'
    checkpoint_sha = sha(args.checkpoint)
    if checkpoint_sha != CHECKPOINT_SHA:
        raise RuntimeError('Existing official SAM2.1 checkpoint hash mismatch')
    pool = queue.Queue()
    for _ in range(max(1, args.replicas)):
        pool.put(SAM2ImagePredictor(build_sam2(config, args.checkpoint, device='cuda', apply_postprocessing=False)))
    provenance = dict(backend='official_facebookresearch_sam2',
                      source_repo='https://github.com/facebookresearch/sam2',
                      source_commit=json.loads((MODELS / 'SAM_STAGING.json').read_text())['source_commit'],
                      source_path=str(args.backend), config=config,
                      config_sha256=sha(Path(args.backend) / 'sam2' / config),
                      checkpoint=args.checkpoint, checkpoint_sha256=checkpoint_sha,
                      checkpoint_origin='https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt',
                      torch_version=torch.__version__, device=torch.cuda.get_device_name(0),
                      training='Generic pretrained SAM2.1; no task training or task scene assets',
                      service_sha256=sha(__file__), endpoint=f'http://127.0.0.1:{args.port}',
                      replicas=args.replicas)
    try:
        Path(args.provenance_out).write_text(json.dumps(provenance, indent=2))
    except OSError:
        pass
    stats = dict(requests=0, busy_s=0.)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            body = json.dumps(dict(provenance, stats=stats)).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            t0 = time.monotonic()
            try:
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                raw = base64.b64decode(payload['image_png'])
                if hashlib.sha256(raw).hexdigest() != payload['image_sha256']:
                    raise ValueError('Image hash mismatch')
                rgb = np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
                box = payload.get('box_xyxy')
                points = payload.get('points_xy')
                labels = payload.get('point_labels')
                if box is None and points is None:
                    raise ValueError('SAM requires RGB-derived semantic box or points')
                predictor = pool.get()
                try:
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                        predictor.set_image(rgb)
                        masks, scores, _ = predictor.predict(
                            box=None if box is None else np.asarray(box, np.float32),
                            point_coords=None if points is None else np.asarray(points, np.float32),
                            point_labels=None if labels is None else np.asarray(labels, np.int32),
                            multimask_output=False)
                finally:
                    pool.put(predictor)
                index = int(np.argmax(scores))
                mask = np.asarray(masks[index], bool)
                response = dict(mask_packbits=base64.b64encode(np.packbits(mask).tobytes()).decode(),
                                shape=list(mask.shape), score=float(scores[index]),
                                image_sha256=payload['image_sha256'], provenance=provenance)
                body = json.dumps(response).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(exc)}).encode())
            dt = time.monotonic() - t0
            stats['requests'] += 1
            stats['busy_s'] += dt
            print(f'{time.strftime("%H:%M:%S")} segment {dt * 1000:.0f}ms', flush=True)

    print(json.dumps({'ready': True, **provenance}), flush=True)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.daemon_threads = True
    server.serve_forever()


if __name__ == '__main__':
    main()
