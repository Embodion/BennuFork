from __future__ import annotations

import base64
import io
import json
import urllib.request

import numpy as np


class Sam3Unavailable(RuntimeError):
    pass


class Sam3Client:
    def __init__(self, endpoint='http://127.0.0.1:18897', timeout=60, keep=12, min_score=.02):
        endpoint = __import__('os').environ.get('RSI_SAM3_URL') or endpoint
        self.endpoint, self.timeout = endpoint.rstrip('/'), float(timeout)
        self.keep, self.min_score = int(keep), float(min_score)
        self.requests, self.seconds = 0, 0.

    def raw_dets(self, img, phrases):
        import time
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(np.asarray(img, np.uint8)).save(buf, format='PNG')
        payload = dict(image_png=base64.b64encode(buf.getvalue()).decode(), keep=self.keep, min_score=self.min_score,
                       prompts=[dict(phrase=p, src='full', crop=None) for p in phrases])
        req = urllib.request.Request(self.endpoint + '/detect', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as stream:
                resp = json.load(stream)
        except Exception as exc:
            raise Sam3Unavailable(f'SAM3 service unavailable: {exc}') from exc
        self.requests += 1
        self.seconds += time.time() - t0
        out = {p: dict(dets=[]) for p in phrases}
        for d in resp.get('dets') or []:
            if d.get('phrase') not in out:
                continue
            x0, y0, x1, y1 = [int(v) for v in d['mbox']]
            n = (y1 - y0) * (x1 - x0)
            bits = np.unpackbits(np.frombuffer(base64.b64decode(d['bits']), np.uint8))[:n]
            out[d['phrase']]['dets'].append(dict(score=float(d['score']), box=[float(v) for v in d['box']],
                                                 mbox=[x0, y0, x1, y1], mask=bits.reshape(y1 - y0, x1 - x0).astype(bool)))
        for r in out.values():
            r['dets'].sort(key=lambda d: -d['score'])
        return out
