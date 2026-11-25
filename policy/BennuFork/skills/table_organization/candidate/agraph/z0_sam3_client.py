"""HTTP client for the node-local raw SAM3 text-prompt service (z0_local)."""
import base64
import json
import time
import urllib.request

import numpy as np

DEFAULT_ENDPOINT = 'http://127.0.0.1:18891'


class Sam3RawClient:
    def __init__(self, endpoint=None, timeout=120, shape=(480, 640), waits=(10, 30, 60)):
        endpoint = __import__('os').environ.get('RSI_SAM3_URL') or endpoint
        self.endpoint = (endpoint or DEFAULT_ENDPOINT).rstrip('/')
        self.timeout, self.shape, self.waits = timeout, tuple(shape), tuple(waits)
        self.calls = []

    def _post(self, payload):
        req = urllib.request.Request(self.endpoint + '/detect', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=self.timeout) as stream:
            return json.load(stream)

    def detect(self, png_bytes, prompts):
        from PIL import Image
        import io
        h, w = Image.open(io.BytesIO(png_bytes)).size[::-1]
        payload = dict(image_png=base64.b64encode(png_bytes).decode(),
                       prompts=[dict(phrase=p, src=s, crop=list(c) if c else None) for p, s, c in prompts])
        t, err = time.time(), None
        for k in range(len(self.waits) + 1):
            try:
                resp = self._post(payload)
                break
            except Exception as exc:
                err = exc
                if k >= len(self.waits):
                    self.calls.append(dict(ok=False, error=str(exc)[:200], s=round(time.time() - t, 2)))
                    raise RuntimeError(f'sam3 service unavailable: {exc}') from exc
                time.sleep(self.waits[k])
        out = []
        for d in resp['dets']:
            x0, y0, x1, y1 = d['mbox']
            bits = np.unpackbits(np.frombuffer(base64.b64decode(d['bits']), np.uint8))[:(y1 - y0) * (x1 - x0)]
            m = np.zeros((h, w), bool)
            m[y0:y1, x0:x1] = bits.reshape(y1 - y0, x1 - x0).astype(bool)
            out.append(dict(phrase=d['phrase'], src=d['src'], score=float(d['score']), mask=m))
        self.calls.append(dict(ok=True, s=round(time.time() - t, 2), n=len(out), retried=err is not None,
                               timing=resp.get('timing')))
        return out
