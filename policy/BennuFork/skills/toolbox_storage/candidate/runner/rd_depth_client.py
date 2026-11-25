import pickle
from multiprocessing.connection import Client

import numpy as np

AUTHKEY = b'rd_depth'
CAMS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


def _enc(x):
    if isinstance(x, np.ndarray):
        return {'__nd__': (str(x.dtype), x.shape, np.ascontiguousarray(x).tobytes())}
    if isinstance(x, dict):
        return {k: _enc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_enc(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _dec(x):
    if isinstance(x, dict):
        if '__nd__' in x:
            dt, shape, buf = x['__nd__']
            return np.frombuffer(buf, dtype=np.dtype(dt)).reshape(shape).copy()
        return {k: _dec(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_dec(v) for v in x]
    return x


class DepthClient:
    def __init__(self, host='127.0.0.1', port=18765, timeout_s=60):
        self.host, self.port, self.timeout_s = host, port, timeout_s
        self.conn = self._connect()

    def _connect(self, delays=(0.5, 1, 2, 4, 8, 15, 30)):
        import time
        for delay in tuple(delays) + (None,):
            try:
                return Client((self.host, self.port), authkey=AUTHKEY)
            except (ConnectionRefusedError, ConnectionResetError, FileNotFoundError, TimeoutError, OSError):
                if delay is None:
                    raise
                time.sleep(delay)

    def _call(self, **req):
        try:
            self.conn.send(pickle.dumps(_enc(req), protocol=4))
        except (EOFError, OSError):
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = self._connect()
            self.conn.send(pickle.dumps(_enc(req), protocol=4))
        if not self.conn.poll(self.timeout_s):
            raise TimeoutError('rd_depth server did not answer')
        rep = _dec(pickle.loads(self.conn.recv()))
        if not rep['ok']:
            raise RuntimeError(f"rd_depth server: {rep['error']}")
        return rep['result']

    def info(self):
        r = self._call(op='ping')
        return dict(weights=r.get('weights'), weights_sha256=r.get('weights_sha256'))

    def predict_views(self, images, Ks, cam_to_world):
        """images: 3 RGB uint8 (H,W,3) in CAMS order; Ks 3x(3,3); cam_to_world 3x(4,4) OpenCV. -> (3,H,W) float32 m."""
        return self._call(op='predict_views', images=[np.asarray(i, np.uint8) for i in images],
                          Ks=[np.asarray(k, float) for k in Ks],
                          cam_to_world=[np.asarray(t, float) for t in cam_to_world])['depth']

    def close(self):
        self.conn.close()
