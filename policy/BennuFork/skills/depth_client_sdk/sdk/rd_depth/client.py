"""Client for rd_depth.server (numpy + stdlib only; usable from a policy env without torch).

    import sys; sys.path.insert(0, '${RSI_RD_DEPTH_ROOT}')
    from rd_depth.client import DepthClient
    dc = DepthClient(port=18765)
    out = dc.predict(obs)            # same obs/return format as DepthEstimator.predict (incl. weights, weights_sha256)
    dc.inject(obs)                   # writes obs['vision'][cam]['depth']
    dc.info()                        # {'weights': ..., 'weights_sha256': ...} -> put it in the run manifest
"""
from multiprocessing.connection import Client

import numpy as np

from .wire import pack, unpack

AUTHKEY = b'rd_depth'
CAMS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


class DepthClient:
    def __init__(self, host='127.0.0.1', port=18765, timeout_s=60):
        self.conn = Client((host, port), authkey=AUTHKEY); self.timeout_s = timeout_s

    def _call(self, **req):
        self.conn.send(pack(req))
        if not self.conn.poll(self.timeout_s): raise TimeoutError('rd_depth server did not answer')
        rep = unpack(self.conn.recv())
        if not rep['ok']: raise RuntimeError(f"rd_depth server: {rep['error']}\n{rep.get('trace', '')}")
        return rep['result']

    def ping(self): return self._call(op='ping')

    def info(self):
        """{'weights': path, 'weights_sha256': hex} of the model the server actually loaded (for run manifests)."""
        r = self.ping()
        return dict(weights=r.get('weights'), weights_sha256=r.get('weights_sha256'))

    def predict(self, obs):
        st = obs.get('state', obs)
        slim = dict(state={k: np.asarray(st[k], float) for k in ('left_ee_pose', 'right_ee_pose')},
                    vision={c: dict(color=np.asarray(obs['vision'][c]['color'] if 'color' in obs['vision'][c] else obs['vision'][c]['rgb'],
                                                     np.uint8)) for c in CAMS})
        return self._call(op='predict', obs=slim)

    def predict_views(self, images, Ks, cam_to_world):
        return self._call(op='predict_views', images=[np.asarray(i, np.uint8) for i in images], Ks=[np.asarray(k, float) for k in Ks],
                          cam_to_world=[np.asarray(t, float) for t in cam_to_world])['depth']

    def inject(self, obs):
        out = self.predict(obs)
        for c in CAMS: obs['vision'][c]['depth'] = out['depth'][c]
        return out

    def close(self): self.conn.close()
