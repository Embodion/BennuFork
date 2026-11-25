"""Depth server: keeps the model on one GPU and answers requests over a local socket (multiprocessing.connection).

    ${RSI_DEPTH_PYTHON} -m rd_depth.server --port 18765 --device cuda:0
(run from ${RSI_RD_DEPTH_ROOT}, or put that dir on PYTHONPATH). Clients: rd_depth.client.DepthClient (numpy +
stdlib only, any Python >= 3.8). Arrays travel as raw bytes + shape/dtype, so numpy versions on both sides need not match.
One request at a time per connection; several clients may connect (served sequentially on the GPU).
"""
import argparse
import threading
import traceback
from multiprocessing.connection import Listener

import numpy as np

from .wire import pack, unpack

AUTHKEY = b'rd_depth'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=18765)
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--weights', default=None)
    a = ap.parse_args()
    from .estimator import DepthEstimator
    est = DepthEstimator(a.device, a.weights); lock = threading.Lock()
    print(f'[rd_depth] ready on {a.host}:{a.port} ({a.device}) weights={est.weights} sha256={est.weights_sha256}', flush=True)

    def serve(conn):
        with conn:
            while True:
                try: req = unpack(conn.recv())
                except (EOFError, OSError): return
                try:
                    with lock:
                        if req['op'] == 'predict': out = est.predict(req['obs'])
                        elif req['op'] == 'predict_views': out = dict(depth=est.predict_views(req['images'], req['Ks'], req['cam_to_world']), **est.info())
                        elif req['op'] == 'ping': out = dict(ok=True, **est.info())
                        else: raise ValueError(f"unknown op {req['op']}")
                    conn.send(pack(dict(ok=True, result=out)))
                except Exception as e:
                    conn.send(pack(dict(ok=False, error=f'{type(e).__name__}: {e}', trace=traceback.format_exc())))

    with Listener((a.host, a.port), authkey=AUTHKEY) as lst:
        while True:
            threading.Thread(target=serve, args=(lst.accept(),), daemon=True).start()


if __name__ == '__main__':
    main()
