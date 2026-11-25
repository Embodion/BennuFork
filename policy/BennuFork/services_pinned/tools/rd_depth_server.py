import sys
from pathlib import Path

sys.path[:] = [q for q in sys.path if Path(q or '.').resolve() != Path(__file__).resolve().parent]

import argparse
import threading
import time
import traceback
from multiprocessing.connection import Listener


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='robodojo_depth folder (rd_depth package + weights)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=18765)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--weights', default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.root).resolve()))
    from rd_depth.estimator import DepthEstimator
    from rd_depth.server import AUTHKEY
    from rd_depth.wire import pack, unpack
    est = DepthEstimator(a.device, a.weights)
    lock = threading.Lock()
    stats = dict(requests=0, errors=0, busy_s=0.0, rejected_handshakes=0)
    import numpy as np
    from rd_depth.cameras import CAMS, nominal_cameras
    home = np.array([0., -.35, .92, .707, 0., 0., .707])
    cams = nominal_cameras(dict(left_ee_pose=home + [-.3, 0, 0, 0, 0, 0, 0], right_ee_pose=home + [.3, 0, 0, 0, 0, 0, 0]))
    t = time.monotonic()
    est.predict_views([np.full((480, 640, 3), 128, np.uint8)] * 3, [cams[c]['K'] for c in CAMS],
                      [cams[c]['camera_to_world'] for c in CAMS])
    print(f'[rd_depth] warm-up {time.monotonic() - t:.1f} s', flush=True)
    print(f'[rd_depth] ready on {a.host}:{a.port} ({a.device}) weights={est.weights} sha256={est.weights_sha256}', flush=True)

    def serve(conn):
        with conn:
            while True:
                try:
                    req = unpack(conn.recv())
                except (EOFError, OSError):
                    return
                try:
                    with lock:
                        t = time.monotonic()
                        if req['op'] == 'predict':
                            out = est.predict(req['obs'])
                        elif req['op'] == 'predict_views':
                            out = dict(depth=est.predict_views(req['images'], req['Ks'], req['cam_to_world']), **est.info())
                        elif req['op'] == 'ping':
                            out = dict(ok=True, stats=dict(stats), **est.info())
                        else:
                            raise ValueError(f"unknown op {req['op']}")
                        if req['op'] != 'ping':
                            stats['requests'] += 1
                            stats['busy_s'] += time.monotonic() - t
                    conn.send(pack(dict(ok=True, result=out)))
                except Exception as e:
                    stats['errors'] += 1
                    try:
                        conn.send(pack(dict(ok=False, error=f'{type(e).__name__}: {e}', trace=traceback.format_exc())))
                    except (EOFError, OSError):
                        return

    with Listener((a.host, a.port), authkey=AUTHKEY) as lst:
        while True:
            try:
                conn = lst.accept()
            except Exception as e:
                stats['rejected_handshakes'] += 1
                print(f'[rd_depth] rejected connection: {type(e).__name__}: {e}', flush=True)
                continue
            threading.Thread(target=serve, args=(conn,), daemon=True).start()


if __name__ == '__main__':
    main()
