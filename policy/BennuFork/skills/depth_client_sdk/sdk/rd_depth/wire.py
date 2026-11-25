"""Version-independent message encoding: nested dicts/lists/scalars/strings with numpy arrays as (dtype, shape, bytes)."""
import pickle

import numpy as np


def _enc(x):
    if isinstance(x, np.ndarray): return {'__nd__': (str(x.dtype), x.shape, np.ascontiguousarray(x).tobytes())}
    if isinstance(x, dict): return {k: _enc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_enc(v) for v in x]
    if isinstance(x, np.generic): return x.item()
    return x


def _dec(x):
    if isinstance(x, dict):
        if '__nd__' in x:
            dt, shape, buf = x['__nd__']; return np.frombuffer(buf, dtype=np.dtype(dt)).reshape(shape).copy()
        return {k: _dec(v) for k, v in x.items()}
    if isinstance(x, list): return [_dec(v) for v in x]
    return x


def pack(obj): return pickle.dumps(_enc(obj), protocol=4)


def unpack(b): return _dec(pickle.loads(b))
