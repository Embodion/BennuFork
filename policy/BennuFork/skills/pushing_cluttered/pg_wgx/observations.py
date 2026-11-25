import os
import sys
from pg_agent.observations import clean_observation, save_observation, PHASES

RD_DEPTH_DIR = (__import__('os').environ['RSI_RD_DEPTH_ROOT']+'')
_dc = None


def has_depth(obs):
    return 'depth' in (obs.get('vision', {}).get('cam_head') or {})


def depth_client():
    global _dc
    if _dc is None:
        if RD_DEPTH_DIR not in sys.path: sys.path.insert(0, RD_DEPTH_DIR)
        from rd_depth.client import DepthClient
        _dc = DepthClient(port=int(os.environ.get('RD_DEPTH_PORT', 18765)))
    return _dc


def inject_model_depth(obs):
    """Write model depth into a RAW observation that has none (official arx_x5). One server call (three views)."""
    if has_depth(obs): return False
    depth_client().inject(obs)
    return True
