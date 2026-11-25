from .cameras import CAMS, nominal_cameras, backproject


def __getattr__(name):
    if name == 'DepthEstimator':
        from .estimator import DepthEstimator
        return DepthEstimator
    if name == 'DepthClient':
        from .client import DepthClient
        return DepthClient
    raise AttributeError(name)
