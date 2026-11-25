import hashlib
import time
from pathlib import Path

import numpy as np

from .cameras import CAMS, nominal_cameras


def _state_of(obs):
    st = obs.get('state', obs)
    return {k: np.asarray(st[k], float).reshape(-1)[:7] for k in ('left_ee_pose', 'right_ee_pose')}


def _rgb_of(obs, cam):
    v = obs['vision'][cam]
    img = np.asarray(v['color'] if 'color' in v else v['rgb'])
    if img.ndim != 3 or img.shape[2] < 3: raise ValueError(f'{cam}: expected HxWx3 image, got {img.shape}')
    return np.ascontiguousarray(img[..., :3]).astype(np.uint8)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''): h.update(chunk)
    return h.hexdigest()


class DepthEstimator:
    def __init__(self, device='cuda', weights=None):
        import torch
        from . import model as M
        self.M, self.torch, self.device = M, torch, torch.device(device)
        if self.device.type == 'cuda': torch.cuda.set_device(self.device)
        self.weights = str(Path(weights or M.WEIGHTS).resolve())
        self.weights_sha256 = _sha256(self.weights)
        self.net = M.load_net(self.weights, device=self.device)

    def info(self):
        return dict(weights=self.weights, weights_sha256=self.weights_sha256)

    def predict_views(self, images, Ks, cam_to_world):
        """images: 3 RGB uint8 (H,W,3) in CAMS order; Ks: 3x(3,3); cam_to_world: 3x(4,4). Returns (3,H,W) float32 metres."""
        torch, M = self.torch, self.M
        h, w = images[0].shape[:2]
        xs, Kp = zip(*[M.preprocess(np.asarray(i, np.uint8), k) for i, k in zip(images, Ks)])
        w2c = torch.from_numpy(np.stack([np.linalg.inv(np.asarray(T, np.float64)) for T in cam_to_world])).float()
        with torch.inference_mode():
            d = M.forward_metric(self.net, torch.stack(xs)[None].to(self.device), w2c[None].to(self.device),
                                 torch.from_numpy(np.stack(Kp))[None].to(self.device), out_hw=(h, w))
        return d[0].float().cpu().numpy()

    def predict(self, obs):
        t = time.time()
        cams = nominal_cameras(_state_of(obs))
        imgs = [_rgb_of(obs, c) for c in CAMS]
        d = self.predict_views(imgs, [cams[c]['K'] for c in CAMS], [cams[c]['camera_to_world'] for c in CAMS])
        return dict(depth={c: d[i] for i, c in enumerate(CAMS)}, cameras=cams, ms=(time.time() - t) * 1000, **self.info())

    def inject(self, obs):
        out = self.predict(obs)
        for c in CAMS: obs['vision'][c]['depth'] = out['depth'][c]
        return out
