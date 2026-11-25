"""Fine-tuned DA3 any-view Giant (from DA3NESTED-GIANT-LARGE-1.1), posed 3-view metric depth."""
import json
import os
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get('RD_DEPTH_WEIGHTS', PKG / 'weights' / 'ft7_full.pt'))
CONFIG = PKG / 'weights' / 'anyview_config.json'
DA3_SRC = str(PKG / 'third_party')
PROC_W, PROC_H = 504, 378


def _torch():
    import torch
    return torch


def affine_inverse(A):
    torch = _torch()
    R = A[..., :3, :3]; T = A[..., :3, 3:]
    top = torch.cat([R.mT, -R.mT @ T], -1)
    bot = torch.zeros_like(top[..., :1, :]); bot[..., 0, 3] = 1
    return torch.cat([top, bot], -2)


def preprocess(rgb_u8, K):
    import cv2
    torch = _torch()
    h, w = rgb_u8.shape[:2]
    arr = cv2.resize(rgb_u8, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA if w > PROC_W else cv2.INTER_CUBIC)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = (torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255. - mean) / std
    K = np.asarray(K, np.float64).copy(); K[0] *= PROC_W / w; K[1] *= PROC_H / h
    return x, K.astype(np.float32)


def _normalize_extrinsics(w2c):
    ex = w2c @ affine_inverse(w2c[:, :1]); c2w = affine_inverse(ex)
    md = c2w[..., :3, 3].norm(dim=-1).median(dim=1).values.clamp(min=0.1)
    ex = ex.clone(); ex[..., :3, 3] = ex[..., :3, 3] / md[:, None, None]
    return ex


def _umeyama_scale(src, dst):
    torch = _torch()
    mu_s, mu_d = src.mean(1, keepdim=True), dst.mean(1, keepdim=True); xs, xd = src - mu_s, dst - mu_d
    var_s = (xs ** 2).sum((1, 2)) / src.shape[1]; cov = xd.mT @ xs / src.shape[1]
    U, D, Vh = torch.linalg.svd(cov)
    S = torch.ones_like(D); S[:, -1] = torch.sign(torch.linalg.det(U) * torch.linalg.det(Vh))
    return (D * S).sum(-1) / var_s.clamp(min=1e-9)


def load_net(weights=WEIGHTS, device='cuda'):
    """Also sets the processing resolution the weights were trained at (stored as 'proc_wh'; 504x378 if absent)."""
    global PROC_W, PROC_H
    torch = _torch()
    if DA3_SRC not in sys.path: sys.path.insert(0, DA3_SRC)
    from omegaconf import OmegaConf
    from depth_anything_3.cfg import create_object
    net = create_object(OmegaConf.create(json.load(open(CONFIG))['config']))
    ck = torch.load(weights, map_location='cpu', weights_only=True)
    net.load_state_dict(ck['state_dict'] if 'state_dict' in ck else ck, strict=True)
    PROC_W, PROC_H = tuple(ck.get('proc_wh', (504, 378))) if isinstance(ck, dict) else (504, 378)
    return net.to(device).eval()


def forward_metric(net, x, w2c, K, out_hw):
    """x (B,N,3,h,w); w2c (B,N,4,4) world->camera (OpenCV); K (B,N,3,3) at processed res. -> metric depth (B,N,H,W)."""
    torch = _torch(); F = torch.nn.functional
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = net(x, _normalize_extrinsics(w2c), K)
    raw = out.depth.float()
    if raw.dim() == 5: raw = raw[..., 0]
    s = _umeyama_scale(affine_inverse(w2c.float())[..., :3, 3], affine_inverse(out.extrinsics.float())[..., :3, 3])
    d = raw / s[:, None, None, None]; B, N = d.shape[:2]
    return F.interpolate(d.flatten(0, 1)[:, None], size=out_hw, mode='bilinear', align_corners=False)[:, 0].view(B, N, *out_hw)
