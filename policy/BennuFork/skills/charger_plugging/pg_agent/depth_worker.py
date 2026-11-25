"""Isolated depth worker (Depth Anything 3), JSON lines over stdin/stdout, GPU from CUDA_VISIBLE_DEVICES."""
import base64, json, os, sys
import numpy as np


def _vggt_omega(ckpt):
    """VGGT-Omega backend: images only in, per-view depth (up to scale) out; the table-plane fit fixes the scale."""
    import torch
    import torch.nn.functional as F
    from vggt_omega.models import VGGTOmega
    res = int(os.environ.get('PG_AGENT_VGGT_RES', '512'))
    model = VGGTOmega().to('cuda').eval(); model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    def infer(imgs):
        H, W = imgs[0].shape[:2]
        tok = (res // 16) ** 2; wp = int(round((tok * W / H) ** 0.5)); hp = int(round(tok / wp)); th, tw = hp * 16, wp * 16
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(i)).permute(2, 0, 1).float() / 255. for i in imgs]).cuda()
        x = F.interpolate(x, size=(th, tw), mode='bicubic', align_corners=False).clamp(0, 1)
        with torch.inference_mode(): pred = model(x[None])
        d = pred['depth'][0].float(); c = pred.get('depth_conf')
        c = c[0].float() if c is not None else torch.ones_like(d)
        if d.dim() == 4: d = d[..., 0]
        if c.dim() == 4: c = c[..., 0]
        d = F.interpolate(d[:, None], size=(H, W), mode='bilinear', align_corners=False)[:, 0].cpu().numpy()
        c = F.interpolate(c[:, None], size=(H, W), mode='bilinear', align_corners=False)[:, 0].cpu().numpy()
        return d, c
    return infer


def main():
    import torch
    import torch.nn.functional as F
    name = os.environ.get('PG_AGENT_DEPTH_MODEL', (__import__('os').environ['RSI_ASSET_DIR']+'/DA3-LARGE-1.1'))
    vggt = name.endswith('.pt')
    if vggt: infer = _vggt_omega(name)
    else:
        from depth_anything_3.api import DepthAnything3
        model = DepthAnything3.from_pretrained(name).to(torch.device('cuda')).eval()
    print(json.dumps(dict(ready=True, model=name, torch=torch.__version__)), flush=True)
    for line in sys.stdin:
        req = None
        try:
            req = json.loads(line)
            imgs = []
            for im in req['images']:
                h, w = im['shape'][:2]
                imgs.append(np.frombuffer(base64.b64decode(im['rgb']), np.uint8).reshape(h, w, 3).copy())
            ixt = np.asarray(req['intrinsics'], np.float32) if req.get('intrinsics') is not None else None
            ext = np.asarray(req['extrinsics'], np.float32) if req.get('extrinsics') is not None else None
            H, W = imgs[0].shape[:2]
            if vggt:
                depth, conf = infer(imgs)
                enc = lambda a: base64.b64encode(a.astype(np.float16).tobytes()).decode()
                print(json.dumps(dict(request_id=req.get('request_id'), shape=[H, W], depth=[enc(d) for d in depth],
                                      conf=[enc(c) for c in conf], intrinsics=None, extrinsics=None)), flush=True)
                continue
            with torch.inference_mode():
                pred = model.inference(imgs, extrinsics=ext, intrinsics=ixt, process_res=int(req.get('process_res', 504)))
            def up(a):
                t = torch.from_numpy(np.asarray(a, np.float32))[:, None]
                return F.interpolate(t, size=(H, W), mode='bilinear', align_corners=False)[:, 0].numpy()
            depth = up(pred.depth); conf = up(pred.conf) if getattr(pred, 'conf', None) is not None else np.ones_like(depth)
            ph, pw = pred.depth.shape[-2:]; K = np.asarray(pred.intrinsics, np.float64).copy()
            K[:, 0, :] *= W / pw; K[:, 1, :] *= H / ph
            enc = lambda a: base64.b64encode(a.astype(np.float16).tobytes()).decode()
            resp = dict(request_id=req.get('request_id'), shape=[H, W], depth=[enc(d) for d in depth], conf=[enc(c) for c in conf],
                        intrinsics=K.tolist(), extrinsics=np.asarray(pred.extrinsics, np.float64).tolist())
        except Exception as exc:
            resp = dict(request_id=req.get('request_id') if isinstance(req, dict) else None, error=type(exc).__name__ + ': ' + str(exc))
        print(json.dumps(resp), flush=True)


if __name__ == '__main__':
    main()
