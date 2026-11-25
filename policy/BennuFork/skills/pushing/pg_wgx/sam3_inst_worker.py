"""SAM 3 single-box (SAM-1 task, predict_inst) worker for the wgx api_ground switch."""
import base64, json, sys
import numpy as np


def main():
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(checkpoint_path=(__import__('os').environ['RSI_SAM3_CKPT']+''), load_from_HF=False,
                                   enable_inst_interactivity=True)
    proc = Sam3Processor(model)
    print(json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin:
        req = None
        try:
            req = json.loads(line); h, w = req['shape'][:2]
            rgb = np.frombuffer(base64.b64decode(req['rgb']), np.uint8).reshape(h, w, 3).copy()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                st = proc.set_image(Image.fromarray(rgb))
                masks, scores, _ = model.predict_inst(st, point_coords=None, point_labels=None,
                                                      box=np.asarray(req['box'], np.float32)[None, :], multimask_output=False)
            m = np.asarray(masks[0]).astype(bool)
            resp = dict(request_id=req.get('request_id'), score=float(np.asarray(scores).reshape(-1)[0]),
                        mask=base64.b64encode(np.packbits(m.reshape(-1)).tobytes()).decode())
        except Exception as exc:
            resp = dict(request_id=req.get('request_id') if isinstance(req, dict) else None, error=type(exc).__name__ + ': ' + str(exc))
        print(json.dumps(resp), flush=True)


if __name__ == '__main__':
    main()
