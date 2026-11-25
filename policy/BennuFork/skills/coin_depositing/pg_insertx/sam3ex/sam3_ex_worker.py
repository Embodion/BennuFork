"""SAM 3 worker for the key study (copied/adapted from pg_conveyor/sam3_worker.py; user's sam3 env, checkpoint read-only)."""
import base64, json, sys, os
import numpy as np


def main():
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(checkpoint_path=(__import__('os').environ['RSI_SAM3_CKPT']+''), load_from_HF=False)
    proc = Sam3Processor(model, confidence_threshold=0.02)
    print(json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin:
        req = None
        try:
            req = json.loads(line); h, w = req['shape'][:2]
            rgb = np.frombuffer(base64.b64decode(req['rgb']), np.uint8).reshape(h, w, 3).copy(); results = {}
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                def rows_of(st):
                    out = []
                    for m, b, s in zip(st['masks'].squeeze(1).cpu().numpy().astype(bool), st['boxes'].float().cpu().numpy(), st['scores'].float().cpu().numpy()):
                        if float(s) < float(req.get('min_score', 0.02)): continue
                        out.append(dict(score=float(s), box=[float(v) for v in b], area=int(m.sum()), mask=base64.b64encode(np.packbits(m.reshape(-1)).tobytes()).decode()))
                    return sorted(out, key=lambda r: -r['score'])
                if req.get('boxes'):
                    st = proc.set_image(Image.fromarray(rgb))
                    for x0, y0, x1, y1 in req['boxes']:
                        st = proc.add_geometric_prompt([(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h], True, st)
                    results['exemplar'] = rows_of(st)
                for p in req.get('prompts', []):
                    st = proc.set_image(Image.fromarray(rgb)); results[p] = rows_of(proc.set_text_prompt(state=st, prompt=p))
            resp = dict(request_id=req.get('request_id'), results=results)
        except Exception as exc:
            resp = dict(request_id=req.get('request_id') if isinstance(req, dict) else None, error=type(exc).__name__ + ': ' + str(exc))
        print(json.dumps(resp), flush=True)


if __name__ == '__main__':
    main()
