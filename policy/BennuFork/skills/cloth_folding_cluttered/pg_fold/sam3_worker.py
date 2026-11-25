"""Isolated SAM3 text-prompt worker (GPU from PG_SAM_GPU via CUDA_VISIBLE_DEVICES, default 1)."""
import base64,json,sys,os
import numpy as np

def main():
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    ckpt=os.environ.get('PG_FOLD_SAM3_CKPT',(__import__('os').environ['RSI_SAM3_CKPT']+''))
    model=build_sam3_image_model(checkpoint_path=ckpt,load_from_HF=False)
    proc=Sam3Processor(model,confidence_threshold=float(os.environ.get('PG_FOLD_SAM3_CONF','0.2')))
    print(json.dumps(dict(ready=True,torch=torch.__version__)),flush=True)
    for line in sys.stdin:
        req=None
        try:
            req=json.loads(line);h,w=req['shape'][:2]
            rgb=np.frombuffer(base64.b64decode(req['rgb']),np.uint8).reshape(h,w,3).copy()
            results={}
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                state=proc.set_image(Image.fromarray(rgb))
                for prompt in req.get('prompts',['shirt']):
                    out=proc.set_text_prompt(state=state,prompt=prompt)
                    masks=out['masks'].squeeze(1).cpu().numpy().astype(bool);boxes=out['boxes'].float().cpu().numpy();scores=out['scores'].float().cpu().numpy()
                    rows=[]
                    for m,b,s in zip(masks,boxes,scores):
                        if float(s)<float(req.get('min_score',0.3)):continue
                        rows.append(dict(score=float(s),box=[float(v) for v in b],area=int(m.sum()),mask=base64.b64encode(np.packbits(m.reshape(-1)).tobytes()).decode()))
                    results[prompt]=sorted(rows,key=lambda r:-r['score'])
            resp=dict(request_id=req.get('request_id'),results=results)
        except Exception as exc:resp=dict(request_id=req.get('request_id') if isinstance(req,dict) else None,error=type(exc).__name__+': '+str(exc))
        print(json.dumps(resp),flush=True)

if __name__=='__main__':main()
