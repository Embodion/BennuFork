"""Isolated SAM2 automatic-mask worker (cuda:1)."""
import base64,json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'pg_ersi_data/sam2_runtime'))
import torch
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.sam2_image_predictor import SAM2ImagePredictor

def main():
    device='cuda:'+__import__('os').environ.get('PG_SAM_GPU','1')
    model=build_sam2('configs/sam2.1/sam2.1_hiera_b+.yaml',str(root/'pg_ersi_data/sam2_runtime/sam2.1_hiera_base_plus.pt'),device=device,apply_postprocessing=False)
    amg=SAM2AutomaticMaskGenerator(model,points_per_side=32,pred_iou_thresh=0.7,stability_score_thresh=0.85,min_mask_region_area=80)
    predictor=SAM2ImagePredictor(model)
    print(json.dumps(dict(ready=True,torch=torch.__version__)),flush=True)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for line in sys.stdin:
            try:
                req=json.loads(line);raw=base64.b64decode(req['rgb']);h,w=req['shape'][:2]
                rgb=np.frombuffer(raw,np.uint8).reshape(h,w,3).copy()
                if req.get('mode','auto')=='auto':
                    anns=amg.generate(rgb);out=[]
                    for a in anns:
                        m=a['segmentation'].astype(bool);ys,xs=np.where(m)
                        out.append(dict(area=int(a['area']),bbox=[int(v) for v in a['bbox']],iou=float(a['predicted_iou']),stability=float(a['stability_score']),
                                        mask=base64.b64encode(np.packbits(m.reshape(-1)).tobytes()).decode()))
                    resp=dict(request_id=req.get('request_id'),masks=out)
                else:
                    predictor.set_image(rgb);kw={}
                    if 'box' in req:kw['box']=np.array(req['box'])
                    if 'points' in req:kw['point_coords']=np.array(req['points']);kw['point_labels']=np.array(req['labels'])
                    masks,scores,_=predictor.predict(multimask_output=True,**kw);best=int(np.argmax(scores))
                    resp=dict(request_id=req.get('request_id'),score=float(scores[best]),mask=base64.b64encode(np.packbits(masks[best].astype(bool).reshape(-1)).tobytes()).decode())
            except Exception as exc:resp=dict(request_id=req.get('request_id') if isinstance(req,dict) else None,error=type(exc).__name__+': '+str(exc))
            print(json.dumps(resp),flush=True)

if __name__=='__main__':main()
