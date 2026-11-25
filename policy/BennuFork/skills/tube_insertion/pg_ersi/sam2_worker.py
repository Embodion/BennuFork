import base64,hashlib,json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'pg_ersi_data/sam2_runtime'))
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def main():
    model=build_sam2('configs/sam2.1/sam2.1_hiera_b+.yaml',
        str(root/'pg_ersi_data/sam2_runtime/sam2.1_hiera_base_plus.pt'),device='cuda:'+__import__('os').environ.get('PG_SAM_GPU','1'),apply_postprocessing=False)
    predictor=SAM2ImagePredictor(model)
    print(json.dumps(dict(ready=True,torch=torch.__version__,cuda=torch.version.cuda)),flush=True)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for line in sys.stdin:
            try:
                request=json.loads(line);raw=base64.b64decode(request['rgb'],validate=True)
                digest=hashlib.sha256(raw).hexdigest()
                if digest!=request['image_sha256']:raise ValueError('Image hash mismatch')
                rgb=np.frombuffer(raw,np.uint8).reshape(480,640,3).copy()
                predictor.set_image(rgb)
                masks,scores,_=predictor.predict(box=np.array([195,145,445,345]),multimask_output=True)
                best=int(np.argmax(scores));mask=np.packbits(masks[best].astype(bool).reshape(-1))
                response=dict(request_id=request['request_id'],observation_id=request['observation_id'],
                    image_sha256=digest,score=float(scores[best]),mask=base64.b64encode(mask.tobytes()).decode())
            except Exception as exc:response=dict(error=type(exc).__name__+': '+str(exc))
            print(json.dumps(response),flush=True)


if __name__=='__main__':main()
