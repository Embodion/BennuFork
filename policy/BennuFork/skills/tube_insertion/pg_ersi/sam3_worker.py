import base64,hashlib,json,os,sys
import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

PROMPT='orange cap'


def main():
    ckpt=os.environ.get('PG_ERSI_SAM3_CKPT',(__import__('os').environ['RSI_SAM3_CKPT']+''))
    model=build_sam3_image_model(checkpoint_path=ckpt,load_from_HF=False,device='cuda')
    processor=Sam3Processor(model)
    print(json.dumps(dict(ready=True,torch=torch.__version__,cuda=torch.version.cuda,prompt=PROMPT)),flush=True)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for line in sys.stdin:
            try:
                request=json.loads(line);raw=base64.b64decode(request['rgb'],validate=True)
                digest=hashlib.sha256(raw).hexdigest()
                if digest!=request['image_sha256']:raise ValueError('Image hash mismatch')
                rgb=np.frombuffer(raw,np.uint8).reshape(480,640,3).copy()
                out=processor.set_text_prompt(state=processor.set_image(Image.fromarray(rgb)),prompt=PROMPT)
                scores=out['scores'].float().cpu().numpy()
                masks=out['masks'].float().cpu().numpy().reshape(len(scores),480,640)>.5 if len(scores) else []
                instances=[dict(score=float(s),mask=base64.b64encode(np.packbits(m.reshape(-1)).tobytes()).decode())
                           for s,m in zip(scores,masks)]
                response=dict(request_id=request['request_id'],observation_id=request['observation_id'],
                    image_sha256=digest,prompt=PROMPT,instances=instances)
            except Exception as exc:response=dict(error=type(exc).__name__+': '+str(exc))
            print(json.dumps(response),flush=True)


if __name__=='__main__':main()
