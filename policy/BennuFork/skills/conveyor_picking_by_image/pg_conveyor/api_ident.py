import numpy as np
from pg_api import ask, tile

SCHEMA = {'type': 'object', 'required': ['same', 'reason'],
          'properties': {'same': {'enum': ['yes', 'no', 'unsure']}, 'reason': {'type': 'string'}}}
PROMPT = ("Image 0 (left) is a reference photo of one object. Image 1 (right) is an overhead camera view; the object to judge is "
          "the one inside the RED outline (other objects may be visible nearby - ignore them). The outlined object is about "
          "{h} cm tall as measured by a depth sensor. The views differ (reference is a frontal product photo, image 1 looks down "
          "from above), so judge by shape, parts and proportions, not by colour or lighting. Is the outlined object the same kind "
          "of object as the reference? Answer JSON {{\"same\": \"yes\"|\"no\"|\"unsure\", \"reason\": short}}.")


def ask_same(ref_rgb, cand_rgb, height_cm, out_png, purpose='conveyor_api_ident'):
    p = tile([np.asarray(ref_rgb), np.asarray(cand_rgb)], out_png, cols=2, cell=300, labels=[0, 1])
    ans = ask(purpose, PROMPT.format(h=round(float(height_cm), 1)), images=[p], schema=SCHEMA)
    if ans is None or ans.get('same') not in ('yes', 'no', 'unsure'): return None
    return ans


def cand_view(rgb, mask, box, win=150, out=300):
    """Fixed window around the candidate, its mask outline in red, upscaled (raw bbox crops were ~80 px)."""
    import cv2
    u = (box[0] + box[2]) // 2; v = (box[1] + box[3]) // 2; half = max(win // 2, (max(box[2] - box[0], box[3] - box[1]) * 3) // 4)
    img = np.asarray(rgb).copy(); cs, _ = cv2.findContours(np.asarray(mask).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (255, 0, 0), 1)
    h, w = img.shape[:2]; c = img[max(0, v - half):min(h, v + half), max(0, u - half):min(w, u + half)]
    return cv2.resize(c, (out, int(out * c.shape[0] / max(1, c.shape[1]))), interpolation=cv2.INTER_CUBIC)


def ref_view(rgb, box, pad=4, out=200):
    import cv2
    u0, v0, u1, v1 = box; h, w = rgb.shape[:2]
    c = np.asarray(rgb)[max(0, v0 - pad):min(h, v1 + pad), max(0, u0 - pad):min(w, u1 + pad)]
    return cv2.resize(c, (out, int(out * c.shape[0] / max(1, c.shape[1]))), interpolation=cv2.INTER_CUBIC)
