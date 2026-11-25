import numpy as np

from pg_api import ask

SCHEMA = {'type': 'object', 'required': ['state', 'confidence', 'reason'],
          'properties': {'state': {'enum': ['in', 'resting', 'unsure']},
                         'confidence': {'enum': ['high', 'low']},
                         'reason': {'type': 'string'}}}

PROMPT = (
    "This is a close-up from a camera on a robot wrist, looking down. A gripper holds a flat metal key by its ring, "
    "blade pointing down, and has just pressed the blade down onto a dark cylindrical lock face about {h} cm below the "
    "camera. The lock face has a narrow slot in it. Decide which of these the picture shows:\n"
    "  \"in\"      - the blade has entered the slot: the blade is partly swallowed, its visible length is short, and "
    "the metal disappears at the face rather than lying across it.\n"
    "  \"resting\" - the blade has NOT entered: its tip is sitting on top of the face or against its edge, the whole "
    "blade is still visible above the surface, and it may be tilted or pushed sideways.\n"
    "Judge by how much of the blade is visible and whether it crosses or disappears into the surface - not by colour, "
    "shading or reflections. If the fingers hide the contact point so you cannot tell, answer \"unsure\".\n"
    "Answer JSON {{\"state\": \"in\"|\"resting\"|\"unsure\", \"confidence\": \"high\"|\"low\", \"reason\": short}}."
)


def _write_png(rgb, out_png):
    """Write the question image, creating its directory first.

    cv2.imwrite does NOT raise when the parent directory is missing - it returns False - so the first live
    api_relocate call wrote nothing and `ask` failed with FileNotFoundError in 0.0 s, never reaching the
    responder. Caught on run ar_on_s0_1; the switch then fell back correctly, but the question was never asked.
    """
    import cv2
    import os
    out_png = str(out_png)
    os.makedirs(os.path.dirname(out_png) or '.', exist_ok=True)
    if not cv2.imwrite(out_png, cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)):
        raise OSError(f'cv2.imwrite failed for {out_png}')
    return out_png


def ask_inserted(wrist_rgb, slot_depth_cm, out_png, purpose='insertx_api_insert'):
    import cv2
    img = np.asarray(wrist_rgb)
    out_png = _write_png(img, out_png)
    ans = ask(purpose, PROMPT.format(h=round(float(slot_depth_cm), 1)), images=[out_png], schema=SCHEMA)
    if ans is None or ans.get('state') not in ('in', 'resting', 'unsure'):
        return None
    return ans


def tip_view(rgb, out=512, keep=0.6):
    """Centre crop of the wrist frame, upscaled. The tip sits near the image centre at the press pose (the hand points
    straight down along the key axis), and the full 640x480 frame is mostly table, so a centre crop raises the share of
    pixels that carry the answer. No masking or outlining: the question is about what the metal does at the surface,
    and drawing on the image could bias it."""
    import cv2
    img = np.asarray(rgb)
    h, w = img.shape[:2]
    ch, cw = int(h * keep), int(w * keep)
    r0, c0 = (h - ch) // 2, (w - cw) // 2
    c = img[r0:r0 + ch, c0:c0 + cw]
    return cv2.resize(c, (out, int(out * c.shape[0] / max(1, c.shape[1]))), interpolation=cv2.INTER_CUBIC)



BOX_SCHEMA = {'type': 'object', 'required': ['found', 'box'],
              'properties': {'found': {'enum': ['yes', 'no']},
                             'box': {'type': 'array'},
                             'reason': {'type': 'string'}}}

BOX_PROMPT = (
    "This is a close-up from a camera on a robot wrist looking down at a wooden table. Somewhere in the picture "
    "there is a small metal key lying flat on the table: a long thin shaft with a flat ring at one end and small "
    "rectangular teeth at the other, about 5 cm long overall. The robot's own black gripper fingers are also in "
    "view, usually entering from the bottom of the frame.\n"
    "Give a TIGHT bounding box around THE KEY ONLY. Do not include any part of the gripper, the fingers, their "
    "shadow, or the table. If the key is partly behind a finger, box only the visible metal of the key.\n"
    "Answer JSON {\"found\": \"yes\"|\"no\", \"box\": [x0, y0, x1, y1] in pixels with the origin at the top-left, "
    "\"reason\": short}. If no key is visible, answer {\"found\": \"no\", \"box\": []}."
)


def ask_key_box(wrist_rgb, out_png, purpose='insertx_api_relocate'):
    """-> [x0,y0,x1,y1] in pixels, or None on any failure / "no key"."""
    out_png = _write_png(np.asarray(wrist_rgb), out_png)
    ans = ask(purpose, BOX_PROMPT, images=[out_png], schema=BOX_SCHEMA)
    if not ans or ans.get('found') != 'yes':
        return None
    box = ans.get('box') or []
    if len(box) != 4:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if not (x1 > x0 and y1 > y0):
        return None
    return [x0, y0, x1, y1]
