"""Episode-level skill selection from the capability memory: instruction + first head RGB view -> one skill.

The agent sees only the observation (instruction text, images, robot state); benchmark identifiers never reach this
module. Each capability record in configs/capability_memory.json describes one closed-loop program of the skill
library: what it does (`description`), which objects it manipulates (`object_cues`), which actions it performs
(`action_cues`), and, where two programs perform the same activity under different scene conditions, the scene
condition it was developed for (`scene_condition`: clean | cluttered).

Selection (deterministic, once per episode, recorded with scores and rationale):
  1. score every capability by how well its cues are covered by the instruction:
       score = 0.6 * object coverage + 0.3 * action coverage + 0.1 * description word overlap
     where coverage = fraction of the capability's cue phrases found in the normalised instruction;
  2. the best capability is chosen if its score >= MIN_SCORE and beats the runner-up by >= MARGIN;
  3. otherwise, when the tied candidates differ only by scene condition, the head image decides (clean vs cluttered
     workspace, see scene_features); anything else is a selection failure -> the agent holds still (never guesses).
"""
from __future__ import annotations

import re

import numpy as np

MIN_SCORE = 0.5
MARGIN = 0.05
STOP = set('a an the and or of to into onto on in from with by then it its their them each all one two three four five '
           'after before as at is are be this that for using use'.split())


def _norm(text: str) -> str:
    return re.sub(r'[^a-z0-9\- ]+', ' ', str(text or '').lower()).replace('-', ' ')


def _words(text: str) -> set:
    return {w for w in _norm(text).split() if w not in STOP and len(w) > 1}


def _has(phrase: str, norm_text: str) -> bool:
    p = ' '.join(_norm(phrase).split())
    return re.search(r'(?<![a-z0-9])' + re.escape(p) + r'(?![a-z0-9])', norm_text) is not None


def scene_features(rgb) -> dict:
    """Two numbers from the workspace region of the head image (rows 8-62 %, columns 8-92 %).

    plain_table: fraction of pixels that look like a plain wooden table top (red-brown hue, moderate saturation and
    brightness). edges: fraction of pixels with a strong local gradient. An uncluttered workspace shows mostly plain
    table; a cluttered one (re-textured table, many distractor objects) has little plain table and many edges.
    """
    img = np.asarray(rgb, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] < 3:
        return dict(plain_table=0.0, edges=0.0)
    h, w = img.shape[:2]
    roi = img[int(h * 0.08):int(h * 0.62), int(w * 0.08):int(w * 0.92), :3] / 255.0
    mx, mn = roi.max(axis=2), roi.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    r, g, b = roi[..., 0], roi[..., 1], roi[..., 2]
    d = np.maximum(mx - mn, 1e-6)
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    wood = ((hue < 35) | (hue > 350)) & (sat > 0.35) & (sat < 0.9) & (mx > 0.15) & (mx < 0.7)
    gray = roi.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1))[:-1]
    gy = np.abs(np.diff(gray, axis=0))[:, :-1]
    return dict(plain_table=float(wood.mean()), edges=float(((gx + gy) > 0.12).mean()))


def is_cluttered(feat: dict, table_min: float = 0.3, edge_max: float = 0.13) -> bool:
    return not (feat['plain_table'] > table_min and feat['edges'] < edge_max)


class Selector:
    def __init__(self, capabilities: list[dict]):
        self.caps = []
        for cap in capabilities:
            if not cap.get('object_cues') or not cap.get('action_cues'):
                raise ValueError(f"capability {cap['id']} needs object_cues and action_cues")
            self.caps.append(cap)

    def scores(self, instruction: str) -> list[tuple[float, dict, dict]]:
        text = ' '.join(_norm(instruction).split())
        words = _words(instruction)
        out = []
        for cap in self.caps:
            obj = [c for c in cap['object_cues'] if _has(c, text)]
            act = [c for c in cap['action_cues'] if _has(c, text)]
            dw = _words(cap.get('description', ''))
            s = (0.6 * len(obj) / len(cap['object_cues']) + 0.3 * len(act) / len(cap['action_cues'])
                 + 0.1 * (len(words & dw) / max(len(dw), 1)))
            out.append((round(s, 4), cap, dict(objects=obj, actions=act)))
        out.sort(key=lambda x: -x[0])
        return out

    def select(self, instruction: str, head_rgb=None) -> dict:
        ranked = self.scores(instruction)
        top = [dict(skill=c['id'], score=s, matched=m) for s, c, m in ranked[:3]]
        record = dict(instruction=instruction, candidates=top)
        best_s, best, _ = ranked[0]
        if best_s < MIN_SCORE:
            return dict(record, skill=None, rationale=f'no capability covers this instruction (best {best_s})')
        tied = [c for s, c, _ in ranked if best_s - s < MARGIN]
        # capabilities that describe the same activity under different scene conditions share their cues; the
        # instruction cannot separate them, so they always go to the scene check together
        if best.get('scene_condition'):
            twins = [c for s, c, m in ranked if c.get('scene_condition') and c is not best and
                     c['object_cues'] == best['object_cues'] and c['action_cues'] == best['action_cues']]
            tied = [best] + twins if twins else tied
        if len(tied) == 1:
            return dict(record, skill=best['id'], rationale=f"best capability '{best['id']}' score {best_s}")
        conds = {c.get('scene_condition') for c in tied}
        if head_rgb is not None and len(tied) == 2 and conds == {'clean', 'cluttered'}:
            feat = scene_features(head_rgb)
            want = 'cluttered' if is_cluttered(feat) else 'clean'
            pick = [c for c in tied if c.get('scene_condition') == want][0]
            return dict(record, skill=pick['id'], scene=feat,
                        rationale=f"capabilities {[c['id'] for c in tied]} tie on the instruction; workspace {feat} -> {want}")
        return dict(record, skill=None, rationale=f"ambiguous: {[c['id'] for c in tied]} tie and no scene condition separates them")
