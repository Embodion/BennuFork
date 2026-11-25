from __future__ import annotations

import json
import os

OPT_DEFAULTS = dict(
    f25_tilt_mm=0.0,
    f25_tilt_max=20.0,
    f25_tilt_half=1,
    f25_tilt_fb=1,
    f25_tilt_zmax=0.22,
)
_CACHE = None


def opts():
    global _CACHE
    if _CACHE is None:
        o = dict(OPT_DEFAULTS)
        over = {}
        for kv in (os.environ.get('F21_OPTS') or '').split(','):
            if '=' not in kv:
                continue
            k, v = kv.split('=', 1)
            k, v = k.strip(), v.strip()
            try:
                v = json.loads(v)
            except Exception:
                pass
            if k in OPT_DEFAULTS:
                o[k] = v
            elif k.startswith('P_'):
                over[k[2:]] = v
        _CACHE = (o, over)
    return _CACHE


def apply(p):
    o, over = opts()
    p.update(o)
    for k, v in over.items():
        if k in p:
            p[k] = v
    return p


def active():
    o, over = opts()
    return dict({k: v for k, v in o.items() if v != OPT_DEFAULTS[k]}, **{'P_' + k: v for k, v in over.items()})


def tilt_on(ctx, peg, p):
    """TI applies: switch on, small tree (the skill's own fact), x branch of the low level (by height above the table)."""
    if not p.get('f25_tilt_mm') or not ctx.facts.get('small_tree', False) or peg.get('side') not in (1, -1):
        return False
    return float(peg['z_mid']) - float(ctx.facts['table_z']) < float(p['f25_tilt_zmax'])


def tilt_deg(rho_s, p, sc=1.0):
    """Turn (deg) that moves the opening sc * f25_tilt_mm along the branch at the axis-to-opening distance rho_s (m)."""
    import math
    s = min(1.0, max(0.0, float(sc) * float(p['f25_tilt_mm']) * 1e-3 / max(float(rho_s), 1e-6)))
    return min(math.degrees(math.asin(s)), float(p['f25_tilt_max']))
