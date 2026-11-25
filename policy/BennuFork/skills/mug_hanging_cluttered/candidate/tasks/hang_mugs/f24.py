from __future__ import annotations

import json
import os

OPT_DEFAULTS = dict(
    f24_gr=0,
    f24_gr_blk=0,
    f24_gr_push=0.0,
    f24_gr_probe=0,
    f24_gr_probe_dz=0.02,
    f24_gr_probe_n=6,
    f24_gr_probe_tol=0.006,
    f24_gr_min_actions=160,
    f24_gr_max=3,
    f24_gr_mark=1,
    f24_cap=0,
    f24_s2=0,
    f24_bk=0,
    f24_big=0,
    f24_big_r=0.046,
    f24_big_sum=0.0,
    f24_m14=0,
    f24_m14_tilt=10.0,
    f24_m14_jstop=0,
    f24_m14_win=0,
    f24_m14_win_lo=55.0,
    f24_m14_win_hi=110.0,
    f24_m14_ban=0.0,
    f24_m14_stage=0,
    f24_m14_xmax=0.0,
    f24_m14_dstep=30.0,
    f24_m14_peg=0,
    f24_m14_gap=0.138,
    f24_m14_keep=0,
    f24_m14_rmax=0.055,
    f24_m14_hmax=0.0,
    f24_m14_reg=0,
    f24_m14_reg_r=0.06,
    f24_m14_wl=0,
    f24_m14_pad=10.0,
    f24_hx=0,
    f24_hx_m=0.012,
    f24_hx_px=4,
    f24_ls=0,
    f24_ls_n=20,
    f24_ls_px=8,
    f24_ls_dz=0.10,
    f24_ls_dx=0.12,
    f24_ls_settle=8,
    f24_ls_r=0.12,
    f24_ls_first=1,
    f24_ls_tries=2,
    f24_nf=0,
    f24_nf_yaw=0,
    f24_nf_lo=15.0,
    f24_nf_hi=135.0,
    f24_nf_nyaw=3,
    f24_nf_side=0,
    f24_nf_ho=0,
    f24_nf_ho_r=0.08,
    f24_nf_ho_min=360,
    f24_nf_ho_dl=20.0,
    f24_nf_again=0,
    f24_nf_dl=0.0,
    f24_m14_first=0,
    f24_m14_tries=2,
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
