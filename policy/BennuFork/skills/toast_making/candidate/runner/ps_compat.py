"""Policy-server compatibility for controllers written against measured finger joints (ps_fingers=command)."""
from __future__ import annotations


def install(skills, io, wrist_views, finger_kind, log=None, cfg=None):
    if finger_kind != 'command' or not hasattr(skills, '_jaw_contact'):
        return dict(installed=False, finger_kind=finger_kind)
    from agraph import grasp_verify

    original = skills._jaw_contact
    cache = {}

    def _jaw_contact(arm):
        if float(io.g[arm]) > 0:
            return original(arm)
        key = (arm, int(io.action_count))
        if key not in cache:
            table_z = skills._table_z() if hasattr(skills, '_table_z') else None
            if len(cache) > 16:
                cache.clear()
            cache[key] = grasp_verify.contact(io, arm, (wrist_views or {}).get(arm), table_z, cfg)
        return cache[key]

    skills._jaw_contact = _jaw_contact
    skills.grasp_verify = grasp_verify
    info = dict(installed=True, finger_kind=finger_kind, jaw_contact='agraph.grasp_verify (wrist ft7 occupancy)',
                cfg=dict(grasp_verify.DEFAULTS, **(cfg or {})))
    if log is not None:
        log('ps_compat', **info)
    return info
