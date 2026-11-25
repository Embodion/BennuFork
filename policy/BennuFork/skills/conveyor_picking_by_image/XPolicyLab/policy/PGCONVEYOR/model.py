from pg_conveyor.obsd_policy import ObsdPolicy


def Model(cfg, *a, **kw):
    if str((cfg or {}).get('mode', '')) == 'obsd': return ObsdPolicy(cfg, *a, **kw)
    raise ValueError('the release ships only the observation-only shell (mode=obsd)')
