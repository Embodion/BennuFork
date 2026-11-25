def Model(cfg):
    if str(cfg.get('mode', '')) == 'obsd':
        from pg_ersi.obsd_policy import ObsdPolicy
        return ObsdPolicy(cfg)
    raise ValueError('pg_ersi runs only in obsd mode')
