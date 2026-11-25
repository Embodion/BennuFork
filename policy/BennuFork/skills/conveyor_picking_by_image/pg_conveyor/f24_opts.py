import os

PRESETS = {
    'm24': dict(wa_belt=1, wa_nmin=1000, wa_far=0.03, wa_near=0.09, wa_top=0.02, wa_nfrac=0.25,
                sc=1, sc_hold=1, sc_block=1, sc_zone=1, sc_gentle=1, sc_shake=1,
                dl=1, dl_accept=0.03, band_tall_h=0.07, band_hi_short=0.52, eq_guard=1),
}


def parse(raw):
    out = []
    for kv in str(raw or '').split(','):
        if '=' in kv:
            k, v = kv.split('=', 1)
            if k.strip(): out.append((k.strip(), v.strip()))
    return out


def apply_opts(cfg):
    """-> (cfg, opts string). cfg itself is returned when no option is given."""
    raw = os.environ.get('F21_OPTS', '') or ''
    kv = parse(raw)
    if not kv: return cfg, ''
    out = dict(cfg)
    for k, v in kv:
        if k in PRESETS and v.lower() in ('1', 'true', 'yes', 'on'): out.update(PRESETS[k])
    for k, v in kv: out[k] = v
    return out, ','.join(f'{k}={v}' for k, v in kv)
