"""Round-21 fork switches (sw_f21)."""
import os


def _parse():
    out = {}
    for item in (os.environ.get("F21_OPTS") or "f21_wrist=1").split(","):
        item = item.strip()
        if not item:
            continue
        k, _, v = item.partition("=")
        out[k.strip()] = v.strip() if _ else "1"
    return out


OPTS = _parse()


def on(name):
    return str(OPTS.get(name, "0")).lower() not in ("0", "", "false", "off", "no")


def num(name, default):
    try:
        return float(OPTS[name])
    except (KeyError, ValueError):
        return float(default)

