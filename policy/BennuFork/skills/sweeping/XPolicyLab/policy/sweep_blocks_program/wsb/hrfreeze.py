
import numpy as np

from .lean import unit
from .lean5 import bristle_far
from .panguard import GuardAirLean
from .variant import V


class HRFreezeMixin:
    """Head registration applied before the first lip crossing only (see the module docstring)."""

    def head_register(self, hc, tag):
        if not V.get("hr_first_only") or getattr(self, "n_pass", 0) == 0:
            yield from super().head_register(hc, tag)
            return
        s, e = "right", self.e_grip_r
        tcp, _ = self.tcp_of(s, e)
        u = self.u_now()
        uh = unit([u[0], u[1]])
        hh = float(self.bg["hh"])
        al = float(self.bg["al_r"])
        cubes = [np.asarray(c, float) for c in (getattr(self, "last_cubes", None) or [])]
        far, n = bristle_far(self.obs["rgb"], self.fit, self.scene0.coef, tcp[:2], uh, hh, V["hr_h"], cubes=cubes,
                             min_px=V["hr_min_px"])
        if far is None:
            self.event("head_reg_frozen", tag=tag, ok=False, n=n, al_r=round(al, 4))
            return
        dal = float(far - hh - al)
        al0 = getattr(self, "hr_al0", None)
        would = al0 is not None and V["hr_lo"] <= far - hh - al0 <= V["hr_hi"] and abs(dal) >= V["hr_min"]
        self.event("head_reg_frozen", tag=tag, ok=True, n=n, far=round(float(far), 4), dal=round(dal, 4),
                   al_r=round(al, 4), would_apply=bool(would))


class FreezeGuardAirLean(HRFreezeMixin, GuardAirLean):
    """C54 (C52 merge + live-pan jump guard) + head registration before the first lip crossing only."""
