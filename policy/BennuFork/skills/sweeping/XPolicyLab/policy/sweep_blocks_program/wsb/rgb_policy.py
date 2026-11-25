"""C55-RGB1 adds a single second look after a parked, empty mid-sweep scan."""
import numpy as np

from .empty_rgb import outside_marks, stable_marks
from .hrfreeze import FreezeGuardAirLean
from .variant import V


class RGBSecondLook(FreezeGuardAirLean):
    def reset(self):
        super().reset()
        self.previous_head = None
        self.rgb_recovery_used = False

    def update_obs(self, obs):
        self.previous_head = self.obs.get("rgb") if self.obs is not None else None
        super().update_obs(obs)

    def scan_live(self, tag, parked=True):
        cubes, reliable = super().scan_live(tag, parked)
        if (cubes or not reliable or not parked or self.rgb_recovery_used
                or not tag.startswith("sweep_scan") or not getattr(self, "n_pass", 0)
                or self.previous_head is None or self.obs["rgb"] is None
                or self.pan_now is None or not self.fit.has("left")):
            return cubes, reliable

        projection = (self.fit.M, self.fit.t["left"], self.scene0.coef, self.pan_now)
        prev = outside_marks(self.previous_head, *projection)
        curr = outside_marks(self.obs["rgb"], *projection)
        marks = stable_marks(prev, curr)
        reason = "no_unique_target"
        if len(marks) == 1:
            xy = np.asarray(marks[0]["xy"], float)
            initial = np.asarray(self.cubes0, float).reshape(-1, 2)
            within = (len(initial) and xy[0] <= initial[:, 0].max() + V["gate_dx"]
                      and initial[:, 1].min() - V["gate_dy"] <= xy[1] <= initial[:, 1].max() + V["gate_dy"])
            if within:
                self.last_cubes = [*self.last_cubes, xy]
                self.rgb_recovery_used = True
                cubes = [xy]
                reason = "target_returned"
            else:
                reason = "outside_initial_sweep_bounds"
        self.event("rgb_second_look", tag=tag, reason=reason, marks=marks, budget=self.left_budget())
        return cubes, reliable
