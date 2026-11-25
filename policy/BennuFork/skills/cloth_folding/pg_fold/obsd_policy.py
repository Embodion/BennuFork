from .shell import Shell


class ObsdPolicy(Shell):
    def make_controller(self):
        from .obsd_fold import ObsdFold
        return ObsdFold(self.cfg)
