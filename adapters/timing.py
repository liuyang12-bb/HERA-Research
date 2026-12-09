"""Identify measured call intervals nested inside another scheduler call."""
from adapters.observations import measured


class SchedulerTiming:
    def __init__(self):
        self.depth = 0

    def observe(self, call, *args, **kwargs):
        role = "subphase" if self.depth else "total"
        self.depth += 1
        try:
            value, clocks = measured(call, *args, **kwargs)
        finally:
            self.depth -= 1
        return value, {"timing_role": role, **clocks}
