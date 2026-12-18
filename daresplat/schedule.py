"""One-based iteration boundaries shared by all eight ablations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Components:
    ivp: bool = False
    wad: bool = False
    fused_adam: bool = False


METHODS = {
    "fastgs": Components(),
    "ivp": Components(ivp=True),
    "wad": Components(wad=True),
    "adam": Components(fused_adam=True),
    "ivp-wad": Components(ivp=True, wad=True),
    "ivp-adam": Components(ivp=True, fused_adam=True),
    "wad-adam": Components(wad=True, fused_adam=True),
    "daresplat": Components(ivp=True, wad=True, fused_adam=True),
}


@dataclass(frozen=True)
class Schedule:
    iterations: int = 30000
    cutoff: int = 15000
    interval_change: int = 20000
    pruning_interval: int = 3000

    def accumulate(self, t):
        return t < self.cutoff

    def refinement(self, t):
        return t > self.cutoff

    def prune(self, t):
        return self.cutoff < t < self.iterations and t % self.pruning_interval == 0

    def update(self, t):
        if t >= self.iterations:
            return False
        if t <= self.cutoff:
            return True
        return t % (32 if t <= self.interval_change else 64) == 0

    def window_end(self, t):
        """Pruning replaces parameter tensors, even when an update is also due."""
        if self.prune(t):
            return "prune"
        if t == self.iterations:
            return "final"
        if self.update(t):
            return "update"
        return None


# A short two-stage run for installation checks. No split or prune events.
SMOKE = Schedule(iterations=96, cutoff=20, interval_change=64)
