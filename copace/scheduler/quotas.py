"""Node-local CPU allocation subject to per-job throughput floors and fixed cache shares."""

from functools import lru_cache
from math import log

from copace import require

FLOOR = 0.8
EPS = 1e-10


class Contracts:
    def __init__(self, service):
        self.service = service
        host = service.e.host
        self.cpu, self.ram = host.cpu, host.ram
        self.cores = tuple(host.catalog["cpu_per_gpu"])

    def rate(self, spec, cpu, ram):
        w, t, mk, dk, lock = spec
        return self.service.model.choose(
            mk, t, dk, ((w, cpu, ram),), self.service.optimize, lock
        ).speed

    def options(self, spec, reference):
        width = spec[0]
        target = self.rate(spec, *reference)
        frontier = []
        # Equal memory remains continuous in the CPU-only arm.
        mem = [reference[1]]
        for cores in self.cores:
            for ram in mem:
                cpu = cores * width
                rate = self.rate(spec, cpu, ram)
                if rate < FLOOR * target - EPS:
                    continue
                if any(m <= ram and v >= rate - EPS for _, m, v in frontier):
                    continue
                frontier.append((cpu, ram, rate))
        return [(c, m, log(v / target)) for c, m, v in frontier]

    @lru_cache(maxsize=16384)
    def _grid(self, capacity, specs):
        """Each spec is (local GPU count, template, model, layout, locked AP)."""
        occupied = sum(s[0] for s in specs)
        if not 0 < occupied <= capacity:
            raise ValueError("Invalid occupancy")
        budget = capacity * self.cpu, capacity * self.ram
        equal = tuple(
            (s[0] * capacity / occupied * self.cpu, s[0] * capacity / occupied * self.ram)
            for s in specs
        )
        if len(specs) == 1:
            return equal
        states = {(0, 0.0): (0.0, ())}
        for spec, reference in zip(specs, equal):
            next_states = {}
            for cpu, ram, gain in self.options(spec, reference):
                for (c, m), (value, plan) in states.items():
                    used = c + cpu, m + ram
                    if used[0] > budget[0] + EPS or used[1] > budget[1] + EPS:
                        continue
                    if used not in next_states or value + gain > next_states[used][0] + EPS:
                        next_states[used] = value + gain, plan + ((cpu, ram),)
            states = next_states
        if not states:
            raise ValueError("Equal shares should always have feasible grid points")
        value, best = max(states.values(), key=lambda item: item[0])
        if value <= EPS:
            return equal
        for i in (0, 1):
            if sum(q[i] for q in best) > budget[i] + 1e-8:
                raise ValueError("Overspent host budget")
        return best

    def solve(self, capacity, specs):
        try:
            return self._grid(capacity, specs)
        except ValueError as exc:
            if str(exc) != "Equal shares should always have feasible grid points":
                raise
        # RAM is fixed. Verify independently that even the cheapest CPU option
        # satisfying each floor would exceed the budget. Never mask other failures.
        occupied = sum(x[0] for x in specs)
        equal = tuple(self.service.e.host.node_share(capacity, occupied, x[0]) for x in specs)
        require(1 <= occupied <= capacity, "Invalid fallback")
        least = 0
        for spec, (cpu, ram) in zip(specs, equal, strict=True):
            floor = FLOOR * self.rate(spec, cpu, ram)
            valid = [
                q * spec[0] for q in self.cores if self.rate(spec, q * spec[0], ram) >= floor - EPS
            ]
            require(valid, "Missing individual options")
            least += min(valid)
        require(
            least > self.cpu * capacity + EPS, "Feasible discrete grid was incorrectly rejected"
        )
        stats = self.service.stats
        stats["grid_empty_calls"] += 1
        stats["grid_min_excess_max"] = max(
            stats["grid_min_excess_max"], least - self.cpu * capacity
        )
        if getattr(self.service, "_committing", False):
            stats["grid_empty_commits"] += 1
        return equal
