"""Shortest remaining service time with fixed-width heterogeneous placement.

Estimate service time using the last grant or the fastest ideal offer.
Prefer the incumbent GPU type on a throughput tie. After GPU packing,
TUNE can redistribute CPU and input cache without changing the GPU plan.
"""

from collections import defaultdict

from copace import require
from copace.models.service import Service
from copace.scheduler.targets import device

from .tune import profile, tune_assign


class Planner:
    def __init__(self, nodes, rates, jobs, service):
        require(not service.optimize, "Unexpected AP option")
        self.service = service
        self.sizes = dict(nodes.values())
        self.nodes = nodes
        self.pools = {g: [n for n, (k, _) in nodes.items() if g == k] for g in self.sizes}
        self.inventory = {}
        for j in jobs.values():
            mk, t, n = key = j["model_key"], j["template"], j["requested_gpus"]
            if key in self.inventory:
                continue
            menu = self.inventory[key] = {}
            for g, size in self.sizes.items():
                w = min(n, size)
                if device(g, n, size) not in rates[mk] or n % w:
                    continue
                demand, fair, top, base = profile(service.model, mk, t, g, n // w, w, size)
                menu[g] = top, demand, fair
            require(menu, "Missing fixed-width offer")

    def schedule(self, ready, prev, table, caps):
        grants = {}
        priority = []
        for j in ready:
            k, n = j["job"], j["requested_gpus"]
            opts = self.inventory[j["model_key"], j["template"], n]
            rate = j.get("rate_iterations_per_s")
            if not rate:
                rate = max(x[0] for x in opts.values()) / j["batch"]
            priority.append((j["remaining_iterations"] / rate, j["arrive_round"], k, n, opts))
        left = caps.copy()
        for _, _, k, n, opts in sorted(priority):
            feasible = [g for g in opts if left[g] >= n]
            if not feasible:
                continue
            g = max(feasible, key=lambda g: (opts[g][0], prev.get(k) == (g, n)))
            grants[k] = (g, n, opts[g][1], opts[g][2])
            left[g] -= n
            if not any(left.values()):
                break
        self.service.tune_order = {k: i for i, k in enumerate(grants)}
        return self.pack(grants, table)

    def pack(self, grants, table):
        # Descending powers of two guarantee compact packability within a pool.
        # Use a preference for hosts that can fit the desired CPU and cache.
        result = {n: [""] * size for n, (_, size) in self.nodes.items()}
        budget = {n: [size * 6, size * 62.5] for n, (_, size) in self.nodes.items()}
        old = defaultdict(set)
        for n, row in table.items():
            for index, owner in enumerate(row):
                if owner:
                    old[owner].add((n, index))
        for k in sorted(grants, key=lambda a: -grants[a][1]):
            g, n, ideal, fair = grants[k]
            w = min(n, self.sizes[g])

            def cost(h):
                free = result[h].count("")
                keep = sum((h, i) in old[k] and not v for i, v in enumerate(result[h]))
                return (budget[h][0] < ideal[0] or budget[h][1] < ideal[1], -keep, free, h)

            # A multiple of w stays free on every eligible host.
            options = [h for h in self.pools[g] if result[h].count("") >= w]
            if len(options) < n // w:
                raise ValueError("Fragmented grant")
            hosts = sorted(options, key=cost)[: n // w]
            pair = ideal if all(not cost(h)[0] for h in hosts) else fair
            for h in hosts:
                available = [i for i, v in enumerate(result[h]) if not v]
                available.sort(key=lambda i: (h, i) not in old[k])
                for i in available[:w]:
                    result[h][i] = k
                for d in (0, 1):
                    budget[h][d] -= pair[d]
        return result


class Tuned(Service):
    """Evaluate TUNE grants with the common service and accounting model."""

    # Service.assign applies the measured response only after the grants
    # have been selected. Preserve that wrapper in the calibration panel.
    _allocate = tune_assign
