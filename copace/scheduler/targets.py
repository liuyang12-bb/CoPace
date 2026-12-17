"""Aggregate preferences only. Arena enforces actual placement feasibility."""

import warnings
from collections import Counter, defaultdict
from math import log1p, sqrt
from typing import NamedTuple

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix

WIDTHS = (1, 2, 4, 8, 16)


class Offer(NamedTuple):
    gpu: str
    cards: int
    cpu: int
    mem: int  # cache in 62.5 GB units per card
    speed: float


def device(gpu, cards, capacity):
    local = min(cards, capacity)
    nodes, extra = divmod(cards, local)
    if extra:
        raise ValueError("Uneven GPU layout")
    return f"{nodes}_{gpu}_{nodes}_n_{local}_d"


class Planner:
    """Relax aggregate GPU capacity, then pack integral GPU targets."""

    def __init__(self, nodes, rates, catalog, cpu, service):
        self.nodes, self.rates, self.cpu, self.service = nodes, rates, cpu, service
        self.capacity = dict(nodes.values())
        self.by_type = defaultdict(list)
        for node, (gpu, _) in nodes.items():
            self.by_type[gpu].append(node)
        self.cards = {k: len(row) * self.capacity[k] for k, row in self.by_type.items()}
        self.total = sum(self.cards.values())
        self.catalog = catalog
        if catalog["ram_gb_per_gpu"][:2] != [62.5, 125]:
            raise ValueError("Unexpected cache grid")
        self.demand = {}
        self.stats = Counter()

    def choices(self, job):
        mk, t = job["model_key"], job["template"]
        if (mk, t) not in self.demand:
            f = self.catalog["templates"][t]["fractions"][
                self.catalog["cpu_per_gpu"].index(self.cpu)
            ][0]
            options = []
            for g, cap in self.capacity.items():
                for n in WIDTHS:
                    if n <= self.cards[g]:
                        ev = self.rates[mk].get(device(g, n, cap))
                        if ev:
                            width = min(n, cap)
                            speed = self.service.nominal(mk, t, g, n // width, width)
                            self.stats["rerated_offers"] += int(abs(ev[0] * f - speed) > 1e-9)
                            options.append(Offer(g, n, self.cpu, 1, speed))
            top = max(
                self.rates[mk][d][0]
                for g in self.capacity
                if (d := device(g, 1, self.capacity[g])) in self.rates[mk]
            )
            self.demand[mk, t] = options, top
        return self.demand[mk, t]

    def relax(self, active, previous, step):
        # Sparse columns have one job constraint and three family budget constraints.
        keys = list(active)
        nr = len(keys)
        cap = np.ones(nr + 3 * len(self.cards))
        where = {}
        for i, (g, n) in enumerate(self.cards.items()):
            b = where[g] = nr + 3 * i
            cap[b : b + 3] = n, n * self.cpu, n
        rows, coefficients, scores, offers = [], [], [], []
        spans, weights = {}, {}
        for i, j in enumerate(keys):
            a = active[j]
            options, top = self.choices(a)
            remaining = a["remaining_iterations"] * a["batch"]
            age = step - a["arrive_round"]
            weight = sqrt(25 / max(1.0, remaining / (300 * top))) * (1 + min(age, 100) / 100)
            weights[j] = weight
            old = previous.get(j, ())
            start = len(offers)
            for offer in options:
                gpu, n, c, m, speed = offer
                delay = 0 if old and old[:2] == (gpu, n) else min(10 * n, 40)
                work = min(remaining, speed * (300 - delay))
                value = weight * log1p(work / (300 * top))
                # Constant admission value discourages buying expansion with queue time.
                scores.append(4.0 + value)
                offers.append(offer)
                b = where[gpu]
                rows.extend((i, b, b + 1, b + 2))
                coefficients.extend((1, n, c * n, m * n))
            spans[j] = start, len(offers)
        mat = csc_matrix(
            (
                np.asarray(coefficients, dtype=float),
                np.asarray(rows, dtype=np.int32),
                np.arange(0, 4 * len(offers) + 1, 4, dtype=np.int32),
            ),
            shape=(len(cap), len(offers)),
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=OptimizeWarning, message="Unrecognized options.*"
            )
            result = linprog(
                -np.asarray(scores),
                A_ub=mat,
                b_ub=cap,
                method="highs-ds",
                options={"threads": 1, "random_seed": 0},
            )
        if not result.success:
            raise ArithmeticError(result.message)
        self.stats["solves"] += 1
        self.stats["configurations"] += len(offers)
        x = result.x
        ranks = {}
        for j, (a, b) in spans.items():
            order = sorted(
                range(a, b), key=lambda h: (x[h], scores[h], -offers[h].cards), reverse=True
            )
            if 1e-7 < x[order[0]] < 1 - 1e-7:
                self.stats["fractional_jobs"] += 1
            ranks[j] = x[order[0]], [offers[h] for h in order]
        return ranks, weights

    def pack(self, ranks, weights, previous):
        # Each residual is (GPU slots, CPU cores, cache units). Do not borrow across nodes.
        left = {n: [cap, cap * self.cpu, cap] for n, (g, cap) in self.nodes.items()}
        selected = {}
        free = self.total

        def priority(j):
            x, options = ranks[j]
            o = options[0]
            return (x > 1e-7, o.cards if x > 1e-7 else 0, x > 0.999999, o.mem, o.cpu, weights[j])

        order = sorted(ranks, key=priority, reverse=True)
        for i, j in enumerate(order):
            if free == 0:
                break
            # Reserve at least a single GPU for each subsequent arrival if possible.
            limit = max(1, free - (len(order) - i - 1))
            old = previous.get(j)
            chosen = None
            for idx, o in enumerate(ranks[j][1]):
                gpu, n, c, m, _ = o
                if n > limit or n > free:
                    continue
                local = min(self.capacity[gpu], n)
                size = n // local
                same = old[2] if old and old[:2] == (gpu, n) else ()
                candidates = [
                    a
                    for a in self.by_type[gpu]
                    if left[a][0] >= local
                    and left[a][1]
                    >= local * c + (left[a][0] - local if free <= len(order) - i else 0)
                    and left[a][2] >= local * m
                ]
                if len(candidates) < size:
                    continue
                candidates.sort(key=lambda a: (a not in same, left[a][0], left[a][1], left[a][2]))
                dest = tuple(sorted(candidates[:size]))
                for a in dest:
                    left[a][0] -= local
                    left[a][1] -= local * c
                    left[a][2] -= local * m
                free -= n
                chosen = o, dest
                self.stats["nonfirst_picks"] += int(idx != 0)
                break
            if chosen:
                selected[j] = chosen
        return selected, left

    def plan(self, active, previous, step):
        """Return {alias: (type, count, node tuple, cores per card, cache GB per card)}."""
        if not active:
            return {}
        ranks, weights = self.relax(active, previous, step)
        selected, left = self.pack(ranks, weights, previous)
        if not selected:
            raise ArithmeticError("No job admitted")
        result = {}
        for j in sorted(selected, key=weights.get, reverse=True):
            offer, dest = selected[j]
            gpu, n, cpu, mem, speed = offer
            cap = self.capacity[gpu]
            used = cap - left[dest[0]][0]
            cpu = cap * self.cpu / used
            mem = cap / used
            result[j] = gpu, n, dest, cpu, mem * 62.5
        return result
