"""GPU candidate inventory, measured reader speeds and AP-specific supply bounds."""

import csv
import json
from collections import defaultdict
from functools import lru_cache
from math import isfinite, prod
from statistics import median
from typing import NamedTuple

from copace import DATA, require

CLOCKS = DATA / "cpu/clock_samples.jsonl"
TABLE = DATA / "profiles/plans.csv"
WRN = "wide_resnet_500M_256"
MOE = "moe_690M_256"


@lru_cache(maxsize=512)
def readers(route, plan, hosts, width):
    """Decode rank numbers directly. Return independent full reads per host and shard divisor."""
    if plan is None:
        return (width,) * hosts, hosts * width
    pp, dp, mp = plan
    require(route != "scalar" and prod(plan) == hosts * width, "inconsistent parallel degrees")
    counts = [0] * hosts
    for rank in range(hosts * width):
        slot, tensor = divmod(rank, mp)
        stage = slot % pp if route == "spread" else slot // dp
        leader = tensor == 0 and (stage == 0 or (route == "ends" and stage == pp - 1))
        if route == "rank" or leader:
            counts[rank // width] += 1
    expected = pp * dp * mp if route == "rank" else dp * (1 + int(route == "ends" and pp > 1))
    require(sum(counts) == expected, "input accounting")
    return tuple(counts), dp


def calibrate(record):
    """Per-core physical production rate, including concurrent ranks sharing one logical CPU."""
    by_cpu = defaultdict(list)
    for rank in record["rank_data"]:
        by_cpu[rank["affinity"][0]].append(rank)
    n = record["n"]
    require(
        record["case"][-1] == "dp" and sum(x["reads"] for v in by_cpu.values() for x in v) == n,
        "dp only",
    )
    return tuple(
        1e9 * sum(x["reads"] for x in pool) / (max(x["end"] for x in pool) - record["start"])
        for _, pool in sorted(by_cpu.items())
    )


def calibration():
    """One shared core, two distinct cores. No additional speed beyond observed concurrency."""
    samples = defaultdict(list)
    for line in CLOCKS.read_bytes().splitlines():
        t = json.loads(line)
        _, pipe, shape, cores, peers, route = t["case"]
        if peers or route != "dp":
            continue
        if shape == "pair":
            samples[pipe, cores].append(t["rate"])
        if shape == "text":
            samples[pipe, 1].append(min(calibrate(t)))
    if len(samples) != 6 or any(len(v) != 3 for v in samples.values()):
        raise ValueError("Incomplete DP calibration")
    return {
        p: (median(samples[p, 1]), median(samples[p, 2]) if (p, 2) in samples else None)
        for p in ("standard", "augmix", "online", "tokens")
    }


def candidates():
    data = defaultdict(list)
    with TABLE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["task_model"] != "True" or r["complete_degree_set"] != "True":
            continue
        h, w = int(r["num_hosts"]), int(r["gpus_per_host"])
        p = tuple(int(r[k]) for k in ("pp", "dp", "mp"))
        est = float(r["throughput_samples_per_s"])
        if r["status"] != "ok" or prod(p) != h * w or not 0 < est < float("inf"):
            raise ValueError(r)
        # Two full end-stage readers if PP>1. One leader for each TP group.
        counts, div = readers("ends", p, h, w)
        rho = tuple(c / div for c in counts)
        data[r["model_key"], r["device_key"]].append((est, p, rho))
    for key, items in data.items():
        items.sort(reverse=True)
        n = prod(items[0][1])
        allowed = {
            (a, b, n // (a * b))
            for a in range(1, n + 1)
            for b in range(1, n + 1)
            if not n % (a * b)
        }
        if len(allowed) != len(items) or allowed != {p for _, p, _ in items}:
            raise ValueError(key)
    if sum(len(v) > 1 for v in data.values()) != 27:
        raise ValueError("Candidate inventory drift")
    return dict(data)


class Choice(NamedTuple):
    speed: float
    gpu: float
    ap: tuple | None
    best: tuple | None
    limit: float | None
    fraction: float
    scalar: float
    baseline: float
    pipe: str | None


def key(gpu, h, w):
    return f"{h}_{gpu}_{h}_n_{w}_d"


def workers(pipe, cores, readers, ratio):
    """Return CPU-equivalent concurrency and the number of usable worker lanes."""
    if not pipe or not readers:
        return 0.0, 0
    lanes = min(2 if pipe in ("standard", "augmix") else 1, readers)
    b = min(lanes, cores * ratio)
    return b, 1 + int(b > 1 + 1e-10)


class Model:
    def __init__(self, beta, rates, host):
        require(host.cpu == 6 and beta > 0, "Invalid per-card budget")
        self.rates, self.host = rates, host
        self.table, self.clock = candidates(), calibration()
        self.ratio = beta / host.cpu

    def pipe(self, mk, template):
        if mk == WRN:
            return "augmix"
        if mk == MOE:
            return "tokens" if template == "low_sensitivity" else "online"
        return None

    @lru_cache(maxsize=131072)
    def choose(self, mk, template, dk, budgets, optimize, lock=None):
        scalar = self.rates[mk][dk][0]
        fraction = min(self.host.fraction(template, c / w, m / w) for w, c, m in budgets)
        pipe = self.pipe(mk, template)
        plans = self.table.get((mk, dk))
        if not plans:
            # Opaque layouts still incur input work. Use one balanced pass as an
            # optimistic proxy, never create an AP candidate or a GPU estimate.
            if lock is not None:
                raise ValueError("Locked AP absent")
            n = sum(w for w, _, _ in budgets)
            plans = [(scalar, None, tuple(w / n for w, _, _ in budgets))]
        top, best, _ = plans[0]
        selected = None
        for est, p, rho in plans:
            if selected and (not optimize or pipe is None) and lock is None:
                break
            gpu = scalar if est == top else scalar * (est / top)
            h = None
            if pipe is not None:
                one, two = self.clock[pipe]
                h = float("inf")
                for share, (w, c, _) in zip(rho, budgets, strict=True):
                    if not share:
                        continue
                    readers = w if p is None else round(share * p[1])
                    b, _ = workers(pipe, c, readers, self.ratio)
                    supply = b * one if b <= 1 else one + (two - one) * (b - 1)
                    h = min(h, supply / share)
                if not isfinite(h) or h <= 0:
                    raise ValueError("No valid loader service")
            v = gpu * fraction if h is None else min(gpu * fraction, h)
            if p == best:
                base = v
            if lock is not None and p != lock:
                continue
            if selected is None or v > selected.speed + 1e-10:
                selected = Choice(v, gpu, p, best, h, fraction, scalar, base, pipe)
        if selected is None:
            raise ValueError((mk, dk, lock))
        return selected
