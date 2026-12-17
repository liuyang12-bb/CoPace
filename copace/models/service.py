"""One service evaluator for GPU targets, provisional slots and committed slots."""

import json
from collections import Counter, defaultdict
from functools import lru_cache
from math import isclose

from copace import ROOT, read_json, require
from copace.scheduler.quotas import Contracts

from .loader import Model, key
from .response import actual


class Service:
    def __init__(self, e, rates, case, bits):
        self.e = e
        self.model = Model(case.beta, rates, e.host)
        self.optimize = "A" in bits
        self.aware = "C" in bits
        self.predict_host = "H" in bits
        self.previous = {}
        self.solver = Contracts(self)
        self.stats = Counter()
        self.curve = (
            read_json(ROOT / "results/calibration/response.json")["curve"]
            if case.calibration
            else None
        )

    def assign(self, shapes, commit):
        require(commit or self.predict_host, "Host prediction in a GPU-only preview")
        self._committing = commit
        try:
            selected = self._allocate(shapes, commit)
            if not commit or not selected or self.curve is None:
                return selected
            return {
                uid: (
                    actual(self.curve, self.model.clock, self.model.ratio, choice, alloc),
                    alloc,
                    dk,
                )
                for uid, (choice, alloc, dk) in selected.items()
            }
        finally:
            self._committing = False

    def lock(self, uid, dk, reset):
        prior = self.previous.get(uid)
        return prior[1] if not reset and prior and prior[0] == dk else None

    @lru_cache(maxsize=4096)
    def nominal(self, mk, t, g, h, w, lock=None):
        if not self.predict_host:
            self.stats["gpu_only_prices"] += 1
            return self.model.rates[mk][key(g, h, w)][0]
        host = self.e.host
        return self.model.choose(
            mk, t, key(g, h, w), ((w, w * host.cpu, w * host.ram),) * h, self.optimize, lock
        ).speed

    def _allocate(self, shapes, commit):
        """uid -> (GPU, [(node_id, local width)], Arena would charge)."""
        e = self.e
        groups = defaultdict(list)
        specs, allocs = {}, defaultdict(list)
        for uid, (gpu, where, reset) in shapes.items():
            w = where[0][1]
            dk = key(gpu, len(where), w)
            r = e.records[uid]
            if dk not in self.model.rates[r["model_key"]] or any(v != w for _, v in where):
                return None
            specs[uid] = (w, r["template"], r["model_key"], dk, self.lock(uid, dk, reset))
            for node, _ in where:
                groups[node].append((r["job"], uid, w))
        for n, people in groups.items():
            cap, alias = e.capacity[n]
            used = sum(w for _, _, w in people)
            if used > cap:
                raise ValueError("Node capacity")
            people.sort()
            if (
                self.aware
                and len(people) > 1
                and all(len(shapes[uid][1]) == 1 for _, uid, _ in people)
            ):
                quotas = self.solver.solve(cap, tuple(specs[uid] for _, uid, _ in people))
                self.stats["commit_knapsacks" if commit else "forecast_knapsacks"] += 1
            else:
                quotas = [e.host.node_share(cap, used, w) for _, _, w in people]
            cpu = ram = 0.0
            for (name, uid, w), (c, m) in zip(people, quotas, strict=True):
                if commit and abs(c - e.host.node_share(cap, used, w)[0]) > 1e-8:
                    self.stats["active_node_contracts"] += 1
                cpu += c
                ram += m
                allocs[uid].append((alias, w, c, m))
            if cpu > cap * e.host.cpu + 1e-8 or ram > cap * e.host.ram + 1e-8:
                raise ValueError("Overspent CPU or RAM")
        results = {}
        for uid, (_, t, mk, dk, lock) in specs.items():
            alloc = sorted(allocs[uid])
            choice = self.model.choose(mk, t, dk, tuple(a[1:] for a in alloc), self.optimize, lock)
            results[uid] = (choice, alloc, dk)
        return results

    def snapshot(self, native):
        if native:
            raise ValueError("Host executor required")
        e = self.e
        s = e.scheduler
        jobs = s.running_job_queue
        shapes = {
            j.uuid: (
                j.resource_quota.gpu_type,
                [(nid, len(slots)) for nid, slots in j.resource_alloc.node_to_gpu_table.items()],
                j.uuid in e.reschedules,
            )
            for j in jobs
        }
        decisions = self.assign(shapes, True)
        if decisions is None:
            raise ValueError("Unrated placement")
        entries, previous = [], {}
        for job in jobs:
            uid = job.uuid
            rec = e.records[uid]
            v, nodes, dk = decisions[uid]
            gpu, where, charged = shapes[uid]
            cards = sum(w for _, w in where)
            loc = tuple(job.resource_quota.locality)
            if sorted(loc) != sorted(w for _, w in where):
                raise ValueError("Different GPU quota and placement")
            sec = e.gpu_time(job.model_name, job.batch_size, gpu, loc)
            if not isclose(job.batch_size / sec, v.scalar, rel_tol=1e-10):
                raise ValueError("Native scalar drift")
            if rec.get("start_time_s") is None:
                rec["start_time_s"] = s.global_timer - e.interval
            if charged:
                rec["changes"] += 1
                rec["debt_s"] = e.tune(cards)
            rec["rate_iterations_per_s"] = v.speed / job.batch_size
            kind = "exact" if (rec["model_key"], dk) in e.exact else "native_fallback"
            e.support[kind] += cards
            e.choices[gpu] += cards
            e.gpu_rounds[rec["template"]] += cards
            if v.speed < v.gpu - 1e-9:
                e.slow_rounds[rec["template"]] += cards
                e.lost_gpu_rounds[rec["template"]] += cards * (1 - v.speed / v.gpu)
            entries.append(
                dict(
                    job=job.alias,
                    gpu=gpu,
                    nodes=nodes,
                    gpu_samples_per_s=v.gpu,
                    effective_samples_per_s=v.speed,
                    evidence=kind,
                    changed=charged,
                    remaining_iterations=rec["remaining_iterations"],
                    ap=v.ap,
                    best_ap=v.best,
                    scalar=v.scalar,
                    host_cap=v.limit,
                    fraction=v.fraction,
                    pipe=v.pipe,
                    gpu_first_effective=v.baseline,
                )
            )
            previous[uid] = (dk, v.ap)
        self.previous = previous
        row = dict(
            round=e.round,
            interval_start_s=s.global_timer - e.interval,
            pending=[j.alias for j in s.pending_job_queue],
            running=entries,
        )
        e.events.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        e.round += 1
