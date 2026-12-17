"""CoPace: adopt feasible Arena actions using the joint CPU / AP utility."""

import gzip
import json
from collections import Counter
from functools import wraps
from math import sqrt

from copace.models.loader import key

from .exchange import Matching
from .scoring import gains, preview, progress
from .targets import Planner


class CoPace:
    """Install event, fit and upgrade decisions on a single offline simulation."""

    def __init__(self, engine, nodes, rates, out):
        self.e, self.s = engine, engine.scheduler
        self.ri = self.s.resource_interface
        self.nodes, self.rates = nodes, rates
        self.planner = Planner(
            nodes, rates, engine.host.catalog, engine.host.cpu, engine.ap_service
        )
        self.fitting = None
        self.pending_trial = False
        self.exchange = Matching(self)
        self.alloc = {}
        self.targets, self.values, self.stats = {}, {}, Counter()
        self.in_upgrade = False
        self.out = out
        self.log = gzip.open(out / "targets.jsonl.gz", "xt", encoding="utf8", compresslevel=2)
        if self.s.verbose or self.s.is_runtime or not self.s._sched_with_opt or self.s.enable_ddl:
            raise ValueError("Unexpected simulation flags")

        self.ap = engine.ap_service

    def start(self):
        """Compute GPU targets and refresh the job scores at an arrival or completion."""
        e, s = self.e, self.s
        jobs = [*s.running_job_queue, *s.pending_job_queue, *s.submit_init_job_queue]
        available = {j.uuid for j in jobs}
        if len(available) != len(jobs):
            raise ValueError("Duplicate active job")
        active = {r["job"]: r for uid, r in e.records.items() if uid in available}
        plan = self.planner.plan(active, self.alloc, e.round)
        self.targets = {j.uuid: tuple(plan[j.alias][:2]) for j in jobs if j.alias in plan}
        self.stats["events"] += 1
        self.stats["targets"] += len(plan)
        self.values = {}
        for j in jobs:
            r = active[j.alias]
            _, top = self.planner.choices(r)
            remaining = r["remaining_iterations"] * r["batch"]
            age = e.round - r["arrive_round"]
            weight = sqrt(25 / max(1.0, remaining / (300 * top))) * (1 + min(age, 100) / 100)
            f = e.host.fraction(r["template"], e.host.cpu, e.host.ram)
            self.values[j.uuid] = (top, remaining, weight, top * f)
        if available != set(self.values):
            raise ValueError("Unrecognized job")
        self.score_cache = {}
        self.prior_slots = {
            n: {g: slot["used_job_id"] for g, slot in row.items()}
            for n, row in self.ri.get_crs_table().items()
        }

    def priority(self, job):
        top, work, _, host = self.values[job.uuid]
        return work / min(top, host)

    def utility(self, uid, gpu, width, loc):
        k = uid, gpu, width, len(loc), loc[0]
        if k in self.score_cache:
            return self.score_cache[k]
        r = self.e.records[uid]
        dk = key(gpu, len(loc), loc[0])
        if dk not in self.rates[r["model_key"]]:
            return None
        speed = self.ap.nominal(
            r["model_key"], r["template"], gpu, len(loc), loc[0], self.ap.lock(uid, dk, False)
        )
        top, work, _, _ = self.values[uid]
        prior = self.alloc.get(r["job"])
        fee = 0 if prior and prior[:2] == (gpu, width) else self.e.tune(width)
        self.score_cache[k] = progress(work, top, speed, fee)
        return self.score_cache[k]

    def fit_rank(self, plan):
        table = plan.crs_table
        table.refresh()
        # Blocker recovery will discard every partially overwritten opportunistic job.
        conflicts = set()
        if self.pending_trial:
            for j in self.s.running_job_queue:
                if j.is_opportunism:
                    uid = j.uuid
                    before = sum(map(len, j.resource_alloc.node_to_gpu_table.values()))
                    if sum(table.counts[n][uid] for n in table.locations(uid)) != before:
                        conflicts.add(uid)
        self.stats["preview_candidates"] += 1
        total = preview(self, table, conflicts)
        if total is None:
            self.stats["unsupported_candidates"] += 1
            return (-1.0, plan.gain)
        return (total, plan.gain)

    def first(self, original, table, job, global_budget, local_budget):
        self.fitting = job.uuid
        self.pending_trial = job not in self.s.submit_init_job_queue
        try:
            if not self.pending_trial and job.uuid in self.targets:
                import scheduler as arena

                g, n = self.targets[job.uuid]
                # Set one initial proposal. Keep the original ingress record, queue and search budget.
                size = min(n, job.resource_quota.gpu_num)
                locality = self.s._get_best_locality(size, g)
                if (
                    (g, size) != (job.resource_quota.gpu_type, job.resource_quota.gpu_num)
                    and self.s._is_sufficient(table, g, size)
                    and self.s._is_alloc_feasible(job, g, locality)
                ):
                    previous = job.resource_quota
                    self.stats["first_proposals"] += 1
                    try:
                        # Native downgrade queries can resolve the job again by UUID.
                        job.resource_quota = arena.ResourceQuota(job.uuid, size, g, locality)
                        outcome = original(table, job, global_budget, local_budget)
                    finally:
                        job.resource_quota = previous
                    self.stats["first_accepted"] += int(outcome[0])
                    return outcome
            return original(table, job, global_budget, local_budget)
        finally:
            self.fitting = None
            self.pending_trial = False

    def install(self):
        """Intercept Arena's ranking and update hooks. Keep its feasibility and commit path."""
        s, e = self.s, self.e
        update, upgrade = s._update_and_check_end, s._running_jobs_upgrade_trial
        show, fit = s._print_modification, s._fit_one_job
        snapshot = e.snapshot

        def trigger():
            update()
            self.targets = {}
            if s.ended_job_queue or s.submit_init_job_queue:
                self.start()

        @wraps(upgrade)
        def upgrades(*args, **kwargs):
            self.in_upgrade = True
            try:
                return upgrade(*args, **kwargs)
            finally:
                self.in_upgrade = False

        def select(idx, fsb_plans, crs_table):
            if len(fsb_plans) > 1:
                best = max(range(len(fsb_plans)), key=lambda i: self.fit_rank(fsb_plans[i]))
                self.stats["fit_multiple"] += 1
                if idx != best:
                    # The scheduler subsequently consumes both table and remaining budget at idx.
                    fsb_plans[idx], fsb_plans[best] = fsb_plans[best], fsb_plans[idx]
                    self.stats["fit_changed"] += 1
            return show(idx, fsb_plans, crs_table)

        def place(crs_table, job, global_mgrt_num, local_mgrt_num):
            return self.first(fit, crs_table, job, global_mgrt_num, local_mgrt_num)

        def execute(native):
            self.alloc = {}
            for j in s.running_job_queue:
                mapping = j.resource_alloc.node_to_gpu_table
                names = tuple(sorted(e.capacity[n][1] for n in mapping))
                self.alloc[j.alias] = (
                    j.resource_quota.gpu_type,
                    sum(map(len, mapping.values())),
                    names,
                    0.0,
                    0.0,
                )
            if self.targets:
                targets = {e.records[k]["job"]: v for k, v in self.targets.items()}
                exact = sum(self.alloc.get(k, ())[:2] == v for k, v in targets.items())
                self.stats["hits"] += exact
                print(
                    json.dumps(
                        dict(round=e.round, targets=targets, hits=exact), separators=(",", ":")
                    ),
                    file=self.log,
                )
                self.targets = {}
            return snapshot(native)

        s._update_and_check_end = trigger
        s._running_jobs_upgrade_trial = upgrades
        s._print_modification = select
        s._fit_one_job = place
        e.snapshot = execute
        original = s._get_delta_thr
        initial_order = s._sort_jobs

        def short_first(jobs):
            order = initial_order(jobs)
            ranked = sorted(order, key=self.priority)
            self.stats["arrival_batches"] += 1
            self.stats["reordered_batches"] += int(
                [j.uuid for j in order] != [j.uuid for j in ranked]
            )
            return ranked

        @wraps(original)
        def delta(
            target_job,
            new_gpu_type,
            new_gpu_num,
            new_locality,
            prev_gpu_type=None,
            prev_gpu_num=None,
            prev_locality=None,
            query_with_opt=False,
        ):
            raw = original(
                target_job,
                new_gpu_type,
                new_gpu_num,
                new_locality,
                prev_gpu_type,
                prev_gpu_num,
                prev_locality,
                query_with_opt,
            )
            # Leave infeasibility sentinels and the simulator's actual performance queries intact.
            if query_with_opt or abs(raw) >= 1e9:
                return raw
            improve = self.in_upgrade and prev_gpu_type
            if improve and raw <= 0:
                return raw
            if not improve and (self.fitting is None):
                return raw
            uid = target_job.uuid
            new = self.utility(uid, new_gpu_type, new_gpu_num, new_locality)
            old = (
                self.utility(uid, prev_gpu_type, prev_gpu_num, prev_locality)
                if prev_gpu_type
                else 0.0
            )
            if new is None or old is None:
                self.stats["unrated_trials"] += 1
                return 0.0 if improve else raw
            if improve:
                self.stats["positive_gpu_trials"] += 1
                gain = gains(old, new, prev_gpu_num, True)
                self.stats["nonproductive_trials"] += int(gain == 0)
                return gain
            # Use consistent service units in the native shrink, type change and migration comparisons.
            self.stats["fit_service_calls"] += 1
            return new - old

        s._sort_jobs = short_first
        s._get_delta_thr = delta
        self.exchange.install()

    def close(self):
        self.log.close()
        return dict(events=dict(self.stats), lp=dict(self.planner.stats), moves=self.exchange.moves)
