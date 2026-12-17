"""Bounded paired changes in the original Arena upgrade pass."""

from functools import wraps

from .scoring import difference, layout


def allowed(kind, idle, width, used, limit=10):
    return (
        kind in ("grow", "htc")
        and 0 <= idle < width
        and width in (1, 2, 4, 8)
        and 0 <= used <= limit - 2
    )


def keep(offers, key, delta, who):
    if key not in offers or delta > offers[key][0]:
        offers[key] = (delta, who)


class Matching:
    """Use a linear shortlist; commit a pair atomically within the shared migration budget."""

    def __init__(self, policy):
        self.p = policy
        self.s = policy.s
        self.moves = []

    def reset(self):
        self.steps = 0
        self.busy = set()
        self.invalidate()

    def invalidate(self):
        self.candidate = None
        self.proposal = None
        self.ready = False

    def install(self):
        import scheduler as arena

        p, s = self.p, self.s
        if s.disable_scaling or arena.MAX_UPGRADE_STEP_NUM != 10:
            raise ValueError("Unexpected Arena scaling settings")
        upgrade, search, apply = (
            s._running_jobs_upgrade_trial,
            s._job_upgrade_search,
            p.ri.apply_sched,
        )

        @wraps(upgrade)
        def begin(*args, **kwargs):
            self.reset()
            return upgrade(*args, **kwargs)

        @wraps(search)
        def compare(target_job, global_mgrt_num, local_mgrt_num):
            if self.steps >= arena.MAX_UPGRADE_STEP_NUM:
                return False, None, arena.INFEASIBLE_THR, global_mgrt_num
            regular = search(target_job, global_mgrt_num, local_mgrt_num)
            if self.steps + 2 <= arena.MAX_UPGRADE_STEP_NUM:
                if not self.ready:
                    self.shortlist()
                if self.candidate and self.candidate[0].uuid == target_job.uuid:
                    pair = self.propose(global_mgrt_num, local_mgrt_num)
                    if pair and (not regular[0] or pair[2] > regular[2]):
                        return pair
            return regular

        @wraps(apply)
        def commit(crs_table):
            if p.in_upgrade:
                self.steps += 1
                if self.proposal and crs_table is self.proposal[0]:
                    move = self.proposal[1]
                    self.steps += 1
                    self.busy.update(j.uuid for j in self.candidate[:2])
                    self.moves.append(move)
                    p.stats["pair_commits"] += 1
                    p.stats["pair_" + move["kind"]] += 1
                    p.stats["pair_cards"] += move["cards"]
                if self.steps > arena.MAX_UPGRADE_STEP_NUM:
                    raise ValueError("Upgrade budget exceeded")
                self.invalidate()
            return apply(crs_table)

        s._running_jobs_upgrade_trial = begin
        s._job_upgrade_search = compare
        p.ri.apply_sched = commit

    def shortlist(self):
        p, s = self.p, self.s
        active = ("swap", "htc", "grow")
        table = p.ri.get_crs_table()
        table.refresh()
        supply, flips = {}, {}
        buyers = []
        for j in s.running_job_queue:
            if j.uuid in self.busy:
                continue
            q = j.resource_quota
            g, n = q.gpu_type, q.gpu_num
            now = p.utility(j.uuid, g, n, q.locality)
            if now is None:
                continue
            if n > 1 and "htc" in active:
                loc = q.locality[: len(q.locality) // 2] if len(q.locality) > 1 else [n // 2]
                after = p.utility(j.uuid, g, n // 2, loc)
                if after is not None and s._is_alloc_feasible(j, g, loc):
                    keep(supply, (g, n // 2), after - now, j)
            if n > 8:
                continue
            for dest in s.supported_gpu_types:
                # The upstream registry also lists devices absent from this topology.
                if dest not in table.by_type:
                    continue
                same = dest == g
                if (same and "grow" not in active) or (not same and s.disable_htc):
                    continue
                width = 2 * n if same else n
                loc = s._get_best_locality(width, dest)
                val = p.utility(j.uuid, dest, width, loc)
                if val is None:
                    continue
                delta = val - now
                if not same and "swap" in active:
                    keep(flips, (g, dest, n), delta, j)
                if delta > 1e-12 and allowed(
                    "grow" if same else "htc", table.totals[dest], n, self.steps
                ):
                    buyers.append((j, g, n, dest, delta))
        best = 1e-12
        for j, g, n, dest, delta in buyers:
            for kind in active:
                if (kind == "grow") != (g == dest):
                    continue
                offer = flips.get((dest, g, n)) if kind == "swap" else supply.get((dest, n))
                if not offer:
                    continue
                change, donor = offer
                candidate = (delta + change) / n
                if candidate > best:
                    best = candidate
                    self.candidate = (j, donor, kind, dest, n, table.totals[dest], table)
        self.ready = True

    def place(self, job, gpu, width, table, global_budget, local_budget):
        import scheduler as arena

        loc = self.s._get_best_locality(width, gpu)
        if not self.s._is_alloc_feasible(job, gpu, loc):
            return None
        item = arena.deepcopy_pickle(job)
        item.resource_quota = arena.ResourceQuota(job.uuid, width, gpu, loc)
        ok, _, _, _, remain, slots = self.s._migration_search(
            item, table, global_budget, local_budget, is_clear_target_job_placement=True
        )
        return (slots, remain) if ok else None

    def propose(self, global_budget, local_budget):
        p, s = self.p, self.s
        job, donor, kind, dest, n, idle, base = self.candidate
        p.stats["pair_trials"] += 1
        trial = base.fork()
        source = job.resource_quota.gpu_type
        g, w, loc, nodes = s._get_job_rt_stat(donor.uuid, trial)
        if g != dest or w != (n if kind == "swap" else 2 * n):
            raise ValueError("Invalid seller")
        middle = global_budget
        if kind == "swap":
            # The two jobs trade types. Both placements are charged against
            # the same remaining phase budget. Do not commit either half alone.
            if not s._clear_placement(job.uuid, trial):
                raise ValueError("Missing buyer")
            first = self.place(donor, source, n, trial, global_budget, local_budget)
            if first is None:
                return
            trial, middle = first
        else:
            s._update_crs_table_after_job_shrink(trial, list(nodes), loc, donor.uuid, n)
        width = 2 * n if kind == "grow" else n
        second = self.place(job, dest, width, trial, middle, local_budget)
        if second is None:
            return
        slots, remain = second
        for item, gpu, count in (
            (donor, source if kind == "swap" else dest, n),
            (job, dest, width),
        ):
            actual, k, locality, where = s._get_job_rt_stat(item.uuid, slots, overwrite_job=item)
            if (
                not where
                or (actual, k) != (gpu, count)
                or not s._is_alloc_feasible(item, gpu, locality)
            ):
                return
        result = difference(layout(p, base), layout(p, slots))
        if not result or result[0] <= 1e-12:
            p.stats["pair_preview_rejected"] += 1
            return
        gain, saved, individual = result
        if saved <= 1e-9:
            p.stats["pair_time_rejected"] += 1
            return
        move = dict(
            round=p.e.round,
            kind=kind,
            donor=donor.alias,
            receiver=job.alias,
            gpu=dest,
            source_gpu=source,
            cards=n,
            idle=idle,
            gain=gain,
            saved_s=saved,
            donor_saved_s=individual[donor.uuid],
            receiver_saved_s=individual[job.uuid],
            budget_before=global_budget,
            budget_mid=middle,
            budget_after=remain,
            local_budget=local_budget,
            step=self.steps + 2,
        )
        self.proposal = (slots, move)
        return True, slots, gain / n, remain
