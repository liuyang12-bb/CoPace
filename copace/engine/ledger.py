"""Work is held in iterations, service in samples/second and scheduling time in seconds."""

from collections import Counter
from functools import lru_cache
from math import ceil

from copace import require
from copace.models.host import advance


def make_records(trace, scheduler, scale, rates, labels):
    records = {}
    for round_index, chunk in enumerate(trace):
        for event in chunk:
            layout = scheduler._get_best_locality(event.job_gpu_num, event.job_gpu_type)
            interval = scheduler._get_iter_time(
                event.model_name, event.batch_size, event.job_gpu_type, layout, force_opt=True
            )
            model_key = f"{event.model_name.replace('__', '_')}_{event.batch_size}"
            requested_key = f"{len(layout)}_{event.job_gpu_type}_{len(layout)}_n_{layout[0]}_d"
            if not (0 < interval < 1e9 and rates[model_key][requested_key][1]):
                raise ValueError("Missing reference GPU measurement")
            work = event.iter_num // scale
            if work <= 0 or event.job_id in records:
                raise ValueError("Invalid or duplicate work")
            records[event.job_id] = {
                "job": event.job_alias,
                "arrive_round": round_index,
                "batch": event.batch_size,
                "model_key": model_key,
                "input_iter": work,
                "family": event.model_name.split("__")[0],
                "requested_gpus": event.job_gpu_num,
                "k_samples_per_s": event.batch_size / interval,
                "reference_seconds": interval * work,
                "reference_device_key": requested_key,
                "reference_source": "requested_official_exact",
                "remaining_iterations": float(work),
                "debt_s": 0,
                "changes": 0,
            }
    require(set(labels) == set(records), "Incomplete host labels")
    for uid, record in records.items():
        record["template"] = labels[uid]
    return records


def quiet_round(engine):
    """Only omit CRS rebuilding and diagnostics if there cannot be a decision."""
    s = engine.scheduler
    if (
        s.submit_init_job_queue
        or s.ended_job_queue
        or s.in_profile_job_queue
        or s.enable_ddl
        or s.prepend_profile_overhead
        or s.resched_time_debt_table
    ):
        return False
    for job in s.running_job_queue:
        rec = engine.records[job.uuid]
        if not advance(
            rec["remaining_iterations"],
            rec["rate_iterations_per_s"],
            engine.interval,
            rec["debt_s"],
        )[0]:
            return False
    return True


def step_without_decision(engine):
    s = engine.scheduler
    engine.update()
    if s.ended_job_queue:
        raise RuntimeError("Missed a release event")
    s._update_timer()
    s._update_queue_time_table()
    s._update_executed_time_table()
    engine.reschedules.clear()


class Execution:
    def __init__(self, sim, host, records, interval, tune, events):
        self.scheduler = sim.scheduler
        self.host = host
        self.records = records
        self.interval = interval
        self.tune = tune
        self.events = events
        self.reschedules = set()
        self.capacity = {
            node_id: (node.capacity, node.alias)
            for node_id, node in self.scheduler.resource_interface.node_pool.items()
        }
        self.support = Counter()
        self.choices = Counter()
        self.gpu_rounds = Counter()
        self.slow_rounds = Counter()
        self.lost_gpu_rounds = Counter()
        self.round = 0

    def install(self, native):
        scheduler = self.scheduler
        original = scheduler._get_cluster_perf
        original_end = scheduler._end_job

        def record_performance(makespan, jct, queue, new_reschedules):
            self.reschedules = set(new_reschedules)
            return original(makespan, jct, queue, new_reschedules)

        def record_completion(job):
            rec = self.records[job.uuid]
            rec.update(
                completion_time_s=scheduler.global_timer,
                jct_s=scheduler.global_timer - job.sub_time,
                queue_s=scheduler.queue_time_table[job.uuid],
            )
            original_end(job)

        scheduler._get_cluster_perf = record_performance
        scheduler._end_job = record_completion
        if not native:
            scheduler._update_and_check_end = self.update

    @lru_cache(maxsize=None)
    def gpu_time(self, model, batch, gpu, locality):
        return self.scheduler._get_iter_time(model, batch, gpu, locality, force_opt=True)

    def update(self):
        scheduler = self.scheduler
        for job in list(scheduler.running_job_queue):
            rec = self.records[job.uuid]
            rec["remaining_iterations"], rec["debt_s"] = advance(
                rec["remaining_iterations"],
                rec["rate_iterations_per_s"],
                self.interval,
                rec["debt_s"],
            )
            job.remained_iter_num = ceil(rec["remaining_iterations"])
            # Arena's suspension may mutate job.iter_num. The executor's ledger has the original work.
            if not rec["remaining_iterations"]:
                if scheduler.global_timer <= job.deadline:
                    scheduler.ddl_satisfied_job_num += 1
                # The native completion path resolves the ID before removal. This also registers
                # jobs that have not yet been looked up by a placement or migration operation.
                scheduler._end_job(scheduler.get_job_by_uuid(job.uuid))

    def snapshot(self, native):
        self.ap_service.snapshot(native)
