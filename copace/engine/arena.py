"""Bind the pinned Arena simulator to a single CoPace experiment in its own process."""

import gzip
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

from copace import DATA, ROOT, gpu_rates, read_json, require, topology
from copace.models.host import HostModel
from copace.models.service import Service
from copace.scheduler.policy import CoPace
from copace.scheduler.queue import Launch
from copace.scheduler.targets import device

from . import audit, cache, guard, index, search, traversal
from .ledger import Execution, make_records, quiet_round, step_without_decision

ARENA = ROOT / "vendor/arena"
REVISION = "87b09e9109158e351803a940ef089b75d581485a"
DB_SHA = "1fa77d5df09f0d4201d496fd7ced21e28ca9e93bfa0dfa246bd07a0ddf4e3e88"


def check_arena():
    """Only trust the expected upstream checkout and database before Arena unpickles it."""
    if not (ARENA / ".git").exists():
        raise FileNotFoundError("Run git submodule update --init -- vendor/arena from the project root")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ARENA), *args], text=True).strip()

    require(git("rev-parse", "HEAD") == REVISION, "Wrong Arena revision")
    require(
        not git("status", "--porcelain", "--untracked-files=normal"),
        "Arena working tree has changed",
    )
    require(
        sha256((ARENA / "database/prof_database.pkl").read_bytes()).hexdigest() == DB_SHA,
        "Unexpected profile database",
    )


@contextmanager
def upstream(folder):
    check_arena()
    import cvxpy  # noqa: F401  Load the Windows solver libraries before Arena imports.

    cwd = Path.cwd()
    sys.path.insert(0, str(ARENA))
    os.chdir(ARENA)
    try:
        from macro import macro_def

        import simulator as backend

        require(
            Path(backend.__file__).resolve() == ARENA / "simulator.py",
            "Arena module name collision",
        )
        serial = count(1)
        read, load = backend.read_json_content, backend.TraceManager.load_trace

        def spec(json_path):
            if Path(json_path) == Path("resources/sim_cluster_spec.json"):
                json_path = str(DATA / "cluster.json")
            return read(json_path=json_path)

        def trace(manager, name, *args, **kwargs):
            require(name == "simulate_trace_philly.csv", "Unexpected trace")
            with patch.object(manager, "trace_dir", str(folder)):
                return load(manager, name, *args, **kwargs)

        # Local adapters only. Never write the original spec, traces or Python files.
        with (
            patch.object(backend, "uuid", SimpleNamespace(uuid1=lambda: UUID(int=next(serial)))),
            patch.object(backend, "read_json_content", spec),
            patch.object(backend.TraceManager, "load_trace", trace),
        ):
            sim = backend.Simulator(
                policy="crius", trace_type="philly", enable_alpa=True, sched_with_opt=True
            )
            yield sim, macro_def
    finally:
        os.chdir(cwd)
        sys.path.remove(str(ARENA))


def restrict_database(scheduler, direct):
    from db_querier import INFEASIBLE_THR, SCHEDULING_INTERVAL

    db = scheduler.db_querier
    query = db.query_db

    def restricted(query_cfgs, force_opt=False):
        q = query_cfgs
        require(q.only_opt, "Unexpected non-optimal profile lookup")
        mk = f"{q.model_name}_{q.param_num}_{q.batch_size}"
        k = q.num_hosts
        dk = f"{k}_{q.gpu_type}_{k}_n_{q.num_devices_per_host}_d"
        t = db.prof_db["optimal"].get(mk, {}).get(dk)
        if direct and not (t and 0 < t <= SCHEDULING_INTERVAL):
            db._all_event_count += 1
            return False, INFEASIBLE_THR, None
        return query(q, force_opt)

    db.query_db = restricted


class Native:
    """Leave GPU decisions to Arena. Q-only ordering uses the same service reference."""

    def __init__(self, engine, nodes, rates):
        self.records = engine.records
        self.speeds = {}
        capacities = dict(nodes.values())
        host = engine.host
        for uid, r in self.records.items():
            table = rates[r["model_key"]]
            top = max(
                table[key][0] for g, w in capacities.items() if (key := device(g, 1, w)) in table
            )
            self.speeds[uid] = top * host.fraction(r["template"], host.cpu, host.ram)

    def priority(self, job):
        r = self.records[job.uuid]
        return r["remaining_iterations"] * r["batch"] / self.speeds[job.uuid]


def replay(engine, sim, trace):
    s = engine.scheduler
    for i in range(len(trace) + 10000):
        if i < len(trace):
            sim._submit_jobs(trace[i])
        elif not (s.running_job_queue or s.pending_job_queue):
            break
        elif not s.running_job_queue:
            raise RuntimeError("Pending jobs without a release event")
        if quiet_round(engine):
            step_without_decision(engine)
        else:
            s.schedule()
        engine.snapshot(False)
    require(all("jct_s" in r for r in engine.records.values()), "Incomplete trace")


def simulate(case, out):
    bits = case.bits
    gpu = "G" in bits
    nodes, rates = topology(), gpu_rates(case.direct)
    window = read_json(case.folder / "window.json")
    labels = read_json(case.folder / "labels.json")
    levels = read_json(case.folder / "priorities.json")
    swaps = []
    with (
        upstream(case.folder) as (sim, macro),
        gzip.open(out / "rounds.jsonl.gz", "xt", encoding="utf-8", compresslevel=3) as events,
        gzip.open(out / "slots.jsonl.gz", "xt", encoding="utf-8", compresslevel=2) as slots,
    ):
        trace = sim._load_trace()
        require(
            len(trace) == window["rounds"] and sum(map(len, trace)) == window["jobs"],
            "Trace mismatch",
        )
        s = sim.scheduler
        s.init_timer(trace[0][0].sub_time)
        restrict_database(s, case.direct)
        records = make_records(trace, s, macro.ITER_NUM_SCALE_FACTOR_SIM, rates, labels)
        require({r["job"] for r in records.values()} == set(levels), "Priority mismatch")

        def tune(n):
            return min(
                macro.RESCHED_OVERHEAD_WITH_PRUNE * n, macro.MAX_RESCHED_OVERHEAD_WITH_PRUNE
            ) + min(macro.CKPT_RESUME_OVERHEAD * n, macro.MAX_CKPT_RESUME_OVERHEAD)

        index.install(sim)
        traversal.install(sim)
        guard.guard(s, swaps)
        engine = Execution(sim, HostModel(), records, macro.SCHEDULING_INTERVAL, tune, events)
        engine.exact = {
            (m, k) for m, row in rates.items() for k, (_, direct) in row.items() if direct
        }
        engine.install(native=False)
        cache.install(engine)
        acceleration = search.install(engine, native=not gpu)
        engine.ap_service = Service(engine, rates, case, bits)
        policy = CoPace(engine, nodes, rates, out) if gpu else Native(engine, nodes, rates)
        queue = Launch(engine, levels, 12, "short" if "Q" in bits else "fifo", policy)
        queue.install()
        audit.observe(engine, slots)
        if gpu:
            policy.install()
        try:
            replay(engine, sim, trace)
        finally:
            stats = policy.close() if gpu else {}
        stats.update(
            service=engine.ap_service.stats,
            support=engine.support,
            acceleration=acceleration,
            skipped_swaps=swaps,
            rounds=engine.round,
            arena=REVISION,
        )
        (out / "decisions.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
        (out / "queues.json").write_text(json.dumps(queue.events), encoding="utf8")
        return list(records.values())
