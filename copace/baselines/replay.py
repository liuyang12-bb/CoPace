"""Run comparison policies on the same input jobs, slots and training clocks.

Each adapter decides GPU grants only at arrivals and releases. The common
service model evaluates the committed placement every 300 seconds, including
reconfiguration charges and the CPU share of each active data loader.
"""

import csv
import gzip
import json
from collections import Counter, defaultdict
from types import SimpleNamespace as NS

from copace import gpu_rates, read_json, require, topology
from copace.models.host import HostModel, advance
from copace.models.service import Service
from copace.scheduler.targets import WIDTHS, device

from . import POLICIES, afs, gavel, sia, srtf
from .placement import grants, place

PERIOD = 300


def inputs(case, nodes, rates):
    """Read pre-scheduling inputs only. Job aliases follow trace order."""
    folder = case.folder
    labels = read_json(folder / "labels.json")
    priorities = read_json(folder / "priorities.json")
    window = read_json(folder / "window.json")
    capacities = dict(nodes.values())
    jobs = {}
    with (folder / "simulate_trace_philly.csv").open(encoding="utf-8-sig", newline="") as stream:
        for idx, row in enumerate(csv.DictReader(stream, strict=True), 1):
            name = f"job_{idx:0{len(str(window['jobs']))}d}"
            n, gpu, batch = int(row["num_gpu"]), row["gpu_type"], int(row["batch_size"])
            model = row["model_name"].replace("__", "_") + "_" + str(batch)
            layout = device(gpu, n, capacities[gpu])
            speed, exact = rates[model][layout]
            seconds = round(batch / speed, 3)
            work = int(row["num_iteration"]) // 5
            require(exact and work > 0 and speed == batch / seconds, "Missing requested layout")
            arrival = max(0, (int(row["submission_time"]) - 301) // PERIOD)
            jobs[name] = dict(
                job=name,
                arrive_round=arrival,
                batch=batch,
                model_key=model,
                input_iter=work,
                family=row["model_name"].split("__")[0],
                requested_gpus=n,
                k_samples_per_s=speed,
                reference_seconds=seconds * work,
                reference_device_key=layout,
                reference_source="requested_official_exact",
                template=labels[row["job_id"]],
                remaining_iterations=float(work),
                changes=0,
                debt_s=0,
                queue_s=0,
            )
    require(
        len(jobs) == len(labels) == window["jobs"] and jobs.keys() == priorities.keys(),
        "Inconsistent job coverage",
    )
    return jobs, window["rounds"]


class Allocator:
    """Offer a compact rate table, then pack each policy's GPU grants."""

    def __init__(self, policy, nodes, rates, jobs, service):
        self.nodes = nodes
        self.active = policy == "AFS-Host"
        self.allocate = {
            "AFS-Host": afs.allocate,
            "AFS-L": afs.allocate,
            "Gavel-TP": gavel.allocate,
            "Sia-MIP": sia.allocate,
        }[policy]
        pools = dict(nodes.values())
        self.offers = {}
        for job in jobs.values():
            model, tag = job["model_key"], job["template"]
            label = (model, tag) if self.active else model
            if label in self.offers:
                continue
            options = self.offers[label] = {}
            for gpu, cap in pools.items():
                for n in WIDTHS:
                    layout = device(gpu, n, cap)
                    if layout in rates[model]:
                        w = min(n, cap)
                        options[gpu, n] = (
                            service.nominal(model, tag, gpu, n // w, w)
                            if self.active
                            else rates[model][layout][0]
                        )

    def schedule(self, ready, previous, table, capacities):
        if not ready:
            return {n: [""] * width for n, (_, width) in self.nodes.items()}
        if self.active:
            ready = [dict(j, model_key=(j["model_key"], j["template"])) for j in ready]
        allocation = self.allocate(ready, self.offers, capacities, previous)
        require(
            all(
                allocation[j["job"]] in self.offers[j["model_key"]]
                for j in ready
                if j["job"] in allocation
            ),
            "Invalid GPU offer",
        )
        return place(allocation, self.nodes, table)


def engine_for(jobs, nodes, rates):
    """Construct the shared service interface without invoking Arena's scheduler."""

    def seconds(model, batch, gpu, locality):
        h = len(locality)
        return batch / rates[model][f"{h}_{gpu}_{h}_n_{locality[0]}_d"][0]

    return NS(
        records=jobs,
        host=HostModel(),
        interval=PERIOD,
        round=0,
        scheduler=NS(running_job_queue=[], pending_job_queue=[]),
        capacity={n: (w, n) for n, (_, w) in nodes.items()},
        gpu_time=seconds,
        exact={(m, k) for m in rates for k, (_, direct) in rates[m].items() if direct},
        tune=lambda n: min(40, 10 * n),
        support=Counter(),
        choices=Counter(),
        gpu_rounds=Counter(),
        slow_rounds=Counter(),
        lost_gpu_rounds=Counter(),
    )


def simulate(case, out):
    """Replay one workload window into an empty output directory and return job records."""
    policy = case.policy
    require(policy in POLICIES, f"Unknown comparison policy {policy}")
    nodes, rates = topology(), gpu_rates(case.direct)
    jobs, rounds = inputs(case, nodes, rates)
    capacities = Counter()
    for gpu, width in nodes.values():
        capacities[gpu] += width
    engine = engine_for(jobs, nodes, rates)
    scheduler = engine.scheduler
    if policy == "SRTF-Tune":
        service = srtf.Tuned(engine, rates, case, "")
        planner = srtf.Planner(nodes, rates, jobs, service)
    else:
        service = Service(engine, rates, case, "GQHCA" if policy == "AFS-Host" else "")
        planner = Allocator(policy, nodes, rates, jobs, service)
    arrivals = defaultdict(list)
    for job in jobs.values():
        arrivals[job["arrive_round"]].append(job["job"])
    prior = {n: [""] * width for n, (_, width) in nodes.items()}
    previous, live, ended = {}, {}, set()
    with (
        gzip.open(out / "rounds.jsonl.gz", "wt", compresslevel=1, encoding="utf8") as engine.events,
        gzip.open(out / "slots.jsonl.gz", "wt", compresslevel=1, encoding="utf8") as slots,
    ):
        for tick in range(250000):
            now = (tick + 1) * PERIOD
            scheduler.global_timer = now + PERIOD
            for name in ended:
                del live[name]
                previous.pop(name, None)
            for name in arrivals[tick]:
                live[name] = jobs[name]
            engine.reschedules = set()
            if arrivals[tick] or ended:
                table = planner.schedule(list(live.values()), previous, prior, capacities)
                # Losing a slot alone is free. Acquiring any new physical slot
                # incurs one restart charge at the new width for this job.
                changed = {
                    j
                    for n, row in table.items()
                    for i, j in enumerate(row)
                    if j and prior[n][i] != j
                }
                event = dict(round=tick, before=prior, after=table, changed=sorted(changed))
                print(json.dumps(event, separators=(",", ":")), file=slots)
                previous, scheduler.running_job_queue = grants(nodes, table)
                require(
                    previous.keys() <= live.keys() and (previous or not live),
                    "Unserved/unknown job",
                )
                for obj in scheduler.running_job_queue:
                    obj.model_name = jobs[obj.uuid]["model_key"]
                    obj.batch_size = jobs[obj.uuid]["batch"]
                scheduler.pending_job_queue = [NS(alias=k) for k in live if k not in previous]
                engine.reschedules, prior = changed, table
            service.snapshot(False)
            ended = set()
            for name, job in live.items():
                if name not in previous:
                    job["queue_s"] += PERIOD
                    continue
                job["remaining_iterations"], job["debt_s"] = advance(
                    job["remaining_iterations"], job["rate_iterations_per_s"], PERIOD, job["debt_s"]
                )
                if not job["remaining_iterations"]:
                    ended.add(name)
                    job.update(
                        completion_time_s=now + PERIOD, jct_s=now - job["arrive_round"] * PERIOD
                    )
            if not live and tick >= rounds - 1:
                break
        else:
            raise RuntimeError("Incomplete drain")
    require(
        all(
            j.get("completion_time_s") and not j["remaining_iterations"] and not j["debt_s"]
            for j in jobs.values()
        ),
        "Incomplete ledger",
    )
    if policy == "SRTF-Tune":
        require(service.stats["tune_job_rounds"] > 0, "Missing TUNE allocations")
        srtf.profile.cache_clear()
    return list(jobs.values())
