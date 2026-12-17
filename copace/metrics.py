"""Metrics and strictly post-run comparison to the archived per-job clock."""

import csv
import gzip
import math
from statistics import fmean

from . import ROOT, require


def summarize(jobs):
    require(
        len(jobs) > 0 and len({j["job"] for j in jobs}) == len(jobs), "Missing or duplicate jobs"
    )
    jct = sorted(j["jct_s"] for j in jobs)
    queued = [j["queue_s"] for j in jobs]
    require(all(0 <= j["queue_s"] <= j["jct_s"] for j in jobs), "Invalid job clocks")
    return dict(
        jobs=len(jobs),
        mean_jct_s=fmean(jct),
        p95_jct_s=jct[math.ceil(0.95 * len(jct)) - 1],
        mean_queue_s=fmean(queued),
    )


def verify(case, jobs):
    require(
        not case.direct, "Direct-only runs do not have a matching reference in the paper matrix"
    )
    with gzip.open(
        ROOT / "results" / case.suite / "jobs.csv.gz", "rt", encoding="utf-8-sig", newline=""
    ) as fh:
        expected = {
            row["job"]: row
            for row in csv.DictReader(fh)
            if row["scene"] == case.scene
            and int(row["seed"]) == case.seed
            and row["arm"] == case.arm
        }
    require(
        len(expected) == len(jobs) and {j["job"] for j in jobs} == set(expected),
        "Different job sets",
    )
    fields = (
        "input_iter",
        "requested_gpus",
        "arrive_round",
        "start_time_s",
        "completion_time_s",
        "jct_s",
        "queue_s",
        "changes",
    )
    for job in jobs:
        ref = expected[job["job"]]
        for k in (*fields, "model_key", "template"):
            want = int(ref[k]) if k in fields else ref[k]
            require(job[k] == want, f"{job['job']} {k} differs: {job[k]} vs archived {want}")
    return len(expected)
