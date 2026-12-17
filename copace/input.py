"""Validate an external window against the same trace contract as the paper inputs."""

import csv
from pathlib import Path

from . import DATA, read_json, require
from .config import NAMES, Case


def custom(folder: Path, policy: str, direct: bool):
    folder = folder.resolve()
    window = read_json(folder / "window.json")
    labels = read_json(folder / "labels.json")
    levels = read_json(folder / "priorities.json")
    templates = read_json(DATA / "profiles/host.json")["templates"]
    with (folder / "simulate_trace_philly.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, strict=True))
    require(rows and len(rows) == window["jobs"] == len(labels), "Job count mismatch")
    require(
        list(rows[0])
        == [
            "job_id",
            "submission_time",
            "num_iteration",
            "model_name",
            "deadline",
            "batch_size",
            "num_gpu",
            "gpu_type",
        ],
        "Incorrect Arena CSV columns",
    )
    times = [int(r["submission_time"]) for r in rows]
    require(times[0] == 300 and times == sorted(times), "Start at t=300 s, in arrival order")
    require(
        window["rounds"] == 1 + max(0, (times[-1] - 301) // 300), "Incorrect arrival window length"
    )
    require(
        set(labels) == {r["job_id"] for r in rows} and set(labels.values()) <= templates.keys(),
        "Missing or unknown template",
    )
    require(
        set(levels) == {f"job_{i:0{len(str(len(rows)))}d}" for i in range(1, len(rows) + 1)}
        and all(v in (1, 2, 3) for v in levels.values()),
        "Invalid priorities",
    )
    name = NAMES.get(policy.lower())
    require(name, "Unknown policy")
    beta = float(window["beta"])
    require(0 < beta <= 1, "Expected 0 < beta <= 1")
    seed = int(window.get("seed", 0))
    return Case("custom", "custom", name, seed, folder, "custom", beta, direct)
