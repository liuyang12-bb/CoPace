"""Validate the profile inputs against pinned Arena and the published extracts."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from math import isclose, prod
import os
from pathlib import Path
import sys

from copace import DATA, gpu_rates, read_json, require, topology
from copace.engine.arena import ARENA, REVISION, check_arena
from copace.models.loader import candidates, key

PROFILES = DATA / "profiles"
WIDTHS = (1, 2, 4, 8, 16)
ESTIMATE_SHA = "1ab2b4067b52f246d1afd6b9b139993e02b4bae22362244f5019429a19cd43da"
# Digest of columns from the published estimate extract, joined by model,
# device and source list index (see README). No second pickle is loaded.
EXTRACT_SHA = "259617769b969992c9767cfb7f41785dca788809033382e0b14101ea4fd980c5"
HOST_SHA = "d22bf25318fd23a2c988f05c51275f488069db606954cdeb0936de476ac6f4c9"


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def trace_models():
    models = {}
    for trace in ("philly", "venus", "pai"):
        with (ARENA / f"traces/simulate_trace_{trace}.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            for row in csv.DictReader(f):
                family, params = row["model_name"].split("__")
                batch = int(row["batch_size"])
                models[f"{family}_{params}_{batch}"] = family, params, batch
    return models


def source(optimal, mk, layout, gpu, n, cap):
    if layout in optimal.get(mk, {}):
        return "direct"
    width = min(n, cap)
    if key(gpu, n // width, width) in optimal.get(mk, {}):
        return "locality"
    return "larger_parameters"


def check_rates():
    # The guard checks the pinned commit, working tree and official database
    # SHA before any upstream module is imported or its querier constructed.
    check_arena()
    sys.path.insert(0, str(ARENA))
    try:
        import db_querier as api

        require(Path(api.__file__).resolve() == ARENA / "db_querier.py", "Incorrect Arena module")
        db = api.DatabaseQuerier()
    finally:
        sys.path.remove(str(ARENA))
    require(set(db.prof_db) == {"optimal"}, "Unexpected profile structure")
    optimal = db.prof_db["optimal"]
    stored, models = gpu_rates(), trace_models()
    require(stored.keys() == models.keys(), "GPU model coverage mismatch")
    counts = Counter()
    for mk, (family, params, batch) in models.items():
        found = set()
        for gpu, capacity in dict(topology().values()).items():
            for n in WIDTHS:
                for width in WIDTHS:
                    if width > min(capacity, n):
                        continue
                    hosts = n // width
                    query = api.QueryConfigs(
                        hosts, width, gpu, family, params, batch, only_opt=True
                    )
                    available, rate, _ = db.query_db(query, force_opt=True)
                    if not available:
                        continue
                    layout = key(gpu, hosts, width)
                    kind = source(optimal, mk, layout, gpu, n, capacity)
                    # Reproduce both rounding steps of the simulator exactly.
                    seconds = round(batch / rate, api.PREC)
                    actual, direct = stored[mk][layout]
                    require(
                        actual == batch / seconds and direct is (kind == "direct"),
                        f"Incorrect GPU value or origin at {mk}/{layout}",
                    )
                    found.add(layout)
                    counts[kind] += 1
        require(found == stored[mk].keys(), f"GPU layout coverage mismatch for {mk}")
    print(
        f"GPU: {len(models)} model/batch keys, {sum(counts.values())} rates, "
        f"{counts['direct']} direct, {counts['locality']} locality, "
        f"{counts['larger_parameters']} larger-parameter fallbacks"
    )


def check_plans():
    path = ARENA / "runtime/jaxpr/prof_log/estimate_all/prof_database_est.pkl"
    require(sha256(path.read_bytes()).hexdigest() == ESTIMATE_SHA, "Changed estimate archive")
    with (PROFILES / "plans.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, strict=True))
    require(
        digest([list(r.values())[:19] for r in rows]) == EXTRACT_SHA, "Estimate extract mismatch"
    )
    used = Counter()
    for row in rows:
        name = row["model_key"], row["device_key"]
        degrees = tuple(int(row[field]) for field in ("pp", "dp", "mp"))
        require(
            json.loads(row["parallel_degrees"]) == list(degrees)
            and prod(degrees) == int(row["num_gpus"]),
            f"Bad parallelism at {name}",
        )
        seconds = float(row["iteration_time_s"])
        components = sum(
            float(row[m])
            for m in ("comp_time_s", "intra_stage_comm_time_s", "inter_stages_comm_time_s")
        )
        rate = float(row["throughput_samples_per_s"])
        require(
            isclose(seconds, components, rel_tol=1e-12)
            and rate == int(row["batch_size"]) / seconds,
            f"Bad timing at {name}",
        )
        if row["task_model"] == row["complete_degree_set"] == "True":
            used[name] += 1
    require(
        used == Counter({k: len(v) for k, v in candidates().items()})
        and (sum(used.values()), len(used)) == (137, 35),
        "AP selection mismatch",
    )
    print(
        f"AP: {len(rows)} archived estimates, {sum(used.values())} selected plans, "
        f"{len(used)} layouts, {sum(n > 1 for n in used.values())} with a choice"
    )


def check_host():
    host = read_json(PROFILES / "host.json")
    keys = (
        "arena_commit",
        "synergy_commit",
        "host_evidence",
        "cpu_per_gpu",
        "ram_gb_per_gpu",
        "templates",
    )
    require(
        host["arena_commit"] == REVISION and digest({k: host[k] for k in keys}) == HOST_SHA,
        "Changed host templates",
    )
    print("Host: three frozen Synergy response templates match the published extract")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    for name in list(os.environ):
        if name.startswith("CRIUS_") or name in ("SCHED_POLICY", "DOWNGRADE_MAX_DEPTH"):
            del os.environ[name]
    os.environ["CRIUS_PROF_DB_PATH"] = str(ARENA / "database/prof_database.pkl")
    check_rates()
    check_plans()
    check_host()
