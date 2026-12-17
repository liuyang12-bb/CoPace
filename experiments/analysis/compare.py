"""Summarize a new batch without consulting archived experimental results."""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from copace import read_json, require
from copace.metrics import summarize

from .verify import bootstrap, gain, interval


def collect(folder):
    cells = defaultdict(dict)
    inputs = {}
    for path in sorted(folder.glob("*/metrics.json")):
        m = read_json(path)
        suite, w, policy, seed = (m[k] for k in ("suite", "workload", "policy", "seed"))
        require(not m["direct_only"] and suite != "custom", "Expected a paper-matrix batch")
        with (path.parent / "jobs.csv").open(encoding="utf8", newline="") as fh:
            jobs = []
            for j in csv.DictReader(fh):
                alias = j["job"]
                features = tuple(
                    j[k]
                    for k in (
                        "arrive_round",
                        "template",
                        "model_key",
                        "input_iter",
                        "requested_gpus",
                        "reference_device_key",
                    )
                )
                key = suite, w, seed, alias
                require(inputs.setdefault(key, features) == features, "Different job inputs")
                jobs.append(
                    dict(
                        job=alias,
                        jct_s=int(j["jct_s"]),
                        queue_s=int(j["queue_s"]),
                        model=j["model_key"],
                        initial=int(j["start_time_s"]) - 300 * (1 + int(j["arrive_round"])),
                    )
                )
        require(
            len(jobs) == 320 and all(m[k] == v for k, v in summarize(jobs).items()),
            "Incomplete run",
        )
        window = cells[suite, w, policy]
        require(seed not in window, "Repeated window")
        window[seed] = jobs
    return cells


def summarize_batch(folder):
    cells = collect(folder)
    rng = random.Random(3301)
    draws = [range(8)] + [rng.choices(range(8), k=8) for _ in range(5000)]

    def series(windows):
        blocks = [windows[k] for k in sorted(windows)]
        if len(blocks) != 8:
            stats = summarize(
                [dict(j, job=(i, j["job"])) for i, block in enumerate(blocks) for j in block]
            )
            return {k[:-2]: [v] for k, v in stats.items() if k.endswith("_s")}
        return bootstrap(
            [[(j["jct_s"], j["queue_s"], j["initial"]) for j in b] for b in blocks], draws
        )

    stats = {k: series(v) for k, v in cells.items()}
    for k, windows in cells.items():
        suite, w, control = k
        if control == "copace":
            continue
        reference = suite, w, "copace"
        require(
            reference in cells and windows.keys() == cells[reference].keys(), "Unmatched windows"
        )
        for seed, block in windows.items():
            require(
                {j["job"] for j in block} == {j["job"] for j in cells[reference][seed]},
                "Different job sets",
            )
        result = dict(
            suite=suite,
            workload=w,
            control=control,
            windows=len(windows),
            jobs_per_arm=len(windows) * 320,
        )
        for metric in ("mean_jct", "p95_jct", "mean_queue"):
            a, b = stats[reference][metric], stats[k][metric]
            gains = [gain(x, y) for x, y in zip(a, b, strict=True)]
            lo, hi = interval(gains[1:]) if len(windows) == 8 else (None, None)
            result.update(
                {
                    metric + "_copace_s": a[0],
                    metric + "_control_s": b[0],
                    metric + "_drop_pct": gains[0],
                    metric + "_lo": lo,
                    metric + "_hi": hi,
                }
            )
        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    rows = list(summarize_batch(args.folder))
    require(rows, "Need CoPace and at least one control on matching windows")
    output = args.folder / "comparisons.csv"
    with output.open("x", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
