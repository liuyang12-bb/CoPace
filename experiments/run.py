"""Launch complete paper matrices or selected cells in isolated Python interpreters."""

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from copace import ROOT
from copace.config import EXPERIMENTS, NAMES, cases


def launch(job, folder, check):
    out = folder / job.name
    cmd = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(ROOT / "simulator.py"),
        "--suite",
        job.suite,
        "--workload",
        job.workload,
        "--policy",
        job.policy,
        "--seed",
        str(job.seed),
        "--output",
        str(out),
    ]
    if check:
        cmd.append("--verify")
    with (folder / (job.name + ".log")).open("x", encoding="utf8") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads((out / "metrics.json").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=EXPERIMENTS)
    parser.add_argument("--workload", type=str.upper, action="append")
    parser.add_argument("--policy", action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Fresh batch folder")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    matrix = list(cases(args.suite))

    def restrict(choices, field):
        if choices:
            missing = set(choices) - {getattr(j, field) for j in matrix}
            if missing:
                parser.error(f"Unknown {field} for this selection: {missing}")
            matrix[:] = [j for j in matrix if getattr(j, field) in choices]

    restrict(args.workload, "workload")
    restrict([NAMES.get(p.lower(), p) for p in (args.policy or [])], "policy")
    restrict(args.seed, "seed")
    if not matrix or args.workers < 1:
        parser.error("Need a non-empty matrix and positive worker count")
    print(f"{args.suite}: {len(matrix)} simulations")
    if args.dry_run:
        for job in matrix:
            print(job.name)
        return
    folder = (
        args.output or ROOT / "runs" / (args.suite + datetime.now().strftime("-%Y%m%d-%H%M%S-%f"))
    ).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    failures = []
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        (folder / "runs.csv").open("x", encoding="utf8", newline="") as fh,
    ):
        writer = None
        active = {pool.submit(launch, job, folder, args.verify): job for job in matrix}
        for i, future in enumerate(as_completed(active), 1):
            name = active[future].name
            try:
                metrics = future.result()
            except subprocess.CalledProcessError:
                failures.append(name)
                print(f"FAILED {name}. See {name}.log", file=sys.stderr, flush=True)
                continue
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(metrics))
                writer.writeheader()
            writer.writerow(metrics)
            fh.flush()
            print(f"{i}/{len(matrix)} {name} mean JCT {metrics['mean_jct_s']:.3f} s", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} failures. Partial results saved in {folder}")


if __name__ == "__main__":
    main()
