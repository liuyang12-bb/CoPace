"""One command, one workload window, one scheduling policy."""

import argparse
import csv
import json
import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from time import perf_counter

from copace import ROOT
from copace.config import EXPERIMENTS, POLICIES, WORKLOADS, select
from copace.metrics import summarize, verify


def environment():
    return dict(
        os.environ,
        PYTHONHASHSEED="0",
        PYTHONNOUSERSITE="1",
        PYTHONPATH="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )


def run(case, out, check):
    if case.policy in POLICIES:
        from copace.baselines.replay import simulate
    else:
        from copace.engine.arena import simulate
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    with (
        (out / "simulation.log").open("x", encoding="utf8") as stream,
        redirect_stdout(stream),
        redirect_stderr(stream),
    ):
        jobs = simulate(case, out)
    summary = dict(
        suite=case.suite,
        workload=case.workload,
        seed=case.seed,
        policy=case.policy,
        loader_budget=case.beta,
        direct_only=case.direct,
        wall_s=round(perf_counter() - start, 3),
        **summarize(jobs),
    )
    with (out / "jobs.csv").open("x", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(jobs[0]))
        writer.writeheader()
        writer.writerows(jobs)
    if check:
        summary["verified_jobs"] = verify(case, jobs)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary), flush=True)
    print(f"Output: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="Show all suites, policies and workloads"
    )
    parser.add_argument("--suite", choices=EXPERIMENTS, default="main")
    parser.add_argument("--workload", default="W1")
    parser.add_argument("--policy", default="copace")
    parser.add_argument("--seed", type=int, help="Defaults to the first available window")
    parser.add_argument("--input", type=Path, help="Custom window directory, e.g. examples/tiny")
    parser.add_argument(
        "--output", type=Path, help="A new directory; defaults to runs/<name>-<time>"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Compare every job after simulation")
    mode.add_argument(
        "--direct", action="store_true", help="Extra experiment: require direct layout entries"
    )
    args = parser.parse_args()
    if args.list:
        for k, v in WORKLOADS.items():
            print(k, v["description"])
        for k, v in EXPERIMENTS.items():
            print(k, ", ".join(v["workloads"]), "|", ", ".join(v["policies"]))
        return
    if not __debug__:
        parser.error("Arena requires assertions. Remove -O and PYTHONOPTIMIZE.")
    try:
        if args.input:
            if (
                args.verify
                or args.seed is not None
                or args.suite != "main"
                or args.workload != "W1"
            ):
                parser.error("--input replaces the paper selection and has no archived results")
            from copace.input import custom

            case = custom(args.input, args.policy, args.direct)
        else:
            case = select(args.suite, args.workload, args.policy, args.seed, args.direct)
    except ValueError as exc:
        parser.error(str(exc))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = (args.output or ROOT / "runs" / f"{case.name}-{stamp}").resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}")
    run(case, out, args.verify)


if __name__ == "__main__":
    # Fresh interpreter: hash iteration order and BLAS worker counts matter for tie-breaking.
    env = environment()
    if any(os.environ.get(k) != v for k, v in env.items()):
        sys.exit(
            subprocess.call([sys.executable, "-B", "-X", "utf8", __file__, *sys.argv[1:]], env=env)
        )
    main()
