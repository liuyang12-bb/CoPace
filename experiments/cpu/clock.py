"""Estimate input service rates from the fixed DP measurements."""
from collections import defaultdict
import json
from statistics import median

from .common import CLOCKS, DATA, check, read, sha


def calibrate(record):
    """Per-core physical production rate, including concurrent ranks sharing one logical CPU."""
    by_cpu=defaultdict(list)
    for rank in record["rank_data"]:
        by_cpu[rank["affinity"][0]].append(rank)
    n=record["n"]
    check(record["case"][-1]=="dp" and sum(x["reads"] for v in by_cpu.values() for x in v)==n,"dp only")
    return tuple(1e9*sum(x["reads"] for x in pool)/(max(x["end"] for x in pool)-record["start"])
                 for _,pool in sorted(by_cpu.items()))


def calibration(path=CLOCKS):
    """One shared core, two distinct cores. No additional speed beyond observed concurrency."""
    if path == CLOCKS:
        check(sha(path) == read(DATA / "selection.json")["clock_sha256"], "calibration log changed")
    samples = defaultdict(list)
    for line in path.read_bytes().splitlines():
        t = json.loads(line)
        _, pipe, shape, cores, peers, route = t["case"]
        if peers or route != "dp":
            continue
        if shape == "pair":
            samples[pipe, cores].append(t["rate"])
        if shape == "text":
            samples[pipe, 1].append(min(calibrate(t)))
    if len(samples) != 6 or any(len(v) != 3 for v in samples.values()):
        raise ValueError("Incomplete DP calibration")
    return {p: (median(samples[p, 1]), median(samples[p, 2]) if (p, 2) in samples else None)
            for p in ("standard", "augmix", "online", "tokens")}




if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=CLOCKS)
    print(json.dumps(calibration(parser.parse_args().trials), indent=2))
