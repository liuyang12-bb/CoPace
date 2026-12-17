"""Deterministic mapping from calibrated durations or Philly events to Arena inputs."""

import csv
import io
import json
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARENA_TRACE = ROOT / "vendor/arena/traces/simulate_trace_row.csv"
FAMILIES = {
    "quad": range(53101, 53109),
    "mixed": range(53101, 53109),
    "philly": range(58001, 58009),
    "philly_scaled": range(58001, 58009),
    "independent": range(62401, 62409),
}
JOBS, CARDS, TICK_S = 320, 128, 300
ROUND_MS = CARDS * TICK_S * 1000
MODELS = (("wide_resnet__500M", 256), ("moe__690M", 256), ("bert__760M", 128))
TEMPLATES = ("low_sensitivity", "cpu_sensitive", "cpu_cache_sensitive")
WIDTHS = {"a100": 4, "v100": 16, "a40": 2, "a10": 2}
# Counts per 160 jobs, rows in MODELS order, columns 1, 2 and 4 requested cards.
QUAD = ((0, 0, 144), (0, 0, 8), (0, 0, 8))
MIXED = ((19, 58, 19), (8, 24, 8), (5, 14, 5))


def encoded(data, *, crlf=False):
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return (text.replace("\n", "\r\n") if crlf else text).encode("utf-8")


def priorities(seed):
    """Rank Arena queue aliases independently of model, duration and policy."""
    aliases = [f"job_{i:03}" for i in range(1, JOBS + 1)]
    order = sorted(aliases, key=lambda a: sha256(f"arena-mq-45/{seed}/{a}".encode()).digest())
    levels = {a: 1 + (i >= 106) + (i >= 214) for i, a in enumerate(order)}
    return {a: levels[a] for a in aliases}


class Reference:
    """Compact request layouts must have a direct rate and, for >1 GPU, complete AP data."""

    def __init__(self):
        self.rates = json.loads((DATA / "profiles/gpu.json").read_bytes())
        with (DATA / "profiles/plans.csv").open(encoding="utf-8", newline="") as stream:
            self.plans = {(r["model_key"], r["device_key"]) for r in csv.DictReader(stream)
                          if r["complete_degree_set"] == "True" and r["source"] == "arena_estimate"}

    def period(self, model, batch, gpu, count):
        width = min(count, WIDTHS[gpu])
        hosts = count // width
        key = model.replace("__", "_") + f"_{batch}"
        layout = f"{hosts}_{gpu}_{hosts}_n_{width}_d"
        rate, direct = self.rates[key].get(layout, (None, False))
        if not direct or (count > 1 and (key, layout) not in self.plans):
            return None
        return round(1000 * batch / rate)


@lru_cache(maxsize=1)
def calibration():
    """Check the sorted vector, independent of platform-specific CSV line endings."""
    if not ARENA_TRACE.is_file():
        raise FileNotFoundError("Missing Arena trace. Initialize the vendor/arena submodule.")
    with ARENA_TRACE.open(encoding="utf-8-sig", newline="") as stream:
        durations = sorted(int(r["duration"]) for r in csv.DictReader(stream)
                           if int(r["num_gpu"]) in (1, 2, 4))
    expected = "1ab15501ebbf6e93cf69956204354ee2307390060c5d4bfb28b2469dbcd6db8a"
    if len(durations) != 13037 or sha256(encoded(durations)).hexdigest() != expected:
        raise ValueError("Unexpected Arena calibration vector")
    return durations


def sample_seconds(rng, durations):
    scale = 10**9
    i, remainder = divmod(rng.randrange(scale) * (len(durations) - 1), scale)
    delta = durations[i + 1] - durations[i]
    return durations[i] + (delta * remainder + scale // 2) // scale


def repeated(elements, counts):
    return [item for item, count in zip(elements, counts, strict=True) for _ in range(count)]


def synthetic_block(matrix, stream):
    rng = Random(stream)
    specs = []
    for (model, batch), row in zip(MODELS, matrix, strict=True):
        for n, count in zip((1, 2, 4), row, strict=True):
            if n == 1:
                types = ["a100", "v100", "a40"] + (["a10"] if model == "moe__690M" else [])
            elif n == 2:
                types = ["a100", "a10", "a40"]
            else:
                types = ["a10"] if model == "wide_resnet__500M" else ["a10", "a40"]
            # Keep even zero-count cells in the original random stream.
            rng.shuffle(types)
            specs.extend((model, batch, n, types[i % len(types)]) for i in range(count))
    labels = repeated(TEMPLATES, (40, 60, 60))
    rng.shuffle(specs)
    rng.shuffle(labels)
    return zip(specs, labels, strict=True)


def synthetic(seed, matrix, reference):
    durations = calibration()
    rng = Random(430000 + seed)
    for block in (0, 1):
        for (model, batch, n, gpu), label in synthetic_block(matrix, 10 * seed + block):
            duration = sample_seconds(rng, durations)
            # A10 has no single-card reference for these two models.
            ref = "a40" if gpu == "a10" and model != "moe__690M" else gpu
            single = reference.period(model, batch, ref, 1)
            period = reference.period(model, batch, gpu, n)
            if not single or not period:
                raise ValueError(f"Missing direct reference for {model}, {gpu}, {n} GPUs")
            work = (1000 * duration + single // 2) // single
            yield model, batch, n, gpu, label, duration, work, period


def philly(seed, events, reference):
    models = repeated(MODELS, (192, 80, 48))
    labels = repeated(TEMPLATES, (128, 128, 64))
    Random(10 * seed).shuffle(models)
    Random(10 * seed + 1).shuffle(labels)
    rng = Random(10 * seed + 2)
    pools = {}
    for model, batch in MODELS:
        for n in (1, 2, 4):
            pool = [(gpu, ms) for gpu in WIDTHS
                    if (ms := reference.period(model, batch, gpu, n))]
            if not pool:
                raise ValueError(f"No direct request layout for {model} on {n} GPUs")
            rng.shuffle(pool)
            pools[model, n] = pool

    used = Counter()
    for event, (model, batch), label in zip(events, models, labels, strict=True):
        n, duration = event["gpus"], event["duration"]
        group = model, n
        pool = pools[group]
        gpu, period = pool[used[group] % len(pool)]
        used[group] += 1
        work = max(1, (1000 * duration + period // 2) // period)
        yield model, batch, n, gpu, label, duration, work, period


def ceiling(a, b):
    return (a + b - 1) // b


def generate(family, seed, reference, events=None):
    """Return exactly four input files as bytes without reading saved simulator inputs."""
    if seed not in FAMILIES[family]:
        raise ValueError(f"Seed {seed} outside {family}")
    traced = family in ("philly", "philly_scaled")
    if traced != (events is not None):
        raise ValueError("Philly events required only for trace-derived families")
    if traced:
        records = philly(seed, events, reference)
        prefix = "syn420"
    else:
        records = synthetic(seed, MIXED if family == "mixed" else QUAD, reference)
        prefix = "syn410"

    cost = 0
    jobs, labels = [], {}
    for i, (model, batch, n, gpu, label, duration, work, period) in enumerate(records):
        job_id = f"{prefix}-{seed}-{i:03}"
        if min(work, period, duration) < 1:
            raise ValueError(f"Invalid work for {job_id}")
        cost += n * period * work
        labels[job_id] = label
        jobs.append(dict(job_id=job_id, submission_time=0, num_iteration=5 * work,
                         model_name=model, deadline=duration, batch_size=batch, num_gpu=n,
                         gpu_type=gpu))
    if len(jobs) != JOBS:
        raise ValueError(f"Expected {JOBS} jobs, got {len(jobs)}")

    rounds = ceiling(cost, 3 * ROUND_MS)
    metadata = dict(seed=seed, jobs=JOBS)
    if traced:
        offsets = [e["arrival"] - events[0]["arrival"] for e in events]
        span = offsets[-1]
        scaled = family == "philly_scaled" and span > 0
        if not scaled:
            rounds = max(1, ceiling(span, TICK_S))
        num, den = (rounds * TICK_S, span) if scaled else (1, 1)
        metadata.update(rounds=rounds, clock="x3" if family == "philly_scaled" else "raw",
                        arrival_scale=num / den, source_span_s=span)
    else:
        offsets = range(JOBS)
        num, den = rounds * TICK_S, JOBS - 1
        metadata.update(rounds=rounds)
    metadata.update(realized_load=cost / (ROUND_MS * rounds))
    for job, offset in zip(jobs, offsets, strict=True):
        job["submission_time"] = TICK_S + ceiling(offset * num, den)
        job["deadline"] += job["submission_time"]

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(jobs[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(jobs)
    return {
        "simulate_trace_philly.csv": stream.getvalue().encode("utf-8"),
        "labels.json": encoded(labels),
        "priorities.json": encoded(priorities(seed), crlf=True),
        "window.json": encoded(metadata, crlf=True),
    }
