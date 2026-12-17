"""Paper scenarios, policy names and exact aliases found in archived job clocks."""

from dataclasses import dataclass
from pathlib import Path

from . import DATA, ROOT, read_json, require
from .baselines import POLICIES

WORKLOADS = read_json(ROOT / "configs/workloads.json")
EXPERIMENTS = read_json(ROOT / "configs/experiments.json")
# G: GPU actions, Q: same-level short-first, H: host preview,
# C: active CPU allocation, A: joint AP selection.
SWITCHES = {
    "copace": ("Joint", "GQHCA"),
    "arena": ("S0", ""),
    "fixed": ("Fixed", "GQHC"),
    "no-cpu": ("GQHA", "GQHA"),
    "no-host": ("GQCA", "GQCA"),
    "no-short": ("GHCA", "GHCA"),
    "no-gpu": ("QCA", "QCA"),
    "gpu-short": ("GQ", "GQ"),
}
NAMES = {k.lower(): k for k in (*SWITCHES, *POLICIES)}
NAMES.update({v[0].lower(): k for k, v in SWITCHES.items()})


@dataclass(frozen=True)
class Case:
    suite: str
    workload: str
    policy: str
    seed: int
    folder: Path
    scene: str
    beta: float
    direct: bool = False

    @property
    def calibration(self):
        return self.suite == "calibration"

    @property
    def arm(self):
        return SWITCHES.get(self.policy, (self.policy, ""))[0]

    @property
    def bits(self):
        return SWITCHES[self.policy][1]

    @property
    def name(self):
        suffix = "-direct" if self.direct else ""
        return f"{self.suite}-{self.workload}-{self.policy}-{self.seed}{suffix}"


def cases(suite):
    matrix = EXPERIMENTS[suite]
    for workload in matrix["workloads"]:
        scene = WORKLOADS[workload]
        folder = DATA / "workloads" / matrix.get("input", scene["input"])
        for seed in sorted(p for p in folder.iterdir() if p.name.isdigit() and p.is_dir()):
            for policy in matrix["policies"]:
                yield Case(
                    suite, workload, policy, int(seed.name), seed, scene["scene"], scene["beta"]
                )


def select(suite, workload, policy, seed=None, direct=False):
    from dataclasses import replace

    name = NAMES.get(policy.lower())
    selected = next(
        (
            c
            for c in cases(suite)
            if c.workload == workload.upper()
            and c.policy == name
            and (seed is None or c.seed == seed)
        ),
        None,
    )
    require(selected is not None, "No matching experiment. Run python simulator.py --list")
    return replace(selected, direct=direct)
