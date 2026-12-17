"""CoPace. Common inputs for the scheduler and the comparison policies."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def read_json(path):
    return json.loads(Path(path).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def topology():
    """Preserve Arena's node enumeration and GPU capacity by type."""
    (counts,) = read_json(DATA / "cluster.json")
    widths = {"a100": 4, "v100": 16, "a40": 2, "a10": 2}
    return {
        f"node_{number:02}": (gpu, widths[gpu])
        for number, gpu in enumerate(
            [gpu for gpu, config in counts.items() for _ in range(config["node_num"])], 1
        )
    }


def gpu_rates(direct=False):
    """Return the frozen layout rates. Each value is [samples/s, direct_lookup]."""
    table = read_json(DATA / "profiles/gpu.json")
    if direct:
        return {
            model: {dk: val for dk, val in row.items() if val[1] is True}
            for model, row in table.items()
        }
    return table
