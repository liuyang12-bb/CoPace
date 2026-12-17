"""Stable archive paths and helpers shared by CPU experiments."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/cpu"
OUT = ROOT / "runs/cpu"
ARCHIVE = ROOT / "results/contention"
CLOCKS = DATA / "clock_samples.jsonl"
EXTERNAL = Path(os.environ.get("COPACE_CPU_DATA", OUT / "datasets")).expanduser().resolve()
PHOTOS = EXTERNAL / "224x224/raw/source"
TEXT = EXTERNAL / "gpt"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def save(path, data):
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def sources_used(*modules):
    """Pin the implementation and split metadata, never absolute data paths."""
    return [
        *(Path(__file__).with_name(name + ".py") for name in
          ("common", "inputs", "affinity", "protocol", *modules)),
        DATA / "selection.json",
        DATA / "jpeg_inventory.csv",
        DATA / "text_manifest.json",
    ]
