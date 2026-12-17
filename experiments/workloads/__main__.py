"""CLI for reconstructing and byte-checking the paper's workload inputs."""

import argparse
from pathlib import Path

from .generate import DATA, FAMILIES, JOBS, ROOT, Reference, generate
from .philly import load


def save(relative, data):
    """Create outputs only below runs/workloads. Never overwrite a divergent run."""
    root = ROOT / "runs"
    path = root / "workloads" / relative
    if root.resolve() != root or not path.resolve().is_relative_to(root):
        raise ValueError(f"Unsafe output location for {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise FileExistsError(f"Different output already present at {path}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, help="Default: all workload families")
    parser.add_argument("--seed", type=int, help="Limit to one seed within the selected family")
    parser.add_argument("--philly-archive", type=Path, metavar="TRACE-DATA.TAR.GZ",
                        help="Rebuild all Philly excerpts from this local official archive")
    parser.add_argument("--check", action="store_true",
                        help="Compare with data/workloads byte for byte (default unless --write)")
    parser.add_argument("--write", action="store_true", help="Materialize inputs in runs/workloads")
    args = parser.parse_args()
    selected = [(family, seed) for family, seeds in FAMILIES.items()
                if args.family in (None, family) for seed in seeds if args.seed in (None, seed)]
    if not selected:
        parser.error("No matching paper window for that family and seed")
    traced = {seed for family, seed in selected if family.startswith("philly")}
    if args.philly_archive and not traced:
        parser.error("--philly-archive requires a Philly workload")
    events = load(traced, args.philly_archive) if traced else {}
    reference = Reference()
    files = {}
    for family, seed in selected:
        window = generate(family, seed, reference, events.get(seed))
        for name, payload in window.items():
            files[Path(family) / str(seed) / name] = payload
    print(f"Reconstructed {len(selected)} windows, {JOBS * len(selected)} job rows")
    if args.check or not args.write:
        for relative, payload in files.items():
            if (DATA / "workloads" / relative).read_bytes() != payload:
                raise ValueError(f"Byte mismatch in data/workloads/{relative.as_posix()}")
        print(f"Verified {len(files)} files byte for byte against data/workloads")
    if args.write:
        for relative, payload in files.items():
            save(relative, payload)
        print(f"Materialized {len(files)} files in runs/workloads")


if __name__ == "__main__":
    main()
