"""Read de-identified Philly events or reconstruct them from the pinned local archive."""

import json
import tarfile
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from .generate import DATA, JOBS, encoded

SOURCE = DATA / "philly"


def read_events(seed, windows):
    path = SOURCE / f"{seed}.json"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != windows[str(seed)]["sha256"]:
        raise ValueError(f"Unexpected Philly excerpt {path}")
    return json.loads(raw)


def accepted(job):
    """Return only submission, run seconds and distinct physical GPUs for one attempt."""
    if job["status"] != "Pass" or len(job["attempts"]) != 1:
        return None
    attempt = job["attempts"][0]
    try:
        fields = job["submitted_time"], attempt["start_time"], attempt["end_time"]
        submitted, start, end = (datetime.strptime(t, "%Y-%m-%d %H:%M:%S") for t in fields)
    except (KeyError, ValueError, TypeError):
        return None
    if submitted > start or end <= start:
        return None
    details = attempt.get("detail") or []
    if not all(d.get("ip") and isinstance(d.get("gpus"), list) for d in details):
        return None
    slots = [(d["ip"], card) for d in details for card in d["gpus"]]
    if len(slots) not in (1, 2, 4) or len(set(slots)) != len(slots) or any(not g for _, g in slots):
        return None
    return submitted, int((end - start).total_seconds()), len(slots)


def archive_events(archive: Path, manifest):
    """Stream the archive without extracting files or retaining source identifiers."""
    if archive.stat().st_size != manifest["lfs_bytes"]:
        raise ValueError("Expected full Philly trace-data.tar.gz, not the LFS pointer")
    digest = sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != manifest["lfs_sha256"]:
        raise ValueError("Philly archive digest mismatch")

    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as bundle:
        for member in bundle:
            if member.name != manifest["member"]:
                continue
            if not member.isfile() or member.size != manifest["member_bytes"]:
                raise ValueError("Unexpected cluster_job_log member")
            with bundle.extractfile(member) as stream:
                payload = stream.read()
            break
        else:
            raise ValueError("Missing cluster_job_log")
    if sha256(payload).hexdigest() != manifest["member_sha256"]:
        raise ValueError("Unexpected cluster_job_log digest")
    rows = json.loads(payload)
    events = [event for row in rows if (event := accepted(row))]
    if len(rows) != 117325 or len(events) != 75984:
        raise ValueError("Unexpected Philly filtering counts")
    events.sort(key=lambda event: event[0])  # Preserve log order for equal submissions.
    windows = {}
    for i, seed in enumerate(manifest["seeds"]):
        lo = i * len(events) // 8
        hi = (i + 1) * len(events) // 8
        start = (lo + hi - JOBS) // 2
        first = events[start][0]
        window = [
            dict(id=f"w{seed}-{j:03}", arrival=int((submitted - first).total_seconds()),
                 duration=duration, gpus=cards)
            for j, (submitted, duration, cards) in enumerate(events[start:start + JOBS])
        ]
        if sha256(encoded(window)).hexdigest() != manifest["windows"][str(seed)]["sha256"]:
            raise ValueError(f"Reconstructed Philly events differ for {seed}")
        windows[seed] = window
    return windows


def load(seeds, archive=None):
    manifest = json.loads((SOURCE / "manifest.json").read_bytes())
    if archive is not None:
        return archive_events(archive, manifest)
    return {seed: read_events(seed, manifest["windows"]) for seed in seeds}
