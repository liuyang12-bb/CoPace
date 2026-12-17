"""Build local benchmark inputs offline from the four pinned source files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile

from .common import DATA, PHOTOS, TEXT, check, read, sha
from .inputs import encoding


def put(path, payload, expected):
    check(hashlib.sha256(payload).hexdigest() == expected, f"unexpected data for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(sha(path) == expected, f"refusing to overwrite {path}")
    else:
        with path.open("xb") as f:
            f.write(payload)


def images(archive):
    meta = read(DATA / "selection.json")
    with archive.open("rb") as src:
        check(hashlib.file_digest(src, "sha256").hexdigest() == meta["sha256"], "Imagenette archive")
    inventory = DATA / "jpeg_inventory.csv"
    check(sha(inventory) == meta["inventory_sha256"], "JPEG inventory")
    with inventory.open(encoding="utf-8-sig", newline="") as f:
        expected = {r["relative_path"]: r["sha256"] for r in csv.DictReader(f) if r["split"] == "train"}
    with tarfile.open(archive, mode="r|gz") as stream:
        for item in stream:
            if not item.isfile() or item.name not in expected:
                continue
            # Only filenames in the checksum inventory, never links or arbitrary archive paths.
            target = PHOTOS / item.name
            check(target.resolve().is_relative_to(PHOTOS.resolve()), "unexpected path")
            with stream.extractfile(item) as image:
                put(target, image.read(), expected.pop(item.name))
    check(not expected, f"missing {len(expected)} training JPEGs")
    print("Verified", meta["count"]["train"], "training images")


def text(parquet, vocab, encoder):
    import numpy as np
    import pyarrow.parquet as pq

    meta = read(DATA / "text_manifest.json")
    check(sha(parquet) == meta["source_sha256"], "WikiText parquet")
    for path, spec in zip([vocab, encoder], meta["encoding_files"], strict=True):
        key = hashlib.sha1(spec["url"].encode(), usedforsecurity=False).hexdigest()
        put(TEXT / ".tiktoken" / key, path.read_bytes(), spec["sha256"])
    tokenizer = encoding(TEXT)
    offsets = []
    utf8, tokens = bytearray(), bytearray()
    for row in pq.read_table(parquet, columns=["text"]).column("text").to_pylist():
        example = row.strip()
        if not example:
            continue
        encoded = example.encode("utf-8")
        ids = tokenizer.encode_ordinary(example) + [tokenizer.eot_token]
        offsets.append([len(utf8), len(encoded), len(tokens) // 4, len(ids)])
        utf8.extend(encoded)
        tokens.extend(np.asarray(ids, dtype="<i4").tobytes())
    # Match the archived Windows line endings even when prepared on Linux.
    index = (json.dumps(offsets, indent=2) + "\n").replace("\n", "\r\n").encode()
    for name, payload in (("text.utf8", utf8), ("tokens.i32", tokens), ("offsets.json", index)):
        put(TEXT / name, payload, meta["prepared_sha256"][name])
    print("Verified", len(offsets), "nonempty examples and", len(tokens) // 4, "tokens")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--images", type=Path, metavar="IMAGENETTE2_TGZ")
    cli.add_argument("--text", type=Path, nargs=3, metavar=("PARQUET", "VOCAB_BPE", "ENCODER_JSON"))
    args = cli.parse_args()
    if args.images is None and args.text is None:
        cli.error("choose --images or --text or both")
    if args.images:
        images(args.images)
    if args.text:
        text(*args.text)
