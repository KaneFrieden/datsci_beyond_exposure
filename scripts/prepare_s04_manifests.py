#!/usr/bin/env python3
"""With this script we check the six external s04 files and write the manifests s04 needs.

Download the six files from the README first. We only check their SHA-256 values
against the ones pinned in s04; nothing is downloaded or changed.
Use --check to verify the files and existing manifests without writing anything.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.s04_features_kane import SOURCES, sha256_of  # noqa: E402
from src import config  # noqa: E402


# here we check every file of one folder (norms or vectors) and build its manifest entries
def expected_manifest(folder: str, entries: dict) -> dict:
    source_dir = config.DATA_RAW / folder
    records = {}
    for key, (filename, expected_hash) in entries.items():
        path = source_dir / filename
        if not path.is_file():
            raise RuntimeError(f"Missing s04 source file: {path}")
        actual_hash = sha256_of(path)
        if actual_hash != expected_hash:
            raise RuntimeError(f"SHA-256 differs from the pinned s04 value: {path}")
        records[key] = {
            "filename": filename,
            "bytes": path.stat().st_size,
            "sha256": expected_hash,
        }
        print(f"Verified {folder}/{filename}", flush=True)
    return records


# if a manifest already exists, we only check that it agrees with the files.
# our older manifests also store download links and citations, so we only compare
# the three fields s04 uses and leave the rest as it is.
def check_existing(path: Path, expected: dict) -> None:
    existing = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(existing, dict) or set(existing) != set(expected):
        raise RuntimeError(f"Unexpected source keys in {path}")
    for key, record in expected.items():
        if not isinstance(existing[key], dict) or any(
            existing[key].get(field) != value for field, value in record.items()
        ):
            raise RuntimeError(f"Source manifest disagrees with the files: {path}, {key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="verify files and existing manifests without writing")
    args = parser.parse_args()

    config.require_data_root()
    manifests = {}
    for folder, entries in SOURCES.items():
        path = config.DATA_RAW / folder / f"{folder}_manifest.json"
        expected = expected_manifest(folder, entries)
        if path.exists():
            check_existing(path, expected)
            print(f"Existing manifest matches: {path}")
        elif args.check:
            raise RuntimeError(f"Missing source manifest: {path}")
        # we don't write into a raw folder that belongs to another run
        elif config.DATA_RAW_IS_SHARED:
            raise RuntimeError("Do not create manifests in a shared DATSCI_RAW_ROOT.")
        else:
            manifests[path] = expected

    # we write each manifest into a temporary folder first, so a crash never leaves half a file
    for path, records in manifests.items():
        with tempfile.TemporaryDirectory(prefix="s04_manifest_", dir=path.parent) as temp:
            staging = Path(temp) / path.name
            staging.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
            staging.replace(path)
        print(f"Created manifest: {path}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"s04 source preparation failed: {exc}") from None
