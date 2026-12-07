#!/usr/bin/env python3
"""Show which data copies are attached and how their saved results differ.

The analysis code uses the copy with the newest output (see src/config.py).
This helper is for humans: it prints what is mounted, the newest file on each
copy, and with --diff the files that drifted apart. That is the check to run
before deciding which copy holds the work you care about.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402


def output_files(base: Path) -> dict[str, Path]:
    """Saved analysis files, keyed by their path relative to the data bundle."""
    root = base / config.MAIN_RUN_NAME
    folders = [root / "processed", root / "intermediate"]
    folders += sorted(base.glob(config.VARIANT_NAME + "/processed"))
    files: dict[str, Path] = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if path.name.startswith("._") or path.name == ".DS_Store":
                continue
            if path.is_file():
                files[str(path.relative_to(base))] = path
    return files


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def newest_file(files: dict[str, Path]) -> tuple[str, float] | None:
    newest = None
    for name, path in files.items():
        try:
            stamp = path.stat().st_mtime
        except OSError:
            continue
        if newest is None or stamp > newest[1]:
            newest = (name, stamp)
    return newest


def summary(copy: config.DataCopy) -> str:
    files = output_files(copy.base)
    newest = newest_file(files)
    total = sum(path.stat().st_size for path in files.values() if path.exists())
    raw_state = "raw ok" if copy.raw_root.is_dir() else "raw MISSING"
    newest_text = "no saved outputs"
    if newest is not None:
        newest_text = f"{config.format_timestamp(newest[1])}  {newest[0]}"
    return (
        f"{str(copy.base)}\n"
        f"    newest output: {newest_text}\n"
        f"    saved outputs: {len(files)} files, {total / 1e6:.0f} MB, {raw_state}"
    )


def compare(
    left: config.DataCopy, right: config.DataCopy, checksum: bool, max_lines: int
) -> bool:
    """Print files that differ; return True when the copies differ."""
    a = output_files(left.base)
    b = output_files(right.base)
    only_left = sorted(a.keys() - b.keys())
    only_right = sorted(b.keys() - a.keys())
    changed = []
    for name in sorted(a.keys() & b.keys()):
        try:
            stat_a, stat_b = a[name].stat(), b[name].stat()
        except OSError:
            continue
        if stat_a.st_size != stat_b.st_size:
            changed.append((name, "size differs"))
        elif checksum:
            if sha256(a[name]) != sha256(b[name]):
                changed.append((name, "content differs"))
        elif abs(stat_a.st_mtime - stat_b.st_mtime) > 2:
            changed.append((name, "mtime differs"))

    differs = bool(only_left or only_right or changed)
    header = f"{left.base}  vs  {right.base}"
    if not differs:
        print(f"== {header}\n   no differences in the saved outputs")
        return False

    print(f"== {header}")

    def show(title: str, names: list) -> None:
        if not names:
            return
        print(f"   {title} ({len(names)}):")
        for entry in names[:max_lines]:
            if isinstance(entry, tuple):
                print(f"     {entry[0]}  [{entry[1]}]")
            else:
                print(f"     {entry}")
        if len(names) > max_lines:
            print(f"     ... and {len(names) - max_lines} more")

    show(f"only in {left.base.parent.name}", only_left)
    show(f"only in {right.base.parent.name}", only_right)
    show("changed in both", changed)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diff",
        action="store_true",
        help="compare the saved outputs of the copies and list what differs",
    )
    parser.add_argument(
        "--checksum",
        action="store_true",
        help="with --diff, compare file contents instead of size and mtime",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=20,
        help="maximum number of files to print per section (default: 20)",
    )
    args = parser.parse_args()

    copies = config.discover_data_copies()
    if not copies:
        print(f"No data copy found under {config.VOLUMES_ROOT}/*/{config.DATA_BUNDLE_NAME}.")
        print("Attach the Extreme SSD or the USB stick, or set DATSCI_DATA_BASE.")
        raise SystemExit(1)

    print(f"{len(copies)} data cop{'y' if len(copies) == 1 else 'ies'} attached:\n")
    for copy in copies:
        print(summary(copy))
        print()
    print(f"The analysis code would use: {config.DATA_ROOT}")
    print(f"  ({config.DATA_ROOT_SOURCE})")

    if args.diff and len(copies) > 1:
        print()
        differs = False
        for other in copies[1:]:
            differs = compare(copies[0], other, args.checksum, args.max_lines) or differs
        if differs:
            print(
                "\nThe copies are not in sync. Compare before writing, then copy the "
                "newer results over:\n"
                "  rsync -rlt -L --exclude '._*' --exclude '.DS_Store' "
                "'<newer>/datsci-data/' '<older>/datsci-data/'"
            )
            raise SystemExit(2)


if __name__ == "__main__":
    main()
