"""Configuration for the Data Science project.

This module defines the project root, data directories, and language pair.
Paths can be configured through environment variables. When an external data
root is configured, require_data_root() checks that the directory and its
marker file exist.

The finished data lives on removable media (the Extreme SSD and a USB stick).
If DATSCI_DATA_ROOT is not set, the module scans the mounted volumes for a
``datsci-data`` folder with a valid marker. When more than one copy is attached,
the copy with the newest analysis output is used, so work continues on the copy
where it was last done instead of silently reading a stale one.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Layout shared by every copy of the data: <volume>/datsci-data/...
VOLUMES_ROOT = Path("/Volumes")
DATA_BUNDLE_NAME = "datsci-data"
MAIN_RUN_NAME = "sticky_words_rebuild"
VARIANT_NAME = "sticky_words_variant_*"
DATA_ROOT_MARKER = ".datsci-data-root"

# Used to break ties between identical copies: on a tie the first name wins.
PREFERRED_VOLUME_NAMES = ("Extreme SSD", "256gb")
# Outputs written within this window count as the same version.
VERSION_TOLERANCE_SECONDS = 120


def configured_path(variable: str, default: Path | None = None) -> Path | None:
    value = os.environ.get(variable)
    if not value:
        return default
    return Path(value).expanduser().resolve()


def is_data_copy(base: Path) -> bool:
    """Whether ``base`` looks like a data bundle (main run with marker file)."""
    return (base / MAIN_RUN_NAME / DATA_ROOT_MARKER).is_file()


def _output_files(data_root: Path):
    folders = [data_root / "processed", data_root / "intermediate"]
    folders += sorted(data_root.parent.glob(VARIANT_NAME + "/processed"))
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if path.name.startswith("._") or path.name == ".DS_Store":
                continue
            if path.is_file():
                yield path


def newest_output_mtime(data_root: Path) -> float | None:
    """Newest modification time among the saved analysis outputs."""
    newest = None
    for path in _output_files(data_root):
        try:
            stamp = path.stat().st_mtime
        except OSError:
            continue
        if newest is None or stamp > newest:
            newest = stamp
    return newest


def format_timestamp(stamp: float | None) -> str:
    if stamp is None:
        return "no outputs"
    return datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M")


def _human_age(seconds: float) -> str:
    seconds = abs(seconds)
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{int(seconds // size)} {unit}"
    return f"{int(seconds)} s"


@dataclass(frozen=True)
class DataCopy:
    base: Path
    data_root: Path
    raw_root: Path

    @property
    def newest_output(self) -> float | None:
        return newest_output_mtime(self.data_root)


def discover_data_copies(
    volumes_root: Path = VOLUMES_ROOT,
    preferred_names: tuple[str, ...] = PREFERRED_VOLUME_NAMES,
) -> list[DataCopy]:
    """All valid ``datsci-data`` copies currently mounted under ``volumes_root``."""
    if not volumes_root.is_dir():
        return []
    volumes = sorted(
        (path for path in volumes_root.iterdir() if path.is_dir()),
        key=lambda path: (
            preferred_names.index(path.name)
            if path.name in preferred_names
            else len(preferred_names),
            path.name,
        ),
    )
    copies = []
    for volume in volumes:
        base = volume / DATA_BUNDLE_NAME
        if is_data_copy(base):
            copies.append(
                DataCopy(
                    base=base.resolve(),
                    data_root=(base / MAIN_RUN_NAME).resolve(),
                    raw_root=(base / "raw").resolve(),
                )
            )
    return copies


def _describe_copies(copies: list[DataCopy]) -> DataCopy:
    """Pick the newest copy and explain the choice on stderr."""
    if len(copies) == 1:
        return copies[0]

    ranked = sorted(
        copies,
        key=lambda copy: (copy.newest_output is not None, copy.newest_output or 0.0),
        reverse=True,
    )
    newest, second = ranked[0], ranked[1]
    chosen = newest
    if newest.newest_output and second.newest_output:
        difference = newest.newest_output - second.newest_output
        if abs(difference) <= VERSION_TOLERANCE_SECONDS:
            chosen = copies[0]
            reason = "same version"
        else:
            reason = f"newer by {_human_age(difference)}"
    elif newest.newest_output:
        reason = "only copy with saved outputs"
    else:
        chosen = copies[0]
        reason = "same version (no saved outputs)"

    lines = [f"[config] {len(copies)} data copies are attached:"]
    for copy in copies:
        lines.append(
            f"  {str(copy.base):<40} last output {format_timestamp(copy.newest_output)}"
        )
    lines.append(f"[config] Using {chosen.base} ({reason}).")
    lines.append(
        "[config] Set DATSCI_DATA_BASE to pin a copy; "
        "run scripts/which_data.py to compare them."
    )
    print("\n".join(lines), file=sys.stderr)
    return chosen


def _auto_copy() -> DataCopy | None:
    copies = discover_data_copies()
    if not copies:
        return None
    return _describe_copies(copies)


def _resolve_locations() -> tuple[Path, Path, bool, bool, str]:
    """Return (data root, raw root, is external, raw is shared, source)."""
    explicit_root = configured_path("DATSCI_DATA_ROOT")
    explicit_raw = configured_path("DATSCI_RAW_ROOT")
    explicit_base = configured_path("DATSCI_DATA_BASE")

    base = None
    source = "env"
    if explicit_base is not None:
        if not is_data_copy(explicit_base):
            raise RuntimeError(
                f"DATSCI_DATA_BASE has no {MAIN_RUN_NAME}/{DATA_ROOT_MARKER} marker: "
                f"{explicit_base}"
            )
        base = explicit_base
        source = "DATSCI_DATA_BASE"
    elif explicit_root is None:
        copy = _auto_copy()
        if copy is not None:
            base = copy.base
            source = "auto-detected"

    if explicit_root is not None:
        data_root = explicit_root
    elif base is not None:
        data_root = base / MAIN_RUN_NAME
    else:
        data_root = PROJECT_ROOT / "data"

    if explicit_raw is not None:
        raw_root = explicit_raw
        raw_is_shared = True
    elif base is not None and (base / "raw").is_dir():
        raw_root = base / "raw"
        raw_is_shared = True
    else:
        raw_root = data_root / "raw"
        raw_is_shared = False

    is_external = explicit_root is not None or base is not None
    return data_root, raw_root, is_external, raw_is_shared, source


DATA_ROOT, DATA_RAW, DATA_ROOT_IS_EXTERNAL, DATA_RAW_IS_SHARED, DATA_ROOT_SOURCE = (
    _resolve_locations()
)

DATA_INTERMEDIATE = DATA_ROOT / "intermediate"
DATA_PROCESSED = DATA_ROOT / "processed"

# we are globally defining the learning and UI languages for the subset selection
LEARNING_LANGUAGE = "en"
UI_LANGUAGE = "es"


def require_data_root() -> Path:
    if not DATA_ROOT_IS_EXTERNAL:
        return DATA_ROOT
    if not DATA_ROOT.is_dir():
        raise RuntimeError(f"External data root is missing: {DATA_ROOT}")
    if not (DATA_ROOT / DATA_ROOT_MARKER).is_file():
        raise RuntimeError(
            f"External data root has no {DATA_ROOT_MARKER} marker: {DATA_ROOT}"
        )
    return DATA_ROOT
