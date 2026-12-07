"""Configuration for the Data Science project.

This module defines the project root, data directories, and language pair.
Paths can be configured through environment variables. When an external data
root is configured, require_data_root() checks that the directory and its
marker file exist.
"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def configured_path(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else default


DATA_ROOT_IS_EXTERNAL = bool(os.environ.get("DATSCI_DATA_ROOT"))
DATA_ROOT = configured_path("DATSCI_DATA_ROOT", PROJECT_ROOT / "data")
DATA_ROOT_SOURCE = "DATSCI_DATA_ROOT" if DATA_ROOT_IS_EXTERNAL else "project data folder"

DATA_RAW_IS_SHARED = bool(os.environ.get("DATSCI_RAW_ROOT"))
DATA_RAW = configured_path("DATSCI_RAW_ROOT", DATA_ROOT / "raw")

DATA_INTERMEDIATE = DATA_ROOT / "intermediate"
DATA_PROCESSED = DATA_ROOT / "processed"
DATA_ROOT_MARKER = ".datsci-data-root"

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
