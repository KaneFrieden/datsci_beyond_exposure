# Data storage

The project data is not in Git. It lives outside the repository and exists on
two interchangeable media:

| Copy | Path | Format |
| --- | --- | --- |
| Extreme SSD | `/Volumes/Extreme SSD/datsci-data` | ExFAT, ~7.3 GB (with symlinks) |
| USB stick | `/Volumes/256gb/datsci-data` | ExFAT, ~8.5 GB (symlinks dereferenced) |

Attach only one of them at a time.

## Layout

```
datsci-data/
  .datsci-data-root            marker for the main run
  raw/                         original downloads (Duolingo traces, norms, fastText, lexicon)
  models/                      HuggingFace translation model
  sticky_words_rebuild/        main run: intermediate/ and processed/
  sticky_words_variant_1d100/  threshold run, processed/ only
  sticky_words_variant_6h200/  threshold run, processed/ only
  processed/, interim/         stale September outputs; the current code does not read them
```

`s00` verifies the raw dataset against `raw/dataset_manifest.json` (size and
MD5). `s04` verifies the six norm and vector files against pinned SHA-256 values.
`sticky_words_rebuild/.datsci-data-root` is the marker that `require_data_root()`
checks, so an unmounted or half-copied volume fails loudly instead of being
written to.

## What the code uses

Resolution order in `src/config.py`:

1. `DATSCI_DATA_ROOT` / `DATSCI_RAW_ROOT` (explicit; used by `REPRODUCE.md`).
2. `DATSCI_DATA_BASE`, a folder containing `sticky_words_rebuild/`, `raw/` and
   `models/`.
3. Auto-detection: every mounted volume with a valid
   `datsci-data/sticky_words_rebuild/.datsci-data-root`.
4. `PROJECT/data` (the plain fresh-run fallback).

When more than one copy is attached, the copy with the newest file in the main
run's `processed/` or `intermediate/` (or a variant's `processed/`) wins, and the
choice is printed at startup. Timestamps within two minutes count as the same
version; then the first preferred volume (the SSD) wins. Set
`DATSCI_DATA_BASE` to override this.

Only script runs update those folders. Opening and running the report notebook
does not, so it never makes a copy look "newer".

## Checking and comparing copies

```sh
.venv/bin/python scripts/which_data.py            # what is attached, newest output each
.venv/bin/python scripts/which_data.py --diff     # files that drifted (size/mtime)
.venv/bin/python scripts/which_data.py --diff --checksum   # real content comparison
```

`--diff` exits with status 2 when the copies differ. Compare before writing to
a second copy, then push the newer results over:

```sh
rsync -rlt -L --exclude '._*' --exclude '.DS_Store' \
  '/Volumes/256gb/datsci-data/' '/Volumes/Extreme SSD/datsci-data/'
```

`-L` dereferences the HuggingFace symlinks; ExFAT cannot store symlinks, so a
plain `rsync -a` would break the model cache. The flag is harmless when copying
in the other direction.

## Verifying a new copy

A full check compares every file's SHA-256 and the byte total. After copying,
the two copies should have the same number of regular files (the symlinks appear
as regular files on the destination) and identical hashes. A quick functional
check is:

```sh
DATSCI_DATA_ROOT='/Volumes/256gb/datsci-data/sticky_words_rebuild' \
DATSCI_RAW_ROOT='/Volumes/256gb/datsci-data/raw' \
  .venv/bin/python scripts/s00_verify_inputs_marie.py
```

## Safety notes

- Do not rely on the mtime rule while a copy is still being written; wait for
  the copy to finish, then run `which_data.py --diff`.
- Keep the SSD copy as the backup until the USB copy has been verified.
- Auto-detection only scans `/Volumes`, i.e. mounted volumes. On a machine
  without either medium, the code falls back to `PROJECT/data`, which is empty
  after a fresh clone.
