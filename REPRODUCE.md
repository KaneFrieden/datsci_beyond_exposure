# Reproducing the analysis

Here we describe how to run the whole analysis from scratch. The scripts write their
results into a data folder outside of Git, and the notebook only reads these saved
results. So running the notebook alone does not rebuild anything. For a fresh run you
need the Duolingo traces, the six word-feature files from the README and the
English-to-Spanish translation model.

We use Python 3.12 and put the data folder next to the repository. All commands are
run from the repository root. The scripts never overwrite earlier results, so for a
new run you need a new, empty data folder.

## 1. Python and data folder

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export DATSCI_DATA_ROOT="$PWD/../datsci-beyond-exposure-data"
unset DATSCI_RAW_ROOT
mkdir -p "$DATSCI_DATA_ROOT"
touch "$DATSCI_DATA_ROOT/.datsci-data-root"
```

`DATSCI_RAW_ROOT` stays unset here, because we want to download fresh raw data. We only
set it when we reuse the raw data of another run (see step 4).

## 2. External inputs

First we download the Duolingo learning traces (version 1.0 of doi:10.7910/DVN/N8XJME).
The script also checks the file:

```sh
.venv/bin/python scripts/download_dataset.py
```

Then we make the two folders for the word-feature files:

```sh
mkdir -p "$DATSCI_DATA_ROOT/raw/norms" "$DATSCI_DATA_ROOT/raw/vectors"
```

Now download the six files from the table "External sources for s04" in the README and
keep their file names. The five norm files go into `norms`, the fastText archive goes
into `vectors`. They are too large for Git, so they are not in the repository.

s04 only runs if each folder has a small manifest file. This script checks every file
against the SHA-256 value pinned in s04 and then writes the manifests:

```sh
.venv/bin/python scripts/prepare_s04_manifests.py
```

If a file does not match, the script stops. With `--check` it only checks and does not
write anything.

Last, we download the translation model at the exact revision s04 expects. This puts it
where s04 looks for it by default:

```sh
.venv/bin/hf download Helsinki-NLP/opus-mt-en-es \
  --revision 5bc4493d463cf000c1f0b50f8d56886a392ed4ab \
  --cache-dir "$DATSCI_DATA_ROOT/models/huggingface/hub"
```

## 3. Main analysis

Once everything is in place, we run the scripts in this order:

```sh
.venv/bin/python scripts/s00_verify_inputs_marie.py
.venv/bin/python scripts/s01_subset_kane.py
.venv/bin/python scripts/s02_lexemes_marie.py
.venv/bin/python scripts/s03_inventory_zusammen.py --min-lag-days 1 --min-events 200
.venv/bin/python scripts/s04_features_kane.py
.venv/bin/python scripts/s05_fit_outcomes_marie.py
.venv/bin/python scripts/s06_reliability.py
.venv/bin/python scripts/s07_analysis_table.py
.venv/bin/python scripts/s08_h1.py
.venv/bin/python scripts/s09_other_analyses.py
```

That is enough for s08 and s09. For s10 and the notebook we also need the two threshold
runs below.

## 4. Two threshold runs and s10

To check whether our results depend on the selection thresholds, we run the analysis
twice more in separate folders: once with at least 1 day and 100 events per word, once
with at least 6 hours and 200 events per word. Both reuse the raw data and the model
from the main run.

```sh
DATSCI_MAIN_ROOT="$DATSCI_DATA_ROOT"
DATSCI_VARIANT_1D_100="$PWD/../datsci-beyond-exposure-1d100"
DATSCI_VARIANT_6H_200="$PWD/../datsci-beyond-exposure-6h200"

run_variant() (
  set -e
  export DATSCI_DATA_ROOT="$1"
  export DATSCI_RAW_ROOT="$DATSCI_MAIN_ROOT/raw"
  mkdir -p "$DATSCI_DATA_ROOT"
  touch "$DATSCI_DATA_ROOT/.datsci-data-root"
  .venv/bin/python scripts/s00_verify_inputs_marie.py
  .venv/bin/python scripts/s01_subset_kane.py
  .venv/bin/python scripts/s02_lexemes_marie.py
  .venv/bin/python scripts/s03_inventory_zusammen.py --min-lag-days "$2" --min-events "$3"
  .venv/bin/python scripts/s04_features_kane.py
  .venv/bin/python scripts/s05_fit_outcomes_marie.py
  .venv/bin/python scripts/s06_reliability.py
  .venv/bin/python scripts/s07_analysis_table.py
  .venv/bin/python scripts/s08_h1.py
  .venv/bin/python scripts/s09_other_analyses.py
)

run_variant "$DATSCI_VARIANT_1D_100" 1 100
run_variant "$DATSCI_VARIANT_6H_200" 0.25 200

.venv/bin/python scripts/s10_robustness.py \
  --variant-1d-100 "$DATSCI_VARIANT_1D_100" \
  --variant-6h-200 "$DATSCI_VARIANT_6H_200"
```

The function runs in its own subshell, so afterwards `DATSCI_DATA_ROOT` still points to
the main run. s10 writes its results there.

## 5. Notebook

Copy `env.example.sh` to `env.sh` (Git ignores it) only if you want the data
variables in your shell or need to pin one copy. The notebook and the scripts
find whichever data copy is attached on their own (external SSD or USB stick)
and print which one they used. Choose `.venv/bin/python` as the kernel, run all
cells in order and save the notebook with its outputs. Then the results are
visible on GitHub without the large input files. To run the notebook yourself,
you still need the data folders from above.

We have run every step on our own data, but we have not yet tried the whole sequence
from a fresh clone with an empty data folder.
