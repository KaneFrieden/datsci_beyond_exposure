# Beyond Exposure: What Makes Words Stick?

This repository contains our analysis of Duolingo learning traces. We examine
whether properties of English words relate to recall and to how recall changes
with time since practice. We build the analysis in small, reviewable stages and
record our checks and intermediate results along the way.

## Pipeline

We run the scripts in this order. Each script reads the outputs of the earlier
ones and writes tables or JSON reports into the data folder.

| Script                       | What it does                                                                                         |
| ---------------------------- | ---------------------------------------------------------------------------------------------------- |
| `download_dataset.py`        | downloads the Duolingo learning traces and writes a manifest                                         |
| `s00_verify_inputs_marie.py` | checks the raw file and the output locations                                                         |
| `s01_subset_kane.py`         | keeps English-learning events with a Spanish interface                                               |
| `s02_lexemes_marie.py`       | splits the lexeme descriptions into word form, lemma and tags                                        |
| `s03_inventory_zusammen.py`  | removes special cases and builds the lemma inventory (main run: `--min-lag-days 1 --min-events 200`) |
| `prepare_s04_manifests.py`   | checks the six downloaded word-feature files and creates their source manifests                     |
| `s04_features_kane.py`       | adds the 12 word features (norms, fastText, translation distance)                                    |
| `s05_fit_outcomes_marie.py`  | fits one model per lemma: retention level and time slope                                             |
| `s06_reliability.py`         | checks how much the differences between lemmas exceed estimation noise                               |
| `s07_analysis_table.py`      | joins features and outcomes into one table per lemma                                                 |
| `s08_h1.py`                  | H1: frequency and concreteness, plus the Hopman benchmark                                            |
| `s09_other_analyses.py`      | baseline vs. full models, cross-validation, H4 description                                           |
| `s10_robustness.py`          | multiple-test correction, bootstrap, threshold variants, naive half-life                             |

## Current stage

The analysis scripts s00 to s10 are complete. We are now writing and reviewing
the report notebook.

[docs/planning_notes.pdf](docs/planning_notes.pdf) shows our handwritten notes
from the start of the project. Some plans changed later, for example the logistic
second stage and the half-lives; the report lists these changes.

## Reproducing the analysis

[REPRODUCE.md](REPRODUCE.md) gives the setup, source files and commands for a
fresh analysis run and for opening the notebook. The data and machine-specific
paths are kept outside Git.

## External sources for s04

s04 needs the following files in the raw-data directory (`DATSCI_RAW_ROOT` if
set, otherwise `DATSCI_DATA_ROOT/raw`). They are not included in the repository.
s04 checks the six norm and vector files against pinned SHA-256 values.

| Source                                                            | Expected file                                                                 | Download                                                                                                                                                            |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Kuperman et al. (2012), age of acquisition and percent known      | `norms/AoA_51715_words.zip`                                                   | [Excel copy on GitHub](https://github.com/Stan-west-13/VSOA-WordFeatures/blob/d5328d73fd7a3de81eb1a216e1ad284f73298932/data/AoA_51715_words.xlsx), rebuild ZIP as described in [REPRODUCE.md](REPRODUCE.md)                                                    |
| Brysbaert et al. (2014), concreteness                             | `norms/Concreteness_ratings_Brysbaert_et_al_BRM.txt`                          | [archived CRR copy](https://web.archive.org/web/20231115122317id_/http://crr.ugent.be/papers/Concreteness_ratings_Brysbaert_et_al_BRM.txt)                          |
| Brysbaert et al. (2019), word prevalence (comparison column only) | `norms/WordprevalencesSupplementaryfilefirstsubmission.xlsx`                  | [archived CRR copy](https://web.archive.org/web/20230727214006id_/http://crr.ugent.be/papers/WordprevalencesSupplementaryfilefirstsubmission.xlsx)                  |
| Brysbaert & New (2009), SUBTLEX-US                                | `norms/SUBTLEX-US_frequency_list_with_PoS_information_final_text_version.zip` | [archived CRR copy](https://web.archive.org/web/20220701004339id_/http://crr.ugent.be/papers/SUBTLEX-US_frequency_list_with_PoS_information_final_text_version.zip) |
| Warriner et al. (2013), valence and arousal                       | `norms/Ratings_Warriner_et_al.csv`                                            | [archived CRR copy](https://web.archive.org/web/20130927021105id_/http://crr.ugent.be/papers/Ratings_Warriner_et_al.csv)                                            |
| fastText English vectors (Mikolov et al., 2018)                   | `vectors/crawl-300d-2M.vec.zip`                                               | [fastText download](https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip)                                                                  |

The translation model `Helsinki-NLP/opus-mt-en-es` is expected next to the raw-data
folder under `models/` (or at the path given with `--model-snapshot`). s04 checks its
revision (`5bc4493d463cf000c1f0b50f8d56886a392ed4ab`) and the required model files.

## Data locations

Use a separate Python 3.12 environment for this repository. The local `.venv`
is ignored by Git and can be recreated without changing the project files.

Set `DATSCI_DATA_ROOT` to a new output directory containing a
`.datsci-data-root` marker. Set `DATSCI_RAW_ROOT` when reusing an existing
raw-data directory. Choose a separate output directory for this analysis. When
`DATSCI_RAW_ROOT` is set, s00 checks that the two locations do not overlap.
See `env.example.sh` for the
variables. A machine-specific `env.sh` is ignored by Git.

For a fresh run, use `scripts/download_dataset.py` first, then run
`.venv/bin/python scripts/s00_verify_inputs_marie.py`.
The raw directory must contain the dataset and its `dataset_manifest.json`.
The script verifies the raw file's size and MD5 against that local manifest
without writing to the raw-data directory.
The download script also creates that local manifest.
