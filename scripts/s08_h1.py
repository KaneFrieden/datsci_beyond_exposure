#!/usr/bin/env python3
"""In s08 we are testing H1: do frequency and concreteness go along with the retention level?
We start with each predictor alone and then add controls step by step (part of speech,
then practice), so we can see how the estimates change. We are also checking translation
distance and semantic distance as a benchmark against predictors from Hopman et al.
(the "positive control" in our proposal).
Use --inspect to look at the chosen words, or --preview to fit without saving.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402


# here we define the two H1 predictors, which we test first before adding other word or exposure measures.
H1_PREDICTORS = ("fam_log_frequency", "mea_concreteness")
EXPOSURE_CONTROLS = ("exp_mean_log1p_history_seen", "n_learners", "exp_mean_session_seen")
# instead of total practice, we can also use correct and wrong practice separately.
# we are not using both at once because they are very strongly related.
PRIOR_PERFORMANCE_CONTROLS = (
    "exp_mean_log1p_history_correct", "exp_mean_log1p_history_wrong",
    "n_learners", "exp_mean_session_seen",
)
BENCHMARK_PREDICTORS = ("trn_norm_levenshtein_es", "mea_semantic_distance")
POSSIBLE_CONTROLS = tuple(dict.fromkeys(EXPOSURE_CONTROLS + PRIOR_PERFORMANCE_CONTROLS))
POS_MIN_COUNT = 10
POS_MIN_SHARE = 0.8
# these are the model stages: first without controls, then we add part of speech and practice one step at a time.
MODEL_STAGES = (
    ("frequency_alone", (H1_PREDICTORS[0],), False),
    ("concreteness_alone", (H1_PREDICTORS[1],), False),
    ("both_no_extra_controls", H1_PREDICTORS, False),
    ("plus_part_of_speech", H1_PREDICTORS, True),
    ("plus_exposure", H1_PREDICTORS + EXPOSURE_CONTROLS, True),
    ("alternative_prior_performance", H1_PREDICTORS + PRIOR_PERFORMANCE_CONTROLS, True),
)
REQUIRED_COLUMNS = (
    "lemma", "level_usable", "main_sample", "has_all_lexical_features",
    "retention_level", "retention_level_se", "session_correct_total",
    "session_seen_total", "recall_rate", "pos_dominant", "pos_dominant_share",
    *H1_PREDICTORS, *BENCHMARK_PREDICTORS, *POSSIBLE_CONTROLS,
)


# here we are checking the s07 table against its report so we do not fit models on mismatched outputs.
def read_inputs() -> tuple[pd.DataFrame, dict]:
    config.require_data_root()
    folder = config.DATA_PROCESSED
    table_path = folder / "analysis_table.parquet"
    report_path = folder / "analysis_table_report.json"
    if not table_path.is_file() or not report_path.is_file():
        raise RuntimeError("The s07 analysis table and report must exist before s08.")

    table = pd.read_parquet(table_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    missing = [name for name in REQUIRED_COLUMNS if name not in table.columns]
    if missing:
        raise ValueError(f"The s07 table is missing columns: {missing}")
    if table.empty or table["lemma"].isna().any() or table["lemma"].duplicated().any():
        raise ValueError("The s07 table needs one non-empty row per lemma.")
    if len(table) != report["eligible_lemmas"]:
        raise ValueError("The s07 table and report disagree on the lemma count.")
    if int(table["main_sample"].sum()) != report["main_sample_both_outcomes"]:
        raise ValueError("The s07 main-sample flag and report disagree.")
    if int(table["has_all_lexical_features"].sum()) != report["has_all_lexical_features"]:
        raise ValueError("The s07 lexical-coverage flag and report disagree.")
    return table, report


# H1 uses the retention level, its two predictors and the planned controls. We do not
# require all twelve lexical features here, but we keep one fixed sample for the H1 models.
def select_h1_sample(table: pd.DataFrame) -> pd.DataFrame:
    needed = H1_PREDICTORS + POSSIBLE_CONTROLS + (
        "retention_level", "retention_level_se", "session_correct_total",
        "session_seen_total", "recall_rate",
    )
    finite = pd.Series(True, index=table.index)
    for name in needed:
        finite &= np.isfinite(pd.to_numeric(table[name], errors="coerce"))
    # we are using the same words for all H1 models, so differences come from the models, not from different words
    selected = table.loc[table["level_usable"] & finite & table["pos_dominant"].notna()].copy()
    if selected.empty or (selected["retention_level_se"] <= 0).any():
        raise ValueError("H1 needs usable retention levels with positive standard errors.")
    if (selected["session_seen_total"] <= 0).any():
        raise ValueError("H1 needs a positive number of observed answer attempts.")
    return selected.sort_values("lemma").reset_index(drop=True)


# here we record how many words H1 uses and their observed accuracy, next to the larger s07 inventory.
def describe_sample(table: pd.DataFrame, sample: pd.DataFrame) -> dict:
    full_features = sample.loc[sample["has_all_lexical_features"]]
    return {
        "eligible_lemmas": len(table),
        "level_usable": int(table["level_usable"].sum()),
        "h1_lemmas": len(sample),
        "h1_full_lexical_features": len(full_features),
        "h1_main_sample_both_outcomes": int(sample["main_sample"].sum()),
        "h1_observed_accuracy": float(
            sample["session_correct_total"].sum() / sample["session_seen_total"].sum()
        ),
        "h1_predictors": list(H1_PREDICTORS),
        "exposure_controls": list(EXPOSURE_CONTROLS) + ["part of speech"],
        "alternative_controls": list(PRIOR_PERFORMANCE_CONTROLS) + ["part of speech"],
        "note": "Observed accuracy is descriptive; retention_level is a fitted log-odds value at the common reference point.",
    }


# words without a clear part of speech (under 80%) become "mixed",
# very rare parts of speech (under 10 words) become "other"
def group_part_of_speech(sample: pd.DataFrame) -> pd.Series:
    clear_pos = sample["pos_dominant"].where(sample["pos_dominant_share"] >= POS_MIN_SHARE)
    counts = clear_pos.value_counts()
    grouped = clear_pos.where(clear_pos.map(counts).fillna(0) >= POS_MIN_COUNT, "other")
    grouped = grouped.where(clear_pos.notna(), "mixed")
    return grouped.astype(str)


# here we are standardising all numbers (mean 0, sd 1) so the effects are comparable,
# e.g. "one sd more frequency" vs. "one sd more concreteness"
def prepare_design(sample: pd.DataFrame, pos_groups: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    continuous = list(dict.fromkeys(H1_PREDICTORS + POSSIBLE_CONTROLS + BENCHMARK_PREDICTORS))
    standardised = pd.DataFrame(index=sample.index)
    for name in continuous:
        values = pd.to_numeric(sample[name], errors="coerce")
        spread = values.std(ddof=0)
        if not np.isfinite(spread) or spread <= 0:
            # we leave a missing benchmark column visible, but we cannot fit a constant predictor.
            if name in BENCHMARK_PREDICTORS and values.isna().any():
                standardised[name] = np.nan
                continue
            raise ValueError(f"Cannot standardise {name} in this sample.")
        standardised[name] = (values - values.mean()) / spread
    # one part of speech is left out as the reference group, otherwise the columns would repeat information.
    dummies = pd.get_dummies(pos_groups, prefix="pos", drop_first=True, dtype=float)
    return pd.concat([standardised, dummies], axis=1), list(dummies.columns)


# with this function we fit a linear regression: retention level explained by the chosen predictors.
# in the weighted version, words with more precise estimates count more (weight = 1/SE²).
def fit_model(sample: pd.DataFrame, design: pd.DataFrame, terms: tuple[str, ...],
              label: str, sample_name: str, weighting: str) -> tuple[list[dict], dict]:
    if weighting not in {"inverse_variance", "unweighted"}:
        raise ValueError(f"Unknown weighting choice: {weighting}")
    columns = [*terms]
    if any(name not in design or not np.isfinite(design[name]).all() for name in columns):
        raise ValueError(f"Non-finite model input for {label}.")
    x = sm.add_constant(design[columns], has_constant="add")
    # the outcome is the fitted log odds at s05's reference point, not the raw answer accuracy.
    y = sample["retention_level"].to_numpy(dtype=float)
    se = sample["retention_level_se"].to_numpy(dtype=float)
    weights = 1 / se**2 if weighting == "inverse_variance" else np.ones(len(sample))
    # if two columns contain the same information, the model can't tell them apart, so we stop
    if np.linalg.matrix_rank(x.to_numpy(dtype=float)) != x.shape[1]:
        raise ValueError(f"The design matrix is not full rank for {label}.")
    # HC3 gives more careful error bars, because the errors are not the same size for every word.
    # it does not fix that the same learners answer many different words (see limitations).
    fit = sm.WLS(y, x, weights=weights).fit(cov_type="HC3")
    if not np.isfinite(fit.params).all() or not np.isfinite(fit.bse).all():
        raise ValueError(f"Non-finite model estimate for {label}.")
    intervals = fit.conf_int(alpha=0.05)
    rows = []
    # we are saving each coefficient separately so we can compare the estimates across model stages.
    for term in x.columns:
        rows.append({
            "sample": sample_name, "model": label, "weighting": weighting,
            "n_lemmas": len(sample), "term": term,
            "estimate_log_odds": float(fit.params[term]),
            "se_hc3": float(fit.bse[term]),
            "ci_low_95": float(intervals.loc[term, 0]),
            "ci_high_95": float(intervals.loc[term, 1]),
            "p_value_uncorrected": float(fit.pvalues[term]),
        })
    overview = {
        "sample": sample_name, "model": label, "weighting": weighting,
        "n_lemmas": len(sample), "n_terms_including_intercept": x.shape[1],
        "r_squared": float(fit.rsquared),
    }
    return rows, overview


# here we fit all planned stages on the same words, adding controls one step at a time.
def run_models(sample: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    pos_groups = group_part_of_speech(sample)
    design, pos_terms = prepare_design(sample, pos_groups)
    sample_name = f"h1_{len(sample)}"
    rows, models = [], []
    for label, continuous, use_pos in MODEL_STAGES:
        terms = (*continuous, *pos_terms) if use_pos else continuous
        new_rows, overview = fit_model(
            sample, design, terms, label, sample_name, "inverse_variance"
        )
        rows.extend(new_rows)
        models.append(overview)

    # same model with equal weights, to see if a few very precise words drive the result
    new_rows, overview = fit_model(
        sample, design, H1_PREDICTORS + EXPOSURE_CONTROLS + tuple(pos_terms),
        "plus_exposure", sample_name, "unweighted",
    )
    rows.extend(new_rows)
    models.append(overview)

    # benchmark: do we find the predictors that Hopman et al. found? (weighted and unweighted)
    if not np.isfinite(sample[list(BENCHMARK_PREDICTORS)].to_numpy(dtype=float)).all():
        raise ValueError("The H1 sample lacks benchmark predictors.")
    benchmark_terms = H1_PREDICTORS + EXPOSURE_CONTROLS + BENCHMARK_PREDICTORS + tuple(pos_terms)
    for weighting in ("inverse_variance", "unweighted"):
        new_rows, overview = fit_model(
            sample, design, benchmark_terms, "benchmark_plus_transfer_semantic",
            sample_name, weighting,
        )
        rows.extend(new_rows)
        models.append(overview)

    # effective n: how many words really count once we use the weights
    weights = 1 / sample["retention_level_se"].to_numpy(dtype=float)**2
    report = {
        "h1_lemmas": len(sample), "benchmark_lemmas": len(sample),
        "full_lexical_common_lemmas": int(sample["main_sample"].sum()),
        "h1_pooled_observed_accuracy": float(
            sample["session_correct_total"].sum() / sample["session_seen_total"].sum()
        ),
        "h1_weight_effective_n": float(weights.sum()**2 / np.square(weights).sum()),
        "h1_top_ten_weight_share": float(np.sort(weights)[-10:].sum() / weights.sum()),
        "pos_min_dominant_share": POS_MIN_SHARE, "pos_min_category_count": POS_MIN_COUNT,
        "h1_pos_groups": pos_groups.value_counts().to_dict(),
        "models": models,
        "notes": [
            f"All H1 and benchmark models use the same {len(sample)} lemmas; the later full twelve-feature model needs a smaller common sample.",
            "The first-stage retention estimates already adjust for time lag and earlier practice; no extra controls refers only to the second-stage regression.",
            "Continuous predictors are standardised within each sample before fitting.",
            "Inverse-variance weights use the first-stage retention-level standard errors; intervals use HC3 robust standard errors.",
            "The benchmark is also fitted with equal weights to show its sensitivity to precision weighting.",
            "Prior correct and wrong practice replace, rather than accompany, total prior practice in the alternative model.",
            "These regressions show associations between word-level estimates, not causal effects or an exact replication of Hopman et al.",
            "The intervals do not yet account for choosing several hypotheses or for uncertainty in the first-stage outcome beyond the weights.",
        ],
    }
    return pd.DataFrame(rows), report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", type=int, default=0,
                        help="show the first N H1 lemmas as well as the coverage summary")
    parser.add_argument("--preview", action="store_true",
                        help="fit and print H1 results without writing output files")
    args = parser.parse_args()
    if args.inspect < 0:
        parser.error("--inspect must not be negative")

    table, _ = read_inputs()
    sample = select_h1_sample(table)
    summary = describe_sample(table, sample)
    print(json.dumps(summary, indent=2))
    if args.inspect: # we show a few rows of the selected sample for inspection, but do not fit or save any models
        columns = ["lemma", *H1_PREDICTORS, "recall_rate", "retention_level",
                   "retention_level_se", "has_all_lexical_features", "main_sample"]
        print(sample[columns].head(args.inspect).to_string(index=False))
        print("Inspection mode: no model fitted and no output file written.")
        return
    coefficients, report = run_models(sample)
    key = coefficients.loc[coefficients["term"].isin(H1_PREDICTORS + BENCHMARK_PREDICTORS),
                           ["sample", "model", "weighting", "term", "estimate_log_odds",
                            "ci_low_95", "ci_high_95"]]
    print(key.round(4).to_string(index=False))
    print(f"Effective weighted H1 sample: {report['h1_weight_effective_n']:.1f} of {len(sample)} lemmas.")
    if args.preview:
        print("Preview mode: no output files written.")
        return
    # we finish each file in a temporary folder before moving it to the output folder
    output_dir = config.DATA_PROCESSED
    coefficient_path = output_dir / "h1_coefficients.csv"
    report_path = output_dir / "h1_report.json"
    if coefficient_path.exists() or report_path.exists():
        raise RuntimeError("An s08 output already exists; archive it before running s08 again.")
    with tempfile.TemporaryDirectory(prefix="s08_", dir=output_dir) as temp:
        staging = Path(temp)
        coefficients.to_csv(staging / coefficient_path.name, index=False)
        (staging / report_path.name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (staging / coefficient_path.name).replace(coefficient_path)
        (staging / report_path.name).replace(report_path)
    print(f"Saved {coefficient_path.name} and {report_path.name}.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"H1 analysis failed: {exc}") from None
