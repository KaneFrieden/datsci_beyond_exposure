#!/usr/bin/env python3
"""In s10 we are checking how stable the main s08 and s09 results are.

We apply Benjamini-Hochberg correction to the test families defined during the rebuild,
after preliminary results were available. We resample words with a bootstrap to get
another kind of interval and check the naive half-life from the proposal. If separate
runs with other selection thresholds exist, we compare their main results with ours.
Use --preview to calculate without saving results.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import s08_h1 as h1  # noqa: E402
from scripts import s09_other_analyses as other  # noqa: E402
from src import config  # noqa: E402


BOOTSTRAP_REPETITIONS = 1000
BOOTSTRAP_SEED = 20261129
FLOAT_TOLERANCE = 1e-9
# we only bootstrap the main models: the H1 test and the benchmark from s08,
# and the full model with all 12 features from s09
MAIN_MODELS = {
    "s08": ("plus_exposure", "benchmark_plus_transfer_semantic"),
    "s09": ("full_lexical",),
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise RuntimeError(f"Missing saved result: {path}")
    return pd.read_csv(path)


# here we compare the saved results with a fresh calculation, so we notice if a saved
# file is older than the current code or data
def check_saved(current: pd.DataFrame, saved: pd.DataFrame,
                keys: list[str], values: list[str], source: str) -> None:
    if current.duplicated(keys).any() or saved.duplicated(keys).any():
        raise ValueError(f"Duplicate coefficient identity in {source}.")
    joined = current.merge(saved, on=keys, how="outer", validate="one_to_one",
                           suffixes=("_current", "_saved"), indicator=True)
    if len(joined) != len(current) or not joined["_merge"].eq("both").all():
        raise ValueError(f"Saved {source} results differ from the current model set.")
    for name in values:
        if not np.allclose(joined[f"{name}_current"], joined[f"{name}_saved"],
                           atol=FLOAT_TOLERANCE, rtol=FLOAT_TOLERANCE):
            raise ValueError(f"Saved {source} {name} values do not match the current code and inputs.")


# here we read the saved s08 and s09 results and the samples they were based on
def read_main_inputs() -> dict:
    config.require_data_root()
    processed = config.DATA_PROCESSED
    h1_saved = read_csv(processed / "h1_coefficients.csv")
    s09_saved = read_csv(processed / "s09_coefficients.csv")
    models_saved = read_csv(processed / "s09_models.csv")
    h1_report = json.loads((processed / "h1_report.json").read_text(encoding="utf-8"))
    s09_report = json.loads((processed / "s09_report.json").read_text(encoding="utf-8"))

    # we are recalculating s08 and checking it against the saved file
    table_h1, _ = h1.read_inputs()
    sample_h1 = h1.select_h1_sample(table_h1)
    h1_current, _ = h1.run_models(sample_h1)
    check_saved(h1_current, h1_saved,
                ["sample", "model", "weighting", "term"],
                ["estimate_log_odds", "se_hc3"], "s08")

    # same for s09
    table, analysis_report, feature_report, outcomes_report, reliability_report = other.read_inputs()
    sample_s09 = other.select_common_sample(table, analysis_report, feature_report)
    features = list(feature_report["features"])
    groups = other.lexical_groups(features)
    models_current, s09_current = other.fit_comparisons(sample_s09, features, groups)
    check_saved(s09_current, s09_saved,
                ["outcome", "model", "weighting", "term"],
                ["estimate", "se_hc3"], "s09 coefficients")
    check_saved(models_current, models_saved,
                ["outcome", "model", "weighting"],
                ["bic", "cv_r_squared"], "s09 models")
    if (len(sample_h1) != h1_report["h1_lemmas"]
            or len(sample_s09) != s09_report["sample"]["common_sample_lemmas"]):
        raise ValueError("The saved reports disagree with the current lemma samples.")
    return {
        "h1": sample_h1, "s09": sample_s09, "features": features,
        "h1_coefficients": h1_saved, "s09_coefficients": s09_saved,
        "s09_models": models_saved, "outcomes_report": outcomes_report,
    }


# Benjamini-Hochberg: the more tests we do, the stricter we have to be.
# we sort the p-values, scale each by (number of tests / its rank), and make sure
# the adjusted values never go down again along the sorted order
def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    if not np.isfinite(p_values).all() or ((p_values < 0) | (p_values > 1)).any():
        raise ValueError("Benjamini–Hochberg needs finite p-values between zero and one.")
    count = len(p_values)
    order = np.argsort(p_values, kind="stable")
    sorted_q = p_values[order] * count / np.arange(1, count + 1)
    sorted_q = np.minimum.accumulate(sorted_q[::-1])[::-1]
    adjusted = np.empty(count, dtype=float)
    adjusted[order] = np.minimum(sorted_q, 1.0)
    return adjusted


# here we define which tests belong together and correct each family separately:
# the two H1 predictors, and the 12 features in the full model for each outcome
def declared_tests(inputs: dict) -> pd.DataFrame:
    h1_tests = inputs["h1_coefficients"].loc[
        inputs["h1_coefficients"]["model"].eq("plus_exposure")
        & inputs["h1_coefficients"]["weighting"].eq("inverse_variance")
        & inputs["h1_coefficients"]["term"].isin(h1.H1_PREDICTORS)
    ].copy()
    if len(h1_tests) != 2:
        raise ValueError("Expected exactly two main H1 predictor tests.")
    rows = [{"family": "H1_main_two", "outcome": "retention_level", "term": row.term,
             "model": row.model, "p_value_uncorrected": row.p_value_uncorrected}
            for row in h1_tests.itertuples()]
    for outcome, _ in other.OUTCOMES:
        selected = inputs["s09_coefficients"].loc[
            inputs["s09_coefficients"]["outcome"].eq(outcome)
            & inputs["s09_coefficients"]["model"].eq("full_lexical")
            & inputs["s09_coefficients"]["weighting"].eq("inverse_variance")
            & inputs["s09_coefficients"]["term"].isin(inputs["features"])
        ]
        if len(selected) != 12:
            raise ValueError(f"Expected twelve full-model lexical tests for {outcome}.")
        rows.extend({"family": f"s09_{outcome}_twelve", "outcome": outcome,
                     "term": row.term, "model": row.model,
                     "p_value_uncorrected": row.p_value_uncorrected}
                    for row in selected.itertuples())
    tests = pd.DataFrame(rows)
    tests["p_value_bh"] = np.nan
    for _, indexes in tests.groupby("family").groups.items():
        tests.loc[indexes, "p_value_bh"] = bh_adjust(
            tests.loc[indexes, "p_value_uncorrected"].to_numpy(dtype=float)
        )
    return tests.sort_values(["family", "term"]).reset_index(drop=True)


# here we rebuild the numbers behind each main model (predictors, outcome, weights),
# so we can refit them quickly on bootstrap samples
def model_matrices(inputs: dict) -> list[dict]:
    sample_h1 = inputs["h1"]
    h1_pos = h1.group_part_of_speech(sample_h1)
    design_h1, _ = h1.prepare_design(sample_h1, h1_pos)
    sample_s09 = inputs["s09"]
    design_s09, _, _, _ = other.prepare_design(sample_s09, sample_s09, inputs["features"])
    models = []
    for source, sample, design, saved in (
        ("s08", sample_h1, design_h1, inputs["h1_coefficients"]),
        ("s09", sample_s09, design_s09, inputs["s09_coefficients"]),
    ):
        outcome_names = ("retention_level",) if source == "s08" else tuple(
            outcome for outcome, _ in other.OUTCOMES
        )
        for outcome in outcome_names:
            error = outcome + "_se"
            subset = saved if source == "s08" else saved.loc[saved["outcome"].eq(outcome)]
            for (label, weighting), rows in subset.groupby(["model", "weighting"], sort=False):
                if label not in MAIN_MODELS[source]:
                    continue
                terms = rows["term"].tolist()
                if not terms or terms[0] != "const":
                    raise ValueError(f"The saved {source} model lacks an intercept: {label}.")
                x = np.column_stack([np.ones(len(sample)), design[terms[1:]].to_numpy(dtype=float)])
                y = sample[outcome].to_numpy(dtype=float)
                weights = 1 / sample[error].to_numpy(dtype=float)**2 \
                    if weighting == "inverse_variance" else np.ones(len(sample))
                models.append({
                    "source": source, "outcome": outcome, "model": label,
                    "weighting": weighting, "terms": terms, "x": x, "y": y,
                    "weights": weights, "sample": sample,
                    "saved_estimates": rows["estimate_log_odds"].to_numpy(dtype=float)
                    if source == "s08" else rows["estimate"].to_numpy(dtype=float),
                })
    return models


# a fast weighted regression that only returns the coefficients
# (None if two columns contain the same information in a bootstrap sample)
def weighted_coefficients(x: np.ndarray, y: np.ndarray,
                          weights: np.ndarray) -> np.ndarray | None:
    root = np.sqrt(weights)
    fitted, _, rank, _ = np.linalg.lstsq(x * root[:, None], y * root, rcond=None)
    if rank != x.shape[1] or not np.isfinite(fitted).all():
        return None
    return fitted


# bootstrap: we draw words with replacement (1,000 times by default), refit each main model,
# and take the middle 95% of the estimates as the interval
def bootstrap_models(models: list[dict], repetitions: int,
                     seed: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    # every model from the same script uses the same draws, so the results stay comparable
    sizes = {model["source"]: len(model["sample"]) for model in models}
    draws = {source: rng.integers(0, size, size=(repetitions, size))
             for source, size in sizes.items()}
    rows = []
    for model in models:
        source = model["source"]
        # first we check that our fast regression gives the same numbers as the saved results
        original = weighted_coefficients(model["x"], model["y"], model["weights"])
        if original is None or not np.allclose(original, model["saved_estimates"],
                                               atol=FLOAT_TOLERANCE, rtol=FLOAT_TOLERANCE):
            raise ValueError(f"The {source} matrix does not reproduce {model['model']}.")
        estimates = np.full((repetitions, len(model["terms"])), np.nan)
        for index, chosen in enumerate(draws[source]):
            estimate = weighted_coefficients(
                model["x"][chosen], model["y"][chosen], model["weights"][chosen]
            )
            if estimate is not None:
                estimates[index] = estimate
        successful = np.isfinite(estimates).all(axis=1)
        n_successful = int(successful.sum())
        if n_successful < 0.95 * repetitions:
            raise ValueError(f"Too few full-rank bootstrap fits for {source} {model['model']}.")
        limits = np.quantile(estimates[successful], [0.025, 0.975], axis=0)
        for term, point, lower, upper in zip(model["terms"], original, *limits):
            rows.append({
                "source": source, "outcome": model["outcome"], "model": model["model"],
                "weighting": model["weighting"], "term": term, "estimate": float(point),
                "bootstrap_ci_low_95": float(lower), "bootstrap_ci_high_95": float(upper),
                "bootstrap_successful": n_successful,
                "bootstrap_skipped_singular": repetitions - n_successful,
            })
    return pd.DataFrame(rows), {"draws": draws}


# H4: we are using the same bootstrap draws to get an interval for the level-slope
# correlation at 2, 7 and 14 days
def h4_bootstrap(inputs: dict, bootstrap: dict) -> pd.DataFrame:
    sample = inputs["s09"]
    reference = float(inputs["outcomes_report"]["reference"]["lag_days"])
    level = sample["retention_level"].to_numpy(dtype=float)
    slope = sample["decay_slope"].to_numpy(dtype=float)
    draws = bootstrap["draws"]["s09"]
    rows = []
    for day in other.REFERENCE_DAYS:
        shifted = level + np.log2(day / reference) * slope
        values = np.array([np.corrcoef(shifted[draw], slope[draw])[0, 1] for draw in draws])
        valid = np.isfinite(values)
        if valid.sum() < 0.95 * len(draws):
            raise ValueError("Too few finite H4 bootstrap correlations.")
        lower, upper = np.quantile(values[valid], [0.025, 0.975])
        rows.append({
            "reference_day": day, "n_lemmas": len(sample),
            "pearson_level_slope": float(np.corrcoef(shifted, slope)[0, 1]),
            "bootstrap_ci_low_95": float(lower), "bootstrap_ci_high_95": float(upper),
            "bootstrap_successful": int(valid.sum()),
        })
    return pd.DataFrame(rows)


# we compare each word's observed accuracy with its fitted probability at the reference point
def naive_level_comparison(inputs: dict) -> dict:
    sample = inputs["s09"]
    observed = sample["recall_rate"].to_numpy(dtype=float)
    fitted = expit(sample["retention_level"].to_numpy(dtype=float))
    if not np.isfinite(observed).all() or not ((observed >= 0) & (observed <= 1)).all():
        raise ValueError("Observed answer rates must be probabilities.")
    return {
        "n_lemmas": len(sample),
        "mean_observed_accuracy": float(np.mean(observed)),
        "mean_fitted_probability_at_reference": float(np.mean(fitted)),
        "mean_observed_minus_fitted": float(np.mean(observed - fitted)),
        "median_observed_minus_fitted": float(np.median(observed - fitted)),
        "pearson_across_lemmas": float(np.corrcoef(observed, fitted)[0, 1]),
        "note": "Observed accuracy pools each lemma's actual lag and exposure mixture; fitted probability fixes both at the s05 reference point. Their difference is not a model-bias estimate.",
    }


# the naive half-life from the proposal is h = -lag / log2(p) for each event.
# only mixed-correctness events have 0 < p < 1 and give a finite positive value.
def naive_half_life(inputs: dict) -> dict:
    path = config.DATA_INTERMEDIATE / "events_analysis.parquet"
    if not path.is_file():
        raise RuntimeError(f"Missing s03 events for the naive estimator: {path}")
    events = pd.read_parquet(path, columns=[
        "lemma", "delta_days", "session_seen", "session_correct",
    ])
    events = events.loc[events["lemma"].isin(inputs["s09"]["lemma"])].copy()
    if (events.empty or events["lemma"].nunique() != len(inputs["s09"])
            or events[["delta_days", "session_seen", "session_correct"]].isna().any().any()
            or (events["delta_days"] <= 0).any() or (events["session_seen"] <= 0).any()
            or (events["session_correct"] < 0).any()
            or (events["session_correct"] > events["session_seen"]).any()):
        raise ValueError("The selected s03 events have invalid lags or answer counts.")
    p = events["session_correct"] / events["session_seen"]
    zero = p.eq(0)
    one = p.eq(1)
    defined = p.gt(0) & p.lt(1)
    valid = events.loc[defined, ["lemma", "delta_days"]].copy()
    valid["naive_h"] = -valid["delta_days"] / np.log2(p.loc[defined])
    if not np.isfinite(valid["naive_h"]).all() or (valid["naive_h"] <= 0).any():
        raise ValueError("The naive half-life produced invalid values.")
    naive = valid.groupby("lemma")["naive_h"].median().rename("naive")
    fitted = inputs["s09"].set_index("lemma")[["half_life_days", "half_life_extrapolated"]]
    finite_fitted = np.isfinite(fitted["half_life_days"]) & fitted["half_life_days"].gt(0)
    both = fitted.loc[finite_fitted, ["half_life_days", "half_life_extrapolated"]].join(
        naive, how="inner"
    )
    within_range = both.loc[~both["half_life_extrapolated"]]
    return {
        "sample_lemmas": len(fitted), "sample_events": len(events),
        "events_p_zero": int(zero.sum()), "events_p_one": int(one.sum()),
        "events_partial_correctness": int(defined.sum()),
        "share_events_defined": float(defined.mean()),
        "lemmas_with_naive_value": len(naive),
        "median_naive_half_life_days": float(naive.median()) if len(naive) else None,
        "lemmas_with_finite_fitted_half_life": int(finite_fitted.sum()),
        "lemmas_compared": len(both),
        "median_naive_in_compared_lemmas": float(both["naive"].median()) if len(both) else None,
        "median_fitted_in_compared_lemmas": float(both["half_life_days"].median()) if len(both) else None,
        "spearman_naive_vs_fitted": float(both["naive"].corr(both["half_life_days"], method="spearman"))
        if len(both) > 2 else None,
        "lemmas_compared_with_fitted_half_life_in_observed_range": len(within_range),
        "note": "The naive estimator is defined only for mixed-correctness events. The two estimators use different curve assumptions, and many fitted half-lives extrapolate beyond observed lags; their correlation is descriptive only.",
    }


# threshold sensitivity: here we read a complete s03-s09 run with other thresholds
# (in its own data folder) and compare its full-model results with our main run
def read_variant(path: Path, lag_days: float, min_events: int,
                 main_models: pd.DataFrame, label: str) -> list[dict]:
    if not (path / config.DATA_ROOT_MARKER).is_file():
        raise ValueError(f"Variant data root lacks its marker: {path}")
    inventory = json.loads((path / "intermediate" / "inventory_report.json").read_text(encoding="utf-8"))
    # we make sure the variant really used the thresholds it claims
    if (not np.isclose(float(inventory["min_lag_days"]), lag_days)
            or int(inventory["min_events_per_lemma"]) != min_events):
        raise ValueError(f"The {label} inventory does not use the declared thresholds.")
    report = json.loads((path / "processed" / "s09_report.json").read_text(encoding="utf-8"))
    models = read_csv(path / "processed" / "s09_models.csv")
    if models["n_lemmas"].nunique() != 1 or models["n_lemmas"].iloc[0] != report["sample"]["common_sample_lemmas"]:
        raise ValueError(f"The {label} model and report sample sizes disagree.")
    rows = []
    for outcome, _ in other.OUTCOMES:
        for weighting in ("inverse_variance", "unweighted"):
            key = lambda frame: frame.loc[
                frame["outcome"].eq(outcome) & frame["weighting"].eq(weighting)
                & frame["model"].eq("full_lexical")
            ]
            variant = key(models)
            main = key(main_models)
            if len(variant) != 1 or len(main) != 1:
                raise ValueError(f"Missing full lexical model for {label}, {outcome}.")
            rows.append({
                "variant": label, "min_lag_days": lag_days,
                "min_events_per_lemma": min_events,
                "outcome": outcome, "weighting": weighting,
                "variant_n_lemmas": int(variant.iloc[0]["n_lemmas"]),
                "main_n_lemmas": int(main.iloc[0]["n_lemmas"]),
                "variant_delta_cv_r_squared": float(variant.iloc[0]["delta_cv_r_squared"]),
                "main_delta_cv_r_squared": float(main.iloc[0]["delta_cv_r_squared"]),
                "variant_delta_bic": float(variant.iloc[0]["delta_bic"]),
                "main_delta_bic": float(main.iloc[0]["delta_bic"]),
            })
    return rows


# we compare only the two H1 predictors in plus_exposure. The weights are shown
# separately because they give different answers in the main run.
def read_h1_variant(path: Path, lag_days: float, min_events: int,
                    main_coefficients: pd.DataFrame, label: str) -> list[dict]:
    report = json.loads((path / "processed" / "h1_report.json").read_text(encoding="utf-8"))
    coefficients = read_csv(path / "processed" / "h1_coefficients.csv")

    def selected(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[
            frame["model"].eq("plus_exposure")
            & frame["weighting"].isin(("inverse_variance", "unweighted"))
            & frame["term"].isin(h1.H1_PREDICTORS)
        ].set_index(["weighting", "term"])

    variant = selected(coefficients)
    main = selected(main_coefficients)
    expected = {(weighting, term) for weighting in ("inverse_variance", "unweighted")
                for term in h1.H1_PREDICTORS}
    if (len(variant) != 4 or len(main) != 4
            or set(variant.index) != expected or set(main.index) != expected
            or variant["n_lemmas"].nunique() != 1
            or int(variant["n_lemmas"].iloc[0]) != int(report["h1_lemmas"])):
        raise ValueError(f"The {label} H1 coefficients do not match their report or main model.")

    rows = []
    for weighting in ("inverse_variance", "unweighted"):
        for term in h1.H1_PREDICTORS:
            key = (weighting, term)
            current, original = variant.loc[key], main.loc[key]
            rows.append({
                "variant": label, "min_lag_days": lag_days,
                "min_events_per_lemma": min_events,
                "model": "plus_exposure", "weighting": weighting, "term": term,
                "variant_n_lemmas": int(current["n_lemmas"]),
                "main_n_lemmas": int(original["n_lemmas"]),
                "variant_estimate_log_odds": float(current["estimate_log_odds"]),
                "variant_ci_low_95": float(current["ci_low_95"]),
                "variant_ci_high_95": float(current["ci_high_95"]),
                "main_estimate_log_odds": float(original["estimate_log_odds"]),
                "main_ci_low_95": float(original["ci_low_95"]),
                "main_ci_high_95": float(original["ci_high_95"]),
            })
    return rows


# here we run all checks and collect the tables and a report
def run_analysis(args: argparse.Namespace) -> tuple[dict, dict[str, pd.DataFrame]]:
    inputs = read_main_inputs()
    models = model_matrices(inputs)
    adjusted = declared_tests(inputs)
    bootstrapped, bootstrap = bootstrap_models(models, args.bootstrap_reps, BOOTSTRAP_SEED)
    h4 = h4_bootstrap(inputs, bootstrap)
    naive = naive_level_comparison(inputs)
    naive_h = naive_half_life(inputs)
    tables = {
        "adjusted_tests": adjusted, "bootstrap_coefficients": bootstrapped,
        "h4_bootstrap": h4,
    }

    # the threshold variants are only compared if their data folders are given
    variants = []
    h1_variants = []
    variant_status = {}
    for label, path, lag, minimum in (
        ("one_day_100", args.variant_1d_100, 1.0, 100),
        ("six_hours_200", args.variant_6h_200, 0.25, 200),
    ):
        if path is None:
            variant_status[label] = "pending separate s03–s09 run"
        else:
            variants.extend(read_variant(path, lag, minimum, inputs["s09_models"], label))
            h1_variants.extend(read_h1_variant(
                path, lag, minimum, inputs["h1_coefficients"], label
            ))
            variant_status[label] = "complete"
    if variants:
        tables["variant_models"] = pd.DataFrame(variants)
        tables["variant_h1"] = pd.DataFrame(h1_variants)

    filenames = {
        "adjusted_tests": "s10_adjusted_tests.csv",
        "bootstrap_coefficients": "s10_bootstrap_coefficients.csv",
        "h4_bootstrap": "s10_h4_bootstrap.csv",
        "variant_models": "s10_variant_models.csv",
        "variant_h1": "s10_variant_h1.csv",
    }
    report = {
        "source_lemmas": {"s08_h1": len(inputs["h1"]), "s09_common": len(inputs["s09"])},
        "bootstrap": {
            "unit": "lemma", "seed": BOOTSTRAP_SEED,
            "requested_repetitions": args.bootstrap_reps,
            "models": [f"{m['source']} {m['outcome']} {m['model']} {m['weighting']}" for m in models],
            "minimum_successful_repetitions": int(bootstrapped["bootstrap_successful"].min()),
            "method": "percentile intervals from resampled lemma rows; original predictor scaling and word-class coding retained",
        },
        "test_families": {
            "H1_main_two": list(h1.H1_PREDICTORS),
            "s09_retention_level_twelve": inputs["features"],
            "s09_decay_slope_twelve": inputs["features"],
            "correction": "Benjamini–Hochberg separately within each named family; weighted main models only",
            "decision_timing": "The precise families were defined during the rebuild after preliminary results were available; they are not preregistered.",
        },
        "thresholds": {
            "main": {"min_lag_days": 1.0, "min_events": 200},
            "variants": variant_status,
        },
        "naive_vs_fitted": naive,
        "naive_half_life": naive_h,
        "tables": {key: filenames[key] for key in tables},
        "notes": [
            "Bootstrap draws resample lemmas but do not refit the s05 event-level models or account for learners shared between lemmas.",
            "The H4 bootstrap describes the raw reference-day correlation; it does not remove the algebraic dependence of level on slope or their shared estimation error.",
            "HC3 and bootstrap intervals answer different uncertainty questions; neither turns observational associations into causal effects.",
            "The naive half-life comparison is a diagnostic, not a replacement outcome: most event proportions are at a boundary and many fitted half-lives are extrapolated.",
        ],
    }
    return report, tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true",
                        help="run all available checks without writing output files")
    parser.add_argument("--bootstrap-reps", type=int, default=BOOTSTRAP_REPETITIONS,
                        help="number of lemma resamples, recorded in the report")
    parser.add_argument("--variant-1d-100", type=Path,
                        help="data root of a complete 1-day/100-event s03–s09 rerun")
    parser.add_argument("--variant-6h-200", type=Path,
                        help="data root of a complete 6-hour/200-event s03–s09 rerun")
    args = parser.parse_args()
    if args.bootstrap_reps < 100:
        parser.error("--bootstrap-reps must be at least 100")
    report, tables = run_analysis(args)
    print(json.dumps({
        "source_lemmas": report["source_lemmas"],
        "thresholds": report["thresholds"],
        "naive_vs_fitted": report["naive_vs_fitted"],
        "naive_half_life": report["naive_half_life"],
    }, indent=2))
    print(tables["adjusted_tests"].round(4).to_string(index=False))
    print(tables["h4_bootstrap"].round(4).to_string(index=False))
    if args.preview:
        print("Preview only: no output files written.")
        return

    # we finish each file in a temporary folder before moving it to the output folder
    folder = config.DATA_PROCESSED
    targets = {key: folder / name for key, name in report["tables"].items()}
    report_path = folder / "s10_report.json"
    if report_path.exists() or any(path.exists() for path in targets.values()):
        raise RuntimeError("An s10 output already exists; archive it before running s10 again.")
    with tempfile.TemporaryDirectory(prefix="s10_", dir=folder) as temp:
        staging = Path(temp)
        for key, frame in tables.items():
            frame.to_csv(staging / targets[key].name, index=False)
        (staging / report_path.name).write_text(json.dumps(report, indent=2) + "\n",
                                                encoding="utf-8")
        for path in targets.values():
            (staging / path.name).replace(path)
        (staging / report_path.name).replace(report_path)
    print(f"Saved {len(targets)} s10 tables and a report in {folder}.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"s10 robustness analysis failed: {exc}") from None
