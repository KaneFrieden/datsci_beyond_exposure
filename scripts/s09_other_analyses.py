#!/usr/bin/env python3
"""In s09 we are comparing the models relevant to H2 to H6 and describing the level-slope
relation (H4): do the 12 word features explain retention level and time slope better
than the baseline (practice + part of speech)?
We compare models with BIC, adjusted R² and cross-validation on the same words within
each run (436 in the main run), weighted and unweighted. We also describe H4 at
several reference days and show observed answer rates by lag. Use --preview to see
the results without saving.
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
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402


# here we define the baseline controls (practice and coverage); part of speech is added later as dummies.
BASELINE_CONTROLS = (
    "exp_mean_log1p_history_seen", "n_learners", "exp_mean_session_seen",
)
POS_MIN_COUNT = 10
POS_MIN_SHARE = 0.8
# we are modelling two outcomes, each with its standard error from s05.
OUTCOMES = (
    ("retention_level", "retention_level_se"),
    ("decay_slope", "decay_slope_se"),
)
# the 12 features belong to four groups (from the proposal); the prefix in the name tells us which
GROUP_PREFIXES = {
    "familiarity": "fam_", "meaning": "mea_", "form": "frm_", "transfer": "trn_",
}
GROUP_SIZES = {"familiarity": 3, "meaning": 4, "form": 4, "transfer": 1}
CV_FOLDS = 10
CV_SEED = 2026
# for H4 we look at the level-slope relation at several days, because the day changes the result
REFERENCE_DAYS = (2.0, 7.0, 14.0)
# the days at which we show fitted curve values next to the observed answer rates
CURVE_DAYS = (1.0, 2.0, 4.0, 7.0, 14.0, 30.0, 60.0)

# we list the columns needed from s07, including both estimated outcomes and possible controls.
# The twelve lexical predictors come from the s04 report, so we check their names below.
CORE_COLUMNS = (
    "lemma", "main_sample", "has_all_lexical_features", "level_usable",
    "slope_usable", "retention_level", "retention_level_se", "decay_slope",
    "decay_slope_se", "cov_level_slope", "pos_dominant",
    "pos_dominant_share", "exp_mean_log1p_history_seen", "n_learners",
    "exp_mean_session_seen",
)
NUMERIC_COLUMNS = (
    "retention_level", "retention_level_se", "decay_slope", "decay_slope_se",
    "cov_level_slope", "pos_dominant_share", "exp_mean_log1p_history_seen",
    "n_learners", "exp_mean_session_seen",
)


# we read each earlier report as a dictionary because its counts and feature names tell us
# whether the analysis table still matches the data that the previous scripts produced.
def read_json(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Missing input report: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return report


# this is the input check for s09. We need the table from s07 and the reports from s04 to s07
# before we can define a common sample for the later models.
def read_inputs() -> tuple[pd.DataFrame, dict, dict, dict, dict]:
    config.require_data_root()  # check that the configured data location is available
    processed = config.DATA_PROCESSED
    intermediate = config.DATA_INTERMEDIATE
    table_path = processed / "analysis_table.parquet"
    if not table_path.is_file():
        raise RuntimeError(f"Missing s07 analysis table: {table_path}")
    table = pd.read_parquet(table_path)
    analysis_report = read_json(processed / "analysis_table_report.json")
    feature_report = read_json(intermediate / "feature_report.json")
    outcomes_report = read_json(intermediate / "outcomes_report.json")
    reliability_report = read_json(intermediate / "reliability_report.json")

    # missing columns would make a later model incomplete or change what it actually tests.
    required = set(CORE_COLUMNS) | set(feature_report["features"])
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"The s07 table is missing columns: {missing}")
    if table.empty or table["lemma"].isna().any() or table["lemma"].duplicated().any():
        raise ValueError("The s07 table needs one non-empty row per lemma.")
    # the lemma counts must agree across stages. A mismatch could mean that we combined
    # outputs from different runs or changed a selection rule in one script.
    eligible = int(analysis_report["eligible_lemmas"])
    if not (len(table) == eligible == int(feature_report["qualified_lemmas"])
            == int(outcomes_report["eligible_lemmas"])
            == int(reliability_report["source_eligible_lemmas"])):
        raise ValueError("The s04–s07 reports disagree on the eligible lemma count.")
    return table, analysis_report, feature_report, outcomes_report, reliability_report


# we use the same lemmas for the retention-level and decay-slope analyses. This lets us
# compare the outcomes without a changing sample being another reason for a difference.
def select_common_sample(table: pd.DataFrame, analysis_report: dict,
                         feature_report: dict) -> pd.DataFrame:
    predictors = list(feature_report["features"])
    # the planned feature set has twelve distinct predictors. We catch accidental omissions
    # or duplicate names before selecting any rows.
    if len(predictors) != 12 or len(set(predictors)) != 12:
        raise ValueError("The s04 report must name twelve distinct lexical predictors.")
    if table["main_sample"].isna().any():
        raise ValueError("The s07 main-sample flag contains missing values.")
    sample = table.loc[table["main_sample"]].sort_values("lemma").reset_index(drop=True)
    # s07 already marked the rows with complete features and usable estimates. We check
    # the count and flags again here so a later analysis cannot silently use different rows.
    if len(sample) != int(analysis_report["main_sample_both_outcomes"]):
        raise ValueError("The s07 main-sample count differs from its report.")
    if sample.empty or not sample[["has_all_lexical_features", "level_usable", "slope_usable"]].all().all():
        raise ValueError("The common sample must have all features and both usable outcomes.")
    if sample["pos_dominant"].isna().any():
        raise ValueError("The common sample needs a recorded dominant word class.")

    # missing or infinite numbers cannot be used in the planned models. The outcome
    # standard errors must also be positive because they express estimation uncertainty.
    numeric = sample[[*predictors, *NUMERIC_COLUMNS]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("The common sample contains non-finite model values.")
    if (sample[["retention_level_se", "decay_slope_se"]] <= 0).any().any():
        raise ValueError("The outcome standard errors must be positive.")
    # the absolute covariance cannot be larger than the product of the two standard
    # errors. If it is, the saved joint uncertainty from s05 is inconsistent.
    covariance_limit = sample["retention_level_se"] * sample["decay_slope_se"]
    if (sample["cov_level_slope"].abs() > covariance_limit + 1e-9).any():
        raise ValueError("Level–slope covariance exceeds the standard-error bound.")
    return sample


# here we describe the selected data before fitting. The reliability value comes from s06;
# this function does not test a relationship between the word features and either outcome.
def describe_sample(sample: pd.DataFrame, analysis_report: dict,
                    outcomes_report: dict, reliability_report: dict) -> dict:
    return {
        "eligible_lemmas": int(analysis_report["eligible_lemmas"]),
        "common_sample_lemmas": len(sample),
        "reference_lag_days": float(outcomes_report["reference"]["lag_days"]),
        "reference_history_seen": int(outcomes_report["reference"]["history_seen"]),
        "nonnegative_slopes_in_common_sample": int(sample["decay_slope"].ge(0).sum()),
        "median_level_se": float(sample["retention_level_se"].median()),
        "median_slope_se": float(sample["decay_slope_se"].median()),
        "slope_reliability_approximate": float(
            reliability_report["decay_slope"]["typical_estimate_reliability_approximate"]
        ),
        "note": "The common sample is used for every s09 model comparison.",
    }


# here we sort the 12 features into the four groups and check that each group has the planned size
def lexical_groups(features: list[str]) -> dict[str, list[str]]:
    groups = {
        group: [name for name in features if name.startswith(prefix)]
        for group, prefix in GROUP_PREFIXES.items()
    }
    if ({name for names in groups.values() for name in names} != set(features)
            or any(len(groups[group]) != size for group, size in GROUP_SIZES.items())):
        raise ValueError("The feature report does not match the planned four lexical groups.")
    return groups


# same rule as in s08, but the rare-category counts come only from the training words,
# so the test words in cross-validation don't influence the grouping
def group_part_of_speech(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    train_clear = train["pos_dominant"].where(train["pos_dominant_share"] >= POS_MIN_SHARE)
    counts = train_clear.value_counts()

    def apply_rule(frame: pd.DataFrame) -> pd.Series:
        clear = frame["pos_dominant"].where(frame["pos_dominant_share"] >= POS_MIN_SHARE)
        grouped = clear.where(clear.map(counts).fillna(0) >= POS_MIN_COUNT, "other")
        return grouped.where(clear.notna(), "mixed").astype(str)

    return apply_rule(train), apply_rule(test)


# here we are standardising with the mean and sd of the training words only, and we apply the
# same numbers to the test words. Otherwise the test words would leak into the model.
def prepare_design(train: pd.DataFrame, test: pd.DataFrame,
                   features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict]:
    continuous = [*BASELINE_CONTROLS, *features]
    train_design = pd.DataFrame(index=train.index)
    test_design = pd.DataFrame(index=test.index)
    for name in continuous:
        values = train[name].to_numpy(dtype=float)
        centre = float(np.mean(values))
        spread = float(np.std(values, ddof=0))
        if not np.isfinite(spread) or spread <= 0:
            raise ValueError(f"Cannot standardise {name} in the training sample.")
        train_design[name] = (values - centre) / spread
        test_design[name] = (test[name].to_numpy(dtype=float) - centre) / spread

    # we turn the part of speech into yes/no columns. The categories come from the training
    # words, so train and test get the same columns; the first category is the reference group.
    train_pos, test_pos = group_part_of_speech(train, test)
    categories = sorted(train_pos.unique())
    train_codes = pd.Categorical(train_pos, categories=categories)
    test_codes = pd.Categorical(test_pos, categories=categories)
    train_dummies = pd.get_dummies(train_codes, prefix="pos", drop_first=True, dtype=float)
    test_dummies = pd.get_dummies(test_codes, prefix="pos", drop_first=True, dtype=float)
    train_dummies.index = train.index
    test_dummies.index = test.index
    train_design = pd.concat([train_design, train_dummies], axis=1)
    test_design = pd.concat([test_design, test_dummies], axis=1)
    return train_design, test_design, list(train_dummies.columns), train_pos.value_counts().to_dict()


# these are the models we compare: baseline, full model, baseline + one group,
# and full model without one group (to see what each group adds, H3)
def model_specs(features: list[str], groups: dict[str, list[str]]) -> dict[str, list[str]]:
    specs = {"baseline": [], "full_lexical": features}
    for group, names in groups.items():
        specs[f"baseline_plus_{group}"] = names
        specs[f"full_without_{group}"] = [name for name in features if name not in names]
    return specs


# weighted: precise words count more (1/SE²). unweighted: all words count the same.
def weights_for(frame: pd.DataFrame, error: str, weighting: str) -> np.ndarray:
    if weighting == "inverse_variance":
        weights = 1.0 / frame[error].to_numpy(dtype=float)**2
    elif weighting == "unweighted":
        weights = np.ones(len(frame), dtype=float)
    else:
        raise ValueError(f"Unknown weighting: {weighting}")
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Model weights must be positive and finite.")
    return weights


# with this function we fit a linear regression of one outcome on the chosen terms. We save
# the coefficients and the fit measures (R², adjusted R², BIC) so we can compare models later.
def fit_model(sample: pd.DataFrame, design: pd.DataFrame, terms: list[str],
              outcome: str, error: str, label: str, weighting: str) -> tuple[dict, list[dict]]:
    x = sm.add_constant(design[terms], has_constant="add")
    # if two columns contain the same information, the model can't tell them apart, so we stop
    if np.linalg.matrix_rank(x.to_numpy(dtype=float)) != x.shape[1]:
        raise ValueError(f"The design matrix is not full rank for {label} and {outcome}.")
    weights = weights_for(sample, error, weighting)
    # HC3 gives more careful error bars, because the errors are not the same size for every word
    fit = sm.WLS(sample[outcome].to_numpy(dtype=float), x, weights=weights).fit(cov_type="HC3")
    intervals = fit.conf_int(alpha=0.05)
    if (not np.isfinite(fit.params).all() or not np.isfinite(fit.bse).all()
            or not np.isfinite(intervals.to_numpy(dtype=float)).all()):
        raise ValueError(f"Non-finite model result for {label} and {outcome}.")
    identity = {
        "model": label, "outcome": outcome, "weighting": weighting, "n_lemmas": len(sample),
    }
    coefficients = [
        {**identity, "term": term, "estimate": float(fit.params[term]),
         "se_hc3": float(fit.bse[term]), "ci_low_95": float(intervals.loc[term, 0]),
         "ci_high_95": float(intervals.loc[term, 1]),
         "p_value_uncorrected": float(fit.pvalues[term])}
        for term in x.columns
    ]
    # effective n: how many words really count once we use the weights
    metrics = {
        **identity, "n_terms_including_intercept": x.shape[1],
        "effective_n_weights": float(weights.sum()**2 / np.square(weights).sum()),
        "r_squared": float(fit.rsquared), "adjusted_r_squared": float(fit.rsquared_adj),
        "bic": float(fit.bic),
    }
    return metrics, coefficients


# cross-validation: we split the words into 10 groups, train on 9, predict the 10th, and repeat.
# cv_r_squared: how well the model predicts words it has never seen (above 0 = better than the average)
def cross_validated_r2(sample: pd.DataFrame, features: list[str],
                       specs: dict[str, list[str]], outcome: str, error: str,
                       weighting: str) -> dict[str, dict]:
    # the fixed seed makes sure we get the same split every time we run the script
    shuffled = np.random.default_rng(CV_SEED).permutation(len(sample))
    folds = np.array_split(shuffled, CV_FOLDS)
    errors = {label: 0.0 for label in specs}
    reference_error = 0.0
    weight_total = 0.0
    for held_out in folds:
        training = sample.drop(index=held_out)
        testing = sample.iloc[held_out]
        train_design, test_design, pos_terms, _ = prepare_design(training, testing, features)
        train_weights = weights_for(training, error, weighting)
        test_weights = weights_for(testing, error, weighting)
        # the simplest guess is the training average; we use its error as the reference (cv R² = 0)
        train_mean = float(np.average(training[outcome], weights=train_weights))
        reference_error += float(np.sum(test_weights * (testing[outcome].to_numpy() - train_mean)**2))
        weight_total += float(test_weights.sum())
        # now we fit every model on the training words and add up its errors on the test words
        for label, lexical in specs.items():
            terms = [*BASELINE_CONTROLS, *lexical, *pos_terms]
            x_train = sm.add_constant(train_design[terms], has_constant="add")
            x_test = sm.add_constant(test_design[terms], has_constant="add")
            if np.linalg.matrix_rank(x_train.to_numpy(dtype=float)) != x_train.shape[1]:
                raise ValueError(f"Rank-deficient cross-validation training design for {label}.")
            fit = sm.WLS(training[outcome].to_numpy(dtype=float), x_train,
                         weights=train_weights).fit()
            predictions = fit.predict(x_test).to_numpy(dtype=float)
            errors[label] += float(np.sum(test_weights *
                                          (testing[outcome].to_numpy(dtype=float) - predictions)**2))
    if reference_error <= 0:
        raise ValueError("Cross-validation reference error must be positive.")
    return {
        label: {"cv_r_squared": float(1 - loss / reference_error),
                "cv_rmse": float(np.sqrt(loss / weight_total))}
        for label, loss in errors.items()
    }


# here we fit every model for both outcomes and both weightings, and then compare each model
# with its comparison model (full vs. baseline, group vs. baseline, full-without-group vs. full)
def fit_comparisons(sample: pd.DataFrame, features: list[str],
                    groups: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    design, _, pos_terms, _ = prepare_design(sample, sample, features)
    specs = model_specs(features, groups)
    model_rows, coefficient_rows = [], []
    for outcome, error in OUTCOMES:
        for weighting in ("inverse_variance", "unweighted"):
            cv = cross_validated_r2(sample, features, specs, outcome, error, weighting)
            fitted = {}
            for label, lexical in specs.items():
                terms = [*BASELINE_CONTROLS, *lexical, *pos_terms]
                metrics, coefficients = fit_model(sample, design, terms, outcome, error,
                                                  label, weighting)
                fitted[label] = {**metrics, **cv[label]}
                coefficient_rows.extend(coefficients)
            baseline = fitted["baseline"]
            full = fitted["full_lexical"]
            # we pick the comparison model for each model: "full_without" models are compared
            # with the full model, all others with the baseline (the baseline itself has none)
            for label, metrics in fitted.items():
                parent = full if label.startswith("full_without_") else baseline
                if label == "full_lexical":
                    parent = baseline
                if label == "baseline":
                    parent = None
                # delta = this model minus its comparison model. Better fit means higher
                # adjusted R² and cv R², but lower BIC.
                model_rows.append({
                    **metrics, "comparison_model": parent["model"] if parent else None,
                    "delta_adjusted_r_squared": (metrics["adjusted_r_squared"]
                                                  - parent["adjusted_r_squared"]) if parent else None,
                    "delta_bic": metrics["bic"] - parent["bic"] if parent else None,
                    "delta_cv_r_squared": (metrics["cv_r_squared"]
                                           - parent["cv_r_squared"]) if parent else None,
                })
    return pd.DataFrame(model_rows), pd.DataFrame(coefficient_rows)


# H4: we move the level from 7 days to 2 and 14 days (level + slope × log2(day/7))
# and check the level-slope correlation there. We also keep the shared estimation
# error, because level and slope come from the same model.
def describe_reference_days(sample: pd.DataFrame, reference_lag: float) -> pd.DataFrame:
    slope = sample["decay_slope"].to_numpy(dtype=float)
    level = sample["retention_level"].to_numpy(dtype=float)
    level_error = sample["retention_level_se"].to_numpy(dtype=float)**2
    slope_error = sample["decay_slope_se"].to_numpy(dtype=float)**2
    error_covariance = sample["cov_level_slope"].to_numpy(dtype=float)
    rows = []
    for day in REFERENCE_DAYS:
        # shift: how many doublings the new day is away from the s05 reference day (7 days)
        shift = np.log2(day / reference_lag)
        level_at_day = level + shift * slope
        # the uncertainty of the moved level also changes, because it now includes part of the slope
        estimated_variance = level_error + 2 * shift * error_covariance + shift**2 * slope_error
        if (estimated_variance < -1e-9).any():
            raise ValueError("Negative transformed level-error variance.")
        rows.append({
            "reference_day": day, "n_lemmas": len(sample),
            "pearson_level_slope": float(np.corrcoef(level_at_day, slope)[0, 1]),
            "observed_covariance_level_slope": float(np.cov(level_at_day, slope, ddof=1)[0, 1]),
            "mean_estimation_error_covariance": float(np.mean(error_covariance + shift * slope_error)),
            "mean_estimation_error_variance_level": float(np.mean(np.maximum(estimated_variance, 0))),
            "mean_estimation_error_variance_slope": float(np.mean(slope_error)),
            "median_fitted_level_log_odds": float(np.median(level_at_day)),
        })
    return pd.DataFrame(rows)


# here we show observed answer rates grouped by lag and earlier practice, next to the fitted curves.
# this only checks if the model looks plausible; it is not a causal test (adaptive scheduling).
def describe_time(sample: pd.DataFrame, reference_lag: float,
                  reference_history: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = config.DATA_INTERMEDIATE / "events_analysis.parquet"
    if not path.is_file():
        raise RuntimeError(f"Missing s03 events for time description: {path}")
    columns = ["lemma", "delta_days", "history_seen", "session_seen", "session_correct"]
    events = pd.read_parquet(path, columns=columns)
    events = events.loc[events["lemma"].isin(sample["lemma"])].copy()
    if events["lemma"].nunique() != len(sample):
        raise ValueError("The s03 events do not cover every s09 sample lemma.")
    if events.empty or not np.isfinite(events[columns[1:]].to_numpy(dtype=float)).all():
        raise ValueError("The selected s03 events contain invalid values.")
    if ((events["delta_days"] <= 0) | (events["session_seen"] <= 0)
            | (events["session_correct"] < 0)
            | (events["session_correct"] > events["session_seen"])).any():
        raise ValueError("Invalid lag or answer count in selected s03 events.")
    # we are putting the events into lag groups (in days) and groups of earlier practice
    lag_edges = [0, 1, 2, 4, 7, 14, 30, 60, np.inf]
    lag_labels = ["<1", "1–<2", "2–<4", "4–<7", "7–<14", "14–<30", "30–<60", "60+"]
    history_edges = [-0.5, 0.5, 2.5, 6.5, np.inf]
    history_labels = ["0", "1–2", "3–6", "7+"]
    events["lag_group"] = pd.cut(events["delta_days"], lag_edges, labels=lag_labels, right=False)
    events["history_group"] = pd.cut(events["history_seen"], history_edges,
                                      labels=history_labels, right=False)
    # for every group: how many events and words, and how many answers were correct
    observed = (events.groupby(["history_group", "lag_group"], observed=True)
                .agg(n_events=("lemma", "size"), n_lemmas=("lemma", "nunique"),
                     attempts=("session_seen", "sum"), correct=("session_correct", "sum"))
                .reset_index())
    observed["answer_accuracy"] = observed["correct"] / observed["attempts"]

    # for the fitted curves we only use words whose observed lag range includes this day
    lag_ranges = events.groupby("lemma")["delta_days"].agg(["min", "max"])
    fitted_rows = []
    indexed = sample.set_index("lemma")
    for day in CURVE_DAYS:
        supported = lag_ranges.index[(lag_ranges["min"] <= day) & (day <= lag_ranges["max"])]
        supported_sample = indexed.loc[indexed.index.intersection(supported)]
        if supported_sample.empty:
            continue
        # expit turns the log odds back into a probability between 0 and 1
        logits = (supported_sample["retention_level"].to_numpy(dtype=float)
                  + supported_sample["decay_slope"].to_numpy(dtype=float)
                  * np.log2(day / reference_lag))
        fitted_rows.append({
            "lag_days": day, "reference_history_seen": reference_history,
            "n_supported_lemmas": len(supported_sample),
            "mean_fitted_probability": float(np.mean(expit(logits))),
            "median_fitted_probability": float(np.median(expit(logits))),
        })
    return observed, pd.DataFrame(fitted_rows)


# here we run everything and collect the tables and a report with all settings
def run_analysis(sample: pd.DataFrame, analysis_report: dict, feature_report: dict,
                 outcomes_report: dict, reliability_report: dict) -> tuple[dict, dict[str, pd.DataFrame]]:
    features = list(feature_report["features"])
    groups = lexical_groups(features)
    models, coefficients = fit_comparisons(sample, features, groups)
    reference_lag = float(outcomes_report["reference"]["lag_days"])
    reference_history = int(outcomes_report["reference"]["history_seen"])
    h4 = describe_reference_days(sample, reference_lag)
    observed, fitted = describe_time(sample, reference_lag, reference_history)
    report = {
        "sample": describe_sample(sample, analysis_report, outcomes_report, reliability_report),
        "lexical_groups": groups,
        "model_settings": {
            "baseline_controls": list(BASELINE_CONTROLS) + ["part of speech"],
            "pos_min_dominant_share": POS_MIN_SHARE, "pos_min_category_count": POS_MIN_COUNT,
            "cv_folds": CV_FOLDS, "cv_seed": CV_SEED,
            "cv_score": "1 minus total held-out weighted squared error divided by total held-out weighted training-mean error; weights match each fitted model",
            "reference_days_h4": list(REFERENCE_DAYS), "curve_days": list(CURVE_DAYS),
        },
        "tables": {
            "models": "s09_models.csv", "coefficients": "s09_coefficients.csv",
            "h4": "s09_reference_days.csv", "observed": "s09_observed_lag_bins.csv",
            "fitted": "s09_fitted_curves.csv",
        },
        "notes": [
            "The same lemmas enter every model; the first-stage outcomes already adjust for lag and earlier practice.",
            "Each model is fitted both with inverse-variance and equal weights; BIC is compared only within outcome and weighting.",
            "Cross-validation holds out lemmas and learns scaling and part-of-speech groups from each training fold.",
            "Every delta is the named model minus its comparison model; full_without groups are compared with the full model.",
            "HC3 coefficient p-values are uncorrected; bootstrap intervals and multiple-test correction follow in s10.",
            "Low slope reliability limits conclusions from null lexical associations and from comparisons of explained variance across outcomes.",
            "H4 reference-day correlations are descriptive. Changing the day changes the level algebraically, and level and slope share estimation error.",
            "Observed lag groups are descriptive under adaptive practice scheduling; fitted curves keep earlier practice at the s05 reference setting.",
            "The translation-distance measure remains provisional until a manual translation review is complete.",
        ],
    }
    return report, {"models": models, "coefficients": coefficients, "h4": h4,
                    "observed": observed, "fitted": fitted}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", type=int, default=0,
                        help="show this many common-sample rows")
    parser.add_argument("--preview", action="store_true",
                        help="fit all models and show a summary without writing files")
    args = parser.parse_args()
    if args.inspect < 0:
        parser.error("--inspect must not be negative")
    table, analysis_report, feature_report, outcomes_report, reliability_report = read_inputs()
    sample = select_common_sample(table, analysis_report, feature_report)
    if args.inspect:
        print(json.dumps(describe_sample(sample, analysis_report, outcomes_report,
                                         reliability_report), indent=2))
        print(sample[["lemma", "retention_level", "decay_slope",
                      "retention_level_se", "decay_slope_se"]].head(args.inspect).to_string(index=False))
        if not args.preview:
            print("Inspection only: no model fitted and no output file written.")
            return
    report, tables = run_analysis(sample, analysis_report, feature_report,
                                  outcomes_report, reliability_report)
    if args.preview:
        print(json.dumps(report, indent=2))
        print(tables["models"][["outcome", "weighting", "model", "n_lemmas",
                                 "adjusted_r_squared", "bic", "cv_r_squared",
                                 "delta_bic", "delta_cv_r_squared"]].to_string(index=False))
        print(tables["h4"].to_string(index=False))
        print("Preview only: no result file written.")
        return

    # we finish each file in a temporary folder before moving it to the output folder
    folder = config.DATA_PROCESSED
    paths = {key: folder / name for key, name in report["tables"].items()}
    report_path = folder / "s09_report.json"
    if report_path.exists() or any(path.exists() for path in paths.values()):
        raise RuntimeError("An s09 output already exists; archive it before running s09 again.")
    with tempfile.TemporaryDirectory(prefix="s09_", dir=folder) as temp:
        staging = Path(temp)
        for key, frame in tables.items():
            frame.to_csv(staging / paths[key].name, index=False)
        (staging / report_path.name).write_text(json.dumps(report, indent=2) + "\n",
                                                encoding="utf-8")
        for path in paths.values():
            (staging / path.name).replace(path)
        (staging / report_path.name).replace(report_path)
    print(f"Saved s09 models for {len(sample)} lemmas in {folder}.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"H2–H6 analysis failed: {exc}") from None
