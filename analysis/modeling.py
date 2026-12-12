"""Subject-level response modeling with zero patient leakage and cross-project validation.

Evaluates a progression of clinically meaningful feature sets for predicting
melanoma PBMC response to miraclib:
  1. Baseline relative % only (day 0)
  2. Baseline composition + Aitchison dispersion from healthy centroid (day 0)
  3. Baseline CLR + total cellularity + Aitchison dispersion + clinical (day 0)
  4. Early on-treatment (day 0 + day 7 + within-subject deltas)

All cross-validation operates at the subject level (one record per patient) and
computes the healthy reference centroid strictly from the independent healthy
PBMC cohort so no melanoma label or feature distribution leaks across folds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from analysis.stats import POPULATION_DISPLAY, POPULATION_ORDER, add_compositional_features


def _vectorized_bootstrap_aucs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    pos_draws: np.ndarray,
    neg_draws: np.ndarray,
) -> np.ndarray:
    """Compute exact ROC-AUC across bootstrap draws via Mann-Whitney rank sum."""
    n_pos = pos_draws.shape[1]
    n_neg = neg_draws.shape[1]
    pos_scores = y_prob[pos_draws]
    neg_scores = y_prob[neg_draws]
    combined = np.concatenate([pos_scores, neg_scores], axis=1)

    # Exact average-tie rank along axis=1 using scipy.stats.rankdata
    from scipy.stats import rankdata

    ranks = rankdata(combined, axis=1)
    pos_rank_sum = ranks[:, :n_pos].sum(axis=1)
    u_stats = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return u_stats / (n_pos * n_neg)


def _sample_stratified_indices(
    y_true: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    pos_draws = rng.choice(pos_idx, size=(n_boot, len(pos_idx)), replace=True)
    neg_draws = rng.choice(neg_idx, size=(n_boot, len(neg_idx)), replace=True)
    return pos_draws, neg_draws


def _bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Stratified percentile bootstrap 95% CI for ROC-AUC."""
    pos_draws, neg_draws = _sample_stratified_indices(y_true, n_boot, seed)
    aucs = _vectorized_bootstrap_aucs(y_true, y_prob, pos_draws, neg_draws)
    low, high = np.percentile(aucs, [2.5, 97.5])
    return float(low), float(high)


def _paired_bootstrap_delta_auc(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Paired bootstrap difference (AUC_b - AUC_a) and two-sided p-value."""
    pos_draws, neg_draws = _sample_stratified_indices(y_true, n_boot, seed)
    aucs_a = _vectorized_bootstrap_aucs(y_true, prob_a, pos_draws, neg_draws)
    aucs_b = _vectorized_bootstrap_aucs(y_true, prob_b, pos_draws, neg_draws)
    diffs = aucs_b - aucs_a
    obs_diff = float(roc_auc_score(y_true, prob_b) - roc_auc_score(y_true, prob_a))
    p_val = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return obs_diff, min(1.0, max(p_val, 1.0 / (n_boot + 1)))


def _make_logistic() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def _make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=150,
        max_depth=5,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=1,
    )


def _pretty_feature_name(col: str) -> str:
    prefixes = {
        "t0_": "Day 0 ",
        "t7_": "Day 7 ",
        "d7_": "Delta (Day 7 - Day 0) ",
    }
    prefix_label = ""
    rest = col
    for pref, label in prefixes.items():
        if col.startswith(pref):
            prefix_label = label
            rest = col[len(pref) :]
            break

    special = {
        "total_count": "Total cell count",
        "total": "Total cell count",
        "aitchison_dist": "Aitchison distance (vs healthy)",
        "age": "Age (years)",
        "sex_m": "Sex (male)",
    }
    if rest in special:
        return f"{prefix_label}{special[rest]}"

    for pop in POPULATION_ORDER:
        if rest == f"{pop}_pct":
            return f"{prefix_label}{POPULATION_DISPLAY[pop]} (%)"
        if rest == f"{pop}_clr":
            return f"{prefix_label}{POPULATION_DISPLAY[pop]} (CLR)"
    return col


def build_subject_feature_sets(
    wide_all_df: pd.DataFrame,
    *,
    condition: str = "melanoma",
    treatment: str = "miraclib",
    sample_type: str = "PBMC",
) -> tuple[pd.DataFrame, np.ndarray, pd.Series, dict[str, pd.DataFrame]]:
    """Construct leakage-free subject-level feature matrices for the target cohort."""
    df = (
        wide_all_df
        if "aitchison_dist" in wide_all_df.columns
        else add_compositional_features(wide_all_df)
    )
    cohort = df[
        (df["condition"] == condition)
        & (df["treatment"] == treatment)
        & (df["sample_type"] == sample_type)
        & (df["response"].isin(["yes", "no"]))
    ].copy()

    t0 = cohort[cohort["time_from_treatment_start"] == 0].set_index("subject").sort_index()
    t7 = cohort[cohort["time_from_treatment_start"] == 7].set_index("subject").sort_index()
    common = t0.index.intersection(t7.index)
    t0 = t0.loc[common]
    t7 = t7.loc[common]

    y = (t0["response"] == "yes").astype(int).to_numpy()
    projects = t0["project"].copy()

    pct_cols = [f"{p}_pct" for p in POPULATION_ORDER]
    clr_cols = [f"{p}_clr" for p in POPULATION_ORDER]
    sex_m = (t0["sex"] == "M").astype(int).rename("sex_m")

    # Note: drop one redundant % column isn't needed with L2-regularized LogisticRegression,
    # keeping all 5 yields symmetric regularized weights across populations.
    feature_sets: dict[str, pd.DataFrame] = {
        "Baseline % only (day 0)": t0[pct_cols].copy(),
        "Baseline % + Aitchison dispersion (day 0)": pd.concat(
            [t0[pct_cols], t0[["aitchison_dist"]]], axis=1
        ),
        "Baseline CLR + total count + dispersion (day 0)": pd.concat(
            [t0[clr_cols + ["total_count", "aitchison_dist", "age"]], sex_m], axis=1
        ),
        "Early on-treatment (day 0 + day 7 + deltas)": pd.concat(
            [
                t0[clr_cols + ["total_count", "aitchison_dist"]].add_prefix("t0_"),
                t7[clr_cols + ["total_count", "aitchison_dist"]].add_prefix("t7_"),
                (t7[clr_cols] - t0[clr_cols]).add_prefix("d7_"),
                (t7["total_count"] - t0["total_count"]).rename("d7_total"),
                t0[["age"]],
                sex_m,
            ],
            axis=1,
        ),
    }
    return t0, y, projects, feature_sets


def run_response_modeling(
    wide_all_df: pd.DataFrame,
    *,
    condition: str = "melanoma",
    treatment: str = "miraclib",
    sample_type: str = "PBMC",
    n_splits: int = 5,
) -> dict[str, Any]:
    """Evaluate baseline vs early on-treatment predictors via subject-level CV and LOPO."""
    t0, y, projects, feature_sets = build_subject_feature_sets(
        wide_all_df,
        condition=condition,
        treatment=treatment,
        sample_type=sample_type,
    )

    min_class = int(min(np.sum(y == 0), np.sum(y == 1)))
    effective_splits = max(2, min(n_splits, min_class))
    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)
    summary_rows: list[dict[str, Any]] = []
    roc_curves: dict[str, dict[str, list[float]]] = {}
    oof_probs_lr: dict[str, np.ndarray] = {}

    for model_name, X in feature_sets.items():
        probs_lr = cross_val_predict(_make_logistic(), X, y, cv=cv, method="predict_proba")[:, 1]
        probs_rf = cross_val_predict(_make_rf(), X, y, cv=cv, method="predict_proba")[:, 1]
        oof_probs_lr[model_name] = probs_lr

        auc_lr = float(roc_auc_score(y, probs_lr))
        ci_low_lr, ci_high_lr = _bootstrap_auc_ci(y, probs_lr, n_boot=1000)
        auc_rf = float(roc_auc_score(y, probs_rf))
        ci_low_rf, ci_high_rf = _bootstrap_auc_ci(y, probs_rf, n_boot=1000)

        fpr, tpr, _ = roc_curve(y, probs_lr)
        roc_curves[model_name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": auc_lr,
        }

        summary_rows.append(
            {
                "feature_set": model_name,
                "n_subjects": int(len(y)),
                "n_features": int(X.shape[1]),
                "lr_roc_auc": auc_lr,
                "lr_auc_ci_low": ci_low_lr,
                "lr_auc_ci_high": ci_high_lr,
                "lr_pr_auc": float(average_precision_score(y, probs_lr)),
                "lr_brier": float(brier_score_loss(y, probs_lr)),
                "rf_roc_auc": auc_rf,
                "rf_auc_ci_low": ci_low_rf,
                "rf_auc_ci_high": ci_high_rf,
                "rf_brier": float(brier_score_loss(y, probs_rf)),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    # Paired bootstrap comparison against the naive "Baseline % only" model
    baseline_name = "Baseline % only (day 0)"
    p_vs_base: list[float] = []
    delta_vs_base: list[float] = []
    for model_name in summary_df["feature_set"]:
        if model_name == baseline_name:
            delta_vs_base.append(0.0)
            p_vs_base.append(1.0)
        else:
            delta, p_val = _paired_bootstrap_delta_auc(
                y, oof_probs_lr[baseline_name], oof_probs_lr[model_name], n_boot=1000
            )
            delta_vs_base.append(delta)
            p_vs_base.append(p_val)
    summary_df["delta_auc_vs_baseline_pct"] = delta_vs_base
    summary_df["p_vs_baseline_pct"] = p_vs_base

    # Feature importance (standardized LR coefficients + permutation AUC drop) for key models
    importance_frames: dict[str, pd.DataFrame] = {}
    for key_model in (
        "Baseline CLR + total count + dispersion (day 0)",
        "Early on-treatment (day 0 + day 7 + deltas)",
    ):
        X = feature_sets[key_model]
        pipe = _make_logistic().fit(X, y)
        coefs = pipe.named_steps["clf"].coef_[0]
        perm = permutation_importance(
            pipe, X, y, scoring="roc_auc", n_repeats=25, random_state=42
        )
        imp_df = pd.DataFrame(
            {
                "feature": X.columns,
                "label": [_pretty_feature_name(c) for c in X.columns],
                "std_log_odds": coefs,
                "odds_ratio_per_sd": np.exp(coefs),
                "perm_auc_importance": perm.importances_mean,
                "perm_auc_sd": perm.importances_std,
            }
        ).sort_values("std_log_odds", key=np.abs, ascending=False)
        importance_frames[key_model] = imp_df.reset_index(drop=True)

    # Leave-One-Project-Out (external site generalization: prj1 <-> prj3)
    lopo_rows: list[dict[str, Any]] = []
    unique_projects = sorted(projects.unique())
    if len(unique_projects) >= 2:
        for test_proj in unique_projects:
            test_mask = (projects == test_proj).to_numpy()
            train_mask = ~test_mask
            train_label = ", ".join(p for p in unique_projects if p != test_proj)
            for model_name, X in feature_sets.items():
                X_arr = X.to_numpy()
                lr_fit = _make_logistic().fit(X_arr[train_mask], y[train_mask])
                probs_ext = lr_fit.predict_proba(X_arr[test_mask])[:, 1]
                rf_fit = _make_rf().fit(X_arr[train_mask], y[train_mask])
                probs_rf_ext = rf_fit.predict_proba(X_arr[test_mask])[:, 1]
                lopo_rows.append(
                    {
                        "train_projects": train_label,
                        "test_project": test_proj,
                        "n_train": int(train_mask.sum()),
                        "n_test": int(test_mask.sum()),
                        "feature_set": model_name,
                        "lr_roc_auc": float(roc_auc_score(y[test_mask], probs_ext)),
                        "rf_roc_auc": float(roc_auc_score(y[test_mask], probs_rf_ext)),
                    }
                )
    lopo_df = pd.DataFrame(lopo_rows)

    from analysis.stats import compute_prospective_trial_power

    cohort_for_power = wide_all_df[
        (wide_all_df["condition"] == condition)
        & (wide_all_df["treatment"] == treatment)
        & (wide_all_df["sample_type"] == sample_type)
        & (wide_all_df["response"].isin(["yes", "no"]))
    ]
    early_key = "Early on-treatment (day 0 + day 7 + deltas)"
    power_df = compute_prospective_trial_power(
        cohort_for_power,
        composite_oof_scores=oof_probs_lr.get(early_key),
        composite_labels=y,
    )

    return {
        "cv_summary": summary_df,
        "roc_curves": roc_curves,
        "feature_importance": importance_frames,
        "lopo_validation": lopo_df,
        "prospective_power": power_df,
        "n_subjects": int(len(t0)),
    }
