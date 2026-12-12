"""Biostatistical, longitudinal, and compositional analyses for immune cell profiling.

Covers:
- Part 3 pooled comparison (Mann-Whitney U, Welch's t, Levene variance test,
  Cliff's delta, Hedges' g, Benjamini-Hochberg FDR).
- Repeated-measures sensitivity checks: subject-level aggregation, empirical
  within-subject ICC, and subject-clustered longitudinal interaction models
  (response x timepoint adjusted for age, sex, and project).
- Compositional data analysis (Centered Log-Ratio transform, Aitchison distance
  from the healthy reference centroid, and total immune cellularity masking).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from load_data import POPULATION_COLUMNS, POPULATIONS

POPULATION_DISPLAY: dict[str, str] = {p[0]: p[1] for p in POPULATIONS}
POPULATION_ORDER: list[str] = list(POPULATION_COLUMNS)


def _cliffs_delta(x: np.ndarray, y: np.ndarray, u_stat: float) -> float:
    """Compute exact Cliff's delta (rank-biserial correlation) from Mann-Whitney U."""
    denom = len(x) * len(y)
    if denom == 0:
        return float("nan")
    return float(2.0 * u_stat / denom - 1.0)


def _hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    """Bias-corrected standardized mean difference (Hedges' g)."""
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return float("nan")
    vx = np.var(x, ddof=1)
    vy = np.var(y, ddof=1)
    pooled_sd = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if pooled_sd == 0:
        return 0.0
    d = (np.mean(x) - np.mean(y)) / pooled_sd
    correction = 1.0 - 3.0 / (4.0 * (nx + ny) - 9.0)
    return float(d * correction)


def _safe_fdr(p_values: pd.Series) -> np.ndarray:
    arr = p_values.to_numpy(dtype=float)
    valid = ~np.isnan(arr)
    out = np.full_like(arr, np.nan)
    if valid.sum() > 0:
        out[valid] = multipletests(arr[valid], method="fdr_bh")[1]
    return out


def add_compositional_features(
    wide_df: pd.DataFrame,
    healthy_reference_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add CLR coordinates and Aitchison distance from healthy same-sample-type centroid.

    If ``healthy_reference_df`` is omitted, healthy rows within ``wide_df`` are used;
    if none exist, the cohort centroid itself is used as fallback.
    """
    df = wide_df.copy()
    count_cols = [f"{p}_count" for p in POPULATION_ORDER]
    counts = df[count_cols].to_numpy(dtype=float)

    # Guard against zeros in hypothetical future datasets; cell-count.csv is strictly > 0.
    if np.any(counts <= 0):
        counts = np.where(counts <= 0, 0.5, counts)

    log_counts = np.log(counts)
    clr = log_counts - log_counts.mean(axis=1, keepdims=True)
    for idx, pop in enumerate(POPULATION_ORDER):
        df[f"{pop}_clr"] = clr[:, idx]

    ref_source = healthy_reference_df if healthy_reference_df is not None else df
    ref_counts = ref_source[count_cols].to_numpy(dtype=float)
    if np.any(ref_counts <= 0):
        ref_counts = np.where(ref_counts <= 0, 0.5, ref_counts)
    ref_log = np.log(ref_counts)
    ref_clr = ref_log - ref_log.mean(axis=1, keepdims=True)

    ref_meta = ref_source[["condition", "sample_type"]].reset_index(drop=True)
    centroids: dict[str, np.ndarray] = {}
    for st in df["sample_type"].unique():
        mask = (ref_meta["condition"] == "healthy") & (ref_meta["sample_type"] == st)
        if mask.sum() > 0:
            centroids[st] = ref_clr[mask.to_numpy()].mean(axis=0)
        else:
            st_mask = (df["sample_type"] == st).to_numpy()
            centroids[st] = clr[st_mask].mean(axis=0)

    distances = np.empty(len(df), dtype=float)
    for st, centroid in centroids.items():
        mask = (df["sample_type"] == st).to_numpy()
        distances[mask] = np.linalg.norm(clr[mask] - centroid, axis=1)

    df["aitchison_dist"] = distances
    df["cd4_cd8_log_ratio"] = np.log(df["cd4_t_cell_count"] / df["cd8_t_cell_count"])
    df["lymphoid_myeloid_log_ratio"] = np.log(
        (df["b_cell_count"] + df["cd8_t_cell_count"] + df["cd4_t_cell_count"] + df["nk_cell_count"])
        / df["monocyte_count"]
    )
    return df


def _compare_two_groups(
    yes_vals: np.ndarray,
    no_vals: np.ndarray,
) -> dict[str, float]:
    u_stat, p_mwu = stats.mannwhitneyu(yes_vals, no_vals, alternative="two-sided")
    t_stat, p_welch = stats.ttest_ind(yes_vals, no_vals, equal_var=False)
    lev_stat, p_levene = stats.levene(yes_vals, no_vals, center="median")
    sd_yes = float(np.std(yes_vals, ddof=1)) if len(yes_vals) > 1 else float("nan")
    sd_no = float(np.std(no_vals, ddof=1)) if len(no_vals) > 1 else float("nan")
    sd_ratio = float(sd_yes / sd_no) if (sd_no and not np.isnan(sd_no)) else float("nan")
    return {
        "mean_yes": float(np.mean(yes_vals)),
        "sd_yes": sd_yes,
        "median_yes": float(np.median(yes_vals)),
        "iqr_yes": float(np.percentile(yes_vals, 75) - np.percentile(yes_vals, 25)),
        "mean_no": float(np.mean(no_vals)),
        "sd_no": sd_no,
        "median_no": float(np.median(no_vals)),
        "iqr_no": float(np.percentile(no_vals, 75) - np.percentile(no_vals, 25)),
        "diff_mean": float(np.mean(yes_vals) - np.mean(no_vals)),
        "diff_median": float(np.median(yes_vals) - np.median(no_vals)),
        "sd_ratio": sd_ratio,
        "u_stat": float(u_stat),
        "p_mwu": float(p_mwu),
        "t_stat": float(t_stat),
        "p_welch": float(p_welch),
        "levene_stat": float(lev_stat),
        "p_levene": float(p_levene),
        "cliffs_delta": _cliffs_delta(yes_vals, no_vals, float(u_stat)),
        "hedges_g": _hedges_g(yes_vals, no_vals),
    }


def compare_responders_pooled(
    enriched_df: pd.DataFrame,
    value_col: str = "percentage",
) -> pd.DataFrame:
    """Compare responder vs non-responder distributions across all samples (Part 3 core)."""
    df = enriched_df[enriched_df["response"].isin(["yes", "no"])]
    rows: list[dict[str, Any]] = []

    for pop in POPULATION_ORDER:
        sub = df[df["population"] == pop]
        yes_sub = sub[sub["response"] == "yes"]
        no_sub = sub[sub["response"] == "no"]
        if yes_sub.empty or no_sub.empty:
            continue

        metrics = _compare_two_groups(
            yes_sub[value_col].to_numpy(dtype=float),
            no_sub[value_col].to_numpy(dtype=float),
        )
        rows.append(
            {
                "population": pop,
                "display_name": POPULATION_DISPLAY[pop],
                "n_samples_yes": int(len(yes_sub)),
                "n_samples_no": int(len(no_sub)),
                "n_subjects_yes": int(yes_sub["subject"].nunique()),
                "n_subjects_no": int(no_sub["subject"].nunique()),
                **metrics,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["q_mwu"] = _safe_fdr(out["p_mwu"])
    out["q_welch"] = _safe_fdr(out["p_welch"])
    out["q_levene"] = _safe_fdr(out["p_levene"])
    out["sig_welch_fdr"] = out["q_welch"] < 0.05
    out["sig_mwu_fdr"] = out["q_mwu"] < 0.05
    out["sig_levene_fdr"] = out["q_levene"] < 0.05
    return out


def compare_responders_subject_level(
    enriched_df: pd.DataFrame,
    value_col: str = "percentage",
) -> pd.DataFrame:
    """Aggregate repeated draws to one per-subject mean before testing (avoids pseudoreplication)."""
    df = enriched_df[enriched_df["response"].isin(["yes", "no"])]
    subj_df = df.groupby(["subject", "response", "population"], as_index=False)[value_col].mean()

    rows: list[dict[str, Any]] = []
    for pop in POPULATION_ORDER:
        sub = subj_df[subj_df["population"] == pop]
        yes_vals = sub[sub["response"] == "yes"][value_col].to_numpy(dtype=float)
        no_vals = sub[sub["response"] == "no"][value_col].to_numpy(dtype=float)
        if len(yes_vals) == 0 or len(no_vals) == 0:
            continue
        metrics = _compare_two_groups(yes_vals, no_vals)
        rows.append(
            {
                "population": pop,
                "display_name": POPULATION_DISPLAY[pop],
                "n_subjects_yes": int(len(yes_vals)),
                "n_subjects_no": int(len(no_vals)),
                **metrics,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["q_mwu"] = _safe_fdr(out["p_mwu"])
    out["q_welch"] = _safe_fdr(out["p_welch"])
    out["q_levene"] = _safe_fdr(out["p_levene"])
    return out


def compare_by_timepoint(
    wide_df: pd.DataFrame,
    metric_suffix: str = "pct",
) -> pd.DataFrame:
    """Run responder vs non-responder tests independently at each timepoint (0, 7, 14).

    ``metric_suffix`` can be ``'pct'``, ``'clr'``, or ``'count'``.
    """
    df = wide_df[wide_df["response"].isin(["yes", "no"])]
    frames: list[pd.DataFrame] = []

    for tp in sorted(df["time_from_treatment_start"].unique()):
        tp_df = df[df["time_from_treatment_start"] == tp]
        yes_df = tp_df[tp_df["response"] == "yes"]
        no_df = tp_df[tp_df["response"] == "no"]
        if yes_df.empty or no_df.empty:
            continue

        tp_rows: list[dict[str, Any]] = []
        for pop in POPULATION_ORDER:
            col = f"{pop}_{metric_suffix}"
            metrics = _compare_two_groups(
                yes_df[col].to_numpy(dtype=float),
                no_df[col].to_numpy(dtype=float),
            )
            tp_rows.append(
                {
                    "timepoint": int(tp),
                    "population": pop,
                    "display_name": POPULATION_DISPLAY[pop],
                    "n_yes": int(len(yes_df)),
                    "n_no": int(len(no_df)),
                    **metrics,
                }
            )
        tp_res = pd.DataFrame(tp_rows)
        tp_res["q_mwu"] = _safe_fdr(tp_res["p_mwu"])
        tp_res["q_welch"] = _safe_fdr(tp_res["p_welch"])
        tp_res["q_levene"] = _safe_fdr(tp_res["p_levene"])
        frames.append(tp_res)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def compute_icc_and_correlations(wide_df: pd.DataFrame) -> pd.DataFrame:
    """Measure within-subject correlation across timepoints (r07, r014, one-way ICC).

    Explicitly checking ICC diagnoses whether random-intercept variance is near
    zero (boundary singularity in mixed-effects models) and motivates cluster-
    robust standard errors for longitudinal inference.
    """
    t0 = wide_df[wide_df["time_from_treatment_start"] == 0].set_index("subject")
    t7 = wide_df[wide_df["time_from_treatment_start"] == 7].set_index("subject")
    t14 = wide_df[wide_df["time_from_treatment_start"] == 14].set_index("subject")
    common = t0.index.intersection(t7.index).intersection(t14.index)
    if len(common) < 2:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    targets = [(f"{p}_pct", f"{POPULATION_DISPLAY[p]} (%)") for p in POPULATION_ORDER] + [
        ("total_count", "Total cell count"),
    ]
    for col, label in targets:
        mat = np.column_stack([t0.loc[common, col], t7.loc[common, col], t14.loc[common, col]])
        n_subj, k = mat.shape
        grand_mean = mat.mean()
        subj_means = mat.mean(axis=1)
        ms_between = k * np.sum((subj_means - grand_mean) ** 2) / (n_subj - 1)
        ms_within = np.sum((mat - subj_means[:, None]) ** 2) / (n_subj * (k - 1))
        denom = ms_between + (k - 1) * ms_within
        icc = (ms_between - ms_within) / denom if denom > 0 else 0.0

        rows.append(
            {
                "metric": col,
                "label": label,
                "r_day0_day7": float(np.corrcoef(mat[:, 0], mat[:, 1])[0, 1]),
                "r_day0_day14": float(np.corrcoef(mat[:, 0], mat[:, 2])[0, 1]),
                "r_day7_day14": float(np.corrcoef(mat[:, 1], mat[:, 2])[0, 1]),
                "icc_oneway": float(max(0.0, icc)),
                "icc_raw": float(icc),
            }
        )
    return pd.DataFrame(rows)


def fit_longitudinal_cluster_models(
    wide_df: pd.DataFrame,
    metric_suffix: str = "pct",
) -> pd.DataFrame:
    """Fit covariate-adjusted longitudinal OLS with subject-clustered sandwich SEs.

    Formula: ``y ~ resp * C(timepoint) + age + C(sex) [+ C(project)]``
    Cluster-robust SEs account for repeated measurements per subject without
    suffering from singular random-effect boundaries when within-subject ICC ~ 0.
    """
    df = wide_df[wide_df["response"].isin(["yes", "no"])].copy()
    if df.empty:
        return pd.DataFrame()
    df["resp"] = (df["response"] == "yes").astype(int)
    df["timepoint"] = df["time_from_treatment_start"].astype(int)

    include_project = df["project"].nunique() > 1
    include_sex = df["sex"].nunique() > 1
    followups = sorted(int(tp) for tp in df["timepoint"].unique() if int(tp) > 0)

    cov_terms = ["age"]
    if include_sex:
        cov_terms.append("C(sex)")
    if include_project:
        cov_terms.append("C(project)")
    rhs = f"resp * C(timepoint) + {' + '.join(cov_terms)}"

    term_map = [("Baseline responder offset (day 0)", "resp")] + [
        (f"Responder x Day {tp} interaction", f"resp:C(timepoint)[T.{tp}]") for tp in followups
    ]

    rows: list[dict[str, Any]] = []
    for pop in POPULATION_ORDER:
        col = f"{pop}_{metric_suffix}"
        fit = smf.ols(f"{col} ~ {rhs}", data=df).fit(
            cov_type="cluster",
            cov_kwds={"groups": df["subject"]},
        )
        ci = fit.conf_int()

        for label, term in term_map:
            if term not in fit.params:
                continue
            rows.append(
                {
                    "population": pop,
                    "display_name": POPULATION_DISPLAY[pop],
                    "term": term,
                    "term_label": label,
                    "coef": float(fit.params[term]),
                    "se_cluster": float(fit.bse[term]),
                    "ci_low": float(ci.loc[term, 0]),
                    "ci_high": float(ci.loc[term, 1]),
                    "p_value": float(fit.pvalues[term]),
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_value"] = out.groupby("term")["p_value"].transform(_safe_fdr)
    return out


def _safe_wilcoxon(vals: np.ndarray) -> float:
    if len(vals) == 0 or np.all(vals == 0):
        return 1.0
    _, p_val = stats.wilcoxon(vals)
    return float(p_val)


def compute_within_subject_deltas(wide_df: pd.DataFrame) -> pd.DataFrame:
    """Compute paired within-subject changes from baseline (Day k - Day 0)."""
    df = wide_df[wide_df["response"].isin(["yes", "no"])]
    t0 = df[df["time_from_treatment_start"] == 0].set_index("subject")
    followups = sorted(int(tp) for tp in df["time_from_treatment_start"].unique() if int(tp) > 0)
    rows: list[dict[str, Any]] = []

    for tp in followups:
        tk = df[df["time_from_treatment_start"] == tp].set_index("subject")
        common = t0.index.intersection(tk.index)
        if len(common) < 2:
            continue
        resp_mask = (t0.loc[common, "response"] == "yes").to_numpy()
        if resp_mask.sum() == 0 or (~resp_mask).sum() == 0:
            continue

        for pop in POPULATION_ORDER:
            for suffix, unit in (("pct", "%"), ("clr", "CLR")):
                col = f"{pop}_{suffix}"
                if col not in t0.columns:
                    continue
                delta = (tk.loc[common, col] - t0.loc[common, col]).to_numpy(dtype=float)
                y_d = delta[resp_mask]
                n_d = delta[~resp_mask]
                _, p_between_mwu = stats.mannwhitneyu(y_d, n_d, alternative="two-sided")
                _, p_between_t = stats.ttest_ind(y_d, n_d, equal_var=False)
                rows.append(
                    {
                        "delta_window": f"Day {tp} - Day 0",
                        "population": pop,
                        "display_name": POPULATION_DISPLAY[pop],
                        "scale": unit,
                        "mean_delta_yes": float(y_d.mean()),
                        "mean_delta_no": float(n_d.mean()),
                        "diff_in_diff": float(y_d.mean() - n_d.mean()),
                        "p_diff_mwu": float(p_between_mwu),
                        "p_diff_welch": float(p_between_t),
                        "p_within_yes_wilcoxon": _safe_wilcoxon(y_d),
                        "p_within_no_wilcoxon": _safe_wilcoxon(n_d),
                    }
                )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_diff_welch"] = out.groupby(["delta_window", "scale"])["p_diff_welch"].transform(
            _safe_fdr
        )
    return out


def analyze_cellularity_and_dispersion(wide_all_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Quantify total-cellularity masking and Aitchison dispersion across timepoints and cohorts."""
    df = wide_all_df if "aitchison_dist" in wide_all_df.columns else add_compositional_features(wide_all_df)

    # 1. Melanoma PBMC miraclib across timepoints (total_count + aitchison_dist)
    focus = df[
        (df["condition"] == "melanoma")
        & (df["sample_type"] == "PBMC")
        & (df["treatment"] == "miraclib")
    ]
    tp_rows: list[dict[str, Any]] = []
    for tp in sorted(focus["time_from_treatment_start"].unique()):
        sub = focus[focus["time_from_treatment_start"] == tp]
        for col, label in (
            ("total_count", "Total immune cell count"),
            ("aitchison_dist", "Aitchison distance from healthy centroid"),
            ("cd4_cd8_log_ratio", "log(CD4 / CD8)"),
        ):
            y = sub[sub["response"] == "yes"][col].to_numpy(dtype=float)
            n = sub[sub["response"] == "no"][col].to_numpy(dtype=float)
            m = _compare_two_groups(y, n)
            # ROC-AUC of single univariate feature (equivalent to U / (n_y * n_n))
            auc = m["u_stat"] / (len(y) * len(n))
            tp_rows.append(
                {
                    "timepoint": int(tp),
                    "feature": col,
                    "label": label,
                    "n_yes": int(len(y)),
                    "n_no": int(len(n)),
                    "univariate_auc": float(auc),
                    **m,
                }
            )
    by_tp_df = pd.DataFrame(tp_rows)

    # 2. Cross-cohort baseline specificity matrix (condition x sample_type x treatment at t=0)
    cohort_rows: list[dict[str, Any]] = []
    t0 = df[df["time_from_treatment_start"] == 0]
    for cond in ("melanoma", "carcinoma"):
        for st in ("PBMC", "WB"):
            for tr in ("miraclib", "phauximab"):
                sub = t0[
                    (t0["condition"] == cond)
                    & (t0["sample_type"] == st)
                    & (t0["treatment"] == tr)
                    & (t0["response"].isin(["yes", "no"]))
                ]
                if sub.empty:
                    continue
                yes_s = sub[sub["response"] == "yes"]
                no_s = sub[sub["response"] == "no"]

                m_tot = _compare_two_groups(
                    yes_s["total_count"].to_numpy(dtype=float),
                    no_s["total_count"].to_numpy(dtype=float),
                )
                m_dist = _compare_two_groups(
                    yes_s["aitchison_dist"].to_numpy(dtype=float),
                    no_s["aitchison_dist"].to_numpy(dtype=float),
                )
                cohort_rows.append(
                    {
                        "condition": cond,
                        "sample_type": st,
                        "treatment": tr,
                        "n_yes": int(len(yes_s)),
                        "n_no": int(len(no_s)),
                        "total_mean_yes": m_tot["mean_yes"],
                        "total_mean_no": m_tot["mean_no"],
                        "total_p_mwu": m_tot["p_mwu"],
                        "total_auc": m_tot["u_stat"] / (len(yes_s) * len(no_s)),
                        "aitchison_mean_yes": m_dist["mean_yes"],
                        "aitchison_mean_no": m_dist["mean_no"],
                        "aitchison_p_mwu": m_dist["p_mwu"],
                        "aitchison_auc": m_dist["u_stat"] / (len(yes_s) * len(no_s)),
                    }
                )
    cross_cohort_df = pd.DataFrame(cohort_rows)
    if not cross_cohort_df.empty:
        cross_cohort_df["total_q_mwu"] = _safe_fdr(cross_cohort_df["total_p_mwu"])
        cross_cohort_df["aitchison_q_mwu"] = _safe_fdr(cross_cohort_df["aitchison_p_mwu"])

    # Healthy reference stats for visual context
    healthy_ref = (
        df[df["condition"] == "healthy"]
        .groupby("sample_type", as_index=False)
        .agg(
            n_samples=("sample", "count"),
            mean_total_count=("total_count", "mean"),
            mean_aitchison_dist=("aitchison_dist", "mean"),
        )
    )

    return {
        "melanoma_miraclib_by_timepoint": by_tp_df,
        "cross_cohort_baseline": cross_cohort_df,
        "healthy_reference": healthy_ref,
    }


def analyze_site_and_matrix_qc(wide_all_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Evaluate inter-site batch drift (prj1 vs prj3) and matrix concordance (PBMC vs WB).

    Uses untreated healthy controls at Day 0 so biological disease/drug effects do not
    confound assay-level site or preservation comparisons.
    """
    df = (
        wide_all_df
        if "aitchison_dist" in wide_all_df.columns
        else add_compositional_features(wide_all_df)
    )
    h0 = df[(df["condition"] == "healthy") & (df["time_from_treatment_start"] == 0)]

    metrics = [(f"{p}_pct", f"{POPULATION_DISPLAY[p]} (%)") for p in POPULATION_ORDER] + [
        ("total_count", "Total cell count"),
        ("aitchison_dist", "Aitchison distance"),
    ]

    def _run_pair(
        grp_a: pd.DataFrame,
        grp_b: pd.DataFrame,
        label_a: str,
        label_b: str,
    ) -> pd.DataFrame:
        if grp_a.empty or grp_b.empty:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        for col, label in metrics:
            a = grp_a[col].to_numpy(dtype=float)
            b = grp_b[col].to_numpy(dtype=float)
            _, p_welch = stats.ttest_ind(a, b, equal_var=False)
            _, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append(
                {
                    "metric": col,
                    "label": label,
                    "group_a": label_a,
                    "group_b": label_b,
                    "n_a": int(len(a)),
                    "n_b": int(len(b)),
                    "mean_a": float(np.mean(a)),
                    "sd_a": float(np.std(a, ddof=1)),
                    "mean_b": float(np.mean(b)),
                    "sd_b": float(np.std(b, ddof=1)),
                    "diff_mean": float(np.mean(a) - np.mean(b)),
                    "hedges_g": _hedges_g(a, b),
                    "p_welch": float(p_welch),
                    "p_mwu": float(p_mwu),
                }
            )
        out = pd.DataFrame(rows)
        out["q_welch"] = _safe_fdr(out["p_welch"])
        out["q_mwu"] = _safe_fdr(out["p_mwu"])
        return out

    site_pbmc_df = _run_pair(
        h0[(h0["sample_type"] == "PBMC") & (h0["project"] == "prj1")],
        h0[(h0["sample_type"] == "PBMC") & (h0["project"] == "prj3")],
        "prj1 (PBMC)",
        "prj3 (PBMC)",
    )
    matrix_df = _run_pair(
        h0[h0["sample_type"] == "PBMC"],
        h0[h0["sample_type"] == "WB"],
        "PBMC (prj1, prj3)",
        "WB (prj2)",
    )
    return {
        "site_pbmc_qc": site_pbmc_df,
        "matrix_concordance": matrix_df,
    }


def compute_prospective_trial_power(
    wide_cohort_df: pd.DataFrame,
    *,
    composite_oof_scores: np.ndarray | None = None,
    composite_labels: np.ndarray | None = None,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> pd.DataFrame:
    """Translate observed biomarker effect sizes into prospective Phase 2 trial sizing.

    Computes two-sample standardized effect size (|Cohen's d|), required subjects per
    arm for 80% power at two-sided alpha = 0.05, and achieved power at typical early-
    phase cohort sizes (n = 30 and n = 50 per arm).
    """
    from statsmodels.stats.power import TTestIndPower

    df = (
        wide_cohort_df
        if "aitchison_dist" in wide_cohort_df.columns
        else add_compositional_features(wide_cohort_df)
    )
    t0 = df[df["time_from_treatment_start"] == 0]
    t7 = df[df["time_from_treatment_start"] == 7]
    power_calc = TTestIndPower()

    def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = len(a), len(b)
        if na < 2 or nb < 2:
            return 0.0
        pooled_var = ((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (
            na + nb - 2
        )
        if pooled_var <= 0:
            return 0.0
        return float(abs(np.mean(a) - np.mean(b)) / np.sqrt(pooled_var))

    def _size_row(name: str, timing: str, a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        d = _cohens_d(a, b)
        if d >= 0.02:
            n_arm = int(np.ceil(power_calc.solve_power(effect_size=d, power=target_power, alpha=alpha)))
        else:
            n_arm = None
        p30 = float(power_calc.solve_power(effect_size=d, nobs1=30, alpha=alpha))
        p50 = float(power_calc.solve_power(effect_size=d, nobs1=50, alpha=alpha))
        feasibility = (
            "Phase 1b/2 feasible"
            if (n_arm is not None and n_arm <= 50)
            else ("Phase 2b/3 sized" if (n_arm is not None and n_arm <= 200) else "Underpowered standalone")
        )
        return {
            "biomarker": name,
            "timing": timing,
            "cohens_d": d,
            "n_per_arm_80pct": n_arm,
            "power_n30_per_arm": p30,
            "power_n50_per_arm": p50,
            "feasibility": feasibility,
        }

    candidates = [
        ("CD4+ T cell % (baseline)", "Day 0", t0, "cd4_t_cell_pct"),
        ("CD4+ T cell % (early on-tx)", "Day 7", t7, "cd4_t_cell_pct"),
        ("Aitchison dispersion", "Day 0", t0, "aitchison_dist"),
        ("Total immune cell count", "Day 0", t0, "total_count"),
    ]
    rows: list[dict[str, Any]] = []
    for name, timing, sub, col in candidates:
        y = sub[sub["response"] == "yes"][col].to_numpy(dtype=float)
        n = sub[sub["response"] == "no"][col].to_numpy(dtype=float)
        if len(y) >= 2 and len(n) >= 2:
            rows.append(_size_row(name, timing, y, n))

    if composite_oof_scores is not None and composite_labels is not None:
        clipped = np.clip(composite_oof_scores, 1e-4, 1.0 - 1e-4)
        log_odds = np.log(clipped / (1.0 - clipped))
        y_sc = log_odds[composite_labels == 1]
        n_sc = log_odds[composite_labels == 0]
        if len(y_sc) >= 2 and len(n_sc) >= 2:
            rows.append(
                _size_row("Composite OOF score (D0 + D7)", "Day 0 + Day 7", y_sc, n_sc)
            )

    return pd.DataFrame(rows)

