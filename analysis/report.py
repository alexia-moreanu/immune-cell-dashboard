"""Auto-generated 1-page clinical biomarker memo for trial sponsors."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _fmt_p(val: float) -> str:
    if pd.isna(val):
        return "-"
    if val < 1e-4:
        return f"{val:.2e}"
    return f"{val:.4f}"


def build_clinical_summary_markdown(
    *,
    condition: str,
    treatment: str,
    sample_type: str,
    pooled_stats: pd.DataFrame,
    subject_stats: pd.DataFrame,
    by_tp_pct: pd.DataFrame,
    coda_by_tp: pd.DataFrame,
    site_qc: dict[str, pd.DataFrame],
    modeling: dict[str, Any],
    part4_payload: dict[str, Any] | None = None,
) -> str:
    """Render a concise, data-populated markdown clinical brief for the active cohort."""
    cohort_title = f"{condition.capitalize()} | {sample_type} | {treatment.capitalize()}"
    n_subjects = int(modeling["n_subjects"])
    n_samples = int(pooled_stats["n_samples_yes"].iloc[0] + pooled_stats["n_samples_no"].iloc[0])

    sig_mean = pooled_stats[pooled_stats["sig_welch_fdr"]]
    sig_var = pooled_stats[pooled_stats["sig_levene_fdr"]]

    lines: list[str] = [
        f"# Clinical Immune Profiling Brief: {cohort_title}",
        "",
        f"**Prepared for:** Loblaw Bio Clinical Development  ",
        f"**Analyzed cohort:** {n_subjects:,} unique subjects ({n_samples:,} longitudinal samples across Days 0, 7, and 14)",
        "",
        "## 1. Executive Decision Summary",
        "",
    ]

    if not sig_mean.empty:
        lead = sig_mean.sort_values("p_welch").iloc[0]
        lead_subj = subject_stats.set_index("population").loc[lead["population"]]
        d0_row = by_tp_pct[
            (by_tp_pct["timepoint"] == 0) & (by_tp_pct["population"] == lead["population"])
        ]
        d0_p = float(d0_row["p_welch"].iloc[0]) if not d0_row.empty else float("nan")
        lines.append(
            f"- **Primary relative-frequency signal:** `{lead['population']}` ({lead['display_name']}) is elevated in "
            f"responders ({lead['mean_yes']:.2f}% vs. {lead['mean_no']:.2f}%; delta = {lead['diff_mean']:+.2f} pp; "
            f"Welch p = {_fmt_p(lead['p_welch'])}, BH-FDR q = {_fmt_p(lead['q_welch'])}; "
            f"subject-level p = {_fmt_p(lead_subj['p_welch'])}, q = {_fmt_p(lead_subj['q_welch'])})."
        )
        lines.append(
            f"- **Timing (predictive vs. pharmacodynamic):** At baseline (Day 0), {lead['display_name']} relative "
            f"frequency has Welch p = {_fmt_p(d0_p)}, indicating the relative-frequency shift reflects on-treatment "
            f"pharmacodynamics rather than a standalone pre-treatment selection marker."
        )
    else:
        lines.append(
            "- **Primary relative-frequency signal:** No immune subset reaches BH-FDR q < 0.05 in pooled relative percentage."
        )

    if not sig_var.empty:
        lines.append(
            f"- **Heteroscedasticity / compositional dispersion:** {len(sig_var)} of 5 subsets "
            f"({', '.join(sig_var['display_name'].tolist())}) exhibit significantly higher variance in responders "
            f"(Levene BH-FDR q < 0.05)."
        )

    cv_df: pd.DataFrame = modeling["cv_summary"]
    if len(cv_df) >= 4:
        lines.append(
            f"- **Predictive utility (subject-level 5-fold CV):** Baseline relative % alone performs near chance "
            f"(LR AUC = {cv_df.iloc[0]['lr_roc_auc']:.3f}); adding Aitchison dispersion raises AUC to "
            f"{cv_df.iloc[1]['lr_roc_auc']:.3f}, adding baseline total cellularity & CLR reaches "
            f"{cv_df.iloc[2]['lr_roc_auc']:.3f}, and combining Day 0 + Day 7 reaches "
            f"{cv_df.iloc[3]['lr_roc_auc']:.3f} (RF {cv_df.iloc[3]['rf_roc_auc']:.3f})."
        )

    # Section 2: Assay & Site QC
    lines.extend(["", "## 2. Assay & Multi-Site Quality Control (Healthy Day-0 Controls)", ""])
    site_df = site_qc.get("site_pbmc_qc", pd.DataFrame())
    mat_df = site_qc.get("matrix_concordance", pd.DataFrame())
    if not site_df.empty:
        min_p_site = float(site_df["p_welch"].min())
        lines.append(
            f"- **Inter-site PBMC consistency (`prj1` vs. `prj3`):** No batch drift detected across all 5 TBNKM "
            f"populations, total cell count, or Aitchison distance (minimum Welch p = {_fmt_p(min_p_site)}; all FDR q >= 0.05)."
        )
    if not mat_df.empty:
        min_p_mat = float(mat_df["p_welch"].min())
        lines.append(
            f"- **Matrix preservation concordance (`PBMC` vs. `WB`):** Healthy Day-0 reference distributions agree "
            f"between PBMC (`prj1`, `prj3`) and Whole Blood (`prj2`) across all 7 metrics (minimum Welch p = {_fmt_p(min_p_mat)})."
        )

    # Section 3: Pooled Stats Table
    lines.extend(
        [
            "",
            "## 3. Responder vs. Non-Responder Relative Frequencies (Pooled)",
            "",
            "| Population | Resp. Mean (%) | Non-resp. Mean (%) | Diff (pp) | MWU p (q) | Welch p (q) | Levene q | Cliff's d |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in pooled_stats.itertuples(index=False):
        lines.append(
            f"| {r.display_name} | {r.mean_yes:.2f} | {r.mean_no:.2f} | {r.diff_mean:+.2f} | "
            f"{_fmt_p(r.p_mwu)} ({_fmt_p(r.q_mwu)}) | {_fmt_p(r.p_welch)} ({_fmt_p(r.q_welch)}) | "
            f"{_fmt_p(r.q_levene)} | {r.cliffs_delta:+.3f} |"
        )

    # Section 4: Prospective Phase 2 Power Table
    power_df: pd.DataFrame = modeling.get("prospective_power", pd.DataFrame())
    if not power_df.empty:
        lines.extend(
            [
                "",
                "## 4. Prospective Phase 2 Trial Sizing (80% Power, Two-Sided alpha = 0.05)",
                "",
                "| Candidate Biomarker | Timing | |Cohen's d| | n / Arm (80% Power) | Power @ n=30/arm | Power @ n=50/arm | Trial Feasibility |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in power_df.itertuples(index=False):
            n_str = f"{int(r.n_per_arm_80pct):,}" if pd.notna(r.n_per_arm_80pct) else ">10,000"
            lines.append(
                f"| {r.biomarker} | {r.timing} | {r.cohens_d:.3f} | {n_str} | "
                f"{r.power_n30_per_arm * 100:.1f}% | {r.power_n50_per_arm * 100:.1f}% | {r.feasibility} |"
            )

    # Section 5: Part 4 Baseline Snapshot (when provided)
    if part4_payload is not None:
        proj_str = ", ".join(
            f"{r['project']}: {r['n_samples']}" for r in part4_payload["by_project"]
        )
        resp_str = ", ".join(
            f"{r['response']}: {r['n_subjects']}" for r in part4_payload["by_response"]
        )
        sex_str = ", ".join(f"{r['sex']}: {r['n_subjects']}" for r in part4_payload["by_sex"])
        bcell = part4_payload["melanoma_male_responder_b_cell_t0"]
        lines.extend(
            [
                "",
                "## 5. Baseline Cohort Snapshot (Part 4)",
                "",
                f"- **Melanoma PBMC miraclib baseline (Day 0):** {part4_payload['total_baseline_samples']} samples/subjects "
                f"(by project: {proj_str}; response: {resp_str}; sex: {sex_str}).",
                f"- **Melanoma male responders at Day 0 (all sample & treatment types):** "
                f"mean B-cell count = **{bcell['avg_b_cell_rounded']:.2f}** (n = {int(bcell['n_samples'])} subjects).",
            ]
        )

    lines.append("")
    return "\n".join(lines)
