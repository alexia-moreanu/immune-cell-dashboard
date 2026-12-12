#!/usr/bin/env python3
"""End-to-end data pipeline invoked by `make pipeline`.

Runs sequentially with zero manual intervention:
  1. Part 1: Builds SQLite database `clinical_trial.db` via `load_data.py`.
  2. Part 2: Exports per-sample immune population frequency summary table.
  3. Part 3: Computes pooled, subject-level, timepoint-stratified, and
     cluster-robust longitudinal responder vs non-responder statistics + plots.
  4. Part 4: Executes baseline melanoma PBMC miraclib subset queries and
     melanoma male responder B-cell baseline summary.
  5. Extended: Computes compositional (CLR / Aitchison dispersion) vs total
     cellularity analyses and leakage-free subject-level predictive models.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analysis.figures import (
    save_cellularity_and_dispersion_plot,
    save_longitudinal_trajectories,
    save_part3_boxplot,
    save_roc_comparison_plot,
)
from analysis.modeling import run_response_modeling
from analysis.queries import (
    get_enriched_frequencies,
    get_part4_baseline_subset,
    get_sample_wide,
    get_study_design_matrix,
    get_summary_frequencies,
)
from analysis.report import build_clinical_summary_markdown
from analysis.stats import (
    add_compositional_features,
    analyze_cellularity_and_dispersion,
    analyze_site_and_matrix_qc,
    compare_by_timepoint,
    compare_responders_pooled,
    compare_responders_subject_level,
    compute_icc_and_correlations,
    compute_within_subject_deltas,
    fit_longitudinal_cluster_models,
)
from load_data import DEFAULT_CSV_PATH, DEFAULT_DB_PATH, ROOT_DIR, load_database

OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"


def _df_to_records(df) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records"))


def run_all(
    csv_path: Path = DEFAULT_CSV_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Execute Parts 1-4 and extended biostatistical/ML analyses sequentially."""
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Part 1: Relational SQLite ingestion
    print("[1/5] Loading CSV into normalized SQLite schema...")
    db_counts = load_database(csv_path=csv_path, db_path=db_path)
    print(
        f"      Created {db_path.name}: {db_counts['projects']} projects, "
        f"{db_counts['subjects']} subjects, {db_counts['samples']} samples, "
        f"{db_counts['cell_counts']} cell count rows."
    )

    # Part 2: Initial Analysis - Data Overview
    print("[2/5] Exporting Part 2 per-sample relative frequency table & assay QC...")
    summary_df = get_summary_frequencies(db_path)
    summary_df.to_csv(output_dir / "part2_summary_frequencies.csv", index=False)
    design_df = get_study_design_matrix(db_path)
    design_df.to_csv(output_dir / "study_design_matrix.csv", index=False)
    wide_all = add_compositional_features(get_sample_wide(db_path))
    site_qc = analyze_site_and_matrix_qc(wide_all)
    site_qc["site_pbmc_qc"].to_csv(output_dir / "qc_site_pbmc_batch.csv", index=False)
    site_qc["matrix_concordance"].to_csv(output_dir / "qc_pbmc_vs_wb_concordance.csv", index=False)
    print(f"      Wrote {len(summary_df):,} frequency rows to outputs/part2_summary_frequencies.csv.")

    # Part 3: Statistical Analysis (core + repeated-measures & longitudinal rigor)
    print("[3/5] Running Part 3 statistical & longitudinal analyses...")
    mel_enriched = get_enriched_frequencies(
        db_path,
        condition="melanoma",
        treatment="miraclib",
        sample_type="PBMC",
        require_response=True,
    )
    wide_mel = wide_all[
        (wide_all["condition"] == "melanoma")
        & (wide_all["treatment"] == "miraclib")
        & (wide_all["sample_type"] == "PBMC")
        & (wide_all["response"].isin(["yes", "no"]))
    ].copy()

    pooled_stats = compare_responders_pooled(mel_enriched, value_col="percentage")
    subject_stats = compare_responders_subject_level(mel_enriched, value_col="percentage")
    tp_pct_stats = compare_by_timepoint(wide_mel, metric_suffix="pct")
    tp_clr_stats = compare_by_timepoint(wide_mel, metric_suffix="clr")
    tp_cnt_stats = compare_by_timepoint(wide_mel, metric_suffix="count")
    icc_df = compute_icc_and_correlations(wide_mel)
    cluster_models = fit_longitudinal_cluster_models(wide_mel, metric_suffix="pct")
    delta_stats = compute_within_subject_deltas(wide_mel)

    pooled_stats.to_csv(output_dir / "part3_pooled_statistics.csv", index=False)
    subject_stats.to_csv(output_dir / "part3_subject_level_statistics.csv", index=False)
    tp_pct_stats.to_csv(output_dir / "part3_by_timepoint_pct.csv", index=False)
    tp_clr_stats.to_csv(output_dir / "part3_by_timepoint_clr.csv", index=False)
    tp_cnt_stats.to_csv(output_dir / "part3_by_timepoint_count.csv", index=False)
    icc_df.to_csv(output_dir / "longitudinal_icc.csv", index=False)
    cluster_models.to_csv(output_dir / "longitudinal_cluster_models.csv", index=False)
    delta_stats.to_csv(output_dir / "longitudinal_within_subject_deltas.csv", index=False)

    save_part3_boxplot(mel_enriched, pooled_stats, figures_dir / "part3_responder_boxplot.png")
    save_longitudinal_trajectories(wide_mel, figures_dir / "longitudinal_trajectories.png")

    sig_pops = pooled_stats[pooled_stats["sig_welch_fdr"]]["population"].tolist()
    print(f"      Pooled FDR-significant populations (Welch q < 0.05): {sig_pops}")

    # Part 4: Baseline Subset Analysis
    print("[4/5] Running Part 4 baseline subset SQL queries...")
    part4 = get_part4_baseline_subset(db_path)
    part4["samples"].to_csv(output_dir / "part4_baseline_samples.csv", index=False)
    part4_payload = {
        "total_baseline_samples": int(len(part4["samples"])),
        "by_project": _df_to_records(part4["by_project"]),
        "by_response": _df_to_records(part4["by_response"]),
        "by_sex": _df_to_records(part4["by_sex"]),
        "melanoma_male_responder_b_cell_t0": part4["melanoma_male_bcell"],
        "melanoma_male_responder_b_cell_breakdown": _df_to_records(
            part4["melanoma_male_bcell_breakdown"]
        ),
    }
    (output_dir / "part4_subset_summary.json").write_text(
        json.dumps(part4_payload, indent=2), encoding="utf-8"
    )
    avg_b = part4["melanoma_male_bcell"]["avg_b_cell_rounded"]
    print(
        f"      Baseline melanoma PBMC miraclib samples: {len(part4['samples'])}. "
        f"Melanoma male responder mean B cells at t=0: {avg_b:.2f}"
    )

    # Extended: Compositional masking, subject-level modeling, Phase 2 power & sponsor brief
    print("[5/5] Running compositional masking, subject-level modeling & sponsor brief...")
    coda = analyze_cellularity_and_dispersion(wide_all)
    coda["melanoma_miraclib_by_timepoint"].to_csv(
        output_dir / "compositional_cellularity_by_timepoint.csv", index=False
    )
    coda["cross_cohort_baseline"].to_csv(
        output_dir / "cross_cohort_baseline_specificity.csv", index=False
    )
    coda["healthy_reference"].to_csv(output_dir / "healthy_reference_summary.csv", index=False)
    save_cellularity_and_dispersion_plot(
        wide_all, figures_dir / "compositional_cellularity_vs_dispersion.png"
    )

    modeling = run_response_modeling(wide_all)
    modeling["cv_summary"].to_csv(output_dir / "modeling_cv_summary.csv", index=False)
    modeling["lopo_validation"].to_csv(output_dir / "modeling_lopo_validation.csv", index=False)
    modeling["prospective_power"].to_csv(output_dir / "modeling_prospective_power.csv", index=False)
    modeling_payload = {
        "n_subjects": modeling["n_subjects"],
        "cv_summary": _df_to_records(modeling["cv_summary"]),
        "roc_curves": modeling["roc_curves"],
        "feature_importance": {
            k: _df_to_records(v) for k, v in modeling["feature_importance"].items()
        },
        "lopo_validation": _df_to_records(modeling["lopo_validation"]),
        "prospective_power": _df_to_records(modeling["prospective_power"]),
    }
    (output_dir / "modeling_results.json").write_text(
        json.dumps(modeling_payload, indent=2), encoding="utf-8"
    )
    save_roc_comparison_plot(modeling, figures_dir / "predictive_roc_curves.png")

    sponsor_md = build_clinical_summary_markdown(
        condition="melanoma",
        treatment="miraclib",
        sample_type="PBMC",
        pooled_stats=pooled_stats,
        subject_stats=subject_stats,
        by_tp_pct=tp_pct_stats,
        coda_by_tp=coda["melanoma_miraclib_by_timepoint"],
        site_qc=site_qc,
        modeling=modeling,
        part4_payload=part4_payload,
    )
    (output_dir / "clinical_summary.md").write_text(sponsor_md, encoding="utf-8")

    print("Pipeline complete. All outputs written to outputs/ (including outputs/clinical_summary.md).")
    return {
        "db_counts": db_counts,
        "pooled_stats": pooled_stats,
        "part4": part4_payload,
        "modeling": modeling_payload,
    }


if __name__ == "__main__":
    run_all()
