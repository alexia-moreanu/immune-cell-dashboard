"""Verification tests for schema integrity, SQL queries, statistics, and modeling."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from analysis.modeling import build_subject_feature_sets
from analysis.queries import (
    get_enriched_frequencies,
    get_part4_baseline_subset,
    get_sample_wide,
    get_summary_frequencies,
)
from analysis.stats import (
    POPULATION_ORDER,
    add_compositional_features,
    compare_responders_pooled,
    compare_responders_subject_level,
)
from load_data import DEFAULT_CSV_PATH, load_database


@pytest.fixture(scope="module")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("db") / "test_trial.db"
    load_database(csv_path=DEFAULT_CSV_PATH, db_path=target)
    return target


def test_schema_counts_and_null_handling(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM subjects").fetchone()[0] == 3500
        assert conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == 10500
        assert conn.execute("SELECT COUNT(*) FROM cell_counts").fetchone()[0] == 52500

        # Healthy subjects must store NULL response rather than empty string
        empty_strings = conn.execute(
            "SELECT COUNT(*) FROM subjects WHERE response = ''"
        ).fetchone()[0]
        healthy_nulls = conn.execute(
            "SELECT COUNT(*) FROM subjects WHERE condition = 'healthy' AND response IS NULL"
        ).fetchone()[0]
        assert empty_strings == 0
        assert healthy_nulls == 474


def test_load_database_is_idempotent(tmp_path: Path) -> None:
    db_file = tmp_path / "idempotent.db"
    first = load_database(csv_path=DEFAULT_CSV_PATH, db_path=db_file)
    second = load_database(csv_path=DEFAULT_CSV_PATH, db_path=db_file)
    assert first == second == {
        "projects": 3,
        "subjects": 3500,
        "samples": 10500,
        "cell_counts": 52500,
    }


def test_load_database_rejects_inconsistent_subject_metadata(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    header = [
        "project", "subject", "condition", "age", "sex", "treatment", "response",
        "sample", "sample_type", "time_from_treatment_start",
        "b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte",
    ]
    rows = [
        ["prj1", "sbj1", "melanoma", "60", "M", "miraclib", "yes", "s1", "PBMC", "0", "10", "20", "30", "15", "25"],
        ["prj1", "sbj1", "carcinoma", "60", "M", "miraclib", "yes", "s2", "PBMC", "7", "10", "20", "30", "15", "25"],
    ]
    with bad_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    with pytest.raises(ValueError, match="Inconsistent subject metadata"):
        load_database(csv_path=bad_csv, db_path=tmp_path / "bad.db")


def test_part2_summary_table_columns_and_simplex_sum(db_path: Path) -> None:
    summary = get_summary_frequencies(db_path)
    assert list(summary.columns) == ["sample", "total_count", "population", "count", "percentage"]
    assert len(summary) == 52500

    per_sample_pct_sum = summary.groupby("sample")["percentage"].sum()
    assert np.allclose(per_sample_pct_sum.to_numpy(), 100.0, atol=1e-9)

    per_sample_count_sum = summary.groupby("sample")["count"].sum()
    per_sample_total = summary.groupby("sample")["total_count"].first()
    assert (per_sample_count_sum == per_sample_total).all()


def test_part3_melanoma_pbmc_miraclib_statistics(db_path: Path) -> None:
    enriched = get_enriched_frequencies(
        db_path,
        condition="melanoma",
        treatment="miraclib",
        sample_type="PBMC",
        require_response=True,
    )
    assert len(enriched) == 1968 * 5
    pooled = compare_responders_pooled(enriched).set_index("population")
    subject = compare_responders_subject_level(enriched).set_index("population")

    assert pooled.loc["cd4_t_cell", "q_welch"] < 0.05
    assert pooled.loc["cd4_t_cell", "diff_mean"] > 0
    assert subject.loc["cd4_t_cell", "q_welch"] < 0.05


def test_part4_baseline_subset_and_b_cell_query(db_path: Path) -> None:
    p4 = get_part4_baseline_subset(db_path)
    assert len(p4["samples"]) == 656

    proj = dict(zip(p4["by_project"]["project"], p4["by_project"]["n_samples"]))
    assert proj == {"prj1": 384, "prj2": 0, "prj3": 272}

    resp = dict(zip(p4["by_response"]["response"], p4["by_response"]["n_subjects"]))
    assert resp == {"yes": 331, "no": 325}

    sex = dict(zip(p4["by_sex"]["sex"], p4["by_sex"]["n_subjects"]))
    assert sex == {"M": 344, "F": 312}

    assert p4["melanoma_male_bcell"]["n_samples"] == 485
    assert p4["melanoma_male_bcell"]["avg_b_cell_rounded"] == pytest.approx(10206.15, abs=1e-6)


def test_clr_centered_and_subject_feature_uniqueness(db_path: Path) -> None:
    wide_all = add_compositional_features(get_sample_wide(db_path))
    clr_sums = wide_all[[f"{p}_clr" for p in POPULATION_ORDER]].sum(axis=1)
    assert np.allclose(clr_sums.to_numpy(), 0.0, atol=1e-10)

    t0, y, projects, feature_sets = build_subject_feature_sets(wide_all)
    assert len(t0) == 656
    assert t0.index.is_unique
    assert len(y) == 656
    assert set(projects.unique()) == {"prj1", "prj3"}
    assert len(feature_sets) == 4


def test_sqlite_integrity_and_foreign_key_checks(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_load_database_handles_utf8_bom_and_rejects_empty_csv(tmp_path: Path) -> None:
    header = (
        "project,subject,condition,age,sex,treatment,response,sample,sample_type,"
        "time_from_treatment_start,b_cell,cd8_t_cell,cd4_t_cell,nk_cell,monocyte\n"
    )
    bom_csv = tmp_path / "bom.csv"
    bom_csv.write_text(
        "\ufeff" + header + "prj1,sbj1,melanoma,60,M,miraclib,yes,s1,PBMC,0,10,20,30,15,25\n",
        encoding="utf-8",
    )
    counts = load_database(csv_path=bom_csv, db_path=tmp_path / "bom.db")
    assert counts["samples"] == 1

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text(header, encoding="utf-8")
    with pytest.raises(ValueError, match="no sample rows"):
        load_database(csv_path=empty_csv, db_path=tmp_path / "empty.db")


def test_single_project_wb_cohort_and_clr_zero_guard(db_path: Path) -> None:
    from analysis.modeling import run_response_modeling
    from analysis.stats import compute_within_subject_deltas, fit_longitudinal_cluster_models

    wide_all = add_compositional_features(get_sample_wide(db_path))
    wb_mel = wide_all[
        (wide_all["condition"] == "melanoma")
        & (wide_all["treatment"] == "miraclib")
        & (wide_all["sample_type"] == "WB")
    ]
    cluster_res = fit_longitudinal_cluster_models(wb_mel, metric_suffix="pct")
    assert len(cluster_res) == 15
    assert not cluster_res["p_value"].isna().any()

    deltas = compute_within_subject_deltas(wb_mel)
    assert not deltas.empty

    mod_wb = run_response_modeling(wide_all, condition="melanoma", treatment="miraclib", sample_type="WB")
    assert mod_wb["n_subjects"] == 229
    assert mod_wb["lopo_validation"].empty

    # Verify CLR handles zero cell counts without NaN/inf
    sample_zero = wide_all.head(5).copy()
    sample_zero.iloc[0, sample_zero.columns.get_loc("b_cell_count")] = 0
    clr_zero = add_compositional_features(sample_zero)
    assert np.isfinite(clr_zero[[f"{p}_clr" for p in POPULATION_ORDER]].to_numpy()).all()


def test_site_and_matrix_qc_and_trial_power_and_report(db_path: Path) -> None:
    from analysis.modeling import run_response_modeling
    from analysis.report import build_clinical_summary_markdown
    from analysis.stats import (
        analyze_cellularity_and_dispersion,
        analyze_site_and_matrix_qc,
        compare_by_timepoint,
    )

    wide_all = add_compositional_features(get_sample_wide(db_path))
    qc = analyze_site_and_matrix_qc(wide_all)
    assert len(qc["site_pbmc_qc"]) == 7
    assert len(qc["matrix_concordance"]) == 7
    assert (qc["site_pbmc_qc"]["q_welch"] >= 0.05).all()
    assert (qc["matrix_concordance"]["q_welch"] >= 0.05).all()

    mod = run_response_modeling(wide_all, condition="melanoma", treatment="miraclib", sample_type="PBMC")
    power_df = mod["prospective_power"].set_index("biomarker")
    assert len(power_df) == 5
    assert power_df.loc["Total immune cell count", "n_per_arm_80pct"] <= 50
    assert power_df.loc["Composite OOF score (D0 + D7)", "n_per_arm_80pct"] < power_df.loc["Total immune cell count", "n_per_arm_80pct"]

    enriched = get_enriched_frequencies(
        db_path, condition="melanoma", treatment="miraclib", sample_type="PBMC", require_response=True
    )
    wide_mel = wide_all[
        (wide_all["condition"] == "melanoma")
        & (wide_all["treatment"] == "miraclib")
        & (wide_all["sample_type"] == "PBMC")
    ]
    p4 = get_part4_baseline_subset(db_path)
    p4_payload = {
        "total_baseline_samples": len(p4["samples"]),
        "by_project": p4["by_project"].to_dict(orient="records"),
        "by_response": p4["by_response"].to_dict(orient="records"),
        "by_sex": p4["by_sex"].to_dict(orient="records"),
        "melanoma_male_responder_b_cell_t0": p4["melanoma_male_bcell"],
    }
    md = build_clinical_summary_markdown(
        condition="melanoma",
        treatment="miraclib",
        sample_type="PBMC",
        pooled_stats=compare_responders_pooled(enriched),
        subject_stats=compare_responders_subject_level(enriched),
        by_tp_pct=compare_by_timepoint(wide_mel, "pct"),
        coda_by_tp=analyze_cellularity_and_dispersion(wide_all)["melanoma_miraclib_by_timepoint"],
        site_qc=qc,
        modeling=mod,
        part4_payload=p4_payload,
    )
    assert "10206.15" in md
    assert "CD4+ T cells" in md
    assert "Prospective Phase 2 Trial Sizing" in md


