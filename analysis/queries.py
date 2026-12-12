"""Parameterized SQLite queries backing Parts 2-4 and extended analyses."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from load_data import DEFAULT_DB_PATH, POPULATION_COLUMNS


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_summary_frequencies(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return the Part 2 summary table: sample, total_count, population, count, percentage."""
    query = """
    SELECT
        sample,
        total_count,
        population,
        count,
        percentage
    FROM sample_cell_frequencies
    ORDER BY
        sample,
        CASE population
            WHEN 'b_cell' THEN 1
            WHEN 'cd8_t_cell' THEN 2
            WHEN 'cd4_t_cell' THEN 3
            WHEN 'nk_cell' THEN 4
            WHEN 'monocyte' THEN 5
            ELSE 6
        END
    """
    with _connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def get_enriched_frequencies(
    db_path: Path = DEFAULT_DB_PATH,
    *,
    condition: str | None = None,
    treatment: str | None = None,
    sample_type: str | None = None,
    timepoint: int | None = None,
    project_id: str | None = None,
    require_response: bool = False,
) -> pd.DataFrame:
    """Query per-sample population frequencies joined with clinical and subject metadata."""
    clauses: list[str] = []
    params: list[Any] = []

    if condition is not None:
        clauses.append("sub.condition = ?")
        params.append(condition)
    if treatment is not None:
        clauses.append("sub.treatment = ?")
        params.append(treatment)
    if sample_type is not None:
        clauses.append("s.sample_type = ?")
        params.append(sample_type)
    if timepoint is not None:
        clauses.append("s.time_from_treatment_start = ?")
        params.append(int(timepoint))
    if project_id is not None:
        clauses.append("sub.project_id = ?")
        params.append(project_id)
    if require_response:
        clauses.append("sub.response IS NOT NULL")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    query = f"""
    SELECT
        sub.project_id AS project,
        sub.subject_id AS subject,
        sub.condition,
        sub.age,
        sub.sex,
        sub.treatment,
        sub.response,
        f.sample,
        s.sample_type,
        s.time_from_treatment_start,
        f.population,
        cp.display_name,
        cp.lineage,
        f.count,
        f.total_count,
        f.percentage
    FROM sample_cell_frequencies AS f
    JOIN samples AS s ON f.sample = s.sample_id
    JOIN subjects AS sub ON s.subject_id = sub.subject_id
    JOIN cell_populations AS cp ON f.population = cp.population
    {where_sql}
    ORDER BY sub.subject_id, s.time_from_treatment_start, f.sample, f.population
    """
    with _connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_sample_wide(
    db_path: Path = DEFAULT_DB_PATH,
    *,
    condition: str | None = None,
    treatment: str | None = None,
    sample_type: str | None = None,
    timepoint: int | None = None,
    require_response: bool = False,
) -> pd.DataFrame:
    """Return one row per biological sample with count, percentage, and total_count columns."""
    long_df = get_enriched_frequencies(
        db_path,
        condition=condition,
        treatment=treatment,
        sample_type=sample_type,
        timepoint=timepoint,
        require_response=require_response,
    )
    if long_df.empty:
        return pd.DataFrame()

    meta_cols = [
        "project",
        "subject",
        "condition",
        "age",
        "sex",
        "treatment",
        "response",
        "sample",
        "sample_type",
        "time_from_treatment_start",
        "total_count",
    ]
    meta = long_df[meta_cols].drop_duplicates(subset=["sample"]).set_index("sample")

    counts_wide = long_df.pivot(index="sample", columns="population", values="count")
    counts_wide = counts_wide.reindex(columns=list(POPULATION_COLUMNS))
    counts_wide.columns = [f"{c}_count" for c in counts_wide.columns]

    pcts_wide = long_df.pivot(index="sample", columns="population", values="percentage")
    pcts_wide = pcts_wide.reindex(columns=list(POPULATION_COLUMNS))
    pcts_wide.columns = [f"{c}_pct" for c in pcts_wide.columns]

    wide = meta.join(counts_wide).join(pcts_wide).reset_index()
    return wide.sort_values(["subject", "time_from_treatment_start", "sample"]).reset_index(
        drop=True
    )


def get_part4_baseline_subset(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Run all Part 4 baseline subset queries directly against SQLite."""
    with _connect(db_path) as conn:
        samples_df = pd.read_sql_query(
            """
            SELECT
                s.sample_id AS sample,
                sub.subject_id AS subject,
                sub.project_id AS project,
                sub.condition,
                sub.age,
                sub.sex,
                sub.treatment,
                sub.response,
                s.sample_type,
                s.time_from_treatment_start,
                SUM(cc.count) AS total_count
            FROM samples AS s
            JOIN subjects AS sub ON s.subject_id = sub.subject_id
            JOIN cell_counts AS cc ON s.sample_id = cc.sample_id
            WHERE sub.condition = 'melanoma'
              AND s.sample_type = 'PBMC'
              AND s.time_from_treatment_start = 0
              AND sub.treatment = 'miraclib'
            GROUP BY s.sample_id
            ORDER BY sub.project_id, sub.subject_id
            """,
            conn,
        )

        # LEFT JOIN from projects makes it explicit when a project (prj2, WB-only) has 0 PBMC rows
        by_project_df = pd.read_sql_query(
            """
            SELECT
                p.project_id AS project,
                COUNT(filtered.sample_id) AS n_samples,
                COALESCE(GROUP_CONCAT(DISTINCT filtered.sample_type), 'none (WB-only)') AS sample_types_present
            FROM projects AS p
            LEFT JOIN (
                SELECT s.sample_id, sub.project_id, s.sample_type
                FROM samples AS s
                JOIN subjects AS sub ON s.subject_id = sub.subject_id
                WHERE sub.condition = 'melanoma'
                  AND s.sample_type = 'PBMC'
                  AND s.time_from_treatment_start = 0
                  AND sub.treatment = 'miraclib'
            ) AS filtered ON p.project_id = filtered.project_id
            GROUP BY p.project_id
            ORDER BY p.project_id
            """,
            conn,
        )

        by_response_df = pd.read_sql_query(
            """
            SELECT
                sub.response,
                COUNT(DISTINCT sub.subject_id) AS n_subjects,
                COUNT(s.sample_id) AS n_samples
            FROM samples AS s
            JOIN subjects AS sub ON s.subject_id = sub.subject_id
            WHERE sub.condition = 'melanoma'
              AND s.sample_type = 'PBMC'
              AND s.time_from_treatment_start = 0
              AND sub.treatment = 'miraclib'
            GROUP BY sub.response
            ORDER BY sub.response DESC
            """,
            conn,
        )

        by_sex_df = pd.read_sql_query(
            """
            SELECT
                sub.sex,
                COUNT(DISTINCT sub.subject_id) AS n_subjects,
                COUNT(s.sample_id) AS n_samples
            FROM samples AS s
            JOIN subjects AS sub ON s.subject_id = sub.subject_id
            WHERE sub.condition = 'melanoma'
              AND s.sample_type = 'PBMC'
              AND s.time_from_treatment_start = 0
              AND sub.treatment = 'miraclib'
            GROUP BY sub.sex
            ORDER BY sub.sex DESC
            """,
            conn,
        )

        melanoma_male_bcell_df = pd.read_sql_query(
            """
            SELECT
                COUNT(s.sample_id) AS n_samples,
                COUNT(DISTINCT sub.subject_id) AS n_subjects,
                AVG(cc.count) AS avg_b_cell,
                ROUND(AVG(cc.count), 2) AS avg_b_cell_rounded,
                MIN(cc.count) AS min_b_cell,
                MAX(cc.count) AS max_b_cell
            FROM cell_counts AS cc
            JOIN samples AS s ON cc.sample_id = s.sample_id
            JOIN subjects AS sub ON s.subject_id = sub.subject_id
            WHERE sub.condition = 'melanoma'
              AND sub.sex = 'M'
              AND sub.response = 'yes'
              AND s.time_from_treatment_start = 0
              AND cc.population = 'b_cell'
            """,
            conn,
        )

        melanoma_male_bcell_breakdown_df = pd.read_sql_query(
            """
            SELECT
                s.sample_type,
                sub.treatment,
                COUNT(s.sample_id) AS n_samples,
                ROUND(AVG(cc.count), 2) AS avg_b_cell
            FROM cell_counts AS cc
            JOIN samples AS s ON cc.sample_id = s.sample_id
            JOIN subjects AS sub ON s.subject_id = sub.subject_id
            WHERE sub.condition = 'melanoma'
              AND sub.sex = 'M'
              AND sub.response = 'yes'
              AND s.time_from_treatment_start = 0
              AND cc.population = 'b_cell'
            GROUP BY s.sample_type, sub.treatment
            ORDER BY s.sample_type, sub.treatment
            """,
            conn,
        )

    return {
        "samples": samples_df,
        "by_project": by_project_df,
        "by_response": by_response_df,
        "by_sex": by_sex_df,
        "melanoma_male_bcell": melanoma_male_bcell_df.iloc[0].to_dict(),
        "melanoma_male_bcell_breakdown": melanoma_male_bcell_breakdown_df,
    }


def get_study_design_matrix(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Summarize project x sample_type x condition x treatment x response counts."""
    query = """
    SELECT
        sub.project_id AS project,
        s.sample_type,
        sub.condition,
        sub.treatment,
        COALESCE(sub.response, 'N/A (healthy)') AS response,
        COUNT(DISTINCT sub.subject_id) AS n_subjects,
        COUNT(s.sample_id) AS n_samples
    FROM samples AS s
    JOIN subjects AS sub ON s.subject_id = sub.subject_id
    GROUP BY sub.project_id, s.sample_type, sub.condition, sub.treatment, sub.response
    ORDER BY sub.project_id, s.sample_type, sub.condition, sub.treatment, response
    """
    with _connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def get_database_counts(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return high-level row counts across the normalized tables."""
    with _connect(db_path) as conn:
        cur = conn.cursor()
        return {
            "projects": cur.execute("SELECT COUNT(*) FROM projects").fetchone()[0],
            "subjects": cur.execute("SELECT COUNT(*) FROM subjects").fetchone()[0],
            "samples": cur.execute("SELECT COUNT(*) FROM samples").fetchone()[0],
            "populations": cur.execute("SELECT COUNT(*) FROM cell_populations").fetchone()[0],
            "cell_counts": cur.execute("SELECT COUNT(*) FROM cell_counts").fetchone()[0],
        }
