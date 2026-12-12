#!/usr/bin/env python3
"""Initialize the clinical trial SQLite database and load cell-count.csv.

Running ``python load_data.py`` from the repository root builds (or rebuilds)
``clinical_trial.db`` using a normalized relational schema (projects, subjects,
samples, cell_populations, cell_counts) plus a ``sample_cell_frequencies`` view
that computes per-sample relative population frequencies directly in SQL.
"""

from __future__ import annotations

import csv
import os
import sqlite3
from pathlib import Path
from typing import Final

ROOT_DIR: Final[Path] = Path(__file__).resolve().parent
DEFAULT_CSV_PATH: Final[Path] = ROOT_DIR / "cell-count.csv"
DEFAULT_DB_PATH: Final[Path] = ROOT_DIR / "clinical_trial.db"

POPULATIONS: Final[tuple[tuple[str, str, str], ...]] = (
    ("b_cell", "B cells", "Lymphoid"),
    ("cd8_t_cell", "CD8+ T cells", "Lymphoid"),
    ("cd4_t_cell", "CD4+ T cells", "Lymphoid"),
    ("nk_cell", "NK cells", "Lymphoid"),
    ("monocyte", "Monocytes", "Myeloid"),
)
POPULATION_COLUMNS: Final[tuple[str, ...]] = tuple(p[0] for p in POPULATIONS)

REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset(
    {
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
        *POPULATION_COLUMNS,
    }
)

SCHEMA_SQL: Final[str] = """
PRAGMA foreign_keys = ON;

CREATE TABLE projects (
    project_id TEXT PRIMARY KEY
);

CREATE TABLE subjects (
    subject_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    condition TEXT NOT NULL,
    age INTEGER NOT NULL CHECK (age >= 0 AND age <= 150),
    sex TEXT NOT NULL CHECK (sex IN ('M', 'F')),
    treatment TEXT NOT NULL,
    response TEXT CHECK (response IN ('yes', 'no') OR response IS NULL)
);

CREATE TABLE samples (
    sample_id TEXT PRIMARY KEY,
    subject_id TEXT NOT NULL REFERENCES subjects(subject_id),
    sample_type TEXT NOT NULL,
    time_from_treatment_start INTEGER NOT NULL CHECK (time_from_treatment_start >= 0),
    UNIQUE (subject_id, sample_type, time_from_treatment_start)
);

CREATE TABLE cell_populations (
    population TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    lineage TEXT NOT NULL
);

CREATE TABLE cell_counts (
    sample_id TEXT NOT NULL REFERENCES samples(sample_id),
    population TEXT NOT NULL REFERENCES cell_populations(population),
    count INTEGER NOT NULL CHECK (count >= 0),
    PRIMARY KEY (sample_id, population)
);

CREATE INDEX idx_subjects_cohort ON subjects(condition, treatment, response);
CREATE INDEX idx_subjects_project ON subjects(project_id);
CREATE INDEX idx_samples_subject_time ON samples(subject_id, time_from_treatment_start);
CREATE INDEX idx_samples_type_time ON samples(sample_type, time_from_treatment_start);
CREATE INDEX idx_cell_counts_population ON cell_counts(population);

CREATE VIEW sample_cell_frequencies AS
SELECT
    cc.sample_id AS sample,
    SUM(cc.count) OVER (PARTITION BY cc.sample_id) AS total_count,
    cc.population AS population,
    cc.count AS count,
    CASE
        WHEN SUM(cc.count) OVER (PARTITION BY cc.sample_id) > 0
        THEN 100.0 * cc.count / SUM(cc.count) OVER (PARTITION BY cc.sample_id)
        ELSE NULL
    END AS percentage
FROM cell_counts AS cc;
"""


def _parse_response(raw_value: str) -> str | None:
    cleaned = raw_value.strip().lower()
    if cleaned == "":
        return None
    if cleaned not in {"yes", "no"}:
        raise ValueError(f"Unexpected response value: {raw_value!r}")
    return cleaned


def load_database(
    csv_path: Path = DEFAULT_CSV_PATH,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Build the SQLite database atomically from ``csv_path``."""
    csv_path = Path(csv_path)
    db_path = Path(db_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found at {csv_path}")

    projects: set[str] = set()
    subjects: dict[str, tuple[str, str, int, str, str, str | None]] = {}
    samples: list[tuple[str, str, str, int]] = []
    cell_counts: list[tuple[str, str, int]] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file {csv_path} is empty or missing a header row.")

        missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required CSV columns: {sorted(missing)}")

        for row_num, row in enumerate(reader, start=2):
            project_id = row["project"].strip()
            subject_id = row["subject"].strip()
            condition = row["condition"].strip().lower()
            age = int(row["age"].strip())
            sex = row["sex"].strip().upper()
            if sex not in {"M", "F"}:
                raise ValueError(f"Unexpected sex value {sex!r} at row {row_num}")
            treatment = row["treatment"].strip().lower()
            response = _parse_response(row["response"])
            sample_id = row["sample"].strip()
            sample_type = row["sample_type"].strip()
            timepoint = int(row["time_from_treatment_start"].strip())

            projects.add(project_id)

            subject_record = (project_id, condition, age, sex, treatment, response)
            existing = subjects.get(subject_id)
            if existing is None:
                subjects[subject_id] = subject_record
            elif existing != subject_record:
                raise ValueError(
                    f"Inconsistent subject metadata for {subject_id!r} at row {row_num}: "
                    f"{existing} != {subject_record}"
                )

            samples.append((sample_id, subject_id, sample_type, timepoint))

            for pop in POPULATION_COLUMNS:
                count = int(row[pop].strip())
                if count < 0:
                    raise ValueError(
                        f"Negative cell count ({count}) for sample {sample_id!r}, population {pop!r}"
                    )
                cell_counts.append((sample_id, pop, count))

    if not samples:
        raise ValueError(f"CSV file {csv_path} contains a header but no sample rows.")

    tmp_path = db_path.with_suffix(db_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        conn = sqlite3.connect(tmp_path)
        try:
            conn.executescript(SCHEMA_SQL)
            with conn:
                conn.executemany(
                    "INSERT INTO projects (project_id) VALUES (?)",
                    [(p,) for p in sorted(projects)],
                )
                conn.executemany(
                    """
                    INSERT INTO subjects (
                        subject_id, project_id, condition, age, sex, treatment, response
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(sid, *vals) for sid, vals in subjects.items()],
                )
                conn.executemany(
                    """
                    INSERT INTO samples (
                        sample_id, subject_id, sample_type, time_from_treatment_start
                    ) VALUES (?, ?, ?, ?)
                    """,
                    samples,
                )
                conn.executemany(
                    """
                    INSERT INTO cell_populations (population, display_name, lineage)
                    VALUES (?, ?, ?)
                    """,
                    POPULATIONS,
                )
                conn.executemany(
                    """
                    INSERT INTO cell_counts (sample_id, population, count)
                    VALUES (?, ?, ?)
                    """,
                    cell_counts,
                )
            conn.execute("ANALYZE")
        finally:
            conn.close()

        os.replace(tmp_path, db_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "projects": len(projects),
        "subjects": len(subjects),
        "samples": len(samples),
        "cell_counts": len(cell_counts),
    }


def main() -> None:
    counts = load_database()
    print(
        f"Loaded {DEFAULT_CSV_PATH.name} into {DEFAULT_DB_PATH.name}: "
        f"{counts['projects']} projects, "
        f"{counts['subjects']} subjects, "
        f"{counts['samples']} samples, "
        f"{counts['cell_counts']} cell count records."
    )


if __name__ == "__main__":
    main()
