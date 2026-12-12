# Immune Cell Population Profiling & Treatment Response Dashboard

Analytical pipeline, relational SQLite store, and interactive Streamlit dashboard built for Loblaw Bio's clinical trial immune-profiling dataset (`cell-count.csv`: 10,500 biological samples across 3,500 longitudinal subjects and 5 circulating immune cell populations).

## Dashboard Link

- **Live interactive dashboard:** https://alexia-moreanu.github.io/immune-cell-dashboard/ *(served from the `gh-pages` branch using precomputed outputs from `clinical_trial.db`, covering all 8 cohorts, Parts 2–4, assay QC, longitudinal dynamics, compositional dispersion, predictive modeling, Phase 2 trial sizing, and downloadable sponsor briefs).*
- **Local / GitHub Codespaces server (Streamlit app):** Run `make dashboard` and open forwarded port `8501` (`http://localhost:8501` in Codespaces Ports view). `app.py` is also ready for one-click deployment on Streamlit Community Cloud.

---

## Quickstart (GitHub Codespaces & Local)

All required grading targets are defined in the root [Makefile](Makefile):

```bash
# 1. Install Python dependencies
make setup

# 2. Run the full sequential pipeline (builds clinical_trial.db + exports Parts 2-4 & extended analyses to outputs/)
make pipeline

# 3. Start the interactive dashboard on port 8501
make dashboard
```

Standalone database initialization (Part 1 requirement, standard library only):

```bash
python load_data.py
```

Run the automated verification test suite:

```bash
make test
```

---

## Relational Database Schema (Part 1)

`load_data.py` uses only the Python standard library (`sqlite3`, `csv`, `pathlib`, `os`) so it runs reliably in any Python 3 environment prior to dependency installation. It writes atomically to a temporary file before replacing `clinical_trial.db`, ensuring idempotent rebuilds and zero risk of partial corruption.

Rather than copying the flat CSV into a single denormalized table, the schema separates entities into 3NF tables with enforced foreign keys and check constraints:

| Table / View | Granularity | Purpose & Design Rationale |
|---|---|---|
| `projects` | 3 rows (`prj1`–`prj3`) | Study-level reference entity. |
| `subjects` | 3,500 rows | Patient-level covariates (`project_id`, `condition`, `age`, `sex`, `treatment`, `response`). Validated for cross-row consistency during load. Blank `response` values on untreated healthy controls (`n = 474` subjects) are stored as SQL `NULL` rather than empty strings. |
| `samples` | 10,500 rows | Longitudinal blood draws (`sample_id`, `subject_id`, `sample_type`, `time_from_treatment_start`) with a `UNIQUE (subject_id, sample_type, time_from_treatment_start)` constraint. |
| `cell_populations` | 5 rows | Controlled vocabulary (`b_cell`, `cd8_t_cell`, `cd4_t_cell`, `nk_cell`, `monocyte`) with human-readable labels and broad lineage (`Lymphoid`, `Myeloid`). |
| `cell_counts` | 52,500 rows | Long-format `(sample_id, population, count)` measurements. Storing populations vertically means scaling from 5 populations to a 40+ marker flow/CyTOF panel requires row inserts instead of `ALTER TABLE` migrations. |
| `sample_cell_frequencies` (view) | 52,500 rows | SQLite window-function view exposing the exact Part 2 columns (`sample`, `total_count`, `population`, `count`, `percentage`) directly inside the database with zero-division protection. |

Composite indexes on `(condition, treatment, response)`, `(project_id)`, `(subject_id, time_from_treatment_start)`, `(sample_type, time_from_treatment_start)`, and `(population)` keep cohort-filtered queries fast even as sample volume grows.

---

## Summary of Analytical Findings

### Part 2: Initial Overview & Study Design Structure
- Every one of the 3,500 subjects has complete longitudinal sampling across three timepoints (`days 0, 7, 14`; 10,500 samples; 52,500 frequency rows in `outputs/part2_summary_frequencies.csv`).
- **Study design asymmetry:** `prj2` contains exclusively Whole Blood (`WB`) samples (`1,000` subjects), whereas `prj1` (`1,500` subjects) and `prj3` (`1,000` subjects) contain exclusively `PBMC` samples. Healthy subjects (`474` subjects across all three projects) have `treatment = 'none'` and `response IS NULL`.

### Part 3: Melanoma PBMC Responders vs. Non-Responders on Miraclib
Comparing responders (`n = 993` samples, `331` subjects) against non-responders (`n = 975` samples, `325` subjects) in melanoma PBMC miraclib samples:

| Population | Resp. Mean (%) | Non-resp. Mean (%) | Diff (pp) | Mann-Whitney *p* (*q* FDR) | Welch *t* *p* (*q* FDR) | Levene Variance *q* | Cliff's $\delta$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| B cells (`b_cell`) | 9.80 | 10.00 | -0.20 | 0.0557 (0.139) | 0.1712 (0.321) | **0.0391** | -0.050 |
| CD8+ T cells (`cd8_t_cell`) | 24.88 | 24.94 | -0.06 | 0.6391 (0.639) | 0.7685 (0.768) | **0.0021** | -0.012 |
| **CD4+ T cells (`cd4_t_cell`)** | **30.54** | **29.90** | **+0.64** | **0.0133** (0.067) | **0.0050 (0.025)** | 0.0578 | **+0.064** |
| NK cells (`nk_cell`) | 14.84 | 15.07 | -0.23 | 0.1211 (0.202) | 0.1926 (0.321) | **0.0094** | -0.040 |
| Monocytes (`monocyte`) | 19.94 | 20.08 | -0.14 | 0.1632 (0.204) | 0.4658 (0.582) | **0.0046** | -0.036 |

- **Location shift:** `cd4_t_cell` is the only population showing a significant mean relative-frequency elevation in responders (`+0.64` percentage points, Welch BH-FDR `q = 0.025`; Mann-Whitney `p = 0.013`, `q = 0.067`). Aggregating to one mean per subject (`n = 656` strictly independent subjects) confirms the exact same result (Welch `p = 0.0045`, `q = 0.0226`).
- **Dispersion shift:** Four of the five subsets (`cd8_t_cell`, `monocyte`, `nk_cell`, `b_cell`) display significantly wider variance in responders (Levene BH-FDR `q < 0.05`), motivating the compositional dispersion analysis below.

### Part 4: Baseline Subset Analysis (`time_from_treatment_start = 0`)
Filtering `clinical_trial.db` to baseline melanoma PBMC samples treated with miraclib yields **656 samples** (`656` unique subjects):
- **By project:** `prj1 = 384`, `prj2 = 0` (WB-only project), `prj3 = 272`
- **By treatment response (unique subjects):** `331` responders (`yes`), `325` non-responders (`no`)
- **By sex (unique subjects):** `344` males (`M`), `312` females (`F`)
- **Melanoma male responders at baseline (all sample types & treatments):** across `485` samples (`485` unique subjects spanning PBMC/WB and miraclib/phauximab), the average B-cell count is **`10206.15`**.

---

## Going Further: Longitudinal, Compositional & Predictive Insights

A purely pooled relative-frequency analysis answers Bob's initial question, but stops short of what is needed to predict response reliably before treatment starts. Three deeper findings stand out in this dataset:

1. **Predictive (Day 0) vs. Pharmacodynamic (Days 7 & 14) Distinction**
   - Stratifying melanoma PBMC miraclib samples by day reveals that `cd4_t_cell` relative frequency is **indistinguishable at baseline** (`29.98%` vs. `29.83%`, Welch `p = 0.71`), and only separates **after dosing** at Day 7 (`+1.03 pp`, Welch `p = 0.010`, CLR `p = 0.0038`) and Day 14 (`+0.73 pp`, CLR `p = 0.012`), accompanied by a progressive decline in responder `b_cell` frequency (covariate-adjusted `response x Day 14` interaction `= -0.86 pp`, subject-clustered `p = 0.017`).
   - Empirical within-subject correlations across Days 0, 7, and 14 are near zero (`ICC ≈ 0.00` for percentages, `0.059` for total cell count), causing random-intercept mixed-effects models to hit a singular zero-variance boundary. Fitting covariate-adjusted OLS with subject-clustered (Liang-Zeger) sandwich standard errors provides valid longitudinal inference without boundary artifacts.
   - **Clinical takeaway:** Relative `cd4_t_cell %` is an *early on-treatment pharmacodynamic marker*, not a pre-treatment selection biomarker.

2. **Compositional Closure Masking & Miraclib-Enriched Aitchison Dispersion**
   - Because relative percentages sum to 100%, proportional changes across all five populations cancel out. At baseline (Day 0), responders already carry **~3,650 more total immune cells** than non-responders (`101,780` vs. `98,130` vs. healthy PBMC `99,922`; Mann-Whitney `p = 4.37e-13`, univariate AUC `= 0.663`) — a signal erased by percentage normalization.
   - Even strictly within pure relative composition (Centered Log-Ratio coordinates), responders show significantly larger **Aitchison distance from the healthy PBMC centroid** at Day 0 (`0.530` vs. `0.458` vs. healthy `0.335`; Mann-Whitney `p = 6.30e-6`, univariate AUC `= 0.602`).
   - Across all 8 `(condition x sample_type x treatment)` arms at Day 0, `total_count` separates responders in both `miraclib` and `phauximab` (pan-treatment immune-fitness prognostic marker), whereas Aitchison compositional dispersion is consistently significant across all four `miraclib` cohorts (`q = 5.0e-5` to `0.028`) while null in 3 of 4 `phauximab` cohorts.

3. **Leakage-Free Subject-Level Predictive Modeling & External Site Validation**
   - Evaluated strictly at the subject level (`n = 656` unique melanoma PBMC miraclib patients, 5-fold stratified CV; healthy centroid estimated exclusively from the independent healthy PBMC arm):

   | Feature Set | Logistic Regression CV AUC (95% CI) | Random Forest CV AUC | Paired Bootstrap *p* vs. Baseline % |
   |---|---:|---:|---:|
   | Baseline relative % only (Day 0) | `0.489` (0.444 – 0.533) | `0.589` | — |
   | Baseline % + Aitchison dispersion (Day 0) | `0.585` (0.541 – 0.625) | `0.570` | `0.001` |
   | Baseline CLR + total count + dispersion + clinical (Day 0) | `0.678` (0.638 – 0.716) | `0.690` | `0.001` |
   | Early on-treatment: Day 0 + Day 7 + deltas | `0.730` (0.692 – 0.766) | `0.755` | `0.001` |

   - Once Aitchison dispersion is engineered explicitly, a transparent linear logistic model matches a nonlinear Random Forest at baseline (`0.678` vs. `0.690`).
   - **Leave-One-Project-Out validation** (train on `prj1` -> test on held-out `prj3`, and vice versa) confirms zero site overfitting: baseline LR AUC holds at `0.673` / `0.677`, and early on-treatment LR AUC reaches `0.701` / `0.719` (`RF 0.701 / 0.752`).

4. **Assay & Multi-Site Quality Control (`PBMC` vs. `WB` and `prj1` vs. `prj3`)**
   - Evaluated strictly on untreated healthy donors at Day 0 to avoid confounding assay QC with disease or drug effects:
     - **Inter-site PBMC consistency (`prj1` vs. `prj3`):** No batch drift across any of the 5 TBNKM populations, total cell count (`p = 0.37`), or Aitchison distance (`p = 0.59`; minimum Welch `p = 0.127`, all FDR `q >= 0.05`), validating pooled multi-site analysis.
     - **Sample-matrix preservation concordance (`PBMC` vs. `WB`):** Healthy Day-0 reference ranges match closely between PBMC (`prj1`, `prj3`) and Whole Blood (`prj2`) across all 7 metrics (minimum Welch `p = 0.107`; total cell count `99,901` vs. `99,972`, `p = 0.90`).

5. **Prospective Phase 2 Trial Sizing & Automated Sponsor Brief**
   - Translating observed melanoma PBMC miraclib effect sizes into two-arm prospective sample sizes (`80%` power, two-sided $\alpha = 0.05$) distinguishes statistical significance in a large cohort ($n = 656$) from feasibility in an early-phase oncology trial ($n = 30\text{–}50$/arm):

   | Candidate Biomarker | Timing | `|Cohen's d|` | n / Arm (80% Power) | Power @ n=30/arm | Power @ n=50/arm | Trial Feasibility |
   |---|---|---:|---:|---:|---:|---|
   | CD4+ T cell % (baseline) | Day 0 | `0.029` | 18,456 | 5.1% | 5.2% | Underpowered standalone |
   | CD4+ T cell % (early on-tx) | Day 7 | `0.202` | 387 | 12.0% | 17.0% | Underpowered standalone |
   | Aitchison dispersion | Day 0 | `0.359` | 123 | 27.7% | 42.7% | Phase 2b/3 sized |
   | Total immune cell count | Day 0 | `0.611` | 44 | 64.3% | 85.6% | Phase 1b/2 feasible |
   | Composite OOF score (D0 + D7) | Day 0 + Day 7 | `0.862` | 23 | 90.7% | 99.0% | Phase 1b/2 feasible |

   - `make pipeline` automatically writes a self-contained 1-page sponsor memo to `outputs/clinical_summary.md` (also downloadable live for any cohort from Tab 6 of the dashboard).

---

## Repository Structure

```text
.
├── Makefile                 # Automated grading targets: setup, pipeline, dashboard (+ test, clean)
├── requirements.txt         # Scientific Python & Streamlit dependencies
├── cell-count.csv           # Trial immune cell count dataset (10,500 samples)
├── load_data.py             # Part 1 standalone SQLite initializer (stdlib only -> clinical_trial.db)
├── run_pipeline.py          # Sequential pipeline runner invoked by `make pipeline`
├── app.py                   # Interactive 6-tab Streamlit + Plotly dashboard (`make dashboard`)
├── .streamlit/
│   └── config.toml          # Clean light scientific theme & headless Codespaces defaults
├── analysis/
│   ├── queries.py           # Parameterized SQLite queries for Parts 2-4 & cohort exploration
│   ├── stats.py             # Pooled, subject-level, timepoint, cluster-robust, QC, power & CLR stats
│   ├── modeling.py          # Subject-level CV, bootstrap CIs, feature effects & LOPO validation
│   ├── report.py            # Auto-generated 1-page clinical sponsor memo (`outputs/clinical_summary.md`)
│   └── figures.py           # Static high-DPI matplotlib plots exported during `make pipeline`
└── tests/
    └── test_pipeline.py     # Pytest checks on schema integrity, SQL counts, QC, power & modeling
```