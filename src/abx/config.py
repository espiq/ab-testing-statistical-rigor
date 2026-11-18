"""Paths, data sources and the pre-registered analysis constants.

Every number that the analysis plan (``docs/analysis_plan.md``) fixes in advance
lives here, so the code cannot quietly drift away from the plan.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
WAREHOUSE = ROOT / "data" / "warehouse" / "abx.duckdb"
SQL_DIR = ROOT / "sql"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

# --------------------------------------------------------------------------- sources
SOURCES = {
    "criteo": {
        "file": "criteo-research-uplift-v2.1.csv.gz",
        "url": "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
        "criteo-research-uplift-v2.1.csv.gz",
        "licence": "CC BY-NC-SA 4.0",
        "citation": "Diemert, Betlei, Renaudin & Amini (2018). A Large Scale Benchmark for "
        "Uplift Modeling. AdKDD & TargetAd Workshop, KDD.",
    },
    "asos": {
        "file": "asos_digital_experiments_dataset.parquet",
        "url": "https://osf.io/download/62t7f/",
        "licence": "CC BY 4.0",
        "citation": "Liu, Cardoso, Couturier & McCoy (2021). Datasets for Online Controlled "
        "Experiments. NeurIPS Datasets and Benchmarks. doi:10.17605/OSF.IO/64JSB",
    },
}

FEATURES = [f"f{i}" for i in range(12)]

# ------------------------------------------------------------ pre-registered constants
ALPHA = 0.05  # two-sided, family-wise for the confirmatory family
POWER = 0.80
SEED = 20261029

# Part I (Criteo)
CRITEO_DESIGN_RATIO = 0.85  # documented treatment share (dataset card)
SRM_ALPHA = 0.0005  # SRM is a data-quality alarm, not a hypothesis: stricter threshold
SMD_THRESHOLD = 0.10  # conventional "meaningful" standardised mean difference
CROSSFIT_FOLDS = 3
CROSSFIT_TRAIN_ROWS = 2_000_000  # nuisance models are trained on a sample of the other folds
PROPENSITY_CLIP = (0.01, 0.99)
N_BINS_HTE = 5  # quantile bins per feature for the subgroup analysis
BOOTSTRAP_REPS = 10_000
AA_REPS = 20_000
ROPE_RELATIVE = 0.01  # Bayesian region of practical equivalence: +-1% relative lift
LOSS_THRESHOLD = 1e-4  # expected-loss stopping threshold (absolute, in rate units)

# Part II (ASOS)
ASOS_MIN_USERS = 1_000  # snapshots with fewer users per arm are treated as warm-up
ASOS_BALANCED_BAND = (0.45, 0.55)  # treatment share treated as a 50/50 design
MSPRT_ALPHA = 0.05
GST_SPENDING = "obrien_fleming"
