"""Central configuration: paths, outcome classes and split definitions."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("IPL_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_JSON_DIR = RAW_DIR / "ipl_json"
WAREHOUSE_PATH = Path(os.environ.get("IPL_WAREHOUSE", DATA_DIR / "warehouse" / "ipl.duckdb"))
ARTIFACT_DIR = Path(os.environ.get("IPL_ARTIFACTS", ROOT / "artifacts"))
REPORTS_DIR = ROOT / "reports"
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
MLFLOW_EXPERIMENT = "ipl-delivery-outcome"

CRICSHEET_URL = "https://cricsheet.org/downloads/ipl_json.zip"

# 8 delivery outcome classes
OUTCOMES = ["dot", "one", "two", "three", "four", "six", "wicket", "extra"]
N_CLASSES = len(OUTCOMES)
# runs credited for each legal-ball class (wicket -> 0); "extra" runs are sampled separately
CLASS_RUNS = [0, 1, 2, 3, 4, 6, 0, 0]
WICKET_CLASS = 6
EXTRA_CLASS = 7

# Temporal split by season year
TRAIN_SEASONS = (2008, 2023)
VAL_SEASONS = (2024, 2024)
TEST_SEASONS = (2025, 2026)

MAX_BALLS = 120
MAX_OVERS_PER_BOWLER = 4
