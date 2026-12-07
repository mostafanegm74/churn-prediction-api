"""Central configuration. Paths are resolved from the current working directory
(run commands from the repo root) and can be overridden with environment variables."""

import os
from pathlib import Path

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

TARGET = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def base_dir() -> Path:
    return Path(os.getenv("CHURN_BASE_DIR", Path.cwd()))


def raw_data_path() -> Path:
    return base_dir() / "data" / "raw" / "telco_churn.csv"


def model_path() -> Path:
    """Read at call time so tests (and Docker) can point it elsewhere via CHURN_MODEL_PATH."""
    return Path(os.getenv("CHURN_MODEL_PATH", base_dir() / "models" / "churn_model.joblib"))


def reports_dir() -> Path:
    return base_dir() / "reports"
