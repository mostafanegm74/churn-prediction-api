"""Download, load and clean the Telco customer churn dataset."""

import urllib.request
from pathlib import Path

import pandas as pd

from churn.config import DATA_URL, ID_COLUMN, TARGET

REQUIRED_COLUMNS = {
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges", TARGET,
}  # fmt: skip


def download(path: Path, url: str = DATA_URL) -> Path:
    """Download the raw CSV once; do nothing if it is already on disk."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)  # noqa: S310 - fixed https URL
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a model-ready frame: numeric TotalCharges, 0/1 target, no ID column.

    The raw file stores TotalCharges as text and uses blank strings for brand-new
    customers (tenure == 0); those become NaN and are imputed inside the model pipeline.
    """
    out = df.copy()
    out.columns = out.columns.str.strip()

    missing = REQUIRED_COLUMNS - set(out.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out["TotalCharges"] = pd.to_numeric(
        out["TotalCharges"].astype("string").str.strip(), errors="coerce"
    )

    out[TARGET] = out[TARGET].astype("string").str.strip().map({"Yes": 1, "No": 0})
    if out[TARGET].isna().any():
        raise ValueError(f"Column '{TARGET}' must contain only 'Yes' or 'No'")
    out[TARGET] = out[TARGET].astype(int)

    return out.drop(columns=[ID_COLUMN], errors="ignore").reset_index(drop=True)


def load(path: Path) -> pd.DataFrame:
    return clean(pd.read_csv(path))
