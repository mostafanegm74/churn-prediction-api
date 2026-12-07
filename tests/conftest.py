"""Shared fixtures: a small synthetic dataset with the same schema as the real one,
so the whole test suite runs offline in a few seconds."""

import numpy as np
import pandas as pd
import pytest

from churn import api


def make_raw_frame(n: int = 700, seed: int = 0) -> pd.DataFrame:
    """Raw (uncleaned) frame in the original file format, with a learnable churn signal."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.2])
    tenure = rng.integers(0, 73, n)
    monthly = np.round(rng.uniform(20, 115, n), 2)

    logit = (
        -1.0
        + 1.6 * (contract == "Month-to-month")
        + 0.8 * (internet == "Fiber optic")
        - 0.04 * tenure
        + 0.01 * (monthly - 65)
    )
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))

    yes_no = lambda: rng.choice(["Yes", "No"], n)  # noqa: E731
    addon = lambda: rng.choice(["Yes", "No"], n)  # noqa: E731
    total = (tenure * monthly).round(2).astype(str)
    total = np.where(tenure == 0, " ", total)  # raw file uses a blank string for new customers

    return pd.DataFrame(
        {
            "customerID": [f"C-{i:05d}" for i in range(n)],
            "gender": rng.choice(["Male", "Female"], n),
            "SeniorCitizen": rng.integers(0, 2, n),
            "Partner": yes_no(),
            "Dependents": yes_no(),
            "tenure": tenure,
            "PhoneService": yes_no(),
            "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
            "InternetService": internet,
            "OnlineSecurity": addon(),
            "OnlineBackup": addon(),
            "DeviceProtection": addon(),
            "TechSupport": addon(),
            "StreamingTV": addon(),
            "StreamingMovies": addon(),
            "Contract": contract,
            "PaperlessBilling": yes_no(),
            "PaymentMethod": rng.choice(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                n,
            ),  # fmt: skip
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": np.where(churn, "Yes", "No"),
        }
    )


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    return make_raw_frame()


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory, raw_frame):
    """Train once for the whole session and return the saved model path."""
    from churn import data
    from churn.train import run_training

    path = tmp_path_factory.mktemp("model") / "model.joblib"
    run_training(data.clean(raw_frame), model_path=path, reports_dir=None)
    return path


@pytest.fixture
def client(monkeypatch, trained_model_path):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("CHURN_MODEL_PATH", str(trained_model_path))
    api.load_bundle.cache_clear()
    yield TestClient(api.app)
    api.load_bundle.cache_clear()


VALID_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5,
    "TotalCharges": 191.0,
}  # fmt: skip
