"""FastAPI service: POST /predict returns churn probability for one customer."""

from functools import lru_cache
from typing import Annotated

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException

from churn import __version__, config
from churn.schemas import Customer, ModelInfo, Prediction

app = FastAPI(
    title="Churn Prediction API",
    version=__version__,
    description="Predicts how likely a telecom customer is to leave (public IBM Telco dataset).",
)


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    """Load the trained model once per process. Call load_bundle.cache_clear() after retraining."""
    return joblib.load(config.model_path())


def get_bundle() -> dict:
    try:
        return load_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="Model not found. Run `python -m churn.train` first."
        ) from exc


Bundle = Annotated[dict, Depends(get_bundle)]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info", response_model=ModelInfo)
def model_info(bundle: Bundle) -> ModelInfo:
    return ModelInfo(
        selected_model=bundle["metrics"]["selected_model"],
        trained_at=bundle["trained_at"],
        sklearn_version=bundle["sklearn_version"],
        threshold=bundle["threshold"],
        test_metrics=bundle["metrics"]["test"],
    )


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer, bundle: Bundle) -> Prediction:
    row = pd.DataFrame([customer.model_dump()])[bundle["features"]]
    probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
    threshold = bundle["threshold"]

    if probability >= threshold:
        risk = "high"
    elif probability >= threshold / 2:
        risk = "medium"
    else:
        risk = "low"

    return Prediction(
        churn_probability=round(probability, 4),
        will_churn=probability >= threshold,
        risk_level=risk,
        threshold=round(threshold, 4),
    )
