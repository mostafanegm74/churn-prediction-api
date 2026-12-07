# Churn Prediction API

End-to-end machine learning project: predict which telecom customers are about to leave, and serve the model as a tested, containerised REST API.

![Architecture](docs/architecture.png)

## What it does

- Cleans the public [IBM Telco customer churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d) (7,043 customers, 26.5% churn).
- Compares three model families with stratified 5-fold cross-validation, picks the best, and chooses the decision threshold on **out-of-fold training predictions only** (the test set is touched once).
- Serves predictions through **FastAPI** with strict input validation (invalid categories return HTTP 422).
- Ships with **pytest** tests that run offline on synthetic data, a **Dockerfile**, and a **GitHub Actions** workflow (lint + tests).

## Results

Held-out test set (1,409 customers, never used for model or threshold selection):

| Metric | Value |
|---|---|
| ROC-AUC | **0.841** |
| PR-AUC (average precision) | 0.633 (random baseline: 0.265) |
| Recall at tuned threshold | 0.725 |
| Precision at tuned threshold | 0.539 |
| F1 | 0.618 |

Cross-validation on the training set (ROC-AUC, mean ± std over 5 folds):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression (selected) | 0.846 ± 0.012 | 0.660 |
| Hist. gradient boosting | 0.846 ± 0.011 | 0.667 |
| Random forest | 0.845 ± 0.009 | 0.653 |

The three models are within noise of each other here, so the simplest one wins: it is the fastest, the easiest to explain, and has no tuning risk. Full numbers are in [`reports/metrics.json`](reports/metrics.json).

![ROC and PR curves](reports/figures/roc_pr_curves.png)
![Feature importance](reports/figures/feature_importance.png)

Tenure is by far the strongest signal, followed by internet service type, contract type and monthly charges.

## Quickstart

Requires Python 3.11+ (developed on 3.13).

```bash
git clone https://github.com/mostafanegm74/churn-prediction-api.git
cd churn-prediction-api
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m churn.train          # downloads the data, trains, writes models/ and reports/
uvicorn churn.api:app          # http://127.0.0.1:8000/docs for interactive Swagger UI
```

Try it:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "content-type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
  "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.35, "TotalCharges": 140.7
}'
# {"churn_probability":0.8547,"will_churn":true,"risk_level":"high","threshold":0.5742}
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | churn probability, decision and risk level for one customer |
| `GET /model-info` | selected model, training time, test metrics |
| `GET /health` | liveness check |

## Docker

```bash
docker build -t churn-prediction-api .   # trains the model during build (needs internet)
docker run --rm -p 8000:8000 churn-prediction-api
```

## Tests and linting

```bash
pytest -q        # 15 tests, fully offline (synthetic data with the same schema)
ruff check .
```

## Project layout

```
src/churn/
  config.py     paths and constants (overridable with env vars)
  data.py       download + cleaning
  features.py   preprocessing shared by training and serving
  train.py      model comparison, threshold selection, saving
  evaluate.py   ROC / PR curves and permutation importance
  schemas.py    Pydantic request and response models
  api.py        FastAPI app
tests/          data, training and API tests
```

## Design decisions and limitations

- **One pipeline object** (preprocessing + model) is saved and loaded, so training and serving can never drift apart.
- **PR-AUC and recall** are reported next to ROC-AUC because only about a quarter of customers churn.
- **The threshold is a business choice.** It maximises F1 here; with real retention costs you would pick it from the cost of a missed churner versus the cost of a wasted discount.
- The model is pickled with `joblib`, so the serving environment must use the same scikit-learn version it was trained with (the version is stored in the model file and returned by `/model-info`).
- Next steps: experiment tracking (MLflow), drift monitoring, probability calibration, a batch endpoint.

## License

MIT
