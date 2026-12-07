from fastapi.testclient import TestClient

from churn import api
from tests.conftest import VALID_CUSTOMER


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_valid_prediction(client):
    r = client.post("/predict", json=VALID_CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["will_churn"] == (body["churn_probability"] >= body["threshold"])


def test_risky_customer_scores_higher_than_loyal_one(client):
    loyal = {**VALID_CUSTOMER, "Contract": "Two year", "tenure": 70, "InternetService": "DSL",
             "TotalCharges": 4000.0}  # fmt: skip
    risky = client.post("/predict", json=VALID_CUSTOMER).json()["churn_probability"]
    safe = client.post("/predict", json=loyal).json()["churn_probability"]
    assert risky > safe


def test_new_customer_without_total_charges_is_accepted(client):
    r = client.post("/predict", json={**VALID_CUSTOMER, "tenure": 0, "TotalCharges": None})
    assert r.status_code == 200


def test_invalid_category_is_rejected(client):
    r = client.post("/predict", json={**VALID_CUSTOMER, "Contract": "Lifetime"})
    assert r.status_code == 422


def test_negative_charges_are_rejected(client):
    r = client.post("/predict", json={**VALID_CUSTOMER, "MonthlyCharges": -5})
    assert r.status_code == 422


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    assert "roc_auc" in r.json()["test_metrics"]


def test_missing_model_returns_503(monkeypatch, tmp_path):
    monkeypatch.setenv("CHURN_MODEL_PATH", str(tmp_path / "nope.joblib"))
    api.load_bundle.cache_clear()
    r = TestClient(api.app).post("/predict", json=VALID_CUSTOMER)
    assert r.status_code == 503
    api.load_bundle.cache_clear()
