import json

import joblib
import numpy as np

from churn import data
from churn.train import best_f1_threshold, run_training


def test_training_saves_bundle_and_reports(tmp_path, raw_frame):
    model_path = tmp_path / "m.joblib"
    metrics = run_training(data.clean(raw_frame), model_path, reports_dir=tmp_path / "reports")

    bundle = joblib.load(model_path)
    assert {"pipeline", "threshold", "features", "metrics", "trained_at"} <= bundle.keys()
    assert 0 < bundle["threshold"] < 1
    assert (tmp_path / "reports" / "figures" / "roc_pr_curves.png").exists()
    assert json.loads((tmp_path / "reports" / "metrics.json").read_text()) == metrics


def test_model_beats_random_on_held_out_data(tmp_path, raw_frame):
    metrics = run_training(data.clean(raw_frame), tmp_path / "m.joblib", make_figures=False)

    assert metrics["test"]["roc_auc"] > 0.7  # synthetic data has a clear signal
    assert metrics["test"]["pr_auc"] > metrics["test"]["churn_rate_baseline"]
    assert set(metrics["cross_validation"]) == {
        "logistic_regression", "random_forest", "hist_gradient_boosting",
    }  # fmt: skip


def test_best_f1_threshold_separates_clean_scores():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert 0.3 < best_f1_threshold(y, scores) <= 0.7
