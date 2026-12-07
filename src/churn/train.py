"""Train, compare and save the churn model.

python -m churn.train                 # download data (once), train, write model + reports
python -m churn.train --skip-figures  # same, without matplotlib figures (used in Docker)
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from churn import config, data
from churn.features import FEATURES, build_preprocessor


def candidate_models() -> dict[str, object]:
    """Three model families, from simple baseline to boosted trees. Fresh instances each call."""
    rs = config.RANDOM_STATE
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=rs,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=250, class_weight="balanced", random_state=rs,
        ),
    }  # fmt: skip


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])


def best_f1_threshold(y_true, y_score) -> float:
    """Decision threshold that maximises F1 (chosen on out-of-fold training predictions only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def run_training(
    df: pd.DataFrame,
    model_path: Path,
    reports_dir: Path | None = None,
    make_figures: bool = True,
) -> dict:
    """Cross-validate the candidates, fit the best one, evaluate once on a held-out test set."""
    X, y = df[FEATURES], df[config.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    cv_results = {}
    for name, estimator in candidate_models().items():
        scores = cross_validate(
            make_pipeline(estimator), X_train, y_train, cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        )  # fmt: skip
        cv_results[name] = {
            "roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "pr_auc_mean": round(float(scores["test_pr_auc"].mean()), 4),
        }

    best_name = max(cv_results, key=lambda n: cv_results[n]["roc_auc_mean"])

    oof = cross_val_predict(
        make_pipeline(candidate_models()[best_name]), X_train, y_train, cv=cv,
        method="predict_proba",
    )[:, 1]  # fmt: skip
    threshold = best_f1_threshold(y_train, oof)

    pipeline = make_pipeline(candidate_models()[best_name]).fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    metrics = {
        "selected_model": best_name,
        "cross_validation": cv_results,
        "test": {
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
            "threshold": round(threshold, 4),
            "precision": round(float(precision_score(y_test, pred)), 4),
            "recall": round(float(recall_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "churn_rate_baseline": round(float(y_test.mean()), 4),
        },
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    bundle = {
        "pipeline": pipeline,
        "threshold": threshold,
        "features": FEATURES,
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    if reports_dir is not None:
        reports_dir = Path(reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        if make_figures:
            from churn import evaluate

            evaluate.plot_curves(y_test, proba, reports_dir / "figures" / "roc_pr_curves.png")
            evaluate.plot_importance(
                pipeline, X_test, y_test, reports_dir / "figures" / "feature_importance.png"
            )

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the churn model.")
    parser.add_argument("--data", type=Path, default=config.raw_data_path(), help="path to CSV")
    parser.add_argument("--skip-figures", action="store_true", help="do not write PNG figures")
    args = parser.parse_args()

    csv_path = data.download(args.data)
    metrics = run_training(
        data.load(csv_path),
        model_path=config.model_path(),
        reports_dir=config.reports_dir(),
        make_figures=not args.skip_figures,
    )
    print(json.dumps(metrics, indent=2))
    print(f"\nModel saved to {config.model_path()}")


if __name__ == "__main__":
    main()
