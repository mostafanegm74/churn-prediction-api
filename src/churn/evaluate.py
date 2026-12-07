"""Evaluation figures: ROC / precision-recall curves and permutation feature importance."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without a display

import matplotlib.pyplot as plt  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from churn.config import RANDOM_STATE  # noqa: E402

BLUE = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def _style(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_curves(y_true, y_score, out_path: Path) -> None:
    """ROC (left) and precision-recall (right) curves on the held-out test set."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    prevalence = float(y_true.mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor="white")

    ax1.plot(fpr, tpr, color=BLUE, linewidth=2)
    ax1.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax1.set_title("ROC curve (test set)", loc="left", color=TEXT, fontsize=11)
    ax1.set_xlabel("False positive rate", color=MUTED)
    ax1.set_ylabel("True positive rate", color=MUTED)
    ax1.text(0.55, 0.25, f"AUC = {auc:.3f}", color=TEXT, fontsize=11, weight="bold")
    ax1.text(0.55, 0.15, "random = 0.500", color=MUTED, fontsize=9)

    ax2.plot(rec, prec, color=BLUE, linewidth=2)
    ax2.axhline(prevalence, color=MUTED, linewidth=1, linestyle="--")
    ax2.set_title("Precision-recall curve (test set)", loc="left", color=TEXT, fontsize=11)
    ax2.set_xlabel("Recall", color=MUTED)
    ax2.set_ylabel("Precision", color=MUTED)
    ax2.set_ylim(0, 1.02)
    ax2.text(0.05, 0.12, f"AP = {ap:.3f}", color=TEXT, fontsize=11, weight="bold")
    ax2.text(0.55, prevalence + 0.02, f"random = {prevalence:.3f}", color=MUTED, fontsize=9)

    for ax in (ax1, ax2):
        _style(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_importance(pipeline, X_test, y_test, out_path: Path, top_n: int = 10) -> None:
    """Permutation importance on raw input columns: drop in ROC-AUC when a column is shuffled."""
    result = permutation_importance(
        pipeline, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE
    )
    order = result.importances_mean.argsort()[::-1][:top_n][::-1]
    names = [X_test.columns[i] for i in order]
    values = result.importances_mean[order]

    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor="white")
    ax.barh(names, values, color=BLUE, height=0.55)
    ax.set_title(
        f"Top {top_n} features by permutation importance", loc="left", color=TEXT, fontsize=11
    )
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled", color=MUTED)
    for y, v in enumerate(values):
        ax.text(v + values.max() * 0.01, y, f"{v:.3f}", va="center", color=TEXT, fontsize=9)
    _style(ax)
    ax.grid(False, axis="y")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
