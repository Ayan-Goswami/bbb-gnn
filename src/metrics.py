"""
Reusable binary classification metrics for BBB-GNN (baselines and GNN models).
Computes AUROC, AUPRC, accuracy, balanced accuracy, MCC, and F1.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Compute all 6 evaluation metrics from ground-truth labels and predicted probabilities.

    Args:
        y_true: 1D array of binary ground-truth labels (0 or 1).
        y_prob: 1D array of predicted probabilities for class 1 (BBB+), in [0, 1].
        threshold: Cutoff used to convert probabilities to hard 0/1 predictions.

    Returns:
        Dictionary mapping metric names to Python floats.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    # Note: average_precision_score is scikit-learn's standard exact AUPRC
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def format_metrics_table(results: dict[str, dict[str, float]]) -> str:
    """Format a {model_name: metrics_dict} mapping into a clean readable table."""
    header = (
        f"{'Model':30s} | {'AUROC':>6s} | {'AUPRC':>6s} | "
        f"{'BalAcc':>6s} | {'MCC':>6s} | {'F1':>6s} | {'Acc':>6s}"
    )
    lines = [header, "-" * len(header)]
    for name, m in results.items():
        lines.append(
            f"{name:30s} | {m['auroc']:6.4f} | {m['auprc']:6.4f} | "
            f"{m['balanced_accuracy']:6.4f} | {m['mcc']:6.4f} | "
            f"{m['f1']:6.4f} | {m['accuracy']:6.4f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    # Quick self-test: verify perfect predictions vs constant majority-class guessing
    y_dummy = np.array([1, 1, 1, 1, 0, 0])
    perfect = compute_metrics(y_dummy, np.array([0.95, 0.9, 0.85, 0.8, 0.1, 0.05]))
    all_ones = compute_metrics(y_dummy, np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.8]))

    print("=== metrics.py Self-Test ===")
    print(format_metrics_table({
        "Perfect model": perfect,
        "Always-guess-BBB+ (useless)": all_ones,
    }))