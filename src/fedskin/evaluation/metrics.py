"""Evaluation metrics for classification experiments."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
) -> dict[str, Any]:
    """Compute standard multi-class classification metrics."""

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(num_classes)),
        ).tolist(),
    }

    try:
        y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
        metrics["multiclass_auc"] = float(
            roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr")
        )
    except ValueError:
        metrics["multiclass_auc"] = None

    return metrics


__all__ = ["compute_classification_metrics"]
