from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_score, recall_score, roc_auc_score


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, scores))
    except ValueError:
        return float("nan")


def safe_average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(average_precision_score(y_true, scores))
    except ValueError:
        return float("nan")


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, confidence_threshold: float) -> dict[str, float]:
    pred = (scores >= 0.5).astype(int)
    confidence = np.maximum(scores, 1.0 - scores)
    return {
        "auc": safe_auc(y_true, scores),
        "average_precision": safe_average_precision(y_true, scores),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)) if len(np.unique(y_true)) > 1 else float("nan"),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "posterior_confidence_mean": float(np.mean(confidence)),
        "threshold_crossing_rate": float(np.mean(confidence >= confidence_threshold))
    }
