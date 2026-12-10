"""Classification metrics for the traditional-ML comparison.

Every number here is computed from a held-out split; nothing is hard-coded.
The confusion matrix is written in full to the evaluation folder, while the
model manifest keeps it only for small label sets so the JSON stays readable.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def evaluate_classifier(estimator, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Score one fitted estimator and record prediction cost per sample."""
    started = time.perf_counter()
    predictions = estimator.predict(X_test)
    elapsed = time.perf_counter() - started

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predictions, average=None, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_test, predictions, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_test, predictions, average="weighted", zero_division=0
    )
    labels = sorted({str(label) for label in y_test} | {str(label) for label in predictions})
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    per_class = {}
    for index, label in enumerate(labels):
        per_class[str(label)] = {
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }

    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision_macro": round(float(macro[0]), 4),
        "recall_macro": round(float(macro[1]), 4),
        "f1_macro": round(float(macro[2]), 4),
        "precision_weighted": round(float(weighted[0]), 4),
        "recall_weighted": round(float(weighted[1]), 4),
        "f1_weighted": round(float(weighted[2]), 4),
        "predict_ms_per_sample": round(elapsed * 1000 / max(1, len(y_test)), 4),
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
        "test_samples": int(len(y_test)),
    }
