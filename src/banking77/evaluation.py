"""Metrics for the 77-class benchmark, computed once over a whole evaluation set.

Macro averages weight every intent equally; weighted averages weight by support.
Nothing here averages per-batch numbers.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def metrics(y_true, y_pred, labels: list[str]) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ids = list(range(len(labels)))
    out = {"accuracy": float(accuracy_score(y_true, y_pred)), "evaluation_samples": int(len(y_true))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=ids, average=avg, zero_division=0)
        out[f"{avg}_precision"], out[f"{avg}_recall"], out[f"{avg}_f1"] = float(p), float(r), float(f)
    return out


def per_class(y_true, y_pred, labels: list[str]) -> dict:
    return classification_report(y_true, y_pred, labels=list(range(len(labels))), target_names=labels,
                                 output_dict=True, zero_division=0)


def confusion(y_true, y_pred, n: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n)))


def top_confusions(cm: np.ndarray, labels: list[str], k: int = 15) -> list[dict]:
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:k]
    rows = []
    for flat in order:
        i, j = divmod(int(flat), off.shape[1])
        if off[i, j] == 0:
            break
        rows.append({"true": labels[i], "predicted": labels[j], "count": int(off[i, j])})
    return rows
