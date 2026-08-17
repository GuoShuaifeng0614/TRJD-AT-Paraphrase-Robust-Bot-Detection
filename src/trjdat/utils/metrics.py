from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    try:
        out["auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["auc"] = float("nan")
    return out


def delta_f1_pp(clean_macro_f1: float, attacked_macro_f1: float) -> float:
    """Eq. 10 expressed in percentage points."""
    return 100.0 * (float(clean_macro_f1) - float(attacked_macro_f1))


def attack_success_rate(y_true, clean_pred, attacked_pred) -> float:
    """Eq. 11: among clean-correct accounts, fraction that become incorrect."""
    y_true = np.asarray(y_true, dtype=int)
    clean_pred = np.asarray(clean_pred, dtype=int)
    attacked_pred = np.asarray(attacked_pred, dtype=int)
    clean_correct = clean_pred == y_true
    denom = int(clean_correct.sum())
    if denom == 0:
        return float("nan")
    success = clean_correct & (attacked_pred != y_true)
    return float(success.sum() / denom)
