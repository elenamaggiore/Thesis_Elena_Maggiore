# Libraries
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata

# Metrics to compute
METRICS = [
    "auc",
    "balanced_accuracy",
    "mcc",
    "accuracy",
    "macro_f1",
    "f1_pos",
]

# Computes binary metrics
def binary_metrics(y, p, thr=0.5):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    # Validation checks
    if len(y) == 0:
        raise ValueError("Empty dataset.")
    if len(y) != len(p):
        raise ValueError("Different lengths for y and p.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary (0/1).")
    if not np.isfinite(p).all():
        raise ValueError("Probabilities contain NaN or Inf.")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be in [0, 1].")

    # Confuion matrix
    yh = (p >= thr).astype(int)
    tp = float(((yh == 1) & (y == 1)).sum())
    tn = float(((yh == 0) & (y == 0)).sum())
    fp = float(((yh == 1) & (y == 0)).sum())
    fn = float(((yh == 0) & (y == 1)).sum())

    n = len(y)
    npos = int(y.sum())
    nneg = n - npos

    tpr = tp / (tp + fn) if tp + fn else np.nan
    tnr = tn / (tn + fp) if tn + fp else np.nan

    # Balanced Accuracy
    balanced_accuracy = (
        float(np.nanmean([tpr, tnr]))
        if not (np.isnan(tpr) and np.isnan(tnr))
        else np.nan
    )

    f1_pos = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0.0
    )

    f1_neg = (
        2 * tn / (2 * tn + fn + fp)
        if 2 * tn + fn + fp else 0.0
    )

    denominator = np.sqrt(
        (tp + fp) *
        (tp + fn) *
        (tn + fp) *
        (tn + fn)
    )

    # MCC
    mcc = (
        (tp * tn - fp * fn) / denominator
        if denominator else 0.0
    )

    # AUC
    if npos > 0 and nneg > 0:

        ranks = rankdata(p)

        auc = (
            ranks[y == 1].sum()
            - npos * (npos + 1) / 2
        ) / (npos * nneg)

    else:
        auc = np.nan

    return {
        "n": n,
        "pos_rate": float(y.mean()),
        "majority_acc": float(max(y.mean(), 1 - y.mean())),
        "threshold": float(thr),
        "accuracy": float((tp + tn) / n),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": float((f1_pos + f1_neg) / 2),
        "f1_pos": float(f1_pos),
        "mcc": float(mcc),
        "auc": float(auc),
    }


# Best threshold is the one that maximises MCC
def select_threshold(y, p):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    unique = np.unique(p)
    midpoints = (
        (unique[:-1] + unique[1:]) / 2
        if len(unique) > 1
        else np.array([])
    )
    candidates = np.concatenate([
        [0.0],
        midpoints,
        [1.0],
    ])

    best_thr = 0.5
    best_mcc = -np.inf

    for thr in candidates:

        mcc = binary_metrics(y, p, thr)["mcc"]

        if (
            mcc > best_mcc + 1e-10
            or (
                abs(mcc - best_mcc) <= 1e-10
                and abs(thr - 0.5) < abs(best_thr - 0.5)
            )
        ):

            best_mcc = mcc
            best_thr = float(thr)

    return best_thr, float(best_mcc)


# Fix
def val_metrics(y, p, thr=0.5):
    return binary_metrics(y, p, thr)
