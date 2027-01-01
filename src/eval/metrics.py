
"""
metrics.py

Metriche binarie a livello di autore.

Metriche:
- ROC-AUC
- Balanced Accuracy
- MCC
- Accuracy
- Macro-F1
- F1 positivo

La soglia viene selezionata sulla validation massimizzando MCC.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


METRICS = [
    "auc",
    "balanced_accuracy",
    "mcc",
    "accuracy",
    "macro_f1",
    "f1_pos",
]


def binary_metrics(y, p, thr=0.5):
    """
    Calcola le metriche binarie.

    Args:
        y: etichette reali 0/1
        p: probabilità della classe positiva
        thr: soglia decisionale

    Returns:
        Dizionario delle metriche.
    """

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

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

    mcc = (
        (tp * tn - fp * fn) / denominator
        if denominator else 0.0
    )

    # ROC-AUC tramite rank statistic.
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


def select_threshold(y, p):
    """
    Seleziona la soglia sulla validation massimizzando MCC.

    Considera tutte le possibili separazioni tra probabilità
    distinte, compresi i casi in cui tutte le predizioni
    appartengono alla stessa classe.

    In caso di parità seleziona la soglia più vicina a 0.5.
    """

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    if len(y) == 0 or len(y) != len(p):
        raise ValueError("Invalid validation data.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary.")

    if not np.isfinite(p).all():
        raise ValueError("Invalid validation probabilities.")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be in [0, 1].")

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Validation must contain both classes."
        )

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
            mcc > best_mcc + 1e-12
            or (
                abs(mcc - best_mcc) <= 1e-12
                and abs(thr - 0.5) < abs(best_thr - 0.5)
            )
        ):

            best_mcc = mcc
            best_thr = float(thr)

    return best_thr, float(best_mcc)


# Compatibilità con gli eventuali script precedenti.
def val_metrics(y, p, thr=0.5):
    return binary_metrics(y, p, thr)
