"""
eval_utils.py
-------------
Funzioni condivise dai moduli di valutazione (retrieval_metrics, personality_metrics,
rag_evaluation): lettura delle etichette, costanti MBTI, metriche binarie, bootstrap,
confronti appaiati, serializzazione JSON.

Convenzioni
    - Le etichette (test e corpora) sono i CSV prodotti da rag_preprocessing:
        data/processed/test_labels.csv, mbti_labels.csv, big_five_labels.csv
    - Big Five BINARIO: ogni tratto vale 0.0 (low) oppure 1.0 (high). `read_labels` accetta
      "low"/"high", 0/1, oppure punteggi continui (0-1 -> soglia 0.5, 0-100 -> soglia 50,
      "high" = punteggio >= soglia, come nel prompt).
    - Le 4 dicotomie vengono SEMPRE ricavate dalla stringa MBTI a 4 lettere.
      Polo "positivo" di ciascuna dicotomia: I, N, T, P (come i nomi delle colonne).
"""
from __future__ import annotations

import json
import math
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..generation.big_five_prompt import TRAITS
from ..generation.mbti_prompt import MBTI_TYPES

TYPE_IDX = {t: i for i, t in enumerate(MBTI_TYPES)}
POSITIVE_POLES = ("I", "N", "T", "P")
NEGATIVE_POLES = ("E", "S", "F", "J")
DICHOTOMY_NAMES = ("introverted", "intuitive", "thinking", "perceiving")
DICHOTOMY_LABELS = ("I/E", "N/S", "T/F", "P/J")
BINARY_MAP = {"low": 0.0, "high": 1.0}

_MBTI_VALID = re.compile(r"^([EI][NS][TF][JP])")

# SHARED[i, j] = quante lettere (0..4) hanno in comune i tipi MBTI_TYPES[i] e MBTI_TYPES[j]
SHARED = np.array([[sum(a == b for a, b in zip(x, y)) for y in MBTI_TYPES] for x in MBTI_TYPES],
                  dtype=np.int64)


# ---------------------------------------------------------------- etichette
def to_binary(series: pd.Series) -> pd.Series:
    """Colonna Big Five -> 0.0 / 1.0 / NaN. Gestisce 'low'/'high', 0/1 e punteggi continui."""
    text = series.astype("string").str.strip().str.lower()
    is_txt = text.isin(list(BINARY_MAP)).fillna(False).to_numpy(dtype=bool)
    num = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(series), np.nan)
    if is_txt.any():
        out[is_txt] = np.array([BINARY_MAP[x] for x in text[is_txt]], dtype=float)
    rest = ~is_txt & np.isfinite(num)
    if rest.any():
        v = num[rest]
        if np.isin(v, [0.0, 1.0]).all():
            out[rest] = v
        elif v.max() <= 1.0:
            out[rest] = (v >= 0.5).astype(float)
        else:
            out[rest] = (v >= 50.0).astype(float)
    return pd.Series(out, index=series.index)


def read_labels(path: Path) -> pd.DataFrame:
    """CSV di etichette -> DataFrame indicizzato per author_id, con:
         mbti            stringa a 4 lettere maiuscole oppure NaN
         i 5 tratti      0.0 (low) / 1.0 (high) / NaN
    Se una colonna manca viene creata vuota."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File delle etichette non trovato: {path}")
    df = pd.read_csv(path, dtype={"author_id": str}, low_memory=False)
    if "author_id" not in df.columns:
        raise KeyError(f"{path.name}: manca la colonna 'author_id' (trovate: {list(df.columns)})")
    df["author_id"] = df["author_id"].astype(str).str.strip()
    df = df.drop_duplicates("author_id").set_index("author_id")

    if "mbti" in df.columns:
        df["mbti"] = (df["mbti"].astype("string").str.strip().str.upper()
                      .str.extract(_MBTI_VALID, expand=False).astype(object))
    else:
        df["mbti"] = np.nan
    for t in TRAITS:
        df[t] = to_binary(df[t]) if t in df.columns else np.nan
    return df[["mbti", *TRAITS]]


def mbti_dict(df: pd.DataFrame) -> dict[str, str]:
    """{author_id: tipo} solo per gli autori con un tipo MBTI valido."""
    return {k: str(v) for k, v in df["mbti"].dropna().to_dict().items()}


def has_full_big_five(df: pd.DataFrame) -> pd.Series:
    return df[list(TRAITS)].notna().all(axis=1)


def mbti_bits(types: list[str]) -> np.ndarray:
    """(n, 4) booleano: True se la lettera è il polo positivo (I, N, T, P)."""
    return np.array([[t[i] == POSITIVE_POLES[i] for i in range(4)] for t in types], dtype=bool).reshape(-1, 4)


def bits_to_type(bits) -> str:
    return "".join(POSITIVE_POLES[i] if b else NEGATIVE_POLES[i] for i, b in enumerate(bits))


# ----------------------------------------------------------------- statistica
def nanmean(x, axis=None):
    """np.nanmean senza warning quando una fetta è tutta NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(x, axis=axis)


def corr(a, b) -> float:
    """Correlazione di Pearson; NaN se meno di 3 punti o varianza nulla."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def entropy_norm(counts, n: int) -> float:
    """Entropia di Shannon dei conteggi, normalizzata da ln(n) (0 = tutti uguali, 1 = tutti diversi)."""
    if n <= 1:
        return 0.0
    h = -sum(c / n * math.log(c / n) for c in counts if c > 0)
    return h / math.log(n)


def bootstrap_ci(stat, n: int, n_boot: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Intervallo di confidenza bootstrap (percentile) al (1-alpha). `stat(idx)` calcola la
    statistica sul campione di indici `idx` (ricampionamento degli utenti con reinserimento)."""
    if n < 2 or n_boot <= 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals[b] = stat(idx)
        except Exception:  # campione degenere: lo scarto
            vals[b] = np.nan
    vals = vals[np.isfinite(vals)]
    if len(vals) < max(10, n_boot // 10):
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2))))


def with_ci(value: float, ci: tuple[float, float]) -> dict:
    return {"value": value, "ci95": [ci[0], ci[1]]}


def mcnemar_p(a_only: int, b_only: int) -> float:
    """p-value esatto (binomiale) del test di McNemar sulle coppie discordanti."""
    if a_only + b_only == 0:
        return 1.0
    return float(stats.binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue)


def paired_diff(c_a, c_b, n_boot: int = 1000, seed: int = 42) -> dict:
    """Confronto appaiato tra due sistemi A e B dalle loro correttezze (0/1) sugli STESSI utenti.
    c_a, c_b: array (n,) oppure (n, k) (k = dicotomie o tratti). diff = media(A) - media(B), con IC
    bootstrap sugli utenti. Se 1-D aggiunge il test di McNemar (a_only = A giusto e B sbagliato)."""
    a, b = np.asarray(c_a, float), np.asarray(c_b, float)
    d = a - b
    n = len(a)
    lo, hi = bootstrap_ci(lambda i: float(np.mean(d[i])), n, n_boot, seed)
    out = {"diff": float(np.mean(d)) if n else float("nan"), "ci95": [lo, hi],
           "a_mean": float(np.mean(a)) if n else float("nan"),
           "b_mean": float(np.mean(b)) if n else float("nan"), "n": int(n)}
    if a.ndim == 1:
        x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        out.update({"a_only": x, "b_only": y, "mcnemar_p": mcnemar_p(x, y)})
    return out


# -------------------------------------------------------- metriche binarie
def balanced_accuracy(y, p) -> float:
    y, p = np.asarray(y).astype(bool), np.asarray(p).astype(bool)
    rec = []
    if y.any():
        rec.append(p[y].mean())
    if (~y).any():
        rec.append((~p[~y]).mean())
    return float(np.mean(rec)) if rec else float("nan")


def _div(a: float, b: float) -> float:
    return a / b if b else float("nan")


def binary_metrics(y, p) -> dict:
    """Metriche di una classificazione binaria (y vero, p predetto; il polo positivo è True)."""
    y, p = np.asarray(y).astype(bool), np.asarray(p).astype(bool)
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    n = tp + fp + fn + tn
    f1_pos = _div(2 * tp, 2 * tp + fp + fn)
    f1_neg = _div(2 * tn, 2 * tn + fn + fp)
    denom = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": n,
        "accuracy": _div(tp + tn, n),
        "balanced_accuracy": balanced_accuracy(y, p),
        "f1_macro": float(nanmean([f1_pos, f1_neg])),
        "f1_pos": f1_pos,
        "mcc": (tp * tn - fp * fn) / denom if denom > 0 else 0.0,  # predittore costante -> 0
        "precision_pos": _div(tp, tp + fp),
        "recall_pos": _div(tp, tp + fn),
        "recall_neg": _div(tn, tn + fp),
        "pos_rate_true": _div(tp + fn, n),
        "pos_rate_pred": _div(tp + fp, n),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


# ----------------------------------------------------------------------- I/O
def jsonable(o):
    """Converte ricorsivamente numpy/pandas in tipi JSON; NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def dump_json(obj, path: Path) -> None:
    """Scrittura atomica (file temporaneo + rinomina), come nel resto della pipeline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_csv(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
