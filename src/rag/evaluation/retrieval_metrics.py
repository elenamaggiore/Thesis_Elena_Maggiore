"""
retrieval_metrics.py
--------------------
Valuta la QUALITÀ DEI VICINI recuperati, prima e indipendentemente dall'LLM. Si applica a
qualunque file di risultati della pipeline (formato common.Results):

    semantic_<task>_<modello>.json      bm25_<task>.json         hybrid_<task>_<modello>[_a<alpha>].json
    reranked_<task>_<modello>.json      final_<task>_<modello>_<strategia>.json

Non esiste una "verità" su chi sia simile a chi, quindi la rilevanza si definisce con le etichette.

TASK mbti (vicino rilevante = stesso tipo)
    p@k          quota di vicini con lo stesso tipo MBTI della query nei primi k
    lift_p@k     p@k / random_p  (quante volte meglio del caso)
    hit@k        1 se almeno un vicino nei primi k ha lo stesso tipo (la risposta giusta è "recuperabile")
    mrr          reciproco del rango del primo vicino con lo stesso tipo (su tutta la lista)
    shared@k     quota media di lettere in comune (I/E, N/S, T/F, J/P) tra query e vicini, in [0, 1]
    ndcg@k       nDCG con guadagno graduato 2^(lettere in comune) - 1; ideale calcolato sull'INTERO corpus
    knn_acc@k    accuratezza del voto di maggioranza dei primi k vicini (baseline "kNN senza LLM")
    distinct@k, entropy@k, top_share@k   diversità dei tipi tra i vicini (effetto dell'MMR)
    Riferimenti: random_p, random_hit@k, random_shared (vicini pescati a caso dal corpus),
                 majority_acc (predire sempre il tipo più frequente del corpus)

TASK big_five BINARIO (vicino rilevante = stessi livelli low/high)
    agree_<tratto>@k   quota di vicini con lo stesso livello della query su quel tratto
    knn_acc_<tratto>@k accuracy del voto di maggioranza dei k vicini (pareggio -> classe maggioritaria del corpus)
    knn_bacc_<tratto>@k balanced accuracy dello stesso voto
    auc_<tratto>@k     AUC della frazione di vicini 'high' come score per il livello vero della query
    corr_<tratto>@k    correlazione (punto-biseriale) tra frazione di vicini 'high' e livello vero
    *_macro@k          media sui 5 tratti
    profile_exact@k    quota di vicini con tutti e 5 i tratti uguali alla query; profile_hit@k: almeno uno
    Riferimenti: random_agree_macro, random_agree_<tratto>, random_profile_exact, majority_acc_macro
    (un buon retrieval deve stare sopra random_agree e il kNN sopra majority_acc)

Se una query ha meno di k risultati, per quel k non viene considerata (n@k dice quante query contano).
I vicini senza etichetta nei CSV del corpus vengono ignorati.

Uso (dalla root del progetto):
    python -m src.rag.evaluation.retrieval_metrics --task both
    python -m src.rag.evaluation.retrieval_metrics --task mbti --files data/retrieval/final_mbti_mentalbert_mmr.json
"""
from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..generation.big_five_prompt import TRAITS
from ..generation.mbti_prompt import MBTI_TYPES
from ..retrieval.common import TASKS, load_results
from .eval_utils import (SHARED, TYPE_IDX, balanced_accuracy, corr, entropy_norm, mbti_dict, nanmean,
                         read_labels, save_csv)

log = logging.getLogger(__name__)

DEFAULT_KS = (1, 3, 5, 10)
STAGE_PREFIXES = ("semantic_", "bm25_", "hybrid_", "reranked_", "final_")


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    m = np.isfinite(s) & np.isfinite(y)
    y, s = y[m].astype(bool), s[m]
    if len(y) < 2 or y.all() or (~y).all():
        return float("nan")
    return float(roc_auc_score(y, s))


# =================================================================== MBTI
def _level_counts(corpus_types: dict[str, str]) -> np.ndarray:
    """levels[q, g] = quanti autori del corpus condividono esattamente g lettere con il tipo q."""
    counts = np.zeros(len(MBTI_TYPES))
    for t in corpus_types.values():
        counts[TYPE_IDX[t]] += 1
    levels = np.zeros((len(MBTI_TYPES), 5))
    for q in range(len(MBTI_TYPES)):
        for t in range(len(MBTI_TYPES)):
            levels[q, SHARED[q, t]] += counts[t]
    return levels


def _ideal_gains(levels_q: np.ndarray, n: int) -> np.ndarray:
    out: list[int] = []
    for g in (4, 3, 2, 1, 0):
        out += [g] * int(min(n - len(out), levels_q[g]))
        if len(out) >= n:
            break
    return np.array(out, dtype=float)


def _mbti_query(q: int, nb: np.ndarray, levels: np.ndarray, ks) -> dict[str, float]:
    shared = SHARED[q, nb]
    exact = shared == 4
    out: dict[str, float] = {}
    first = np.flatnonzero(exact)
    out["mrr"] = 1.0 / (first[0] + 1) if len(first) else 0.0
    for k in ks:
        if len(nb) < k:
            continue
        s, e, types = shared[:k], exact[:k], nb[:k].tolist()
        out[f"p@{k}"] = float(e.mean())
        out[f"hit@{k}"] = float(e.any())
        out[f"shared@{k}"] = float(s.mean() / 4)
        disc = 1.0 / np.log2(np.arange(2, k + 2))
        ideal = _ideal_gains(levels[q], k)
        idcg = float(((2.0 ** ideal - 1) * disc[:len(ideal)]).sum())
        out[f"ndcg@{k}"] = float(((2.0 ** s - 1) * disc).sum() / idcg) if idcg > 0 else float("nan")
        c, first_pos = Counter(types), {}
        for pos, t in enumerate(types):
            first_pos.setdefault(t, pos)
        vote = max(c, key=lambda t: (c[t], -first_pos[t]))
        out[f"knn_acc@{k}"] = float(vote == q)
        out[f"distinct@{k}"] = float(len(c))
        out[f"entropy@{k}"] = entropy_norm(c.values(), k)
        out[f"top_share@{k}"] = max(c.values()) / k
    return out


def evaluate_mbti_retrieval(results, query_types: dict[str, str], corpus_types: dict[str, str],
                            ks=DEFAULT_KS) -> tuple[dict, dict]:
    levels = _level_counts(corpus_types)
    rows, n_no_label, n_empty = [], 0, 0
    for qid, cands in results.items():
        qt = query_types.get(qid)
        if qt is None:
            n_no_label += 1
            continue
        nb = np.array([TYPE_IDX[corpus_types[a]] for a, _ in cands if a in corpus_types], dtype=int)
        if len(nb) == 0:
            n_empty += 1
            continue
        rows.append(_mbti_query(TYPE_IDX[qt], nb, levels, ks))
    info = {"n_queries_in_file": len(results), "n_evaluated": len(rows),
            "n_without_query_label": n_no_label, "n_empty": n_empty}
    if not rows:
        return {}, info
    df = pd.DataFrame(rows)
    metrics = {c: float(df[c].mean()) for c in df.columns}
    for k in ks:
        metrics[f"n@{k}"] = int(df[f"p@{k}"].notna().sum()) if f"p@{k}" in df else 0

    # riferimenti: pescare a caso dal corpus / predire sempre il tipo più frequente
    qidx = [TYPE_IDX[query_types[q]] for q in results if q in query_types]
    if qidx:
        tot = levels[0].sum()
        p_same = np.array([levels[q, 4] / tot for q in qidx])
        metrics["random_p"] = float(p_same.mean())
        metrics["random_shared"] = float(np.mean([(levels[q] * np.arange(5)).sum() / tot / 4 for q in qidx]))
        for k in ks:
            metrics[f"random_hit@{k}"] = float(np.mean(1 - (1 - p_same) ** k))
            if f"p@{k}" in metrics and metrics["random_p"] > 0:
                metrics[f"lift_p@{k}"] = metrics[f"p@{k}"] / metrics["random_p"]
        counts = Counter(corpus_types.values())
        maj = counts.most_common(1)[0][0]
        metrics["majority_acc"] = float(np.mean([query_types[q] == maj for q in results if q in query_types]))
    return metrics, info


# ================================================================ Big Five
def evaluate_big_five_retrieval(results, query_df: pd.DataFrame, corpus_df: pd.DataFrame,
                                ks=DEFAULT_KS) -> tuple[dict, dict]:
    corpus = corpus_df[list(TRAITS)].to_numpy(dtype=float)  # 0/1/NaN
    pos = {a: i for i, a in enumerate(corpus_df.index)}
    rate = nanmean(corpus, axis=0)
    maj = (rate >= 0.5).astype(float)

    qids = [q for q, c in results.items() if q in query_df.index and c]
    true = query_df.reindex(qids)[list(TRAITS)].to_numpy(dtype=float)
    keep = np.isfinite(true).any(axis=1)
    qids, true = [q for q, k in zip(qids, keep) if k], true[keep]
    nq = len(qids)
    info = {"n_queries_in_file": len(results), "n_evaluated": nq}
    if nq == 0:
        return {}, info

    FR = {k: np.full((nq, 5), np.nan) for k in ks}   # frazione di vicini 'high'
    AG = {k: np.full((nq, 5), np.nan) for k in ks}   # quota di vicini con stesso livello
    PX = {k: np.full(nq, np.nan) for k in ks}        # quota di vicini con profilo identico
    PH = {k: np.full(nq, np.nan) for k in ks}        # almeno un vicino con profilo identico
    for i, q in enumerate(qids):
        idx = [pos[a] for a, _ in results[q] if a in pos]
        nb = corpus[idx]
        for k in ks:
            if len(nb) < k:
                continue
            sub = nb[:k]
            FR[k][i] = nanmean(sub, axis=0)
            valid = np.isfinite(sub) & np.isfinite(true[i])
            eq = (sub == true[i]) & valid
            with np.errstate(invalid="ignore", divide="ignore"):
                AG[k][i] = np.where(valid.sum(0) > 0, eq.sum(0) / np.maximum(valid.sum(0), 1), np.nan)
            if np.isfinite(true[i]).all():
                full = np.isfinite(sub).all(axis=1)
                if full.any():
                    same = (sub[full] == true[i]).all(axis=1)
                    PX[k][i], PH[k][i] = float(same.mean()), float(same.any())

    metrics: dict[str, float] = {}
    for k in ks:
        vote = np.where(np.isnan(FR[k]) | (FR[k] == 0.5), maj, (FR[k] > 0.5).astype(float))
        have = np.isfinite(FR[k])
        per = {"agree": [], "knn_acc": [], "knn_bacc": [], "auc": [], "corr": []}
        for t_i, t in enumerate(TRAITS):
            m = have[:, t_i] & np.isfinite(true[:, t_i])
            if m.sum() == 0:
                for key in per:
                    per[key].append(float("nan"))
                    metrics[f"{key}_{t}@{k}"] = float("nan")
                continue
            y, v, fr = true[m, t_i] > 0.5, vote[m, t_i] > 0.5, FR[k][m, t_i]
            vals = {"agree": float(nanmean(AG[k][m, t_i])), "knn_acc": float((y == v).mean()),
                    "knn_bacc": balanced_accuracy(y, v), "auc": _auc(y.astype(float), fr),
                    "corr": corr(fr, y.astype(float)) if m.sum() >= 3 else float("nan")}
            for key, val in vals.items():
                per[key].append(val)
                metrics[f"{key}_{t}@{k}"] = val
        for key, vals in per.items():
            metrics[f"{key}_macro@{k}"] = float(nanmean(vals))
        metrics[f"profile_exact@{k}"] = float(nanmean(PX[k]))
        metrics[f"profile_hit@{k}"] = float(nanmean(PH[k]))
        metrics[f"n@{k}"] = int(have.any(axis=1).sum())

    # riferimenti: vicino pescato a caso / classe di maggioranza / profilo identico a caso
    rand = []
    for t_i, t in enumerate(TRAITS):
        x = true[:, t_i]
        r = nanmean(rate[t_i] * x + (1 - rate[t_i]) * (1 - x))
        metrics[f"random_agree_{t}"] = float(r)
        rand.append(r)
    metrics["random_agree_macro"] = float(nanmean(rand))
    metrics["majority_acc_macro"] = float(nanmean(
        [nanmean((true[:, t_i] == maj[t_i]).astype(float)[np.isfinite(true[:, t_i])]) for t_i in range(5)]))
    full_rows = corpus[np.isfinite(corpus).all(axis=1)]
    if len(full_rows):
        prof_counts = Counter(map(tuple, full_rows.astype(int).tolist()))
        p_prof = [prof_counts.get(tuple(r.astype(int).tolist()), 0) / len(full_rows)
                  for r in true if np.isfinite(r).all()]
        metrics["random_profile_exact"] = float(np.mean(p_prof)) if p_prof else float("nan")
    return metrics, info


# ================================================================ driver
def discover_files(retrieval_dir: Path) -> list[Path]:
    return sorted(p for p in Path(retrieval_dir).glob("*.json")
                  if p.name.startswith(STAGE_PREFIXES) and not p.name.endswith(".tmp"))


def _task_of(meta: dict, path: Path) -> str | None:
    if meta.get("task") in TASKS:
        return meta["task"]
    for t in TASKS:
        if f"_{t}_" in path.name or path.name.endswith(f"_{t}.json"):
            return t
    return None


def evaluate_retrieval(files: list[Path], test_df: pd.DataFrame, corpora: dict[str, pd.DataFrame],
                       ks=DEFAULT_KS) -> pd.DataFrame:
    """Una riga per file. Colonne di identificazione + tutte le metriche."""
    rows = []
    for path in files:
        results, meta = load_results(path)
        task = _task_of(meta, path)
        if task is None or task not in corpora:
            log.warning("salto %s: task non riconosciuto o corpus mancante", path.name)
            continue
        if task == "mbti":
            m, info = evaluate_mbti_retrieval(results, mbti_dict(test_df), mbti_dict(corpora["mbti"]), ks)
        else:
            m, info = evaluate_big_five_retrieval(results, test_df, corpora["big_five"], ks)
        rows.append({"file": path.name, "stage": meta.get("method", path.name.split("_")[0]), "task": task,
                     "model": meta.get("model", ""), "alpha": meta.get("alpha", ""),
                     "strategy": meta.get("strategy", ""), **info, **m})
        log.info("[%s] %s: %d/%d query valutate", task, path.name, info["n_evaluated"], info["n_queries_in_file"])
    return pd.DataFrame(rows)


def print_retrieval_summary(df: pd.DataFrame, k: int = 10) -> None:
    if df.empty:
        print("Nessun file di retrieval valutato.")
        return
    spec = (("mbti", [f"p@{k}", "random_p", f"lift_p@{k}", f"hit@{k}", f"random_hit@{k}", "mrr",
                      f"shared@{k}", "random_shared", f"ndcg@{k}", f"knn_acc@{k}", "majority_acc",
                      f"distinct@{k}"]),
            ("big_five", [f"agree_macro@{k}", "random_agree_macro", f"knn_acc_macro@{k}", "majority_acc_macro",
                          f"knn_bacc_macro@{k}", f"auc_macro@{k}", f"profile_exact@{k}",
                          "random_profile_exact"]))
    for task, cols in spec:
        sub = df[df["task"] == task]
        cols = [c for c in cols if c in sub.columns]
        if sub.empty or not cols:
            continue
        print(f"\n=== RETRIEVAL {task.upper()} (k={k}) ===")
        print(sub[["file", *cols]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=[*TASKS, "both"], default="both")
    p.add_argument("--files", type=Path, nargs="+", help="default: tutti i file in --retrieval-dir")
    p.add_argument("--retrieval-dir", type=Path, default=Path("data/retrieval"))
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--test-labels", type=Path, help="default: <data-dir>/test_labels.csv")
    p.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    p.add_argument("--out-dir", type=Path, default=Path("data/evaluation"))
    a = p.parse_args()

    tasks = list(TASKS) if a.task == "both" else [a.task]
    test_df = read_labels(a.test_labels or a.data_dir / "test_labels.csv")
    corpora = {t: read_labels(a.data_dir / f"{t}_labels.csv") for t in tasks}
    files = a.files or discover_files(a.retrieval_dir)
    df = evaluate_retrieval(files, test_df, corpora, tuple(a.ks))
    df = df[df["task"].isin(tasks)] if not df.empty else df
    save_csv(df, a.out_dir / "retrieval_metrics.csv")
    print_retrieval_summary(df, max(a.ks))
    log.info("Salvato %s", a.out_dir / "retrieval_metrics.csv")
