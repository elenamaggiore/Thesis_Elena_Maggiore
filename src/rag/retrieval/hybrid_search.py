"""
Combines semantic search and lexical search (bm25) in a single ranking. The
proportion in which each search contributes is regulated by hyperparameter
alpha (weight of semantic search).

Both searches have already been performed; the code only reads from the
results.

The fusion method can be changed

Metodi di fusione (--method):
    linear (default)  score = alpha * sem_norm + (1 - alpha) * lex_norm
                      dove sem_norm/lex_norm sono i punteggi normalizzati per query
                      (--normalization minmax | zscore). Un autore assente da una delle
                      due liste prende 0 per quella componente.
    rrf               Reciprocal Rank Fusion: alpha/(rrf_k + rank_sem) + (1-alpha)/(rrf_k + rank_lex)
                      (usa solo i ranghi: robusto alla diversa scala dei punteggi).

alpha=1 -> solo semantico, alpha=0 -> solo BM25.

Output: data/retrieval/hybrid_<task>_<modello>.json
(con più alpha in una volta: hybrid_<task>_<modello>_a<alpha>.json)

Uso (dalla root del progetto):
    python -m src.rag.retrieval.hybrid_search --model mentalbert --task both --alpha 0.7
    python -m src.rag.retrieval.hybrid_search --model mentalbert --task mbti --alpha 0.3 0.5 0.7
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from .common import TASKS, Results, load_results, normalize, save_results, sort_desc

log = logging.getLogger(__name__)


def fuse(sem: list[tuple[str, float]], lex: list[tuple[str, float]], alpha: float = 0.5,
         method: str = "linear", normalization: str = "minmax",
         rrf_k: int = 60) -> list[tuple[str, float]]:
    """Fonde due liste di (author_id, score) di UNA query."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha deve essere in [0, 1]")
    combined: dict[str, float] = {}

    if method == "linear":
        for weight, lst in ((alpha, sem), (1.0 - alpha, lex)):
            if not lst or weight == 0.0:
                continue
            scores = normalize(np.array([s for _, s in lst]), normalization)
            for (a, _), s in zip(lst, scores):
                combined[a] = combined.get(a, 0.0) + weight * float(s)
    elif method == "rrf":
        for weight, lst in ((alpha, sem), (1.0 - alpha, lex)):
            for rank, (a, _) in enumerate(sort_desc(lst), start=1):
                combined[a] = combined.get(a, 0.0) + weight / (rrf_k + rank)
    else:
        raise ValueError(f"metodo sconosciuto: {method}")

    # autori presenti in una sola lista ma con peso 0 sull'altra: restano comunque nel pool
    for lst in (sem, lex):
        for a, _ in lst:
            combined.setdefault(a, 0.0)
    return sort_desc(list(combined.items()))


def hybrid(sem: Results, lex: Results, alpha: float = 0.5, method: str = "linear",
           normalization: str = "minmax", rrf_k: int = 60, top_n: int | None = 100) -> Results:
    """Fonde i risultati di tutte le query (devono avere gli stessi query_id)."""
    only_sem, only_lex = set(sem) - set(lex), set(lex) - set(sem)
    if only_sem or only_lex:
        log.warning("Query non in comune (%d solo semantiche, %d solo BM25): uso l'unione, "
                    "con lista vuota per la parte mancante", len(only_sem), len(only_lex))
    out: Results = {}
    for q in list(sem) + [q for q in lex if q not in sem]:
        fused = fuse(sem.get(q, []), lex.get(q, []), alpha, method, normalization, rrf_k)
        out[q] = fused[:top_n] if top_n else fused
    return out


def run(task: str, model: str, alphas: list[float], method: str, normalization: str, rrf_k: int,
        top_n: int, in_dir: Path, out_dir: Path) -> list[Path]:
    sem, sem_meta = load_results(Path(in_dir) / f"semantic_{task}_{model}.json")
    lex, lex_meta = load_results(Path(in_dir) / f"bm25_{task}.json")
    outs = []
    for alpha in alphas:
        res = hybrid(sem, lex, alpha, method, normalization, rrf_k, top_n)
        suffix = f"_a{alpha:g}" if len(alphas) > 1 else ""
        out = Path(out_dir) / f"hybrid_{task}_{model}{suffix}.json"
        save_results(res, out, {"method": "hybrid", "task": task, "model": model, "alpha": alpha,
                                "fusion": method, "normalization": normalization, "rrf_k": rrf_k,
                                "top_n": top_n, "semantic": sem_meta, "bm25": lex_meta})
        log.info("[%s] alpha=%g -> %s", task, alpha, out)
        outs.append(out)
    return outs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=[*TASKS, "both"], default="both")
    p.add_argument("--model", default="mentalbert", help="mentalbert | psychbert")
    p.add_argument("--alpha", type=float, nargs="+", default=[0.5],
                   help="peso del semantico (0 = solo BM25, 1 = solo semantico); più valori ammessi")
    p.add_argument("--method", choices=["linear", "rrf"], default="linear")
    p.add_argument("--normalization", choices=["minmax", "zscore"], default="minmax")
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--top-n", type=int, default=100,
                   help="quanti vicini tenere per query (es. 10*k con k=10)")
    p.add_argument("--in-dir", type=Path, default=Path("data/retrieval"))
    p.add_argument("--out-dir", type=Path, default=Path("data/retrieval"))
    a = p.parse_args()

    for t in (TASKS if a.task == "both" else (a.task,)):
        run(t, a.model, a.alpha, a.method, a.normalization, a.rrf_k, a.top_n, a.in_dir, a.out_dir)
