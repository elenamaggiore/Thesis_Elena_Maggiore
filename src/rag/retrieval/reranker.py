"""
reranker.py
-----------
Riordina i risultati dell'hybrid search. L'algoritmo è un punteggio lineare di componenti
normalizzate (per query), tutte con peso regolabile, così si possono testare combinazioni
diverse (grid search) e fare ablation (peso 0 = componente spenta):

    final = w_hybrid * H  +  w_prf * P  +  w_len * L

    H  punteggio dell'hybrid search (normalizzato)
    P  pseudo-relevance feedback nello spazio degli embedding: similarità (cosine) di ogni
       candidato con il centroide dei migliori `prf_top` candidati. Premia i vicini coerenti
       con il "cuore" del vicinato e penalizza gli outlier lessicali.
    L  prior di affidabilità: log(1 + n_tokens) dell'autore (dai metadati del vector DB).
       Un autore con pochi commenti ha un embedding rumoroso.

Filtro opzionale: --min-comments scarta i candidati con pochi commenti.

Con i pesi di default (w_hybrid=1, gli altri 0) il reranker restituisce lo stesso ordine
dell'hybrid: è il punto di partenza per l'ablation.

Il DB serve per vettori (P) e metadati (L, filtro): è lo stesso usato da semantic_search.
Autori presenti solo nel BM25 e non nel DB prendono 0 nelle componenti che richiedono il DB.

Output: data/retrieval/reranked_<task>_<modello>.json
(l'etichetta del vicino e gli altri metadati li recupera post_retrieval dal VectorDB)

Uso (dalla root del progetto):
    python -m src.rag.retrieval.reranker --model mentalbert --task both --w-prf 0.3 --w-len 0.1
"""
from __future__ import annotations

import argparse
import itertools
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..indexer.build_vector_db import VectorDB, l2_normalize
from .common import TASKS, Results, load_results, normalize, save_results, sort_desc

log = logging.getLogger(__name__)


def _prf_component(ids: list[str], base: np.ndarray, db: VectorDB, known: set[str],
                   top: int, normalization: str) -> np.ndarray:
    out = np.zeros(len(ids))
    pos = [i for i, a in enumerate(ids) if a in known]
    if len(pos) < 2:
        return out
    vecs = db.get_vectors([ids[i] for i in pos])  # normalizzati (ed eventualmente centrati)
    best = np.argsort(-base[pos])[:max(1, top)]
    centroid = l2_normalize(vecs[best].mean(axis=0))[0]
    out[pos] = normalize(vecs @ centroid, normalization)
    return out


def _len_component(ids: list[str], db: VectorDB, normalization: str) -> np.ndarray:
    n_tok = np.array([db.metadata.get(a, {}).get("n_tokens", 0) for a in ids], dtype=np.float64)
    return normalize(np.log1p(n_tok), normalization)


def rerank(results: Results, db: VectorDB, w_hybrid: float = 1.0, w_prf: float = 0.0,
           w_len: float = 0.0, prf_top: int = 10, min_comments: int = 0,
           normalization: str = "minmax", top_n: int | None = None) -> Results:
    known = set(db.ids)
    out: Results = {}
    for q, cands in results.items():
        if min_comments:
            cands = [(a, s) for a, s in cands
                     if db.metadata.get(a, {}).get("n_comments", 0) >= min_comments]
        if not cands:
            out[q] = []
            continue
        ids = [a for a, _ in cands]
        base = normalize(np.array([s for _, s in cands]), normalization)
        final = w_hybrid * base
        if w_prf:
            final = final + w_prf * _prf_component(ids, base, db, known, prf_top, normalization)
        if w_len:
            final = final + w_len * _len_component(ids, db, normalization)
        ranked = sort_desc(list(zip(ids, map(float, final))))
        out[q] = ranked[:top_n] if top_n else ranked
    return out


def param_grid(grid: dict[str, list]) -> Iterator[dict]:
    """Per testare le combinazioni di parametri, es.:
        for params in param_grid({"w_prf": [0, .2, .5], "w_len": [0, .1], "prf_top": [5, 10]}):
            res = rerank(hybrid_results, db, **params)
            ... (valutazione in evaluation/retrieval_metrics.py)
    """
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def run(task: str, model: str, params: dict, top_n: int | None, db_root: Path, in_dir: Path,
        out_dir: Path, input_path: Path | None = None) -> Path:
    db = VectorDB.load(Path(db_root) / f"{task}_{model}_vector")
    src = input_path or Path(in_dir) / f"hybrid_{task}_{model}.json"
    results, meta = load_results(src)
    out_res = rerank(results, db, top_n=top_n, **params)
    out = Path(out_dir) / f"reranked_{task}_{model}.json"
    save_results(out_res, out, {"method": "rerank", "task": task, "model": model,
                                "rerank_params": params, "top_n": top_n, "input": meta})
    log.info("[%s] salvato %s", task, out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=[*TASKS, "both"], default="both")
    p.add_argument("--model", default="mentalbert", help="mentalbert | psychbert")
    p.add_argument("--input", type=Path, help="default: data/retrieval/hybrid_<task>_<model>.json")
    p.add_argument("--w-hybrid", type=float, default=1.0)
    p.add_argument("--w-prf", type=float, default=0.0, help="peso del pseudo-relevance feedback")
    p.add_argument("--w-len", type=float, default=0.0, help="peso del prior di lunghezza")
    p.add_argument("--prf-top", type=int, default=10, help="quanti top candidati formano il centroide")
    p.add_argument("--min-comments", type=int, default=0, help="scarta autori con meno commenti")
    p.add_argument("--normalization", choices=["minmax", "zscore"], default="minmax")
    p.add_argument("--top-n", type=int, default=100)
    p.add_argument("--db-root", type=Path, default=Path("vector_db"))
    p.add_argument("--in-dir", type=Path, default=Path("data/retrieval"))
    p.add_argument("--out-dir", type=Path, default=Path("data/retrieval"))
    a = p.parse_args()

    params = {"w_hybrid": a.w_hybrid, "w_prf": a.w_prf, "w_len": a.w_len, "prf_top": a.prf_top,
              "min_comments": a.min_comments, "normalization": a.normalization}
    for t in (TASKS if a.task == "both" else (a.task,)):
        run(t, a.model, params, a.top_n, a.db_root, a.in_dir, a.out_dir, a.input)
