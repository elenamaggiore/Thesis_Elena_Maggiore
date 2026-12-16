"""
class_balancing.py
------------------
Post-retrieval: dal pool dei primi 10*k candidati di ogni utente TEST sceglie i k vicini
finali da dare all'LLM. Due strategie (parametro --strategy):

    top_k   (baseline)  i primi k del ranking, senza fare nulla.
    mmr                 si riordina il pool 10*k con MMR (mmr.py) e si tengono k vicini:
                        meno vicini "tutti dello stesso tipo", quindi classi più bilanciate.

La ridondanza dell'MMR ha tre componenti, con pesi regolabili:
    --text-weight       similarità testuale (cosine tra embedding d'autore)
    --mbti-weight       stesso tipo MBTI
    --big-five-weight   accordo sui 5 tratti Big Five dicotomici (low / high)
Se per una coppia una componente non è disponibile (tipo MBTI o profilo Big Five completo
mancante), viene tolta e i pesi rimasti si riscalano: i pesi non devono sommare a 1.

Il pool è `pool_factor * k` (default 10 * k) candidati: se il retrieval ne ha restituiti meno,
si usano quelli disponibili.

Input:  data/retrieval/reranked_<task>_<modello>.json
        (se il reranker non è stato usato: --input data/retrieval/hybrid_<task>_<modello>.json)
Output: data/retrieval/final_<task>_<modello>_<strategia>.json   (formato common.Results,
        ordinato come scelto dalla strategia; lo score è quello ORIGINALE del retrieval)

Le etichette dei vicini si recuperano dal VectorDB con `neighbors_with_labels`
(è la funzione da usare in llm_generator.py).

Nota: MBTI e Big Five della ridondanza vengono letti dai metadati del DB del task. Nel DB
`mbti` solo gli autori che hanno anche il Big Five completo in author_profiles contribuiscono
alla componente Big Five (per gli altri la componente viene tolta); vale il simmetrico per
il tipo MBTI nel DB `big_five`. Il programma stampa quanti autori hanno ciascuna etichetta.

Uso (dalla root del progetto):
    python -m src.rag.post_retrieval.class_balancing --model mentalbert --task both --k 10 --strategy top_k
    python -m src.rag.post_retrieval.class_balancing --model mentalbert --task both --k 10 \
        --strategy mmr --lambda 0.7 --text-weight 0.5 --mbti-weight 0.25 --big-five-weight 0.25
"""
from __future__ import annotations

import argparse
import logging
import math
from collections import Counter
from pathlib import Path

from ..indexer.build_vector_db import BIG_FIVE_COLS, MBTI_COL, VectorDB
from ..retrieval.common import TASKS, Results, load_results, resolve_db_dir, save_results
from .mmr import big_five_codes, mmr_rerank

log = logging.getLogger(__name__)

STRATEGIES = ("top_k", "mmr")


# ------------------------------------------------------------------ selezione
def select_neighbors(results: Results, db: VectorDB, k: int = 10, strategy: str = "top_k",
                     pool_factor: int = 10, lambda_: float = 0.7, text_weight: float = 0.5,
                     normalization: str = "minmax", mbti_weight: float = 0.25,
                     big_five_weight: float = 0.25) -> Results:
    """Per ogni query restituisce i k vicini finali scelti dal pool dei primi pool_factor*k."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategia sconosciuta: {strategy} (scegli tra {STRATEGIES})")
    if k < 1 or pool_factor < 1:
        raise ValueError("k e pool_factor devono essere >= 1")
    pool_size = pool_factor * k
    known = set(db.ids) if strategy == "mmr" else None  # calcolato una volta sola

    out: Results = {}
    n_short = 0
    for q, cands in results.items():
        pool = cands[:pool_size]  # già ordinati per score decrescente
        if len(pool) < k:
            n_short += 1
        if strategy == "top_k":
            out[q] = pool[:k]
        else:
            out[q] = mmr_rerank(pool, db, k, lambda_, text_weight, normalization, known,
                                mbti_weight, big_five_weight)
    if n_short:
        log.warning("%d query con meno di k=%d candidati nel pool: restituiti quelli disponibili",
                    n_short, k)
    return out


def neighbors_with_labels(results: Results, db: VectorDB) -> dict[str, list[dict]]:
    """{query_id: [{"author_id", "score", ...metadati e etichette del vicino}, ...]}
    Per llm_generator.py: le etichette (mbti, openness, ...) vengono dal VectorDB."""
    return {q: [{"author_id": a, "score": s, **db.get_metadata([a])[0]} for a, s in r]
            for q, r in results.items()}


# ----------------------------------------------------------------- diagnostica
def label_coverage(db: VectorDB) -> dict:
    """Quanti autori del DB hanno il tipo MBTI e quanti il profilo Big Five completo."""
    n = len(db.ids)
    codes = big_five_codes(db.ids, db)
    n_mbti = sum(bool(db.metadata.get(a, {}).get(MBTI_COL)) for a in db.ids)
    n_bf = int((codes >= 0).all(axis=1).sum()) if n else 0
    return {"n_authors": n, "with_mbti": n_mbti, "with_big_five": n_bf}


def diversity_stats(results: Results, db: VectorDB) -> dict:
    """Quanto sono bilanciate le classi dei vicini scelti.

    MBTI (solo vicini con tipo noto):
      avg_distinct_types   numero medio di tipi MBTI diversi per query
      avg_norm_entropy     entropia normalizzata media dei tipi per query (0 = tutti uguali, 1 = uniforme)
      top_type_share       quota media del tipo più frequente in ogni query
      distribution         conteggio globale dei tipi sui vicini scelti
    Big Five (solo vicini con profilo completo):
      avg_distinct_bf_profiles  numero medio di profili Big Five (combinazioni low/high) diversi per query
      bf_majority_share         per ogni tratto, quota dell'etichetta più frequente (0.5 = bilanciato,
                                1 = tutti uguali), mediata sui 5 tratti e sulle query
      bf_high_share             quota media di vicini 'high' per ciascun tratto
    """
    distinct, entropy, top_share, total = [], [], [], Counter()
    bf_distinct, bf_majority = [], []
    bf_high = {c: [] for c in BIG_FIVE_COLS}

    for r in results.values():
        ids = [a for a, _ in r]

        types = [t for t in (m.get(MBTI_COL) for m in db.get_metadata(ids)) if t]
        if types:
            c = Counter(types)
            total.update(c)
            n = len(types)
            distinct.append(len(c))
            top_share.append(max(c.values()) / n)
            h = -sum(v / n * math.log(v / n) for v in c.values())
            entropy.append(h / math.log(n) if n > 1 else 0.0)

        codes = big_five_codes(ids, db)
        codes = codes[(codes >= 0).all(axis=1)]  # solo profili completi
        if len(codes):
            n = len(codes)
            bf_distinct.append(len({tuple(row) for row in codes.tolist()}))
            share_high = codes.mean(axis=0)  # frazione di 'high' per tratto
            bf_majority.append(float((abs(share_high - 0.5) + 0.5).mean()))
            for c_name, s in zip(BIG_FIVE_COLS, share_high):
                bf_high[c_name].append(float(s))

    avg = lambda x: round(sum(x) / len(x), 4)
    stats: dict = {"n_queries_with_types": len(distinct)}
    if distinct:
        stats.update({"avg_distinct_types": avg(distinct), "avg_norm_entropy": avg(entropy),
                      "top_type_share": avg(top_share), "distribution": dict(total.most_common())})
    stats["n_queries_with_big_five"] = len(bf_distinct)
    if bf_distinct:
        stats.update({"avg_distinct_bf_profiles": avg(bf_distinct), "bf_majority_share": avg(bf_majority),
                      "bf_high_share": {c: avg(v) for c, v in bf_high.items()}})
    return stats


# ------------------------------------------------------------------------ run
def run(task: str, model: str, k: int, strategy: str, pool_factor: int, lambda_: float,
        text_weight: float, normalization: str, db_root: Path, in_dir: Path, out_dir: Path,
        input_path: Path | None = None, db_dir: Path | None = None,
        mbti_weight: float = 0.25, big_five_weight: float = 0.25) -> Path:
    db = VectorDB.load(Path(db_dir) if db_dir else resolve_db_dir(db_root, task, model))
    src = input_path or Path(in_dir) / f"reranked_{task}_{model}.json"
    results, meta = load_results(src)
    log.info("[%s] %d query da %s", task, len(results), src)

    cov = label_coverage(db)
    log.info("[%s] etichette nel DB: %d autori | con MBTI: %d | con Big Five completo: %d",
             task, cov["n_authors"], cov["with_mbti"], cov["with_big_five"])
    if strategy == "mmr":
        if not cov["with_mbti"] and mbti_weight > 0:
            log.warning("[%s] nessun autore ha il tipo MBTI: la componente MBTI della ridondanza sarà assente", task)
        if not cov["with_big_five"] and big_five_weight > 0:
            log.warning("[%s] nessun autore ha il Big Five completo: la componente Big Five della "
                        "ridondanza sarà assente", task)

    final = select_neighbors(results, db, k, strategy, pool_factor, lambda_, text_weight, normalization,
                             mbti_weight, big_five_weight)

    stats = diversity_stats(final, db)
    log.info("[%s] %s | k=%d | diversità: %s", task, strategy, k, stats)

    out = Path(out_dir) / f"final_{task}_{model}_{strategy}.json"
    save_results(final, out, {"method": "class_balancing", "task": task, "model": model,
                              "strategy": strategy, "k": k, "pool_factor": pool_factor,
                              "lambda": lambda_, "text_weight": text_weight,
                              "mbti_weight": mbti_weight, "big_five_weight": big_five_weight,
                              "normalization": normalization, "label_coverage": cov,
                              "diversity": stats, "input": meta})
    log.info("[%s] salvato %s", task, out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=[*TASKS, "both"], default="both")
    p.add_argument("--model", default="mentalbert", help="mentalbert | psychbert")
    p.add_argument("--k", type=int, default=10, help="numero di vicini finali per l'LLM")
    p.add_argument("--strategy", choices=STRATEGIES, default="top_k",
                   help="top_k = primi k del ranking | mmr = diversificazione sul pool 10*k")
    p.add_argument("--pool-factor", type=int, default=10, help="il pool è pool_factor * k candidati")
    p.add_argument("--lambda", dest="lambda_", type=float, default=0.7,
                   help="MMR: peso della rilevanza (1 = nessuna diversificazione)")
    p.add_argument("--text-weight", type=float, default=0.5,
                   help="MMR: peso della similarità testuale nella ridondanza")
    p.add_argument("--mbti-weight", type=float, default=0.25,
                   help="MMR: peso dello stesso tipo MBTI nella ridondanza")
    p.add_argument("--big-five-weight", type=float, default=0.25,
                   help="MMR: peso dell'accordo sui 5 tratti Big Five (low/high) nella ridondanza")
    p.add_argument("--normalization", choices=["minmax", "zscore"], default="minmax")
    p.add_argument("--input", type=Path, help="default: data/retrieval/reranked_<task>_<model>.json")
    p.add_argument("--db-root", type=Path, default=Path("vector_db"))
    p.add_argument("--db-dir", type=Path,
                   help="cartella esatta del vector DB (con config.json); richiede --task mbti o big_five")
    p.add_argument("--in-dir", type=Path, default=Path("data/retrieval"))
    p.add_argument("--out-dir", type=Path, default=Path("data/retrieval"))
    a = p.parse_args()

    if a.db_dir and a.task == "both":
        p.error("--db-dir indica un solo DB: usa --task mbti oppure --task big_five")
    if min(a.text_weight, a.mbti_weight, a.big_five_weight) < 0 or \
            a.text_weight + a.mbti_weight + a.big_five_weight <= 0:
        p.error("i pesi della ridondanza devono essere >= 0 e almeno uno > 0")
    for t in (TASKS if a.task == "both" else (a.task,)):
        run(t, a.model, a.k, a.strategy, a.pool_factor, a.lambda_, a.text_weight, a.normalization,
            a.db_root, a.in_dir, a.out_dir, a.input, a.db_dir, a.mbti_weight, a.big_five_weight)
