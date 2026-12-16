"""
mmr.py
------
Diversificazione con MMR (Maximal Marginal Relevance): sceglie k vicini uno alla volta,
bilanciando la rilevanza rispetto alla query e la diversità rispetto ai vicini già scelti.
Carbonell, J. & Goldstein, J. (1998). The Use of MMR, Diversity-Based Reranking for
Reordering Documents and Producing Summaries. Proceedings of SIGIR '98.

    MMR(d) = lambda * Rel(d)  -  (1 - lambda) * Red(d, S)

    Rel(d)    rilevanza del candidato: punteggio del retrieval, normalizzato sul pool della query
              (minmax -> [0, 1]).
    S         insieme dei vicini già selezionati.
    Red(d, S) ridondanza = max sui s in S di Red(d, s)   (come nell'articolo originale).

    Red(d, s) è una media pesata di TRE componenti, tutte in [0, 1]:

        Red(d, s) = ( w_text * sim_testuale(d, s)
                    + w_mbti * stesso_tipo(d, s)
                    + w_bf   * accordo_big_five(d, s) )  /  (somma dei pesi disponibili)

        sim_testuale      cosine tra gli embedding d'autore del vector DB, tagliata a [0, 1]
                          (gli embedding sono già normalizzati, ed eventualmente centrati).
        stesso_tipo       1 se i due autori hanno lo stesso tipo MBTI, 0 altrimenti.
        accordo_big_five  frazione dei 5 tratti Big Five (dicotomici: low / high) su cui i due
                          autori hanno la STESSA etichetta: 0, 0.2, 0.4, 0.6, 0.8 oppure 1
                          (1 = profilo Big Five identico).

        Componenti mancanti: se per una coppia manca il tipo MBTI di uno dei due autori, oppure
        uno dei due non ha il profilo Big Five completo (tutti e 5 i tratti), quella componente
        viene tolta dalla coppia e i pesi rimasti vengono riscalati (al denominatore ci sono
        solo i pesi "disponibili"). La sim_testuale è sempre disponibile. I pesi quindi non
        devono sommare a 1: contano solo i rapporti.

    lambda    peso della rilevanza: 1 = nessuna diversificazione (stesso ordine di partenza),
              0 = solo diversità. Valori tipici da testare: 0.5 - 0.9.

Il primo vicino scelto è sempre il più rilevante (S è vuoto, quindi Red = 0).
Autori nel pool ma non nel vector DB (es. presenti solo nel BM25) non hanno vettore:
sim_testuale = 0 con tutti, e tipo/Big Five sconosciuti.

Questo modulo non produce file: è usato da class_balancing.py.
"""
from __future__ import annotations

import logging

import numpy as np

from ..indexer.build_vector_db import BIG_FIVE_COLS, MBTI_COL, VectorDB
from ..retrieval.common import normalize

log = logging.getLogger(__name__)

LEVEL_CODES = {"low": 0, "high": 1}


def big_five_codes(ids: list[str], db: VectorDB) -> np.ndarray:
    """Matrice (n, 5) con 0 = low, 1 = high, -1 = sconosciuto, nell'ordine di BIG_FIVE_COLS."""
    out = np.full((len(ids), len(BIG_FIVE_COLS)), -1, dtype=np.int8)
    for i, a in enumerate(ids):
        meta = db.metadata.get(a, {})
        for j, c in enumerate(BIG_FIVE_COLS):
            out[i, j] = LEVEL_CODES.get(str(meta.get(c, "")).strip().lower(), -1)
    return out


def redundancy_matrix(ids: list[str], db: VectorDB, text_weight: float = 0.5,
                      known: set[str] | None = None, mbti_weight: float = 0.25,
                      big_five_weight: float = 0.25, label_col: str = MBTI_COL) -> np.ndarray:
    """Matrice (n, n) con Red(i, j) per ogni coppia di candidati, valori in [0, 1]."""
    if min(text_weight, mbti_weight, big_five_weight) < 0:
        raise ValueError("i pesi della ridondanza devono essere >= 0")
    if text_weight + mbti_weight + big_five_weight <= 0:
        raise ValueError("almeno un peso della ridondanza deve essere > 0")
    known = known if known is not None else set(db.ids)
    n = len(ids)

    # 1) similarità testuale (embedding)
    vecs = np.zeros((n, db.dim), dtype=np.float32)
    pos = [i for i, a in enumerate(ids) if a in known]
    if pos:
        vecs[pos] = db.get_vectors([ids[i] for i in pos])
    text = np.clip(vecs @ vecs.T, 0.0, 1.0)

    # 2) stesso tipo MBTI
    types = np.array([db.metadata.get(a, {}).get(label_col) or None for a in ids], dtype=object)
    has_t = np.array([t is not None for t in types])
    both_t = has_t[:, None] & has_t[None, :]
    same_t = (types[:, None] == types[None, :]) & both_t

    # 3) accordo sui 5 tratti Big Five dicotomici (solo se entrambi hanno il profilo completo)
    codes = big_five_codes(ids, db)
    has_b = (codes >= 0).all(axis=1)
    both_b = has_b[:, None] & has_b[None, :]
    agree = (codes[:, None, :] == codes[None, :, :]).mean(axis=2)

    num = (text_weight * text
           + mbti_weight * np.where(both_t, same_t, 0.0)
           + big_five_weight * np.where(both_b, agree, 0.0))
    den = text_weight + mbti_weight * both_t + big_five_weight * both_b
    red = np.divide(num, den, out=np.zeros(num.shape, dtype=np.float64), where=den > 0)
    return np.clip(red, 0.0, 1.0)


def mmr_select(rel: np.ndarray, red: np.ndarray, k: int, lambda_: float = 0.7) -> list[int]:
    """Selezione greedy MMR. rel: (n,), red: (n, n). Restituisce gli indici scelti, in ordine
    di selezione. A parità di punteggio vince il candidato meglio piazzato nel ranking di partenza."""
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda deve essere in [0, 1]")
    n = len(rel)
    k = min(k, n)
    selected: list[int] = []
    available = np.ones(n, dtype=bool)
    max_red = np.zeros(n)  # max ridondanza di ogni candidato rispetto a S (S vuoto -> 0)
    for _ in range(k):
        score = lambda_ * rel - (1.0 - lambda_) * max_red
        score[~available] = -np.inf
        j = int(np.argmax(score))
        selected.append(j)
        available[j] = False
        max_red = np.maximum(max_red, red[j])
    return selected


def mmr_rerank(cands: list[tuple[str, float]], db: VectorDB, k: int, lambda_: float = 0.7,
               text_weight: float = 0.5, normalization: str = "minmax",
               known: set[str] | None = None, mbti_weight: float = 0.25,
               big_five_weight: float = 0.25) -> list[tuple[str, float]]:
    """cands: [(author_id, score), ...] di UNA query (il pool, es. i primi 10*k).
    Restituisce k coppie (author_id, score ORIGINALE) nell'ordine scelto da MMR."""
    if not cands:
        return []
    ids = [a for a, _ in cands]
    rel = normalize(np.array([s for _, s in cands]), normalization)
    red = redundancy_matrix(ids, db, text_weight, known, mbti_weight, big_five_weight)
    chosen = mmr_select(rel, red, k, lambda_)
    return [cands[i] for i in chosen]
