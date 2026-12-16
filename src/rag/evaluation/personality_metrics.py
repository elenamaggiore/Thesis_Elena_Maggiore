"""
personality_metrics.py
----------------------
Valuta le PREDIZIONI dell'LLM (output di llm_generator.py) contro le etichette vere del test set.
Contiene solo funzioni (nessun I/O): le usa rag_evaluation.py.

======================================================================= MBTI
Metrica principale: le 4 DICOTOMIE (I/E, N/S, T/F, P/J), perché i 16 tipi sono quasi
impossibili da separare. Per ciascuna: accuracy, balanced accuracy, macro-F1, MCC, AUC
(AUC dalla probabilità marginale ricavata dalle probabilità sui tipi). Media sulle 4.
Metriche sui 16 tipi (secondarie): accuracy, top-2/top-3, lettere giuste su 4, macro/weighted-F1,
balanced accuracy, kappa.
Probabilistiche: NLL, Brier (16 classi), ECE, confidenza media (verbalizzata dall'LLM: NON è
calibrata, va riportata ma non interpretata come probabilità vera).
Baseline (sugli STESSI utenti):
    majority_type     predice sempre il tipo più frequente del corpus
    majority_letters  predice per ogni dicotomia il polo più frequente del corpus (la baseline
                      giusta per le dicotomie: ~ "sempre I e N")
    knn_type_vote     voto di maggioranza dei tipi dei vicini mostrati all'LLM
    knn_letter_vote   voto di maggioranza dei vicini dicotomia per dicotomia
    prior_sampling    accuracy attesa campionando dal prior del corpus
Confronti appaiati LLM - baseline: differenza di accuracy con IC bootstrap e McNemar.
Analisi RAG: LLM vs kNN, quanti vicini avevano il tipo giusto, distribuzione delle predizioni.

================================================================ BIG FIVE (binario)
Ogni tratto è low (0) / high (1). Per ciascun tratto e in media (macro):
accuracy, balanced accuracy, macro-F1, MCC, tasso di "high" predetto vs vero (bias).
Baseline: classe di maggioranza del corpus, voto di maggioranza dei vicini, sempre-high,
sempre-low, campionamento dal prior; AUC dello score kNN (frazione di vicini "high").
Riferimento: accuracy dell'oracolo di maggioranza sul test (limite superiore dei predittori banali).
Confronti appaiati LLM - maggioranza / kNN (IC bootstrap + McNemar per tratto).
Profilo: match esatto dei 5 tratti e hamming.

Tutti i valori principali hanno un IC al 95% via bootstrap sugli utenti.

================================================================ AGGIUNTE (v2)
Le probabilita' verbalizzate dall'LLM non sono calibrate, ma ordinano gli utenti. Oltre alle metriche
a soglia 0.5 si riportano quindi:
    AUC con IC95% bootstrap (MBTI: probabilita' marginale di ogni dicotomia; Big Five: probability_high),
        p-value (Mann-Whitney, equivalente al test AUC = 0.5) e differenza di AUC rispetto al kNN con IC.
    Soglia "prior-matched": per ogni dicotomia/tratto si predice il polo positivo per la quota di utenti
        con score piu' alto pari alla frequenza del polo nel CORPUS (nessuna etichetta del test, nessun
        parametro libero; i pareggi si rompono con un rumore a seme fisso). Elimina il collasso sul polo
        maggioritario. Si valuta con balanced accuracy / MCC: l'accuracy semplice resta strutturalmente
        favorevole alla baseline "sempre il polo piu' frequente". La soglia dipende dalla distribuzione
        degli score sul test (e' transduttiva), non dalle sue etichette.
    Brier e log-loss delle probabilita' confrontati con il prior del corpus (skill score: > 0 = meglio del
        prior, < 0 = peggio) e NLL/Brier sui 16 tipi contro il prior.
    Correzione di Holm-Bonferroni sui 4 dicotomie / 5 tratti, separatamente per ogni famiglia di test.
"""
from __future__ import annotations

import math
import re
import warnings
from collections import Counter

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

from ..generation.big_five_prompt import TRAITS
from ..generation.mbti_prompt import MBTI_TYPES
from .eval_utils import (DICHOTOMY_LABELS, POSITIVE_POLES, TYPE_IDX, balanced_accuracy, binary_metrics,
                         bits_to_type, bootstrap_ci, entropy_norm, mbti_bits, mcnemar_p, nanmean,
                         paired_diff, with_ci)

PROB_EPS = 1e-4  # probabilità minima assegnata a un tipo non elencato dall'LLM (per NLL)
DICH_KEYS = ("accuracy", "balanced_accuracy", "f1_macro", "mcc")


def _auc(y, score) -> float:
    y, s = np.asarray(y).astype(bool), np.asarray(score, float)
    m = np.isfinite(s)
    y, s = y[m], s[m]
    if len(y) == 0 or y.all() or (~y).all():
        return float("nan")
    return float(roc_auc_score(y, s))


# ================================================================== MBTI
def _fast_auc(y, s) -> float:
    """AUC via ranghi (veloce, per il bootstrap). Ignora le coppie non finite; NaN se manca una classe."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = y[m] > 0.5, s[m]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _auc_pvalue(y, score) -> float:
    """p-value bilaterale di AUC = 0.5 (Mann-Whitney U)."""
    y, s = np.asarray(y).astype(bool), np.asarray(score, float)
    m = np.isfinite(s)
    y, s = y[m], s[m]
    if len(y) == 0 or y.all() or (~y).all():
        return float("nan")
    return float(stats.mannwhitneyu(s[y], s[~y], alternative="two-sided").pvalue)


def holm_adjust(pvals: dict) -> dict:
    """Holm-Bonferroni (controlla la FWER). I NaN restano NaN e non entrano nella famiglia."""
    items = [(k, p) for k, p in pvals.items() if p is not None and np.isfinite(p)]
    out = {k: float("nan") for k in pvals}
    m, running = len(items), 0.0
    for rank, (k, p) in enumerate(sorted(items, key=lambda kv: kv[1])):
        running = max(running, min(1.0, (m - rank) * p))
        out[k] = running
    return out


def _holm_block(pvals: dict) -> dict:
    adj = holm_adjust(pvals)
    return {k: {"p": float(p), "p_holm": float(adj[k])} for k, p in pvals.items()}


def prior_matched(score, rate: float, noise) -> np.ndarray:
    """Soglia agganciata al prior: True per la quota `rate` di utenti con score piu' alto.
    `rate` = frequenza del polo positivo nel CORPUS (mai nel test). `noise` rompe i pareggi
    in modo riproducibile (stessa lunghezza di score)."""
    s = np.asarray(score, float)
    out = np.zeros(len(s), dtype=bool)
    if len(s) == 0:
        return out
    k = int(round(float(rate) * len(s)))
    order = np.lexsort((np.asarray(noise, float), -np.where(np.isfinite(s), s, -np.inf)))
    out[order[:k]] = True
    return out


def prob_scores(y, p, prior_rate: float, n_boot: int = 1000, seed: int = 42) -> dict:
    """Brier e log-loss di una probabilita' binaria contro il prior costante del corpus.
    skill = 1 - errore/errore_prior (>0 meglio del prior, <0 peggio). IC bootstrap sul Brier skill."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    r = float(np.clip(prior_rate, 1e-6, 1 - 1e-6))
    b, b0 = (p - y) ** 2, (r - y) ** 2
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll0 = -(y * np.log(r) + (1 - y) * np.log(1 - r))

    def skill(num, den):
        return 1.0 - num.mean() / den.mean() if den.mean() > 0 else float("nan")

    return {"brier": float(b.mean()), "brier_prior": float(b0.mean()), "brier_skill": float(skill(b, b0)),
            "brier_skill_ci95": list(bootstrap_ci(lambda i: skill(b[i], b0[i]), len(y), n_boot, seed)),
            "logloss": float(ll.mean()), "logloss_prior": float(ll0.mean()), "logloss_skill": float(skill(ll, ll0))}


def _prior_probabilistic(y_true: list[str], vec: np.ndarray) -> dict:
    """NLL e Brier (16 classi) di una distribuzione FISSA sui tipi (prior), per confronto con l'LLM."""
    idx = [TYPE_IDX[t] for t in y_true]
    nll = float(np.mean(-np.log(np.maximum(vec[idx], PROB_EPS))))
    onehot = np.eye(len(MBTI_TYPES))[idx]
    return {"nll": nll, "brier": float(((vec[None, :] - onehot) ** 2).sum(axis=1).mean())}


def mbti_discrimination(bt: np.ndarray, marg: np.ndarray, knn_frac: np.ndarray, pole_rate: np.ndarray,
                        n_boot: int = 1000, seed: int = 42) -> dict:
    """AUC (con IC, p-value, differenza dal kNN), Brier/log-loss vs prior e soglia prior-matched
    per le 4 dicotomie. bt: (n,4) bool vero; marg: (n,4) P(polo positivo) dell'LLM;
    knn_frac: (n,4) frazione di vicini sul polo positivo; pole_rate: (4,) frequenza nel corpus."""
    n = len(bt)
    noise = np.random.default_rng(seed).random((n, 4))
    out: dict = {"auc": {}, "auc_ci95": {}, "auc_p": {}, "knn_auc": {}, "auc_diff_vs_knn": {}, "prob_scores": {}}
    for i, lab in enumerate(DICHOTOMY_LABELS):
        y, s, k = bt[:, i], marg[:, i], knn_frac[:, i]
        out["auc"][lab] = _auc(y, s)
        out["auc_ci95"][lab] = list(bootstrap_ci(lambda idx: _fast_auc(y[idx], s[idx]), n, n_boot, seed))
        out["auc_p"][lab] = _auc_pvalue(y, s)
        ok = np.isfinite(k)
        if ok.sum() >= 2:
            yk, sk, kk = y[ok], s[ok], k[ok]
            out["knn_auc"][lab] = _auc(yk, kk)
            out["auc_diff_vs_knn"][lab] = {
                "diff": _auc(yk, sk) - _auc(yk, kk),
                "ci95": list(bootstrap_ci(lambda idx: _fast_auc(yk[idx], sk[idx]) - _fast_auc(yk[idx], kk[idx]),
                                          len(yk), n_boot, seed))}
        out["prob_scores"][lab] = prob_scores(y, s, pole_rate[i], n_boot, seed)
    out["auc_macro"] = float(nanmean(list(out["auc"].values())))
    out["auc_macro_ci95"] = list(bootstrap_ci(
        lambda idx: float(nanmean([_fast_auc(bt[idx, j], marg[idx, j]) for j in range(4)])), n, n_boot, seed))
    rows = np.flatnonzero(np.isfinite(knn_frac).all(axis=1))
    if len(rows) >= 2:
        def _diff(idx):
            r = rows[idx]
            return float(nanmean([_fast_auc(bt[r, j], marg[r, j]) - _fast_auc(bt[r, j], knn_frac[r, j])
                                  for j in range(4)]))
        out["auc_macro_diff_vs_knn"] = {"diff": _diff(np.arange(len(rows))),
                                        "ci95": list(bootstrap_ci(_diff, len(rows), n_boot, seed))}
    out["brier_skill_macro"] = float(nanmean([d["brier_skill"] for d in out["prob_scores"].values()]))
    out["logloss_skill_macro"] = float(nanmean([d["logloss_skill"] for d in out["prob_scores"].values()]))

    # ---- soglia prior-matched
    def _bits(idx):
        return np.column_stack([prior_matched(marg[idx, j], pole_rate[j], noise[idx, j]) for j in range(4)])

    def _bacc(idx):
        b = _bits(idx)
        return float(nanmean([balanced_accuracy(bt[idx, j], b[:, j]) for j in range(4)]))

    pm = _bits(np.arange(n))
    per, macro = dichotomy_block(bt, pm)
    out["prior_matched"] = {"dichotomies": per, "macro": macro,
                            "bacc_ci95": list(bootstrap_ci(_bacc, n, n_boot, seed)),
                            "pos_rate_pred": {lab: float(pm[:, i].mean()) for i, lab in enumerate(DICHOTOMY_LABELS)}}
    return out


def dichotomy_block(bt: np.ndarray, bp: np.ndarray) -> tuple[dict, dict]:
    per = {name: binary_metrics(bt[:, i], bp[:, i]) for i, name in enumerate(DICHOTOMY_LABELS)}
    macro = {k: float(nanmean([per[n][k] for n in per])) for k in DICH_KEYS}
    return per, macro


def label_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """Metriche che richiedono solo l'etichetta predetta (valide anche per le baseline)."""
    yt, yp = np.array(y_true), np.array(y_pred)
    bt, bp = mbti_bits(y_true), mbti_bits(y_pred)
    recalls = [(yp[yt == c] == c).mean() for c in set(y_true)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kappa = float(cohen_kappa_score(yt, yp)) if len(set(y_true) | set(y_pred)) > 1 else float("nan")
        macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))
    exact = {"accuracy": float((yt == yp).mean()), "mean_letters": float((bt == bp).mean() * 4),
             "macro_f1": macro_f1, "weighted_f1": weighted_f1,
             "balanced_accuracy": float(np.mean(recalls)), "kappa": kappa}
    per, macro = dichotomy_block(bt, bp)
    return {"exact": exact, "dichotomies": per, "dichotomy_macro": macro}


def _marginals(probs: list[dict]) -> np.ndarray:
    """(n, 4): probabilità del polo positivo (I, N, T, P) sommando le probabilità sui tipi."""
    out = np.zeros((len(probs), 4))
    for r, p in enumerate(probs):
        for t, v in p.items():
            if t not in TYPE_IDX:
                continue
            for i in range(4):
                if t[i] == POSITIVE_POLES[i]:
                    out[r, i] += v
    return out


def probability_metrics(y_true: list[str], y_pred: list[str], probs: list[dict], n_bins: int = 10) -> dict:
    n = len(y_true)
    nll = [-np.log(max(p.get(t, 0.0), PROB_EPS)) for t, p in zip(y_true, probs)]
    brier = []
    for t, p in zip(y_true, probs):
        v = np.zeros(len(MBTI_TYPES))
        for k, x in p.items():
            if k in TYPE_IDX:
                v[TYPE_IDX[k]] = x
        o = np.zeros(len(MBTI_TYPES))
        o[TYPE_IDX[t]] = 1.0
        brier.append(((v - o) ** 2).sum())
    conf = np.array([p.get(l, 0.0) for l, p in zip(y_pred, probs)])
    correct = np.array([a == b for a, b in zip(y_true, y_pred)], dtype=float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece, table = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
            table.append({"bin": f"{b / n_bins:.1f}-{(b + 1) / n_bins:.1f}", "n": int(m.sum()),
                          "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    ranked = [sorted(p, key=p.get, reverse=True) for p in probs]
    bt, marg = mbti_bits(y_true), _marginals(probs)
    auc = {name: _auc(bt[:, i], marg[:, i]) for i, name in enumerate(DICHOTOMY_LABELS)}
    return {
        "top2_accuracy": float(np.mean([t in r[:2] for t, r in zip(y_true, ranked)])),
        "top3_accuracy": float(np.mean([t in r[:3] for t, r in zip(y_true, ranked)])),
        "nll": float(np.mean(nll)), "brier": float(np.mean(brier)),
        "mean_confidence": float(conf.mean()),
        "conf_when_correct": float(conf[correct == 1].mean()) if (correct == 1).any() else float("nan"),
        "conf_when_wrong": float(conf[correct == 0].mean()) if (correct == 0).any() else float("nan"),
        "ece": float(ece), "calibration_bins": table,
        "mean_n_types_listed": float(np.mean([len(p) for p in probs])),
        "auc": auc, "auc_macro": float(nanmean(list(auc.values()))),
    }


def knn_type_vote(neighbor_ids: list[str], corpus_types: dict[str, str], fallback: str) -> str:
    """Voto di maggioranza dei tipi dei vicini (a parità vince il meglio piazzato)."""
    types = [corpus_types[a] for a in neighbor_ids if a in corpus_types]
    if not types:
        return fallback
    c, first = Counter(types), {}
    for i, t in enumerate(types):
        first.setdefault(t, i)
    return max(c, key=lambda t: (c[t], -first[t]))


def knn_letter_votes(neighbor_ids: list[str], corpus_types: dict[str, str],
                     fallback_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Voto per dicotomia: (bits (4,), frazione di vicini sul polo positivo (4,), NaN se nessun vicino)."""
    types = [corpus_types[a] for a in neighbor_ids if a in corpus_types]
    if not types:
        return np.asarray(fallback_bits, bool), np.full(4, np.nan)
    frac = mbti_bits(types).mean(axis=0)
    bits = np.where(frac > 0.5, True, np.where(frac < 0.5, False, fallback_bits))
    return bits.astype(bool), frac


def evaluate_mbti(users: list[str], truth: dict[str, str], preds: dict[str, dict],
                  neighbors: dict[str, list[str]], corpus_types: dict[str, str],
                  n_boot: int = 1000, seed: int = 42) -> dict:
    """users: utenti con predizione E verità. preds[uid] = {"label", "probabilities", ...}."""
    if not users:
        return {"n": 0}
    n = len(users)
    y_true = [truth[u] for u in users]
    y_pred = [preds[u]["label"] for u in users]
    probs = [preds[u].get("probabilities") or {} for u in users]
    yt, yp = np.array(y_true), np.array(y_pred)
    bt, bp = mbti_bits(y_true), mbti_bits(y_pred)

    # ---- prior e baseline (calcolati sul CORPUS, mai sul test)
    prior = Counter(corpus_types.values())
    tot = sum(prior.values())
    majority = prior.most_common(1)[0][0]
    pc = mbti_bits(list(corpus_types.values())).mean(axis=0)  # frazione di polo positivo nel corpus
    maj_bits = pc >= 0.5
    knn_type, knn_bits, knn_frac = [], np.zeros((n, 4), bool), np.full((n, 4), np.nan)
    for r, u in enumerate(users):
        nb = neighbors.get(u, []) or []
        knn_type.append(knn_type_vote(nb, corpus_types, majority))
        knn_bits[r], knn_frac[r] = knn_letter_votes(nb, corpus_types, maj_bits)
    baseline_preds = {
        "majority_type": [majority] * n,
        "majority_letters": [bits_to_type(maj_bits)] * n,
        "knn_type_vote": knn_type,
        "knn_letter_vote": [bits_to_type(b) for b in knn_bits],
    }

    # ---- LLM
    c_exact = (yp == yt).astype(float)
    c_dich = (bt == bp).astype(float)
    llm = label_metrics(y_true, y_pred)
    llm["probabilistic"] = probability_metrics(y_true, y_pred, probs)
    llm["ci95"] = {
        "exact_accuracy": list(bootstrap_ci(lambda i: c_exact[i].mean(), n, n_boot, seed)),
        "mean_letters": list(bootstrap_ci(lambda i: c_dich[i].mean() * 4, n, n_boot, seed)),
        "dichotomy_accuracy": list(bootstrap_ci(lambda i: c_dich[i].mean(), n, n_boot, seed)),
        "dichotomy_balanced_accuracy": list(bootstrap_ci(
            lambda i: nanmean([balanced_accuracy(bt[i, j], bp[i, j]) for j in range(4)]), n, n_boot, seed)),
        "exact_macro_f1": list(bootstrap_ci(
            lambda i: f1_score(yt[i], yp[i], average="macro", zero_division=0), n, n_boot, seed)),
    }

    # ---- baseline: metriche + confronti appaiati con l'LLM
    baselines, paired = {}, {}
    for name, pl in baseline_preds.items():
        baselines[name] = label_metrics(y_true, pl)
        pb = mbti_bits(pl)
        c_b_exact = (np.array(pl) == yt).astype(float)
        c_b_dich = (bt == pb).astype(float)
        paired[name] = {
            "exact": paired_diff(c_exact, c_b_exact, n_boot, seed),
            "dichotomy_mean": paired_diff(c_dich, c_b_dich, n_boot, seed),
            "dichotomies": {lab: paired_diff(c_dich[:, i], c_b_dich[:, i], n_boot, seed)
                            for i, lab in enumerate(DICHOTOMY_LABELS)},
        }
    baselines["knn_letter_vote"]["auc"] = {lab: _auc(bt[:, i], knn_frac[:, i])
                                           for i, lab in enumerate(DICHOTOMY_LABELS)}
    baselines["knn_letter_vote"]["auc_macro"] = float(nanmean(list(baselines["knn_letter_vote"]["auc"].values())))
    pt = bt.mean(axis=0)
    prior_dich = pc * pt + (1 - pc) * (1 - pt)
    baselines["prior_sampling"] = {
        "exact_accuracy": float(sum(prior[t] / tot * (yt == t).mean() for t in prior)),
        "dichotomy_accuracy": {lab: float(prior_dich[i]) for i, lab in enumerate(DICHOTOMY_LABELS)},
        "dichotomy_accuracy_macro": float(prior_dich.mean()),
    }
    baselines["test_majority_oracle_dichotomy_accuracy"] = float(np.maximum(pt, 1 - pt).mean())

    # ---- discriminazione (AUC), soglia prior-matched, probabilita' vs prior, Holm
    marg = _marginals(probs)
    disc = mbti_discrimination(bt, marg, knn_frac, pc, n_boot, seed)
    emp = np.array([prior.get(t, 0) / tot for t in MBTI_TYPES])
    mar = np.array([math.prod(pc[i] if t[i] == POSITIVE_POLES[i] else 1 - pc[i] for i in range(4))
                    for t in MBTI_TYPES])
    pvp = {"llm": {"nll": llm["probabilistic"]["nll"], "brier": llm["probabilistic"]["brier"]},
           "prior_types": _prior_probabilistic(y_true, emp),
           "prior_marginals": _prior_probabilistic(y_true, mar)}
    pvp["nll_skill_vs_prior_marginals"] = 1.0 - pvp["llm"]["nll"] / pvp["prior_marginals"]["nll"]
    pvp["brier_skill_vs_prior_marginals"] = 1.0 - pvp["llm"]["brier"] / pvp["prior_marginals"]["brier"]
    holm = {"auc_vs_chance": _holm_block(disc["auc_p"]),
            "acc_vs_majority_letters": _holm_block(
                {lab: paired["majority_letters"]["dichotomies"][lab]["mcnemar_p"] for lab in DICHOTOMY_LABELS}),
            "acc_vs_knn_letter": _holm_block(
                {lab: paired["knn_letter_vote"]["dichotomies"][lab]["mcnemar_p"] for lab in DICHOTOMY_LABELS})}

    # ---- analisi RAG: LLM vs voto dei vicini
    c_knn = (np.array(knn_type) == yt).astype(float)
    in_nb = np.array([sum(corpus_types.get(a) == t for a in (neighbors.get(u) or []))
                      for u, t in zip(users, y_true)])
    groups = {}
    for name, m in (("0", in_nb == 0), ("1", in_nb == 1), ("2", in_nb == 2), (">=3", in_nb >= 3)):
        if m.any():
            groups[name] = {"n": int(m.sum()), "llm_acc": float(c_exact[m].mean()),
                            "knn_acc": float(c_knn[m].mean())}
    rag = {"llm_equals_knn_type_rate": float(np.mean([a == b for a, b in zip(y_pred, knn_type)])),
           "llm_equals_knn_letters_rate": float((bp == knn_bits).all(axis=1).mean()),
           "true_type_in_neighbors_rate": float((in_nb > 0).mean()),
           "mean_neighbors_with_true_type": float(in_nb.mean()),
           "acc_by_n_neighbors_with_true_type": groups,
           "n_users_without_neighbors": int(sum(1 for u in users if not neighbors.get(u)))}

    # ---- distribuzione delle predizioni (collasso?)
    pc_, tc_ = Counter(y_pred), Counter(y_true)
    distribution = {"true": dict(tc_.most_common()), "pred": dict(pc_.most_common()),
                    "n_distinct_pred": len(pc_),
                    "pred_entropy_norm": entropy_norm(pc_.values(), n) if n > 1 else 0.0,
                    "pred_top_share": max(pc_.values()) / n,
                    "pos_rate_true": {lab: float(bt[:, i].mean()) for i, lab in enumerate(DICHOTOMY_LABELS)},
                    "pos_rate_pred": {lab: float(bp[:, i].mean()) for i, lab in enumerate(DICHOTOMY_LABELS)}}
    labels = sorted(set(y_true) | set(y_pred))
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[labels.index(t), labels.index(p)] += 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f1s = f1_score(yt, yp, labels=labels, average=None, zero_division=0)

    return {"n": n, "llm": llm, "baselines": baselines, "paired": paired, "rag_analysis": rag,
            "discrimination": disc, "probabilistic_vs_prior": pvp, "holm": holm,
            "distribution": distribution, "confusion": {"labels": labels, "matrix": cm.tolist()},
            "per_class_f1": {l: float(f) for l, f in zip(labels, f1s)}}


# ================================================================ Big Five
BF_KEYS = ("accuracy", "balanced_accuracy", "f1_macro", "mcc")


def _macro_stat(truth: np.ndarray, P: np.ndarray, idx: np.ndarray, fn) -> float:
    vals = []
    for t in range(truth.shape[1]):
        y, p = truth[idx, t], P[idx, t]
        m = np.isfinite(y) & np.isfinite(p)
        if m.any():
            vals.append(fn(y[m] > 0.5, p[m] > 0.5))
    return float(nanmean(vals)) if vals else float("nan")


def _acc(y, p) -> float:
    return float((np.asarray(y) == np.asarray(p)).mean())


def _bf_probabilistic(truth: np.ndarray, prob: np.ndarray, knn_frac: np.ndarray, corpus_rate: np.ndarray,
                      n_boot: int, seed: int) -> dict:
    """AUC, differenza dal kNN, soglia prior-matched, Brier/log-loss vs prior, per tratto e in macro.
    prob: (n, 5) probability_high dell'LLM (NaN se mancante)."""
    n = truth.shape[0]
    noise = np.random.default_rng(seed).random(prob.shape)
    traits: dict = {}
    for j, t in enumerate(TRAITS):
        m = np.isfinite(truth[:, j]) & np.isfinite(prob[:, j])
        if m.sum() < 2:
            continue
        y, s, r, nz = truth[m, j] > 0.5, prob[m, j], float(corpus_rate[j]), noise[m, j]
        d = {"n": int(m.sum()), "auc": _auc(y, s), "auc_p": _auc_pvalue(y, s),
             "auc_ci95": list(bootstrap_ci(lambda i: _fast_auc(y[i], s[i]), len(y), n_boot, seed))}
        k = knn_frac[m, j]
        ok = np.isfinite(k)
        if ok.sum() >= 2:
            yk, sk, kk = y[ok], s[ok], k[ok]
            d["knn_auc"] = _auc(yk, kk)
            d["auc_diff_vs_knn"] = {
                "diff": _auc(yk, sk) - _auc(yk, kk),
                "ci95": list(bootstrap_ci(lambda i: _fast_auc(yk[i], sk[i]) - _fast_auc(yk[i], kk[i]),
                                          len(yk), n_boot, seed))}
        d["prior_matched"] = binary_metrics(y, prior_matched(s, r, nz))
        d["prior_matched"]["bacc_ci95"] = list(bootstrap_ci(
            lambda i: balanced_accuracy(y[i], prior_matched(s[i], r, nz[i])), len(y), n_boot, seed))
        d["scores"] = prob_scores(y, s, r, n_boot, seed)
        traits[t] = d
    if not traits:
        return {"traits": {}, "macro": {}}

    def _macro_auc(idx):
        return float(nanmean([_fast_auc(truth[idx, j], prob[idx, j]) for j in range(5)]))

    def _pm_bacc(idx):
        vals = []
        for j in range(5):
            y_, s_ = truth[idx, j], prob[idx, j]
            mm = np.isfinite(y_) & np.isfinite(s_)
            if mm.sum() >= 2:
                vals.append(balanced_accuracy(y_[mm] > 0.5,
                                              prior_matched(s_[mm], corpus_rate[j], noise[idx, j][mm])))
        return float(nanmean(vals)) if vals else float("nan")

    macro: dict = {
        "auc": float(nanmean([traits[t]["auc"] for t in traits])),
        "auc_ci95": list(bootstrap_ci(_macro_auc, n, n_boot, seed)),
        "brier_skill": float(nanmean([traits[t]["scores"]["brier_skill"] for t in traits])),
        "logloss_skill": float(nanmean([traits[t]["scores"]["logloss_skill"] for t in traits])),
        "prior_matched": {
            **{k: float(nanmean([traits[t]["prior_matched"][k] for t in traits])) for k in BF_KEYS},
            "pos_rate_pred": float(nanmean([traits[t]["prior_matched"]["pos_rate_pred"] for t in traits])),
            "bacc_ci95": list(bootstrap_ci(_pm_bacc, n, n_boot, seed))},
    }
    rows = np.flatnonzero(np.isfinite(knn_frac).all(axis=1) & np.isfinite(prob).all(axis=1))
    if len(rows) >= 2:
        def _diff(idx):
            r_ = rows[idx]
            return float(nanmean([_fast_auc(truth[r_, j], prob[r_, j]) - _fast_auc(truth[r_, j], knn_frac[r_, j])
                                  for j in range(5)]))
        macro["auc_diff_vs_knn"] = {"diff": _diff(np.arange(len(rows))),
                                    "ci95": list(bootstrap_ci(_diff, len(rows), n_boot, seed))}
    return {"traits": traits, "macro": macro}


def evaluate_big_five(users: list[str], truth: np.ndarray, pred: np.ndarray, knn_frac: np.ndarray,
                      corpus_rate: np.ndarray, n_boot: int = 1000, seed: int = 42,
                      prob: np.ndarray | None = None) -> dict:
    """Big Five BINARIO.
    truth, pred: (n, 5) con 0.0 (low) / 1.0 (high); pred può avere NaN (predizione mancante).
    knn_frac:    (n, 5) frazione di vicini 'high' per tratto (NaN se nessun vicino).
    corpus_rate: (5,)   frazione di 'high' per tratto nel corpus (prior e classe di maggioranza).
    prob:        (n, 5) probability_high verbalizzata dall'LLM (opzionale: abilita AUC, soglia prior-matched,
                 Brier/log-loss vs prior in res["probabilistic"] e la famiglia Holm "auc_vs_chance")."""
    n = len(users)
    if n == 0:
        return {"n": 0}
    maj = (corpus_rate >= 0.5).astype(float)
    models = {
        "llm": pred,
        "majority": np.tile(maj, (n, 1)),
        "knn_vote": np.where(np.isnan(knn_frac) | (knn_frac == 0.5), maj, (knn_frac > 0.5).astype(float)),
        "always_high": np.ones((n, 5)),
        "always_low": np.zeros((n, 5)),
    }
    res: dict = {"n": n, "traits": {}, "corpus_high_rate": {t: float(corpus_rate[i]) for i, t in enumerate(TRAITS)}}

    for t_i, t in enumerate(TRAITS):
        m = np.isfinite(truth[:, t_i]) & np.isfinite(pred[:, t_i])
        if m.sum() == 0:
            continue
        y = truth[m, t_i] > 0.5
        d = {name: binary_metrics(y, P[m, t_i] > 0.5) for name, P in models.items()}
        pl, pm, pk = (models[k][m, t_i] > 0.5 for k in ("llm", "majority", "knn_vote"))
        pt, pcr = float(y.mean()), float(corpus_rate[t_i])
        d["knn_auc"] = _auc(y, knn_frac[m, t_i])
        d["prior_sampling_accuracy"] = pcr * pt + (1 - pcr) * (1 - pt)
        d["test_majority_oracle_accuracy"] = max(pt, 1 - pt)
        acc_m = d["majority"]["accuracy"]
        d["error_reduction_vs_majority"] = (d["llm"]["accuracy"] - acc_m) / (1 - acc_m) if acc_m < 1 else float("nan")
        d["llm_equals_knn_rate"] = float((pl == pk).mean())
        d["llm_equals_majority_rate"] = float((pl == pm).mean())
        d["llm_ci95"] = {
            "accuracy": list(bootstrap_ci(lambda i: (y[i] == pl[i]).mean(), len(y), n_boot, seed)),
            "balanced_accuracy": list(bootstrap_ci(lambda i: balanced_accuracy(y[i], pl[i]), len(y), n_boot, seed)),
        }
        c_l = (pl == y).astype(float)
        d["paired_vs_majority"] = paired_diff(c_l, (pm == y).astype(float), n_boot, seed)
        d["paired_vs_knn"] = paired_diff(c_l, (pk == y).astype(float), n_boot, seed)
        res["traits"][t] = d

    # ---- macro (media sui tratti)
    macro: dict = {name: {k: float(nanmean([res["traits"][t][name][k] for t in res["traits"]]))
                          for k in BF_KEYS} for name in models}
    macro["pos_rate_pred_llm"] = float(nanmean([res["traits"][t]["llm"]["pos_rate_pred"] for t in res["traits"]]))
    macro["pos_rate_true"] = float(nanmean([res["traits"][t]["llm"]["pos_rate_true"] for t in res["traits"]]))
    macro["knn_auc"] = float(nanmean([res["traits"][t]["knn_auc"] for t in res["traits"]]))
    macro["test_majority_oracle_accuracy"] = float(nanmean(
        [res["traits"][t]["test_majority_oracle_accuracy"] for t in res["traits"]]))
    macro["prior_sampling_accuracy"] = float(nanmean(
        [res["traits"][t]["prior_sampling_accuracy"] for t in res["traits"]]))
    all_idx = np.arange(n)
    macro["ci95"] = {
        "accuracy": list(bootstrap_ci(lambda i: _macro_stat(truth, pred, i, _acc), n, n_boot, seed)),
        "balanced_accuracy": list(bootstrap_ci(lambda i: _macro_stat(truth, pred, i, balanced_accuracy),
                                               n, n_boot, seed)),
        "f1_macro": list(bootstrap_ci(
            lambda i: _macro_stat(truth, pred, i, lambda y, p: binary_metrics(y, p)["f1_macro"]), n, n_boot, seed)),
    }
    C = {name: (P == truth).astype(float) for name, P in models.items()}  # pred NaN -> sbagliata
    macro["paired"] = {}
    for name in ("majority", "knn_vote"):
        point = (_macro_stat(truth, pred, all_idx, balanced_accuracy)
                 - _macro_stat(truth, models[name], all_idx, balanced_accuracy))
        ci = bootstrap_ci(lambda i, nm=name: _macro_stat(truth, pred, i, balanced_accuracy)
                          - _macro_stat(truth, models[nm], i, balanced_accuracy), n, n_boot, seed)
        macro["paired"][f"vs_{name}"] = {
            "accuracy": paired_diff(C["llm"], C[name], n_boot, seed),
            "balanced_accuracy_diff": with_ci(point, ci),
        }
    res["macro"] = macro

    # ---- Holm sui 5 tratti (una famiglia per tipo di confronto)
    res["holm"] = {
        "acc_vs_majority": _holm_block({t: res["traits"][t]["paired_vs_majority"]["mcnemar_p"] for t in res["traits"]}),
        "acc_vs_knn": _holm_block({t: res["traits"][t]["paired_vs_knn"]["mcnemar_p"] for t in res["traits"]}),
    }
    # ---- probabilita' verbalizzate
    if prob is not None and np.isfinite(prob).any():
        res["probabilistic"] = _bf_probabilistic(truth, prob, knn_frac, corpus_rate, n_boot, seed)
        if res["probabilistic"]["traits"]:
            res["holm"]["auc_vs_chance"] = _holm_block(
                {t: d["auc_p"] for t, d in res["probabilistic"]["traits"].items()})

    # ---- profilo completo (5 tratti)
    complete = np.isfinite(pred).all(axis=1) & np.isfinite(truth).all(axis=1)
    res["profile"] = {"n_complete": int(complete.sum())}
    if complete.any():
        for name, P in models.items():
            eq = P[complete] == truth[complete]
            res["profile"][name] = {"exact_match": float(eq.all(axis=1).mean()), "hamming_accuracy": float(eq.mean())}
    return res


# ======================================================= spiegazioni (euristiche)
_ALIAS_RE = re.compile(r"\bN\d{1,2}\b")
_UNCERTAIN_RE = re.compile(r"\b(insufficient|uncertain|unclear|limited evidence|weak evidence|not enough|"
                           r"ambiguous|cannot be determined|little evidence)\b", re.IGNORECASE)
_HIGH_RE = re.compile(r"\b(high|higher|above|elevated|strong|strongly)\b", re.IGNORECASE)
_LOW_RE = re.compile(r"\b(low|lower|below|reduced|weak|weakly)\b", re.IGNORECASE)


def explanation_stats(mbti_preds: dict[str, dict], bf_preds: dict[str, dict]) -> dict:
    """Controlli automatici e GREZZI sulle spiegazioni (non sostituiscono una lettura qualitativa):
      - lunghezza media in parole;
      - quota di spiegazioni che citano un vicino per alias (N1, N2, ...);
      - MBTI: la spiegazione nomina il tipo predetto? ammette incertezza?
      - Big Five (usa 'label' high/low): la spiegazione usa parole del livello predetto
        (high/above/...) o solo parole del livello opposto (segnale di incoerenza)?"""
    out: dict = {}
    if mbti_preds:
        ex = [(str(p.get("explanation") or ""), str(p.get("label") or "")) for p in mbti_preds.values()]
        out["mbti"] = {
            "n": len(ex),
            "mean_words": float(np.mean([len(e.split()) for e, _ in ex])),
            "cites_neighbor_alias": float(np.mean([bool(_ALIAS_RE.search(e)) for e, _ in ex])),
            "mentions_predicted_label": float(np.mean([l in e.upper() for e, l in ex])),
            "mentions_uncertainty": float(np.mean([bool(_UNCERTAIN_RE.search(e)) for e, _ in ex])),
        }
    if bf_preds:
        words, alias, own_ok, opp_only = [], [], [], []
        for p in bf_preds.values():
            for t in TRAITS:
                item = p.get(t) if isinstance(p, dict) else None
                if not isinstance(item, dict) or not isinstance(item.get("explanation"), str):
                    continue
                e, label = item["explanation"], str(item.get("label") or "").strip().lower()
                words.append(len(e.split()))
                alias.append(bool(_ALIAS_RE.search(e)))
                if label in ("high", "low"):
                    own = _HIGH_RE if label == "high" else _LOW_RE
                    opp = _LOW_RE if label == "high" else _HIGH_RE
                    has_own, has_opp = bool(own.search(e)), bool(opp.search(e))
                    own_ok.append(has_own)
                    opp_only.append(has_opp and not has_own)
        if words:
            out["big_five"] = {
                "n_explanations": len(words), "mean_words": float(np.mean(words)),
                "cites_neighbor_alias": float(np.mean(alias)),
                "mentions_predicted_level": float(np.mean(own_ok)) if own_ok else float("nan"),
                "only_opposite_level": float(np.mean(opp_only)) if opp_only else float("nan"),
            }
    return out


# ============================================= confronto tra configurazioni
def _flat(d: dict) -> dict:
    return {"diff": d["diff"], "ci_lo": d["ci95"][0], "ci_hi": d["ci95"][1], "a_mean": d["a_mean"],
            "b_mean": d["b_mean"], "a_only": d.get("a_only"), "b_only": d.get("b_only"),
            "mcnemar_p": d.get("mcnemar_p")}


def compare_configs(a: dict, b: dict, n_boot: int = 1000, seed: int = 42) -> list[dict]:
    """Confronto appaiato A - B (stessi utenti) tra due configurazioni, es. RAG vs zero-shot.
    a, b: {"mbti_exact": {uid: 0/1}, "mbti_dich": {uid: [4 x 0/1]}, "bf": {uid: [5 x 0/1]}}."""
    rows = []
    common = sorted(set(a.get("mbti_exact", {})) & set(b.get("mbti_exact", {})))
    if len(common) >= 2:
        ca = np.array([a["mbti_exact"][u] for u in common], float)
        cb = np.array([b["mbti_exact"][u] for u in common], float)
        rows.append({"task": "mbti", "metric": "exact_accuracy", "n": len(common),
                     **_flat(paired_diff(ca, cb, n_boot, seed))})
        da = np.array([a["mbti_dich"][u] for u in common], float)
        db = np.array([b["mbti_dich"][u] for u in common], float)
        rows.append({"task": "mbti", "metric": "dichotomy_accuracy", "n": len(common),
                     **_flat(paired_diff(da, db, n_boot, seed))})
        for i, lab in enumerate(DICHOTOMY_LABELS):
            rows.append({"task": "mbti", "metric": f"accuracy_{lab}", "n": len(common),
                         **_flat(paired_diff(da[:, i], db[:, i], n_boot, seed))})
    common = sorted(set(a.get("bf", {})) & set(b.get("bf", {})))
    if len(common) >= 2:
        ba = np.array([a["bf"][u] for u in common], float)
        bb = np.array([b["bf"][u] for u in common], float)
        rows.append({"task": "big_five", "metric": "macro_accuracy", "n": len(common),
                     **_flat(paired_diff(ba, bb, n_boot, seed))})
        for i, t in enumerate(TRAITS):
            rows.append({"task": "big_five", "metric": f"accuracy_{t}", "n": len(common),
                         **_flat(paired_diff(ba[:, i], bb[:, i], n_boot, seed))})
    return rows
