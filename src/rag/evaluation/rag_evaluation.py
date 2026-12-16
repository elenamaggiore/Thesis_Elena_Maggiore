"""
rag_evaluation.py
-----------------
Valutazione completa della pipeline RAG sull'intero test set.

Legge:
    data/processed/test_labels.csv, mbti_labels.csv, big_five_labels.csv
    data/retrieval/*.json
    data/generation/predictions_*.json
    data/generation/raw_*.jsonl (opzionale: serve per coverage e motivi dei fallimenti)

Big Five BINARIO (low/high). Le predizioni possono avere {"label": "high"|"low"} (formato attuale)
oppure {"score": numero} (vecchio formato: binarizzato a metà scala).

Produce in data/evaluation/:
    retrieval_metrics.csv
    summary.csv                          una riga per configurazione
    evaluation_<config>.json             tutto, con IC
    mbti_dichotomies_<config>.csv        dicotomia x (LLM + baseline)
    mbti_confusion_<config>.csv          matrice di confusione sui 16 tipi
    big_five_<config>.csv                tratto x (LLM + baseline)
    per_user_<config>.csv                (con le probabilita' Big Five *_prob)
    significance_<config>.csv            p-value, correzione di Holm ed effetto per ogni test
    comparison.csv                       (con --reference) confronti appaiati tra configurazioni

Il confronto chiave della tesi (RAG vs zero-shot) si ottiene con:
    python -m src.rag.evaluation.rag_evaluation --skip-retrieval \
        --predictions data/generation/predictions_*_qwen3_8b.json --reference <config_zero_shot>
(config = nome del file senza "predictions_" e ".json")

Uso:
    python -m src.rag.evaluation.rag_evaluation
    python -m src.rag.evaluation.rag_evaluation --predictions data/generation/predictions_mentalbert_mmr_qwen3_8b.json
    python -m src.rag.evaluation.rag_evaluation --skip-retrieval --bootstrap 2000
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..generation.big_five_prompt import TRAITS
from .eval_utils import (DICHOTOMY_LABELS, dump_json, has_full_big_five, mbti_bits, mbti_dict, nanmean,
                         read_labels, save_csv)
from .personality_metrics import compare_configs, evaluate_big_five, evaluate_mbti, explanation_stats
from .retrieval_metrics import DEFAULT_KS, discover_files, evaluate_retrieval, print_retrieval_summary

log = logging.getLogger(__name__)

BINARY_MAP = {"low": 0.0, "high": 1.0}


# ---------------------------------------------------------------------------
# ESTRAZIONE DELLE PREDIZIONI
# ---------------------------------------------------------------------------
def _bf_pred(pred, trait: str, threshold: float) -> float:
    """Predizione di un tratto -> 0.0 / 1.0 / NaN. Supporta {"label"}, {"score"} e valori diretti."""
    if not isinstance(pred, dict):
        return float("nan")
    v = pred.get(trait)
    if v is None:
        return float("nan")
    label, score = None, None
    if isinstance(v, dict):
        label, score = v.get("label"), v.get("score")
    elif isinstance(v, str):
        label = v
    elif isinstance(v, (int, float, np.number)):
        score = v
    if label is not None:
        text = str(label).strip().lower()
        if text in BINARY_MAP:
            return BINARY_MAP[text]
        try:
            score = float(text)
        except ValueError:
            pass
    if score is not None:
        try:
            return float(float(score) >= threshold)
        except (TypeError, ValueError):
            pass
    return float("nan")


def _bf_prob(pred, trait: str) -> float:
    """probability_high di un tratto -> float in [0, 1] oppure NaN (vecchi formati senza probabilita')."""
    if not isinstance(pred, dict) or not isinstance(pred.get(trait), dict):
        return float("nan")
    v = pred[trait]
    for key in ("probability_high", "probability", "p_high", "prob_high"):
        if v.get(key) is not None:
            try:
                x = float(v[key])
            except (TypeError, ValueError):
                return float("nan")
            return x if 0.0 <= x <= 1.0 else float("nan")
    return float("nan")


def _extract_records(records: list[dict]) -> dict:
    out = {"mbti": {}, "big_five": {}, "nb_mbti": {}, "nb_bf": {}}
    for r in records:
        uid = str(r.get("user_id") or "").strip()
        if not uid:
            continue
        if isinstance(r.get("mbti"), dict) and r["mbti"].get("label"):
            out["mbti"][uid] = r["mbti"]
        if isinstance(r.get("big_five"), dict) and r["big_five"]:
            out["big_five"][uid] = r["big_five"]
        nb = r.get("neighbors") or {}
        out["nb_mbti"][uid] = [str(a) for a in (nb.get("mbti") or [])]
        out["nb_bf"][uid] = [str(a) for a in (nb.get("big_five") or [])]
    return out


def config_name(path: Path) -> str:
    name = Path(path).stem
    return name[len("predictions_"):] if name.startswith("predictions_") else name


def count_raw(gen_dir: Path, cfg: str) -> dict:
    """Richieste riuscite/fallite dai file raw (ultimo tentativo per utente), motivi dei fallimenti
    diagnostica delle risposte e token di prompt usati."""
    out = {}
    for task in ("mbti", "big_five"):
        path = Path(gen_dir) / f"raw_{task}_{cfg}.jsonl"
        if not path.exists():
            continue
        last = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("query_id") is not None:
                last[str(rec["query_id"])] = rec
        ok = [r for r in last.values() if r.get("ok")]
        failed = [r for r in last.values() if not r.get("ok")]
        info = {"ok": len(ok), "failed": len(failed),
                "failure_reasons": dict(Counter(str(r.get("error", "?"))[:90] for r in failed).most_common(5))}
        diag = [r["diagnostics"] for r in ok if r.get("diagnostics")]
        if diag:  # quota di risposte con ciascun flag di diagnostica (percentuali, clipping, pareggi...)
            keys = {k for d in diag for k, v in d.items() if isinstance(v, (bool, int))}
            info["diagnostics_rates"] = {k: float(np.mean([bool(d.get(k)) for d in diag])) for k in sorted(keys)}
        usage = [r["usage"]["prompt_tokens"] for r in ok if (r.get("usage") or {}).get("prompt_tokens")]
        if usage:
            info["prompt_tokens_mean"], info["prompt_tokens_max"] = float(np.mean(usage)), int(max(usage))
        out[task] = info
    return out


# ---------------------------------------------------------------------------
# VALUTAZIONE DI UNA CONFIGURAZIONE
# ---------------------------------------------------------------------------
def evaluate_predictions(pred_path: Path, test_df: pd.DataFrame, corpora: dict[str, pd.DataFrame],
                         n_boot: int, seed: int, gen_dir: Path, n_test_total: int | None) -> dict:
    pred_path = Path(pred_path)
    records = json.loads(pred_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{pred_path} deve contenere una lista JSON di record")
    cfg = config_name(pred_path)
    meta0 = records[0].get("meta", {}) if records else {}
    ex = _extract_records(records)
    mbti_preds, bf_preds = ex["mbti"], ex["big_five"]

    truth_mbti = mbti_dict(test_df)
    full_bf_users = set(test_df.index[has_full_big_five(test_df)])
    users_mbti = sorted(set(mbti_preds) & set(truth_mbti))
    users_bf = sorted(set(bf_preds) & full_bf_users)

    coverage = {
        "n_users_in_predictions": len(records), "n_test_authors_total": n_test_total,
        "mbti": {"predicted": len(mbti_preds), "with_truth": len(users_mbti),
                 "test_users_with_label": len(truth_mbti),
                 "coverage": len(users_mbti) / len(truth_mbti) if truth_mbti else float("nan")},
        "big_five": {"predicted": len(bf_preds), "with_truth": len(users_bf),
                     "test_users_with_label": len(full_bf_users),
                     "coverage": len(users_bf) / len(full_bf_users) if full_bf_users else float("nan")},
        "raw_requests": count_raw(gen_dir, cfg),
    }
    log.info("[%s] MBTI: %d utenti valutati (%.0f%% del test) | Big Five: %d utenti valutati (%.0f%%)", cfg,
             len(users_mbti), 100 * coverage["mbti"]["coverage"], len(users_bf), 100 * coverage["big_five"]["coverage"])

    result: dict = {"config": cfg, "meta": meta0, "coverage": coverage}
    cmp_store: dict = {"mbti_exact": {}, "mbti_dich": {}, "bf": {}}

    # ---------------------------------------------------------------- MBTI
    corpus_types = mbti_dict(corpora["mbti"]) if "mbti" in corpora else {}
    if users_mbti and corpus_types:
        result["mbti"] = evaluate_mbti(users_mbti, truth_mbti, mbti_preds, ex["nb_mbti"], corpus_types, n_boot, seed)
        for u in users_mbti:
            bt, bp = mbti_bits([truth_mbti[u]])[0], mbti_bits([mbti_preds[u]["label"]])[0]
            cmp_store["mbti_exact"][u] = float(truth_mbti[u] == mbti_preds[u]["label"])
            cmp_store["mbti_dich"][u] = (bt == bp).astype(float).tolist()
    else:
        log.warning("[%s] MBTI non valutato: utenti o corpus MBTI mancanti", cfg)

    # ----------------------------------------------------------- BIG FIVE
    corpus_bf = corpora.get("big_five")
    scale_hi = 100.0
    ms = meta0.get("big_five_scale")
    if isinstance(ms, (list, tuple)) and len(ms) == 2:
        try:
            scale_hi = float(ms[1])
        except (TypeError, ValueError):
            pass
    threshold = 0.5 * scale_hi  # usata solo per predizioni vecchio formato con "score"

    if users_bf and corpus_bf is not None:
        truth = test_df.loc[users_bf, list(TRAITS)].to_numpy(dtype=float)
        pred = np.array([[_bf_pred(bf_preds[u], t, threshold) for t in TRAITS] for u in users_bf], dtype=float)
        prob = np.array([[_bf_prob(bf_preds[u], t) for t in TRAITS] for u in users_bf], dtype=float)
        corpus_rate = nanmean(corpus_bf[list(TRAITS)].to_numpy(dtype=float), axis=0)
        knn_frac = np.full_like(pred, np.nan)
        for i, u in enumerate(users_bf):
            valid = [a for a in ex["nb_bf"].get(u, []) if a in corpus_bf.index]
            if valid:
                knn_frac[i] = nanmean(corpus_bf.reindex(valid)[list(TRAITS)].to_numpy(dtype=float), axis=0)
        n_missing = int(np.isnan(pred).any(axis=1).sum())
        if n_missing:
            log.warning("[%s] %d utenti con almeno un tratto Big Five non interpretabile", cfg, n_missing)
        result["big_five"] = evaluate_big_five(users_bf, truth, pred, knn_frac, corpus_rate, n_boot, seed,
                                               prob=prob if np.isfinite(prob).any() else None)
        for i, u in enumerate(users_bf):
            cmp_store["bf"][u] = (pred[i] == truth[i]).astype(float).tolist()
    else:
        log.warning("[%s] Big Five non valutato: utenti o corpus Big Five mancanti", cfg)

    # --------------------------------------- accuracy contando i mancanti come errori
    adj = {}
    if "mbti" in result and truth_mbti:
        f = len(users_mbti) / len(truth_mbti)
        adj["mbti_exact_accuracy"] = result["mbti"]["llm"]["exact"]["accuracy"] * f
        adj["mbti_dichotomy_accuracy"] = result["mbti"]["llm"]["dichotomy_macro"]["accuracy"] * f
    if "big_five" in result and full_bf_users:
        adj["big_five_macro_accuracy"] = result["big_five"]["macro"]["llm"]["accuracy"] * len(users_bf) / len(full_bf_users)
    result["coverage_adjusted"] = adj  # richieste fallite = risposta sbagliata

    result["explanations"] = explanation_stats({u: mbti_preds[u] for u in users_mbti},
                                               {u: bf_preds[u] for u in users_bf})
    result["_users"] = {"mbti": users_mbti, "big_five": users_bf}
    result["_preds"] = {"mbti": mbti_preds, "big_five": bf_preds, "threshold": threshold}
    result["_cmp"] = cmp_store
    return result


# ---------------------------------------------------------------------------
# RIEPILOGO
# ---------------------------------------------------------------------------
def _ci(d: dict, key: str, i: int):
    v = d.get(key)
    return v[i] if v else None


def summary_row(res: dict) -> dict:
    row = {"config": res["config"], "retrieval_model": res["meta"].get("retrieval_model"),
           "strategy": res["meta"].get("strategy"), "llm": res["meta"].get("llm")}
    cov = res["coverage"]
    m = res.get("mbti")
    if m and m.get("n"):
        llm, bl, pr = m["llm"], m["baselines"], m["paired"]
        ex, dm, ci, pb = llm["exact"], llm["dichotomy_macro"], llm["ci95"], llm["probabilistic"]
        row.update({
            "mbti_n": m["n"], "mbti_coverage": cov["mbti"]["coverage"],
            # --- dicotomie (metrica principale)
            "mbti_dich_acc": dm["accuracy"], "mbti_dich_acc_ci_lo": ci["dichotomy_accuracy"][0],
            "mbti_dich_acc_ci_hi": ci["dichotomy_accuracy"][1],
            "mbti_dich_bacc": dm["balanced_accuracy"], "mbti_dich_bacc_ci_lo": ci["dichotomy_balanced_accuracy"][0],
            "mbti_dich_bacc_ci_hi": ci["dichotomy_balanced_accuracy"][1],
            "mbti_dich_f1": dm["f1_macro"], "mbti_dich_mcc": dm["mcc"], "mbti_dich_auc": pb["auc_macro"],
            **{f"mbti_bacc_{k.replace('/', '')}": v["balanced_accuracy"] for k, v in llm["dichotomies"].items()},
            "mbti_base_majletters_dich_acc": bl["majority_letters"]["dichotomy_macro"]["accuracy"],
            "mbti_base_knnletter_dich_acc": bl["knn_letter_vote"]["dichotomy_macro"]["accuracy"],
            "mbti_base_knnletter_dich_bacc": bl["knn_letter_vote"]["dichotomy_macro"]["balanced_accuracy"],
            "mbti_base_knn_auc": bl["knn_letter_vote"]["auc_macro"],
            "mbti_dich_diff_vs_majletters": pr["majority_letters"]["dichotomy_mean"]["diff"],
            "mbti_dich_diff_vs_majletters_ci_lo": pr["majority_letters"]["dichotomy_mean"]["ci95"][0],
            "mbti_dich_diff_vs_majletters_ci_hi": pr["majority_letters"]["dichotomy_mean"]["ci95"][1],
            "mbti_dich_diff_vs_knnletter": pr["knn_letter_vote"]["dichotomy_mean"]["diff"],
            "mbti_dich_diff_vs_knnletter_ci_lo": pr["knn_letter_vote"]["dichotomy_mean"]["ci95"][0],
            "mbti_dich_diff_vs_knnletter_ci_hi": pr["knn_letter_vote"]["dichotomy_mean"]["ci95"][1],
            # --- 16 tipi
            "mbti_acc": ex["accuracy"], "mbti_acc_ci_lo": ci["exact_accuracy"][0], "mbti_acc_ci_hi": ci["exact_accuracy"][1],
            "mbti_top3": pb["top3_accuracy"], "mbti_letters": ex["mean_letters"], "mbti_macro_f1": ex["macro_f1"],
            "mbti_base_majority_acc": bl["majority_type"]["exact"]["accuracy"],
            "mbti_base_knn_acc": bl["knn_type_vote"]["exact"]["accuracy"],
            "mbti_acc_diff_vs_knn": pr["knn_type_vote"]["exact"]["diff"],
            "mbti_mcnemar_p_vs_knn": pr["knn_type_vote"]["exact"]["mcnemar_p"],
            # --- probabilità e collasso
            "mbti_nll": pb["nll"], "mbti_brier": pb["brier"], "mbti_ece": pb["ece"], "mbti_conf": pb["mean_confidence"],
            "mbti_pred_top_share": m["distribution"]["pred_top_share"],
            "mbti_n_distinct_pred": m["distribution"]["n_distinct_pred"],
        })
        d = m.get("discrimination")
        if d:  # AUC con IC, soglia prior-matched, probabilita' vs prior, Holm
            pm = d["prior_matched"]
            row.update({
                "mbti_auc": d["auc_macro"], "mbti_auc_ci_lo": d["auc_macro_ci95"][0],
                "mbti_auc_ci_hi": d["auc_macro_ci95"][1],
                **{f"mbti_auc_{lab.replace('/', '')}": v for lab, v in d["auc"].items()},
                **{f"mbti_auc_pholm_{lab.replace('/', '')}": m["holm"]["auc_vs_chance"][lab]["p_holm"]
                   for lab in d["auc"]},
                "mbti_pm_acc": pm["macro"]["accuracy"], "mbti_pm_bacc": pm["macro"]["balanced_accuracy"],
                "mbti_pm_bacc_ci_lo": pm["bacc_ci95"][0], "mbti_pm_bacc_ci_hi": pm["bacc_ci95"][1],
                "mbti_pm_f1": pm["macro"]["f1_macro"], "mbti_pm_mcc": pm["macro"]["mcc"],
                **{f"mbti_pm_bacc_{lab.replace('/', '')}": v["balanced_accuracy"]
                   for lab, v in pm["dichotomies"].items()},
                "mbti_brier_skill": d["brier_skill_macro"], "mbti_logloss_skill": d["logloss_skill_macro"],
                "mbti_nll_skill_vs_prior": m["probabilistic_vs_prior"]["nll_skill_vs_prior_marginals"],
            })
            dk = d.get("auc_macro_diff_vs_knn")
            if dk:
                row.update({"mbti_auc_diff_vs_knn": dk["diff"], "mbti_auc_diff_vs_knn_ci_lo": dk["ci95"][0],
                            "mbti_auc_diff_vs_knn_ci_hi": dk["ci95"][1]})
    b = res.get("big_five")
    if b and b.get("n"):
        mac = b["macro"]
        row.update({
            "bf_n": b["n"], "bf_coverage": cov["big_five"]["coverage"],
            "bf_acc": mac["llm"]["accuracy"], "bf_acc_ci_lo": mac["ci95"]["accuracy"][0], "bf_acc_ci_hi": mac["ci95"]["accuracy"][1],
            "bf_bacc": mac["llm"]["balanced_accuracy"], "bf_bacc_ci_lo": mac["ci95"]["balanced_accuracy"][0],
            "bf_bacc_ci_hi": mac["ci95"]["balanced_accuracy"][1],
            "bf_f1": mac["llm"]["f1_macro"], "bf_mcc": mac["llm"]["mcc"],
            "bf_pos_rate_pred": mac["pos_rate_pred_llm"], "bf_pos_rate_true": mac["pos_rate_true"],
            "bf_base_majority_acc": mac["majority"]["accuracy"], "bf_base_knn_acc": mac["knn_vote"]["accuracy"],
            "bf_base_knn_bacc": mac["knn_vote"]["balanced_accuracy"], "bf_base_knn_auc": mac["knn_auc"],
            "bf_oracle_majority_acc": mac["test_majority_oracle_accuracy"],
            "bf_acc_diff_vs_majority": mac["paired"]["vs_majority"]["accuracy"]["diff"],
            "bf_acc_diff_vs_majority_ci_lo": mac["paired"]["vs_majority"]["accuracy"]["ci95"][0],
            "bf_acc_diff_vs_majority_ci_hi": mac["paired"]["vs_majority"]["accuracy"]["ci95"][1],
            "bf_bacc_diff_vs_majority": mac["paired"]["vs_majority"]["balanced_accuracy_diff"]["value"],
            "bf_acc_diff_vs_knn": mac["paired"]["vs_knn_vote"]["accuracy"]["diff"],
            "bf_acc_diff_vs_knn_ci_lo": mac["paired"]["vs_knn_vote"]["accuracy"]["ci95"][0],
            "bf_acc_diff_vs_knn_ci_hi": mac["paired"]["vs_knn_vote"]["accuracy"]["ci95"][1],
            "bf_profile_exact": b["profile"].get("llm", {}).get("exact_match"),
            "bf_profile_exact_majority": b["profile"].get("majority", {}).get("exact_match"),
            **{f"bf_bacc_{t}": b["traits"][t]["llm"]["balanced_accuracy"] for t in b["traits"]},
            **{f"bf_acc_{t}": b["traits"][t]["llm"]["accuracy"] for t in b["traits"]},
            **{f"bf_acc_vs_maj_pholm_{t}": v["p_holm"] for t, v in b["holm"]["acc_vs_majority"].items()},
        })
        bp = b.get("probabilistic")
        if bp and bp.get("macro"):
            mc, pm = bp["macro"], bp["macro"]["prior_matched"]
            row.update({
                "bf_auc": mc["auc"], "bf_auc_ci_lo": mc["auc_ci95"][0], "bf_auc_ci_hi": mc["auc_ci95"][1],
                **{f"bf_auc_{t}": d["auc"] for t, d in bp["traits"].items()},
                **{f"bf_auc_pholm_{t}": v["p_holm"] for t, v in b["holm"].get("auc_vs_chance", {}).items()},
                "bf_pm_acc": pm["accuracy"], "bf_pm_bacc": pm["balanced_accuracy"],
                "bf_pm_bacc_ci_lo": pm["bacc_ci95"][0], "bf_pm_bacc_ci_hi": pm["bacc_ci95"][1],
                "bf_pm_f1": pm["f1_macro"], "bf_pm_mcc": pm["mcc"],
                **{f"bf_pm_bacc_{t}": d["prior_matched"]["balanced_accuracy"] for t, d in bp["traits"].items()},
                "bf_brier_skill": mc["brier_skill"], "bf_logloss_skill": mc["logloss_skill"],
            })
            if mc.get("auc_diff_vs_knn"):
                dk = mc["auc_diff_vs_knn"]
                row.update({"bf_auc_diff_vs_knn": dk["diff"], "bf_auc_diff_vs_knn_ci_lo": dk["ci95"][0],
                            "bf_auc_diff_vs_knn_ci_hi": dk["ci95"][1]})
    for k, v in res.get("coverage_adjusted", {}).items():
        row[f"adj_{k}"] = v
    return row


# ---------------------------------------------------------------------------
# SCRITTURA DEI RISULTATI
# ---------------------------------------------------------------------------
def significance_rows(res: dict) -> list[dict]:
    """Una riga per test: p grezzo, p con Holm (famiglia = una per tipo di confronto), effetto e IC."""
    rows = []

    def add(task, family, test, hp, effect, ci):
        rows.append({"task": task, "family": family, "test": test, "p": hp["p"], "p_holm": hp["p_holm"],
                     "significant_holm_005": bool(hp["p_holm"] < 0.05) if hp["p_holm"] == hp["p_holm"] else False,
                     "effect": effect, "ci_lo": ci[0] if ci else None, "ci_hi": ci[1] if ci else None})

    m = res.get("mbti")
    if m and m.get("n"):
        for fam, tests in m["holm"].items():
            for lab, hp in tests.items():
                if fam == "auc_vs_chance":
                    add("mbti", fam, lab, hp, m["discrimination"]["auc"][lab], m["discrimination"]["auc_ci95"][lab])
                else:
                    base = "majority_letters" if fam == "acc_vs_majority_letters" else "knn_letter_vote"
                    pd_ = m["paired"][base]["dichotomies"][lab]
                    add("mbti", fam, lab, hp, pd_["diff"], pd_["ci95"])
    b = res.get("big_five")
    if b and b.get("n"):
        for fam, tests in b["holm"].items():
            for t, hp in tests.items():
                if fam == "auc_vs_chance":
                    d = b["probabilistic"]["traits"][t]
                    add("big_five", fam, t, hp, d["auc"], d["auc_ci95"])
                else:
                    pd_ = b["traits"][t]["paired_vs_majority" if fam == "acc_vs_majority" else "paired_vs_knn"]
                    add("big_five", fam, t, hp, pd_["diff"], pd_["ci95"])
    return rows


def write_outputs(res: dict, test_df: pd.DataFrame, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    cfg = res["config"]
    users, preds = res.pop("_users"), res.pop("_preds")
    threshold = preds.pop("threshold")
    dump_json(res, out_dir / f"evaluation_{cfg}.json")

    m = res.get("mbti")
    if m and m.get("n"):
        conf = m["confusion"]
        mat = pd.DataFrame(conf["matrix"], index=conf["labels"], columns=conf["labels"])
        mat.index.name, mat.columns.name = "true", "predicted"
        save_csv(mat, out_dir / f"mbti_confusion_{cfg}.csv", index=True)

        rows = []
        systems = {"llm": m["llm"], **{k: v for k, v in m["baselines"].items() if isinstance(v, dict) and "dichotomies" in v}}
        for name, block in systems.items():
            for lab, d in block["dichotomies"].items():
                rows.append({"dichotomy": lab, "system": name,
                             **{k: v for k, v in d.items() if k not in ("tp", "fp", "fn", "tn")}})
        for lab, dd in ((m.get("discrimination") or {}).get("prior_matched") or {}).get("dichotomies", {}).items():
            rows.append({"dichotomy": lab, "system": "llm_prior_matched",
                         **{k: v for k, v in dd.items() if k not in ("tp", "fp", "fn", "tn")}})
        save_csv(pd.DataFrame(rows), out_dir / f"mbti_dichotomies_{cfg}.csv")

    b = res.get("big_five")
    if b and b.get("n"):
        rows = []
        for t, td in b["traits"].items():
            for name in ("llm", "majority", "knn_vote", "always_high", "always_low"):
                rows.append({"trait": t, "system": name, **td[name]})
        for t, td in ((b.get("probabilistic") or {}).get("traits") or {}).items():
            rows.append({"trait": t, "system": "llm_prior_matched",
                         **{k: v for k, v in td["prior_matched"].items() if k != "bacc_ci95"}})
        save_csv(pd.DataFrame(rows), out_dir / f"big_five_{cfg}.csv")

    save_csv(pd.DataFrame(significance_rows(res)), out_dir / f"significance_{cfg}.csv")

    rows = []
    for u in sorted(set(users["mbti"]) | set(users["big_five"])):
        row = {"user_id": u}
        if u in users["mbti"]:
            p = preds["mbti"][u]
            true, lab = test_df.at[u, "mbti"], p["label"]
            row.update({"mbti_true": true, "mbti_pred": lab, "mbti_correct": int(true == lab),
                        "mbti_letters_correct": sum(a == b_ for a, b_ in zip(true, lab)),
                        "mbti_conf": (p.get("probabilities") or {}).get(lab)})
        if u in users["big_five"]:
            for t in TRAITS:
                pv = _bf_pred(preds["big_five"][u], t, threshold)
                row[f"{t}_true"] = test_df.at[u, t]
                row[f"{t}_pred"] = pv
                row[f"{t}_prob"] = _bf_prob(preds["big_five"][u], t)
                row[f"{t}_correct"] = int(pv == test_df.at[u, t]) if np.isfinite(pv) else None
        rows.append(row)
    save_csv(pd.DataFrame(rows), out_dir / f"per_user_{cfg}.csv")


# ---------------------------------------------------------------------------
# STAMPA
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame) -> None:
    if df.empty:
        log.warning("Nessuna configurazione valutata.")
        return
    av = lambda cols: [c for c in cols if c in df.columns]
    fmt = lambda v: f"{v:.3f}"
    blocks = [
        ("MBTI - DICOTOMIE (metrica principale)",
         ["config", "mbti_n", "mbti_coverage", "mbti_dich_acc", "mbti_dich_bacc", "mbti_dich_f1", "mbti_dich_auc",
          "mbti_base_majletters_dich_acc", "mbti_base_knnletter_dich_acc", "mbti_dich_diff_vs_majletters",
          "mbti_dich_diff_vs_knnletter"]),
        ("MBTI - 16 TIPI",
         ["config", "mbti_acc", "mbti_top3", "mbti_letters", "mbti_macro_f1", "mbti_base_majority_acc",
          "mbti_base_knn_acc", "mbti_acc_diff_vs_knn", "mbti_mcnemar_p_vs_knn", "mbti_ece", "mbti_pred_top_share"]),
        ("BIG FIVE (binario)",
         ["config", "bf_n", "bf_coverage", "bf_acc", "bf_bacc", "bf_f1", "bf_mcc", "bf_pos_rate_pred",
          "bf_pos_rate_true", "bf_base_majority_acc", "bf_base_knn_acc", "bf_acc_diff_vs_majority",
          "bf_acc_diff_vs_knn", "bf_profile_exact"]),
        ("MBTI - AUC e SOGLIA PRIOR-MATCHED (le probabilita' ordinano gli utenti anche se non calibrate)",
         ["config", "mbti_auc", "mbti_auc_ci_lo", "mbti_auc_ci_hi", "mbti_base_knn_auc", "mbti_auc_diff_vs_knn",
          "mbti_pm_bacc", "mbti_pm_bacc_ci_lo", "mbti_pm_bacc_ci_hi", "mbti_pm_mcc", "mbti_brier_skill",
          "mbti_nll_skill_vs_prior"]),
        ("BIG FIVE - AUC e SOGLIA PRIOR-MATCHED",
         ["config", "bf_auc", "bf_auc_ci_lo", "bf_auc_ci_hi", "bf_base_knn_auc", "bf_auc_diff_vs_knn",
          "bf_pm_bacc", "bf_pm_bacc_ci_lo", "bf_pm_bacc_ci_hi", "bf_pm_mcc", "bf_brier_skill",
          "bf_logloss_skill"]),
    ]
    for title, cols in blocks:
        cols = av(cols)
        if len(cols) > 1:
            print(f"\n=== GENERAZIONE: {title} ===")
            print(df[cols].to_string(index=False, float_format=fmt))


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, nargs="+", help="file predictions_*.json (default: tutti in --gen-dir)")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--test-labels", type=Path, help="default: <data-dir>/test_labels.csv")
    ap.add_argument("--retrieval-dir", type=Path, default=Path("data/retrieval"))
    ap.add_argument("--gen-dir", type=Path, default=Path("data/generation"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/evaluation"))
    ap.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    ap.add_argument("--bootstrap", type=int, default=1000, help="numero di bootstrap (0 = disattivato)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reference", help="config di riferimento (es. zero-shot): confronto appaiato delle altre con questa")
    ap.add_argument("--skip-retrieval", action="store_true")
    ap.add_argument("--skip-generation", action="store_true")
    a = ap.parse_args()

    test_df = read_labels(a.test_labels or a.data_dir / "test_labels.csv")
    corpora = {}
    for task in ("mbti", "big_five"):
        p = a.data_dir / f"{task}_labels.csv"
        if p.exists():
            corpora[task] = read_labels(p)
        else:
            log.warning("Corpus %s non trovato: %s", task, p)

    n_bf = int(has_full_big_five(test_df).sum())
    log.info("Test: %d autori | MBTI validi: %d | Big Five completi: %d", len(test_df),
             int(test_df["mbti"].notna().sum()), n_bf)
    log.info("Test, 'high' per tratto: %s", {t: f"{test_df[t].mean():.2f}" for t in TRAITS})
    if "big_five" in corpora:
        log.info("Corpus Big Five: %d autori completi | 'high' per tratto: %s",
                 int(has_full_big_five(corpora["big_five"]).sum()),
                 {t: f"{corpora['big_five'][t].mean():.2f}" for t in TRAITS})
    if n_bf == 0:
        log.warning("Nessun utente test ha tutti e 5 i tratti Big Five: controlla test_labels.csv")

    n_test_total = None
    tc = a.data_dir / "test_comments.csv"
    if tc.exists():
        n_test_total = int(pd.read_csv(tc, usecols=["author_id"], dtype=str)["author_id"].nunique())

    # ------------------------------------------------------------ retrieval
    if not a.skip_retrieval:
        files = discover_files(a.retrieval_dir)
        if files:
            rdf = evaluate_retrieval(files, test_df, corpora, tuple(a.ks))
            save_csv(rdf, a.out_dir / "retrieval_metrics.csv")
            print_retrieval_summary(rdf, max(a.ks))
        else:
            log.warning("Nessun file di retrieval in %s", a.retrieval_dir)

    # ----------------------------------------------------------- generazione
    if a.skip_generation:
        return
    pfiles = a.predictions or sorted(a.gen_dir.glob("predictions_*.json"))
    if not pfiles:
        log.warning("Nessun file predictions_*.json in %s", a.gen_dir)
        return

    rows, cmp_all = [], {}
    for pf in pfiles:
        log.info("Valutazione configurazione: %s", Path(pf).name)
        res = evaluate_predictions(pf, test_df, corpora, a.bootstrap, a.seed, a.gen_dir, n_test_total)
        cmp_all[res["config"]] = res.pop("_cmp")
        rows.append(summary_row(res))
        write_outputs(res, test_df, a.out_dir)
    sdf = pd.DataFrame(rows)
    save_csv(sdf, a.out_dir / "summary.csv")
    print_summary(sdf)

    if a.reference:
        if a.reference not in cmp_all:
            log.warning("Config di riferimento '%s' non tra quelle valutate (%s)", a.reference, list(cmp_all))
        else:
            crow = []
            for cfg, store in cmp_all.items():
                if cfg == a.reference:
                    continue
                for r in compare_configs(store, cmp_all[a.reference], a.bootstrap, a.seed):
                    crow.append({"config": cfg, "reference": a.reference, **r})
            if crow:
                cdf = pd.DataFrame(crow)
                save_csv(cdf, a.out_dir / "comparison.csv")
                print(f"\n=== CONFRONTO APPAIATO (config - {a.reference}) ===")
                print(cdf[["config", "task", "metric", "n", "diff", "ci_lo", "ci_hi", "mcnemar_p"]]
                      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log.info("Valutazione completata. Risultati in %s", a.out_dir)


if __name__ == "__main__":
    main()
