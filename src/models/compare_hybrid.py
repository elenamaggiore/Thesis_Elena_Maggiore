"""
Confronto sugli STESSI autori, con bootstrap appaiato sull'AUC.

    python compare_hybrid.py --hybrid Models_hybrid_s11 --roberta Models_roberta_s11 \
        --nolex Models_hybrid_nolex_s11 --out confronto.csv

--roberta e --nolex sono facoltativi. Con --nolex calcola anche la media
(ibrido senza TF-IDF + TF-IDF), da battere con il modello a tre rami.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def auc(y, p):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if not n1 or not n0:
        return np.nan
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def read(path):
    return pd.read_csv(path, dtype={"id": str}).set_index("id")


def aligned(ref, other, rel):
    if set(ref.index) != set(other.index):
        raise ValueError(f"{rel}: autori di validation diversi, confronto non valido")
    other = other.loc[ref.index]
    if not (other["label"] == ref["label"]).all():
        raise ValueError(f"{rel}: etichette diverse")
    return other["prob"].to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", required=True)
    ap.add_argument("--roberta")
    ap.add_argument("--nolex")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default="confronto.csv")
    args = ap.parse_args()

    rows = []
    root = Path(args.hybrid)
    for f in sorted(root.glob("*/*/*/*/val_probs.csv")):
        rel = f.relative_to(root)
        df = read(f)
        y = df["label"].to_numpy().astype(int)
        models = {"ibrido": df["prob"].to_numpy()}
        if "prob_tfidf" in df:
            models["tfidf"] = df["prob_tfidf"].to_numpy()
        for name, other_root in (("roberta", args.roberta), ("nolex", args.nolex)):
            if other_root and (Path(other_root) / rel).exists():
                models[name] = aligned(df, read(Path(other_root) / rel), rel)
            elif other_root:
                print(f"[manca] {name}: {rel}")
        if "nolex" in models and "tfidf" in models:
            models["media_nolex_tfidf"] = (models["nolex"] + models["tfidf"]) / 2

        idx = np.random.default_rng(0).integers(0, len(y), (args.n_boot, len(y)))
        for name, p in models.items():
            row = {"masking": rel.parts[0], "dataset": rel.parts[1], "target": rel.parts[2],
                   "modello": name, "n": len(y), "auc": auc(y, p)}
            if name != "ibrido":
                d = np.array([auc(y[i], models["ibrido"][i]) - auc(y[i], p[i]) for i in idx])
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                row.update(diff_ibrido_meno_modello=auc(y, models["ibrido"]) - row["auc"],
                           ci95_low=lo, ci95_high=hi)
            rows.append(row)

    if not rows:
        raise SystemExit("Nessun val_probs.csv trovato")
    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    print(res.pivot_table(index=["masking", "dataset"], columns="modello", values="auc").round(3))
    print(f"Dettaglio: {args.out}")


if __name__ == "__main__":
    main()
