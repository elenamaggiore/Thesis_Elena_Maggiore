"""
evaluate.py  (versione per split di validation DIVERSI tra target)

Valutazione offline sulle sole val_probs.csv. Non richiede GPU, non rilancia
training, non legge test_probs.csv.

PERCHE' QUESTA VERSIONE
-----------------------
Lo split train/validation e' stratificato sul singolo target: autori e dimensione
della validation possono coincidere, ma gli autori di validation cambiano da
target a target. Non esiste quindi un insieme di autori comune a tutti i target
(l'intersezione di quattro split al 20% e' di poche decine di autori).

Scelte:
- ogni target e' valutato sulla PROPRIA validation (tutti i suoi autori);
- soglia scelta per target (MCC massimo) sulla propria validation;
- metriche "combinate" = media delle metriche dei target del dataset;
- bootstrap: ogni target e' ricampionato in modo INDIPENDENTE; la combinata e'
  la media dei target ad ogni iterazione; la differenza MBTI - Big Five usa
  ricampionamenti indipendenti. Poiche' gli split dei target si sovrappongono in
  parte, l'IC della media e' approssimato;
- exact_match NON e' definito sulla validation (autori diversi per target):
  la colonna resta NaN. Va calcolato sul test Final, dove gli autori sono gli stessi;
- le probabilita' dei seed sono mediate per autore (stessi ID tra seed, altrimenti errore).

Output:
- val_per_target.csv, val_combined.csv, val_thresholds.csv,
  val_bootstrap_ci.csv, val_ranking.csv, skipped_configurations.csv

Esempio:
python evaluate.py \
    --ckpt Models_cnn_v2_s11 Models_cnn_v2_s12 Models_cnn_v2_s13 \
    --out validation_results_cnn_v2 \
    --n_boot 2000
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import METRICS, binary_metrics, select_threshold

warnings.filterwarnings("ignore", category=RuntimeWarning)

MASKINGS = ["none", "limited", "full", "llm"]

STRATEGIES = [
    "paper_leaky",
    "noleak_full",
    "noleak_minimal",
    "no_oversampling",
    "undersampling",
]

TARGETS = {
    "mbti": ["introverted", "intuitive", "thinking", "perceiving"],
    "big_five": [
        "openness",
        "conscientiousness",
        "extraversion",
        "agreeableness",
        "neuroticism",
    ],
}

COMBINED_METRICS = METRICS + ["exact_match"]


# =========================================================
# 1. DATA LOADING (un target alla volta)
# =========================================================

def load_target(roots, masking, dataset, target, strategy):
    """
    Carica val_probs.csv di un target da tutti i seed e media per autore.

    Ritorna (y, p, n_seeds) oppure None se non esiste nessun file.
    Verifica ID unici, probabilita' in [0,1], label binarie, stessi autori
    e stesse label tra seed.
    """
    frames = []

    for root in roots:
        path = (Path(root) / masking / dataset / target / strategy
                / "val_probs.csv")
        if not path.exists():
            continue

        df = pd.read_csv(path, dtype={"id": str})

        if not {"id", "prob", "label"}.issubset(df.columns):
            raise ValueError(f"Missing columns in {path}")

        df = df[["id", "prob", "label"]].copy()

        if df["id"].isna().any():
            raise ValueError(f"Missing IDs in {path}")
        if df["id"].duplicated().any():
            raise ValueError(f"Duplicate IDs in {path}")

        df["prob"] = pd.to_numeric(df["prob"], errors="raise")
        if not np.isfinite(df["prob"]).all():
            raise ValueError(f"Invalid probabilities in {path}")
        if not df["prob"].between(0, 1).all():
            raise ValueError(f"Probabilities outside [0,1] in {path}")

        df["label"] = pd.to_numeric(df["label"], errors="raise")
        if not df["label"].isin([0, 1]).all():
            raise ValueError(f"Non-binary labels in {path}")
        df["label"] = df["label"].astype(int)

        frames.append(df)

    if not frames:
        return None

    reference = set(frames[0]["id"])
    for frame in frames[1:]:
        if set(frame["id"]) != reference:
            raise ValueError(
                "Different author IDs across seeds: "
                f"{masking}/{dataset}/{target}/{strategy}"
            )

    allf = pd.concat(frames, ignore_index=True)

    if (allf.groupby("id")["label"].nunique() > 1).any():
        raise ValueError(
            "Inconsistent labels across seeds: "
            f"{masking}/{dataset}/{target}/{strategy}"
        )

    g = (
        allf.groupby("id", sort=True)
        .agg(prob=("prob", "mean"), label=("label", "first"))
    )

    return (
        g["label"].to_numpy(dtype=int),
        g["prob"].to_numpy(dtype=float),
        len(frames),
    )


def load_dataset(roots, masking, dataset, strategy):
    """
    Ritorna {target: (y, p, n_seeds)} oppure None se manca qualche target.
    Non si confrontano gli ID tra target.
    """
    data = {}
    missing = []

    for target in TARGETS[dataset]:
        loaded = load_target(roots, masking, dataset, target, strategy)
        if loaded is None:
            missing.append(target)
        else:
            data[target] = loaded

    if missing:
        return None, missing

    return data, []


# =========================================================
# 2. SOGLIE E METRICHE
# =========================================================

def select_thresholds(data, dataset):
    thresholds = {}
    rows = []

    for target in TARGETS[dataset]:
        y, p, _ = data[target]
        thr, val_mcc = select_threshold(y, p)
        thresholds[target] = thr
        rows.append({
            "dataset": dataset,
            "target": target,
            "threshold": thr,
            "validation_mcc_at_threshold": val_mcc,
            "n_authors": len(y),
            "pos_rate": float(y.mean()),
        })

    return thresholds, rows


def point_results(data, dataset, thresholds):
    return {
        target: binary_metrics(data[target][0], data[target][1],
                               thresholds[target])
        for target in TARGETS[dataset]
    }


def combine(results, dataset):
    """Media delle metriche sui target + exact_match = NaN."""
    M = np.asarray([
        [results[t][m] for m in METRICS]
        for t in TARGETS[dataset]
    ], dtype=float)
    return np.append(np.nanmean(M, axis=0), np.nan)


# =========================================================
# 3. BOOTSTRAP (indipendente per target)
# =========================================================

def bootstrap_dataset(data, dataset, thresholds, n_boot, rng):
    """
    Ritorna {target: array (n_boot, len(METRICS))}.
    Ogni target ricampiona i propri autori; soglia fissa.
    """
    out = {}

    for target in TARGETS[dataset]:
        y, p, _ = data[target]
        n = len(y)
        thr = thresholds[target]
        arr = np.empty((n_boot, len(METRICS)), dtype=float)

        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            r = binary_metrics(y[idx], p[idx], thr)
            arr[b] = [r[m] for m in METRICS]

        out[target] = arr

    return out


def combined_boot(target_boot, dataset):
    stack = np.stack([target_boot[t] for t in TARGETS[dataset]], axis=0)
    mean = np.nanmean(stack, axis=0)
    nan_col = np.full((mean.shape[0], 1), np.nan)
    return np.hstack([mean, nan_col])


def bootstrap_ci(samples):
    low, high = np.nanpercentile(
        np.asarray(samples, dtype=float), [2.5, 97.5], axis=0
    )
    return low, high


# =========================================================
# 4. RANKING
# =========================================================

def create_ranking(combined_df):
    """
    Ranking separato per MBTI e Big Five su AUC, Balanced Accuracy, MCC.
    Score = media dei tre rank (minore = meglio).
    """
    rows = []

    for dataset in ["mbti", "big_five"]:
        subset = combined_df[combined_df["dataset"] == dataset]
        if subset.empty:
            continue

        pivot = subset.pivot_table(
            index=["masking", "strategy"],
            columns="metric",
            values="value",
        )

        required = ["auc", "balanced_accuracy", "mcc"]
        pivot = pivot.dropna(subset=required)
        if pivot.empty:
            continue

        ranks = pivot[required].rank(ascending=False, method="average")
        pivot["mean_rank"] = ranks.mean(axis=1)
        pivot["ranking_score"] = 1 - (
            (pivot["mean_rank"] - 1) / max(len(pivot) - 1, 1)
        )
        pivot = pivot.sort_values(["mean_rank", "auc"],
                                  ascending=[True, False])

        for position, ((masking, strategy), row) in enumerate(
            pivot.iterrows(), start=1
        ):
            rows.append({
                "dataset": dataset,
                "rank": position,
                "masking": masking,
                "strategy": strategy,
                "auc": row["auc"],
                "balanced_accuracy": row["balanced_accuracy"],
                "mcc": row["mcc"],
                "mean_rank": row["mean_rank"],
                "ranking_score": row["ranking_score"],
            })

    return pd.DataFrame(rows)


# =========================================================
# 5. MAIN
# =========================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True,
                    help="Cartelle delle run gia' addestrate (una per seed).")
    ap.add_argument("--out", default="validation_results")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.n_boot < 100:
        raise ValueError("Use at least 100 bootstrap iterations.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    per_target, combined_rows = [], []
    threshold_rows, bootstrap_rows, skipped = [], [], []

    for masking in MASKINGS:
        for strategy in STRATEGIES:

            print(f"\n[{masking} | {strategy}]")

            try:
                Dm, miss_m = load_dataset(args.ckpt, masking, "mbti", strategy)
                Db, miss_b = load_dataset(args.ckpt, masking, "big_five",
                                          strategy)
            except ValueError as exc:
                skipped.append({"masking": masking, "strategy": strategy,
                                "reason": str(exc)})
                print(f"  SKIPPED: {exc}")
                continue

            if Dm is None or Db is None:
                reason = ("Missing validation probabilities: "
                          f"mbti={miss_m}, big_five={miss_b}")
                skipped.append({"masking": masking, "strategy": strategy,
                                "reason": reason})
                print(f"  SKIPPED: {reason}")
                continue

            datasets = {"mbti": Dm, "big_five": Db}
            results, boots, comb_point, comb_boot = {}, {}, {}, {}

            for dataset, data in datasets.items():
                thr, thr_rows = select_thresholds(data, dataset)
                for row in thr_rows:
                    threshold_rows.append(
                        {"masking": masking, "strategy": strategy, **row})

                results[dataset] = (thr, point_results(data, dataset, thr))
                boots[dataset] = bootstrap_dataset(
                    data, dataset, thr, args.n_boot, rng)
                comb_point[dataset] = combine(results[dataset][1], dataset)
                comb_boot[dataset] = combined_boot(boots[dataset], dataset)

            # ---- per target -------------------------------------
            for dataset, data in datasets.items():
                thr, res = results[dataset]
                for target in TARGETS[dataset]:
                    low, high = bootstrap_ci(boots[dataset][target])
                    r = res[target]
                    n_authors = len(data[target][0])
                    n_seeds = data[target][2]

                    row = {
                        "masking": masking,
                        "strategy": strategy,
                        "dataset": dataset,
                        "target": target,
                        "n_authors": n_authors,
                        "n_seeds": n_seeds,
                        "threshold": thr[target],
                        "pos_rate": r["pos_rate"],
                        "majority_acc": r["majority_acc"],
                    }
                    for k, metric in enumerate(METRICS):
                        row[metric] = r[metric]
                        row[f"{metric}_ci95_low"] = low[k]
                        row[f"{metric}_ci95_high"] = high[k]
                    per_target.append(row)

                    for k, metric in enumerate(METRICS):
                        bootstrap_rows.append({
                            "masking": masking,
                            "strategy": strategy,
                            "dataset": dataset,
                            "target": target,
                            "metric": metric,
                            "value": r[metric],
                            "ci95_low": low[k],
                            "ci95_high": high[k],
                            "n_authors": n_authors,
                            "n_boot": args.n_boot,
                            "interval_type": "percentile",
                        })

            # ---- combinate --------------------------------------
            diff_point = comb_point["mbti"] - comb_point["big_five"]
            diff_point[-1] = np.nan
            diff_boot = comb_boot["mbti"] - comb_boot["big_five"]
            diff_boot[:, -1] = np.nan

            points = {
                "mbti": (comb_point["mbti"], comb_boot["mbti"]),
                "big_five": (comb_point["big_five"], comb_boot["big_five"]),
                "mbti_minus_big_five": (diff_point, diff_boot),
            }

            n_auth = {
                ds: [len(datasets[ds][t][0]) for t in TARGETS[ds]]
                for ds in datasets
            }
            n_seeds_ds = {
                ds: min(datasets[ds][t][2] for t in TARGETS[ds])
                for ds in datasets
            }

            for name, (point, boot) in points.items():
                low, high = bootstrap_ci(boot)

                if name == "mbti_minus_big_five":
                    n_authors_min = np.nan
                    n_seeds = min(n_seeds_ds.values())
                    per_tgt = ""
                    interval = "percentile_independent"
                else:
                    n_authors_min = min(n_auth[name])
                    n_seeds = n_seeds_ds[name]
                    per_tgt = ";".join(
                        f"{t}={n}" for t, n in zip(TARGETS[name], n_auth[name])
                    )
                    interval = "percentile_mean_of_targets"

                for k, metric in enumerate(COMBINED_METRICS):
                    row = {
                        "masking": masking,
                        "strategy": strategy,
                        "dataset": name,
                        "metric": metric,
                        "value": point[k],
                        "ci95_low": low[k],
                        "ci95_high": high[k],
                        "n_authors_min_per_target": n_authors_min,
                        "n_authors_per_target": per_tgt,
                        "n_seeds": n_seeds,
                        "n_boot": args.n_boot,
                        "interval_type": interval,
                    }
                    combined_rows.append(row)
                    bootstrap_rows.append({**row, "target": "combined"})

            cm, cb = comb_point["mbti"], comb_point["big_five"]
            print(f"  MBTI:     AUC={cm[0]:.3f} | BA={cm[1]:.3f} | MCC={cm[2]:.3f}")
            print(f"  Big Five: AUC={cb[0]:.3f} | BA={cb[1]:.3f} | MCC={cb[2]:.3f}")

    # =====================================================
    # SALVATAGGIO
    # =====================================================

    pd.DataFrame(skipped).to_csv(out / "skipped_configurations.csv",
                                 index=False)

    if not combined_rows:
        print("\nNo results generated. Check val_probs.csv files.")
        return

    P = pd.DataFrame(per_target)
    C = pd.DataFrame(combined_rows)
    B = pd.DataFrame(bootstrap_rows)
    T = pd.DataFrame(threshold_rows)
    R = create_ranking(C)

    P.to_csv(out / "val_per_target.csv", index=False)
    C.to_csv(out / "val_combined.csv", index=False)
    T.to_csv(out / "val_thresholds.csv", index=False)
    B.to_csv(out / "val_bootstrap_ci.csv", index=False)
    R.to_csv(out / "val_ranking.csv", index=False)

    print("\n" + "=" * 80)
    print("VALIDATION RANKING")
    print("=" * 80)

    for dataset in ["mbti", "big_five"]:
        subset = R[R["dataset"] == dataset]
        print(f"\n{dataset.upper()}")
        if subset.empty:
            print("No ranking available.")
            continue
        print(subset[["rank", "masking", "strategy", "auc",
                      "balanced_accuracy", "mcc", "mean_rank"]]
              .round(3).to_string(index=False))

    print("\n" + "=" * 80)
    print("FILES SAVED")
    print("=" * 80)
    for name in ["val_per_target.csv", "val_combined.csv",
                 "val_thresholds.csv", "val_bootstrap_ci.csv",
                 "val_ranking.csv", "skipped_configurations.csv"]:
        print(f"  {out / name}")
    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
