
"""
evaluate.py

Evaluation offline delle run CNN/altre run già addestrate.

Utilizza ESCLUSIVAMENTE val_probs.csv.

NON richiede GPU.
NON rilancia training.
NON modifica checkpoint.
NON legge test_probs.csv.

Pipeline:
1. Caricamento probabilità di validation.
2. Media delle probabilità tra seed.
3. Verifica della coerenza degli autori e delle label
   all'interno di ciascun dataset.
4. Selezione soglia per target tramite MCC.
5. Calcolo metriche.
6. Bootstrap percentile IC 95%.
7. Confronto INDIPENDENTE MBTI vs Big Five.
8. Ranking separato delle configurazioni.

IMPORTANTE:
- MBTI e Big Five NON vengono appaiati.
- Ogni dataset mantiene tutti i propri autori.
- Il bootstrap MBTI e Big Five è indipendente.
- Exact Match viene confrontato solo all'interno
  dello stesso dataset, non tra MBTI e Big Five.

Gli ID devono essere coerenti tra target e seed
all'interno dello stesso dataset.

Output:
- val_per_target.csv
- val_combined.csv
- val_thresholds.csv
- val_bootstrap_ci.csv
- val_ranking.csv
- skipped_configurations.csv

Esempio:
python evaluate.py \
    --ckpt Models_cnn_s11 Models_cnn_s12 Models_cnn_s13 \
    --out validation_results_cnn \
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


# =========================================================
# CONFIGURATION
# =========================================================

MASKINGS = [
    "none",
    "limited",
    "full",
    "llm",
]

STRATEGIES = [
    "paper_leaky",
    "noleak_full",
    "noleak_minimal",
    "no_oversampling",
    "undersampling",
]

TARGETS = {
    "mbti": [
        "introverted",
        "intuitive",
        "thinking",
        "perceiving",
    ],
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
# 1. DATA LOADING
# =========================================================

def load_dataset(roots, masking, dataset, strategy):
    """
    Carica val_probs.csv per tutti i target di un dataset.

    Le probabilità dei diversi seed vengono mediate
    per autore.

    Verifiche:
    - stessi ID tra i seed;
    - label coerenti tra i seed;
    - ID coerenti tra i target dello stesso dataset;
    - probabilità finite e comprese in [0,1];
    - label binarie.

    MBTI e Big Five vengono caricati separatamente.

    Non viene effettuato alcun confronto degli ID
    tra i due dataset.

    Restituisce:
        DataFrame con p_target e y_target.
        Dizionario con il numero di seed per target.
    """

    merged = None
    seed_counts = {}

    for target in TARGETS[dataset]:

        frames = []

        # -------------------------------------------------
        # LOAD ALL SEEDS
        # -------------------------------------------------

        for root in roots:

            path = (
                Path(root)
                / masking
                / dataset
                / target
                / strategy
                / "val_probs.csv"
            )

            if not path.exists():
                continue

            df = pd.read_csv(
                path,
                dtype={"id": str},
            )

            required = {
                "id",
                "prob",
                "label",
            }

            if not required.issubset(df.columns):
                raise ValueError(
                    f"Missing columns in {path}. "
                    f"Required: {required}"
                )

            df = df[
                ["id", "prob", "label"]
            ].copy()

            # -------------------------------------------------
            # ID VALIDATION
            # -------------------------------------------------

            if df["id"].isna().any():
                raise ValueError(
                    f"Missing IDs in {path}"
                )

            if df["id"].duplicated().any():
                raise ValueError(
                    f"Duplicate IDs in {path}"
                )

            # -------------------------------------------------
            # PROBABILITY VALIDATION
            # -------------------------------------------------

            df["prob"] = pd.to_numeric(
                df["prob"],
                errors="raise",
            )

            if not np.isfinite(df["prob"]).all():
                raise ValueError(
                    f"Invalid probabilities in {path}"
                )

            if not df["prob"].between(0, 1).all():
                raise ValueError(
                    f"Probabilities outside [0,1] in {path}"
                )

            # -------------------------------------------------
            # LABEL VALIDATION
            # -------------------------------------------------

            df["label"] = pd.to_numeric(
                df["label"],
                errors="raise",
            )

            if not df["label"].isin([0, 1]).all():
                raise ValueError(
                    f"Non-binary labels in {path}"
                )

            df["label"] = df["label"].astype(int)

            frames.append(df)

        # -------------------------------------------------
        # NO FILES FOUND
        # -------------------------------------------------

        if not frames:
            return None, {}

        # -------------------------------------------------
        # SAME AUTHORS ACROSS SEEDS
        # -------------------------------------------------

        reference_ids = set(
            frames[0]["id"]
        )

        for frame in frames[1:]:

            if set(frame["id"]) != reference_ids:
                raise ValueError(
                    "Different author IDs across seeds: "
                    f"{masking}/{dataset}/{target}/{strategy}"
                )

        # -------------------------------------------------
        # LABEL CONSISTENCY ACROSS SEEDS
        # -------------------------------------------------

        all_frames = pd.concat(
            frames,
            ignore_index=True,
        )

        label_counts = (
            all_frames
            .groupby("id")["label"]
            .nunique()
        )

        if (label_counts > 1).any():
            raise ValueError(
                "Inconsistent labels across seeds: "
                f"{dataset}/{target}"
            )

        # -------------------------------------------------
        # MEAN PROBABILITY ACROSS SEEDS
        # -------------------------------------------------

        g = (
            all_frames
            .groupby("id", sort=False)
            .agg(
                prob=("prob", "mean"),
                label=("label", "first"),
            )
        )

        g = g.rename(
            columns={
                "prob": f"p_{target}",
                "label": f"y_{target}",
            }
        )

        # -------------------------------------------------
        # SAME AUTHORS ACROSS TARGETS
        # -------------------------------------------------

        if merged is None:

            merged = g.copy()

        else:

            reference_ids = set(merged.index)
            current_ids = set(g.index)

            if reference_ids != current_ids:

                raise ValueError(
                    "Different validation author IDs "
                    "across targets within the same dataset: "
                    f"{masking}/{dataset}/{strategy}. "
                    "Combined metrics and exact_match "
                    "cannot be calculated reliably."
                )

            # Riordina in base agli ID del primo target.
            g = g.reindex(merged.index)

            merged = pd.concat(
                [merged, g],
                axis=1,
            )

        seed_counts[target] = len(frames)

    return merged, seed_counts


# =========================================================
# 2. ARRAY CONVERSION
# =========================================================

def arrays(D, dataset):

    y = np.stack(
        [
            D[f"y_{target}"].to_numpy(dtype=int)
            for target in TARGETS[dataset]
        ],
        axis=1,
    )

    p = np.stack(
        [
            D[f"p_{target}"].to_numpy(dtype=float)
            for target in TARGETS[dataset]
        ],
        axis=1,
    )

    return y, p


# =========================================================
# 3. THRESHOLD SELECTION
# =========================================================

def select_thresholds(D, dataset):

    y, p = arrays(
        D,
        dataset,
    )

    thresholds = []
    rows = []

    for j, target in enumerate(
        TARGETS[dataset]
    ):

        thr, val_mcc = select_threshold(
            y[:, j],
            p[:, j],
        )

        thresholds.append(thr)

        rows.append(
            {
                "dataset": dataset,
                "target": target,
                "threshold": thr,
                "validation_mcc_at_threshold": val_mcc,
                "n_authors": len(y),
                "pos_rate": float(y[:, j].mean()),
            }
        )

    return np.asarray(thresholds), rows


# =========================================================
# 4. METRIC CALCULATION
# =========================================================

def evaluate_targets(y, p, thresholds):

    results = []

    for j in range(y.shape[1]):

        result = binary_metrics(
            y[:, j],
            p[:, j],
            thresholds[j],
        )

        results.append(result)

    return results


def combined_metrics(y, p, thresholds):
    """
    Media delle metriche sui target.

    exact_match:
    percentuale di autori per cui tutti i target
    del rispettivo dataset sono classificati correttamente.

    Viene calcolato separatamente per MBTI e Big Five.
    """

    results = evaluate_targets(
        y,
        p,
        thresholds,
    )

    M = np.asarray(
        [
            [r[m] for m in METRICS]
            for r in results
        ]
    )

    mean_metrics = np.nanmean(
        M,
        axis=0,
    )

    predictions = (
        p >= thresholds.reshape(1, -1)
    ).astype(int)

    exact_match = float(
        (predictions == y).all(axis=1).mean()
    )

    combined = np.append(
        mean_metrics,
        exact_match,
    )

    return combined, results


# =========================================================
# 5. BOOTSTRAP
# =========================================================

def bootstrap_ci(samples):
    """
    Intervallo percentile bootstrap al 95%.
    """

    samples = np.asarray(
        samples,
        dtype=float,
    )

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            RuntimeWarning,
        )

        low, high = np.nanpercentile(
            samples,
            [2.5, 97.5],
            axis=0,
        )

    return low, high


def run_bootstrap(
    ym,
    pm,
    tm,
    yb,
    pb,
    tb,
    n_boot,
    rng,
):
    """
    Bootstrap INDIPENDENTE tra MBTI e Big Five.

    A ogni iterazione:

    1. Estrazione con rimpiazzo degli autori MBTI.
    2. Estrazione indipendente degli autori Big Five.
    3. Calcolo metriche MBTI.
    4. Calcolo metriche Big Five.
    5. Calcolo differenza MBTI - Big Five.

    Le soglie vengono mantenute fisse.

    Gli intervalli descrivono quindi l'incertezza
    campionaria condizionata alle soglie selezionate
    sulla validation completa.

    IMPORTANTE:
    Exact Match non viene sottratto tra i dataset,
    perché MBTI ha 4 target e Big Five ne ha 5.
    """

    nm = len(ym)
    nb = len(yb)

    combined_boot = {
        "mbti": [],
        "big_five": [],
        "mbti_minus_big_five": [],
    }

    target_boot = {
        "mbti": [
            [] for _ in range(ym.shape[1])
        ],
        "big_five": [
            [] for _ in range(yb.shape[1])
        ],
    }

    for _ in range(n_boot):

        # -------------------------------------------------
        # INDEPENDENT RESAMPLING
        # -------------------------------------------------

        idx_m = rng.integers(
            0,
            nm,
            size=nm,
        )

        idx_b = rng.integers(
            0,
            nb,
            size=nb,
        )

        # -------------------------------------------------
        # MBTI
        # -------------------------------------------------

        cm, rm = combined_metrics(
            ym[idx_m],
            pm[idx_m],
            tm,
        )

        # -------------------------------------------------
        # BIG FIVE
        # -------------------------------------------------

        cb, rb = combined_metrics(
            yb[idx_b],
            pb[idx_b],
            tb,
        )

        # -------------------------------------------------
        # STORE RESULTS
        # -------------------------------------------------

        combined_boot["mbti"].append(cm)

        combined_boot["big_five"].append(cb)

        # Differenza delle sei metriche confrontabili.
        # Exact Match resta NaN: 4 target vs 5 target.
        delta = cm - cb
        delta[-1] = np.nan

        combined_boot[
            "mbti_minus_big_five"
        ].append(delta)

        # -------------------------------------------------
        # PER-TARGET MBTI
        # -------------------------------------------------

        for j, result in enumerate(rm):

            target_boot["mbti"][j].append(
                [
                    result[m]
                    for m in METRICS
                ]
            )

        # -------------------------------------------------
        # PER-TARGET BIG FIVE
        # -------------------------------------------------

        for j, result in enumerate(rb):

            target_boot["big_five"][j].append(
                [
                    result[m]
                    for m in METRICS
                ]
            )

    # -----------------------------------------------------
    # CONVERT TO NUMPY
    # -----------------------------------------------------

    combined_boot = {
        key: np.asarray(value)
        for key, value in combined_boot.items()
    }

    target_boot = {
        dataset: [
            np.asarray(values)
            for values in targets
        ]
        for dataset, targets in target_boot.items()
    }

    return combined_boot, target_boot


# =========================================================
# 6. RANKING
# =========================================================

def create_ranking(combined_df):
    """
    Ranking separato per MBTI e Big Five.

    Criteri:
    - ROC-AUC
    - Balanced Accuracy
    - MCC

    Per ciascuna metrica viene calcolato il ranking
    delle configurazioni.

    Score finale = media dei tre rank.

    Rank inferiore = configurazione migliore.

    AUC è indipendente dalla soglia.
    BA e MCC utilizzano soglie selezionate sulla
    stessa validation e vanno interpretate con cautela.
    """

    rows = []

    for dataset in [
        "mbti",
        "big_five",
    ]:

        subset = combined_df[
            combined_df["dataset"] == dataset
        ].copy()

        if subset.empty:
            continue

        pivot = subset.pivot_table(
            index=[
                "masking",
                "strategy",
            ],
            columns="metric",
            values="value",
        )

        required = [
            "auc",
            "balanced_accuracy",
            "mcc",
        ]

        pivot = pivot.dropna(
            subset=required
        )

        if pivot.empty:
            continue

        ranks = pivot[required].rank(
            ascending=False,
            method="average",
        )

        pivot["mean_rank"] = ranks.mean(
            axis=1
        )

        pivot["ranking_score"] = (
            1 - (
                (pivot["mean_rank"] - 1)
                / max(len(pivot) - 1, 1)
            )
        )

        pivot = pivot.sort_values(
            [
                "mean_rank",
                "auc",
            ],
            ascending=[
                True,
                False,
            ],
        )

        for position, (
            (masking, strategy),
            row,
        ) in enumerate(
            pivot.iterrows(),
            start=1,
        ):

            rows.append(
                {
                    "dataset": dataset,
                    "rank": position,
                    "masking": masking,
                    "strategy": strategy,
                    "auc": row["auc"],
                    "balanced_accuracy": row[
                        "balanced_accuracy"
                    ],
                    "mcc": row["mcc"],
                    "mean_rank": row["mean_rank"],
                    "ranking_score": row[
                        "ranking_score"
                    ],
                }
            )

    return pd.DataFrame(rows)


# =========================================================
# 7. MAIN
# =========================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--ckpt",
        nargs="+",
        required=True,
        help="Cartelle delle run già addestrate.",
    )

    ap.add_argument(
        "--out",
        default="validation_results",
    )

    ap.add_argument(
        "--n_boot",
        type=int,
        default=2000,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = ap.parse_args()

    if args.n_boot < 100:
        raise ValueError(
            "Use at least 100 bootstrap iterations."
        )

    out = Path(args.out)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng(
        args.seed
    )

    per_target = []
    combined_rows = []
    threshold_rows = []
    bootstrap_rows = []
    skipped = []

    # -----------------------------------------------------
    # CONFIGURATIONS
    # -----------------------------------------------------

    for masking in MASKINGS:

        for strategy in STRATEGIES:

            print(
                f"\n[{masking} | {strategy}]"
            )

            # -------------------------------------------------
            # LOAD MBTI
            # -------------------------------------------------

            Dm, sm = load_dataset(
                args.ckpt,
                masking,
                "mbti",
                strategy,
            )

            # -------------------------------------------------
            # LOAD BIG FIVE
            # -------------------------------------------------

            Db, sb = load_dataset(
                args.ckpt,
                masking,
                "big_five",
                strategy,
            )

            # -------------------------------------------------
            # MISSING DATA
            # -------------------------------------------------

            if Dm is None or Db is None:

                skipped.append(
                    {
                        "masking": masking,
                        "strategy": strategy,
                        "reason": "Missing validation probabilities",
                    }
                )

                print(
                    "  SKIPPED: missing CSV files."
                )

                continue

            # -------------------------------------------------
            # INDEPENDENT DATASETS
            # -------------------------------------------------

            # NON viene calcolata un'intersezione tra MBTI
            # e Big Five.
            #
            # Ciascun dataset mantiene tutti i propri autori.

            ym, pm = arrays(
                Dm,
                "mbti",
            )

            yb, pb = arrays(
                Db,
                "big_five",
            )

            n_authors_mbti = len(ym)
            n_authors_big_five = len(yb)

            print(
                f"  MBTI authors: {n_authors_mbti}"
            )

            print(
                f"  Big Five authors: {n_authors_big_five}"
            )

            # -------------------------------------------------
            # THRESHOLD SELECTION
            # -------------------------------------------------

            tm, rows_m = select_thresholds(
                Dm,
                "mbti",
            )

            tb, rows_b = select_thresholds(
                Db,
                "big_five",
            )

            for row in rows_m + rows_b:

                threshold_rows.append(
                    {
                        "masking": masking,
                        "strategy": strategy,
                        **row,
                    }
                )

            # -------------------------------------------------
            # POINT ESTIMATES
            # -------------------------------------------------

            cm, rm = combined_metrics(
                ym,
                pm,
                tm,
            )

            cb, rb = combined_metrics(
                yb,
                pb,
                tb,
            )

            # -------------------------------------------------
            # BOOTSTRAP INDEPENDENTE
            # -------------------------------------------------

            boot, target_boot = run_bootstrap(
                ym,
                pm,
                tm,
                yb,
                pb,
                tb,
                args.n_boot,
                rng,
            )

            # -------------------------------------------------
            # PER-TARGET RESULTS
            # -------------------------------------------------

            datasets_results = [
                (
                    "mbti",
                    rm,
                    TARGETS["mbti"],
                    tm,
                    target_boot["mbti"],
                    sm,
                    n_authors_mbti,
                ),
                (
                    "big_five",
                    rb,
                    TARGETS["big_five"],
                    tb,
                    target_boot["big_five"],
                    sb,
                    n_authors_big_five,
                ),
            ]

            for (
                dataset,
                results,
                targets,
                thresholds,
                boot_targets,
                seeds,
                n_authors,
            ) in datasets_results:

                for j, (
                    target,
                    result,
                ) in enumerate(
                    zip(targets, results)
                ):

                    bt = boot_targets[j]

                    low, high = bootstrap_ci(
                        bt
                    )

                    row = {
                        "masking": masking,
                        "strategy": strategy,
                        "dataset": dataset,
                        "target": target,
                        "n_authors": n_authors,
                        "n_seeds": seeds[target],
                        "threshold": thresholds[j],
                        "pos_rate": result["pos_rate"],
                        "majority_acc": result[
                            "majority_acc"
                        ],
                    }

                    for k, metric in enumerate(
                        METRICS
                    ):

                        row[metric] = result[metric]

                        row[
                            f"{metric}_ci95_low"
                        ] = low[k]

                        row[
                            f"{metric}_ci95_high"
                        ] = high[k]

                    per_target.append(row)

                    # -----------------------------------------
                    # BOOTSTRAP CI DEDICATO
                    # -----------------------------------------

                    for k, metric in enumerate(
                        METRICS
                    ):

                        bootstrap_rows.append(
                            {
                                "masking": masking,
                                "strategy": strategy,
                                "dataset": dataset,
                                "target": target,
                                "metric": metric,
                                "value": result[metric],
                                "ci95_low": low[k],
                                "ci95_high": high[k],
                                "n_authors": n_authors,
                                "n_authors_mbti": n_authors_mbti,
                                "n_authors_big_five": n_authors_big_five,
                                "n_boot": args.n_boot,
                                "interval_type": "percentile",
                            }
                        )

            # -------------------------------------------------
            # COMBINED RESULTS
            # -------------------------------------------------

            delta_point = cm - cb

            # Exact Match non è direttamente confrontabile:
            # MBTI comprende 4 target, Big Five ne comprende 5.
            delta_point[-1] = np.nan

            points = {
                "mbti": cm,
                "big_five": cb,
                "mbti_minus_big_five": delta_point,
            }

            n_seeds_mbti = min(
                sm.values()
            )

            n_seeds_big_five = min(
                sb.values()
            )

            n_seeds_combined = min(
                n_seeds_mbti,
                n_seeds_big_five,
            )

            for dataset, point in points.items():

                # ---------------------------------------------
                # SAMPLE SIZE AND SEED COUNTS
                # ---------------------------------------------

                if dataset == "mbti":

                    n_authors = n_authors_mbti
                    n_seeds = n_seeds_mbti

                elif dataset == "big_five":

                    n_authors = n_authors_big_five
                    n_seeds = n_seeds_big_five

                else:

                    # La differenza utilizza due campioni distinti.
                    # Non esiste un unico numero di autori.
                    n_authors = np.nan
                    n_seeds = n_seeds_combined

                # ---------------------------------------------
                # BOOTSTRAP INTERVALS
                # ---------------------------------------------

                low, high = bootstrap_ci(
                    boot[dataset]
                )

                for k, metric in enumerate(
                    COMBINED_METRICS
                ):

                    row = {
                        "masking": masking,
                        "strategy": strategy,
                        "dataset": dataset,
                        "metric": metric,
                        "value": point[k],
                        "ci95_low": low[k],
                        "ci95_high": high[k],
                        "n_authors": n_authors,
                        "n_authors_mbti": n_authors_mbti,
                        "n_authors_big_five": n_authors_big_five,
                        "n_seeds": n_seeds,
                        "n_boot": args.n_boot,
                        "interval_type": (
                            "percentile_independent"
                            if dataset == "mbti_minus_big_five"
                            else "percentile"
                        ),
                    }

                    combined_rows.append(row)

                    bootstrap_rows.append(
                        {
                            **row,
                            "target": "combined",
                        }
                    )

            # -------------------------------------------------
            # CONSOLE OUTPUT
            # -------------------------------------------------

            print(
                f"  MBTI: "
                f"AUC={cm[0]:.3f} | "
                f"BA={cm[1]:.3f} | "
                f"MCC={cm[2]:.3f}"
            )

            print(
                f"  Big Five: "
                f"AUC={cb[0]:.3f} | "
                f"BA={cb[1]:.3f} | "
                f"MCC={cb[2]:.3f}"
            )

            print(
                f"  Difference (independent): "
                f"AUC={cm[0]-cb[0]:+.3f} | "
                f"BA={cm[1]-cb[1]:+.3f} | "
                f"MCC={cm[2]-cb[2]:+.3f}"
            )

    # =====================================================
    # 8. SAVE OUTPUTS
    # =====================================================

    if not combined_rows:

        pd.DataFrame(skipped).to_csv(
            out / "skipped_configurations.csv",
            index=False,
        )

        print(
            "\nNo results generated. "
            "Check val_probs.csv files."
        )

        return

    P = pd.DataFrame(per_target)

    C = pd.DataFrame(combined_rows)

    B = pd.DataFrame(bootstrap_rows)

    T = pd.DataFrame(threshold_rows)

    R = create_ranking(C)

    # -----------------------------------------------------
    # PER TARGET
    # -----------------------------------------------------

    P.to_csv(
        out / "val_per_target.csv",
        index=False,
    )

    # -----------------------------------------------------
    # COMBINED
    # -----------------------------------------------------

    C.to_csv(
        out / "val_combined.csv",
        index=False,
    )

    # -----------------------------------------------------
    # THRESHOLDS
    # -----------------------------------------------------

    T.to_csv(
        out / "val_thresholds.csv",
        index=False,
    )

    # -----------------------------------------------------
    # BOOTSTRAP
    # -----------------------------------------------------

    B.to_csv(
        out / "val_bootstrap_ci.csv",
        index=False,
    )

    # -----------------------------------------------------
    # RANKING
    # -----------------------------------------------------

    R.to_csv(
        out / "val_ranking.csv",
        index=False,
    )

    # -----------------------------------------------------
    # SKIPPED CONFIGURATIONS
    # -----------------------------------------------------

    pd.DataFrame(skipped).to_csv(
        out / "skipped_configurations.csv",
        index=False,
    )

    # =====================================================
    # 9. PRINT RANKING
    # =====================================================

    print(
        "\n" + "=" * 80
    )

    print(
        "VALIDATION RANKING"
    )

    print(
        "=" * 80
    )

    for dataset in [
        "mbti",
        "big_five",
    ]:

        subset = R[
            R["dataset"] == dataset
        ]

        print(
            f"\n{dataset.upper()}"
        )

        if subset.empty:

            print(
                "No ranking available."
            )

            continue

        print(
            subset[
                [
                    "rank",
                    "masking",
                    "strategy",
                    "auc",
                    "balanced_accuracy",
                    "mcc",
                    "mean_rank",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )

    # =====================================================
    # 10. PRINT SAMPLE SIZES
    # =====================================================

    print(
        "\n" + "=" * 80
    )

    print(
        "VALIDATION SAMPLE SIZES"
    )

    print(
        "=" * 80
    )

    if not P.empty:

        for dataset in [
            "mbti",
            "big_five",
        ]:

            subset = P[
                P["dataset"] == dataset
            ]

            if not subset.empty:

                print(
                    f"{dataset}: "
                    f"{sorted(subset['n_authors'].unique().tolist())} "
                    f"authors"
                )

    # =====================================================
    # 11. PRINT SAVED FILES
    # =====================================================

    print(
        "\n" + "=" * 80
    )

    print(
        "FILES SAVED"
    )

    print(
        "=" * 80
    )

    for filename in [
        "val_per_target.csv",
        "val_combined.csv",
        "val_thresholds.csv",
        "val_bootstrap_ci.csv",
        "val_ranking.csv",
        "skipped_configurations.csv",
    ]:

        print(
            f"  {out / filename}"
        )

    print(
        "\nEvaluation completed."
    )


if __name__ == "__main__":
    main()
