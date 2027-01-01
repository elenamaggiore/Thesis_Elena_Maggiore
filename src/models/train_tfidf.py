# Libraries:
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from chunks import read_split

# This function turns probabilities into binary predictions and calculates accuracy, balanced accuracy,
# macro F1, positive F1 and mcc.
def calculate_metrics(y, prob):
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= 0.5).astype(int)

    result = {
        "n_authors": int(len(y)),
        "pos_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "macro_f1": float(
            f1_score(y, pred, average="macro", zero_division=0)
        ),
        "f1_pos": float(
            f1_score(y, pred, zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(y, pred)),
    }

    if len(np.unique(y)) == 2:
        result["auc"] = float(roc_auc_score(y, prob))
    else:
        result["auc"] = None

    return result

# This functions creates the TF-IDF vectorisers, one using words and the other using characters, then performs the union.
def build_vectorizer():
    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        max_features=100_000,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        dtype=np.float32,
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=150_000,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        dtype=np.float32,
    )

    return FeatureUnion([
        ("word", word_tfidf),
        ("char", char_tfidf),
    ])

# This function trains one model.
def train_run(
    train_csv,
    val_csv,
    target,
    out_dir,
    C=1.0,
    max_iter=2000,
    seed=11,
):
    start = time.time()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTarget: {target}")
    print(f"Train: {train_csv}")
    print(f"Validation: {val_csv}")

    tr_txt, tr_y, tr_ids, tr_drop = read_split(
        train_csv, target
    )

    va_txt, va_y, va_ids, va_drop = read_split(
        val_csv, target
    )

    tr_y = np.asarray(tr_y, dtype=int)
    va_y = np.asarray(va_y, dtype=int)

    tr_txt = [str(x) for x in tr_txt]
    va_txt = [str(x) for x in va_txt]

    if len(tr_txt) == 0 or len(va_txt) == 0:
        raise ValueError("Empty dataset.")

    if len(np.unique(tr_y)) < 2:
        raise ValueError(
            f"Target {target} has only one class."
        )

    if len(tr_txt) != len(tr_y) or len(va_txt) != len(va_y):
        raise ValueError("Dataset length does not match")

    print(
        f"Train authors={len(tr_txt)} | "
        f"Validation authors={len(va_txt)}"
    )
    print(
        f"Train distribution: "
        f"Positive class={tr_y.mean():.3f}"
    )
    print(
        f"Validation distribution: "
        f"Positive class={va_y.mean():.3f}"
    )

    print("Building TF-IDF features...")

    vectorizer = build_vectorizer()

    X_train = vectorizer.fit_transform(tr_txt)
    X_val = vectorizer.transform(va_txt)

    print(f"Train features: {X_train.shape}")
    print(f"Validation features: {X_val.shape}")


    print("Training Log-Reg...")

    clf = LogisticRegression(
        C=C,
        class_weight="balanced",
        max_iter=max_iter,
        solver="liblinear",
        random_state=seed,
    )

    clf.fit(X_train, tr_y)
    prob = clf.predict_proba(X_val)
    positive_col = list(clf.classes_).index(1)
    val_prob = prob[:, positive_col]

    val_output = pd.DataFrame({
        "id": [str(x) for x in va_ids],
        "prob": val_prob,
        "label": va_y,
    })

    if val_output["id"].duplicated().any():
        raise ValueError("Duplicated IDs.")

    val_output.to_csv(
        out_dir / "val_probs.csv",
        index=False,
    )

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": clf,
            "target": target,
            "C": C,
            "seed": seed,
        },
        out_dir / "tfidf_lr.joblib",
    )

 
    metrics = calculate_metrics(va_y, val_prob)

    result = {
        "target": target,
        "n_train_authors": len(tr_txt),
        "n_val_authors": len(va_txt),
        "train_rows_dropped_no_text": int(tr_drop),
        "val_rows_dropped_no_text": int(va_drop),
        "C": C,
        "class_weight": "balanced",
        "metrics_at_0.5": metrics,
        "seconds": round(time.time() - start, 2),
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(
        f"Validation AUC: "
        f"{metrics['auc'] if metrics['auc'] is not None else 'N/A'}"
    )
    print(f"Validation MCC: {metrics['mcc']:.3f}")
    print(f"Tempo: {result['seconds']} secondi")
    print(f"Output: {out_dir}")

    return result


# Main
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out", required=True)

    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max_iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=11)

    args = parser.parse_args()

    train_run(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        target=args.target,
        out_dir=args.out,
        C=args.C,
        max_iter=args.max_iter,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
