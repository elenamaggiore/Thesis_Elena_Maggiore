
"""Apply sampling strategies and export aggregate and sequential Word2Vec data.

For each masking level, dataset, target and strategy, saves:

Text-level data:
    train_text.csv
    val_text.csv

Aggregate Word2Vec features (classical ML baseline):
    train_features.csv
    val_features.csv

Sequential Word2Vec features (TextCNN):
    train_sequences.pkl
    val_sequences.pkl
    train_sequence_labels.csv
    val_sequence_labels.csv

Diagnostics:
    report.csv
    sampling_report.csv

The sequential representation preserves token order and stores
one matrix (tokens x embedding dimensions) per chunk.

Word2Vec is fitted exclusively on the training documents.
Validation documents are transformed using the same fitted model.

SMOTE is applied only to aggregate Word2Vec features, never
to sequential embeddings.

GPT-2 synthetic documents are loaded from existing CSV files.
No text generation or SQLite cache access is performed.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.documents import load_documents
from src.data.targets import TARGETS
from src.sampling.prepare import prepare_target
from src.sampling.strategies import STRATEGIES


# ============================================================
# UTILITIES
# ============================================================

def safe_name(value):
    """Make a string safe for use as a filename."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def load_synthetic_csv(synthetic_dir, level, dataset, target, kind):
    """Load previously generated synthetic documents from CSV."""

    path = (
        Path(synthetic_dir)
        / level
        / dataset
        / f"{target}_{kind}.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Synthetic CSV not found: {path}"
        )

    syn = pd.read_csv(path)

    required = {
        "author",
        "source_author",
        "text",
        target,
        "is_synthetic",
        "synthetic_target",
        "input_strategy",
        "masking_level",
        "dataset",
    }

    missing = required - set(syn.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {path}: {sorted(missing)}"
        )

    # Keep only rows matching the requested experiment.
    syn = syn[
        (syn["synthetic_target"] == target)
        & (syn["input_strategy"] == kind)
        & (syn["masking_level"] == level)
        & (syn["dataset"] == dataset)
    ].copy()

    if syn.empty:
        raise ValueError(
            f"No synthetic documents found in {path} "
            f"for target={target}, input={kind}, level={level}"
        )

    syn["is_synthetic"] = True

    if syn["source_author"].isna().any():
        raise ValueError(
            f"Missing source_author values in {path}"
        )

    return syn.reset_index(drop=True)


def save_text_csv(df, path):
    """Save text-level data, serializing list-valued columns."""

    out = df.copy()

    for col in out.columns:
        if out[col].map(
            lambda x: isinstance(x, (list, dict))
        ).any():
            out[col] = out[col].apply(
                lambda x: json.dumps(x, ensure_ascii=False)
                if isinstance(x, (list, dict))
                else x
            )

    out.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# AGGREGATE FEATURES
# ============================================================

def save_feature_csv(X, y, path):
    """Save aggregate Word2Vec vectors and their labels."""

    if X is None or y is None:
        return

    X = np.asarray(X)
    y = np.asarray(y).astype(int)

    if len(X) != len(y):
        raise ValueError(
            f"Feature/label length mismatch: {len(X)} != {len(y)}"
        )

    columns = [f"w2v_{i}" for i in range(X.shape[1])]

    df = pd.DataFrame(X, columns=columns)
    df.insert(0, "y", y)

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# SEQUENTIAL FEATURES FOR TEXTCNN
# ============================================================

def save_sequence_dataset(
    df,
    preprocess,
    vectorizer,
    sequence_path,
    labels_path,
    chunk_size=256,
    stride=None,
):
    """
    Convert text documents into sequential Word2Vec chunks.

    Each chunk has shape:

        (number_of_tokens, embedding_dimension)

    Every chunk retains:
        - original row index
        - author ID
        - source author ID
        - binary target
        - synthetic flag
        - chunk index within the document

    Word2Vec is NOT fitted here.
    The already fitted training vectorizer is reused.
    """

    if vectorizer is None or preprocess is None:
        raise RuntimeError(
            "Preprocessor or Word2Vec vectorizer unavailable."
        )

    if "text" not in df.columns or "y" not in df.columns:
        raise ValueError(
            "Dataset must contain 'text' and 'y' columns."
        )

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if stride is None:
        stride = chunk_size

    if stride <= 0 or stride > chunk_size:
        raise ValueError(
            "stride must be positive and <= chunk_size."
        )

    if df.empty:
        raise ValueError(
            "Cannot generate sequences from an empty dataset."
        )

    # Same preprocessing used when fitting Word2Vec.
    token_docs = [
        preprocess(text)
        for text in df["text"].tolist()
    ]

    # Split each document into chunks.
    # author_indices refers to row positions in df.
    chunks, author_indices = (
        vectorizer.transform_sequences_chunked(
            token_docs,
            chunk_size=chunk_size,
            stride=stride,
        )
    )

    metadata = []
    chunk_counter = {}

    for chunk_idx, row_idx in enumerate(author_indices):

        row_idx = int(row_idx)
        row = df.iloc[row_idx]

        local_chunk_idx = chunk_counter.get(row_idx, 0)
        chunk_counter[row_idx] = local_chunk_idx + 1

        author = (
            row["author"]
            if "author" in df.columns
            else row_idx
        )

        source_author = (
            row["source_author"]
            if "source_author" in df.columns
            else author
        )

        is_synthetic = (
            bool(row["is_synthetic"])
            if "is_synthetic" in df.columns
            else False
        )

        metadata.append({
            "block_index": int(chunk_idx),
            "row_index": row_idx,
            "author": author,
            "source_author": source_author,
            "y": int(row["y"]),
            "is_synthetic": is_synthetic,
            "chunk_index": int(local_chunk_idx),
            "n_tokens": int(len(chunks[chunk_idx])),
        })

    labels = np.asarray(
        [item["y"] for item in metadata],
        dtype=np.int64,
    )

    # Save the sequential dataset.
    payload = {
        "sequences": [
            np.asarray(chunk, dtype=np.float32)
            for chunk in chunks
        ],
        "labels": labels,
        "metadata": metadata,
        "vector_size": int(vectorizer.vector_size),
        "chunk_size": int(chunk_size),
        "stride": int(stride),
    }

    with open(sequence_path, "wb") as f:
        pickle.dump(
            payload,
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # Save metadata in a human-readable CSV.
    labels_df = pd.DataFrame(
        metadata,
        columns=[
            "block_index",
            "row_index",
            "author",
            "source_author",
            "y",
            "is_synthetic",
            "chunk_index",
            "n_tokens",
        ],
    )

    labels_df.to_csv(
        labels_path,
        index=False,
        encoding="utf-8-sig",
    )

    return {
        "n_blocks": int(len(chunks)),
        "n_authors": int(df["author"].nunique())
        if "author" in df.columns else int(len(df)),
        "n_tokens": int(sum(len(c) for c in chunks)),
        "pos": int((labels == 1).sum()),
        "neg": int((labels == 0).sum()),
        "empty_documents": int(
            len(df) - len(set(author_indices))
        ),
    }


# ============================================================
# REPORT
# ============================================================

def build_report_row(level, dataset, target, strategy, report):
    """Build one row of the global sampling report."""

    return {
        "level": level,
        "dataset": dataset,
        "target": target,
        "strategy": strategy,

        "train_pos": report["train_text_level"]["pos"],
        "train_neg": report["train_text_level"]["neg"],

        "val_pos": report["val"]["pos"],
        "val_neg": report["val"]["neg"],

        "synthetic_added": report.get(
            "synthetic_added", 0
        ),

        "val_synthetic_rows": report[
            "val_synthetic_rows"
        ],

        "val_rows_with_source_in_train": report[
            "val_rows_with_source_in_train"
        ],

        "train_vectors_pos": report.get(
            "train_vectors", {}
        ).get("pos"),

        "train_vectors_neg": report.get(
            "train_vectors", {}
        ).get("neg"),

        "smote": json.dumps(
            report.get("smote", None),
            ensure_ascii=False,
        ),

        "train_sequence_blocks": report.get(
            "train_sequences", {}
        ).get("n_blocks"),

        "val_sequence_blocks": report.get(
            "val_sequences", {}
        ).get("n_blocks"),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --------------------------------------------------------
    # INPUT / OUTPUT
    # --------------------------------------------------------

    ap.add_argument(
        "--docs-dir",
        required=True,
        help="Directory containing built document datasets",
    )

    ap.add_argument(
        "--synthetic-dir",
        required=True,
        help="Directory containing existing synthetic CSV files",
    )

    ap.add_argument(
        "--out-dir",
        default="Datasets_ready_to_train",
        help="Output directory",
    )

    # --------------------------------------------------------
    # EXPERIMENT CONFIGURATION
    # --------------------------------------------------------

    ap.add_argument(
        "--levels",
        nargs="+",
        default=["none", "limited", "full", "llm"],
    )

    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["mbti", "big_five"],
        choices=["mbti", "big_five"],
    )

    ap.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Targets to process; defaults to all targets",
    )

    ap.add_argument(
        "--strategies",
        nargs="+",
        default=list(STRATEGIES),
        choices=list(STRATEGIES),
    )

    # --------------------------------------------------------
    # SAMPLING CONFIGURATION
    # --------------------------------------------------------

    ap.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    ap.add_argument(
        "--val-size",
        type=float,
        default=0.2,
    )

    # --------------------------------------------------------
    # SEQUENTIAL CONFIGURATION
    # --------------------------------------------------------

    ap.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Maximum number of tokens per TextCNN chunk",
    )

    ap.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Chunk stride; defaults to chunk-size (no overlap)",
    )

    # --------------------------------------------------------
    # FEATURE CONFIGURATION
    # --------------------------------------------------------

    ap.add_argument(
        "--no-features",
        action="store_true",
        help="Skip both aggregate and sequential Word2Vec features",
    )

    # --------------------------------------------------------
    # OUTPUT CONFIGURATION
    # --------------------------------------------------------

    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files",
    )

    args = ap.parse_args()

    if args.chunk_size <= 0:
        ap.error("--chunk-size must be positive")

    if args.stride is not None:
        if args.stride <= 0 or args.stride > args.chunk_size:
            ap.error(
                "--stride must be positive and <= --chunk-size"
            )

    if not 0 < args.val_size < 1:
        ap.error("--val-size must be between 0 and 1")

    docs_dir = Path(args.docs_dir)
    synthetic_dir = Path(args.synthetic_dir)
    out_dir = Path(args.out_dir)

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_rows = []

    # ========================================================
    # EXPERIMENT LOOPS
    # ========================================================

    for level in args.levels:

        for dataset in args.datasets:

            docs_path = (
                docs_dir
                / level
                / f"documents_{dataset}.jsonl.gz"
            )

            if not docs_path.exists():
                print(
                    f"[{level}/{dataset}] "
                    f"Documents not found: {docs_path}",
                    flush=True,
                )
                continue

            print(
                f"\n{'=' * 70}\n"
                f"LEVEL: {level} | DATASET: {dataset}\n"
                f"{'=' * 70}",
                flush=True,
            )

            docs = load_documents(docs_path)

            targets = args.targets or TARGETS[dataset]

            for target in targets:

                if target not in docs.columns:
                    print(
                        f"[{level}/{dataset}/{target}] "
                        "Target not found. Skipping.",
                        flush=True,
                    )
                    continue

                for strategy in args.strategies:

                    output_path = (
                        out_dir
                        / level
                        / dataset
                        / safe_name(target)
                        / strategy
                    )

                    output_path.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    filenames = [
                        "train_text.csv",
                        "val_text.csv",
                        "report.csv",
                    ]

                    if not args.no_features:
                        filenames.extend([
                            "train_features.csv",
                            "val_features.csv",
                            "train_sequences.pkl",
                            "val_sequences.pkl",
                            "train_sequence_labels.csv",
                            "val_sequence_labels.csv",
                        ])

                    if (
                        not args.overwrite
                        and all(
                            (output_path / name).exists()
                            for name in filenames
                        )
                    ):
                        print(
                            f"[{level}/{dataset}/{target}/{strategy}] "
                            "Already exported; skipping.",
                            flush=True,
                        )
                        continue

                    print(
                        f"\n[{level}/{dataset}/{target}/{strategy}] "
                        "Preparing...",
                        flush=True,
                    )

                    try:

                        synthetic_docs = None

                        # Load GPT-2 documents only when needed.
                        if STRATEGIES[strategy].gpt2:

                            kind = STRATEGIES[
                                strategy
                            ].preprocessing

                            synthetic_docs = load_synthetic_csv(
                                synthetic_dir=synthetic_dir,
                                level=level,
                                dataset=dataset,
                                target=target,
                                kind=kind,
                            )

                            print(
                                f"  Loaded {len(synthetic_docs)} "
                                f"synthetic documents "
                                f"(input={kind}).",
                                flush=True,
                            )

                        # ------------------------------------------------
                        # 1. PREPARE TRAIN / VALIDATION
                        # ------------------------------------------------

                        prepared = prepare_target(
                            docs=docs,
                            target=target,
                            strategy=strategy,
                            synthetic_docs=synthetic_docs,
                            seed=args.seed,
                            val_size=args.val_size,
                            features=not args.no_features,
                        )

                        # ------------------------------------------------
                        # 2. SAVE TEXT DATA
                        # ------------------------------------------------

                        save_text_csv(
                            prepared.train,
                            output_path / "train_text.csv",
                        )

                        save_text_csv(
                            prepared.val,
                            output_path / "val_text.csv",
                        )

                        # ------------------------------------------------
                        # 3. SAVE AGGREGATE FEATURES
                        # ------------------------------------------------

                        if not args.no_features:

                            save_feature_csv(
                                prepared.X_train,
                                prepared.y_train_vec,
                                output_path / "train_features.csv",
                            )

                            save_feature_csv(
                                prepared.X_val,
                                prepared.y_val_vec,
                                output_path / "val_features.csv",
                            )

                            # ------------------------------------------------
                            # 4. SAVE SEQUENTIAL FEATURES FOR TEXTCNN
                            # ------------------------------------------------

                            train_sequence_info = save_sequence_dataset(
                                df=prepared.train,
                                preprocess=prepared._preprocess,
                                vectorizer=prepared._vectorizer,
                                sequence_path=(
                                    output_path / "train_sequences.pkl"
                                ),
                                labels_path=(
                                    output_path / "train_sequence_labels.csv"
                                ),
                                chunk_size=args.chunk_size,
                                stride=args.stride,
                            )

                            val_sequence_info = save_sequence_dataset(
                                df=prepared.val,
                                preprocess=prepared._preprocess,
                                vectorizer=prepared._vectorizer,
                                sequence_path=(
                                    output_path / "val_sequences.pkl"
                                ),
                                labels_path=(
                                    output_path / "val_sequence_labels.csv"
                                ),
                                chunk_size=args.chunk_size,
                                stride=args.stride,
                            )

                            prepared.report["train_sequences"] = (
                                train_sequence_info
                            )

                            prepared.report["val_sequences"] = (
                                val_sequence_info
                            )

                            print(
                                "  Sequential features:",
                                flush=True,
                            )

                            print(
                                f"    Train: "
                                f"{train_sequence_info['n_blocks']} blocks "
                                f"from "
                                f"{train_sequence_info['n_authors']} rows",
                                flush=True,
                            )

                            print(
                                f"    Validation: "
                                f"{val_sequence_info['n_blocks']} blocks "
                                f"from "
                                f"{val_sequence_info['n_authors']} rows",
                                flush=True,
                            )

                        # ------------------------------------------------
                        # 5. SAVE REPORT
                        # ------------------------------------------------

                        report = prepared.report

                        report_row = build_report_row(
                            level,
                            dataset,
                            target,
                            strategy,
                            report,
                        )

                        pd.DataFrame(
                            [report_row]
                        ).to_csv(
                            output_path / "report.csv",
                            index=False,
                            encoding="utf-8-sig",
                        )

                        report_rows.append(report_row)

                        print(
                            f"[{level}/{dataset}/{target}/{strategy}] "
                            f"Train: {report['train_text_level']} | "
                            f"Validation: {report['val']} | "
                            f"Leakage: "
                            f"{report['val_rows_with_source_in_train']}",
                            flush=True,
                        )

                        print(
                            f"  Saved in: {output_path}",
                            flush=True,
                        )

                    except RuntimeError as e:

                        print(
                            f"[{level}/{dataset}/{target}/{strategy}] "
                            f"ERROR: {e}",
                            flush=True,
                        )

                    except Exception as e:

                        print(
                            f"[{level}/{dataset}/{target}/{strategy}] "
                            f"UNEXPECTED ERROR: {e}",
                            flush=True,
                        )

                        raise

    # ========================================================
    # GLOBAL REPORT
    # ========================================================

    if report_rows:

        report = pd.DataFrame(report_rows)

        report_path = out_dir / "sampling_report.csv"

        report.to_csv(
            report_path,
            index=False,
            encoding="utf-8-sig",
        )

        print("\n" + "=" * 70)
        print("SAMPLING COMPLETED")
        print("=" * 70)

        print(report.to_string(index=False))

        print(
            f"\nGlobal report saved to: {report_path}"
        )

    else:

        print("\nNo datasets were processed.")


if __name__ == "__main__":
    main()
