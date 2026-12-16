"""
Train and evaluate RoBERTa models for all masking/dataset/target/strategy
combinations.

Examples
--------
# Preview the combinations whose train_text.csv exists
python run_training.py --data_root Datasets_ready_to_train --out_root Models_s11 \
    --test_root Datasets_test --dry-run

# Train, generate individual test probabilities, but do not run aggregate evaluation
python run_training.py --data_root Datasets_ready_to_train --out_root Models_s11 \
    --test_root Datasets_test --save_weights

# Same, then run aggregate evaluation at the end
python run_training.py --data_root Datasets_ready_to_train --out_root Models_s11 \
    --test_root Datasets_test --save_weights --evaluate

# Train another seed and evaluate an ensemble across multiple seed folders
python run_training.py --data_root Datasets_ready_to_train --out_root Models_s12 \
    --test_root Datasets_test --seed 12 --save_weights --evaluate \
    --eval_roots Models_s11 Models_s12

# Restrict the run
python run_training.py --data_root Datasets_ready_to_train --out_root Models_s11 \
    --test_root Datasets_test --maskings none --datasets big_five \
    --targets openness --strategies no_oversampling --save_weights --evaluate

Notes
-----
- `best.pt` is always saved by this script, regardless of `--save_weights`, because
  it is needed to regenerate test probabilities without retraining.
- A completed model with metrics.json and best.pt but no test_probs.csv is evaluated
  on the test set only; its weights are not retrained.
- A completed model with metrics.json but without best.pt is retrained.
- Aggregate evaluation runs only when `--evaluate` is supplied.
"""

from __future__ import annotations

import argparse
import gc
import json
import traceback
import warnings
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.chunks import read_split
from src.models.roberta import (
    Config,
    METRICS,
    predict_frame,
    train_run,
    val_metrics,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

MASKINGS = ["none", "limited", "full", "llm"]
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
STRATEGIES = [
    "paper_leaky",
    "noleak_full",
    "noleak_minimal",
    "no_oversampling",
    "undersampling",
]
COLS = METRICS + ["exact_match"]


def find_test_file(test_root: Path, masking: str | None = None) -> Path | None:
    """Return the shared final test file, if present."""
    path = test_root / "test_text.csv"
    return path if path.exists() else None


def load_test_data(test_file: Path, target: str):
    """Read one target from the final test file."""
    texts, labels, ids, _ = read_split(
        test_file, target, allow_generic_label=False
    )
    return texts, labels, ids


def write_test_probs_from_weights(
    best_path: Path,
    test_data,
    out_dir: Path,
    target: str,
) -> None:
    """Regenerate test probabilities from best.pt without running training."""
    texts, labels, ids = test_data
    frame = pd.DataFrame({"text": texts})
    probs = predict_frame(best_path, frame, text_col="text")
    result = pd.DataFrame(
        {
            "id": [str(x) for x in ids],
            "prob": probs,
            "label": labels if labels is not None else np.nan,
        }
    )
    result.to_csv(out_dir / "test_probs.csv", index=False)
    print(f"   regenerated test_probs.csv from {best_path.name} ({target})")


def load_dataset(roots, masking: str, dataset: str, strategy: str):
    """
    Load and ensemble per-target probabilities across seed/model roots.

    Labels for an author must agree across seeds. Authors are aligned by id,
    and the returned dataframe contains only ids available for every target.
    """
    merged = None
    seed_counts = []

    for target in TARGETS[dataset]:
        paths = [
            Path(root) / masking / dataset / target / strategy / "test_probs.csv"
            for root in roots
        ]
        frames = [pd.read_csv(p, dtype={"id": str}) for p in paths if p.exists()]

        if not frames:
            return None, 0

        for frame in frames:
            required = {"id", "prob", "label"}
            if not required.issubset(frame.columns):
                raise ValueError(
                    f"{target}: {frame} must contain columns {sorted(required)}"
                )
            if frame["id"].duplicated().any():
                raise ValueError(
                    f"Duplicate author IDs in {target}/test_probs.csv"
                )

        # Validate labels for every author shared by multiple seed predictions.
        label_frames = [
            frame.set_index("id")["label"].rename(f"seed_{i}")
            for i, frame in enumerate(frames)
        ]
        labels_by_seed = pd.concat(label_frames, axis=1, join="inner")
        if labels_by_seed.shape[1] > 1:
            inconsistent = labels_by_seed.nunique(axis=1, dropna=False) > 1
            if inconsistent.any():
                examples = labels_by_seed.index[inconsistent][:5].tolist()
                raise ValueError(
                    f"Inconsistent labels across seeds for {dataset}/{target}; "
                    f"example IDs: {examples}"
                )

        # Average probabilities by author. `first` is safe after label validation.
        all_frames = pd.concat(frames, ignore_index=True)
        grouped = all_frames.groupby("id", sort=False).agg(
            p=("prob", "mean"),
            y=("label", "first"),
        )
        grouped.columns = [f"p_{target}", f"y_{target}"]
        merged = grouped if merged is None else merged.join(grouped, how="inner")
        seed_counts.append(len(frames))

    return merged, min(seed_counts) if seed_counts else 0


def arrays(data: pd.DataFrame, dataset: str):
    labels = np.stack(
        [data[f"y_{target}"].to_numpy().astype(int) for target in TARGETS[dataset]],
        axis=1,
    )
    probs = np.stack(
        [data[f"p_{target}"].to_numpy(dtype=float) for target in TARGETS[dataset]],
        axis=1,
    )
    return labels, probs


def combined(labels: np.ndarray, probs: np.ndarray):
    """Average target-level metrics and calculate all-target exact match."""
    target_metrics = np.array(
        [
            [val_metrics(labels[:, j], probs[:, j])[metric] for metric in METRICS]
            for j in range(labels.shape[1])
        ],
        dtype=float,
    )
    exact_match = float(
        ((probs >= 0.5).astype(int) == labels).all(axis=1).mean()
    )
    return np.append(np.nanmean(target_metrics, axis=0), exact_match), target_metrics


def evaluate_models(
    roots,
    output_dir: Path,
    n_boot: int = 2000,
    seed: int = 0,
) -> None:
    """Run combined MBTI/Big Five evaluation and linked author-level bootstrap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    per_target_rows = []
    summary_rows = []
    skipped = []

    for masking in MASKINGS:
        for strategy in STRATEGIES:
            mbti, mbti_seeds = load_dataset(roots, masking, "mbti", strategy)
            big_five, big_five_seeds = load_dataset(
                roots, masking, "big_five", strategy
            )

            if mbti is None or big_five is None:
                skipped.append((masking, strategy, "missing target probabilities"))
                continue

            # Paired analysis: keep only authors present in both datasets.
            common_ids = mbti.index.intersection(big_five.index)
            mbti = mbti.loc[common_ids]
            big_five = big_five.loc[common_ids]
            n_authors = len(common_ids)

            if n_authors == 0:
                skipped.append((masking, strategy, "no common author IDs"))
                continue

            y_mbti, p_mbti = arrays(mbti, "mbti")
            y_big_five, p_big_five = arrays(big_five, "big_five")

            point_mbti, _ = combined(y_mbti, p_mbti)
            point_big_five, _ = combined(y_big_five, p_big_five)

            for dataset_name, labels, probs, n_seeds in (
                ("mbti", y_mbti, p_mbti, mbti_seeds),
                ("big_five", y_big_five, p_big_five, big_five_seeds),
            ):
                for j, target in enumerate(TARGETS[dataset_name]):
                    per_target_rows.append(
                        {
                            "masking": masking,
                            "strategy": strategy,
                            "dataset": dataset_name,
                            "target": target,
                            "n_seeds": n_seeds,
                            **val_metrics(labels[:, j], probs[:, j]),
                        }
                    )

            # Linked bootstrap: identical author indices for MBTI and Big Five.
            boot_mbti = []
            boot_big_five = []
            for _ in range(n_boot):
                indices = rng.integers(0, n_authors, size=n_authors)
                boot_mbti.append(combined(y_mbti[indices], p_mbti[indices])[0])
                boot_big_five.append(
                    combined(y_big_five[indices], p_big_five[indices])[0]
                )

            boot_mbti = np.asarray(boot_mbti)
            boot_big_five = np.asarray(boot_big_five)

            blocks = {
                "mbti": (point_mbti, boot_mbti),
                "big_five": (point_big_five, boot_big_five),
                "mbti_minus_big_five": (
                    point_mbti - point_big_five,
                    boot_mbti - boot_big_five,
                ),
            }

            for block_name, (point, bootstrap_values) in blocks.items():
                low, high = np.nanpercentile(
                    bootstrap_values, [2.5, 97.5], axis=0
                )
                for metric_index, metric_name in enumerate(COLS):
                    summary_rows.append(
                        {
                            "masking": masking,
                            "strategy": strategy,
                            "dataset": block_name,
                            "metric": metric_name,
                            "value": point[metric_index],
                            "ci95_low": low[metric_index],
                            "ci95_high": high[metric_index],
                            "n_authors": n_authors,
                            "n_seeds": min(mbti_seeds, big_five_seeds),
                            "n_boot": n_boot,
                        }
                    )

    if not summary_rows:
        print(
            "No aggregate results produced. Check that test_probs.csv exists "
            "for all nine targets and selected configurations."
        )
        if skipped:
            print("Skipped combinations:")
            for item in skipped:
                print("  ", "/".join(item))
        return

    pd.DataFrame(per_target_rows).to_csv(
        output_dir / "test_per_target.csv", index=False
    )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "test_combined_with_ci.csv", index=False)

    macro_f1 = summary[summary["metric"] == "macro_f1"].pivot_table(
        index=["masking", "strategy"],
        columns="dataset",
        values="value",
    )
    print("\nMacro-F1 averaged across targets:")
    print(macro_f1.round(3).to_string())
    print(f"\nSaved aggregate evaluation in: {output_dir}")

    if skipped:
        print("\nSkipped combinations:")
        for item in skipped:
            print("  ", "/".join(item))


def main():
    parser = argparse.ArgumentParser(
        description="Train RoBERTa models and optionally run final aggregate evaluation."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--test_root", default=None, help="Final test set root")
    parser.add_argument("--maskings", nargs="*", default=MASKINGS)
    parser.add_argument("--datasets", nargs="*", default=list(TARGETS))
    parser.add_argument("--targets", nargs="*", default=None)
    parser.add_argument("--strategies", nargs="*", default=STRATEGIES)
    parser.add_argument(
        "--save_weights",
        action="store_true",
        help="Compatibility flag; best.pt is always saved by this script.",
    )
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run combined MBTI/Big Five evaluation after training/testing.",
    )
    parser.add_argument(
        "--eval_roots",
        nargs="*",
        default=None,
        help="Roots to ensemble during evaluation (e.g. Models_s11 Models_s12). "
        "Defaults to --out_root.",
    )
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--eval_seed", type=int, default=0)

    # Expose Config fields as command-line options.
    for field in fields(Config):
        # With `from __future__ import annotations`, dataclass field types may
        # be stored as strings (e.g. "int") rather than Python type objects.
        type_name = field.type if isinstance(field.type, str) else field.type.__name__
        if type_name in ("int", "float", "str"):
            parser.add_argument(
                f"--{field.name}",
                type={"int": int, "float": float, "str": str}[type_name],
                default=None,
            )
        else:
            parser.add_argument(
                f"--{field.name}",
                type=lambda value: value.lower() in ("1", "true", "yes"),
                default=None,
            )

    args = parser.parse_args()

    cfg = Config()
    for field in fields(Config):
        value = getattr(args, field.name, None)
        if value is not None:
            setattr(cfg, field.name, value)

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    test_root = Path(args.test_root) if args.test_root else None

    invalid_datasets = sorted(set(args.datasets) - set(TARGETS))
    if invalid_datasets:
        parser.error(f"Unknown datasets: {invalid_datasets}")
    if args.n_boot < 1:
        parser.error("--n_boot must be >= 1")
    if args.evaluate and test_root is None:
        parser.error("--evaluate requires --test_root")

    jobs = []
    missing_data = []
    for masking in args.maskings:
        for dataset in args.datasets:
            for target in TARGETS[dataset]:
                if args.targets and target not in args.targets:
                    continue
                for strategy in args.strategies:
                    directory = data_root / masking / dataset / target / strategy
                    if (directory / "train_text.csv").exists():
                        jobs.append((masking, dataset, target, strategy))
                    else:
                        missing_data.append((masking, dataset, target, strategy))

    print(f"Training jobs available: {len(jobs)} | missing training data: {len(missing_data)}")
    for item in missing_data[:20]:
        print("  missing:", "/".join(item))
    if len(missing_data) > 20:
        print(f"  ... and {len(missing_data) - 20} more")

    if args.dry_run:
        return

    print(
        f"Device: {'cuda' if torch.cuda.is_available() else 'CPU (slow)'}\n"
        f"Config: {cfg}"
    )
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "training_summary.csv"

    # Cache parsed test data by target: the final test file is shared by maskings.
    test_file_cache = {}
    test_data_cache = {}

    for index, (masking, dataset, target, strategy) in enumerate(jobs, start=1):
        output_dir = out_root / masking / dataset / target / strategy
        output_dir.mkdir(parents=True, exist_ok=True)
        tag = f"[{index}/{len(jobs)}] {masking}/{dataset}/{target}/{strategy}"

        metrics_path = output_dir / "metrics.json"
        best_path = output_dir / "best.pt"
        test_probs_path = output_dir / "test_probs.csv"

        test_data = None
        test_file = None
        if test_root is not None:
            if masking not in test_file_cache:
                test_file_cache[masking] = find_test_file(test_root, masking)
            test_file = test_file_cache[masking]

            if test_file is None:
                print(f"{tag}: [warn] no test_text.csv found in {test_root}")
            else:
                cache_key = (str(test_file), target)
                if cache_key not in test_data_cache:
                    try:
                        test_data_cache[cache_key] = load_test_data(test_file, target)
                    except (KeyError, ValueError) as error:
                        print(f"{tag}: [warn] cannot load test data: {error}")
                        test_data_cache[cache_key] = None
                test_data = test_data_cache[cache_key]

        # A complete run can be skipped, unless test probabilities are required.
        if metrics_path.exists():
            if not best_path.exists():
                print(
                    f"\n{tag}: metrics.json exists but best.pt is missing; "
                    "retraining as requested."
                )
            elif test_data is not None and not test_probs_path.exists():
                print(
                    f"\n{tag}: model already trained; generating test probabilities "
                    "from best.pt (no retraining)."
                )
                try:
                    write_test_probs_from_weights(
                        best_path, test_data, output_dir, target
                    )
                except Exception:
                    print(f"Error during test-only inference on {tag}:\n{traceback.format_exc()}")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                continue
            elif test_data is None or test_probs_path.exists():
                print(f"{tag}: skipped (already present)")
                continue

        print(f"\n{tag}: training")
        try:
            result = train_run(
                data_root / masking / dataset / target / strategy / "train_text.csv",
                data_root / masking / dataset / target / strategy / "val_text.csv",
                target,
                output_dir,
                cfg,
                test_data=test_data,
                # Always save weights so missing test predictions can be regenerated.
                save_weights=True,
                resume=not args.no_resume,
            )

            row = {
                "masking": masking,
                "dataset": dataset,
                "target": target,
                "strategy": strategy,
                "seed": cfg.seed,
                "best_epoch": result["best_epoch"],
                "n_train_authors": result["n_train_authors"],
                "pos_weight": result["pos_weight"],
                "seconds": result["seconds"],
                **{f"val_{key}": value for key, value in result["val"].items()},
            }
            if result.get("test"):
                row.update(
                    {f"test_{key}": value for key, value in result["test"].items()}
                )
            pd.DataFrame([row]).to_csv(
                summary_path,
                mode="a",
                header=not summary_path.exists(),
                index=False,
            )

        except Exception:
            print(f"Error on {tag}:\n{traceback.format_exc()}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            continue

    print(f"\nTraining/testing stage completed. Summary: {summary_path}")

    if args.evaluate:
        roots = [Path(root) for root in (args.eval_roots or [str(out_root)])]
        print("\nStarting final aggregate evaluation...")
        print("Evaluation roots:", ", ".join(str(root) for root in roots))
        evaluate_models(
            roots=roots,
            output_dir=out_root / "final_evaluation",
            n_boot=args.n_boot,
            seed=args.eval_seed,
        )


if __name__ == "__main__":
    main()
