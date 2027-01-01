# Libraries
from __future__ import annotations
import argparse
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd

# Config options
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

# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        required=True,
    )

    parser.add_argument(
        "--out",
        default="TFIDF",
    )

    parser.add_argument(
        "--train_template",
        default="{data_root}/{masking}/{dataset}/{target}/{strategy}/train_text.csv",
    )

    parser.add_argument(
        "--val_template",
        default="{data_root}/{masking}/{dataset}/{target}/{strategy}/val_text.csv",
    )

    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--max_iter",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=11,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.out).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    total = sum(
        len(TARGETS[dataset])
        for dataset in TARGETS
    ) * len(MASKINGS) * len(STRATEGIES)

# Start of the for cycles (masking, targets, strategies)
    completed=[]
    skipped=[]
    failed=[]
    start_all=time.time()
    current=0

    print("TF-IDF + LOGISTIC REGRESSION")
    print(f"Data root: {data_root}")
    print(f"Output:    {output_root}")
    print(f"Total models: {total}")

    for masking in MASKINGS:
        for dataset, targets in TARGETS.items():
            for target in targets:
                for strategy in STRATEGIES:

                    current += 1
                    values = {
                        "data_root": str(data_root),
                        "masking": masking,
                        "dataset": dataset,
                        "target": target,
                        "strategy": strategy,
                    }

                    train_csv = Path(
                        args.train_template.format(**values)
                    )

                    val_csv = Path(
                        args.val_template.format(**values)
                    )

                    out_dir = (
                        output_root
                        / masking
                        / dataset
                        / target
                        / strategy
                    )

                    val_output = out_dir / "val_probs.csv"

                    name = (
                        f"{masking} | {dataset} | "
                        f"{target} | {strategy}"
                    )

                    print("\n" + "-" * 75)
                    print(f"[{current}/{total}] {name}")

                    missing = []

                    if not train_csv.exists():
                        missing.append(str(train_csv))

                    if not val_csv.exists():
                        missing.append(str(val_csv))

                    if missing:

                        print("Missing files, skipped")

                        for path in missing:
                            print(f"  - {path}")

                        skipped.append({
                            "masking": masking,
                            "dataset": dataset,
                            "target": target,
                            "strategy": strategy,
                            "reason": "Missing input CSV",
                            "missing_files": "; ".join(missing),
                        })

                        continue


                    if val_output.exists() and not args.overwrite:
                        print("Already completed, skipped")
                        skipped.append({
                            "masking": masking,
                            "dataset": dataset,
                            "target": target,
                            "strategy": strategy,
                            "reason": "Already completed",
                            "missing_files": "",
                        })

                        continue


                    command = [
                        sys.executable,
                        "train_tfidf.py",
                        "--train_csv", str(train_csv),
                        "--val_csv", str(val_csv),
                        "--target", target,
                        "--out", str(out_dir),
                        "--C", str(args.C),
                        "--max_iter", str(args.max_iter),
                        "--seed", str(args.seed),
                    ]

                    print("Running...")

                    try:

                        subprocess.run(
                            command,
                            check=True,
                        )

                        if not val_output.exists():
                            raise RuntimeError(
                                "val_probs.csv not found"
                            )

                        completed.append({
                            "masking": masking,
                            "dataset": dataset,
                            "target": target,
                            "strategy": strategy,
                            "output": str(out_dir),
                        })

                        print("COMPLETED.")

                    except subprocess.CalledProcessError as exc:

                        print(f"FAILED: exit code {exc.returncode}")

                        failed.append({
                            "masking": masking,
                            "dataset": dataset,
                            "target": target,
                            "strategy": strategy,
                            "error": str(exc),
                        })

                    except Exception as exc:
                        print(f"FAILED: {exc}")

                        failed.append({
                            "masking": masking,
                            "dataset": dataset,
                            "target": target,
                            "strategy": strategy,
                            "error": str(exc),
                        })

# Output
    pd.DataFrame(completed).to_csv(
        output_root / "completed.csv",
        index=False,
    )
    pd.DataFrame(skipped).to_csv(
        output_root / "skipped.csv",
        index=False,
    )
    pd.DataFrame(failed).to_csv(
        output_root / "failed.csv",
        index=False,
    )

    elapsed = time.time() - start_all


    print(f"Models run: {total}")
    print(f"Completed:           {len(completed)}")
    print(f"Skipped:              {len(skipped)}")
    print(f"Failed:              {len(failed)}")
    print(f"Time elapsed:         {elapsed / 60:.1f} mins")

    print(f"Results saved in {output_root}")


if __name__ == "__main__":
    main()
