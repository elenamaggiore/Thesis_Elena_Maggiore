# Libraries
from __future__ import annotations
import argparse
import csv
import itertools
import json
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from ..src.models.cnn import Config, train_cnn
from ..src.data.seq_data import (
    DATASET_TARGETS,
    MASKINGS,
    STRATEGIES,
    STRATEGY_PREPROCESSING,
    TokenCache
)

# Configs
GRID = {
    "kernel_sizes": ["2,3,4", "3,4,5"],
    "n_filters": [64, 128],
    "lr": [3e-4, 1e-3],
}
PILOT = {"masking": "full", "strategy": "no_oversampling",
         "targets": {"mbti": ["introverted", "intuitive"], "big_five": ["openness", "extraversion"]}}

SUMMARY_FIELDS = ["masking", "dataset", "target", "strategy", "seed", "best_epoch", "n_train_authors",
                  "n_val_authors", "seconds", "val_pos_rate", "val_majority_acc", "val_accuracy",
                  "val_balanced_accuracy", "val_macro_f1", "val_f1_pos", "val_mcc", "val_auc"]

# Utils
def paths(data_root, masking, dataset, target, strategy):
    d = Path(data_root) / masking / dataset / target / strategy
    return d / "train_text.csv", d / "val_text.csv"

def append_row(path, fields, row):
    new = not Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)

# Train a single model
def run_one(args, cfg, masking, dataset, target, strategy, out_dir,
            save_weights=True):

    tr, va = paths(args.data_root, masking, dataset, target, strategy)

    if not tr.exists() or not va.exists():
        return None, "Missing CSV"
    if (Path(out_dir) / "metrics.json").exists() and not args.overwrite:
        return json.loads(
            (Path(out_dir) / "metrics.json").read_text()
        ), "Model already trained"

    w2v_dir = Path(out_dir) / "w2v"
    w2v_dir.mkdir(parents=True, exist_ok=True)

    cache_path = w2v_dir / "tokens_cache.pkl"
    cache_path.unlink(missing_ok=True)
    cache = TokenCache(cache_path)

    res = train_cnn(
        tr, va, target, out_dir, cfg, strategy,
        w2v_dir, cache,
        save_weights=save_weights
    )

    cache.save()
    return res


# Fine tuning on a parameter grid, best average AUC is best config
def tune(args, base):
    out = Path(f"{args.out_prefix}_tune")
    out.mkdir(parents=True, exist_ok=True)
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rows = []
    for ci, params in enumerate(combos):
        cfg = replace(base, **params, seed=args.seeds[0], max_authors=args.max_authors)
        aucs = []
        for ds, targets in PILOT["targets"].items():
            for t in targets:
                od = out / f"cfg{ci}" / ds / t
                try:
                    res, _ = run_one(
                        args, cfg, PILOT["masking"], ds, t,
                        PILOT["strategy"], od,
                        save_weights=False
                    )
                    if res is not None:
                        aucs.append(res["val"]["auc"])
                except Exception:
                    traceback.print_exc()
        mean_auc = float(np.nanmean(aucs)) if aucs else float("nan")
        rows.append({"cfg": ci, **params, "mean_val_auc": mean_auc, "n_runs": len(aucs)})
        print(f"Config {ci} {params} -> avg AUC {mean_auc:.4f} ({len(aucs)} run)", flush=True)
    valid = [r for r in rows if not np.isnan(r["mean_val_auc"])]
    if not valid:
        raise RuntimeError("No valid runs")
    with open(out / "tune_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best = max(valid, key=lambda r: r["mean_val_auc"])
    chosen = {k: best[k] for k in GRID}
    (out / "best_config.json").write_text(json.dumps(chosen, indent=2))
    print(f"Chosen parameters: {chosen}", flush=True)
    return replace(base, **chosen)


# Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--w2v_root", required=True)
    ap.add_argument("--out_prefix", default="Models_cnn_v2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    ap.add_argument("--maskings", nargs="+", default=MASKINGS)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    ap.add_argument("--config")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--max_authors", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    base = Config()
    if args.config:
        base = replace(base, **json.loads(Path(args.config).read_text()))
    if args.epochs:
        base = replace(base, epochs=args.epochs)
    if args.tune:
        base = tune(args, base)
    (Path(f"{args.out_prefix}_config_used.json")).write_text(json.dumps(asdict(base), indent=2))

    summary = Path(f"{args.out_prefix}_training_summary.csv")
    failed = Path(f"{args.out_prefix}_failed.csv")
    t_all = time.time()
    n_done = n_skip = n_fail = 0

    # For cycle on masking strategies -> targets -> oversampling strategies
    for masking in args.maskings:
        for dataset, targets in DATASET_TARGETS.items():
            for kind in ("full", "minimal"):
                strategies = [s for s in args.strategies if STRATEGY_PREPROCESSING[s] == kind]
                if not strategies:
                    continue
                for strategy in strategies:
                    for target in targets:
                        for seed in args.seeds:
                            cfg = replace(base, seed=seed, max_authors=args.max_authors)
                            od = Path(f"{args.out_prefix}_s{seed}") / masking / dataset / target / strategy
                            name = f"{masking}|{dataset}|{target}|{strategy}|s{seed}"
                            try:
                                print(f"\n[{name}]", flush=True)
                                res, status = run_one(
                                    args, cfg, masking, dataset, target,
                                    strategy, od
                                )
                                if res is None or status != "ok":
                                    n_skip += 1
                                    print(f"   {status}")
                                    continue
                                v = res["val"]
                                append_row(summary, SUMMARY_FIELDS, {
                                    "masking": masking, "dataset": dataset, "target": target,
                                    "strategy": strategy, "seed": seed, "best_epoch": res["best_epoch"],
                                    "n_train_authors": res["n_train_authors"],
                                    "n_val_authors": res["n_val_authors"], "seconds": res["seconds"],
                                    **{f"val_{k}": v[k] for k in ("pos_rate", "majority_acc", "accuracy",
                                       "balanced_accuracy", "macro_f1", "f1_pos", "mcc", "auc")}})
                                n_done += 1
                            except Exception as exc:
                                n_fail += 1
                                traceback.print_exc()
                                append_row(failed, ["run", "error"], {"run": name, "error": repr(exc)})
    print(f"\Completed = {n_done} skipped = {n_skip} failed = {n_fail} "
          f"Complete in {(time.time() - t_all) / 3600:.1f} hours")


if __name__ == "__main__":
    main()
