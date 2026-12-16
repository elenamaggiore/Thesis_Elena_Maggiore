"""
run_training_cnn.py

Lancia la CNN v2 su tutte le combinazioni masking x dataset x target x strategia
(x seed). Pensato per girare SENZA supervisione:
  - non si ferma agli errori (li scrive in failed.csv e va avanti);
  - salta le run gia' complete (metrics.json presente): rilanciabile dopo un'interruzione;
  - scrive training_summary.csv riga per riga;
  - con --tune sceglie prima gli iperparametri su un setting pilota e poi li congela.

Prerequisito:  python train_w2v_global.py --data_root ... --out W2V_global

Esempio completo (tuning + 3 seed):
python run_training_cnn.py --data_root Datasets_ready_to_train --w2v_root W2V_global \
    --out_prefix Models_cnn_v2 --seeds 11 12 13 --tune

Prova rapida (pochi minuti):
python run_training_cnn.py ... --seeds 11 --max_authors 200 --maskings full --strategies no_oversampling
"""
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

from cnn import Config, train_cnn
from seq_data import (DATASET_TARGETS, MASKINGS, STRATEGIES, STRATEGY_PREPROCESSING,
                      TokenCache, W2VSpace)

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


def paths(data_root, masking, dataset, target, strategy):
    d = Path(data_root) / masking / dataset / target / strategy
    return d / "train.csv", d / "val.csv"


def load_group(w2v_root, masking, dataset, kind):
    d = Path(w2v_root) / masking / dataset / kind
    if not (d / "w2v.kv").exists():
        return None, None
    return W2VSpace(d), TokenCache(d / "tokens_cache.pkl")


def append_row(path, fields, row):
    new = not Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def run_one(args, cfg, masking, dataset, target, strategy, out_dir, space, cache, save_weights=True):
    tr, va = paths(args.data_root, masking, dataset, target, strategy)
    if not tr.exists() or not va.exists():
        return None, "CSV mancanti"
    if (Path(out_dir) / "metrics.json").exists() and not args.overwrite:
        return json.loads((Path(out_dir) / "metrics.json").read_text()), "gia' completato"
    res = train_cnn(tr, va, target, out_dir, cfg, strategy, space, cache, save_weights=save_weights)
    return res, "ok"


def tune(args, base):
    """Griglia su un setting pilota (stesso seed). Sceglie la config con AUC medio piu' alto."""
    out = Path(f"{args.out_prefix}_tune")
    out.mkdir(parents=True, exist_ok=True)
    kind = STRATEGY_PREPROCESSING[PILOT["strategy"]]
    groups = {ds: load_group(args.w2v_root, PILOT["masking"], ds, kind) for ds in DATASET_TARGETS}
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rows = []
    for ci, params in enumerate(combos):
        cfg = replace(base, **params, seed=args.seeds[0], max_authors=args.max_authors)
        aucs = []
        for ds, targets in PILOT["targets"].items():
            space, cache = groups[ds]
            if space is None:
                continue
            for t in targets:
                od = out / f"cfg{ci}" / ds / t
                try:
                    res, _ = run_one(args, cfg, PILOT["masking"], ds, t, PILOT["strategy"], od,
                                     space, cache, save_weights=False)
                    if res is not None:
                        aucs.append(res["val"]["auc"])
                except Exception:
                    traceback.print_exc()
        mean_auc = float(np.nanmean(aucs)) if aucs else float("nan")
        rows.append({"cfg": ci, **params, "mean_val_auc": mean_auc, "n_runs": len(aucs)})
        print(f"[tune] cfg{ci} {params} -> AUC medio {mean_auc:.4f} ({len(aucs)} run)", flush=True)
    for g in groups.values():
        if g[1] is not None:
            g[1].save()
    valid = [r for r in rows if not np.isnan(r["mean_val_auc"])]
    if not valid:
        raise RuntimeError("Tuning fallito: nessuna run valida")
    with open(out / "tune_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best = max(valid, key=lambda r: r["mean_val_auc"])
    chosen = {k: best[k] for k in GRID}
    (out / "best_config.json").write_text(json.dumps(chosen, indent=2))
    print(f"[tune] scelta: {chosen}", flush=True)
    return replace(base, **chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--w2v_root", required=True)
    ap.add_argument("--out_prefix", default="Models_cnn_v2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    ap.add_argument("--maskings", nargs="+", default=MASKINGS)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    ap.add_argument("--config", help="JSON con override di Config (es. best_config.json)")
    ap.add_argument("--tune", action="store_true", help="prima sceglie gli iperparametri sul pilota")
    ap.add_argument("--max_authors", type=int, default=0, help="prove rapide")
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

    for masking in args.maskings:
        for dataset, targets in DATASET_TARGETS.items():
            for kind in ("full", "minimal"):
                strategies = [s for s in args.strategies if STRATEGY_PREPROCESSING[s] == kind]
                if not strategies:
                    continue
                space, cache = load_group(args.w2v_root, masking, dataset, kind)
                if space is None:
                    print(f"[skip] W2V mancante: {masking}/{dataset}/{kind}")
                    continue
                for strategy in strategies:
                    for target in targets:
                        for seed in args.seeds:
                            cfg = replace(base, seed=seed, max_authors=args.max_authors)
                            od = Path(f"{args.out_prefix}_s{seed}") / masking / dataset / target / strategy
                            name = f"{masking}|{dataset}|{target}|{strategy}|s{seed}"
                            try:
                                print(f"\n[{name}]", flush=True)
                                res, status = run_one(args, cfg, masking, dataset, target, strategy,
                                                      od, space, cache)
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
                    cache.save()           # la tokenizzazione resta su disco per i rilanci
                cache.save()
                del space, cache
    print(f"\nFINITO: completate={n_done} saltate={n_skip} fallite={n_fail} "
          f"tempo={(time.time() - t_all) / 3600:.1f} h")


if __name__ == "__main__":
    main()
