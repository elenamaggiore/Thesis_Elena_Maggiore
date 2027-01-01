"""
Addestra il modello ibrido per 9 target x 2 masking (none, full) = 18 modelli.

    python run_hybrid_all.py --data_root Datasets_ready_to_train --out_root Models_hybrid_s11

Rilanciando lo stesso comando, i modelli completati vengono saltati e quello
interrotto riparte dall'ultima epoca completata.
"""
from __future__ import annotations

import argparse
import gc
import json
import traceback
from pathlib import Path

import pandas as pd
import torch

from hybrid import HybridConfig, config_signature, train_hybrid

STRATEGY = "no_oversampling"
TARGETS = {
    "big_five": ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"],
    "mbti": ["introverted", "intuitive", "thinking", "perceiving"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--maskings", nargs="+", default=["none", "full"], choices=["none", "limited", "full", "llm"])
    ap.add_argument("--datasets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--targets", nargs="+", default=None, help="Limita ad alcuni target.")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--encoder", default="roberta-base")
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--micro_batch", type=int, default=1)
    ap.add_argument("--grad_checkpointing", action="store_true")
    ap.add_argument("--no_lex", action="store_true", help="Ablation: solo RoBERTa + CNN.")
    ap.add_argument("--drop_placeholders", action="store_true")
    ap.add_argument("--no_save_weights", action="store_true")
    ap.add_argument("--max_authors", type=int, default=0, help="Solo per prove veloci.")
    args = ap.parse_args()

    cfg = HybridConfig(encoder=args.encoder, seed=args.seed, epochs=args.epochs, lr_head=args.lr_head,
                       micro_batch=args.micro_batch, grad_checkpointing=args.grad_checkpointing,
                       use_lex=not args.no_lex, drop_placeholders=args.drop_placeholders,
                       max_authors=args.max_authors)
    data_root, out_root = Path(args.data_root), Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    jobs = [(m, d, t) for d in args.datasets for m in args.maskings for t in TARGETS[d]
            if args.targets is None or t in args.targets]
    print(f"Modelli previsti: {len(jobs)} | output: {out_root}")

    rows, failed = [], []
    for i, (masking, dataset, target) in enumerate(jobs, 1):
        print(f"\n[{i}/{len(jobs)}] {masking} | {dataset} | {target}", flush=True)
        src = data_root / masking / dataset / target / STRATEGY
        out_dir = out_root / masking / dataset / target / STRATEGY
        done = out_dir / "metrics.json"
        key = {"masking": masking, "dataset": dataset, "target": target}
        try:
            if done.exists():
                result = json.loads(done.read_text())
                if result["config"] != config_signature(cfg):
                    raise ValueError("Gia' addestrato con parametri diversi: usa un altro --out_root")
                print("   gia' completato, salto")
            else:
                result = train_hybrid(src / "train.csv", src / "val.csv", target, out_dir, cfg,
                                      save_weights=not args.no_save_weights)
            tuned, lex = result["val_tuned"], result["val_tfidf"] or {}
            rows.append({**key, "seed": args.seed, "best_epoch": result["best_epoch"],
                         **{f"val_{k}": v for k, v in result["val"].items()},
                         **{f"tuned_{k}": tuned[k] for k in ("threshold", "balanced_accuracy", "macro_f1", "mcc")},
                         "tfidf_auc": lex.get("auc")})
            print(f"   OK val_auc={result['val']['auc']:.3f}")
        except Exception as exc:
            traceback.print_exc()
            failed.append({**key, "error": str(exc)})
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out_root / "training_summary.csv", index=False)
        pd.DataFrame(failed, columns=["masking", "dataset", "target", "error"]).to_csv(
            out_root / "failed.csv", index=False)

    print(f"\nCompletati: {len(rows)} | falliti: {len(failed)}")
    if failed:
        print(f"Controlla {out_root / 'failed.csv'} e rilancia.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
