"""
run_roberta_all.py

Addestra RoBERTa (un modello per target) per:
    4 masking (none, limited, full, llm)
    x 9 target (4 MBTI + 5 Big Five)
    x strategia no_oversampling
= 36 modelli.

Parametri = quelli del pilota riuscito (thinking / none), con epochs=5.

- Salta i modelli gia' completati (esiste metrics.json, scritto per ultimo).
- Se un'esecuzione viene interrotta (Ctrl+C, crash, spegnimento) basta rilanciare
  lo stesso comando: i modelli completati si saltano e quello interrotto riparte
  dall'ultima epoca (last.pt).
- Se un modello fallisce (es. out of memory) lo registra e passa al successivo.
- L'output ha la struttura che legge evaluate.py:
    <out_root>/<masking>/<dataset>/<target>/no_oversampling/val_probs.csv

Va lanciato dalla cartella che contiene roberta.py e chunks.py.

Esempi:
    python run_roberta_all.py --data_root Datasets_ready_to_train --out_root Models_roberta_s11
    python run_roberta_all.py --data_root Datasets_ready_to_train --out_root Models_roberta_s12 --seed 12
    python run_roberta_all.py --data_root Datasets_ready_to_train --out_root Models_roberta_s11 \
        --datasets big_five --maskings none
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from pathlib import Path

import pandas as pd
import torch

from roberta import Config, train_run

STRATEGY = "no_oversampling"

MASKINGS = ["none", "limited", "full", "llm"]

TARGETS = {
    "big_five": [
        "openness",
        "conscientiousness",
        "extraversion",
        "agreeableness",
        "neuroticism",
    ],
    "mbti": [
        "introverted",
        "intuitive",
        "thinking",
        "perceiving",
    ],
}


def build_config(args) -> Config:
    """Parametri del pilota riuscito; epochs=5 come richiesto."""
    return Config(
        encoder=args.encoder,
        dropout=0.3,
        lr_encoder=2e-5,
        lr_head=1e-3,
        weight_decay=0.01,
        clip=1.0,
        warmup=0.1,
        batch_size=16,
        epochs=args.epochs,
        patience=3,
        max_len=512,
        chunks_per_author=8,
        max_pool_chunks=32,
        max_eval_chunks=16,
        pos_weight_min=0.5,
        pos_weight_max=3.0,
        amp=True,
        seed=args.seed,
        split_seed=11,          # lo split e' gia' fatto (val.csv): non cambiare tra i seed
        val_size=0.2,
        micro_batch=args.micro_batch,
        grad_checkpointing=args.grad_checkpointing,
        max_comments_per_author=2000,
        max_authors=args.max_authors,
    )


def summary_row(masking, dataset, target, seed, metrics: dict) -> dict:
    val = metrics.get("val") or {}
    return {
        "masking": masking,
        "dataset": dataset,
        "target": target,
        "strategy": STRATEGY,
        "seed": seed,
        "best_epoch": metrics.get("best_epoch"),
        "n_train_authors": metrics.get("n_train_authors"),
        "n_val_authors": metrics.get("n_val_authors"),
        "seconds": metrics.get("seconds"),
        **{f"val_{k}": v for k, v in val.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True,
                    help="Cartella con <masking>/<dataset>/<target>/no_oversampling/{train,val}.csv")
    ap.add_argument("--out_root", required=True, help="Cartella dei modelli (una per seed).")
    ap.add_argument("--train_name", default="train_text.csv")
    ap.add_argument("--val_name", default="val_text.csv")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--encoder", default="roberta-base")
    ap.add_argument("--micro_batch", type=int, default=1,
                    help="Solo velocita'/memoria: il batch effettivo resta 16.")
    ap.add_argument("--grad_checkpointing", action="store_true")
    ap.add_argument("--max_authors", type=int, default=0,
                    help="0 = tutti; N = sottocampione per una prova veloce.")
    ap.add_argument("--maskings", nargs="+", default=MASKINGS, choices=MASKINGS)
    ap.add_argument("--datasets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--save_weights", action="store_true",
                    help="Salva best.pt (circa 500 MB per modello).")
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = build_config(args)

    jobs = [
        (masking, dataset, target)
        for dataset in args.datasets          # prima Big Five (piu' veloce), poi MBTI
        for masking in args.maskings
        for target in TARGETS[dataset]
    ]

    rows, skipped, failed = [], [], []
    t_all = time.time()

    print("=" * 75)
    print(f"RoBERTa | strategia {STRATEGY} | seed {args.seed} | epoche {args.epochs}")
    print(f"Modelli previsti: {len(jobs)}")
    print(f"Output: {out_root}")
    print("=" * 75)

    def save_summaries():
        pd.DataFrame(rows).to_csv(out_root / "training_summary.csv", index=False)
        pd.DataFrame(skipped).to_csv(out_root / "skipped.csv", index=False)
        pd.DataFrame(failed).to_csv(out_root / "failed.csv", index=False)

    for i, (masking, dataset, target) in enumerate(jobs, start=1):
        name = f"{masking} | {dataset} | {target}"
        print("\n" + "-" * 75)
        print(f"[{i}/{len(jobs)}] {name}")

        src = data_root / masking / dataset / target / STRATEGY
        train_csv = src / args.train_name
        val_csv = src / args.val_name
        out_dir = out_root / masking / dataset / target / STRATEGY
        done = out_dir / "metrics.json"

        missing = [str(p) for p in (train_csv, val_csv) if not p.exists()]
        if missing:
            print("SKIPPED: file mancanti:", *missing, sep="\n  - ")
            skipped.append({"masking": masking, "dataset": dataset, "target": target,
                            "reason": "missing input", "detail": "; ".join(missing)})
            save_summaries()
            continue

        if done.exists():
            print("SKIPPED: gia' completato.")
            rows.append(summary_row(masking, dataset, target, args.seed,
                                    json.loads(done.read_text())))
            skipped.append({"masking": masking, "dataset": dataset, "target": target,
                            "reason": "already completed", "detail": ""})
            save_summaries()
            continue

        t0 = time.time()
        try:
            result = train_run(
                train_csv=train_csv,
                val_csv=val_csv,
                target=target,
                out_dir=out_dir,
                cfg=cfg,
                save_weights=args.save_weights,
                resume=True,
            )
            rows.append(summary_row(masking, dataset, target, args.seed, result))
            print(f"COMPLETED in {(time.time() - t0) / 60:.1f} min | "
                  f"best_epoch={result['best_epoch']} | "
                  f"val_auc={result['val']['auc']:.3f}")

        except KeyboardInterrupt:
            save_summaries()
            print("\nInterrotto. Rilancia lo stesso comando per riprendere.")
            raise

        except Exception as exc:  # es. out of memory: passa al modello successivo
            print(f"FAILED: {exc}")
            traceback.print_exc()
            failed.append({"masking": masking, "dataset": dataset, "target": target,
                           "error": str(exc)})
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        save_summaries()

    elapsed = (time.time() - t_all) / 3600
    print("\n" + "=" * 75)
    print("RIEPILOGO")
    print("=" * 75)
    print(f"Completati/presenti: {len(rows)}")
    print(f"Saltati:             {len(skipped)}")
    print(f"Falliti:             {len(failed)}")
    print(f"Tempo:               {elapsed:.1f} ore")
    print(f"Riepilogo: {out_root / 'training_summary.csv'}")
    if failed:
        print(f"ATTENZIONE: controlla {out_root / 'failed.csv'} e rilancia per riprovare.")


if __name__ == "__main__":
    main()
