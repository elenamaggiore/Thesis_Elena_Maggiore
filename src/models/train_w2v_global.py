"""
train_w2v_global.py

Addestra UN Word2Vec per ogni (masking, dataset, preprocessing) sul testo di tutti
gli autori REALI del livello di masking (train + validation; il test `final` NON e'
incluso, le label non vengono mai usate).

Corpus = train.csv + val.csv della strategia `no_oversampling` del primo target:
contengono tutti gli autori non-test (stessi documenti, max 200 commenti ciascuno)
senza testi sintetici.

Output: <out>/<masking>/<dataset>/<full|minimal>/w2v.kv  (+ info.json)

Esempio:
python train_w2v_global.py --data_root Datasets_ready_to_train --out W2V_global
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.data.seq_data import DATASET_TARGETS, MASKINGS, train_global_w2v

KINDS = ("full", "minimal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="W2V_global")
    ap.add_argument("--ref_strategy", default="no_oversampling")
    ap.add_argument("--vector_size", type=int, default=300)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min_count", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--sg", type=int, default=0, help="0=CBOW (paper), 1=skip-gram (piu' lento)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--maskings", nargs="+", default=MASKINGS)
    args = ap.parse_args()

    root, out = Path(args.data_root), Path(args.out)
    for masking in args.maskings:
        for dataset, targets in DATASET_TARGETS.items():
            folder = root / masking / dataset / targets[0] / args.ref_strategy
            files = [folder / "train.csv", folder / "val.csv"]
            if not all(f.exists() for f in files):
                print(f"[skip] {masking}/{dataset}: file mancanti in {folder}")
                continue
            texts = pd.concat([pd.read_csv(f, usecols=["text"]) for f in files])["text"].astype(str).tolist()
            for kind in KINDS:
                d = out / masking / dataset / kind
                if (d / "w2v.kv").exists() and not args.overwrite:
                    print(f"[skip] {masking}/{dataset}/{kind}: gia' presente")
                    continue
                t0 = time.time()
                info = train_global_w2v(texts, kind, d, vector_size=args.vector_size,
                                        window=args.window, min_count=args.min_count,
                                        epochs=args.epochs, sg=args.sg,
                                        workers=args.workers or None)
                print(f"[ok] {masking}/{dataset}/{kind}: {info['sentences']:,} frasi, "
                      f"{info['tokens']:,} token, vocabolario {info['vocab']:,} "
                      f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
