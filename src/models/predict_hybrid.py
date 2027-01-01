"""
Predizioni di un modello salvato su nuovi autori (es. il test Final).

    python predict_hybrid.py --model_dir Models_hybrid_s11/full/mbti/thinking/no_oversampling \
        --csv final.csv --out test_probs.csv

Il CSV deve avere le colonne author e text (e, per le metriche, la colonna del target).
Testo e masking devono essere preparati come nel training.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from chunks import build_pool, read_split
from hybrid import HybridConfig, HybridModel, _column, lex_documents, predict_pool, val_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    ck = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = HybridConfig(**ck["cfg"])
    cfg.grad_checkpointing = False
    texts, y, ids, dropped = read_split(args.csv, ck["target"], require_label=False,
                                        allow_generic_label=False)
    if dropped:
        print(f"[warn] {dropped} autori senza testo esclusi")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg.encoder)
    tok.model_max_length = 10 ** 9
    model = HybridModel(cfg).to(dev)
    model.load_state_dict(ck["state"])

    lex = None
    if cfg.use_lex:
        pipe = joblib.load(model_dir / "lex_pipeline.joblib")
        lex = _column(pipe.decision_function(lex_documents(texts, cfg)))
    pool = build_pool(tok, texts, None, cfg.max_len, cfg.max_eval_chunks, cfg.max_comments_per_author)
    p = predict_pool(model, pool.eval_items(), len(texts), lex, dev, cfg.amp and dev.type == "cuda",
                     cfg.batch_size * 2, tok.pad_token_id)
    if np.isnan(p).any():
        raise ValueError("Alcuni autori non hanno chunk")

    out = pd.DataFrame({"id": ids, "prob": p, "pred": (p >= ck["threshold"]).astype(int)})
    if y is not None:
        out["label"] = y
        print("soglia 0.5:", val_metrics(y, p))
        print("soglia scelta in validation:", val_metrics(y, p, ck["threshold"]))
    out.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
