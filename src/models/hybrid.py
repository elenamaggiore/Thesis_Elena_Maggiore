"""
Modello ibrido a tre rami, un modello binario per target:

    token -> RoBERTa -> [media dei token] + [Conv1D 2,3,4 -> ELU -> max pooling] -> logit neurale
    testo dell'autore -> TF-IDF -> regressione logistica -> punteggio lessicale
    logit finale = logit neurale + w * punteggio lessicale + bias

Il punteggio lessicale del train e' out-of-fold (ogni autore e' valutato da un modello che
non lo ha visto). Training a chunk, validation a livello di autore (media delle probabilita'),
come in roberta.py, da cui riusa le funzioni di base.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from chunks import ChunkDataset, build_pool, make_collate, parse_comments, read_split
from roberta import _half_state, load_checkpoint, save_checkpoint, set_seed, val_metrics

PLACEHOLDER_RE = re.compile(r"\b(?:TYPE_MENTION|COGFUNC_MENTION|SCORE_MENTION)\b")


@dataclass
class HybridConfig:
    # encoder e training: come la baseline RoBERTa
    encoder: str = "roberta-base"
    dropout: float = 0.3
    lr_encoder: float = 2e-5
    lr_head: float = 3e-4
    weight_decay: float = 0.01
    clip: float = 1.0
    warmup: float = 0.1
    batch_size: int = 16
    epochs: int = 5
    patience: int = 3
    max_len: int = 512
    chunks_per_author: int = 8
    max_pool_chunks: int = 32
    max_eval_chunks: int = 16
    max_comments_per_author: int = 1500
    pos_weight_min: float = 0.5
    pos_weight_max: float = 3.0
    amp: bool = True
    seed: int = 11
    # ramo CNN
    n_filters: int = 128
    kernels: tuple = (2, 3, 4)
    # ramo lessicale
    use_lex: bool = True
    tfidf_max_features: int = 10_000
    tfidf_ngram_max: int = 2
    tfidf_min_df: int = 2
    tfidf_max_df: float = 0.8
    lex_C: float = 1.0
    lex_folds: int = 5
    drop_placeholders: bool = False   # True: il TF-IDF ignora i segnaposto del masking
    # solo velocita'/memoria
    micro_batch: int = 1
    grad_checkpointing: bool = False
    max_authors: int = 0              # >0 solo per prove veloci


# parametri che non cambiano il modello: ignorati nel confronto tra configurazioni
RUNTIME_KEYS = {"micro_batch", "grad_checkpointing"}


def config_signature(cfg: HybridConfig) -> dict:
    d = {k: v for k, v in asdict(cfg).items() if k not in RUNTIME_KEYS}
    return json.loads(json.dumps(d))  # tuple -> liste, come dopo il salvataggio


# ------------------------------------------------------------------ modello
class HybridHead(nn.Module):
    def __init__(self, hidden: int, cfg: HybridConfig):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(hidden, cfg.n_filters, k) for k in cfg.kernels])
        self.drop = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(hidden + cfg.n_filters * len(cfg.kernels), 1)
        self.lex = None
        if cfg.use_lex:
            self.lex = nn.Linear(1, 1)
            nn.init.ones_(self.lex.weight)   # si parte fidandosi del TF-IDF
            nn.init.zeros_(self.lex.bias)

    def forward(self, h, mask, lex=None):
        m = mask.unsqueeze(-1).to(h.dtype)
        feats = [(h * m).sum(1) / m.sum(1).clamp(min=1)]
        x = h.transpose(1, 2)                                  # (B, D, T)
        for conv in self.convs:
            k = conv.kernel_size[0]
            z = F.elu(conv(F.pad(x, (0, max(0, k - x.size(2))))))
            valid = mask[:, k - 1:].bool()                     # finestre senza padding (pad a destra)
            if valid.size(1) == 0:
                valid = mask[:, :1].bool()
            valid = valid.clone()
            valid[:, 0] = True                                 # chunk piu' corti del kernel
            z = z.masked_fill(~valid.unsqueeze(1), torch.finfo(z.dtype).min)
            feats.append(z.amax(2))
        out = self.fc(self.drop(torch.cat(feats, 1)))
        if self.lex is not None:
            out = out + self.lex(lex.to(out.dtype))
        return out.squeeze(-1)


class HybridModel(nn.Module):
    def __init__(self, cfg: HybridConfig, encoder: nn.Module | None = None):
        super().__init__()
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(cfg.encoder)
        if cfg.grad_checkpointing:
            self.encoder.gradient_checkpointing_enable()
        self.head = HybridHead(self.encoder.config.hidden_size, cfg)

    def forward(self, input_ids, attention_mask, lex=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(h, attention_mask, lex)


# ------------------------------------------------------------------ ramo lessicale
def lex_documents(texts, cfg: HybridConfig) -> list[str]:
    docs = [" ".join(parse_comments(t)[0]) for t in texts]
    if cfg.drop_placeholders:
        docs = [PLACEHOLDER_RE.sub(" ", d) for d in docs]
    return docs


def make_lex_pipeline(cfg: HybridConfig):
    return make_pipeline(
        TfidfVectorizer(max_features=cfg.tfidf_max_features, ngram_range=(1, cfg.tfidf_ngram_max),
                        min_df=cfg.tfidf_min_df, max_df=cfg.tfidf_max_df, dtype=np.float32),
        LogisticRegression(C=cfg.lex_C, max_iter=2000, class_weight="balanced"),
    )


def _fingerprint(cfg, *parts) -> str:
    h = hashlib.sha1()
    keys = [k for k in asdict(cfg) if k.startswith(("tfidf_", "lex_"))] + ["seed", "drop_placeholders"]
    h.update(json.dumps({k: asdict(cfg)[k] for k in keys}, sort_keys=True).encode())
    for part in parts:
        for x in part:
            h.update(str(x).encode("utf-8", "replace") + b"\x00")
    return h.hexdigest()


def lexical_scores(tr_txt, tr_y, va_txt, cfg: HybridConfig, out_dir: Path):
    """Ritorna (score_train_out_of_fold, score_val). Salva punteggi e pipeline in out_dir."""
    cache, pipe_path = out_dir / "lex_scores.npz", out_dir / "lex_pipeline.joblib"
    key = _fingerprint(cfg, tr_txt, tr_y, va_txt)
    if cache.exists() and pipe_path.exists():
        z = np.load(cache)
        if str(z["key"]) == key:
            return z["train"], z["val"]
    tr, va = lex_documents(tr_txt, cfg), lex_documents(va_txt, cfg)
    folds = min(cfg.lex_folds, int(np.bincount(tr_y, minlength=2).min()))
    if folds < 2:
        raise ValueError("Servono almeno 2 autori per classe nel train")
    cv = StratifiedKFold(folds, shuffle=True, random_state=cfg.seed)
    s_tr = cross_val_predict(make_lex_pipeline(cfg), tr, tr_y, cv=cv, method="decision_function")
    pipe = make_lex_pipeline(cfg).fit(tr, tr_y)
    s_va = pipe.decision_function(va)
    joblib.dump(pipe, pipe_path)
    np.savez(cache, train=s_tr, val=s_va, key=key)
    return s_tr, s_va


def _column(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x), dtype=torch.float32).unsqueeze(1)


# ------------------------------------------------------------------ valutazione
def select_threshold(y, p) -> float:
    """Soglia che massimizza MCC (a parita', la piu' vicina a 0.5)."""
    u = np.unique(p)
    cands = np.concatenate([[0.0], (u[:-1] + u[1:]) / 2, [1.0]])
    return float(max(cands, key=lambda t: (round(val_metrics(y, p, t)["mcc"], 12), -abs(t - 0.5))))


@torch.no_grad()
def predict_pool(model, items, n_authors, lex, device, amp, batch_size, pad_id) -> np.ndarray:
    """Probabilita' per autore (media sui chunk). NaN se un autore non ha chunk."""
    model.eval()
    loader = DataLoader(ChunkDataset(items), batch_size=batch_size, shuffle=False,
                        collate_fn=make_collate(pad_id))
    s, c = np.zeros(n_authors), np.zeros(n_authors)
    for inp, att, _, a in loader:
        li = lex[a].to(device) if lex is not None else None
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(inp.to(device), att.to(device), li)
        np.add.at(s, a.numpy(), torch.sigmoid(logits.float()).cpu().numpy())
        np.add.at(c, a.numpy(), 1)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def _subsample(txt, y, ids, n, seed):
    if not n or len(txt) <= n:
        return txt, y, ids
    ix = np.sort(np.random.default_rng(seed).choice(len(txt), n, replace=False))
    return [txt[i] for i in ix], y[ix], [ids[i] for i in ix]


# ------------------------------------------------------------------ training
def train_hybrid(train_csv, val_csv, target: str, out_dir, cfg: HybridConfig,
                 save_weights: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg.amp and dev.type == "cuda")
    t0 = time.time()

    tr_txt, tr_y, tr_ids, tr_drop = read_split(train_csv, target)
    va_txt, va_y, va_ids, _ = read_split(val_csv, target)
    for name, ids in (("train", tr_ids), ("val", va_ids)):
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name}: autori ripetuti (serve una riga per autore)")
    overlap = set(tr_ids) & set(va_ids)
    if overlap:
        raise ValueError(f"LEAKAGE: {len(overlap)} autori sia in train sia in validation")
    tr_txt, tr_y, tr_ids = _subsample(tr_txt, tr_y, tr_ids, cfg.max_authors, cfg.seed)
    va_txt, va_y, va_ids = _subsample(va_txt, va_y, va_ids,
                                      max(cfg.max_authors // 4, 50) if cfg.max_authors else 0, cfg.seed)

    lex_tr = lex_va = None
    lex_prob = None
    if cfg.use_lex:
        print("   TF-IDF (out-of-fold)...", flush=True)
        s_tr, s_va = lexical_scores(tr_txt, tr_y, va_txt, cfg, out_dir)
        lex_tr, lex_va = _column(s_tr), _column(s_va)
        lex_prob = 1 / (1 + np.exp(-s_va))
        print(f"   TF-IDF da solo: val_auc={val_metrics(va_y, lex_prob)['auc']:.3f}")

    tok = AutoTokenizer.from_pretrained(cfg.encoder)
    tok.model_max_length = 10 ** 9
    pad = tok.pad_token_id
    tr_pool = build_pool(tok, tr_txt, tr_y, cfg.max_len, cfg.max_pool_chunks, cfg.max_comments_per_author)
    va_pool = build_pool(tok, va_txt, va_y, cfg.max_len, cfg.max_eval_chunks, cfg.max_comments_per_author)
    va_items = va_pool.eval_items()

    model = HybridModel(cfg).to(dev)
    # niente weight decay su bias, LayerNorm e peso lessicale
    def no_decay(n):
        return "bias" in n or "LayerNorm" in n or ".lex." in n
    groups = []
    for prefix, module, lr in (("encoder.", model.encoder, cfg.lr_encoder), ("head.", model.head, cfg.lr_head)):
        named = [(prefix + n, p) for n, p in module.named_parameters()]
        groups.append({"params": [p for n, p in named if not no_decay(n)], "lr": lr,
                       "weight_decay": cfg.weight_decay})
        groups.append({"params": [p for n, p in named if no_decay(n)], "lr": lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)

    steps_per_epoch = max(1, -(-tr_pool.epoch_size(cfg.chunks_per_author) // cfg.batch_size))
    total = steps_per_epoch * cfg.epochs
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    n_pos = int(tr_y.sum())
    pw_val = float(np.clip((len(tr_y) - n_pos) / n_pos, cfg.pos_weight_min, cfg.pos_weight_max)) if n_pos else 1.0
    pw = torch.tensor(pw_val, device=dev)
    print(f"   autori train={len(tr_txt)} val={len(va_txt)} | chunk/epoca="
          f"{tr_pool.epoch_size(cfg.chunks_per_author)} | pos_weight={pw_val:.2f} | device={dev}")

    signature = config_signature(cfg)
    data_key = _fingerprint(cfg, tr_txt, tr_y, va_txt, va_y)
    meta = {"epoch": 0, "best_score": -1.0, "best_epoch": 0, "bad": 0, "history": [],
            "best_state": None, "signature": signature, "data_key": data_key}
    last = out_dir / "last.pt"
    if last.exists():
        meta = load_checkpoint(last, model, opt, sched, scaler)
        if meta["signature"] != signature or meta["data_key"] != data_key:
            raise ValueError(f"{last}: creato con parametri o dati diversi. Usa un altro out_root.")
        print(f"   ripresa da checkpoint: epoca {meta['epoch']} completata")

    predict = lambda: predict_pool(model, va_items, len(va_txt), lex_va, dev, amp, cfg.batch_size * 2, pad)
    fill = lambda p: np.where(np.isnan(p), 0.5 if lex_prob is None else lex_prob, p)
    mb = max(1, min(cfg.micro_batch, cfg.batch_size))

    for epoch in range(meta["epoch"] + 1, cfg.epochs + 1):
        if meta["bad"] >= cfg.patience:
            break
        set_seed(cfg.seed * 1000 + epoch)          # dropout riproducibile anche dopo una ripresa
        model.train()
        items = tr_pool.sample_epoch(cfg.chunks_per_author, np.random.default_rng(cfg.seed * 1000 + epoch))
        loader = DataLoader(ChunkDataset(items), batch_size=cfg.batch_size, shuffle=False,
                            collate_fn=make_collate(pad))
        run_loss, steps = 0.0, 0
        for inp, att, y, a in loader:
            opt.zero_grad(set_to_none=True)
            B = len(y)
            li_all = lex_tr[a] if lex_tr is not None else None
            for start in range(0, B, mb):
                sl = slice(start, start + mb)
                li = li_all[sl].to(dev) if li_all is not None else None
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                    logits = model(inp[sl].to(dev), att[sl].to(dev), li)
                loss = F.binary_cross_entropy_with_logits(
                    logits.float(), y[sl].float().to(dev), pos_weight=pw) * (len(y[sl]) / B)
                scaler.scale(loss).backward()
                run_loss += float(loss.item())
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            steps += 1

        p = fill(predict())
        m = val_metrics(va_y, p)
        score = m["auc"] if not np.isnan(m["auc"]) else m["macro_f1"]
        row = {"epoch": epoch, "train_loss": run_loss / max(steps, 1), **m}
        if cfg.use_lex:
            row["lex_weight"] = float(model.head.lex.weight.item())
        meta["history"].append(row)
        print(f"   epoca {epoch}: loss={row['train_loss']:.4f} val_auc={m['auc']:.3f}"
              + (f" w_lex={row['lex_weight']:.3f}" if cfg.use_lex else ""), flush=True)
        if score > meta["best_score"]:
            meta.update(best_score=score, best_epoch=epoch, bad=0, best_state=_half_state(model))
        else:
            meta["bad"] += 1
        meta["epoch"] = epoch
        save_checkpoint(last, model, opt, sched, scaler, meta)

    model.load_state_dict(meta["best_state"])
    p = fill(predict())
    probs = {"id": va_ids, "prob": p, "label": va_y}
    if lex_prob is not None:
        probs["prob_tfidf"] = lex_prob
    pd.DataFrame(probs).to_csv(out_dir / "val_probs.csv", index=False)

    thr = select_threshold(va_y, p)
    result = {
        "target": target, "best_epoch": meta["best_epoch"],
        "val": val_metrics(va_y, p),                                   # soglia 0.5
        "val_tuned": {"threshold": thr, **val_metrics(va_y, p, thr)},  # soglia scelta su val (ottimistica)
        "val_tfidf": val_metrics(va_y, lex_prob) if lex_prob is not None else None,
        "history": meta["history"], "n_train_authors": len(tr_txt), "n_val_authors": len(va_txt),
        "pos_weight": pw_val, "train_rows_dropped_no_text": tr_drop,
        "seconds_last_session": round(time.time() - t0, 1), "config": signature,
    }
    if save_weights:
        torch.save({"cfg": asdict(cfg), "target": target, "threshold": thr,
                    "state": meta["best_state"]}, out_dir / "best.pt")
    # scritto per ultimo, in modo atomico: esiste solo se il modello e' completo
    tmp = out_dir / "metrics.json.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    os.replace(tmp, out_dir / "metrics.json")
    last.unlink(missing_ok=True)

    del model, opt, sched, scaler, meta
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
