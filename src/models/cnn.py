# Libraries
from __future__ import annotations
import copy
import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from ..eval.metrics import val_metrics
from src.data.seq_data import (
    STRATEGY_PREPROCESSING,
    TokenCache,
    W2VSpace,
    build_blocks,
    read_text_csv,
    subsample_authors,
    train_w2v_trainset
)

# Config class for the CNN's architecture
@dataclass
class Config:
    kernel_sizes: str = "2,3,4"
    n_filters: int = 128
    dense1: int = 64
    dense2: int = 32
    dropout: float = 0.5
    emb_dropout: float = 0.0
    trainable_emb: bool = False
    standardize: bool = True
    lr: float = 3e-4
    weight_decay: float = 1e-2
    optimizer: str = "adamw"
    epochs: int = 50
    batch_size: int = 64
    patience: int = 8
    class_weighted_loss: bool = True
    pos_weight_min: float = 0.5
    pos_weight_max: float = 3.0
    chunk_size: int = 256
    max_chunks: int = 16
    seed: int = 11
    max_authors: int = 0
    num_workers: int = 0

# Seed for numpy and pytorch
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Getting authors
def get_author_id(meta) -> str:
    a = meta.get("author")
    if a is None or pd.isna(a):
        raise ValueError("Author not found")
    return str(a)

# Validating authors
def validate_author_labels(labels, metadata) -> dict:
    out = {}
    for y, m in zip(labels, metadata):
        a, y = get_author_id(m), int(y)
        if a in out and out[a] != y:
            raise ValueError(f"Failed to parse author {a}")
        out[a] = y
    return out

# Author weights
def compute_block_weights(metadata) -> np.ndarray:
    ids = [get_author_id(m) for m in metadata]
    counts: dict[str, int] = {}
    for a in ids:
        counts[a] = counts.get(a, 0) + 1
    n_blocks, n_auth = len(ids), len(counts)
    return np.asarray([n_blocks / (n_auth * counts[a]) for a in ids], dtype=np.float32)


# Dataset class
class SequenceDataset(Dataset):
    def __init__(self, sequences, labels, weights=None):
        self.sequences = sequences
        self.labels = np.asarray(labels, dtype=np.float32)
        self.weights = (np.ones(len(sequences), dtype=np.float32) if weights is None
                        else np.asarray(weights, dtype=np.float32))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        return (torch.from_numpy(self.sequences[i].astype(np.int64)),
                torch.tensor(self.labels[i]), torch.tensor(self.weights[i]))

# Associates each sequence with label and weight and applies padding
def collate_sequences(batch):
    seqs, labels, weights = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    X = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = s
    return X, lengths, torch.stack(labels), torch.stack(weights)


# Standardisation
def fit_embedding_standardizer(matrix, train_sequences):
    ids = np.concatenate([np.asarray(x, dtype=np.int64) for x in train_sequences])
    counts = np.bincount(ids, minlength=len(matrix)).astype(np.float64)
    counts[0] = 0.0
    if counts.sum() == 0:
        raise ValueError("No train tokens")
    w = counts / counts.sum()
    M = np.asarray(matrix, dtype=np.float64)
    mu = (w[:, None] * M).sum(axis=0)
    sd = np.sqrt((w[:, None] * (M - mu) ** 2).sum(axis=0))
    sd[sd < 1e-8] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)

# Apply standardisation
def apply_embedding_standardizer(matrix, mu, sd):
    out = (np.asarray(matrix, dtype=np.float32) - mu) / sd
    out[0] = 0.0
    return out.astype(np.float32)


# CNN architecture
class TextCNN1D(nn.Module):
    def __init__(self, embedding_matrix, kernel_sizes, n_filters, dense1, dense2,
                 dropout, emb_dropout=0.1, trainable_emb=False):
        super().__init__()
        self.trainable_emb = trainable_emb
        self.kernel_sizes = list(kernel_sizes)
        self.emb = nn.Embedding.from_pretrained(torch.as_tensor(embedding_matrix), freeze=not trainable_emb, padding_idx=0)
        D = self.emb.embedding_dim
        self.emb_drop = nn.Dropout(emb_dropout) # Eventual embedding dropout
        self.convs = nn.ModuleList([nn.Conv1d(D, n_filters, k) for k in self.kernel_sizes]) # Convolutions
        self.drop = nn.Dropout(dropout) # Dropout layer
        self.fc1 = nn.Linear(n_filters * len(self.kernel_sizes), dense1) # Fully connected layer 1 (384,64)
        self.fc2 = nn.Linear(dense1, dense2) # Fully connected layer 2 (64,32)
        self.out = nn.Linear(dense2, 1) # Logit layer (32,1)

# Forwarding function
    def forward(self, ids, lengths):
        x = self.emb(ids)
        if self.emb_drop.p > 0:
            x = self.emb_drop(x)
        x = x.transpose(1, 2)
        pooled = []
        for k, conv in zip(self.kernel_sizes, self.convs):
            fm = F.elu(conv(x))
            valid = (lengths - k + 1).clamp(min=1)
            pos = torch.arange(fm.shape[2], device=fm.device).unsqueeze(0)
            mask = pos < valid.unsqueeze(1)
            fm = fm.masked_fill(~mask.unsqueeze(1), float("-inf"))
            pooled.append(fm.max(dim=2).values) # Maximum score for each filter
        # Concat the filters
        h = torch.cat(pooled, dim=1)
        # Fully connected, RELU, dropout
        h = self.drop(F.relu(self.fc1(h)))
        # Fully connected, RELU
        h = F.relu(self.fc2(h))
        # Last fully connected to get the logit
        return self.out(h).squeeze(-1)

# State dict saved on CPU
def _state(model: TextCNN1D) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if model.trainable_emb or not k.startswith("emb.")}

# Prediction on chunks
def predict_blocks(model, sequences, device, batch_size=128) -> np.ndarray:
    model.eval()
    loader = DataLoader(SequenceDataset(sequences, np.zeros(len(sequences))),
                        batch_size=batch_size, shuffle=False, collate_fn=collate_sequences)
    out = []
    with torch.no_grad():
        for X, lengths, _, _ in loader:
            logits = model(X.to(device), lengths.to(device))
            out.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(out, dtype=np.float32)

# Each author is the average of its chunks' predictions
def aggregate_by_author(block_probabilities, labels, metadata):
    groups: dict[str, dict] = {}
    for p, y, m in zip(block_probabilities, labels, metadata):
        g = groups.setdefault(get_author_id(m), {"p": [], "y": []})
        g["p"].append(float(p))
        g["y"].append(int(y))
    ids, probs, ys, nb = [], [], [], []
    for a in sorted(groups):
        g = groups[a]
        if len(set(g["y"])) != 1:
            raise ValueError(f"Malformed labels for author {a}")
        ids.append(a)
        probs.append(float(np.mean(g["p"])))
        ys.append(g["y"][0])
        nb.append(len(g["p"]))
    return (ids, np.asarray(probs, dtype=np.float32), np.asarray(ys, dtype=np.int64),
            np.asarray(nb, dtype=np.int64))


# Main training function
def train_cnn(train_csv, val_csv, target: str, out_dir, cfg: Config, strategy: str,
              w2v_dir, cache: TokenCache, test_csv=None, save_weights: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    # Configs
    kernel_sizes = [int(k) for k in str(cfg.kernel_sizes).split(",") if k.strip()]
    if not kernel_sizes or min(kernel_sizes) <= 0:
        raise ValueError("Invalid kernel size")
    kind = STRATEGY_PREPROCESSING[strategy]
    kmax = max(kernel_sizes)


    # Datasets
    tr_df = subsample_authors(
        read_text_csv(train_csv, target),
        cfg.max_authors,
        cfg.seed
    )
    va_df = subsample_authors(
        read_text_csv(val_csv, target),
        max(cfg.max_authors // 4, 50) if cfg.max_authors else 0,
        cfg.seed
    )

    # Word2Vec on train set
    w2v_info = train_w2v_trainset(
        train_texts=tr_df["text"],
        kind=kind,
        out_dir=w2v_dir,
        vector_size=300,
        window=5,
        min_count=5,
        epochs=10,
        sg=0,
        seed=cfg.seed
    )

    space = W2VSpace(w2v_dir)

    Xtr, ytr, meta_tr = build_blocks(
        tr_df, space, kind, cache,
        cfg.chunk_size, cfg.max_chunks, kmax
    )
    Xva, yva, meta_va = build_blocks(
        va_df, space, kind, cache,
        cfg.chunk_size, cfg.max_chunks, kmax
    )

    # Label checks
    train_author_labels = validate_author_labels(ytr, meta_tr)
    validate_author_labels(yva, meta_va)
    n_train_authors = len(train_author_labels)
    labels_arr = np.asarray(list(train_author_labels.values()), dtype=np.int64)
    n_pos, n_neg = int((labels_arr == 1).sum()), int((labels_arr == 0).sum())

    # Class weights
    pw_val = 1.0
    if cfg.class_weighted_loss and n_pos > 0:
        pw_val = float(np.clip(n_neg / n_pos, cfg.pos_weight_min, cfg.pos_weight_max))
    pos_weight = torch.tensor(pw_val, dtype=torch.float32, device=device) if cfg.class_weighted_loss else None

    # DataLoader
    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader = DataLoader(SequenceDataset(Xtr, ytr, compute_block_weights(meta_tr)),
                              batch_size=cfg.batch_size, shuffle=True, generator=gen,
                              num_workers=cfg.num_workers, collate_fn=collate_sequences)

    if cfg.standardize:
        mu, sd = fit_embedding_standardizer(space.matrix, Xtr)
        emb_matrix = apply_embedding_standardizer(space.matrix, mu, sd)
    else:
        mu = sd = None
        emb_matrix = space.matrix

    # CNN model
    model = TextCNN1D(emb_matrix, kernel_sizes, cfg.n_filters, cfg.dense1, cfg.dense2,
                      cfg.dropout, cfg.emb_dropout, cfg.trainable_emb).to(device)
    opts = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "adamax": torch.optim.Adamax}
    if cfg.optimizer.lower() not in opts:
        raise ValueError(f"Unknown Optimiser {cfg.optimizer}")
    optimizer = opts[cfg.optimizer.lower()]([p for p in model.parameters() if p.requires_grad],
                                            lr=cfg.lr, weight_decay=cfg.weight_decay)

    print(f"Train={n_train_authors} (pos={n_pos}, neg={n_neg}) val={len(set(m['source_author'] for m in meta_va))} "
          f"| Train Chunks={len(Xtr)} val={len(Xva)} | terms={space.matrix.shape[0]:,} dim={space.dim} "
          f"| kernel={kernel_sizes} filters={cfg.n_filters}", flush=True)

    # For cycle on epochs
    best_score, best_epoch, bad, best_state, history = -float("inf"), 0, 0, None, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run, steps = 0.0, 0
        # For cycle on batches
        for X, lengths, yb, wb in train_loader:
            X, lengths, yb, wb = X.to(device), lengths.to(device), yb.to(device), wb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X, lengths)
            losses = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight, reduction="none")
            loss = (losses * wb).mean()
            loss.backward()
            optimizer.step()
            run += float(loss.item())
            steps += 1

        # End-of-epoch validation
        _, p_val, y_val, _ = aggregate_by_author(predict_blocks(model, Xva, device, cfg.batch_size), yva, meta_va)
        m = val_metrics(y_val, p_val)
        score = m["auc"] if not np.isnan(m["auc"]) else m["macro_f1"]
        epoch_loss = run / max(steps, 1)
        history.append({"epoch": epoch, "train_loss": epoch_loss, "train_blocks": len(Xtr),
                        "val_blocks": len(Xva), "val_authors": len(y_val), **m})
        if epoch == 1 or epoch % 5 == 0:
            print(f"   epoch {epoch}: loss={epoch_loss:.4f} val_auc={m['auc']:.3f} "
                  f"val_macroF1={m['macro_f1']:.3f}", flush=True)
        if score > best_score:
            best_score, best_epoch, bad, best_state = score, epoch, 0, _state(model)
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f" early stopping epoch {epoch} (best: {best_epoch})", flush=True)
                break

    if best_state is None:
        raise RuntimeError("No valid states")
    model.load_state_dict(best_state, strict=False)

    # Best model validation
    va_ids, p_val, y_val, va_nb = aggregate_by_author(predict_blocks(model, Xva, device, cfg.batch_size), yva, meta_va)
    val_m = val_metrics(y_val, p_val)
    pd.DataFrame({"id": va_ids, "prob": p_val, "label": y_val, "n_blocks": va_nb}).to_csv(
        out_dir / "val_probs.csv", index=False)

    # Test set run
    test_m, n_test = None, 0
    if test_csv is not None and Path(test_csv).exists():
        te_df = read_text_csv(test_csv, target)
        Xte, yte, meta_te = build_blocks(te_df, space, kind, cache, cfg.chunk_size, cfg.max_chunks, kmax)
        te_ids, p_te, y_te, te_nb = aggregate_by_author(predict_blocks(model, Xte, device, cfg.batch_size), yte, meta_te)
        test_m, n_test = val_metrics(y_te, p_te), len(y_te)
        pd.DataFrame({"id": te_ids, "prob": p_te, "label": y_te, "n_blocks": te_nb}).to_csv(
            out_dir / "test_probs.csv", index=False)

    # Saving the trained model
    if save_weights:
        torch.save({"cfg": asdict(cfg), "target": target, "state": best_state,
                    "kernel_sizes": kernel_sizes, "w2v_dir": space.dir, "kind": kind,
                    "strategy": strategy,
                    "mu": None if mu is None else mu.tolist(),
                    "sd": None if sd is None else sd.tolist()}, out_dir / "best.pt")

    result = {"target": target, "strategy": strategy, "best_epoch": best_epoch, "val": val_m,
              "test": test_m, "history": history, "n_train_authors": n_train_authors,
              "n_val_authors": len(y_val), "n_test_authors": n_test, "n_train_blocks": len(Xtr),
              "n_val_blocks": len(Xva), "embedding_dim": space.dim, "vocab": int(space.matrix.shape[0]),
              "pos_weight": pw_val, "seconds": round(time.time() - t0, 1), "config": asdict(cfg)}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=True))  # scritto per ultimo

    # Empty memory
    del model, optimizer, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


# Predictions on validation set
def predict_authors(ckpt_path, df: pd.DataFrame, device=None, cache: TokenCache | None = None) -> pd.DataFrame:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    space = W2VSpace(ck["w2v_dir"])
    emb_matrix = space.matrix
    if ck.get("mu") is not None:
        emb_matrix = apply_embedding_standardizer(
            emb_matrix, np.asarray(ck["mu"], dtype=np.float32), np.asarray(ck["sd"], dtype=np.float32))
    model = TextCNN1D(emb_matrix, ck["kernel_sizes"], cfg.n_filters, cfg.dense1, cfg.dense2,
                      cfg.dropout, cfg.emb_dropout, cfg.trainable_emb)
    model.load_state_dict(ck["state"], strict=False)
    model.to(device)
    d = pd.DataFrame({"text": df["text"].astype(str), "author": df["author"].astype(str),
                      "source_author": df["author"].astype(str), "y": 0})
    X, y, meta = build_blocks(d, space, ck["kind"], cache or TokenCache(None), cfg.chunk_size,
                              cfg.max_chunks, max(ck["kernel_sizes"]))
    ids, p, _, _ = aggregate_by_author(predict_blocks(model, X, device), y, meta)
    return pd.DataFrame({"id": ids, "prob": p})
