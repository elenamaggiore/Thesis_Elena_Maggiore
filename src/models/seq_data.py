"""
seq_data.py  (nessuna dipendenza da torch)

Livello dati della CNN sequenziale:
  - Word2Vec GLOBALE (uno per masking x dataset x tipo di preprocessing),
    addestrato su tutti i documenti reali, un commento = una frase;
  - tokenizzazione dei documenti con cache su disco (la stessa tokenizzazione
    serve a tutti i target, strategie e seed);
  - ogni documento diventa una lista di blocchi di ID (non di vettori):
    gli embedding vengono cercati dentro la rete (nn.Embedding congelato).
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# Deve restare allineato con strategies.py (campo `preprocessing`).
STRATEGY_PREPROCESSING = {
    "paper_leaky": "full",
    "noleak_full": "full",
    "noleak_minimal": "minimal",
    "no_oversampling": "full",
    "undersampling": "full",
}

MASKINGS = ["none", "limited", "full", "llm"]
STRATEGIES = list(STRATEGY_PREPROCESSING)
DATASET_TARGETS = {
    "mbti": ["introverted", "intuitive", "thinking", "perceiving"],
    "big_five": ["openness", "conscientiousness", "extraversion",
                 "agreeableness", "neuroticism"],
}


def get_pre(kind: str):
    """Funzione testo -> lista di token (preprocess.py del repository)."""
    try:
        from src.features.preprocess import get_preprocessor
    except ImportError:  # se lanci gli script da dentro src/
        from features.preprocess import get_preprocessor
    return get_preprocessor(kind)


# ---------------------------------------------------------------------------
# Lettura dei CSV (stesso formato di TF-IDF / RoBERTa)
# ---------------------------------------------------------------------------
def split_comments(x) -> list[str]:
    if not isinstance(x, str):
        return []
    s = x.strip()
    if s.startswith("["):
        try:
            v = json.loads(s)
        except ValueError:
            v = None
        if isinstance(v, list):
            return [str(c) for c in v if str(c).strip()]
    if "|||" in s:
        return [c.strip() for c in s.split("|||") if c.strip()]
    return [s] if s else []


def read_text_csv(path, target: str) -> pd.DataFrame:
    """Colonne restituite: text, author, source_author, y."""
    df = pd.read_csv(path, low_memory=False)
    for c in ("text", "author"):
        if c not in df.columns:
            raise KeyError(f"{path}: manca la colonna '{c}'")
    if target in df.columns:
        lcol = target
    elif "y" in df.columns:
        lcol = "y"
    else:
        raise KeyError(f"{path}: manca la colonna label '{target}' (o 'y')")

    df = df[df["text"].map(lambda v: len(split_comments(v)) > 0)].reset_index(drop=True)
    author = df["author"].astype(str)
    if "source_author" in df.columns:
        src = df["source_author"].astype(str)
        src = src.where(df["source_author"].notna(), author.str.split("#syn").str[0])
    else:
        src = author.str.split("#syn").str[0]
    y = df[lcol].astype(float).round().astype(int).to_numpy()
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"{path}: label non binaria in '{lcol}'")
    return pd.DataFrame({"text": df["text"].astype(str), "author": author,
                         "source_author": src, "y": y})


def subsample_authors(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sottocampiona AUTORI (non righe): tiene anche i sintetici degli autori scelti."""
    if not n:
        return df
    srcs = sorted(df["source_author"].unique())
    if len(srcs) <= n:
        return df
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(srcs, size=n, replace=False).tolist())
    return df[df["source_author"].isin(keep)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Word2Vec globale
# ---------------------------------------------------------------------------
def train_global_w2v(texts, kind: str, out_dir, vector_size: int = 300, window: int = 5,
                     min_count: int = 5, epochs: int = 10, sg: int = 0,
                     workers: int | None = None, seed: int = 42, max_sent_len: int = 500) -> dict:
    """Addestra Word2Vec su `texts` (un documento per autore). Un COMMENTO = una frase.
    Le frasi sono scritte su disco e lette in streaming: memoria costante."""
    from gensim.models import Word2Vec
    from gensim.models.word2vec import LineSentence

    pre = get_pre(kind)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = out_dir / "corpus.txt"
    n_sent = n_tok = 0
    with open(corpus, "w", encoding="utf-8") as f:
        for text in texts:
            for c in split_comments(text):
                toks = pre(c)
                if len(toks) < 2:
                    continue
                toks = toks[:max_sent_len]
                f.write(" ".join(toks) + "\n")
                n_sent += 1
                n_tok += len(toks)
    if n_sent == 0:
        raise ValueError("Corpus vuoto: nessuna frase per Word2Vec")

    model = Word2Vec(sentences=LineSentence(str(corpus)), vector_size=vector_size,
                     window=window, min_count=min_count, workers=workers or os.cpu_count() or 4,
                     epochs=epochs, sg=sg, seed=seed)
    model.wv.save(str(out_dir / "w2v.kv"))
    info = {"kind": kind, "sentences": n_sent, "tokens": n_tok,
            "vocab": len(model.wv.key_to_index), "vector_size": vector_size,
            "window": window, "min_count": min_count, "epochs": epochs, "sg": sg}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))
    corpus.unlink(missing_ok=True)
    return info


class W2VSpace:
    """Vocabolario + matrice di embedding (riga 0 = padding, tutta zeri).
    Le colonne sono standardizzate sul vocabolario (sostituisce la vecchia standardizzazione)."""

    def __init__(self, w2v_dir):
        from gensim.models import KeyedVectors
        self.dir = str(w2v_dir)
        kv = KeyedVectors.load(str(Path(w2v_dir) / "w2v.kv"))
        self.w2i = {w: i + 1 for w, i in kv.key_to_index.items()}
        vec = np.asarray(kv.vectors, dtype=np.float32)
        mu = vec.mean(axis=0, keepdims=True)
        sd = vec.std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        self.dim = vec.shape[1]
        self.matrix = np.vstack([np.zeros((1, self.dim), np.float32), (vec - mu) / sd]).astype(np.float32)


# ---------------------------------------------------------------------------
# Tokenizzazione con cache
# ---------------------------------------------------------------------------
class TokenCache:
    """testo -> array di ID (troncato a max_tokens). Persistente su disco."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.d: dict[str, np.ndarray] = {}
        self.dirty = False
        if self.path is not None and self.path.exists():
            with open(self.path, "rb") as f:
                self.d = pickle.load(f)

    def get(self, text: str, max_tokens: int, make):
        k = hashlib.sha1(f"{max_tokens}|{text}".encode("utf-8")).hexdigest()
        v = self.d.get(k)
        if v is None:
            v = make(text)
            self.d[k] = v
            self.dirty = True
        return v

    def save(self):
        if self.path is None or not self.dirty:
            return
        tmp = str(self.path) + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(self.d, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self.path)
        self.dirty = False


def doc_to_ids(text: str, pre, w2i: dict, max_tokens: int) -> np.ndarray:
    """Preprocessa commento per commento, tiene i token nel vocabolario, tronca."""
    ids = []
    for c in split_comments(text):
        for t in pre(c):
            i = w2i.get(t)
            if i is not None:
                ids.append(i)
        if len(ids) >= max_tokens:
            break
    return np.asarray(ids[:max_tokens], dtype=np.int32)


def chunk_ids(ids: np.ndarray, chunk_size: int, min_len: int) -> list[np.ndarray]:
    """Blocchi consecutivi senza overlap. L'ultimo blocco troppo corto viene scartato
    (se non e' l'unico). Un blocco piu' corto del kernel massimo viene riempito con PAD:
    cosi' NESSUN autore sparisce (gli ID restano uguali tra target e seed)."""
    chunks = [ids[i:i + chunk_size] for i in range(0, len(ids), chunk_size)]
    if len(chunks) > 1 and len(chunks[-1]) < chunk_size // 4:
        chunks.pop()
    if not chunks:
        chunks = [np.zeros(0, dtype=np.int32)]
    out = []
    for c in chunks:
        if len(c) < min_len:
            c = np.concatenate([c, np.zeros(min_len - len(c), dtype=np.int32)])
        out.append(c.astype(np.int32))
    return out


def build_blocks(df: pd.DataFrame, space: W2VSpace, kind: str, cache: TokenCache,
                 chunk_size: int, max_chunks: int, min_len: int):
    """Ritorna (sequenze di ID, label, metadata) per ogni blocco."""
    pre = get_pre(kind)
    max_tokens = chunk_size * max_chunks
    make = lambda t: doc_to_ids(t, pre, space.w2i, max_tokens)
    seqs, labels, meta = [], [], []
    for text, y, a, s in zip(df["text"], df["y"], df["author"], df["source_author"]):
        ids = cache.get(text, max_tokens, make)
        for c in chunk_ids(ids, chunk_size, min_len)[:max_chunks]:
            seqs.append(c)
            labels.append(int(y))
            meta.append({"author": a, "source_author": s})
    return seqs, np.asarray(labels, dtype=np.int64), meta
