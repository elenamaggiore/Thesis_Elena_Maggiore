"""
This code checks the results of the encoder (1 document per author), validates data,
normalises vectors and builds VectorDB.

DB uses FAISS "IndexFlatIP", vectors are normalised such that the scalar product is
equal to cosine similarity.

The module receives in input the results of the encoder in .npz, and returns a VectorDB
class that is then used by semantic_search.py.

Option --center lowers the cosine similarity by subtracting the corpus average from
the already normalised embeddings.


RESULTS:
    index.faiss is the index.
    ids.json is the author_id.
    metadata.json contains {author_id: {n_comments, n_chunks, n_tokens, + labels}}
    config.json contains model, dimension, centering
    mean.npy is the mean value to subtract

To run the code, python -m src.rag.indexer.build_vector_db \
        --embeddings data/embeddings/mbti_mentalbert.npz \
        --labels data/processed/mbti_labels.csv \
        --out-dir vector_db/mbti_mentalbert
"""

from __future__ import annotations
import argparse
import json
import logging
from collections import Counter
from pathlib import Path
import faiss
import numpy as np
import pandas as pd
log = logging.getLogger(__name__)

MBTI_COL = "mbti"
BIG_FIVE_COLS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    return np.ascontiguousarray(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps))

def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Invalid JSON conversion: {type(o)}")

def load_embeddings(path: Path) -> tuple[list[str], np.ndarray, dict]:
    z = np.load(path, allow_pickle=False)
    missing = {"author_ids", "embeddings"} - set(z.files)
    if missing:
        raise KeyError(f"{Path(path).name}: missing keys {sorted(missing)} (trovate: {z.files})")
    ids = z["author_ids"].astype(str).tolist()
    extra = {k: (z[k] if k in z.files else np.zeros(len(ids), dtype=np.int64))
             for k in ("n_comments", "n_chunks", "n_tokens")}
    extra["model"] = str(z["model"]) if "model" in z.files else ""
    return ids, z["embeddings"], extra

class VectorDB:
    def __init__(self, dim: int, model: str = ""):
        self.dim, self.model = dim, model
        self.index = faiss.IndexFlatIP(dim)
        self.ids: list[str] = []
        self.metadata: dict[str, dict] = {}
        self.mean: np.ndarray | None = None
        self._vectors: np.ndarray | None = None
        self._pos: dict[str, int] | None = None

    def _prepare(self, x: np.ndarray) -> np.ndarray:
        x = l2_normalize(x)
        if self.mean is not None:
            x = l2_normalize(x - self.mean)
        return x

    def fit_center(self, vectors: np.ndarray) -> None:
        if len(self):
            raise RuntimeError("This function must be called before vectoriser")
        self.mean = l2_normalize(vectors).mean(axis=0).astype(np.float32)

    def add(self, ids: list[str], vectors: np.ndarray, metadata: dict[str, dict] | None = None) -> None:
        ids = [str(a) for a in ids]
        vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        if vectors.shape != (len(ids), self.dim):
            raise ValueError(f"vectors {vectors.shape}, expected ({len(ids)}, {self.dim})")
        if len(set(ids)) != len(ids) or set(ids) & set(self.ids):
            raise ValueError("duplicated author_id")
        self.index.add(self._prepare(vectors))
        self.ids.extend(ids)
        if metadata:
            self.metadata.update(metadata)
        self._vectors = self._pos = None

    def search(self, queries: np.ndarray, k: int) -> list[list[tuple[str, float]]]:
        if len(self) == 0:
            raise RuntimeError("Empty DB")
        q = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        if q.shape[1] != self.dim:
            raise ValueError(f"Query dimension: {q.shape[1]}. DB dimension: {self.dim}: "
                             f"Are you using ({self.model}) for indexing too?")
        k = max(1, min(k, len(self)))
        scores, idx = self.index.search(self._prepare(q), k)
        return [[(self.ids[j], float(s)) for j, s in zip(row_i, row_s) if j >= 0]
                for row_i, row_s in zip(idx, scores)]

    def get_vectors(self, ids: list[str]) -> np.ndarray:
        if self._vectors is None:
            self._vectors = self.index.reconstruct_n(0, self.index.ntotal)
            self._pos = {a: i for i, a in enumerate(self.ids)}
        return self._vectors[[self._pos[str(a)] for a in ids]]

    def get_metadata(self, ids: list[str]) -> list[dict]:
        return [self.metadata.get(str(a), {}) for a in ids]

    def __len__(self) -> int:
        return self.index.ntotal

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_dir / "index.faiss"))
        (out_dir / "ids.json").write_text(json.dumps(self.ids))
        (out_dir / "metadata.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False, default=_json_default))
        (out_dir / "config.json").write_text(json.dumps(
            {"dim": self.dim, "model": self.model, "metric": "cosine", "n": len(self),
             "centered": self.mean is not None}, indent=2))
        mean_path = out_dir / "mean.npy"
        if self.mean is not None:
            np.save(mean_path, self.mean)
        elif mean_path.exists():
            mean_path.unlink()

    @classmethod
    def load(cls, db_dir: Path) -> "VectorDB":
        db_dir = Path(db_dir)
        cfg = json.loads((db_dir / "config.json").read_text())
        db = cls(cfg["dim"], cfg.get("model", ""))
        db.index = faiss.read_index(str(db_dir / "index.faiss"))
        db.ids = json.loads((db_dir / "ids.json").read_text())
        db.metadata = json.loads((db_dir / "metadata.json").read_text())
        if cfg.get("centered"):
            db.mean = np.load(db_dir / "mean.npy")
        return db


def attach_labels(ids: list[str], metadata: dict[str, dict], labels_path: Path) -> int:
    lab = pd.read_csv(labels_path, dtype={"author_id": str})
    if "author_id" not in lab.columns:
        raise KeyError(f"{Path(labels_path).name}: column 'author_id' not found ({list(lab.columns)})")
    rows = lab.drop_duplicates("author_id").set_index("author_id").to_dict(orient="index")
    missing = 0
    for a in ids:
        row = rows.get(a)
        if row is None:
            missing += 1
            continue
        metadata[a].update({k: v for k, v in row.items() if pd.notna(v)})
    return missing


def verify(db: VectorDB, raw: np.ndarray, n: int = 5) -> None:
    n = min(n, len(db))
    for i, res in enumerate(db.search(raw[:n], k=1)):
        if res[0][1] < 0.999:
            raise RuntimeError(f"Consistency failed on {db.ids[i]}: cosine con se stesso = {res[0][1]:.4f}")
    log.info("Verifica OK (self-retrieval on %d authors)", n)


def build(embeddings_path: Path, out_dir: Path, labels_path: Path | None = None,
          center: bool = False, check: bool = True) -> VectorDB:
    ids, emb, extra = load_embeddings(embeddings_path)
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(ids):
        raise ValueError(f"embeddings {emb.shape} are not coherent with {len(ids)} author_id")
    log.info("%d authors, dim %d, model %s", len(ids), emb.shape[1], extra["model"] or "?")

    keep = ~pd.Index(ids).duplicated(keep="first")
    n_dup = int((~keep).sum())
    finite = np.isfinite(emb).all(axis=1)
    nonzero = np.linalg.norm(np.nan_to_num(emb), axis=1) > 0
    bad = int((~(finite & nonzero)).sum())
    keep &= finite & nonzero
    if n_dup:
        log.warning("%d duplicates (first one kept)", n_dup)
    if bad:
        log.warning("%d null vectors (discarded)", bad)
    if not keep.any():
        raise RuntimeError("No valid vectors")
    if not keep.all():
        ids = [a for a, k in zip(ids, keep) if k]
        emb = emb[keep]
        extra = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in extra.items()}

    metadata = {a: {"n_comments": int(nc), "n_chunks": int(nch), "n_tokens": int(nt)}
                for a, nc, nch, nt in zip(ids, extra["n_comments"], extra["n_chunks"], extra["n_tokens"])}

    if labels_path:
        missing = attach_labels(ids, metadata, labels_path)
        if missing:
            log.warning("%d/%d unlabelled authors in %s", missing, len(ids), Path(labels_path).name)
        if MBTI_COL in next(iter(metadata.values()), {}) or any(MBTI_COL in m for m in metadata.values()):
            dist = Counter(m[MBTI_COL] for m in metadata.values() if MBTI_COL in m)
            log.info("MBTI Distribution (%d authors): %s", sum(dist.values()),
                     dict(dist.most_common()))
        n_bf = sum(all(c in m for c in BIG_FIVE_COLS) for m in metadata.values())
        log.info("Big Five authors: %d", n_bf)
    else:
        log.warning("No label file")

    db = VectorDB(emb.shape[1], extra["model"])
    if center:
        db.fit_center(emb)
        log.info("Centering is active")
    db.add(ids, emb, metadata)
    if check:
        verify(db, emb)
    db.save(out_dir)
    log.info("Vector DB of %d authors (dim %d) saved in %s", len(db), db.dim, out_dir)
    return db


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embeddings", type=Path, required=True, help=".npz")
    p.add_argument("--out-dir", type=Path, help="default: vector_db/<.npz>")
    p.add_argument("--labels", type=Path, help="CSV *_labels.csv")
    p.add_argument("--center", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    a = p.parse_args()
    build(a.embeddings, a.out_dir or Path("vector_db") / a.embeddings.stem, a.labels,
          a.center, not a.no_verify)
