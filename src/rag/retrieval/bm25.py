"""
This code performs lexical retrieval through BM25.

Each author is represented by one document, which is a list of tokens (output
of rag_create_document.py). The document of the author that's being tested
is considered the query.

BM25 is implemented through sparse matrices, its weights are calculated as
idf * tf saturation * length normalisation and only computed once per corpus.
This way entire documents can be processed fast.

If parameter query_tf is set to raw (default is log, each term is weighted
1+ln(tf)), most frequent words dominate the ranking.
Retrieval is done twice per author, once based on MBTI and once based on
Big Five.
"""
from __future__ import annotations
import argparse
import json
import logging
import math
from collections import Counter
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from ..indexer.rag_create_documents import load_documents
from .common import TASKS, Results, save_results
log = logging.getLogger(__name__)

class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75, query_tf: str = "log"):
        if query_tf not in ("binary", "log", "raw"):
            raise ValueError("query_tf must be one in 'binary', 'log' or 'raw'")
        self.k1, self.b, self.query_tf = k1, b, query_tf
        self.ids: list[str] = []
        self.vocab: dict[str, int] = {}
        self.weights: sp.csr_matrix | None = None

    def fit(self, docs: dict[str, list[str]]) -> "BM25Index":
        self.ids = list(docs)
        vocab: dict[str, int] = {}
        indptr, indices, data = [0], [], []
        lengths = np.zeros(len(self.ids), dtype=np.float64)
        for i, tokens in enumerate(docs.values()):
            lengths[i] = len(tokens)
            for t, f in Counter(tokens).items():
                indices.append(vocab.setdefault(t, len(vocab)))
                data.append(f)
            indptr.append(len(indices))
        self.vocab = vocab

        n, v = len(self.ids), len(vocab)
        tf = sp.csr_matrix((np.asarray(data, np.float32), np.asarray(indices, np.int32),
                            np.asarray(indptr, np.int64)), shape=(n, v))
        df = np.bincount(tf.indices, minlength=v)
        idf = np.log1p((n - df + 0.5) / (df + 0.5))
        avgdl = max(lengths.mean(), 1e-9)

        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        norm = self.k1 * (1 - self.b + self.b * lengths[rows] / avgdl)
        w = tf.copy()
        w.data = (tf.data * (self.k1 + 1) / (tf.data + norm) * idf[tf.indices]).astype(np.float32)
        self.weights = w.tocsr()
        log.info("BM25 on %d authors, %d terms, %.1f M non-zero",
                 n, v, self.weights.nnz / 1e6)
        return self

    def _qweight(self, f: int) -> float:
        if self.query_tf == "binary":
            return 1.0
        return float(f) if self.query_tf == "raw" else 1.0 + math.log(f)

    def _query_matrix(self, queries: list[list[str]]) -> sp.csr_matrix:
        indptr, indices, data = [0], [], []
        for tokens in queries:
            for t, f in Counter(t for t in tokens if t in self.vocab).items():
                indices.append(self.vocab[t])
                data.append(self._qweight(f))
            indptr.append(len(indices))
        return sp.csr_matrix((np.asarray(data, np.float32), np.asarray(indices, np.int32),
                              np.asarray(indptr, np.int64)),
                             shape=(len(queries), len(self.vocab)))

    def scores(self, queries: list[list[str]]) -> np.ndarray:
        q = self._query_matrix(queries)
        return (self.weights @ q.T).toarray().T

    def search(self, queries: dict[str, list[str]], k: int = 100, chunk: int = 64) -> Results:
        if self.weights is None:
            raise RuntimeError("Index is not built")
        k = max(1, min(k, len(self.ids)))
        items = list(queries.items())
        out: Results = {}
        for s in range(0, len(items), chunk):
            part = items[s:s + chunk]
            sc = self.scores([toks for _, toks in part])
            for (qid, _), row in zip(part, sc):
                idx = np.argpartition(-row, k - 1)[:k]
                idx = idx[np.argsort(-row[idx])]
                out[qid] = [(self.ids[j], float(row[j])) for j in idx if row[j] > 0]
        return out

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sp.save_npz(out_dir / "weights.npz", self.weights)
        (out_dir / "ids.json").write_text(json.dumps(self.ids))
        (out_dir / "vocab.json").write_text(json.dumps(self.vocab, ensure_ascii=False))
        (out_dir / "config.json").write_text(json.dumps(
            {"k1": self.k1, "b": self.b, "query_tf": self.query_tf, "n": len(self.ids)}, indent=2))

    @classmethod
    def load(cls, in_dir: Path, query_tf: str | None = None) -> "BM25Index":
        in_dir = Path(in_dir)
        cfg = json.loads((in_dir / "config.json").read_text())
        idx = cls(cfg["k1"], cfg["b"], query_tf or cfg["query_tf"])
        idx.weights = sp.load_npz(in_dir / "weights.npz").tocsr()
        idx.ids = json.loads((in_dir / "ids.json").read_text())
        idx.vocab = json.loads((in_dir / "vocab.json").read_text())
        return idx


def run(task: str, k: int, k1: float, b: float, query_tf: str, docs_dir: Path, index_root: Path,
        out_dir: Path, rebuild: bool = False, queries_path: Path | None = None) -> Path:
    index_dir = Path(index_root) / task
    cfg_ok = False
    if index_dir.exists() and not rebuild:
        cfg = json.loads((index_dir / "config.json").read_text())
        cfg_ok = (cfg["k1"], cfg["b"]) == (k1, b)
        if not cfg_ok:
            log.info("[%s] k1/b indexer differ drom the saved index.", task)
    if cfg_ok:
        index = BM25Index.load(index_dir, query_tf)
        log.info("[%s] indice caricato da %s", task, index_dir)
    else:
        docs = load_documents(Path(docs_dir) / f"{task}_bm25.jsonl")
        index = BM25Index(k1, b, query_tf).fit(docs)
        index.save(index_dir)

    q_path = queries_path or Path(docs_dir) / "test_bm25.jsonl"
    queries = load_documents(q_path)
    log.info("[%s] %d query da %s", task, len(queries), q_path)

    results = index.search(queries, k)
    out = Path(out_dir) / f"bm25_{task}.json"
    save_results(results, out, {"method": "bm25", "task": task, "k": k, "k1": k1, "b": b,
                                "query_tf": query_tf})
    log.info("[%s] salvato %s", task, out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=[*TASKS, "both"], default="both")
    p.add_argument("--k", type=int, default=300)
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--query-tf", choices=["binary", "log", "raw"], default="log")
    p.add_argument("--docs-dir", type=Path, default=Path("data/documents"))
    p.add_argument("--index-root", type=Path, default=Path("bm25_index"))
    p.add_argument("--queries", type=Path, help="default: <docs-dir>/test_bm25.jsonl")
    p.add_argument("--out-dir", type=Path, default=Path("data/retrieval"))
    p.add_argument("--rebuild", action="store_true", help="recreate index")
    a = p.parse_args()

    for t in (TASKS if a.task == "both" else (a.task,)):
        run(t, a.k, a.k1, a.b, a.query_tf, a.docs_dir, a.index_root, a.out_dir, a.rebuild, a.queries)
