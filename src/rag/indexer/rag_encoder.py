
"""
Encoder for MentalBERT, PsychBERT and Qwen3-Embedding.

Creates embeddings for chunks, aggregates them into comments and
then aggregates comments into author documents.

Qwen3 uses last-token pooling and L2-normalized chunk embeddings.
Document embeddings are not normalized; normalization can be
performed during VectorDB construction.

Authors are processed in batches and intermediate results are
written to disk to limit RAM consumption.

Output is a .npz file.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer

from .rag_chunker import Chunk, chunk_dataframe

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


log = logging.getLogger(__name__)


MODEL_NAMES = {
    "mentalbert": "mental/mental-bert-base-uncased",
    "psychbert": "mnaylor/psychbert-cased",
    "qwen3": "Qwen/Qwen3-Embedding-0.6B",
}

DEFAULT_FLUSH_COMMENTS = 20000


@dataclass
class AuthorDocument:
    author_id: str
    embedding: np.ndarray
    n_comments: int
    n_chunks: int
    n_tokens: int


def save_arrays(
    path: Path,
    author_ids,
    embeddings,
    n_comments,
    n_chunks,
    n_tokens,
    model_name: str = "",
) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_name(path.stem + ".tmp.npz")

    np.savez(
        tmp,
        author_ids=np.asarray(author_ids, dtype=str),
        embeddings=np.asarray(embeddings, dtype=np.float32),
        n_comments=np.asarray(n_comments, dtype=np.int64),
        n_chunks=np.asarray(n_chunks, dtype=np.int64),
        n_tokens=np.asarray(n_tokens, dtype=np.int64),
        model=np.array(model_name),
    )

    os.replace(tmp, path)


def save_documents(
    docs: list[AuthorDocument],
    path: Path,
    model_name: str = "",
    dim: int = 1024,
) -> None:

    emb = (
        np.stack([d.embedding for d in docs])
        if docs
        else np.zeros((0, dim), np.float32)
    )

    save_arrays(
        path,
        [d.author_id for d in docs],
        emb,
        [d.n_comments for d in docs],
        [d.n_chunks for d in docs],
        [d.n_tokens for d in docs],
        model_name,
    )


def load_documents(path: Path) -> tuple[list[str], np.ndarray, dict]:

    z = np.load(path, allow_pickle=False)

    extra = {
        k: z[k]
        for k in ("n_comments", "n_chunks", "n_tokens")
    }

    extra["model"] = str(z["model"])

    return z["author_ids"].tolist(), z["embeddings"], extra


def _make_groups(
    df: pd.DataFrame,
    flush_comments: int,
) -> list[tuple[int, int]]:

    counts = df.groupby("author_id", sort=False).size().to_numpy()

    groups = []
    start = 0
    acc = 0

    for c in counts:

        if acc > 0 and acc + c > flush_comments:
            groups.append((start, start + acc))
            start += acc
            acc = 0

        acc += int(c)

    if acc:
        groups.append((start, start + acc))

    return groups


class PersonalityEncoder:

    def __init__(
        self,
        model: str = "mentalbert",
        device: str | None = None,
        pooling: str = "mean",
        aggregation: str = "mean",
        batch_size: int = 32,
        max_length: int = 512,
        stride: int = 0,
    ):

        if pooling not in ("mean", "cls", "last_token"):
            raise ValueError(
                "pooling must be 'mean', 'cls' or 'last_token'"
            )

        if aggregation not in ("mean", "token_weighted"):
            raise ValueError(
                "aggregation must be 'mean' or 'token_weighted'"
            )

        self.model_key = model

        self.model_name = MODEL_NAMES.get(model, model)

        self.is_qwen3 = "Qwen3-Embedding" in self.model_name

        if self.is_qwen3 and pooling != "last_token":
            log.info(
                "Qwen3 requires last-token pooling. "
                "Overriding pooling=%s.",
                pooling,
            )
            pooling = "last_token"

        self.pooling = pooling
        self.aggregation = aggregation

        self.batch_size = batch_size
        self.max_length = max_length
        self.stride = stride

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        log.info(
            "Loading %s on %s",
            self.model_name,
            self.device,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            padding_side="left" if self.is_qwen3 else "right",
        )

        self.model = AutoModel.from_pretrained(
            self.model_name,
        ).to(self.device).eval()

        if self.device == "cuda":
            self.model.half()

        self.dim = self.model.config.hidden_size

        log.info(
            "Embedding dimension: %d",
            self.dim,
        )

    @torch.inference_mode()
    def embed_chunks(
        self,
        chunks: list[Chunk],
        show_progress: bool = True,
    ) -> np.ndarray:

        lengths = np.array([
            len(c.input_ids)
            for c in chunks
        ])

        order = np.argsort(lengths)

        emb = np.zeros(
            (len(chunks), self.dim),
            dtype=np.float32,
        )

        starts = range(
            0,
            len(chunks),
            self.batch_size,
        )

        if show_progress and tqdm is not None:
            starts = tqdm(
                starts,
                desc="Encoding",
                unit="batch",
            )

        for s in starts:

            idx = order[s:s + self.batch_size]

            batch = self.tokenizer.pad(
                {
                    "input_ids": [
                        chunks[i].input_ids
                        for i in idx
                    ]
                },
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.model(**batch)

            hidden = outputs.last_hidden_state.float()

            if self.pooling == "cls":

                pooled = hidden[:, 0]

            elif self.pooling == "last_token":

                # Left padding is used for Qwen3.
                # Therefore the last sequence position
                # corresponds to the last actual token.

                pooled = hidden[:, -1]

            else:

                mask = batch["attention_mask"].unsqueeze(-1).to(
                    hidden.dtype
                )

                pooled = (
                    (hidden * mask).sum(1)
                    / mask.sum(1).clamp(min=1)
                )

            if self.is_qwen3:

                pooled = F.normalize(
                    pooled,
                    p=2,
                    dim=1,
                )

            emb[idx] = pooled.cpu().numpy()

        return emb

    def encode_authors(
        self,
        df: pd.DataFrame,
        show_progress: bool = True,
    ) -> list[AuthorDocument]:

        chunks = chunk_dataframe(
            df,
            self.tokenizer,
            self.max_length,
            self.stride,
            show_progress=show_progress,
        )

        if not chunks:
            return []

        chunk_emb = self.embed_chunks(
            chunks,
            show_progress,
        )

        n_tok = np.array(
            [len(c.input_ids) for c in chunks],
            dtype=np.float64,
        )

        meta = pd.DataFrame({
            "author": [c.author_id for c in chunks],
            "comment": [c.comment_id for c in chunks],
        })

        comment_codes = meta.groupby(
            ["author", "comment"],
            sort=False,
        ).ngroup().to_numpy()

        comment_author = (
            meta.drop_duplicates(
                ["author", "comment"]
            )["author"].to_numpy()
        )

        n_comments_total = len(comment_author)

        comment_emb = np.zeros(
            (n_comments_total, chunk_emb.shape[1]),
            dtype=np.float64,
        )

        np.add.at(
            comment_emb,
            comment_codes,
            chunk_emb * n_tok[:, None],
        )

        comment_tok = np.bincount(
            comment_codes,
            weights=n_tok,
            minlength=n_comments_total,
        )

        comment_emb /= comment_tok[:, None]

        chunks_per_comment = np.bincount(
            comment_codes,
            minlength=n_comments_total,
        )

        author_codes, author_ids = pd.factorize(
            comment_author
        )

        w = (
            comment_tok
            if self.aggregation == "token_weighted"
            else np.ones(n_comments_total)
        )

        author_emb = np.zeros(
            (len(author_ids), comment_emb.shape[1]),
            dtype=np.float64,
        )

        np.add.at(
            author_emb,
            author_codes,
            comment_emb * w[:, None],
        )

        author_w = np.bincount(
            author_codes,
            weights=w,
            minlength=len(author_ids),
        )

        author_emb /= author_w[:, None]

        n_comments = np.bincount(
            author_codes,
            minlength=len(author_ids),
        )

        n_chunks = np.bincount(
            author_codes,
            weights=chunks_per_comment,
            minlength=len(author_ids),
        )

        n_tokens = np.bincount(
            author_codes,
            weights=comment_tok,
            minlength=len(author_ids),
        )

        return [
            AuthorDocument(
                str(a),
                author_emb[i].astype(np.float32),
                int(n_comments[i]),
                int(n_chunks[i]),
                int(n_tokens[i]),
            )
            for i, a in enumerate(author_ids)
        ]

    def _config(
        self,
        df: pd.DataFrame,
        flush_comments: int,
    ) -> dict:

        return {
            "model": self.model_name,
            "pooling": self.pooling,
            "aggregation": self.aggregation,
            "max_length": self.max_length,
            "stride": self.stride,
            "flush_comments": flush_comments,
            "n_comments": int(len(df)),
            "n_authors": int(df["author_id"].nunique()),
            "embedding_dim": self.dim,
            "normalized_chunks": self.is_qwen3,
        }

    def encode_streaming(
        self,
        df: pd.DataFrame,
        ckpt_dir: Path,
        flush_comments: int = DEFAULT_FLUSH_COMMENTS,
        restart: bool = False,
    ) -> tuple[list[str], np.ndarray, dict]:

        df = (
            df.sort_values("author_id", kind="stable")
            .reset_index(drop=True)
        )

        groups = _make_groups(df, flush_comments)

        cfg = self._config(
            df,
            flush_comments,
        )

        if restart and ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)

        ckpt_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        manifest = ckpt_dir / "manifest.json"

        if manifest.exists():

            old = json.loads(
                manifest.read_text()
            )

            if old != cfg:

                diff = {
                    k: (old.get(k), cfg[k])
                    for k in cfg
                    if old.get(k) != cfg[k]
                }

                raise RuntimeError(
                    f"Found checkpoint {ckpt_dir} "
                    f"with different parameters: {diff}. "
                    f"Please restart --restart"
                )

        else:

            manifest.write_text(
                json.dumps(cfg, indent=2)
            )

        def part_path(i):
            return ckpt_dir / f"part_{i:05d}.npz"

        done = [
            i
            for i in range(len(groups))
            if part_path(i).exists()
        ]

        if done:
            log.info(
                "Restarting: %d/%d groups",
                len(done),
                len(groups),
            )

        done_rows = sum(
            groups[i][1] - groups[i][0]
            for i in done
        )

        bar = (
            tqdm(
                total=len(df),
                initial=done_rows,
                desc="Comments",
                unit="comm",
            )
            if tqdm
            else None
        )

        for i, (s, e) in enumerate(groups):

            if part_path(i).exists():
                continue

            docs = self.encode_authors(
                df.iloc[s:e],
                show_progress=False,
            )

            save_documents(
                docs,
                part_path(i),
                self.model_name,
                self.dim,
            )

            del docs

            if bar:
                bar.update(e - s)

        if bar:
            bar.close()

        return self._merge_parts(
            ckpt_dir,
            len(groups),
        )

    def _merge_parts(
        self,
        ckpt_dir: Path,
        n_groups: int,
    ) -> tuple[list[str], np.ndarray, dict]:

        ids = []
        embs = []

        extra = {
            k: []
            for k in (
                "n_comments",
                "n_chunks",
                "n_tokens",
            )
        }

        for i in range(n_groups):

            a, e, x = load_documents(
                ckpt_dir / f"part_{i:05d}.npz"
            )

            ids += a

            embs.append(
                e.reshape(-1, self.dim)
            )

            for k in extra:
                extra[k].append(x[k])

        extra = {
            k: np.concatenate(v)
            for k, v in extra.items()
        }

        extra["model"] = self.model_name

        return (
            ids,
            np.concatenate(embs),
            extra,
        )


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--model", default="mentalbert")
    p.add_argument("--output", type=Path)

    p.add_argument(
        "--pooling",
        choices=["mean", "cls", "last_token"],
        default="mean",
    )

    p.add_argument(
        "--aggregation",
        choices=["mean", "token_weighted"],
        default="mean",
    )

    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--stride", type=int, default=0)
    p.add_argument("--device")
    p.add_argument(
        "--flush-comments",
        type=int,
        default=DEFAULT_FLUSH_COMMENTS,
    )

    p.add_argument(
        "--ckpt-dir",
        type=Path,
        help="default: <output>_parts/",
    )

    p.add_argument("--restart", action="store_true")
    p.add_argument("--keep-parts", action="store_true")

    a = p.parse_args()

    out = a.output or (
        Path("data/embeddings")
        / f"{a.input.stem.replace('_comments', '')}_{a.model}.npz"
    )

    ckpt = a.ckpt_dir or out.with_name(
        out.stem + "_parts"
    )

    df = pd.read_csv(
        a.input,
        dtype={
            "author_id": str,
            "comment_id": str,
        },
    ).dropna(subset=["text"])

    log.info(
        "%d comments, %d authors",
        len(df),
        df["author_id"].nunique(),
    )

    enc = PersonalityEncoder(
        model=a.model,
        device=a.device,
        pooling=a.pooling,
        aggregation=a.aggregation,
        batch_size=a.batch_size,
        max_length=a.max_length,
        stride=a.stride,
    )

    ids, emb, extra = enc.encode_streaming(
        df,
        ckpt,
        a.flush_comments,
        a.restart,
    )

    del df

    save_arrays(
        out,
        ids,
        emb,
        extra["n_comments"],
        extra["n_chunks"],
        extra["n_tokens"],
        enc.model_name,
    )

    log.info(
        "Saved %d documents in %s",
        len(ids),
        out,
    )

    if not a.keep_parts:
        shutil.rmtree(
            ckpt,
            ignore_errors=True,
        )
