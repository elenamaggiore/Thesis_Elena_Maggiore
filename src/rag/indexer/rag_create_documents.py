"""
This code creates documents (word lists) of words for each author, that
will be the input for the lexical search BM25. 

It creates a single file for each dataset, big_five, mbti, test.

Words are lowercased and urls/users are removed. One can remove stop
words with --stopwords and remove type mentions with --drop-types.

Output is a json containing an author for each row, and the list of tokens.
This output is read by bm25 during lexical search.

"""
from __future__ import annotations
import argparse
import json
import logging
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
import numpy as np
import pandas as pd
from .rag_preprocessing import TYPE_TOKEN, URL_TOKEN, USER_TOKEN
log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_PLACEHOLDER_RE = re.compile(
    rf"\b{re.escape(URL_TOKEN)}\b|{re.escape(USER_TOKEN)}\b|\b{re.escape(TYPE_TOKEN)}\b")
_MBTI_TOKEN_RE = re.compile(r"^[ei][ns][tf][jp](?:'?s)?$")


def tokenize(text: str, stopwords: frozenset[str] | None = None, min_len: int = 1,
             drop_types: bool = False) -> list[str]:
    text = _PLACEHOLDER_RE.sub(" ", text)
    text = text.lower().replace("’", "'")
    tokens = _TOKEN_RE.findall(text)
    return [t for t in tokens
            if len(t) >= min_len
            and (stopwords is None or t not in stopwords)
            and not (drop_types and _MBTI_TOKEN_RE.match(t))]


def iter_documents(df: pd.DataFrame, stopwords: frozenset[str] | None = None, min_len: int = 1,
                   drop_types: bool = False) -> Iterator[tuple[str, list[str]]]:
    n_empty = 0
    for author, texts in df.groupby("author_id", sort=False)["text"]:
        tokens: list[str] = []
        for t in texts:
            tokens.extend(tokenize(t, stopwords, min_len, drop_types))
        if tokens:
            yield str(author), tokens
        else:
            n_empty += 1
    if n_empty:
        log.warning("%d authors were discarded (empty after cleaning)", n_empty)


def create_documents(df: pd.DataFrame, stopwords: frozenset[str] | None = None, min_len: int = 1,
                     drop_types: bool = False) -> dict[str, list[str]]:
    return dict(iter_documents(df, stopwords, min_len, drop_types))


def save_documents(docs: dict[str, list[str]] | Iterable[tuple[str, list[str]]],
                   path: Path) -> list[int]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs = docs.items() if isinstance(docs, dict) else docs
    tmp = path.with_name(path.name + ".tmp")
    lengths: list[int] = []
    with tmp.open("w", encoding="utf-8") as f:
        for author, tokens in pairs:
            f.write(json.dumps({"author_id": author, "tokens": tokens}, ensure_ascii=False) + "\n")
            lengths.append(len(tokens))
    os.replace(tmp, path)
    return lengths


def load_documents(path: Path) -> dict[str, list[str]]:
    with Path(path).open(encoding="utf-8") as f:
        rows = (json.loads(line) for line in f)
        return {r["author_id"]: r["tokens"] for r in rows}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="CSV preprocessed (*_comments.csv)")
    p.add_argument("--output", type=Path, help="default: data/documents/{nome}_bm25.jsonl")
    p.add_argument("--stopwords", action="store_true")
    p.add_argument("--min-len", type=int, default=1)
    p.add_argument("--drop-types", action="store_true")
    a = p.parse_args()

    sw = None
    if a.stopwords:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        sw = frozenset(ENGLISH_STOP_WORDS)

    df = pd.read_csv(a.input, dtype={"author_id": str}).dropna(subset=["text"])
    n_authors = df["author_id"].nunique()
    out = a.output or Path("data/documents") / f"{a.input.stem.replace('_comments', '')}_bm25.jsonl"
    lengths = save_documents(iter_documents(df, sw, a.min_len, a.drop_types), out)
    if not lengths:
        raise RuntimeError("WARNING: No documents were created")
    log.info("%d/%d authors saved in %s | average of %.0f tokens per author, median %.0f, min %d, max %d",
             len(lengths), n_authors, out, np.mean(lengths), np.median(lengths),
             min(lengths), max(lengths))
