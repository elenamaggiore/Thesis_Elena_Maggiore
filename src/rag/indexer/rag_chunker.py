"""
This code chunks the text that comes out of preprocessing, so that the
encoder can take it in input (max 512 token, including [CLS] and [SEP]
as special token, so 510 token).

Longer comments are cut into many chunks, that are then recombined in a
single embedding by the encoder. Chunks are not padded.

"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

MAX_LENGTH = 512


@dataclass
class Chunk:
    author_id: str
    comment_id: str
    chunk_idx: int
    input_ids: list[int]


def _windows(ids: list[int], window: int, step: int) -> list[list[int]]:
    if not ids:
        return []
    out = []
    for start in range(0, len(ids), step):
        out.append(ids[start:start + window])
        if start + window >= len(ids):
            break
    return out


def chunk_texts(texts: list[str], tokenizer, max_length: int = MAX_LENGTH,
                stride: int = 0) -> list[list[list[int]]]:
    n_special = tokenizer.num_special_tokens_to_add(pair=False)
    window = max_length - n_special
    if not 0 <= stride < window:
        raise ValueError(f"stride dmust be in [0, {window - 1}]")
    step = window - stride

    all_ids = tokenizer(texts, add_special_tokens=False, truncation=False,
                        verbose=False)["input_ids"]
    
    result = []
    for ids in all_ids:
        chunks = [tokenizer.build_inputs_with_special_tokens(w) for w in _windows(ids, window, step)]
        assert all(len(c) <= max_length for c in chunks)
        result.append(chunks)
    return result


def chunk_dataframe(df: pd.DataFrame, tokenizer, max_length: int = MAX_LENGTH, stride: int = 0,
                    batch_size: int = 1000, show_progress: bool = True) -> list[Chunk]:
    chunks: list[Chunk] = []
    starts = range(0, len(df), batch_size)
    if show_progress and tqdm is not None:
        starts = tqdm(starts, desc="Chunking", unit="batch")

    for s in starts:
        part = df.iloc[s:s + batch_size]
        per_text = chunk_texts(part["text"].tolist(), tokenizer, max_length, stride)
        for (author, cid), text_chunks in zip(zip(part["author_id"], part["comment_id"]), per_text):
            for i, ids in enumerate(text_chunks):
                chunks.append(Chunk(str(author), str(cid), i, ids))
    return chunks


if __name__ == "__main__":
    import argparse
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bert-base-uncased")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    out = chunk_texts(["hello world", "word " * 1200], tok)
    print([[len(c) for c in chs] for chs in out])
