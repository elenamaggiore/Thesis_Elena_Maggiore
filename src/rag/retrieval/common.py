"""
Common utilities for retrieval.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np

Results = dict[str, list[tuple[str, float]]]

TASKS = ("mbti", "big_five")


def resolve_db_dir(db_root: Path, task: str, model: str) -> Path:
    db_root = Path(db_root)
    for name in (f"{task}_{model}_vector", f"{task}_{model}", task):
        if (db_root / name / "config.json").exists():
            return db_root / name
    raise FileNotFoundError(
        f"No VectorDB for task '{task}' in {db_root.resolve()} "
        f"'{task}_{model}', '{task}' must contain config.json. ")


def save_results(results: Results, path: Path, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {},
               "results": {q: [[a, float(s)] for a, s in r] for q, r in results.items()}}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_results(path: Path) -> tuple[Results, dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    results = {q: [(a, float(s)) for a, s in r] for q, r in payload["results"].items()}
    return results, payload.get("meta", {})


def normalize(x: np.ndarray, method: str = "minmax") -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or method == "none":
        return x
    if method == "minmax":
        lo, hi = x.min(), x.max()
        return np.ones_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)
    if method == "zscore":
        sd = x.std()
        return np.zeros_like(x) if sd < 1e-12 else (x - x.mean()) / sd
    raise ValueError(f"Unvalid normalisation method")


def sort_desc(pairs: list[tuple[str, float]]) -> list[tuple[str, float]]:
    return sorted(pairs, key=lambda p: p[1], reverse=True)
