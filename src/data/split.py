# Libraries
from __future__ import annotations
import numpy as np
from sklearn.model_selection import train_test_split

# Splitting per class
def stratified_split(y, val_size: float = 0.2, seed: int = 42):
    y = np.asarray(y).astype(int)
    counts = np.bincount(y)
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError(f"Less than 2 samples"
                         f"Counts: {counts.tolist()})")
    return train_test_split(np.arange(len(y)), test_size=val_size, stratify=y, random_state=seed)
