"""
Prova end-to-end su dati finti con un encoder minuscolo (CPU, nessun download):
    python test_hybrid.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

import hybrid

tmp = Path(tempfile.mkdtemp())
words = "alpha beta gamma delta think feel logic love plan go".split()
enc = tmp / "tiny"
enc.mkdir()
(tmp / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words))

BertTokenizerFast(vocab_file=str(tmp / "vocab.txt")).save_pretrained(enc)
BertModel(BertConfig(vocab_size=len(words) + 5, hidden_size=32, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=64)).save_pretrained(enc)

# il padding non deve cambiare l'output; un chunk piu' corto del kernel non deve rompere
cfg = hybrid.HybridConfig(encoder=str(enc), n_filters=4)
head = hybrid.HybridHead(8, cfg).eval()
h, lex = torch.randn(1, 6, 8), torch.zeros(1, 1)
a = head(h, torch.ones(1, 6, dtype=torch.long), lex)
h_pad = torch.cat([h, torch.randn(1, 5, 8) * 50], 1)
mask = torch.cat([torch.ones(1, 6), torch.zeros(1, 5)], 1).long()
assert torch.allclose(a, head(h_pad, mask, lex), atol=1e-5), "il padding influenza l'output"
assert torch.isfinite(head(h[:, :3], torch.ones(1, 3, dtype=torch.long), lex)).all()

rng = np.random.default_rng(0)
def frame(prefix, n):
    rows = []
    for i in range(n):
        y = i % 2
        pool = words[:6] if y else words[4:]
        comments = [" ".join(rng.choice(pool, 8)) for _ in range(3)]
        rows.append({"author": f"{prefix}{i}", "text": " ||| ".join(comments), "thinking": y})
    return pd.DataFrame(rows)

data = tmp / "data"
for masking in ("none", "full"):
    d = data / masking / "mbti" / "thinking" / "no_oversampling"
    d.mkdir(parents=True)
    frame("tr", 40).to_csv(d / "train.csv", index=False)
    frame("va", 16).to_csv(d / "val.csv", index=False)

def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)

common = ["--data_root", data, "--datasets", "mbti", "--targets", "thinking",
          "--encoder", enc, "--epochs", "2", "--micro_batch", "4"]
run("run_hybrid_all.py", *common, "--out_root", tmp / "full_model")
run("run_hybrid_all.py", *common, "--out_root", tmp / "full_model")            # salta
run("run_hybrid_all.py", *common, "--out_root", tmp / "nolex", "--no_lex")
run("compare_hybrid.py", "--hybrid", tmp / "full_model", "--nolex", tmp / "nolex",
    "--n_boot", "50", "--out", tmp / "cmp.csv")
model_dir = tmp / "full_model/full/mbti/thinking/no_oversampling"
run("predict_hybrid.py", "--model_dir", model_dir,
    "--csv", data / "full/mbti/thinking/no_oversampling/val.csv", "--out", tmp / "pred.csv")
assert np.allclose(pd.read_csv(tmp / "pred.csv")["prob"],
                   pd.read_csv(model_dir / "val_probs.csv")["prob"], atol=1e-4)

# interruzione dopo la prima epoca e ripresa: stesso risultato di un run continuo
src = data / "none/mbti/thinking/no_oversampling"
cfg = hybrid.HybridConfig(encoder=str(enc), epochs=2, micro_batch=4)
hybrid.train_hybrid(src / "train.csv", src / "val.csv", "thinking", tmp / "a", cfg)
original = hybrid.save_checkpoint
def stop_after_save(*a, **k):
    original(*a, **k)
    raise KeyboardInterrupt
hybrid.save_checkpoint = stop_after_save
try:
    hybrid.train_hybrid(src / "train.csv", src / "val.csv", "thinking", tmp / "b", cfg)
except KeyboardInterrupt:
    pass
hybrid.save_checkpoint = original
hybrid.train_hybrid(src / "train.csv", src / "val.csv", "thinking", tmp / "b", cfg)
assert np.allclose(pd.read_csv(tmp / "a/val_probs.csv")["prob"],
                   pd.read_csv(tmp / "b/val_probs.csv")["prob"], atol=1e-5)
print("\nTUTTI I TEST SUPERATI")
