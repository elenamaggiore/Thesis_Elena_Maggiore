from pathlib import Path
import pandas as pd
from metrics import binary_metrics, select_threshold

ROOT = Path("/mnt/sdb/modellimelo/Models_roberta_s11")

rows = []
for f in sorted(ROOT.glob("*/*/*/no_oversampling/val_probs.csv")):
    masking, dataset, target = f.relative_to(ROOT).parts[:3]
    d = pd.read_csv(f)
    thr, _ = select_threshold(d["label"], d["prob"])
    fixed = binary_metrics(d["label"], d["prob"], 0.5)
    tuned = binary_metrics(d["label"], d["prob"], thr)
    rows.append({
        "masking": masking, "dataset": dataset, "target": target,
        "threshold": thr, "auc": tuned["auc"], "ba_05": fixed["balanced_accuracy"],
        **{k: tuned[k] for k in ("balanced_accuracy", "mcc", "macro_f1", "accuracy")},
    })

res = pd.DataFrame(rows)
print(len(res), "modelli trovati (attesi: 36)")
res.to_csv(ROOT / "val_tuned_thresholds.csv", index=False)

ba = res.pivot(index="target", columns="masking", values="balanced_accuracy")
print(ba.round(3))
for name, g in res.groupby("dataset"):
    print(name, g.groupby("masking")["balanced_accuracy"].mean().round(3).to_dict())
print("totale", res.groupby("masking")["balanced_accuracy"].mean().round(3).to_dict())
