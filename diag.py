"""Diagnostica: perché i vicini Big Five (o MBTI) del primo utente non sono utilizzabili.
Uso (dalla radice del progetto):  python diag.py [big_five|mbti]"""
import json, sys, time
from pathlib import Path
from src.rag.indexer.build_vector_db import VectorDB
from src.rag.retrieval.common import resolve_db_dir
from src.rag.generation.llm_generator import extract_labels, load_comments

task = sys.argv[1] if len(sys.argv) > 1 else "big_five"
R = Path(r"C:\Users\37350\Documents\Thesis_data\rag")

db_dir = resolve_db_dir(R / "vector_db", task, "mentalbert")
print("DB caricato dal generatore:", db_dir)
for f in sorted(Path(R / "vector_db").iterdir()):
    print("   cartella", f.name, "| modificata:", time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime)))
print("final_*.json modificato:", time.strftime("%Y-%m-%d %H:%M", time.localtime(
    (R / "retrieval" / f"final_{task}_mentalbert_mmr.json").stat().st_mtime)))

db = VectorDB.load(db_dir)
res = json.loads((R / "retrieval" / f"final_{task}_mentalbert_mmr.json").read_text())["results"]
qid, neigh = next(iter(res.items()))
ids = [a for a, _ in neigh]
com = load_comments(R / "processed" / f"{task}_comments.csv", set(ids))
keys = ["mbti"] if task == "mbti" else ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
print(f"\nutente {qid}: {len(ids)} vicini")
for a in ids:
    m = db.metadata.get(a)
    print(f"  {a!r:25} nel DB: {a in set(db.ids)!s:5} | {({k: (m or {}).get(k) for k in keys})} "
          f"| etichette ok: {extract_labels(task, m or {}) is not None} | commenti: {len(com.get(a, []))}")
