import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embedder import load_index
from src.generator import answer

NOT_FOUND = "I couldn't find this in the documents."
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4

db = load_index()
df = pd.read_csv("eval/test_set.csv").fillna("")
rows = []

for _, r in df.iterrows():
    reply, sources, hits = answer(db, r["question"], k=K)
    retrieved = [os.path.basename(h.metadata.get("source", "")) for h in hits]

    if r["source_doc"] == "NONE":
        retrieval_hit = None
        correct = NOT_FOUND.lower() in reply.lower()
    else:
        retrieval_hit = r["source_doc"] in retrieved
        kws = [k.strip().lower() for k in r["keywords"].split(";") if k.strip()]
        found = sum(k in reply.lower() for k in kws)
        correct = (found / len(kws)) >= 0.5 if kws else False

    rows.append({
        "question": r["question"],
        "expected": r["expected_answer"],
        "answer": reply,
        "expected_source": r["source_doc"],
        "retrieved_sources": ", ".join(sorted(set(retrieved))),
        "retrieval_hit": retrieval_hit,
        "auto_correct": correct,
        "manual_grade": "",   # fill in later: Correct / Partial / Wrong
    })
    print(f"{'OK ' if correct else 'BAD'} | {r['question']}")

res = pd.DataFrame(rows)
res.to_csv("eval/results.csv", index=False)

in_docs = res[res["expected_source"] != "NONE"]
refusal = res[res["expected_source"] == "NONE"]

print(f"\n=== Results (k={K}) ===")
print(f"Retrieval hit rate : {in_docs['retrieval_hit'].mean():.0%}")
print(f"Answer accuracy    : {in_docs['auto_correct'].mean():.0%}")
print(f"Correct refusals   : {refusal['auto_correct'].mean():.0%}")
print("Saved to eval/results.csv")