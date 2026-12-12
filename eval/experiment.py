import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_community.vectorstores import FAISS
from src.loader import load_docs
from src.chunker import chunk_docs
from src.embedder import embeddings

df = pd.read_csv("eval/test_set.csv").fillna("")
df = df[df["source_doc"] != "NONE"]
docs = load_docs("data")

results = []
for size, overlap in [(400, 80), (800, 150), (1200, 200)]:
    chunks = chunk_docs(docs, size, overlap)
    db = FAISS.from_documents(chunks, embeddings)
    for k in [2, 4, 6]:
        hits_found = 0
        for _, r in df.iterrows():
            hits = db.similarity_search(r["question"], k=k)
            names = [os.path.basename(h.metadata["source"]) for h in hits]
            hits_found += r["source_doc"] in names
        results.append({
            "chunk_size": size,
            "overlap": overlap,
            "k": k,
            "num_chunks": len(chunks),
            "retrieval_hit_rate": round(hits_found / len(df), 2),
        })
        print(results[-1])

pd.DataFrame(results).to_csv("eval/experiment_results.csv", index=False)
print("Saved to eval/experiment_results.csv")