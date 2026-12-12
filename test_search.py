from src.embedder import load_index

db = load_index()
question = "What is machine learning?"   # change to match your topic

results = db.similarity_search(question, k=3)
for i, r in enumerate(results, 1):
    print(f"\n--- Result {i} | {r.metadata['source']} ---")
    print(r.page_content[:300])