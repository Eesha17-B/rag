from src.loader import load_docs
from src.chunker import chunk_docs

docs = load_docs("data")
print("Documents loaded:", len(docs))

chunks = chunk_docs(docs)
print("Chunks created:", len(chunks))

print("\n--- Sample chunk ---")
print(chunks[5].page_content)
print("\nSource:", chunks[5].metadata)