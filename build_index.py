from src.loader import load_docs
from src.chunker import chunk_docs
from src.embedder import build_index

docs = load_docs("data")
chunks = chunk_docs(docs)
print(f"{len(docs)} documents -> {len(chunks)} chunks")

build_index(chunks)
print("Index saved to faiss_index/")