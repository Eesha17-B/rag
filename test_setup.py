from sentence_transformers import SentenceTransformer
import faiss, langchain, streamlit
print("Libraries OK")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding size:", len(model.encode("hello")))
