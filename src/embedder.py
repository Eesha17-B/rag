from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

INDEX_PATH = "faiss_index"

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_index(chunks, path=INDEX_PATH):
    """Embed all chunks and save them in a FAISS index."""
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(path)
    return db


def load_index(path=INDEX_PATH):
    """Load a saved FAISS index from disk."""
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)