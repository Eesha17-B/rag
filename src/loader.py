import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def load_docs(folder="data"):
    """Load every .txt and .pdf file in the folder."""
    docs = []
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        if fname.endswith(".pdf"):
            loader = PyPDFLoader(path)
        elif fname.endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")
        else:
            continue
        docs.extend(loader.load())  # each doc keeps its source file in metadata
    return docs