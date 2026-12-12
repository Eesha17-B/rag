from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_docs(docs, chunk_size=800, chunk_overlap=150):
    """Split documents into small overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)