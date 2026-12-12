from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="llama3.2:3b", temperature=0)

PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I couldn't find this in the documents."
Keep the answer clear and concise.

Context:
{context}

Question: {question}

Answer:"""


def answer(db, question, k=4):
    """Retrieve the top-k chunks and generate an answer from them."""
    hits = db.similarity_search(question, k=k)
    context = "\n\n".join(h.page_content for h in hits)
    reply = llm.invoke(PROMPT.format(context=context, question=question))
    sources = sorted({h.metadata.get("source", "unknown") for h in hits})
    return reply.strip(), sources, hits