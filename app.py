import os
import streamlit as st
from src.embedder import load_index
from src.generator import answer

NOT_FOUND = "I couldn't find this in the documents."

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📄", layout="centered")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .hero {
        background: linear-gradient(135deg, #5B4BDB 0%, #8E7CF3 100%);
        padding: 1.6rem 1.8rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {margin: 0; font-size: 1.9rem; color: white;}
    .hero p {margin: 0.4rem 0 0 0; opacity: 0.92; font-size: 0.98rem;}
    .chip {
        display: inline-block;
        background: #EDEAFF;
        color: #3B2FB0;
        border-radius: 999px;
        padding: 0.18rem 0.75rem;
        margin: 0.35rem 0.4rem 0 0;
        font-size: 0.82rem;
        font-weight: 500;
    }
    .stChatMessage {border-radius: 14px;}
    section[data-testid="stSidebar"] {border-right: 1px solid #E6E2FA;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Helpers ----------
def pretty(path):
    name = os.path.splitext(os.path.basename(path))[0]
    return name.replace("_", " ").title()


def chips(sources):
    return "".join(f'<span class="chip">📚 {pretty(s)}</span>' for s in sources)


@st.cache_resource
def get_db():
    return load_index()


db = get_db()

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>📄 Document Q&A Assistant</h1>
        <p>Ask a question and get an answer grounded in your documents, with the sources shown.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    k = st.slider("Chunks to retrieve (k)", 1, 8, 4)
    show_chunks = st.checkbox("Show retrieved chunks", value=False)

    st.divider()
    st.subheader("📊 Knowledge base")
    try:
        docs = {
            os.path.basename(d.metadata.get("source", ""))
            for d in db.docstore._dict.values()
        }
        c1, c2 = st.columns(2)
        c1.metric("Documents", len(docs))
        c2.metric("Chunks", db.index.ntotal)
        with st.expander("View documents"):
            for name in sorted(docs):
                st.write("•", pretty(name))
    except Exception:
        st.caption("Index details unavailable.")

    st.divider()
    st.caption("Model: Llama 3.2 (3B) via Ollama")
    st.caption("Embeddings: all-MiniLM-L6-v2 · Vector store: FAISS")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ---------- State ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- Get the new question (typed or from an example button) ----------
question = st.chat_input("Ask a question about the documents...")
if "pending" in st.session_state:
    question = st.session_state.pop("pending")

# ---------- Example questions (only on an empty chat) ----------
if not st.session_state.history and not question:
    st.markdown("##### 💡 Try one of these")
    examples = [
        "What is machine learning?",
        "What is the Turing test?",
        "Who coined the term machine learning?",
    ]
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex, use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

# ---------- Chat history ----------
for msg in st.session_state.history:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        st.write(msg["content"])
        if msg.get("sources"):
            st.markdown(chips(msg["sources"]), unsafe_allow_html=True)

# ---------- New question ----------
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.write(question)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching documents and thinking..."):
            reply, sources, hits = answer(db, question, k=k)

        st.write(reply)

        found = NOT_FOUND not in reply
        shown_sources = sources if found else []
        if shown_sources:
            st.markdown(chips(shown_sources), unsafe_allow_html=True)

        if show_chunks:
            with st.expander("🔎 Retrieved chunks"):
                for i, h in enumerate(hits, 1):
                    st.markdown(f"**Chunk {i}** · `{pretty(h.metadata.get('source', ''))}`")
                    st.write(h.page_content)

    st.session_state.history.append(
        {"role": "assistant", "content": reply, "sources": shown_sources}
    )