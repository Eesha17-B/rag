import streamlit as st
from src.embedder import load_index
from src.generator import answer

NOT_FOUND = "I couldn't find this in the documents."

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📄")
st.title("📄 Document Q&A Assistant")
st.caption("Ask questions about your documents. Answers come only from the documents.")


@st.cache_resource
def get_db():
    return load_index()


db = get_db()

with st.sidebar:
    st.header("Settings")
    k = st.slider("Chunks to retrieve (k)", 1, 8, 4)
    show_chunks = st.checkbox("Show retrieved chunks", value=False)
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

if "history" not in st.session_state:
    st.session_state.history = []

# Show previous messages
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            st.caption("📚 Sources: " + ", ".join(msg["sources"]))

# New question
if question := st.chat_input("Ask a question about the documents"):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and thinking..."):
            reply, sources, hits = answer(db, question, k=k)

        st.write(reply)

        found = NOT_FOUND not in reply
        clean_sources = [s.replace("\\", "/") for s in sources] if found else []
        if clean_sources:
            st.caption("📚 Sources: " + ", ".join(clean_sources))

        if show_chunks:
            with st.expander("Retrieved chunks"):
                for i, h in enumerate(hits, 1):
                    st.markdown(f"**Chunk {i}** · `{h.metadata.get('source')}`")
                    st.write(h.page_content)

    st.session_state.history.append(
        {"role": "assistant", "content": reply, "sources": clean_sources}
    )