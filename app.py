import pickle
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from rag_pipeline import ask


# Page configuration:

st.set_page_config(
    page_title="Scientific Paper Q&A",
    layout="wide"
)


# Load models (cached so they only load once)

@st.cache_resource
def load_resources():
    index = faiss.read_index("data/faiss.index")
    with open("data/chunk_meta.pkl", "rb") as f:
        chunks = pickle.load(f)
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, chunks, embed_model


# UI:

st.title("Scientific Paper Q&A")
st.caption("RAG-based question answering over ArXiv papers")

index, chunks, embed_model = load_resources()


# Sidebar — corpus stats
with st.sidebar:
    st.header("Corpus")
    paper_titles = list({c["title"] for c in chunks})
    st.metric("Papers indexed", len(paper_titles))
    st.metric("Total chunks", len(chunks))
    st.divider()
    st.subheader("Papers in corpus")
    for title in sorted(paper_titles)[:15]:
        st.caption(f" {title[:60]}")
    if len(paper_titles) > 15:
        st.caption(f" and {len(paper_titles) - 15} more")


# Main — query input
query = st.text_input(
    "Ask a question about the papers:",
    placeholder="e.g. What methods are used for signal classification?",
)

col1, col2 = st.columns([1, 5])
with col1:
    top_k = st.selectbox("Sources to retrieve", [3, 5, 7], index=1)

if st.button("Ask", type="primary") and query:
    with st.spinner("Retrieving and generating answer:"):
        result = ask(query, index, chunks, embed_model)

    st.divider()

    # Answer
    st.subheader("Answer")
    st.markdown(result["answer"])

    # Sources
    st.divider()
    st.subheader("Retrieved Sources")
    for i, source in enumerate(result["sources"], 1):
        with st.expander(f"[Source {i}] {source['title'][:80]} — score: {source['score']:.3f}"):
            st.caption(source["excerpt"])
