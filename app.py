"""
Streamlit UI for the Legal/Tax Document Intelligence prototype.

Run with: streamlit run app.py
"""
import time
from pathlib import Path

import streamlit as st

from src.config import DATA_RAW_DIR, TOP_K
from src.ingest import load_documents_from_dir
from src.chunking import chunk_documents
from src.embeddings import get_embedding_provider, TfidfEmbeddingProvider, SemanticEmbeddingProvider
from src.vectorstore import VectorStore
from src.retriever import Retriever
from src.qa_engine import answer_question

st.set_page_config(page_title="Legal & Tax Document Intelligence", page_icon="\u2696\ufe0f", layout="wide")

# --- Minimal, purposeful styling -------------------------------------------------
st.markdown("""
<style>
    html, body, [class*="css"]  { font-family: 'IBM Plex Sans', -apple-system, sans-serif; }
    h1, h2, h3 { font-family: 'IBM Plex Serif', Georgia, serif; letter-spacing: -0.01em; }
    .source-card {
        background: #f7f5f0;
        border-left: 3px solid #7a6a4f;
        border-radius: 4px;
        padding: 10px 14px;
        margin-bottom: 10px;
        font-size: 0.88rem;
        line-height: 1.5;
    }
    .source-meta {
        color: #7a6a4f;
        font-weight: 600;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }
    .mode-pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    .mode-llm { background: #e5f0e8; color: #1f5c3a; }
    .mode-extractive { background: #f0e9d8; color: #7a5b1f; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_store_and_provider():
    """Load the persisted FAISS index + a matching embedding provider.
    Cached across reruns/questions within a session; only recomputed if the
    process restarts or the cache is explicitly cleared."""
    store = VectorStore.load()
    if "semantic" in store.embedding_mode:
        provider = SemanticEmbeddingProvider()
    else:
        provider = TfidfEmbeddingProvider(target_dim=store.dim)
        provider.fit([c.text for c in store.chunks])
    return store, provider


def rebuild_index_from_ui(uploaded_files) -> None:
    """Rebuild the index either from files uploaded through the UI, or from
    whatever is already in data/raw/ if nothing was uploaded."""
    if uploaded_files:
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        for f in uploaded_files:
            dest = DATA_RAW_DIR / f.name
            dest.write_bytes(f.getbuffer())

    docs = load_documents_from_dir(DATA_RAW_DIR)
    chunks = chunk_documents(docs)
    if not chunks:
        raise RuntimeError("No extractable text found in the loaded documents.")

    provider = get_embedding_provider(prefer_semantic=True)
    texts = [c.text for c in chunks]
    provider.fit(texts)
    vectors = provider.encode(texts)

    store = VectorStore(dim=vectors.shape[1], embedding_mode=provider.mode)
    store.add(vectors, chunks)
    store.save()
    st.cache_resource.clear()


# --- Sidebar: corpus management ----------------------------------------------
with st.sidebar:
    st.markdown("### \U0001F4C1 Document corpus")
    st.caption(
        "Comes pre-loaded with 5 sample legal/tax documents (synthetic, for "
        "demo purposes). Upload your own PDFs or .txt files to replace them."
    )

    existing = sorted(DATA_RAW_DIR.glob("*"))
    if existing:
        st.markdown("**Currently in `data/raw/`:**")
        for p in existing:
            st.markdown(f"- {p.name}")

    uploaded = st.file_uploader(
        "Upload PDF or TXT documents", type=["pdf", "txt"], accept_multiple_files=True
    )

    if st.button("\U0001F504 (Re)build index", use_container_width=True):
        with st.spinner("Loading, cleaning, chunking, and embedding documents..."):
            try:
                rebuild_index_from_ui(uploaded)
                st.success("Index built successfully.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed to build index: {exc}")

    st.divider()
    if VectorStore.exists_on_disk():
        try:
            _store_preview = VectorStore.load()
            st.caption(f"**Index status:** {_store_preview.index.ntotal} chunks indexed")
            st.caption(f"**Embedding mode:** {_store_preview.embedding_mode}")
        except Exception:
            st.caption("Index status: present but could not be read.")
    else:
        st.caption("Index status: not built yet -- click **(Re)build index** above.")

    st.divider()
    st.caption(
        "**LLM answer generation:** set `GROQ_API_KEY` (free, no card needed -- "
        "console.groq.com/keys -- currently the most reliable free option), "
        "`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` as an "
        "environment variable to enable generated answers. Without a key, the "
        "app falls back to a transparent extractive mode so it still runs "
        "end-to-end."
    )


# --- Main panel ----------------------------------------------------------------
st.title("\u2696\ufe0f Legal & Tax Document Intelligence")
st.caption(
    "Ask a question in plain language. The system retrieves the most relevant "
    "passages from the loaded documents and answers strictly from them, with "
    "sources shown for every answer."
)

if not VectorStore.exists_on_disk():
    st.warning(
        "No index found yet. Click **(Re)build index** in the sidebar to get started "
        "(the 5 sample documents in `data/raw/` will be used automatically)."
    )
    st.stop()

try:
    store, provider = load_store_and_provider()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the saved index: {exc}")
    st.stop()

retriever = Retriever(provider, store)

col_q, col_k = st.columns([5, 1])
with col_q:
    with st.form(key="question_form", clear_on_submit=False):
        question_input = st.text_input(
            "Your question",
            placeholder="e.g. How much notice is required to terminate the commercial lease?",
            label_visibility="collapsed",
            key="question_text",
        )
        submitted = st.form_submit_button("Ask")
with col_k:
    top_k = st.number_input("Top-k", min_value=1, max_value=10, value=TOP_K, label_visibility="collapsed")

example_questions = [
    "How much notice is required to terminate the commercial lease?",
    "When is the deadline for filing an annual income tax return?",
    "How long do confidentiality obligations survive after the NDA ends?",
    "What happens if a registered person files their sales tax return late?",
    "What is the probation period for a new employee, and what notice applies during it?",
]
st.caption("Try one of these, or type your own question above and click **Ask**:")
example_cols = st.columns(len(example_questions))
clicked_example = None
for c, q in zip(example_cols, example_questions):
    with c:
        if st.button(q, use_container_width=True, key=f"ex_{q}"):
            clicked_example = q

# Using an explicit form + submit button (rather than reacting to every
# keystroke in a plain text_input) avoids a subtle Streamlit timing bug: a
# bare text_input reruns the whole script on every change event, and on some
# browsers a pasted value's rerun can race with a stale prior render, causing
# the previous question's answer to flash back up. A submit button makes the
# "ask" action explicit and atomic -- one click, one query, one answer.
if clicked_example:
    st.session_state["last_question"] = clicked_example
elif submitted and question_input:
    st.session_state["last_question"] = question_input

final_question = st.session_state.get("last_question", "")

if final_question:
    t0 = time.time()
    with st.spinner("Retrieving relevant passages and generating an answer..."):
        retrieved = retriever.retrieve(final_question, top_k=int(top_k))
        result = answer_question(final_question, retrieved)
    elapsed = time.time() - t0

    mode_class = "mode-llm" if result.mode in ("gemini", "groq", "anthropic", "openai") else "mode-extractive"
    mode_label = {"gemini": "Gemini-generated", "groq": "Groq-generated",
                  "anthropic": "Claude-generated", "openai": "GPT-generated",
                  "extractive": "Extractive (no LLM key set)"}[result.mode]

    st.markdown(f"<span class='mode-pill {mode_class}'>{mode_label}</span> "
                f"<span style='color:#888; font-size:0.78rem;'> &nbsp;·&nbsp; retrieved in {elapsed:.2f}s "
                f"&nbsp;·&nbsp; embedding mode: {store.embedding_mode}</span>",
                unsafe_allow_html=True)

    st.markdown("### Answer")
    st.write(result.text)

    st.markdown("### Sources")
    if not retrieved:
        st.info("No relevant passages were retrieved for this question.")
    for i, r in enumerate(retrieved, start=1):
        st.markdown(
            f"""<div class="source-card">
                <div class="source-meta">Source {i} &middot; {r.chunk.source_filename}
                &middot; page {r.chunk.page_number} &middot; similarity {r.score:.3f}</div>
                {r.chunk.text}
            </div>""",
            unsafe_allow_html=True,
        )
else:
    st.info("Enter a question above, or click one of the example questions, to see retrieval and answer generation in action.")
