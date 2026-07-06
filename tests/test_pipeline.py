"""
Lightweight smoke tests for the ingestion -> chunking -> embedding ->
retrieval -> QA pipeline. Not exhaustive, but enough to catch a broken build
before a demo. Run with: pytest tests/ -v  (or plain: python -m pytest)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest import load_documents_from_dir, _clean_text
from src.chunking import chunk_documents, chunk_document, Chunk
from src.embeddings import get_embedding_provider
from src.vectorstore import VectorStore
from src.retriever import Retriever
from src.qa_engine import answer_question
from src.config import DATA_RAW_DIR


def test_clean_text_strips_page_numbers_and_collapses_whitespace():
    dirty = "Clause 1\n\n\n\nPage 3\n\n2\nSome   spaced    text"
    cleaned = _clean_text(dirty)
    assert "Page 3" not in cleaned
    assert "Some spaced text" in cleaned


def test_load_documents_from_sample_dir():
    docs = load_documents_from_dir(DATA_RAW_DIR)
    assert len(docs) >= 3, "expected at least 3 sample documents"
    for doc in docs:
        assert doc.full_text.strip(), f"{doc.source_path.name} produced no text"


def test_chunking_produces_nonempty_chunks_with_valid_metadata():
    docs = load_documents_from_dir(DATA_RAW_DIR)
    chunks = chunk_documents(docs)
    assert len(chunks) > 0
    for c in chunks:
        assert isinstance(c, Chunk)
        assert c.text.strip()
        assert c.page_number >= 1
        assert c.source_filename


def test_chunk_overlap_is_respected_within_a_page():
    docs = load_documents_from_dir(DATA_RAW_DIR)
    long_doc = max(docs, key=lambda d: len(d.full_text))
    chunks = chunk_document(long_doc, chunk_size_words=50, overlap_words=10)
    if len(chunks) >= 2:
        first_words = chunks[0].text.split()[-10:]
        second_words = chunks[1].text.split()[:10]
        # at least some overlap words should reappear at the start of chunk 2
        assert set(first_words) & set(second_words), "expected word overlap between adjacent chunks"


def test_embedding_provider_returns_normalized_vectors():
    provider = get_embedding_provider(prefer_semantic=False)  # force TF-IDF path: deterministic, no network
    texts = ["confidentiality clause", "lease termination notice", "sales tax invoice"]
    provider.fit(texts)
    vectors = provider.encode(texts)
    assert vectors.shape[0] == len(texts)
    norms = (vectors ** 2).sum(axis=1) ** 0.5
    assert all(abs(n - 1.0) < 1e-3 for n in norms), "vectors should be L2-normalized"


def test_end_to_end_retrieval_finds_correct_document():
    docs = load_documents_from_dir(DATA_RAW_DIR)
    chunks = chunk_documents(docs)
    provider = get_embedding_provider(prefer_semantic=False)
    texts = [c.text for c in chunks]
    provider.fit(texts)
    vectors = provider.encode(texts)

    store = VectorStore(dim=vectors.shape[1], embedding_mode=provider.mode)
    store.add(vectors, chunks)

    retriever = Retriever(provider, store)
    results = retriever.retrieve("How much notice is required to terminate the commercial lease?", top_k=3)

    assert len(results) > 0
    top_sources = {r.chunk.source_filename for r in results}
    assert any("lease" in s.lower() for s in top_sources), (
        f"expected the lease document among top sources, got {top_sources}"
    )


def test_qa_engine_extractive_fallback_produces_grounded_answer():
    docs = load_documents_from_dir(DATA_RAW_DIR)
    chunks = chunk_documents(docs)
    provider = get_embedding_provider(prefer_semantic=False)
    texts = [c.text for c in chunks]
    provider.fit(texts)
    vectors = provider.encode(texts)

    store = VectorStore(dim=vectors.shape[1], embedding_mode=provider.mode)
    store.add(vectors, chunks)
    retriever = Retriever(provider, store)

    question = "How long do confidentiality obligations survive after the NDA ends?"
    retrieved = retriever.retrieve(question, top_k=3)
    result = answer_question(question, retrieved)

    assert result.text.strip()
    assert result.mode in ("gemini", "groq", "anthropic", "openai", "extractive")
    # Whichever provider actually answered (including a real LLM, if a key is
    # configured in .env), the answer should still correctly reflect the NDA's
    # 5-year survival clause -- this checks grounding, not which mode fired.
    assert "five" in result.text.lower() or "5" in result.text
