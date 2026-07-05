"""
Lightweight command-line interface for asking questions against the built
index -- useful for quick testing/demoing without spinning up Streamlit.

Usage:
    python cli.py "How much notice is required to terminate the lease?"
"""
import sys

from src.embeddings import get_embedding_provider, TfidfEmbeddingProvider, SemanticEmbeddingProvider
from src.vectorstore import VectorStore
from src.retriever import Retriever
from src.qa_engine import answer_question


def _load_provider_matching_store(store: VectorStore):
    """Recreate an embedding provider consistent with what was used to build
    the on-disk index (matters for the TF-IDF fallback, whose vocabulary must
    be refit identically -- see README limitations section)."""
    if "semantic" in store.embedding_mode:
        return SemanticEmbeddingProvider()
    # TF-IDF fallback: refit on the same chunk texts stored in the index so
    # the vectorizer vocabulary matches what was used at index time.
    provider = TfidfEmbeddingProvider(target_dim=store.dim)
    provider.fit([c.text for c in store.chunks])
    return provider


def main():
    if len(sys.argv) < 2:
        print('Usage: python cli.py "your question here"')
        sys.exit(1)
    question = " ".join(sys.argv[1:])

    store = VectorStore.load()
    provider = _load_provider_matching_store(store)
    retriever = Retriever(provider, store)

    retrieved = retriever.retrieve(question)
    result = answer_question(question, retrieved)

    print(f"\nQuestion: {question}")
    print(f"Embedding mode: {store.embedding_mode}")
    print(f"Answer mode: {result.mode}\n")
    print("ANSWER:")
    print(result.text)
    print("\nSOURCES:")
    for i, r in enumerate(retrieved, start=1):
        preview = r.chunk.text[:160].replace("\n", " ")
        print(f"  [{i}] {r.chunk.source_filename} (page {r.chunk.page_number}, score={r.score:.3f})")
        print(f"      \"{preview}...\"")


if __name__ == "__main__":
    main()
