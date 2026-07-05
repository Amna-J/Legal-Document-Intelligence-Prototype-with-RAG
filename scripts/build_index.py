"""
Build (or rebuild) the vector index from every document in data/raw/.

Usage:
    python scripts/build_index.py

This is deliberately a separate, explicit step from asking questions (rather
than rebuilding on every app launch), mirroring how a real ingestion pipeline
would be decoupled from the query-serving path.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_RAW_DIR
from src.ingest import load_documents_from_dir
from src.chunking import chunk_documents
from src.embeddings import get_embedding_provider
from src.vectorstore import VectorStore

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main():
    print(f"Loading documents from: {DATA_RAW_DIR}")
    docs = load_documents_from_dir(DATA_RAW_DIR)
    print(f"Loaded {len(docs)} document(s): {[d.source_path.name for d in docs]}")

    chunks = chunk_documents(docs)
    print(f"Produced {len(chunks)} chunk(s) across all documents.")
    if not chunks:
        raise RuntimeError("No chunks produced -- check that documents contain extractable text.")

    provider = get_embedding_provider(prefer_semantic=True)
    texts = [c.text for c in chunks]

    print(f"Fitting embedding provider ({provider.mode}) ...")
    provider.fit(texts)
    vectors = provider.encode(texts)
    print(f"Encoded {vectors.shape[0]} chunks into {vectors.shape[1]}-dim vectors.")

    store = VectorStore(dim=vectors.shape[1], embedding_mode=provider.mode)
    store.add(vectors, chunks)
    store.save()

    print(f"\nIndex built and saved. Embedding mode in use: {provider.mode}")
    print("Per-document chunk counts:")
    from collections import Counter
    counts = Counter(c.source_filename for c in chunks)
    for fname, n in counts.items():
        print(f"  - {fname}: {n} chunks")


if __name__ == "__main__":
    main()
