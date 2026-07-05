"""
Retriever: turns a natural-language question into the top-k most relevant
document chunks, using whichever embedding provider is currently active
(semantic or TF-IDF fallback -- see src/embeddings.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.chunking import Chunk
from src.config import TOP_K, MIN_SIMILARITY_SCORE
from src.vectorstore import VectorStore


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, embedding_provider, vector_store: VectorStore):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def retrieve(self, question: str, top_k: int = TOP_K,
                 min_score: float = MIN_SIMILARITY_SCORE) -> List[RetrievedChunk]:
        query_vector = self.embedding_provider.encode([question])[0]
        results = self.vector_store.search(query_vector, top_k=top_k)
        retrieved = [RetrievedChunk(chunk=c, score=s) for c, s in results]
        # Filter weak matches, but never return an empty list purely because
        # every score is a little under threshold on a tiny corpus -- keep at
        # least the single best match so the QA layer can say "not confident"
        # rather than "nothing found" when something plausible did come back.
        strong = [r for r in retrieved if r.score >= min_score]
        if strong:
            return strong
        return retrieved[:1] if retrieved else []
