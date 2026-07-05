"""
Embedding provider with graceful degradation.

Why this design
----------------
The assignment asks for real vector embeddings, and the primary path here is
a genuine sentence-transformers model (all-MiniLM-L6-v2) producing dense
semantic embeddings. That model's weights are pulled from Hugging Face on
first run, which requires outbound internet access.

In locked-down environments (corporate proxies, offline CI, sandboxes with an
egress allowlist), that download can fail. Rather than let the whole prototype
crash in that situation, EmbeddingProvider automatically falls back to a
TF-IDF + truncated-SVD vectorizer (scikit-learn, pure CPU, no downloads) so
retrieval still works end-to-end -- just with lexical rather than semantic
similarity. The active mode is always printed/logged and surfaced in the UI,
so it's never a silent quality regression.

Both paths expose the same interface: `fit(texts)` and `encode(texts)` ->
np.ndarray of shape (n, dim), L2-normalized so inner product == cosine
similarity (required for our FAISS IndexFlatIP setup).
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from src.config import EMBEDDING_MODEL_NAME, EMBEDDING_DIM_TFIDF

logger = logging.getLogger(__name__)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    return matrix / norms


class SemanticEmbeddingProvider:
    """Wraps a sentence-transformers model. Raises if the model can't load."""

    mode = "semantic (sentence-transformers)"

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # local import: optional dep path
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def fit(self, texts: List[str]) -> None:
        # Pretrained transformer embeddings need no corpus-specific fitting.
        return None

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return _l2_normalize(vectors.astype("float32"))


class TfidfEmbeddingProvider:
    """Lexical fallback: TF-IDF -> truncated SVD -> fixed-size dense vector.

    This keeps the downstream FAISS/retrieval code identical regardless of
    which provider is active, which is the whole point of the abstraction.
    """

    mode = "lexical fallback (TF-IDF + SVD)"

    def __init__(self, target_dim: int = EMBEDDING_DIM_TFIDF):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD

        self.target_dim = target_dim
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_df=0.95,
            min_df=1,
        )
        self.svd: Optional[TruncatedSVD] = None
        self._TruncatedSVD = TruncatedSVD
        self.dim = target_dim

    def fit(self, texts: List[str]) -> None:
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        n_components = min(self.target_dim, max(2, tfidf_matrix.shape[1] - 1), tfidf_matrix.shape[0] - 1)
        n_components = max(n_components, 2)
        self.svd = self._TruncatedSVD(n_components=n_components, random_state=42)
        self.svd.fit(tfidf_matrix)
        self.dim = n_components

    def encode(self, texts: List[str]) -> np.ndarray:
        if self.svd is None:
            raise RuntimeError("TfidfEmbeddingProvider must be fit() before encode().")
        tfidf_matrix = self.vectorizer.transform(texts)
        dense = self.svd.transform(tfidf_matrix).astype("float32")
        return _l2_normalize(dense)


def get_embedding_provider(prefer_semantic: bool = True):
    """Factory: try the semantic model first, fall back to TF-IDF on any
    failure (missing internet, missing torch, etc.). Logs which mode won."""
    if prefer_semantic:
        try:
            provider = SemanticEmbeddingProvider()
            logger.info("Using semantic embedding provider: %s", EMBEDDING_MODEL_NAME)
            return provider
        except Exception as exc:  # noqa: BLE001 - deliberately broad: any load failure should fall back
            logger.warning(
                "Semantic embedding model unavailable (%s). Falling back to TF-IDF embeddings.",
                exc,
            )
    provider = TfidfEmbeddingProvider()
    logger.info("Using lexical fallback embedding provider (TF-IDF + SVD).")
    return provider
