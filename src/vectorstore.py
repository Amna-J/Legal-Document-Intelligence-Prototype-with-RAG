"""
FAISS-backed vector store.

We use a flat inner-product index (IndexFlatIP) over L2-normalized vectors,
which is mathematically equivalent to cosine similarity search and is exact
(no approximation) -- appropriate at this prototype's scale (a handful of
documents, a few hundred chunks). Metadata (chunk text + citation info) is
kept in a parallel JSONL file, keyed by the same insertion order as the
FAISS index, since FAISS itself only stores vectors.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

from src.chunking import Chunk
from src.config import FAISS_INDEX_PATH, METADATA_PATH, STORE_CONFIG_PATH


class VectorStore:
    def __init__(self, dim: int, embedding_mode: str):
        self.dim = dim
        self.embedding_mode = embedding_mode
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: List[Chunk] = []  # parallel to index rows

    def add(self, vectors: np.ndarray, chunks: List[Chunk]) -> None:
        assert vectors.shape[0] == len(chunks), "vectors/chunks length mismatch"
        assert vectors.shape[1] == self.dim, f"expected dim {self.dim}, got {vectors.shape[1]}"
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int) -> List[Tuple[Chunk, float]]:
        if self.index.ntotal == 0:
            return []
        query_vector = query_vector.reshape(1, -1).astype("float32")
        scores, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
        results: List[Tuple[Chunk, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def save(self) -> None:
        faiss.write_index(self.index, str(FAISS_INDEX_PATH))
        with open(METADATA_PATH, "w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(asdict(chunk)) + "\n")
        with open(STORE_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"dim": self.dim, "embedding_mode": self.embedding_mode,
                       "n_chunks": len(self.chunks)}, f, indent=2)

    @classmethod
    def load(cls) -> "VectorStore":
        if not (FAISS_INDEX_PATH.exists() and METADATA_PATH.exists() and STORE_CONFIG_PATH.exists()):
            raise FileNotFoundError(
                "No saved index found. Run `python scripts/build_index.py` first."
            )
        with open(STORE_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        store = cls(dim=cfg["dim"], embedding_mode=cfg["embedding_mode"])
        store.index = faiss.read_index(str(FAISS_INDEX_PATH))
        store.chunks = []
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    store.chunks.append(Chunk(**json.loads(line)))
        return store

    @staticmethod
    def exists_on_disk() -> bool:
        return FAISS_INDEX_PATH.exists() and METADATA_PATH.exists() and STORE_CONFIG_PATH.exists()
