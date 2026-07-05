"""
Chunking: split cleaned document text into overlapping, citation-friendly
chunks.

Design notes
------------
- We chunk per-page for PDFs so every chunk can carry an accurate page
  number for citations. For .txt files (single "page"), we chunk the whole
  document.
- Chunking is sentence-aware: we split into sentences first, then greedily
  pack sentences into ~CHUNK_SIZE_WORDS-word windows with
  CHUNK_OVERLAP_WORDS-word overlap between consecutive chunks, so we rarely
  cut a clause in half mid-sentence.
- A "chunk" here is deliberately a plain dataclass with everything needed
  for citation (doc_id, source filename, page number, chunk index, text) so
  downstream code never has to re-derive provenance.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from src.ingest import LoadedDocument
from src.config import CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z0-9(\"'])")


@dataclass
class Chunk:
    chunk_id: str        # e.g. "01_nda_agreement_p1_c0"
    doc_id: str
    source_filename: str
    page_number: int
    chunk_index: int     # index of chunk within its page
    text: str


def _split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    # Fall back to paragraph splitting for text with no terminal punctuation
    sentences = _SENTENCE_SPLIT_RE.split(text)
    return [s.strip() for s in sentences if s.strip()]


def _pack_sentences(sentences: List[str], chunk_size_words: int, overlap_words: int) -> List[str]:
    """Greedily pack sentences into word-bounded windows with overlap."""
    chunks: List[str] = []
    current_words: List[str] = []

    def word_count(s: str) -> int:
        return len(s.split())

    i = 0
    while i < len(sentences):
        sentence = sentences[i]
        current_words.extend(sentence.split())
        if len(current_words) >= chunk_size_words or i == len(sentences) - 1:
            chunks.append(" ".join(current_words))
            if i == len(sentences) - 1:
                break
            # start next window with the overlap tail of this one
            overlap = current_words[-overlap_words:] if overlap_words > 0 else []
            current_words = list(overlap)
        i += 1
    return chunks


def chunk_document(doc: LoadedDocument,
                    chunk_size_words: int = CHUNK_SIZE_WORDS,
                    overlap_words: int = CHUNK_OVERLAP_WORDS) -> List[Chunk]:
    chunks: List[Chunk] = []
    for page in doc.pages:
        sentences = _split_sentences(page.text)
        if not sentences:
            continue
        text_windows = _pack_sentences(sentences, chunk_size_words, overlap_words)
        for idx, window_text in enumerate(text_windows):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_p{page.page_number}_c{idx}",
                    doc_id=doc.doc_id,
                    source_filename=doc.source_path.name,
                    page_number=page.page_number,
                    chunk_index=idx,
                    text=window_text,
                )
            )
    return chunks


def chunk_documents(docs: List[LoadedDocument],
                     chunk_size_words: int = CHUNK_SIZE_WORDS,
                     overlap_words: int = CHUNK_OVERLAP_WORDS) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size_words, overlap_words))
    return all_chunks
