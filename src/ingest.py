"""
Document ingestion: load raw .pdf / .txt files and turn them into clean,
page-aware text ready for chunking.

Design notes
------------
- PDFs are read with pdfplumber (better layout-aware text extraction than
  pypdf for most contract-style documents) with pypdf as an automatic
  fallback if pdfplumber fails on a given file (e.g. unusual encodings).
- We keep track of page numbers per PDF so citations can say "page 3", not
  just "somewhere in the file".
- Cleaning is deliberately conservative: we don't want to accidentally strip
  clause numbers or legal formatting that a lawyer/analyst would rely on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pdfplumber
from pypdf import PdfReader


@dataclass
class PageText:
    page_number: int  # 1-indexed; always 1 for plain text files
    text: str


@dataclass
class LoadedDocument:
    source_path: Path
    doc_id: str          # stable id derived from filename, used in citations
    pages: List[PageText] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages)


def _clean_text(text: str) -> str:
    """Light-touch cleaning: normalize whitespace and drop boilerplate noise
    without rewriting the legal content itself."""
    if not text:
        return ""
    # Normalize line endings and collapse excessive blank lines
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove common PDF artifacts: lone page-number lines, form-feed chars
    text = re.sub(r"\x0c", "\n", text)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # Drop lines that are just a page number or "Page X of Y"
        if re.fullmatch(r"(page\s*)?\d+(\s*of\s*\d+)?", stripped, flags=re.IGNORECASE):
            continue
        cleaned_lines.append(stripped)
    text = "\n".join(cleaned_lines)
    # Collapse 3+ blank lines to a single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse repeated spaces (common PDF extraction artifact)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _load_pdf(path: Path) -> List[PageText]:
    pages: List[PageText] = []
    try:
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                raw = page.extract_text() or ""
                pages.append(PageText(page_number=i, text=_clean_text(raw)))
        if any(p.text for p in pages):
            return pages
    except Exception:
        pass  # fall through to pypdf fallback

    # Fallback: pypdf (handles some PDFs pdfplumber chokes on)
    pages = []
    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        pages.append(PageText(page_number=i, text=_clean_text(raw)))
    return pages


def _load_txt(path: Path) -> List[PageText]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return [PageText(page_number=1, text=_clean_text(raw))]


def load_document(path: Path) -> LoadedDocument:
    """Load a single .pdf or .txt file into a LoadedDocument."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = _load_pdf(path)
    elif suffix in (".txt", ".md"):
        pages = _load_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix} ({path.name})")

    doc_id = path.stem  # e.g. "01_nda_agreement"
    return LoadedDocument(source_path=path, doc_id=doc_id, pages=pages)


def load_documents_from_dir(directory: Path) -> List[LoadedDocument]:
    """Load every supported document in a directory, sorted by filename so
    output order is deterministic (useful for reproducible demos)."""
    supported = {".pdf", ".txt", ".md"}
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in supported)
    if not paths:
        raise FileNotFoundError(
            f"No supported documents (.pdf/.txt/.md) found in {directory}"
        )
    return [load_document(p) for p in paths]
