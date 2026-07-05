# Legal & Tax Document Intelligence — Prototype

A small, working Retrieval-Augmented Generation (RAG) system: load legal/tax documents,
ask questions in plain language, get answers grounded strictly in the source text, with
citations back to the exact document and page.

Built for the Khaldun Systems take-home assignment (AI Software Engineering Internship).

> **Demo documents:** the `data/raw/` folder ships with 5 **synthetic** sample
> documents (an NDA, an employment contract, an internal tax guidance note, a
> commercial lease, and a sales tax circular — one of them a real `.pdf`, the
> rest `.txt`). They're written for this demo and are not reproductions of any
> real statute or contract. Swap them out via the Streamlit uploader or by
> dropping files into `data/raw/` to use real documents.

---

## 1. Quick start

```bash
# 1. Clone and enter the repo
git clone <this-repo-url>
cd legal-doc-qa

# 2. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 3. (Optional) enable real LLM-generated answers instead of the extractive fallback
cp .env.example .env
# then edit .env and paste in ANTHROPIC_API_KEY=... or OPENAI_API_KEY=...

# 4. Build the vector index from the sample (or your own) documents
python scripts/build_index.py

# 5. Launch the app
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). Try one of the
suggested example questions, or type your own.

**Command-line alternative** (no browser needed, useful for quick sanity checks):
```bash
python cli.py "How much notice is required to terminate the commercial lease?"
```

**Run the test suite:**
```bash
python -m pytest tests/ -v
```

---

## 2. Architecture

```
data/raw/*.pdf, *.txt
        │
        ▼
┌───────────────────┐   pdfplumber (PDF) / plain read (txt)
│   src/ingest.py    │   → per-page text, page-number aware, whitespace/
└───────────────────┘     page-number cleanup, pypdf fallback for odd PDFs
        │
        ▼
┌───────────────────┐   sentence-aware sliding window
│  src/chunking.py   │   → ~220-word chunks, 50-word overlap, one chunk per
└───────────────────┘     page-region so citations stay page-accurate
        │
        ▼
┌───────────────────┐   sentence-transformers (semantic) → auto falls back to
│ src/embeddings.py  │   TF-IDF + truncated SVD if the model can't be downloaded
└───────────────────┘   (see §4 "Design decisions" — same interface either way)
        │
        ▼
┌───────────────────┐   FAISS IndexFlatIP over L2-normalized vectors
│ src/vectorstore.py │   (= exact cosine similarity search)
└───────────────────┘   + a parallel metadata.jsonl for citations
        │
        ▼               top-k retrieval, with a minimum-similarity floor
┌───────────────────┐   (falls back to "best available" rather than
│ src/retriever.py   │   returning nothing, on a very small corpus)
└───────────────────┘
        │
        ▼
┌───────────────────┐   builds a citation-tagged context block, calls
│  src/qa_engine.py  │   Anthropic → OpenAI → extractive fallback, in that
└───────────────────┘   order, whichever is configured
        │
        ▼
┌───────────────────┐   Streamlit UI: upload/rebuild, ask, see answer +
│      app.py        │   source cards (filename, page, similarity score)
└───────────────────┘
```

Two entry points sit on top of the same `src/` pipeline:
- **`app.py`** — the Streamlit UI (primary deliverable).
- **`cli.py`** — a thin CLI for fast iteration/debugging without a browser.

`scripts/build_index.py` is a deliberately separate step from question-answering
— indexing is a batch job; querying is a request/response path. That split
mirrors how you'd actually deploy this (an ingestion pipeline that runs on
document upload, and a stateless query service).

---

## 3. Approach

I treated this as four sequential problems, each independently testable:

1. **Can I get clean text out of arbitrary legal PDFs and text files?**
   Handled in `src/ingest.py`, with a test (`test_clean_text_strips_page_numbers...`)
   and a fallback PDF parser (`pypdf`) in case `pdfplumber` chokes on a given file.

2. **Can I chunk it without cutting a clause in half, while preserving where
   each chunk came from?** Handled in `src/chunking.py` — sentences are the
   atomic unit, packed into word-bounded windows with overlap, and every
   chunk carries `(doc_id, filename, page_number, chunk_index)`.

3. **Can I retrieve the *right* chunk for a question?** Handled by
   `src/embeddings.py` + `src/vectorstore.py` + `src/retriever.py`. I verified
   this directly rather than assuming it: `tests/test_pipeline.py` asserts
   that a lease-termination question actually surfaces the lease document,
   not just "a" document.

4. **Can I turn retrieved chunks into an answer that's actually grounded,
   with citations, even if no LLM API key is available?** Handled by
   `src/qa_engine.py`'s three-tier fallback (see below).

I built and tested each layer with the CLI before touching the UI, so by the
time `app.py` existed, the hard part (retrieval correctness) was already
verified independently of any frontend bugs.

---

## 4. Key design decisions (and why)

**Embeddings: semantic model with an automatic TF-IDF fallback, not a hard
dependency on internet access.**
The primary embedding path is a real sentence-transformer
(`all-MiniLM-L6-v2`) — genuine dense semantic embeddings, as the assignment
asks for. But that model's weights download from Hugging Face on first use,
which isn't guaranteed in every environment (locked-down networks, offline
grading boxes, etc.). Rather than let the whole system fail if that download
fails, `get_embedding_provider()` catches the failure and transparently
switches to a TF-IDF + truncated-SVD vectorizer — pure scikit-learn, zero
downloads, same `.fit()` / `.encode()` interface, so nothing downstream
changes. The active mode is always shown in the sidebar and in every answer's
metadata line, so it's never a silent quality regression. In the sandbox I
built this in, Hugging Face was actually unreachable, so **this fallback is
not theoretical — it's the path every test run in this repo actually took.**
With normal internet access, the app uses the real semantic model automatically.

**LLM generation: Anthropic → OpenAI → extractive fallback, in that order.**
Same reasoning as above, applied to answer generation. If neither
`ANTHROPIC_API_KEY` nor `OPENAI_API_KEY` is set, `src/qa_engine.py` doesn't
error out — it composes a grounded answer by ranking sentences from the
retrieved chunks by lexical overlap with the question, and says explicitly
that it did so ("Based on the retrieved excerpts (no LLM API key
configured...)"). This means the evaluation criterion "does it actually run"
is satisfiable with **zero configuration and zero API keys**, while a real
key immediately upgrades answer quality with no code changes.

**FAISS `IndexFlatIP` over normalized vectors, not an approximate index.**
At the scale of a handful of documents (tens to low hundreds of chunks), an
exact flat index is both simpler and just as fast as an approximate one
(HNSW/IVF). I'd switch to `IndexHNSWFlat` if this needed to scale to
thousands of documents.

**Sentence-aware chunking over fixed-character chunking.**
Legal text is clause-dense; cutting mid-sentence at a fixed character offset
regularly severs the operative part of a clause from its qualifier ("...unless
the Tenant fails to..."). Packing whole sentences into ~220-word windows with
50-word overlap keeps almost every chunk semantically self-contained.

**Citations are structural, not inferred after the fact.**
Every `Chunk` carries its provenance from the moment it's created in
`chunking.py`. The QA layer never has to guess where an answer came from —
it's threaded through the whole pipeline as data, which is also why sources
can be shown even in extractive-fallback mode (no LLM involved at all).

---

## 5. What "grounded" means here, concretely

- The LLM prompt (`SYSTEM_PROMPT` in `src/qa_engine.py`) explicitly instructs
  the model to answer *only* from the provided excerpts and to say so if the
  excerpts are insufficient — this is a prompting constraint, not a
  guarantee, so treat it as best-effort rather than a hard proof of
  non-hallucination.
- The extractive fallback is grounded *by construction* — it literally is
  sentences copied from retrieved chunks, so there is nothing for it to
  hallucinate.
- Every answer, in either mode, is shown alongside the exact retrieved
  passages (with filename, page number, and similarity score) so a human can
  verify the answer against the source in seconds.

---

## 6. Limitations (being upfront about what this is *not*)

- **Not legal or tax advice**, and the sample documents are synthetic —
  don't rely on them for real compliance decisions. This is a retrieval/QA
  engineering demo, not a legal knowledge base.
- **Small-corpus behavior.** With only a handful of documents, similarity
  scores can be noisier than they would be over a larger corpus; the
  retriever has a soft minimum-score floor but will still return its best
  guess rather than nothing, to keep the demo useful.
- **TF-IDF fallback is lexical, not semantic.** If the embedding model
  can't download, questions that paraphrase the document's wording (rather
  than reusing its vocabulary) will retrieve less accurately than they would
  under the semantic model. This is a deliberate, visible tradeoff (see §4),
  not a hidden one.
- **No OCR.** Scanned/image-only PDFs won't yield extractable text; a
  production version would add `pytesseract` for that case.
- **No table-structure handling.** Numeric schedules/tables in PDFs are
  extracted as flattened text, which is fine for narrative clauses but lossy
  for genuinely tabular data (e.g. multi-column tax rate tables).
- **No chat history / multi-turn memory.** Each question is answered
  independently; there's no conversational follow-up context yet.
- **No authentication or multi-user isolation.** Fine for a local demo, not
  for a shared deployment.
- **Extractive fallback quality ceiling.** It's grounded and citation-backed,
  but it can't synthesize across multiple chunks the way an LLM can — it's a
  safety net for "does it run without keys," not a replacement for real LLM
  generation.

## 7. What I'd do next with more time

- Add BM25 as a second retrieval signal and combine it with vector similarity
  (hybrid search) — cheap to add given `rank-bm25` is already a dependency.
- Add a lightweight re-ranking step (cross-encoder) over the top-20 candidates
  before picking the final top-k, since bi-encoder retrieval alone can
  mis-rank near-duplicate clauses across similar contract templates.
- Persist multiple named indexes (one per client/matter) instead of a single
  global index, with a picker in the sidebar.
- Add OCR for scanned documents and structured table extraction for tax
  schedules.
- Swap the extractive fallback's sentence ranking for a small local
  instruction-tuned model (still no external API key needed) as a quality
  step up from the current lexical-overlap heuristic.

---

## 8. Project structure

```
legal-doc-qa/
├── app.py                    # Streamlit UI (main entry point)
├── cli.py                    # Command-line query tool
├── requirements.txt
├── .env.example
├── data/
│   └── raw/                  # 5 sample legal/tax documents (4 .txt + 1 .pdf)
├── scripts/
│   ├── build_index.py        # Ingest → chunk → embed → save FAISS index
│   └── generate_sample_pdf.py# One-off: regenerates the sample PDF
├── src/
│   ├── config.py             # All tunables, env-var overridable
│   ├── ingest.py             # PDF/TXT loading + text cleaning
│   ├── chunking.py           # Sentence-aware chunking with overlap
│   ├── embeddings.py         # Semantic provider + TF-IDF fallback
│   ├── vectorstore.py        # FAISS wrapper with persistence
│   ├── retriever.py          # Top-k retrieval with score floor
│   └── qa_engine.py          # Prompting, LLM calls, extractive fallback
└── tests/
    └── test_pipeline.py      # 7 smoke tests across the full pipeline
```

## 9. Tech stack

Python · FAISS · sentence-transformers (with scikit-learn TF-IDF fallback) ·
pdfplumber / pypdf · Streamlit · Anthropic / OpenAI SDKs (optional) · pytest
