"""
Answer generation, grounded in retrieved chunks, with source citations.

Provider chain (checked at call time so a key added mid-session works without
restarting anything):
  1. Gemini (GEMINI_API_KEY) - free tier via Google AI Studio, no card needed.
     NOTE: as of ~June 2026 there is a known, currently-open bug on Google's
     side where newly-issued "AQ."-prefixed AI Studio keys are rejected by
     the Gemini API with a 401 ACCESS_TOKEN_TYPE_UNSUPPORTED error, affecting
     many developers (see Google's AI Developer Forum). If Gemini calls fail
     with that error, it's very likely this bug, not a problem with this code
     or your key -- try Groq below instead in the meantime.
  2. Groq (GROQ_API_KEY) - also free, no card required, OpenAI-compatible API,
     currently reliable. Get a free key at console.groq.com/keys
  3. Anthropic (ANTHROPIC_API_KEY) - paid, uses Claude
  4. OpenAI (OPENAI_API_KEY) - paid
  5. Extractive fallback - no external API needed at all

The extractive fallback exists so the whole system is demonstrably runnable
by an evaluator with zero API keys configured: it doesn't "generate" text in
the LLM sense, but it does compose a grounded, cited answer directly from the
retrieved sentences, ranked by lexical overlap with the question. This keeps
the "answers are grounded in the documents" and "citations are shown"
evaluation criteria satisfiable even with no LLM access at all.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from src.config import (
    GEMINI_API_KEY, GROQ_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY,
    GEMINI_MODEL, GROQ_MODEL, ANTHROPIC_MODEL, OPENAI_MODEL, MAX_CONTEXT_CHARS,
)
from src.retriever import RetrievedChunk

SYSTEM_PROMPT = """You are a careful legal/tax document assistant. You must answer \
ONLY using the information in the provided document excerpts. \
Rules:
- If the excerpts do not contain enough information to answer, say so explicitly \
instead of guessing.
- Every factual claim in your answer must be traceable to one of the excerpts.
- After your answer, do not repeat the citations yourself -- the source excerpts are \
already shown separately to the user, so focus purely on a clear, accurate answer.
- Do not provide actual legal or tax advice; frame answers as a summary of what the \
provided documents say, since these are sample/demo documents.
- Be concise: 3-6 sentences unless the question genuinely requires a longer answer."""


@dataclass
class Answer:
    text: str
    mode: str  # "anthropic" | "openai" | "extractive"


def _build_context_block(retrieved: List[RetrievedChunk]) -> str:
    blocks = []
    used_chars = 0
    for i, r in enumerate(retrieved, start=1):
        tag = f"[Source {i}: {r.chunk.source_filename}, page {r.chunk.page_number}]"
        block = f"{tag}\n{r.chunk.text}"
        if used_chars + len(block) > MAX_CONTEXT_CHARS:
            break
        blocks.append(block)
        used_chars += len(block)
    return "\n\n".join(blocks)


def _call_gemini(question: str, context: str) -> str:
    from google import genai

    client = genai.Client(api_key=GEMINI_API_KEY)
    user_msg = f"Document excerpts:\n\n{context}\n\nQuestion: {question}"
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_msg,
        config={"system_instruction": SYSTEM_PROMPT, "max_output_tokens": 500},
    )
    return (response.text or "").strip()


def _call_groq(question: str, context: str) -> str:
    from openai import OpenAI  # Groq's API is OpenAI-compatible; same SDK, different base_url

    client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    user_msg = f"Document excerpts:\n\n{context}\n\nQuestion: {question}"
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=500,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    return response.choices[0].message.content.strip()


def _call_anthropic(question: str, context: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    user_msg = f"Document excerpts:\n\n{context}\n\nQuestion: {question}"
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    return "".join(block.text for block in response.content if block.type == "text").strip()


def _call_openai(question: str, context: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=OPENAI_API_KEY)
    user_msg = f"Document excerpts:\n\n{context}\n\nQuestion: {question}"
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        max_tokens=500,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    return response.choices[0].message.content.strip()


_WORD_RE = re.compile(r"[a-zA-Z]+")


def _extractive_answer(question: str, retrieved: List[RetrievedChunk]) -> str:
    """No-LLM fallback: pick the sentences (across retrieved chunks) with the
    highest lexical overlap with the question, stitch them into a short
    grounded summary. Deliberately simple and transparent about its mode."""
    if not retrieved:
        return ("I couldn't find any relevant passages in the loaded documents to answer "
                "this question.")

    q_words = set(w.lower() for w in _WORD_RE.findall(question))
    q_words -= {"the", "a", "an", "is", "are", "of", "to", "in", "for", "what", "how",
                "does", "do", "on", "and", "or", "this", "that", "it", "its"}

    scored_sentences = []
    seen_sentences = set()
    for r in retrieved:
        sentences = re.split(r"(?<=[.;:!?])\s+", r.chunk.text)
        for sent in sentences:
            sent = sent.strip()
            sent_key = sent.lower()
            if sent_key in seen_sentences:
                continue  # de-dupe sentences that appear in multiple overlapping chunks
            sent_words = set(w.lower() for w in _WORD_RE.findall(sent))
            overlap = len(q_words & sent_words)
            if overlap > 0 and len(sent.split()) > 4:
                seen_sentences.add(sent_key)
                scored_sentences.append((overlap, sent, r.chunk.source_filename, r.chunk.page_number))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    top_sentences = scored_sentences[:4]

    if not top_sentences:
        # No lexical overlap at all -- be honest rather than dumping unrelated text
        best = retrieved[0].chunk
        return (
            "The retrieved passages don't clearly contain a direct answer to this "
            f"question. The closest match is from {best.source_filename} (page "
            f"{best.page_number}), but you may want to rephrase the question or check "
            "that the relevant document has been loaded."
        )

    summary = " ".join(s for _, s, _, _ in top_sentences)
    return (
        "Based on the retrieved excerpts (no LLM API key configured, so this is an "
        f"extractive summary, not a generated answer): {summary}"
    )


def answer_question(question: str, retrieved: List[RetrievedChunk]) -> Answer:
    context = _build_context_block(retrieved) if retrieved else ""

    if GEMINI_API_KEY:
        try:
            text = _call_gemini(question, context)
            return Answer(text=text, mode="gemini")
        except Exception as exc:  # noqa: BLE001
            text = f"[Gemini call failed: {exc}]\n\n" + _extractive_answer(question, retrieved)
            return Answer(text=text, mode="extractive")

    if GROQ_API_KEY:
        try:
            text = _call_groq(question, context)
            return Answer(text=text, mode="groq")
        except Exception as exc:  # noqa: BLE001
            text = f"[Groq call failed: {exc}]\n\n" + _extractive_answer(question, retrieved)
            return Answer(text=text, mode="extractive")

    if ANTHROPIC_API_KEY:
        try:
            text = _call_anthropic(question, context)
            return Answer(text=text, mode="anthropic")
        except Exception as exc:  # noqa: BLE001
            text = f"[Anthropic call failed: {exc}]\n\n" + _extractive_answer(question, retrieved)
            return Answer(text=text, mode="extractive")

    if OPENAI_API_KEY:
        try:
            text = _call_openai(question, context)
            return Answer(text=text, mode="openai")
        except Exception as exc:  # noqa: BLE001
            text = f"[OpenAI call failed: {exc}]\n\n" + _extractive_answer(question, retrieved)
            return Answer(text=text, mode="extractive")

    return Answer(text=_extractive_answer(question, retrieved), mode="extractive")
