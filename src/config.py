"""
Central configuration for the Legal/Tax Document Intelligence prototype.

Values here are intentionally simple (module-level constants) rather than a
heavyweight settings framework, since this is a prototype whose primary goal
is readability. Everything can be overridden via environment variables so the
same code runs unchanged in dev, in Streamlit Cloud, or in a Docker container.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # loads a local .env file if present, without failing if it's absent

# --- Paths -------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = Path(os.getenv("DATA_RAW_DIR", BASE_DIR / "data" / "raw"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", BASE_DIR / "data" / "index"))
INDEX_DIR.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.jsonl"
STORE_CONFIG_PATH = INDEX_DIR / "store_config.json"

# --- Chunking ------------------------------------------------------------
CHUNK_SIZE_WORDS = int(os.getenv("CHUNK_SIZE_WORDS", 220))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", 50))

# --- Retrieval -----------------------------------------------------------
TOP_K = int(os.getenv("TOP_K", 4))
MIN_SIMILARITY_SCORE = float(os.getenv("MIN_SIMILARITY_SCORE", 0.15))

# --- Embeddings ------------------------------------------------------------
# Primary: a small sentence-transformers model (semantic embeddings).
# If it cannot be loaded (e.g. no internet access to download model weights on
# first run), the system automatically falls back to a TF-IDF vectorizer so
# the pipeline still runs end-to-end. See src/embeddings.py.
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM_TFIDF = int(os.getenv("EMBEDDING_DIM_TFIDF", 384))  # SVD-reduced TF-IDF fallback dim

# --- LLM answer generation ------------------------------------------------
# Tries Gemini first (free tier via Google AI Studio), then Groq (also free,
# no card required, and currently more reliable -- see README note on the
# Gemini "AQ." key bug), then Anthropic, then OpenAI, then falls back to a
# local extractive answer built directly from the retrieved chunks.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", 6000))
