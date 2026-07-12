"""
config.py

Single source of truth for all constants and environment-driven settings.
Centralizing config here means changing a chunk size, model ID, or
threshold is a one-line edit, not a grep-and-replace across five files.
This is a basic but important software engineering practice that's worth
pointing out explicitly in interviews -- it signals production awareness,
not just 'it works on my machine' thinking.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Hugging Face ──────────────────────────────────────────────────────────────
HF_TOKEN = os.environ.get("HF_TOKEN")
HF_MODEL_ID = os.environ.get("HF_MODEL_ID", "HuggingFaceH4/zephyr-7b-beta")

# ── Embedding model (runs locally, no API key needed) ─────────────────────────
# all-MiniLM-L6-v2: small (~80MB), fast on CPU, strong benchmark performance
# for semantic similarity tasks. Download happens once on first run and is
# cached by sentence-transformers automatically.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384  # fixed for all-MiniLM-L6-v2

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50

# ── Retrieval ─────────────────────────────────────────────────────────────────
DEFAULT_TOP_K = 4

# Self-healing threshold: cosine DISTANCE (not similarity) above this value
# means retrieved chunks are likely irrelevant and should trigger a re-query.
# ChromaDB returns distance (lower = more similar), not similarity (higher =
# more similar) -- this trips up a lot of implementations, worth being
# explicit about. 0.45 is a reasonable starting threshold for MiniLM-L6-v2;
# tune this by looking at your evaluation/results.csv after a run.
RETRIEVAL_DISTANCE_THRESHOLD = 0.45

# ── Generation ────────────────────────────────────────────────────────────────
GENERATION_MAX_TOKENS = 400
GENERATION_TEMPERATURE = 0.0   # factual QA -> deterministic output

# ── Self-healing ──────────────────────────────────────────────────────────────
MAX_HEAL_RETRIES = 2           # max times to retry before falling back
FAITHFULNESS_THRESHOLD = 0.5   # below this, the faithfulness check triggers a retry

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.json")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_db")
ROUTER_MODEL_PATH = os.path.join(DATA_DIR, "query_router.joblib")
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")

# ── Vector store ──────────────────────────────────────────────────────────────
CHROMA_COLLECTION = "self_healing_rag"

# ── Wikipedia corpus ──────────────────────────────────────────────────────────
# Wide enough topic variety to test retrieval discrimination across domains.
# Keep this small for a demo -- this is a proof-of-concept corpus.
WIKIPEDIA_TOPICS = [
    "Artificial intelligence",
    "Retrieval-augmented generation",
    "Convolutional neural network",
    "General Data Protection Regulation",
    "Climate change",
    "Renewable energy",
    "Transformer (deep learning architecture)",
    "Large language model",
]
