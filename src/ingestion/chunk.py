"""
ingestion/chunk.py

Splits raw documents into overlapping chunks, measured in tokens using
the SAME tokenizer as the embedding model. This alignment is deliberate
and worth explaining in interviews: if you chunk using a generic word
count but embed with a subword tokenizer, your "500 word chunks" might
be 800 tokens and silently truncated by the embedding model's max
sequence length (512 tokens for MiniLM-L6-v2). Measuring chunks with
the embedding model's own tokenizer eliminates that mismatch.

Why overlapping chunks: a sentence that spans a chunk boundary loses
context on both sides. Overlap ensures continuity -- the boundary region
appears in BOTH adjacent chunks, so retrieval can find it via either.
"""

import os
import json
import sys
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import (
    RAW_DIR, CHUNKS_PATH, EMBEDDING_MODEL,
    CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS
)

_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        print(f"  Loading tokenizer: {EMBEDDING_MODEL}")
        _tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    return _tokenizer


def chunk_text(text: str) -> list[str]:
    """Split a single document's text into overlapping token-counted chunks."""
    tokenizer = get_tokenizer()
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    chunks = []
    start = 0
    while start < len(token_ids):
        end = min(start + CHUNK_SIZE_TOKENS, len(token_ids))
        chunk_ids = token_ids[start:end]
        chunk_str = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        chunks.append(chunk_str.strip())
        if end == len(token_ids):
            break
        start += CHUNK_SIZE_TOKENS - CHUNK_OVERLAP_TOKENS

    return chunks


def chunk_all_documents() -> list[dict]:
    manifest_path = os.path.join(RAW_DIR, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run fetch.py first."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    all_chunks = []
    chunk_id = 0

    for doc in manifest:
        with open(doc["filepath"], "r", encoding="utf-8") as f:
            text = f.read()

        doc_chunks = chunk_text(text)

        for i, chunk_str in enumerate(doc_chunks):
            all_chunks.append({
                "chunk_id": f"chunk_{chunk_id:05d}",
                "source_topic": doc["topic"],
                "source_title": doc["title"],
                "source_url": doc["url"],
                "chunk_index_in_doc": i,
                "total_chunks_in_doc": len(doc_chunks),
                "text": chunk_str,
                "token_count": len(get_tokenizer().encode(chunk_str, add_special_tokens=False)),
            })
            chunk_id += 1

        print(f"  [OK] {doc['title']}: {len(doc_chunks)} chunks")

    os.makedirs(os.path.dirname(CHUNKS_PATH), exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    print(f"\n✓ {len(all_chunks)} total chunks saved to {CHUNKS_PATH}")
    return all_chunks


if __name__ == "__main__":
    chunk_all_documents()
