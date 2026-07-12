"""
rag/vector_store.py

Embeds chunks using a local sentence-transformer model and stores
vectors in ChromaDB for similarity search.

Two deliberate design choices worth stating in interviews:

1. LOCAL embeddings (sentence-transformers running on CPU) rather than
   a hosted API: for a fixed corpus of a few hundred chunks, local
   inference is faster (no network round trips), free, and avoids rate
   limits. A hosted embedding API (OpenAI, Cohere, HF Inference) makes
   sense when you need a larger/better model than runs comfortably
   locally, or when you're embedding at a scale that would saturate
   local compute.

2. BATCHED embedding: encoding chunks one-at-a-time wastes GPU/CPU
   setup overhead on every call. Batching amortizes that cost and is
   significantly faster for large ingestion runs -- the same principle
   applies to any batch inference task.
"""

import os
import json
import sys
import time
import chromadb
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import (
    EMBEDDING_MODEL, CHROMA_DIR, CHROMA_COLLECTION,
    CHUNKS_PATH, DEFAULT_TOP_K
)

_model = None


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load and cache the embedding model across calls."""
    global _model
    if _model is None:
        print(f"  Loading embedding model: {EMBEDDING_MODEL}")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return embeddings.tolist()


def get_collection(readonly: bool = False) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if readonly:
        return client.get_collection(CHROMA_COLLECTION)
    return client.get_or_create_collection(CHROMA_COLLECTION)


def build_vector_store(batch_size: int = 50) -> None:
    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(
            f"Chunks file not found at {CHUNKS_PATH}. Run chunk.py first."
        )

    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Drop and recreate so reruns produce a clean store, not duplicates.
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(CHROMA_COLLECTION)
        print(f"  Dropped existing collection '{CHROMA_COLLECTION}'")
    except Exception:
        pass
    collection = client.create_collection(CHROMA_COLLECTION)

    total_batches = (len(chunks) + batch_size - 1) // batch_size
    t_total = time.time()

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_num = i // batch_size + 1

        t0 = time.time()
        embeddings = embed_texts([c["text"] for c in batch])
        elapsed = time.time() - t0

        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=embeddings,
            documents=[c["text"] for c in batch],
            metadatas=[{
                "source_topic": c["source_topic"],
                "source_title": c["source_title"],
                "source_url": c["source_url"],
                "chunk_index": c["chunk_index_in_doc"],
                "token_count": c["token_count"],
            } for c in batch],
        )
        print(f"  Batch {batch_num}/{total_batches}: {len(batch)} chunks embedded in {elapsed:.2f}s")

    print(f"\n✓ Vector store built: {len(chunks)} chunks in {time.time() - t_total:.1f}s → {CHROMA_DIR}")


def retrieve(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """
    Embed a query and return the top_k most similar chunks with their
    cosine distances. Distance (not similarity) is what ChromaDB returns:
    lower distance = more similar. This distinction matters when writing
    the self-healing threshold check.
    """
    collection = get_collection(readonly=True)
    query_embedding = embed_texts([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    for idx in range(len(results["ids"][0])):
        retrieved.append({
            "chunk_id": results["ids"][0][idx],
            "text": results["documents"][0][idx],
            "metadata": results["metadatas"][0][idx],
            "distance": round(results["distances"][0][idx], 4),
        })

    return retrieved


if __name__ == "__main__":
    build_vector_store()
