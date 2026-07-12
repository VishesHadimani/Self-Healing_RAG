"""
api/main.py

FastAPI service exposing the self-healing RAG pipeline as a real HTTP API.

Endpoints:
  POST /query         Full pipeline: scrub → classify → heal_and_answer
  POST /query/raw     RAG only, no healing (useful for A/B comparison)
  POST /classify      Query classification only
  GET  /health        Liveness check

The /query vs /query/raw split is intentional and interview-worthy: it
lets you compare healed vs unhealed outputs on the same query, which is
exactly the kind of A/B comparison you'd run in production to measure
whether the healing layer is actually helping (or adding latency for no
benefit on simple queries).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.healing.healer import heal_and_answer
from src.rag.generate import generate
from src.classification.router import classify_query
from src.safety.pii_scrubber import scrub

app = FastAPI(
    title="Self-Healing RAG API",
    description=(
        "A RAG pipeline with self-corrective retrieval, query reformulation, "
        "LLM-as-judge faithfulness checking, PII anonymization, and topic routing."
    ),
    version="1.0.0",
    docs_url="/docs",
)


# ── Request / Response schemas ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Natural language question")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of chunks to retrieve")


class HealLogEntry(BaseModel):
    attempt: int
    trigger: str | None
    action: str | None
    best_distance: float | None = None
    faithfulness_confidence: float | None = None
    reformulated_query: str | None = None


class QueryResponse(BaseModel):
    original_query: str
    final_query: str
    answer: str
    retrieved_sources: list[str]
    predicted_category: str
    classification_confidence: float
    pii_detected: bool
    pii_types_found: list[str]
    was_healed: bool
    total_attempts: int
    heal_log: list[dict]
    total_latency_s: float
    model_id: str


class RawQueryResponse(BaseModel):
    query: str
    answer: str
    retrieved_sources: list[str]
    best_distance: float
    retrieval_latency_s: float
    generation_latency_s: float
    total_latency_s: float
    model_id: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["system"])
def health_check():
    """Liveness check for deployment health monitoring."""
    return {"status": "ok", "service": "self-healing-rag"}


@app.post("/classify", tags=["routing"])
def classify_endpoint(request: QueryRequest):
    """
    Run only the query classifier. Useful for understanding routing
    behaviour independently of the full (slower) RAG pipeline.
    """
    return classify_query(request.query)


@app.post("/query/raw", response_model=RawQueryResponse, tags=["rag"])
def raw_query_endpoint(request: QueryRequest):
    """
    Plain RAG call without any healing. Use this alongside /query to
    compare healed vs unhealed outputs on the same query -- the
    latency difference tells you the cost of healing; the answer
    difference tells you whether it was worth it.
    """
    pii_result = scrub(request.query)
    safe_query = pii_result["redacted_text"]

    try:
        result = generate(safe_query, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Generation error: {exc}")

    return RawQueryResponse(
        query=request.query,
        answer=result["answer"],
        retrieved_sources=result["retrieved_sources"],
        best_distance=result["best_distance"],
        retrieval_latency_s=result["retrieval_latency_s"],
        generation_latency_s=result["generation_latency_s"],
        total_latency_s=result["total_latency_s"],
        model_id=result["model_id"],
    )


@app.post("/query", response_model=QueryResponse, tags=["rag"])
def query_endpoint(request: QueryRequest):
    """
    Full pipeline:
      1. PII scrub the incoming query (GDPR compliance)
      2. Classify query topic (routing / observability)
      3. Gate out-of-scope queries before they waste a generation call
      4. Run the self-healing RAG pipeline
    """
    # Step 1: PII scrub
    pii_result = scrub(request.query)
    safe_query = pii_result["redacted_text"]

    # Step 2: Classify
    classification = classify_query(safe_query)

    # Step 3: Gate out-of-scope with high confidence
    if (
        classification["predicted_category"] == "out_of_scope"
        and classification["confidence"] >= 0.75
    ):
        raise HTTPException(
            status_code=422,
            detail={
                "error": "out_of_scope",
                "message": "This query appears to be outside the knowledge base's topic coverage.",
                "predicted_category": classification["predicted_category"],
                "confidence": classification["confidence"],
                "suggestion": "Try asking about AI/ML, RAG, GDPR, or climate/energy topics.",
            },
        )

    # Step 4: Self-healing RAG
    try:
        result = heal_and_answer(safe_query, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Pipeline error: {exc}")

    return QueryResponse(
        original_query=request.query,
        final_query=result.get("query", safe_query),
        answer=result["answer"],
        retrieved_sources=result["retrieved_sources"],
        predicted_category=classification["predicted_category"],
        classification_confidence=classification["confidence"],
        pii_detected=pii_result["contains_pii"],
        pii_types_found=list(pii_result["pii_found"].keys()),
        was_healed=result["was_healed"],
        total_attempts=result["total_attempts"],
        heal_log=result["heal_log"],
        total_latency_s=result["total_latency_s"],
        model_id=result["model_id"],
    )
