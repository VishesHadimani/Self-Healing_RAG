# Self-Healing RAG Pipeline

An end-to-end Retrieval-Augmented Generation system with automatic failure
detection and correction, built to address the real production limitations
of naive RAG. Includes query classification, PII anonymization, LLM-as-judge
faithfulness evaluation, and a FastAPI service with Docker support.

---

## Why "self-healing"

Standard RAG has two well-documented failure modes that a basic implementation
ignores:

1. **Bad retrieval**: the retriever returns chunks that are technically "closest"
   in vector space but semantically irrelevant to the query. The generation
   step then produces a confident-sounding answer grounded in the wrong content.

2. **Unfaithful generation**: the model generates an answer that goes beyond or
   contradicts the retrieved context — adding information from its parametric
   knowledge despite being instructed not to.

This system detects both failures at runtime and applies targeted corrections
before returning a response.

---

## System design

```
User query
    │
    ▼
┌─────────────────┐
│   PII Scrubber  │  Redacts emails, phones, SSNs before logging or
└────────┬────────┘  passing to any API  (GDPR — Art. 25)
         │
    ▼
┌─────────────────┐
│  Query Classifier│  TF-IDF + Logistic Regression routes query by topic.
│  (sklearn)       │  Out-of-scope queries gated before RAG call.
└────────┬────────┘
         │
    ▼
┌──────────────────────────────────────────────────────┐
│                 Self-Healing RAG Loop                │
│                                                      │
│  ┌──────────┐    ┌────────────┐    ┌─────────────┐  │
│  │ Retrieve │ →  │  Relevance │ →  │  Generate   │  │
│  │ (ChromaDB│    │   Gate     │    │  (HF LLM)   │  │
│  │ + MiniLM)│    │            │    │             │  │
│  └──────────┘    └─────┬──────┘    └──────┬──────┘  │
│                        │                  │          │
│              [FAIL] ←──┘        [FAIL] ←──┘          │
│                 │                   │                │
│         Query Reformulation   Faithfulness Check     │
│         (LLM rephrases)       (LLM-as-judge)         │
│                 │                   │                │
│                 └────── retry ──────┘                │
│                                                      │
└──────────────────────────────────────────────────────┘
         │
    ▼
FastAPI response with answer + heal_log + metadata
```

---

## Self-healing mechanisms

### 1. Retrieval relevance gate
After retrieval, the cosine distance of the top-1 chunk is checked against
a threshold (`RETRIEVAL_DISTANCE_THRESHOLD = 0.45`). If the best match is
still too far in embedding space to be trustworthy, the system triggers
query reformulation rather than generating an answer from irrelevant context.

### 2. Query reformulation
When the relevance gate fails, the LLM is asked to rephrase the original
query for better semantic alignment with the corpus. Retrieval is then retried
with the reformulated query. This is a lightweight implementation of the
query expansion / HyDE pattern used in production RAG systems.

### 3. Faithfulness check (LLM-as-judge)
After generation, a second short LLM call checks whether the answer is
fully supported by the retrieved context. The judge returns a structured
confidence score. Below the faithfulness threshold, the system retries
generation with a stricter prompt. This is the core pattern behind
production RAG evaluation frameworks like RAGAS and TruLens.

All healing decisions are logged in the `heal_log` field of every response.

---

## Stack

| Layer | Technology | Why |
|---|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) | Fast on CPU, no API cost, ~80MB download once |
| Vector store | ChromaDB (local persistent) | Zero infra setup for a demo, same retrieval logic as Pinecone/Weaviate |
| Generation | Hugging Face Inference API (Mistral-7B-Instruct) | Open-source, avoids proprietary API dependency |
| Classification | scikit-learn TF-IDF + Logistic Regression | Deterministic, microseconds, auditable |
| API | FastAPI + uvicorn | Industry-standard Python API framework |
| Containerization | Docker | Reproducible deployment, secrets via env vars |

---

## Project structure

```
self-healing-rag/
├── config.py                   # All constants and env vars in one place
├── run_pipeline.py             # One-command setup (fetch → chunk → embed → train → eval)
├── requirements.txt
├── Dockerfile
├── .env.example
│
├── src/
│   ├── ingestion/
│   │   ├── fetch.py            # Wikipedia → raw text files
│   │   └── chunk.py            # Text → overlapping token-counted chunks
│   ├── rag/
│   │   ├── vector_store.py     # Embed + store + retrieve
│   │   └── generate.py         # Core RAG generation
│   ├── healing/
│   │   └── healer.py           # Self-healing orchestration (the main differentiator)
│   ├── classification/
│   │   └── router.py           # Query topic classifier
│   ├── safety/
│   │   └── pii_scrubber.py     # PII detection and redaction
│   └── api/
│       └── main.py             # FastAPI application
│
├── evaluation/
│   ├── run_eval.py             # Evaluation harness
│   ├── BIAS_AND_FAIRNESS.md    # Responsible AI methodology
│   ├── results.csv             # Per-query results (generated)
│   └── summary.json            # Aggregate metrics (generated)
│
└── tests/
    ├── test_safety.py          # PII scrubber unit tests (offline)
    └── test_router.py          # Query classifier tests (offline)
```

---

## Setup

```bash
# 1. Clone and install
git clone https://github.com/VishesHadimani/Self-Healing_RAG.git
cd self-healing-rag
pip install -r requirements.txt

# 2. Set your Hugging Face token
cp .env.example .env
# Edit .env and set HF_TOKEN=your-token

# 3. Build everything (fetches docs, builds vector store, trains classifier, runs eval)
python run_pipeline.py

# 4. Start the API
uvicorn src.api.main:app --reload
# → http://127.0.0.1:8000/docs
```

### Docker

```bash
# Build
docker build -t self-healing-rag .

# Run (mount data/ so the vector store is available)
docker run -p 8000:8000 \
  -e HF_TOKEN=your-token \
  -v $(pwd)/data:/app/data \
  self-healing-rag
```

### Run offline tests (no API key needed)

```bash
pytest tests/ -v
```

---

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/query` | Full pipeline: scrub → classify → self-healing RAG |
| POST | `/query/raw` | Plain RAG without healing (for A/B comparison) |
| POST | `/classify` | Query classification only |

### Example request

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does RAG reduce hallucination?", "top_k": 4}'
```

### Example response (abbreviated)

```json
{
  "original_query": "How does RAG reduce hallucination?",
  "answer": "RAG reduces hallucination by grounding generation in retrieved context...",
  "retrieved_sources": ["Retrieval-augmented generation"],
  "predicted_category": "rag",
  "was_healed": false,
  "total_attempts": 1,
  "heal_log": [
    {"attempt": 1, "trigger": null, "action": "passed_all_checks", ...}
  ],
  "total_latency_s": 1.84
}
```

---

## Evaluation results

| Metric                     | Value         |
|:---------------------------|:--------------|
| Test Set Size              | 12            |
| Scorable Queries           | 11            |
| Retrieval Hit Rate         | 0.909 (90.9%) |
| Self-Heal Trigger Rate     | 1.0 (100.0%)  |
| Insufficient Context Rate  | 0.25 (25.0%)  |
| Avg Healed Latency         | 7.809 s       |
| Avg Raw Latency            | 1.274 s       |
| Avg Healing Overhead       | 6.535 s       |

---

## Responsible AI

See [`evaluation/BIAS_AND_FAIRNESS.md`](evaluation/BIAS_AND_FAIRNESS.md) for
a full description of bias sources, evaluation methodology, and GDPR-relevant
data handling decisions.

Summary of measures taken:
- PII scrubbing before any logging or LLM API call
- Public-only corpus (no user or personal data ingested)
- Query text not persisted by default
- API secrets via environment variables, never in source

---

## Honest scope and limitations

- **Generation quality**: open-source instruction-tuned models served via
  the free HF Inference API are generally lower quality than proprietary
  APIs. The architecture is the point here, not squeezing maximum answer
  quality from a free-tier model.
- **Faithfulness check cost**: the LLM-as-judge call adds a second generation
  call per query when faithfulness fails. In a cost-sensitive production
  system, you'd gate this on query category, use a smaller judge model, or
  cache faithfulness scores for repeated queries.
- **Corpus size**: 8 Wikipedia articles is a proof-of-concept, not a
  production knowledge base. The pipeline is identical at larger scale;
  only the ingestion time and vector store size change.
