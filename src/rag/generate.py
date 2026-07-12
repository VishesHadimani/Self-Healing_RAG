"""
rag/generate.py

Core RAG generation: retrieves relevant chunks, builds a grounded prompt,
calls the HF-hosted LLM, and returns the answer with enough metadata
for the self-healing layer to make decisions about.

The system prompt is the main lever for reducing hallucination in RAG --
explicitly instructing the model to use ONLY the provided context and to
acknowledge when it can't answer is what actually constrains generation,
not retrieval alone. Getting this prompt right matters more than most
people expect.
"""

import os
import sys
import time

from huggingface_hub import InferenceClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import HF_TOKEN, HF_MODEL_ID, GENERATION_MAX_TOKENS, GENERATION_TEMPERATURE, DEFAULT_TOP_K
from src.rag.vector_store import retrieve

_client = None


def get_client() -> InferenceClient:
    global _client
    if _client is None:
        if not HF_TOKEN:
            raise EnvironmentError(
                "HF_TOKEN is not set. Copy .env.example to .env and add your token."
            )
        _client = InferenceClient(model=HF_MODEL_ID, token=HF_TOKEN)
    return _client


SYSTEM_PROMPT = """You are a precise, factual question-answering assistant.

STRICT RULES:
1. Answer ONLY using information explicitly present in the CONTEXT provided below.
2. If the context does not contain sufficient information to answer the question, respond with exactly: "INSUFFICIENT_CONTEXT"
3. Do not use prior knowledge, do not guess, do not infer beyond what is stated.
4. Keep answers concise and directly responsive to the question.
5. At the end of your answer, cite which source title(s) you used, formatted as: [Source: Title]
"""


def build_context_block(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        title = c["metadata"]["source_title"]
        blocks.append(f"[Source: {title}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def call_llm(query: str, context_block: str) -> tuple[str, float]:
    """Call the HF Inference API and return (answer_text, generation_latency)."""
    client = get_client()
    user_message = f"CONTEXT:\n\n{context_block}\n\nQUESTION: {query}"

    t0 = time.time()
    response = client.chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=GENERATION_MAX_TOKENS,
        temperature=GENERATION_TEMPERATURE,
    )
    generation_latency = round(time.time() - t0, 3)
    answer = response.choices[0].message.content.strip()

    return answer, generation_latency


def generate(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    verbose: bool = False,
) -> dict:
    """
    Single RAG call: retrieve + generate.
    Returns a result dict that the self-healing layer reads to decide
    whether to trigger a retry.
    """
    t0 = time.time()

    t_ret = time.time()
    retrieved = retrieve(query, top_k=top_k)
    retrieval_latency = round(time.time() - t_ret, 3)

    context_block = build_context_block(retrieved)
    answer, generation_latency = call_llm(query, context_block)

    result = {
        "query": query,
        "answer": answer,
        "retrieved_chunks": retrieved,
        "retrieved_sources": list({c["metadata"]["source_title"] for c in retrieved}),
        "best_distance": retrieved[0]["distance"] if retrieved else 1.0,
        "retrieval_latency_s": retrieval_latency,
        "generation_latency_s": generation_latency,
        "total_latency_s": round(time.time() - t0, 3),
        "model_id": HF_MODEL_ID,
        "insufficient_context": answer.strip().startswith("INSUFFICIENT_CONTEXT"),
    }

    if verbose:
        print(f"\nQuery:   {query}")
        print(f"Sources: {result['retrieved_sources']}")
        print(f"Answer:  {answer[:300]}")
        print(f"Latency: {result['total_latency_s']}s (ret: {retrieval_latency}s, gen: {generation_latency}s)")

    return result


if __name__ == "__main__":
    result = generate(
        "What is retrieval-augmented generation and why does it reduce hallucination?",
        verbose=True,
    )
