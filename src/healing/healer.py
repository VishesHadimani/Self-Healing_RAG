"""
healing/healer.py

The self-healing layer. This is what distinguishes this project from a
standard RAG demo. It adds three failure-detection + correction mechanisms
that address real, documented failure modes of naive RAG:

MECHANISM 1 — Retrieval relevance gate
  Failure mode: the retriever returns chunks that are technically "closest"
  in vector space but still semantically irrelevant to the query (can
  happen when the query is out-of-domain or phrased very differently from
  the corpus). The cosine DISTANCE of the best chunk is a proxy for
  retrieval quality. If it's above the threshold, we don't trust the
  retrieval -- instead of generating a confident-sounding hallucination,
  we try query reformulation.

MECHANISM 2 — Query reformulation
  When retrieval fails the relevance gate, we ask the LLM to rephrase the
  query, then retry retrieval with the rephrased version. This is a common
  pattern in production RAG systems (sometimes called "HyDE" -- Hypothetical
  Document Embeddings -- or simply query expansion). Here we use a simpler
  version: just rephrase for clarity and semantic alignment with the corpus.

MECHANISM 3 — Faithfulness check (LLM-as-judge)
  Failure mode: the model generates an answer that sounds confident but
  goes beyond or contradicts the retrieved context. We run a second, much
  shorter LLM call that asks: "does this answer contradict or add
  information not present in this context?" and returns a confidence score.
  Below the faithfulness threshold, we retry generation with a more
  restrictive prompt. This is the "LLM-as-judge" evaluation pattern, used
  in production evaluation frameworks like RAGAS and TruLens.

Each mechanism logs what it found and what it did -- this log becomes the
"heal_log" in the response, which the evaluation harness reads to measure
self-heal trigger rates.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import (
    RETRIEVAL_DISTANCE_THRESHOLD,
    FAITHFULNESS_THRESHOLD,
    MAX_HEAL_RETRIES,
    HF_TOKEN,
    HF_MODEL_ID,
    GENERATION_MAX_TOKENS,
)
from src.rag.generate import generate, call_llm, build_context_block
from src.rag.vector_store import retrieve


# ── Mechanism 1: Retrieval relevance gate ────────────────────────────────────

def is_retrieval_relevant(result: dict) -> bool:
    """
    Returns True if the best retrieved chunk is likely relevant.
    Uses the cosine distance of the top-1 result as proxy for retrieval
    quality. Lower distance = more similar = more relevant.
    """
    return result["best_distance"] < RETRIEVAL_DISTANCE_THRESHOLD


# ── Mechanism 2: Query reformulation ─────────────────────────────────────────

REFORMULATION_PROMPT = """You are a search query optimizer.

The following question failed to retrieve relevant information from a knowledge base.
Rephrase it to be clearer, more specific, and more likely to match relevant documents.
Return ONLY the rephrased question, nothing else.

Original question: {query}
"""


def reformulate_query(query: str) -> str:
    """Ask the LLM to rephrase the query for better retrieval."""
    from huggingface_hub import InferenceClient
    client = InferenceClient(model=HF_MODEL_ID, token=HF_TOKEN)
    prompt = REFORMULATION_PROMPT.format(query=query)
    response = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=100,
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


# ── Mechanism 3: Faithfulness check ──────────────────────────────────────────

FAITHFULNESS_PROMPT = """You are a factual consistency checker.

Given the CONTEXT and the ANSWER below, determine whether the answer is
fully supported by the context (no contradictions, no information added
beyond what the context states).

Respond with ONLY a JSON object in this exact format:
{{"faithful": true, "confidence": 0.95, "reason": "brief reason"}}

CONTEXT:
{context}

ANSWER:
{answer}
"""


def check_faithfulness(answer: str, context_block: str) -> dict:
    """
    Run an LLM-as-judge call to score how faithful the answer is to the context.
    Returns a dict with 'faithful' (bool), 'confidence' (float), 'reason' (str).
    On parse failure, returns a conservative default (not faithful) rather than
    silently passing -- failing safe is the right default for a compliance-aware system.
    """
    import json as json_lib
    from huggingface_hub import InferenceClient

    client = InferenceClient(model=HF_MODEL_ID, token=HF_TOKEN)
    prompt = FAITHFULNESS_PROMPT.format(context=context_block[:2000], answer=answer)

    try:
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip()
        # Strip any markdown fences the model might add despite instructions
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json_lib.loads(raw)
        return {
            "faithful": bool(parsed.get("faithful", False)),
            "confidence": float(parsed.get("confidence", 0.0)),
            "reason": parsed.get("reason", ""),
        }
    except Exception as exc:
        # Parse failed -- default to "not faithful, confidence 0" (fail safe)
        return {
            "faithful": False,
            "confidence": 0.0,
            "reason": f"Faithfulness check parse error: {exc}",
        }


# ── Orchestrator ──────────────────────────────────────────────────────────────

def heal_and_answer(query: str, top_k: int = 4, verbose: bool = False) -> dict:
    """
    Full self-healing RAG call. Tries up to MAX_HEAL_RETRIES times, applying
    corrections at each attempt. Returns the best answer found, plus a
    heal_log that records every decision made (what was checked, what
    triggered, what changed).

    The heal_log is the key artifact for demonstrating this system in an
    interview or in the README: it shows the system's reasoning process,
    not just the final answer.
    """
    heal_log = []
    t_start = time.time()

    current_query = query
    final_result = None

    for attempt in range(MAX_HEAL_RETRIES + 1):
        is_retry = attempt > 0
        if verbose:
            print(f"\n{'[RETRY ' + str(attempt) + ']' if is_retry else '[ATTEMPT 1]'} Query: {current_query[:80]}")

        result = generate(current_query, top_k=top_k, verbose=False)

        # ── Check 1: retrieval relevance ──────────────────────────────────
        if not is_retrieval_relevant(result):
            log_entry = {
                "attempt": attempt + 1,
                "trigger": "low_retrieval_relevance",
                "best_distance": result["best_distance"],
                "threshold": RETRIEVAL_DISTANCE_THRESHOLD,
                "action": None,
            }

            if attempt < MAX_HEAL_RETRIES:
                new_query = reformulate_query(current_query)
                log_entry["action"] = "query_reformulation"
                log_entry["reformulated_query"] = new_query
                heal_log.append(log_entry)

                if verbose:
                    print(f"  ↳ Relevance gate failed (distance={result['best_distance']}). Reformulating...")
                    print(f"  ↳ New query: {new_query}")

                current_query = new_query
                continue  # retry with reformulated query
            else:
                log_entry["action"] = "max_retries_reached_returning_best_available"
                heal_log.append(log_entry)
                final_result = result
                break

        # ── Check 2: insufficient context signal ─────────────────────────
        if result["insufficient_context"]:
            log_entry = {
                "attempt": attempt + 1,
                "trigger": "insufficient_context_signal",
                "action": None,
            }
            if attempt < MAX_HEAL_RETRIES:
                new_query = reformulate_query(current_query)
                log_entry["action"] = "query_reformulation"
                log_entry["reformulated_query"] = new_query
                heal_log.append(log_entry)
                current_query = new_query
                if verbose:
                    print(f"  ↳ Model signaled insufficient context. Reformulating...")
                continue
            else:
                log_entry["action"] = "max_retries_reached"
                heal_log.append(log_entry)
                final_result = result
                break

        # ── Check 3: faithfulness ─────────────────────────────────────────
        context_block = build_context_block(result["retrieved_chunks"])
        faith = check_faithfulness(result["answer"], context_block)

        log_entry = {
            "attempt": attempt + 1,
            "trigger": None,
            "faithfulness_confidence": faith["confidence"],
            "faithfulness_reason": faith["reason"],
        }

        if not faith["faithful"] and faith["confidence"] < FAITHFULNESS_THRESHOLD:
            log_entry["trigger"] = "faithfulness_check_failed"

            if attempt < MAX_HEAL_RETRIES:
                log_entry["action"] = "retry_generation_with_stricter_prompt"
                heal_log.append(log_entry)

                if verbose:
                    print(f"  ↳ Faithfulness check failed (confidence={faith['confidence']:.2f}). Retrying generation...")

                # Retry generation on same chunks but make the constraint even stricter
                stricter_context = (
                    "IMPORTANT: Answer ONLY using verbatim facts from the context. "
                    "If uncertain, say INSUFFICIENT_CONTEXT.\n\n" + context_block
                )
                new_answer, gen_latency = call_llm(current_query, stricter_context)
                result["answer"] = new_answer
                result["generation_latency_s"] = gen_latency
                result["insufficient_context"] = new_answer.strip().startswith("INSUFFICIENT_CONTEXT")
                final_result = result
                log_entry_2 = {
                    "attempt": attempt + 1,
                    "trigger": None,
                    "action": "stricter_prompt_generation_complete",
                }
                heal_log.append(log_entry_2)
                break
            else:
                log_entry["action"] = "max_retries_reached"
                heal_log.append(log_entry)
                final_result = result
                break
        else:
            # All checks passed
            log_entry["trigger"] = None
            log_entry["action"] = "passed_all_checks"
            heal_log.append(log_entry)
            final_result = result
            if verbose:
                print(f"  ↳ All checks passed on attempt {attempt + 1}.")
            break

    if final_result is None:
        final_result = result

    final_result["heal_log"] = heal_log
    final_result["total_attempts"] = len(heal_log)
    final_result["was_healed"] = any(e.get("trigger") is not None for e in heal_log)
    final_result["total_latency_s"] = round(time.time() - t_start, 3)
    final_result["original_query"] = query

    return final_result


if __name__ == "__main__":
    result = heal_and_answer(
        "What is retrieval augmented generation?",
        verbose=True,
    )
    print("\n--- Heal Log ---")
    import json
    print(json.dumps(result["heal_log"], indent=2))
    print(f"\nWas healed: {result['was_healed']}")
