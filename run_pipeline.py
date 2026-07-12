"""
run_pipeline.py

Runs every build step in order to set up the system from scratch:
  1. Fetch documents from Wikipedia
  2. Chunk documents
  3. Build vector store (embed + store)
  4. Train query classifier
  5. Run evaluation harness

After this completes successfully, start the API with:
  uvicorn src.api.main:app --reload
  → http://127.0.0.1:8000/docs
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(__file__))


def check_env():
    if not os.environ.get("HF_TOKEN"):
        print("ERROR: HF_TOKEN is not set.")
        print("  1. Get a token at https://huggingface.co/settings/tokens")
        print("  2. Copy .env.example to .env and set HF_TOKEN=your-token")
        print("  3. Run: source .env  (or set the variable in your shell)")
        sys.exit(1)

    # Smoke-test HF connectivity before spending time on ingestion
    print("Verifying HF Inference API access...")
    try:
        from huggingface_hub import InferenceClient
        from config import HF_TOKEN, HF_MODEL_ID
        client = InferenceClient(model=HF_MODEL_ID, token=HF_TOKEN)
        resp = client.chat_completion(
            messages=[{"role": "user", "content": "Reply with: OK"}],
            max_tokens=5,
        )
        print(f"  ✓ HF API accessible. Model: {HF_MODEL_ID}")
    except Exception as exc:
        print(f"  ✗ HF API check failed: {exc}")
        print("  Check your HF_TOKEN and that HF_MODEL_ID is accessible on your account tier.")
        sys.exit(1)


def banner(step: int, total: int, title: str):
    print(f"\n{'='*60}")
    print(f"STEP {step}/{total}: {title}")
    print(f"{'='*60}")


def main():
    check_env()

    banner(1, 5, "Fetching documents from Wikipedia")
    from src.ingestion.fetch import fetch_and_save
    fetch_and_save()

    banner(2, 5, "Chunking documents")
    from src.ingestion.chunk import chunk_all_documents
    chunk_all_documents()

    banner(3, 5, "Building vector store")
    from src.rag.vector_store import build_vector_store
    build_vector_store()

    banner(4, 5, "Training query classifier")
    from src.classification.router import train_router
    train_router()

    banner(5, 5, "Running evaluation")
    from evaluation.run_eval import run_evaluation
    run_evaluation()

    print("\n" + "="*60)
    print("SETUP COMPLETE")
    print("="*60)
    print("\nStart the API:")
    print("  uvicorn src.api.main:app --reload")
    print("\nInteractive docs:")
    print("  http://127.0.0.1:8000/docs")
    print("\nRun offline tests:")
    print("  pytest tests/ -v")


if __name__ == "__main__":
    main()
