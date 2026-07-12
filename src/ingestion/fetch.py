"""
ingestion/fetch.py

Fetches Wikipedia articles defined in config.WIKIPEDIA_TOPICS and saves
them as plain text files with a manifest JSON for downstream steps.

Design note: saving raw text to disk (rather than passing it in memory)
means each pipeline step is independently restartable. If chunking fails
or you want to change chunk settings, you don't re-fetch all documents --
you just re-run from the chunk step. This matters at scale when documents
come from slow or rate-limited sources.
"""

import os
import json
import wikipedia
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import RAW_DIR, WIKIPEDIA_TOPICS


def fetch_and_save(topics: list[str] = WIKIPEDIA_TOPICS) -> list[dict]:
    os.makedirs(RAW_DIR, exist_ok=True)
    manifest = []

    for topic in topics:
        try:
            page = wikipedia.page(topic, auto_suggest=False)
        except wikipedia.exceptions.DisambiguationError as e:
            # Disambiguation: take the first suggestion rather than skipping.
            try:
                page = wikipedia.page(e.options[0], auto_suggest=False)
            except Exception as inner_exc:
                print(f"  [SKIP] Disambiguation fallback failed for '{topic}': {inner_exc}")
                continue
        except wikipedia.exceptions.PageError:
            print(f"  [SKIP] Page not found: '{topic}'")
            continue
        except Exception as exc:
            print(f"  [SKIP] Unexpected error for '{topic}': {exc}")
            continue

        safe_name = topic.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
        filepath = os.path.join(RAW_DIR, f"{safe_name}.txt")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(page.content)

        entry = {
            "topic": topic,
            "title": page.title,
            "url": page.url,
            "filepath": filepath,
            "char_count": len(page.content),
        }
        manifest.append(entry)
        print(f"  [OK] {page.title} — {len(page.content):,} chars → {os.path.basename(filepath)}")

    manifest_path = os.path.join(RAW_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n✓ Fetched {len(manifest)}/{len(topics)} documents. Manifest: {manifest_path}")
    return manifest


if __name__ == "__main__":
    fetch_and_save()
