"""
classification/router.py

Lightweight ML classifier that predicts a query's topic category before
it hits the RAG pipeline. Two practical uses:

1. ROUTING: in a larger system, different categories might route to
   different retrieval collections, different system prompts, or different
   models entirely. Here it's a single collection, but the router still
   acts as a pre-filter for obvious out-of-scope queries.

2. OBSERVABILITY: logging category + confidence per query gives you a
   traffic breakdown over time -- what topics users actually ask about,
   how often queries are ambiguous (low confidence), which categories
   have the highest hallucination rates, etc.

Why classical ML (TF-IDF + Logistic Regression) rather than asking the
LLM to classify: deterministic, microseconds not seconds, auditable,
and no API cost. An LLM classifier makes sense when the categories are
complex or require reasoning; for routing a small fixed set of topics
with clear vocabulary, a fast classical model is the right tool.
"""

import os
import sys
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import ROUTER_MODEL_PATH

TRAINING_DATA = [
    # ai_ml
    ("What is a neural network?", "ai_ml"),
    ("How does machine learning work?", "ai_ml"),
    ("Explain artificial intelligence", "ai_ml"),
    ("What are convolutional neural networks used for?", "ai_ml"),
    ("How do CNNs process images?", "ai_ml"),
    ("What is deep learning?", "ai_ml"),
    ("Explain the transformer architecture", "ai_ml"),
    ("What is a large language model?", "ai_ml"),
    ("How does backpropagation work?", "ai_ml"),
    ("What is the difference between supervised and unsupervised learning?", "ai_ml"),
    # rag
    ("What is RAG in the context of LLMs?", "rag"),
    ("How does retrieval augmented generation reduce hallucination?", "rag"),
    ("Explain the RAG pipeline", "rag"),
    ("What is a vector database used for in RAG?", "rag"),
    ("How does chunking work in a RAG system?", "rag"),
    ("What is semantic search?", "rag"),
    ("Why do we use embeddings in retrieval?", "rag"),
    ("What is cosine similarity?", "rag"),
    # compliance
    ("What does GDPR require of companies?", "compliance"),
    ("Explain data protection regulations in the EU", "compliance"),
    ("What are the penalties for GDPR violations?", "compliance"),
    ("How does GDPR define personal data?", "compliance"),
    ("What is data anonymization?", "compliance"),
    ("What are user rights under GDPR?", "compliance"),
    # environment
    ("What causes climate change?", "environment"),
    ("How do renewable energy sources work?", "environment"),
    ("What is the impact of greenhouse gases?", "environment"),
    ("Explain solar and wind energy", "environment"),
    ("What is carbon neutrality?", "environment"),
    ("How do wind turbines generate electricity?", "environment"),
    # out_of_scope
    ("What's the weather like today?", "out_of_scope"),
    ("Can you book me a flight?", "out_of_scope"),
    ("What's your favorite movie?", "out_of_scope"),
    ("Help me write a poem about love", "out_of_scope"),
    ("What is the best pizza topping?", "out_of_scope"),
    ("Tell me a joke", "out_of_scope"),
]


def train_router() -> Pipeline:
    texts = [t for t, _ in TRAINING_DATA]
    labels = [l for _, l in TRAINING_DATA]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=1.0)),
    ])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    print("\nQuery router evaluation on held-out test split:\n")
    print(classification_report(y_test, preds, zero_division=0))

    os.makedirs(os.path.dirname(ROUTER_MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, ROUTER_MODEL_PATH)
    print(f"✓ Router model saved → {ROUTER_MODEL_PATH}")
    return pipeline


_router = None


def load_router() -> Pipeline:
    global _router
    if _router is None:
        if not os.path.exists(ROUTER_MODEL_PATH):
            print("  Router model not found — training now...")
            _router = train_router()
        else:
            _router = joblib.load(ROUTER_MODEL_PATH)
    return _router


def classify_query(query: str) -> dict:
    """
    Classify a query and return category + confidence.
    Low confidence on 'out_of_scope' is worth treating differently from
    high confidence -- a 0.52-confidence out-of-scope prediction might
    just be an ambiguous question, not a genuinely irrelevant one.
    """
    pipeline = load_router()
    label = pipeline.predict([query])[0]
    probs = pipeline.predict_proba([query])[0]
    confidence = round(float(max(probs)), 3)
    classes = pipeline.classes_.tolist()

    return {
        "query": query,
        "predicted_category": label,
        "confidence": confidence,
        "all_scores": {cls: round(float(p), 3) for cls, p in zip(classes, probs)},
    }


if __name__ == "__main__":
    train_router()
    print("\n--- Sample classifications ---")
    samples = [
        "What is the difference between RAG and fine-tuning?",
        "Tell me about GDPR fines",
        "How do solar panels work?",
        "What's a good recipe for pasta?",
    ]
    for q in samples:
        r = classify_query(q)
        print(f"  [{r['predicted_category']} / {r['confidence']}] {q}")
