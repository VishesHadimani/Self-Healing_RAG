"""
tests/test_router.py

Tests for the query classifier. Trains on the built-in training data
so no pre-existing model file is required. Run with:
  pytest tests/test_router.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.classification.router import train_router, classify_query


def setup_module():
    """Train the router once before any tests in this module run."""
    train_router()


def test_classify_returns_required_keys():
    result = classify_query("What is a neural network?")
    assert "predicted_category" in result
    assert "confidence" in result
    assert "all_scores" in result
    assert 0.0 <= result["confidence"] <= 1.0


def test_ai_ml_query_classified_correctly():
    result = classify_query("Explain how deep learning works")
    assert result["predicted_category"] == "ai_ml"


def test_rag_query_classified_correctly():
    result = classify_query("How does retrieval augmented generation work?")
    assert result["predicted_category"] == "rag"


def test_out_of_scope_query_flagged():
    result = classify_query("What is the best pizza topping?")
    assert result["predicted_category"] == "out_of_scope"


def test_confidence_is_float_between_0_and_1():
    result = classify_query("Tell me about GDPR")
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["confidence"] <= 1.0


def test_all_scores_sum_to_approximately_one():
    result = classify_query("What is climate change?")
    total = sum(result["all_scores"].values())
    assert abs(total - 1.0) < 0.01
