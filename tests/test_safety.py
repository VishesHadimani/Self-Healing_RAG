"""
tests/test_safety.py

Unit tests for the PII scrubber. These run entirely offline -- no API key,
no model download, no network. Run with: pytest tests/test_safety.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.safety.pii_scrubber import scrub


def test_clean_query_passes_through():
    result = scrub("What is retrieval augmented generation?")
    assert result["contains_pii"] is False
    assert result["redacted_text"] == "What is retrieval augmented generation?"
    assert result["pii_found"] == {}


def test_email_detected_and_redacted():
    result = scrub("Contact me at alice@example.com for more info.")
    assert result["contains_pii"] is True
    assert "email" in result["pii_found"]
    assert "alice@example.com" not in result["redacted_text"]
    assert "[REDACTED_EMAIL]" in result["redacted_text"]


def test_phone_detected_and_redacted():
    result = scrub("Call me on 555-123-4567 anytime.")
    assert result["contains_pii"] is True
    assert "phone_us" in result["pii_found"]
    assert "555-123-4567" not in result["redacted_text"]


def test_ssn_detected_and_redacted():
    result = scrub("My SSN is 123-45-6789.")
    assert result["contains_pii"] is True
    assert "ssn" in result["pii_found"]
    assert "123-45-6789" not in result["redacted_text"]


def test_ip_detected_and_redacted():
    result = scrub("Server at 192.168.1.100 is down.")
    assert result["contains_pii"] is True
    assert "ip_v4" in result["pii_found"]
    assert "192.168.1.100" not in result["redacted_text"]


def test_multiple_pii_types():
    result = scrub("Email bob@corp.com or call 800-555-0199.")
    assert result["contains_pii"] is True
    assert "email" in result["pii_found"]
    assert "phone_us" in result["pii_found"]
    assert result["pii_type_count"] == 2


def test_findings_are_counts_not_values():
    """Ensure that the findings dict contains counts (ints), never the
    original PII values -- this is the key GDPR-safe logging property."""
    result = scrub("Email alice@example.com and bob@corp.com.")
    for key, value in result["pii_found"].items():
        assert isinstance(value, int), f"Expected int count for '{key}', got {type(value)}"
