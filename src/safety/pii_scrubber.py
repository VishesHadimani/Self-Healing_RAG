"""
safety/pii_scrubber.py

Detects and redacts common PII patterns before queries are logged
or sent to the LLM.

HONEST LIMITATIONS (state these in interviews, don't hide them):
- Regex catches structured PII (emails, phone numbers, SSNs, IPs, credit
  card patterns) reliably.
- It does NOT catch PII embedded in free text without a fixed format:
  "my friend Sarah Johnson at Acme Corp" -- name and employer are PII,
  neither is detectable by regex.
- Production-grade PII detection layers NER (Named Entity Recognition)
  on top of regex for exactly this reason. spaCy's NER or a dedicated
  model (Microsoft Presidio, AWS Comprehend) would be the next step.
- Stating this limitation honestly is a sign of engineering maturity,
  not incompetence. A system that claims complete PII detection via
  regex is more dangerous than one that honestly describes its scope.

GDPR relevance: Article 25 (data protection by design and by default)
requires appropriate technical measures to minimize personal data
processing. Running a scrubber before logging or passing data to a
third-party LLM API is a concrete implementation of this principle.
"""

import re

PII_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(
        r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"
    ),
    "phone_us": re.compile(
        r"\b(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b"
    ),
    "ssn": re.compile(
        r"\b[0-9]{3}-[0-9]{2}-[0-9]{4}\b"
    ),
    "credit_card": re.compile(
        r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b"
    ),
    "ip_v4": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"
    ),
    "uk_nino": re.compile(
        r"\b[A-Z]{2}[0-9]{6}[A-D]\b"
    ),
}


def scrub(text: str) -> dict:
    """
    Scan text for PII, redact matches, and return findings.
    Findings are logged as COUNTS only -- not the matched values.
    Logging counts (how many, what type) supports monitoring and audit
    without re-exposing the PII you just redacted.
    """
    redacted = text
    findings: dict[str, int] = {}

    for label, pattern in PII_PATTERNS.items():
        matches = pattern.findall(redacted)
        if matches:
            findings[label] = len(matches)
            redacted = pattern.sub(f"[REDACTED_{label.upper()}]", redacted)

    return {
        "original_char_count": len(text),
        "redacted_text": redacted,
        "pii_found": findings,
        "contains_pii": len(findings) > 0,
        "pii_type_count": len(findings),
    }


if __name__ == "__main__":
    test_cases = [
        ("Clean query", "What is retrieval augmented generation?"),
        ("Email", "Contact me at john.doe@example.com about the project."),
        ("Phone", "Call me on 555-123-4567 anytime."),
        ("SSN", "My SSN is 123-45-6789 for verification."),
        ("IP", "The server at 192.168.1.100 is down."),
        ("Multiple", "Email alice@corp.com or call 800-555-0199, SSN 987-65-4321."),
    ]

    for label, text in test_cases:
        result = scrub(text)
        status = "⚠️  PII" if result["contains_pii"] else "✓  Clean"
        print(f"{status} [{label}]")
        print(f"  Input:   {text}")
        print(f"  Output:  {result['redacted_text']}")
        print(f"  Found:   {result['pii_found']}\n")
