# Bias & Fairness Evaluation Methodology

This document describes how this system should be evaluated for bias and
what data-handling decisions were made with GDPR-style principles in mind.
It is a methodology specification, not a completed audit — written to
demonstrate the evaluation approach a production deployment requires.

---

## Where bias can enter this system

### 1. Corpus bias
If the knowledge base underrepresents certain perspectives or communities,
the retriever will systematically surface a narrower range of viewpoints —
even with a perfectly fair retrieval algorithm. This is a data problem, not
a model problem, and it persists regardless of how sophisticated the
retrieval or generation layers are.

### 2. Phrasing / demographic sensitivity
The same question phrased with different vocabulary, register (formal vs
informal), or cultural framing can retrieve different chunks or generate
answers with different tone or completeness. This is a real failure mode in
production RAG systems that embedding-based retrieval does not automatically
fix: semantic similarity is learned from training data that itself has
representation biases.

### 3. LLM generation bias
The underlying Hugging Face generation model carries biases from its
pre-training and instruction-tuning data. These can surface in language
choices, implicit framing, and the confidence with which different topics
are described — even when the retrieved context is neutral.

### 4. Self-healing layer differential treatment
If the relevance distance threshold is miscalibrated, certain query
phrasings or topic categories could disproportionately trigger the healing
layer. Tracking self-heal trigger rates by query category (available in
`evaluation/results.csv`) surfaces this if it occurs.

---

## Evaluation methodology (how to test for the above)

### Paraphrase robustness test
Take 5-10 representative queries and write 3-4 phrasings of each (formal,
informal, different vocabulary, non-native-English phrasing). Run all
phrasings through the pipeline and check:
- Do they retrieve the same source documents?
- Are the generated answers substantively consistent?

High variance across phrasings of the same question signals embedding bias
toward specific writing styles.

### Topic coverage audit
Manually inspect retrieved chunks and generated answers for any topics with
demographic dimensions in the corpus (e.g., GDPR's discussion of "special
category" data, climate change's disproportionate impact on certain
populations). Verify that retrieved content represents the range present in
the source documents, not a systematically filtered subset.

### Confidence calibration check
Compare the query classifier's confidence scores against ground truth
category labels. Systematically low confidence on any one category suggests
that category's training examples are underrepresented or lexically
ambiguous.

---

## Data handling (GDPR-relevant decisions)

### PII anonymization (`src/safety/pii_scrubber.py`)
Regex-based detection and redaction of emails, phone numbers, SSNs,
credit card patterns, and IPv4 addresses before queries are logged or
passed to the LLM API. Findings are logged as counts only (type + how many)
— never the original matched values.

### Public corpus only
The knowledge base consists entirely of public Wikipedia content. No
user-submitted, proprietary, or personal data is ingested into the vector
store.

### No query persistence by default
The API does not log full query text by default. The PII scrubber runs
before any logging to ensure that even if logging is added, PII-containing
queries are not persisted in readable form.

### Secrets management
API tokens (`HF_TOKEN`) are loaded from environment variables, never
hardcoded in source or baked into Docker images. The `.gitignore` excludes
`.env` files and the generated data directory.

---

## Honest scope statement

This is a proof-of-concept system on a small corpus (8 Wikipedia articles)
with a 12-query evaluation set. Bias evaluation at this scale can identify
methodology and surface obvious issues, but cannot produce statistically
meaningful claims about system fairness at production scale. A production
deployment handling real user queries would require:

- A much larger, usage-derived query evaluation set
- A diverse panel of human evaluators for qualitative review
- Automated fairness metrics (e.g. demographic parity in retrieval,
  equal error rates across query phrasings)
- Ongoing monitoring, not a one-time audit
