# Phase 1 real documents — 2026-12-29

- Loaded 16 approved Job Tracker architecture documents into
  `data/job-tracker/`; removed the 2 sample fixtures.
- Source and privacy check recorded in `docs/document-allowlist.md`.
- Ingestion: `python ingest.py` → 16 docs, 462 chunks (700/100).
- Tests: `python -m unittest discover -s tests -v` → 11 passed.
- Evaluation rewritten against the real documents: 12 questions
  (10 normal, 2 unanswerable), every expected source present in `data/`.
- Not built yet: embeddings, retrieval, answer generation. No retrieval
  or accuracy score is claimed.
