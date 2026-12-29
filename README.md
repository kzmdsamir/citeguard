# CiteGuard

Grounded document QA with citations, refusal, and retrieval evaluation.

> Learning project, in progress. Phase 1: document loading, chunking with metadata, and evaluation questions over 16 real documents. Embeddings, retrieval, and answer generation are not built yet.

## Why

CiteGuard will answer only from a controlled document collection, cite the source for every answer, and refuse when the documents do not contain the answer. The name is the contract: **cite** the evidence, **guard** against invented answers.

## Current scope (Phase 1)

- Loads `.txt` and `.md` documents from `data/` (recursive, case-insensitive suffix).
- Splits documents into configurable chunks (default 700 characters, 100 overlap), preferring paragraph and heading boundaries.
- Preserves metadata per chunk: source file, chunk ID, section heading.
- Writes inspectable output to `chunks.jsonl` (generated, not committed).
- Corpus: 16 approved Job Tracker architecture documents in `data/job-tracker/` (see `docs/document-allowlist.md`), producing 462 chunks at the default settings.
- Evaluation: 12 questions in `eval/questions.jsonl` (10 normal, 2 unanswerable) with expected source and answer points.

Not built yet: embeddings, vector store, retrieval, LLM generation, API. No accuracy is claimed.

## Run

```bash
python ingest.py
python -m pytest -q   # if pytest is installed
python -m unittest discover -s tests -v   # no extra dependencies
```

Options: `python ingest.py --data data --out chunks.jsonl --chunk-size 700 --overlap 100`

## Roadmap

1. Phase 1 — loading, chunking, metadata, real documents, evaluation questions (issue #1)
2. Embeddings + vector store, top-k retrieval with sources
3. Retrieval evaluation (top-1/3/5 hit rate) before any LLM answers
4. Grounded answers with citations and unknown-answer refusal
5. FastAPI `/health` and `/ask`
6. Full evaluation + prompt-injection/security tests
7. Professional packaging and interview explanation

## Reports

- [Day 1 starter report](docs/reports/2026-12-29-day1-starter-report.md)
- [Phase 1 audit and hardening](docs/reports/2026-12-29-phase1-audit-hardening.md)
- [Phase 1 real documents](docs/reports/2026-12-29-phase1-real-documents.md)

## Data rule

Only documents the owner has the right to publish belong in `data/`. The current corpus is listed in `docs/document-allowlist.md`.
