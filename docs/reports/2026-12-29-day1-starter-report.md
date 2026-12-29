# Day 1 starter report — 2026-12-29

Issue: #1

## What was built
- Honest README: Day 1 scope only, embeddings/retrieval/generation explicitly not built.
- `.gitignore` covering `.env`, caches, generated `chunks.jsonl`, and local vector stores.
- `ingest.py`: recursive TXT/Markdown loading (case-insensitive suffix), heading-aware sections,
  paragraph-first chunking (700 chars, 100 overlap, configurable), per-chunk metadata
  (source, chunk ID, section, index), empty-file warnings, JSONL output.
- `eval/questions.jsonl`: 6 starter questions (4 normal, 2 unanswerable) with expected
  source and expected answer points, plus a schema note in `eval/README.md`.
- `tests/test_ingest.py`: unit tests for chunking, sections, metadata, and eval schema.
- Two clearly labelled sample documents (placeholders to be replaced).

## Verification
- Unit tests and ingestion were run locally before pushing; real counts are recorded in the
  issue #1 verification comment.
- Generated `chunks.jsonl` is not committed.

## Not done yet
- Replace samples with 10-20 owned, privacy-checked documents.
- Expand evaluation to 10 questions against the real documents.
- Embeddings, retrieval, generation, API, and any accuracy claim: later milestones only.
