# Phase 1 audit and hardening — 2026-12-29

Baseline: commit e1842b0, 7 tests passed, ingestion 2 sample docs / 2 chunks
(290 and 279 chars). That proved loading and schema only — not overlap,
Markdown sections, or recursive discovery, because both samples are short
flat .txt files.

## Problems found
- Invalid UTF-8 raised an uncaught traceback.
- All-empty documents exited 0 with an empty output file.
- Invalid chunk config via CLI raised a traceback.
- Eval set had 6 fixture questions, below the 10-question target.
- No CI workflow. No real-document allowlist record.

## Changes
- `ingest.py`: invalid UTF-8 files are skipped with a warning; no chunks
  produced exits 1; invalid config exits 2 with a clear message.
- Tests 7 → 11: actual overlapping content between chunks (word-aligned,
  close to but not always exactly 100 chars), long no-space text, invalid
  configs, nested recursive discovery with relative paths, Markdown section
  transitions including text before first heading, bad UTF-8, whitespace-only,
  missing directory.
- Eval fixture set expanded to 10 questions (8 normal, 2 unanswerable),
  still temporary sample-based, not real-document evaluation.
- CI workflow prepared but push blocked: token lacks workflow scope. Not in repo yet.
- `docs/document-allowlist.md` template; real docs Blocked pending owner approval.

## Evidence
- `python -m unittest discover -s tests -v` — 11 tests, OK.
- `python ingest.py` — TOTAL: 2 docs, 2 chunks (size=700, overlap=100).

## Remaining blockers
10–20 approved owned documents and a 10-question eval against them.
Issue #1 stays open until then. No embeddings/retrieval/LLM claim.
