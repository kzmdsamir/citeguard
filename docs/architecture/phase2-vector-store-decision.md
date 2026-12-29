# Phase 2 vector store decision: FAISS

Date: 2026-12-29
Status: accepted for Phase 2

## Context

CiteGuard has 462 chunks. Phase 2 needs local persistence, top-5 semantic
retrieval, and full chunk metadata (`chunk_id`, `source`, `section`, `index`,
`text`) without adding a server or paid service.

## Comparison

| Area | FAISS | Chroma |
| --- | --- | --- |
| Setup | One `faiss-cpu` wheel; index is a local file | Larger dependency set and local database directory |
| Persistence | `index.faiss` plus explicit metadata/manifest files | Built-in persistent collection |
| Metadata | Stored beside the index in `metadata.jsonl`; filtering is application code | Built-in metadata storage and filtering |
| Metric | `IndexFlatIP` over L2-normalized vectors gives exact cosine similarity; higher is closer | Configurable distance space; score meaning depends on collection settings |
| Inspectability | Metadata and manifest are plain text; exact search is easy to explain | Convenient API, but storage internals are less direct |
| Fit for 462 chunks | Exact search is effectively instant and avoids approximate-index tuning | Also works, but more machinery than this corpus needs |

## Decision

Use FAISS `IndexFlatIP` with L2-normalized embeddings. The score returned by
CiteGuard is cosine similarity, so a higher score means a closer chunk.

The local index directory contains:

- `index.faiss` — vectors only
- `metadata.jsonl` — one chunk record per vector, in index order
- `manifest.json` — model name, dimension, chunk count, and metric

The whole directory is generated locally and excluded from Git. Rebuilding
replaces all three files, so chunk IDs are not duplicated.

## Trade-off

FAISS does not provide metadata filtering or concurrent database behaviour.
That is acceptable for a single-user local corpus of 462 chunks. If CiteGuard
later needs multi-user access, frequent updates, or filtered retrieval at a
larger scale, this decision should be revisited rather than stretched.
