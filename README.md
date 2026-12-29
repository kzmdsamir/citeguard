# CiteGuard

Grounded document QA with citations, refusal, and retrieval evaluation.

> Learning project, in progress. Phase 3: retrieval evaluation over 462 chunks from 16 real documents. Answer generation is not built yet.

## Why

CiteGuard will answer only from a controlled document collection, cite the source for every answer, and refuse when the documents do not contain the answer. The name is the contract: **cite** the evidence, **guard** against invented answers.

## Current scope (Phases 1–3)

- Loads `.txt` and `.md` documents from `data/` (recursive, case-insensitive suffix).
- Splits documents into configurable chunks (default 700 characters, 100 overlap), preferring paragraph and heading boundaries.
- Preserves metadata per chunk: source file, chunk ID, section heading.
- Writes inspectable output to `chunks.jsonl` (generated, not committed).
- Corpus: 16 approved Job Tracker architecture documents in `data/job-tracker/` (see `docs/document-allowlist.md`), producing 462 chunks at the default settings.
- Evaluation: 20 questions in `eval/questions.jsonl` (18 normal, 2 unanswerable) with expected source and answer points.
- Retrieval quality: expected source in top 1 for 8/18, top 3 for 14/18, and top 5 for 17/18 normal questions; MRR@5 0.6194. See `docs/reports/2026-12-29-phase3-retrieval-evaluation.md`.
- Embeddings: local `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384 dimensions.
- Vector store: FAISS `IndexFlatIP` over L2-normalized vectors, so the returned score is cosine similarity (higher is closer). See `docs/architecture/phase2-vector-store-decision.md`.
- Retrieval: top-5 chunks by default, each with rank, chunk ID, source, section, index, score, and text. Embeddings include source/section context; returned text is unchanged. The generated `.citeguard-index/` directory is local only and not committed.

Not built yet: LLM generation, citations/refusal behaviour, API. Retrieval metrics measure expected-source rank only, not answer correctness.

## Run

Phase 1 ingestion needs no extra dependencies:

```bash
python ingest.py
python -m unittest discover -s tests -v
```

Phase 2 retrieval uses a virtual environment. On Linux, install CPU-only
PyTorch first so pip does not download CUDA packages:

```bash
python -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
.venv/bin/pip install -r requirements.txt
.venv/bin/python ingest.py
.venv/bin/python vector_store.py index
.venv/bin/python vector_store.py query "How many MCP tools are exposed?" --top-k 5
.venv/bin/python evaluate_retrieval.py --out eval/retrieval-results.json
.venv/bin/python -m unittest discover -s tests -v
```

On Windows, activate the environment with `.venv\Scripts\activate`, then use
`python` in place of `.venv/bin/python`.

Options: `python ingest.py --data data --out chunks.jsonl --chunk-size 700 --overlap 100`

## Roadmap

1. Phase 1 — loading, chunking, metadata, real documents, evaluation questions (issue #1)
2. Phase 2 — embeddings + FAISS vector store, top-k retrieval with sources (issue #3)
3. Phase 3 — retrieval evaluation, top-1/3/5 hit rate before any LLM answers (issue #5)
4. Grounded answers with citations and unknown-answer refusal
5. FastAPI `/health` and `/ask`
6. Full evaluation + prompt-injection/security tests
7. Professional packaging and interview explanation

## Reports

- [Day 1 starter report](docs/reports/2026-12-29-day1-starter-report.md)
- [Phase 1 audit and hardening](docs/reports/2026-12-29-phase1-audit-hardening.md)
- [Phase 1 real documents](docs/reports/2026-12-29-phase1-real-documents.md)
- [Phase 2 embeddings and vector search](docs/reports/2026-12-29-phase2-embeddings-vectordb.md)
- [Phase 2 developer learning guide](docs/architecture/phase2-embeddings-vector-search-developer-learning-guide.md)
- [Phase 2 vector store decision](docs/architecture/phase2-vector-store-decision.md)
- [Phase 3 retrieval evaluation](docs/reports/2026-12-29-phase3-retrieval-evaluation.md)
- [Phase 3 developer learning guide](docs/architecture/phase3-retrieval-evaluation-developer-learning-guide.md)

## Data rule

Only documents the owner has the right to publish belong in `data/`. The current corpus is listed in `docs/document-allowlist.md`.
