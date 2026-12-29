# Phase 2 — Embeddings and vector search

Date: 2026-12-29
Issue: #3
Branch: `phase2-embeddings-vectordb`

## Result

CiteGuard can now embed its 462 real document chunks locally, persist them in
a FAISS index, and return the top 5 semantically relevant chunks with source
metadata and cosine-similarity scores. This is retrieval only: no LLM answer,
citation generation, refusal behaviour, or retrieval-accuracy claim yet.

## Environment checked before model download

- Linux x86_64, 4 CPU cores
- 7.8 GiB RAM total, 1.7 GiB available at the check
- 126 GiB free disk
- Python 3.12.3, project virtual environment
- No NVIDIA GPU detected; CPU-only execution

Installed and verified:

- `torch==2.16.0+cpu`
- `sentence-transformers==6.3.0`
- `faiss-cpu==1.16.1`
- `numpy==2.6.0`

## Model and store decision

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Embedding dimension: 384
- Main `model.safetensors` file: 90,868,376 bytes
- Store: FAISS `IndexFlatIP` over L2-normalized vectors
- Score: cosine similarity; higher means closer

FAISS was chosen over Chroma for this 462-chunk local corpus because exact
search is simple to inspect and explain, the index is one local file, and
metadata stays in plain JSONL beside it. The full comparison is in
`docs/architecture/phase2-vector-store-decision.md`.

## Implementation

- `vector_store.py` validates `chunks.jsonl`, embeds chunk text locally,
  writes `index.faiss`, `metadata.jsonl`, and `manifest.json` to the
  gitignored `.citeguard-index/` directory, and replaces the whole index on
  rebuild so chunk IDs do not duplicate.
- Query embedding uses the model and revision recorded in the manifest.
- Results contain rank, chunk ID, source, section, index, score, metric, and
  chunk text.
- Empty queries, missing indexes, invalid `top_k`, duplicate chunk IDs, and
  malformed chunk records fail with explicit errors.
- `requirements.txt` pins the Phase 2 dependencies. Linux setup installs the
  CPU PyTorch wheel first to avoid CUDA packages.

## Verification

Phase 1 baseline re-verified before Phase 2 work:

```text
python3 -m unittest discover -s tests -v
Ran 11 tests — OK

python3 ingest.py
TOTAL: 16 docs, 462 chunks (size=700, overlap=100)
```

Full suite after Phase 2, using deterministic fake embeddings for the new
unit tests and the real FAISS library:

```text
.venv/bin/python -m unittest discover -s tests -v
Ran 16 tests in 0.099s — OK
```

The 5 new tests cover metadata round-trip and ranking, re-index replacement,
`top_k` larger than the corpus, invalid `top_k`, empty query, missing index,
and chunk validation. They do not load the real embedding model.

Real indexing:

```text
.venv/bin/python vector_store.py index
{
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "model_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
  "dimension": 384,
  "chunk_count": 462,
  "metric": "cosine_similarity",
  "store": "faiss IndexFlatIP over L2-normalized vectors",
  "elapsed_seconds": 75.198
}
Indexed 462 chunks -> .citeguard-index
```

Generated local index size was 1.1 MB total: `index.faiss` 696 KB,
`metadata.jsonl` 328 KB, and `manifest.json` 4 KB. None is committed.

## Real query smoke results

Three existing evaluation questions were run against the real index. These
are smoke observations, not a retrieval evaluation.

### q03 — expected source ranked first

Question: “How many MCP tools, resources, and prompts does each surface expose?”

1. `job-tracker/MCP_TOOLS_RESOURCES_PROMPTS.md#0` — 0.542254
2. `job-tracker/MCP_ARCHITECTURE.md#25` — 0.497618
3. `job-tracker/MCP_ARCHITECTURE.md#20` — 0.486173
4. `job-tracker/GLOSSARY.md#13` — 0.437711
5. `job-tracker/SYSTEM_OVERVIEW.md#12` — 0.431146

### q05 — expected source ranked fourth

Question: “How is a personal access token stored after creation?”

1. `job-tracker/GLOSSARY.md#7` — 0.498835
2. `job-tracker/DATABASE_ARCHITECTURE.md#22` — 0.466342
3. `job-tracker/DATABASE_ARCHITECTURE.md#26` — 0.434020
4. `job-tracker/API_REFERENCE.md#38` — 0.427494
5. `job-tracker/BACKEND_ARCHITECTURE.md#31` — 0.426918

The expected source was present in the top 5 but not first. Phase 3 must
measure this properly across the evaluation set before any tuning claim.

### q11 — unanswerable question still returns nearest chunks

Question: “What is the monthly hosting bill for the production deployment?”

1. `job-tracker/DEPLOYMENT_INFRASTRUCTURE.md#0` — 0.429632
2. `job-tracker/TECHNICAL_DEBT_AND_ROADMAP.md#2` — 0.346252
3. `job-tracker/SYSTEM_OVERVIEW.md#15` — 0.332175
4. `job-tracker/FRONTEND_ARCHITECTURE.md#56` — 0.326690
5. `job-tracker/SYSTEM_OVERVIEW.md#19` — 0.314392

Vector search always returns nearest neighbours, even when none answers the
question. Refusal is therefore a later generation/evaluation responsibility,
not something a similarity score alone proves.

## Independent verification

| Check | Result |
| --- | --- |
| Python | 3.14.4, fresh virtual environment |
| Dependencies | `torch==2.16.0+cpu`, `sentence-transformers==6.3.0`, `faiss-cpu==1.16.1`, `numpy==2.6.0` |
| Unit tests | 16/16 passed (11 ingestion + 5 vector store) |
| Ingestion | 16 documents, 462 chunks (size 700, overlap 100) |
| Indexing | 462 chunks, 384 dimensions, 10.178 s, 1.0 MB total |
| q03 expected source | Rank 1, score 0.542254 |
| q05 expected source | Rank 4, score 0.427494 |
| q11 unanswerable | Nearest chunks returned, as documented |

An informal check over the 10 normal evaluation questions found the expected
source in the top 1 for 6 questions, top 3 for 9, and top 5 for 9; q10
missed the top 5. This is a smoke observation, not the Phase 3 retrieval
evaluation. Generated files (`chunks.jsonl`, `.citeguard-index/`, `.venv/`)
remained untracked.

## Further reading

- [Phase 2 developer learning guide](../architecture/phase2-embeddings-vector-search-developer-learning-guide.md)
  — embeddings mathematics, FAISS/cosine walkthrough, code tour, interview
  preparation, exercises, and knowledge check. This report remains the
  authoritative record of implementation and verification.

## Limitations and next step

- No retrieval hit rate has been measured yet.
- No LLM, grounded answer, citation, refusal, FastAPI, or security test exists
  in this phase.
- CI remains blocked because the available GitHub token lacks `workflow`
  scope; tests were run locally in the project virtual environment.
- Next step: Phase 3 retrieval evaluation over an expanded question set,
  measuring top-1, top-3, and top-5 expected-source hit rates and recording
  failures before changing chunking, model, or `top_k`.
