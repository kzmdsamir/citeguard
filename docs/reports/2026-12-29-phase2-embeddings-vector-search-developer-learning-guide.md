# CiteGuard Phase 2 Developer Learning Guide — Embeddings and Vector Search

Date: 2026-12-29
Status: Phase 2 merged to `main` (PR #4, issue #3 closed)

This guide teaches how CiteGuard Phase 2 actually works, using
[`vector_store.py`](../../vector_store.py) as the source of truth for code
behaviour, the [Phase 2 engineering report](2026-12-29-phase2-embeddings-vectordb.md)
for recorded measurements, and the
[vector store decision](../architecture/phase2-vector-store-decision.md) for the
FAISS-versus-Chroma choice. It supplements the engineering report; it does not
replace it.

> **The one-sentence version:** Phase 2 turns each of CiteGuard's 462 document
> chunks into a 384-number vector that represents its meaning, stores those
> vectors in a local FAISS index, and retrieves the five chunks whose vectors
> are closest to a question's vector. It retrieves evidence. It does not
> generate answers.

## 1. Phase 2 overview

### What Phase 1 could do

Phase 1 loaded 16 approved Job Tracker architecture documents from
`data/job-tracker/`, split them into 462 chunks (700 characters, 100 overlap),
attached metadata (`chunk_id`, `source`, `section`, `index`, `text`), and wrote
`chunks.jsonl`. That is a pile of labelled text. Nothing could search it by
meaning.

### What Phase 2 adds

1. **Embedding** — each chunk's text is converted into a 384-dimensional
   vector by a local model, `sentence-transformers/all-MiniLM-L6-v2`.
2. **Vector storage** — the vectors are persisted in a FAISS index on disk,
   with the original chunk records kept beside it.
3. **Semantic retrieval** — a question is embedded with the same model and
   FAISS returns the top-k (default 5) closest chunks with source metadata
   and cosine-similarity scores.

### Six different jobs — do not confuse them

| Stage | Question it answers | CiteGuard status |
| --- | --- | --- |
| Ingestion | Which documents may enter the system? | Phase 1, done |
| Chunking | How is a document split into retrievable pieces? | Phase 1, done |
| Embedding | How is text represented as numbers? | Phase 2, done |
| Vector storage | Where do the numbers live between runs? | Phase 2, done |
| Semantic retrieval | Which chunks are closest in meaning to a question? | Phase 2, done |
| Answer generation | How is a grounded answer written and cited? | Not built |

Phase 2 is therefore **not complete RAG question answering**. There is no LLM
call, no generated answer, no citation validation, no refusal mechanism, and
no API. A high similarity score means "semantically close", never "this chunk
contains a correct answer".

### Why semantic search instead of keyword search?

Keyword search matches exact words. A question asking "How is a personal
access token stored after creation?" (eval question q05) shares few exact
words with a chunk that says only a hash and prefix are kept. Embeddings place
texts with related meaning near each other in vector space, so retrieval can
find relevant passages even when wording differs. The trade-off is that
semantic closeness is fuzzy: q05's expected source ranked fourth, not first,
and an unanswerable question still returns five nearest chunks (Section 8).

## 2. Architecture and data flow

Indexing and querying are separate workflows. Indexing is expensive and runs
when the corpus changes; querying reuses the saved index and embeds only the
question.

```mermaid
flowchart TD
    subgraph Indexing["Indexing workflow (run when documents change)"]
        A["16 approved documents<br/>data/job-tracker/"] --> B["ingest.py<br/>chunking 700/100"]
        B --> C["chunks.jsonl<br/>462 chunks + metadata"]
        C --> D["load_chunks()<br/>validate records"]
        D --> E["SentenceTransformerEmbedder<br/>all-MiniLM-L6-v2, CPU"]
        E --> F["462 vectors × 384 dimensions"]
        F --> G["_normalized()<br/>L2 normalization"]
        G --> H["FAISS IndexFlatIP"]
        H --> I[".citeguard-index/index.faiss"]
        C --> J[".citeguard-index/metadata.jsonl"]
        K["model, revision, dimension,<br/>count, metric"] --> L[".citeguard-index/manifest.json"]
    end
    subgraph Querying["Query workflow (run per question)"]
        Q["User question"] --> QE["Same embedding model<br/>+ manifest revision"]
        QE --> QN["_normalized()<br/>384-dim query vector"]
        I --> S["FAISS similarity search"]
        QN --> S
        S --> P["Top-k positions + scores"]
        J --> M["Map position → chunk record"]
        P --> M
        M --> R["Ranked chunks: rank, chunk_id,<br/>source, section, index, score, text"]
    end
```

Stage by stage:

- **Approved documents** — only allowlisted files enter `data/` (see
  [`docs/document-allowlist.md`](../document-allowlist.md)).
- **`ingest.py`** — Phase 1 chunking; produces `chunks.jsonl`, one JSON object
  per chunk.
- **`load_chunks()`** — validates every record before any embedding happens,
  so bad input fails early with a clear error.
- **Embedding model** — converts chunk text to vectors locally on CPU; no
  paid API, no text leaves the machine.
- **Normalization** — each vector is scaled to unit length so inner product
  equals cosine similarity (Section 4.4).
- **FAISS index** — stores vectors only. It does not store text.
- **`metadata.jsonl`** — the original chunk records, in exactly the same
  order as the vectors. Position *i* in the index is line *i* in this file.
- **`manifest.json`** — records which model and revision built the index, the
  dimension, chunk count, and metric, so querying can reuse the same model.
- **Query path** — the question becomes one 384-dimensional vector; FAISS
  compares it against all 462 stored vectors and returns the closest
  positions; CiteGuard maps positions back to chunk records and returns them
  ranked with scores.

## 3. Embeddings: the mathematics

### 3.1 What is an embedding?

An embedding is a fixed-length list of numbers that represents the meaning of
a piece of text. Take a real CiteGuard chunk:

```json
{"chunk_id": "job-tracker/ANALYTICS_ARCHITECTURE.md#0",
 "source": "job-tracker/ANALYTICS_ARCHITECTURE.md",
 "section": "Analytics Architecture", "index": 0,
 "text": "> Scope: `app/services/analytics_service.py`, its REST and MCP surfaces, ..."}
```

The model reads that text and outputs 384 numbers. No single number means
"analytics" or "MCP" — meaning is distributed across all dimensions, learned
during the model's training on large numbers of sentence pairs. Texts about
similar topics end up with vectors pointing in similar directions, which is
what makes nearest-neighbour search useful.

### 3.2 What is a vector?

A vector is an ordered list of numbers. A simplified teaching example
(**not** real model output):

```text
[0.2, -0.4, 0.7, 0.1]
```

This vector has 4 **dimensions**. CiteGuard's real vectors have 384
dimensions. For 462 chunks the index holds 462 × 384 = 177,408 float values.

### 3.3 Why 384 dimensions?

384 is the output size of `all-MiniLM-L6-v2`; CiteGuard did not choose it
independently. Every vector in one index must have the same dimension,
because similarity is computed dimension by dimension. `search()` enforces
this: if the query vector's dimension differs from the index dimension, it
raises `VectorStoreError` instead of returning nonsense.

### 3.4 How the model works

Verified against the official model card for
`sentence-transformers/all-MiniLM-L6-v2`:

- It is a sentence-transformers model that maps sentences and short
  paragraphs to a 384-dimensional dense vector space for clustering and
  semantic search.
- The backbone is a BERT-style transformer encoder (MiniLM-L6), fine-tuned
  from `nreimers/MiniLM-L6-H384-uncased` on a 1B+ sentence-pair dataset with
  a contrastive objective.
- Input text is tokenized into word pieces; by default, input longer than
  256 word pieces is truncated. This matters for CiteGuard: a 700-character
  chunk can exceed 256 word pieces, in which case the tail of the chunk does
  not influence its embedding. That is a real limitation to remember when
  Phase 3 investigates weak rankings.
- The transformer produces one contextual vector per token; **mean pooling**
  averages the token vectors (respecting the attention mask) into one
  sentence vector; the result is **L2-normalized**.

What CiteGuard itself calls is much smaller than all that:
`SentenceTransformerEmbedder` loads the model on CPU and calls
`model.encode(..., batch_size=32, convert_to_numpy=True,
normalize_embeddings=True)`. Tokenization, pooling, and normalization happen
inside the library. CiteGuard's own `_normalized()` then re-normalizes
defensively, so the cosine-similarity guarantee does not depend on trusting
the embedder.

### 3.5 Model revision and reproducibility

CiteGuard pins the model revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` in `DEFAULT_REVISION`, and
`build_index()` records model name and revision in `manifest.json`. The query
command reads the manifest and embeds the question with that same model and
revision.

Why this matters: vectors from different models — or different revisions of
the same model — live in different vector spaces. Comparing a query vector
from one space against chunk vectors from another produces meaningless
scores, even if both happen to be 384-dimensional. The CLI guards the model
name (a mismatched `--model` raises an error), but an explicit `--revision`
override on query is still accepted; Section 10 covers that risk.


## 4. FAISS and vector storage

### 4.1 What is FAISS?

FAISS is a library for similarity search over dense vectors. You give it a set
of vectors and a query vector; it returns the positions of the nearest stored
vectors and their scores. It stores vectors and index structure only — not
your documents, not your metadata. CiteGuard keeps those beside the index.

### 4.2 Why FAISS instead of Chroma?

From the [decision record](../architecture/phase2-vector-store-decision.md),
for a 462-chunk single-user local corpus:

| Area | FAISS | Chroma |
| --- | --- | --- |
| Setup | One `faiss-cpu` wheel; index is a local file | Larger dependency set, local database directory |
| Persistence | `index.faiss` plus explicit metadata/manifest files | Built-in persistent collection |
| Metadata | Beside the index in `metadata.jsonl`; filtering is application code | Built-in metadata storage and filtering |
| Metric | `IndexFlatIP` over normalized vectors = exact cosine similarity | Configurable distance space; meaning depends on settings |
| Inspectability | Metadata/manifest are plain text; exact search is easy to explain | Convenient API; storage internals less direct |
| Fit for 462 chunks | Exact search is effectively instant, no tuning | Works, but more machinery than needed |

This is not "FAISS is universally better". If CiteGuard later needs
multi-user access, frequent updates, or filtered retrieval at larger scale,
the decision record says to revisit rather than stretch FAISS.

### 4.3 `IndexFlatIP`, word by word

- **Index** — the data structure holding searchable vectors.
- **Flat** — vectors are stored directly, uncompressed, with no approximate
  structure. Search compares the query against every stored vector.
- **IP** — inner product: for vectors A and B, sum of `A[i] × B[i]` over all
  dimensions.

CiteGuard builds it as `faiss.IndexFlatIP(vectors.shape[1])` — dimension 384
— and adds all normalized chunk vectors with `index.add(vectors)`.

### 4.4 Cosine similarity and normalization

Cosine similarity measures the angle between two vectors:

```text
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

`||A||` is the vector's length (L2 norm). **L2 normalization** divides a
vector by its own length:

```text
normalized = vector / ||vector||
```

After normalization both lengths are 1, so the denominator is 1 and:

```text
cosine_similarity(A, B) = A · B        (inner product)
```

That identity is the whole trick: normalize first, then FAISS inner-product
search returns cosine similarities.

**Worked example (illustrative numbers, not model output).**
Let A = [3, 4] and B = [4, 3]. Both have length 5.
Normalized: A′ = [0.6, 0.8], B′ = [0.8, 0.6].
Inner product: 0.6×0.8 + 0.8×0.6 = 0.48 + 0.48 = **0.96**.
Check with the formula: A·B = 12 + 12 = 24; 24 / (5 × 5) = 0.96. Same answer.

Scores range from −1 (opposite) through 0 (unrelated) to 1 (identical
direction). CiteGuard's real smoke scores were around 0.31–0.54. A higher
score means closer meaning — **not** a probability of correctness, and not
proof the chunk answers the question.

### 4.5 Exact versus approximate search

`IndexFlatIP` is **exact**: every query is compared with all 462 vectors, so
the returned top-5 are truly the five closest under cosine similarity. Cost
grows linearly with corpus size and dimension, and all vectors sit in memory
(462 × 384 float32 ≈ 0.7 MB here, matching the recorded 696 KB index file).
Approximate indexes (for example inverted-file or graph-based structures)
trade a little recall for speed at millions of vectors. CiteGuard does not
use them; at 462 chunks exact search is effectively instant and removes one
whole class of "was the right chunk even considered?" doubt during
evaluation.

## 5. Metadata and index persistence

```text
.citeguard-index/
├── index.faiss      # 462 × 384 normalized vectors, nothing else
├── metadata.jsonl   # 462 chunk records, one per line, index order
└── manifest.json    # model, revision, dimension, count, metric
```

- **`index.faiss`** — written by `faiss.write_index`. Vectors only.
- **`metadata.jsonl`** — the validated chunk records exactly as loaded from
  `chunks.jsonl`, in the same order they were embedded. **Order is the
  contract:** FAISS returns integer positions, and `search()` does
  `metadata[int(position)]`. If the order ever diverged from the vectors,
  results would silently cite the wrong source — the worst failure mode for
  a project named CiteGuard.
- **`manifest.json`** — `model`, `model_revision`, `dimension`,
  `chunk_count`, `metric`, `store`. `load_index()` cross-checks it: index
  count, metadata count, and manifest count must agree, and index dimension
  must equal manifest dimension, or loading fails loudly.

Example metadata record (real chunk, text shortened):

```json
{"chunk_id": "job-tracker/API_REFERENCE.md#38",
 "source": "job-tracker/API_REFERENCE.md",
 "section": "OAuth 2.1 and discovery (`app/oauth.py`)",
 "index": 38, "text": "`code, redirect_uri, code_verifier, client_id` ..."}
```

The whole `.citeguard-index/` directory is generated locally and listed in
`.gitignore`, along with `chunks.jsonl` and `.venv/`. Generated artifacts are
reproducible from source documents plus pinned dependencies, so committing
them would only add binary churn and stale-state risk.

Rebuilding replaces rather than appends: `build_index()` writes
`index.faiss.tmp`, `metadata.jsonl.tmp`, and `manifest.json.tmp`, then renames
each over the old file. Chunk IDs therefore never duplicate on re-index —
a behaviour the test suite verifies directly.

## 6. `vector_store.py` walkthrough

Source: [`vector_store.py`](../../vector_store.py) (about 220 lines).

### Imports and constants

`argparse`, `json`, `time`, `pathlib`, typing helpers, and `numpy` at module
level. FAISS and sentence-transformers are imported lazily inside functions,
so Phase 1 ingestion and chunk validation work without the heavy Phase 2
dependencies installed. Constants pin the model
(`sentence-transformers/all-MiniLM-L6-v2`), its revision, the default index
directory (`.citeguard-index`), and the five required chunk fields. The
`Embedder` type alias — any callable from texts to a NumPy array — is what
lets tests substitute fake embeddings for the real model.

### `VectorStoreError`

One exception type (a `ValueError` subclass) for every expected failure:
invalid chunks, empty query, missing index, dimension mismatch. `main()`
catches it, prints `Error: ...`, and returns exit code 2. Unexpected bugs
still traceback, which is correct — they should not be disguised as user
errors.

### `load_chunks(path)`

Reads `chunks.jsonl` and validates strictly: file exists, each non-empty line
is a JSON object, all five required fields present, string fields are
strings, `index` is an integer (booleans rejected explicitly, since `bool`
is an `int` subclass in Python), `chunk_id`/`source`/`text` non-empty, no
duplicate `chunk_id`, at least one chunk. Extra fields are dropped. Output:
a clean list of dicts. Failure mode handled: malformed input fails here with
a line number, not halfway through embedding.

### `_normalized(vectors)`

Converts embedder output to a contiguous float32 array and validates shape
(2-D, non-empty), finiteness (no NaN/inf), and non-zero norms, then divides
each row by its L2 norm. This is the function that makes inner product equal
cosine similarity, and it runs on both chunk vectors and the query vector.

### `_faiss()`

Imports FAISS or raises `VectorStoreError` with an install instruction.
Keeps the dependency error actionable instead of a raw `ImportError`.

### `build_index(chunks, embedder, index_dir, model_name, model_revision)`

Rejects an empty chunk list, embeds all chunk texts in one call, verifies the
embedder returned exactly one vector per chunk, builds `IndexFlatIP`, writes
the three files via temporary names then renames them into place, and returns
the manifest plus measured `elapsed_seconds`. Inputs: validated chunks and
any embedder callable. Output: manifest dict. This replace-don't-append
design is why re-indexing cannot duplicate chunk IDs.

### `load_index(index_dir)`

Requires all three files to exist, reads the FAISS index, metadata, and
manifest, then cross-checks counts and dimension. Any mismatch raises
`VectorStoreError` — a half-written or hand-edited index fails loudly
instead of returning wrong citations.

### `search(query, embedder, index_dir, top_k=5)`

Rejects empty/whitespace queries and `top_k <= 0`. Loads the index, embeds
the query, checks dimension compatibility, then calls
`index.search(query_vector, min(top_k, index.ntotal))` — so asking for more
results than the corpus holds returns the whole corpus ranked, not an error.
Positions map back through `metadata` into result dicts with rank, chunk ID,
source, section, index, score rounded to 6 decimals, metric name, and text.

### `SentenceTransformerEmbedder`

Loads the pinned model on CPU (`device="cpu"`) and encodes in batches of 32
with `normalize_embeddings=True`. This is the only class that touches the
real model; everything else works against the `Embedder` callable, which is
exactly why unit tests can run without downloading anything.

### `main()`

Two subcommands. `index` loads chunks, builds the index, prints the manifest
JSON and a summary line. `query` loads the manifest first, defaults the model
and revision from it, refuses a mismatched `--model`, then prints one JSON
result per line. Exit code 0 on success, 2 on `VectorStoreError`.

## 7. How a query travels through CiteGuard

Real eval question q05: *"How is a personal access token stored after
creation?"* Expected source: `job-tracker/API_REFERENCE.md`.

1. The CLI loads `manifest.json` and confirms the model matches.
2. `SentenceTransformerEmbedder` embeds the question into 384 numbers.
3. `_normalized()` scales it to unit length; dimension is checked against
   the index (384 = 384).
4. FAISS computes inner products against all 462 chunk vectors.
5. The five highest positions come back with scores.
6. Each position maps to its `metadata.jsonl` record.
7. Results print as JSON lines, ranked. Recorded outcome: the expected
   source appeared at rank 4 (`job-tracker/API_REFERENCE.md#38`, score
   0.427494), behind glossary and database-architecture chunks.

Example result object (shape from `search()`; score from the recorded run):

```json
{"rank": 4, "chunk_id": "job-tracker/API_REFERENCE.md#38",
 "source": "job-tracker/API_REFERENCE.md",
 "section": "OAuth 2.1 and discovery (`app/oauth.py`)",
 "index": 38, "score": 0.427494, "metric": "cosine_similarity",
 "text": "<original chunk text>"}
```

Field meanings: `rank` is 1-based position in this result list; `chunk_id`
uniquely identifies the chunk (`source#index`); `source` is the document to
cite; `section` is the heading the chunk fell under (may be empty);
`index` is the chunk's order within its document; `score` is cosine
similarity, higher is closer; `metric` names the score so consumers never
guess; `text` is the evidence itself.

Note the honest detail: retrieval is scored against the expected **source
document**, and the returned chunk is whichever chunk of that document was
closest. Whether that specific chunk contains the answer points is a Phase 3
evaluation question, not something Phase 2 claims.


## 8. Real Phase 2 results and interpretation

Recorded evidence from the [engineering report](2026-12-29-phase2-embeddings-vectordb.md)
(Linux x86_64, 4 cores, Python 3.12.3, CPU only):

| Fact | Recorded value |
| --- | --- |
| Documents / chunks | 16 / 462 |
| Embedding dimension | 384 |
| Model revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Indexing time | 75.198 s (independent run: 10.178 s, Python 3.14.4) |
| Index size | 1.1 MB total (index 696 KB, metadata 328 KB, manifest 4 KB) |
| Tests | 16/16 passed (11 Phase 1 + 5 Phase 2) |

Three smoke queries (observations, **not** a benchmark):

- **q03** (MCP tools/resources/prompts): expected source ranked **1st**,
  score 0.542254. The question's wording closely matches the document's
  subject, and retrieval behaved as hoped.
- **q05** (personal access token storage): expected source ranked **4th**,
  score 0.427494, behind `GLOSSARY.md#7` (0.498835) and two
  database-architecture chunks. Still useful — the evidence is inside the
  top 5 a future answer step would read — but it shows ranking quality is
  imperfect: glossary-style definitions and database-storage chunks are
  semantically close to the question too. Possible contributors to
  investigate in Phase 3 include chunk boundaries, the model's 256
  word-piece truncation on long chunks, and question phrasing. Phase 2
  deliberately does not tune anything yet.
- **q11** (monthly hosting bill, unanswerable): nearest chunks still
  returned, top score 0.429632 from the deployment document. This is
  expected behaviour for similarity search: there is always a nearest
  neighbour. Note the unanswerable top score (0.429632) is **higher** than
  q05's correct-source score (0.427494) — direct evidence that no simple
  score threshold separates answerable from unanswerable. Refusal must be a
  later, evaluated mechanism, not a score cutoff guessed now.

An informal check over the 10 normal questions found the expected source in
the top 1 for 6, top 3 for 9, and top 5 for 9 (q10 missed the top 5). That
is a smoke observation recorded in the report, not the Phase 3 retrieval
evaluation, and no hit-rate percentage is claimed from it.

## 9. Testing strategy

[`tests/test_vector_store.py`](../../tests/test_vector_store.py) adds 5 tests
using a **deterministic fake embedder**: a bag-of-words counter over the
vocabulary `["token", "database", "frontend", "deployment"]`, producing
4-dimensional vectors. FAISS itself is real; only the embedding model is
faked. The class is skipped if `faiss-cpu` is not installed.

What the tests prove:

- **Metadata round-trip and ranking** — build an index from 3 known chunks,
  search "token", and the token-heavy chunk ranks first with its chunk ID,
  source, section, index, and text intact, scoring above the runner-up.
- **Re-index replacement** — indexing 3 chunks then re-indexing 2 leaves
  exactly 2 vectors, 2 metadata rows, manifest count 2, no duplicate IDs.
- **`top_k` bounds** — `top_k=99` on a 3-chunk corpus returns 3 results;
  `top_k=0` raises `VectorStoreError`.
- **Empty query and missing index** — both raise `VectorStoreError` with
  actionable messages.
- **Chunk validation** — duplicate chunk IDs and missing fields are rejected
  by `load_chunks()`.

What they do **not** prove: anything about the real model's semantic
quality, real-world ranking, or answer accuracy. Fake-embedding tests verify
plumbing — storage, mapping, ranking mechanics, error handling — quickly and
repeatably, without a 90 MB model download. Semantic quality is verified
separately by real indexing/query smoke runs (Section 8) and will be measured
properly in Phase 3. A green suite means the machinery is correct, not that
retrieval is good.

## 10. Limitations and engineering improvements

Confirmed current limitations:

1. No retrieval evaluation across the full question set yet (Phase 3).
2. Similarity scores are not confidence probabilities; q11 proves a wrong
   chunk can outscore a right one.
3. Unanswerable questions return nearest chunks; there is no refusal.
4. No answer generation, citation validation, or API exists.
5. FAISS here has no built-in metadata filtering; filtering would be
   application code over `metadata.jsonl`.
6. The embedding model truncates input beyond 256 word pieces, so the tail
   of long chunks may not affect their vectors.
7. Exact search and in-memory vectors suit 462 chunks; they are not a
   large-scale design.

Two hardening items worth understanding (recommendations, not implemented):

- **Revision consistency on query.** The CLI refuses a mismatched `--model`
  but accepts an explicit `--revision` override. Querying an index with a
  different revision than it was built with compares vectors from different
  spaces and silently degrades results. A stricter design would ignore or
  reject revision overrides and always use the manifest value.
- **Coordinated index replacement.** `build_index()` writes three `.tmp`
  files, then renames them one by one. A crash between renames could leave a
  new `index.faiss` beside old `metadata.jsonl`. Count/dimension checks in
  `load_index()` catch many inconsistencies, but a same-count rebuild could
  still pair vectors with the wrong metadata rows. A safer strategy is to
  write a complete new index directory and swap directories atomically, or
  store a generation ID in all three files and verify it on load.

## 11. Commands and practical workflow

Dependencies are pinned in [`requirements.txt`](../../requirements.txt):
`torch==2.16.0`, `sentence-transformers==6.3.0`, `faiss-cpu==1.16.1`,
`numpy==2.6.0`. On Linux install CPU-only PyTorch first so pip does not pull
CUDA packages:

```bash
python -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
.venv/bin/pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` and use `python` in place
of `.venv/bin/python`.

```bash
.venv/bin/python ingest.py
# Rebuild chunks.jsonl from data/ (462 chunks). Run when documents change.

.venv/bin/python vector_store.py index
# Embed all chunks and (re)build .citeguard-index/. The expensive step:
# loads the model and embeds 462 chunks. Run after ingest or model change.

.venv/bin/python vector_store.py query "How are personal access tokens stored?" --top-k 5
# Embed only the question and search the saved index. Cheap; run freely.
# The index is NOT rebuilt per question.

.venv/bin/python -m unittest discover -s tests -v
# 16 tests: 11 ingestion + 5 vector store (fake embeddings, real FAISS).
```

Indexing is more expensive than querying because it embeds every chunk;
querying embeds one short question and does 462 inner products.

## 12. Glossary

| Term | Beginner meaning | Technical meaning |
| --- | --- | --- |
| RAG | Answer questions using your own documents | Retrieval-augmented generation: retrieve evidence, then generate a grounded answer. CiteGuard has retrieval only |
| Embedding | Text turned into numbers that capture meaning | Dense vector representation learned so semantic similarity ≈ vector closeness |
| Vector | A list of numbers | Ordered tuple in a vector space; here 384 float32 values |
| Dimension | How many numbers in the list | Length of the vector; fixed by the model (384) |
| Semantic similarity | Closeness of meaning | Measured here as cosine similarity between embeddings |
| SentenceTransformer | Library that turns sentences into embeddings | Framework wrapping transformer + pooling + normalization |
| Transformer | The neural network architecture behind modern language models | Attention-based encoder; MiniLM-L6 is a 6-layer BERT-style encoder |
| Tokenization | Splitting text into pieces the model knows | Word-piece segmentation into token IDs from a fixed vocabulary |
| Pooling | Combining per-word vectors into one sentence vector | Mean pooling averages token vectors using the attention mask |
| FAISS | Fast search over vectors | Library for exact/approximate nearest-neighbour search |
| `IndexFlatIP` | FAISS exact inner-product index | Flat storage, inner-product scoring; cosine after normalization |
| Inner product | Multiply matching numbers and add | `A · B = Σ A[i]·B[i]` |
| Cosine similarity | Angle-based closeness, −1 to 1 | `(A · B) / (||A||·||B||)` |
| L2 normalization | Rescale a vector to length 1 | Divide by Euclidean norm; makes inner product = cosine |
| Top-k | The k best results | k nearest neighbours; CiteGuard default k = 5 |
| Metadata | Labels attached to data | Chunk ID, source, section, index stored beside vectors |
| Vector index | Searchable store of vectors | FAISS structure mapping positions to vectors |
| Retrieval | Finding relevant evidence | Returning ranked chunks for a query; not answer generation |
| Exact search | Compare against everything | Guaranteed true nearest neighbours; linear cost |
| Approximate search | Faster search that may miss some neighbours | Trades recall for speed at large scale; not used here |
| Model revision | Exact version of the model files | Pinned commit hash ensuring reproducible embeddings |
| Inference | Running a trained model | Forward pass producing embeddings; no training happens in CiteGuard |


## 13. Interview preparation

Answers are specific to this implementation.

1. **What are embeddings and why did you use them?**
   Fixed-length vectors representing meaning, so retrieval matches concepts
   rather than exact keywords. CiteGuard embeds 462 chunks once and each
   question at query time, then ranks by cosine similarity.

2. **Why `all-MiniLM-L6-v2`?**
   Small, local, CPU-friendly, well-known sentence-embedding model with
   384-dimensional output; the main model file is about 91 MB. It runs on a
   laptop with no paid API and no document text leaving the machine. The
   revision is pinned for reproducibility.

3. **Why 384 dimensions?**
   That is the model's output size, not an independent choice. All vectors
   in the index must share it; `search()` rejects dimension mismatches.

4. **Semantic retrieval vs keyword search?**
   Keyword search needs shared words; embeddings tolerate paraphrase.
   The cost is fuzziness: semantically related but wrong chunks rank highly
   too, which is why evaluation and refusal are separate phases.

5. **Why FAISS over Chroma?**
   At 462 chunks, exact search is instant, the index is one file, and
   metadata stays inspectable JSONL. Chroma's built-in filtering and
   database behaviour are more machinery than a single-user local corpus
   needs. The decision record names the conditions for revisiting.

6. **Why `IndexFlatIP`?**
   Flat means exact search over stored vectors; IP is inner product. With
   L2-normalized vectors, inner product equals cosine similarity.

7. **How does cosine similarity work?**
   It measures the angle between vectors: `(A · B) / (||A||·||B||)`, from
   −1 to 1. Higher means closer meaning, not correctness.

8. **Why normalize embeddings?**
   So inner product becomes cosine similarity, removing vector-length
   effects. CiteGuard normalizes in `_normalized()` for both chunks and
   queries, and validates shape, finiteness, and non-zero norms.

9. **How do you preserve source metadata?**
   Chunk records are written to `metadata.jsonl` in exactly the order their
   vectors were added; FAISS positions map back to those records. Counts and
   dimension are cross-checked against `manifest.json` on load.

10. **Why store vectors separately from text?**
    FAISS stores vectors only. Keeping text/metadata in plain JSONL makes
    the system inspectable and keeps the binary index small; the manifest
    records model, revision, dimension, and count.

11. **What happens on re-index?**
    The whole index is replaced via temporary files and renames, never
    appended, so chunk IDs cannot duplicate. A test proves 3→2 chunk
    re-indexing leaves exactly 2 records.

12. **How do you evaluate retrieval quality?**
    Not yet measured — that is Phase 3: expand the question set and measure
    top-1/top-3/top-5 expected-source hit rates before tuning chunking,
    model, or top-k. Phase 2 recorded only three smoke queries.

13. **Why doesn't a high score prove correctness?**
    Similarity is closeness of meaning, not entailment. The unanswerable
    hosting-bill question scored 0.429632, above the correct source's
    0.427494 for the token-storage question.

14. **How do you handle unanswerable questions?**
    Currently, honestly: retrieval returns nearest chunks and nothing
    refuses yet. Refusal is a later phase and must be evaluated; a guessed
    score threshold would fail given the q05/q11 scores above.

15. **Current limitations?**
    No retrieval evaluation, generation, citations, refusal, API, or metadata
    filtering; model truncation at 256 word pieces; exact in-memory search
    suited to a small corpus; query `--revision` override and multi-file
    index replacement are known hardening items.

## 14. Practical learning exercises

Run these against your local checkout; none of them modify tracked files.
Rebuilding `.citeguard-index/` is safe — it is generated and gitignored.

1. **Inspect an embedding.**
   Objective: see real model output shape and values.
   ```bash
   .venv/bin/python -c "from vector_store import SentenceTransformerEmbedder; v = SentenceTransformerEmbedder()(['personal access token storage']); print(v.shape); print(v[0][:8])"
   ```
   Expected: shape `(1, 384)` and eight small floats. Learn: one text, 384
   numbers, no human-readable meaning per dimension.

2. **Check normalization.**
   Objective: prove vectors are unit length.
   ```bash
   .venv/bin/python -c "import numpy as np; from vector_store import SentenceTransformerEmbedder, _normalized; v = _normalized(SentenceTransformerEmbedder()(['token storage', 'frontend routing'])); print(np.linalg.norm(v, axis=1))"
   ```
   Expected: `[1. 1.]`. Learn: why inner product then equals cosine.

3. **Compare related vs unrelated questions.**
   Objective: feel semantic distance.
   Run `vector_store.py query` with "How are personal access tokens stored?",
   then "What is the monthly hosting bill?", and compare top scores and
   sources. Expected: both return five chunks; the unanswerable one still
   scores around 0.43. Learn: nearest neighbour always exists.

4. **Inspect the saved index.**
   Objective: connect files to concepts.
   ```bash
   ls -lh .citeguard-index/
   head -1 .citeguard-index/metadata.jsonl
   cat .citeguard-index/manifest.json
   ```
   Expected: three files; metadata line 1 is chunk position 0; manifest
   shows model, revision, 384, 462. Learn: position↔metadata contract.

5. **Change `top_k`.**
   Objective: see ranking depth.
   Query q05's question with `--top-k 1`, `--top-k 5`, `--top-k 10`.
   Expected: the expected source appears only from k ≥ 4. Learn: top-k is a
   recall/precision trade-off the answer step will inherit.

6. **Investigate q05.**
   Objective: form a hypothesis before Phase 3 tuning.
   Read the top-5 chunks' text for q05 and the expected answer points in
   `eval/questions.jsonl`. Ask: do the higher-ranked chunks genuinely discuss
   token storage? Is the answering text split across chunk boundaries or
   beyond 256 word pieces? Learn: diagnose before tuning.

7. **Trace the model revision.**
   Objective: explain reproducibility.
   Find `DEFAULT_REVISION` in `vector_store.py`, `model_revision` in
   `manifest.json`, and the query path in `main()`. Expected: query defaults
   to the manifest revision; `--model` mismatch is refused. Learn: index and
   query must live in the same vector space.

## 15. Knowledge check

1. Phase 2 retrieves chunks. What does it deliberately not do?
2. Why must chunk and query embeddings come from the same model and revision?
3. A chunk vector is `[3, 4]`. What is its L2-normalized form?
4. Using your answer to Q3, compute cosine similarity with `[4, 3]`
   normalized. Show both formulas agree.
5. What do Flat and IP mean in `IndexFlatIP`, and what search guarantee
   follows?
6. FAISS returns position 17. Where does CiteGuard get the source document
   name, and what must stay true for that to be correct?
7. What does `load_index()` check before trusting an index?
8. Why does `search()` use `min(top_k, index.ntotal)`?
9. q11's top score beat q05's correct-source score. What design conclusion
   follows for refusal?
10. Why do unit tests use fake embeddings, and what can they never prove?
11. Re-indexing after removing documents: why don't stale chunks survive?
12. A 700-character chunk may lose information during embedding. Why?
13. What breaks if metadata order and vector order diverge, and would tests
    or load checks necessarily catch it?
14. Why is indexing expensive but querying cheap in this design?
15. Name the Phase 3 measurement that must exist before tuning chunk size,
    model, or top-k, and why tuning first would be unscientific.

### Answer key

1. Generate answers, validate citations, refuse unanswerable questions, or
   serve an API. Retrieval only.
2. Vectors from different models/revisions occupy different spaces;
   cross-space similarity scores are meaningless even at equal dimension.
3. Length is 5, so `[0.6, 0.8]`.
4. `[0.8, 0.6]`; inner product 0.48 + 0.48 = 0.96; formula: 24 / 25 = 0.96.
5. Flat = vectors stored directly, exact comparison against all of them;
   IP = inner-product scoring. Guarantee: returned neighbours are the true
   closest under the metric.
6. `metadata.jsonl` line 18 (0-based position 17). Metadata order must match
   the order vectors were added.
7. All three files exist; index count = metadata count = manifest
   `chunk_count`; index dimension = manifest `dimension`.
8. So `top_k` larger than the corpus returns the whole corpus ranked
   instead of erroring; invalid `top_k <= 0` still raises.
9. No score threshold separates answerable from unanswerable; refusal needs
   its own evaluated mechanism.
10. Speed, determinism, and no model download for plumbing tests. They
    cannot prove real semantic quality or answer accuracy.
11. `build_index()` replaces all three index files wholesale; nothing
    appends.
12. The model truncates input beyond 256 word pieces by default, so chunk
    tails may not influence the vector.
13. Results would cite wrong sources silently. Count/dimension checks would
    not catch a same-count reorder; only order discipline (and round-trip
    tests) protects the mapping.
14. Indexing embeds all 462 chunks; querying embeds one question and runs
    462 inner products against the saved index.
15. Top-1/top-3/top-5 expected-source hit rates over an expanded question
    set. Without a baseline, any tuning change is unmeasurable guesswork.

## Sources and further reading

- Implementation: [`vector_store.py`](../../vector_store.py),
  [`tests/test_vector_store.py`](../../tests/test_vector_store.py),
  [`requirements.txt`](../../requirements.txt)
- Recorded evidence: [Phase 2 engineering report](2026-12-29-phase2-embeddings-vectordb.md)
- Design choice: [Phase 2 vector store decision](../architecture/phase2-vector-store-decision.md)
- Evaluation questions: [`eval/questions.jsonl`](../../eval/questions.jsonl)
- Model card: `sentence-transformers/all-MiniLM-L6-v2` on Hugging Face
  (384-dimensional dense vectors, mean pooling, 256 word-piece truncation)
