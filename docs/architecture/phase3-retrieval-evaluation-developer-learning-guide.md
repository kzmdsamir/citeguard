# CiteGuard Phase 3 Developer Learning Guide — Retrieval Evaluation

This guide explains how CiteGuard Phase 3 measures retrieval quality, how
[`evaluate_retrieval.py`](../../evaluate_retrieval.py) works, what the recorded
results mean, and what they do **not** prove.

It is a learning and architecture document. The authoritative record of the
implementation, commands, and measurements remains the
[Phase 3 engineering report](../reports/2026-12-29-phase3-retrieval-evaluation.md).
The preceding retrieval system is explained in the
[Phase 2 developer learning guide](phase2-embeddings-vector-search-developer-learning-guide.md).

> **One-sentence summary:** Phase 2 built semantic search; Phase 3 built a
> repeatable test that checks whether the expected source document appears in
> the first five retrieved chunks, then tested one controlled improvement.

## 1. Phase 3 overview

### What Phase 2 could do

Phase 2 could:

1. Load 462 chunks produced from 16 documents.
2. Convert each chunk into a 384-dimensional embedding.
3. Store the vectors in a local FAISS index.
4. Embed a question with the same model.
5. Return the five chunks with the highest cosine similarity.

That proved retrieval **ran**. It did not prove retrieval was good.

Three smoke queries in Phase 2 already showed why measurement matters:

- one expected source ranked first;
- one expected source ranked fourth;
- one unanswerable question still returned five nearest chunks.

Without a fixed question set and metrics, every later change — chunk size,
embedding model, query rewriting, reranking, or context formatting — would be
judged by impressions instead of evidence.

### What Phase 3 adds

Phase 3 adds:

- a 20-question evaluation set in
  [`eval/questions.jsonl`](../../eval/questions.jsonl);
- 18 normal questions, each with one expected source and expected answer
  points;
- 2 unanswerable questions, reported separately;
- [`evaluate_retrieval.py`](../../evaluate_retrieval.py), which runs every
  question through the existing FAISS search and records the first rank of the
  expected source;
- top-1, top-3, and top-5 expected-source hit rates;
- MRR@5, which rewards placing the expected source earlier;
- a machine-readable result file,
  [`eval/retrieval-results.json`](../../eval/retrieval-results.json);
- one controlled improvement: source and section context is prepended to the
  text sent to the embedding model, while stored and returned chunk text stays
  unchanged;
- tests for metric calculation, missed sources, duplicate question IDs, and
  invalid `top_k`.

### What Phase 3 deliberately does not build

Phase 3 does not add:

- an LLM;
- generated answers;
- citations attached to generated claims;
- refusal behaviour;
- a FastAPI endpoint;
- prompt-injection defences;
- a production retrieval-quality claim.

This separation is intentional. If answer generation were added before
retrieval was measured, a wrong answer could come from either poor retrieval
or poor generation, and the cause would be hard to isolate.

### Five jobs that must not be confused

| Job | Question it answers | CiteGuard status after Phase 3 |
|---|---|---|
| Ingestion | Can documents be loaded and split with metadata? | Implemented in Phase 1 |
| Embedding | Can text be represented as comparable vectors? | Implemented in Phase 2 |
| Retrieval | Which chunks are semantically nearest to a question? | Implemented in Phase 2 |
| Retrieval evaluation | How often is the expected source near the top? | Implemented in Phase 3 |
| Grounded generation | Can the system answer only from retrieved evidence, cite it, and refuse when evidence is absent? | Not implemented yet |

## 2. Architecture and data flow

Phase 3 has two workflows: **index construction**, inherited from Phase 2, and
**evaluation**, added in Phase 3.

```mermaid
flowchart TD
    subgraph Indexing["Index construction"]
        DOCS["16 approved documents<br/>data/job-tracker/"]
        INGEST["ingest.py<br/>700 chars, 100 overlap"]
        CHUNKS["chunks.jsonl<br/>462 chunks + metadata"]
        CONTEXT["embedding_text(chunk)<br/>Source + Section + original text"]
        MODEL["all-MiniLM-L6-v2<br/>384 dimensions"]
        FAISS["FAISS IndexFlatIP<br/>normalized vectors"]
        META["metadata.jsonl<br/>original text and source fields"]
        MANIFEST["manifest.json<br/>model, revision, dimension, count"]
        DOCS --> INGEST --> CHUNKS --> CONTEXT --> MODEL --> FAISS
        CHUNKS --> META
        MODEL --> MANIFEST
    end

    subgraph Evaluation["Phase 3 evaluation"]
        QUESTIONS["eval/questions.jsonl<br/>18 normal + 2 unanswerable"]
        LOAD["load_questions()<br/>schema and duplicate checks"]
        QUERY["Embed each question<br/>same model and revision"]
        SEARCH["search(top_k=5)<br/>cosine similarity"]
        RANK["First rank of expected source"]
        METRICS["Top-1 / Top-3 / Top-5<br/>MRR@5"]
        RESULTS["eval/retrieval-results.json<br/>per-question evidence"]
        QUESTIONS --> LOAD --> QUERY --> SEARCH --> RANK --> METRICS --> RESULTS
    end

    FAISS --> SEARCH
    META --> SEARCH
    MANIFEST --> QUERY
```

### Stage-by-stage explanation

#### Approved documents

The corpus contains 16 Job Tracker architecture documents listed in
[`docs/document-allowlist.md`](../document-allowlist.md). Evaluation questions
refer to paths relative to `data/`, such as
`job-tracker/API_REFERENCE.md`.

#### Ingestion and chunking

[`ingest.py`](../../ingest.py) recursively loads `.txt` and `.md` files and
creates chunks with:

- `chunk_id`;
- `source`;
- `section`;
- `index`;
- `text`.

At the default 700-character size and 100-character overlap, the corpus
produces 462 chunks.

#### Embedding context

Phase 3 changed only the text used to create each chunk vector:

```text
Source: job-tracker/API_REFERENCE.md
Section: OAuth 2.1 and discovery (`app/oauth.py`)

<original chunk text>
```

The `Section:` line is omitted when a chunk has no section. The original
`text` stored in metadata and returned to callers is not modified. This is an
important design boundary: context helps the vector represent where the chunk
came from without rewriting the evidence itself.

#### FAISS index and metadata

FAISS stores vectors, not document text. `metadata.jsonl` stores the original
chunk records in the same order as the vectors. When FAISS returns a position,
CiteGuard uses that position to recover the corresponding chunk ID, source,
section, index, and text.

`manifest.json` records the model, revision, dimension, chunk count, metric,
store type, and embedding-text format. The evaluator reads the model and
revision from the manifest so questions are embedded compatibly with the
indexed chunks.

#### Evaluation questions

Each normal question names exactly one expected source. The evaluator searches
the top five chunks and finds the **first** result whose `source` equals that
expected source.

For example, if results come from:

```text
1. GLOSSARY.md
2. BACKEND_ARCHITECTURE.md
3. DATABASE_ARCHITECTURE.md
4. GLOSSARY.md
5. API_REFERENCE.md
```

and the expected source is `API_REFERENCE.md`, the expected-source rank is 5.
Later chunks from the same source do not improve that rank; the first match is
what matters.

#### Metrics and evidence file

The evaluator aggregates the 18 normal-question ranks into hit rates and
MRR@5. It also writes every question's top-five chunk IDs, sources, sections,
and scores to `eval/retrieval-results.json`, so a metric can be traced back to
the exact retrieved evidence.

## 3. The evaluation dataset

### Schema

One JSON object per line:

```json
{
  "id": "q05",
  "question": "How is a personal access token stored after creation?",
  "expected_source": "job-tracker/API_REFERENCE.md",
  "expected_points": [
    "raw PAT returned exactly once",
    "only SHA-256 hash and 12-char prefix stored"
  ],
  "type": "normal"
}
```

| Field | Meaning |
|---|---|
| `id` | Stable identifier used in reports and failure analysis |
| `question` | Natural-language question sent to retrieval |
| `expected_source` | Source that should contain the answer, or `null` if unanswerable |
| `expected_points` | Facts a correct future answer must contain |
| `type` | `normal` or `unanswerable` |

### Why expected points exist before answer generation

Phase 3 does not score `expected_points`. They are recorded now because a
future grounded-answer evaluation will need to check more than source rank. A
retrieved chunk can come from the right document but still miss the exact fact.
Expected points preserve the answer contract while retrieval is measured
separately.

### Normal versus unanswerable questions

Normal questions enter the hit-rate and MRR denominators.

Unanswerable questions do not. Nearest-neighbour search always returns the
closest available chunks, even when none contains an answer. Counting an
unanswerable question as a retrieval “miss” would confuse two different
problems:

- retrieval ranking among answerable evidence;
- deciding whether retrieved evidence is sufficient to answer.

The evaluator therefore records unanswerable questions and their nearest
scores separately.

### Dataset size and limits

Twenty questions are enough to establish a first reproducible baseline and
compare one change. They are not enough for a production quality claim:

- one question changing rank moves a hit rate by about 5.6 percentage points;
- all questions come from one technical documentation corpus;
- each normal question has one expected source, although another document may
  also contain a valid answer;
- expected-source rank does not verify that the specific chunk contains every
  expected point.


## 4. Retrieval metrics: the mathematics

Let `rank(q)` be the first position of the expected source for normal question
`q`, or “missed” if it does not appear in the top five.

### Top-k hit rate

Top-k hit rate is the fraction of normal questions whose expected source
appears at or before rank `k`:

```text
Top-k hit rate = questions with rank(q) <= k / normal questions
```

CiteGuard reports three cutoffs:

- **Top-1:** the expected source is the first result.
- **Top-3:** the expected source is within the first three results.
- **Top-5:** the expected source is within the retrieval window returned by
  default.

Top-5 matters because a future answer generator would normally receive five
chunks. If the expected source is outside those five, generation cannot cite
evidence it never received. Top-1 and top-3 still matter because earlier,
cleaner evidence is easier for a generator to use and leaves less irrelevant
context.

### Worked example

Suppose four normal questions have expected-source ranks:

```text
1, 3, 5, missed
```

Then:

```text
Top-1 = 1 / 4 = 25.0%
Top-3 = 2 / 4 = 50.0%
Top-5 = 3 / 4 = 75.0%
```

### Mean Reciprocal Rank at 5 (MRR@5)

Hit rates treat rank 1 and rank 5 as equal inside the top-five cutoff. MRR
adds rank sensitivity.

For one question, reciprocal rank is:

```text
1 / rank(q)
```

A miss contributes 0. MRR@5 averages reciprocal ranks over normal questions:

```text
MRR@5 = average of (1 / rank(q), or 0 if missed)
```

For ranks `1, 3, 5, missed`:

```text
MRR@5 = (1 + 1/3 + 1/5 + 0) / 4
      = (1 + 0.3333 + 0.2000) / 4
      = 0.3833
```

MRR is useful when top-5 coverage stays the same but expected sources move
earlier or later. It is still only a ranking metric: it does not measure
answer correctness.

### Why similarity score is not the metric

Cosine similarity tells how close one query vector is to one chunk vector. It
is not a probability that the chunk answers the question.

Phase 3 demonstrates this clearly:

- unanswerable q11 had a nearest score of `0.434300`;
- answerable q13 had a top score of `0.344139`, and its expected source still
  appeared at rank 3.

A single global threshold such as “refuse below 0.40” would incorrectly
accept q11's nearest chunk as strong evidence and reject q13's evidence.
Scores are useful diagnostics, but refusal needs evidence-sufficiency checks,
not a threshold guessed from two unanswerable examples.

## 5. The controlled improvement

### Baseline

The baseline embedded only the original chunk text:

```text
<original chunk text>
```

Results over 18 normal questions:

| Metric | Baseline |
|---|---:|
| Top-1 | 8/18 (44.4%) |
| Top-3 | 14/18 (77.8%) |
| Top-5 | 15/18 (83.3%) |
| MRR@5 | 0.5972 |

The expected source missed the top five for q10, q13, and q16.

### Hypothesis

A chunk may contain the right fact but lack words that identify its document
or section. Adding source and section context to the embedding input may help
the vector represent both **what the chunk says** and **where it belongs**.

### Change

[`embedding_text()`](../../vector_store.py) now builds:

```python
def embedding_text(chunk: dict) -> str:
    context = [f"Source: {chunk['source']}"]
    if chunk["section"].strip():
        context.append(f"Section: {chunk['section']}")
    return "\n".join(context) + "\n\n" + chunk["text"]
```

Only the embedding input changed. These remained fixed for the comparison:

- corpus and documents;
- chunk size and overlap;
- embedding model and revision;
- FAISS index type and cosine metric;
- evaluation questions;
- stored and returned chunk text.

Changing one variable makes the before/after comparison attributable. If the
model, chunking, and context had all changed together, the project could not
say which change caused the result.

### Result

| Metric | Baseline | With source/section context | Change |
|---|---:|---:|---:|
| Top-1 | 8/18 (44.4%) | 8/18 (44.4%) | 0 |
| Top-3 | 14/18 (77.8%) | 14/18 (77.8%) | 0 |
| Top-5 | 15/18 (83.3%) | 17/18 (94.4%) | +2 questions |
| MRR@5 | 0.5972 | 0.6194 | +0.0222 |

The change recovered q10 and q13 into the top five. It also made some ranks
worse:

- q01: rank 3 → 5;
- q03: rank 1 → 3;
- q05: rank 4 → 5;
- q06: rank 1 → 2.

That mixed movement is normal in retrieval tuning. The change was kept because
top-5 coverage and MRR@5 improved on the fixed set, not because every question
improved. With only 18 normal questions, this is evidence for keeping the
change in this project, not proof that source/section context always helps
every corpus.

## 6. `evaluate_retrieval.py` walkthrough

### Imports and constants

The evaluator imports `load_index()`, `search()`, and
`SentenceTransformerEmbedder` from [`vector_store.py`](../../vector_store.py).
It does not duplicate FAISS or embedding logic. Phase 3 measures the real
Phase 2 search path rather than a separate evaluation-only implementation.

`REQUIRED_FIELDS` defines the question schema:

```python
REQUIRED_FIELDS = ("id", "question", "expected_source", "expected_points", "type")
```

### `EvaluationError`

Invalid datasets raise `EvaluationError`, a subclass of `ValueError`. The CLI
catches it and returns exit code 2 with a readable message instead of a
traceback for expected user/input errors.

### `load_questions(path)`

Responsibilities:

1. Confirm the questions file exists.
2. Parse each non-empty line as JSON.
3. Require a JSON object with every required field.
4. Require a non-empty, unique `id`.
5. Require a non-empty question.
6. Require `type` to be `normal` or `unanswerable`.
7. For normal questions, require a non-empty expected source and at least one
   expected point.
8. For unanswerable questions, require `expected_source: null` and
   `expected_points: []`.
9. Reject an empty dataset.

The returned dictionaries contain only the five required fields. Extra input
fields are not carried into evaluation.

### `evaluate(questions, search_fn, top_k=5)`

This is the metric engine. It receives a search function instead of directly
loading FAISS, which makes it testable with deterministic fake results.

For each question it:

1. calls `search_fn(question)`;
2. keeps at most `top_k` results;
3. compacts each result to rank, chunk ID, source, section, and score;
4. for normal questions, finds the first result matching `expected_source`;
5. adds `1 / rank` to the reciprocal-rank total when found;
6. increments top-1, top-3, and top-5 counters when the rank is within each
   cutoff;
7. records unanswerable questions without adding them to metric denominators.

`top_k` must be at least 5. Otherwise top-5 and MRR@5 could not be measured
honestly from the returned window.

The return value contains:

- total, normal, and unanswerable counts;
- `top_k`;
- hit counts, hit rates, and MRR@5;
- one evidence row per question.

### `format_summary(report)`

This converts the report dictionary into terminal output:

```text
Questions: 20 (18 normal, 2 unanswerable)
Top-1: 8/18 (44.4%)
Top-3: 14/18 (77.8%)
Top-5: 17/18 (94.4%)
MRR@5: 0.6194
```

It then prints one line per question with expected rank, top score, and
expected source. Formatting is separated from metric calculation, so tests can
verify numbers without parsing terminal text.

### `main()`

The CLI:

1. parses `--questions`, `--index-dir`, `--top-k`, and `--out`;
2. loads and validates questions;
3. loads the index manifest;
4. creates the embedder using the manifest's model and revision;
5. defines `search_fn` as a call to the real `search()` function;
6. evaluates all questions;
7. adds index model, revision, dimension, chunk count, and metric to the
   report;
8. prints the summary;
9. optionally writes indented JSON results.

Recording index metadata in the result file matters for reproducibility. A
metric without the model, revision, dimension, and chunk count cannot be
compared safely with a later run.

## 7. How one evaluation question travels through the system

Use q10:

> What three credential types does the backend support?

Expected source:

```text
job-tracker/BACKEND_ARCHITECTURE.md
```

After the source/section-context improvement, the top five were:

| Rank | Source | Score |
|---:|---|---:|
| 1 | `EXECUTIVE_SUMMARY.md` | 0.509716 |
| 2 | `FRONTEND_ARCHITECTURE.md` | 0.457358 |
| 3 | `GLOSSARY.md` | 0.430292 |
| 4 | `BACKEND_ARCHITECTURE.md` | 0.429459 |
| 5 | `BACKEND_ARCHITECTURE.md` | 0.429304 |

The first expected-source match is rank 4, so q10 contributes:

- top-1: no;
- top-3: no;
- top-5: yes;
- reciprocal rank: `1 / 4 = 0.25`.

In the baseline, q10 missed the top five entirely. The improvement therefore
changed q10 from no top-five evidence to usable evidence inside the default
retrieval window, even though three other documents still ranked ahead of it.


## 8. Real Phase 3 results and interpretation

### Fixed conditions

- 16 documents;
- 462 chunks;
- `sentence-transformers/all-MiniLM-L6-v2`;
- revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`;
- 384 dimensions;
- FAISS `IndexFlatIP` over L2-normalized vectors;
- cosine similarity;
- 20 questions: 18 normal, 2 unanswerable;
- indexing time in the recorded Phase 3 run: 64.447 seconds;
- tests: 21/21 passing.

### Per-question ranks after improvement

| ID | Expected-source rank | ID | Expected-source rank |
|---|---:|---|---:|
| q01 | 5 | q10 | 4 |
| q02 | 3 | q11 | unanswerable |
| q03 | 3 | q12 | unanswerable |
| q04 | 1 | q13 | 3 |
| q05 | 5 | q14 | 1 |
| q06 | 2 | q15 | 2 |
| q07 | 1 | q16 | missed top 5 |
| q08 | 1 | q17 | 1 |
| q09 | 1 | q18 | 1 |
| q19 | 1 | q20 | 2 |

### What the headline metrics mean

**Top-5: 17/18 (94.4%)** means the expected source was inside the default
five-chunk window for 17 of 18 normal questions. That is the strongest Phase 3
result because a future generator would receive expected-source evidence for
those questions.

**Top-1: 8/18 (44.4%)** means the expected source was first less than half the
time. Retrieval is useful, but ranking precision still has room to improve.
A generator would often need to ignore higher-ranked chunks from other
documents.

**Top-3: 14/18 (77.8%)** shows that most expected sources are near the top,
but four questions need ranks 4–5 or miss entirely.

**MRR@5: 0.6194** summarizes rank quality in one number. It improved from
0.5972 after source/section context was added.

None of these numbers means “94.4% answer accuracy.” No answers exist yet.

### Remaining failure: q16

q16 asks:

> What happens to jobs when their company is deleted, and to an application
> when its job is deleted?

Expected source: `job-tracker/DATABASE_ERD.md`.

The top five instead came from domain workflows, frontend deletion behaviour,
database cascade behaviour, and the companies API. Those chunks are
semantically related to deletion, so the failure is understandable: several
documents discuss deletion from different viewpoints, and the ERD chunk did
not rank high enough.

No second tuning change was made to chase q16. That restraint keeps the
before/after comparison clean. A future experiment could test one new variable
at a time, such as hybrid keyword + vector retrieval, reranking, different
chunking, or a stronger embedding model, and compare it against this recorded
baseline.

### Unanswerable questions

| ID | Question type | Nearest score | Interpretation |
|---|---|---:|---|
| q11 | Monthly hosting bill | 0.434300 | Deployment chunks are nearest, but no bill is documented |
| q12 | Companies personally applied to | 0.296091 | Company-related chunks are nearest, but the corpus does not contain that personal record |

Both returned five chunks. This is expected nearest-neighbour behaviour, not
a refusal failure in Phase 3, because refusal has not been built. It is a
warning for Phase 4: the generator must check whether retrieved evidence
actually answers the question instead of treating nearest chunks as proof.

## 9. Testing strategy

Phase 3 tests live in
[`tests/test_evaluate_retrieval.py`](../../tests/test_evaluate_retrieval.py),
with an additional embedding-context test in
[`tests/test_vector_store.py`](../../tests/test_vector_store.py).

### Deterministic fake search results

Metric tests pass a fake `search_fn` that returns known sources at known
ranks. This isolates metric mathematics from the embedding model:

- one expected source at rank 1;
- one at rank 3;
- one unanswerable question with a nearest result.

The test verifies top-1, top-3, top-5, MRR, and unanswerable separation.

### Missed source

A separate test returns only a wrong source. It verifies:

- expected rank is `None`;
- top-5 hit rate is `0.0`;
- the miss contributes zero rather than crashing or being skipped.

### Dataset validation

Tests reject duplicate question IDs. The loader also validates schema, types,
normal-question requirements, and unanswerable-question shape.

### Invalid cutoff

`evaluate(..., top_k=3)` raises `EvaluationError`, because top-5 metrics cannot
be calculated from a three-result window.

### Embedding-context preservation

The vector-store test verifies that `embedding_text()` includes source and
section context while the chunk's stored `text` remains unchanged.

### What tests prove and do not prove

Tests prove:

- metric arithmetic;
- rank and miss handling;
- unanswerable separation;
- dataset validation for covered cases;
- embedding context formatting;
- existing ingestion and vector-store behaviour still passes.

Tests do not prove:

- the real embedding model ranks every future question well;
- retrieved chunks contain every expected point;
- generated answers will be correct;
- citations will support generated claims;
- unanswerable questions will be refused;
- retrieval will perform equally on another corpus.

The real 20-question run is integration evidence. The unit tests are logic
evidence. Both are needed, and neither replaces the other.

## 10. Limitations and engineering improvements

### Confirmed limitations

1. **Small evaluation set.** Eighteen normal questions produce a useful
   baseline, not a stable production estimate.
2. **One expected source per question.** Another document may contain a valid
   answer but still count as a non-hit if it ranks before the expected source.
3. **Source rank is a proxy.** The right document can rank highly while the
   specific chunk misses an expected point.
4. **No answer evaluation.** Expected points are recorded but not scored.
5. **No refusal mechanism.** Unanswerable questions still return nearest
   chunks.
6. **Similarity is not confidence.** Scores overlap between answerable and
   unanswerable questions.
7. **No metadata filtering.** Search does not restrict results by source,
   section, document type, or access rights.
8. **No reranker or hybrid search.** Ranking is single-stage dense-vector
   similarity.
9. **No latency or cost evaluation.** Phase 3 records indexing time in the
   report but does not benchmark query latency percentiles.
10. **CI remains blocked.** The available GitHub token lacks `workflow`
    scope, so tests are verified locally rather than by a repository workflow.

### Future improvements to test one at a time

Possible experiments, each compared with the Phase 3 baseline:

- expand the question set before tuning further;
- label acceptable alternate sources or exact answering chunks;
- score whether retrieved chunks contain expected points;
- hybrid BM25 keyword search + dense retrieval;
- cross-encoder reranking of the top 20 chunks;
- different chunk sizes or heading-aware chunk boundaries;
- a stronger or domain-specific embedding model;
- query rewriting, with leakage and drift checks;
- metadata filters where the user or application supplies a valid scope;
- latency measurement for indexing and querying.

Do not combine several changes and then attribute the result to one of them.
Keep the question set fixed during a comparison, record the index manifest,
and inspect per-question movement rather than only the headline metric.

## 11. Commands and practical workflow

Install dependencies once in a virtual environment. On Linux, install CPU-only
PyTorch first:

```bash
python -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
.venv/bin/pip install -r requirements.txt
```

Build chunks and index:

```bash
.venv/bin/python ingest.py
.venv/bin/python vector_store.py index
```

Run one manual query:

```bash
.venv/bin/python vector_store.py query \
  "What three credential types does the backend support?" \
  --top-k 5
```

Run the full evaluation and write evidence:

```bash
.venv/bin/python evaluate_retrieval.py --out eval/retrieval-results.json
```

Run tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

On Windows, activate `.venv\Scripts\activate` and use `python` instead of
`.venv/bin/python`.

### When each command is needed

| Command | Run when |
|---|---|
| `ingest.py` | Documents or chunking settings change |
| `vector_store.py index` | Chunks, embedding model, revision, or embedding-text format change |
| `vector_store.py query` | Inspecting one question manually |
| `evaluate_retrieval.py` | Measuring the fixed question set after an index or retrieval change |
| Unit tests | After code or dataset-schema changes |

Evaluation reuses the saved index. It embeds the 20 questions, not all 462
chunks again.


## 12. Glossary

| Term | Beginner meaning | Technical meaning in CiteGuard |
|---|---|---|
| Retrieval | Finding useful passages | Ranking chunks by query-to-chunk cosine similarity |
| Evaluation set | A fixed list of test questions | 20 JSONL rows with expected sources/points and types |
| Expected source | Document that should answer | Exact `source` value searched for in top five |
| Expected points | Facts the answer needs | Future answer-checking contract; not scored in Phase 3 |
| Rank | Position in results | 1 is highest similarity; first expected-source match is recorded |
| Hit | Expected source found in window | `rank <= k` for top-k |
| Top-k hit rate | How often evidence is near the top | Fraction of normal questions with rank at most k |
| Reciprocal rank | Earlier is worth more | `1 / rank`, or 0 for a miss |
| MRR@5 | Average early-ranking quality | Mean reciprocal rank using only top five |
| Baseline | Result before a change | Chunk-text-only embeddings: top-5 15/18, MRR@5 0.5972 |
| Controlled experiment | Change one thing and compare | Only embedding input context changed |
| Embedding context | Extra identifying text for the vector | Source and section prepended before embedding |
| Dense retrieval | Search by meaning | Embedding vectors compared in FAISS |
| Hybrid retrieval | Meaning plus exact words | Future combination of vector and keyword/BM25 search |
| Reranker | Second model reorders candidates | Future precision stage over retrieved chunks |
| Unanswerable question | Corpus lacks the answer | Expected source is `null`; reported separately |
| Similarity score | Closeness number | Cosine similarity, not probability or confidence |
| Regression | A result got worse | Example: q03 moved rank 1 → 3 after the improvement |
| Proxy metric | Indirect measurement | Source rank approximates evidence availability |
| Manifest | Index identity card | Model, revision, dimension, count, metric, embedding format |

## 13. Interview preparation

### 1. Why evaluate retrieval before adding an LLM?

Because generation quality depends on retrieved evidence. Measuring retrieval
first isolates search failures from generation failures and creates a baseline
for later tuning.

### 2. What exactly does CiteGuard Phase 3 measure?

For 18 normal questions, it finds the first rank of the expected source in the
top five retrieved chunks and reports top-1, top-3, top-5 hit rates plus
MRR@5. Two unanswerable questions are reported separately.

### 3. Why is top-5 important?

The default retrieval window contains five chunks. If expected evidence is
outside that window, a future generator cannot use or cite it.

### 4. Why also report top-1 and MRR?

Top-5 only says evidence is present. Top-1 and MRR show whether it is ranked
early, which affects how much irrelevant context the generator must ignore.

### 5. How is MRR@5 calculated?

For each normal question, take `1 / expected_source_rank` if the source is in
the top five, otherwise 0. Average those values over normal questions.

### 6. What was the baseline and what changed?

Baseline top-5 was 15/18 and MRR@5 was 0.5972. Prepending source and section
context to embedding input improved top-5 to 17/18 and MRR@5 to 0.6194, while
top-1 and top-3 stayed unchanged.

### 7. Why keep a change if some questions got worse?

Retrieval changes usually trade off individual rankings. The decision used
aggregate top-5 coverage and MRR on a fixed set, while recording regressions
honestly. The small dataset means the result is project evidence, not a
universal claim.

### 8. Why does stored chunk text remain unchanged?

Source/section context is retrieval metadata, not document evidence. Keeping
original text unchanged preserves citation integrity and avoids presenting
synthetic context as source content.

### 9. Why are unanswerable questions excluded from hit rates?

They have no expected source to rank. Including them would mix retrieval
ranking with refusal/evidence-sufficiency, which is a later problem.

### 10. Why not refuse below a similarity threshold?

Scores overlap. Unanswerable q11 scored 0.434300, higher than answerable
q13's top score of 0.344139. Two unanswerable examples cannot justify a safe
threshold.

### 11. What does 94.4% top-5 not prove?

It does not prove answer accuracy, citation correctness, chunk-level fact
coverage, refusal quality, or performance on a larger corpus.

### 12. What is the main remaining retrieval failure?

q16's expected ERD source misses the top five because other deletion-related
documents rank higher. It is recorded for a future one-variable experiment.

### 13. How is evaluation reproducible?

Questions are versioned JSONL, the model revision is pinned, the index
manifest is recorded in results, and per-question top-five evidence is saved
in `eval/retrieval-results.json`.

### 14. How do unit tests differ from the real evaluation?

Unit tests use fake search results to verify metric logic quickly and
deterministically. The real evaluation loads the model and FAISS index and
measures actual ranking over the corpus.

### 15. What would you improve next?

Expand and strengthen labels first, then test one retrieval change at a time —
for example hybrid search or reranking — against the Phase 3 baseline while
inspecting per-question regressions.

## 14. Practical learning exercises

### Exercise 1 — Reproduce the headline metrics

Objective: verify the recorded result.

```bash
.venv/bin/python ingest.py
.venv/bin/python vector_store.py index
.venv/bin/python evaluate_retrieval.py
```

Expected observation: 20 questions, top-1 8/18, top-3 14/18, top-5 17/18,
MRR@5 0.6194, assuming the same corpus, model revision, and index format.

Learning: evaluation is a repeatable command, not a one-time observation.

### Exercise 2 — Trace q10 manually

Objective: connect a question to its rank calculation.

```bash
.venv/bin/python vector_store.py query \
  "What three credential types does the backend support?" \
  --top-k 5
```

Expected observation: `BACKEND_ARCHITECTURE.md` first appears at rank 4 in the
recorded run.

Learning: q10 contributes to top-5 but not top-1 or top-3, and its reciprocal
rank is 0.25.

### Exercise 3 — Inspect the evidence file

Objective: trace metrics to per-question results.

```bash
python -m json.tool eval/retrieval-results.json | head -80
```

Expected observation: index metadata, aggregate metrics, then question rows
with compact top-five results.

Learning: a trustworthy metric needs inspectable evidence underneath it.

### Exercise 4 — Calculate MRR by hand

Objective: understand rank sensitivity.

Use ranks `1, 2, 5, missed` and calculate MRR@5.

Expected observation:

```text
(1 + 1/2 + 1/5 + 0) / 4 = 0.425
```

Learning: moving a result from rank 5 to rank 2 improves MRR even when top-5
coverage does not change.

### Exercise 5 — Compare answerable and unanswerable scores

Objective: see why a simple threshold is unsafe.

Inspect q11 and q13 in `eval/retrieval-results.json`.

Expected observation: q11 is unanswerable with top score 0.434300; q13 is
answerable with top score 0.344139.

Learning: similarity measures topical closeness, not answer sufficiency.

### Exercise 6 — Investigate q16 without tuning yet

Objective: practise failure analysis before changing the system.

Read q16's top five in `eval/retrieval-results.json` and compare their sources
and sections with the expected ERD source.

Expected observation: deletion-related chunks from other documents outrank
the ERD evidence.

Learning: many retrieval failures are semantic competition between related
documents, not complete search failure.

### Exercise 7 — Add a question correctly

Objective: understand dataset discipline.

Draft one normal question, identify its expected source in `data/`, and write
expected points directly supported by that document. Do not commit it until
the baseline comparison plan is updated, because changing the dataset changes
metric denominators.

Learning: evaluation data is part of the measurement instrument.

## 15. Knowledge check

1. Why was retrieval evaluated before answer generation?
2. What is the difference between expected-source rank and answer correctness?
3. If ranks are `1, 4, missed, 2`, what are top-1, top-3, top-5, and MRR@5?
4. Why are unanswerable questions excluded from hit-rate denominators?
5. What single variable changed between baseline and improved runs?
6. Why did top-5 improve while top-1 stayed unchanged?
7. Why can q11 have a higher score than q13 and still be unanswerable?
8. What does `embedding_text()` add, and what does it not change?
9. Why does the evaluator read model and revision from the manifest?
10. What does a fake `search_fn` prove in unit tests?
11. Why is one expected source per question a limitation?
12. What failure does q16 show?
13. Why should future tuning change one variable at a time?
14. What evidence is stored in `retrieval-results.json`?
15. What must Phase 4 prove that Phase 3 does not?

### Answer key

1. To isolate retrieval failures from generation failures and establish a
   baseline.
2. Rank measures whether expected evidence is retrieved; correctness measures
   whether a generated answer contains supported facts.
3. Top-1 `1/4 = 25%`; top-3 `2/4 = 50%`; top-5 `3/4 = 75%`;
   MRR@5 `(1 + 1/4 + 0 + 1/2) / 4 = 0.4375`.
4. They have no expected source; refusal is a separate evidence-sufficiency
   problem.
5. Source and section context was prepended to chunk embedding input.
6. q10 and q13 entered ranks 4 and 3 respectively without increasing the
   number of rank-1 results; aggregate top-1 remained 8/18.
7. Cosine similarity measures topical closeness, not whether the chunk
   contains the requested fact.
8. It adds `Source:` and optional `Section:` context for embedding; stored and
   returned chunk text remains original.
9. Query vectors must be compatible with indexed chunk vectors.
10. It proves metric, rank, miss, and separation logic deterministically; it
    does not prove real model ranking quality.
11. Another document may validly answer but not count as the expected hit.
12. Related deletion chunks outrank the expected ERD source, which misses the
    top five.
13. So improvement or regression can be attributed to a known cause.
14. Index metadata, aggregate metrics, and per-question ranks with top-five
    chunk IDs, sources, sections, and scores.
15. Grounded answers, claim-level citations, and refusal when evidence is
    insufficient.

## Sources and further reading

- [Phase 3 engineering report](../reports/2026-12-29-phase3-retrieval-evaluation.md)
- [Phase 2 developer learning guide](phase2-embeddings-vector-search-developer-learning-guide.md)
- [Phase 2 vector store decision](phase2-vector-store-decision.md)
- [`evaluate_retrieval.py`](../../evaluate_retrieval.py)
- [`eval/questions.jsonl`](../../eval/questions.jsonl)
- [`eval/retrieval-results.json`](../../eval/retrieval-results.json)
- [`tests/test_evaluate_retrieval.py`](../../tests/test_evaluate_retrieval.py)
