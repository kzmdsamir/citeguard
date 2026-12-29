# Phase 3 — Retrieval Evaluation

Date: 2026-12-29
Issue: #5

## Goal

Measure whether semantic retrieval finds the expected source document before
adding answer generation. This phase does not claim answer correctness,
citation correctness, or refusal behaviour.

## Evaluation set

`eval/questions.jsonl` now contains 20 questions:

- 18 normal questions with an expected source and expected answer points
- 2 unanswerable questions with `expected_source: null`

The eight new normal questions cover the executive summary, MCP transports,
glossary definitions, database relationships, technical-debt priorities, API
endpoint count, daily triage, and application-stage transitions.

## Method

The corpus and model were unchanged:

- 16 documents, 462 chunks
- `sentence-transformers/all-MiniLM-L6-v2`
- revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- 384 dimensions
- FAISS `IndexFlatIP` over L2-normalized vectors
- cosine similarity, higher is closer

For every normal question, the evaluator records the first rank at which the
expected source appears in the top five chunks. It reports top-1, top-3, and
top-5 expected-source hit rates plus MRR@5. Unanswerable questions are
reported separately because nearest-neighbour search always returns chunks;
their scores are not treated as refusal evidence.

Commands:

```bash
.venv/bin/python ingest.py
.venv/bin/python vector_store.py index
.venv/bin/python evaluate_retrieval.py --out eval/retrieval-results.json
.venv/bin/python -m unittest discover -s tests -v
```

## Baseline

The baseline embedded chunk text only.

| Metric | Result |
|---|---:|
| Top-1 | 8/18 (44.4%) |
| Top-3 | 14/18 (77.8%) |
| Top-5 | 15/18 (83.3%) |
| MRR@5 | 0.5972 |

Expected sources missed the top five for:

- q10 — backend credential types
- q13 — executive-summary first priority
- q16 — company/job deletion behaviour in the database ERD

## One improvement tested

Chunk embeddings now prepend source and section context:

```text
Source: job-tracker/API_REFERENCE.md
Section: OAuth 2.1 and discovery (`app/oauth.py`)

<original chunk text>
```

Only the embedding input changes. Stored metadata and returned chunk text
remain the original chunk text. The index manifest records this embedding
format. The corpus, chunking, model, revision, metric, and questions were not
changed for the comparison.

## After improvement

| Metric | Baseline | With source/section context | Change |
|---|---:|---:|---:|
| Top-1 | 8/18 (44.4%) | 8/18 (44.4%) | 0 |
| Top-3 | 14/18 (77.8%) | 14/18 (77.8%) | 0 |
| Top-5 | 15/18 (83.3%) | 17/18 (94.4%) | +2 questions |
| MRR@5 | 0.5972 | 0.6194 | +0.0222 |

Per-question expected-source ranks after the improvement:

| ID | Rank | ID | Rank |
|---|---:|---|---:|
| q01 | 5 | q10 | 4 |
| q02 | 3 | q13 | 3 |
| q03 | 3 | q14 | 1 |
| q04 | 1 | q15 | 2 |
| q05 | 5 | q16 | missed top 5 |
| q06 | 2 | q17 | 1 |
| q07 | 1 | q18 | 1 |
| q08 | 1 | q19 | 1 |
| q09 | 1 | q20 | 2 |

The improvement recovered q10 and q13 into the top five. It was not uniformly
better: q01 moved from rank 3 to 5, q03 from 1 to 3, q05 from 4 to 5, and
q06 from 1 to 2. The change is kept because top-5 coverage and MRR@5 improved
on this fixed set, not because every question improved.

Full after-improvement results, including top-five chunk IDs, sources,
sections, and scores, are in `eval/retrieval-results.json`.

## Unanswerable questions

- q11, monthly hosting bill: nearest score 0.434300
- q12, companies personally applied to: nearest score 0.296091

Both still returned five nearest chunks. A similarity threshold cannot be
chosen responsibly from two examples, especially because q11's nearest score
is higher than the top score for some answerable questions. Refusal remains a
later generation/evaluation problem.

## Remaining failure

q16 still misses the expected `DATABASE_ERD.md` source in the top five.
Retrieval prefers frontend/domain deletion chunks and a database cascade
chunk. This is recorded as a known failure; no second tuning change was made
in this phase, so the before/after comparison stays attributable to one
change.

## Verification

- Ingestion: 16 docs, 462 chunks
- Indexing: 462 chunks, 384 dimensions, 64.447 seconds in this run
- Evaluation: 20 questions, 18 normal and 2 unanswerable
- Tests: 21/21 passing, including evaluator metric/validation tests and an
  embedding-context test

## Limits

- Expected-source rank is a retrieval proxy. It does not prove the retrieved
  chunk contains every expected answer point.
- Twenty questions are enough for a first baseline, not a production quality
  claim.
- No LLM answer, citation validation, refusal, API, or security behaviour is
  implemented in this phase.

## Further reading

- [Phase 3 developer learning guide](../architecture/phase3-retrieval-evaluation-developer-learning-guide.md)
