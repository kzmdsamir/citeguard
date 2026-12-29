# Evaluation questions

One JSON object per line in `questions.jsonl`:

- `id`: stable question ID
- `question`: what a real user would ask
- `expected_source`: file in `data/` that should answer it, or `null` when unanswerable
- `expected_points`: facts a correct answer must contain
- `type`: `normal` or `unanswerable`

Current set: 20 questions against the 16 real documents in
`data/job-tracker/` — 18 normal and 2 unanswerable.

Run retrieval evaluation after building the index:

```bash
.venv/bin/python evaluate_retrieval.py --out eval/retrieval-results.json
```

The evaluator measures the first rank of each expected source in the top five
chunks and reports top-1, top-3, top-5, and MRR@5 for normal questions.
Unanswerable questions are listed separately; nearest chunks and scores do
not prove refusal behaviour. Latest recorded results are in
`retrieval-results.json` and the Phase 3 report.
