# Evaluation questions

One JSON object per line in `questions.jsonl`:

- `id`: stable question ID
- `question`: what a real user would ask
- `expected_source`: file in `data/` that should answer it, or `null` when unanswerable
- `expected_points`: facts a correct answer must contain
- `type`: `normal` or `unanswerable`

Current set: 12 questions against the 16 real documents in
`data/job-tracker/` — 10 normal and 2 unanswerable. These questions are the
Phase 3 retrieval-evaluation set; no retrieval score is claimed yet.
