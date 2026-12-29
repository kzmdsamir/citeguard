# Evaluation questions

One JSON object per line in `questions.jsonl`:

- `id`: stable question ID
- `question`: what a real user would ask
- `expected_source`: file in `data/` that should answer it, or `null` when unanswerable
- `expected_points`: facts a correct answer must contain
- `type`: `normal`, `unanswerable`, later also `prompt_injection` and `private_data`

Day 1 target: 10 questions against the real documents, including at least 2 unanswerable.
The 6 starter questions match the 2 sample documents and must be rewritten when real documents replace the samples.
