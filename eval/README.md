# Evaluation questions

One JSON object per line in `questions.jsonl`:

- `id`: stable question ID
- `question`: what a real user would ask
- `expected_source`: file in `data/` that should answer it, or `null` when unanswerable
- `expected_points`: facts a correct answer must contain
- `type`: `normal`, `unanswerable`, later also `prompt_injection` and `private_data`

Day 1 target: 10 questions against the real documents, including at least 2 unanswerable.
The 10 current questions are temporary fixture questions against the 2 sample documents (8 normal, 2 unanswerable). They must be rewritten against real documents; fixture results never count as real-document evaluation.
