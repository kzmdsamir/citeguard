import json
import tempfile
import unittest
from pathlib import Path

from evaluate_retrieval import EvaluationError, evaluate, load_questions


def result(rank, source, score):
    return {
        "rank": rank,
        "chunk_id": f"{source}#{rank}",
        "source": source,
        "section": "",
        "index": rank,
        "score": score,
        "metric": "cosine_similarity",
        "text": "example",
    }


class EvaluateRetrievalTests(unittest.TestCase):
    def test_metrics_and_unanswerable_separation(self):
        questions = [
            {
                "id": "q1",
                "question": "one",
                "expected_source": "a.md",
                "expected_points": ["a"],
                "type": "normal",
            },
            {
                "id": "q2",
                "question": "two",
                "expected_source": "b.md",
                "expected_points": ["b"],
                "type": "normal",
            },
            {
                "id": "q3",
                "question": "unknown",
                "expected_source": None,
                "expected_points": [],
                "type": "unanswerable",
            },
        ]
        answers = {
            "one": [result(1, "a.md", 0.9), result(2, "x.md", 0.8)],
            "two": [result(1, "x.md", 0.9), result(2, "y.md", 0.8), result(3, "b.md", 0.7)],
            "unknown": [result(1, "x.md", 0.4)],
        }

        report = evaluate(questions, answers.__getitem__)

        self.assertEqual(report["metrics"]["top_1_hits"], 1)
        self.assertEqual(report["metrics"]["top_3_hits"], 2)
        self.assertEqual(report["metrics"]["top_5_hits"], 2)
        self.assertEqual(report["metrics"]["mrr_at_5"], round((1 + 1 / 3) / 2, 6))
        self.assertIsNone(report["questions"][2]["expected_source_rank"])
        self.assertEqual(report["questions"][2]["top_score"], 0.4)

    def test_missed_expected_source_counts_as_zero(self):
        questions = [
            {
                "id": "q1",
                "question": "one",
                "expected_source": "a.md",
                "expected_points": ["a"],
                "type": "normal",
            }
        ]
        report = evaluate(questions, lambda _q: [result(1, "x.md", 0.5)])
        self.assertEqual(report["metrics"]["top_5_hit_rate"], 0.0)
        self.assertIsNone(report["questions"][0]["expected_source_rank"])

    def test_load_questions_rejects_duplicate_ids(self):
        row = {
            "id": "q1",
            "question": "one",
            "expected_source": "a.md",
            "expected_points": ["a"],
            "type": "normal",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(EvaluationError):
                load_questions(path)

    def test_top_k_below_five_is_rejected(self):
        with self.assertRaises(EvaluationError):
            evaluate([], lambda _q: [], top_k=3)


if __name__ == "__main__":
    unittest.main()
