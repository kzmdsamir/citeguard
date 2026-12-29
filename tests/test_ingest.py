import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ingest import build_chunks, chunk_text, load_documents, split_sections


class ChunkTextTests(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\n  "), [])

    def test_short_text_single_chunk(self):
        self.assertEqual(chunk_text("hello world"), ["hello world"])

    def test_long_text_respects_size_and_overlap(self):
        text = "word " * 400
        chunks = chunk_text(text.strip(), chunk_size=700, overlap=100)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 700 for c in chunks))

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("hello", chunk_size=100, overlap=100)


class SectionTests(unittest.TestCase):
    def test_headings_become_sections(self):
        sections = split_sections("intro\n\n# Setup\nsteps here\n\n# Usage\nrun it")
        self.assertEqual([h for h, _ in sections], ["", "Setup", "Usage"])


class BuildChunksTests(unittest.TestCase):
    def test_metadata_and_suffix_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "Guide.MD").write_text("# Setup\nInstall the thing.\n", encoding="utf-8")
            (data / "empty.txt").write_text("", encoding="utf-8")
            (data / "ignore.pdf").write_text("nope", encoding="utf-8")
            self.assertEqual(len(load_documents(data)), 2)
            chunks, warnings = build_chunks(data)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0].source, "Guide.MD")
            self.assertEqual(chunks[0].section, "Setup")
            self.assertEqual(chunks[0].chunk_id, "Guide.MD#0")
            self.assertTrue(any("empty" in w for w in warnings))


class EvalFileTests(unittest.TestCase):
    def test_questions_jsonl_schema(self):
        path = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 6)
        self.assertGreaterEqual(sum(r["type"] == "unanswerable" for r in rows), 2)
        for row in rows:
            self.assertTrue({"id", "question", "expected_source", "expected_points", "type"} <= set(row))


if __name__ == "__main__":
    unittest.main()
