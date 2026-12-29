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
        self.assertGreaterEqual(len(rows), 10)
        self.assertGreaterEqual(sum(r["type"] == "unanswerable" for r in rows), 2)
        for row in rows:
            self.assertTrue({"id", "question", "expected_source", "expected_points", "type"} <= set(row))



class HardeningTests(unittest.TestCase):
    def test_actual_overlap_content(self):
        text = " ".join(f"word{i}" for i in range(300))
        chunks = chunk_text(text, chunk_size=700, overlap=100)
        self.assertGreater(len(chunks), 1)
        for a, b in zip(chunks, chunks[1:]):
            shared = max(i for i in range(1, min(len(a), len(b)) + 1) if a[-i:] == b[:i])
            self.assertGreaterEqual(shared, 50)  # word-aligned, close to 100
            self.assertLessEqual(shared, 100)

    def test_no_space_long_word_and_invalid_configs(self):
        chunks = chunk_text("x" * 2000, chunk_size=700, overlap=100)
        self.assertTrue(all(len(c) <= 700 for c in chunks))
        for size, ov in [(0, 0), (-1, 0), (100, -1), (100, 100), (100, 101)]:
            with self.assertRaises(ValueError):
                chunk_text("hello", chunk_size=size, overlap=ov)

    def test_nested_discovery_sections_and_bad_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp); (data / "sub").mkdir()
            (data / "sub" / "a.MD").write_text("intro text\n\n# Setup\nsteps\n\n## Details\nmore\n", encoding="utf-8")
            (data / "b.txt").write_text("plain", encoding="utf-8")
            (data / "bad.txt").write_bytes(b"\xff\xfe invalid")
            (data / "ws.txt").write_text("   \n", encoding="utf-8")
            chunks, warnings = build_chunks(data)
            self.assertEqual([c.source for c in chunks], ["b.txt", "sub/a.MD", "sub/a.MD", "sub/a.MD"])
            self.assertEqual([c.section for c in chunks[1:]], ["", "Setup", "Details"])
            self.assertEqual([c.index for c in chunks[1:]], [0, 1, 2])
            self.assertTrue(any("UTF-8" in w for w in warnings))
            self.assertTrue(any("empty" in w for w in warnings))

    def test_missing_dir(self):
        self.assertEqual(load_documents(Path("/nonexistent-citeguard")), [])

if __name__ == "__main__":
    unittest.main()
