import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vector_store import (
    VectorStoreError,
    build_index,
    embedding_text,
    load_chunks,
    load_index,
    search,
)

HAS_FAISS = importlib.util.find_spec("faiss") is not None


def fake_embedder(texts):
    """Deterministic bag-of-words vectors; unit tests do not load a real model."""
    vocabulary = ["token", "database", "frontend", "deployment"]
    rows = []
    for text in texts:
        lowered = text.lower()
        rows.append([lowered.count(word) + 0.01 for word in vocabulary])
    return np.array(rows, dtype=np.float32)


CHUNKS = [
    {"chunk_id": "a.md#0", "source": "a.md", "section": "Auth", "index": 0,
     "text": "token token database"},
    {"chunk_id": "b.md#0", "source": "b.md", "section": "UI", "index": 0,
     "text": "frontend frontend deployment"},
    {"chunk_id": "c.md#0", "source": "c.md", "section": "Data", "index": 0,
     "text": "database database database"},
]


@unittest.skipUnless(HAS_FAISS, "faiss-cpu not installed")
class VectorStoreTests(unittest.TestCase):
    def test_embedding_text_adds_context_without_changing_chunk(self):
        chunk = dict(CHUNKS[0])
        self.assertEqual(
            embedding_text(chunk),
            "Source: a.md\nSection: Auth\n\ntoken token database",
        )
        self.assertEqual(chunk["text"], "token token database")

    def test_metadata_round_trip_and_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp) / "index"
            manifest = build_index(CHUNKS, fake_embedder, index_dir, "fake-model")
            self.assertEqual(manifest["chunk_count"], 3)
            self.assertEqual(manifest["dimension"], 4)
            results = search("token", fake_embedder, index_dir, top_k=2)
            self.assertEqual(results[0]["chunk_id"], "a.md#0")
            self.assertEqual(results[0]["source"], "a.md")
            self.assertEqual(results[0]["section"], "Auth")
            self.assertEqual(results[0]["index"], 0)
            self.assertEqual(results[0]["text"], CHUNKS[0]["text"])
            self.assertGreater(results[0]["score"], results[1]["score"])

    def test_reindex_replaces_instead_of_duplicating(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp) / "index"
            build_index(CHUNKS, fake_embedder, index_dir, "fake-model")
            build_index(CHUNKS[:2], fake_embedder, index_dir, "fake-model")
            index, metadata, manifest = load_index(index_dir)
            self.assertEqual(index.ntotal, 2)
            self.assertEqual(len(metadata), 2)
            self.assertEqual(manifest["chunk_count"], 2)
            self.assertEqual(len({row["chunk_id"] for row in metadata}), 2)

    def test_top_k_bounds_and_larger_than_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp) / "index"
            build_index(CHUNKS, fake_embedder, index_dir, "fake-model")
            self.assertEqual(len(search("database", fake_embedder, index_dir, top_k=99)), 3)
            with self.assertRaises(VectorStoreError):
                search("database", fake_embedder, index_dir, top_k=0)

    def test_empty_query_and_missing_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(VectorStoreError):
                search("   ", fake_embedder, Path(tmp) / "missing")
            with self.assertRaises(VectorStoreError):
                search("token", fake_embedder, Path(tmp) / "missing")

    def test_load_chunks_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text(json.dumps(CHUNKS[0]) + "\n" + json.dumps(CHUNKS[0]) + "\n",
                            encoding="utf-8")
            with self.assertRaises(VectorStoreError):
                load_chunks(path)
            path.write_text('{"chunk_id": "x"}\n', encoding="utf-8")
            with self.assertRaises(VectorStoreError):
                load_chunks(path)


if __name__ == "__main__":
    unittest.main()
