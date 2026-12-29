"""CiteGuard Phase 2: local embeddings, FAISS storage, and semantic search.

The corpus is embedded once and persisted locally. A query is embedded with
the same model, then FAISS returns the nearest chunk vectors. Vectors are
L2-normalized, so FAISS inner product is cosine similarity: higher is closer.
No answer generation happens in this phase.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DEFAULT_INDEX_DIR = Path(".citeguard-index")
REQUIRED_FIELDS = ("chunk_id", "source", "section", "index", "text")
Embedder = Callable[[Sequence[str]], np.ndarray]


class VectorStoreError(ValueError):
    """Raised for invalid chunks, queries, or a missing/corrupt index."""


def load_chunks(path: Path) -> list[dict]:
    """Load and validate chunks.jsonl records."""
    if not path.is_file():
        raise VectorStoreError(f"chunks file not found: {path}")
    chunks: list[dict] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise VectorStoreError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise VectorStoreError(f"line {line_number} is not a JSON object")
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise VectorStoreError(f"line {line_number} missing fields: {', '.join(missing)}")
        for field in ("chunk_id", "source", "section", "text"):
            if not isinstance(row[field], str):
                raise VectorStoreError(f"line {line_number} field {field} must be a string")
        if not isinstance(row["index"], int) or isinstance(row["index"], bool):
            raise VectorStoreError(f"line {line_number} field index must be an integer")
        if not row["chunk_id"].strip() or not row["source"].strip() or not row["text"].strip():
            raise VectorStoreError(f"line {line_number} has an empty chunk_id, source, or text")
        if row["chunk_id"] in seen:
            raise VectorStoreError(f"duplicate chunk_id: {row['chunk_id']}")
        seen.add(row["chunk_id"])
        chunks.append({field: row[field] for field in REQUIRED_FIELDS})
    if not chunks:
        raise VectorStoreError(f"no chunks found in {path}")
    return chunks


def _normalized(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise VectorStoreError(f"embedder returned invalid shape: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise VectorStoreError("embedder returned non-finite values")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise VectorStoreError("embedder returned a zero vector")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def _faiss():
    try:
        import faiss
    except ImportError as exc:
        raise VectorStoreError(
            "faiss-cpu is not installed; install requirements.txt first"
        ) from exc
    return faiss


def embedding_text(chunk: dict) -> str:
    """Add source/section context for embedding without changing stored text."""
    context = [f"Source: {chunk['source']}"]
    if chunk["section"].strip():
        context.append(f"Section: {chunk['section']}")
    return "\n".join(context) + "\n\n" + chunk["text"]


def build_index(
    chunks: Sequence[dict],
    embedder: Embedder,
    index_dir: Path = DEFAULT_INDEX_DIR,
    model_name: str = DEFAULT_MODEL,
    model_revision: str | None = DEFAULT_REVISION,
) -> dict:
    """Embed chunks and replace the local index; re-indexing never appends."""
    if not chunks:
        raise VectorStoreError("cannot index an empty chunk list")
    started = time.perf_counter()
    vectors = _normalized(embedder([embedding_text(chunk) for chunk in chunks]))
    if vectors.shape[0] != len(chunks):
        raise VectorStoreError("embedder returned a different number of vectors than chunks")

    faiss = _faiss()
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": model_name,
        "model_revision": model_revision,
        "dimension": int(vectors.shape[1]),
        "chunk_count": len(chunks),
        "metric": "cosine_similarity",
        "store": "faiss IndexFlatIP over L2-normalized vectors",
        "embedding_text": "source and section context prepended to chunk text",
    }
    # Write complete replacements, then swap them in. A rebuild therefore
    # replaces the old corpus instead of duplicating chunk IDs.
    faiss.write_index(index, str(index_dir / "index.faiss.tmp"))
    (index_dir / "metadata.jsonl.tmp").write_text(
        "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks),
        encoding="utf-8",
    )
    (index_dir / "manifest.json.tmp").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    for name in ("index.faiss", "metadata.jsonl", "manifest.json"):
        (index_dir / f"{name}.tmp").replace(index_dir / name)
    manifest["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    return manifest


def load_index(index_dir: Path = DEFAULT_INDEX_DIR):
    """Load a persisted FAISS index plus its metadata and manifest."""
    paths = [index_dir / name for name in ("index.faiss", "metadata.jsonl", "manifest.json")]
    if not index_dir.is_dir() or not all(path.is_file() for path in paths):
        raise VectorStoreError(
            f"index not found in {index_dir}; run: python vector_store.py index"
        )
    faiss = _faiss()
    index = faiss.read_index(str(paths[0]))
    metadata = [
        json.loads(line)
        for line in paths[1].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    if index.ntotal != len(metadata) or manifest.get("chunk_count") != len(metadata):
        raise VectorStoreError("index, metadata, and manifest counts do not match")
    if index.d != manifest.get("dimension"):
        raise VectorStoreError("index and manifest dimensions do not match")
    return index, metadata, manifest


def search(
    query: str,
    embedder: Embedder,
    index_dir: Path = DEFAULT_INDEX_DIR,
    top_k: int = 5,
) -> list[dict]:
    """Return up to top_k chunks ranked by cosine similarity, highest first."""
    if not query.strip():
        raise VectorStoreError("query must not be empty")
    if top_k <= 0:
        raise VectorStoreError("top_k must be positive")
    index, metadata, _manifest = load_index(index_dir)
    query_vector = _normalized(embedder([query]))
    if query_vector.shape[1] != index.d:
        raise VectorStoreError(
            f"query dimension {query_vector.shape[1]} does not match index dimension {index.d}"
        )
    scores, positions = index.search(query_vector, min(top_k, index.ntotal))
    results: list[dict] = []
    for rank, (score, position) in enumerate(zip(scores[0], positions[0]), 1):
        if position < 0:
            continue
        chunk = metadata[int(position)]
        results.append({
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "section": chunk["section"],
            "index": chunk["index"],
            "score": round(float(score), 6),
            "metric": "cosine_similarity",
            "text": chunk["text"],
        })
    return results


class SentenceTransformerEmbedder:
    """Local Hugging Face sentence-transformers embedder (CPU by default)."""

    def __init__(self, model_name: str = DEFAULT_MODEL, revision: str | None = DEFAULT_REVISION):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise VectorStoreError(
                "sentence-transformers is not installed; install requirements.txt first"
            ) from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, revision=revision, device="cpu")

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(
            list(texts),
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CiteGuard local vector search")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="embed chunks and build the local index")
    index_parser.add_argument("--chunks", default="chunks.jsonl")
    index_parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    index_parser.add_argument("--model", default=DEFAULT_MODEL)
    index_parser.add_argument("--revision", default=DEFAULT_REVISION)

    query_parser = subparsers.add_parser("query", help="return the top matching chunks")
    query_parser.add_argument("question")
    query_parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    query_parser.add_argument("--top-k", type=int, default=5)
    query_parser.add_argument("--model", default=None,
                              help="defaults to the model recorded in the index manifest")
    query_parser.add_argument("--revision", default=None)
    args = parser.parse_args(argv)

    try:
        if args.command == "index":
            chunks = load_chunks(Path(args.chunks))
            embedder = SentenceTransformerEmbedder(args.model, args.revision)
            manifest = build_index(chunks, embedder, Path(args.index_dir), args.model, args.revision)
            print(json.dumps(manifest, indent=2))
            print(f"Indexed {manifest['chunk_count']} chunks -> {args.index_dir}")
        else:
            _index, _metadata, manifest = load_index(Path(args.index_dir))
            model_name = args.model or manifest["model"]
            if model_name != manifest["model"]:
                raise VectorStoreError(
                    f"model {model_name} does not match indexed model {manifest['model']}"
                )
            embedder = SentenceTransformerEmbedder(model_name, args.revision or manifest.get("model_revision"))
            for result in search(args.question, embedder, Path(args.index_dir), args.top_k):
                print(json.dumps(result, ensure_ascii=False))
    except VectorStoreError as exc:
        print(f"Error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
