"""CiteGuard Day 1 ingestion.

Load TXT/Markdown documents, split them into overlapping chunks that respect
paragraph/heading boundaries where practical, preserve source metadata, and
write inspectable JSONL. No embeddings or LLM yet: Day 1 proves loading,
chunking, and metadata only.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_CHUNK_SIZE = 700
DEFAULT_OVERLAP = 100
SUPPORTED_SUFFIXES = {".txt", ".md"}


@dataclass
class Chunk:
    chunk_id: str
    source: str
    section: str
    index: int
    text: str


def load_documents(data_dir: Path) -> list[Path]:
    """Return supported document paths under data_dir, sorted for determinism."""
    if not data_dir.exists():
        return []
    return sorted(
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown-ish text into (heading, body) sections.

    Text before the first heading gets an empty heading. Plain text without
    headings returns one section.
    """
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        match = re.match(r"^#{1,6}\s+(.*)$", line.strip())
        if match:
            sections.append((match.group(1).strip(), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(lines).strip()) for h, lines in sections if "\n".join(lines).strip()]


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE,
               overlap: int = DEFAULT_OVERLAP) -> list[str]:
    """Split text into chunks of at most chunk_size characters.

    Prefers paragraph/sentence boundaries inside the window, then steps back
    by `overlap` characters (aligned to a word boundary) so a fact split
    across a boundary still appears whole in a neighbouring chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    paragraphs = [re.sub(r"[ \t]+", " ", p.strip())
                  for p in re.split(r"\n\s*\n", text) if p.strip()]
    text = "\n\n".join(paragraphs)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer a clean boundary in the second half of the window.
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "))
            if cut > chunk_size // 2:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        nxt = max(end - overlap, start + 1)
        # Align to the next word boundary so chunks do not start mid-word.
        space = text.find(" ", nxt, end)
        start = space + 1 if space != -1 else nxt
    return chunks


def build_chunks(data_dir: Path, chunk_size: int = DEFAULT_CHUNK_SIZE,
                 overlap: int = DEFAULT_OVERLAP) -> tuple[list[Chunk], list[str]]:
    """Build chunks for every document; also return warnings (e.g. empty files)."""
    chunks: list[Chunk] = []
    warnings: list[str] = []
    for path in load_documents(data_dir):
        relative = path.relative_to(data_dir).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            warnings.append(f"invalid UTF-8 skipped: {relative}")
            continue
        if not text.strip():
            warnings.append(f"empty document skipped: {relative}")
            continue
        index = 0
        for heading, body in split_sections(text):
            for piece in chunk_text(body, chunk_size, overlap):
                chunks.append(Chunk(
                    chunk_id=f"{relative}#{index}",
                    source=relative,
                    section=heading,
                    index=index,
                    text=piece,
                ))
                index += 1
    return chunks, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="CiteGuard Day 1 ingestion")
    parser.add_argument("--data", default="data", help="document directory")
    parser.add_argument("--out", default="chunks.jsonl", help="JSONL output path")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args()

    data_dir = Path(args.data)
    documents = load_documents(data_dir)
    if not documents:
        print(f"No .txt/.md files in {data_dir}/ - add documents you own first.")
        return 1
    try:
        chunks, warnings = build_chunks(data_dir, args.chunk_size, args.overlap)
    except ValueError as exc:
        print(f"Invalid configuration: {exc}")
        return 2
    for warning in warnings:
        print("WARNING:", warning)
    if not chunks:
        print("No chunks produced - documents are empty or unreadable.")
        return 1
    by_source: dict[str, int] = {}
    for chunk in chunks:
        by_source[chunk.source] = by_source.get(chunk.source, 0) + 1
    for source in sorted(by_source):
        sample = next(c.text for c in chunks if c.source == source)
        print(f"{source}: {by_source[source]} chunk(s)")
        print("  sample:", sample[:160].replace("\n", " "), "...")
    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    print(f"\nTOTAL: {len(documents)} docs, {len(chunks)} chunks "
          f"(size={args.chunk_size}, overlap={args.overlap}) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
