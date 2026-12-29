"""CiteGuard Phase 3: reproducible retrieval evaluation.

This measures whether the expected source document appears in the top-k
retrieved chunks. It does not generate answers and does not prove that a
retrieved chunk contains every expected answer point.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Iterable

from vector_store import (
    DEFAULT_INDEX_DIR,
    SentenceTransformerEmbedder,
    VectorStoreError,
    load_index,
    search,
)

SearchFn = Callable[[str], list[dict]]
REQUIRED_FIELDS = ("id", "question", "expected_source", "expected_points", "type")


class EvaluationError(ValueError):
    """Raised when the evaluation dataset is invalid."""


def load_questions(path: Path) -> list[dict]:
    if not path.is_file():
        raise EvaluationError(f"questions file not found: {path}")
    questions: list[dict] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise EvaluationError(f"line {line_number} is not a JSON object")
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise EvaluationError(f"line {line_number} missing fields: {', '.join(missing)}")
        if not isinstance(row["id"], str) or not row["id"].strip():
            raise EvaluationError(f"line {line_number} id must be a non-empty string")
        if row["id"] in seen:
            raise EvaluationError(f"duplicate question id: {row['id']}")
        seen.add(row["id"])
        if not isinstance(row["question"], str) or not row["question"].strip():
            raise EvaluationError(f"line {line_number} question must be a non-empty string")
        if row["type"] not in ("normal", "unanswerable"):
            raise EvaluationError(f"line {line_number} type must be normal or unanswerable")
        if row["type"] == "normal":
            if not isinstance(row["expected_source"], str) or not row["expected_source"].strip():
                raise EvaluationError(f"line {line_number} normal question needs expected_source")
            if not isinstance(row["expected_points"], list) or not row["expected_points"]:
                raise EvaluationError(f"line {line_number} normal question needs expected_points")
        else:
            if row["expected_source"] is not None:
                raise EvaluationError(f"line {line_number} unanswerable expected_source must be null")
            if row["expected_points"] != []:
                raise EvaluationError(f"line {line_number} unanswerable expected_points must be []")
        questions.append({field: row[field] for field in REQUIRED_FIELDS})
    if not questions:
        raise EvaluationError(f"no questions found in {path}")
    return questions


def evaluate(questions: Iterable[dict], search_fn: SearchFn, top_k: int = 5) -> dict:
    """Evaluate expected-source ranks; unanswerable rows are reported separately."""
    if top_k < 5:
        raise EvaluationError("top_k must be at least 5 to measure top-1, top-3, and top-5")
    rows: list[dict] = []
    normal = 0
    hits = {1: 0, 3: 0, 5: 0}
    reciprocal_rank_total = 0.0

    for question in questions:
        results = search_fn(question["question"])[:top_k]
        compact_results = [
            {
                "rank": result["rank"],
                "chunk_id": result["chunk_id"],
                "source": result["source"],
                "section": result["section"],
                "score": result["score"],
            }
            for result in results
        ]
        expected_rank = None
        if question["type"] == "normal":
            normal += 1
            for result in results:
                if result["source"] == question["expected_source"]:
                    expected_rank = result["rank"]
                    break
            if expected_rank is not None:
                reciprocal_rank_total += 1 / expected_rank
                for cutoff in hits:
                    if expected_rank <= cutoff:
                        hits[cutoff] += 1
        rows.append(
            {
                "id": question["id"],
                "type": question["type"],
                "question": question["question"],
                "expected_source": question["expected_source"],
                "expected_source_rank": expected_rank,
                "top_score": results[0]["score"] if results else None,
                "results": compact_results,
            }
        )

    unanswerable = len(rows) - normal
    return {
        "question_count": len(rows),
        "normal_count": normal,
        "unanswerable_count": unanswerable,
        "top_k": top_k,
        "metrics": {
            "top_1_hits": hits[1],
            "top_3_hits": hits[3],
            "top_5_hits": hits[5],
            "top_1_hit_rate": round(hits[1] / normal, 6) if normal else None,
            "top_3_hit_rate": round(hits[3] / normal, 6) if normal else None,
            "top_5_hit_rate": round(hits[5] / normal, 6) if normal else None,
            "mrr_at_5": round(reciprocal_rank_total / normal, 6) if normal else None,
        },
        "questions": rows,
    }


def format_summary(report: dict) -> str:
    metrics = report["metrics"]
    normal = report["normal_count"]
    lines = [
        f"Questions: {report['question_count']} "
        f"({normal} normal, {report['unanswerable_count']} unanswerable)",
        f"Top-1: {metrics['top_1_hits']}/{normal} ({metrics['top_1_hit_rate']:.1%})",
        f"Top-3: {metrics['top_3_hits']}/{normal} ({metrics['top_3_hit_rate']:.1%})",
        f"Top-5: {metrics['top_5_hits']}/{normal} ({metrics['top_5_hit_rate']:.1%})",
        f"MRR@5: {metrics['mrr_at_5']:.4f}",
        "",
        "id  type          expected_rank  top_score  expected_source",
    ]
    for row in report["questions"]:
        rank = row["expected_source_rank"] if row["expected_source_rank"] is not None else "-"
        lines.append(
            f"{row['id']:<3} {row['type']:<13} {str(rank):<14} "
            f"{row['top_score']:.6f}   {row['expected_source'] or '-'}"
        )
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate CiteGuard retrieval")
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default=None, help="optional JSON results path")
    args = parser.parse_args(argv)

    try:
        questions = load_questions(Path(args.questions))
        _index, _metadata, manifest = load_index(Path(args.index_dir))
        embedder = SentenceTransformerEmbedder(
            manifest["model"], manifest.get("model_revision")
        )

        def search_fn(question: str) -> list[dict]:
            return search(question, embedder, Path(args.index_dir), top_k=args.top_k)

        report = evaluate(questions, search_fn, top_k=args.top_k)
        report["index"] = {
            "model": manifest["model"],
            "model_revision": manifest.get("model_revision"),
            "dimension": manifest["dimension"],
            "chunk_count": manifest["chunk_count"],
            "metric": manifest["metric"],
        }
    except (EvaluationError, VectorStoreError) as exc:
        print(f"Error: {exc}")
        return 2

    print(format_summary(report))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
