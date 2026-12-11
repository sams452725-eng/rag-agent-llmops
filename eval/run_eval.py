"""Offline evaluation: retrieval Hit@k / MRR + optional LLM-as-a-judge.

Usage:
    python -m eval.run_eval --qa eval/sample_qa.jsonl --k 1 3 5            # retrieval only
    python -m eval.run_eval --qa eval/sample_qa.jsonl --judge              # + faithfulness / relevance
    python -m eval.run_eval --qa eval/sample_qa.jsonl --prompt-version v1  # compare prompt versions

Each JSONL line: {"question": str, "reference": str, "sources": [file names]}
A markdown report is written to eval/reports/.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.metrics import hit_at_k, mean, reciprocal_rank
from rag_agent.config import get_settings


def load_qa(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_score(raw: str) -> int | None:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            return int(json.loads(match.group(0))["score"])
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            pass
    digits = re.findall(r"[1-5]", raw)
    return int(digits[0]) if digits else None


def evaluate(args: argparse.Namespace) -> Path:
    from rag_agent.service import RAGService

    settings = get_settings()
    svc = RAGService(settings)
    if not svc.index_ready:
        raise SystemExit("index is empty - run `make ingest` first")

    qa = load_qa(Path(args.qa))
    max_k = max(args.k)
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(qa):
        relevant = set(item["sources"])
        chunks = svc.retriever.retrieve(item["question"], k=max_k)  # type: ignore[union-attr]
        retrieved_sources = [c.source for c in chunks]
        row: dict[str, Any] = {
            "question": item["question"],
            "retrieved": retrieved_sources,
            "rr": reciprocal_rank(retrieved_sources, relevant),
            **{f"hit@{k}": hit_at_k(retrieved_sources, relevant, k) for k in args.k},
        }
        if args.judge:
            result = svc.ask(item["question"], thread_id=f"eval-{i}", prompt_version=args.prompt_version)
            context = "\n\n".join(c.content for c in chunks)
            faith = svc.llm.invoke(
                svc.prompts.get("judge_faithfulness").render(context=context, answer=result.answer)
            ).content
            rel = svc.llm.invoke(
                svc.prompts.get("judge_relevance").render(
                    question=item["question"], reference=item.get("reference", ""), answer=result.answer
                )
            ).content
            row.update(
                answer=result.answer,
                grounded=result.grounded,
                latency_ms=result.latency_ms,
                faithfulness=parse_score(str(faith)),
                relevance=parse_score(str(rel)),
            )
        rows.append(row)
    return write_report(rows, args, settings)


def write_report(rows: list[dict[str, Any]], args: argparse.Namespace, settings: Any) -> Path:
    out_dir = Path("eval/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"report_{datetime.now():%Y%m%d_%H%M%S}.md"
    lines = [
        "# RAG Evaluation Report",
        "",
        f"- date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- questions: {len(rows)}",
        f"- llm: `{settings.llm_model}` / embedding: `{settings.embedding_model}`",
        f"- retrieval: BM25 + dense (RRF k={settings.rrf_k}), reranker={settings.use_reranker}",
        f"- prompt version: {args.prompt_version or 'default'}",
        "",
        "## Retrieval",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for k in args.k:
        lines.append(f"| Hit@{k} | {mean([r[f'hit@{k}'] for r in rows]):.3f} |")
    lines.append(f"| MRR | {mean([r['rr'] for r in rows]):.3f} |")
    if args.judge:
        faith = [r["faithfulness"] for r in rows if r.get("faithfulness") is not None]
        rel = [r["relevance"] for r in rows if r.get("relevance") is not None]
        lines += [
            "",
            "## Generation (LLM-as-a-judge, 1-5)",
            "",
            "| metric | value |",
            "|---|---|",
            f"| Faithfulness | {mean(faith):.2f} |",
            f"| Answer relevance | {mean(rel):.2f} |",
            f"| Grounded rate | {mean([1.0 if r.get('grounded') else 0.0 for r in rows]):.3f} |",
            f"| Avg latency (ms) | {mean([r['latency_ms'] for r in rows]):.0f} |",
        ]
    lines += ["", "## Per-question", "", "| # | question | retrieved | RR |", "|---|---|---|---|"]
    for i, r in enumerate(rows, start=1):
        lines.append(f"| {i} | {r['question']} | {', '.join(r['retrieved'][:3])} | {r['rr']:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--qa", default="eval/sample_qa.jsonl")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--judge", action="store_true", help="run LLM-as-a-judge generation metrics")
    parser.add_argument("--prompt-version", default=None)
    args = parser.parse_args()
    print(f"report written to {evaluate(args)}")


if __name__ == "__main__":
    main()
