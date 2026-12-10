"""Measure answer generation on the evaluation questions.

For every question it records the answer, the search scores, whether the right
page was among the sources, and whether the model refused. The results are saved
to a file so answers can be read and the refusal threshold chosen without
calling the model again.

Usage:
    python -m rag_lab.evaluate_answers data/eval/questions.jsonl data/index/structure-merged results.jsonl

The provider and key come from .env (see .env.example).
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from rag_lab.evaluate import Case, is_relevant, load_cases
from rag_lab.generation.answer import answer_question
from rag_lab.generation.env import load_env
from rag_lab.generation.llm import Generator, make_generator
from rag_lab.retrieval.embedder import Embedder, FastEmbedder
from rag_lab.retrieval.hybrid import HybridSearcher
from rag_lab.retrieval.reranker import FastReranker, Reranker, RerankSearcher
from rag_lab.retrieval.searcher import Searcher
from rag_lab.retrieval.vector_index import VectorIndex


@dataclass(frozen=True)
class Row:
    id: str
    kind: str
    question: str
    expected_pages: list[int]  # empty: the document has no answer
    top_score: float | None
    refused: bool
    reason: str  # "", "low score", "not found by model" or "error"
    text: str
    source_pages: list[int]  # first PDF page of each source, best first
    right_page_in_sources: bool
    bad_citations: list[int]
    error: str = ""


def run_cases(
    cases: list[Case],
    searcher: Searcher,
    embedder: Embedder,
    generator: Generator,
    k: int = 5,
    min_score: float | None = None,
) -> list[Row]:
    rows = []
    for case in cases:
        try:
            answer = answer_question(case.question, searcher, embedder, generator, k, min_score)
        except Exception as error:  # one failed call must not lose the other results
            print(f"  {case.id}: error: {error}")
            rows.append(Row(case.id, case.kind, case.question, list(case.pdf_pages), None,
                            False, "error", "", [], False, [], str(error)))
            continue
        rows.append(Row(
            id=case.id, kind=case.kind, question=case.question, expected_pages=list(case.pdf_pages),
            top_score=answer.sources[0][1] if answer.sources else None,
            refused=answer.refused, reason=answer.reason, text=answer.text,
            source_pages=[c.first_pdf_page for c, _ in answer.sources],
            right_page_in_sources=any(is_relevant(c, case) for c, _ in answer.sources),
            bad_citations=list(answer.bad_citations),
        ))
    return rows


def summarize(rows: list[Row]) -> str:
    answerable = [r for r in rows if r.expected_pages]
    unanswerable = [r for r in rows if not r.expected_pages]
    errors = [r.id for r in rows if r.reason == "error"]
    lines = []

    ok = [r for r in answerable if r.reason != "error"]
    refused = [r for r in ok if r.refused]
    answered = [r for r in ok if not r.refused]
    lines.append(f"Questions with an answer in the document: {len(answerable)}")
    lines.append(f"  answered: {len(answered)}   wrongly refused: {len(refused)}"
                 + (f" ({', '.join(r.id for r in refused)})" if refused else ""))
    lines.append(f"  right page was among the sources: {sum(r.right_page_in_sources for r in ok)} of {len(ok)}")
    lines.append(f"  answers with a citation that matches no source: {sum(bool(r.bad_citations) for r in answered)}")
    lines.append(f"  answers with no citation at all: "
                 f"{sum(not r.refused and '[' not in r.text for r in answered)}")

    ok_no = [r for r in unanswerable if r.reason != "error"]
    lines.append(f"Questions with no answer in the document: {len(unanswerable)}")
    lines.append(f"  correctly refused: {sum(r.refused for r in ok_no)}   "
                 f"answered anyway: {sum(not r.refused for r in ok_no)}"
                 + (f" ({', '.join(r.id for r in ok_no if not r.refused)})"
                    if any(not r.refused for r in ok_no) else ""))
    if errors:
        lines.append(f"Errors (not counted above): {', '.join(errors)}")
    return "\n".join(lines)


def main(
    argv: list[str] | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    generator: Generator | None = None,
) -> list[Row]:
    parser = argparse.ArgumentParser(description="Measure answer generation")
    parser.add_argument("questions")
    parser.add_argument("index", help="folder saved by build_index")
    parser.add_argument("output", help="where to save one result per question (.jsonl)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=None, help="refuse below this rerank score")
    args = parser.parse_args(argv)

    load_env()
    generator = generator or make_generator()
    embedder = embedder or FastEmbedder()
    reranker = reranker or FastReranker()
    searcher = RerankSearcher(HybridSearcher(VectorIndex.load(args.index)), reranker)

    rows = run_cases(load_cases(args.questions), searcher, embedder, generator, args.k, args.min_score)
    Path(args.output).write_text(
        "\n".join(json.dumps(asdict(r), ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(f"\nModel: {generator.name}   k={args.k}   min-score={args.min_score}")
    print(summarize(rows))
    return rows


if __name__ == "__main__":
    main()
