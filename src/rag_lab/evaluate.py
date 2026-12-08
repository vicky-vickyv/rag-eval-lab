"""Measure how often search finds the page that answers a question.

Each test question lists the PDF pages where its answer appears. A chunk counts
as a hit if it covers one of those pages. Pages, not chunk ids, are used so that
different chunking strategies can be compared on the same questions.

Usage:
    python -m rag_lab.evaluate data/eval/questions.jsonl data/index/fixed data/index/structure
    python -m rag_lab.evaluate data/eval/questions.jsonl data/index/structure --modes vector keyword hybrid rerank
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from rag_lab.retrieval.embedder import Embedder, FastEmbedder
from rag_lab.retrieval.hybrid import HybridSearcher
from rag_lab.retrieval.keyword_index import KeywordIndex
from rag_lab.retrieval.reranker import FastReranker, RerankSearcher, Reranker
from rag_lab.retrieval.searcher import Searcher
from rag_lab.models import Chunk
from rag_lab.retrieval.vector_index import VectorIndex


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    pdf_pages: tuple[int, ...]  # empty: the document has no answer
    kind: str


@dataclass
class Report:
    k: int
    recall: float  # share of questions with a hit in the top k
    mrr: float  # mean of 1/rank of the first hit (0 if none in the top k)
    by_kind: dict[str, float] = field(default_factory=dict)  # recall per question kind
    misses: list[str] = field(default_factory=list)
    answer_top_score: float = 0.0  # mean best score, questions with an answer
    no_answer_top_score: float = 0.0  # mean best score, questions without one


def load_cases(path: str | Path) -> list[Case]:
    cases = []
    for line in Path(path).read_text("utf-8").splitlines():
        if line.strip():
            data = json.loads(line)
            cases.append(Case(data["id"], data["question"], tuple(data["pdf_pages"]), data["kind"]))
    return cases


def is_relevant(chunk: Chunk, case: Case) -> bool:
    return any(chunk.first_pdf_page <= p <= chunk.last_pdf_page for p in case.pdf_pages)


def first_hit_rank(results: list[tuple[Chunk, float]], case: Case) -> int | None:
    """Rank (1 = best) of the first relevant chunk, or None if there is none."""
    for rank, (chunk, _) in enumerate(results, start=1):
        if is_relevant(chunk, case):
            return rank
    return None


def evaluate(index: Searcher, embedder: Embedder | None, cases: list[Case], k: int = 5) -> Report:
    answerable = [c for c in cases if c.pdf_pages]
    if not answerable:
        raise ValueError("need at least one question with an answer page")

    ranks, top_scores, no_answer_scores = {}, [], []
    for case in cases:
        results = index.ask(case.question, embedder, k)
        best = results[0][1] if results else 0.0
        if case.pdf_pages:
            ranks[case.id] = first_hit_rank(results, case)
            top_scores.append(best)
        else:
            no_answer_scores.append(best)

    def recall(group: list[Case]) -> float:
        return mean(ranks[c.id] is not None for c in group)

    kinds = sorted({c.kind for c in answerable})
    return Report(
        k=k,
        recall=recall(answerable),
        mrr=mean(1 / ranks[c.id] if ranks[c.id] else 0 for c in answerable),
        by_kind={kind: recall([c for c in answerable if c.kind == kind]) for kind in kinds},
        misses=[c.id for c in answerable if ranks[c.id] is None],
        answer_top_score=mean(top_scores),
        no_answer_top_score=mean(no_answer_scores) if no_answer_scores else 0.0,
    )


def main(
    argv: list[str] | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> None:
    parser = argparse.ArgumentParser(description="Measure retrieval quality")
    parser.add_argument("questions")
    parser.add_argument("indexes", nargs="+", help="folders saved by VectorIndex.save")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--modes", nargs="+", choices=["vector", "keyword", "hybrid", "rerank"], default=["vector"]
    )
    args = parser.parse_args(argv)

    cases = load_cases(args.questions)
    if embedder is None and set(args.modes) != {"keyword"}:
        embedder = FastEmbedder()  # keyword search alone needs no model
    if reranker is None and "rerank" in args.modes:
        reranker = FastReranker()
    for folder in args.indexes:
        index = VectorIndex.load(folder)
        for mode in args.modes:
            searcher = make_searcher(index, mode, reranker)
            print_report(f"{Path(folder).name} [{mode}]", evaluate(searcher, embedder, cases, args.k))


def make_searcher(index: VectorIndex, mode: str, reranker: Reranker | None = None) -> Searcher:
    if mode == "keyword":
        return KeywordIndex(index.chunks)
    if mode == "hybrid":
        return HybridSearcher(index)
    if mode == "rerank":
        return RerankSearcher(HybridSearcher(index), reranker)  # hybrid finds, reranker reorders
    return index


def print_report(name: str, report: Report) -> None:
    print(f"\n{name}  (k={report.k})")
    print(f"  Recall@{report.k}: {report.recall:.0%}   MRR@{report.k}: {report.mrr:.2f}")
    for kind, value in report.by_kind.items():
        print(f"  {kind:<14} {value:.0%}")
    # Scores are on different scales per mode (cosine, BM25, RRF): compare within a mode only
    print(f"  top score: answerable {report.answer_top_score:.3f}, "
          f"no answer {report.no_answer_top_score:.3f}")
    print(f"  missed: {', '.join(report.misses) or 'none'}")


if __name__ == "__main__":
    main()
