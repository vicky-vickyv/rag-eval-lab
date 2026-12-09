"""Ask a question and get an answer with citations from a saved index.

Usage:
    python -m rag_lab.ask "What is a KDP?" data/index/structure-merged
    python -m rag_lab.ask "..." data/index/structure-merged --min-score 0

The provider and key come from .env (see .env.example).
"""

import argparse

from rag_lab.generation.answer import Answer, answer_question
from rag_lab.generation.env import load_env
from rag_lab.generation.llm import Generator, make_generator
from rag_lab.generation.prompt import describe
from rag_lab.retrieval.embedder import Embedder, FastEmbedder
from rag_lab.retrieval.hybrid import HybridSearcher
from rag_lab.retrieval.reranker import FastReranker, Reranker, RerankSearcher
from rag_lab.retrieval.vector_index import VectorIndex


def print_answer(answer: Answer) -> None:
    print(f"\n{answer.text}")
    if answer.refused:
        print(f"\n(refused: {answer.reason})")
    if answer.bad_citations:
        print(f"\nWarning: cited numbers with no source: {list(answer.bad_citations)}")
    print("\nSources:")
    for i, (chunk, score) in enumerate(answer.sources, start=1):
        print(f"  [{i}] {describe(chunk)}  (score {score:.2f})")


def main(
    argv: list[str] | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    generator: Generator | None = None,
) -> Answer:
    parser = argparse.ArgumentParser(description="Answer a question from the handbook")
    parser.add_argument("question")
    parser.add_argument("index", help="folder saved by build_index")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=None, help="refuse below this rerank score")
    args = parser.parse_args(argv)

    load_env()
    generator = generator or make_generator()  # fails early if .env is not set up
    embedder = embedder or FastEmbedder()
    reranker = reranker or FastReranker()
    searcher = RerankSearcher(HybridSearcher(VectorIndex.load(args.index)), reranker)
    answer = answer_question(args.question, searcher, embedder, generator, args.k, args.min_score)
    print_answer(answer)
    return answer


if __name__ == "__main__":
    main()
