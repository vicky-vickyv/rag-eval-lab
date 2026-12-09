"""Answer a question: search, refuse if the evidence is weak, otherwise ask the model.

Two layers of refusal:
1. Before the model: if the best search score is below min_score, no model call.
2. In the model: the prompt tells it to reply NOT_FOUND when the sources lack the answer.
"""

import re
from dataclasses import dataclass

from rag_lab.generation.llm import Generator
from rag_lab.generation.prompt import NOT_FOUND, build_prompt
from rag_lab.models import Chunk
from rag_lab.retrieval.embedder import Embedder
from rag_lab.retrieval.searcher import Searcher

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[tuple[Chunk, float]]  # what the model was given, best first
    refused: bool
    reason: str  # "", "low score" or "not found by model"
    bad_citations: tuple[int, ...] = ()  # cited numbers that match no source


def cited_numbers(text: str) -> list[int]:
    return [int(n) for group in CITATION.findall(text) for n in re.split(r"\s*,\s*", group)]


def answer_question(
    question: str,
    searcher: Searcher,
    embedder: Embedder,
    generator: Generator,
    k: int = 5,
    min_score: float | None = None,
) -> Answer:
    sources = searcher.ask(question, embedder, k)
    if not sources or (min_score is not None and sources[0][1] < min_score):
        return Answer(NOT_FOUND, sources, True, "low score")

    system, user = build_prompt(question, [c for c, _ in sources])
    text = generator.complete(system, user).strip()
    if text.startswith(NOT_FOUND):
        return Answer(NOT_FOUND, sources, True, "not found by model")
    bad = tuple(n for n in cited_numbers(text) if not 1 <= n <= len(sources))
    return Answer(text, sources, False, "", bad)
