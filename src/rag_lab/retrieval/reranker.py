"""Reorder search results by reading each question and chunk together.

The embedding model turns the question and every chunk into vectors separately,
so it never sees them side by side. A cross-encoder reads the question and one
chunk as a single input and scores how well that chunk answers the question.
That is more accurate but slower, so it is only run on the few best candidates
from a fast search (here: hybrid), not on every chunk.
"""

from typing import Protocol

from rag_lab.models import Chunk
from rag_lab.retrieval.embedder import Embedder
from rag_lab.retrieval.searcher import Searcher


class Reranker(Protocol):
    """Anything that scores how well each text answers a question."""

    name: str

    def score(self, question: str, texts: list[str]) -> list[float]: ...


class FastReranker:
    """A small local cross-encoder (about 80 MB) that runs on the CPU."""

    def __init__(self, name: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        # Imported here so the rest of the project works without this package
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = name
        self._model = TextCrossEncoder(model_name=name)

    def score(self, question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(question, texts)]


class RerankSearcher:
    def __init__(self, base: Searcher, reranker: Reranker, candidates: int = 20):
        self.base = base
        self.reranker = reranker
        self.candidates = candidates  # how many results from the first search to rerank

    def ask(self, question: str, embedder: Embedder, k: int = 5) -> list[tuple[Chunk, float]]:
        if k <= 0:
            raise ValueError("k must be greater than 0")
        found = [c for c, _ in self.base.ask(question, embedder, max(self.candidates, k))]
        if not found:
            return []
        scores = self.reranker.score(question, [c.text for c in found])
        order = sorted(range(len(found)), key=lambda i: -scores[i])  # stable: ties keep search order
        return [(found[i], scores[i]) for i in order[:k]]
