"""The one call every search mode answers, so they can be swapped and compared."""

from typing import Protocol

from rag_lab.models import Chunk
from rag_lab.retrieval.embedder import Embedder


class Searcher(Protocol):
    """Vector, keyword, hybrid and reranked search all answer this call."""

    def ask(self, question: str, embedder: Embedder, k: int = 5) -> list[tuple[Chunk, float]]: ...
