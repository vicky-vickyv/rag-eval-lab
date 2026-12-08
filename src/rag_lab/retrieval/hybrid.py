"""Combine vector and keyword search with Reciprocal Rank Fusion (RRF).

The two searches give scores on different scales (cosine 0-1, BM25 0-20+), so
the scores cannot simply be added. RRF uses only each chunk's rank:

    score = sum over the searches of 1 / (rrf_k + rank)

A chunk ranked well by both searches beats one ranked first by only one of them.
rrf_k = 60 is the value from the original RRF paper; a larger value makes
lower ranks count relatively more.
"""

from rag_lab.retrieval.embedder import Embedder
from rag_lab.retrieval.keyword_index import KeywordIndex
from rag_lab.models import Chunk
from rag_lab.retrieval.vector_index import VectorIndex


def reciprocal_rank_fusion(rankings: list[list[Chunk]], rrf_k: int = 60) -> list[tuple[Chunk, float]]:
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1 / (rrf_k + rank)
            chunks.setdefault(chunk.chunk_id, chunk)
    order = sorted(scores, key=lambda cid: -scores[cid])  # stable: ties keep first-seen order
    return [(chunks[cid], scores[cid]) for cid in order]


class HybridSearcher:
    def __init__(self, vector_index: VectorIndex, candidates: int = 50, rrf_k: int = 60):
        self.vector_index = vector_index
        self.keyword_index = KeywordIndex(vector_index.chunks)  # fast: no model needed
        self.candidates = candidates  # how many results to take from each search
        self.rrf_k = rrf_k

    def ask(self, question: str, embedder: Embedder, k: int = 5) -> list[tuple[Chunk, float]]:
        if k <= 0:
            raise ValueError("k must be greater than 0")
        by_meaning = self.vector_index.ask(question, embedder, self.candidates)
        by_words = self.keyword_index.search(question, self.candidates)
        fused = reciprocal_rank_fusion(
            [[c for c, _ in by_meaning], [c for c, _ in by_words]], self.rrf_k
        )
        return fused[:k]
