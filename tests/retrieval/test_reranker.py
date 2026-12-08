import pytest

from rag_lab.models import Chunk
from rag_lab.retrieval.reranker import RerankSearcher
from rag_lab.retrieval.vector_index import VectorIndex
from tests.fakes import KeywordEmbedder


def chunk(n, text):
    return Chunk(f"book.pdf#{n}", text, "book.pdf", n, n, str(n), str(n))


CHUNKS = [
    chunk(0, "verification requirements"),
    chunk(1, "verification launch"),
    chunk(2, "verification fuel"),
]


class PreferWord:
    """A fake reranker: a text scores 1 if it has the word, otherwise 0."""

    name = "fake-reranker"

    def __init__(self, word):
        self.word = word
        self.seen = []

    def score(self, question, texts):
        self.seen.append(list(texts))
        return [1.0 if self.word in t else 0.0 for t in texts]


def searcher(word, candidates=20):
    index = VectorIndex.build(CHUNKS, KeywordEmbedder())
    return RerankSearcher(index, PreferWord(word), candidates)


def test_reranker_can_change_the_order_of_the_first_search():
    first = VectorIndex.build(CHUNKS, KeywordEmbedder()).ask("verification", KeywordEmbedder(), 3)
    assert first[0][0] == CHUNKS[0]  # the first search puts chunk 0 on top

    results = searcher("fuel").ask("verification", KeywordEmbedder(), 3)
    assert results[0][0] == CHUNKS[2]
    assert results[0][1] == 1.0  # the score is now the reranker's score


def test_ties_keep_the_order_of_the_first_search():
    results = searcher("nothing").ask("verification", KeywordEmbedder(), 3)
    assert [c for c, _ in results] == [c for c, _ in
        VectorIndex.build(CHUNKS, KeywordEmbedder()).ask("verification", KeywordEmbedder(), 3)]


def test_only_the_candidates_are_reranked():
    s = searcher("fuel", candidates=2)
    results = s.ask("verification", KeywordEmbedder(), 1)
    assert len(s.reranker.seen[0]) == 2  # the reranker never saw the third chunk
    assert CHUNKS[2] not in [c for c, _ in results]


def test_k_larger_than_candidates_still_returns_k_results():
    s = searcher("fuel", candidates=1)
    assert len(s.ask("verification", KeywordEmbedder(), 3)) == 3


def test_no_results_means_no_reranking():
    keyword_only = RerankSearcher(_Empty(), PreferWord("fuel"))
    assert keyword_only.ask("zebra", KeywordEmbedder(), 3) == []
    assert keyword_only.reranker.seen == []


class _Empty:
    def ask(self, question, embedder, k=5):
        return []


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        searcher("fuel").ask("verification", KeywordEmbedder(), 0)
