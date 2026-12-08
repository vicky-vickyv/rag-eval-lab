import pytest

from rag_lab.retrieval.hybrid import HybridSearcher, reciprocal_rank_fusion
from rag_lab.models import Chunk
from rag_lab.retrieval.vector_index import VectorIndex
from tests.fakes import KeywordEmbedder


def chunk(n, text):
    return Chunk(f"book.pdf#{n}", text, "book.pdf", n, n, str(n), str(n))


A, B, C = chunk(0, "a"), chunk(1, "b"), chunk(2, "c")


def test_fusion_adds_one_over_k_plus_rank():
    fused = reciprocal_rank_fusion([[A, B], [B, C]], rrf_k=60)
    assert [c for c, _ in fused] == [B, A, C]
    assert [s for _, s in fused] == pytest.approx([1 / 62 + 1 / 61, 1 / 61, 1 / 62])


def test_chunk_found_by_both_beats_first_place_in_one():
    fused = reciprocal_rank_fusion([[A, C], [B, C]])
    assert fused[0][0] == C  # 2nd in both (2/62) beats 1st in one (1/61)


def test_hybrid_finds_a_word_the_vector_model_does_not_know():
    chunks = [
        chunk(0, "verification requirements"),
        chunk(1, "launch fuel"),
        chunk(2, "the kdp review"),  # "kdp" is not in the fake model's vocabulary
    ]
    hybrid = HybridSearcher(VectorIndex.build(chunks, KeywordEmbedder()))
    results = hybrid.ask("kdp", KeywordEmbedder(), k=1)
    assert results[0][0].chunk_id == "book.pdf#2"


def test_hybrid_keeps_vector_matches_without_shared_words():
    chunks = [chunk(0, "verification requirements"), chunk(1, "launch fuel")]
    hybrid = HybridSearcher(VectorIndex.build(chunks, KeywordEmbedder()))
    # Both searches agree here, so the order is the same as either alone
    assert [c.chunk_id for c, _ in hybrid.ask("fuel launch", KeywordEmbedder(), k=2)][0] == "book.pdf#1"


def test_hybrid_rejects_bad_k():
    hybrid = HybridSearcher(VectorIndex.build([chunk(0, "risk")], KeywordEmbedder()))
    with pytest.raises(ValueError):
        hybrid.ask("risk", KeywordEmbedder(), k=0)
