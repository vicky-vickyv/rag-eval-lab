import numpy as np
import pytest

from rag_lab.models import Chunk
from rag_lab.vector_index import VectorIndex, cosine_similarity, normalize


class KeywordEmbedder:
    """A fake model: one number per known word, so results are predictable."""

    name = "fake-keywords"
    vocab = ["verification", "requirements", "launch", "fuel", "risk"]

    def embed_passages(self, texts):
        return np.array([self.embed_query(t) for t in texts], dtype=np.float32)

    def embed_query(self, text):
        words = text.lower().split()
        return np.array([words.count(v) for v in self.vocab], dtype=np.float32)


def chunk(n, text):
    return Chunk(f"book.pdf#{n}", text, "book.pdf", n, n, str(n), str(n))


CHUNKS = [
    chunk(0, "verification checks the product meets requirements"),
    chunk(1, "launch vehicle fuel loading"),
    chunk(2, "risk of a late launch"),
]


def index():
    return VectorIndex.build(CHUNKS, KeywordEmbedder())


# --- Cosine similarity ---


def test_same_direction_scores_one():
    assert cosine_similarity(np.array([1, 2]), np.array([2, 4])) == pytest.approx(1.0)


def test_unrelated_scores_zero():
    assert cosine_similarity(np.array([1, 0]), np.array([0, 3])) == pytest.approx(0.0)


def test_opposite_scores_minus_one():
    assert cosine_similarity(np.array([1, 1]), np.array([-1, -1])) == pytest.approx(-1.0)


def test_length_does_not_matter_only_direction():
    short, long = normalize(np.array([3.0, 4.0])), normalize(np.array([30.0, 40.0]))
    assert np.allclose(short, long)
    assert np.linalg.norm(short) == pytest.approx(1.0)


def test_zero_vector_does_not_divide_by_zero():
    assert np.array_equal(normalize(np.array([0.0, 0.0])), [0.0, 0.0])


# --- Search ---


def test_best_match_comes_first():
    results = index().ask("requirements verification", KeywordEmbedder(), k=3)
    assert results[0][0].chunk_id == "book.pdf#0"
    assert results[0][1] == pytest.approx(1.0)


def test_scores_are_sorted_best_first():
    scores = [score for _, score in index().ask("launch fuel", KeywordEmbedder(), k=3)]
    assert scores == sorted(scores, reverse=True)


def test_k_limits_the_number_of_results():
    assert len(index().ask("launch", KeywordEmbedder(), k=2)) == 2
    assert len(index().ask("launch", KeywordEmbedder(), k=10)) == 3


def test_bad_k_is_rejected():
    with pytest.raises(ValueError):
        index().ask("launch", KeywordEmbedder(), k=0)


def test_empty_index_finds_nothing():
    assert VectorIndex.build([], KeywordEmbedder()).search(np.array([1.0]), k=5) == []


def test_question_from_another_model_is_rejected():
    other = KeywordEmbedder()
    other.name = "another-model"
    with pytest.raises(ValueError, match="built with"):
        index().ask("launch", other)


def test_wrong_vector_size_is_rejected():
    with pytest.raises(ValueError, match="numbers"):
        index().search(np.array([1.0, 0.0]))


def test_one_vector_per_chunk_is_required():
    with pytest.raises(ValueError):
        VectorIndex(CHUNKS, np.ones((2, 5)), "fake-keywords")


# --- Saving ---


def test_saved_index_loads_with_the_same_results(tmp_path):
    original = index()
    original.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)

    assert loaded.model == "fake-keywords"
    assert loaded.chunks == original.chunks
    before = original.ask("risk launch", KeywordEmbedder())
    after = loaded.ask("risk launch", KeywordEmbedder())
    assert [c.chunk_id for c, _ in after] == [c.chunk_id for c, _ in before]
    # Computer decimals round slightly (1.0 can become 0.99999994), so compare closely
    assert [s for _, s in after] == pytest.approx([s for _, s in before])
