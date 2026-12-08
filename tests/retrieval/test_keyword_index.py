import pytest

from rag_lab.retrieval.keyword_index import KeywordIndex, tokenize
from rag_lab.models import Chunk


def chunk(n, text):
    return Chunk(f"book.pdf#{n}", text, "book.pdf", n, n, str(n), str(n))


def ids(results):
    return [c.chunk_id for c, _ in results]


def test_tokens_are_lowercase_words_and_dotted_numbers():
    assert tokenize("NPR 7120.5 and KDP-C, see Section 3.1.") == [
        "npr", "7120.5", "and", "kdp", "c", "see", "section", "3.1",
    ]


def test_abbreviation_is_found_by_exact_word():
    index = KeywordIndex([chunk(0, "decision making process"), chunk(1, "the KDP review")])
    assert ids(index.search("What is a KDP?")) == ["book.pdf#1"]


def test_rare_word_counts_more_than_common_word():
    index = KeywordIndex(
        [chunk(0, "launch fuel"), chunk(1, "launch risk"), chunk(2, "launch fuel"), chunk(3, "launch fuel")]
    )
    # "launch" is in every chunk, "risk" in one, so the chunk with "risk" wins
    assert ids(index.search("launch risk"))[0] == "book.pdf#1"


def test_shorter_chunk_wins_when_word_counts_are_equal():
    index = KeywordIndex([chunk(0, "risk and many other unrelated words here"), chunk(1, "risk"), chunk(2, "fuel")])
    assert ids(index.search("risk")) == ["book.pdf#1", "book.pdf#0"]


def test_repeating_a_word_helps_with_diminishing_returns():
    once = KeywordIndex([chunk(0, "risk x x x"), chunk(1, "fuel y y y")]).search("risk")[0][1]
    twice = KeywordIndex([chunk(0, "risk risk x x"), chunk(1, "fuel y y y")]).search("risk")[0][1]
    assert once < twice < 2 * once


def test_chunks_without_shared_words_are_not_returned():
    index = KeywordIndex([chunk(0, "launch fuel"), chunk(1, "risk")])
    assert index.search("budget") == []


def test_k_limits_results_and_must_be_positive():
    index = KeywordIndex([chunk(i, "risk") for i in range(5)])
    assert len(index.search("risk", k=2)) == 2
    with pytest.raises(ValueError):
        index.search("risk", k=0)


def test_empty_index_finds_nothing():
    assert KeywordIndex([]).search("risk") == []
