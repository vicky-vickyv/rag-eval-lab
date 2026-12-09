from rag_lab.generation.answer import answer_question, cited_numbers
from rag_lab.generation.prompt import NOT_FOUND, build_prompt
from rag_lab.models import Chunk
from tests.fakes import FakeGenerator, KeywordEmbedder


def chunk(n, text, section=""):
    return Chunk(f"book.pdf#{n}", text, "book.pdf", n, n + 1, str(n), str(n + 1), section)


A = chunk(10, "verification checks the product", "5.3 Verification")
B = chunk(20, "launch fuel loading")


class FixedSearcher:
    def __init__(self, results):
        self.results = results

    def ask(self, question, embedder, k=5):
        return self.results[:k]


def run(reply, results=((A, 4.0), (B, 1.0)), min_score=None):
    generator = FakeGenerator(reply)
    answer = answer_question(
        "what is verification?", FixedSearcher(list(results)), KeywordEmbedder(), generator,
        min_score=min_score,
    )
    return answer, generator


# --- Prompt ---


def test_prompt_numbers_the_sources_and_shows_pages_and_sections():
    system, user = build_prompt("why?", [A, B])
    assert "[1] (pages 10-11, section 5.3 Verification)" in user
    assert "[2] (pages 20-21)" in user
    assert user.endswith("Question: why?")
    assert NOT_FOUND in system  # the model is told the exact refusal sentence


# --- Citations ---


def test_cited_numbers_reads_single_grouped_and_listed_citations():
    assert cited_numbers("a [1] and b [2][3] and c [1, 4].") == [1, 2, 3, 1, 4]
    assert cited_numbers("no citations here") == []


# --- Answering ---


def test_answer_is_returned_with_its_sources():
    answer, generator = run("Verification checks the product [1].")
    assert not answer.refused
    assert answer.text == "Verification checks the product [1]."
    assert [c for c, _ in answer.sources] == [A, B]
    assert answer.bad_citations == ()
    assert len(generator.calls) == 1


def test_low_score_refuses_without_calling_the_model():
    answer, generator = run("should not be used", min_score=5.0)
    assert answer.refused and answer.reason == "low score"
    assert answer.text == NOT_FOUND
    assert generator.calls == []


def test_score_equal_to_the_threshold_is_answered():
    answer, _ = run("ok [1]", min_score=4.0)
    assert not answer.refused


def test_no_search_results_refuse_without_calling_the_model():
    answer, generator = run("unused", results=())
    assert answer.refused and generator.calls == []


def test_model_saying_not_found_is_a_refusal():
    answer, _ = run(NOT_FOUND)
    assert answer.refused and answer.reason == "not found by model"


def test_citations_to_missing_sources_are_reported():
    answer, _ = run("claim [1] and claim [3].")
    assert answer.bad_citations == (3,)
    assert not answer.refused


def test_citation_zero_is_invalid():
    answer, _ = run("claim [0].")
    assert answer.bad_citations == (0,)
