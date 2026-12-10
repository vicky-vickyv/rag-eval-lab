import json

from rag_lab.evaluate import Case
from rag_lab.evaluate_answers import main, run_cases, summarize
from rag_lab.generation.prompt import NOT_FOUND
from rag_lab.models import Chunk
from rag_lab.retrieval.vector_index import VectorIndex
from tests.fakes import FakeGenerator, KeywordEmbedder

CHUNKS = [
    Chunk("book.pdf#0", "verification requirements", "book.pdf", 10, 10, "10", "10"),
    Chunk("book.pdf#1", "launch fuel", "book.pdf", 20, 20, "20", "20"),
]
HAS_ANSWER = Case("q1", "verification", (10,), "definition")
NO_ANSWER = Case("n1", "zebra", (), "no_answer")


class LengthReranker:
    name = "fake-reranker"

    def score(self, question, texts):
        return [float(len(t)) for t in texts]


class Searcher:
    """Always returns the chunk on page 10 first."""

    def ask(self, question, embedder, k=5):
        return [(CHUNKS[0], 3.0), (CHUNKS[1], 1.0)][:k]


def rows_for(reply, cases=(HAS_ANSWER, NO_ANSWER), **kwargs):
    return run_cases(list(cases), Searcher(), KeywordEmbedder(), FakeGenerator(reply), **kwargs)


def test_a_row_records_scores_pages_and_whether_the_right_page_was_found():
    row = rows_for("It is checked [1].", cases=[HAS_ANSWER])[0]
    assert row.top_score == 3.0
    assert row.source_pages == [10, 20]
    assert row.right_page_in_sources
    assert not row.refused and row.bad_citations == []


def test_summary_counts_wrong_refusals_and_wrong_answers():
    rows = rows_for(NOT_FOUND)
    text = summarize(rows)
    assert "wrongly refused: 1 (q1)" in text
    assert "correctly refused: 1" in text

    text = summarize(rows_for("An answer [1]."))
    assert "wrongly refused: 0" in text
    assert "answered anyway: 1 (n1)" in text


def test_summary_reports_bad_and_missing_citations():
    assert "matches no source: 1" in summarize(rows_for("claim [7].", cases=[HAS_ANSWER]))
    assert "no citation at all: 1" in summarize(rows_for("claim without citation", cases=[HAS_ANSWER]))


def test_a_failed_call_is_recorded_and_the_others_still_run():
    class FailsOnce:
        name = "flaky"

        def __init__(self):
            self.calls = 0

        def complete(self, system, user):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("rate limit")
            return "fine [1]"

    rows = run_cases([HAS_ANSWER, HAS_ANSWER], Searcher(), KeywordEmbedder(), FailsOnce())
    assert [r.reason for r in rows] == ["error", ""]
    assert "rate limit" in rows[0].error
    assert "Errors (not counted above): q1" in summarize(rows)


def test_command_saves_one_line_per_question(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # no .env here
    VectorIndex.build(CHUNKS, KeywordEmbedder()).save(tmp_path / "small")
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        json.dumps({"id": "q1", "question": "verification", "pdf_pages": [10], "kind": "definition"}) + "\n"
        + json.dumps({"id": "n1", "question": "zebra", "pdf_pages": [], "kind": "no_answer"}) + "\n",
        "utf-8",
    )
    out = tmp_path / "results.jsonl"

    main([str(questions), str(tmp_path / "small"), str(out)],
         embedder=KeywordEmbedder(), reranker=LengthReranker(), generator=FakeGenerator("ok [1]"))

    saved = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    assert [r["id"] for r in saved] == ["q1", "n1"]
    assert "Model: fake-llm" in capsys.readouterr().out
