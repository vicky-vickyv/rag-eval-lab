import json

import pytest

from rag_lab.evaluate import Case, evaluate, first_hit_rank, is_relevant, load_cases, main
from rag_lab.models import Chunk
from rag_lab.retrieval.vector_index import VectorIndex
from tests.fakes import KeywordEmbedder


def chunk(n, text, first, last=None):
    last = last or first
    return Chunk(f"book.pdf#{n}", text, "book.pdf", first, last, str(first), str(last))


CHUNKS = [
    chunk(0, "verification requirements", 10),
    chunk(1, "launch fuel", 20, 21),
    chunk(2, "risk launch", 30),
]


def case(pages, question="q", kind="process", id="c"):
    return Case(id, question, tuple(pages), kind)


# --- Relevance ---


def test_chunk_is_relevant_when_it_covers_an_answer_page():
    assert is_relevant(CHUNKS[1], case([21]))  # chunk spans pages 20-21
    assert not is_relevant(CHUNKS[1], case([22]))


def test_rank_of_first_relevant_chunk():
    results = [(CHUNKS[2], 0.9), (CHUNKS[0], 0.8), (CHUNKS[1], 0.1)]
    assert first_hit_rank(results, case([10])) == 2
    assert first_hit_rank(results, case([99])) is None


# --- Metrics ---


def run(cases, k=2):
    return evaluate(VectorIndex.build(CHUNKS, KeywordEmbedder()), KeywordEmbedder(), cases, k)


def test_recall_and_mrr():
    cases = [
        case([10], "verification requirements", id="a"),  # rank 1
        case([20], "risk launch", id="b"),  # page-20 chunk "launch fuel" ranks 2nd
        case([99], "risk", id="c"),  # answer page never returned
    ]
    report = run(cases)
    assert report.recall == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx((1 + 1 / 2 + 0) / 3)
    assert report.misses == ["c"]


def test_recall_is_reported_per_kind():
    cases = [
        case([10], "verification", kind="definition", id="a"),
        case([99], "risk", kind="process", id="b"),
    ]
    assert run(cases).by_kind == {"definition": 1.0, "process": 0.0}


def test_no_answer_questions_do_not_count_toward_recall():
    cases = [case([10], "verification", id="a"), case([], "fuel", kind="no_answer", id="n")]
    report = run(cases)
    assert report.recall == 1.0
    assert "no_answer" not in report.by_kind
    assert report.no_answer_top_score == pytest.approx(1.0 / 2**0.5)  # "fuel" vs "launch fuel"


def test_only_no_answer_questions_are_rejected():
    with pytest.raises(ValueError):
        run([case([], kind="no_answer")])


# --- Files and command line ---


def test_questions_load_from_jsonl(tmp_path):
    path = tmp_path / "q.jsonl"
    rows = [{"id": "q1", "question": "What?", "pdf_pages": [3, 4], "kind": "definition"}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", "utf-8")
    assert load_cases(path) == [Case("q1", "What?", (3, 4), "definition")]


def test_project_question_file_is_valid():
    cases = load_cases("data/eval/questions.jsonl")
    assert len({c.id for c in cases}) == len(cases)  # ids are unique
    assert all(c.question.endswith("?") for c in cases)
    assert all(bool(c.pdf_pages) == (c.kind != "no_answer") for c in cases)


def test_command_prints_a_report_per_index(tmp_path, capsys):
    VectorIndex.build(CHUNKS, KeywordEmbedder()).save(tmp_path / "small")
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"id": "a", "question": "verification", "pdf_pages": [10], "kind": "definition"}), "utf-8")

    main([str(path), str(tmp_path / "small"), "--k", "1"], embedder=KeywordEmbedder())

    out = capsys.readouterr().out
    assert "small [vector]  (k=1)" in out
    assert "Recall@1: 100%" in out


def test_command_compares_search_modes(tmp_path, capsys):
    VectorIndex.build(CHUNKS, KeywordEmbedder()).save(tmp_path / "small")
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"id": "a", "question": "verification", "pdf_pages": [10], "kind": "definition"}), "utf-8")

    main([str(path), str(tmp_path / "small"), "--modes", "vector", "keyword", "hybrid"], embedder=KeywordEmbedder())

    out = capsys.readouterr().out
    for mode in ("vector", "keyword", "hybrid"):
        assert f"small [{mode}]  (k=5)" in out


def test_keyword_mode_does_not_load_the_embedding_model(tmp_path, monkeypatch, capsys):
    import rag_lab.evaluate as evaluate_module

    def no_model():
        raise AssertionError("the embedding model should not be loaded")

    monkeypatch.setattr(evaluate_module, "FastEmbedder", no_model)
    VectorIndex.build(CHUNKS, KeywordEmbedder()).save(tmp_path / "small")
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"id": "a", "question": "verification", "pdf_pages": [10], "kind": "definition"}), "utf-8")

    main([str(path), str(tmp_path / "small"), "--modes", "keyword"])
    assert "Recall@5: 100%" in capsys.readouterr().out


def test_rerank_mode_uses_the_reranker_given_to_the_command(tmp_path, capsys):
    class LastChunkFirst:
        name = "fake-reranker"

        def score(self, question, texts):
            return [float(i) for i in range(len(texts))]

    VectorIndex.build(CHUNKS, KeywordEmbedder()).save(tmp_path / "small")
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"id": "a", "question": "verification", "pdf_pages": [10], "kind": "definition"}), "utf-8")

    main([str(path), str(tmp_path / "small"), "--modes", "rerank", "--k", "1"],
         embedder=KeywordEmbedder(), reranker=LastChunkFirst())

    assert "small [rerank]  (k=1)" in capsys.readouterr().out
