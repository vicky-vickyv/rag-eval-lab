from rag_lab.ask import main
from rag_lab.models import Chunk
from rag_lab.retrieval.vector_index import VectorIndex
from tests.fakes import FakeGenerator, KeywordEmbedder

CHUNKS = [
    Chunk("book.pdf#0", "verification requirements", "book.pdf", 10, 10, "10", "10", "5.3 Verification"),
    Chunk("book.pdf#1", "launch fuel", "book.pdf", 20, 20, "20", "20"),
]


class LengthReranker:
    name = "fake-reranker"

    def score(self, question, texts):
        return [float(len(t)) for t in texts]


def test_command_prints_the_answer_and_its_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # no .env here
    VectorIndex.build(CHUNKS, KeywordEmbedder()).save(tmp_path / "small")

    answer = main(
        ["verification", str(tmp_path / "small")],
        embedder=KeywordEmbedder(), reranker=LengthReranker(), generator=FakeGenerator("It checks [1]."),
    )

    out = capsys.readouterr().out
    assert "It checks [1]." in out
    assert "[1] page 10, section 5.3 Verification" in out
    assert not answer.refused


def test_command_refuses_below_min_score(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    VectorIndex.build(CHUNKS, KeywordEmbedder()).save(tmp_path / "small")
    generator = FakeGenerator("unused")

    main(["verification", str(tmp_path / "small"), "--min-score", "1000"],
         embedder=KeywordEmbedder(), reranker=LengthReranker(), generator=generator)

    assert "(refused: low score)" in capsys.readouterr().out
    assert generator.calls == []
