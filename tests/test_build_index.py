import pytest

from rag_lab import build_index
from rag_lab.models import Block
from rag_lab.vector_index import VectorIndex
from tests.test_vector_index import KeywordEmbedder

BLOCKS = [
    Block("Table of Contents", 3, "iii", "book.pdf"),
    Block("3.1 Risk  .  .  .  .  .  . 20", 3, "iii", "book.pdf"),
    Block("3.1 Risk Management", 20, "10", "book.pdf"),
    Block("risk of a late launch is tracked", 20, "10", "book.pdf"),
]


@pytest.fixture(autouse=True)
def fake_pdf(monkeypatch):
    monkeypatch.setattr(build_index, "load_pdf", lambda path: BLOCKS)


def build(tmp_path, *options, merge=False):
    if not merge:
        options = ("--min-words", "0", *options)  # keep the tiny test chunks apart
    out = tmp_path / "index"
    build_index.main(["book.pdf", str(out), *options], embedder=KeywordEmbedder())
    return VectorIndex.load(out)


def test_index_is_saved_without_contents_pages(tmp_path):
    index = build(tmp_path)
    assert {c.first_pdf_page for c in index.chunks} == {20}
    assert index.model == "fake-keywords"


def test_contents_can_be_kept(tmp_path):
    index = build(tmp_path, "--keep-contents")
    assert {c.first_pdf_page for c in index.chunks} == {3, 20}


def test_strategy_is_chosen_by_option(tmp_path):
    fixed = build(tmp_path, "--strategy", "fixed", "--size", "3", "--overlap", "1")
    assert all(len(c.text.split()) <= 3 for c in fixed.chunks)
    assert all(c.section == "" for c in fixed.chunks)


def test_unknown_strategy_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        build(tmp_path, "--strategy", "random")


def test_small_chunks_are_merged_by_default(tmp_path):
    index = build(tmp_path, merge=True)
    assert len(index.chunks) == 1  # heading + 6-word paragraph is one chunk
    assert index.chunks[0].text == "3.1 Risk Management risk of a late launch is tracked"
