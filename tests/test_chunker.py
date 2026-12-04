import pytest

from rag_lab.chunker import fixed_size_chunks
from rag_lab.models import Block


def numbered(count, start=0, page=1, source="book.pdf"):
    """A block whose words are w0 w1 w2 ..., so positions are easy to check."""
    text = " ".join(f"w{i}" for i in range(start, start + count))
    return Block(text, page, str(page), source)


def first_word(chunk):
    return chunk.text.split()[0]


# --- Settings ---


@pytest.mark.parametrize("overlap", [300, 350, -1])
def test_bad_overlap_is_rejected(overlap):
    with pytest.raises(ValueError):
        fixed_size_chunks([numbered(10)], size=300, overlap=overlap)


def test_zero_size_is_rejected():
    with pytest.raises(ValueError):
        fixed_size_chunks([numbered(10)], size=0, overlap=0)


# --- Positions ---


def test_1000_words_start_every_250_words():
    chunks = fixed_size_chunks([numbered(1000)], size=300, overlap=50)
    assert [first_word(c) for c in chunks] == ["w0", "w250", "w500", "w750"]
    assert [len(c.text.split()) for c in chunks] == [300, 300, 300, 250]


def test_neighbours_share_the_overlap():
    first, second = fixed_size_chunks([numbered(550)], size=300, overlap=50)
    assert first.text.split()[-50:] == second.text.split()[:50]


def test_no_extra_chunk_after_the_end_is_reached():
    # 550 words: chunk 2 (w250-w549) already ends at the last word
    assert len(fixed_size_chunks([numbered(550)], size=300, overlap=50)) == 2


def test_short_text_is_one_chunk():
    chunks = fixed_size_chunks([numbered(40)], size=300, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].text == numbered(40).text


def test_no_blocks_give_no_chunks():
    assert fixed_size_chunks([]) == []


# --- Pages and files ---


def test_chunk_records_every_page_it_covers():
    blocks = [numbered(200, page=20), numbered(200, start=200, page=21)]
    chunk = fixed_size_chunks(blocks, size=300, overlap=50)[0]
    assert (chunk.first_pdf_page, chunk.last_pdf_page) == (20, 21)
    assert (chunk.first_printed_page, chunk.last_printed_page) == ("20", "21")


def test_files_are_never_mixed():
    blocks = [numbered(100, source="a.pdf"), numbered(100, source="b.pdf")]
    chunks = fixed_size_chunks(blocks, size=300, overlap=50)
    assert [c.source_file for c in chunks] == ["a.pdf", "b.pdf"]
    assert [c.chunk_id for c in chunks] == ["a.pdf#0", "b.pdf#1"]
