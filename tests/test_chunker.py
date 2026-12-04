import pytest

from rag_lab.chunker import fixed_size_chunks, is_heading, section_title, structure_chunks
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


# --- Structure-aware: headings ---


def heading(text, page=1, source="book.pdf"):
    return Block(text, page, str(page), source)


@pytest.mark.parametrize(
    "text",
    ["3.1 Program Formulation", "4.1.1.2.4 Establish Concept", "1.0 Introduction"],
)
def test_numbered_sections_are_headings(text):
    assert is_heading(text)


@pytest.mark.parametrize(
    "text",
    [
        "1. Identify program stakeholders",  # numbered list item
        "7120.5 for IT projects",  # number inside a sentence
        "Table 6.1-2 Examples of Facilities",  # table caption
        "3.5 percent of the cost",  # number followed by lowercase
    ],
)
def test_other_text_is_not_a_heading(text):
    assert not is_heading(text)


def test_heading_joined_to_a_paragraph_keeps_only_its_number():
    text = "4.1.1.2.4 Establish Concept " + numbered(30).text
    assert section_title(text) == "4.1.1.2.4"
    assert section_title("3.1 Program Formulation") == "3.1 Program Formulation"


# --- Structure-aware: packing ---


def body(chunk):
    """Chunk text without the section title line added in front of it."""
    return chunk.text.split("\n")[-1]


def test_lesson_example_packs_whole_blocks_and_splits_at_headings():
    blocks = [
        heading("4.1 Stakeholder Expectations"),
        numbered(200),
        numbered(80, start=200),
        numbered(50, start=280),
        heading("4.2 Technical Requirements Definition"),
        numbered(100, start=330),
    ]
    chunks = structure_chunks(blocks, size=300, overlap=50)
    assert [len(body(c).split()) for c in chunks] == [283, 50, 104]
    assert [c.section for c in chunks] == ["4.1 Stakeholder Expectations"] * 2 + [
        "4.2 Technical Requirements Definition"
    ]


def test_title_is_added_only_when_the_chunk_lacks_its_heading():
    blocks = [heading("4.1 Stakeholder Expectations"), numbered(290), numbered(50, start=290)]
    first, second = structure_chunks(blocks, size=300, overlap=50)
    assert first.text.startswith("4.1 Stakeholder Expectations w0")  # heading is already there
    assert second.text.startswith("4.1 Stakeholder Expectations\nw290")


def test_long_block_is_cut_and_keeps_its_heading():
    blocks = [heading("3.1 Program Formulation"), numbered(700)]
    chunks = structure_chunks(blocks, size=300, overlap=50)
    # 3 heading words + 700 = 703 words, starting at 0, 250 and 500
    assert [len(body(c).split()) for c in chunks] == [300, 300, 203]
    assert chunks[0].text.startswith("3.1 Program Formulation w0")
    assert all(c.text.startswith("3.1 Program Formulation\n") for c in chunks[1:])


def test_long_block_after_a_paragraph_starts_its_own_chunk():
    chunks = structure_chunks([numbered(100), numbered(400, start=100)], size=300, overlap=50)
    assert [first_word(c) for c in chunks] == ["w0", "w100", "w350"]


def test_text_before_any_heading_has_no_title():
    chunk = structure_chunks([numbered(20)])[0]
    assert (chunk.section, chunk.text) == ("", numbered(20).text)


def test_structure_chunks_never_mix_files():
    blocks = [numbered(10, source="a.pdf"), numbered(10, source="b.pdf")]
    chunks = structure_chunks(blocks)
    assert [c.source_file for c in chunks] == ["a.pdf", "b.pdf"]


def test_structure_chunks_reject_bad_overlap():
    with pytest.raises(ValueError):
        structure_chunks([numbered(10)], size=300, overlap=300)
