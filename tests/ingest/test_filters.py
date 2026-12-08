from rag_lab.ingest.filters import is_contents_line, remove_contents
from rag_lab.models import Block


def block(text, page, source="book.pdf"):
    return Block(text, page, str(page), source)


def test_dot_leaders_mark_a_contents_line():
    assert is_contents_line("3.1 Program Formulation  .  .  .  .  .  .20")
    assert is_contents_line("1.1 Purpose....1")


def test_normal_sentences_are_not_contents_lines():
    assert not is_contents_line("NPR 7120.5 applies. See section 3.1.")
    assert not is_contents_line("The list goes on... and on.")  # three dots only


def test_contents_page_is_removed_whole():
    page_3 = [
        block("Table of Contents", 3),
        block("1.0 Introduction 1", 3),  # no dots, but on a contents page
        block("1.1 Purpose  .  .  .  .  . 1 1.2 Scope and Depth  .  .  .  . 1", 3),
    ]
    body = [block("1.1 Purpose This handbook is intended to provide guidance.", 11)]
    assert remove_contents(page_3 + body) == body


def test_contents_line_on_a_normal_page_is_removed_alone():
    keep = block("The phases are described below in order of the life cycle stages.", 20)
    line = block("Phase A  .  .  .  . 23", 20)
    assert remove_contents([keep, line]) == [keep]


def test_pages_are_counted_per_file():
    contents = block("Chapter  .  .  .  .  . 1", 3, source="a.pdf")
    other_file = block("Same page number in another file, with normal text.", 3, source="b.pdf")
    assert remove_contents([contents, other_file]) == [other_file]
