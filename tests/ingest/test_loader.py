from collections import Counter
from types import SimpleNamespace

import pdfplumber

from rag_lab.ingest.loader import (
    count_words,
    find_gutter,
    group_rows,
    join_lines,
    load_pdf,
    reading_order,
    remove_headers,
    split_blocks,
)
from rag_lab.models import Line

WIDTH, HEIGHT = 576, 756


def words(text, x, top, size=11):
    """Lay out text from x, with 5 points per character and 3 per space."""
    out = []
    for token in text.split():
        end = x + 5 * len(token)
        out.append(
            {"text": token, "x0": x, "x1": end, "top": top, "bottom": top + size, "size": size}
        )
        x = end + 3
    return out


def two_columns(count, top=100):
    out = []
    for i in range(count):
        out += words(f"left{i} column text that fills its whole width", 54, top + i * 15)
        out += words(f"right{i} column text that fills its whole width", 300, top + i * 15)
    return out


def test_tied_gaps_use_the_longest_one():
    page = []
    for i in range(6):
        for text, x in (("left", 54), ("middle", 240), ("right", 300)):
            page += words(text, x, 100 + i * 15)
    gutter = find_gutter(group_rows(page), WIDTH)
    assert 270 < gutter < 300


# --- Headers ---


def header_pages(body):
    pages = []
    for number in range(20, 26):
        page = words("3.0 Life Cycle", 74, 19) + words(f"HANDBOOK {number}", 54, 732)
        pages.append(group_rows(page + words(body, 54, 300)))
    return pages


def text_of(page):
    return [" ".join(w["text"] for w in row) for row in page]


def test_repeated_headers_and_page_numbers_are_removed():
    for page in remove_headers(header_pages("body text"), [HEIGHT] * 6):
        assert text_of(page) == ["body text"]


def test_repeated_body_text_is_kept():
    pages = remove_headers(header_pages("500"), [HEIGHT] * 6)
    assert all(text_of(page) == ["500"] for page in pages)


def test_unique_text_in_margin_is_kept():
    pages = header_pages("body")
    pages[0] += group_rows(words("Important note", 54, 30))
    assert "Important note" in text_of(remove_headers(pages, [HEIGHT] * 6)[0])


# --- Columns ---


def test_left_column_is_read_before_right():
    groups = reading_order(group_rows(two_columns(6)), WIDTH)
    assert len(groups) == 2
    assert groups[0][0].text.startswith("left0")
    assert groups[0][-1].text.startswith("left5")
    assert groups[1][0].text.startswith("right0")


def test_full_width_text_has_no_gutter():
    page = []
    for i in range(10):
        page += words("plain words that run across the whole page " * 2, 54, 100 + i * 15)
    assert find_gutter(group_rows(page), WIDTH) is None


def test_full_width_box_below_columns_stays_separate():
    box = "a full width sentence that clearly runs across both of the columns here"
    page = two_columns(6) + words(box, 68, 250) + words("short end", 68, 265)
    groups = reading_order(group_rows(page), WIDTH)
    assert [g[0].text.split()[0] for g in groups] == ["left0", "right0", "a"]
    assert [ln.text for ln in groups[2]] == [box, "short end"]


# --- Split words ---


def test_line_end_hyphen_is_removed_when_joined_word_is_known():
    vocab = Counter({"requirements": 3})
    assert join_lines(["the require-", "ments are set"], vocab) == "the requirements are set"


def test_real_hyphen_is_kept():
    vocab = Counter({"cost-effective": 2})
    assert join_lines(["a cost-", "effective plan"], vocab) == "a cost-effective plan"


def test_only_the_line_end_hyphen_is_removed():
    vocab = Counter({"cost-effective": 2})
    assert join_lines(["a cost-ef-", "fective plan"], vocab) == "a cost-effective plan"


def test_last_part_is_used_when_whole_word_is_unknown():
    vocab = Counter({"effective": 2})
    assert join_lines(["a risk-ef-", "fective plan"], vocab) == "a risk-effective plan"


def test_word_after_a_slash_is_looked_up_on_its_own():
    vocab = Counter({"component": 2})
    assert join_lines(["a product/compo-", "nent list"], vocab) == "a product/component list"


def test_unknown_word_keeps_its_hyphen():
    assert join_lines(["xy-", "zq end"], Counter()) == "xy-zq end"


def test_split_word_pieces_are_not_counted():
    assert count_words(["the require-", "ments stay"]) == Counter({"the": 1, "stay": 1})


# --- Blocks ---


def line(text, top, size=11):
    return Line(text, 54, 270, top, top + size, size)


def test_larger_gap_starts_a_new_block():
    lines = [line("a", 100), line("b", 115), line("c", 130), line("d", 170), line("e", 185)]
    assert [[ln.text for ln in b] for b in split_blocks(lines)] == [["a", "b", "c"], ["d", "e"]]


def test_heading_size_starts_a_new_block():
    lines = [line("Heading", 100, size=16), line("body", 115)]
    assert len(split_blocks(lines)) == 2


# --- Whole document ---


class FakePage:
    def __init__(self, page_words, width, height, label):
        self.words, self.width, self.height = page_words, width, height
        self.page_obj = SimpleNamespace(label=label)

    def extract_words(self, **_):
        return self.words

    def close(self):
        pass


class FakePdf:
    def __init__(self, pages):
        self.pages = pages

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def test_each_page_uses_its_own_size(monkeypatch):
    body = two_columns(6) + words("same note", 54, 500) + words("HANDBOOK", 54, 732)
    pages = [FakePage(body, WIDTH, HEIGHT, str(n)) for n in range(6)]
    pages.append(FakePage(words("small page", 54, 200), 300, 400, "6"))
    monkeypatch.setattr(pdfplumber, "open", lambda _: FakePdf(pages))

    first = [b.text for b in load_pdf("book.pdf") if b.pdf_page == 1]
    assert len(first) == 3
    assert first[0].startswith("left0") and "right0" not in first[0]
    assert first[1] == "same note"
    assert first[2].startswith("right0")
