"""Remove text that only adds noise to search."""

import re
from collections import Counter

from rag_lab.models import Block

# Dots between a title and its page number: "3.1 Program Formulation . . . . 20"
LEADER = re.compile(r"(?:\.\s*){4,}")
CONTENTS_PAGE_SHARE = 0.5  # a page this much made of contents lines is a contents page


def is_contents_line(text: str) -> bool:
    return bool(LEADER.search(text))


def remove_contents(blocks: list[Block]) -> list[Block]:
    """Drop table-of-contents text.

    Contents lines are found by their dot leaders. Some lines on a contents
    page have none ("1.0 Introduction 1"), so a page made mostly of contents
    lines is dropped whole.
    """
    words: Counter[tuple[str, int]] = Counter()
    contents_words: Counter[tuple[str, int]] = Counter()
    for b in blocks:
        page = (b.source_file, b.pdf_page)
        n = len(b.text.split())
        words[page] += n
        if is_contents_line(b.text):
            contents_words[page] += n

    contents_pages = {p for p in contents_words if contents_words[p] >= words[p] * CONTENTS_PAGE_SHARE}
    return [
        b
        for b in blocks
        if (b.source_file, b.pdf_page) not in contents_pages and not is_contents_line(b.text)
    ]
