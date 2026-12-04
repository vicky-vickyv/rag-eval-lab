"""Cut document blocks into searchable chunks.

Two strategies, so they can be compared:

- fixed_size_chunks: every chunk has the same number of words
- structure_chunks:  whole paragraphs, never mixing two sections
"""

import re
from itertools import groupby

from rag_lab.models import Block, Chunk

# A section number with at least one dot ("3.1", "4.1.1.2.4"), then a capital
SECTION_NUMBER = re.compile(r"^\d+(?:\.\d+)+\s+[A-Z]")
HEADING_MAX_WORDS = 15  # longer blocks are a heading joined to its paragraph

Word = tuple[str, Block]  # each word keeps its block, so chunks know their pages


def check_settings(size: int, overlap: int) -> None:
    if size <= 0:
        raise ValueError("size must be greater than 0")
    if not 0 <= overlap < size:
        # overlap == size would give a step of 0, so the loop would never move
        raise ValueError("overlap must be at least 0 and smaller than size")


def windows(words: list[Word], size: int, overlap: int) -> list[list[Word]]:
    """Slide a window of `size` words forward by `size - overlap` each time."""
    pieces = []
    for start in range(0, len(words), size - overlap):
        pieces.append(words[start : start + size])
        if start + size >= len(words):
            break  # this piece reached the end; another would only repeat it
    return pieces


def make_chunk(index: int, source: str, piece: list[Word], section: str = "", title: str = "") -> Chunk:
    first, last = piece[0][1], piece[-1][1]
    body = " ".join(word for word, _ in piece)
    return Chunk(
        chunk_id=f"{source}#{index}",
        text=f"{title}\n{body}" if title else body,
        source_file=source,
        first_pdf_page=first.pdf_page,
        last_pdf_page=last.pdf_page,
        first_printed_page=first.printed_page,
        last_printed_page=last.printed_page,
        section=section,
    )


def words_of(blocks: list[Block]) -> list[Word]:
    return [(word, block) for block in blocks for word in block.text.split()]


# --- Strategy 1: fixed size ------------------------------------------------


def fixed_size_chunks(blocks: list[Block], size: int = 300, overlap: int = 50) -> list[Chunk]:
    """Cut each file's text into chunks of `size` words, ignoring structure."""
    check_settings(size, overlap)
    chunks: list[Chunk] = []
    # Never mix two files in one chunk
    for source, file_blocks in groupby(blocks, key=lambda b: b.source_file):
        for piece in windows(words_of(list(file_blocks)), size, overlap):
            chunks.append(make_chunk(len(chunks), source, piece))
    return chunks


# --- Strategy 2: structure-aware -------------------------------------------


def is_heading(text: str) -> bool:
    """A numbered section heading such as '3.2 Program Implementation'."""
    return bool(SECTION_NUMBER.match(text))


def section_title(text: str) -> str:
    """The heading text, or only its number if a paragraph was joined to it."""
    words = text.split()
    return text if len(words) <= HEADING_MAX_WORDS else words[0]


def structure_chunks(blocks: list[Block], size: int = 300, overlap: int = 50) -> list[Chunk]:
    """Pack whole blocks into chunks of at most `size` words.

    1. Add the next block while the chunk stays within `size` words.
    2. A heading always starts a new chunk, so sections never mix.
    3. A block longer than `size` on its own is cut with overlapping windows.

    Chunks that do not start with their heading get the section title first,
    so every chunk says which section it belongs to.
    """
    check_settings(size, overlap)
    chunks: list[Chunk] = []

    for source, file_blocks in groupby(blocks, key=lambda b: b.source_file):
        section = ""
        current: list[Block] = []
        count = 0

        def add(piece: list[Word], starts_with_heading: bool) -> None:
            title = "" if starts_with_heading else section
            chunks.append(make_chunk(len(chunks), source, piece, section, title))

        def flush() -> None:
            nonlocal current, count
            if current:
                add(words_of(current), is_heading(current[0].text))
            current, count = [], 0

        for block in file_blocks:
            n = len(block.text.split())
            if is_heading(block.text):  # rule 2
                flush()
                section = section_title(block.text)
            if n > size:  # rule 3
                # Keep a heading with its long paragraph, not alone in a tiny chunk
                lead = current if len(current) == 1 and is_heading(current[0].text) else []
                if not lead:
                    flush()
                long_blocks = lead + [block]
                for i, piece in enumerate(windows(words_of(long_blocks), size, overlap)):
                    add(piece, starts_with_heading=i == 0 and is_heading(long_blocks[0].text))
                current, count = [], 0
                continue
            if count + n > size:  # rule 1
                flush()
            current.append(block)
            count += n
        flush()
    return chunks
