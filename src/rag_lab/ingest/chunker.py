"""Cut document blocks into searchable chunks.

Two strategies, so they can be compared:

- fixed_size_chunks: every chunk has the same number of words
- structure_chunks:  whole paragraphs, never mixing two sections
"""

import re
from dataclasses import dataclass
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


def structure_chunks(
    blocks: list[Block], size: int = 300, overlap: int = 50, min_words: int = 50
) -> list[Chunk]:
    """Pack whole blocks into chunks of at most `size` words.

    1. Add the next block while the chunk stays within `size` words.
    2. A heading always starts a new chunk, so sections never mix.
    3. A block longer than `size` on its own is cut with overlapping windows.

    Chunks that do not start with their heading get the section title first,
    so every chunk says which section it belongs to. Chunks shorter than
    `min_words` are joined to a neighbour (see merge_small); 0 turns this off.
    """
    check_settings(size, overlap)
    if min_words < 0:
        raise ValueError("min_words must be at least 0")
    chunks: list[Chunk] = []

    for source, file_blocks in groupby(blocks, key=lambda b: b.source_file):
        pieces: list[Piece] = []
        section = ""
        current: list[Block] = []
        count = 0

        def flush() -> None:
            nonlocal current, count
            if current:
                pieces.append(Piece(words_of(current), section, is_heading(current[0].text)))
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
                for i, words in enumerate(windows(words_of(long_blocks), size, overlap)):
                    starts = i == 0 and is_heading(long_blocks[0].text)
                    pieces.append(Piece(words, section, starts, cut=True))
                current, count = [], 0
                continue
            if count + n > size:  # rule 1
                flush()
            current.append(block)
            count += n
        flush()

        for p in merge_small(pieces, min_words):
            title = "" if p.starts_with_heading else p.section
            chunks.append(make_chunk(len(chunks), source, p.words, p.section, title))
    return chunks


@dataclass(frozen=True)
class Piece:
    """A chunk before it gets its id and title."""

    words: list[Word]
    section: str
    starts_with_heading: bool
    cut: bool = False  # part of a long block, already overlapping its neighbours


def merge_small(pieces: list[Piece], min_words: int) -> list[Piece]:
    """Join pieces shorter than `min_words` to a neighbour.

    - A short piece that starts with a heading (often the heading alone, as in
      "3.0 System Description" before "3.1 ...") is put in front of the next
      piece, so the parent heading becomes context for it.
    - Another short piece is added to the previous piece of the same section.
    - Pieces cut from a long block are never added to the previous piece,
      because they already repeat its last words.
    """
    merged: list[Piece] = []
    carry: Piece | None = None
    for p in pieces:
        if carry:  # the heading waiting in front of this piece
            p = Piece(carry.words + p.words, p.section, True, p.cut)
            carry = None
        if len(p.words) >= min_words:
            merged.append(p)
        elif p.starts_with_heading:
            carry = p
        elif merged and merged[-1].section == p.section and not p.cut:
            last = merged[-1]
            merged[-1] = Piece(last.words + p.words, last.section, last.starts_with_heading, last.cut)
        else:
            merged.append(p)
    if carry:  # a heading at the very end has nothing after it
        merged.append(carry)
    return merged
