"""Turn a PDF into text blocks in reading order.

A PDF stores words at positions, not paragraphs. Each function below recovers
one piece of structure from those positions:

    words -> rows -> drop headers -> order columns -> blocks -> join split words
"""

import re
from collections import Counter
from pathlib import Path
from statistics import median

import pdfplumber

from rag_lab.models import Block, Line

ROW_TOLERANCE = 3  # words this close vertically (points) share a row
MARGIN = 0.06  # top and bottom share of the page searched for headers
HEADER_WINDOW = 5  # pages checked on each side for a repeated header
HEADER_REPEATS = 3  # pages in that window that must share the line
MIN_GUTTER = 8  # a column gap is wider than a normal space (points)
MIN_SPLIT_ROWS = 5  # rows that must share a gap before we call it columns

WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
PAGE_NUMBER = re.compile(r"\b(?:\d+|[ivxlc]+)\b")

Row = list[dict]  # words on one row, as returned by pdfplumber


def group_rows(words: list[dict]) -> list[Row]:
    """Group words that sit at about the same height, left to right."""
    rows: list[Row] = []
    for word in sorted(words, key=lambda w: w["top"]):
        if rows and word["top"] - rows[-1][0]["top"] <= ROW_TOLERANCE:
            rows[-1].append(word)
        else:
            rows.append([word])
    return [sorted(row, key=lambda w: w["x0"]) for row in rows]


def to_line(words: Row) -> Line:
    return Line(
        text=" ".join(w["text"] for w in words),
        x0=words[0]["x0"],
        x1=max(w["x1"] for w in words),
        top=min(w["top"] for w in words),
        bottom=max(w["bottom"] for w in words),
        size=median(w["size"] for w in words),
    )


# --- Headers and footers ---------------------------------------------------


def in_margin(row: Row, height: float) -> bool:
    top, bottom = row[0]["top"], row[0]["bottom"]
    return bottom < height * MARGIN or top > height * (1 - MARGIN)


def header_key(row: Row) -> str:
    """Header text with page numbers masked, so pages 20 and 21 match."""
    return PAGE_NUMBER.sub("#", " ".join(w["text"] for w in row))


def remove_headers(pages: list[list[Row]], heights: list[float]) -> list[list[Row]]:
    """Drop margin rows whose text repeats on nearby pages."""
    keys = [
        {header_key(r) for r in rows if in_margin(r, height)}
        for rows, height in zip(pages, heights)
    ]
    cleaned = []
    for i, (rows, height) in enumerate(zip(pages, heights)):
        nearby = keys[max(0, i - HEADER_WINDOW) : i + HEADER_WINDOW + 1]
        needed = min(HEADER_REPEATS, len(pages))
        cleaned.append(
            [
                row
                for row in rows
                if not in_margin(row, height)
                or sum(header_key(row) in k for k in nearby) < needed
            ]
        )
    return cleaned


# --- Columns ---------------------------------------------------------------


def find_gutter(rows: list[Row], width: float) -> float | None:
    """Return the x position of the gap between two columns, if there is one.

    Each row votes for every x inside a wide gap near the middle of the page.
    """
    votes: Counter[int] = Counter()
    for row in rows:
        for left, right in zip(row, row[1:]):
            if right["x0"] - left["x1"] >= MIN_GUTTER:
                start = max(left["x1"], width * 0.4)
                end = min(right["x0"], width * 0.6)
                votes.update(range(int(start) + 1, int(end) + 1))
    if not votes:
        return None
    most = max(votes.values())
    if most < MIN_SPLIT_ROWS:
        return None
    best = sorted(x for x, count in votes.items() if count >= most * 0.9)
    # Separate gaps can tie, so use the middle of the longest unbroken one
    runs = [[best[0]]]
    for x in best[1:]:
        if x == runs[-1][-1] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    longest = max(runs, key=len)
    return (longest[0] + longest[-1]) / 2


def split_row(row: Row, gutter: float) -> tuple[Row, Row] | None:
    """Split a row at the gutter. None means the row runs across it."""
    if any(w["x0"] < gutter < w["x1"] for w in row):
        return None
    left = [w for w in row if w["x1"] <= gutter]
    right = [w for w in row if w["x0"] >= gutter]
    if left and right and right[0]["x0"] - left[-1]["x1"] < MIN_GUTTER:
        return None
    return left, right


def reading_order(rows: list[Row], width: float) -> list[list[Line]]:
    """Return groups of lines in the order a person would read them.

    A page can mix layouts, so columns are decided row by row. A full-width row
    ends the columns above it.
    """
    gutter = find_gutter(rows, width)
    if gutter is None:
        return [[to_line(r) for r in rows]] if rows else []

    groups: list[list[Line]] = []
    left: list[Line] = []
    right: list[Line] = []
    full: list[Line] = []

    def flush_columns():
        groups.extend(g for g in (left[:], right[:]) if g)
        left.clear()
        right.clear()

    def flush_full():
        if full:
            groups.append(full[:])
            full.clear()

    for row in rows:
        parts = split_row(row, gutter)
        if parts is None:
            flush_columns()
            full.append(to_line(row))
        elif full and not parts[1]:
            full.append(to_line(row))  # short last line of full-width text
        else:
            flush_full()
            if parts[0]:
                left.append(to_line(parts[0]))
            if parts[1]:
                right.append(to_line(parts[1]))
    flush_columns()
    flush_full()
    return groups


# --- Split words -----------------------------------------------------------


def count_words(lines: list[str]) -> Counter[str]:
    """Count words, skipping those split by a line-end hyphen."""
    vocab: Counter[str] = Counter()
    previous_split = False
    for line in lines:
        tokens = line.split()
        split = line.endswith("-")
        start = 1 if previous_split else 0
        end = len(tokens) - 1 if split else len(tokens)
        for token in tokens[start:end]:
            vocab.update(w.lower() for w in WORD.findall(token))
        previous_split = split
    return vocab


def join_split_word(first: str, second: str, vocab: Counter[str]) -> str:
    """Join 'ef-' + 'fective', using the document itself as the dictionary."""
    stem = first[:-1]
    match = WORD.match(second)
    if not match or second[0].isupper():
        return first + second
    head = match.group().lower()
    # Letters just before the split, so "product/compo" looks up "compo"
    before = re.split(r"[^A-Za-z-]", stem)[-1].lower()
    # Try the whole word first, then only its last part: cost-ef + fective
    for part in (before, before.rsplit("-", 1)[-1]):
        joined, hyphenated = vocab[part + head], vocab[f"{part}-{head}"]
        if joined or hyphenated:
            return stem + second if joined >= hyphenated else first + second
    return first + second  # unknown: keep the hyphen rather than invent a word


def join_lines(lines: list[str], vocab: Counter[str]) -> str:
    text = ""
    for line in lines:
        if not text:
            text = line
        elif re.search(r"\w-$", text):
            before, _, first = text.rpartition(" ")
            second, _, rest = line.partition(" ")
            word = join_split_word(first, second, vocab)
            text = " ".join(p for p in (before, word, rest) if p)
        else:
            text = f"{text} {line}"
    return text


# --- Blocks ----------------------------------------------------------------


def split_blocks(lines: list[Line]) -> list[list[Line]]:
    """Start a new block at a bigger vertical gap or a font size change."""
    if not lines:
        return []
    pitch = [b.top - a.top for a, b in zip(lines, lines[1:])]
    normal = median(pitch) if pitch else 0
    blocks = [[lines[0]]]
    for line, gap in zip(lines[1:], pitch):
        if gap > normal * 1.3 or abs(line.size - blocks[-1][-1].size) > 1:
            blocks.append([line])
        else:
            blocks[-1].append(line)
    return blocks


def load_pdf(path: str | Path) -> list[Block]:
    path = Path(path)
    pages: list[list[Row]] = []
    labels: list[str] = []
    widths: list[float] = []
    heights: list[float] = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            widths.append(float(page.width))
            heights.append(float(page.height))
            pages.append(group_rows(page.extract_words(extra_attrs=["size"])))
            labels.append(page.page_obj.label or str(number))
            page.close()  # free memory, large PDFs add up

    cleaned = remove_headers(pages, heights)
    ordered = [reading_order(rows, width) for rows, width in zip(cleaned, widths)]
    vocab = count_words([ln.text for page in ordered for g in page for ln in g])

    blocks = []
    for number, (label, groups) in enumerate(zip(labels, ordered), start=1):
        for group in groups:
            for lines in split_blocks(group):
                text = join_lines([ln.text for ln in lines], vocab)
                blocks.append(Block(text, number, label, path.name))
    return blocks
