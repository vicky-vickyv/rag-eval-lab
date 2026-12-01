from dataclasses import dataclass


@dataclass(frozen=True)
class Line:
    """One line of text in one column, with its position on the page."""

    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float


@dataclass(frozen=True)
class Block:
    """A piece of document text and where it came from."""

    text: str
    pdf_page: int  # 1-based position in the file, used to open the page
    printed_page: str  # label printed on the page ("vi", "20"), used to cite it
    source_file: str
    kind: str = "text"  # headings, lists and tables are separated in later steps
