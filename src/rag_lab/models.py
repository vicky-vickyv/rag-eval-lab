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


@dataclass(frozen=True)
class Chunk:
    """A searchable piece of text, with the pages it came from."""

    chunk_id: str  # unique across files, e.g. "nasa_se_handbook.pdf#12"
    text: str
    source_file: str
    first_pdf_page: int
    last_pdf_page: int
    first_printed_page: str
    last_printed_page: str
    section: str = ""  # heading of the section the chunk belongs to, if known
