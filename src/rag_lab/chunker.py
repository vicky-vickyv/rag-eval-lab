"""Cut document blocks into overlapping, searchable chunks."""

from itertools import groupby

from rag_lab.models import Block, Chunk


def fixed_size_chunks(blocks: list[Block], size: int = 300, overlap: int = 50) -> list[Chunk]:
    """Cut each file's text into chunks of `size` words.

    Each chunk repeats the last `overlap` words of the one before it, so an
    idea near a boundary appears whole in at least one chunk.
    """
    if size <= 0:
        raise ValueError("size must be greater than 0")
    if not 0 <= overlap < size:
        # overlap == size would give a step of 0, so the loop would never move
        raise ValueError("overlap must be at least 0 and smaller than size")

    step = size - overlap
    chunks = []
    # Never mix two files in one chunk
    for source, file_blocks in groupby(blocks, key=lambda b: b.source_file):
        # Keep the block with each word, so every chunk knows its pages
        words = [(word, block) for block in file_blocks for word in block.text.split()]
        for start in range(0, len(words), step):
            piece = words[start : start + size]
            first, last = piece[0][1], piece[-1][1]
            chunks.append(
                Chunk(
                    chunk_id=f"{source}#{len(chunks)}",
                    text=" ".join(word for word, _ in piece),
                    source_file=source,
                    first_pdf_page=first.pdf_page,
                    last_pdf_page=last.pdf_page,
                    first_printed_page=first.printed_page,
                    last_printed_page=last.printed_page,
                )
            )
            if start + size >= len(words):
                break  # this chunk reached the end; another would only repeat it
    return chunks
