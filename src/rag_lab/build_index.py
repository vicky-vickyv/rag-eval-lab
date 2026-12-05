"""Build and save a search index from a PDF.

Usage:
    python -m rag_lab.build_index data/raw/nasa_se_handbook.pdf data/index/structure
    python -m rag_lab.build_index data/raw/nasa_se_handbook.pdf data/index/fixed --strategy fixed
"""

import argparse
import time

from rag_lab.chunker import fixed_size_chunks, structure_chunks
from rag_lab.embedder import Embedder, FastEmbedder
from rag_lab.filters import remove_contents
from rag_lab.loader import load_pdf
from rag_lab.vector_index import VectorIndex

STRATEGIES = {"fixed": fixed_size_chunks, "structure": structure_chunks}


def main(argv: list[str] | None = None, embedder: Embedder | None = None) -> VectorIndex:
    parser = argparse.ArgumentParser(description="Build a search index from a PDF")
    parser.add_argument("pdf")
    parser.add_argument("out", help="folder to save the index in")
    parser.add_argument("--strategy", choices=STRATEGIES, default="structure")
    parser.add_argument("--size", type=int, default=300, help="maximum words per chunk")
    parser.add_argument("--overlap", type=int, default=50, help="words repeated between chunks")
    parser.add_argument("--keep-contents", action="store_true", help="keep table-of-contents text")
    args = parser.parse_args(argv)

    blocks = load_pdf(args.pdf)
    if not args.keep_contents:
        before = len(blocks)
        blocks = remove_contents(blocks)
        print(f"removed {before - len(blocks)} contents blocks")

    chunks = STRATEGIES[args.strategy](blocks, args.size, args.overlap)
    embedder = embedder or FastEmbedder()
    start = time.perf_counter()
    index = VectorIndex.build(chunks, embedder)
    index.save(args.out)
    print(f"{len(chunks)} {args.strategy} chunks embedded in "
          f"{time.perf_counter() - start:.0f}s, saved to {args.out}")
    return index


if __name__ == "__main__":
    main()
