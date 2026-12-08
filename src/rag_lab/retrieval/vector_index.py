"""Search chunks by meaning with cosine similarity, built with plain NumPy.

This is what a vector database does at its core: score the question against
every stored vector and return the best matches.
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag_lab.retrieval.embedder import Embedder
from rag_lab.models import Chunk


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so a dot product equals cosine similarity."""
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)  # all-zero vectors stay zero


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1 = same direction, 0 = unrelated, -1 = opposite."""
    return float(normalize(a) @ normalize(b))


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, model: str):
        vectors = np.asarray(vectors, dtype=np.float32)
        if not chunks:
            vectors = vectors.reshape(0, vectors.shape[-1] if vectors.ndim == 2 else 0)
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError("need exactly one vector per chunk")
        self.chunks = chunks
        self.vectors = normalize(vectors)  # once here, not on every search
        self.model = model

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        vectors = embedder.embed_passages([c.text for c in chunks]) if chunks else []
        return cls(chunks, np.asarray(vectors), embedder.name)

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the k most similar chunks with their scores, best first."""
        if k <= 0:
            raise ValueError("k must be greater than 0")
        if not self.chunks:
            return []
        query = normalize(query_vector)
        if query.shape != (self.vectors.shape[1],):
            raise ValueError(
                f"question vector has {query.size} numbers, index has {self.vectors.shape[1]}"
            )
        scores = self.vectors @ query  # cosine similarity with every chunk at once
        best = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]

    def ask(self, question: str, embedder: Embedder, k: int = 5) -> list[tuple[Chunk, float]]:
        if embedder.name != self.model:
            raise ValueError(f"index was built with {self.model}, not {embedder.name}")
        return self.search(embedder.embed_query(question), k)

    # --- Saving, so the chunks are embedded only once ---

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        data = {"model": self.model, "chunks": [asdict(c) for c in self.chunks]}
        (directory / "chunks.json").write_text(json.dumps(data, ensure_ascii=False), "utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "VectorIndex":
        directory = Path(directory)
        data = json.loads((directory / "chunks.json").read_text("utf-8"))
        chunks = [Chunk(**c) for c in data["chunks"]]
        return cls(chunks, np.load(directory / "vectors.npy"), data["model"])
