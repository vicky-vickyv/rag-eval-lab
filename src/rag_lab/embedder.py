"""Turn text into vectors, so text can be compared by meaning."""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Anything that turns text into vectors. Tests use a small fake one."""

    name: str  # vectors from different models cannot be compared

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """A local model that runs on the CPU, with no API key or cost.

    Some models embed questions and passages slightly differently, so the two
    have separate methods.
    """

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5"):
        # Imported here so the rest of the project works without this package
        from fastembed import TextEmbedding

        self.name = name
        self._model = TextEmbedding(model_name=name)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.passage_embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(next(iter(self._model.query_embed(text))), dtype=np.float32)
