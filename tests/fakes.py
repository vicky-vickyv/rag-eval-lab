"""Fake pieces shared by several test files."""

import numpy as np


class KeywordEmbedder:
    """A fake model: one number per known word, so results are predictable."""

    name = "fake-keywords"
    vocab = ["verification", "requirements", "launch", "fuel", "risk"]

    def embed_passages(self, texts):
        return np.array([self.embed_query(t) for t in texts], dtype=np.float32)

    def embed_query(self, text):
        words = text.lower().split()
        return np.array([words.count(v) for v in self.vocab], dtype=np.float32)
