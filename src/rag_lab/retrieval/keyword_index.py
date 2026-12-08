"""Keyword search with BM25, built from scratch.

Vector search matches meaning; keyword search matches exact words. It finds
abbreviations, codes and names ("KDP", "NPR 7120.5") that an embedding model
may blur.

BM25 scores a chunk higher when:
- it contains the question's words, and especially rare ones (IDF);
- it contains them more often, with diminishing returns (k1);
- it is shorter, since a word in a short chunk says more about it (b).
"""

import math
import re
from collections import Counter
from statistics import mean

from rag_lab.models import Chunk

# Words and numbers; dotted numbers stay whole, so "7120.5" and "3.1" are one token
TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class KeywordIndex:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average_length = mean(self.lengths) if chunks else 0.0
        # In how many chunks each word appears
        appears_in = Counter(word for doc in self.docs for word in doc)
        n = len(chunks)
        self.idf = {
            word: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for word, count in appears_in.items()
        }

    def score(self, words: list[str], i: int) -> float:
        doc, length = self.docs[i], self.lengths[i]
        total = 0.0
        for word in words:
            count = doc.get(word, 0)
            if count:
                shortness = 1 - self.b + self.b * length / self.average_length
                total += self.idf[word] * count * (self.k1 + 1) / (count + self.k1 * shortness)
        return total

    def search(self, question: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """The k best-scoring chunks that share at least one word with the question."""
        if k <= 0:
            raise ValueError("k must be greater than 0")
        words = tokenize(question)
        scored = [(self.score(words, i), i) for i in range(len(self.chunks))]
        scored = sorted((s, i) for s, i in scored if s > 0)
        scored.sort(key=lambda pair: -pair[0])  # stable: ties keep document order
        return [(self.chunks[i], s) for s, i in scored[:k]]

    def ask(self, question: str, embedder=None, k: int = 5) -> list[tuple[Chunk, float]]:
        """Same call as VectorIndex.ask, so the evaluation can use either."""
        return self.search(question, k)
