from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "because",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "should",
    "that",
    "the",
    "this",
    "to",
    "with",
}


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("TfidfRetriever requires at least one chunk")

        self.chunks = chunks
        self.document_tokens = [tokenize(chunk.text) for chunk in chunks]
        self.idf = self._build_idf(self.document_tokens)
        self.vectors = [self._vectorize(tokens) for tokens in self.document_tokens]

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        query_vector = self._vectorize(tokenize(query))
        scored = [
            SearchHit(chunk=chunk, score=_cosine_similarity(query_vector, vector))
            for chunk, vector in zip(self.chunks, self.vectors)
        ]
        return [hit for hit in sorted(scored, key=lambda item: item.score, reverse=True)[:top_k] if hit.score > 0]

    @staticmethod
    def _build_idf(token_lists: list[list[str]]) -> dict[str, float]:
        total_documents = len(token_lists)
        document_frequency: Counter[str] = Counter()
        for tokens in token_lists:
            document_frequency.update(set(tokens))

        return {
            token: math.log((1 + total_documents) / (1 + frequency)) + 1
            for token, frequency in document_frequency.items()
        }

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}

        counts = Counter(tokens)
        length = len(tokens)
        return {
            token: (count / length) * self.idf.get(token, 1.0)
            for token, count in counts.items()
        }


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0

    shared = set(left) & set(right)
    dot = sum(left[token] * right[token] for token in shared)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)

