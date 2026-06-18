from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .chunking import load_documents
from .retriever import SearchHit, TfidfRetriever, tokenize


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]
    hits: list[SearchHit]


class KnowledgeAssistant:
    def __init__(self, retriever: TfidfRetriever):
        self.retriever = retriever

    @classmethod
    def from_directory(cls, documents_dir: str | Path) -> "KnowledgeAssistant":
        chunks = load_documents(documents_dir)
        return cls(TfidfRetriever(chunks))

    def answer(self, query: str, top_k: int = 3) -> Answer:
        hits = self.retriever.search(query, top_k=top_k)
        if not hits:
            return Answer(
                text="I could not find enough relevant context in the knowledge base.",
                sources=[],
                hits=[],
            )

        query_terms = set(tokenize(query))
        selected_sentences: list[str] = []
        for hit in hits:
            selected_sentences.extend(_best_sentences(hit.chunk.text, query_terms, limit=2))

        answer_text = " ".join(selected_sentences[:4])
        sources = [hit.chunk.citation for hit in hits]
        return Answer(text=answer_text, sources=sources, hits=hits)


def _best_sentences(text: str, query_terms: set[str], limit: int) -> list[str]:
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]
    if not sentences:
        return [text]

    def score(sentence: str) -> int:
        sentence_terms = set(tokenize(sentence))
        return len(sentence_terms & query_terms)

    ranked = sorted(sentences, key=score, reverse=True)
    return ranked[:limit]

