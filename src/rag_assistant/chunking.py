from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}#chunk-{self.index}"


def chunk_text(text: str, max_words: int = 90, overlap: int = 18) -> list[str]:
    paragraphs = [
        cleaned
        for line in text.splitlines()
        if (cleaned := _clean_markdown_line(line))
    ]
    words = " ".join(paragraphs).split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def _clean_markdown_line(line: str) -> str:
    stripped = line.strip()
    if re.match(r"^#{1,6}\s+", stripped):
        return ""
    return stripped


def iter_document_paths(root: Path) -> Iterable[Path]:
    for pattern in ("*.md", "*.txt"):
        yield from sorted(root.rglob(pattern))


def load_documents(root: str | Path, max_words: int = 90, overlap: int = 18) -> list[Chunk]:
    root_path = Path(root)
    chunks: list[Chunk] = []

    for path in iter_document_paths(root_path):
        text = path.read_text(encoding="utf-8")
        relative_source = path.relative_to(root_path).as_posix()
        for index, chunk in enumerate(chunk_text(text, max_words=max_words, overlap=overlap)):
            chunks.append(Chunk(source=relative_source, index=index, text=chunk))

    return chunks
