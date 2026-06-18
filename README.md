# RAG Knowledge Assistant

A small retrieval-augmented generation style assistant built from scratch in Python.

This project is designed for an AI internship portfolio. It shows document loading, chunking, TF-IDF retrieval, answer synthesis, citations, CLI usage, and tests without requiring a paid LLM API key.

## Why This Project Matters

Many AI application internships ask for practical understanding of RAG systems. This repository demonstrates the core pipeline:

1. Load Markdown or text documents.
2. Split documents into readable chunks.
3. Build a searchable vector index with TF-IDF.
4. Retrieve the most relevant context for a user question.
5. Generate a grounded answer with source citations.

## Quick Start

```bash
$env:PYTHONPATH="src"
python -m unittest discover -s tests -q
python -m rag_assistant.cli --docs documents --query "What should an AI intern show on GitHub?"
```

## Example Output

```text
Answer:
A strong AI intern portfolio should show small complete projects, reproducible
steps, clear evaluation, and honest notes about limitations.

Sources:
- ai_internship_playbook.md#chunk-0
- rag_notes.md#chunk-1
```

## Project Structure

```text
documents/                 sample knowledge-base files
src/rag_assistant/          application code
tests/                      unit tests
```

## Skills Demonstrated

- Python package structure
- Text preprocessing
- Document chunking
- TF-IDF retrieval
- Cosine similarity
- Citation-aware answer generation
- CLI design
- Unit testing

## Next Improvements

- Add embeddings from a local model or API.
- Add a FastAPI endpoint for web inference.
- Add conversation memory.
- Add evaluation questions with expected supporting documents.
