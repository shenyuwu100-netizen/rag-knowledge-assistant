import sys
import tempfile
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_assistant.assistant import KnowledgeAssistant
from rag_assistant.chunking import chunk_text, load_documents
from rag_assistant.retriever import TfidfRetriever


class RAGAssistantTests(TestCase):
    def test_chunk_text_splits_long_input(self):
        text = " ".join(f"word{i}" for i in range(120))
        chunks = chunk_text(text, max_words=40, overlap=10)

        self.assertGreaterEqual(len(chunks), 3)
        self.assertIn("word0", chunks[0])

    def test_retriever_finds_relevant_document(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            docs = Path(temp_dir)
            (docs / "rag.md").write_text("RAG uses retrieval and citations for grounded answers.", encoding="utf-8")
            (docs / "cooking.md").write_text("Soup recipes use vegetables and salt.", encoding="utf-8")

            chunks = load_documents(docs)
            hits = TfidfRetriever(chunks).search("retrieval citations grounded answer")

            self.assertEqual(hits[0].chunk.source, "rag.md")

    def test_assistant_returns_sources(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            docs = Path(temp_dir)
            (docs / "portfolio.md").write_text(
                "AI intern portfolios should include complete projects, evaluation, and limitations.",
                encoding="utf-8",
            )

            answer = KnowledgeAssistant.from_directory(docs).answer("What should an AI intern portfolio include?")

            self.assertIn("projects", answer.text)
            self.assertEqual(answer.sources, ["portfolio.md#chunk-0"])

