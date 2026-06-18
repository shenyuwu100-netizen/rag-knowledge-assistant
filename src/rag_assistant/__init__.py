"""Small RAG-style assistant built with the Python standard library."""

from .assistant import KnowledgeAssistant
from .chunking import Chunk, load_documents
from .retriever import SearchHit, TfidfRetriever

__all__ = ["Chunk", "KnowledgeAssistant", "SearchHit", "TfidfRetriever", "load_documents"]

