# RAG Notes

Retrieval-augmented generation, often called RAG, combines search with answer generation. The system first retrieves relevant context from a knowledge base, then uses that context to produce a grounded answer.

RAG can reduce hallucination because the answer is based on retrieved documents instead of only relying on model memory. Citations help users inspect where an answer came from.

A simple RAG pipeline includes document loading, chunking, embedding or vectorization, similarity search, prompt construction, and response generation.

Chunk size matters. Very small chunks may lose context, while very large chunks may include irrelevant information. A practical project should explain its chunking strategy.

