"""Dense retriever over any `VectorStore` implementation."""

from __future__ import annotations

from src.ingestion.vector_store import VectorStore
from src.models import RetrievedChunk


class DenseRetriever:
    """Queries a dense `VectorStore` (Chroma in Phase 1, Weaviate in Phase 2)."""

    def __init__(self, vector_store: VectorStore) -> None:
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        return self.vector_store.query(query, top_k=top_k)
