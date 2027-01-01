"""BM25 sparse retriever."""

from __future__ import annotations

from src.ingestion.bm25_index import BM25Index
from src.models import RetrievedChunk


class BM25Retriever:
    """Queries a `BM25Index` for exact lexical matches."""

    def __init__(self, index: BM25Index) -> None:
        self.index = index

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        return self.index.search(query, top_k=top_k)
