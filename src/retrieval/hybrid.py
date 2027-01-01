"""Hybrid retriever combining dense and BM25 sparse search with RRF."""

from __future__ import annotations

from src.models import RetrievedChunk

from .dense import DenseRetriever
from .rrf import reciprocal_rank_fusion
from .sparse import BM25Retriever


class HybridRetriever:
    """Runs dense and sparse retrieval and merges them with Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: BM25Retriever,
        dense_top_k: int = 10,
        sparse_top_k: int = 10,
        rrf_k: int = 60,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        if not query.strip() or top_k <= 0:
            return []
        dense_hits = self.dense_retriever.retrieve(query, top_k=self.dense_top_k)
        sparse_hits = self.sparse_retriever.retrieve(query, top_k=self.sparse_top_k)
        return reciprocal_rank_fusion(
            [dense_hits, sparse_hits],
            k=self.rrf_k,
            top_k=top_k,
        )
