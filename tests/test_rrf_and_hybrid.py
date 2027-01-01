"""Unit tests for Reciprocal Rank Fusion and HybridRetriever."""

import math
from collections import Counter

from src.ingestion.bm25_index import BM25Index, tokenize
from src.ingestion.vector_store import VectorStore
from src.models import Chunk, RetrievedChunk
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, reciprocal_rank_fusion


class FakeVectorStore:
    """Minimal bag-of-words cosine VectorStore implementing the VectorStore Protocol."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}

    def add_chunks(self, chunks: list[Chunk]) -> int:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        return len(chunks)

    def count(self) -> int:
        return len(self._chunks)

    @staticmethod
    def _cosine(a: Counter[str], b: Counter[str]) -> float:
        shared = set(a) & set(b)
        num = sum(a[t] * b[t] for t in shared)
        denom = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        return num / denom if denom else 0.0

    def query(self, query_text: str, top_k: int = 10) -> list[RetrievedChunk]:
        q_vec = Counter(tokenize(query_text))
        scored = [
            (chunk, self._cosine(q_vec, Counter(tokenize(chunk.text))))
            for chunk in self._chunks.values()
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        return [
            RetrievedChunk(chunk=chunk, score=score, retriever="dense", rank=rank)
            for rank, (chunk, score) in enumerate(scored[:top_k], start=1)
            if score > 0
        ]


def _make_chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, text=text, source="kb.md", chunk_index=0, token_count=5)


def test_fake_store_satisfies_vector_store_protocol():
    assert isinstance(FakeVectorStore(), VectorStore)


def test_rrf_boosts_documents_appearing_in_both_lists():
    a = _make_chunk("a", "alpha")
    b = _make_chunk("b", "beta")
    c = _make_chunk("c", "gamma")

    dense = [
        RetrievedChunk(chunk=a, score=0.9, retriever="dense", rank=1),
        RetrievedChunk(chunk=b, score=0.8, retriever="dense", rank=2),
    ]
    sparse = [
        RetrievedChunk(chunk=b, score=5.0, retriever="bm25", rank=1),
        RetrievedChunk(chunk=c, score=3.0, retriever="bm25", rank=2),
    ]

    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_k=3)
    assert [r.chunk.chunk_id for r in fused] == ["b", "a", "c"]
    assert math.isclose(fused[0].score, (1 / 62) + (1 / 61), rel_tol=1e-9)
    assert fused[0].retriever == "rrf"


def test_rrf_deduplicates_within_single_ranked_list():
    a = _make_chunk("a", "alpha")
    dup = [
        RetrievedChunk(chunk=a, score=0.9, retriever="dense", rank=1),
        RetrievedChunk(chunk=a, score=0.5, retriever="dense", rank=2),
    ]
    fused = reciprocal_rank_fusion([dup], k=60)
    assert len(fused) == 1
    assert math.isclose(fused[0].score, 1 / 61, rel_tol=1e-9)


def test_hybrid_retriever_combines_dense_and_sparse():
    chunks = [
        _make_chunk("c1", "Weaviate vector database migration roadmap phase two"),
        _make_chunk("c2", "BM25 lexical search exact identifier ERR-4092"),
        _make_chunk("c3", "Token chunking overlap preserves sentence context"),
    ]
    store = FakeVectorStore()
    store.add_chunks(chunks)
    bm25 = BM25Index(chunks)

    hybrid = HybridRetriever(
        dense_retriever=DenseRetriever(store),
        sparse_retriever=BM25Retriever(bm25),
        dense_top_k=3,
        sparse_top_k=3,
        rrf_k=60,
    )
    hits = hybrid.retrieve("ERR-4092 lexical search", top_k=2)
    assert hits[0].chunk.chunk_id == "c2"
    assert hits[0].retriever == "rrf"
