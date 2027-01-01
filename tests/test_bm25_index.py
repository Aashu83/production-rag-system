"""Unit tests for BM25 indexing and JSON persistence."""

from src.ingestion.bm25_index import BM25Index, tokenize
from src.models import Chunk


def _chunk(cid: str, text: str, source: str = "doc.md", idx: int = 0) -> Chunk:
    return Chunk(
        chunk_id=cid,
        text=text,
        source=source,
        chunk_index=idx,
        token_count=len(tokenize(text)),
        metadata={"page": idx + 1},
    )


def test_bm25_ranks_relevant_chunk_first():
    index = BM25Index(
        [
            _chunk("c1", "Reciprocal Rank Fusion combines dense and sparse retrieval rankings."),
            _chunk("c2", "PostgreSQL Flyway migrations manage relational schema versions."),
            _chunk("c3", "Cross-encoder reranking scores query-document pairs jointly."),
        ]
    )

    hits = index.search("reciprocal rank fusion retrieval", top_k=2)
    assert len(hits) >= 1
    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].retriever == "bm25"
    assert hits[0].rank == 1
    assert hits[0].score > 0


def test_bm25_upsert_replaces_existing_chunk_id():
    index = BM25Index([_chunk("c1", "old banana content")])
    index.add_chunks([_chunk("c1", "new mango content")])

    assert len(index) == 1
    assert index.search("banana") == []
    hits = index.search("mango")
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "c1"


def test_bm25_json_persistence_roundtrip(tmp_path):
    original = BM25Index(
        [
            _chunk("c1", "Hybrid search merges Chroma dense vectors and BM25."),
            _chunk("c2", "Citations link generated answers back to source chunks."),
        ]
    )
    out_file = tmp_path / "bm25_index.json"
    original.save(out_file)

    reloaded = BM25Index.load(out_file)
    assert len(reloaded) == 2
    hits = reloaded.search("Chroma BM25", top_k=1)
    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].chunk.metadata["page"] == 1
