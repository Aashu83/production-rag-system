"""End-to-end document ingestion pipeline populating dense and sparse indexes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.models import Document

from .bm25_index import BM25Index
from .chunker import TokenAwareChunker
from .loaders import load_directory, load_file
from .vector_store import VectorStore


@dataclass(frozen=True)
class IngestionResult:
    """Summary metrics produced by an ingestion run."""

    documents_loaded: int
    chunks_indexed: int
    bm25_index_path: Path | None = None


class IngestionPipeline:
    """Loads, chunks, and indexes documents into both dense and BM25 stores."""

    def __init__(
        self,
        chunker: TokenAwareChunker,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        bm25_index_path: str | Path | None = None,
    ) -> None:
        self.chunker = chunker
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.bm25_index_path = Path(bm25_index_path) if bm25_index_path else None

    def ingest_documents(self, documents: list[Document]) -> IngestionResult:
        chunks = self.chunker.chunk_documents(documents)
        self.vector_store.add_chunks(chunks)
        self.bm25_index.add_chunks(chunks)

        saved_path: Path | None = None
        if self.bm25_index_path is not None:
            saved_path = self.bm25_index.save(self.bm25_index_path)

        return IngestionResult(
            documents_loaded=len(documents),
            chunks_indexed=len(chunks),
            bm25_index_path=saved_path,
        )

    def ingest_path(self, path: str | Path, recursive: bool = True) -> IngestionResult:
        target = Path(path)
        documents = (
            load_directory(target, recursive=recursive)
            if target.is_dir()
            else load_file(target)
        )
        return self.ingest_documents(documents)
