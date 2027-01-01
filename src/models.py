"""Shared data models used across ingestion, retrieval, reranking, and generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """A loaded source document before chunking."""

    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A token-bounded slice of a source document with citation metadata."""

    chunk_id: str
    text: str
    source: str
    chunk_index: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        """Return flat metadata compatible with vector stores such as Chroma."""
        meta: dict[str, Any] = {
            "source": self.source,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
        }
        for key, value in self.metadata.items():
            if isinstance(value, (str, int, float, bool)):
                meta[key] = value
            elif value is not None:
                meta[key] = str(value)
        return meta


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk paired with a retrieval or reranking score."""

    chunk: Chunk
    score: float
    retriever: str
    rank: int | None = None


@dataclass(frozen=True)
class Citation:
    """A validated citation linking an answer marker back to a source chunk."""

    index: int
    chunk_id: str
    source: str
    chunk_index: int
    page: int | None = None
    snippet: str = ""


@dataclass(frozen=True)
class RAGResponse:
    """Final response returned by the RAG pipeline."""

    query: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    model: str
