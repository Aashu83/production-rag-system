"""Vector store interface and Chroma implementation.

Keeping storage behind `VectorStore` allows migrating from Chroma to Weaviate
in Phase 2 without modifying retrieval or generation code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from src.models import Chunk, RetrievedChunk


@runtime_checkable
class VectorStore(Protocol):
    """Abstract interface for dense vector storage."""

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Upsert chunks with citation metadata and return count added."""
        ...

    def query(self, query_text: str, top_k: int = 10) -> list[RetrievedChunk]:
        """Return top-k chunks ordered by descending similarity score."""
        ...

    def count(self) -> int:
        """Return number of stored chunks."""
        ...


class ChromaVectorStore:
    """Persistent Chroma-backed implementation of `VectorStore`."""

    def __init__(
        self,
        persist_dir: str | Path = "./chroma_db",
        collection_name: str = "documents",
        embedding_function: object | None = None,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - optional runtime dependency
            raise ImportError(
                "ChromaVectorStore requires `chromadb`. Install it with `pip install chromadb`."
            ) from exc

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        kwargs: dict[str, object] = {
            "name": collection_name,
            "metadata": {"hnsw:space": "cosine"},
        }
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function
        self._collection = self._client.get_or_create_collection(**kwargs)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.to_metadata() for c in chunks],
        )
        return len(chunks)

    def query(self, query_text: str, top_k: int = 10) -> list[RetrievedChunk]:
        if not query_text.strip() or top_k <= 0 or self.count() == 0:
            return []

        n_results = min(top_k, self.count())
        result = self._collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for rank, (chunk_id, text, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            meta_dict = dict(meta or {})
            source = str(meta_dict.pop("source", "unknown"))
            chunk_index = int(meta_dict.pop("chunk_index", 0))
            token_count = int(meta_dict.pop("token_count", 0))
            # Convert cosine distance (0 = identical) into similarity score.
            similarity = 1.0 - float(dist)
            retrieved.append(
                RetrievedChunk(
                    chunk=Chunk(
                        chunk_id=chunk_id,
                        text=text,
                        source=source,
                        chunk_index=chunk_index,
                        token_count=token_count,
                        metadata=meta_dict,
                    ),
                    score=similarity,
                    retriever="dense",
                    rank=rank,
                )
            )
        return retrieved

    def count(self) -> int:
        return int(self._collection.count())
