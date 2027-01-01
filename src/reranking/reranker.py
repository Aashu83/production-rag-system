"""Reranker protocol and cross-encoder reranker implementation."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.models import RetrievedChunk


@runtime_checkable
class Reranker(Protocol):
    """Re-scores candidate chunks for a query and returns the top-k."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        ...


class PassThroughReranker:
    """No-op reranker useful for fast smoke tests and ablation baselines."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []
        return [
            RetrievedChunk(
                chunk=item.chunk,
                score=item.score,
                retriever=item.retriever,
                rank=rank,
            )
            for rank, item in enumerate(candidates[:top_k], start=1)
        ]


class CrossEncoderReranker:
    """Reranks candidates using a sentence-transformers CrossEncoder model.

    The underlying model is loaded lazily (or injected via `model`) so unit
    tests and lightweight imports do not download weights unexpectedly.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - optional runtime dependency
                raise ImportError(
                    "CrossEncoderReranker requires `sentence-transformers`. "
                    "Install it with `pip install sentence-transformers`."
                ) from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []
        model = self._get_model()
        pairs = [(query, item.chunk.text) for item in candidates]
        raw_scores = [float(s) for s in model.predict(pairs)]

        ranked = sorted(
            zip(candidates, raw_scores),
            key=lambda pair: (-pair[1], pair[0].chunk.chunk_id),
        )[:top_k]

        return [
            RetrievedChunk(
                chunk=item.chunk,
                score=score,
                retriever="cross-encoder",
                rank=rank,
            )
            for rank, (item, score) in enumerate(ranked, start=1)
        ]
