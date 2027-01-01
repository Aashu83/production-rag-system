"""Reciprocal Rank Fusion (RRF) for combining ranked retrieval lists."""

from __future__ import annotations

from src.models import Chunk, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists using `score(d) = sum(1 / (k + rank(d)))`.

    Uses 1-based ranks. Ties are broken deterministically by `chunk_id`.
    """
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    if top_k is not None and top_k <= 0:
        return []

    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}

    for results in ranked_lists:
        seen_in_list: set[str] = set()
        for position, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)
            rank = item.rank if item.rank is not None and item.rank > 0 else position
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            chunks[cid] = item.chunk

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    if top_k is not None:
        ordered_ids = ordered_ids[:top_k]

    return [
        RetrievedChunk(
            chunk=chunks[cid],
            score=scores[cid],
            retriever="rrf",
            rank=rank,
        )
        for rank, cid in enumerate(ordered_ids, start=1)
    ]
