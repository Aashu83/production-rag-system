"""Prompt builder enforcing grounded inline citations."""

from __future__ import annotations

from src.models import RetrievedChunk

SYSTEM_INSTRUCTIONS = (
    "You are a factual question-answering assistant. "
    "Answer the user's question ONLY using the numbered context passages below. "
    "Cite supporting passages inline using bracketed numbers like [1] or [2]. "
    "If the context does not contain enough information to answer, say so explicitly "
    "and do not invent facts or citations."
)


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as numbered citation blocks."""
    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        meta = item.chunk.metadata
        page = meta.get("page")
        location = f"{item.chunk.source}, page {page}" if page is not None else item.chunk.source
        blocks.append(f"[{idx}] ({location})\n{item.chunk.text}")
    return "\n\n".join(blocks)


def build_rag_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    """Build the full grounded generation prompt."""
    context = format_context(chunks)
    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query.strip()}\n\n"
        "Answer (include inline citations like [1]):"
    )
