"""Gemini-backed grounded answer generator with citation validation."""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from src.models import Citation, RAGResponse, RetrievedChunk

from .prompt import build_rag_prompt

_CITATION_RE = re.compile(r"\[(\d+)\]")


@runtime_checkable
class LLMClient(Protocol):
    """Minimal text-generation interface so tests can inject a mock LLM."""

    def generate(self, prompt: str) -> str:
        ...


class _GoogleGenAIClient:
    """Adapter around the official `google-genai` SDK."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is required for live Gemini generation. "
                "Set it in your environment or .env file."
            )
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - optional runtime dependency
            raise ImportError(
                "GeminiGenerator requires `google-genai`. Install it with `pip install google-genai`."
            ) from exc

        self._client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        return (response.text or "").strip()


def extract_citations(
    answer: str,
    chunks: list[RetrievedChunk],
    snippet_chars: int = 180,
) -> list[Citation]:
    """Extract and validate unique inline `[n]` citations against retrieved chunks.

    Out-of-range markers (e.g. `[99]` when only 3 chunks were provided) are ignored.
    """
    seen: set[int] = set()
    citations: list[Citation] = []
    for match in _CITATION_RE.finditer(answer):
        idx = int(match.group(1))
        if idx < 1 or idx > len(chunks) or idx in seen:
            continue
        seen.add(idx)
        chunk = chunks[idx - 1].chunk
        page_raw = chunk.metadata.get("page")
        page = page_raw if isinstance(page_raw, int) else None
        snippet = chunk.text[:snippet_chars].strip()
        if len(chunk.text) > snippet_chars:
            snippet = f"{snippet}..."
        citations.append(
            Citation(
                index=idx,
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                chunk_index=chunk.chunk_index,
                page=page,
                snippet=snippet,
            )
        )
    return citations


class GeminiGenerator:
    """Generates grounded answers with validated inline citations."""

    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-2.5-flash",
        client: LLMClient | None = None,
    ) -> None:
        self.model = model
        self._client: LLMClient = client if client is not None else _GoogleGenAIClient(api_key, model)

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> RAGResponse:
        if not chunks:
            return RAGResponse(
                query=query,
                answer="I could not find any relevant context in the indexed documents to answer this question.",
                citations=[],
                retrieved_chunks=[],
                model=self.model,
            )

        prompt = build_rag_prompt(query, chunks)
        answer = self._client.generate(prompt).strip()
        citations = extract_citations(answer, chunks)
        return RAGResponse(
            query=query,
            answer=answer,
            citations=citations,
            retrieved_chunks=chunks,
            model=self.model,
        )
