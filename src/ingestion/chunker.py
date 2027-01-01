"""Token-aware chunking with configurable overlap and deterministic IDs."""

from __future__ import annotations

import hashlib
import re
from typing import Callable

from src.models import Chunk, Document

_FALLBACK_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _build_default_tokenizer() -> tuple[Callable[[str], list[int]], Callable[[list[int]], str]]:
    """Return a `tiktoken` encode/decode pair, or raise if unavailable."""
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    return encoding.encode, encoding.decode


class _RegexTokenizer:
    """Offline fallback tokenizer when `tiktoken` encodings cannot be fetched."""

    def count(self, text: str) -> int:
        return len(_FALLBACK_TOKEN_RE.findall(text))

    def split_with_overlap(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        tokens = _FALLBACK_TOKEN_RE.findall(text)
        if not tokens:
            return []
        step = chunk_size - overlap
        chunks: list[str] = []
        for start in range(0, len(tokens), step):
            window = tokens[start : start + chunk_size]
            # Rejoin cleanly: avoid spaces before common punctuation.
            rebuilt = re.sub(r"\s+([.,;:!?])", r"\1", " ".join(window)).strip()
            if rebuilt:
                chunks.append(rebuilt)
            if start + chunk_size >= len(tokens):
                break
        return chunks


class TokenAwareChunker:
    """Splits documents into token-bounded chunks with sliding-window overlap."""

    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
        use_tiktoken: bool = True,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._encode: Callable[[str], list[int]] | None = None
        self._decode: Callable[[list[int]], str] | None = None
        self._fallback = _RegexTokenizer()

        if use_tiktoken:
            try:
                self._encode, self._decode = _build_default_tokenizer()
            except Exception:
                # Gracefully fall back if tiktoken isn't installed or offline.
                self._encode = None
                self._decode = None

    @property
    def tokenizer_name(self) -> str:
        return "tiktoken:cl100k_base" if self._encode is not None else "regex-fallback"

    def count_tokens(self, text: str) -> int:
        if self._encode is not None:
            return len(self._encode(text))
        return self._fallback.count(text)

    def _slice_text(self, text: str) -> list[tuple[str, int]]:
        cleaned = text.strip()
        if not cleaned:
            return []

        if self._encode is not None and self._decode is not None:
            token_ids = self._encode(cleaned)
            step = self.chunk_size - self.chunk_overlap
            out: list[tuple[str, int]] = []
            for start in range(0, len(token_ids), step):
                window = token_ids[start : start + self.chunk_size]
                chunk_text = self._decode(window).strip()
                if chunk_text:
                    out.append((chunk_text, len(window)))
                if start + self.chunk_size >= len(token_ids):
                    break
            return out

        return [
            (piece, self._fallback.count(piece))
            for piece in self._fallback.split_with_overlap(
                cleaned, self.chunk_size, self.chunk_overlap
            )
        ]

    @staticmethod
    def _make_chunk_id(source: str, chunk_index: int, text: str, page: int | None) -> str:
        page_part = f"p{page}" if page is not None else "p0"
        digest = hashlib.sha256(f"{source}|{page_part}|{chunk_index}|{text}".encode("utf-8")).hexdigest()[:12]
        return f"{PathHash.short(source)}-{page_part}-c{chunk_index}-{digest}"

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a single `Document` into `Chunk` objects preserving metadata."""
        pieces = self._slice_text(document.text)
        page_raw = document.metadata.get("page")
        page = page_raw if isinstance(page_raw, int) else None

        chunks: list[Chunk] = []
        for idx, (chunk_text, tok_count) in enumerate(pieces):
            chunk_id = self._make_chunk_id(document.source, idx, chunk_text, page)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    source=document.source,
                    chunk_index=idx,
                    token_count=tok_count,
                    metadata=dict(document.metadata),
                )
            )
        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Split a list of `Document` objects into a flat list of `Chunk` objects."""
        all_chunks: list[Chunk] = []
        for document in documents:
            all_chunks.extend(self.chunk_document(document))
        return all_chunks


class PathHash:
    """Stable short identifier derived from a document source string."""

    @staticmethod
    def short(source: str) -> str:
        return hashlib.sha256(source.encode("utf-8")).hexdigest()[:8]
