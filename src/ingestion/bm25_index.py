"""BM25 sparse index with safe JSON persistence (no pickle)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.models import Chunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used for BM25 indexing and querying."""
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


class BM25Index:
    """In-memory BM25 sparse index backed by `rank_bm25` (with stdlib fallback).

    Uses JSON persistence instead of pickle so saved indexes remain inspectable
    and avoid unsafe deserialization.
    """

    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._chunk_ids: dict[str, int] = {}
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: Any = None
        if chunks:
            self.add_chunks(chunks)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Add or update chunks by `chunk_id` and rebuild the BM25 statistics."""
        if not chunks:
            return 0
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            if chunk.chunk_id in self._chunk_ids:
                idx = self._chunk_ids[chunk.chunk_id]
                self._chunks[idx] = chunk
                self._tokenized_corpus[idx] = tokens
            else:
                self._chunk_ids[chunk.chunk_id] = len(self._chunks)
                self._chunks.append(chunk)
                self._tokenized_corpus.append(tokens)
        self._rebuild()
        return len(chunks)

    def _rebuild(self) -> None:
        if not self._tokenized_corpus:
            self._bm25 = None
            return
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)
        except ImportError:
            self._bm25 = None

    def _score_stdlib(self, query_tokens: list[str]) -> list[float]:
        """Exact Okapi BM25 scoring fallback when `rank_bm25` is not installed."""
        n_docs = len(self._tokenized_corpus)
        if n_docs == 0:
            return []
        doc_lens = [len(doc) for doc in self._tokenized_corpus]
        avg_dl = (sum(doc_lens) / n_docs) or 1.0
        tfs = [Counter(doc) for doc in self._tokenized_corpus]

        df: dict[str, int] = {}
        for token in set(query_tokens):
            df[token] = sum(1 for tf in tfs if tf.get(token, 0) > 0)

        scores = [0.0] * n_docs
        for token in query_tokens:
            freq_docs = df.get(token, 0)
            if freq_docs == 0:
                continue
            idf = math.log((n_docs - freq_docs + 0.5) / (freq_docs + 0.5) + 1.0)
            for idx, tf_map in enumerate(tfs):
                tf = tf_map.get(token, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_lens[idx] / avg_dl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores

    def search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        """Return up to `top_k` positively scored chunks sorted descending."""
        if not self._chunks or top_k <= 0:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        if self._bm25 is not None:
            raw_scores = [float(s) for s in self._bm25.get_scores(query_tokens)]
        else:
            raw_scores = self._score_stdlib(query_tokens)

        ranked_indices = sorted(
            (i for i, score in enumerate(raw_scores) if score > 0.0),
            key=lambda i: raw_scores[i],
            reverse=True,
        )[:top_k]

        return [
            RetrievedChunk(
                chunk=self._chunks[idx],
                score=raw_scores[idx],
                retriever="bm25",
                rank=rank,
            )
            for rank, idx in enumerate(ranked_indices, start=1)
        ]

    def __len__(self) -> int:
        return len(self._chunks)

    def save(self, path: str | Path) -> Path:
        """Persist chunks and BM25 hyperparameters to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                    "token_count": chunk.token_count,
                    "metadata": chunk.metadata,
                }
                for chunk in self._chunks
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        """Load a previously saved BM25 index from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        chunks = [
            Chunk(
                chunk_id=item["chunk_id"],
                text=item["text"],
                source=item["source"],
                chunk_index=int(item["chunk_index"]),
                token_count=int(item["token_count"]),
                metadata=dict(item.get("metadata") or {}),
            )
            for item in data.get("chunks", [])
        ]
        return cls(
            chunks=chunks,
            k1=float(data.get("k1", 1.5)),
            b=float(data.get("b", 0.75)),
        )
