"""Environment-backed configuration for the RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional runtime dependency
    load_dotenv = None


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    """Configuration values loaded from environment variables."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    chroma_persist_dir: Path = Path("./chroma_db")
    chroma_collection_name: str = "documents"
    bm25_index_path: Path = Path("./chroma_db/bm25_index.json")

    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 80

    dense_top_k: int = 10
    sparse_top_k: int = 10
    rrf_k: int = 60
    rrf_top_k: int = 10
    rerank_top_k: int = 5
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        """Load settings from process env (and optional `.env` file)."""
        if load_dotenv is not None:
            load_dotenv(dotenv_path=env_file, override=False)

        persist_dir = Path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))
        bm25_path = Path(
            os.getenv("BM25_INDEX_PATH", str(persist_dir / "bm25_index.json"))
        )
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            chroma_persist_dir=persist_dir,
            chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "documents"),
            bm25_index_path=bm25_path,
            chunk_size_tokens=_env_int("CHUNK_SIZE_TOKENS", 400),
            chunk_overlap_tokens=_env_int("CHUNK_OVERLAP_TOKENS", 80),
            dense_top_k=_env_int("DENSE_TOP_K", 10),
            sparse_top_k=_env_int("SPARSE_TOP_K", 10),
            rrf_k=_env_int("RRF_K", 60),
            rrf_top_k=_env_int("RRF_TOP_K", 10),
            rerank_top_k=_env_int("RERANK_TOP_K", 5),
            reranker_model=os.getenv(
                "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            ),
        )
