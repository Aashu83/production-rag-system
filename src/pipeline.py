"""High-level RAG pipeline orchestration and minimal CLI entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import Settings
from src.generation import GeminiGenerator
from src.ingestion import BM25Index, ChromaVectorStore, IngestionPipeline, TokenAwareChunker
from src.models import RAGResponse
from src.reranking import CrossEncoderReranker, PassThroughReranker, Reranker
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever


class RAGPipeline:
    """Runs hybrid retrieval -> reranking -> grounded generation with citations."""

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        generator: GeminiGenerator,
        rrf_top_k: int = 10,
        rerank_top_k: int = 5,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.rrf_top_k = rrf_top_k
        self.rerank_top_k = rerank_top_k

    def answer(self, query: str) -> RAGResponse:
        candidates = self.retriever.retrieve(query, top_k=self.rrf_top_k)
        reranked = self.reranker.rerank(query, candidates, top_k=self.rerank_top_k)
        return self.generator.generate(query, reranked)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Production hybrid RAG pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = sub.add_parser("ingest", help="Ingest a file or directory into Chroma and BM25")
    ingest_cmd.add_argument("path", type=Path, help="Path to file (.txt/.md/.pdf) or directory")

    ask_cmd = sub.add_parser("ask", help="Query the indexed corpus with citations")
    ask_cmd.add_argument("query", type=str, help="Question to answer")
    ask_cmd.add_argument(
        "--no-rerank",
        action="store_true",
        help="Skip cross-encoder reranking (faster, uses RRF order directly)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    vector_store = ChromaVectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
    )
    bm25_index = (
        BM25Index.load(settings.bm25_index_path)
        if settings.bm25_index_path.exists()
        else BM25Index()
    )

    if args.command == "ingest":
        chunker = TokenAwareChunker(
            chunk_size=settings.chunk_size_tokens,
            chunk_overlap=settings.chunk_overlap_tokens,
        )
        pipeline = IngestionPipeline(
            chunker=chunker,
            vector_store=vector_store,
            bm25_index=bm25_index,
            bm25_index_path=settings.bm25_index_path,
        )
        result = pipeline.ingest_path(args.path)
        print(
            f"Ingested {result.documents_loaded} document(s) -> {result.chunks_indexed} chunk(s). "
            f"BM25 saved to {result.bm25_index_path}."
        )
        return 0

    retriever = HybridRetriever(
        dense_retriever=DenseRetriever(vector_store),
        sparse_retriever=BM25Retriever(bm25_index),
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
        rrf_k=settings.rrf_k,
    )
    reranker: Reranker = (
        PassThroughReranker()
        if args.no_rerank
        else CrossEncoderReranker(model_name=settings.reranker_model)
    )
    generator = GeminiGenerator(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )
    rag = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        rrf_top_k=settings.rrf_top_k,
        rerank_top_k=settings.rerank_top_k,
    )
    response = rag.answer(args.query)
    print(response.answer)
    if response.citations:
        print("\nCitations:")
        for cite in response.citations:
            page_info = f" (page {cite.page})" if cite.page is not None else ""
            print(f"  [{cite.index}] {cite.source}{page_info} — {cite.snippet}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
