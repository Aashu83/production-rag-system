"""Unit tests for reranking, citation extraction, and end-to-end RAGPipeline."""

from src.generation import GeminiGenerator, build_rag_prompt, extract_citations
from src.ingestion.bm25_index import BM25Index
from src.ingestion.chunker import TokenAwareChunker
from src.ingestion.pipeline import IngestionPipeline
from src.models import Chunk, Document, RetrievedChunk
from src.pipeline import RAGPipeline
from src.reranking import CrossEncoderReranker, PassThroughReranker
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from tests.test_rrf_and_hybrid import FakeVectorStore


class _FakeCrossEncoder:
    def predict(self, pairs):
        return [1.0 if "exact" in doc.lower() else 0.1 for _, doc in pairs]


class _FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.last_prompt = ""

    def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.reply


def test_cross_encoder_reranker_orders_by_model_score():
    candidates = [
        RetrievedChunk(
            chunk=Chunk("c1", "General overview text", "a.md", 0, 3),
            score=0.9,
            retriever="rrf",
            rank=1,
        ),
        RetrievedChunk(
            chunk=Chunk("c2", "Exact answer paragraph", "b.md", 1, 3),
            score=0.2,
            retriever="rrf",
            rank=2,
        ),
    ]
    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    ranked = reranker.rerank("find answer", candidates, top_k=2)
    assert [r.chunk.chunk_id for r in ranked] == ["c2", "c1"]
    assert ranked[0].retriever == "cross-encoder"
    assert ranked[0].rank == 1


def test_extract_citations_filters_invalid_and_duplicate_markers():
    chunks = [
        RetrievedChunk(
            chunk=Chunk("c1", "Chroma stores dense vectors.", "arch.md", 0, 4, {"page": 2}),
            score=0.9,
            retriever="rrf",
            rank=1,
        ),
        RetrievedChunk(
            chunk=Chunk("c2", "RRF merges rankings.", "arch.md", 1, 3),
            score=0.8,
            retriever="rrf",
            rank=2,
        ),
    ]
    answer = "Chroma stores vectors [1], merged with RRF [2]. Duplicate [1]. Hallucinated [99] and [0]."
    citations = extract_citations(answer, chunks)
    assert [c.index for c in citations] == [1, 2]
    assert citations[0].page == 2
    assert citations[1].chunk_id == "c2"


def test_end_to_end_ingest_and_answer_pipeline(tmp_path):
    store = FakeVectorStore()
    bm25 = BM25Index()
    bm25_path = tmp_path / "bm25.json"

    ingest = IngestionPipeline(
        chunker=TokenAwareChunker(chunk_size=50, chunk_overlap=10, use_tiktoken=False),
        vector_store=store,
        bm25_index=bm25,
        bm25_index_path=bm25_path,
    )
    res = ingest.ingest_documents(
        [
            Document(
                text="Phase 1 uses Chroma for dense retrieval and BM25 for sparse retrieval.",
                source="roadmap.md",
                metadata={"page": 1},
            ),
            Document(
                text="Phase 2 migrates vector storage from Chroma to Weaviate.",
                source="roadmap.md",
                metadata={"page": 2},
            ),
        ]
    )
    assert res.documents_loaded == 2
    assert res.chunks_indexed == 2
    assert bm25_path.exists()

    llm = _FakeLLM("Phase 2 migrates vector storage from Chroma to Weaviate [1].")
    rag = RAGPipeline(
        retriever=HybridRetriever(DenseRetriever(store), BM25Retriever(bm25)),
        reranker=PassThroughReranker(),
        generator=GeminiGenerator(model="fake-gemini", client=llm),
        rrf_top_k=5,
        rerank_top_k=2,
    )

    response = rag.answer("What is planned for Phase 2?")
    assert "Weaviate" in response.answer
    assert len(response.citations) == 1
    assert response.citations[0].source == "roadmap.md"
    assert "Question: What is planned for Phase 2?" in llm.last_prompt


def test_generator_handles_empty_context_without_calling_llm():
    llm = _FakeLLM("should not be called")
    gen = GeminiGenerator(model="fake-gemini", client=llm)
    response = gen.generate("Unknown?", [])
    assert response.citations == []
    assert llm.last_prompt == ""


def test_prompt_builder_formats_numbered_citations():
    chunks = [
        RetrievedChunk(
            chunk=Chunk("c1", "Grounded snippet", "doc.pdf", 0, 2, {"page": 4}),
            score=1.0,
            retriever="rrf",
            rank=1,
        )
    ]
    prompt = build_rag_prompt("What is here?", chunks)
    assert "[1] (doc.pdf, page 4)" in prompt
    assert "Grounded snippet" in prompt
