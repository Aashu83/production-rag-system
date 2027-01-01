# production-rag-system

Retrieval-augmented generation pipeline with hybrid search, reranking, and citations.

## Problem and purpose

Plain LLM answers can miss relevant context or make claims that are hard to verify. This project answers questions from documents and shows where each answer came from using validated inline citations.

## Status

**Phase 1 implemented** (core modular pipeline + offline unit and integration tests). Phase 2 (Weaviate vector store migration) remains planned behind the `VectorStore` protocol.

## Features

| Feature | Status |
| --- | --- |
| Token-aware chunking (`tiktoken` with offline fallback) | Implemented |
| Chroma ingestion with citation metadata (`VectorStore` protocol) | Implemented |
| BM25 sparse indexing with safe JSON persistence | Implemented |
| Dense retrieval | Implemented |
| Reciprocal Rank Fusion (RRF) | Implemented |
| Cross-encoder reranking (lazy-loaded `sentence-transformers`) | Implemented |
| Answer generation with Gemini (`google-genai`) & citation validation | Implemented |
| Migration from Chroma to Weaviate (Phase 2) | Planned |

## Tech stack

- Python 3.10+
- Chroma (`chromadb`) — dense vector store (Phase 1)
- `rank-bm25` — sparse lexical search (with exact Okapi BM25 fallback)
- `tiktoken` — token-aware chunking (`cl100k_base`)
- `sentence-transformers` — cross-encoder reranking
- Google Gemini (`google-genai`) — grounded generation
- `pypdf` — optional PDF loading
- `pytest` — automated test suite
- Weaviate — planned for Phase 2

## Architecture

```mermaid
flowchart TD
    Docs["Documents (.txt/.md/.pdf)"] --> Chunk["Token-aware chunking"]
    Chunk --> Chroma["Chroma index (dense)"]
    Chunk --> BM25["BM25 index (sparse, JSON)"]

    Query["User query"] --> DenseRet["Dense retrieval"]
    Query --> SparseRet["BM25 retrieval"]
    Chroma --> DenseRet
    BM25 --> SparseRet

    DenseRet --> RRF["Reciprocal Rank Fusion"]
    SparseRet --> RRF
    RRF --> Rerank["Cross-encoder reranking"]
    Rerank --> Gen["Gemini generation"]
    Gen --> Answer["Answer with validated citations"]
```

## Project structure

```text
production-rag-system/
├── src/
│   ├── config.py
│   ├── models.py
│   ├── pipeline.py
│   ├── ingestion/
│   │   ├── loaders.py
│   │   ├── chunker.py
│   │   ├── vector_store.py
│   │   ├── bm25_index.py
│   │   └── pipeline.py
│   ├── retrieval/
│   │   ├── dense.py
│   │   ├── sparse.py
│   │   ├── rrf.py
│   │   └── hybrid.py
│   ├── reranking/
│   │   └── reranker.py
│   └── generation/
│       ├── prompt.py
│       └── generator.py
├── data/
│   └── .gitkeep
├── tests/
├── .env.example
├── pyproject.toml
├── requirements.txt
└── README.md
```

## How to run

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Set GEMINI_API_KEY in .env

# 3. Ingest documents into Chroma + BM25
python -m src.pipeline ingest ./data

# 4. Ask a question (add --no-rerank to skip cross-encoder loading)
python -m src.pipeline ask "How does hybrid search combine dense and sparse scores?"
```

## Running tests

Tests run completely offline using an in-memory `VectorStore` implementation and mock LLM/reranker doubles:

```bash
pytest
```

## Roadmap

1. ~~Add the Python ingestion pipeline (token-aware chunking, Chroma metadata, BM25 index).~~ ✅
2. ~~Implement hybrid retrieval, Reciprocal Rank Fusion, cross-encoder reranking, and Gemini generation with citations.~~ ✅
3. ~~Add `.env.example`, dependency list, tests, and setup instructions.~~ ✅
4. Phase 2: Implement a `WeaviateVectorStore` conforming to `src.ingestion.vector_store.VectorStore`.
5. Phase 3: Add retrieval evaluation metrics (Recall@k, MRR, NDCG) over a benchmark QA set.
