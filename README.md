# production-rag-system

Retrieval-augmented generation pipeline with hybrid search, reranking, and citations.

## Problem and purpose

Plain LLM answers can miss relevant context or make claims that are hard to verify. This project answers questions from documents and shows where each answer came from using citations.

## Status

Planned (no code pushed yet). All features below are currently **Planned** until working code is added to this repository. Migration from Chroma to Weaviate is planned for Phase 2.

## Features

| Feature | Status |
| --- | --- |
| Token-aware chunking | Planned |
| Chroma ingestion with citation metadata | Planned |
| BM25 sparse indexing | Planned |
| Dense retrieval | Planned |
| Reciprocal Rank Fusion | Planned |
| Cross-encoder reranking | Planned |
| Answer generation with Gemini | Planned |
| Migration from Chroma to Weaviate (Phase 2) | Planned |

## Tech stack

*Planned stack (will be updated to reflect only what the code actually uses once pushed):*

- Python
- LangChain / LangGraph
- Chroma
- Weaviate (Phase 2)
- Gemini

## Architecture

```mermaid
flowchart TD
    Docs["Documents"] --> Chunk["Token-aware chunking"]
    Chunk --> Chroma["Chroma index (dense)"]
    Chunk --> BM25["BM25 index (sparse)"]

    Query["User query"] --> DenseRet["Dense retrieval"]
    Query --> SparseRet["BM25 retrieval"]
    Chroma --> DenseRet
    BM25 --> SparseRet

    DenseRet --> RRF["Reciprocal Rank Fusion"]
    SparseRet --> RRF
    RRF --> Rerank["Cross-encoder reranking"]
    Rerank --> Gen["Gemini generation"]
    Gen --> Answer["Answer with citations"]
```

## Planned structure

```text
production-rag-system/
├── src/
│   ├── ingestion/
│   ├── retrieval/
│   ├── reranking/
│   └── generation/
├── data/
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```

## How to run

Coming soon.

## Roadmap

1. Add the Python ingestion pipeline (token-aware chunking, Chroma metadata, BM25 index).
2. Implement hybrid retrieval, Reciprocal Rank Fusion, cross-encoder reranking, and Gemini generation with citations.
3. Add `.env.example`, dependency list, tests, and setup instructions.
4. Phase 2: Migrate vector storage from Chroma to Weaviate.
