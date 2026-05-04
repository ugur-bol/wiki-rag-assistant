# Product Requirements Document (PRD)
## Wikipedia RAG Assistant

**Version:** 1.0  
**Date:** May 2026  
**Author:** AI Engineering Team

---

## 1. Product Overview

The **Wikipedia RAG Assistant** is a locally-hosted AI-powered question-answering system that provides grounded, citation-backed answers about famous people and places using data ingested from Wikipedia. The system runs entirely on the user's machine with no external API dependencies.

### 1.1 Problem Statement

Large Language Models (LLMs) suffer from hallucination — generating plausible but factually incorrect information. Users need a system that:

- Provides **verifiable** answers grounded in real source data.
- Runs **locally** without sending data to external services.
- Clearly indicates when it **doesn't know** an answer.

### 1.2 Solution

A Retrieval-Augmented Generation (RAG) pipeline that:

1. **Ingests** Wikipedia articles for 40 entities (20 people + 20 places).
2. **Stores** chunked content with metadata in a local vector database.
3. **Retrieves** the most relevant context for each user query.
4. **Generates** grounded answers using a local LLM, citing sources.

---

## 2. Target Users

| Persona | Description |
|---------|-------------|
| **Students** | Research famous historical figures and landmarks |
| **Educators** | Demonstrate RAG concepts with a working system |
| **Developers** | Learn local LLM deployment patterns |
| **Privacy-conscious users** | Need AI answers without cloud data transmission |

---

## 3. Functional Requirements

### 3.1 Data Ingestion (FR-1)

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-1.1 | Scrape full-text content from Wikipedia for 20 people and 20 places | P0 |
| FR-1.2 | Implement fixed-size chunking (1000 chars, 200 overlap) with sentence-boundary awareness | P0 |
| FR-1.3 | Track ingestion status in SQLite for resumability | P1 |
| FR-1.4 | Handle Wikipedia API timeouts with retry and exponential backoff | P1 |
| FR-1.5 | Support incremental re-ingestion (skip already-processed entities) | P1 |

### 3.2 Embedding & Storage (FR-2)

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-2.1 | Generate embeddings locally using `nomic-embed-text` via Ollama | P0 |
| FR-2.2 | Store embeddings in ChromaDB with cosine similarity | P0 |
| FR-2.3 | Use a single collection with metadata (type, source) for mixed queries | P0 |
| FR-2.4 | Persist the vector store to disk for reuse across sessions | P0 |

### 3.3 Retrieval & Routing (FR-3)

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-3.1 | Classify queries as person / place / both using keyword router | P0 |
| FR-3.2 | Apply metadata filters to ChromaDB queries for typed searches | P0 |
| FR-3.3 | Retrieve top-5 most relevant chunks per query | P0 |
| FR-3.4 | Support entity name detection for direct routing | P1 |

### 3.4 Generation (FR-4)

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-4.1 | Use `llama3.2:3b` via Ollama for answer generation | P0 |
| FR-4.2 | Ground answers strictly in retrieved context (system prompt) | P0 |
| FR-4.3 | Return "I don't know" for out-of-context questions | P0 |
| FR-4.4 | Include source citations in `[Source: Name]` format | P0 |
| FR-4.5 | Use low temperature (0.1) for factual consistency | P1 |

### 3.5 User Interface (FR-5)

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-5.1 | Streamlit chat interface with message history | P0 |
| FR-5.2 | Toggle to view retrieved context passages | P0 |
| FR-5.3 | Clear/Reset button for conversation | P0 |
| FR-5.4 | Service status indicators (Ollama, ChromaDB) | P1 |
| FR-5.5 | Example query buttons for quick testing | P1 |

---

## 4. Non-Functional Requirements

| ID | Requirement | Target |
|----|-------------|--------|
| NFR-1 | Query response time | < 30 seconds (dependent on local hardware) |
| NFR-2 | Ingestion throughput | 40 entities in < 15 minutes |
| NFR-3 | No external API calls | All processing local via Ollama |
| NFR-4 | Data persistence | Survive application restarts |
| NFR-5 | Error resilience | Graceful degradation on service failure |

---

## 5. Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Streamlit  │────▶│  RAG Engine  │────▶│    Ollama     │
│   (app.py)   │     │(rag_engine)  │     │  (LLM/Embed) │
└──────────────┘     └──────┬───────┘     └──────────────┘
                            │
                     ┌──────▼───────┐
                     │   ChromaDB   │
                     │ (Vector DB)  │
                     └──────────────┘
```

### Design Decision: Single Collection with Metadata

Using one ChromaDB collection with `type` and `source` metadata fields rather than separate collections for people/places. This enables:

- **Mixed queries** (comparing a person and a place) in a single vector search.
- **Reduced resource overhead** (one HNSW index instead of two).
- **Flexible filtering** via ChromaDB's `where` clause when type-specific precision is needed.

---

## 6. Data Schema

### 6.1 ChromaDB Document Metadata

```json
{
  "type": "person | place",
  "source": "Entity Name",
  "chunk_index": 0,
  "total_chunks": 25
}
```

### 6.2 SQLite Ingestion Log

| Column | Type | Description |
|--------|------|-------------|
| source_name | TEXT (PK) | Entity name |
| entity_type | TEXT | "person" or "place" |
| status | TEXT | "success", "failed", "pending" |
| chunk_count | INTEGER | Number of chunks stored |
| ingested_at | TIMESTAMP | Ingestion timestamp |
| error_message | TEXT | Error details if failed |

---

## 7. Success Metrics

| Metric | Target | Measurement |
|--------|--------|-------------|
| Hallucination rate | < 5% | Manual evaluation of 20 test queries |
| "I don't know" accuracy | > 95% | Test with out-of-domain questions |
| Retrieval relevance | > 80% | Top-5 chunks contain answer |
| User satisfaction | Positive | Qualitative feedback |

---

## 8. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Ollama service offline | Status check with clear error messages |
| Wikipedia API rate limiting | Exponential backoff, resumable ingestion |
| LLM hallucination despite prompting | Low temperature, strict system prompt, context-only grounding |
| Slow response on low-end hardware | Smaller model option (Phi3), chunking limits |

---

## 9. Future Enhancements

- **Hybrid search** (BM25 + vector) for improved retrieval.
- **Streaming responses** for better perceived latency.
- **User-defined entity lists** for custom knowledge bases.
- **Multi-language support** via multilingual embeddings.
- **Re-ranking** retrieved chunks with a cross-encoder.
