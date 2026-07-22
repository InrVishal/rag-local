# Architecture

`rag-local` is a fully local RAG system. It is split into a **FastAPI backend** and a
**Next.js frontend**. Every heavy dependency (LLM, embeddings, vector store, OCR)
runs on the host machine — no network calls to third-party inference APIs.

## High-level flow

```
┌──────────────┐   upload    ┌───────────────────────────────────────────────┐
│  Next.js UI  │ ──────────▶ │                  FastAPI backend                │
│ (App Router) │             │                                                 │
│              │  SSE/WS     │  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │
│  Dashboard   │ ◀────────── │  │ Loaders  │─▶│ Chunking │─▶│  Embeddings   │  │
│  Upload      │   progress  │  │ + OCR    │  │ + Norm.  │  │ (SentenceTf)  │  │
│  Chat        │             │  └──────────┘  └──────────┘  └───────┬───────┘  │
│  Documents   │             │                                      ▼          │
│  Settings    │             │  ┌──────────┐   ┌─────────────┐  ┌────────────┐ │
└──────────────┘             │  │  Ollama  │◀──│  Retrieval  │◀─│ VectorStore│ │
                             │  │  (LLM)   │   │ + Rerank    │  │ (ChromaDB) │ │
                             │  └────┬─────┘   └─────────────┘  └────────────┘ │
                             │       │ token stream                            │
                             └───────┼─────────────────────────────────────────┘
                                     ▼  SSE tokens + citations → UI
```

## Layered design (backend)

The backend follows a clean, dependency-inverted layout. Dependencies point
**inward**: `api` → `services` → domain ports (`embeddings`, `llm`,
`vectorstore`, …). Concrete adapters (ChromaDB, Ollama, SentenceTransformers)
implement abstract **ports** (Python `Protocol`/ABC) so they are swappable via
configuration.

| Layer          | Responsibility                                                        |
| -------------- | --------------------------------------------------------------------- |
| `api/`         | HTTP/WS routing, request/response schemas, dependency wiring          |
| `services/`    | Orchestration / use-cases (ingestion pipeline, chat pipeline)         |
| `repositories/`| Metadata persistence (SQLAlchemy) behind repository interfaces        |
| `vectorstore/` | Vector DB port + ChromaDB adapter (FAISS/Qdrant future adapters)      |
| `embeddings/`  | Embedding port + SentenceTransformers adapter                         |
| `llm/`         | LLM port + Ollama adapter (streaming)                                 |
| `ocr/`         | OCR port + Tesseract/PaddleOCR adapters + auto-detection              |
| `chunking/`    | Text normalization + splitters                                        |
| `retrieval/`   | Similarity search, metadata filtering, reranking port                 |
| `prompts/`     | Deterministic prompt construction                                     |
| `core/`        | Cross-cutting concerns: logging, exceptions, request context, DI      |
| `config/`      | Pydantic settings (env) + runtime settings                            |
| `models/`      | Pydantic domain models & ORM models                                   |

## Key architectural decisions

These decisions are made once, up front, because they affect every later module.

1. **Ports & Adapters (Hexagonal).** Each external capability is an abstract port.
   `VectorStore`, `EmbeddingModel`, `LLMClient`, `OCREngine`, `Reranker`, and
   `DocumentLoader` are all interfaces. The requirement "FAISS/Qdrant can be plugged
   in later without major refactoring" is satisfied by never letting service code
   import a concrete adapter — only the port. Adapters are selected in a small
   **factory/registry** driven by `Settings`.

2. **Dependency Injection via FastAPI `Depends` + a typed provider container.**
   No global singletons scattered across modules. Expensive resources (the embedding
   model, the Chroma client, the DB engine) are created once at startup, stored on
   `app.state`, and injected into request handlers. This keeps handlers testable
   (override providers in tests) and avoids re-loading models per request.

3. **Two configuration tiers.** `config/settings.py` holds **static/bootstrap**
   config from environment (`.env`) — paths, ports, model *defaults*. A separate
   **runtime settings** record (persisted via SQLAlchemy in Module 7) holds
   user-editable values from the Settings page (top-k, temperature, chunk size,
   selected model). Runtime values override env defaults. This split keeps secrets
   and infra out of the DB while letting users tune behavior live.

4. **Async-first, offload CPU work to a thread pool.** FastAPI endpoints are async.
   Blocking CPU-bound work (PyMuPDF parsing, OCR, embedding inference) runs via
   `anyio.to_thread.run_sync` / a bounded executor so the event loop is never
   blocked. Ingestion runs as a **background task** and reports progress over a
   pub/sub channel.

5. **Progress transport: SSE for streaming, WebSocket for progress.** Chat token
   streaming uses **Server-Sent Events** (`text/event-stream`) — one-directional,
   proxy-friendly, trivial to consume with the browser `EventSource`/fetch stream.
   Indexing progress uses a **WebSocket** channel keyed by `job_id` (also mirrored
   over SSE for simple clients). An in-process `ProgressBroker` decouples the
   pipeline from the transport.

6. **Structured logging with request correlation.** `structlog` emits JSON in
   production and pretty console logs in dev. A middleware attaches a `request_id`
   (and later `job_id`) to the log context so upload → index → retrieve → generate
   can be traced end-to-end. Latency metrics (embedding, retrieval, generation) are
   logged as structured fields and surfaced at `/api/metrics`.

7. **Typed domain errors → consistent HTTP envelope.** All internal failures raise
   subclasses of `RAGError`, each carrying an HTTP status and stable machine-readable
   `code`. A single exception handler renders them into a uniform JSON error body so
   the frontend always receives meaningful, structured messages.

## Ingestion pipeline (Module 7 orchestrates 1–6)

```
upload → validate → persist temp → detect type → extract text (loader/OCR)
       → normalize → chunk (+metadata) → embed (batched) → upsert to vector store
       → persist document metadata → mark complete
```

Each stage emits a `ProgressEvent(stage, pct, message)` to the broker.

## Directory layout

See the tree in the root `README.md`. Import root for the backend is the `backend/`
directory itself (run `uvicorn main:app` from there); packages are imported as
`config.*`, `core.*`, `services.*`, etc.
