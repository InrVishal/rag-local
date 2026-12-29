# rag-local

[![tests](https://github.com/InrVishal/rag-local/actions/workflows/tests.yml/badge.svg)](https://github.com/InrVishal/rag-local/actions/workflows/tests.yml)

A fully local Retrieval-Augmented Generation app. Upload documents, index them into a local vector database, and chat with a locally hosted LLM — with inline citations, token streaming, and live indexing progress. **Nothing leaves your machine.**

![Uploading a document, asking a question, and opening the sources behind the answer](docs/demo.gif)

*A real, unedited run on a laptop with an RTX 4060, using Llama 3.1 8B and this repo's own [architecture document](docs/ARCHITECTURE.md). The network was needed only once, to download the models.*

> Built during my software development internship at C-DAC Hyderabad.

## Why it exists

Most RAG demos are a thin wrapper over a hosted API. This one runs end-to-end on your own hardware, so it works for documents you can't send to a third party — medical records, internal reports, anything confidential.

## Stack

| Layer | Choice |
|---|---|
| LLM runtime | Ollama (Llama 3.1 / Qwen / Gemma / Mistral) |
| Embeddings | SentenceTransformers — `BAAI/bge-base-en-v1.5` |
| Vector store | ChromaDB, behind a provider-agnostic port (FAISS/Qdrant pluggable) |
| OCR | Tesseract or PaddleOCR, auto-detected for scanned PDFs |
| Backend | FastAPI + Python 3.12, fully async, hexagonal (ports & adapters) |
| Frontend | Next.js App Router + TypeScript + Tailwind + React Query |

## Quickstart

```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.1        # first run only
# UI: http://localhost:3000   API: http://localhost:8000/docs
```

Without Docker: `make install`, then `make backend` and `make frontend` in two terminals.

## What's actually in here

- Loaders for PDF, DOCX, TXT and Markdown, with per-page text-density detection that falls back to OCR on scanned pages.
- A self-contained `RecursiveCharacterTextSplitter` — no LangChain dependency.
- Live ingestion progress over WebSocket + SSE.
- Similarity search with configurable top-k, metadata filtering, and a reranking abstraction.
- Deterministic prompt construction with inline citations, so every answer points at its source.
- Streaming answers with an expandable source viewer.
- Structured logging with request correlation; latency metrics at `/api/metrics`.

## Architecture

```
┌── frontend (Next.js) ──┐        ┌──────────── backend (FastAPI) ────────────┐
│ dashboard / upload /   │  HTTP  │ api → services → ports (embeddings, llm,  │
│ chat / documents /     │◀──────▶│ vectorstore, ocr, retrieval, chunking)    │
│ settings               │ SSE/WS │ adapters: Chroma · SentenceTransformers · │
└────────────────────────┘        │ Ollama · Tesseract/Paddle · SQLite        │
                                  └───────────────────────────────────────────┘
```

Every external dependency sits behind a port, so swapping Chroma for Qdrant or Ollama for vLLM is an adapter, not a rewrite. The seven design decisions behind this are written up in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Tests

```bash
cd backend && pytest        # 125 tests: real Chroma, mocked Ollama, fake embedder
make lint                   # ruff + mypy + eslint + tsc
```

## License

MIT
