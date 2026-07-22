# rag-local

A **production-grade, fully local Retrieval-Augmented Generation (RAG) application**.
Upload documents, index them into a local vector database, and chat with a locally
hosted LLM — with citations, token streaming, and live indexing progress.
**Nothing leaves your machine.**

- **LLM runtime:** [Ollama](https://ollama.com) — Llama 3.1 / Qwen / Gemma / Mistral
- **Embeddings:** [SentenceTransformers](https://www.sbert.net) — `BAAI/bge-base-en-v1.5` (configurable)
- **Vector store:** [ChromaDB](https://www.trychroma.com) behind a provider-agnostic port (FAISS/Qdrant pluggable)
- **OCR:** Tesseract or PaddleOCR — auto-detected for scanned PDFs
- **Backend:** FastAPI + Python 3.12, fully async, hexagonal (ports & adapters) architecture
- **Frontend:** Next.js (App Router) + TypeScript + Tailwind + React Query + Zustand + RHF + Zod

## Features

- Loaders for **PDF, DOCX, TXT, Markdown** (extensible to HTML/CSV/PPTX).
- Automatic OCR fallback for scanned pages (per-page text-density detection).
- Text normalization (page numbers, headers/footers, unicode, reflow) + a self-contained
  `RecursiveCharacterTextSplitter` (no LangChain).
- Local batched embeddings with **live ingestion progress** (WebSocket + SSE).
- Similarity search with configurable **top-k**, metadata filtering, and a
  **reranking abstraction** (cross-encoder optional). Hybrid search is future-ready.
- Deterministic prompt construction (system + context + history + question) with
  **inline citations**.
- **Streaming** answers (SSE) with markdown, syntax highlighting, and an expandable
  source viewer.
- Structured logging with request correlation; latency metrics at `/api/metrics`.
- Typed error taxonomy → consistent JSON error envelope for the UI.
- Full test suite (**105 backend tests**, ruff + black clean) and a build-verified frontend.
- Docker Compose (Ollama + backend + frontend), Makefile, setup scripts, pre-commit hooks.

## Architecture

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the design and the seven key
decisions. API reference: [`docs/API.md`](docs/API.md).

```
┌── frontend (Next.js) ──┐        ┌──────────── backend (FastAPI) ────────────┐
│ dashboard / upload /   │  HTTP  │ api → services → ports (embeddings, llm,   │
│ chat / documents /     │◀──────▶│ vectorstore, ocr, retrieval, chunking)     │
│ settings               │ SSE/WS │ adapters: Chroma · SentenceTransformers ·  │
└────────────────────────┘        │ Ollama · Tesseract/Paddle · SQLite         │
                                   └────────────────────────────────────────────┘
```

## Prerequisites

- **Python 3.12+** (3.12 recommended for the widest ML-wheel coverage)
- **Node.js 20+**
- **Ollama** installed and running (`ollama serve`), with at least one model pulled
- (Optional) **Tesseract** on your PATH for OCR of scanned PDFs

## Quickstart (local, without Docker)

```bash
# 0. Pull a model into Ollama
ollama pull llama3.1

# 1. Backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp ../.env.example .env
uvicorn main:app --reload --port 8000                  # http://localhost:8000/docs

# 2. Frontend (new terminal)
cd frontend
cp .env.local.example .env.local
npm install
npm run dev                                            # http://localhost:3000
```

Or use the setup scripts: `./scripts/setup.sh` (bash) or `./scripts/setup.ps1` (PowerShell).

## Quickstart (Docker Compose)

```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.1        # first run only
# UI: http://localhost:3000   API: http://localhost:8000/docs
```

## Common tasks (`make help`)

| Command             | Description                                   |
| ------------------- | --------------------------------------------- |
| `make install`      | Install backend + frontend dependencies       |
| `make backend`      | Run the backend with reload                    |
| `make frontend`     | Run the frontend dev server                    |
| `make test`         | Run backend tests with coverage                |
| `make lint`         | Ruff + mypy + eslint + tsc                     |
| `make format`       | black + ruff + prettier                        |
| `make docker-up`    | Start the full stack in Docker                 |

## Testing

```bash
cd backend && pytest              # 105 tests; real Chroma, mocked Ollama, fake embedder
RUN_MODEL_TESTS=1 pytest          # also run the real SentenceTransformers test (downloads)
```

## Project structure

```
rag-local/
├── backend/
│   ├── api/            # routers, schemas, DI providers, error handlers
│   ├── core/           # logging, exceptions, middleware, DI container, tasks
│   ├── config/         # Pydantic settings (env) + runtime config
│   ├── loaders/        # PDF/DOCX/TXT/MD loaders + registry
│   ├── ocr/            # OCR port + Tesseract/PaddleOCR adapters + factory
│   ├── chunking/       # normalizer + RecursiveCharacterTextSplitter + chunker
│   ├── embeddings/     # embedding port + SentenceTransformers adapter
│   ├── vectorstore/    # vector store port + ChromaDB adapter
│   ├── retrieval/      # retriever + reranking abstraction
│   ├── prompts/        # deterministic prompt construction
│   ├── llm/            # LLM port + Ollama streaming adapter
│   ├── repositories/   # SQLAlchemy async DB + document/settings repos
│   ├── services/       # ingestion, chat, documents, settings, progress, metrics
│   ├── models/         # domain + ORM + API models
│   ├── tests/          # unit + integration tests
│   └── main.py         # app factory + lifespan
├── frontend/           # Next.js App Router app (5 pages)
├── docker/             # backend + frontend Dockerfiles
├── docs/               # ARCHITECTURE.md, API.md
├── scripts/            # setup + model-pull scripts
├── docker-compose.yml
├── Makefile
└── .env.example
```

## Notes on the local dev environment

This repo was developed and tested on **Python 3.14** (all heavy deps — PyMuPDF,
sentence-transformers/torch, chromadb — install and pass tests there). The Docker image
pins **Python 3.12** for maximum wheel compatibility. Either works.

## License

MIT
