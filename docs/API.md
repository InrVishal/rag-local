# API Reference

Base URL: `http://localhost:8000/api`. Interactive docs (OpenAPI/Swagger) are served at
`http://localhost:8000/docs`. Every error uses a uniform envelope:

```json
{ "error": { "code": "document_not_found", "message": "…", "details": {}, "request_id": "…" } }
```

## Health

| Method | Path             | Description                                  |
| ------ | ---------------- | -------------------------------------------- |
| GET    | `/health`        | Liveness probe                               |
| GET    | `/health/ready`  | Readiness — aggregates Ollama/Chroma/embed   |

## Documents

| Method | Path                              | Description                                   |
| ------ | --------------------------------- | --------------------------------------------- |
| POST   | `/documents/upload`               | Multipart upload; starts background indexing  |
| GET    | `/documents`                      | List all documents                            |
| GET    | `/documents/{id}`                 | Get one document's metadata                   |
| DELETE | `/documents/{id}`                 | Delete document (row + vectors + file)        |
| POST   | `/documents/{id}/reindex`         | Re-run the pipeline for a document            |
| GET    | `/dashboard`                      | Aggregate counts + model info                 |

**`POST /documents/upload`** → `202 Accepted`

```json
{ "document_id": "…", "job_id": "…", "filename": "report.pdf", "status": "pending" }
```

Validation: extension allow-list, size limit, and content-signature (magic-byte) check.

## Indexing progress

| Transport | Path                                   | Description                        |
| --------- | -------------------------------------- | ---------------------------------- |
| WebSocket | `/index/progress/{job_id}`             | Live progress events until done    |
| SSE       | `/index/progress/{job_id}/sse`         | Same stream over Server-Sent Events|

Event shape:

```json
{ "job_id": "…", "document_id": "…", "stage": "embedding", "progress": 72, "message": "Embedded 120/166 chunks…", "error": null }
```

Stages: `uploading → extracting → ocr → chunking → embedding → storing → completed` (or `failed`).

## Chat

| Method    | Path            | Description                                  |
| --------- | --------------- | -------------------------------------------- |
| POST      | `/chat`         | Buffered answer with citations               |
| POST      | `/chat/stream`  | Token stream over Server-Sent Events         |
| WebSocket | `/chat/ws`      | Token stream over WebSocket                  |

Request body:

```json
{ "question": "…", "conversation_id": "conv-abc", "top_k": 5, "document_ids": ["…"] }
```

SSE events: `citations` (sources + retrieval latency) → `token`* → `done` (full answer + generation latency), or `error`.

## Settings & metrics

| Method | Path                | Description                          |
| ------ | ------------------- | ------------------------------------ |
| GET    | `/settings`         | Effective runtime settings           |
| PUT    | `/settings`         | Update user-editable settings        |
| GET    | `/settings/models`  | List models available in Ollama      |
| GET    | `/metrics`          | Counters + latency summaries         |
| POST   | `/embeddings/rebuild` | Re-embed & re-index all documents  |
