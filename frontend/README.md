# rag-local — frontend

Next.js (App Router) + TypeScript + Tailwind + React Query + Zustand + React Hook Form + Zod.

## Develop

```bash
cd frontend
cp .env.local.example .env.local   # point NEXT_PUBLIC_API_URL at the backend
npm install
npm run dev                         # http://localhost:3000
```

The backend must be running (default `http://localhost:8000`). See the root README.

## Pages

| Route         | Purpose                                                                 |
| ------------- | ----------------------------------------------------------------------- |
| `/`           | Dashboard — document/chunk/vector counts, models, latency metrics       |
| `/upload`     | Drag-and-drop upload with live per-file indexing progress (WebSocket)   |
| `/chat`       | Streaming chat (SSE) with markdown, syntax highlighting, and citations  |
| `/documents`  | Document table — delete, re-index, view metadata                        |
| `/settings`   | Configure Ollama URL, models, chunking, retrieval (persisted)           |

## Architecture notes

- **Data fetching:** React Query (`src/lib/hooks.ts`) over a typed client (`src/lib/api.ts`).
- **Streaming:** chat tokens via a manual SSE parser over `fetch` (`src/lib/streaming.ts`,
  because `EventSource` cannot POST a body); indexing progress via WebSocket.
- **State:** Zustand store for the current conversation (`src/store/chat-store.ts`).
- **Forms:** React Hook Form + Zod resolver on the Settings page.
- **UI:** self-contained shadcn-style primitives in `src/components/ui`.
