import type {
  ChatResponse,
  DashboardResponse,
  DocumentListResponse,
  DocumentRecord,
  MetricsResponse,
  SettingsResponse,
  SettingsValues,
  UploadResponse,
} from "./types";

export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/api";
export const WS_URL = process.env.NEXT_PUBLIC_WS_URL ?? "ws://localhost:8000/api";

/** Error carrying the backend's structured error envelope. */
export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let code = "http_error";
    let message = res.statusText;
    try {
      const body = await res.json();
      code = body?.error?.code ?? code;
      message = body?.error?.message ?? message;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, code, message);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  // Documents
  listDocuments: () => request<DocumentListResponse>("/documents"),
  getDocument: (id: string) => request<DocumentRecord>(`/documents/${id}`),
  deleteDocument: (id: string) =>
    request<void>(`/documents/${id}`, { method: "DELETE" }),
  reindexDocument: (id: string) =>
    request<{ document_id: string; job_id: string }>(`/documents/${id}/reindex`, {
      method: "POST",
    }),

  async uploadDocument(file: File): Promise<UploadResponse> {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${API_URL}/documents/upload`, {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new ApiError(
        res.status,
        body?.error?.code ?? "upload_failed",
        body?.error?.message ?? "Upload failed",
      );
    }
    return (await res.json()) as UploadResponse;
  },

  // Dashboard / metrics
  dashboard: () => request<DashboardResponse>("/dashboard"),
  metrics: () => request<MetricsResponse>("/metrics"),
  rebuildEmbeddings: () =>
    request<{ document_count: number }>("/embeddings/rebuild", { method: "POST" }),

  // Chat (buffered)
  chat: (body: {
    question: string;
    conversation_id?: string;
    top_k?: number;
    document_ids?: string[];
  }) => request<ChatResponse>("/chat", { method: "POST", body: JSON.stringify(body) }),

  // Settings
  getSettings: () => request<SettingsResponse>("/settings"),
  updateSettings: (patch: Partial<SettingsValues>) =>
    request<SettingsResponse>("/settings", {
      method: "PUT",
      body: JSON.stringify(patch),
    }),
  listModels: () => request<{ models: string[] }>("/settings/models"),
};
