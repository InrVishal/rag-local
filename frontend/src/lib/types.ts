/** Shared API types mirroring the backend Pydantic schemas. */

export type DocumentStatus =
  | "pending"
  | "processing"
  | "indexing"
  | "completed"
  | "failed";

export interface DocumentRecord {
  id: string;
  filename: string;
  file_type: string;
  size_bytes: number;
  status: DocumentStatus;
  error: string | null;
  page_count: number;
  chunk_count: number;
  ocr_used: boolean;
  embedding_model: string | null;
  created_at: string;
  updated_at: string;
}

export interface DocumentListResponse {
  documents: DocumentRecord[];
  count: number;
}

export interface UploadResponse {
  document_id: string;
  job_id: string;
  filename: string;
  status: DocumentStatus;
  message: string;
}

export interface DashboardResponse {
  document_count: number;
  chunk_count: number;
  vector_count: number;
  embedding_model: string;
  embedding_dimension: number;
  llm_model: string;
}

export interface Citation {
  index: number;
  document_id: string;
  filename: string;
  page_number: number;
  chunk_number: number;
  score: number;
  snippet: string;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  conversation_id: string | null;
  retrieval_latency_ms: number;
  generation_latency_ms: number;
}

export type IndexStage =
  | "uploading"
  | "extracting"
  | "ocr"
  | "chunking"
  | "embedding"
  | "storing"
  | "completed"
  | "failed";

export interface ProgressEvent {
  job_id: string;
  document_id: string;
  stage: IndexStage;
  progress: number;
  message: string;
  error: string | null;
}

export interface SettingsValues {
  llm_model: string;
  temperature: number;
  max_tokens: number;
  top_k: number;
  fetch_k: number;
  chunk_size: number;
  chunk_overlap: number;
  embedding_model: string;
  ollama_base_url: string;
}

export interface SettingsResponse {
  values: SettingsValues;
  requires_restart: Record<string, boolean>;
}

export interface MetricsResponse {
  counters: Record<string, number>;
  latency_ms: Record<string, Record<string, number>>;
}

export interface ApiErrorBody {
  error: { code: string; message: string; details?: unknown; request_id?: string };
}
