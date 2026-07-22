"""Request/response schemas for the HTTP API (Pydantic v2)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from models.documents import DocumentRecord


class UploadResponse(BaseModel):
    document_id: str
    job_id: str
    filename: str
    status: str
    message: str = "Upload accepted; indexing started."


class ReindexResponse(BaseModel):
    document_id: str
    job_id: str
    message: str = "Re-indexing started."


class RebuildResponse(BaseModel):
    job_ids: dict[str, str] = Field(default_factory=dict, description="document_id → job_id")
    document_count: int
    message: str = "Rebuild started for all documents."


class DashboardResponse(BaseModel):
    document_count: int
    chunk_count: int
    vector_count: int
    embedding_model: str
    embedding_dimension: int
    llm_model: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentRecord]
    count: int


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    # Restrict retrieval to specific documents (empty/None = search everything).
    document_ids: list[str] | None = None


class BatchChatRequest(BaseModel):
    # Each question is retrieved and answered independently from the corpus.
    questions: list[str] = Field(min_length=1, max_length=20)
    top_k: int | None = Field(default=None, ge=1, le=50)
    # Restrict retrieval to specific documents (empty/None = search everything).
    document_ids: list[str] | None = None

    @field_validator("questions")
    @classmethod
    def _clean_questions(cls, value: list[str]) -> list[str]:
        cleaned = [q.strip() for q in value if q and q.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty question is required.")
        for q in cleaned:
            if len(q) > 8000:
                raise ValueError("Each question must be at most 8000 characters.")
        return cleaned


class MetricsResponse(BaseModel):
    counters: dict[str, int] = Field(default_factory=dict)
    latency_ms: dict[str, dict[str, float]] = Field(default_factory=dict)
