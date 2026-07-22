"""Typed domain exceptions and their HTTP mapping.

Every recoverable failure in the system raises a subclass of :class:`RAGError`. Each
carries a stable, machine-readable ``code`` and an HTTP ``status_code`` so a single
exception handler can render a consistent JSON envelope for the frontend:

    {"error": {"code": "ocr_failed", "message": "...", "details": {...}}}

Keeping the taxonomy here (rather than raising ``HTTPException`` deep in services) keeps
the domain layer transport-agnostic and the error contract centralized.
"""

from __future__ import annotations

from typing import Any


class RAGError(Exception):
    """Base class for all domain errors.

    Attributes:
        message: Human-readable message safe to show the user.
        code: Stable machine-readable identifier for the frontend to switch on.
        status_code: HTTP status the API handler should return.
        details: Optional structured context (never include secrets/PII).
    """

    code: str = "internal_error"
    status_code: int = 500

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


# -- 4xx: client / input errors ---------------------------------------------------


class ValidationError(RAGError):
    code = "validation_error"
    status_code = 422


class UnsupportedDocumentError(RAGError):
    code = "unsupported_document"
    status_code = 415


class UploadTooLargeError(RAGError):
    code = "upload_too_large"
    status_code = 413


class DocumentNotFoundError(RAGError):
    code = "document_not_found"
    status_code = 404


class DuplicateDocumentError(RAGError):
    """Raised when an upload's content matches an already-indexed document."""

    code = "duplicate_document"
    status_code = 409


class ResourceNotFoundError(RAGError):
    code = "not_found"
    status_code = 404


# -- 5xx / 4xx: processing failures -----------------------------------------------


class DocumentParsingError(RAGError):
    code = "document_parse_failed"
    status_code = 422


class OCRProcessingError(RAGError):
    code = "ocr_failed"
    status_code = 422


class ChunkingError(RAGError):
    code = "chunking_failed"
    status_code = 500


class EmbeddingError(RAGError):
    code = "embedding_failed"
    status_code = 500


class VectorStoreError(RAGError):
    code = "vector_store_error"
    status_code = 500


class RetrievalError(RAGError):
    code = "retrieval_failed"
    status_code = 500


# -- 5xx: upstream LLM errors ------------------------------------------------------


class LLMError(RAGError):
    code = "llm_error"
    status_code = 502


class LLMUnavailableError(LLMError):
    code = "llm_unavailable"
    status_code = 503


class LLMTimeoutError(LLMError):
    code = "llm_timeout"
    status_code = 504


class ConfigurationError(RAGError):
    code = "configuration_error"
    status_code = 500
