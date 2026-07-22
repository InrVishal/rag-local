"""High-level document operations: listing, retrieval, deletion, and dashboard stats.

Coordinates the metadata repository and the vector store so a delete removes *both* the
DB row and the associated vectors (and the stored upload file).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio

from core.exceptions import DocumentNotFoundError
from core.logging import get_logger
from embeddings.base import EmbeddingModel
from models.documents import DocumentRecord
from repositories.documents import DocumentRepository
from vectorstore.base import VectorStore

log = get_logger("documents")


class DocumentsService:
    def __init__(
        self,
        *,
        documents: DocumentRepository,
        vector_store: VectorStore,
        embedder: EmbeddingModel,
    ) -> None:
        self._documents = documents
        self._store = vector_store
        self._embedder = embedder

    async def list(self) -> list[DocumentRecord]:
        return await self._documents.list()

    async def get(self, document_id: str) -> DocumentRecord:
        record = await self._documents.get(document_id)
        if record is None:
            raise DocumentNotFoundError("Document not found.", details={"document_id": document_id})
        return record

    async def delete(self, document_id: str) -> None:
        record = await self.get(document_id)  # 404s if missing
        stored_path = await self._documents.get_stored_path(document_id)

        await anyio.to_thread.run_sync(lambda: self._store.delete_document(document_id))
        await self._documents.delete(document_id)
        if stored_path:
            Path(stored_path).unlink(missing_ok=True)
        log.info("document.deleted", document_id=document_id, filename=record.filename)

    async def dashboard(self) -> dict[str, Any]:
        doc_count, chunk_total = await self._documents.stats()
        vector_count = await anyio.to_thread.run_sync(self._store.count)
        return {
            "document_count": doc_count,
            "chunk_count": chunk_total,
            "vector_count": vector_count,
            "embedding_model": self._embedder.model_name,
            "embedding_dimension": self._embedder.dimension,
        }
