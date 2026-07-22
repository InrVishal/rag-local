"""Document metadata repository.

Returns Pydantic :class:`DocumentRecord` value objects (never live ORM instances) so
callers are insulated from session/detachment concerns.
"""

from __future__ import annotations

from sqlalchemy import delete, func, select

from core.logging import get_logger
from models.db import DocumentORM
from models.documents import DocumentRecord, DocumentStatus
from repositories.database import Database

log = get_logger("repo.documents")


class DocumentRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(
        self,
        *,
        document_id: str,
        filename: str,
        stored_path: str,
        file_type: str,
        size_bytes: int,
        content_hash: str | None = None,
    ) -> DocumentRecord:
        async with self._db.session() as session:
            row = DocumentORM(
                id=document_id,
                filename=filename,
                stored_path=stored_path,
                file_type=file_type,
                size_bytes=size_bytes,
                content_hash=content_hash,
                status=DocumentStatus.pending.value,
            )
            session.add(row)
            await session.flush()
            return DocumentRecord.model_validate(row)

    async def get_by_hash(self, content_hash: str) -> DocumentRecord | None:
        """Return an existing document with the same content hash, if any.

        Used to short-circuit byte-identical re-uploads before storing or embedding them.
        """
        async with self._db.session() as session:
            row = (
                await session.execute(
                    select(DocumentORM)
                    .where(DocumentORM.content_hash == content_hash)
                    .order_by(DocumentORM.created_at.asc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            return DocumentRecord.model_validate(row) if row else None

    async def get(self, document_id: str) -> DocumentRecord | None:
        async with self._db.session() as session:
            row = await session.get(DocumentORM, document_id)
            return DocumentRecord.model_validate(row) if row else None

    async def get_stored_path(self, document_id: str) -> str | None:
        async with self._db.session() as session:
            row = await session.get(DocumentORM, document_id)
            return row.stored_path if row else None

    async def list(self) -> list[DocumentRecord]:
        async with self._db.session() as session:
            rows = (
                (await session.execute(select(DocumentORM).order_by(DocumentORM.created_at.desc())))
                .scalars()
                .all()
            )
            return [DocumentRecord.model_validate(r) for r in rows]

    async def update_status(
        self, document_id: str, status: DocumentStatus, *, error: str | None = None
    ) -> None:
        async with self._db.session() as session:
            row = await session.get(DocumentORM, document_id)
            if row is None:
                return
            row.status = status.value
            row.error = error
            await session.flush()

    async def set_index_result(
        self,
        document_id: str,
        *,
        page_count: int,
        chunk_count: int,
        ocr_used: bool,
        embedding_model: str,
    ) -> None:
        async with self._db.session() as session:
            row = await session.get(DocumentORM, document_id)
            if row is None:
                return
            row.page_count = page_count
            row.chunk_count = chunk_count
            row.ocr_used = ocr_used
            row.embedding_model = embedding_model
            row.status = DocumentStatus.completed.value
            row.error = None
            await session.flush()

    async def delete(self, document_id: str) -> bool:
        async with self._db.session() as session:
            result = await session.execute(delete(DocumentORM).where(DocumentORM.id == document_id))
            return (result.rowcount or 0) > 0

    async def stats(self) -> tuple[int, int]:
        """Return (document_count, total_chunk_count)."""
        async with self._db.session() as session:
            doc_count = await session.scalar(select(func.count()).select_from(DocumentORM)) or 0
            chunk_total = await session.scalar(
                select(func.coalesce(func.sum(DocumentORM.chunk_count), 0))
            )
            return int(doc_count), int(chunk_total or 0)
