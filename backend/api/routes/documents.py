"""Document management endpoints: upload, list, get, delete, re-index, dashboard."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, File, UploadFile, status

from api.deps import ContainerDep, DocumentsServiceDep
from api.schemas import (
    DashboardResponse,
    DocumentListResponse,
    ReindexResponse,
    UploadResponse,
)
from core.exceptions import DocumentNotFoundError, DuplicateDocumentError, UploadTooLargeError
from core.logging import get_logger
from core.tasks import launch_background
from models.documents import DocumentRecord, DocumentStatus

router = APIRouter(tags=["documents"])
log = get_logger("api.documents")


def _new_job_id() -> str:
    return uuid.uuid4().hex[:16]


async def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload while enforcing the size limit (avoids buffering huge payloads)."""
    chunks: list[bytes] = []
    total = 0
    while data := await file.read(1024 * 1024):
        total += len(data)
        if total > max_bytes:
            raise UploadTooLargeError(
                f"File exceeds the maximum size of {max_bytes // (1024 * 1024)} MB.",
                details={"limit_bytes": max_bytes},
            )
        chunks.append(data)
    return b"".join(chunks)


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document and start background indexing",
)
async def upload_document(
    container: ContainerDep,
    file: UploadFile = File(...),
) -> UploadResponse:
    content = await _read_upload(file, container.settings.max_upload_size_bytes)
    validated = container.upload_validator.validate(
        filename=file.filename or "document", content=content
    )

    # Dedup: if these exact bytes are already indexed, reject the upload with a clear
    # error instead of storing the file again or re-embedding it.
    existing = await container.documents_repo.get_by_hash(validated.content_hash)
    if existing is not None:
        log.info(
            "upload.duplicate",
            document_id=existing.id,
            filename=validated.original_filename,
            content_hash=validated.content_hash,
        )
        raise DuplicateDocumentError(
            f"'{existing.filename}' is already indexed. Delete the existing document "
            f"first if you want to re-upload it.",
            details={
                "existing_document_id": existing.id,
                "existing_filename": existing.filename,
            },
        )

    stored = container.upload_validator.persist(validated, content)
    await container.documents_repo.create(
        document_id=stored.document_id,
        filename=stored.original_filename,
        stored_path=str(stored.stored_path),
        file_type=stored.file_type.value,
        size_bytes=stored.size_bytes,
        content_hash=stored.content_hash,
    )

    job_id = _new_job_id()
    launch_background(
        container.ingestion_service.ingest(
            document_id=stored.document_id,
            stored_path=str(stored.stored_path),
            filename=stored.original_filename,
            job_id=job_id,
        ),
        name=f"ingest:{stored.document_id}",
    )
    return UploadResponse(
        document_id=stored.document_id,
        job_id=job_id,
        filename=stored.original_filename,
        status=DocumentStatus.pending.value,
    )


@router.get("/documents", response_model=DocumentListResponse, summary="List all documents")
async def list_documents(service: DocumentsServiceDep) -> DocumentListResponse:
    documents = await service.list()
    return DocumentListResponse(documents=documents, count=len(documents))


@router.get(
    "/documents/{document_id}", response_model=DocumentRecord, summary="Get document metadata"
)
async def get_document(document_id: str, service: DocumentsServiceDep) -> DocumentRecord:
    return await service.get(document_id)


@router.delete(
    "/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a document"
)
async def delete_document(document_id: str, service: DocumentsServiceDep) -> None:
    await service.delete(document_id)


@router.post(
    "/documents/{document_id}/reindex",
    response_model=ReindexResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-index an existing document",
)
async def reindex_document(document_id: str, container: ContainerDep) -> ReindexResponse:
    record = await container.documents_repo.get(document_id)
    if record is None:
        raise DocumentNotFoundError("Document not found.", details={"document_id": document_id})
    stored_path = await container.documents_repo.get_stored_path(document_id)
    if not stored_path:
        raise DocumentNotFoundError(
            "Stored file for document is missing.", details={"document_id": document_id}
        )

    job_id = _new_job_id()
    launch_background(
        container.ingestion_service.ingest(
            document_id=document_id,
            stored_path=stored_path,
            filename=record.filename,
            job_id=job_id,
        ),
        name=f"reindex:{document_id}",
    )
    return ReindexResponse(document_id=document_id, job_id=job_id)


@router.get("/dashboard", response_model=DashboardResponse, summary="Dashboard statistics")
async def dashboard(service: DocumentsServiceDep, container: ContainerDep) -> DashboardResponse:
    stats = await service.dashboard()
    return DashboardResponse(**stats, llm_model=container.runtime.llm_model)
