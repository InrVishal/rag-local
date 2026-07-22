"""Metrics + embeddings-rebuild endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, status

from api.deps import ContainerDep, MetricsDep
from api.schemas import MetricsResponse, RebuildResponse
from core.logging import get_logger
from core.tasks import launch_background
from models.documents import DocumentStatus

router = APIRouter(tags=["metrics"])
log = get_logger("api.metrics")


@router.get("/metrics", response_model=MetricsResponse, summary="Runtime metrics snapshot")
async def get_metrics(metrics: MetricsDep) -> MetricsResponse:
    return MetricsResponse(**metrics.snapshot())


@router.post(
    "/embeddings/rebuild",
    response_model=RebuildResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-embed and re-index every document (e.g. after changing the embedding model)",
)
async def rebuild_embeddings(container: ContainerDep) -> RebuildResponse:
    documents = await container.documents_repo.list()
    job_ids: dict[str, str] = {}
    for doc in documents:
        stored_path = await container.documents_repo.get_stored_path(doc.id)
        if not stored_path:
            continue
        job_id = uuid.uuid4().hex[:16]
        job_ids[doc.id] = job_id
        await container.documents_repo.update_status(doc.id, DocumentStatus.pending)
        launch_background(
            container.ingestion_service.ingest(
                document_id=doc.id,
                stored_path=stored_path,
                filename=doc.filename,
                job_id=job_id,
            ),
            name=f"rebuild:{doc.id}",
        )
    return RebuildResponse(job_ids=job_ids, document_count=len(job_ids))
