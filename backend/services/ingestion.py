"""Ingestion pipeline: extract → normalize/chunk → embed → store, with live progress.

CPU-bound stages (parsing, OCR, chunking, embedding) run in a worker thread via
``anyio.to_thread.run_sync`` so the event loop stays responsive. Progress events are
published to the :class:`ProgressBroker`; because embedding runs off-thread, its
fine-grained progress is marshalled back onto the loop with ``call_soon_threadsafe``.

Re-indexing and first-time indexing share the same path: the vector store's
``replace_document`` (delete-then-add) makes ingestion idempotent per document id.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import anyio

from chunking.chunker import DocumentChunker
from config.runtime import RuntimeConfig
from core.exceptions import DocumentParsingError, RAGError
from core.logging import get_logger
from embeddings.base import EmbeddingModel
from loaders.registry import LoaderRegistry
from models.documents import DocumentStatus
from repositories.documents import DocumentRepository
from services.metrics import MetricsRegistry
from services.progress import STAGE_PROGRESS, IndexStage, ProgressBroker, ProgressEvent
from vectorstore.base import VectorStore

log = get_logger("ingestion")

_EMBED_PROGRESS_SPAN = 30  # embedding occupies progress [60, 90]


class IngestionService:
    def __init__(
        self,
        *,
        loaders: LoaderRegistry,
        embedder: EmbeddingModel,
        vector_store: VectorStore,
        documents: DocumentRepository,
        broker: ProgressBroker,
        metrics: MetricsRegistry,
        runtime: RuntimeConfig,
    ) -> None:
        self._loaders = loaders
        self._embedder = embedder
        self._store = vector_store
        self._documents = documents
        self._broker = broker
        self._metrics = metrics
        self._runtime = runtime

    async def ingest(
        self, *, document_id: str, stored_path: str, filename: str, job_id: str
    ) -> None:
        """Run the full pipeline for one document. Intended to run as a background task."""
        loop = asyncio.get_running_loop()
        started = time.perf_counter()

        def emit(event: ProgressEvent) -> None:
            self._broker.publish(event)

        def stage_event(
            stage: IndexStage,
            *,
            message: str = "",
            progress: int | None = None,
            error: str | None = None,
        ) -> ProgressEvent:
            return ProgressEvent(
                job_id=job_id,
                document_id=document_id,
                stage=stage,
                progress=progress if progress is not None else STAGE_PROGRESS[stage],
                message=message,
                error=error,
            )

        try:
            await self._documents.update_status(document_id, DocumentStatus.processing)
            path = Path(stored_path)

            # -- extract (+ OCR if needed) -------------------------------------
            emit(stage_event(IndexStage.extracting, message="Extracting text…"))
            extracted = await anyio.to_thread.run_sync(self._load, path, filename)
            if extracted.ocr_used:
                emit(stage_event(IndexStage.ocr, message="Running OCR on scanned pages…"))
            if extracted.is_empty():
                raise DocumentParsingError(
                    "No extractable text found in the document (even after OCR).",
                    details={"filename": filename},
                )

            # -- chunk ----------------------------------------------------------
            emit(stage_event(IndexStage.chunking, message="Splitting into chunks…"))
            chunker = DocumentChunker(
                chunk_size=self._runtime.chunk_size, chunk_overlap=self._runtime.chunk_overlap
            )
            chunks = await anyio.to_thread.run_sync(
                lambda: chunker.chunk_document(extracted, document_id=document_id)
            )
            if not chunks:
                raise DocumentParsingError(
                    "Document produced no chunks.", details={"filename": filename}
                )

            # -- embed (batched, with sub-progress marshalled back to the loop) --
            emit(stage_event(IndexStage.embedding, message=f"Embedding {len(chunks)} chunks…"))
            embed_start = time.perf_counter()

            def on_progress(done: int, total: int) -> None:
                pct = min(
                    90,
                    STAGE_PROGRESS[IndexStage.embedding] + int(done / total * _EMBED_PROGRESS_SPAN),
                )
                loop.call_soon_threadsafe(
                    self._broker.publish,
                    stage_event(
                        IndexStage.embedding,
                        message=f"Embedded {done}/{total} chunks…",
                        progress=pct,
                    ),
                )

            texts = [c.text for c in chunks]
            embeddings = await anyio.to_thread.run_sync(
                lambda: self._embedder.embed_documents(texts, on_progress=on_progress)
            )
            self._metrics.observe_ms("embedding", (time.perf_counter() - embed_start) * 1000)

            # -- store ----------------------------------------------------------
            emit(stage_event(IndexStage.storing, message="Saving to vector database…"))
            await anyio.to_thread.run_sync(
                lambda: self._store.replace_document(document_id, chunks, embeddings)
            )

            await self._documents.set_index_result(
                document_id,
                page_count=extracted.page_count,
                chunk_count=len(chunks),
                ocr_used=extracted.ocr_used,
                embedding_model=self._embedder.model_name,
            )
            self._metrics.incr("documents_indexed")
            self._metrics.observe_ms("indexing_total", (time.perf_counter() - started) * 1000)
            emit(stage_event(IndexStage.completed, message="Completed"))
            log.info("ingestion.completed", document_id=document_id, chunks=len(chunks))

        except RAGError as exc:
            await self._fail(document_id, stage_event, exc.message)
        except Exception as exc:
            log.exception("ingestion.unexpected_error", document_id=document_id)
            await self._fail(document_id, stage_event, f"Unexpected error: {exc}")

    def _load(self, path: Path, filename: str):
        return self._loaders.load(path, filename=filename)

    async def _fail(self, document_id: str, stage_event, message: str) -> None:
        self._metrics.incr("indexing_errors")
        await self._documents.update_status(document_id, DocumentStatus.failed, error=message)
        self._broker.publish(stage_event(IndexStage.failed, message="Failed", error=message))
