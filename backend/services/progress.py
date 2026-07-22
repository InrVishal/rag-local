"""In-process progress pub/sub for live indexing updates.

Decouples the ingestion pipeline (publisher) from the transport (SSE/WebSocket
subscribers). Each indexing job has a ``job_id``; subscribers receive the last known
event immediately (so late joiners aren't stuck on a blank screen) followed by a live
stream. ``publish`` is synchronous and safe to schedule from a worker thread via
``loop.call_soon_threadsafe``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import StrEnum

from pydantic import BaseModel, Field

from core.logging import get_logger

log = get_logger("progress")


class IndexStage(StrEnum):
    uploading = "uploading"
    extracting = "extracting"
    ocr = "ocr"
    chunking = "chunking"
    embedding = "embedding"
    storing = "storing"
    completed = "completed"
    failed = "failed"


# Canonical progress percentage checkpoints per stage.
STAGE_PROGRESS: dict[IndexStage, int] = {
    IndexStage.uploading: 5,
    IndexStage.extracting: 20,
    IndexStage.ocr: 35,
    IndexStage.chunking: 50,
    IndexStage.embedding: 60,  # embedding reports finer-grained sub-progress up to 90
    IndexStage.storing: 95,
    IndexStage.completed: 100,
    IndexStage.failed: 100,
}


class ProgressEvent(BaseModel):
    job_id: str
    document_id: str
    stage: IndexStage
    progress: int = Field(ge=0, le=100)
    message: str = ""
    error: str | None = None

    @property
    def terminal(self) -> bool:
        return self.stage in (IndexStage.completed, IndexStage.failed)


class ProgressBroker:
    def __init__(self, queue_maxsize: int = 256) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[ProgressEvent]]] = {}
        self._last: dict[str, ProgressEvent] = {}
        self._maxsize = queue_maxsize

    def publish(self, event: ProgressEvent) -> None:
        """Deliver an event to all subscribers of its job. Sync (call from the loop
        thread, or via ``loop.call_soon_threadsafe`` from a worker thread)."""
        self._last[event.job_id] = event
        for queue in list(self._subscribers.get(event.job_id, set())):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:  # slow consumer; drop to avoid unbounded growth
                log.warning("progress.queue_full", job_id=event.job_id)

    def latest(self, job_id: str) -> ProgressEvent | None:
        return self._last.get(job_id)

    @asynccontextmanager
    async def subscribe(self, job_id: str) -> AsyncIterator[asyncio.Queue[ProgressEvent]]:
        queue: asyncio.Queue[ProgressEvent] = asyncio.Queue(maxsize=self._maxsize)
        self._subscribers.setdefault(job_id, set()).add(queue)
        # Replay the last known state so a late subscriber renders immediately.
        if (last := self._last.get(job_id)) is not None:
            queue.put_nowait(last)
        try:
            yield queue
        finally:
            subs = self._subscribers.get(job_id)
            if subs is not None:
                subs.discard(queue)
                if not subs:
                    self._subscribers.pop(job_id, None)

    async def stream(self, job_id: str) -> AsyncIterator[ProgressEvent]:
        """Yield events for a job until a terminal event is seen."""
        async with self.subscribe(job_id) as queue:
            while True:
                event = await queue.get()
                yield event
                if event.terminal:
                    return
