"""Live indexing-progress endpoints: WebSocket (primary) and SSE (fallback)."""

from __future__ import annotations

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sse_starlette.sse import EventSourceResponse

from api.deps import BrokerDep
from core.logging import get_logger

router = APIRouter(tags=["indexing"])
log = get_logger("api.indexing")


@router.websocket("/index/progress/{job_id}")
async def index_progress_ws(websocket: WebSocket, job_id: str) -> None:
    """Push progress events for an indexing job until it reaches a terminal state."""
    await websocket.accept()
    broker = websocket.app.state.container.broker
    try:
        async for event in broker.stream(job_id):
            await websocket.send_json(event.model_dump(mode="json"))
        await websocket.close()
    except WebSocketDisconnect:
        log.info("index_progress_ws.disconnected", job_id=job_id)


@router.get("/index/progress/{job_id}/sse", summary="Indexing progress via Server-Sent Events")
async def index_progress_sse(job_id: str, broker: BrokerDep) -> EventSourceResponse:
    async def event_source():
        async for event in broker.stream(job_id):
            yield {"event": event.stage.value, "data": json.dumps(event.model_dump(mode="json"))}

    return EventSourceResponse(event_source())
