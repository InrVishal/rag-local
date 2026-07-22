"""Chat endpoints: buffered POST, SSE token stream, and a WebSocket alternative."""

from __future__ import annotations

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sse_starlette.sse import EventSourceResponse

from api.deps import ChatServiceDep, get_chat_service
from api.schemas import BatchChatRequest, ChatRequest
from core.logging import get_logger
from services.chat import BatchChatResponse, ChatResponse, ChatService
from vectorstore.base import MetadataFilter

router = APIRouter(tags=["chat"])
log = get_logger("api.chat")


def _build_filter(document_ids: list[str] | None) -> MetadataFilter | None:
    if not document_ids:
        return None
    if len(document_ids) == 1:
        return {"document_id": document_ids[0]}
    return {"document_id": {"$in": document_ids}}


@router.post("/chat", response_model=ChatResponse, summary="Ask a question (buffered answer)")
async def chat(request: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    return await service.answer(
        request.question,
        conversation_id=request.conversation_id,
        top_k=request.top_k,
        filters=_build_filter(request.document_ids),
    )


@router.post(
    "/chat/batch",
    response_model=BatchChatResponse,
    summary="Ask several questions at once, each answered independently from the corpus",
)
async def chat_batch(request: BatchChatRequest, service: ChatServiceDep) -> BatchChatResponse:
    return await service.answer_batch(
        request.questions,
        top_k=request.top_k,
        filters=_build_filter(request.document_ids),
    )


@router.post("/chat/stream", summary="Ask a question (Server-Sent Events token stream)")
async def chat_stream(request: ChatRequest, service: ChatServiceDep) -> EventSourceResponse:
    filters = _build_filter(request.document_ids)

    async def event_source():
        async for event in service.stream(
            request.question,
            conversation_id=request.conversation_id,
            top_k=request.top_k,
            filters=filters,
        ):
            yield {"event": event.type.value, "data": json.dumps(event.data)}

    return EventSourceResponse(event_source())


@router.websocket("/chat/ws")
async def chat_ws(websocket: WebSocket) -> None:
    """WebSocket streaming: client sends a JSON ChatRequest, server streams JSON events."""
    await websocket.accept()
    service: ChatService = get_chat_service(get_container_from_ws(websocket))
    try:
        payload = await websocket.receive_json()
        request = ChatRequest.model_validate(payload)
        async for event in service.stream(
            request.question,
            conversation_id=request.conversation_id,
            top_k=request.top_k,
            filters=_build_filter(request.document_ids),
        ):
            await websocket.send_json({"type": event.type.value, "data": event.data})
        await websocket.close()
    except WebSocketDisconnect:
        log.info("chat_ws.disconnected")
    except Exception as exc:
        log.warning("chat_ws.error", error=str(exc))
        await websocket.send_json({"type": "error", "data": {"message": str(exc)}})
        await websocket.close(code=1011)


def get_container_from_ws(websocket: WebSocket):
    return websocket.app.state.container
