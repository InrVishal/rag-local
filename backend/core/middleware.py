"""ASGI middleware for request correlation and access logging."""

from __future__ import annotations

import time

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from core.context import new_request_id, set_request_id
from core.logging import get_logger

log = get_logger("http")

REQUEST_ID_HEADER = b"x-request-id"


class RequestContextMiddleware:
    """Assign/propagate a ``request_id`` and emit a structured access log per request.

    Implemented as raw ASGI (rather than ``BaseHTTPMiddleware``) so it composes cleanly
    with streaming responses (SSE) and WebSockets without buffering the response body.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        incoming = _header(scope, REQUEST_ID_HEADER)
        request_id = set_request_id(incoming or new_request_id())
        start = time.perf_counter()
        status_code = 0

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = message.setdefault("headers", [])
                headers.append((REQUEST_ID_HEADER, request_id.encode()))
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            log.exception(
                "request.failed",
                method=scope.get("method"),
                path=scope.get("path"),
                duration_ms=elapsed_ms,
            )
            raise
        else:
            if scope["type"] == "http":
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                log.info(
                    "request.completed",
                    method=scope.get("method"),
                    path=scope.get("path"),
                    status=status_code,
                    duration_ms=elapsed_ms,
                )


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key == name:
            return value.decode()
    return None
