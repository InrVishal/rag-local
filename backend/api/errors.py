"""Centralized exception handlers that render a uniform JSON error envelope."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from config.settings import get_settings
from core.context import get_request_id
from core.exceptions import RAGError
from core.logging import get_logger

log = get_logger("errors")


def _envelope(code: str, message: str, details: dict | None = None) -> dict:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details or {},
            "request_id": get_request_id(),
        }
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Attach handlers translating internal errors into structured responses."""

    @app.exception_handler(RAGError)
    async def _handle_rag_error(_request: Request, exc: RAGError) -> JSONResponse:
        # Client errors are expected; log at info. Server errors get a stack trace.
        if exc.status_code >= 500:
            log.error("domain.error", code=exc.code, message=exc.message, details=exc.details)
        else:
            log.info("domain.error", code=exc.code, message=exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=_envelope(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=_envelope(
                "validation_error",
                "Request validation failed.",
                {"errors": exc.errors()},
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_envelope("http_error", str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled.exception", error=str(exc))
        settings = get_settings()
        # Never leak internals in production.
        message = "An unexpected error occurred." if settings.is_production else str(exc)
        return JSONResponse(status_code=500, content=_envelope("internal_error", message))
