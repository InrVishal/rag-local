"""Structured logging configuration built on :mod:`structlog`.

- JSON output in production (machine-parseable, ready for log shippers).
- Colored, human-friendly console output in development/test.
- Correlation ids (``request_id``/``job_id``) are injected automatically from the
  request context on every log line.

Usage::

    from core.logging import get_logger
    log = get_logger(__name__)
    log.info("document.indexed", document_id=doc_id, chunks=42, duration_ms=1234)
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from config.settings import Environment, Settings
from core.context import current_context

_configured = False


def _add_correlation_ids(
    _logger: object, _method: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """structlog processor: merge request/job ids into every event."""
    event_dict.update(current_context())
    return event_dict


def configure_logging(settings: Settings) -> None:
    """Configure structlog + stdlib logging. Idempotent and safe to call at startup."""
    global _configured
    if _configured:
        return

    level = getattr(logging, settings.log_level.value, logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        _add_correlation_ids,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if settings.environment is Environment.production:
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )

    # Route stdlib logging (uvicorn, sqlalchemy, chromadb, httpx) through the same sink.
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stderr,
        level=level,
    )
    for noisy in ("uvicorn.access", "httpx", "chromadb", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))

    _configured = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger for a module."""
    return structlog.get_logger(name)


def reset_logging_for_tests() -> None:
    """Allow tests to reconfigure logging with different settings."""
    global _configured
    _configured = False
    structlog.reset_defaults()
