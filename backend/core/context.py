"""Request/job correlation context.

Uses :class:`contextvars.ContextVar` so a ``request_id`` (and optionally a ``job_id``)
set at the edge of a request automatically propagates to every log line emitted deeper
in the call stack — without threading the id through every function signature.
"""

from __future__ import annotations

import contextvars
import uuid

_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
_job_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("job_id", default=None)


def new_request_id() -> str:
    """Generate a short, log-friendly correlation id."""
    return uuid.uuid4().hex[:12]


def set_request_id(request_id: str | None) -> str:
    rid = request_id or new_request_id()
    _request_id.set(rid)
    return rid


def get_request_id() -> str | None:
    return _request_id.get()


def set_job_id(job_id: str | None) -> None:
    _job_id.set(job_id)


def get_job_id() -> str | None:
    return _job_id.get()


def current_context() -> dict[str, str]:
    """Return the non-empty correlation ids for injection into log events."""
    ctx: dict[str, str] = {}
    if rid := _request_id.get():
        ctx["request_id"] = rid
    if jid := _job_id.get():
        ctx["job_id"] = jid
    return ctx
