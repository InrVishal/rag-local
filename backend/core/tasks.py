"""Fire-and-forget background task management.

``asyncio.create_task`` does not keep a strong reference to the task, so tasks can be
garbage-collected mid-flight. This module retains references until completion and logs
any unhandled exception (a background task must never fail silently).
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

from core.logging import get_logger

log = get_logger("tasks")

_tasks: set[asyncio.Task[Any]] = set()


def launch_background(coro: Coroutine[Any, Any, Any], *, name: str) -> asyncio.Task[Any]:
    task = asyncio.create_task(coro, name=name)
    _tasks.add(task)

    def _done(completed: asyncio.Task[Any]) -> None:
        _tasks.discard(completed)
        if not completed.cancelled() and (exc := completed.exception()) is not None:
            log.error("background_task.failed", task=name, error=str(exc))

    task.add_done_callback(_done)
    return task
