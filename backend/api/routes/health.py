"""Health & readiness endpoints.

``/health`` is a cheap liveness probe. ``/health/ready`` aggregates per-dependency
readiness probes registered on ``app.state.readiness_checks`` during startup (Ollama,
ChromaDB, embeddings). Probes are app-scoped so tests stay isolated.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

from api.deps import SettingsDep

router = APIRouter(tags=["health"])

ReadinessCheck = Callable[[], Awaitable[tuple[bool, str]]]


def register_readiness_check(app, name: str, check: ReadinessCheck) -> None:
    """Register a dependency readiness probe on the application instance."""
    checks: dict[str, ReadinessCheck] = getattr(app.state, "readiness_checks", None) or {}
    checks[name] = check
    app.state.readiness_checks = checks


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    environment: str


class ComponentHealth(BaseModel):
    ok: bool
    detail: str


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    components: dict[str, ComponentHealth]


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health(settings: SettingsDep) -> HealthResponse:
    return HealthResponse(version="0.1.0", environment=settings.environment.value)


@router.get("/health/ready", response_model=ReadinessResponse, summary="Readiness probe")
async def readiness(request: Request) -> ReadinessResponse:
    checks: dict[str, ReadinessCheck] = getattr(request.app.state, "readiness_checks", {})
    components: dict[str, ComponentHealth] = {}
    all_ok = True
    for name, check in checks.items():
        try:
            ok, detail = await check()
        except Exception as exc:  # a failing probe must not crash the endpoint
            ok, detail = False, f"probe raised: {exc}"
        components[name] = ComponentHealth(ok=ok, detail=detail)
        all_ok = all_ok and ok
    return ReadinessResponse(status="ready" if all_ok else "degraded", components=components)
