"""Aggregate all route modules into a single versioned API router.

Single assembly point so ``main.py`` never changes as the API surface grows.
"""

from __future__ import annotations

from fastapi import APIRouter

from api.routes import chat, documents, health, indexing, metrics, settings


def build_api_router() -> APIRouter:
    router = APIRouter()
    router.include_router(health.router)
    router.include_router(documents.router)
    router.include_router(chat.router)
    router.include_router(indexing.router)
    router.include_router(settings.router)
    router.include_router(metrics.router)
    return router
