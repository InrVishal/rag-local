"""Settings endpoints: read effective settings, apply user overrides, list models."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from api.deps import ContainerDep, SettingsServiceDep
from core.logging import get_logger
from services.settings_service import SettingsUpdate

router = APIRouter(tags=["settings"])
log = get_logger("api.settings")


@router.get("/settings", summary="Get current effective settings")
async def get_settings_endpoint(service: SettingsServiceDep) -> dict[str, Any]:
    return service.current()


@router.put("/settings", summary="Update user-editable settings")
async def update_settings_endpoint(
    patch: SettingsUpdate, service: SettingsServiceDep
) -> dict[str, Any]:
    return await service.update(patch)


@router.get("/settings/models", summary="List LLM models available in Ollama")
async def list_models(container: ContainerDep) -> dict[str, list[str]]:
    models = await container.llm.list_models()
    return {"models": models}
