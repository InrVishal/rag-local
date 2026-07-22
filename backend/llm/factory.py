"""LLM client factory."""

from __future__ import annotations

from config.settings import Settings
from core.logging import get_logger
from llm.base import LLMClient
from llm.ollama import OllamaClient

log = get_logger("llm.factory")


def create_llm_client(settings: Settings) -> LLMClient:
    """Build the configured LLM client (currently Ollama)."""
    log.info("llm.factory", base_url=settings.ollama__base_url, model=settings.ollama__model)
    return OllamaClient(
        base_url=settings.ollama__base_url,
        model=settings.ollama__model,
        temperature=settings.ollama__temperature,
        max_tokens=settings.ollama__max_tokens,
        request_timeout_s=settings.ollama__request_timeout_s,
        keep_alive=settings.ollama__keep_alive,
    )
