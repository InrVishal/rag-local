"""LLM abstraction: a provider-agnostic port + a streaming Ollama adapter."""

from llm.base import LLMClient, LLMOptions
from llm.factory import create_llm_client

__all__ = ["LLMClient", "LLMOptions", "create_llm_client"]
