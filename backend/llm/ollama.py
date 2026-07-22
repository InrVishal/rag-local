"""Ollama LLM adapter.

Talks to a local Ollama server over its HTTP API (``/api/chat``, ``/api/tags``,
``/api/version``). Streaming uses Ollama's newline-delimited JSON: each line is a JSON
object whose ``message.content`` holds the next chunk, with a final ``{"done": true}``.

Connection/timeout failures are mapped to typed domain errors so the API layer can return
meaningful, actionable messages (e.g. "Ollama unavailable").
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from core.exceptions import LLMError, LLMTimeoutError, LLMUnavailableError
from core.logging import get_logger
from llm.base import LLMClient, LLMOptions
from models.chat import Message

log = get_logger("llm.ollama")


class OllamaClient(LLMClient):
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        request_timeout_s: float = 120.0,
        keep_alive: str = "5m",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._keep_alive = keep_alive
        self._transport = transport
        # Streaming needs a generous read timeout; connect fast so outages surface quickly.
        self._timeout = httpx.Timeout(request_timeout_s, connect=5.0)
        self._client: httpx.AsyncClient | None = None

    # -- lifecycle ----------------------------------------------------------------

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url, timeout=self._timeout, transport=self._transport
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- request building ---------------------------------------------------------

    def _payload(
        self, messages: list[Message], options: LLMOptions | None, *, stream: bool
    ) -> dict[str, Any]:
        opts = options or LLMOptions()
        return {
            "model": opts.model or self._model,
            "messages": [{"role": m.role.value, "content": m.content} for m in messages],
            "stream": stream,
            "keep_alive": self._keep_alive,
            "options": {
                "temperature": (
                    opts.temperature if opts.temperature is not None else self._temperature
                ),
                "num_predict": opts.max_tokens or self._max_tokens,
            },
        }

    # -- inference ----------------------------------------------------------------

    async def generate(self, messages: list[Message], *, options: LLMOptions | None = None) -> str:
        payload = self._payload(messages, options, stream=False)
        try:
            response = await self._get_client().post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
            return str(data.get("message", {}).get("content", ""))
        except httpx.ConnectError as exc:
            raise self._unavailable(exc) from exc
        except httpx.TimeoutException as exc:
            raise self._timeout_error(exc) from exc
        except httpx.HTTPStatusError as exc:
            raise self._status_error(exc) from exc

    async def stream(
        self, messages: list[Message], *, options: LLMOptions | None = None
    ) -> AsyncIterator[str]:
        payload = self._payload(messages, options, stream=True)
        try:
            async with self._get_client().stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = self._parse_line(line)
                    if chunk:
                        yield chunk
        except httpx.ConnectError as exc:
            raise self._unavailable(exc) from exc
        except httpx.TimeoutException as exc:
            raise self._timeout_error(exc) from exc
        except httpx.HTTPStatusError as exc:
            raise self._status_error(exc) from exc

    async def list_models(self) -> list[str]:
        try:
            response = await self._get_client().get("/api/tags")
            response.raise_for_status()
            return [m["name"] for m in response.json().get("models", [])]
        except httpx.ConnectError as exc:
            raise self._unavailable(exc) from exc
        except httpx.HTTPError as exc:
            raise LLMError("Failed to list Ollama models.", details={"reason": str(exc)}) from exc

    async def health(self) -> tuple[bool, str]:
        try:
            response = await self._get_client().get("/api/version")
            response.raise_for_status()
            version = response.json().get("version", "unknown")
            return True, f"ollama {version} @ {self._base_url}"
        except Exception as exc:
            return False, f"ollama unreachable at {self._base_url}: {exc}"

    # -- helpers ------------------------------------------------------------------

    @staticmethod
    def _parse_line(line: str) -> str:
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            log.warning("ollama.bad_line", line=line[:200])
            return ""
        if data.get("error"):
            raise LLMError("Ollama returned an error.", details={"error": data["error"]})
        return str(data.get("message", {}).get("content", ""))

    def _unavailable(self, exc: Exception) -> LLMUnavailableError:
        log.error("ollama.unavailable", base_url=self._base_url, error=str(exc))
        return LLMUnavailableError(
            "The local LLM (Ollama) is not reachable. Is `ollama serve` running?",
            details={"base_url": self._base_url},
        )

    def _timeout_error(self, exc: Exception) -> LLMTimeoutError:
        log.error("ollama.timeout", error=str(exc))
        return LLMTimeoutError("The LLM request timed out.", details={"reason": str(exc)})

    def _status_error(self, exc: httpx.HTTPStatusError) -> LLMError:
        status = exc.response.status_code
        detail = exc.response.text[:300]
        if status == 404:
            return LLMError(
                f"Model '{self._model}' not found in Ollama. Pull it with `ollama pull {self._model}`.",
                status_code=502,
                details={"status": status},
            )
        return LLMError(f"Ollama request failed (HTTP {status}).", details={"body": detail})
