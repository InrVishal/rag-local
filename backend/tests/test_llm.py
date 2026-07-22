"""Tests for the Ollama LLM adapter using a mocked HTTP transport."""

from __future__ import annotations

import json

import httpx
import pytest

from core.exceptions import LLMError, LLMTimeoutError, LLMUnavailableError
from llm.base import LLMOptions
from llm.ollama import OllamaClient
from models.chat import Message, Role


def _make_client(handler, model: str = "llama3.1") -> OllamaClient:
    return OllamaClient(
        base_url="http://localhost:11434",
        model=model,
        transport=httpx.MockTransport(handler),
    )


def _messages() -> list[Message]:
    return [
        Message(role=Role.system, content="be helpful"),
        Message(role=Role.user, content="hello"),
    ]


async def test_generate_returns_full_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        assert json.loads(request.content)["stream"] is False
        return httpx.Response(200, json={"message": {"content": "Hello there!"}, "done": True})

    client = _make_client(handler)
    assert await client.generate(_messages()) == "Hello there!"
    await client.aclose()


async def test_stream_yields_incremental_chunks() -> None:
    lines = [
        json.dumps({"message": {"content": "Hel"}, "done": False}),
        json.dumps({"message": {"content": "lo"}, "done": False}),
        json.dumps({"message": {"content": "!"}, "done": True}),
    ]
    ndjson = ("\n".join(lines) + "\n").encode()

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content=ndjson)

    client = _make_client(handler)
    chunks = [c async for c in client.stream(_messages())]
    assert chunks == ["Hel", "lo", "!"]
    assert "".join(chunks) == "Hello!"
    await client.aclose()


async def test_options_override_payload() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "ok"}})

    client = _make_client(handler)
    await client.generate(
        _messages(), options=LLMOptions(model="qwen2.5", temperature=0.9, max_tokens=256)
    )
    assert captured["model"] == "qwen2.5"
    assert captured["options"]["temperature"] == 0.9
    assert captured["options"]["num_predict"] == 256
    await client.aclose()


async def test_connection_error_maps_to_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = _make_client(handler)
    with pytest.raises(LLMUnavailableError):
        await client.generate(_messages())
    await client.aclose()


async def test_timeout_maps_to_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = _make_client(handler)
    with pytest.raises(LLMTimeoutError):
        await client.generate(_messages())
    await client.aclose()


async def test_missing_model_gives_actionable_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    client = _make_client(handler, model="ghost-model")
    with pytest.raises(LLMError) as exc_info:
        await client.generate(_messages())
    assert "ollama pull ghost-model" in exc_info.value.message
    await client.aclose()


async def test_list_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "llama3.1"}, {"name": "qwen2.5"}]})

    client = _make_client(handler)
    assert await client.list_models() == ["llama3.1", "qwen2.5"]
    await client.aclose()


async def test_health_ok_and_down() -> None:
    def ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"version": "0.3.0"})

    client = _make_client(ok)
    healthy, detail = await client.health()
    assert healthy is True and "0.3.0" in detail
    await client.aclose()

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client2 = _make_client(down)
    healthy2, _ = await client2.health()
    assert healthy2 is False
    await client2.aclose()


async def test_stream_error_line_raises() -> None:
    ndjson = (json.dumps({"error": "oom"}) + "\n").encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=ndjson)

    client = _make_client(handler)
    with pytest.raises(LLMError):
        _ = [c async for c in client.stream(_messages())]
    await client.aclose()
