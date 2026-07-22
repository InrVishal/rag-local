"""Shared pytest fixtures.

A fresh :class:`Settings` bound to a temporary directory is used for every test so the
suite never touches the developer's real uploads/vector store, and tests remain
hermetic and parallel-safe.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from config.settings import Environment, Settings
from core.logging import reset_logging_for_tests


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        environment=Environment.test,
        upload_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        logs_dir=tmp_path / "logs",
        model_cache_dir=tmp_path / "models",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}",
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    reset_logging_for_tests()
    from main import create_app

    return create_app(settings)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def fake_container_factory():
    """A container factory wired with offline fakes for the LLM and embedder."""
    from core.container import build_container
    from tests.fakes import FakeEmbedder, FakeLLM

    def factory(settings: Settings):
        return build_container(settings, embedder=FakeEmbedder(dimension=32), llm=FakeLLM())

    return factory


@pytest.fixture
def api_client(settings: Settings, fake_container_factory) -> Iterator[TestClient]:
    reset_logging_for_tests()
    from main import create_app

    app = create_app(settings, container_factory=fake_container_factory)
    with TestClient(app) as test_client:
        yield test_client
