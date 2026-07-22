"""Integration tests for the app factory, health endpoints, and error envelope."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.errors import register_exception_handlers
from core.exceptions import DocumentNotFoundError


def test_health_liveness(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"
    assert body["version"] == "0.1.0"


def test_request_id_header_is_returned(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.headers.get("x-request-id")


def test_request_id_is_propagated_when_supplied(client: TestClient) -> None:
    resp = client.get("/api/health", headers={"x-request-id": "abc123"})
    assert resp.headers["x-request-id"] == "abc123"


def test_readiness_aggregates_component_checks(client: TestClient) -> None:
    async def ok_check() -> tuple[bool, str]:
        return True, "healthy"

    async def bad_check() -> tuple[bool, str]:
        return False, "not connected"

    # Override the app's registered probes so the test is hermetic (no model loads).
    client.app.state.readiness_checks = {"good": ok_check, "bad": bad_check}

    resp = client.get("/api/health/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["components"]["good"]["ok"] is True
    assert body["components"]["bad"]["ok"] is False


def test_domain_error_renders_uniform_envelope(settings) -> None:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/boom")
    async def boom() -> None:
        raise DocumentNotFoundError("no such document", details={"id": "x"})

    with TestClient(app, raise_server_exceptions=False) as c:
        resp = c.get("/boom")

    assert resp.status_code == 404
    error = resp.json()["error"]
    assert error["code"] == "document_not_found"
    assert error["message"] == "no such document"
    assert error["details"] == {"id": "x"}
