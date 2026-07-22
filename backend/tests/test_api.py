"""End-to-end API integration tests using a fakes-backed container (offline, fast)."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient


def _wait_for_status(
    client: TestClient, document_id: str, *, target: set[str], timeout_s: float = 10.0
) -> str:
    """Poll a document until it reaches a terminal status (background task drives the loop)."""
    deadline = time.time() + timeout_s
    status = "unknown"
    while time.time() < deadline:
        resp = client.get(f"/api/documents/{document_id}")
        assert resp.status_code == 200
        status = resp.json()["status"]
        if status in target:
            return status
        time.sleep(0.05)
    raise AssertionError(f"Document {document_id} stuck in status '{status}'")


def _upload(client: TestClient, filename: str, content: bytes, mime: str = "text/plain"):
    return client.post("/api/documents/upload", files={"file": (filename, content, mime)})


def test_full_document_lifecycle(api_client: TestClient) -> None:
    text = (
        "Retrieval augmented generation combines a retriever and a generator. "
        "The retriever finds relevant passages and the generator writes the answer. "
    ) * 5
    resp = _upload(api_client, "rag.txt", text.encode())
    assert resp.status_code == 202
    body = resp.json()
    document_id = body["document_id"]
    assert body["job_id"]

    assert _wait_for_status(api_client, document_id, target={"completed", "failed"}) == "completed"

    listing = api_client.get("/api/documents").json()
    assert listing["count"] == 1
    assert listing["documents"][0]["chunk_count"] > 0

    dash = api_client.get("/api/dashboard").json()
    assert dash["document_count"] == 1
    assert dash["vector_count"] > 0
    assert dash["embedding_model"] == "fake-embedder"

    chat = api_client.post("/api/chat", json={"question": "What is RAG?"}).json()
    assert "grounded answer" in chat["answer"]
    assert len(chat["citations"]) >= 1
    assert chat["citations"][0]["filename"] == "rag.txt"

    assert api_client.delete(f"/api/documents/{document_id}").status_code == 204
    assert api_client.get("/api/documents").json()["count"] == 0


def test_duplicate_upload_is_deduplicated(api_client: TestClient) -> None:
    content = b"# Notes\n\nByte-identical content uploaded twice should not be re-stored."

    first = _upload(api_client, "notes.md", content)
    assert first.status_code == 202
    document_id = first.json()["document_id"]
    _wait_for_status(api_client, document_id, target={"completed", "failed"})

    # Same bytes, different filename → rejected with a 409 error, no new document/vectors.
    second = _upload(api_client, "notes-copy.md", content)
    assert second.status_code == 409
    error = second.json()["error"]
    assert error["code"] == "duplicate_document"
    assert error["details"]["existing_document_id"] == document_id

    assert api_client.get("/api/documents").json()["count"] == 1
    dash = api_client.get("/api/dashboard").json()
    assert dash["document_count"] == 1


def test_batch_chat_answers_each_question_independently(api_client: TestClient) -> None:
    # Two documents covering different topics.
    ml = _upload(api_client, "ml.txt", (b"Machine learning trains models on data. " * 10))
    db = _upload(api_client, "db.txt", (b"Databases store and index records for fast queries. " * 10))
    for resp in (ml, db):
        _wait_for_status(api_client, resp.json()["document_id"], target={"completed", "failed"})

    batch = api_client.post(
        "/api/chat/batch",
        json={"questions": ["What is machine learning?", "What do databases do?", "  "]},
    )
    assert batch.status_code == 200
    body = batch.json()
    # Blank question is dropped; two real questions answered, order preserved.
    assert len(body["answers"]) == 2
    assert body["answers"][0]["question"] == "What is machine learning?"
    assert body["answers"][1]["question"] == "What do databases do?"
    for item in body["answers"]:
        assert item["error"] is None
        assert "grounded answer" in item["answer"]
        assert len(item["citations"]) >= 1


def test_batch_chat_rejects_empty_question_list(api_client: TestClient) -> None:
    resp = api_client.post("/api/chat/batch", json={"questions": []})
    assert resp.status_code == 422


def test_upload_rejects_unsupported_extension(api_client: TestClient) -> None:
    resp = _upload(api_client, "malware.exe", b"MZ binary", "application/octet-stream")
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "unsupported_document"


def test_upload_rejects_content_extension_mismatch(api_client: TestClient) -> None:
    # Claims to be a PDF but has no %PDF signature.
    resp = _upload(api_client, "fake.pdf", b"not really a pdf", "application/pdf")
    assert resp.status_code == 415


def test_reindex_existing_document(api_client: TestClient) -> None:
    resp = _upload(api_client, "note.md", b"# Title\n\nSome indexed markdown content here.")
    document_id = resp.json()["document_id"]
    _wait_for_status(api_client, document_id, target={"completed", "failed"})

    reindex = api_client.post(f"/api/documents/{document_id}/reindex")
    assert reindex.status_code == 202
    assert reindex.json()["job_id"]
    assert _wait_for_status(api_client, document_id, target={"completed", "failed"}) == "completed"


def test_get_missing_document_returns_404(api_client: TestClient) -> None:
    resp = api_client.get("/api/documents/does-not-exist")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "document_not_found"


def test_settings_roundtrip(api_client: TestClient) -> None:
    current = api_client.get("/api/settings").json()
    assert "values" in current and "top_k" in current["values"]

    updated = api_client.put("/api/settings", json={"top_k": 7, "temperature": 0.5}).json()
    assert updated["values"]["top_k"] == 7
    assert updated["values"]["temperature"] == 0.5

    # Persisted + reflected on subsequent reads.
    assert api_client.get("/api/settings").json()["values"]["top_k"] == 7


def test_settings_validation_rejects_bad_values(api_client: TestClient) -> None:
    resp = api_client.put("/api/settings", json={"temperature": 5.0})
    assert resp.status_code == 422


def test_metrics_reflect_activity(api_client: TestClient) -> None:
    api_client.post("/api/chat", json={"question": "hello?"})
    metrics = api_client.get("/api/metrics").json()
    assert metrics["counters"].get("chat_requests", 0) >= 1


def test_models_listing(api_client: TestClient) -> None:
    resp = api_client.get("/api/settings/models")
    assert resp.status_code == 200
    assert resp.json()["models"] == ["fake-llm"]
