"""Unit tests for Module 7 services: upload validation, progress, conversation, metrics."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.exceptions import UnsupportedDocumentError, UploadTooLargeError, ValidationError
from models.chat import Message, Role
from services.conversation import ConversationStore
from services.metrics import MetricsRegistry
from services.progress import IndexStage, ProgressBroker, ProgressEvent
from services.upload import UploadValidator, sanitize_filename

# -- upload validation ------------------------------------------------------------


def test_sanitize_filename_strips_paths_and_unsafe_chars() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("my file<>:.txt").endswith(".txt")
    assert "/" not in sanitize_filename("a/b/c.pdf")


@pytest.fixture
def validator(tmp_path: Path) -> UploadValidator:
    return UploadValidator(
        upload_dir=tmp_path / "uploads",
        allowed_extensions=[".pdf", ".txt", ".md"],
        max_size_bytes=1024,
    )


def test_validator_stores_valid_text_file(validator: UploadValidator) -> None:
    stored = validator.validate_and_store(filename="notes.txt", content=b"hello world")
    assert stored.stored_path.exists()
    assert stored.file_type.value == "txt"
    assert stored.size_bytes == 11


def test_validator_rejects_disallowed_extension(validator: UploadValidator) -> None:
    with pytest.raises(UnsupportedDocumentError):
        validator.validate_and_store(filename="a.exe", content=b"data")


def test_validator_rejects_oversized_file(validator: UploadValidator) -> None:
    with pytest.raises(UploadTooLargeError):
        validator.validate_and_store(filename="big.txt", content=b"x" * 2048)


def test_validator_rejects_empty_file(validator: UploadValidator) -> None:
    with pytest.raises(ValidationError):
        validator.validate_and_store(filename="empty.txt", content=b"")


def test_validator_rejects_signature_mismatch(validator: UploadValidator) -> None:
    with pytest.raises(UnsupportedDocumentError):
        validator.validate_and_store(filename="fake.pdf", content=b"not a pdf")


def test_validator_accepts_real_pdf_signature(validator: UploadValidator) -> None:
    stored = validator.validate_and_store(filename="real.pdf", content=b"%PDF-1.4 ...")
    assert stored.file_type.value == "pdf"


# -- progress broker --------------------------------------------------------------


async def test_progress_broker_streams_until_terminal() -> None:
    broker = ProgressBroker()

    def event(stage: IndexStage, pct: int) -> ProgressEvent:
        return ProgressEvent(job_id="j1", document_id="d1", stage=stage, progress=pct)

    async def collect() -> list[ProgressEvent]:
        return [e async for e in broker.stream("j1")]

    import asyncio

    task = asyncio.create_task(collect())
    await asyncio.sleep(0)  # let the subscriber attach
    broker.publish(event(IndexStage.extracting, 20))
    broker.publish(event(IndexStage.embedding, 60))
    broker.publish(event(IndexStage.completed, 100))
    events = await task

    assert [e.stage for e in events] == [
        IndexStage.extracting,
        IndexStage.embedding,
        IndexStage.completed,
    ]


async def test_progress_broker_replays_last_event_to_late_subscriber() -> None:
    broker = ProgressBroker()
    broker.publish(
        ProgressEvent(job_id="j", document_id="d", stage=IndexStage.chunking, progress=50)
    )
    async with broker.subscribe("j") as queue:
        replayed = await queue.get()
    assert replayed.stage is IndexStage.chunking


# -- conversation memory ----------------------------------------------------------


def test_conversation_store_trims_to_max() -> None:
    store = ConversationStore(max_messages=4)
    for i in range(10):
        store.append("c1", Message(role=Role.user, content=f"m{i}"))
    history = store.history("c1")
    assert len(history) == 4
    assert history[-1].content == "m9"


def test_conversation_clear() -> None:
    store = ConversationStore()
    store.append("c1", Message(role=Role.user, content="hi"))
    store.clear("c1")
    assert store.history("c1") == []


# -- metrics ----------------------------------------------------------------------


def test_metrics_counters_and_latency_summary() -> None:
    metrics = MetricsRegistry()
    metrics.incr("chat_requests")
    metrics.incr("chat_requests")
    for value in (10.0, 20.0, 30.0, 40.0):
        metrics.observe_ms("generation", value)

    snapshot = metrics.snapshot()
    assert snapshot["counters"]["chat_requests"] == 2
    gen = snapshot["latency_ms"]["generation"]
    assert gen["count"] == 4
    assert gen["max"] == 40.0
    assert gen["avg"] == 25.0
