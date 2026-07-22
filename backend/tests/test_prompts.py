"""Tests for deterministic prompt construction."""

from __future__ import annotations

from datetime import UTC, datetime

from models.chat import Message, Role
from models.retrieval import SearchResult
from prompts import templates
from prompts.builder import PromptBuilder


def _ctx(n: int, text: str, filename: str = "doc.pdf", page: int = 1) -> SearchResult:
    from models.chunks import ChunkMetadata

    return SearchResult(
        id=f"doc::{n}",
        text=text,
        score=0.9,
        metadata=ChunkMetadata(
            document_id="doc",
            filename=filename,
            source=filename,
            file_type="pdf",
            page_number=page,
            chunk_number=n,
            char_count=len(text),
            created_at=datetime.now(UTC).isoformat(),
        ),
    )


def test_build_orders_system_history_question() -> None:
    builder = PromptBuilder()
    history = [
        Message(role=Role.user, content="earlier question"),
        Message(role=Role.assistant, content="earlier answer"),
    ]
    prompt = builder.build("What is X?", [_ctx(0, "X is a thing.")], history=history)
    roles = [m.role for m in prompt.messages]
    assert roles[0] == Role.system
    assert roles[1:3] == [Role.user, Role.assistant]
    assert roles[-1] == Role.user
    assert "Question: What is X?" in prompt.messages[-1].content


def test_context_is_numbered_and_cited() -> None:
    builder = PromptBuilder()
    contexts = [_ctx(0, "First fact.", page=3), _ctx(1, "Second fact.", page=7)]
    prompt = builder.build("q", contexts)
    user_content = prompt.messages[-1].content
    assert "[1]" in user_content and "[2]" in user_content
    assert "page 3" in user_content and "page 7" in user_content

    assert len(prompt.citations) == 2
    assert prompt.citations[0].index == 1
    assert prompt.citations[1].page_number == 7


def test_no_context_adds_guard_and_empty_marker() -> None:
    builder = PromptBuilder()
    prompt = builder.build("q", [])
    assert templates.NO_CONTEXT_SYSTEM_SUFFIX.strip() in prompt.messages[0].content
    assert "(none)" in prompt.messages[-1].content
    assert prompt.citations == []


def test_history_is_trimmed_and_system_stripped() -> None:
    builder = PromptBuilder(max_history_messages=2)
    history = [Message(role=Role.system, content="leaked system")] + [
        Message(role=Role.user if i % 2 == 0 else Role.assistant, content=f"m{i}") for i in range(6)
    ]
    prompt = builder.build("q", [_ctx(0, "ctx")], history=history)
    history_msgs = prompt.messages[1:-1]
    assert len(history_msgs) == 2
    assert all(m.role != Role.system for m in history_msgs)
    assert history_msgs[-1].content == "m5"


def test_build_is_deterministic() -> None:
    builder = PromptBuilder()
    contexts = [_ctx(0, "fact one"), _ctx(1, "fact two")]
    a = builder.build("same question", contexts)
    b = builder.build("same question", contexts)
    assert a.model_dump() == b.model_dump()
