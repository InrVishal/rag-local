"""Chat domain models: messages, citations, and request/response shapes."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from models.retrieval import SearchResult


class Role(StrEnum):
    system = "system"
    user = "user"
    assistant = "assistant"


class Message(BaseModel):
    role: Role
    content: str


class Citation(BaseModel):
    """A source reference surfaced to the UI alongside an answer."""

    index: int = Field(ge=1, description="1-based marker matching [n] in the prompt/answer")
    document_id: str
    filename: str
    page_number: int
    chunk_number: int
    score: float
    snippet: str

    @classmethod
    def from_result(cls, index: int, result: SearchResult, *, snippet_len: int = 300) -> Citation:
        text = result.text.strip().replace("\n", " ")
        snippet = text[:snippet_len] + ("…" if len(text) > snippet_len else "")
        return cls(
            index=index,
            document_id=result.metadata.document_id,
            filename=result.metadata.filename,
            page_number=result.metadata.page_number,
            chunk_number=result.metadata.chunk_number,
            score=round(
                result.rerank_score if result.rerank_score is not None else result.score, 4
            ),
            snippet=snippet,
        )
