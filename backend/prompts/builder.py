"""Assemble a chat prompt from system prompt + retrieved context + history + question.

Construction is fully deterministic: given the same inputs, byte-identical messages are
produced (stable ordering, stable citation numbering). Context passages are numbered
[1..N] in retrieval order, and the same numbering is exposed as :class:`Citation` objects
so the frontend can align inline markers with sources.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from models.chat import Citation, Message, Role
from models.retrieval import SearchResult
from prompts import templates


class BuiltPrompt(BaseModel):
    """The assembled prompt plus the citations it references."""

    messages: list[Message] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class PromptBuilder:
    """Builds RAG chat prompts."""

    def __init__(
        self,
        system_prompt: str | None = None,
        *,
        max_history_messages: int = 8,
        snippet_len: int = 300,
    ) -> None:
        self._system_prompt = system_prompt or templates.DEFAULT_SYSTEM_PROMPT
        self._max_history = max_history_messages
        self._snippet_len = snippet_len

    def build(
        self,
        question: str,
        contexts: list[SearchResult],
        *,
        history: list[Message] | None = None,
    ) -> BuiltPrompt:
        system_content = self._system_prompt
        if not contexts:
            system_content += templates.NO_CONTEXT_SYSTEM_SUFFIX

        messages: list[Message] = [Message(role=Role.system, content=system_content)]
        messages.extend(self._trim_history(history or []))

        context_block = self._format_context(contexts)
        user_content = templates.USER_TEMPLATE.format(
            context_block=context_block, question=question.strip()
        )
        messages.append(Message(role=Role.user, content=user_content))

        citations = [
            Citation.from_result(i + 1, ctx, snippet_len=self._snippet_len)
            for i, ctx in enumerate(contexts)
        ]
        return BuiltPrompt(messages=messages, citations=citations)

    # -- helpers ------------------------------------------------------------------

    def _trim_history(self, history: list[Message]) -> list[Message]:
        # Keep only the most recent turns; never include a prior system message.
        filtered = [m for m in history if m.role != Role.system]
        return filtered[-self._max_history :]

    def _format_context(self, contexts: list[SearchResult]) -> str:
        if not contexts:
            return f"{templates.CONTEXT_HEADER}\n(none)"
        entries = [
            templates.CONTEXT_ENTRY_TEMPLATE.format(
                index=i + 1,
                filename=ctx.metadata.filename,
                page=ctx.metadata.page_number,
                chunk=ctx.metadata.chunk_number,
                text=ctx.text.strip(),
            )
            for i, ctx in enumerate(contexts)
        ]
        return templates.CONTEXT_HEADER + "\n\n" + "\n\n".join(entries)
