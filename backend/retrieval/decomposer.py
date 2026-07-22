"""Query decomposition: split a compound question into independent sub-questions.

A single embedding cannot represent several unrelated topics at once, so a question like
"summarize book A, and what happens in book B, and explain concept C" retrieves poorly —
the blended query vector lands near whichever topic dominates. Decomposition asks the LLM
to break such a question into self-contained sub-questions; the chat service then retrieves
for each independently and merges the results, giving coverage across every topic.

Decomposition is gated by a cheap heuristic so simple, single-topic questions skip the
extra LLM round-trip entirely. Any failure (LLM error, unparseable output) degrades safely
to ``[question]`` — the original single-query behavior.
"""

from __future__ import annotations

import json

from config.runtime import RuntimeConfig
from core.logging import get_logger
from llm.base import LLMClient, LLMOptions
from models.chat import Message, Role

log = get_logger("retrieval.decomposer")

_SYSTEM_PROMPT = (
    "You split a user's question into independent, self-contained sub-questions — one per "
    "distinct topic or entity. Rewrite each sub-question so it stands on its own without "
    "pronouns or references to the others. If the question already asks about a single "
    "topic, return it unchanged as a one-element list. Respond with ONLY a JSON array of "
    "strings and nothing else."
)


class QueryDecomposer:
    """LLM-backed splitter for compound questions."""

    def __init__(
        self,
        llm: LLMClient,
        runtime: RuntimeConfig,
        *,
        enabled: bool = True,
        min_chars: int = 180,
        max_subqueries: int = 6,
    ) -> None:
        self._llm = llm
        self._runtime = runtime
        self._enabled = enabled
        self._min_chars = min_chars
        self._max_subqueries = max_subqueries

    def _looks_compound(self, question: str) -> bool:
        """Cheap gate: only spend an LLM call when the question plausibly has several parts."""
        return len(question) >= self._min_chars or question.count("?") > 1

    async def decompose(self, question: str) -> list[str]:
        """Return a list of sub-questions (always at least ``[question]``)."""
        question = question.strip()
        if not self._enabled or not self._looks_compound(question):
            return [question]

        messages = [
            Message(role=Role.system, content=_SYSTEM_PROMPT),
            Message(role=Role.user, content=question),
        ]
        options = LLMOptions(model=self._runtime.llm_model, temperature=0.0, max_tokens=512)
        try:
            raw = await self._llm.generate(messages, options=options)
        except Exception as exc:
            log.warning("decompose.llm_failed", error=str(exc))
            return [question]

        subs = self._parse(raw)
        if not subs:
            log.info("decompose.no_split", question_len=len(question))
            return [question]
        log.info("decompose.split", count=len(subs))
        return subs

    def _parse(self, raw: str) -> list[str]:
        """Extract a JSON string array from the model output, tolerating extra prose."""
        start = raw.find("[")
        end = raw.rfind("]")
        if start == -1 or end == -1 or end < start:
            return []
        try:
            parsed = json.loads(raw[start : end + 1])
        except (json.JSONDecodeError, ValueError):
            return []
        if not isinstance(parsed, list):
            return []

        cleaned: list[str] = []
        seen: set[str] = set()
        for item in parsed:
            if not isinstance(item, str):
                continue
            text = item.strip()
            if not text or text.lower() in seen:
                continue
            seen.add(text.lower())
            cleaned.append(text)
            if len(cleaned) >= self._max_subqueries:
                break
        return cleaned
