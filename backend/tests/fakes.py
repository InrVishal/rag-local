"""Reusable test doubles shared across the suite.

These avoid loading heavy models (SentenceTransformers/torch) or standing up real
services, keeping unit tests fast, deterministic, and offline.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import AsyncIterator

from embeddings.base import EmbeddingModel, Vector
from llm.base import LLMClient, LLMOptions
from models.chat import Message


class FakeEmbedder(EmbeddingModel):
    """Deterministic embedder: identical text always maps to the same unit vector.

    Vectors are derived from a hash of the text so that similarity between distinct
    texts is stable and reproducible, without any model download.
    """

    def __init__(self, dimension: int = 8, batch_size: int = 4) -> None:
        self._dimension = dimension
        self.batch_size = batch_size
        self.encoded_batches: list[tuple[int, bool]] = []  # (batch_len, is_query)

    @property
    def model_name(self) -> str:
        return "fake-embedder"

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode(self, texts: list[str], *, is_query: bool) -> list[Vector]:
        self.encoded_batches.append((len(texts), is_query))
        return [self._vector_for(t) for t in texts]

    def _vector_for(self, text: str) -> Vector:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [digest[i % len(digest)] / 255.0 for i in range(self._dimension)]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]


class FakeLLM(LLMClient):
    """Deterministic offline LLM: echoes a canned answer, streamed word by word."""

    def __init__(self, answer: str = "This is a grounded answer [1].") -> None:
        self._answer = answer
        self.last_messages: list[Message] | None = None

    async def generate(self, messages: list[Message], *, options: LLMOptions | None = None) -> str:
        self.last_messages = messages
        return self._answer

    async def stream(
        self, messages: list[Message], *, options: LLMOptions | None = None
    ) -> AsyncIterator[str]:
        self.last_messages = messages
        for word in self._answer.split(" "):
            yield word + " "

    async def list_models(self) -> list[str]:
        return ["fake-llm"]

    async def health(self) -> tuple[bool, str]:
        return True, "fake-llm ready"
