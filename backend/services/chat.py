"""Chat pipeline: retrieve → build prompt → generate (streaming or buffered).

Emits transport-agnostic :class:`ChatEvent`s so the API layer can render them as SSE
without the service knowing about HTTP. The first event carries citations (so the UI can
show sources before tokens arrive), followed by token events, then a terminal ``done``
event with latency metrics.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from enum import StrEnum

import anyio
from pydantic import BaseModel, Field

from config.runtime import RuntimeConfig
from core.exceptions import RAGError
from core.logging import get_logger
from llm.base import LLMClient, LLMOptions
from models.chat import Citation, Message, Role
from models.retrieval import RetrievalResult, SearchResult
from prompts.builder import PromptBuilder
from retrieval.decomposer import QueryDecomposer
from retrieval.retriever import Retriever
from services.conversation import ConversationStore
from services.metrics import MetricsRegistry
from vectorstore.base import MetadataFilter

log = get_logger("chat")


class ChatEventType(StrEnum):
    citations = "citations"
    token = "token"
    done = "done"
    error = "error"


class ChatEvent(BaseModel):
    type: ChatEventType
    data: dict = Field(default_factory=dict)


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    conversation_id: str | None = None
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0


class BatchAnswer(BaseModel):
    """One question's answer within a batch. ``error`` is set if that question failed;
    a failure on one question never discards the others."""

    question: str
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    error: str | None = None


class BatchChatResponse(BaseModel):
    answers: list[BatchAnswer] = Field(default_factory=list)
    total_latency_ms: float = 0.0


# Cap simultaneous questions in flight so a large batch can't overwhelm the LLM/CPU;
# questions beyond this run as slots free up (order of results is still preserved).
_MAX_BATCH_CONCURRENCY = 4


class ChatService:
    def __init__(
        self,
        *,
        retriever: Retriever,
        prompt_builder: PromptBuilder,
        llm: LLMClient,
        conversations: ConversationStore,
        metrics: MetricsRegistry,
        runtime: RuntimeConfig,
        decomposer: QueryDecomposer | None = None,
        max_context_chunks: int = 12,
    ) -> None:
        self._retriever = retriever
        self._prompts = prompt_builder
        self._llm = llm
        self._conversations = conversations
        self._metrics = metrics
        self._runtime = runtime
        self._decomposer = decomposer
        self._max_context_chunks = max_context_chunks

    def _options(self) -> LLMOptions:
        return LLMOptions(
            model=self._runtime.llm_model,
            temperature=self._runtime.temperature,
            max_tokens=self._runtime.max_tokens,
        )

    async def _prepare(
        self,
        question: str,
        conversation_id: str | None,
        top_k: int | None,
        filters: MetadataFilter | None,
    ):
        # A compound question is split into sub-questions (LLM call) so each topic is
        # retrieved for independently; a simple question yields ``[question]`` unchanged.
        sub_questions = [question]
        if self._decomposer is not None:
            sub_questions = await self._decomposer.decompose(question)

        # Retrieval embeds the query(ies) (CPU-bound) → run off the event loop.
        retrieval = await anyio.to_thread.run_sync(
            lambda: self._retrieve_merged(question, sub_questions, top_k, filters)
        )
        self._metrics.observe_ms("retrieval", retrieval.latency_ms)
        history = self._conversations.history(conversation_id) if conversation_id else []
        built = self._prompts.build(question, retrieval.results, history=history)
        return built, retrieval

    def _retrieve_merged(
        self,
        question: str,
        sub_questions: list[str],
        top_k: int | None,
        filters: MetadataFilter | None,
    ) -> RetrievalResult:
        """Retrieve for each sub-question and merge into one deduped, capped result set."""
        k = top_k or self._runtime.top_k
        if len(sub_questions) <= 1:
            return self._retriever.retrieve(
                sub_questions[0] if sub_questions else question,
                top_k=k,
                fetch_k=self._runtime.fetch_k,
                where=filters,
            )

        per_sub: list[list[SearchResult]] = []
        total_latency = 0.0
        reranked = False
        for sub in sub_questions:
            result = self._retriever.retrieve(
                sub, top_k=k, fetch_k=self._runtime.fetch_k, where=filters
            )
            total_latency += result.latency_ms
            reranked = reranked or result.reranked
            per_sub.append(result.results)

        ordered = self._round_robin_merge(per_sub)
        return RetrievalResult(
            query=question,
            results=ordered,
            latency_ms=round(total_latency, 2),
            reranked=reranked,
        )

    def _round_robin_merge(self, per_sub: list[list[SearchResult]]) -> list[SearchResult]:
        """Interleave each sub-question's ranked hits so every topic keeps representation.

        Round rank 0 first (each sub-question's single best chunk), then rank 1, etc. This
        guarantees a weak-but-correct topic isn't crowded out by a topic that happens to
        produce many high-scoring chunks — the failure mode of a plain global top-N sort.
        Duplicates (same chunk surfaced by several sub-questions) are kept once, at their
        best relevance. Stops at ``max_context_chunks``.
        """
        merged: list[SearchResult] = []
        seen: set[str] = set()
        depth = max((len(hits) for hits in per_sub), default=0)
        for rank in range(depth):
            for hits in per_sub:
                if rank >= len(hits):
                    continue
                res = hits[rank]
                if res.id in seen:
                    continue
                seen.add(res.id)
                merged.append(res)
                if len(merged) >= self._max_context_chunks:
                    return merged
        return merged

    async def stream(
        self,
        question: str,
        *,
        conversation_id: str | None = None,
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
    ) -> AsyncIterator[ChatEvent]:
        self._metrics.incr("chat_requests")
        try:
            built, retrieval = await self._prepare(question, conversation_id, top_k, filters)
            yield ChatEvent(
                type=ChatEventType.citations,
                data={
                    "citations": [c.model_dump() for c in built.citations],
                    "retrieval_latency_ms": retrieval.latency_ms,
                },
            )

            gen_start = time.perf_counter()
            parts: list[str] = []
            async for token in self._llm.stream(built.messages, options=self._options()):
                parts.append(token)
                yield ChatEvent(type=ChatEventType.token, data={"token": token})
            generation_ms = round((time.perf_counter() - gen_start) * 1000, 2)
            self._metrics.observe_ms("generation", generation_ms)

            answer = "".join(parts)
            self._remember(conversation_id, question, answer)
            yield ChatEvent(
                type=ChatEventType.done,
                data={"answer": answer, "generation_latency_ms": generation_ms},
            )
        except RAGError as exc:
            self._metrics.incr("chat_errors")
            log.warning("chat.error", code=exc.code, message=exc.message)
            yield ChatEvent(
                type=ChatEventType.error, data={"code": exc.code, "message": exc.message}
            )

    async def answer(
        self,
        question: str,
        *,
        conversation_id: str | None = None,
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
    ) -> ChatResponse:
        self._metrics.incr("chat_requests")
        built, retrieval = await self._prepare(question, conversation_id, top_k, filters)
        gen_start = time.perf_counter()
        answer = await self._llm.generate(built.messages, options=self._options())
        generation_ms = round((time.perf_counter() - gen_start) * 1000, 2)
        self._metrics.observe_ms("generation", generation_ms)
        self._remember(conversation_id, question, answer)
        return ChatResponse(
            answer=answer,
            citations=built.citations,
            conversation_id=conversation_id,
            retrieval_latency_ms=retrieval.latency_ms,
            generation_latency_ms=generation_ms,
        )

    async def answer_batch(
        self,
        questions: list[str],
        *,
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
    ) -> BatchChatResponse:
        """Answer several questions in one request, each retrieved and generated independently.

        Every question gets its own query embedding and its own retrieval from the (full)
        corpus, so a 5-question batch produces 5 focused answers rather than one blurred
        answer over an averaged query. Questions run concurrently (bounded) and results are
        returned in the same order as the input.
        """
        start = time.perf_counter()
        answers: list[BatchAnswer | None] = [None] * len(questions)
        limiter = anyio.CapacityLimiter(_MAX_BATCH_CONCURRENCY)

        async def run(index: int, question: str) -> None:
            async with limiter:
                self._metrics.incr("chat_requests")
                try:
                    built, retrieval = await self._prepare(question, None, top_k, filters)
                    gen_start = time.perf_counter()
                    answer = await self._llm.generate(built.messages, options=self._options())
                    generation_ms = round((time.perf_counter() - gen_start) * 1000, 2)
                    self._metrics.observe_ms("generation", generation_ms)
                    answers[index] = BatchAnswer(
                        question=question,
                        answer=answer,
                        citations=built.citations,
                        retrieval_latency_ms=retrieval.latency_ms,
                        generation_latency_ms=generation_ms,
                    )
                except RAGError as exc:
                    self._metrics.incr("chat_errors")
                    log.warning("chat.batch_item_error", code=exc.code, message=exc.message)
                    answers[index] = BatchAnswer(question=question, error=exc.message)
                except Exception as exc:
                    self._metrics.incr("chat_errors")
                    log.exception("chat.batch_item_unexpected", question=question)
                    answers[index] = BatchAnswer(
                        question=question, error=f"Unexpected error: {exc}"
                    )

        async with anyio.create_task_group() as tg:
            for index, question in enumerate(questions):
                tg.start_soon(run, index, question)

        total_ms = round((time.perf_counter() - start) * 1000, 2)
        return BatchChatResponse(
            answers=[a for a in answers if a is not None], total_latency_ms=total_ms
        )

    def _remember(self, conversation_id: str | None, question: str, answer: str) -> None:
        if not conversation_id:
            return
        self._conversations.append(conversation_id, Message(role=Role.user, content=question))
        self._conversations.append(conversation_id, Message(role=Role.assistant, content=answer))
