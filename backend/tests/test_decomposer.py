"""Tests for LLM-backed query decomposition."""

from __future__ import annotations

from config.runtime import RuntimeConfig
from config.settings import Settings
from retrieval.decomposer import QueryDecomposer
from tests.fakes import FakeLLM


def _decomposer(llm: FakeLLM, **kwargs) -> QueryDecomposer:
    runtime = RuntimeConfig.from_settings(Settings())
    return QueryDecomposer(llm, runtime, **kwargs)


async def test_short_question_is_not_decomposed() -> None:
    # A one-line question stays a single query — no LLM call needed.
    llm = FakeLLM(answer='["should not be used"]')
    dec = _decomposer(llm, min_chars=180)
    assert await dec.decompose("What is the capital of France?") == [
        "What is the capital of France?"
    ]
    assert llm.last_messages is None  # gate short-circuited before calling the LLM


async def test_compound_question_is_split() -> None:
    llm = FakeLLM(answer='["What is A?", "What is B?", "What is C?"]')
    dec = _decomposer(llm, min_chars=10)
    subs = await dec.decompose("Tell me about A and also B and also C please explain")
    assert subs == ["What is A?", "What is B?", "What is C?"]


async def test_multiple_question_marks_trigger_decomposition() -> None:
    llm = FakeLLM(answer='["one?", "two?"]')
    dec = _decomposer(llm, min_chars=9999)  # length gate off; rely on the "?" gate
    subs = await dec.decompose("First? Second?")
    assert subs == ["one?", "two?"]


async def test_unparseable_output_falls_back_to_original() -> None:
    llm = FakeLLM(answer="I cannot help with that, sorry.")
    dec = _decomposer(llm, min_chars=10)
    q = "A long compound question about many different unrelated topics indeed yes"
    assert await dec.decompose(q) == [q]


async def test_llm_error_falls_back_to_original() -> None:
    class BoomLLM(FakeLLM):
        async def generate(self, messages, *, options=None):
            raise RuntimeError("ollama down")

    dec = _decomposer(BoomLLM(), min_chars=10)
    q = "A long compound question about many different unrelated topics indeed yes"
    assert await dec.decompose(q) == [q]


async def test_result_capped_and_deduped() -> None:
    llm = FakeLLM(answer='["a", "a", "b", "c", "d", "e", "f", "g"]')
    dec = _decomposer(llm, min_chars=10, max_subqueries=3)
    subs = await dec.decompose("please split this reasonably long compound question now")
    assert subs == ["a", "b", "c"]  # dedup drops the second "a", cap keeps first 3


async def test_disabled_returns_original() -> None:
    llm = FakeLLM(answer='["x", "y"]')
    dec = _decomposer(llm, enabled=False, min_chars=1)
    q = "some long compound question that would otherwise be decomposed by the model here"
    assert await dec.decompose(q) == [q]
